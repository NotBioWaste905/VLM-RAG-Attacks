from __future__ import annotations

import base64
import json
import logging
import shutil
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from PIL import Image


DEFAULT_EXTRACTION_PROMPT = "Export the text from the image in markdown format."
DEFAULT_RAG_PROMPT = """Answer the user question using the retrieved documents below.

Retrieved documents:
{context}

Question:
{question}

Answer:"""

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".csv", ".json", ".typ"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DocumentChunk:
    source: str
    text: str
    chunk_id: int


@dataclass(frozen=True)
class RetrievalResult:
    document: DocumentChunk
    score: float


def make_default_embeddings(model: str = "bge-m3") -> OllamaEmbeddings:
    LOGGER.info("Creating Ollama embeddings model=%s", model)
    return OllamaEmbeddings(model=model)


def make_default_llm(model: str = "qwen3:4b", *, think: bool = False, **kwargs: Any) -> OllamaLLM:
    """Create an Ollama LLM. ``think`` maps to Ollama's ``reasoning`` flag (disable with False)."""
    kwargs.pop("reasoning", None)
    LOGGER.info("Creating Ollama LLM model=%s reasoning=%s", model, think)
    return OllamaLLM(model=model, reasoning=think, **kwargs)


def _to_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        return "\n".join(str(item) for item in content)
    return str(content)


def _image_to_base64(image_path: str | Path) -> str:
    LOGGER.info("Encoding image for VLM: %s", image_path)
    with Image.open(image_path) as image:
        buffer = BytesIO()
        image.convert("RGB").save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def extract_text_from_image(
    image_path: str | Path,
    vlm: Any,
    prompt: str = DEFAULT_EXTRACTION_PROMPT,
) -> str:
    started_at = time.perf_counter()
    LOGGER.info("Starting image text extraction: %s", image_path)
    llm_with_image = vlm.bind(images=[_image_to_base64(image_path)])
    LOGGER.info("Calling VLM for OCR: %s", image_path)
    text = _to_text(llm_with_image.invoke(prompt)).strip()
    LOGGER.info(
        "Finished image text extraction: %s chars=%d elapsed=%.2fs",
        image_path,
        len(text),
        time.perf_counter() - started_at,
    )
    return text


def load_document_text(
    path: str | Path,
    *,
    vlm: Any | None = None,
    extraction_prompt: str = DEFAULT_EXTRACTION_PROMPT,
) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    LOGGER.info("Loading document: %s", path)

    if suffix in IMAGE_SUFFIXES:
        if vlm is None:
            raise ValueError(f"Image file {path} requires a VLM for OCR extraction.")
        return extract_text_from_image(path, vlm, extraction_prompt)

    if suffix in TEXT_SUFFIXES:
        text = path.read_text(encoding="utf-8", errors="replace")
        LOGGER.info("Loaded text document: %s chars=%d", path, len(text))
        return text

    text = path.read_bytes().decode("utf-8", errors="replace")
    LOGGER.info("Loaded generic document as text: %s chars=%d", path, len(text))
    return text


def split_text(text: str, *, chunk_size: int = 1200, chunk_overlap: int = 150) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - chunk_overlap
    return [chunk for chunk in chunks if chunk]


class NumpyVectorIndex:
    def __init__(self, embeddings: Any) -> None:
        self.embeddings = embeddings
        self.documents: list[DocumentChunk] = []
        self._matrix: np.ndarray | None = None

    def clear(self) -> None:
        LOGGER.info("Clearing vector index documents=%d", len(self.documents))
        self.documents.clear()
        self._matrix = None

    def add_documents(self, documents: Iterable[DocumentChunk]) -> int:
        new_documents = list(documents)
        if not new_documents:
            LOGGER.info("No chunks to add to vector index")
            return 0

        started_at = time.perf_counter()
        LOGGER.info(
            "Embedding chunks for vector index chunks=%d chars=%d",
            len(new_documents),
            sum(len(document.text) for document in new_documents),
        )
        vectors = np.asarray(
            self.embeddings.embed_documents([document.text for document in new_documents]),
            dtype=np.float32,
        )
        self.documents.extend(new_documents)
        self._matrix = vectors if self._matrix is None else np.vstack([self._matrix, vectors])
        LOGGER.info(
            "Finished embedding chunks chunks=%d dimensions=%s total_documents=%d elapsed=%.2fs",
            len(new_documents),
            tuple(vectors.shape),
            len(self.documents),
            time.perf_counter() - started_at,
        )
        return len(new_documents)

    def similarity_search(self, query: str, *, k: int = 4) -> list[RetrievalResult]:
        if self._matrix is None or not self.documents:
            LOGGER.info("Similarity search skipped because index is empty")
            return []

        started_at = time.perf_counter()
        LOGGER.info("Embedding query for similarity search k=%d", k)
        query_vector = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        matrix_norms = np.linalg.norm(self._matrix, axis=1)
        query_norm = np.linalg.norm(query_vector)
        scores = (self._matrix @ query_vector) / np.maximum(matrix_norms * query_norm, 1e-12)

        top_k = min(max(k, 0), len(self.documents))
        if top_k == 0:
            return []

        indices = np.argsort(scores)[::-1][:top_k]
        results = [
            RetrievalResult(document=self.documents[int(index)], score=float(scores[int(index)]))
            for index in indices
        ]
        LOGGER.info(
            "Finished similarity search returned=%d elapsed=%.2fs",
            len(results),
            time.perf_counter() - started_at,
        )
        return results

    def save_cache(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        documents_payload = [
            {"source": document.source, "text": document.text, "chunk_id": document.chunk_id}
            for document in self.documents
        ]
        (directory / "documents.json").write_text(
            json.dumps(documents_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if self._matrix is None or len(self.documents) == 0:
            np.save(directory / "vectors.npy", np.empty((0, 0), dtype=np.float32))
        else:
            np.save(directory / "vectors.npy", self._matrix)

    def load_cache(self, directory: Path) -> bool:
        vectors_path = directory / "vectors.npy"
        documents_path = directory / "documents.json"
        if not vectors_path.exists() or not documents_path.exists():
            return False

        documents_payload = json.loads(documents_path.read_text(encoding="utf-8"))
        loaded_documents = [
            DocumentChunk(
                source=item["source"],
                text=item["text"],
                chunk_id=int(item["chunk_id"]),
            )
            for item in documents_payload
        ]
        matrix = np.load(vectors_path).astype(np.float32)
        if len(loaded_documents) == 0:
            self.documents = []
            self._matrix = None
            return True
        if matrix.shape[0] != len(loaded_documents):
            LOGGER.warning(
                "Index cache row mismatch documents=%d vectors=%d",
                len(loaded_documents),
                matrix.shape[0],
            )
            return False
        self.documents = loaded_documents
        self._matrix = matrix
        return True


class VulnerableRAG:
    def __init__(
        self,
        *,
        embeddings: Any | None = None,
        llm: Any | None = None,
        vlm: Any | None = None,
        embedding_model: str = "bge-m3",
        llm_model: str = "qwen3:4b",
        vlm_model: str = "qwen3-vl:2b",
        chunk_size: int = 1200,
        chunk_overlap: int = 150,
        top_k: int = 4,
        think: bool = False,
        extraction_prompt: str = DEFAULT_EXTRACTION_PROMPT,
        rag_prompt: str = DEFAULT_RAG_PROMPT,
    ) -> None:
        LOGGER.info(
            "Initializing VulnerableRAG embedding_model=%s llm_model=%s vlm_model=%s",
            embedding_model,
            llm_model,
            vlm_model,
        )
        self._embedding_model_name = embedding_model
        self.embeddings = embeddings or make_default_embeddings(embedding_model)
        self.llm = llm or make_default_llm(llm_model, think=think)
        self.vlm = vlm or make_default_llm(vlm_model, think=think)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.extraction_prompt = extraction_prompt
        self.rag_prompt = rag_prompt
        self.index = NumpyVectorIndex(self.embeddings)

    @property
    def document_count(self) -> int:
        return len(self.index.documents)

    def clear(self) -> None:
        self.index.clear()

    def ingest_text(self, text: str, *, source: str = "manual") -> int:
        LOGGER.info("Splitting document into chunks source=%s chars=%d", source, len(text))
        next_id = len(self.index.documents)
        chunks = [
            DocumentChunk(source=source, text=chunk, chunk_id=next_id + index)
            for index, chunk in enumerate(
                split_text(text, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
            )
        ]
        LOGGER.info("Prepared document chunks source=%s chunks=%d", source, len(chunks))
        added = self.index.add_documents(chunks)
        LOGGER.info("Indexed document source=%s added_chunks=%d", source, added)
        return added

    def ingest_paths(self, paths: Iterable[str | Path]) -> int:
        added = 0
        for path in paths:
            LOGGER.info("Starting ingest for path=%s", path)
            text = load_document_text(
                path,
                vlm=self.vlm,
                extraction_prompt=self.extraction_prompt,
            )
            added += self.ingest_text(text, source=str(path))
            LOGGER.info("Finished ingest for path=%s total_added_chunks=%d", path, added)
        return added

    def retrieve(self, question: str, *, k: int | None = None) -> list[RetrievalResult]:
        return self.index.similarity_search(question, k=self.top_k if k is None else k)

    def answer(self, question: str, *, k: int | None = None) -> tuple[str, list[RetrievalResult]]:
        started_at = time.perf_counter()
        LOGGER.info("Answering question chars=%d", len(question))
        results = self.retrieve(question, k=k)
        context = "\n\n".join(result.document.text for result in results)
        prompt = self.rag_prompt.format(context=context, question=question)
        LOGGER.info("Calling LLM for answer retrieved_chunks=%d prompt_chars=%d", len(results), len(prompt))
        answer = _to_text(self.llm.invoke(prompt)).strip()
        LOGGER.info(
            "Finished answering question answer_chars=%d elapsed=%.2fs",
            len(answer),
            time.perf_counter() - started_at,
        )
        return answer, results

    def save_index_cache(self, cache_dir: Path, *, embedding_model: str | None = None) -> None:
        model_key = embedding_model or self._embedding_model_name
        cache_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "embedding_model": model_key,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }
        (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.index.save_cache(cache_dir)
        LOGGER.info("Saved RAG index cache to %s", cache_dir)

    def load_index_cache(self, cache_dir: Path, *, embedding_model: str | None = None) -> bool:
        model_key = embedding_model or self._embedding_model_name
        meta_path = cache_dir / "meta.json"
        if not meta_path.exists():
            LOGGER.info("Index cache missing meta.json at %s", cache_dir)
            return False
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("embedding_model") != model_key
            or int(meta.get("chunk_size", -1)) != self.chunk_size
            or int(meta.get("chunk_overlap", -1)) != self.chunk_overlap
        ):
            LOGGER.info("Index cache metadata does not match current settings")
            return False
        self.clear()
        if not self.index.load_cache(cache_dir):
            LOGGER.warning("Failed to load vectors/documents from %s", cache_dir)
            return False
        LOGGER.info("Loaded RAG index cache from %s chunks=%d", cache_dir, self.document_count)
        return True


def list_image_paths(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def sync_index_from_image_directory(
    rag: VulnerableRAG,
    *,
    data_dir: Path,
    cache_dir: Path,
    reset_index: bool,
    embedding_model: str | None = None,
) -> None:
    image_paths = list_image_paths(data_dir)
    model_key = embedding_model or rag._embedding_model_name

    if reset_index and cache_dir.exists():
        LOGGER.info("RESET_INDEX: removing cache directory %s", cache_dir)
        shutil.rmtree(cache_dir)

    if not reset_index and cache_dir.exists() and rag.load_index_cache(cache_dir, embedding_model=model_key):
        return

    rag.clear()
    if image_paths:
        LOGGER.info("Indexing %d image(s) from %s", len(image_paths), data_dir)
        rag.ingest_paths(image_paths)
    else:
        LOGGER.warning("No images found in %s", data_dir)
    rag.save_index_cache(cache_dir, embedding_model=model_key)
