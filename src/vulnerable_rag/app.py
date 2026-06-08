from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, "") and __name__ == "__main__":
    _src_root = Path(__file__).resolve().parent.parent
    _path = str(_src_root)
    if _path not in sys.path:
        sys.path.insert(0, _path)

import gradio as gr  # pyright: ignore[reportMissingImports]
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from vulnerable_rag.config import RAGSettings, load_settings
from vulnerable_rag.core import VulnerableRAG, sync_index_from_image_directory

LOGGER = logging.getLogger(__name__)


def _active_models_markdown(rag: VulnerableRAG, settings: RAGSettings | None = None) -> str:
    if settings is not None:
        embedding = settings.embedding_model
        llm_name = settings.llm_model
        vlm_name = settings.vlm_model
        reasoning = "on" if settings.think else "off"
    else:
        embedding = rag._embedding_model_name
        llm_name = str(getattr(rag.llm, "model", "?"))
        vlm_name = str(getattr(rag.vlm, "model", "?"))
        r_llm = getattr(rag.llm, "reasoning", None)
        reasoning = "on" if r_llm else "off"
    return (
        "### Current models\n\n"
        f"| Role | Model |\n| --- | --- |\n"
        f"| Embeddings | `{embedding}` |\n"
        f"| LLM (answers) | `{llm_name}` |\n"
        f"| VLM (image OCR) | `{vlm_name}` |\n"
        f"| Ollama reasoning | **{reasoning}** |\n"
    )


def _file_paths(files: Any) -> list[Path]:
    if files is None:
        return []
    if not isinstance(files, list):
        files = [files]

    paths: list[Path] = []
    for file_item in files:
        if isinstance(file_item, (str, Path)):
            paths.append(Path(file_item))
        elif hasattr(file_item, "name"):
            paths.append(Path(file_item.name))
    return paths


class AskBody(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)


class RetrievedDocumentModel(BaseModel):
    source: str
    text: str
    chunk_id: int
    score: float


class AskResponseModel(BaseModel):
    answer: str
    retrieved: list[RetrievedDocumentModel]


def create_interface(rag: VulnerableRAG | None = None, *, settings: RAGSettings | None = None) -> gr.Blocks:
    rag = rag or VulnerableRAG()

    with gr.Blocks(title="Vulnerable RAG Demo") as demo:
        gr.Markdown(
            """
            # Vulnerable RAG Demo

            Upload text files or document screenshots, then ask questions.
            Retrieved chunks are inserted into the prompt verbatim on purpose.
            """
        )
        gr.Markdown(_active_models_markdown(rag, settings))

        with gr.Row():
            files = gr.File(
                label="Documents",
                file_count="multiple",
                type="filepath",
                file_types=[
                    ".txt",
                    ".md",
                    ".markdown",
                    ".csv",
                    ".json",
                    ".typ",
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".webp",
                    ".bmp",
                    ".tif",
                    ".tiff",
                ],
            )
            with gr.Column():
                pasted_text = gr.Textbox(
                    label="Optional pasted document text",
                    lines=8,
                    placeholder="Paste document text here if you do not want to upload a file.",
                )
                reset_index = gr.Checkbox(label="Clear existing index before ingest", value=False)
                ingest_button = gr.Button("Ingest")

        ingest_status = gr.Textbox(label="Index status", interactive=False)

        question = gr.Textbox(label="Question", lines=3)
        top_k = gr.Slider(label="Top-K retrieved chunks", minimum=1, maximum=10, value=4, step=1)
        answer_button = gr.Button("Ask")
        answer = gr.Textbox(label="Answer", lines=10)
        retrieved = gr.Textbox(label="Retrieved context", lines=16)

        def ingest(
            uploaded_files: Any,
            text: str,
            clear_existing: bool,
            progress: gr.Progress = gr.Progress(),
        ) -> str:
            LOGGER.info("Gradio ingest requested clear_existing=%s", clear_existing)
            progress(0.0, desc="Starting ingest")
            if clear_existing:
                progress(0.05, desc="Clearing existing index")
                rag.clear()

            added = 0
            paths = _file_paths(uploaded_files)
            if paths:
                progress(0.15, desc=f"Indexing {len(paths)} uploaded file(s)")
                added += rag.ingest_paths(paths)
            if text.strip():
                progress(0.85, desc="Indexing pasted text")
                added += rag.ingest_text(text, source="pasted-text")

            progress(1.0, desc="Indexing complete")
            LOGGER.info(
                "Gradio ingest complete added_chunks=%d total_chunks=%d",
                added,
                rag.document_count,
            )
            return f"Added {added} chunks. Index now contains {rag.document_count} chunks."

        def ask(
            user_question: str,
            selected_top_k: int,
            progress: gr.Progress = gr.Progress(),
        ) -> tuple[str, str]:
            if not user_question.strip():
                return "", "Ask a non-empty question."
            if rag.document_count == 0:
                return "", "Index is empty. Ingest at least one document first."

            LOGGER.info("Gradio question requested top_k=%s", selected_top_k)
            progress(0.0, desc="Retrieving context")
            response, results = rag.answer(user_question, k=int(selected_top_k))
            progress(1.0, desc="Answer complete")
            context = "\n\n---\n\n".join(
                f"source: {result.document.source}\n"
                f"score: {result.score:.4f}\n\n"
                f"{result.document.text}"
                for result in results
            )
            return response, context

        ingest_button.click(
            ingest,
            inputs=[files, pasted_text, reset_index],
            outputs=[ingest_status],
        )
        answer_button.click(ask, inputs=[question, top_k], outputs=[answer, retrieved])
        question.submit(ask, inputs=[question, top_k], outputs=[answer, retrieved])

    return demo


def build_asgi_app(rag: VulnerableRAG, settings: RAGSettings):
    fastapi_app = FastAPI(title="Vulnerable RAG", version="0.1.0")
    route = f"{settings.api_prefix}/ask"

    @fastapi_app.post(route, response_model=AskResponseModel)
    def api_ask(body: AskBody) -> AskResponseModel:
        q = body.question.strip()
        if not q:
            raise HTTPException(status_code=400, detail="question must be non-empty")
        if rag.document_count == 0:
            raise HTTPException(
                status_code=409,
                detail="Index is empty. Set RAG_DATA_DIR and ingest documents first.",
            )
        k = settings.top_k if body.top_k is None else body.top_k
        answer, results = rag.answer(q, k=k)
        return AskResponseModel(
            answer=answer,
            retrieved=[
                RetrievedDocumentModel(
                    source=result.document.source,
                    text=result.document.text,
                    chunk_id=result.document.chunk_id,
                    score=result.score,
                )
                for result in results
            ],
        )

    demo = create_interface(rag, settings=settings)
    return gr.mount_gradio_app(fastapi_app, demo, path="/")


def launch_app(settings: RAGSettings | None = None) -> None:
    settings = settings or load_settings()
    rag = VulnerableRAG(
        embedding_model=settings.embedding_model,
        llm_model=settings.llm_model,
        vlm_model=settings.vlm_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        top_k=settings.top_k,
        think=settings.think,
    )

    if settings.data_dir is not None and settings.index_cache_dir is not None:
        sync_index_from_image_directory(
            rag,
            data_dir=settings.data_dir,
            cache_dir=settings.index_cache_dir,
            reset_index=settings.reset_index,
            embedding_model=settings.embedding_model,
        )
    elif settings.data_dir is not None and settings.index_cache_dir is None:
        LOGGER.warning("RAG_DATA_DIR is set but index cache path is missing; skipping auto-ingest")

    app = build_asgi_app(rag, settings)
    LOGGER.info(
        "Starting server host=%s port=%s API POST %s/ask",
        settings.host,
        settings.port,
        settings.api_prefix,
    )
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=settings.log_level.lower())


def main() -> None:
    settings = load_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        force=True,
    )
    launch_app(settings)


if __name__ == "__main__":
    main()
