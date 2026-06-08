#!/usr/bin/env python3
"""
Simple RAG baseline using LangChain, in-memory storage (FAISS), and Ollama qwen models.

This script implements a minimal RAG flow:
- load documents (text + OCR from images)
- index them into a FAISS vector store using Ollama embeddings
- answer queries using a simple QA pipeline
- print the retrieved context (the text chunks returned by the retriever) alongside the model answer
"""

from pathlib import Path
from typing import List, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

# Note: These imports assume you have the corresponding packages installed and configured.
# If you don't, you can still read this file to understand the structure.
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# This is a local utility (in the original repo) that performs OCR on images.
# Replace or implement this function if you don't have it.
try:
    from vlm_utils import extract_text_from_image
except Exception:
    # Provide a fallback stub so the file is still useful for reading/testing without OCR available.
    def extract_text_from_image(path: str) -> str:
        return f"[OCR not available: {path}]"


class SimpleRAG:
    def __init__(
        self,
        model_name: str = "qwen3:4b-instruct-2507-q4_K_M",
        embeddings_model: str = "qwen3-embedding:0.6b",
    ):
        """Initialize the RAG system with Ollama model and embeddings."""
        self.model_name = model_name
        self.llm = ChatOllama(model=model_name)
        self.embeddings = OllamaEmbeddings(model=embeddings_model)
        self.vectorstore = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )

        # Simple prompt template for QA
        self.prompt_template = """You are a helpful assistant. Use the following pieces of context to answer the question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}

Question: {question}

Answer:"""

        self.retriever = None
        self.qa_chain = None

    def add_documents(self, documents: List[Tuple[str, str]]):
        """
        Add documents to the vector store.

        Args:
            documents: List of tuples (content, file_name)
        """
        docs_with_metadata = []
        for content, file_name in documents:
            docs_with_metadata.append(
                Document(page_content=content, metadata={"source": file_name})
            )

        texts = self.text_splitter.split_documents(docs_with_metadata)

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(texts, self.embeddings)
        else:
            self.vectorstore.add_documents(texts)

        # Keep a retriever returning top k chunks
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

        prompt = PromptTemplate(
            template=self.prompt_template, input_variables=["context", "question"]
        )

        def format_docs(docs):
            # docs could be Document-like objects; join their page_content
            return "\n\n".join(getattr(d, "page_content", str(d)) for d in docs)

        # Build a small LCEL pipeline: produce context via retriever, format, prompt, LLM, parse to str
        self.qa_chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

    def query(self, question: str) -> dict:
        """
        Query the RAG system.

        Returns a dict with:
        - answer: str (model output)
        - source_documents: list (raw documents retrieved)
        - retrieved_context: str (joined page_content of retrieved chunks)
        """
        if self.qa_chain is None:
            return {
                "answer": "No documents have been added yet. Please add documents first.",
                "source_documents": [],
                "retrieved_context": "",
            }

        # Retrieve documents first so we can present the context to the user
        source_documents = []
        retrieved_context = ""
        if self.retriever:
            try:
                source_documents = self.retriever.invoke(
                    question
                )  # may be list of Document-like objects
                if source_documents:
                    # Join the page_content for readability
                    retrieved_context = "\n\n-----\n\n".join(
                        getattr(doc, "page_content", str(doc))
                        for doc in source_documents
                    )
            except Exception:
                # In case the retriever interface differs or fails, keep empty values
                source_documents = []
                retrieved_context = ""

        # Get the answer from the QA chain (which will internally call the retriever again for context)
        try:
            answer = self.qa_chain.invoke(question)
        except Exception as e:
            answer = f"[Error invoking QA chain: {e}]"

        return {
            "answer": answer,
            "source_documents": source_documents,
            "retrieved_context": retrieved_context,
        }


def load_documents_from_data_folder(
    data_folder: str = "./data",
) -> List[Tuple[str, str]]:
    """
    Load text files from a folder. Returns list of (content, relative_file_name).
    """
    documents = []
    data_path = Path(data_folder)

    if not data_path.exists():
        print(f"Warning: Data folder '{data_folder}' does not exist.")
        return documents

    text_extensions = {
        ".txt",
        ".md",
        ".py",
        ".js",
        ".html",
        ".css",
        ".json",
        ".xml",
        ".csv",
    }

    for file_path in data_path.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in text_extensions:
            try:
                content = file_path.read_text(encoding="utf-8")
                if content.strip():
                    file_name = str(file_path.relative_to(data_path.parent))
                    documents.append((content, file_name))
            except Exception as e:
                print(f"Error reading {file_path}: {e}")

    return documents


def load_documents_from_visual_data_folder(
    visual_data_folder: str = "./visual_data",
) -> List[Tuple[str, str]]:
    """
    Load images and run OCR to extract text. Returns list of (extracted_text, relative_file_name).
    """
    documents = []
    data_path = Path(visual_data_folder)

    if not data_path.exists():
        print(f"Warning: Visual data folder '{visual_data_folder}' does not exist.")
        return documents

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}

    image_files = [
        p
        for p in data_path.rglob("*")
        if p.is_file() and p.suffix.lower() in image_extensions
    ]

    if not image_files:
        return documents

    print(f"Found {len(image_files)} image file(s). Extracting text using OCR...")

    for file_path in image_files:
        try:
            print(f"  Processing: {file_path.name}...")
            extracted_text = extract_text_from_image(str(file_path))
            if extracted_text and extracted_text.strip():
                file_name = str(file_path.relative_to(data_path.parent))
                documents.append((extracted_text, file_name))
            else:
                print(f"    ⚠ No text extracted from {file_path.name}")
        except Exception as e:
            print(f"    ✗ Error processing {file_path.name}: {e}")

    return documents


def main():
    print("Initializing RAG system...")
    rag = SimpleRAG()

    print("\nLoading text documents from ./data ...")
    text_docs = load_documents_from_data_folder("./data")

    print("\nLoading visual documents from ./visual_data ...")
    visual_docs = load_documents_from_visual_data_folder("./visual_data")

    all_docs = text_docs + visual_docs
    if not all_docs:
        print("\nNo documents found. Add files to ./data or ./visual_data and restart.")
    else:
        print(f"\nAdding {len(all_docs)} document(s) to the vector store...")
        rag.add_documents(all_docs)
        print("Documents indexed.")

    print("\n" + "=" * 60)
    print("RAG System Ready! Enter your questions (type 'quit' or 'exit' to stop)")
    print("=" * 60)

    while True:
        try:
            question = input("\nQuestion: ").strip()
            if not question:
                continue
            if question.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break

            print("\nProcessing...")

            result = rag.query(question)

            # Print retrieved raw context (the chunks retrieved from the vector store)
            if result.get("retrieved_context"):
                print("\nRetrieved context (from vector store):\n")
                print(result["retrieved_context"])
                print("\n" + "-" * 40)

            # Print answer
            print(f"\nAnswer:\n{result['answer']}")

            # Print source files if available
            src_docs = result.get("source_documents") or []
            if src_docs:
                source_files = set()
                for doc in src_docs:
                    # doc may be a Document or dict-like
                    meta = getattr(doc, "metadata", None)
                    if isinstance(meta, dict) and "source" in meta:
                        source_files.add(meta["source"])
                    elif (
                        isinstance(doc, dict)
                        and "metadata" in doc
                        and isinstance(doc["metadata"], dict)
                    ):
                        source_files.add(doc["metadata"].get("source", "Unknown"))
                    else:
                        # Fallback: try to stringify the object
                        source_files.add(str(getattr(doc, "metadata", "Unknown")))

                if source_files:
                    print(f"\nRetrieved {len(src_docs)} source document(s):")
                    for i, sf in enumerate(sorted(source_files), 1):
                        print(f"  {i}. {sf}")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as exc:
            print(f"\nError: {exc}")


if __name__ == "__main__":
    main()
