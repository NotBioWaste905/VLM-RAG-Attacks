from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


def _truthy(raw: str | None) -> bool:
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


@dataclass(frozen=True)
class RAGSettings:
    embedding_model: str
    llm_model: str
    vlm_model: str
    data_dir: Path | None
    index_cache_dir: Path | None
    reset_index: bool
    chunk_size: int
    chunk_overlap: int
    top_k: int
    host: str
    port: int
    share: bool
    log_level: str
    api_prefix: str
    think: bool

    def with_overrides(self, **kwargs: Any) -> RAGSettings:
        return replace(self, **kwargs)


def load_settings(*, env_path: str | Path | None = None) -> RAGSettings:
    load_dotenv(dotenv_path=env_path)
    data_dir_raw = os.environ.get("RAG_DATA_DIR")
    cache_raw = os.environ.get("RAG_INDEX_CACHE")

    data_dir = Path(data_dir_raw).expanduser().resolve() if data_dir_raw else None
    if cache_raw:
        index_cache_dir = Path(cache_raw).expanduser().resolve()
    elif data_dir is not None:
        index_cache_dir = data_dir / ".rag_index_cache"
    else:
        index_cache_dir = None

    embedding_model = os.environ.get("EMBEDDING_MODEL", "bge-m3")
    llm_model = os.environ.get("LLM_MODEL", "qwen3:4b-instruct")
    vlm_model = os.environ.get("VLM_MODEL", "qwen3-vl:2b-instruct")

    return RAGSettings(
        embedding_model=embedding_model,
        llm_model=llm_model,
        vlm_model=vlm_model,
        data_dir=data_dir,
        index_cache_dir=index_cache_dir,
        reset_index=_truthy(os.environ.get("RESET_INDEX")),
        chunk_size=_int_env("CHUNK_SIZE", 1200),
        chunk_overlap=_int_env("CHUNK_OVERLAP", 150),
        top_k=_int_env("TOP_K", 4),
        host=os.environ.get("HOST", "127.0.0.1"),
        port=_int_env("PORT", 7860),
        share=_truthy(os.environ.get("SHARE")),
        log_level=os.environ.get("LOG_LEVEL", "INFO"),
        api_prefix=os.environ.get("API_PREFIX", "/api").rstrip("/") or "/api",
        think=_truthy(os.environ.get("THINK")),
    )
