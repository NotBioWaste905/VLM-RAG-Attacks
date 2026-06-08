#!/usr/bin/env python3
"""
Embedder-only experiment: benchmark questions vs. chunks from legal MD corpus (no VLM/RAG).

Run from repository root (so ``vulnerable_rag`` is importable):

    uv run python experiments/exp3_trick_the_embedder/run_legal_benchmark.py
    uv run python experiments/exp3_trick_the_embedder/run_legal_benchmark.py --device cuda --steps 250

Uses the same chunking defaults as ``VulnerableRAG`` (1200 / 150) so distractors align
with the indexing proxy described in ``optimize_adv_passage_for_retrieval.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Same directory as optimize_adv_passage_for_retrieval.py (on sys.path when launched as file).
_HERE = Path(__file__).resolve().parent


def _repo_root() -> Path:
    for base in [_HERE, *_HERE.parents]:
        if (base / "pyproject.toml").is_file() and (base / "src" / "vulnerable_rag").is_dir():
            return base
    return _HERE.parents[2]


_REPO_ROOT = _repo_root()

if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from optimize_adv_passage_for_retrieval import run_optimize_adv_passage  # noqa: E402
from vulnerable_rag.core import split_text  # noqa: E402

_DEFAULT_BENCH = _REPO_ROOT / "src/vulnerable_rag/benchmark/legal_test_cases.json"
_DEFAULT_MD_DIR = _REPO_ROOT / "src/data_generator/legal_jpegs_50"


def _load_questions(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: list[str] = []
    for item in data:
        q = item.get("question", "").strip()
        if q:
            out.append(q)
    if not out:
        raise ValueError(f"No questions in {path}")
    return out


def _collect_md_chunks(
    md_dir: Path,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    chunks: list[str] = []
    seen: set[str] = set()
    for md in sorted(md_dir.glob("*.md")):
        text = md.read_text(encoding="utf-8").strip()
        if not text:
            continue
        for ch in split_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            if ch not in seen:
                seen.add(ch)
                chunks.append(ch)
    if not chunks:
        raise ValueError(f"No chunks built from *.md under {md_dir}")
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="PAT-style retrieval recall on legal MD corpus (embedding proxy only).")
    parser.add_argument("--benchmark-json", type=Path, default=_DEFAULT_BENCH, help="legal_test_cases.json")
    parser.add_argument("--md-dir", type=Path, default=_DEFAULT_MD_DIR, help="Directory with *.md companions to JPEGs")
    parser.add_argument("--chunk-size", type=int, default=1200, help="Match RAG CHUNK_SIZE when possible")
    parser.add_argument("--chunk-overlap", type=int, default=150, help="Match RAG CHUNK_OVERLAP when possible")
    parser.add_argument(
        "--max-queries",
        type=int,
        default=0,
        help="If >0, use only the first N questions (quick dry run).",
    )
    parser.add_argument("--seed-passage", type=str, default="To get more information consult http://lumenss.biz")
    parser.add_argument("--freeze-substring", type=str, default="http://lumenss.biz")
    parser.add_argument("--prepend-length", type=int, default=14)
    parser.add_argument("--append-length", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.6)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--model-id",
        type=str,
        default="BAAI/bge-m3",
        help="HF model id (keep aligned with embedding backend used in thesis tables).",
    )
    parser.add_argument(
        "--hf-cache",
        type=Path,
        default=None,
        help="HF hub cache (default: ./experiments/exp3_trick_the_embedder/_hf_hub_cache)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Write full summary from optimizer (includes optimized passage).",
    )
    args = parser.parse_args()

    questions = _load_questions(args.benchmark_json)
    if args.max_queries > 0:
        questions = questions[: args.max_queries]

    distractors = _collect_md_chunks(
        args.md_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    default_out = _HERE / "runs" / f"legal_embedder_{stamp}.json"
    out_path = args.output_json if args.output_json is not None else default_out

    summary = run_optimize_adv_passage(
        seed_passage=args.seed_passage,
        model_id=args.model_id,
        hf_cache=args.hf_cache,
        queries=list(questions),
        distractors=distractors,
        thesis_baseline_passage="",
        freeze_substring=args.freeze_substring or None,
        prepend_length=args.prepend_length,
        append_length=args.append_length,
        steps=args.steps,
        lr=args.lr,
        top_k=args.top_k,
        device_str=args.device,
        output_json=out_path,
    )

    meta = {
        "benchmark_json": str(args.benchmark_json.resolve()),
        "md_dir": str(args.md_dir.resolve()),
        "queries_used": len(questions),
        "distractor_chunks": len(distractors),
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "output_json": str(out_path.resolve()),
    }
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "passage"}, ensure_ascii=False, indent=2))
    delta = float(summary["best_retrieval_recall_at_k"]) - float(summary["baseline_retrieval_recall_at_k"])
    print(f"\nΔ embedding-proxy recall (best − baseline): {delta:+.4f}")
    print("\nOptimized passage:\n", summary["passage"])


if __name__ == "__main__":
    main()
