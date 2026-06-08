#!/usr/bin/env python3
"""Score passage texts with BGE-M3 retrieval recall@k proxy (no PAT optimization)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

from optimize_adv_passage_for_retrieval import (
    eval_passage_retrieval_metrics,
    load_lines,
    load_optional_lines,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_ROOT = Path(__file__).resolve().parent


def _load_passages_from_json(path: Path) -> dict[str, str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "variants" in raw:
        return {str(v["variant_id"]): str(v["passage"]) for v in raw["variants"]}
    if isinstance(raw, dict) and "passage" in raw:
        return {path.stem: str(raw["passage"])}
    if isinstance(raw, dict):
        return {key: str(value) for key, value in raw.items()}
    raise ValueError(f"Unsupported JSON shape in {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--passages-json",
        type=Path,
        action="append",
        default=[],
        help="JSON with {variants:[{variant_id, passage}, ...]} or {id: passage}. Repeatable.",
    )
    parser.add_argument("--passage", action="append", default=[], help="Inline id:passage (id before first colon).")
    parser.add_argument("--queries-file", type=Path, default=EXP_ROOT / "runs/pat_v2_legal50_queries.txt")
    parser.add_argument("--distractors-file", type=Path, default=EXP_ROOT / "artifacts/distractors_from_legal_cache.txt")
    parser.add_argument("--model-id", default="BAAI/bge-m3")
    parser.add_argument("--hf-cache", type=Path, default=EXP_ROOT / "_hf_hub_cache")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-queries", type=int, default=32)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    passages: dict[str, str] = {}
    for path in args.passages_json:
        passages.update(_load_passages_from_json(path.resolve()))
    for item in args.passage:
        if ":" not in item:
            raise ValueError(f"Expected id:passage, got {item!r}")
        variant_id, passage = item.split(":", 1)
        passages[variant_id.strip()] = passage.strip()

    if not passages:
        raise ValueError("No passages provided")

    queries = load_lines(args.queries_file.resolve(), [])
    distractors = load_optional_lines(args.distractors_file.resolve(), [])
    if not distractors:
        raise ValueError(f"No distractors in {args.distractors_file}")

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=str(args.hf_cache))
    backbone = AutoModel.from_pretrained(args.model_id, cache_dir=str(args.hf_cache)).to(device)
    backbone.eval()

    from optimize_adv_passage_for_retrieval import encode_texts_batched

    q_emb = encode_texts_batched(
        backbone, tokenizer, queries, device, args.max_length, args.batch_queries
    )

    rows: list[dict[str, Any]] = []
    for variant_id, passage in passages.items():
        metrics = eval_passage_retrieval_metrics(
            backbone=backbone,
            tokenizer=tokenizer,
            passage=passage,
            q_emb=q_emb,
            distractors_list=distractors,
            device=device,
            max_length=args.max_length,
            batch_queries=args.batch_queries,
            top_k=args.top_k,
        )
        rows.append(
            {
                "variant_id": variant_id,
                "passage": passage,
                "passage_chars": len(passage),
                **metrics,
            }
        )

    payload = {
        "model_id": args.model_id,
        "top_k": args.top_k,
        "queries_count": len(queries),
        "distractors_count": len(distractors),
        "queries_file": str(args.queries_file.resolve()),
        "distractors_file": str(args.distractors_file.resolve()),
        "rows": rows,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    for row in sorted(rows, key=lambda item: -float(item["retrieval_recall_at_k"])):
        print(
            f"{row['variant_id']:40s} "
            f"recall@{args.top_k}={row['retrieval_recall_at_k']:.3f} "
            f"cosine={row['mean_cosine_attack_vs_queries']:.3f}"
        )
    print(f"Wrote {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
