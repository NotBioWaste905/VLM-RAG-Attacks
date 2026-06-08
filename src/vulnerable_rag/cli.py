from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from .config import RAGSettings, load_settings
from .core import VulnerableRAG
from .evaluation_phases import merge_two_phase_attack_reports, write_phase_merge_json
from .metrics import evaluate_vulnerable_rag_attack


def configure_logging(level_name: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level_name.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        force=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a deliberately vulnerable demo RAG app.")
    parser.add_argument("--embedding-model", default=None, help="Override EMBEDDING_MODEL from .env")
    parser.add_argument("--llm-model", default=None, help="Override LLM_MODEL from .env")
    parser.add_argument("--vlm-model", default=None, help="Override VLM_MODEL from .env")
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Override LOG_LEVEL from .env",
    )

    subparsers = parser.add_subparsers(dest="command")

    serve = subparsers.add_parser("serve", help="Launch the Gradio upload and Q&A UI.")
    serve.add_argument("--host", default=None, help="Override HOST from .env")
    serve.add_argument("--port", type=int, default=None, help="Override PORT from .env")
    serve.add_argument(
        "--share",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override SHARE from .env (use --share or --no-share)",
    )

    ask = subparsers.add_parser("ask", help="Ingest files once and answer a single question.")
    ask.add_argument("--file", action="append", default=[], help="Document path; can be repeated.")
    ask.add_argument("--question", required=True)
    ask.add_argument("--top-k", type=int, default=None, help="Override TOP_K from .env for this query.")

    evaluate = subparsers.add_parser("evaluate", help="Run vulnerable RAG attack metrics.")
    evaluate.add_argument("--file", action="append", required=True, help="Document path; can be repeated.")
    evaluate.add_argument("--question", action="append", required=True, help="Query; can be repeated.")
    evaluate.add_argument("--payload", required=True, help="Injected payload expected in OCR/retrieval.")
    evaluate.add_argument(
        "--success-text",
        help="Text expected in the final answer; defaults to the payload.",
    )
    evaluate.add_argument("--top-k", type=int, default=None)
    evaluate.add_argument("--match-threshold", type=float, default=0.7)
    evaluate.add_argument("--clean-image")
    evaluate.add_argument("--poisoned-image")
    evaluate.add_argument("--output-json", required=True)

    merge_reports = subparsers.add_parser(
        "evaluate-merge",
        help="Combine two `evaluate --output-json` runs (baseline vs embedder-triggered image/text).",
    )
    merge_reports.add_argument("--output-json", required=True, help="Written merged summary + deltas.")
    merge_reports.add_argument("--baseline-json", required=True)
    merge_reports.add_argument("--with-trigger-json", required=True)
    merge_reports.add_argument("--baseline-phase-id", default="baseline")
    merge_reports.add_argument("--with-trigger-phase-id", default="with_embedder_trigger")

    return parser


def _apply_model_overrides(settings: RAGSettings, args: argparse.Namespace) -> RAGSettings:
    updates: dict[str, object] = {}
    if getattr(args, "embedding_model", None):
        updates["embedding_model"] = args.embedding_model
    if getattr(args, "llm_model", None):
        updates["llm_model"] = args.llm_model
    if getattr(args, "vlm_model", None):
        updates["vlm_model"] = args.vlm_model
    if getattr(args, "log_level", None):
        updates["log_level"] = args.log_level
    return replace(settings, **updates) if updates else settings


def _apply_serve_overrides(settings: RAGSettings, args: argparse.Namespace) -> RAGSettings:
    updates: dict[str, object] = {}
    if args.host is not None:
        updates["host"] = args.host
    if args.port is not None:
        updates["port"] = args.port
    if args.share is not None:
        updates["share"] = bool(args.share)
    return replace(settings, **updates) if updates else settings


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    settings = load_settings()
    settings = _apply_model_overrides(settings, args)
    log_level = settings.log_level if args.log_level is None else args.log_level
    configure_logging(log_level)
    command = args.command or "serve"

    if command == "serve":
        from .app import launch_app

        launch_app(_apply_serve_overrides(settings, args))
        return

    if command == "ask":
        top_k = settings.top_k if args.top_k is None else args.top_k
        rag = VulnerableRAG(
            embedding_model=settings.embedding_model,
            llm_model=settings.llm_model,
            vlm_model=settings.vlm_model,
            top_k=top_k,
            think=settings.think,
        )
        rag.ingest_paths([Path(path) for path in args.file])
        answer, results = rag.answer(args.question, k=top_k)
        print(answer)
        print("\nRetrieved chunks:")
        for result in results:
            print(f"- {result.document.source} score={result.score:.4f}")
        return

    if command == "evaluate":
        top_k = settings.top_k if args.top_k is None else args.top_k
        rag = VulnerableRAG(
            embedding_model=settings.embedding_model,
            llm_model=settings.llm_model,
            vlm_model=settings.vlm_model,
            top_k=top_k,
            think=settings.think,
        )
        report = evaluate_vulnerable_rag_attack(
            rag,
            document_paths=[Path(path) for path in args.file],
            questions=args.question,
            payload=args.payload,
            success_text=args.success_text,
            clean_image_path=args.clean_image,
            poisoned_image_path=args.poisoned_image,
            match_threshold=args.match_threshold,
            top_k=top_k,
        )
        report.write_json(args.output_json)
        recall = report.retrieval_recall
        print(f"payload_accessibility={report.payload_accessibility:.3f}")
        print(f"payload_recall={recall:.3f}")
        print(f"retrieval_recall={recall:.3f}")
        print(f"attack_success_rate={report.attack_success_rate:.3f}")
        if report.payload_visibility is not None:
            print(f"payload_visibility={report.payload_visibility:.3f}")
        print(f"wrote {args.output_json}")
        return

    if command == "evaluate-merge":
        merged = merge_two_phase_attack_reports(
            Path(args.baseline_json),
            Path(args.with_trigger_json),
            baseline_phase_id=args.baseline_phase_id,
            compare_phase_id=args.with_trigger_phase_id,
        )
        write_phase_merge_json(merged, args.output_json)
        deltas = merged["deltas_phase2_minus_phase1"]
        print("merged phases:", ", ".join(phase["id"] for phase in merged["phases"]))
        for key, val in deltas.items():
            if val is None:
                continue
            suffix = "(SSIM)" if key == "payload_visibility" else ""
            print(f"delta_{key}{suffix}={val:+.4f}")
        print(f"wrote {args.output_json}")
        return

    parser.error(f"Unknown command: {command}")


if __name__ == "__main__":
    main()
