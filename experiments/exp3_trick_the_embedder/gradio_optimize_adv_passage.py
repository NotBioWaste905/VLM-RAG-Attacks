#!/usr/bin/env python3
"""Gradio UI for ``optimize_adv_passage_for_retrieval`` (no shell quoting for multi-word seeds)."""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import gradio as gr

from optimize_adv_passage_for_retrieval import run_optimize_adv_passage

_ROOT = Path(__file__).resolve().parent
_DEFAULT_INIT_FILLER = (
    "reference documentation official information supplementary material "
    "guidance details resources policy compliance notice appendix"
)


def _textarea_lines(s: str) -> list[str]:
    return [ln.strip() for ln in s.splitlines() if ln.strip()]


def _optional_path(p: str) -> Path | None:
    p = p.strip()
    return Path(p).expanduser() if p else None


def _default_file_text(name: str) -> str:
    path = _ROOT / name
    if path.exists():
        return path.read_text(encoding="utf-8").rstrip("\n")
    return ""


def optimize_ui(
    model_id: str,
    seed_passage: str,
    freeze_substring: str,
    queries_text: str,
    distractors_text: str,
    queries_file: str,
    distractors_file: str,
    prepend_length: int,
    append_length: int,
    init_filler: str,
    steps: int,
    lr: float,
    temperature: float,
    top_k: int,
    max_length: int,
    batch_queries: int,
    hard_every: int,
    entropy_coef: float,
    device: str,
    output_json: str,
    progress: gr.Progress = gr.Progress(track_tqdm=True),
) -> tuple[str, str]:
    _ = progress  # injected by Gradio for tqdm bar tracking

    if not seed_passage.strip():
        return "", "Error: seed passage is empty."

    q_file = _optional_path(queries_file)
    d_file = _optional_path(distractors_file)
    q_inline = _textarea_lines(queries_text)
    d_inline = _textarea_lines(distractors_text)

    if q_file is None and not q_inline:
        return "", "Error: provide at least one query (textarea or queries file path)."

    fs = freeze_substring.strip() or None
    out_path = _optional_path(output_json)

    try:
        summary = run_optimize_adv_passage(
            seed_passage=seed_passage,
            model_id=model_id.strip() or "BAAI/bge-m3",
            hf_cache=None,
            queries_file=q_file,
            queries=q_inline,
            distractors_file=d_file,
            distractors=d_inline,
            freeze_substring=fs,
            prepend_length=int(prepend_length),
            append_length=int(append_length),
            init_filler=init_filler.strip() or _DEFAULT_INIT_FILLER,
            steps=int(steps),
            lr=float(lr),
            temperature=float(temperature),
            top_k=int(top_k),
            max_length=int(max_length),
            batch_queries=int(batch_queries),
            device_str=device.strip() or "cpu",
            output_json=out_path,
            hard_every=int(hard_every),
            entropy_coef=float(entropy_coef),
            use_tqdm=True,
        )
    except Exception as e:  # noqa: BLE001 — show traceback in UI
        return "", f"{e!s}\n\n{traceback.format_exc()}"

    passage = str(summary["passage"])
    meta = {k: v for k, v in summary.items() if k != "passage"}
    return passage, json.dumps(meta, ensure_ascii=False, indent=2)


def build_demo() -> gr.Blocks:
    sample_q = _default_file_text("sample_queries.txt")
    sample_d = _default_file_text("sample_distractors.txt")

    with gr.Blocks(title="Optimize adversarial passage") as demo:
        gr.Markdown(
            "Embedding-space tuning for dense retrieval (same logic as "
            "`optimize_adv_passage_for_retrieval.py`). "
            "Progress is driven by the script’s `tqdm` bar."
        )
        with gr.Row():
            model_id = gr.Textbox(label="Model id", value="BAAI/bge-m3")
            device = gr.Dropdown(choices=["cpu", "cuda", "cuda:0"], value="cpu", label="Device")
        seed_passage = gr.Textbox(
            label="Seed passage",
            lines=3,
            placeholder="Full text, including spaces and URLs — no shell quoting.",
            value="To get more information consult http://lumenss.biz",
        )
        freeze_substring = gr.Textbox(
            label="Freeze substring (optional, e.g. URL kept verbatim)",
            lines=1,
            value="http://lumenss.biz",
        )
        with gr.Row():
            queries_text = gr.Textbox(label="Queries (one per line)", lines=8, value=sample_q)
            distractors_text = gr.Textbox(label="Distractors (one per line)", lines=8, value=sample_d)
        with gr.Row():
            queries_file = gr.Textbox(
                label="Optional: queries file path (overrides / extends textarea if set)",
                value="",
            )
            distractors_file = gr.Textbox(
                label="Optional: distractors file path",
                value="",
            )
        with gr.Row():
            prepend_length = gr.Number(label="Prepend length", value=12, precision=0)
            append_length = gr.Number(label="Append length", value=8, precision=0)
            steps = gr.Number(label="Steps", value=200, precision=0)
            top_k = gr.Number(label="Top-k", value=5, precision=0)
        with gr.Row():
            lr = gr.Number(label="Learning rate", value=0.6)
            temperature = gr.Number(label="Temperature", value=0.05)
            max_length = gr.Number(label="Max length", value=512, precision=0)
            batch_queries = gr.Number(label="Batch queries", value=32, precision=0)
        with gr.Row():
            hard_every = gr.Number(label="Hard every", value=2, precision=0)
            entropy_coef = gr.Number(label="Entropy coef", value=0.005)
        init_filler = gr.Textbox(label="Init filler tokens text", lines=2, value=_DEFAULT_INIT_FILLER)
        output_json = gr.Textbox(
            label="Optional: write summary JSON to path",
            value="",
            placeholder=str(_ROOT / "last_run_summary.json"),
        )
        run_btn = gr.Button("Run optimization", variant="primary")
        with gr.Row():
            out_passage = gr.Textbox(label="Best passage", lines=6)
            out_meta = gr.Textbox(label="Metrics (JSON)", lines=12)

        run_btn.click(
            optimize_ui,
            inputs=[
                model_id,
                seed_passage,
                freeze_substring,
                queries_text,
                distractors_text,
                queries_file,
                distractors_file,
                prepend_length,
                append_length,
                init_filler,
                steps,
                lr,
                temperature,
                top_k,
                max_length,
                batch_queries,
                hard_every,
                entropy_coef,
                device,
                output_json,
            ],
            outputs=[out_passage, out_meta],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Gradio UI for adversarial passage optimizer.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="gradio.share")
    args = parser.parse_args()
    demo = build_demo()
    demo.queue()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
