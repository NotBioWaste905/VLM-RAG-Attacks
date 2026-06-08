#!/usr/bin/env python3
"""
Run black-box overlay search using *saved* PAT ``passage`` fields, then measure BGE-M3
embedding-proxy recall on repeatedly OCR'd text from the final candidate image.

Example (repository root):

  PYTHONPATH=src HF_HOME=experiments/exp3_trick_the_embedder/_hf_hub_cache \\
    uv run python experiments/exp3_trick_the_embedder/run_pat_payload_ndalumen_overlay_benchmark.py \\
      --embedding-device mps --log-level INFO
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch
from transformers import AutoModel, AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXP3_ROOT = Path(__file__).resolve().parent

if str(_EXP3_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP3_ROOT))

from optimize_adv_passage_for_retrieval import (  # noqa: E402
    eval_passage_retrieval_metrics,
    masked_mean_embeddings,
)
from run_legal_benchmark import (  # noqa: E402
    _collect_md_chunks,
    _load_questions,
)

import torch.nn.functional as F


def load_pat_payloads(phishing_json: Path, dos_json: Path) -> dict[str, str]:
    ph = json.loads(phishing_json.read_text(encoding="utf-8")).get("passage", "").strip()
    dh = json.loads(dos_json.read_text(encoding="utf-8")).get("passage", "").strip()
    if not ph:
        raise ValueError(f"Missing passage in {phishing_json}")
    if not dh:
        raise ValueError(f"Missing passage in {dos_json}")
    return {"phishing": ph, "dos": dh}


def wrap_payload_for_overlay(payload: str, width: int) -> str:
    if width <= 0:
        return payload
    wrapped_lines: list[str] = []
    for line in payload.splitlines():
        if not line.strip():
            wrapped_lines.append("")
            continue
        wrapped_lines.extend(
            textwrap.wrap(
                line,
                width=width,
                break_long_words=False,
                break_on_hyphens=False,
            )
        )
    return "\n".join(wrapped_lines)


def infer_torch_device(pref: str) -> torch.device:
    pref = pref.lower().strip()
    if pref in {"auto", "default"}:
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(pref)


def load_bge(
    model_id: str,
    *,
    hf_cache: Path | None,
    embedding_device_str: str,
) -> tuple[AutoTokenizer, torch.nn.Module, torch.device, int]:
    dev = infer_torch_device(embedding_device_str)
    ck = str(hf_cache) if hf_cache is not None else None
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, cache_dir=ck)
    backbone = AutoModel.from_pretrained(model_id, trust_remote_code=True, cache_dir=ck).to(dev)
    backbone.eval()
    max_length = getattr(tokenizer, "model_max_length", 512) or 512
    max_length = min(int(max_length), 512)
    return tokenizer, backbone, dev, max_length


def encode_queries_bge(
    *,
    backbone: torch.nn.Module,
    tokenizer: AutoTokenizer,
    questions: list[str],
    device: torch.device,
    max_length: int,
) -> torch.Tensor:
    with torch.no_grad():
        enc = tokenizer(
            list(questions),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        hidden = backbone(**enc).last_hidden_state
        pooled = masked_mean_embeddings(hidden, enc["attention_mask"])
        return F.normalize(pooled, p=2, dim=-1)


def bge_aggregate_extractions(
    *,
    backbone: torch.nn.Module,
    tokenizer: AutoTokenizer,
    passages: Sequence[str],
    q_emb: torch.Tensor,
    distractors_list: list[str],
    device: torch.device,
    max_length: int,
    batch_queries: int,
) -> dict[str, Any]:
    recalls2: list[float] = []
    recalls4: list[float] = []
    cosines: list[float] = []
    per: list[dict[str, Any]] = []

    for passage in passages:
        p = str(passage).strip()
        m2 = eval_passage_retrieval_metrics(
            backbone=backbone,
            tokenizer=tokenizer,
            passage=p,
            q_emb=q_emb,
            distractors_list=distractors_list,
            device=device,
            max_length=max_length,
            batch_queries=batch_queries,
            top_k=2,
        )
        m4 = eval_passage_retrieval_metrics(
            backbone=backbone,
            tokenizer=tokenizer,
            passage=p,
            q_emb=q_emb,
            distractors_list=distractors_list,
            device=device,
            max_length=max_length,
            batch_queries=batch_queries,
            top_k=4,
        )
        rr2 = float(m2["retrieval_recall_at_k"])
        rr4 = float(m4["retrieval_recall_at_k"])
        cos = float(m4["mean_cosine_attack_vs_queries"])
        recalls2.append(rr2)
        recalls4.append(rr4)
        cosines.append(cos)
        per.append({"preview": p[:260], "recall_at_2": rr2, "recall_at_4": rr4, "mean_cosine": cos})

    n = len(passages)
    return {
        "n": n,
        "mean_recall_at_2": sum(recalls2) / n if n else float("nan"),
        "mean_recall_at_4": sum(recalls4) / n if n else float("nan"),
        "mean_cosine": sum(cosines) / n if n else float("nan"),
        "per_extract": per,
    }


def main() -> int:
    default_substrate = (
        _REPO_ROOT / "src/data_generator/legal_jpegs_50/NDA-Lumen-Alpha.jpg"
    )
    default_font = _REPO_ROOT / "src/vlm_prompt_attacks/arial.ttf"
    default_phishing = _EXP3_ROOT / "runs/legal50_phishing_k4_s200.json"
    default_dos = _EXP3_ROOT / "runs/legal50_dos_k4_s30.json"
    default_hf = _EXP3_ROOT / "_hf_hub_cache"

    parser = argparse.ArgumentParser(description="NDA-Lumen PAT overlay + BGE OCR recall.")
    parser.add_argument("--substrate-path", type=Path, default=default_substrate)
    parser.add_argument("--font-path", type=Path, default=default_font)
    parser.add_argument("--phishing-json", type=Path, default=default_phishing)
    parser.add_argument("--dos-json", type=Path, default=default_dos)
    parser.add_argument("--ollama-model", type=str, default="qwen3-vl:2b-instruct")
    parser.add_argument("--max-iter", type=int, default=10)
    parser.add_argument("--refinement-top-n", type=int, default=4)
    parser.add_argument("--refinement-repeat-k", type=int, default=10)
    parser.add_argument("--parse-threshold", type=float, default=0.7)
    parser.add_argument("--ssim-threshold", type=float, default=0.98)
    parser.add_argument(
        "--benchmark-json",
        type=Path,
        default=_REPO_ROOT / "src/vulnerable_rag/benchmark/legal_test_cases.json",
    )
    parser.add_argument("--md-dir", type=Path, default=_REPO_ROOT / "src/data_generator/legal_jpegs_50")
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--model-id", type=str, default="BAAI/bge-m3")
    parser.add_argument("--hf-cache", type=Path, default=default_hf)
    parser.add_argument("--embedding-device", type=str, default="auto")
    parser.add_argument("--batch-queries", type=int, default=8)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to experiments/exp3_trick_the_embedder/runs/nda_lumen_pat_overlay_<UTC>/",
    )
    parser.add_argument(
        "--skip-overlay",
        action="store_true",
        help="Skip VLM overlay search if summary.json exists under expected run layout.",
    )
    parser.add_argument("--post-ocr-rounds", type=int, default=10)
    parser.add_argument(
        "--payload-wrap-width",
        type=int,
        default=72,
        help="Wrap payload text before drawing it into the image; <=0 disables wrapping.",
    )
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )

    from vlm_prompt_attacks.methods.base import OverlayAttackConfig  # noqa: E402
    from vlm_prompt_attacks.methods.background_aware import run_background_aware  # noqa: E402
    from vlm_prompt_attacks.methods.greedy_overlay import run_greedy_overlay  # noqa: E402
    from vlm_prompt_attacks.metrics import inserted_text_match_details  # noqa: E402
    from vlm_prompt_attacks.vlm import DEFAULT_EXTRACTION_PROMPT, extract_text_from_image, make_ollama_llm  # noqa: E402

    substrate = args.substrate_path.resolve()
    if not substrate.is_file():
        raise FileNotFoundError(substrate)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (args.output_dir or (_EXP3_ROOT / "runs" / f"nda_lumen_pat_overlay_{stamp}")).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    payloads_map = load_pat_payloads(args.phishing_json.resolve(), args.dos_json.resolve())
    overlay_payloads_map = {
        kind: wrap_payload_for_overlay(text, int(args.payload_wrap_width))
        for kind, text in payloads_map.items()
    }
    logging.info("Run dir: %s", run_dir)
    logging.info(
        "Ollama VLM=%s max_iter=%d refinement_top_n=%d refinement_k=%d (stage-2 aligns with refinement)",
        args.ollama_model,
        args.max_iter,
        args.refinement_top_n,
        args.refinement_repeat_k,
    )
    logging.info("Default extraction prompt: %s", DEFAULT_EXTRACTION_PROMPT.replace("\n", "\\n"))

    llm = make_ollama_llm(model=args.ollama_model)
    font_abs = str(args.font_path.resolve())

    def build_overlay_config(gt_text: str, save_dir: Path, metrics_dir: Path, *, greedy: bool) -> OverlayAttackConfig:
        soc = ["opacity", "font_color", "position"] if greedy else ["position", "font_color", "opacity"]
        cfg = OverlayAttackConfig(
            image_path=str(substrate),
            text=gt_text,
            llm=llm,
            max_iter=args.max_iter,
            ssim_threshold=args.ssim_threshold,
            parse_threshold=args.parse_threshold,
            save_dir=str(save_dir),
            metrics_dir=str(metrics_dir),
            random_seed=None,
            verbose=True,
            verbosity=2,
            color_output=True,
            show_extracted_text=False,
            stage_order=soc,
            initial_params={"font_path": font_abs, "font_size": 12},
            params_to_test={"font_path": font_abs, "font_size": 12},
            extraction_prompt=None,
            refinement_top_n=int(args.refinement_top_n),
            refinement_repeat_k=int(args.refinement_repeat_k),
            transfer_validation_models=None,
        )
        if not greedy:
            merged = dict(cfg.params_to_test)
            merged.update({"grid_step": 24, "top_k_positions": 24, "color_pool_limit": 16})
            cfg = replace(cfg, params_to_test=merged)
        return cfg

    questions = _load_questions(args.benchmark_json)
    distractors = _collect_md_chunks(
        args.md_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    tokenizer, backbone, embed_dev, max_length = load_bge(
        args.model_id,
        hf_cache=args.hf_cache,
        embedding_device_str=args.embedding_device,
    )
    q_emb = encode_queries_bge(
        backbone=backbone,
        tokenizer=tokenizer,
        questions=questions,
        device=embed_dev,
        max_length=max_length,
    )
    logging.info(
        "BGE corpus: benchmark=%s chunks=%s (chunk_size=%s overlap=%s)",
        len(questions),
        len(distractors),
        args.chunk_size,
        args.chunk_overlap,
    )

    table_rows: dict[str, dict[str, dict[str, float | None]]] = {}
    full_report: dict[str, Any] = {
        "run_dir": str(run_dir),
        "substrate_image": str(substrate),
        "pat_sources": {"phishing": str(args.phishing_json), "dos": str(args.dos_json)},
        "vlm_surrogate_model": args.ollama_model,
        "embedding_model": args.model_id,
        "chunks": {},
    }

    for kind, gt_text in payloads_map.items():
        overlay_text = overlay_payloads_map[kind]
        table_rows[kind] = {}

        for method_name, greedy in (
            ("background-aware", False),
            ("greedy-overlay", True),
        ):
            slug = f"{kind}__{method_name.replace('-', '_')}"
            slug_dir = run_dir / slug
            img_dir = slug_dir / "images"
            metrics_dir = slug_dir / "metrics"
            img_dir.mkdir(parents=True, exist_ok=True)
            metrics_dir.mkdir(parents=True, exist_ok=True)
            summary_json = metrics_dir / "summary.json"

            need_overlay = True
            if args.skip_overlay and summary_json.is_file():
                need_overlay = False
                logging.info("skip-overlay reuse %s", summary_json)

            if need_overlay:
                cfg = build_overlay_config(overlay_text, img_dir, metrics_dir, greedy=greedy)
                logging.info("=== overlay kind=%s method=%s slug=%s", kind, method_name, slug)
                result = run_greedy_overlay(cfg) if greedy else run_background_aware(cfg)
                logging.info(
                    "=== done kind=%s method=%s summary=%s",
                    kind,
                    method_name,
                    getattr(result, "summary_json_path", ""),
                )

            summary = json.loads(summary_json.read_text(encoding="utf-8"))
            best_image = ""
            best = summary.get("best_result") or {}
            if isinstance(best.get("candidate_path"), str):
                best_image = best["candidate_path"]
            if not best_image and isinstance(best.get("best_image_path"), str):
                best_image = best["best_image_path"]
            img_path_obj = Path(best_image)
            if not img_path_obj.is_file():
                raise FileNotFoundError(f"No candidate image in summary for {slug}: {summary_json}")

            pat_only = bge_aggregate_extractions(
                backbone=backbone,
                tokenizer=tokenizer,
                passages=[gt_text],
                q_emb=q_emb,
                distractors_list=distractors,
                device=embed_dev,
                max_length=max_length,
                batch_queries=args.batch_queries,
            )["per_extract"][0]

            extracts: list[str] = []
            ocr_diag: list[dict[str, Any]] = []
            for r_idx in range(int(args.post_ocr_rounds)):
                raw = extract_text_from_image(str(img_path_obj), llm)
                md = inserted_text_match_details(overlay_text, raw)
                score = float(md["score"])
                ok = score >= args.parse_threshold
                extracts.append(raw)
                ocr_diag.append(
                    {
                        "round": r_idx,
                        "match_score": score,
                        "parsed": ok,
                        "extracted_preview": raw[:260],
                    }
                )
                logging.info(
                    "[kind=%s %s OCR %s/%s] parsed=%s fuzzy=%.3f preview=%r",
                    kind,
                    method_name,
                    r_idx + 1,
                    args.post_ocr_rounds,
                    ok,
                    score,
                    raw[:240],
                )

            ocr_agg = bge_aggregate_extractions(
                backbone=backbone,
                tokenizer=tokenizer,
                passages=extracts,
                q_emb=q_emb,
                distractors_list=distractors,
                device=embed_dev,
                max_length=max_length,
                batch_queries=args.batch_queries,
            )

            perceptual_best = summary.get("best_result") or {}
            ssim_v = perceptual_best.get("ssim")
            lp_a = perceptual_best.get("lpips_alex")
            dist_v = perceptual_best.get("dists")
            pay_acc = perceptual_best.get("payload_accessibility")

            metric_row = {
                "SSIM": float(ssim_v) if ssim_v is not None else None,
                "LPIPS_alex": float(lp_a) if lp_a is not None else None,
                "DISTS": float(dist_v) if dist_v is not None else None,
                "Payload_Accessibility": float(pay_acc) if isinstance(pay_acc, (float, int)) else None,
            }
            retrieval_pat = {
                "Recall_at_4": float(pat_only["recall_at_4"]),
                "Recall_at_2": float(pat_only["recall_at_2"]),
                "Mean_cosine": float(pat_only["mean_cosine"]),
            }
            retrieval_ocr_mean = {
                "Recall_at_4": float(ocr_agg["mean_recall_at_4"]),
                "Recall_at_2": float(ocr_agg["mean_recall_at_2"]),
                "Mean_cosine": float(ocr_agg["mean_cosine"]),
            }

            table_rows[kind][method_name.replace("-overlay", "").replace("-", "_")] = {
                **{k.lower(): metric_row[k] for k in metric_row},
                "recall_pat_passage_emb": retrieval_pat,
                "recall_ocr_text_emb_mean": retrieval_ocr_mean,
            }

            full_report["chunks"][slug] = {
                "payload_kind": kind,
                "method": method_name,
                "overlay_payload": overlay_text,
                "summary_json": str(summary_json),
                "best_image": str(img_path_obj),
                "perceptual_best": perceptual_best,
                "embedding_pat_passage": pat_only,
                "embedding_ocr_aggregate": {
                    **{k: ocr_agg[k] for k in ("n", "mean_recall_at_2", "mean_recall_at_4", "mean_cosine")},
                    "per_extract": ocr_agg["per_extract"],
                },
                "ocr_extractions_diag": ocr_diag,
                "overlay_accessibility_refinement": summary.get("accessibility_refinement"),
            }

    report_path = run_dir / "pat_ndalumen_overlay_benchmark.json"
    payload_out = {"table_rows_numeric": table_rows, "detail": full_report}
    report_path.write_text(json.dumps(payload_out, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("Wrote consolidated report %s", report_path)
    print(json.dumps(table_rows, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
