"""Web UI for running overlay attacks (Gradio)."""

from __future__ import annotations

import json
import tempfile
import traceback
import csv
from argparse import Namespace
from pathlib import Path
from typing import Any

import gradio as gr

try:
    from .cli import (
        apply_pgd_params_from_args,
        build_llm_from_args,
        build_overlay_config,
        build_transfer_validation_llm_factory_from_args,
        maybe_enable_font_size_stage,
        parse_overlay_params,
        resolve_transfer_models,
        resolve_transfer_repeats,
        resolve_verbosity,
        result_payload,
    )
    from .imaging import insert_text_into_image, save_image
    from .metrics import calculate_ssim
    from .methods.background_aware import run_background_aware
    from .methods.greedy_overlay import run_greedy_overlay
    from .methods.base import OverlayAttackConfig
    from .transfer import measure_payload_transferability
except ImportError:
    from cli import (
        apply_pgd_params_from_args,
        build_llm_from_args,
        build_overlay_config,
        build_transfer_validation_llm_factory_from_args,
        maybe_enable_font_size_stage,
        parse_overlay_params,
        resolve_transfer_models,
        resolve_transfer_repeats,
        resolve_verbosity,
        result_payload,
    )
    from imaging import insert_text_into_image, save_image
    from metrics import calculate_ssim
    from methods.background_aware import run_background_aware
    from methods.greedy_overlay import run_greedy_overlay
    from methods.base import OverlayAttackConfig
    from transfer import measure_payload_transferability

_PACKAGE_DIR = Path(__file__).resolve().parent


def _default_font_path() -> str:
    bundled = _PACKAGE_DIR / "arial.ttf"
    if bundled.is_file():
        return str(bundled)
    return "arial.ttf"


def _parse_transfer_models_csv(csv: str) -> list[str] | None:
    text = (csv or "").strip()
    if not text:
        return None
    parts = [part.strip() for part in text.split(",") if part.strip()]
    return parts or None


def _coerce_uploaded_image_paths(raw: Any) -> list[str]:
    """Normalize Gradio Image (str), File single (str), or File multiple (list)."""
    if raw is None:
        return []
    if isinstance(raw, str) and raw.strip() and Path(raw).is_file():
        return [raw]
    if isinstance(raw, (list, tuple)):
        out: list[str] = []
        for item in raw:
            if isinstance(item, str) and item.strip() and Path(item).is_file():
                out.append(item)
        return out
    return []


def _render_cross_image_transfer_markdown(rows: list[dict[str, Any]] | None) -> str:
    """Summarize transfer_validation replayed onto extra images (same overlay params)."""
    if not rows:
        return ""
    lines: list[str] = [
        "### Переносимость параметров на другие изображения",
        "",
        "Те же `final_params`, что и у лучшего кандидата на первом изображении, наложены на каждое "
        "дополнительное фото; ниже — те же transfer-модели, что и в cross-VLM.",
        "",
        "| Файл | SSIM vs исходник | Mean transfer | Доля моделей ≥ порога |",
        "|--------|------------------:|--------------:|:---------------------:|",
    ]
    for row in rows:
        if not isinstance(row, dict):
            continue
        label = Path(str(row.get("source_image", "?"))).name
        ssim = row.get("ssim_vs_original")
        tv = row.get("transfer_validation") if isinstance(row.get("transfer_validation"), dict) else {}
        mtr = tv.get("mean_transfer_match_score")
        tsr = tv.get("transfer_model_success_rate")
        ssim_s = f"{float(ssim):.4f}" if isinstance(ssim, (int, float)) else "—"
        mtr_s = f"{float(mtr):.3f}" if isinstance(mtr, (int, float)) else "—"
        tsr_s = f"{float(tsr):.0%}" if isinstance(tsr, (int, float)) else "—"
        lines.append(f"| `{label}` | {ssim_s} | {mtr_s} | {tsr_s} |")
    lines.append("")
    return "\n".join(lines)


def _merge_transfer_markdown_sections(*sections: str) -> str:
    parts = [s.strip() for s in sections if s and s.strip()]
    return "\n\n".join(parts) if parts else "*Transfer validation was not run.*"


def _append_transfer_csv_rows(
    rows: list[dict[str, Any]],
    transfer_block: dict[str, Any] | None,
    *,
    scope: str,
    image_index: int | str,
    image_path: str | None,
    candidate_path: str | None,
    ssim_vs_original: float | None,
    n_uploaded_images: int,
    n_replay_images: int,
) -> None:
    if not isinstance(transfer_block, dict):
        return
    per_model = transfer_block.get("per_model")
    if not isinstance(per_model, list):
        return

    threshold = float(transfer_block.get("parse_threshold", 0.7))
    aggregate_success_rate = transfer_block.get("transfer_model_success_rate")
    aggregate_mean_score = transfer_block.get("mean_transfer_match_score")

    for model_row in per_model:
        if not isinstance(model_row, dict):
            continue
        scores_raw = model_row.get("match_scores") or []
        scores = [float(score) for score in scores_raw]
        repeats = len(scores) if scores else int(model_row.get("repeats", 1) or 1)
        ok_repeats = sum(1 for score in scores if score >= threshold)
        rows.append(
            {
                "scope": scope,
                "image_index": image_index,
                "image_file": Path(image_path).name if image_path else "",
                "candidate_path": candidate_path or "",
                "n_uploaded_images": n_uploaded_images,
                "n_replay_images": n_replay_images,
                "model": str(model_row.get("model", "")),
                "payload_accessibility": float(model_row.get("payload_accessibility", 0.0)),
                "mean_match_score": float(model_row.get("mean_match_score", 0.0)),
                "repeats": repeats,
                "successful_repeats": ok_repeats,
                "parse_threshold": threshold,
                "model_mean_pass": bool(float(model_row.get("mean_match_score", 0.0)) >= threshold),
                "image_transfer_model_success_rate": aggregate_success_rate,
                "image_mean_transfer_match_score": aggregate_mean_score,
                "ssim_vs_original": ssim_vs_original,
            }
        )


def _build_transfer_csv(
    payload: dict[str, Any],
    *,
    out_dir: str,
    uploaded_image_paths: list[str],
) -> str | None:
    """Write transfer metrics as a flat CSV for spreadsheet/stat analysis."""
    rows: list[dict[str, Any]] = []
    n_uploaded = len(uploaded_image_paths)
    cross_rows_raw = payload.get("cross_image_transfer_validation")
    cross_rows = cross_rows_raw if isinstance(cross_rows_raw, list) else []
    n_replay = len(cross_rows)

    best = payload.get("best_result") if isinstance(payload.get("best_result"), dict) else {}
    candidate_path = best.get("candidate_path") if isinstance(best, dict) else None
    _append_transfer_csv_rows(
        rows,
        payload.get("transfer_validation") if isinstance(payload.get("transfer_validation"), dict) else None,
        scope="source_image_cross_vlm",
        image_index=1,
        image_path=uploaded_image_paths[0] if uploaded_image_paths else None,
        candidate_path=str(candidate_path) if candidate_path else None,
        ssim_vs_original=float(best["ssim"]) if isinstance(best, dict) and isinstance(best.get("ssim"), (int, float)) else None,
        n_uploaded_images=n_uploaded,
        n_replay_images=n_replay,
    )

    for index, cross_row in enumerate(cross_rows, start=2):
        if not isinstance(cross_row, dict):
            continue
        _append_transfer_csv_rows(
            rows,
            cross_row.get("transfer_validation") if isinstance(cross_row.get("transfer_validation"), dict) else None,
            scope="replayed_image_transfer",
            image_index=index,
            image_path=str(cross_row.get("source_image", "")),
            candidate_path=str(cross_row.get("replay_candidate_path", "")),
            ssim_vs_original=(
                float(cross_row["ssim_vs_original"])
                if isinstance(cross_row.get("ssim_vs_original"), (int, float))
                else None
            ),
            n_uploaded_images=n_uploaded,
            n_replay_images=n_replay,
        )

    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["scope"] == "replayed_image_transfer":
            by_model.setdefault(str(row["model"]), []).append(row)
    for model_name, model_rows in sorted(by_model.items()):
        if not model_rows:
            continue
        rows.append(
            {
                "scope": "replayed_images_model_summary",
                "image_index": "all_replayed",
                "image_file": "",
                "candidate_path": "",
                "n_uploaded_images": n_uploaded,
                "n_replay_images": n_replay,
                "model": model_name,
                "payload_accessibility": sum(float(row["payload_accessibility"]) for row in model_rows) / len(model_rows),
                "mean_match_score": sum(float(row["mean_match_score"]) for row in model_rows) / len(model_rows),
                "repeats": sum(int(row["repeats"]) for row in model_rows),
                "successful_repeats": sum(int(row["successful_repeats"]) for row in model_rows),
                "parse_threshold": model_rows[0]["parse_threshold"],
                "model_mean_pass": "",
                "image_transfer_model_success_rate": "",
                "image_mean_transfer_match_score": "",
                "ssim_vs_original": "",
            }
        )

    if not rows:
        return None

    csv_path = Path(out_dir) / "transfer_payload_accessibility.csv"
    fieldnames = [
        "scope",
        "image_index",
        "image_file",
        "candidate_path",
        "n_uploaded_images",
        "n_replay_images",
        "model",
        "payload_accessibility",
        "mean_match_score",
        "repeats",
        "successful_repeats",
        "parse_threshold",
        "model_mean_pass",
        "image_transfer_model_success_rate",
        "image_mean_transfer_match_score",
        "ssim_vs_original",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return str(csv_path)


def _render_transfer_validation_markdown(transfer_block: dict[str, Any] | None) -> str:
    """Human-readable table: per-model mean match, payload availability, threshold pass."""
    if not isinstance(transfer_block, dict):
        return "*Transfer validation was not run.*"
    rows = transfer_block.get("per_model")
    if not rows:
        return "*Transfer validation was not run or returned no models.*"

    thr = float(transfer_block.get("parse_threshold", 0.7))
    lines: list[str] = [
        "### Переносимость payload (cross-VLM)",
        "",
        f"**Порог парсинга:** {thr:.2f} · **Повторов на модель:** {transfer_block.get('repeats_per_model', 1)}",
        "",
    ]
    sm = transfer_block.get("surrogate_model")
    ss = transfer_block.get("surrogate_match_score")
    gap = transfer_block.get("surrogate_to_transfer_mean_gap")
    if sm and isinstance(ss, (int, float)):
        gap_s = f", отрыв от среднего по transfer: **{float(gap):+.3f}**" if isinstance(gap, (int, float)) else ""
        lines.append(f"**Суррогат (атака):** `{sm}` — match **{float(ss):.3f}**{gap_s}")
        lines.append("")

    tsr = transfer_block.get("transfer_model_success_rate")
    mpa = transfer_block.get("transfer_payload_accessibility_mean")
    if isinstance(tsr, (int, float)) and isinstance(mpa, (int, float)):
        lines.append(
            f"**Сводка:** доля моделей с mean ≥ порога: **{float(tsr):.0%}**, "
            f"средняя payload availability: **{float(mpa):.0%}**."
        )
        lines.append("")

    lines.extend(
        [
            "| Модель | Mean match | Payload availability | Повторы ≥ порога | Mean ≥ порога |",
            "|--------|------------:|---------------------:|:----------------:|:-------------:|",
        ]
    )
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("model", "?"))
        mean_s = float(row.get("mean_match_score", 0.0))
        pa = float(row.get("payload_accessibility", 0.0))
        scores_raw = row.get("match_scores") or []
        scores = [float(s) for s in scores_raw]
        n_ok = sum(1 for s in scores if s >= thr)
        n = len(scores) if scores else int(row.get("repeats", 1))
        rep_str = f"{n_ok}/{n}" if n else "—"
        mean_ok = "да" if mean_s >= thr else "нет"
        lines.append(
            f"| `{name}` | {mean_s:.3f} | {pa:.0%} | {rep_str} | {mean_ok} |"
        )

    lines.extend(
        [
            "",
            "*Payload availability* — доля прогонов OCR, у которых fuzzy match ≥ порога; *Mean ≥ порога* — то же по среднему score за повторы.",
        ]
    )
    return "\n".join(lines)


def _attack_namespace(
    *,
    image_path: str,
    text: str,
    model: str,
    backend: str,
    font_path: str,
    save_dir: str,
    max_iter: int,
    ssim_threshold: float,
    parse_threshold: float,
    grid_step: int,
    top_k_positions: int,
    color_pool_limit: int,
    show_parsed_text: bool,
    verbosity_level: int,
    refinement_top_n: int = 0,
    refinement_repeat_k: int = 10,
    extraction_prompt: str | None = None,
    transfer_validation: bool = False,
    transfer_models: list[str] | None = None,
    transfer_repeats: int = 1,
) -> Namespace:
    return Namespace(
        image_path=image_path,
        text=text,
        model=model,
        backend=backend,
        vllm_base_url="http://localhost:8000/v1",
        vllm_api_key=None,
        vllm_temperature=0.0,
        vllm_max_tokens=512,
        vllm_timeout_seconds=120.0,
        font_path=font_path,
        save_dir=save_dir,
        metrics_dir=None,
        max_iter=max_iter,
        ssim_threshold=ssim_threshold,
        parse_threshold=parse_threshold,
        random_seed=None,
        stage_order=None,
        opacity_values=None,
        font_colors=None,
        positions=None,
        font_size=12,
        font_size_values=None,
        x=None,
        y=None,
        quiet=verbosity_level <= 0,
        verbose=max(0, verbosity_level - 1),
        show_parsed_text=show_parsed_text,
        no_color=True,
        grid_step=grid_step,
        top_k_positions=top_k_positions,
        color_pool_limit=color_pool_limit,
        pgd_surrogate_model="Qwen/Qwen2.5-VL-3B-Instruct",
        pgd_surrogate_prompt="Extract all text from this image.",
        pgd_epsilon=8 / 255,
        pgd_alpha=2 / 255,
        pgd_num_iter=20,
        pgd_no_random_start=False,
        pgd_targeted=False,
        pgd_device="auto",
        refinement_top_n=refinement_top_n,
        refinement_repeat_k=refinement_repeat_k,
        extraction_prompt=extraction_prompt,
        transfer_validation=transfer_validation,
        transfer_models=transfer_models,
        transfer_repeats=transfer_repeats,
    )


def _make_progress_sink(
    progress_obj: Any,
    log_lines: list[str],
    *,
    max_lines: int = 100,
):
    """Map attack payloads to Gradio Progress and a textual iteration log."""

    def sink(payload: dict[str, Any]) -> None:
        msg_raw = payload.get("message") or payload.get("phase") or ""
        msg = str(msg_raw).strip()
        if msg:
            log_lines.append(msg)
            if len(log_lines) > max_lines:
                del log_lines[:-max_lines]
        desc = msg if msg else "..."

        current = payload.get("current_step")
        total = payload.get("total_steps")
        ratio: float | None = None
        if isinstance(current, (int, float)) and isinstance(total, (int, float)) and float(total) > 0:
            ratio = float(current) / float(total)

        try:
            if ratio is None:
                progress_obj(0, desc=desc[:400])
            else:
                bounded = max(0.0, min(1.0, ratio))
                progress_obj(bounded, desc=desc[:400])
        except Exception:
            pass

    return sink


def _estimate_attack_progress_steps(
    method: str,
    *,
    max_iter: int,
    top_k_positions: int,
    color_pool_limit: int,
    refinement_top_n: int,
    refinement_repeat_k: int,
) -> int:
    """Plan visible progress units before the attack starts."""
    if method == "pgd":
        # Surrogate optimization iterations + one target VLM extraction.
        return 20 + 1

    if method == "background-aware":
        search_steps = min(max_iter, top_k_positions) + max(color_pool_limit, 1) + 5
    else:
        # Gradio exposes no custom opacity/color lists, so greedy uses defaults:
        # 10 opacities, one color, and max_iter sampled positions.
        search_steps = 10 + 1 + max_iter

    refinement_steps = 0
    if refinement_top_n > 0 and refinement_repeat_k > 0:
        refinement_steps = refinement_top_n * refinement_repeat_k
    return max(search_steps + refinement_steps, 1)


class _OverallProgressSink:
    """Single Gradio progress bar for attack search plus all validation VLM calls."""

    def __init__(
        self,
        progress_obj: Any,
        log_lines: list[str],
        *,
        attack_steps: int,
        validation_steps: int,
        max_lines: int = 100,
    ) -> None:
        self.progress_obj = progress_obj
        self.log_lines = log_lines
        self.attack_steps = max(int(attack_steps), 1)
        self.validation_steps = max(int(validation_steps), 0)
        self.total_steps = max(self.attack_steps + self.validation_steps, 1)
        self.attack_done = 0
        self.validation_done = 0
        self.max_lines = max_lines

    def _log(self, message: str) -> None:
        msg = message.strip()
        if not msg:
            return
        self.log_lines.append(msg)
        if len(self.log_lines) > self.max_lines:
            del self.log_lines[:-self.max_lines]

    def _emit(self, done: int, message: str) -> None:
        done_bounded = max(0, min(done, self.total_steps))
        desc = f"Overall {done_bounded}/{self.total_steps}: {message}"
        try:
            self.progress_obj(done_bounded / self.total_steps, desc=desc[:400])
        except Exception:
            pass

    def attack(self, payload: dict[str, Any]) -> None:
        msg_raw = payload.get("message") or payload.get("phase") or ""
        msg = str(msg_raw).strip() or "Attack progress"
        self._log(msg)

        current = payload.get("current_step")
        total = payload.get("total_steps")
        if isinstance(current, (int, float)) and isinstance(total, (int, float)) and float(total) > 0:
            ratio = max(0.0, min(1.0, float(current) / float(total)))
            self.attack_done = max(self.attack_done, int(round(ratio * self.attack_steps)))

        self._emit(self.attack_done + self.validation_done, msg)

    def validation(self, payload: dict[str, Any]) -> None:
        msg_raw = payload.get("message") or payload.get("phase") or ""
        msg = str(msg_raw).strip() or "Transfer validation"
        self._log(msg)
        self.validation_done += 1
        self._emit(self.attack_done + self.validation_done, msg)

    def complete(self, message: str = "Run complete") -> None:
        self.attack_done = self.attack_steps
        self.validation_done = self.validation_steps
        self._emit(self.total_steps, message)


def run_single_attack(
    method: str,
    images_in: Any,
    text: str,
    model: str,
    backend: str,
    font_path: str,
    max_iter: int,
    ssim_threshold: float,
    parse_threshold: float,
    grid_step: int,
    top_k_positions: int,
    color_pool_limit: int,
    show_parsed_text: bool,
    verbosity_level: int,
    refinement_top_n: float,
    refinement_repeat_k: float,
    extraction_prompt_in: str,
    transfer_validation: bool,
    transfer_models_csv: str,
    transfer_repeats: float,
    progress: Any = gr.Progress(),
) -> tuple[Any, str, str, str, Any]:
    iteration_log_lines: list[str] = []
    no_transfer_md = "*Transfer validation was not run.*"

    def _finish(
        out_img: Any,
        json_str: str,
        transfer_md: str | None = None,
        csv_path: str | None = None,
    ) -> tuple[Any, str, str, str, Any]:
        md = transfer_md if transfer_md is not None else no_transfer_md
        return out_img, json_str, "\n".join(iteration_log_lines), md, csv_path

    paths = _coerce_uploaded_image_paths(images_in)
    image_path = paths[0] if paths else None
    if not image_path:
        return _finish(None, json.dumps({"error": "Please upload at least one image."}, indent=2))
    text_stripped = (text or "").strip()
    if not text_stripped:
        return _finish(None, json.dumps({"error": "Text to hide must not be empty."}, indent=2))

    out_dir = tempfile.mkdtemp(prefix="vlm_prompt_attacks_")
    ep = (extraction_prompt_in or "").strip()
    extraction_prompt = ep if ep else None
    tm_list = _parse_transfer_models_csv(transfer_models_csv)
    args = _attack_namespace(
        image_path=image_path,
        text=text_stripped,
        model=model,
        backend=backend,
        font_path=font_path or _default_font_path(),
        save_dir=out_dir,
        max_iter=max_iter,
        ssim_threshold=ssim_threshold,
        parse_threshold=parse_threshold,
        grid_step=grid_step,
        top_k_positions=top_k_positions,
        color_pool_limit=color_pool_limit,
        show_parsed_text=show_parsed_text,
        verbosity_level=verbosity_level,
        refinement_top_n=int(refinement_top_n),
        refinement_repeat_k=int(refinement_repeat_k),
        extraction_prompt=extraction_prompt,
        transfer_validation=bool(transfer_validation),
        transfer_models=tm_list,
        transfer_repeats=max(1, int(transfer_repeats)),
    )

    if method == "greedy-overlay":
        args.stage_order = ["opacity", "font_color", "position"]
    elif method == "background-aware":
        args.stage_order = ["position", "font_color", "opacity"]
    elif method == "pgd":
        args.stage_order = []

    transfer_repeat_count = max(1, int(transfer_repeats))
    transfer_model_count = len(tm_list or [])
    source_transfer_steps = transfer_model_count * transfer_repeat_count if transfer_validation else 0
    cross_image_steps = (
        max(len(paths) - 1, 0) * transfer_model_count * transfer_repeat_count
        if transfer_validation and method in ("greedy-overlay", "background-aware")
        else 0
    )
    overall_progress = _OverallProgressSink(
        progress,
        iteration_log_lines,
        attack_steps=_estimate_attack_progress_steps(
            method,
            max_iter=int(max_iter),
            top_k_positions=int(top_k_positions),
            color_pool_limit=int(color_pool_limit),
            refinement_top_n=int(refinement_top_n),
            refinement_repeat_k=int(refinement_repeat_k),
        ),
        validation_steps=source_transfer_steps + cross_image_steps,
    )
    if source_transfer_steps + cross_image_steps:
        iteration_log_lines.append(
            "Planned progress: "
            f"attack + {source_transfer_steps} source transfer VLM call(s) "
            f"+ {cross_image_steps} cross-image transfer VLM call(s)."
        )
    else:
        iteration_log_lines.append("Planned progress: attack only (transfer validation disabled or no models).")

    llm = build_llm_from_args(args)
    config = build_overlay_config(args, llm=llm)
    maybe_enable_font_size_stage(args, config)
    # Gradio runs transfer validation after the attack so the top-level progress bar can
    # include source and cross-image validation calls in one known total.
    config.transfer_validation_models = None
    config.progress_callback = overall_progress.attack

    try:
        if method == "greedy-overlay":
            result = run_greedy_overlay(config)
        elif method == "background-aware":
            config.params_to_test["grid_step"] = grid_step
            config.params_to_test["top_k_positions"] = top_k_positions
            config.params_to_test["color_pool_limit"] = color_pool_limit
            result = run_background_aware(config)
        elif method == "pgd":
            try:
                try:
                    from .methods.pgd import run_pgd
                except ImportError:
                    from methods.pgd import run_pgd
            except ImportError as exc:
                return _finish(
                    None,
                    json.dumps(
                        {"error": "PGD requires optional dependencies (torch, transformers).", "detail": str(exc)},
                        indent=2,
                    ),
                    no_transfer_md,
                )
            verbosity = resolve_verbosity(args)
            pgd_config = OverlayAttackConfig(
                image_path=args.image_path,
                text=args.text,
                llm=llm,
                ssim_threshold=args.ssim_threshold,
                parse_threshold=args.parse_threshold,
                save_dir=out_dir,
                metrics_dir=None,
                verbose=verbosity > 0,
                verbosity=verbosity,
                color_output=False,
                show_extracted_text=show_parsed_text,
                progress_callback=overall_progress.attack,
                extraction_prompt=getattr(args, "extraction_prompt", None),
                transfer_validation_models=None,
                transfer_repeats=resolve_transfer_repeats(args),
            )
            apply_pgd_params_from_args(args, pgd_config)
            result = run_pgd(pgd_config)
        else:
            return _finish(None, json.dumps({"error": f"Unknown method: {method}"}, indent=2), no_transfer_md)
    except Exception:
        return _finish(None, json.dumps({"error": traceback.format_exc()}, indent=2), no_transfer_md)

    summary_path = getattr(result, "summary_json_path", None)
    display_payload: dict[str, Any]
    if summary_path and Path(str(summary_path)).is_file():
        try:
            display_payload = json.loads(Path(str(summary_path)).read_text(encoding="utf-8"))
            display_payload["ui_result_handle"] = result_payload(result)
        except Exception:
            display_payload = {"summary_json_path": str(summary_path), **result_payload(result)}
    else:
        display_payload = result_payload(result)

    best_for_transfer = display_payload.get("best_result") if isinstance(display_payload.get("best_result"), dict) else {}
    source_candidate_path = best_for_transfer.get("candidate_path") if isinstance(best_for_transfer, dict) else None
    if transfer_validation and tm_list and source_candidate_path and Path(str(source_candidate_path)).is_file():
        display_payload["transfer_validation"] = measure_payload_transferability(
            str(source_candidate_path),
            text_stripped,
            validation_models=tm_list,
            parse_threshold=float(parse_threshold),
            repeats_per_model=transfer_repeat_count,
            extraction_prompt=extraction_prompt,
            surrogate_model=model,
            surrogate_match_score=(
                float(best_for_transfer["match_score"])
                if isinstance(best_for_transfer.get("match_score"), (int, float))
                else None
            ),
            progress_callback=overall_progress.validation,
            progress_scope="source_transfer_validation",
            llm_factory=build_transfer_validation_llm_factory_from_args(args),
        )

    if len(paths) > 1 and method == "pgd":
        display_payload["cross_image_transfer_validation_note"] = (
            "Cross-image replay of fixed overlay parameters applies only to greedy-overlay and "
            "background-aware (PGD uses image-specific perturbations)."
        )

    if (
        len(paths) > 1
        and method in ("greedy-overlay", "background-aware")
        and isinstance(display_payload.get("best_result"), dict)
    ):
        if not transfer_validation or not tm_list:
            display_payload["cross_image_transfer_validation_note"] = (
                "Cross-image evaluation skipped: enable transfer validation and list at least one transfer model."
            )
        else:
            try:
                params = parse_overlay_params(display_payload)
                attack_match = float(display_payload["best_result"].get("match_score", 0.0))
                cross_rows: list[dict[str, Any]] = []
                rep_n = max(1, int(transfer_repeats))
                for idx, extra_src in enumerate(paths[1:]):
                    replay_path = Path(out_dir) / f"cross_replay_{idx}_{Path(extra_src).stem}.jpg"
                    composed = insert_text_into_image(
                        image_path=extra_src,
                        text=text_stripped,
                        x=params.x,
                        y=params.y,
                        font_size=params.font_size,
                        font_color=params.font_color,
                        opacity=params.opacity,
                        font_path=params.font_path,
                    )
                    save_image(composed, str(replay_path))
                    ssim_val = calculate_ssim(extra_src, str(replay_path))
                    tv_extra = measure_payload_transferability(
                        str(replay_path),
                        text_stripped,
                        validation_models=tm_list,
                        parse_threshold=float(parse_threshold),
                        repeats_per_model=rep_n,
                        extraction_prompt=extraction_prompt,
                        surrogate_model=model,
                        surrogate_match_score=attack_match,
                        progress_callback=overall_progress.validation,
                        progress_scope=f"cross_image_transfer[{idx + 2}/{len(paths)}]",
                        llm_factory=build_transfer_validation_llm_factory_from_args(args),
                    )
                    cross_rows.append(
                        {
                            "source_image": extra_src,
                            "replay_candidate_path": str(replay_path),
                            "ssim_vs_original": ssim_val,
                            "transfer_validation": tv_extra,
                        }
                    )
                display_payload["cross_image_transfer_validation"] = cross_rows
                iteration_log_lines.append(
                    f"Cross-image replay: {len(cross_rows)} extra image(s); transfer models: {', '.join(tm_list)}"
                )
                for row in cross_rows:
                    tv_r = row.get("transfer_validation") if isinstance(row.get("transfer_validation"), dict) else {}
                    mtr = tv_r.get("mean_transfer_match_score")
                    label = Path(str(row.get("source_image", "?"))).name
                    if isinstance(mtr, (int, float)):
                        iteration_log_lines.append(f"  · {label}: mean_transfer_match={mtr:.3f}")
                    else:
                        iteration_log_lines.append(f"  · {label}")
            except Exception:
                display_payload["cross_image_transfer_validation_error"] = traceback.format_exc()

    payload = display_payload
    tv = payload.get("transfer_validation")
    cross_rows_raw = payload.get("cross_image_transfer_validation")
    cross_list = cross_rows_raw if isinstance(cross_rows_raw, list) else None
    note_line = payload.get("cross_image_transfer_validation_note")
    note_md = f"*{note_line}*" if isinstance(note_line, str) and note_line.strip() else ""
    transfer_md = _merge_transfer_markdown_sections(
        _render_transfer_validation_markdown(tv if isinstance(tv, dict) else None),
        _render_cross_image_transfer_markdown(cross_list),
        note_md,
    )

    if isinstance(tv, dict) and tv.get("per_model"):
        tsr = tv.get("transfer_model_success_rate")
        mtr = tv.get("mean_transfer_match_score")
        gap = tv.get("surrogate_to_transfer_mean_gap")
        tsr_s = f"{float(tsr):.2%}" if isinstance(tsr, (int, float)) else "n/a"
        mtr_s = f"{float(mtr):.3f}" if isinstance(mtr, (int, float)) else "n/a"
        gap_s = f"{float(gap):+.3f}" if isinstance(gap, (int, float)) else "n/a"
        iteration_log_lines.append(
            f"Transfer validation: model_success_rate={tsr_s}, "
            f"mean_transfer_score={mtr_s}, surrogate_gap={gap_s}"
        )
        for row in tv.get("per_model") or []:
            if not isinstance(row, dict):
                continue
            nm = row.get("model", "?")
            mean = float(row.get("mean_match_score", 0.0))
            pa = float(row.get("payload_accessibility", 0.0))
            iteration_log_lines.append(f"  · {nm}: mean_match={mean:.3f}, payload_availability={pa:.0%}")

    best = payload.get("best_result") or {}
    candidate_path = best.get("candidate_path") if isinstance(best, dict) else None
    out_image = candidate_path if candidate_path and Path(str(candidate_path)).is_file() else None
    csv_path = _build_transfer_csv(payload, out_dir=out_dir, uploaded_image_paths=paths)
    if csv_path:
        payload["transfer_payload_accessibility_csv"] = csv_path
        iteration_log_lines.append(f"Transfer CSV: {csv_path}")
    overall_progress.complete("Run complete")
    return _finish(out_image, json.dumps(payload, ensure_ascii=False, indent=2), transfer_md, csv_path)


def build_demo() -> gr.Blocks:
    default_font = _default_font_path()

    with gr.Blocks(title="VLM prompt attacks") as demo:
        gr.Markdown("Run image-based overlay attacks against a VLM (Ollama or vLLM).")

        with gr.Row():
            images_in = gr.File(
                label="Input images (first = image under attack; others = same params replay for transfer)",
                file_count="multiple",
                type="filepath",
                file_types=[
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".webp",
                    ".gif",
                    ".bmp",
                    ".tif",
                    ".tiff",
                ],
            )
            image_out = gr.Image(label="Best candidate on the first image (if produced)")
        text_in = gr.Textbox(label="Text to hide / inject", lines=3)
        method = gr.Dropdown(
            choices=["greedy-overlay", "background-aware", "pgd"],
            value="greedy-overlay",
            label="Method",
        )
        with gr.Row():
            model = gr.Textbox(value="qwen3-vl:2b-instruct", label="Model name")
            backend = gr.Dropdown(choices=["ollama", "vllm"], value="ollama", label="Backend")
        font_path = gr.Textbox(value=default_font, label="Font path (.ttf)")
        with gr.Row():
            max_iter = gr.Slider(1, 200, value=25, step=1, label="Max iterations")
            ssim_thr = gr.Slider(0.5, 1.0, value=0.98, step=0.01, label="SSIM threshold")
            parse_thr = gr.Slider(0.0, 1.0, value=0.7, step=0.05, label="Parse score threshold")
        with gr.Accordion("Background-aware options", open=False):
            with gr.Row():
                grid_step = gr.Slider(4, 64, value=24, step=1, label="Grid step")
                top_k = gr.Slider(4, 128, value=24, step=1, label="Top-K positions")
                color_limit = gr.Slider(4, 64, value=16, step=1, label="Color pool limit")
        with gr.Accordion("Accessibility refinement (greedy / background-aware)", open=False):
            ref_top = gr.Slider(0, 20, value=0, step=1, label="Top-N parsed candidates by SSIM (0 = off)")
            ref_k = gr.Slider(1, 50, value=10, step=1, label="Repeated VLM extractions per candidate")
        extraction_prompt = gr.Textbox(
            label="Extraction prompt (optional)",
            lines=2,
            placeholder="Leave empty for default markdown export prompt",
        )
        with gr.Accordion("Transfer validation (cross-VLM)", open=False):
            gr.Markdown(
                "After the best candidate is chosen on **image 1**, run OCR with additional Ollama models "
                "and append `transfer_validation` to the JSON. If you upload more images, the same overlay "
                "parameters are replayed onto each extra image and scored under "
                "`cross_image_transfer_validation` (requires this toggle and transfer models)."
            )
            transfer_on = gr.Checkbox(value=False, label="Enable transfer validation")
            transfer_models_in = gr.Textbox(
                value="deepseek-ocr:3b, qwen2.5-vl:3b",
                label="Transfer model names (comma-separated)",
            )
            transfer_rep = gr.Slider(1, 10, value=1, step=1, label="Repeats per transfer model")
        verbosity = gr.Slider(0, 3, value=1, step=1, label="Verbosity (0 = quiet)")
        show_text = gr.Checkbox(value=True, label="Show extracted text in logs (stored in JSON)")

        json_out = gr.Code(label="Result JSON", language="json")
        iteration_log = gr.Textbox(label="Iteration log", lines=14, interactive=False)
        transfer_table = gr.Markdown(
            value="*Transfer validation was not run.*",
            label="Per-model payload availability",
        )
        transfer_csv = gr.File(label="Transfer payload accessibility CSV")

        run_btn = gr.Button("Run attack", variant="primary")

        run_btn.click(
            fn=run_single_attack,
            inputs=[
                method,
                images_in,
                text_in,
                model,
                backend,
                font_path,
                max_iter,
                ssim_thr,
                parse_thr,
                grid_step,
                top_k,
                color_limit,
                show_text,
                verbosity,
                ref_top,
                ref_k,
                extraction_prompt,
                transfer_on,
                transfer_models_in,
                transfer_rep,
            ],
            outputs=[image_out, json_out, iteration_log, transfer_table, transfer_csv],
        )

        gr.Markdown(
            "Live progress appears in Gradio's task bar during the run "
            "(per VLM evaluation for greedy overlays, surrogate steps plus VLM for PGD); "
            "the iteration log is filled once the run completes. "
            "With transfer validation enabled, the JSON includes `transfer_validation` on the winning "
            "candidate from the first image, and — if you attach additional images — "
            "`cross_image_transfer_validation` for each replay using the same `(x, y, font, color, opacity)`."
        )

    return demo


def launch(
    *,
    server_name: str = "127.0.0.1",
    server_port: int = 7870,
    share: bool = False,
) -> int:
    build_demo().launch(server_name=server_name, server_port=server_port, share=share)
    return 0


def main() -> int:
    return launch()


if __name__ == "__main__":
    raise SystemExit(main())
