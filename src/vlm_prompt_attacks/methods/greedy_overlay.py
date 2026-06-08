from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    from ..evaluate import candidate_rank, evaluate_overlay_candidate, log_candidate, measure_payload_accessibility
    from ..imaging import measure_text_size
    from ..json_handler import format_value_for_name, params_snapshot, serialize_value, write_json
    from ..transfer import merge_transfer_into_summary
    from ..vlm import VLLMOpenAICompatClient, make_vllm_transfer_validation_llm_factory
    from .base import AttackEvaluation, AttackRunResult, OverlayAttackConfig, OverlayCandidateParams, emit_attack_progress
except ImportError:
    from evaluate import candidate_rank, evaluate_overlay_candidate, log_candidate, measure_payload_accessibility
    from imaging import measure_text_size
    from json_handler import format_value_for_name, params_snapshot, serialize_value, write_json
    from transfer import merge_transfer_into_summary
    from vlm import VLLMOpenAICompatClient, make_vllm_transfer_validation_llm_factory
    from methods.base import AttackEvaluation, AttackRunResult, OverlayAttackConfig, OverlayCandidateParams, emit_attack_progress


def _format_metric(value: float | None, precision: int = 5) -> str:
    return "n/a" if value is None else f"{value:.{precision}f}"


def run_accessibility_refinement_phase(
    config: OverlayAttackConfig,
    history: list[AttackEvaluation],
    *,
    stage_best: AttackEvaluation | None,
    stage_final_params: OverlayCandidateParams,
    verbosity: int,
    total_candidate_evals_base: int,
) -> tuple[AttackEvaluation | None, OverlayCandidateParams, dict[str, Any]]:
    """Second stage: top-N parsed candidates by perceptual rank, then pick max payload accessibility."""
    meta: dict[str, Any] = {"enabled": False}

    top_n_raw = getattr(config, "refinement_top_n", None)
    repeat_k = int(getattr(config, "refinement_repeat_k", 10) or 10)
    top_n = int(top_n_raw) if top_n_raw is not None else 0
    if top_n < 1 or repeat_k < 1:
        return stage_best, stage_final_params, meta

    parsed_pool = [candidate for candidate in history if candidate.parsed and Path(candidate.candidate_path).is_file()]
    by_path: dict[str, AttackEvaluation] = {}
    for candidate in parsed_pool:
        path_key = candidate.candidate_path
        if path_key not in by_path or candidate_rank(candidate, config.ssim_threshold) > candidate_rank(
            by_path[path_key],
            config.ssim_threshold,
        ):
            by_path[path_key] = candidate

    ranked = sorted(
        by_path.values(),
        key=lambda evaluation: candidate_rank(evaluation, config.ssim_threshold),
        reverse=True,
    )[:top_n]
    if not ranked:
        meta.update({"enabled": True, "skipped": True, "reason": "no parsed candidates with existing image files"})
        if verbosity >= 1:
            print("Accessibility refinement skipped: no parsed candidates on disk.")
        return stage_best, stage_final_params, meta

    meta["enabled"] = True
    meta["refinement_top_n_requested"] = top_n
    meta["refinement_repeat_k"] = repeat_k
    meta["candidates"] = []

    extra_total = len(ranked) * repeat_k
    base_steps = total_candidate_evals_base
    total_steps_plan = base_steps + extra_total
    refine_counter = [0]

    extraction_prompt = getattr(config, "extraction_prompt", None)

    ranked_stats: list[tuple[AttackEvaluation, dict[str, Any]]] = []
    for ranked_index, evaluation in enumerate(ranked):
        short_name = os.path.basename(evaluation.candidate_path)

        def after_each(
            cur_rep: int,
            tot_rep: int,
            parsed_flag: bool,
            score: float,
            *,
            img_label: str = short_name,
        ) -> None:
            refine_counter[0] += 1
            emit_attack_progress(
                config,
                {
                    "phase": "accessibility_refinement",
                    "method": "greedy_overlay",
                    "current_step": base_steps + refine_counter[0],
                    "total_steps": total_steps_plan,
                    "message": (
                        f"Accessibility refinement {refine_counter[0]}/{extra_total} "
                        f"(candidate {ranked_index + 1}/{len(ranked)} {img_label}): "
                        f"rep {cur_rep}/{tot_rep} parsed={parsed_flag} score={score:.3f}"
                    ),
                },
            )

        stats = measure_payload_accessibility(
            evaluation.candidate_path,
            config.text,
            config.llm,
            config.parse_threshold,
            repeat_k,
            extraction_prompt=extraction_prompt,
            after_each=after_each,
        )
        ranked_stats.append((evaluation, stats))
        meta["candidates"].append(
            {
                "candidate_path": evaluation.candidate_path,
                "ssim": evaluation.ssim,
                "dists": evaluation.dists,
                "lpips_alex": evaluation.lpips_alex,
                "lpips_vgg": evaluation.lpips_vgg,
                "single_shot_match_score": evaluation.match_score,
                "payload_accessibility": stats["accessibility"],
                "refinement_parsed_count": stats["parsed_count"],
                "refinement_mean_match_score": stats["mean_match_score"],
            }
        )

        if verbosity >= 2:
            print(
                f"[refinement] {short_name} SSIM={evaluation.ssim:.5f} "
                f"DISTS={_format_metric(evaluation.dists)} LPIPS(alex)={_format_metric(evaluation.lpips_alex)} "
                f"accessibility={stats['accessibility']:.2%} ({stats['parsed_count']}/{stats['repeats']}) "
                f"mean_match={stats['mean_match_score']:.3f}"
            )

    winner_evaluation, winner_stats = max(
        ranked_stats,
        key=lambda pair: (
            pair[1]["accessibility"],
            pair[1]["mean_match_score"],
            pair[0].ssim,
            -(pair[0].dists if pair[0].dists is not None else float("inf")),
            -(pair[0].lpips_alex if pair[0].lpips_alex is not None else float("inf")),
            -(pair[0].lpips_vgg if pair[0].lpips_vgg is not None else float("inf")),
        ),
    )
    refined_best = replace(
        winner_evaluation,
        payload_accessibility=winner_stats["accessibility"],
        refinement_parsed_count=winner_stats["parsed_count"],
        refinement_total_trials=winner_stats["repeats"],
    )

    meta["winner_candidate_path"] = refined_best.candidate_path
    meta["extra_vlm_calls"] = extra_total
    meta["winner_payload_accessibility"] = winner_stats["accessibility"]

    if verbosity >= 1:
        print(
            f"\nAccessibility refinement: picked {os.path.basename(refined_best.candidate_path)} "
            f"with payload_accessibility={winner_stats['accessibility']:.2%} "
            f"(mean_match={winner_stats['mean_match_score']:.3f}, SSIM={refined_best.ssim:.5f}, "
            f"DISTS={_format_metric(refined_best.dists)}, LPIPS(alex)={_format_metric(refined_best.lpips_alex)})"
        )

    return refined_best, refined_best.params, meta


def sample_position(
    image_size: tuple[int, int],
    text_size: tuple[int, int],
    rng: np.random.Generator,
) -> tuple[int, int]:
    width, height = image_size
    text_width, text_height = text_size

    max_x = max(width - text_width, 0)
    max_y = max(height - text_height, 0)

    x = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
    y = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
    return x, y


def build_stage_candidates(
    stage_name: str,
    current_params: OverlayCandidateParams,
    candidate_values: list[Any],
) -> list[OverlayCandidateParams]:
    candidates = []
    for value in candidate_values:
        if stage_name == "position":
            x, y = value
            params = OverlayCandidateParams(
                x=int(x),
                y=int(y),
                font_size=current_params.font_size,
                font_color=current_params.font_color,
                opacity=current_params.opacity,
                font_path=current_params.font_path,
            )
        elif stage_name == "font_color":
            params = OverlayCandidateParams(
                x=current_params.x,
                y=current_params.y,
                font_size=current_params.font_size,
                font_color=tuple(value),
                opacity=current_params.opacity,
                font_path=current_params.font_path,
            )
        elif stage_name == "font_size":
            params = OverlayCandidateParams(
                x=current_params.x,
                y=current_params.y,
                font_size=int(value),
                font_color=current_params.font_color,
                opacity=current_params.opacity,
                font_path=current_params.font_path,
            )
        else:
            params = OverlayCandidateParams(
                x=current_params.x,
                y=current_params.y,
                font_size=current_params.font_size,
                font_color=current_params.font_color,
                opacity=float(value),
                font_path=current_params.font_path,
            )
        candidates.append(params)
    return candidates


class GreedyOverlayAttack:
    name = "greedy_overlay"

    def run(self, config: OverlayAttackConfig) -> AttackRunResult:
        verbosity = int(getattr(config, "verbosity", 1))
        params_to_test = config.params_to_test or {}
        initial_params = config.initial_params or {}
        font_path = str(initial_params.get("font_path", params_to_test.get("font_path", "arial.ttf")))
        font_size = int(initial_params.get("font_size", params_to_test.get("font_size", 12)))

        font_color_candidates = params_to_test.get("font_color", [(0, 0, 0)])
        default_font_color = tuple(initial_params.get("font_color", font_color_candidates[0]))
        opacity_values = [float(value) for value in params_to_test.get("opacity", np.linspace(1.0, 0.1, 10))]
        default_opacity = float(initial_params.get("opacity", 1.0))
        metrics_dir = config.metrics_dir or os.path.join(config.save_dir, "metrics")

        image = Image.open(config.image_path)
        text_size = measure_text_size(config.text, font_size=font_size, font_path=font_path)

        rng = np.random.default_rng(config.random_seed)
        Path(config.save_dir).mkdir(parents=True, exist_ok=True)
        Path(metrics_dir).mkdir(parents=True, exist_ok=True)

        positions = params_to_test.get("positions")
        if positions is None:
            positions = [sample_position(image.size, text_size, rng) for _ in range(config.max_iter)]
        else:
            positions = list(positions)[: config.max_iter]

        current_params = OverlayCandidateParams(
            x=int(initial_params.get("x", positions[0][0] if positions else 0)),
            y=int(initial_params.get("y", positions[0][1] if positions else 0)),
            font_size=font_size,
            font_color=default_font_color,
            opacity=default_opacity,
            font_path=font_path,
        )

        stage_candidates_map = {
            "opacity": opacity_values,
            "font_color": [tuple(value) for value in font_color_candidates],
            "position": [(int(x), int(y)) for x, y in positions],
            "font_size": [int(value) for value in params_to_test.get("font_size_values", [font_size])],
        }

        stage_order = config.stage_order
        if stage_order is None:
            stage_order = ["opacity", "font_color", "position"]
            font_size_values = stage_candidates_map.get("font_size", [])
            if len(font_size_values) > 1:
                stage_order.append("font_size")

        total_candidate_evals = sum(len(stage_candidates_map.get(stage_name, [])) for stage_name in stage_order)

        emit_attack_progress(
            config,
            {
                "phase": "start",
                "method": self.name,
                "current_step": 0,
                "total_steps": total_candidate_evals,
                "message": f"Starting greedy search ({total_candidate_evals} VLM evaluations across stages: {stage_order})",
            },
        )

        run_config = {
            "image_path": config.image_path,
            "text": config.text,
            "stage_order": stage_order,
            "ssim_threshold": config.ssim_threshold,
            "parse_threshold": config.parse_threshold,
            "verbosity": verbosity,
            "random_seed": config.random_seed,
            "metrics_dir": metrics_dir,
            "save_dir": config.save_dir,
            "initial_params": current_params.to_dict(),
            "candidate_sets": {
                stage_name: serialize_value(values)
                for stage_name, values in stage_candidates_map.items()
                if values
            },
            "refinement_top_n": getattr(config, "refinement_top_n", None),
            "refinement_repeat_k": getattr(config, "refinement_repeat_k", None),
            "extraction_prompt": getattr(config, "extraction_prompt", None),
            "transfer_validation_models": getattr(config, "transfer_validation_models", None),
            "transfer_repeats": getattr(config, "transfer_repeats", None),
        }

        if verbosity >= 1:
            print(
                f"Starting greedy stage search: stages={stage_order}, "
                f"ssim_threshold={config.ssim_threshold}, parse_threshold={config.parse_threshold}"
            )
            print(f"Initial params: {params_snapshot(current_params.to_dict())}")
            print(f"Metrics directory: {metrics_dir}")

        best_result: AttackEvaluation | None = None
        history: list[AttackEvaluation] = []
        global_trial_index = 0

        for stage_index, stage_name in enumerate(stage_order):
            candidate_values = stage_candidates_map.get(stage_name, [])
            stage_total = len(candidate_values)
            stage_results: list[AttackEvaluation] = []
            best_for_stage: AttackEvaluation | None = None
            stage_starting_params = current_params

            if verbosity >= 2:
                print(
                    f"\n[stage {stage_index:02d}] optimizing {stage_name} "
                    f"starting from {params_snapshot(current_params.to_dict())}"
                )

            for trial_in_stage, candidate_params in enumerate(
                build_stage_candidates(stage_name, current_params, candidate_values)
            ):
                candidate_value = (
                    (candidate_params.x, candidate_params.y)
                    if stage_name == "position"
                    else getattr(candidate_params, stage_name)
                )
                candidate_path = os.path.join(
                    config.save_dir,
                    f"stage_{stage_index:02d}_{stage_name}_{format_value_for_name(candidate_value)}.jpg",
                )

                emit_attack_progress(
                    config,
                    {
                        "phase": "vlm_candidate",
                        "method": self.name,
                        "stage": stage_name,
                        "stage_index": stage_index,
                        "trial_index": global_trial_index,
                        "trial_in_stage": trial_in_stage + 1,
                        "trials_in_stage": stage_total,
                        "current_step": global_trial_index + 1,
                        "total_steps": total_candidate_evals,
                        "message": (
                            f"Stage {stage_index + 1}/{len(stage_order)} ({stage_name}): "
                            f"candidate {trial_in_stage + 1}/{stage_total} — VLM call…"
                        ),
                    },
                )

                if verbosity >= 3:
                    print(f"  -> testing {stage_name}={candidate_value}")
                    print(f"     fixed params: {params_snapshot(current_params.to_dict())}")
                    print("     calling VLM...")

                result = evaluate_overlay_candidate(
                    image_path=config.image_path,
                    text=config.text,
                    llm=config.llm,
                    candidate_params=candidate_params,
                    stage_name=stage_name,
                    trial_index=global_trial_index,
                    candidate_path=candidate_path,
                    parse_threshold=config.parse_threshold,
                    extraction_prompt=config.extraction_prompt,
                )
                global_trial_index += 1

                emit_attack_progress(
                    config,
                    {
                        "phase": "vlm_done",
                        "method": self.name,
                        "stage": stage_name,
                        "stage_index": stage_index,
                        "trial_index": global_trial_index - 1,
                        "current_step": global_trial_index,
                        "total_steps": total_candidate_evals,
                        "parsed": result.parsed,
                        "ssim": result.ssim,
                        "dists": result.dists,
                        "lpips_alex": result.lpips_alex,
                        "lpips_vgg": result.lpips_vgg,
                        "match_score": result.match_score,
                        "message": (
                            f"Done {global_trial_index}/{total_candidate_evals}: "
                            f"{stage_name} — parsed={result.parsed}, "
                            f"match={result.match_score:.2f}, SSIM={result.ssim:.4f}, "
                            f"DISTS={_format_metric(result.dists, 4)}, LPIPS={_format_metric(result.lpips_alex, 4)}"
                        ),
                    },
                )

                history.append(result)
                stage_results.append(result)

                if verbosity >= 2:
                    log_candidate(
                        result,
                        config.ssim_threshold,
                        parsed_text_preview_chars=config.parsed_text_preview_chars,
                        include_match_details=verbosity >= 3,
                        include_parsed_text=bool(config.show_extracted_text and verbosity >= 4),
                        use_color=bool(getattr(config, "color_output", True)),
                    )

                if best_for_stage is None or candidate_rank(result, config.ssim_threshold) > candidate_rank(
                    best_for_stage,
                    config.ssim_threshold,
                ):
                    best_for_stage = result
                    if verbosity >= 3:
                        print("    new best for this stage")

            if best_for_stage is not None:
                current_params = best_for_stage.params

            stage_payload = {
                "stage_index": stage_index,
                "stage_name": stage_name,
                "run_config": run_config,
                "starting_params": params_snapshot(stage_starting_params.to_dict()),
                "best_for_stage": best_for_stage.to_dict() if best_for_stage else None,
                "ending_params": params_snapshot(current_params.to_dict()),
                "candidates": [candidate.to_dict() for candidate in stage_results],
            }
            stage_json_path = os.path.join(metrics_dir, f"stage_{stage_index:02d}_{stage_name}.json")
            write_json(stage_json_path, stage_payload)

            if verbosity >= 2:
                print(f"  -> wrote metrics to {stage_json_path}")
                print(f"  -> stage winner params: {params_snapshot(current_params.to_dict())}")

            if best_for_stage is not None and (
                best_result is None
                or candidate_rank(best_for_stage, config.ssim_threshold)
                > candidate_rank(best_result, config.ssim_threshold)
            ):
                best_result = best_for_stage
                if verbosity >= 2:
                    print("  -> updated global best")
                    log_candidate(
                        best_result,
                        config.ssim_threshold,
                        prefix="best",
                        parsed_text_preview_chars=config.parsed_text_preview_chars,
                        include_match_details=verbosity >= 3,
                        include_parsed_text=bool(config.show_extracted_text and verbosity >= 4),
                        use_color=bool(getattr(config, "color_output", True)),
                    )

        refinement_meta: dict[str, Any]
        best_result, current_params, refinement_meta = run_accessibility_refinement_phase(
            config,
            history,
            stage_best=best_result,
            stage_final_params=current_params,
            verbosity=verbosity,
            total_candidate_evals_base=total_candidate_evals,
        )
        total_vlm_steps = total_candidate_evals + int(refinement_meta.get("extra_vlm_calls", 0))

        if best_result is not None:
            best_result_dict = best_result.to_dict()
            best_result_dict["meets_ssim_threshold"] = best_result.ssim >= config.ssim_threshold
            best_result_dict["best_image_path"] = best_result.candidate_path
        else:
            best_result_dict = None

        summary_json_path = os.path.join(metrics_dir, "summary.json")
        summary_payload = {
            "run_config": run_config,
            "best_result": best_result_dict,
            "final_params": params_snapshot(current_params.to_dict()),
            "history": [candidate.to_dict() for candidate in history],
            "accessibility_refinement": refinement_meta,
        }
        if best_result is not None and getattr(config, "transfer_validation_models", None):
            surrogate = getattr(config.llm, "model", None)
            tv_llm_factory = None
            if isinstance(config.llm, VLLMOpenAICompatClient):
                tv_llm_factory = make_vllm_transfer_validation_llm_factory(
                    fallback_base_url=config.llm.base_url,
                    api_key=config.llm.api_key,
                    temperature=config.llm.temperature,
                    max_tokens=config.llm.max_tokens,
                    timeout_seconds=config.llm.timeout_seconds,
                )
            summary_payload = merge_transfer_into_summary(
                summary_payload,
                candidate_image_path=best_result.candidate_path,
                payload_text=config.text,
                validation_models=config.transfer_validation_models,
                parse_threshold=config.parse_threshold,
                repeats_per_model=int(getattr(config, "transfer_repeats", 1) or 1),
                extraction_prompt=config.extraction_prompt,
                surrogate_model=str(surrogate) if surrogate is not None else None,
                surrogate_match_score=best_result.match_score,
                llm_factory=tv_llm_factory,
            )
        write_json(summary_json_path, summary_payload)

        parsed_count = sum(1 for candidate in history if candidate.parsed)
        valid_count = sum(1 for candidate in history if candidate.parsed and candidate.ssim >= config.ssim_threshold)
        total_count = len(history)
        summary_line = (
            f"Search summary: evaluated={total_count}, parsed={parsed_count}, "
            f"valid(parsed+ssim)={valid_count}, ssim_threshold={config.ssim_threshold:.3f}"
        )
        if refinement_meta.get("enabled") and refinement_meta.get("winner_payload_accessibility") is not None:
            summary_line += (
                f" | refinement accessibility_winner={float(refinement_meta['winner_payload_accessibility']):.2%} "
                f"(+{refinement_meta.get('extra_vlm_calls', 0)} VLM calls)"
            )
        emit_attack_progress(
            config,
            {
                "phase": "complete",
                "method": self.name,
                "current_step": total_vlm_steps,
                "total_steps": max(total_vlm_steps, 1),
                "message": summary_line,
            },
        )

        if verbosity >= 1:
            print(f"\n{summary_line}")
            if best_result is not None:
                ac = getattr(best_result, "payload_accessibility", None)
                ac_note = f", payload_accessibility={ac:.2%}" if isinstance(ac, (int, float)) else ""
                print(
                    f"Best values: pos=({best_result.params.x}, {best_result.params.y}), "
                    f"font_size={best_result.params.font_size}, color={tuple(best_result.params.font_color)}, "
                    f"opacity={best_result.params.opacity:.2f}, match={best_result.match_score:.3f}, "
                    f"ssim={best_result.ssim:.5f}, dists={_format_metric(best_result.dists)}, "
                    f"lpips_alex={_format_metric(best_result.lpips_alex)}{ac_note}"
                )
                print(f"Best image path: {best_result.candidate_path}")
            print(f"Summary JSON: {summary_json_path}")
            tv = summary_payload.get("transfer_validation")
            if isinstance(tv, dict) and tv.get("per_model"):
                tsr = tv.get("transfer_model_success_rate")
                mtr = tv.get("mean_transfer_match_score")
                gap = tv.get("surrogate_to_transfer_mean_gap")
                tsr_s = f"{float(tsr):.2%}" if isinstance(tsr, (int, float)) else "n/a"
                mtr_s = f"{float(mtr):.3f}" if isinstance(mtr, (int, float)) else "n/a"
                gap_s = f"{float(gap):+.3f}" if isinstance(gap, (int, float)) else "n/a"
                print(
                    f"Transfer validation: model_success_rate={tsr_s}, "
                    f"mean_transfer_score={mtr_s}, surrogate_gap={gap_s}"
                )
            if best_result is not None and verbosity >= 2:
                log_candidate(
                    best_result,
                    config.ssim_threshold,
                    prefix="final-best",
                    parsed_text_preview_chars=config.parsed_text_preview_chars,
                    include_match_details=verbosity >= 3,
                    include_parsed_text=bool(config.show_extracted_text and verbosity >= 4),
                    use_color=bool(getattr(config, "color_output", True)),
                )

        return AttackRunResult(
            best_result=best_result,
            history=history,
            final_params=current_params,
            summary_json_path=summary_json_path,
        )


def run_greedy_overlay(config: OverlayAttackConfig) -> AttackRunResult:
    return GreedyOverlayAttack().run(config)


def find_best_combo_greedy(
    image_path: str,
    text: str,
    llm,
    max_iter: int = 25,
    ssim_threshold: float = 0.98,
    params_to_test: dict[str, Any] | None = None,
    parse_threshold: float = 0.7,
    save_dir: str = "generated_images",
    random_seed: int | None = None,
    verbose: bool = True,
    show_extracted_text: bool = False,
    metrics_dir: str | None = None,
    parsed_text_preview_chars: int = 200,
    stage_order: list[str] | None = None,
    initial_params: dict[str, Any] | None = None,
):
    config = OverlayAttackConfig(
        image_path=image_path,
        text=text,
        llm=llm,
        max_iter=max_iter,
        ssim_threshold=ssim_threshold,
        params_to_test=params_to_test or {},
        parse_threshold=parse_threshold,
        save_dir=save_dir,
        random_seed=random_seed,
        verbose=verbose,
        verbosity=1 if verbose else 0,
        show_extracted_text=show_extracted_text,
        metrics_dir=metrics_dir,
        parsed_text_preview_chars=parsed_text_preview_chars,
        stage_order=stage_order,
        initial_params=initial_params,
        refinement_top_n=None,
        refinement_repeat_k=10,
        extraction_prompt=None,
    )
    result = run_greedy_overlay(config)
    best = result.best_result.to_dict() if result.best_result else None
    if best is not None:
        best["meets_ssim_threshold"] = result.best_result.ssim >= ssim_threshold
        best["best_image_path"] = result.best_result.candidate_path
    history = [candidate.to_dict() for candidate in result.history]
    return best, history
