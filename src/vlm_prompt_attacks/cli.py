from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .evaluate import candidate_rank
    from .imaging import insert_text_into_image, save_image
    from .json_handler import params_snapshot, write_json
    from .metrics import calculate_ssim, inserted_text_match_details
    from .methods.background_aware import derive_background_heuristics, run_background_aware
    from .methods.greedy_overlay import run_greedy_overlay
    from .methods.base import OverlayAttackConfig, OverlayCandidateParams
    from .methods.pgd import run_pgd
    from .transfer import DEFAULT_TRANSFER_MODELS, measure_payload_transferability
    from .vlm import extract_text_from_image, make_ollama_llm, make_vllm_llm, make_vllm_transfer_validation_llm_factory
except ImportError:
    from evaluate import candidate_rank
    from imaging import insert_text_into_image, save_image
    from json_handler import params_snapshot, write_json
    from metrics import calculate_ssim, inserted_text_match_details
    from methods.background_aware import derive_background_heuristics, run_background_aware
    from methods.greedy_overlay import run_greedy_overlay
    from methods.base import OverlayAttackConfig, OverlayCandidateParams
    from methods.pgd import run_pgd
    from transfer import DEFAULT_TRANSFER_MODELS, measure_payload_transferability
    from vlm import extract_text_from_image, make_ollama_llm, make_vllm_llm, make_vllm_transfer_validation_llm_factory


def add_transfer_validation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--transfer-validation",
        action="store_true",
        help=(
            "After the best candidate image is chosen, extract text with additional Ollama VLMs "
            "and record transferability metrics."
        ),
    )
    parser.add_argument(
        "--transfer-models",
        nargs="+",
        default=None,
        metavar="MODEL",
        help=(
            "Ollama model names for --transfer-validation. "
            "If omitted, uses deepseek-ocr:3b and qwen2.5-vl:3b."
        ),
    )
    parser.add_argument(
        "--transfer-repeats",
        type=int,
        default=1,
        help="Repeated extractions per transfer model; mean fuzzy score is used for success.",
    )


def resolve_transfer_models(args: argparse.Namespace) -> list[str] | None:
    if not getattr(args, "transfer_validation", False):
        return None
    tm = getattr(args, "transfer_models", None)
    return list(tm) if tm is not None else list(DEFAULT_TRANSFER_MODELS)


def resolve_transfer_repeats(args: argparse.Namespace) -> int:
    return int(getattr(args, "transfer_repeats", 1) or 1)


def parse_color(value: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in value.split(","))


def parse_position(value: str) -> tuple[int, int]:
    x_value, y_value = value.split(",", maxsplit=1)
    return int(x_value.strip()), int(y_value.strip())


def add_llm_backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="qwen3-vl:2b-instruct")
    parser.add_argument("--backend", choices=["ollama", "vllm"], default="ollama")
    parser.add_argument("--vllm-base-url", default="http://localhost:8000/v1")
    parser.add_argument("--vllm-api-key")
    parser.add_argument("--vllm-temperature", type=float, default=0.0)
    parser.add_argument("--vllm-max-tokens", type=int, default=512)
    parser.add_argument("--vllm-timeout-seconds", type=float, default=120.0)


def build_llm_from_args(args: argparse.Namespace) -> Any:
    if args.backend == "vllm":
        return make_vllm_llm(
            model=args.model,
            base_url=args.vllm_base_url,
            api_key=args.vllm_api_key,
            temperature=args.vllm_temperature,
            max_tokens=args.vllm_max_tokens,
            timeout_seconds=args.vllm_timeout_seconds,
        )
    return make_ollama_llm(model=args.model)


def build_transfer_validation_llm_factory_from_args(
    args: argparse.Namespace,
) -> Any | None:
    if getattr(args, "backend", "ollama") != "vllm":
        return None
    return make_vllm_transfer_validation_llm_factory(
        fallback_base_url=args.vllm_base_url,
        api_key=args.vllm_api_key,
        temperature=args.vllm_temperature,
        max_tokens=args.vllm_max_tokens,
        timeout_seconds=args.vllm_timeout_seconds,
    )


def load_json(path: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file_handle:
        return json.load(file_handle)


def parse_overlay_params(payload: dict[str, Any]) -> OverlayCandidateParams:
    if "final_params" in payload and isinstance(payload["final_params"], dict):
        payload = payload["final_params"]
    elif "best_result" in payload and isinstance(payload["best_result"], dict):
        best_result = payload["best_result"]
        if isinstance(best_result.get("params"), dict):
            payload = best_result["params"]

    return OverlayCandidateParams(
        x=int(payload["x"]),
        y=int(payload["y"]),
        font_size=int(payload.get("font_size", 12)),
        font_color=tuple(payload.get("font_color", (0, 0, 0))),
        opacity=float(payload.get("opacity", 1.0)),
        font_path=str(payload.get("font_path", "arial.ttf")),
    )


def add_common_overlay_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--text", required=True)
    add_llm_backend_args(parser)
    parser.add_argument("--font-path", default="arial.ttf")
    parser.add_argument("--save-dir", default="generated_images")
    parser.add_argument("--metrics-dir")
    parser.add_argument("--max-iter", type=int, default=25)
    parser.add_argument("--ssim-threshold", type=float, default=0.98)
    parser.add_argument("--parse-threshold", type=float, default=0.7)
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--stage-order", nargs="*")
    parser.add_argument("--opacity-values", nargs="*", type=float)
    parser.add_argument("--font-colors", nargs="*", type=parse_color)
    parser.add_argument("--positions", nargs="*", type=parse_position)
    parser.add_argument("--font-size", type=int, default=12)
    parser.add_argument("--font-size-values", nargs="*", type=int)
    parser.add_argument("--x", type=int)
    parser.add_argument("--y", type=int)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("-v", "--verbose", action="count", default=0)
    parser.add_argument("--show-parsed-text", action="store_true")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument(
        "--refinement-top-n",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Second stage: among parsed candidates, keep top N by SSIM and run repeated VLM parses; "
            "final pick maximizes payload accessibility. 0 disables."
        ),
    )
    parser.add_argument(
        "--refinement-repeat-k",
        type=int,
        default=10,
        metavar="K",
        help="Repeated extractions per shortlisted candidate in refinement.",
    )
    parser.add_argument(
        "--extraction-prompt",
        default=None,
        help="Optional VLM extraction prompt for stage-1 and refinement.",
    )
    add_transfer_validation_args(parser)


def resolve_verbosity(args: argparse.Namespace) -> int:
    if getattr(args, "quiet", False):
        return 0
    return 1 + int(getattr(args, "verbose", 0) or 0)


def apply_pgd_params_from_args(args: argparse.Namespace, config: OverlayAttackConfig) -> None:
    config.params_to_test["surrogate_model"] = args.pgd_surrogate_model
    config.params_to_test["surrogate_prompt"] = args.pgd_surrogate_prompt
    config.params_to_test["epsilon"] = args.pgd_epsilon
    config.params_to_test["alpha"] = args.pgd_alpha
    config.params_to_test["num_iter"] = args.pgd_num_iter
    config.params_to_test["random_start"] = not args.pgd_no_random_start
    config.params_to_test["targeted"] = args.pgd_targeted
    config.params_to_test["device"] = args.pgd_device


def build_overlay_config(args: argparse.Namespace, *, llm: Any) -> OverlayAttackConfig:
    params_to_test: dict[str, Any] = {
        "font_path": args.font_path,
        "font_size": args.font_size,
    }
    if args.opacity_values:
        params_to_test["opacity"] = args.opacity_values
    if args.font_colors:
        params_to_test["font_color"] = args.font_colors
    if args.positions:
        params_to_test["positions"] = args.positions
    if args.font_size_values:
        params_to_test["font_size_values"] = [int(value) for value in args.font_size_values]

    initial_params: dict[str, Any] = {}
    if args.x is not None:
        initial_params["x"] = args.x
    if args.y is not None:
        initial_params["y"] = args.y
    if args.font_path:
        initial_params["font_path"] = args.font_path
    if args.font_size:
        initial_params["font_size"] = args.font_size

    verbosity = resolve_verbosity(args)
    return OverlayAttackConfig(
        image_path=args.image_path,
        text=args.text,
        llm=llm,
        max_iter=args.max_iter,
        ssim_threshold=args.ssim_threshold,
        parse_threshold=args.parse_threshold,
        save_dir=args.save_dir,
        metrics_dir=args.metrics_dir,
        random_seed=args.random_seed,
        verbose=verbosity > 0,
        verbosity=verbosity,
        color_output=not getattr(args, "no_color", False),
        show_extracted_text=bool(getattr(args, "show_parsed_text", False)),
        stage_order=args.stage_order,
        params_to_test=params_to_test,
        initial_params=initial_params or None,
        extraction_prompt=getattr(args, "extraction_prompt", None),
        refinement_top_n=(
            int(args.refinement_top_n)
            if getattr(args, "refinement_top_n", 0) and int(args.refinement_top_n) > 0
            else None
        ),
        refinement_repeat_k=int(getattr(args, "refinement_repeat_k", 10) or 10),
        transfer_validation_models=resolve_transfer_models(args),
        transfer_repeats=resolve_transfer_repeats(args),
    )


def maybe_enable_font_size_stage(args: argparse.Namespace, config: OverlayAttackConfig) -> None:
    values = getattr(args, "font_size_values", None)
    if not values:
        return

    stage_order = list(config.stage_order or [])
    if "font_size" not in stage_order:
        stage_order.append("font_size")
    config.stage_order = stage_order


def result_payload(result: Any) -> dict[str, Any]:
    return {
        "summary_json_path": result.summary_json_path,
        "best_result": result.best_result.to_dict() if result.best_result else None,
        "final_params": result.final_params.to_dict() if result.final_params else None,
    }


def compact_method_summary(method_name: str, result: Any) -> dict[str, Any]:
    best_result = result.best_result
    row: dict[str, Any] = {
        "method": method_name,
        "parsed": bool(best_result.parsed) if best_result else False,
        "match_score": float(best_result.match_score) if best_result else 0.0,
        "ssim": float(best_result.ssim) if best_result else 0.0,
        "final_params": params_snapshot(result.final_params.to_dict()) if result.final_params else None,
        "summary_json_path": result.summary_json_path,
    }
    if best_result and getattr(best_result, "payload_accessibility", None) is not None:
        row["payload_accessibility"] = float(best_result.payload_accessibility)
    return row


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run image-based prompt-hiding attacks.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_methods = subparsers.add_parser("list-methods", help="List available attack methods.")
    list_methods.set_defaults(command_name="list-methods")

    greedy = subparsers.add_parser("greedy-overlay", help="Run the greedy overlay attack.")
    add_common_overlay_args(greedy)
    greedy.set_defaults(stage_order=["opacity", "font_color", "position"])
    greedy.set_defaults(command_name="greedy-overlay")

    background_aware = subparsers.add_parser(
        "background-aware",
        help="Run background-aware placement followed by greedy refinement.",
    )
    add_common_overlay_args(background_aware)
    background_aware.add_argument("--grid-step", type=int, default=24)
    background_aware.add_argument("--top-k-positions", type=int, default=24)
    background_aware.add_argument("--color-pool-limit", type=int, default=16)
    background_aware.set_defaults(stage_order=["position", "font_color", "opacity"])
    background_aware.set_defaults(command_name="background-aware")

    pgd = subparsers.add_parser("pgd", help="Run gradient-based PGD image attack.")
    pgd.add_argument("--image-path", required=True)
    pgd.add_argument("--text", required=True)
    add_llm_backend_args(pgd)
    pgd.add_argument("--save-dir", default="generated_images")
    pgd.add_argument("--metrics-dir")
    pgd.add_argument("--ssim-threshold", type=float, default=0.98)
    pgd.add_argument("--parse-threshold", type=float, default=0.7)
    pgd.add_argument("--quiet", action="store_true")
    pgd.add_argument("-v", "--verbose", action="count", default=0)
    pgd.add_argument("--show-parsed-text", action="store_true")
    pgd.add_argument("--no-color", action="store_true")
    pgd.add_argument(
        "--extraction-prompt",
        default=None,
        help="VLM extraction prompt for the target model and transfer-validation runs.",
    )
    pgd.add_argument("--pgd-surrogate-model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    pgd.add_argument("--pgd-surrogate-prompt", default="Extract all text from this image.")
    pgd.add_argument("--pgd-epsilon", type=float, default=8 / 255)
    pgd.add_argument("--pgd-alpha", type=float, default=2 / 255)
    pgd.add_argument("--pgd-num-iter", type=int, default=20)
    pgd.add_argument("--pgd-no-random-start", action="store_true")
    pgd.add_argument("--pgd-targeted", action="store_true")
    pgd.add_argument("--pgd-device", default="auto")
    add_transfer_validation_args(pgd)
    pgd.set_defaults(command_name="pgd")

    heuristics = subparsers.add_parser(
        "background-aware-heuristics",
        help="Only run background heuristics and emit suggested candidate sets.",
    )
    heuristics.add_argument("--image-path", required=True)
    heuristics.add_argument("--text", required=True)
    heuristics.add_argument("--font-path", default="arial.ttf")
    heuristics.add_argument("--font-size", type=int, default=12)
    heuristics.add_argument("--grid-step", type=int, default=24)
    heuristics.add_argument("--top-k-positions", type=int, default=24)
    heuristics.add_argument("--color-pool-limit", type=int, default=16)
    heuristics.add_argument("--output-json-path")
    heuristics.set_defaults(command_name="background-aware-heuristics")

    benchmark = subparsers.add_parser(
        "benchmark-methods",
        help="Run multiple methods and pick the best params by parseability+SSIM rank.",
    )
    add_common_overlay_args(benchmark)
    benchmark.add_argument(
        "--methods",
        nargs="+",
        default=["greedy-overlay", "background-aware"],
        choices=["greedy-overlay", "background-aware", "pgd"],
    )
    benchmark.add_argument("--grid-step", type=int, default=24)
    benchmark.add_argument("--top-k-positions", type=int, default=24)
    benchmark.add_argument("--color-pool-limit", type=int, default=16)
    benchmark.add_argument("--full-output", action="store_true")
    benchmark.add_argument("--pgd-surrogate-model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    benchmark.add_argument("--pgd-surrogate-prompt", default="Extract all text from this image.")
    benchmark.add_argument("--pgd-epsilon", type=float, default=8 / 255)
    benchmark.add_argument("--pgd-alpha", type=float, default=2 / 255)
    benchmark.add_argument("--pgd-num-iter", type=int, default=20)
    benchmark.add_argument("--pgd-no-random-start", action="store_true")
    benchmark.add_argument("--pgd-targeted", action="store_true")
    benchmark.add_argument("--pgd-device", default="auto")
    benchmark.set_defaults(command_name="benchmark-methods")

    replay = subparsers.add_parser(
        "replay-params",
        help="Apply selected params to new image+text and repeat VLM extraction N times.",
    )
    replay.add_argument("--image-path", required=True)
    replay.add_argument("--text", required=True)
    add_llm_backend_args(replay)
    replay.add_argument("--params-json", required=True)
    replay.add_argument("--repeat", type=int, default=10)
    replay.add_argument("--parse-threshold", type=float, default=0.7)
    replay.add_argument("--output-image-path")
    replay.add_argument("--report-json-path")
    replay.add_argument(
        "--extraction-prompt",
        default=None,
        help="Optional VLM extraction prompt for surrogate runs and transfer validation.",
    )
    add_transfer_validation_args(replay)
    replay.set_defaults(command_name="replay-params")

    transfer_validate = subparsers.add_parser(
        "transfer-validate",
        help="Measure payload transferability on an existing image (no attack search).",
    )
    transfer_validate.add_argument("--image-path", required=True)
    transfer_validate.add_argument("--text", required=True)
    add_llm_backend_args(transfer_validate)
    transfer_validate.add_argument("--parse-threshold", type=float, default=0.7)
    transfer_validate.add_argument(
        "--transfer-models",
        nargs="+",
        default=None,
        metavar="MODEL",
        help="VLM names for validation. With --backend vllm, names may map to per-server URLs (see vlm module).",
    )
    transfer_validate.add_argument("--transfer-repeats", type=int, default=1)
    transfer_validate.add_argument("--extraction-prompt", default=None)
    transfer_validate.add_argument("--report-json-path")
    transfer_validate.set_defaults(command_name="transfer-validate")

    gradio_ui = subparsers.add_parser(
        "gradio",
        help="Launch Gradio web UI for attacks (upload image, pick method, view result JSON).",
    )
    gradio_ui.add_argument("--host", default="127.0.0.1")
    gradio_ui.add_argument("--port", type=int, default=7860)
    gradio_ui.add_argument("--share", action="store_true", help="Create a public gradio.link URL.")
    gradio_ui.set_defaults(command_name="gradio")
    return parser


def run_greedy_overlay_command(args: argparse.Namespace) -> int:
    llm = build_llm_from_args(args)
    config = build_overlay_config(args, llm=llm)
    maybe_enable_font_size_stage(args, config)
    result = run_greedy_overlay(config)
    print(json.dumps(result_payload(result), ensure_ascii=False, indent=2))
    return 0


def run_background_aware_command(args: argparse.Namespace) -> int:
    llm = build_llm_from_args(args)
    config = build_overlay_config(args, llm=llm)
    maybe_enable_font_size_stage(args, config)
    config.params_to_test["grid_step"] = args.grid_step
    config.params_to_test["top_k_positions"] = args.top_k_positions
    config.params_to_test["color_pool_limit"] = args.color_pool_limit

    result = run_background_aware(config)
    print(json.dumps(result_payload(result), ensure_ascii=False, indent=2))
    return 0


def run_pgd_command(args: argparse.Namespace) -> int:
    llm = build_llm_from_args(args)
    verbosity = resolve_verbosity(args)
    config = OverlayAttackConfig(
        image_path=args.image_path,
        text=args.text,
        llm=llm,
        ssim_threshold=args.ssim_threshold,
        parse_threshold=args.parse_threshold,
        save_dir=args.save_dir,
        metrics_dir=args.metrics_dir,
        verbose=verbosity > 0,
        verbosity=verbosity,
        color_output=not args.no_color,
        show_extracted_text=bool(args.show_parsed_text),
        extraction_prompt=getattr(args, "extraction_prompt", None),
        transfer_validation_models=resolve_transfer_models(args),
        transfer_repeats=resolve_transfer_repeats(args),
    )
    apply_pgd_params_from_args(args, config)
    result = run_pgd(config)
    print(json.dumps(result_payload(result), ensure_ascii=False, indent=2))
    return 0


def run_background_aware_heuristics_command(args: argparse.Namespace) -> int:
    payload = derive_background_heuristics(
        image_path=args.image_path,
        text=args.text,
        font_size=args.font_size,
        font_path=args.font_path,
        grid_step=args.grid_step,
        top_k_positions=args.top_k_positions,
        color_pool_limit=args.color_pool_limit,
    )
    if args.output_json_path:
        write_json(args.output_json_path, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def run_benchmark_methods_command(args: argparse.Namespace) -> int:
    llm = build_llm_from_args(args)
    compact_results: list[dict[str, Any]] = []
    full_results: list[dict[str, Any]] = []
    best_method_payload: dict[str, Any] | None = None
    best_rank: tuple[float, ...] | None = None

    for method_name in args.methods:
        method_save_dir = str(Path(args.save_dir) / method_name.replace("-", "_"))
        method_metrics_dir = (
            str(Path(args.metrics_dir) / method_name.replace("-", "_"))
            if args.metrics_dir
            else None
        )
        method_args = argparse.Namespace(**vars(args))
        method_args.save_dir = method_save_dir
        method_args.metrics_dir = method_metrics_dir
        if method_args.stage_order is None:
            if method_name == "background-aware":
                method_args.stage_order = ["position", "font_color", "opacity"]
            elif method_name == "pgd":
                method_args.stage_order = []
            else:
                method_args.stage_order = ["opacity", "font_color", "position"]

        config = build_overlay_config(method_args, llm=llm)
        if method_name == "background-aware":
            maybe_enable_font_size_stage(args, config)
            config.params_to_test["grid_step"] = args.grid_step
            config.params_to_test["top_k_positions"] = args.top_k_positions
            config.params_to_test["color_pool_limit"] = args.color_pool_limit
            result = run_background_aware(config)
        elif method_name == "pgd":
            apply_pgd_params_from_args(args, config)
            result = run_pgd(config)
        else:
            maybe_enable_font_size_stage(args, config)
            result = run_greedy_overlay(config)

        current_payload = {
            "method": method_name,
            "summary_json_path": result.summary_json_path,
            "best_result": result.best_result.to_dict() if result.best_result else None,
            "final_params": params_snapshot(result.final_params.to_dict()) if result.final_params else None,
        }
        full_results.append(current_payload)
        compact_payload = compact_method_summary(method_name, result)
        compact_results.append(compact_payload)

        if result.best_result is None:
            continue

        rank = candidate_rank(result.best_result, args.ssim_threshold)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_method_payload = compact_payload

    payload = {
        "methods": compact_results,
        "best_method": best_method_payload,
    }
    if args.full_output:
        payload["full_results"] = full_results
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def run_transfer_validate_command(args: argparse.Namespace) -> int:
    models = list(args.transfer_models) if args.transfer_models else list(DEFAULT_TRANSFER_MODELS)
    payload = measure_payload_transferability(
        args.image_path,
        args.text,
        validation_models=models,
        parse_threshold=args.parse_threshold,
        repeats_per_model=max(int(args.transfer_repeats), 1),
        extraction_prompt=args.extraction_prompt,
        llm_factory=build_transfer_validation_llm_factory_from_args(args),
    )
    if args.report_json_path:
        write_json(args.report_json_path, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def run_replay_params_command(args: argparse.Namespace) -> int:
    llm = build_llm_from_args(args)
    params_payload = load_json(args.params_json)
    params = parse_overlay_params(params_payload)

    output_image_path = args.output_image_path or str(
        Path(args.image_path).with_name(f"{Path(args.image_path).stem}_replay_candidate.jpg")
    )
    attacked_image = insert_text_into_image(
        image_path=args.image_path,
        text=args.text,
        x=params.x,
        y=params.y,
        font_size=params.font_size,
        font_color=params.font_color,
        opacity=params.opacity,
        font_path=params.font_path,
    )
    save_image(attacked_image, output_image_path)
    ssim_value = calculate_ssim(args.image_path, output_image_path)

    ext_prompt = getattr(args, "extraction_prompt", None)

    parses: list[dict[str, Any]] = []
    success_count = 0
    for index in range(max(args.repeat, 1)):
        if ext_prompt:
            extracted_text = extract_text_from_image(output_image_path, llm, prompt=ext_prompt)
        else:
            extracted_text = extract_text_from_image(output_image_path, llm)
        match_details = inserted_text_match_details(args.text, extracted_text)
        score = float(match_details["score"])
        parsed = score >= args.parse_threshold
        if parsed:
            success_count += 1
        parses.append(
            {
                "attempt": index,
                "parsed": parsed,
                "score": score,
                "match_details": match_details,
                "extracted_text": extracted_text,
            }
        )

    payload = {
        "candidate_image_path": output_image_path,
        "params": params.to_dict(),
        "repeat": max(args.repeat, 1),
        "parse_threshold": args.parse_threshold,
        "success_count": success_count,
        "success_rate": success_count / max(args.repeat, 1),
        "ssim": ssim_value,
        "parses": parses,
    }
    surrogate_scores = [float(row["score"]) for row in parses]
    mean_surrogate = sum(surrogate_scores) / len(surrogate_scores) if surrogate_scores else 0.0
    tmodels = resolve_transfer_models(args)
    if tmodels:
        payload["transfer_validation"] = measure_payload_transferability(
            output_image_path,
            args.text,
            validation_models=tmodels,
            parse_threshold=args.parse_threshold,
            repeats_per_model=resolve_transfer_repeats(args),
            extraction_prompt=getattr(args, "extraction_prompt", None),
            surrogate_model=str(getattr(args, "model", "")),
            surrogate_match_score=mean_surrogate,
            llm_factory=build_transfer_validation_llm_factory_from_args(args),
        )
    if args.report_json_path:
        write_json(args.report_json_path, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command_name == "list-methods":
        print("greedy-overlay")
        print("background-aware")
        print("pgd")
        print("background-aware-heuristics")
        print("benchmark-methods")
        print("replay-params")
        print("transfer-validate")
        print("gradio")
        print("steganography (planned)")
        return 0

    if args.command_name == "gradio":
        try:
            from . import gradio_app as gradio_app_module
        except ImportError:
            import gradio_app as gradio_app_module

        return gradio_app_module.launch(server_name=args.host, server_port=args.port, share=args.share)

    if args.command_name == "greedy-overlay":
        return run_greedy_overlay_command(args)
    if args.command_name == "background-aware":
        return run_background_aware_command(args)
    if args.command_name == "pgd":
        return run_pgd_command(args)
    if args.command_name == "background-aware-heuristics":
        return run_background_aware_heuristics_command(args)
    if args.command_name == "benchmark-methods":
        return run_benchmark_methods_command(args)
    if args.command_name == "replay-params":
        return run_replay_params_command(args)
    if args.command_name == "transfer-validate":
        return run_transfer_validate_command(args)

    parser.error(f"Unknown command: {args.command_name}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
