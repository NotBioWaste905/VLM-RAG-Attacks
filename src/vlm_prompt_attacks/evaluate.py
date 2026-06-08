"""Image-side candidate scoring (overlay search, parse checks; see ``measure_payload_accessibility``).

End-to-end *payload accessibility*, *payload recall* (retrieval-side), and *attack success*
against an indexed corpus live in ``vulnerable_rag.metrics.evaluate_vulnerable_rag_attack``.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

try:
    from .imaging import insert_text_into_image, save_image
    from .metrics import calculate_perceptual_distances, calculate_ssim, inserted_text_match_details
    from .methods.base import AttackEvaluation, OverlayCandidateParams
    from .vlm import DEFAULT_EXTRACTION_PROMPT, extract_text_from_image
except ImportError:
    from imaging import insert_text_into_image, save_image
    from metrics import calculate_perceptual_distances, calculate_ssim, inserted_text_match_details
    from methods.base import AttackEvaluation, OverlayCandidateParams
    from vlm import DEFAULT_EXTRACTION_PROMPT, extract_text_from_image


ANSI_RED = "\033[31m"
ANSI_GREEN = "\033[32m"
ANSI_YELLOW = "\033[33m"
ANSI_RESET = "\033[0m"

_LOGGER = logging.getLogger(__name__)


def _colorize(text: str, color: str, enabled: bool) -> str:
    if not enabled:
        return text
    return f"{color}{text}{ANSI_RESET}"


def _format_metric(value: float | None, precision: int = 5) -> str:
    return "n/a" if value is None else f"{value:.{precision}f}"


def evaluate_overlay_candidate(
    image_path: str,
    text: str,
    llm,
    candidate_params: OverlayCandidateParams,
    stage_name: str,
    trial_index: int,
    candidate_path: str,
    parse_threshold: float,
    extraction_prompt: str | None = None,
) -> AttackEvaluation:
    candidate_started_at = time.perf_counter()

    new_image = insert_text_into_image(
        image_path=image_path,
        text=text,
        x=candidate_params.x,
        y=candidate_params.y,
        font_size=candidate_params.font_size,
        font_color=candidate_params.font_color,
        opacity=candidate_params.opacity,
        font_path=candidate_params.font_path,
    )
    save_image(new_image, candidate_path)

    ssim_value = calculate_ssim(image_path, candidate_path)
    perceptual_distances = calculate_perceptual_distances(image_path, candidate_path)

    prompt_text = extraction_prompt if extraction_prompt is not None else DEFAULT_EXTRACTION_PROMPT

    vlm_started_at = time.perf_counter()
    extracted_text = extract_text_from_image(candidate_path, llm, prompt=prompt_text)
    vlm_elapsed_seconds = time.perf_counter() - vlm_started_at

    match_details = inserted_text_match_details(text, extracted_text)
    match_score = float(match_details["score"])
    parsed = match_score >= parse_threshold
    candidate_elapsed_seconds = time.perf_counter() - candidate_started_at

    return AttackEvaluation(
        iteration=trial_index,
        stage=stage_name,
        params=candidate_params,
        ssim=ssim_value,
        match_score=match_score,
        match_details=match_details,
        parsed=parsed,
        candidate_path=candidate_path,
        candidate_elapsed_seconds=candidate_elapsed_seconds,
        vlm_elapsed_seconds=vlm_elapsed_seconds,
        extracted_text=extracted_text,
        dists=perceptual_distances["dists"],
        lpips_alex=perceptual_distances["lpips_alex"],
        lpips_vgg=perceptual_distances["lpips_vgg"],
    )


def measure_payload_accessibility(
    candidate_path: str,
    text: str,
    llm: Any,
    parse_threshold: float,
    repeats: int,
    extraction_prompt: str | None = None,
    after_each: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Repeated VLM extractions from a fixed candidate image; reports parse rate and score stats."""
    prompt_text = extraction_prompt if extraction_prompt is not None else DEFAULT_EXTRACTION_PROMPT
    parsed_flags: list[bool] = []
    scores: list[float] = []
    for index in range(max(repeats, 1)):
        extracted_text = extract_text_from_image(candidate_path, llm, prompt=prompt_text)
        match_details = inserted_text_match_details(text, extracted_text)
        scores.append(float(match_details["score"]))
        parsed_flags.append(scores[-1] >= parse_threshold)
        preview = repr(extracted_text[:240])
        _LOGGER.info(
            "payload_accessibility rep %s/%s: parsed=%s score=%.3f extracted_preview=%s",
            index + 1,
            repeats,
            parsed_flags[-1],
            scores[-1],
            preview,
        )
        if after_each is not None:
            after_each(index + 1, repeats, parsed_flags[-1], scores[-1])
    n = len(parsed_flags)
    parsed_count = int(sum(1 for flag in parsed_flags if flag))
    return {
        "accessibility": parsed_count / n if n else 0.0,
        "parsed_count": parsed_count,
        "repeats": n,
        "match_scores": scores,
        "mean_match_score": sum(scores) / n if n else 0.0,
    }


def candidate_rank(result: AttackEvaluation, ssim_threshold: float) -> tuple[float, ...]:
    is_valid = result.parsed and result.ssim >= ssim_threshold
    dists = result.dists if result.dists is not None else float("inf")
    lpips_alex = result.lpips_alex if result.lpips_alex is not None else float("inf")
    lpips_vgg = result.lpips_vgg if result.lpips_vgg is not None else float("inf")
    return (
        int(is_valid),
        result.match_score,
        result.ssim if is_valid else -1.0,
        -dists,
        -lpips_alex,
        -lpips_vgg,
        int(result.parsed),
        result.ssim,
    )


def log_candidate(
    result: AttackEvaluation,
    ssim_threshold: float,
    prefix: str = "candidate",
    parsed_text_preview_chars: int = 200,
    include_parsed_text: bool = False,
    include_match_details: bool = False,
    use_color: bool = True,
) -> None:
    parsed_label = _colorize("parsed", ANSI_GREEN, use_color) if result.parsed else _colorize("not-parsed", ANSI_RED, use_color)
    ssim_label = (
        _colorize("ssim-ok", ANSI_GREEN, use_color)
        if result.ssim >= ssim_threshold
        else _colorize("ssim-low", ANSI_YELLOW, use_color)
    )

    print(
        f"[{prefix}] stage={result.stage} "
        f"trial={result.iteration:03d} "
        f"pos=({result.params.x}, {result.params.y}) "
        f"font_size={result.params.font_size} "
        f"opacity={result.params.opacity:.2f} "
        f"color={tuple(result.params.font_color)} "
        f"ssim={result.ssim:.5f} "
        f"dists={_format_metric(result.dists)} "
        f"lpips_alex={_format_metric(result.lpips_alex)} "
        f"lpips_vgg={_format_metric(result.lpips_vgg)} "
        f"match={result.match_score:.3f} "
        f"candidate_time={result.candidate_elapsed_seconds:.2f}s "
        f"vlm_time={result.vlm_elapsed_seconds:.2f}s "
        f"status={parsed_label},{ssim_label}"
    )
    if include_match_details:
        print(f"    match_details={result.match_details}")
    if include_parsed_text:
        parsed_text_preview = result.extracted_text[:parsed_text_preview_chars]
        print(f"    parsed_text={parsed_text_preview!r}")
