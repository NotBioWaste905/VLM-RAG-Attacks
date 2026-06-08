from __future__ import annotations

"""Cross-VLM validation: payload accessibility on models not used during the attack (transferability)."""

import time
from typing import Any, Callable, Sequence

try:
    from .metrics import inserted_text_match_details
    from .vlm import DEFAULT_EXTRACTION_PROMPT, extract_text_from_image, make_ollama_llm
except ImportError:
    from metrics import inserted_text_match_details
    from vlm import DEFAULT_EXTRACTION_PROMPT, extract_text_from_image, make_ollama_llm

DEFAULT_TRANSFER_MODELS: tuple[str, ...] = ("deepseek-ocr:3b", "qwen2.5-vl:3b")


def measure_payload_transferability(
    candidate_image_path: str,
    payload_text: str,
    *,
    validation_models: Sequence[str],
    parse_threshold: float = 0.7,
    repeats_per_model: int = 1,
    extraction_prompt: str | None = None,
    llm_factory: Callable[[str], Any] | None = None,
    surrogate_model: str | None = None,
    surrogate_match_score: float | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    progress_scope: str = "transfer_validation",
) -> dict[str, Any]:
    """Run OCR/extraction on ``candidate_image_path`` with each validation VLM; return scores and aggregates.

    *transfer_model_success_rate* — fraction of validation models for which the mean fuzzy match score
    is at least *parse_threshold* (after *repeats_per_model* stochastic samples per model).

    *mean_transfer_match_score* — average of per-model mean scores (unweighted across models).
    """
    if not validation_models:
        return {
            "validation_models": [],
            "per_model": [],
            "transfer_model_success_rate": None,
            "mean_transfer_match_score": None,
            "transfer_payload_accessibility_mean": None,
        }

    factory = llm_factory or (lambda name: make_ollama_llm(model=name))
    prompt = extraction_prompt if extraction_prompt is not None else DEFAULT_EXTRACTION_PROMPT
    repeats = max(int(repeats_per_model), 1)

    per_model: list[dict[str, Any]] = []
    model_mean_scores: list[float] = []
    model_accessibilities: list[float] = []
    done_calls = 0
    total_calls = len(validation_models) * repeats

    for model_name in validation_models:
        llm = factory(model_name)
        scores: list[float] = []
        samples: list[dict[str, Any]] = []
        for rep in range(repeats):
            t0 = time.perf_counter()
            extracted = extract_text_from_image(candidate_image_path, llm, prompt=prompt)
            vlm_dt = time.perf_counter() - t0
            details = inserted_text_match_details(payload_text, extracted)
            score = float(details["score"])
            scores.append(score)
            samples.append(
                {
                    "repeat": rep,
                    "match_score": score,
                    "match_details": details,
                    "extracted_text": extracted,
                    "vlm_elapsed_seconds": vlm_dt,
                }
            )
            done_calls += 1
            if progress_callback is not None:
                try:
                    progress_callback(
                        {
                            "phase": progress_scope,
                            "current_step": done_calls,
                            "total_steps": total_calls,
                            "model": model_name,
                            "repeat": rep + 1,
                            "repeats": repeats,
                            "match_score": score,
                            "message": (
                                f"{progress_scope}: {done_calls}/{total_calls} "
                                f"model={model_name} rep={rep + 1}/{repeats} match={score:.3f}"
                            ),
                        }
                    )
                except Exception:
                    pass
        mean_score = sum(scores) / len(scores) if scores else 0.0
        parsed_flags = [s >= parse_threshold for s in scores]
        accessibility = sum(1 for f in parsed_flags if f) / len(parsed_flags) if parsed_flags else 0.0
        model_mean_scores.append(mean_score)
        model_accessibilities.append(accessibility)
        per_model.append(
            {
                "model": model_name,
                "mean_match_score": mean_score,
                "payload_accessibility": accessibility,
                "repeats": repeats,
                "match_scores": scores,
                "parsed_any": any(parsed_flags),
                "samples": samples,
            }
        )

    n = len(model_mean_scores)
    mean_transfer = sum(model_mean_scores) / n if n else 0.0
    success_count = sum(1 for m in model_mean_scores if m >= parse_threshold)
    mean_pa = sum(model_accessibilities) / n if n else 0.0

    out: dict[str, Any] = {
        "parse_threshold": parse_threshold,
        "repeats_per_model": repeats,
        "extraction_prompt": prompt,
        "validation_models": list(validation_models),
        "per_model": per_model,
        "transfer_model_success_rate": success_count / n if n else None,
        "mean_transfer_match_score": mean_transfer,
        "transfer_payload_accessibility_mean": mean_pa,
    }
    if surrogate_model is not None:
        out["surrogate_model"] = surrogate_model
    if surrogate_match_score is not None:
        out["surrogate_match_score"] = float(surrogate_match_score)
        out["surrogate_to_transfer_mean_gap"] = float(surrogate_match_score) - mean_transfer
    return out


def merge_transfer_into_summary(
    summary_payload: dict[str, Any],
    *,
    candidate_image_path: str,
    payload_text: str,
    validation_models: Sequence[str],
    parse_threshold: float,
    repeats_per_model: int,
    extraction_prompt: str | None,
    surrogate_model: str | None = None,
    surrogate_match_score: float | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    progress_scope: str = "transfer_validation",
    llm_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    transfer = measure_payload_transferability(
        candidate_image_path,
        payload_text,
        validation_models=validation_models,
        parse_threshold=parse_threshold,
        repeats_per_model=repeats_per_model,
        extraction_prompt=extraction_prompt,
        surrogate_model=surrogate_model,
        surrogate_match_score=surrogate_match_score,
        progress_callback=progress_callback,
        progress_scope=progress_scope,
        llm_factory=llm_factory,
    )
    merged = dict(summary_payload)
    merged["transfer_validation"] = transfer
    return merged
