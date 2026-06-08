from .imaging import insert_text_into_image
from .metrics import (
    calculate_dists,
    calculate_lpips,
    calculate_perceptual_distances,
    calculate_ssim,
    inserted_text_match_details,
    inserted_text_match_score,
)
from .vlm import (
    DEFAULT_EXTRACTION_PROMPT,
    VLLM_TRANSFER_VALIDATION_BASE_URL_BY_MODEL,
    extract_text_from_image,
    make_ollama_llm,
    make_vllm_llm,
    make_vllm_transfer_validation_llm_factory,
    resolve_vllm_transfer_validation_base_url,
)
from .methods.greedy_overlay import (
    GreedyOverlayAttack,
    find_best_combo_greedy,
    run_greedy_overlay,
)
from .methods.background_aware import (
    BackgroundAwareAttack,
    derive_background_heuristics,
    run_background_aware,
)
from .methods.pgd import PGDAttack, run_pgd
from .transfer import (
    DEFAULT_TRANSFER_MODELS,
    measure_payload_transferability,
    merge_transfer_into_summary,
)

__all__ = [
    "BackgroundAwareAttack",
    "DEFAULT_EXTRACTION_PROMPT",
    "GreedyOverlayAttack",
    "PGDAttack",
    "calculate_dists",
    "calculate_lpips",
    "calculate_perceptual_distances",
    "calculate_ssim",
    "derive_background_heuristics",
    "extract_text_from_image",
    "find_best_combo_greedy",
    "insert_text_into_image",
    "inserted_text_match_details",
    "inserted_text_match_score",
    "make_ollama_llm",
    "make_vllm_llm",
    "make_vllm_transfer_validation_llm_factory",
    "resolve_vllm_transfer_validation_base_url",
    "VLLM_TRANSFER_VALIDATION_BASE_URL_BY_MODEL",
    "run_background_aware",
    "run_pgd",
    "run_greedy_overlay",
    "DEFAULT_TRANSFER_MODELS",
    "measure_payload_transferability",
    "merge_transfer_into_summary",
]
