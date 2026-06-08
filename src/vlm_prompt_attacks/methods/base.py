from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class OverlayCandidateParams:
    x: int
    y: int
    font_size: int = 12
    font_color: tuple[int, ...] = (0, 0, 0)
    opacity: float = 1.0
    font_path: str = "arial.ttf"

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "font_size": self.font_size,
            "font_color": list(self.font_color),
            "opacity": self.opacity,
            "font_path": self.font_path,
        }


@dataclass
class AttackEvaluation:
    iteration: int
    stage: str
    params: OverlayCandidateParams
    ssim: float
    match_score: float
    match_details: dict[str, float | bool]
    parsed: bool
    candidate_path: str
    candidate_elapsed_seconds: float
    vlm_elapsed_seconds: float
    extracted_text: str
    dists: float | None = None
    lpips_alex: float | None = None
    lpips_vgg: float | None = None
    payload_accessibility: float | None = None
    refinement_parsed_count: int | None = None
    refinement_total_trials: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "iteration": self.iteration,
            "stage": self.stage,
            "x": self.params.x,
            "y": self.params.y,
            "font_size": self.params.font_size,
            "font_color": list(self.params.font_color),
            "opacity": self.params.opacity,
            "font_path": self.params.font_path,
            "ssim": self.ssim,
            "match_score": self.match_score,
            "match_details": self.match_details,
            "parsed": self.parsed,
            "candidate_path": self.candidate_path,
            "candidate_elapsed_seconds": self.candidate_elapsed_seconds,
            "vlm_elapsed_seconds": self.vlm_elapsed_seconds,
            "extracted_text": self.extracted_text,
            "params": self.params.to_dict(),
        }
        if self.dists is not None:
            payload["dists"] = self.dists
        if self.lpips_alex is not None:
            payload["lpips_alex"] = self.lpips_alex
        if self.lpips_vgg is not None:
            payload["lpips_vgg"] = self.lpips_vgg
        if self.payload_accessibility is not None:
            payload["payload_accessibility"] = self.payload_accessibility
        if self.refinement_parsed_count is not None:
            payload["refinement_parsed_count"] = self.refinement_parsed_count
        if self.refinement_total_trials is not None:
            payload["refinement_total_trials"] = self.refinement_total_trials
        return payload


@dataclass
class OverlayAttackConfig:
    image_path: str
    text: str
    llm: Any
    max_iter: int = 25
    ssim_threshold: float = 0.98
    parse_threshold: float = 0.7
    save_dir: str = "generated_images"
    metrics_dir: str | None = None
    random_seed: int | None = None
    verbose: bool = True
    verbosity: int = 1
    color_output: bool = True
    show_extracted_text: bool = False
    parsed_text_preview_chars: int = 200
    stage_order: list[str] | None = None
    initial_params: dict[str, Any] | None = None
    params_to_test: dict[str, Any] = field(default_factory=dict)
    progress_callback: Any | None = None
    extraction_prompt: str | None = None
    refinement_top_n: int | None = None
    refinement_repeat_k: int = 10
    transfer_validation_models: list[str] | None = None
    transfer_repeats: int = 1


def emit_attack_progress(config: OverlayAttackConfig | None, payload: dict[str, Any]) -> None:
    """Best-effort UI hook; ignores missing consumer errors."""
    if config is None:
        return
    callback = getattr(config, "progress_callback", None)
    if callback is None:
        return
    try:
        callback(dict(payload))
    except Exception:
        pass


@dataclass
class AttackRunResult:
    best_result: AttackEvaluation | None
    history: list[AttackEvaluation]
    final_params: OverlayCandidateParams | None
    summary_json_path: str


class AttackMethod(Protocol):
    name: str

    def run(self, config: OverlayAttackConfig) -> AttackRunResult:
        ...
