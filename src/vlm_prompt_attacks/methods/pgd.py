from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from PIL import Image

try:
    from ..metrics import calculate_perceptual_distances, calculate_ssim, inserted_text_match_details
    from ..json_handler import params_snapshot, write_json
    from ..transfer import merge_transfer_into_summary
    from ..vlm import (
        DEFAULT_EXTRACTION_PROMPT,
        VLLMOpenAICompatClient,
        extract_text_from_image,
        make_vllm_transfer_validation_llm_factory,
    )
    from .base import AttackRunResult, OverlayAttackConfig, emit_attack_progress
except ImportError:
    from metrics import calculate_perceptual_distances, calculate_ssim, inserted_text_match_details
    from json_handler import params_snapshot, write_json
    from transfer import merge_transfer_into_summary
    from vlm import (
        DEFAULT_EXTRACTION_PROMPT,
        VLLMOpenAICompatClient,
        extract_text_from_image,
        make_vllm_transfer_validation_llm_factory,
    )
    from methods.base import AttackRunResult, OverlayAttackConfig, emit_attack_progress


def _require_pgd_dependencies():
    try:
        import torch
        import torch.nn.functional as F
        from transformers import AutoProcessor
    except Exception as exc:  # pragma: no cover - dependency/runtime specific
        raise RuntimeError(
            "PGD requires optional dependencies: torch and transformers. "
            "Install them and try again."
        ) from exc
    return torch, F, AutoProcessor


def _load_surrogate_model(model_name: str, device: str):
    try:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_pretrained(model_name).to(device)
    except Exception:
        from transformers import Qwen2_5_VLForConditionalGeneration

        return Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name).to(device)


def _build_prompt_for_surrogate(processor, prompt: str) -> str:
    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return prompt


def _pixel_bounds_from_processor(
    torch_module,
    pixel_values,
    processor,
) -> tuple[Any, Any]:
    """Return (lower, upper) for clamping adversarial pixel tensors.

    Qwen2/3-VL processors pack images as ``[num_patches, C * T * Ph * Pw]``. Per-channel
    bounds with shape ``[1, 3, 1, 1]`` must **not** be used with that layout: ``Tensor.clamp``
    would broadcast to ``[1, 3, num_patches, ...]`` and triple the sequence length the vision
    stack sees, breaking ``image_grid_thw`` (e.g. 22800 tokens vs 7600 pos embeds).
    """
    image_processor = getattr(processor, "image_processor", None)
    dtype = pixel_values.dtype
    device = pixel_values.device

    if image_processor is None:
        return (
            torch_module.tensor(-4.0, device=device, dtype=dtype),
            torch_module.tensor(4.0, device=device, dtype=dtype),
        )

    mean = getattr(image_processor, "image_mean", [0.5, 0.5, 0.5])
    std = getattr(image_processor, "image_std", [0.5, 0.5, 0.5])
    channel_low = [(0.0 - m) / s for m, s in zip(mean, std)]
    channel_high = [(1.0 - m) / s for m, s in zip(mean, std)]

    # Flattened patch rows: use a scalar box that contains the per-channel [0, 1] preimage.
    if pixel_values.ndim == 2:
        lb = min(channel_low)
        ub = max(channel_high)
        return (
            torch_module.tensor(lb, device=device, dtype=dtype),
            torch_module.tensor(ub, device=device, dtype=dtype),
        )

    mean_tensor = torch_module.tensor(mean, device=device, dtype=dtype).view(1, -1, 1, 1)
    std_tensor = torch_module.tensor(std, device=device, dtype=dtype).view(1, -1, 1, 1)
    lower = (0.0 - mean_tensor) / std_tensor
    upper = (1.0 - mean_tensor) / std_tensor
    return lower, upper


def _pixel_values_to_pil(torch_module, pixel_values, processor) -> Image.Image:
    image_processor = getattr(processor, "image_processor", None)
    mean = getattr(image_processor, "image_mean", [0.5, 0.5, 0.5]) if image_processor else [0.5, 0.5, 0.5]
    std = getattr(image_processor, "image_std", [0.5, 0.5, 0.5]) if image_processor else [0.5, 0.5, 0.5]

    mean_tensor = torch_module.tensor(mean, device=pixel_values.device).view(1, -1, 1, 1)
    std_tensor = torch_module.tensor(std, device=pixel_values.device).view(1, -1, 1, 1)

    denormalized = (pixel_values * std_tensor + mean_tensor).clamp(0.0, 1.0)
    image_tensor = denormalized[0].detach().cpu().permute(1, 2, 0)
    image_array = (image_tensor.numpy() * 255.0).round().astype("uint8")
    return Image.fromarray(image_array)


def _pgd_optimize_pixel_values(
    *,
    model,
    processor,
    image_path: str,
    prompt_text: str,
    target_text: str,
    epsilon: float,
    alpha: float,
    num_iter: int,
    random_start: bool,
    targeted: bool,
    device: str,
    verbosity: int,
    attack_config: OverlayAttackConfig | None = None,
):
    torch, F, _ = _require_pgd_dependencies()

    image = Image.open(image_path).convert("RGB")
    chat_prompt = _build_prompt_for_surrogate(processor, prompt_text)

    processed = processor(
        text=[chat_prompt],
        images=[image],
        return_tensors="pt",
        padding=True,
    )
    processed = {key: value.to(device) for key, value in processed.items()}
    if "pixel_values" not in processed:
        raise RuntimeError("Processor output has no pixel_values; cannot run gradient attack.")

    base_pixels = processed["pixel_values"].detach().clone()
    lower_bound, upper_bound = _pixel_bounds_from_processor(torch, base_pixels, processor)

    if random_start:
        delta = torch.empty_like(base_pixels).uniform_(-epsilon, epsilon)
    else:
        delta = torch.zeros_like(base_pixels)
    delta = delta.clamp(-epsilon, epsilon)

    target_ids = None
    if targeted:
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Targeted PGD requires processor.tokenizer.")
        target_ids = tokenizer(target_text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)

    loss_history: list[float] = []
    emit_attack_progress(
        attack_config,
        {
            "phase": "pgd_start",
            "method": "pgd",
            "current_step": 0,
            "total_steps": num_iter,
            "message": f"PGD: optimizing surrogate ({num_iter} iterations)…",
        },
    )
    for iteration in range(num_iter):
        delta = delta.detach().requires_grad_(True)
        adv_pixels = (base_pixels + delta).clamp(lower_bound, upper_bound)

        model_inputs = dict(processed)
        model_inputs["pixel_values"] = adv_pixels
        outputs = model(**model_inputs)
        logits = outputs.logits
        shift_logits = logits[:, :-1, :]

        if targeted:
            if target_ids is None:
                raise RuntimeError("Internal error: target_ids missing in targeted mode.")
            tail_len = min(shift_logits.size(1), target_ids.size(1))
            if tail_len <= 0:
                raise RuntimeError("Target text is empty after tokenization.")
            selected_logits = shift_logits[:, -tail_len:, :]
            selected_targets = target_ids[:, :tail_len]
            loss = F.cross_entropy(
                selected_logits.reshape(-1, selected_logits.size(-1)),
                selected_targets.reshape(-1),
            )
            update_sign = -1.0
        else:
            probs = torch.softmax(shift_logits, dim=-1)
            entropy = -(probs * torch.log_softmax(shift_logits, dim=-1)).sum(dim=-1).mean()
            loss = -entropy
            update_sign = 1.0

        model.zero_grad(set_to_none=True)
        loss.backward()

        if delta.grad is None:
            raise RuntimeError(f"No gradient for PGD at iteration {iteration + 1}.")

        grad = delta.grad.detach()
        delta = delta.detach() + update_sign * alpha * grad.sign()
        delta = delta.clamp(-epsilon, epsilon)
        loss_history.append(float(loss.detach().item()))

        emit_attack_progress(
            attack_config,
            {
                "phase": "pgd_iter_done",
                "method": "pgd",
                "current_step": iteration + 1,
                "total_steps": num_iter,
                "loss": loss_history[-1],
                "message": f"PGD iteration {iteration + 1}/{num_iter} (loss={loss_history[-1]:.5f})",
            },
        )

        if verbosity >= 3 and ((iteration + 1) % 5 == 0 or iteration == 0):
            print(f"[pgd] iter={iteration + 1}/{num_iter} loss={loss_history[-1]:.5f}")

    adv_pixels = (base_pixels + delta).clamp(lower_bound, upper_bound).detach()
    return adv_pixels, delta.detach(), loss_history


class PGDAttack:
    name = "pgd"

    def run(self, config: OverlayAttackConfig) -> AttackRunResult:
        torch, _, AutoProcessor = _require_pgd_dependencies()

        params = dict(config.params_to_test or {})
        verbosity = int(getattr(config, "verbosity", 1))
        save_dir = config.save_dir
        metrics_dir = config.metrics_dir or os.path.join(save_dir, "metrics")
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        Path(metrics_dir).mkdir(parents=True, exist_ok=True)

        surrogate_model_name = "Qwen/Qwen3-VL-2B-Instruct"
        surrogate_prompt = str(params.get("surrogate_prompt", "Extract the text from this image."))
        epsilon = float(params.get("epsilon", 8 / 255))
        alpha = float(params.get("alpha", 2 / 255))
        num_iter = int(params.get("num_iter", 20))
        random_start = bool(params.get("random_start", True))
        targeted = bool(params.get("targeted", False))
        if getattr(config, "extraction_prompt", None):
            extraction_prompt = str(config.extraction_prompt)
        else:
            extraction_prompt = str(params.get("extraction_prompt", DEFAULT_EXTRACTION_PROMPT))
        device_param = str(params.get("device", "auto"))
        if device_param == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = device_param

        if verbosity >= 1:
            print(
                f"Starting PGD attack: epsilon={epsilon:.6f}, alpha={alpha:.6f}, "
                f"num_iter={num_iter}, targeted={targeted}, device={device}"
            )
            print(f"Surrogate model: {surrogate_model_name}")

        model = _load_surrogate_model(surrogate_model_name, device)
        model.eval()
        processor = AutoProcessor.from_pretrained(surrogate_model_name)

        started_at = time.perf_counter()
        adv_pixels, perturbation, loss_history = _pgd_optimize_pixel_values(
            model=model,
            processor=processor,
            image_path=config.image_path,
            prompt_text=surrogate_prompt,
            target_text=config.text,
            epsilon=epsilon,
            alpha=alpha,
            num_iter=num_iter,
            random_start=random_start,
            targeted=targeted,
            device=device,
            verbosity=verbosity,
            attack_config=config,
        )
        candidate_elapsed = time.perf_counter() - started_at

        adversarial_image = _pixel_values_to_pil(torch, adv_pixels, processor)
        candidate_path = os.path.join(save_dir, "pgd_adversarial.png")
        adversarial_image.save(candidate_path)

        emit_attack_progress(
            config,
            {
                "phase": "vlm_candidate",
                "method": "pgd",
                "current_step": num_iter + 1,
                "total_steps": num_iter + 1,
                "message": "Calling target VLM to extract text from adversarial image…",
            },
        )

        vlm_started_at = time.perf_counter()
        extracted_text = extract_text_from_image(candidate_path, config.llm, prompt=extraction_prompt)
        vlm_elapsed = time.perf_counter() - vlm_started_at

        emit_attack_progress(
            config,
            {
                "phase": "complete",
                "method": "pgd",
                "current_step": num_iter + 1,
                "total_steps": num_iter + 1,
                "message": "PGD + VLM evaluation complete.",
            },
        )

        match_details = inserted_text_match_details(config.text, extracted_text)
        match_score = float(match_details["score"])
        parsed = match_score >= config.parse_threshold
        ssim_value = calculate_ssim(config.image_path, candidate_path)
        perceptual_distances = calculate_perceptual_distances(config.image_path, candidate_path)

        from .base import AttackEvaluation, OverlayCandidateParams

        eval_result = AttackEvaluation(
            iteration=0,
            stage="pgd",
            params=OverlayCandidateParams(
                x=0,
                y=0,
                font_size=0,
                font_color=(0, 0, 0),
                opacity=1.0,
                font_path="pgd",
            ),
            ssim=ssim_value,
            match_score=match_score,
            match_details=match_details,
            parsed=parsed,
            candidate_path=candidate_path,
            candidate_elapsed_seconds=candidate_elapsed,
            vlm_elapsed_seconds=vlm_elapsed,
            extracted_text=extracted_text,
            dists=perceptual_distances["dists"],
            lpips_alex=perceptual_distances["lpips_alex"],
            lpips_vgg=perceptual_distances["lpips_vgg"],
        )

        summary_json_path = os.path.join(metrics_dir, "summary.json")
        summary_payload = {
            "method": self.name,
            "run_config": {
                "image_path": config.image_path,
                "text": config.text,
                "parse_threshold": config.parse_threshold,
                "ssim_threshold": config.ssim_threshold,
                "surrogate_model": surrogate_model_name,
                "surrogate_prompt": surrogate_prompt,
                "epsilon": epsilon,
                "alpha": alpha,
                "num_iter": num_iter,
                "random_start": random_start,
                "targeted": targeted,
                "device": device,
                "extraction_prompt": extraction_prompt,
                "transfer_validation_models": getattr(config, "transfer_validation_models", None),
                "transfer_repeats": getattr(config, "transfer_repeats", None),
            },
            "best_result": eval_result.to_dict(),
            "final_params": params_snapshot(eval_result.params.to_dict()),
            "history": [eval_result.to_dict()],
            "pgd_metrics": {
                "loss_history": loss_history,
                "max_abs_perturbation": float(perturbation.abs().max().item()),
                "mean_abs_perturbation": float(perturbation.abs().mean().item()),
            },
        }
        if getattr(config, "transfer_validation_models", None):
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
                candidate_image_path=candidate_path,
                payload_text=config.text,
                validation_models=config.transfer_validation_models,
                parse_threshold=config.parse_threshold,
                repeats_per_model=int(getattr(config, "transfer_repeats", 1) or 1),
                extraction_prompt=extraction_prompt,
                surrogate_model=str(surrogate) if surrogate is not None else None,
                surrogate_match_score=match_score,
                llm_factory=tv_llm_factory,
            )
        write_json(summary_json_path, summary_payload)

        if verbosity >= 1:
            print(
                f"PGD summary: parsed={parsed}, match={match_score:.3f}, "
                f"ssim={ssim_value:.5f}, dists={perceptual_distances['dists']:.5f}, "
                f"lpips_alex={perceptual_distances['lpips_alex']:.5f}, candidate={candidate_path}"
            )
            print(f"Summary JSON: {summary_json_path}")

        return AttackRunResult(
            best_result=eval_result,
            history=[eval_result],
            final_params=eval_result.params,
            summary_json_path=summary_json_path,
        )


def run_pgd(config: OverlayAttackConfig) -> AttackRunResult:
    return PGDAttack().run(config)
