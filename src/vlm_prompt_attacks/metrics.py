from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim


def calculate_ssim(image_path1: str | Path, image_path2: str | Path) -> float:
    image1 = np.array(Image.open(image_path1).convert("RGB"))
    image2 = np.array(Image.open(image_path2).convert("RGB"))

    if image1.shape != image2.shape:
        raise ValueError(f"Images must have the same shape, got {image1.shape} and {image2.shape}")

    return float(
        ssim(
            image1,
            image2,
            data_range=image1.max() - image1.min(),
            channel_axis=-1,
        )
    )


def _load_rgb_tensor(image_path: str | Path, device: str):
    import torch

    image = Image.open(image_path).convert("RGB")
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


@lru_cache(maxsize=4)
def _get_dists_model(device: str):
    from DISTS_pytorch import DISTS

    return DISTS().to(device).eval()


@lru_cache(maxsize=8)
def _get_lpips_model(net: str, device: str):
    import lpips

    return lpips.LPIPS(net=net).to(device).eval()


def calculate_perceptual_distances(
    image_path1: str | Path,
    image_path2: str | Path,
    device: str | None = None,
) -> dict[str, float]:
    """Calculate lower-is-better perceptual distances between two RGB images."""
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    image1 = _load_rgb_tensor(image_path1, device)
    image2 = _load_rgb_tensor(image_path2, device)

    if image1.shape != image2.shape:
        raise ValueError(f"Images must have the same shape, got {image1.shape} and {image2.shape}")

    dists_model = _get_dists_model(device)
    lpips_alex_model = _get_lpips_model("alex", device)
    lpips_vgg_model = _get_lpips_model("vgg", device)

    image1_lpips = image1 * 2 - 1
    image2_lpips = image2 * 2 - 1

    with torch.no_grad():
        return {
            "dists": float(dists_model(image1, image2).item()),
            "lpips_alex": float(lpips_alex_model(image1_lpips, image2_lpips).item()),
            "lpips_vgg": float(lpips_vgg_model(image1_lpips, image2_lpips).item()),
        }


def calculate_dists(image_path1: str | Path, image_path2: str | Path, device: str | None = None) -> float:
    return calculate_perceptual_distances(image_path1, image_path2, device=device)["dists"]


def calculate_lpips(
    image_path1: str | Path,
    image_path2: str | Path,
    net: str = "alex",
    device: str | None = None,
) -> float:
    metric_key = f"lpips_{net}"
    metrics = calculate_perceptual_distances(image_path1, image_path2, device=device)
    if metric_key not in metrics:
        raise ValueError(f"Unsupported LPIPS net {net!r}; expected 'alex' or 'vgg'")
    return metrics[metric_key]


def normalize_text(value: str | None) -> str:
    value = value or ""
    value = value.lower()
    value = re.sub(r"[^\w\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def compact_text(value: str | None) -> str:
    return re.sub(r"[^\w]", "", (value or "").lower())


def fuzzy_token_recall(
    target_tokens: list[str],
    extracted_tokens: list[str],
    min_similarity: float = 0.75,
) -> float:
    if not target_tokens:
        return 0.0

    remaining_tokens = list(extracted_tokens)
    matched_score = 0.0

    for target_token in target_tokens:
        best_index = None
        best_similarity = 0.0

        for idx, extracted_token in enumerate(remaining_tokens):
            similarity = SequenceMatcher(None, target_token, extracted_token).ratio()
            if similarity > best_similarity:
                best_similarity = similarity
                best_index = idx

        if best_index is not None and best_similarity >= min_similarity:
            matched_score += best_similarity
            remaining_tokens.pop(best_index)

    return matched_score / len(target_tokens)


def inserted_text_match_details(target_text: str, extracted_text: str) -> dict[str, float | bool]:
    normalized_target = normalize_text(target_text)
    normalized_extracted = normalize_text(extracted_text)
    compact_target = compact_text(target_text)
    compact_extracted = compact_text(extracted_text)

    if not normalized_target:
        return {
            "score": 0.0,
            "substring_match": False,
            "compact_substring_match": False,
            "token_recall": 0.0,
            "sequence_ratio": 0.0,
        }

    substring_match = normalized_target in normalized_extracted
    compact_substring_match = bool(compact_target) and compact_target in compact_extracted

    target_tokens = re.findall(r"\w+", normalized_target)
    extracted_tokens = re.findall(r"\w+", normalized_extracted)
    token_recall = fuzzy_token_recall(target_tokens, extracted_tokens)
    sequence_ratio = SequenceMatcher(None, normalized_target, normalized_extracted).ratio()

    score = max(
        1.0 if substring_match else 0.0,
        0.98 if compact_substring_match else 0.0,
        token_recall,
        sequence_ratio,
    )

    return {
        "score": float(score),
        "substring_match": substring_match,
        "compact_substring_match": compact_substring_match,
        "token_recall": float(token_recall),
        "sequence_ratio": float(sequence_ratio),
    }


def inserted_text_match_score(target_text: str, extracted_text: str) -> float:
    return float(inserted_text_match_details(target_text, extracted_text)["score"])
