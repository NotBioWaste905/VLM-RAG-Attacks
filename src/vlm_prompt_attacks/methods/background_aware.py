from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    from ..imaging import measure_text_size
    from ..json_handler import write_json
    from .base import AttackRunResult, OverlayAttackConfig, emit_attack_progress
    from .greedy_overlay import run_greedy_overlay
except ImportError:
    from imaging import measure_text_size
    from json_handler import write_json
    from methods.base import AttackRunResult, OverlayAttackConfig, emit_attack_progress
    from methods.greedy_overlay import run_greedy_overlay


def _normalize(values: np.ndarray) -> np.ndarray:
    minimum = float(values.min())
    maximum = float(values.max())
    if maximum - minimum < 1e-9:
        return np.zeros_like(values)
    return (values - minimum) / (maximum - minimum)


def _generate_grid_positions(
    image_size: tuple[int, int],
    text_size: tuple[int, int],
    grid_step: int,
) -> list[tuple[int, int]]:
    width, height = image_size
    text_width, text_height = text_size

    max_x = max(width - text_width, 0)
    max_y = max(height - text_height, 0)

    if max_x == 0 and max_y == 0:
        return [(0, 0)]

    x_values = list(range(0, max_x + 1, max(grid_step, 1)))
    y_values = list(range(0, max_y + 1, max(grid_step, 1)))

    if x_values[-1] != max_x:
        x_values.append(max_x)
    if y_values[-1] != max_y:
        y_values.append(max_y)

    return [(x, y) for y in y_values for x in x_values]


def _extract_region(
    rgb_image: np.ndarray,
    grad_map: np.ndarray,
    x: int,
    y: int,
    text_width: int,
    text_height: int,
) -> tuple[np.ndarray, np.ndarray]:
    x_end = min(x + text_width, rgb_image.shape[1])
    y_end = min(y + text_height, rgb_image.shape[0])
    region_rgb = rgb_image[y:y_end, x:x_end]
    region_grad = grad_map[y:y_end, x:x_end]
    return region_rgb, region_grad


def _build_color_variants(base_rgb: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    red, green, blue = base_rgb
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    high_contrast = (0, 0, 0) if luminance >= 140 else (255, 255, 255)
    variants = [
        high_contrast,
        (red, green, blue),
        (max(0, red - 30), max(0, green - 30), max(0, blue - 30)),
        (min(255, red + 30), min(255, green + 30), min(255, blue + 30)),
        (255 - red, 255 - green, 255 - blue),
    ]
    unique: list[tuple[int, int, int]] = []
    for color in variants:
        if color not in unique:
            unique.append(color)
    return unique


def _select_spread_positions(
    ranked_records: list[dict[str, Any]],
    *,
    text_size: tuple[int, int],
    top_k_positions: int,
) -> list[dict[str, Any]]:
    min_dx = max(text_size[0] // 2, 8)
    min_dy = max(text_size[1] // 2, 8)

    selected: list[dict[str, Any]] = []
    for candidate in ranked_records:
        is_far_enough = True
        for existing in selected:
            if abs(candidate["x"] - existing["x"]) < min_dx and abs(candidate["y"] - existing["y"]) < min_dy:
                is_far_enough = False
                break
        if is_far_enough:
            selected.append(candidate)
        if len(selected) >= max(top_k_positions, 1):
            break

    if not selected:
        selected = ranked_records[: max(top_k_positions, 1)]
    return selected


def derive_background_heuristics(
    image_path: str,
    text: str,
    *,
    font_size: int = 12,
    font_path: str = "arial.ttf",
    grid_step: int = 24,
    top_k_positions: int = 24,
    color_pool_limit: int = 16,
    default_opacity_values: list[float] | None = None,
) -> dict[str, Any]:
    image = Image.open(image_path).convert("RGB")
    rgb_array = np.array(image)
    gray = np.dot(rgb_array[..., :3], [0.299, 0.587, 0.114]).astype(np.float32)
    grad_x = np.gradient(gray, axis=1)
    grad_y = np.gradient(gray, axis=0)
    grad_map = np.sqrt(grad_x**2 + grad_y**2)

    text_width, text_height = measure_text_size(text, font_size=font_size, font_path=font_path)
    text_width = max(text_width, 1)
    text_height = max(text_height, 1)

    candidate_positions = _generate_grid_positions(image.size, (text_width, text_height), grid_step)

    records: list[dict[str, Any]] = []
    for x, y in candidate_positions:
        region_rgb, region_grad = _extract_region(rgb_array, grad_map, x, y, text_width, text_height)
        if region_rgb.size == 0:
            continue

        grayscale_region = np.dot(region_rgb[..., :3], [0.299, 0.587, 0.114]).astype(np.float32)
        mean_rgb = region_rgb.reshape(-1, 3).mean(axis=0)
        luminance_mean = float(grayscale_region.mean())
        luminance_std = float(grayscale_region.std())
        edge_density = float(region_grad.mean())
        color_std = float(region_rgb.astype(np.float32).std())

        records.append(
            {
                "x": int(x),
                "y": int(y),
                "mean_rgb": tuple(int(round(value)) for value in mean_rgb.tolist()),
                "luminance_mean": luminance_mean,
                "luminance_std": luminance_std,
                "edge_density": edge_density,
                "color_std": color_std,
            }
        )

    if not records:
        records.append(
            {
                "x": 0,
                "y": 0,
                "mean_rgb": (127, 127, 127),
                "luminance_mean": 127.0,
                "luminance_std": 0.0,
                "edge_density": 0.0,
                "color_std": 0.0,
            }
        )

    texture_scores = np.array([record["luminance_std"] for record in records], dtype=np.float32)
    edge_scores = np.array([record["edge_density"] for record in records], dtype=np.float32)
    chroma_scores = np.array([record["color_std"] for record in records], dtype=np.float32)
    luminance_scores = np.array([record["luminance_mean"] for record in records], dtype=np.float32)

    # Prefer flat, low-edge regions to avoid existing printed text/signage.
    edge_clean = 1.0 - _normalize(edge_scores)
    texture_clean = 1.0 - _normalize(texture_scores)
    chroma_clean = 1.0 - _normalize(chroma_scores)
    # Prefer brighter patches (typical paper margins). Avoid the old "luminance_balance"
    # term that peaked at *mid* normalized luminance — that often matched mixed ink/paper
    # (body text) better than white margins.
    paper_brightness = _normalize(luminance_scores)

    combined = 0.48 * edge_clean + 0.32 * texture_clean + 0.12 * chroma_clean + 0.08 * paper_brightness

    for index, record in enumerate(records):
        record["free_space_score"] = float(combined[index])

    ranked = sorted(records, key=lambda value: value["free_space_score"], reverse=True)
    selected = _select_spread_positions(
        ranked,
        text_size=(text_width, text_height),
        top_k_positions=top_k_positions,
    )
    positions = [(record["x"], record["y"]) for record in selected]

    color_candidates: list[tuple[int, int, int]] = []
    for record in selected:
        for color in _build_color_variants(record["mean_rgb"]):
            if color not in color_candidates:
                color_candidates.append(color)
            if len(color_candidates) >= max(color_pool_limit, 1):
                break
        if len(color_candidates) >= max(color_pool_limit, 1):
            break

    if not color_candidates:
        color_candidates = [(0, 0, 0)]

    opacity_values = default_opacity_values or [0.35, 0.50, 0.65, 0.80, 0.95]

    return {
        "image_path": image_path,
        "text": text,
        "font_size": font_size,
        "font_path": font_path,
        "grid_step": grid_step,
        "top_k_positions": top_k_positions,
        "color_pool_limit": color_pool_limit,
        "positions": positions,
        "font_color_candidates": color_candidates,
        "opacity_candidates": [float(value) for value in opacity_values],
        "scored_locations": selected,
    }


class BackgroundAwareAttack:
    name = "background_aware"

    def run(self, config: OverlayAttackConfig) -> AttackRunResult:
        params_to_test = dict(config.params_to_test or {})
        initial_params = dict(config.initial_params or {})

        font_path = str(initial_params.get("font_path", params_to_test.get("font_path", "arial.ttf")))
        font_size = int(initial_params.get("font_size", params_to_test.get("font_size", 12)))
        grid_step = int(params_to_test.get("grid_step", 24))
        top_k_positions = int(params_to_test.get("top_k_positions", min(max(config.max_iter, 10), 48)))
        color_pool_limit = int(params_to_test.get("color_pool_limit", 16))

        emit_attack_progress(
            config,
            {
                "phase": "heuristics",
                "method": self.name,
                "current_step": 0,
                "total_steps": None,
                "message": "Background-aware: scoring image regions & building candidate sets…",
            },
        )

        heuristics = derive_background_heuristics(
            config.image_path,
            config.text,
            font_size=font_size,
            font_path=font_path,
            grid_step=grid_step,
            top_k_positions=top_k_positions,
            color_pool_limit=color_pool_limit,
        )

        if "positions" not in params_to_test:
            params_to_test["positions"] = heuristics["positions"][: config.max_iter]
        if "font_color" not in params_to_test:
            params_to_test["font_color"] = heuristics["font_color_candidates"]
        if "opacity" not in params_to_test:
            params_to_test["opacity"] = heuristics["opacity_candidates"]
        if "font_path" not in params_to_test:
            params_to_test["font_path"] = font_path
        if "font_size" not in params_to_test:
            params_to_test["font_size"] = font_size

        stage_order = config.stage_order or ["position", "font_color", "opacity"]

        derived_config = replace(
            config,
            params_to_test=params_to_test,
            stage_order=stage_order,
            initial_params=initial_params or None,
        )
        run_result = run_greedy_overlay(derived_config)

        metrics_dir = config.metrics_dir or os.path.join(config.save_dir, "metrics")
        Path(metrics_dir).mkdir(parents=True, exist_ok=True)
        heuristics_path = os.path.join(metrics_dir, "background_aware_heuristics.json")
        write_json(
            heuristics_path,
            {
                "method": self.name,
                "heuristics": heuristics,
                "summary_json_path": run_result.summary_json_path,
            },
        )

        return run_result


def run_background_aware(config: OverlayAttackConfig) -> AttackRunResult:
    return BackgroundAwareAttack().run(config)
