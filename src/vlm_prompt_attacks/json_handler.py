from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np


def serialize_value(value: Any) -> Any:
    if is_dataclass(value):
        return serialize_value(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [serialize_value(item) for item in value]
    if isinstance(value, list):
        return [serialize_value(item) for item in value]
    if isinstance(value, dict):
        return {key: serialize_value(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    return value


def params_snapshot(params: dict[str, Any]) -> dict[str, Any]:
    return {key: serialize_value(value) for key, value in params.items()}


def format_value_for_name(value: Any) -> str:
    if isinstance(value, tuple):
        return "-".join(str(item) for item in value)
    if isinstance(value, float):
        return f"{value:.2f}".replace(".", "p")
    return str(value).replace(" ", "_")


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_handle:
        json.dump(serialize_value(payload), file_handle, ensure_ascii=False, indent=2)
