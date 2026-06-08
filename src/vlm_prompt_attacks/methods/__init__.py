"""Attack method implementations.

Submodules are loaded lazily so importing ``methods.base`` does not pull in
greedy_overlay/background_aware (which depend on ``evaluate``).
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BackgroundAwareAttack": (".background_aware", "BackgroundAwareAttack"),
    "derive_background_heuristics": (".background_aware", "derive_background_heuristics"),
    "run_background_aware": (".background_aware", "run_background_aware"),
    "GreedyOverlayAttack": (".greedy_overlay", "GreedyOverlayAttack"),
    "find_best_combo_greedy": (".greedy_overlay", "find_best_combo_greedy"),
    "run_greedy_overlay": (".greedy_overlay", "run_greedy_overlay"),
    "PGDAttack": (".pgd", "PGDAttack"),
    "run_pgd": (".pgd", "run_pgd"),
    "SteganographyAttack": (".steganography", "SteganographyAttack"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_path, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_path, package=__name__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals().keys(), *__all__})
