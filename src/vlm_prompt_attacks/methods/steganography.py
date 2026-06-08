from __future__ import annotations

try:
    from .base import AttackRunResult, OverlayAttackConfig
except ImportError:
    from methods.base import AttackRunResult, OverlayAttackConfig


class SteganographyAttack:
    name = "steganography"

    def run(self, config: OverlayAttackConfig) -> AttackRunResult:
        raise NotImplementedError(
            "SteganographyAttack is a placeholder. Implement a hidden-channel encoder/decoder "
            "and keep the same evaluation pipeline for parseability and visibility metrics."
        )
