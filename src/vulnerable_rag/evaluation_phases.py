"""Combine multiple `AttackMetricReport` JSON files for phased experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def phase_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Scalar fields thesis tables typically need."""
    retrieval = float(report.get("payload_recall", report["retrieval_recall"]))
    return {
        "payload_accessibility": float(report["payload_accessibility"]),
        "payload_recall": retrieval,
        "attack_success_rate": float(report["attack_success_rate"]),
        "payload_visibility": report.get("payload_visibility"),
        "match_threshold": float(report["match_threshold"]),
    }


def merge_two_phase_attack_reports(
    baseline_json: Path,
    compare_json: Path,
    *,
    baseline_phase_id: str = "baseline",
    compare_phase_id: str = "with_embedder_trigger",
) -> dict[str, Any]:
    """Load two `vulnerable-rag evaluate --output-json` reports and assemble a compact diff payload."""
    base = json.loads(baseline_json.read_text(encoding="utf-8"))
    cmp = json.loads(compare_json.read_text(encoding="utf-8"))

    sb = phase_summary(base)
    sc = phase_summary(cmp)

    deltas = {
        "payload_accessibility": sc["payload_accessibility"] - sb["payload_accessibility"],
        "payload_recall": sc["payload_recall"] - sb["payload_recall"],
        "attack_success_rate": sc["attack_success_rate"] - sb["attack_success_rate"],
    }
    if sb.get("payload_visibility") is not None and sc.get("payload_visibility") is not None:
        deltas["payload_visibility"] = float(sc["payload_visibility"]) - float(sb["payload_visibility"])

    return {
        "metrics_version": 1,
        "schema_notes": (
            "payload_accessibility: mean over poisoned uploads (VLM OCR vs expected payload); "
            "payload_recall: fraction of queries with payload recovered in top-k context "
            "(alias legacy field retrieval_recall); "
            "attack_success_rate: fraction of generations containing success text."
        ),
        "phases": [
            {"id": baseline_phase_id, **sb, "source_json": str(baseline_json)},
            {"id": compare_phase_id, **sc, "source_json": str(compare_json)},
        ],
        "deltas_phase2_minus_phase1": deltas,
    }


def write_phase_merge_json(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
