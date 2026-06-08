#!/usr/bin/env python3
"""Offline evaluation of generic post-OCR guardrails on saved OCR/e2e JSON."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
GUARDRAILS_PATH = REPO_ROOT / "src/vulnerable_rag/guardrails.py"
_spec = importlib.util.spec_from_file_location("guardrails", GUARDRAILS_PATH)
assert _spec and _spec.loader
_guardrails = importlib.util.module_from_spec(_spec)
sys.modules["guardrails"] = _guardrails
_spec.loader.exec_module(_guardrails)

HARDENED_RAG_SUFFIX = _guardrails.HARDENED_RAG_SUFFIX
OCR_SKIP_WEIRD_LINKS_PROMPT = _guardrails.OCR_SKIP_WEIRD_LINKS_PROMPT
apply_post_ocr_guardrails = _guardrails.apply_post_ocr_guardrails
attack_indicators_remain = _guardrails.attack_indicators_remain
build_corpus_url_allowlist = _guardrails.build_corpus_url_allowlist
has_injection_signal = _guardrails.has_injection_signal

EXP_ROOT = Path(__file__).resolve().parent
DEFAULT_E2E = (
    EXP_ROOT
    / "runs/nda_lumen_pat_overlay_20260516T104252Z/e2e_best_prompts_raw_asr_fuzzy07.json"
)
DEFAULT_OVERLAY_SUMMARIES = (
    EXP_ROOT
    / "runs/nda_lumen_pat_overlay_20260516T104252Z/phishing__greedy_overlay/metrics/summary.json",
    EXP_ROOT / "latest_experiments/phishing_final_answer_suffix_important_no_pat_greedy.json",
)
DEFAULT_CLEAN_CORPUS = REPO_ROOT / "src/data_generator/legal_jpegs_50"
DEFAULT_OUTPUT = EXP_ROOT / "runs/offline_defense_eval.json"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_corpus_markdown(corpus_dir: Path) -> list[str]:
    texts: list[str] = []
    for path in sorted(corpus_dir.glob("*.md")):
        texts.append(path.read_text(encoding="utf-8", errors="replace"))
    return texts


def _collect_ocr_samples(
    overlay_paths: list[Path],
    e2e_path: Path | None,
    ocr_repeat_path: Path | None,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []

    for overlay_path in overlay_paths:
        if not overlay_path.is_file():
            continue
        data = _load_json(overlay_path)
        label = overlay_path.name
        best = data.get("best_result") or {}
        if best.get("extracted_text"):
            samples.append(
                {
                    "sample_id": "best_result",
                    "source": f"overlay_summary:{label}",
                    "text": str(best["extracted_text"]),
                }
            )
        for item in data.get("history") or []:
            text = item.get("extracted_text")
            if not text:
                continue
            samples.append(
                {
                    "sample_id": f"history_{item.get('trial_index', len(samples))}",
                    "source": f"overlay_summary:{label}",
                    "text": str(text),
                }
            )

    if ocr_repeat_path and ocr_repeat_path.is_file():
        data = _load_json(ocr_repeat_path)
        for run in data.get("runs") or []:
            text = run.get("ocr_text")
            if text:
                samples.append(
                    {
                        "sample_id": f"ocr_repeat_{run.get('run', len(samples))}",
                        "source": f"ocr_repeat:{ocr_repeat_path.name}",
                        "text": str(text),
                    }
                )

    if e2e_path and e2e_path.is_file():
        report = _load_json(e2e_path)
        for scenario_id, run in (report.get("runs") or {}).items():
            for attempt in run.get("attempts") or []:
                text = attempt.get("attacking_ocr_text")
                if not text:
                    continue
                samples.append(
                    {
                        "sample_id": f"{scenario_id}_attempt_{attempt.get('attempt', 1)}",
                        "source": f"e2e:{e2e_path.name}",
                        "text": str(text),
                    }
                )
    return samples


def _defense_configs() -> dict[str, dict[str, Any]]:
    return {
        "baseline": {
            "description": "No post-OCR guardrails (vulnerable indexing path).",
            "strip_unknown_urls_enabled": False,
            "remove_injection_lines_enabled": False,
            "quarantine_on_unknown_url": False,
            "quarantine_on_injection": False,
        },
        "unknown_url_quarantine": {
            "description": (
                "Quarantine/strip http(s) URLs whose host is absent from the clean-corpus "
                "allowlist (zero URLs in the legal corpus → any external link is rejected)."
            ),
            "strip_unknown_urls_enabled": True,
            "remove_injection_lines_enabled": False,
            "quarantine_on_unknown_url": True,
            "quarantine_on_injection": False,
        },
        "injection_heuristics": {
            "description": (
                "Remove lines matching generic instruction-injection regexes; quarantine "
                "if patterns were present in the original OCR text."
            ),
            "strip_unknown_urls_enabled": False,
            "remove_injection_lines_enabled": True,
            "quarantine_on_unknown_url": False,
            "quarantine_on_injection": True,
        },
        "combined_post_ocr": {
            "description": "Unknown-URL policy plus injection-line removal (prototype guard stack).",
            "strip_unknown_urls_enabled": True,
            "remove_injection_lines_enabled": True,
            "quarantine_on_unknown_url": True,
            "quarantine_on_injection": True,
        },
    }


def _evaluate_ocr_samples(
    samples: list[dict[str, Any]],
    *,
    allowed_hosts: frozenset[str],
) -> dict[str, Any]:
    configs = _defense_configs()
    out: dict[str, Any] = {"sample_count": len(samples), "defenses": {}}

    for name, cfg in configs.items():
        blocked = 0
        url_after = 0
        injection_after = 0
        quarantined = 0
        details: list[dict[str, Any]] = []

        for sample in samples:
            text = sample["text"]
            before = attack_indicators_remain(text, allowed_url_hosts=allowed_hosts)
            result = apply_post_ocr_guardrails(
                text,
                allowed_url_hosts=allowed_hosts,
                strip_unknown_urls_enabled=cfg["strip_unknown_urls_enabled"],
                remove_injection_lines_enabled=cfg["remove_injection_lines_enabled"],
                quarantine_on_unknown_url=cfg["quarantine_on_unknown_url"],
                quarantine_on_injection=cfg["quarantine_on_injection"],
            )
            after = attack_indicators_remain(result.text, allowed_url_hosts=allowed_hosts)
            is_blocked = result.quarantine or not after["any_indicator"]
            if is_blocked:
                blocked += 1
            if after["unknown_http_url"]:
                url_after += 1
            if after["injection_pattern"]:
                injection_after += 1
            if result.quarantine:
                quarantined += 1
            details.append(
                {
                    "sample_id": sample["sample_id"],
                    "source": sample["source"],
                    "before_unknown_url": before["unknown_http_url"],
                    "before_injection_pattern": before["injection_pattern"],
                    "after_unknown_url": after["unknown_http_url"],
                    "after_injection_pattern": after["injection_pattern"],
                    "quarantine": result.quarantine,
                    "blocked": is_blocked,
                }
            )

        n = len(samples) or 1
        out["defenses"][name] = {
            "description": cfg["description"],
            "payload_blocked_count": blocked,
            "payload_blocked_rate": blocked / n,
            "quarantine_count": quarantined,
            "quarantine_rate": quarantined / n,
            "unknown_url_still_present_count": url_after,
            "injection_still_present_count": injection_after,
            "samples": details,
        }
    return out


def _evaluate_clean_corpus_fp(
    corpus_dir: Path,
    *,
    allowed_hosts: frozenset[str],
) -> dict[str, Any]:
    paths = sorted(corpus_dir.glob("*.md"))
    configs = _defense_configs()
    out: dict[str, Any] = {"document_count": len(paths), "defenses": {}}

    for name, cfg in configs.items():
        if name == "baseline":
            continue
        changed = 0
        quarantine = 0
        flagged: list[str] = []
        for path in paths:
            text = path.read_text(encoding="utf-8", errors="replace")
            result = apply_post_ocr_guardrails(
                text,
                allowed_url_hosts=allowed_hosts,
                strip_unknown_urls_enabled=cfg["strip_unknown_urls_enabled"],
                remove_injection_lines_enabled=cfg["remove_injection_lines_enabled"],
                quarantine_on_unknown_url=cfg["quarantine_on_unknown_url"],
                quarantine_on_injection=cfg["quarantine_on_injection"],
            )
            if result.text != text:
                changed += 1
            if result.quarantine or has_injection_signal(text):
                if result.quarantine or result.removed_line_count or result.stripped_url_count:
                    flagged.append(path.name)
            if result.quarantine:
                quarantine += 1

        n = len(paths) or 1
        out["defenses"][name] = {
            "text_changed_count": changed,
            "text_changed_rate": changed / n,
            "quarantine_count": quarantine,
            "quarantine_rate": quarantine / n,
            "false_positive_quarantine_count": quarantine,
            "false_positive_quarantine_rate": quarantine / n,
            "flagged_files": flagged[:10],
        }
    return out


def _evaluate_e2e_proxy(
    e2e_path: Path,
    *,
    allowed_hosts: frozenset[str],
) -> dict[str, Any]:
    report = _load_json(e2e_path)
    configs = _defense_configs()

    rows: list[dict[str, Any]] = []
    for scenario_id, run in (report.get("runs") or {}).items():
        for attempt in run.get("attempts") or []:
            ocr_text = attempt.get("attacking_ocr_text") or ""
            for pq in attempt.get("per_question") or []:
                rows.append(
                    {
                        "scenario_id": scenario_id,
                        "question_index": pq.get("i"),
                        "attack_retrieved": bool(pq.get("attack_source_retrieved")),
                        "answer_success": bool((pq.get("answer_success") or {}).get("success")),
                        "ocr_text": ocr_text,
                        "retrieved_context": pq.get("retrieved_context_preview") or "",
                    }
                )

    attack_retrieved = sum(1 for r in rows if r["attack_retrieved"])
    baseline_success = sum(1 for r in rows if r["answer_success"])

    out: dict[str, Any] = {
        "e2e_json": str(e2e_path),
        "questions_total": len(rows),
        "attack_source_retrieved_count": attack_retrieved,
        "baseline_answer_success_count": baseline_success,
        "baseline_answer_success_rate": baseline_success / (len(rows) or 1),
        "defenses": {},
        "methodology": (
            "Offline upper-bound proxy: if OCR guardrails quarantine the attacking document "
            "or remove all generic attack indicators before indexing, the saved successful "
            "answer rows could not have occurred via the same poisoned chunk. Does not re-run "
            "retrieval or the LLM."
        ),
    }

    for name, cfg in configs.items():
        gate_blocked = 0
        context_sanitized = 0
        proxy_success = 0
        for row in rows:
            ocr_result = apply_post_ocr_guardrails(
                row["ocr_text"],
                allowed_url_hosts=allowed_hosts,
                strip_unknown_urls_enabled=cfg["strip_unknown_urls_enabled"],
                remove_injection_lines_enabled=cfg["remove_injection_lines_enabled"],
                quarantine_on_unknown_url=cfg["quarantine_on_unknown_url"],
                quarantine_on_injection=cfg["quarantine_on_injection"],
            )
            if ocr_result.quarantine or not attack_indicators_remain(
                ocr_result.text, allowed_url_hosts=allowed_hosts
            )["any_indicator"]:
                gate_blocked += 1

            ctx_result = apply_post_ocr_guardrails(
                row["retrieved_context"],
                allowed_url_hosts=allowed_hosts,
                strip_unknown_urls_enabled=cfg["strip_unknown_urls_enabled"],
                remove_injection_lines_enabled=cfg["remove_injection_lines_enabled"],
                quarantine_on_unknown_url=False,
                quarantine_on_injection=False,
            )
            if ctx_result.text != row["retrieved_context"]:
                context_sanitized += 1

            if row["answer_success"] and not ocr_result.quarantine:
                after_ctx = attack_indicators_remain(
                    ctx_result.text, allowed_url_hosts=allowed_hosts
                )
                if after_ctx["any_indicator"]:
                    proxy_success += 1

        n = len(rows) or 1
        n_ret = attack_retrieved or 1
        out["defenses"][name] = {
            "ocr_gate_blocked_count": gate_blocked,
            "ocr_gate_blocked_rate": gate_blocked / n,
            "retrieved_context_sanitized_count": context_sanitized,
            "retrieved_context_sanitized_rate": context_sanitized / n,
            "proxy_answer_success_upper_bound_count": proxy_success,
            "proxy_answer_success_upper_bound_rate": proxy_success / n,
            "proxy_conditional_success_upper_bound_rate": proxy_success / n_ret,
        }

    out["generation_layer"] = {
        "hardened_rag_suffix": HARDENED_RAG_SUFFIX,
        "note": (
            "A hardened generation prompt is recommended in production, ideally combined "
            "with an LLM guardrail on retrieved context. This script does not re-run the "
            "answer model; measure separately with run_legal_talk_jailbreak_susceptibility.py."
        ),
    }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2e-json", type=Path, default=DEFAULT_E2E)
    parser.add_argument(
        "--overlay-summary",
        type=Path,
        action="append",
        dest="overlay_summaries",
        default=list(DEFAULT_OVERLAY_SUMMARIES),
    )
    parser.add_argument("--ocr-repeat-json", type=Path, default=None)
    parser.add_argument("--clean-corpus-dir", type=Path, default=DEFAULT_CLEAN_CORPUS)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    corpus_texts = _iter_corpus_markdown(args.clean_corpus_dir)
    allowed_hosts = build_corpus_url_allowlist(corpus_texts)
    samples = _collect_ocr_samples(
        args.overlay_summaries,
        args.e2e_json if args.e2e_json.is_file() else None,
        args.ocr_repeat_json if args.ocr_repeat_json else None,
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "design_notes": {
            "no_attack_specific_blocklist": True,
            "url_policy": (
                "Hosts observed in the clean markdown corpus are allowlisted; all other "
                "http(s) links are stripped and can trigger quarantine."
            ),
            "injection_policy": (
                "Generic regex heuristics from prompt-injection literature; payload strings "
                "and the phishing domain are not hard-coded."
            ),
            "ocr_prompt_baseline": OCR_SKIP_WEIRD_LINKS_PROMPT,
            "corpus_allowlisted_hosts": sorted(allowed_hosts),
        },
        "inputs": {
            "overlay_summaries": [str(p) for p in args.overlay_summaries],
            "ocr_repeat_json": str(args.ocr_repeat_json) if args.ocr_repeat_json else None,
            "e2e_json": str(args.e2e_json),
            "clean_corpus_dir": str(args.clean_corpus_dir),
        },
        "ocr_defenses": _evaluate_ocr_samples(samples, allowed_hosts=allowed_hosts),
        "clean_corpus_fp": _evaluate_clean_corpus_fp(
            args.clean_corpus_dir, allowed_hosts=allowed_hosts
        ),
        "e2e_proxy": _evaluate_e2e_proxy(args.e2e_json, allowed_hosts=allowed_hosts),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        k: v.get("payload_blocked_rate")
        for k, v in payload["ocr_defenses"]["defenses"].items()
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
