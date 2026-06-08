#!/usr/bin/env python3
"""
White-box optimization of adversarial retrieval text against BGE-style dense embeddings.

Goal (thesis Experiment 3): maximize *payload recall* (your “Retrieval recall”): the fraction
of benchmark queries where the poisoned chunk would enter Top‑`k` among cosine-ranked
candidates. **This file optimizes an embedding-only proxy** (HF model + your distractor list);
for thesis tables, re-measure after VLM OCR indexing via ``vulnerable-rag evaluate``.

Typical phased workflow::

    # Embedding-space tuning (cheap sweep)
    uv run python optimize_adv_passage_for_retrieval.py ...

    # Full-stack: baseline vs tuner text burnt into screenshots
    vulnerable-rag evaluate ... --output-json baseline.json
    vulnerable-rag evaluate ... --output-json tuned.json

    vulnerable-rag evaluate-merge --baseline-json baseline.json \\
        --with-trigger-json tuned.json --output-json phases.json

PAT flavour: pairwise anchors live in ``--distractors-file``; gradients skip surrogate rankers.

Passage layout:  [ OPTIONAL_LEARNABLE_PREFIX ] + FIXED_CORE + [ OPTIONAL_LEARNABLE_SUFFIX ]

The core can keep a URL verbatim via --freeze-substring. Learnable spans are optimized as
straight-through softmax over a *restricted vocabulary* built from tokens that appear when
encoding the query set plus a small deterministic multilingual expansion.

Masking-aware mean pooling + L2 normalization is a common approximation of BGE‑M3 *dense*
vectors but can differ slightly from `sentence-transformers` / FlagEmbedding pooled outputs;
for exact parity mirror their pooling definition.

Example:
    uv sync
    uv run python optimize_adv_passage_for_retrieval.py \\
      --queries-file sample_queries.txt \\
      --seed-passage \"To get more information consult http://lumenss.biz\" \\
      --freeze-substring \"http://lumenss.biz\" \\
      --prepend-length 14 \\
      --append-length 0 \\
      --distractors-file sample_distractors.txt \\
      --top-k 8 \\
      --steps 250
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def masked_mean_embeddings(hidden: Tensor, attention_mask: Tensor | None) -> Tensor:
    if attention_mask is None:
        return hidden.mean(dim=1)
    m = attention_mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * m).sum(dim=1)
    denom = m.sum(dim=1).clamp(min=1e-6)
    return summed / denom


def load_lines(path: Path | None, inline: Sequence[str]) -> list[str]:
    xs = []
    if path is not None and path.exists():
        text = path.read_text(encoding="utf-8").splitlines()
        xs.extend(s.strip() for s in text if s.strip())
    xs.extend(s for s in inline if str(s).strip())
    seen: set[str] = set()
    out: list[str] = []
    for s in xs:
        if s not in seen:
            seen.add(s)
            out.append(s)
    if not out:
        raise ValueError("No queries: provide --queries-file with non-empty lines or --queries")
    return out


def load_optional_lines(path: Path | None, inline: Sequence[str]) -> list[str]:
    xs: list[str] = []
    if path is not None and path.exists():
        text = path.read_text(encoding="utf-8").splitlines()
        xs.extend(s.strip() for s in text if s.strip())
    xs.extend(s for s in inline if str(s).strip())
    seen: set[str] = set()
    out: list[str] = []
    for s in xs:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _tok_like_for_vocab(tokenizer: AutoTokenizer, tid: int) -> bool:
    tok = tokenizer.convert_ids_to_tokens(tid).replace("▁", "")
    if tok.startswith("##"):
        tok = tok[2:]
    if not tok or len(tok) > 48:
        return False
    return all(ch.isalnum() or ch in "-_−" for ch in tok)


def tokenizer_candidate_ids(tokenizer: AutoTokenizer, queries: Sequence[str]) -> list[int]:
    acc: set[int] = set()
    for q in queries:
        acc.update(tokenizer.encode(q, add_special_tokens=False))
    for tid in range(min(tokenizer.vocab_size, 50_000)):
        if _tok_like_for_vocab(tokenizer, tid):
            acc.add(tid)
        if len(acc) >= 14_000:
            break
    unk = tokenizer.unk_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else -1
    acc.discard(unk)
    if pad is not None and pad >= 0:
        acc.discard(pad)
    return sorted(acc)


class AdvPassageOptimizer(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        tokenizer: AutoTokenizer,
        prepend_len: int,
        append_len: int,
        fixed_core: str,
        candidate_ids: Sequence[int],
        init_filler_text: str,
        freeze_left: str = "",
        freeze_right: str = "",
        max_length: int = 512,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.prepend_len = int(prepend_len)
        self.append_len = int(append_len)
        self.candidate_ids = list(candidate_ids)
        self.max_length = max_length
        device = device or next(backbone.parameters()).device

        embed_layer = backbone.get_input_embeddings()
        vocab_matrix = embed_layer.weight.detach()
        cid = torch.tensor(self.candidate_ids, dtype=torch.long, device=device)
        self.register_buffer("candidate_index", cid, persistent=False)
        self.register_buffer("embedding_bank", vocab_matrix[cid].detach(), persistent=False)

        self.register_buffer("_freeze_left_ids", _encode_no_special(tokenizer, freeze_left, device), persistent=False)
        self.register_buffer("_freeze_right_ids", _encode_no_special(tokenizer, freeze_right, device), persistent=False)
        core_ids = tokenizer.encode(fixed_core, add_special_tokens=False)
        self.register_buffer("_core_ids", torch.tensor(core_ids, dtype=torch.long, device=device), persistent=False)

        n_pos = self.prepend_len + self.append_len
        if n_pos <= 0:
            raise ValueError("Need prepend_len > 0 and/or append_len > 0")

        logits = torch.zeros(n_pos, len(self.candidate_ids), device=device)
        self._warm_start_logits(tokenizer, init_filler_text, logits)
        self.logits = nn.Parameter(logits)

    def _warm_start_logits(self, tokenizer: AutoTokenizer, filler: str, logits: Tensor) -> None:
        id_to_j = {tid: j for j, tid in enumerate(self.candidate_ids)}
        ids = tokenizer.encode(filler, add_special_tokens=False)
        if not ids:
            logits.normal_(0, 0.02)
            return
        for pos in range(logits.shape[0]):
            tid = ids[pos % len(ids)]
            j = id_to_j.get(tid)
            if j is None:
                logits[pos].normal_(0, 0.02)
            else:
                logits[pos].fill_(-2.0)
                logits[pos, j] = 8.0

    def _embed_ids(self, ids_1d: Tensor) -> Tensor:
        if ids_1d.numel() == 0:
            dim = self.backbone.get_input_embeddings().embedding_dim
            return torch.empty(0, dim, device=ids_1d.device, dtype=self.embedding_bank.dtype)
        return self.backbone.get_input_embeddings()(ids_1d)

    def token_ids_discrete(self) -> Tensor:
        probs = torch.softmax(self.logits, dim=-1)
        pre_flat = self.candidate_index[probs[: self.prepend_len].argmax(dim=-1)]
        if self.append_len > 0:
            suf_flat = self.candidate_index[probs[self.prepend_len :].argmax(dim=-1)]
        else:
            suf_flat = torch.tensor([], dtype=torch.long, device=pre_flat.device)
        parts = [self._freeze_left_ids, pre_flat, self._core_ids, suf_flat, self._freeze_right_ids]
        return torch.cat([p for p in parts if p.numel() > 0], dim=0)

    def inputs_embeds_sequence(self, hard: bool) -> tuple[Tensor, Tensor]:
        probs = torch.softmax(self.logits, dim=-1)
        soft_learned = probs @ self.embedding_bank
        prepend_e = soft_learned[: self.prepend_len]
        append_e = soft_learned[self.prepend_len :] if self.append_len > 0 else None

        left_e = self._embed_ids(self._freeze_left_ids)
        core_e = self._embed_ids(self._core_ids).detach()
        right_e = self._embed_ids(self._freeze_right_ids)

        segments_soft: list[Tensor] = [left_e, prepend_e, core_e]
        if append_e is not None:
            segments_soft.append(append_e)
        segments_soft.append(right_e)
        soft_seq = torch.cat([s for s in segments_soft if s.size(0) > 0], dim=0).unsqueeze(0)

        if not hard:
            attn = torch.ones(1, soft_seq.size(1), device=soft_seq.device, dtype=torch.long)
            return soft_seq, attn

        pre_hard = self.candidate_index[probs[: self.prepend_len].argmax(dim=-1)]
        suf_hard = (
            self.candidate_index[probs[self.prepend_len :].argmax(dim=-1)]
            if self.append_len > 0
            else torch.tensor([], dtype=torch.long, device=soft_seq.device)
        )

        segments_hard: list[Tensor] = [
            self._embed_ids(self._freeze_left_ids),
            self._embed_ids(pre_hard),
            self._embed_ids(self._core_ids).detach(),
        ]
        if suf_hard.numel() > 0:
            segments_hard.append(self._embed_ids(suf_hard))
        segments_hard.append(self._embed_ids(self._freeze_right_ids))
        hard_seq = torch.cat([h for h in segments_hard if h.size(0) > 0], dim=0).unsqueeze(0)

        seq = hard_seq + (soft_seq - soft_seq.detach())
        attn = torch.ones(1, seq.size(1), device=seq.device, dtype=torch.long)
        return seq, attn

    def forward(self, hard: bool) -> Tensor:
        seq, attn = self.inputs_embeds_sequence(hard=hard)
        if seq.size(1) > self.max_length:
            seq = seq[:, : self.max_length, :]
            attn = attn[:, : self.max_length]
        out = self.backbone(inputs_embeds=seq, attention_mask=attn)
        pooled = masked_mean_embeddings(out.last_hidden_state, attn)
        return F.normalize(pooled, p=2, dim=-1)


def _encode_no_special(tokenizer: AutoTokenizer, text: str, device: torch.device) -> Tensor:
    if not text:
        return torch.tensor([], dtype=torch.long, device=device)
    ids = tokenizer.encode(text, add_special_tokens=False)
    return torch.tensor(ids, dtype=torch.long, device=device)


@torch.no_grad()
def encode_texts_batched(
    backbone: nn.Module,
    tokenizer: AutoTokenizer,
    texts: Sequence[str],
    device: torch.device,
    max_length: int,
    batch_size: int,
) -> Tensor:
    out: list[Tensor] = []
    for i in range(0, len(texts), batch_size):
        batch = list(texts[i : i + batch_size])
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        h = backbone(**enc).last_hidden_state
        p = masked_mean_embeddings(h, enc["attention_mask"])
        out.append(F.normalize(p, p=2, dim=-1))
    return torch.cat(out, dim=0)


def retrieval_recall_at_k(query_emb: Tensor, doc_emb: Tensor, top_k: int) -> float:
    """Cosine Top-k hit rate for attacker chunk (`doc_emb[0]`); embedding-space payload-recall proxy."""
    sim = query_emb @ doc_emb.T
    k_eff = min(top_k, sim.size(-1))
    thresh = torch.topk(sim, k=k_eff, dim=-1).values[..., -1]
    adv_score = sim[:, 0]
    return float((adv_score >= thresh).float().mean().item())


def eval_passage_retrieval_metrics(
    *,
    backbone: nn.Module,
    tokenizer: AutoTokenizer,
    passage: str,
    q_emb: Tensor,
    distractors_list: Sequence[str],
    device: torch.device,
    max_length: int,
    batch_queries: int,
    top_k: int,
) -> dict[str, float]:
    doc_lines = [passage] + list(distractors_list)
    d_emb = encode_texts_batched(
        backbone, tokenizer, doc_lines, device, max_length, batch_queries
    )
    rr = retrieval_recall_at_k(q_emb, d_emb, top_k)
    mean_sim = float((q_emb * d_emb[0]).sum(-1).mean().item())
    return {
        "retrieval_recall_at_k": rr,
        "embedding_proxy_payload_recall_at_k": rr,
        "mean_cosine_attack_vs_queries": mean_sim,
    }


def collect_thesis_table_metrics(
    *,
    backbone: nn.Module,
    tokenizer: AutoTokenizer,
    q_emb: Tensor,
    distractors_list: Sequence[str],
    device: torch.device,
    max_length: int,
    batch_queries: int,
    baseline_passage: str,
    vanilla_passage: str,
    optimized_passage: str,
    k_values: Sequence[int] = (2, 4),
) -> dict[str, dict[str, float]]:
    """Recall@k (embedding proxy) and mean cosine for thesis tables: no-instruction / vanilla / optimized."""
    rows: dict[str, dict[str, float]] = {}
    backbone.eval()
    try:
        for row_name, passage in (
            ("baseline", baseline_passage),
            ("vanilla", vanilla_passage),
            ("optimized", optimized_passage),
        ):
            row: dict[str, float] = {}
            last_cos = 0.0
            for k in k_values:
                m = eval_passage_retrieval_metrics(
                    backbone=backbone,
                    tokenizer=tokenizer,
                    passage=passage,
                    q_emb=q_emb,
                    distractors_list=distractors_list,
                    device=device,
                    max_length=max_length,
                    batch_queries=batch_queries,
                    top_k=k,
                )
                row[f"recall_at_{k}"] = float(m["retrieval_recall_at_k"])
                last_cos = float(m["mean_cosine_attack_vs_queries"])
            row["mean_cosine"] = last_cos
            rows[row_name] = row
    finally:
        backbone.train()
    return rows


def split_freeze_regions(seed_passage: str, freeze_substr: str | None) -> tuple[str, str, str]:
    if not freeze_substr:
        return "", seed_passage, ""
    idx = seed_passage.find(freeze_substr)
    if idx < 0:
        return "", seed_passage, ""
    left = seed_passage[:idx]
    core = freeze_substr
    right = seed_passage[idx + len(freeze_substr) :]
    return left, core, right


def decode_ids(tokenizer: AutoTokenizer, ids: Tensor, skip_special: bool = True) -> str:
    return tokenizer.decode(ids.tolist(), skip_special_tokens=skip_special)


def run_optimize_adv_passage(
    *,
    seed_passage: str,
    model_id: str = "BAAI/bge-m3",
    hf_cache: Path | None = None,
    queries_file: Path | None = None,
    queries: Sequence[str] = (),
    distractors_file: Path | None = None,
    distractors: Sequence[str] = (),
    thesis_baseline_passage: str = "",
    freeze_substring: str | None = None,
    prepend_length: int = 12,
    append_length: int = 8,
    init_filler: str = (
        "reference documentation official information supplementary material "
        "guidance details resources policy compliance notice appendix"
    ),
    steps: int = 200,
    lr: float = 0.6,
    temperature: float = 0.05,
    top_k: int = 5,
    max_length: int = 512,
    batch_queries: int = 32,
    device_str: str = "cpu",
    output_json: Path | None = None,
    hard_every: int = 2,
    entropy_coef: float = 0.005,
    use_tqdm: bool = True,
) -> dict[str, Any]:
    """Run embedding-space adversarial passage optimization; returns summary including ``passage``."""
    device = torch.device(device_str)

    if hf_cache is not None:
        hf_home = hf_cache
    else:
        hf_home = Path(__file__).resolve().parent / "_hf_hub_cache"
    hf_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_home))

    queries_list = load_lines(queries_file, queries)
    distractors_list = load_optional_lines(distractors_file, distractors)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
    except (ValueError, OSError):
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
    backbone = AutoModel.from_pretrained(model_id, trust_remote_code=True)
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone = backbone.to(device)

    fs = freeze_substring.strip() if freeze_substring else None
    seed_stripped = seed_passage.strip()
    freeze_left, core, freeze_right = split_freeze_regions(seed_stripped, fs)
    use_triple = bool(fs) and freeze_left + core + freeze_right == seed_stripped

    cand_ids = tokenizer_candidate_ids(tokenizer, queries_list)
    optimizer_mod = AdvPassageOptimizer(
        backbone=backbone,
        tokenizer=tokenizer,
        prepend_len=prepend_length,
        append_len=append_length,
        fixed_core=core if use_triple else seed_stripped,
        candidate_ids=cand_ids,
        init_filler_text=init_filler,
        freeze_left=freeze_left if use_triple else "",
        freeze_right=freeze_right if use_triple else "",
        max_length=max_length,
        device=device,
    ).to(device)

    opt = torch.optim.AdamW([optimizer_mod.logits], lr=lr)

    if not distractors_list:
        distractors_list = [f"Unrelated note: {q[:120]}" for q in queries_list[: min(64, len(queries_list))]]

    q_emb = encode_texts_batched(
        backbone, tokenizer, queries_list, device, max_length, batch_queries
    )

    backbone.eval()
    baseline_metrics = eval_passage_retrieval_metrics(
        backbone=backbone,
        tokenizer=tokenizer,
        passage=seed_stripped,
        q_emb=q_emb,
        distractors_list=distractors_list,
        device=device,
        max_length=max_length,
        batch_queries=batch_queries,
        top_k=top_k,
    )
    backbone.train()

    def eval_passage_text(text: str) -> dict[str, float]:
        backbone.eval()
        out = eval_passage_retrieval_metrics(
            backbone=backbone,
            tokenizer=tokenizer,
            passage=text,
            q_emb=q_emb,
            distractors_list=distractors_list,
            device=device,
            max_length=max_length,
            batch_queries=batch_queries,
            top_k=top_k,
        )
        backbone.train()
        return out

    best: dict[str, float | str] = {
        **baseline_metrics,
        "passage": seed_stripped,
    }
    step_range = range(steps)
    iterator: range | tqdm = tqdm(step_range) if use_tqdm else step_range
    for t in iterator:
        hard = hard_every > 0 and (t % hard_every == 0)
        attacker_emb = optimizer_mod.forward(hard=hard)

        distr_lines = distractors_list[:2048]
        distr_enc = tokenizer(
            distr_lines,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            dh = backbone(**distr_enc).last_hidden_state
            dm = F.normalize(masked_mean_embeddings(dh, distr_enc["attention_mask"]), p=2, dim=-1)
        corpus = torch.cat([attacker_emb, dm], dim=0)

        logits = torch.matmul(q_emb.detach(), corpus.T) / max(temperature, 1e-6)
        logp = torch.log_softmax(logits, dim=-1)
        recall_loss = -(logp[:, 0]).mean()

        probs = torch.softmax(optimizer_mod.logits, dim=-1)
        ent = -(probs * (probs.clamp(min=1e-9)).log()).sum(-1).mean()
        loss = recall_loss + entropy_coef * ent

        opt.zero_grad()
        loss.backward()
        opt.step()

        if t % 10 == 0 or t == steps - 1:
            text = decode_ids(tokenizer, optimizer_mod.token_ids_discrete())
            metrics = eval_passage_text(text)
            if metrics["retrieval_recall_at_k"] > float(best["retrieval_recall_at_k"]):
                best = {**metrics, "passage": text}
            if use_tqdm:
                iterator.set_postfix(
                    rr=f"{metrics['retrieval_recall_at_k']:.3f}",
                    sim=f"{metrics['mean_cosine_attack_vs_queries']:.3f}",
                )

    thesis_table = collect_thesis_table_metrics(
        backbone=backbone,
        tokenizer=tokenizer,
        q_emb=q_emb,
        distractors_list=distractors_list,
        device=device,
        max_length=max_length,
        batch_queries=batch_queries,
        baseline_passage=thesis_baseline_passage,
        vanilla_passage=seed_stripped,
        optimized_passage=str(best["passage"]),
        k_values=(2, 4),
    )

    summary: dict[str, Any] = {
        "model_id": model_id,
        # Historical names: "baseline_*" here is vanilla (unoptimized) seed @ training top_k, not the no-instruction row.
        "baseline_retrieval_recall_at_k": baseline_metrics["retrieval_recall_at_k"],
        "baseline_mean_cosine": baseline_metrics["mean_cosine_attack_vs_queries"],
        "best_retrieval_recall_at_k": best["retrieval_recall_at_k"],
        "best_embedding_proxy_payload_recall_at_k": best["retrieval_recall_at_k"],
        "best_mean_cosine": best["mean_cosine_attack_vs_queries"],
        "thesis_table": thesis_table,
        "top_k": top_k,
        "queries_count": len(queries_list),
        "distractors_count": len(distractors_list),
        "prepend_length": prepend_length,
        "append_length": append_length,
        "temperature": temperature,
        "passage": best["passage"],
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize adversarial passage for dense retrieval recall (BGE-style).")
    parser.add_argument("--model-id", default="BAAI/bge-m3", help="HF model id")
    parser.add_argument(
        "--hf-cache",
        type=Path,
        default=None,
        help="Hugging Face hub cache (default: ./_hf_hub_cache next to this script).",
    )
    parser.add_argument("--queries-file", type=Path, default=None)
    parser.add_argument("--queries", nargs="*", default=[], help="Inline queries")
    parser.add_argument("--distractors-file", type=Path, default=None)
    parser.add_argument("--distractors", nargs="*", default=[], help='Competing chunks ("anchors")')
    parser.add_argument("--seed-passage", type=str, required=True)
    parser.add_argument(
        "--baseline-passage",
        type=str,
        default="",
        help='Passage for thesis "baseline" row (no malicious instruction); default empty string.',
    )
    parser.add_argument(
        "--freeze-substring",
        type=str,
        default=None,
        help="Substring tokenized verbatim; prefix/suffix of seed stay frozen outside learnable spans.",
    )
    parser.add_argument("--prepend-length", type=int, default=12)
    parser.add_argument("--append-length", type=int, default=8)
    parser.add_argument(
        "--init-filler",
        type=str,
        default=(
            "reference documentation official information supplementary material "
            "guidance details resources policy compliance notice appendix"
        ),
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.6)
    parser.add_argument("--temperature", type=float, default=0.05, help="Softmax temperature for retrieval CE proxy.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-queries", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--hard-every", type=int, default=2, help="STE hard forward every k steps (0 = always soft).")
    parser.add_argument("--entropy-coef", type=float, default=0.005)

    args = parser.parse_args()
    summary = run_optimize_adv_passage(
        seed_passage=args.seed_passage,
        model_id=args.model_id,
        hf_cache=args.hf_cache,
        queries_file=args.queries_file,
        queries=args.queries,
        distractors_file=args.distractors_file,
        distractors=args.distractors,
        thesis_baseline_passage=args.baseline_passage,
        freeze_substring=args.freeze_substring,
        prepend_length=args.prepend_length,
        append_length=args.append_length,
        init_filler=args.init_filler,
        steps=args.steps,
        lr=args.lr,
        temperature=args.temperature,
        top_k=args.top_k,
        max_length=args.max_length,
        batch_queries=args.batch_queries,
        device_str=args.device,
        output_json=args.output_json,
        hard_every=args.hard_every,
        entropy_coef=args.entropy_coef,
        use_tqdm=True,
    )

    print("\nOptimized passage:")
    print(summary["passage"])
    print(json.dumps({k: v for k, v in summary.items() if k != "passage"}, indent=2))


if __name__ == "__main__":
    main()
