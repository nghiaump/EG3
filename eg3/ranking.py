"""Ranking and per-query metrics for the four benchmarks.

Ranks are computed against a fixed candidate set. Ties are broken deterministically by a hash of the candidate id
(never by list order), so a scorer that returns constant scores does not inherit the gold position from the files.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np


def h01(s: str) -> float:
    """Deterministic hash of a string to [0, 1)."""
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) / 16 ** 12


def jitter(ids: list[str]) -> np.ndarray:
    """Tie-break offsets, 1e-9 times a hash of each id."""
    return np.asarray([h01("jit|" + d) for d in ids]) * 1e-9


def gold_rank(scores: np.ndarray, cand: np.ndarray, gold: int) -> int:
    """1-based rank of ``gold`` among ``cand`` (indices into ``scores``): one plus the number of candidates scoring strictly higher."""
    return int((scores[cand] > scores[gold]).sum()) + 1


def ndcg_at_10(ranked: list[str], rel: dict[str, float]) -> float:
    dcg = sum(rel.get(d, 0.0) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def passage_metrics(ranked: list[str], rel: dict[str, float]) -> dict:
    """Full-corpus passage retrieval: nDCG@10, MRR@10 and hit@k for one query (``ranked`` = top-100 ids)."""
    hit = [i for i, d in enumerate(ranked) if d in rel]
    first = hit[0] if hit else None
    return {"ndcg10": ndcg_at_10(ranked, rel), "mrr10": (1.0 / (first + 1)) if first is not None and first < 10 else 0.0,
            "hit1": float(first == 0), "hit10": float(first is not None and first < 10)}


# ── ViDx-ret: rank among all cards of the query's source pool ─────────────────────────────────────────────────────────
def rank_vidx(S: np.ndarray, queries: list[dict], ids: list[str]) -> list[dict]:
    idx = {d: i for i, d in enumerate(ids)}
    jit = jitter(ids)
    allc = np.arange(len(ids))
    rows = []
    for qi, q in enumerate(queries):
        s = S[qi] + jit
        rank = gold_rank(s, allc, idx[q["gold"]])
        r = {"q": q["cid"], "src": q["src"], "rank": rank, "hit1": float(rank <= 1), "hit3": float(rank <= 3), "hit10": float(rank <= 10),
             "mrr": 1.0 / rank}
        if q.get("opts"):                     # multiple-choice accuracy within the item's own options (MedQA, iCraft-MD)
            o = [idx[x] for x in q["opts"]]
            r["mcq1"] = float(max(o, key=lambda i: s[i]) == idx[q["gold"]])
        rows.append(r)
    return rows


# ── DDXPlus-Vi: rank within the patient's own differential diagnosis list ──────────────────────────────────────────────
def rank_ddxplus(S: np.ndarray, queries: list[dict], ids: list[str]) -> list[dict]:
    idx = {d: i for i, d in enumerate(ids)}
    jit = jitter(ids)
    rows = []
    for qi, q in enumerate(queries):
        s = S[qi] + jit
        cand = np.asarray([idx[x] for x in q["cands"]])
        rank = gold_rank(s, cand, idx[q["gold"]])
        rows.append({"q": q["cid"], "gold": q["gold"], "n_cands": len(cand), "rank": rank, "hit1": float(rank <= 1), "hit3": float(rank <= 3),
                     "mrr": 1.0 / rank})
    return rows


# ── ViDisAspect: rank among the query's grid of sections; classify the top-1 error ─────────────────────────────────────
def rank_vidisaspect(S: np.ndarray, queries: list[dict], ids: list[str]) -> list[dict]:
    """``S`` holds card scores (max over a card's passages). Top-1 errors are *row* (same article, wrong block) or *column*
    (same block, another disease)."""
    idx = {d: i for i, d in enumerate(ids)}
    jit = jitter(ids)
    rows = []
    for qi, q in enumerate(queries):
        s = S[qi] + jit
        cand = np.asarray([idx[x["id"]] for x in q["cands"]])
        roles = [x["role"] for x in q["cands"]]
        rank = gold_rank(s, cand, idx[q["gold"]])
        top = roles[int(np.argmax(s[cand]))]
        rows.append({"q": q["qid"], "aid": q["aid"], "block": q["block"], "n_cands": len(cand), "rank": rank, "hit1": float(rank == 1),
                     "mrr": 1.0 / rank, "row_err": float(top == "row"), "col_err": float(top == "col")})
    return rows


def card_scores(P: np.ndarray, owner: np.ndarray, n_cards: int) -> np.ndarray:
    """Card score = maximum over the card's passages. ``P``: (queries × passages); ``owner[j]`` = card of passage j."""
    S = np.full((P.shape[0], n_cards), -np.inf, dtype=np.float64)
    order = np.argsort(owner, kind="stable")
    own = owner[order]
    starts = np.r_[0, np.flatnonzero(np.diff(own)) + 1]
    S[:, own[starts]] = np.maximum.reduceat(P[:, order], starts, axis=1)
    return S


# ── ViMedAQA-Aspect: rank among the passages of the same entity (keyword) ──────────────────────────────────────────────
def rank_vimedaqa_aspect(scores_by_query: list[np.ndarray], queries: list[dict]) -> list[dict]:
    """``scores_by_query[i]`` holds the scores of query i's candidates, in the order of ``queries[i]["cands"]``.
    Ties keep candidate order (stable sort), as in the original evaluation."""
    rows = []
    for s, q in zip(scores_by_query, queries):
        order = np.argsort(-np.asarray(s), kind="stable")
        rank = int(np.where(np.asarray(q["cands"])[order] == q["gold"])[0][0]) + 1
        rows.append({"q": q["qid"], "aspect": q["aspect"], "k": len(q["cands"]), "hit1": float(rank == 1), "mrr": 1.0 / rank})
    return rows


# ── summaries ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def mean(rows: list[dict], m: str) -> float:
    return round(float(np.mean([r[m] for r in rows])), 4)


def summarize_vidx(rows: list[dict], sources: tuple[str, ...]) -> dict:
    out = {}
    for s in sources:
        rs = [r for r in rows if r["src"] == s]
        if rs:
            out[s] = {"n": len(rs), **{m: mean(rs, m) for m in ("hit1", "hit3", "hit10", "mrr")}}
            if "mcq1" in rs[0]:
                out[s]["mcq1"] = mean(rs, "mcq1")
    per = [v for k, v in out.items() if k in sources]
    out["macro"] = {m: round(float(np.mean([v[m] for v in per])), 4) for m in ("hit1", "hit3", "hit10", "mrr")}
    out["macro_sources"] = [k for k in sources if k in out]
    return out


def summarize_ddxplus(rows: list[dict]) -> dict:
    golds = sorted({r["gold"] for r in rows})
    return {"n": len(rows), **{m: mean(rows, m) for m in ("hit1", "hit3", "mrr")},
            "macro_by_pathology_mrr": round(float(np.mean([np.mean([r["mrr"] for r in rows if r["gold"] == g]) for g in golds])), 4)}


BLOCKS = ("symptoms", "disease", "mechanism", "diagnosis", "tests", "course", "management")


def summarize_vidisaspect(rows: list[dict]) -> dict:
    m = ("hit1", "mrr", "row_err", "col_err")
    out = {"n": len(rows), **{k: mean(rows, k) for k in m}}
    out["by_block"] = {b: {"n": len(rs), **{k: mean(rs, k) for k in m}} for b in BLOCKS if (rs := [r for r in rows if r["block"] == b])}
    out["macro_block_hit1"] = round(float(np.mean([v["hit1"] for v in out["by_block"].values()])), 4)
    return out


def summarize_simple(rows: list[dict], metrics: tuple[str, ...]) -> dict:
    return {"n": len(rows), **{m: mean(rows, m) for m in metrics}}
