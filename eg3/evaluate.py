"""Evaluate a retriever on the EG3 benchmarks.

    python -m eg3.evaluate --benchmark ddxplus-vi --split test2 --model Qwen/Qwen3-Embedding-4B
    python -m eg3.evaluate --benchmark vidisaspect --split dev --model models/KO_s0
    python -m eg3.evaluate --benchmark vidx-ret --split test --model bm25

Benchmarks and splits:

* ``ddxplus-vi``: dev, test, test2, test3. Rank the gold pathology within the patient's own differential list (MRR).
* ``vidx-ret``: dev, test. Rank the gold card among all cards of the query's source; the headline is the unweighted mean of
  the per-source MRRs. Reads ``benchmarks/vidx_ret/built/`` when present (see its ``build.py``), else only the released
  DDXPlus part.
* ``vidisaspect``: dev, test. Rank the gold section among the query's grid (same article, other blocks; same block, similar
  diseases); card score is the maximum over its passages (hit@1, row and column errors).
* ``vimedaqa-aspect``: dev, test. Rank the gold passage among the passages of the same entity (hit@1); needs
  ``benchmarks/vimedaqa_aspect/built/`` (see its ``build.py``).
* ``vimedaqa-passage``: dev (validation), test. Full-corpus passage retrieval on ViMedAQA (nDCG@10), downloaded from the Hub.

``--model`` is a sentence-transformers model (Hub id or local directory) or one of the baselines ``bm25``, ``tfidf`` and
``random``. Per-query rows go to ``<output>/<benchmark>/<split>/<name>.jsonl`` with a ``.summary.json`` next to them; compare
two runs with ``python -m eg3.compare``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from eg3 import lexical, ranking

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
VIDX_SOURCES = ("craft", "imedqa", "ddxplus", "agentclinic")
RANDOM_SEED = 20261018
BASELINES = ("bm25", "tfidf", "random")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open(encoding="utf-8") if x.strip()]


class Scorer:
    """Scores queries against documents with a neural encoder or a lexical / random baseline."""

    def __init__(self, model: str, device: str, instruction: str | None, batch_size: int):
        self.model, self.bs = model, batch_size
        self.enc = None
        if model not in BASELINES:
            from eg3.encode import Encoder
            self.enc = Encoder(model, device=device, instruction=instruction)

    def matrix(self, queries: list[str], docs: list[str], split_docs: bool = True, tfidf_fit_queries: bool = True) -> np.ndarray:
        if self.model == "random":
            return np.random.default_rng(RANDOM_SEED).random((len(queries), len(docs)))
        if self.model == "bm25":
            return lexical.bm25_scores(queries, docs)
        if self.model == "tfidf":
            return lexical.tfidf_scores(queries, docs, fit_on_queries=tfidf_fit_queries)
        D = self.enc.documents(docs, bs=min(32, self.bs))[0] if split_docs else self.enc.passages(docs, bs=min(32, self.bs))
        Q = self.enc.queries(queries, bs=self.bs)
        return Q @ D.T


def eval_ddxplus_vi(sc: Scorer, split: str) -> tuple[list[dict], dict]:
    d = BENCH / "ddxplus_vi"
    qs = _jsonl(d / f"{split}.jsonl")
    cards = _jsonl(d / "cards.jsonl")
    ids = [c["id"] for c in cards]
    S = sc.matrix([q["q"] for q in qs], [c["text"] for c in cards])
    rows = ranking.rank_ddxplus(S, qs, ids)
    return rows, ranking.summarize_ddxplus(rows)


def eval_vidx(sc: Scorer, split: str) -> tuple[list[dict], dict]:
    built = BENCH / "vidx_ret" / "built"
    if (built / "queries.jsonl").exists():
        qs_all = _jsonl(built / "queries.jsonl")
        cards = json.loads((built / "cards.json").read_text(encoding="utf-8"))
    else:
        print("benchmarks/vidx_ret/built/ not found: evaluating the released DDXPlus part only", file=sys.stderr)
        qs_all = [{**q, "src": "ddxplus", "opts": []} for q in _jsonl(BENCH / "vidx_ret" / "ddxplus.jsonl")]
        cards = {"ddxplus": _jsonl(BENCH / "ddxplus_vi" / "cards.jsonl")}
    qs_all = [q for q in qs_all if q["split"] == split]
    rows = []
    for s in VIDX_SOURCES:
        qs = [q for q in qs_all if q["src"] == s]
        if not qs:
            continue
        ids = [c["id"] for c in cards[s]]
        S = sc.matrix([q["q"] for q in qs], [c["text"] for c in cards[s]])
        rows += ranking.rank_vidx(S, qs, ids)
    return rows, ranking.summarize_vidx(rows, VIDX_SOURCES)


def eval_vidisaspect(sc: Scorer, split: str) -> tuple[list[dict], dict]:
    d = BENCH / "vidisaspect"
    qs = [q for q in _jsonl(d / "queries.jsonl") if q["split"] == split]
    cards = _jsonl(d / "cards.jsonl")
    ids = [c["id"] for c in cards]
    texts = [p for c in cards for p in c["passages"]]
    owner = np.asarray([j for j, c in enumerate(cards) for _ in c["passages"]])
    P = sc.matrix([q["q"] for q in qs], texts, split_docs=False)
    S = ranking.card_scores(P, owner, len(ids))
    rows = ranking.rank_vidisaspect(S, qs, ids)
    return rows, ranking.summarize_vidisaspect(rows)


def eval_vimedaqa_aspect(sc: Scorer, split: str) -> tuple[list[dict], dict]:
    built = BENCH / "vimedaqa_aspect" / "built"
    if not (built / f"{split}.jsonl").exists():
        raise SystemExit("run benchmarks/vimedaqa_aspect/build.py first")
    qs = _jsonl(built / f"{split}.jsonl")
    docs = {d["id"]: d["text"] for d in _jsonl(built / "docs.jsonl")}
    need = sorted({c for q in qs for c in q["cands"]})
    pos = {d: i for i, d in enumerate(need)}
    if sc.model in BASELINES:
        S = sc.matrix([q["q"] for q in qs], [docs[d] for d in need], tfidf_fit_queries=False)
        per = [S[qi, [pos[c] for c in q["cands"]]] for qi, q in enumerate(qs)]
    else:
        D = sc.enc.documents([docs[d] for d in need], bs=min(32, sc.bs))[0]
        Q = sc.enc.queries([q["q"] for q in qs], bs=sc.bs)
        per = [D[[pos[c] for c in q["cands"]]] @ Q[qi] for qi, q in enumerate(qs)]
    rows = ranking.rank_vimedaqa_aspect(per, qs)
    summ = ranking.summarize_simple(rows, ("hit1", "mrr"))
    summ["by_aspect"] = {a: ranking.mean([r for r in rows if r["aspect"] == a], "hit1") for a in sorted({r["aspect"] for r in rows})}
    return rows, summ


def eval_vimedaqa_passage(sc: Scorer, split: str) -> tuple[list[dict], dict]:
    import hashlib

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    parts = {s: pq.read_table(hf_hub_download("tmnam20/ViMedAQA", f"all/{s}-00000-of-00001.parquet", repo_type="dataset")).to_pylist()
             for s in ("train", "validation", "test")}
    corpus, ix = [], {}
    for s in ("train", "validation", "test"):
        for r in parts[s]:
            k = hashlib.sha256(r["context"].strip().encode()).hexdigest()
            if k not in ix:
                ix[k] = len(corpus)
                corpus.append(r["context"])
    sp = {"dev": "validation", "test": "test"}[split]
    qs = parts[sp]
    if sc.model in BASELINES:
        S = sc.matrix([r["question"] for r in qs], corpus)
        top = np.argsort(-S, axis=1)[:, :100]
    else:
        D = sc.enc.documents(corpus, bs=min(32, sc.bs))[0]
        Q = sc.enc.queries([r["question"] for r in qs], bs=sc.bs)
        top = np.concatenate([np.argsort(-(Q[j:j + 256] @ D.T), axis=1)[:, :100] for j in range(0, len(Q), 256)])
    rows = []
    for r, t in zip(qs, top):
        gold = f"d{ix[hashlib.sha256(r['context'].strip().encode()).hexdigest()]}"
        rows.append({"q": str(r["question_idx"]), **ranking.passage_metrics([f"d{i}" for i in t], {gold: 1.0})})
    return rows, ranking.summarize_simple(rows, ("ndcg10", "mrr10", "hit1", "hit10"))


EVALS = {"ddxplus-vi": (eval_ddxplus_vi, ("dev", "test", "test2", "test3")), "vidx-ret": (eval_vidx, ("dev", "test")),
         "vidisaspect": (eval_vidisaspect, ("dev", "test")), "vimedaqa-aspect": (eval_vimedaqa_aspect, ("dev", "test")),
         "vimedaqa-passage": (eval_vimedaqa_passage, ("dev", "test"))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=sorted(EVALS))
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", required=True, help="Hub id, local model directory, or bm25 / tfidf / random")
    ap.add_argument("--name", default="", help="run name (default: last path component of --model)")
    ap.add_argument("--output", default="runs")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--instruction", default=None, help="query instruction family (qwen, e5, none) or a literal prefix")
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()
    fn, splits = EVALS[a.benchmark]
    if a.split not in splits:
        raise SystemExit(f"{a.benchmark}: split must be one of {splits}")
    sc = Scorer(a.model, a.device, a.instruction, a.batch_size)
    rows, summ = fn(sc, a.split)
    name = a.name or Path(a.model.rstrip("/")).name
    out = Path(a.output) / a.benchmark / a.split / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {"benchmark": a.benchmark, "split": a.split, "model": a.model, **summ}
    out.with_suffix(".summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
