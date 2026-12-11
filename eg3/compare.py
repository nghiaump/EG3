"""Paired comparison of two runs written by ``eg3.evaluate`` (B minus A, on the queries both runs share).

    python -m eg3.compare runs/ddxplus-vi/test2/base.jsonl runs/ddxplus-vi/test2/KO_s0.jsonl --metric mrr
    python -m eg3.compare runs/vidx-ret/test/base.jsonl runs/vidx-ret/test/KO_s0.jsonl --metric mrr --stratify src
    python -m eg3.compare A.jsonl B.jsonl --metric ndcg10 --noninf -0.01
    python -m eg3.compare A.jsonl B.jsonl --metric mrr --tost 0.02

Decision rules are documented in ``eg3/stats.py``.
"""
from __future__ import annotations

import argparse
import json
import sys

from eg3 import stats

VIDX_SOURCES = ("craft", "imedqa", "ddxplus", "agentclinic")


def _rows(path: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as fh:
        return {r["q"]: r for r in map(json.loads, fh) if r}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--metric", default="mrr")
    ap.add_argument("--stratify", default="", help="row field to stratify on (src for the ViDx-ret macro)")
    ap.add_argument("--noninf", type=float, default=None, help="non-inferiority margin, e.g. -0.01")
    ap.add_argument("--tost", type=float, default=None, help="equivalence bound for TOST, e.g. 0.02")
    a = ap.parse_args()
    ra, rb = _rows(a.a), _rows(a.b)
    if a.stratify:
        strata = VIDX_SOURCES if a.stratify == "src" else tuple(sorted({r[a.stratify] for r in ra.values()}))
        out = stats.stratified_macro_bootstrap(ra, rb, strata, metric=a.metric, key=a.stratify)
    else:
        xa, xb = {k: r[a.metric] for k, r in ra.items()}, {k: r[a.metric] for k, r in rb.items()}
        out = stats.paired_bootstrap(xa, xb, noninf=a.noninf)
        if a.tost is not None:
            out["tost"] = stats.tost(xa, xb, bound=a.tost)
    print(json.dumps({"a": a.a, "b": a.b, "metric": a.metric, **out}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
