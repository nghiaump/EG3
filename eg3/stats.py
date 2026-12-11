"""Paired bootstrap comparisons with preregistered three-outcome decision rules.

* Gain test (default): 95% percentile interval of the mean paired difference B − A. **gain** if the lower bound is above 0,
  **no gain** if the upper bound is below +0.005, otherwise **inconclusive**.
* Non-inferiority (passage-retrieval guard): margin −0.01 on nDCG@10. **non-inferior** if the lower bound is above the margin,
  **inferior** if the upper bound is below it, otherwise **inconclusive**.
* Equivalence (TOST): 90% interval inside ±0.02.
* ViDx-ret macro: differences are resampled within each source and the four source means are averaged with equal weight.

All tests use 10,000 resamples and seed 20261018. A comparison with no discordant query (b = c = 0) is reported as an alarm,
because it usually means that both result files come from the same model or that the scorer did not run.
"""
from __future__ import annotations

import numpy as np

B_DEFAULT = 10_000
SEED = 20261018
NO_GAIN_BOUND = 0.005
NONINF_MARGIN = -0.01
TOST_BOUND = 0.02


def _diffs(xa: dict[str, float], xb: dict[str, float]) -> tuple[list[str], np.ndarray]:
    ks = sorted(set(xa) & set(xb))
    if not ks:
        raise ValueError("the two result sets share no query id")
    return ks, np.asarray([xb[k] - xa[k] for k in ks], dtype=float)


def paired_bootstrap(xa: dict[str, float], xb: dict[str, float], B: int = B_DEFAULT, seed: int = SEED,
                     noninf: float | None = None) -> dict:
    """Compare B against A on the queries they share. ``xa`` / ``xb`` map query id to a per-query metric."""
    ks, d = _diffs(xa, xb)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    b, c = int((d > 0).sum()), int((d < 0).sum())
    if noninf is not None:
        outcome = "non-inferior" if lo > noninf else ("inferior" if hi < noninf else "inconclusive")
    else:
        outcome = "gain" if lo > 0 else ("no gain" if hi < NO_GAIN_BOUND else "inconclusive")
    if b == c == 0:
        outcome = "ALARM: no discordant query (b = c = 0)"
    return {"n": len(ks), "diff": round(float(d.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "b": b, "c": c, "outcome": outcome}


def tost(xa: dict[str, float], xb: dict[str, float], bound: float = TOST_BOUND, B: int = B_DEFAULT, seed: int = SEED) -> dict:
    """90% paired-bootstrap interval of B − A; equivalent if it lies inside (−bound, +bound)."""
    _, d = _diffs(xa, xb)
    bs = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    lo, hi = float(np.percentile(bs, 5)), float(np.percentile(bs, 95))
    return {"lo90": round(lo, 4), "hi90": round(hi, 4), "equivalent": bool(-bound < lo and hi < bound)}


def stratified_macro_bootstrap(ra: dict[str, dict], rb: dict[str, dict], strata: tuple[str, ...], metric: str = "mrr",
                               key: str = "src", B: int = B_DEFAULT, seed: int = SEED) -> dict:
    """ViDx-ret macro comparison: ``ra`` / ``rb`` map query id to a result row holding ``metric`` and the stratum ``key``."""
    rng = np.random.default_rng(seed)
    per = {s: np.asarray([rb[k][metric] - ra[k][metric] for k in ra if ra[k][key] == s and k in rb]) for s in strata}
    per = {s: v for s, v in per.items() if len(v)}
    if not per:
        raise ValueError("no stratum has shared queries")
    d = float(np.mean([v.mean() for v in per.values()]))
    bs = np.mean([v[rng.integers(0, len(v), (B, len(v)))].mean(1) for v in per.values()], axis=0)
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return {"strata": list(per), "diff": round(d, 4), "lo": round(lo, 4), "hi": round(hi, 4),
            "outcome": "gain" if lo > 0 else ("no gain" if hi < NO_GAIN_BOUND else "inconclusive")}
