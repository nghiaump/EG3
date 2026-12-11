"""Weight-space average of a fine-tuned model and its base (WiSE-FT style "soup").

    python -m eg3.soup --models models/KO_s0 Qwen/Qwen3-Embedding-4B --output models/KO_soup

Uniform weights by default (the preregistered balanced candidate); ``--weights 0.3,0.7`` sets them explicitly (non-negative,
summing to 1). Every floating-point tensor of the sentence-transformers pipeline is averaged in fp32 and cast back; the
models must have identical parameter names.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def mix(state_dicts: list[dict], weights: list[float]) -> dict:
    out = {}
    for k, v in state_dicts[0].items():
        out[k] = sum(w * sd[k].float() for w, sd in zip(weights, state_dicts)).to(v.dtype) if v.is_floating_point() else v.clone()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16", help="load dtype (the average is always accumulated in fp32)")
    a = ap.parse_args()
    import torch
    from sentence_transformers import SentenceTransformer
    n = len(a.models)
    w = [float(x) for x in a.weights.split(",")] if a.weights else [1 / n] * n
    if len(w) != n or any(x < 0 for x in w) or abs(sum(w) - 1) > 1e-6:
        raise SystemExit(f"--weights needs {n} non-negative numbers summing to 1: {w}")
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[a.dtype]
    ms = [SentenceTransformer(m, device="cpu", model_kwargs={"dtype": dt}) for m in a.models]
    sds = [m.state_dict() for m in ms]
    if any(set(sd) != set(sds[0]) for sd in sds[1:]):
        raise SystemExit("the models have different parameter names")
    ms[0].load_state_dict(mix(sds, w))
    out = Path(a.output)
    ms[0].save_pretrained(str(out))
    fam = None
    for m in a.models:
        meta = Path(m) / "meta.json"
        if meta.exists():
            fam = json.loads(meta.read_text()).get("fam") or fam
    (out / "meta.json").write_text(json.dumps({"soup_of": a.models, "weights": w, "fam": fam or "qwen"}, indent=1))
    print(f"saved {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
