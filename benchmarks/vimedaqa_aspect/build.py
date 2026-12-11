"""Rebuild ViMedAQA-Aspect from the public ViMedAQA release (``tmnam20/ViMedAQA``, configuration ``all``).

    python benchmarks/vimedaqa_aspect/build.py --out benchmarks/vimedaqa_aspect/built            # downloads the parquet files
    python benchmarks/vimedaqa_aspect/build.py --parquet-dir /path/to/ViMedAQA/all --out ...       # or reads a local copy

ViMedAQA-Aspect regroups ViMedAQA questions: the candidates of a question are all distinct passages (over the train,
validation and test splits) that share its ``keyword``, that is, the sections of articles about the same entity; the gold
is the question's own passage. Questions with fewer than three candidates are excluded. The dev set uses the validation
split and the test set the test split.

This directory releases only identifiers: ``qid`` (ViMedAQA ``question_idx``), an aspect group derived from the section
title, and passages as the first 16 hex digits of SHA-256 of the stripped passage text. The script restores the text and
checks that every identifier resolves and that each candidate list equals the passages of the question's keyword.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ID = "tmnam20/ViMedAQA"
SPLITS = ("train", "validation", "test")


def h16(text: str) -> str:
    return hashlib.sha256(text.strip().encode()).hexdigest()[:16]


def read_split(split: str, parquet_dir: Path | None) -> list[dict]:
    import pyarrow.parquet as pq
    name = f"{split}-00000-of-00001.parquet"
    if parquet_dir is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(REPO_ID, f"all/{name}", repo_type="dataset")
    else:
        path = parquet_dir / name
    return pq.read_table(path).to_pylist()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=HERE / "built")
    a = ap.parse_args()
    rows = {s: read_split(s, a.parquet_dir) for s in SPLITS}
    docs, by_kw = {}, collections.defaultdict(set)
    for s in SPLITS:
        for r in rows[s]:
            k = h16(r["context"])
            docs.setdefault(k, r["context"])
            by_kw[r["keyword"]].add(k)
    a.out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for split, src in (("dev", "validation"), ("test", "test")):
        by_q = {str(r["question_idx"]): r for r in rows[src]}
        out = []
        for m in map(json.loads, (HERE / f"{split}.jsonl").open(encoding="utf-8")):
            r = by_q.get(m["qid"])
            ok = r is not None and h16(r["context"]) == m["gold"] and set(m["cands"]) == by_kw[r["keyword"]] and m["gold"] in m["cands"]
            if not ok:
                bad += 1
                continue
            out.append({"qid": m["qid"], "q": r["question"], "gold": m["gold"], "cands": m["cands"], "aspect": m["aspect"]})
        with (a.out / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for x in out:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"{split}: {len(out)} questions restored")
    need = {c for split in ("dev", "test") for m in map(json.loads, (HERE / f"{split}.jsonl").open(encoding="utf-8")) for c in m["cands"]}
    with (a.out / "docs.jsonl").open("w", encoding="utf-8") as fh:
        for k in sorted(need & set(docs)):
            fh.write(json.dumps({"id": k, "text": docs[k]}, ensure_ascii=False) + "\n")
    missing = len(need - set(docs))
    print(f"{len(need) - missing} passages written · {missing} missing · {bad} questions not restored")
    return 0 if bad == 0 and missing == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
