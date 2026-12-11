"""Render DDXPlus patients as Vietnamese queries and verify the released DDXPlus-Vi files (and the DDXPlus part of ViDx-ret).

    python benchmarks/ddxplus_vi/build.py --ddxplus-dir /path/to/ddxplus            # verify every released query
    python benchmarks/ddxplus_vi/build.py --ddxplus-dir /path/to/ddxplus --render 17 42   # print patients 17 and 42

``--ddxplus-dir`` holds the English DDXPlus release (``release_test_patients.zip``, ``release_evidences.json``). A query is
rendered deterministically, without any model call: one line for age and sex, then one "question → answer" line per evidence
code (the initial evidence first), with every English string replaced by its entry in ``glossary_vi.json``. Lines whose
English version contains the gold pathology name are removed. ``cid`` ``ddx:<i>`` is row ``i`` of the test-patient CSV.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _parts(ev: str) -> tuple[str, str | None]:
    if "_@_" in ev:
        a, b = ev.split("_@_", 1)
        return a, b
    return ev, None


def render(row: dict, E: dict, tr: dict | None = None) -> list[str]:
    """Patient row → lines. ``tr`` maps English strings to Vietnamese; ``None`` renders English."""
    t = (lambda s: tr[s]) if tr is not None else (lambda s: s)
    vi = tr is not None
    sex = {"F": "nữ" if vi else "female", "M": "nam" if vi else "male"}[row["SEX"]]
    head = f"Tuổi: {row['AGE']} · giới: {sex}" if vi else f"Age: {row['AGE']} · sex: {sex}"
    groups: dict[str, list[str]] = {}
    evs = [row["INITIAL_EVIDENCE"]] + [e for e in json.loads(row["EVIDENCES"].replace("'", '"')) if e != row["INITIAL_EVIDENCE"]]
    for ev in evs:
        code, val = _parts(ev)
        g = groups.setdefault(code, [])
        if val is None:
            continue
        if val.startswith("V_"):
            g.append(t(E[code]["value_meaning"][val]["en"]))
        else:
            g.append(f"{val} ({'thang 0–10' if vi else 'scale 0–10'})")
    lines = [head]
    for code, vals in groups.items():
        ans = ", ".join(vals) if vals else ("Có" if vi else "Yes")
        lines.append(f"{t(E[code]['question_en'])} → {ans}")
    return lines


def query(row: dict, E: dict, gl: dict) -> str:
    gold = row["PATHOLOGY"]
    vi, en = render(row, E, gl), render(row, E)
    return "\n".join(v for e, v in zip(en, vi) if gold.lower() not in e.lower())


def candidates(row: dict) -> list[str]:
    dd = json.loads(row["DIFFERENTIAL_DIAGNOSIS"].replace("'", '"')) if row["DIFFERENTIAL_DIAGNOSIS"] else []
    return sorted({d[0] for d in dd})


def patients(ddx_dir: Path, wanted: set[int]) -> dict[int, dict]:
    z = zipfile.ZipFile(ddx_dir / "release_test_patients.zip")
    out = {}
    with z.open(z.namelist()[0]) as fh:
        for i, row in enumerate(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8"))):
            if i in wanted:
                out[i] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ddxplus-dir", required=True, type=Path)
    ap.add_argument("--render", nargs="*", type=int, help="print the rendered query of these patient indices")
    a = ap.parse_args()
    E = json.loads((a.ddxplus_dir / "release_evidences.json").read_text(encoding="utf-8"))
    gl = json.loads((HERE / "glossary_vi.json").read_text(encoding="utf-8"))
    if a.render:
        P = patients(a.ddxplus_dir, set(a.render))
        for i in a.render:
            print(f"── ddx:{i} · gold {P[i]['PATHOLOGY']}\n{query(P[i], E, gl)}\n")
        return 0
    files = {f"ddxplus_vi/{n}.jsonl": HERE / f"{n}.jsonl" for n in ("dev", "test", "test2", "test3")}
    files["vidx_ret/ddxplus.jsonl"] = HERE.parent / "vidx_ret" / "ddxplus.jsonl"
    rows = {k: [json.loads(x) for x in f.open(encoding="utf-8")] for k, f in files.items()}
    P = patients(a.ddxplus_dir, {int(r["cid"].split(":")[1]) for rs in rows.values() for r in rs})
    bad = 0
    for k, rs in rows.items():
        n_bad = 0
        for r in rs:
            row = P[int(r["cid"].split(":")[1])]
            ok = query(row, E, gl) == r["q"] and row["PATHOLOGY"] == r["gold"] and ("cands" not in r or candidates(row) == r["cands"])
            n_bad += not ok
        print(f"{k}: {len(rs) - n_bad}/{len(rs)} queries reproduced")
        bad += n_bad
    print("OK" if bad == 0 else f"MISMATCH: {bad} queries differ")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
