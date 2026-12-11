"""Rebuild ViDx-ret from the upstream English datasets plus a Vietnamese translation.

The DDXPlus part (``ddxplus.jsonl``) is released in full. For iCraft-MD, MedQA and AgentClinic-MedQA this directory releases
identifiers, splits, gold labels, options, line alignments (``manifest.jsonl``) and candidate pools (``pools.json``), and this
script rebuilds the queries and cards:

    # 1. extract the English items to translate (one item per case; same line layout as the paper's translation run)
    python benchmarks/vidx_ret/build.py extract --mediq-dir MediQ/data --agentclinic AgentClinic/agentclinic_medqa_extended.jsonl \\
        --out work/
    # 2. translate work/to_translate.jsonl with prompts/translation.txt (one JSON {"lines": [...]} per item), saved as
    #    JSONL rows {"key": ..., "lines": [...]}
    # 3. assemble queries and cards; --names maps AgentClinic English diagnoses to Vietnamese card names
    python benchmarks/vidx_ret/build.py assemble --work work/ --translations work/translated.jsonl --names names.json --out built/

Upstream sources: MediQ (https://github.com/stellalisy/mediQ, ``data/all_craft_md.jsonl`` and ``data/all_dev_good.jsonl``) and
AgentClinic (https://github.com/SamuelSchmidgall/AgentClinic, ``agentclinic_medqa_extended.jsonl``); their SHA-256 sums used in the
paper are in ``benchmarks/SOURCES.json``.

Rules (as in the paper): a query keeps the case lines whose English version does not contain the gold diagnosis; the field
prefixes ``Patient_Actor >``, ``Physical_Examination_Findings >`` and ``Test_Results >`` are removed; a card reads
"Vietnamese name (English name)". For iCraft-MD and MedQA the Vietnamese name of an option is its most frequent translation
across items. Answer fields of AgentClinic (``Correct_Diagnosis``, ``Objective_for_Doctor``, ``Management_and_Follow_Up``) are
never shown.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRCS = ("craft", "imedqa", "ddxplus", "agentclinic")
PREFIX = re.compile(r"^(?:Patient_Actor|Physical_Examination_Findings|Test_Results)\s*>\s*")
AC_DROP = ("Correct_Diagnosis", "Objective_for_Doctor", "Management_and_Follow_Up")
DIGITS = re.compile(r"\d+")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open(encoding="utf-8") if x.strip()]


def _wjsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def flatten(o, p: str = "") -> list[str]:
    """AgentClinic nested record → lines ``Section > key: value``; lists joined with ``; ``."""
    if isinstance(o, dict):
        return [x for k, v in o.items() for x in flatten(v, f"{p} > {k}" if p else k)]
    if isinstance(o, list):
        return [f"{p}: " + "; ".join(map(str, o))]
    return [f"{p}: {o}"]


def mediq_cases(path: Path, src: str) -> dict[str, dict]:
    out = {}
    for i, x in enumerate(path.open(encoding="utf-8")):
        r = json.loads(x)
        if not r.get("context"):
            continue
        cid = f"{src}:{r.get('id', i)}:{i}"
        out[cid] = {"cid": cid, "src": src, "kind": "mcq", "lines_en": list(r["context"]), "question_en": r["question"],
                    "options_en": r["options"], "answer": r["answer_idx"]}
    return out


def agentclinic_cases(path: Path) -> dict[str, dict]:
    out = {}
    for i, x in enumerate(ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()):
        o = json.loads(x)["OSCE_Examination"]
        lines = [ln for k, v in o.items() if k not in AC_DROP for ln in flatten(v, k)]
        out[f"ac:{i}"] = {"cid": f"ac:{i}", "src": "agentclinic", "kind": "free", "lines_en": lines, "answer": o["Correct_Diagnosis"]}
    return out


def card(vi: str, en: str) -> str:
    vi, en = (vi or "").strip(), (en or "").strip()
    return f"{vi} ({en})" if vi and vi.lower() != en.lower() else (vi or en)


def cmd_extract(a) -> int:
    man = _jsonl(HERE / "manifest.jsonl")
    cases = {**mediq_cases(a.mediq_dir / "all_craft_md.jsonl", "craft"), **mediq_cases(a.mediq_dir / "all_dev_good.jsonl", "imedqa"),
             **agentclinic_cases(a.agentclinic)}
    items, bad = [], 0
    for m in man:
        c = cases.get(m["cid"])
        ok = c is not None and len(c["lines_en"]) == m["n_lines"]
        if ok and c["kind"] == "mcq":
            ok = c["options_en"][c["answer"]].strip() == m["gold"] and [o.strip() for o in c["options_en"].values()] == m["opts"]
        elif ok:
            ok = c["answer"].strip() == m["gold"]
        if not ok:
            bad += 1
            print(f"mismatch with upstream data: {m['cid']}", file=sys.stderr)
            continue
        lines = c["lines_en"] + ([c["question_en"]] + [f"{k}. {v}" for k, v in c["options_en"].items()] if c["kind"] == "mcq" else [c["answer"]])
        items.append({"key": f"case:{c['cid']}", "lines": lines})
    a.out.mkdir(parents=True, exist_ok=True)
    _wjsonl(a.out / "to_translate.jsonl", items)
    _wjsonl(a.out / "cases_en.jsonl", [cases[m["cid"]] for m in man if m["cid"] in cases])
    print(f"{len(items)} items to translate · {bad} manifest rows not found in the upstream files")
    return 0 if bad == 0 else 1


def cmd_assemble(a) -> int:
    man = _jsonl(HERE / "manifest.jsonl")
    cases = {c["cid"]: c for c in _jsonl(a.work / "cases_en.jsonl")}
    tr = {r["key"]: r["lines"] for r in _jsonl(a.translations)}
    names = json.loads(a.names.read_text(encoding="utf-8")) if a.names else {}
    pools = json.loads((HERE / "pools.json").read_text(encoding="utf-8"))
    cnt = collections.Counter()
    vi = {}
    for m in man:
        c = cases[m["cid"]]
        d = tr.get(f"case:{m['cid']}")
        L = len(c["lines_en"])
        n_extra = 1 + len(c["options_en"]) if c["kind"] == "mcq" else 1
        if d is None or len(d) != L + n_extra:
            cnt["missing_or_misaligned"] += 1
            continue
        src_lines = c["lines_en"] + ([c["question_en"]] + list(c["options_en"].values()) if c["kind"] == "mcq" else [c["answer"]])
        if a.check_digits and not all(all(collections.Counter(DIGITS.findall(t))[k] >= v for k, v in collections.Counter(DIGITS.findall(s)).items())
                                      for s, t in zip(src_lines, d)):
            cnt["digit_check_failed"] += 1
            continue
        v = {"lines": d[:L]}
        if c["kind"] == "mcq":
            v["options"] = {k: re.sub(r"^\s*[A-E][.)]\s*", "", s).strip() for k, s in zip(c["options_en"], d[L + 1:])}
        vi[m["cid"]] = v
    votes = collections.defaultdict(collections.Counter)
    for m in man:
        if m["src"] in ("craft", "imedqa") and m["cid"] in vi:
            c = cases[m["cid"]]
            for k, en in c["options_en"].items():
                t = vi[m["cid"]]["options"].get(k)
                if t:
                    votes[en.strip()][t.strip()] += 1
    queries = [json.loads(x) for x in (HERE / "ddxplus.jsonl").open(encoding="utf-8")]
    queries = [{**q, "src": "ddxplus", "opts": []} for q in queries]
    for m in man:
        if m["cid"] not in vi:
            continue
        lv = vi[m["cid"]]["lines"]
        queries.append({"cid": m["cid"], "src": m["src"], "split": m["split"], "q": "\n".join(PREFIX.sub("", lv[j]) for j in m["kept_lines"]),
                        "gold": m["gold"], "opts": m["opts"]})
    cards = {"ddxplus": [json.loads(x) for x in (HERE.parent / "ddxplus_vi" / "cards.jsonl").open(encoding="utf-8")]}
    for s in ("craft", "imedqa"):
        cards[s] = [{"id": en, "text": card(votes[en].most_common(1)[0][0] if votes[en] else en, en)} for en in pools[s]]
    cards["agentclinic"] = [{"id": en, "text": card(names.get(en, ""), en)} for en in pools["agentclinic"]]
    cnt["agentclinic_without_vi_name"] = sum(en not in names for en in pools["agentclinic"])
    for s in SRCS:
        cards[s] = sorted(cards[s], key=lambda x: x["id"])
    a.out.mkdir(parents=True, exist_ok=True)
    _wjsonl(a.out / "queries.jsonl", queries)
    (a.out / "cards.json").write_text(json.dumps(cards, ensure_ascii=False))
    by = collections.Counter(f"{q['src']}:{q['split']}" for q in queries)
    print(json.dumps({"queries": len(queries), "by_source_split": dict(sorted(by.items())), "counts": dict(cnt)}, ensure_ascii=False, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--mediq-dir", type=Path, required=True)
    e.add_argument("--agentclinic", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("assemble")
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--translations", type=Path, required=True)
    s.add_argument("--names", type=Path, default=None)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--no-digit-check", dest="check_digits", action="store_false")
    a = ap.parse_args()
    return cmd_extract(a) if a.cmd == "extract" else cmd_assemble(a)


if __name__ == "__main__":
    sys.exit(main())
