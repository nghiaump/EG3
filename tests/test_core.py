"""CPU unit tests (no model download): aspects, ranking, statistics, lexical baselines and the keyed sampler."""
from __future__ import annotations

import numpy as np
import pytest

from eg3 import aspects, lexical, ranking, stats


def test_aspect_schema():
    assert len(aspects.FINE) == 24 and len(aspects.KEYS) == 25
    assert aspects.parse_label(1) == "definition" and aspects.parse_label(25) == "management"
    assert aspects.parse_label(0) is None
    assert aspects.parse_label(26) is False and aspects.parse_label("3") is False and aspects.parse_label(True) is False


def test_rank_ties_do_not_follow_list_order():
    qs = [{"cid": f"q{i}", "gold": g, "cands": ["A", "B", "C", "D"]} for i, g in enumerate("ABCD")]
    rows = ranking.rank_ddxplus(np.zeros((4, 4)), qs, ["A", "B", "C", "D"])
    # with constant scores the gold rank depends on the hash of its id, not on its position
    assert sorted(r["rank"] for r in rows) == [1, 2, 3, 4]


def test_rank_vidx_counts_cards_outside_options():
    qs = [{"cid": "a", "src": "craft", "gold": "B", "opts": ["A", "B", "C", "D"]}]
    rows = ranking.rank_vidx(np.array([[0.1, 0.9, 0.2, 0.0, 0.95]]), qs, ["A", "B", "C", "D", "E"])
    assert rows[0]["rank"] == 2 and rows[0]["mcq1"] == 1.0


def test_vidisaspect_row_and_column_errors():
    qs = [{"qid": "1", "aid": "1", "block": "symptoms", "gold": "g",
           "cands": [{"id": "g", "role": "gold"}, {"id": "r", "role": "row"}, {"id": "c", "role": "col"}]}]
    rows = ranking.rank_vidisaspect(np.array([[0.2, 0.9, 0.1]]), qs, ["g", "r", "c"])
    assert rows[0]["row_err"] == 1.0 and rows[0]["col_err"] == 0.0 and rows[0]["rank"] == 2


def test_card_scores_take_max_over_passages():
    P = np.array([[0.1, 0.7, 0.3]])
    S = ranking.card_scores(P, np.array([0, 0, 1]), 2)
    assert S.tolist() == [[0.7, 0.3]]


def test_bootstrap_outcomes():
    a = {str(i): 0.5 for i in range(200)}
    assert stats.paired_bootstrap(a, {k: v + 0.1 for k, v in a.items()})["outcome"] == "gain"
    assert stats.paired_bootstrap(a, dict(a))["outcome"].startswith("ALARM")
    rng = np.random.default_rng(0)
    b = {k: v + rng.normal(-0.05, 0.01) for k, v in a.items()}
    assert stats.paired_bootstrap(a, b)["outcome"] == "no gain"
    assert stats.paired_bootstrap(a, b, noninf=-0.01)["outcome"] == "inferior"


def test_stratified_macro_weights_sources_equally():
    ra = {f"x{i}": {"src": "craft", "mrr": 0.0} for i in range(10)} | {f"y{i}": {"src": "ddxplus", "mrr": 0.0} for i in range(100)}
    rb = {k: {**v, "mrr": 1.0 if v["src"] == "craft" else 0.0} for k, v in ra.items()}
    out = stats.stratified_macro_bootstrap(ra, rb, ("craft", "ddxplus"))
    assert out["diff"] == pytest.approx(0.5)


def test_fold_and_bm25():
    assert lexical.fold("Đái tháo đường") == "dai thao duong"
    S = lexical.bm25_scores(["đau ngực"], ["đau bụng vùng thượng vị", "đau ngực trái lan vai", "ho khan"])
    assert int(np.argmax(S[0])) == 1


def test_keyed_sampler_list_labels():
    datasets = pytest.importorskip("datasets")
    torch = pytest.importorskip("torch")
    pytest.importorskip("sentence_transformers")
    from eg3.sampler import KeyedNoDuplicatesBatchSampler

    def batches(labels, bs):
        n = len(labels)
        ds = datasets.Dataset.from_dict({"anchor": [f"a{i}" for i in range(n)], "positive": [f"p{i}" for i in range(n)], "label": labels})
        g = torch.Generator()
        return list(KeyedNoDuplicatesBatchSampler(ds, batch_size=bs, drop_last=True, generator=g, seed=0))

    # negatives outside the anchor classes: only the distinct-anchor rule binds, so full batches exist
    lab = [[i % 6, 100 + i % 3, -1, -1] for i in range(24)]
    out = batches(lab, 3)
    assert out and all(len(b) == 3 and len({lab[i][0] for i in b}) == 3 for b in out)
    # negatives that are other rows' anchor classes: no emitted batch may hold a row whose negative is another row's anchor
    lab = [[i % 6, (i + 1) % 6, -1, -1] for i in range(24)]
    for b in batches(lab, 2):
        anchors = {lab[i][0] for i in b}
        assert len(anchors) == 2 and not ({lab[i][1] for i in b} & anchors)
