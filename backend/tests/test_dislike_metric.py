# backend/tests/test_dislike_metric.py
"""Tes metrik 'film yang ditolak muncul di hasil'. Data ILUSTRASI buatan sendiri; nilai dihitung tangan."""

import numpy as np
import pytest

from backend.app.services.dislike_metric import (
    disliked_sets,
    dislike_hit_at_k,
    dislike_share_at_k,
    evaluate_dislike,
    paired_hit_difference,
)
from backend.app.services.nb import NBData


def test_hit_depends_on_position():
    ranked = ["a", "b", "c"]
    assert dislike_hit_at_k(ranked, {"c"}, 2) == 0.0
    assert dislike_hit_at_k(ranked, {"c"}, 3) == 1.0


def test_share_divides_by_k():
    ranked = ["a", "b", "c", "d"]
    assert dislike_share_at_k(ranked, {"b", "c"}, 2) == pytest.approx(0.5)
    assert dislike_share_at_k(ranked, {"b", "c"}, 4) == pytest.approx(0.5)
    assert dislike_share_at_k(ranked, {"b", "c"}, 1) == 0.0


def test_share_short_list_still_divides_by_k():
    assert dislike_share_at_k(["x"], {"x"}, 5) == pytest.approx(0.2)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        dislike_hit_at_k(["a"], {"a"}, 0)
    with pytest.raises(ValueError):
        dislike_hit_at_k(["a"], set(), 1)
    with pytest.raises(ValueError):
        dislike_share_at_k(["a"], set(), 1)


def test_evaluate_skips_queries_without_disliked():
    rankings = [["x"], ["a"], ["z"]]
    disliked = [{"x"}, set(), {"y"}]
    res = evaluate_dislike(rankings, disliked, ks=(1,))
    assert res["n_queries"] == 2
    assert res["hit"][1][0] == pytest.approx(0.5)     # (1 + 0) / 2
    assert res["share"][1][0] == pytest.approx(0.5)


def test_evaluate_raises_when_no_disliked_anywhere():
    with pytest.raises(ValueError):
        evaluate_dislike([["a"]], [set()])


def test_evaluate_length_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate_dislike([["a"]], [{"a"}, {"b"}])


def test_disliked_sets_uses_only_label_zero():
    data = NBData(
        emb=np.zeros((2, 2), dtype=np.float32),
        conv_ids=["c0", "c1"],
        contexts=["k0", "k1"],
        items=[[("m1", "A"), ("m2", "B")], [("m3", "C")]],
    )
    lookup = {("c0", "m1"): 0, ("c0", "m2"): 1, ("c1", "m3"): 2}
    assert disliked_sets(data, lookup) == [{"m1"}, set()]


def test_paired_difference():
    base = [["a"], ["b"]]
    var = [["z"], ["b"]]
    disliked = [{"a"}, {"y"}]   # query 1: asli kena (1), varian tidak (0); query 2: keduanya tidak
    mean, se, flag = paired_hit_difference(base, var, disliked, 1)
    assert mean == pytest.approx(-0.5)
    assert isinstance(flag, bool)
