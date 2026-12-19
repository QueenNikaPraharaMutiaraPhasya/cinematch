import pytest

from backend.app.services.exclusion_baselines import mention_ids
from backend.app.services.query_sentiment import build_title_index
from backend.app.services.variant_runner import run_variant
from scripts.smoke_variants import smoke, synthetic_inputs


@pytest.mark.parametrize("query, expected", [
    ("Movie A", {"1"}), ("I love Movie B", {"2"}), ("I hated Movie A", {"1"}),
    ("I saw Movie A and Movie C", {"1", "3"}), ("Movie A, Movie A", {"1"}),
    ("anything funny", set()), ("I liked Movie X", set()),
])
def test_all_mention(query, expected):
    store, _ = synthetic_inputs()
    assert mention_ids(query, build_title_index(store.items), rule_based=False) == expected


@pytest.mark.parametrize("cue", ["hate", "hated", "dislike", "disliked", "did not like",
                                 "didn't like", "don't recommend", "do not recommend"])
def test_direct_cues(cue):
    store, _ = synthetic_inputs()
    assert mention_ids("I " + cue + " Movie A", build_title_index(store.items),
                       rule_based=True) == {"1"}


@pytest.mark.parametrize("query, expected", [
    ("I hated Movie A but loved Movie B", {"1"}),
    ("I loved Movie A but disliked Movie B", {"2"}),
    ("I hated Movie A and Movie B", {"1", "2"}),
    ("I did not hate Movie A", set()), ("I hate horror but liked Movie C", set()),
    ("I loved Movie A and hated Movie B", {"2"}),
    ("Movie A was fine. I hated it", set()),
])
def test_rule_scope(query, expected):
    store, _ = synthetic_inputs()
    assert mention_ids(query, build_title_index(store.items), rule_based=True) == expected


def test_shared_ranking():
    results = smoke()
    assert len(results) == 8
    original = results["nb"]["rows"][0]["ranking_before"]
    for method, result in results.items():
        assert result["requested"] == result["actual"]
        row = result["rows"][0]
        before = row["ranking_before"]
        if method not in ("popularity", "k29", "k29_k30"):
            assert before == original
        assert row["ranking"] == [mid for mid in before if mid not in row["excluded_ids"]][:2]
        assert row["final_length"] == len(set(row["ranking"])) <= 2
    assert results["oracle"]["rows"][0]["applied_excluded_ids"] == ["2"]
    assert results["k30"]["rows"][0]["applied_excluded_ids"] == ["1"]
    assert results["all_mention"]["rows"][0]["ranking"] == ["3", "4"]


@pytest.mark.parametrize("gold", [None, [], [None], ["1"], [[1]]])
def test_invalid_oracle(gold):
    with pytest.raises(ValueError):
        run_variant(*synthetic_inputs(), method="oracle", k29=False, k30=False, gold=gold)


def test_oracle_uses_only_supplied_ids():
    result = run_variant(*synthetic_inputs(), method="oracle", k29=False, k30=False,
                         gold=[["2", "2", "999"]])
    row = result["rows"][0]
    assert row["applied_excluded_ids"] == ["2"]
    assert row["detected_excluded_ids"] == []
    assert row["ranking"] == ["1", "3", "4"]


def test_conflicting_flags():
    with pytest.raises(ValueError):
        run_variant(*synthetic_inputs(), method="rule", k29=True, k30=False)
