"""Rank a fixed sequence of (visible query, embedding) pairs on a raw NBData store."""

from . import sentiment
from .evaluation import popularity_ranking
from .exclusion_baselines import RULE_VERSION, mention_ids
from .liked_filter import drop_disliked, load_liked_lookup
from .nb import find_neighbors, vote
from .query_sentiment import AnalysisStatus, analyze_exclusions, build_title_index, flagged_ids

METHODS = {
    "popularity": (False, False),
    "nb": (False, False),
    "all_mention": (False, False),
    "rule": (False, False),
    "k30": (False, True),
    "oracle": (False, False),
    "k29": (True, False),
    "k29_k30": (True, True),
}


def _oracle_labels(gold, count):
    if not isinstance(gold, (list, tuple)) or len(gold) != count:
        raise ValueError("Oracle requires one explicit ID set per query")
    for ids in gold:
        if not isinstance(ids, (set, list, tuple, frozenset)) or any(
            not isinstance(mid, str) or not mid.strip() for mid in ids
        ):
            raise ValueError("Invalid oracle labels")
    return gold


def _identify(method, query, index, gold, analyzer):
    if method == "oracle":
        return AnalysisStatus.DISABLED, set(gold)
    if method in ("all_mention", "rule"):
        return AnalysisStatus.DISABLED, mention_ids(query, index, rule_based=method == "rule")
    status, flagged = analyze_exclusions(query, index, analyzer, enabled=METHODS[method][1])
    return status, set(flagged_ids(flagged))


def run_variant(store, queries, *, k29: bool, k30: bool, k=90, n=10, method=None,
                gold=None, embedding_revision=None, analyzer=None, liked_lookup=None):
    """Return a complete audit record or raise. Optional injections support synthetic tests."""
    if type(k29) is not bool or type(k30) is not bool or any(
        type(value) is not int or value < 1 for value in (k, n)
    ):
        raise ValueError("Explicit K29/K30 booleans and positive integer k, n required")
    if method is None:
        method = { (False, False): "nb", (True, False): "k29",
                   (False, True): "k30", (True, True): "k29_k30" }[k29, k30]
    if METHODS.get(method) != (k29, k30):
        raise ValueError("Method and K29/K30 flags disagree")
    if (not k29 and liked_lookup is not None) or (not k30 and analyzer is not None):
        raise ValueError("Inactive component received an override")
    queries = list(queries)
    if method == "oracle":
        gold = _oracle_labels(gold, len(queries))
    elif gold is not None:
        raise ValueError("Only oracle accepts labels")

    requested = {"k29": k29, "k30": k30, "k": k, "n": n}
    stats = None
    if k29:
        lookup = load_liked_lookup("train") if liked_lookup is None else liked_lookup
        store, stats = drop_disliked(store, lookup)
        if stats["unlabeled"]:
            raise ValueError("Incomplete K29 lookup for this store")
    index = build_title_index(store.items) if k30 or method in ("all_mention", "rule") else None
    classifier = sentiment.analyze_many if analyzer is None else analyzer
    actual = {"k29": stats is not None, "k30": k30 and index is not None, "k": k, "n": n}
    popular = popularity_ranking(store, n=None) if method == "popularity" else None
    rows = []
    for position, (query, embedding) in enumerate(queries):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Expected a nonempty query prefix")
        status, excluded = _identify(method, query, index, gold[position] if gold else None, classifier)
        if status == AnalysisStatus.FAILED:
            raise RuntimeError(f"K30 FAILED at query {position}, run invalid")
        if popular is None:
            neighbors = find_neighbors(embedding, store, k)
            before = [item.movie_id for item in vote(neighbors, store)]
        else:
            neighbors = []
            before = popular
        after = [mid for mid in before if mid not in excluded][:n]
        rows.append({
            "position": position,
            "analysis_status": status.value,
            "excluded_ids": sorted(excluded),
            "detected_excluded_ids": [] if method == "oracle" else sorted(excluded),
            "applied_excluded_ids": [mid for mid in before if mid in excluded],
            "neighbor_count": len(neighbors),
            "candidate_count": len(before),
            "ranking_before": before,
            "ranking": after,
            "final_length": len(after),
        })
    revision = None
    if k30 and any(row["analysis_status"] == "SUCCESS" for row in rows):
        if analyzer is None:
            from huggingface_hub import try_to_load_from_cache
            from pathlib import Path
            config = try_to_load_from_cache(sentiment.MODEL_NAME, "config.json")
            if isinstance(config, str):
                revision = Path(config).parent.name
    return {
        "method": method, "requested": requested, "actual": actual,
        "filter_stats": stats, "rows": rows,
        "embedding_revision": embedding_revision,
        "classifier_source": ("injected" if analyzer is not None else sentiment.MODEL_NAME) if k30 else None,
        "classifier_cache_revision": revision,
        "rule_version": RULE_VERSION if method == "rule" else None,
    }
