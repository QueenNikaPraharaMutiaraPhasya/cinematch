"""Run from the project root with python -m scripts.smoke_variants."""

import json

import numpy as np

from backend.app.services.nb import NBData
from backend.app.services.variant_runner import METHODS, run_variant


def synthetic_inputs():
    store = NBData(
        emb=np.array([[1, 0], [0, 1]], dtype=np.float32),
        conv_ids=["a", "b"], contexts=["first", "second"],
        items=[[("1", "Movie A"), ("2", "Movie B"), ("3", "Movie C")],
               [("1", "Movie A"), ("4", "Movie D")]],
    )
    queries = [("I hated Movie A but loved Movie B", np.array([1, 0], dtype=np.float32))]
    return store, queries


def synthetic_classifier(clauses):
    return [{"label": "NEGATIVE" if "hated" in clause else "POSITIVE", "score": 1.0}
            for clause in clauses]


def smoke():
    store, queries = synthetic_inputs()
    results = {}
    for method, (k29, k30) in METHODS.items():
        options = {}
        if k29:
            options["liked_lookup"] = {("a", "1"): 0, ("a", "2"): 1, ("a", "3"): 1, ("b", "1"): 1,
                                       ("b", "4"): 2}
        if k30:
            options["analyzer"] = synthetic_classifier
        if method == "oracle":
            options["gold"] = [{"2"}]
        results[method] = run_variant(store, queries, method=method, k29=k29, k30=k30,
                                      n=2, embedding_revision="synthetic", **options)
    return results


if __name__ == "__main__":
    print(json.dumps(smoke(), indent=2))
