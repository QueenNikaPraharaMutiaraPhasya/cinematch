# backend/tests/test_recommender_liked.py
"""Tes aktivasi K29 pada Recommender. Memakai model palsu agar tidak memuat MiniLM."""

import math
from pathlib import Path

import numpy as np
import pytest

from backend.app.services import recommender as rec_module
from backend.app.services.nb import NBData
from backend.app.services.recommender import Recommender

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
EMB = ROOT / "data" / "embeddings"
HAS_DATA = all(
    p.exists()
    for p in [PROCESSED / "pairs.csv", PROCESSED / "pairs_liked.csv",
              PROCESSED / "conversations.csv", EMB / "train_emb.npy"]
)
needs_data = pytest.mark.skipif(not HAS_DATA, reason="data olahan/embedding belum dibuat")


class FakeModel:
    def encode(self, text, normalize_embeddings=True, convert_to_numpy=True):
        return np.array([1.0, 0.0], dtype=np.float32)


def small_data():
    rad = math.radians(10)
    return NBData(
        emb=np.array([[1.0, 0.0], [math.cos(rad), math.sin(rad)]], dtype=np.float32),
        conv_ids=["c0", "c1"],
        contexts=["k0", "k1"],
        items=[[("m1", "Film 1"), ("m2", "Film 2")], [("m2", "Film 2")]],
    )


def test_injected_data_is_not_filtered_by_default():
    r = Recommender(data=small_data(), model=FakeModel())
    assert r.filter_stats is None
    assert r.data.items[0] == [("m1", "Film 1"), ("m2", "Film 2")]


def test_explicit_filter_removes_disliked(monkeypatch):
    monkeypatch.setattr(rec_module, "load_liked_lookup",
                        lambda split: {("c0", "m1"): 1, ("c0", "m2"): 0, ("c1", "m2"): 1})
    r = Recommender(data=small_data(), model=FakeModel(), filter_disliked=True)
    assert r.filter_stats["removed"] == 1
    res = r.recommend_text("anything", k=2, n=5)
    votes = {x.movie_id: x.votes for x in res.recommendations}
    assert votes == {"m1": 1, "m2": 1}


def test_missing_liked_file_warns_and_falls_back(monkeypatch):
    def boom(split):
        raise FileNotFoundError("pairs_liked.csv")
    monkeypatch.setattr(rec_module, "load_liked_lookup", boom)
    with pytest.warns(RuntimeWarning):
        r = Recommender(data=small_data(), model=FakeModel(), filter_disliked=True)
    assert r.filter_stats is None
    assert r.data.items[0] == [("m1", "Film 1"), ("m2", "Film 2")]


@needs_data
def test_default_app_mode_applies_k29_on_real_data():
    r = Recommender(model=FakeModel())
    assert r.filter_stats["removed"] == 1947
    assert r.filter_stats["unlabeled"] == 0
