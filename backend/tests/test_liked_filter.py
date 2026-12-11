# backend/tests/test_liked_filter.py
"""Tes varian K29 (saring liked=0).
Tes unit memakai data ILUSTRASI buatan sendiri. Tes needs_data memakai data ReDial asli."""

import math
from pathlib import Path

import numpy as np
import pytest

from backend.app.services.liked_filter import drop_disliked, load_liked_lookup
from backend.app.services.nb import NBData, find_neighbors, load_data, vote

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
EMB = ROOT / "data" / "embeddings"
HAS_DATA = all(
    p.exists()
    for p in [
        PROCESSED / "pairs.csv",
        PROCESSED / "pairs_liked.csv",
        PROCESSED / "conversations.csv",
        EMB / "train_emb.npy",
        EMB / "test_emb.npy",
    ]
)
needs_data = pytest.mark.skipif(not HAS_DATA, reason="data olahan/embedding belum dibuat")


def unit(deg):
    rad = math.radians(deg)
    return [math.cos(rad), math.sin(rad)]


# ILUSTRASI: tiga percakapan pada sudut 0, 10, 20 derajat
@pytest.fixture
def data():
    return NBData(
        emb=np.array([unit(0), unit(10), unit(20)], dtype=np.float32),
        conv_ids=["c0", "c1", "c2"],
        contexts=["k0", "k1", "k2"],
        items=[
            [("m1", "Film 1"), ("m2", "Film 2")],
            [("m2", "Film 2"), ("m3", "Film 3")],
            [("m2", "Film 2")],
        ],
    )


QUERY = np.array([1.0, 0.0], dtype=np.float32)


def test_removes_only_disliked(data):
    lookup = {("c0", "m1"): 1, ("c0", "m2"): 0, ("c1", "m2"): 2, ("c1", "m3"): 1, ("c2", "m2"): 1}
    new, stats = drop_disliked(data, lookup)
    assert new.items[0] == [("m1", "Film 1")]
    assert new.items[1] == [("m2", "Film 2"), ("m3", "Film 3")]
    assert new.items[2] == [("m2", "Film 2")]
    assert stats["removed"] == 1
    assert stats["unlabeled"] == 0


def test_original_data_not_modified(data):
    before = [list(x) for x in data.items]
    drop_disliked(data, {("c0", "m2"): 0})
    assert data.items == before


def test_embeddings_and_ids_unchanged(data):
    new, _ = drop_disliked(data, {("c0", "m2"): 0})
    assert new.emb is data.emb
    assert new.conv_ids == data.conv_ids
    assert new.contexts == data.contexts


def test_unlabeled_items_are_kept_and_counted(data):
    new, stats = drop_disliked(data, {})
    assert new.items == data.items
    assert stats["unlabeled"] == 5
    assert stats["removed"] == 0


def test_disliked_vote_is_not_counted(data):
    lookup = {("c0", "m1"): 1, ("c0", "m2"): 1, ("c1", "m2"): 0, ("c1", "m3"): 1, ("c2", "m2"): 1}
    before = {r.movie_id: r.votes for r in vote(find_neighbors(QUERY, data, k=3), data)}
    new, _ = drop_disliked(data, lookup)
    after = {r.movie_id: r.votes for r in vote(find_neighbors(QUERY, new, k=3), new)}
    assert before["m2"] == 3
    assert after["m2"] == 2
    assert after["m1"] == before["m1"] and after["m3"] == before["m3"]


def test_conversation_with_only_disliked_items_stays_neighbor(data):
    lookup = {("c2", "m2"): 0}
    new, stats = drop_disliked(data, lookup)
    assert stats["conversations_without_items"] == 1
    nbs = find_neighbors(QUERY, new, k=3)
    assert [n.row for n in nbs] == [0, 1, 2]
    assert vote(nbs, new)  # tidak error, tetap ada hasil dari tetangga lain


@needs_data
def test_real_removed_counts_match_report():
    # Angka dari docs/liked_pairs_report.txt: train 1947, test 249
    for split, expected in (("train", 1947), ("test", 249)):
        d = load_data(split, PROCESSED, EMB)
        new, stats = drop_disliked(d, load_liked_lookup(split, PROCESSED / "pairs_liked.csv"))
        assert stats["unlabeled"] == 0
        assert stats["removed"] == expected
        assert len(new.items) == len(d.items)
