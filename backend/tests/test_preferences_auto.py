# backend/tests/test_preferences_auto.py
"""Tahap 4 (pilihan B): preferensi otomatis per sesi. Data dan analyzer SINTETIS/PALSU."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.services.nb import NBData
from backend.app.services.recommender import Recommender


class FakeModel:
    def encode(self, text, normalize_embeddings=True, convert_to_numpy=True):
        return np.array([1.0, 0.0], dtype=np.float32)


def _label(clause):
    low = clause.lower()
    if "hate" in low:
        return {"label": "NEGATIVE", "score": 0.9}
    if "love" in low:
        return {"label": "POSITIVE", "score": 0.9}
    return {"label": "NEUTRAL", "score": 0.5}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main.absa, "analyze_pairs", lambda pairs: [_label(c) for c, _ in pairs])
    monkeypatch.setattr(main.sentiment, "analyze_many", lambda texts: [_label(t) for t in texts])
    data = NBData(
        emb=np.array([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [0.0, 1.0]], dtype=np.float32),
        conv_ids=["c0", "c1", "c2", "c3"],
        contexts=["a", "b", "c", "d"],
        items=[
            [("1", "Film Satu (2000)")],
            [("2", "Film Dua (2001)")],
            [("3", "Film Tiga (2002)")],
            [("9", "Film Jauh (2009)")],
        ],
    )
    main.app.state.recommender = Recommender(data=data, model=FakeModel())
    return TestClient(main.app)


def _post(client, query, **body):
    r = client.post("/recommend", json={"query": query, "k": 3, "n": 10, **body})
    assert r.status_code == 200, r.text
    return r.json()


def _ids(data):
    return sorted(x["movie_id"] for x in data["recommendations"])


HATE_SATU = [{"title": "Film Satu", "movie_ids": ["1"], "sentiment": "NEGATIVE"}]


def test_penolakan_dari_teks_disimpan(client):
    data = _post(client, "I hate Film Satu")
    assert data["automatic_preferences"] == HATE_SATU
    assert "1" not in _ids(data)


def test_penolakan_bertahan_di_query_berikutnya(client):
    first = _post(client, "I hate Film Satu")
    second = _post(client, "something fun", automatic_preferences=first["automatic_preferences"])
    assert "1" not in _ids(second)
    assert [n["conversation_id"] for n in second["neighbors"]] == ["c1", "c2", "c3"]
    assert second["automatic_preferences"] == HATE_SATU


def test_pujian_terbaru_membatalkan_penolakan(client):
    data = _post(client, "I love Film Satu", automatic_preferences=HATE_SATU)
    assert data["automatic_preferences"] == []
    assert data["detected_liked_movies"] == [{"title": "Film Satu", "movie_ids": ["1"]}]
    assert "1" in _ids(data)


def test_pujian_tidak_mengubah_tetangga(client):
    praised = _post(client, "I love Film Jauh")
    plain = _post(client, "something fun")
    assert praised["neighbors"] == plain["neighbors"]


def test_sebutan_netral_tidak_menghapus_riwayat(client):
    data = _post(client, "something like Film Satu", automatic_preferences=HATE_SATU)
    assert data["automatic_preferences"] == HATE_SATU


def test_sebutan_terakhir_menang_dalam_satu_query(client):
    assert _post(client, "I hate Film Satu. I love Film Satu")["automatic_preferences"] == []
    assert _post(client, "I love Film Satu. I hate Film Satu")["automatic_preferences"] == HATE_SATU


def test_penolakan_baru_ditambahkan_ke_riwayat(client):
    data = _post(client, "I hate Film Dua", automatic_preferences=HATE_SATU)
    assert [p["title"] for p in data["automatic_preferences"]] == ["Film Satu", "Film Dua"]
    assert _ids(data) == ["3", "9"]


def test_tombol_like_menghapus_dari_riwayat(client):
    data = _post(client, "something fun", automatic_preferences=HATE_SATU, liked_movie_ids=["1"])
    assert data["automatic_preferences"] == []
    assert "1" in _ids(data)


def test_query_kosong_tidak_menghilangkan_riwayat(client):
    assert _post(client, "", automatic_preferences=HATE_SATU)["automatic_preferences"] == HATE_SATU


def test_analyzer_gagal_riwayat_tetap_berlaku(client, monkeypatch):
    def boom(_):
        raise RuntimeError("gagal")

    monkeypatch.setattr(main.absa, "analyze_pairs", boom)
    monkeypatch.setattr(main.sentiment, "analyze_many", boom)
    data = _post(client, "I love Film Satu", automatic_preferences=HATE_SATU)
    assert data["automatic_preferences"] == HATE_SATU
    assert "1" not in _ids(data)
