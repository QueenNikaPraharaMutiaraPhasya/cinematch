# backend/tests/test_excluded_context.py
"""Film ditolak tidak boleh muncul di teks Similar Conversation. Data SINTETIS."""

import numpy as np

from backend.app.services.context_filter import rows_mentioning_movies
from backend.app.services.nb import NBData
from backend.app.services.query_sentiment import build_title_index
from backend.app.services.recommender import Recommender


class FakeModel:
    def encode(self, text, normalize_embeddings=True, convert_to_numpy=True):
        return np.array([1.0, 0.0], dtype=np.float32)


def _data():
    # Film "1" hanya DISEBUT di teks c0, tidak disarankan di sana.
    return NBData(
        emb=np.array([[1.0, 0.0], [0.9, 0.44], [0.8, 0.6], [0.6, 0.8]], dtype=np.float32),
        conv_ids=["c0", "c1", "c2", "c3"],
        contexts=["I liked Get Out (2017) a lot", "something scary", "any thriller", "funny ones"],
        items=[
            [("2", "Film Dua (2001)")],
            [("1", "Get Out (2017)")],
            [("3", "Film Tiga (2002)")],
            [("4", "Film Empat (2003)")],
        ],
    )


def test_percakapan_yang_menyebut_dibuang_dan_diganti():
    rec = Recommender(data=_data(), model=FakeModel())
    result = rec.recommend_text("scary", k=2, n=10, excluded_movie_ids=["1"])
    assert [n.conversation_id for n in result.neighbors] == ["c2", "c3"]
    assert all("Get Out" not in n.context for n in result.neighbors)
    assert all("Get Out (2017)" not in n.item_titles for n in result.neighbors)


def test_tanpa_penolakan_tidak_ada_yang_dibuang():
    rec = Recommender(data=_data(), model=FakeModel())
    result = rec.recommend_text("scary", k=2, n=10)
    assert [n.conversation_id for n in result.neighbors] == ["c0", "c1"]


def test_aturan_pencocokan():
    index = build_title_index(
        [[("1", "Get Out (2017)"), ("2", "Up (2009)"), ("3", "Thor (2011)")]], generic=[]
    )
    contexts = ["i loved get out", "get outside now", "Wake up", "Up (2009) was fine",
                "thor the god", "Thor was fun", "Get Out (1999)"]
    assert rows_mentioning_movies(["1"], index, contexts) == {0}
    assert rows_mentioning_movies(["2"], index, contexts) == {3}
    assert rows_mentioning_movies(["3"], index, contexts) == {5}
