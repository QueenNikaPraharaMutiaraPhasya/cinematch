# backend/tests/test_recommender_excluded.py
"""Tes K30 (per sesi): pengecualian film pada Recommender.recommend_text.
Data dan model di sini SINTETIS (ilustrasi); hitungan suara dibuat agar bisa dicek tangan."""

import numpy as np

from backend.app.schemas import RecommendRequest, RecommendResponse
from backend.app.services.nb import NBData, recommend
from backend.app.services.recommender import Recommender


class FakeModel:
    """Selalu mengembalikan vektor query [1, 0]."""

    def encode(self, text, normalize_embeddings=True, convert_to_numpy=True):
        return np.array([1.0, 0.0], dtype=np.float32)


def _data():
    # Query [1,0] -> similarity: c0=1.0, c1=0.8, c2=0.6, c3=0.0. Dengan k=3 tetangga = c0, c1, c2.
    emb = np.array([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
    items = [
        [("1", "Film Satu (2000)"), ("2", "Film Dua (2001)"), ("3", "Film Tiga (2002)")],  # c0
        [("1", "Film Satu (2000)"), ("2", "Film Dua (2001)")],                            # c1
        [("1", "Film Satu (2000)")],                                                      # c2
        [("9", "Film Jauh (2009)")],                                                      # c3
    ]
    return NBData(
        emb=emb,
        conv_ids=["c0", "c1", "c2", "c3"],
        contexts=["a", "b", "c", "d"],
        items=items,
    )


def _rec():
    return Recommender(data=_data(), model=FakeModel())


def _ids(res):
    return [r.movie_id for r in res.recommendations]


def test_tanpa_pengecualian_hasil_sama_dengan_sebelumnya():
    # Suara (hitung tangan): "1" = 3, "2" = 2, "3" = 1
    assert _ids(_rec().recommend_text("q", k=3, n=10)) == ["1", "2", "3"]


def test_daftar_kosong_atau_none_sama_dengan_tanpa_argumen():
    r = _rec()
    base = _ids(r.recommend_text("q", k=3, n=10))
    assert _ids(r.recommend_text("q", k=3, n=10, excluded_movie_ids=None)) == base
    assert _ids(r.recommend_text("q", k=3, n=10, excluded_movie_ids=[])) == base


def test_identik_dengan_fungsi_recommend_asli():
    r = _rec()
    _, direct = recommend(r.encode("q"), r.data, k=3, n=10)
    assert _ids(r.recommend_text("q", k=3, n=10)) == [x.movie_id for x in direct]

def test_film_dikecualikan_hilang():
    res = _rec().recommend_text("q", k=3, n=10, excluded_movie_ids=["1"])
    assert _ids(res) == ["9"]
    assert [nb.conversation_id for nb in res.neighbors] == ["c3"]


def test_hasil_tetap_penuh_n_setelah_pengecualian():
    res = _rec().recommend_text("q", k=3, n=2, excluded_movie_ids=["1"])
    assert _ids(res) == ["9"]
    assert len(res.recommendations) == 1
    assert res.k == 1


def test_beberapa_film_dikecualikan():
    res = _rec().recommend_text("q", k=3, n=10, excluded_movie_ids=["1", "3"])
    assert _ids(res) == ["9"]
    assert [nb.conversation_id for nb in res.neighbors] == ["c3"]


def test_id_tidak_dikenal_diabaikan():
    res = _rec().recommend_text("q", k=3, n=10, excluded_movie_ids=["999", "2"])
    assert _ids(res) == ["1", "9"]
    assert [nb.conversation_id for nb in res.neighbors] == ["c2", "c3"]

def test_id_ganda_tidak_masalah():
    res = _rec().recommend_text("q", k=3, n=10, excluded_movie_ids=["1", "1", "1"])
    assert _ids(res) == ["9"]
    assert [nb.conversation_id for nb in res.neighbors] == ["c3"]

def test_semua_dikecualikan_hasil_kosong_tanpa_error():
    res = _rec().recommend_text(
        "q",
        k=3,
        n=10,
        excluded_movie_ids=["1", "2", "3", "9"],
    )

    assert res.status == "no_valid_neighbors"
    assert res.k == 0
    assert res.neighbors == []
    assert res.recommendations == []
    assert res.top_similarity is None



def test_query_kosong_tetap_empty_query():
    res = _rec().recommend_text("   ", k=3, n=10, excluded_movie_ids=["1"])
    assert res.status == "empty_query"



def test_tetangga_berubah_oleh_pengecualian():
    r = _rec()

    a = [
        nb.conversation_id
        for nb in r.recommend_text("q", k=3, n=10).neighbors
    ]

    b = [
        nb.conversation_id
        for nb in r.recommend_text(
            "q", k=3, n=10, excluded_movie_ids=["1"]
        ).neighbors
    ]

    assert a == ["c0", "c1", "c2"]
    assert b == ["c3"]



def test_title_index_dibangun_malas_dari_data_aktif():
    r = _rec()
    assert r._title_index is None            # belum dibangun
    idx = r.title_index
    assert r._title_index is idx             # dibangun sekali, dipakai ulang
    assert r.title_index is idx
    assert "film satu" in idx.ci             # "Film Satu" (9 huruf) tanpa tahun, kunci huruf kecil
    assert sorted(idx.ci["film jauh"]["ids"]) == ["9"]


def test_schema_request_bawaan_kosong_dan_response_kompatibel():
    req = RecommendRequest(query="x")
    assert req.excluded_movie_ids == []
    req2 = RecommendRequest(query="x", excluded_movie_ids=["1", "2"])
    assert req2.excluded_movie_ids == ["1", "2"]
    resp = RecommendResponse(status="ok", query="x", k=3, n=10)
    assert resp.excluded_movies == []
