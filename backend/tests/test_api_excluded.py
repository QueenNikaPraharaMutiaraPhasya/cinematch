# backend/tests/test_api_excluded.py
"""Tes API K30 (per sesi): /recommend dengan film yang dikecualikan.
Data, model embedding, dan analyzer sentimen di sini SINTETIS/PALSU (ilustrasi); tidak ada model yang dimuat.
Aplikasi dipakai tanpa lifespan (TestClient tanpa 'with'), recommender dipasang manual."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.services.nb import NBData
from backend.app.services.query_sentiment import build_title_index, group_excluded
from backend.app.services.recommender import Recommender


class FakeModel:
    def encode(self, text, normalize_embeddings=True, convert_to_numpy=True):
        return np.array([1.0, 0.0], dtype=np.float32)


def _data():
    # k=3 -> tetangga c0, c1, c2. Suara (hitung tangan): "1"=3, "2"=2, "3"=1.
    emb = np.array([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
    items = [
        [("1", "Film Satu (2000)"), ("2", "Film Dua (2001)"), ("3", "Film Tiga (2002)")],
        [("1", "Film Satu (2000)"), ("2", "Film Dua (2001)")],
        [("1", "Film Satu (2000)")],
        [("9", "Film Jauh (2009)")],
    ]
    return NBData(emb=emb, conv_ids=["c0", "c1", "c2", "c3"], contexts=["a", "b", "c", "d"], items=items)


class FakeAnalyzer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [
            {"label": "NEGATIVE", "score": 0.95} if "hate" in t.lower()
            else {"label": "POSITIVE", "score": 0.9} if "love" in t.lower()
            else {"label": "NEUTRAL", "score": 0.5}
            for t in texts
        ]


@pytest.fixture
def client(monkeypatch):
    analyzer = FakeAnalyzer()
    monkeypatch.setattr(main.sentiment, "analyze_many", analyzer)
    main.app.state.recommender = Recommender(data=_data(), model=FakeModel())
    c = TestClient(main.app)
    c.analyzer = analyzer
    return c


def _post(client, **body):
    payload = {"k": 3, "n": 10, "show_neighbors": 0, **body}
    r = client.post("/recommend", json=payload)
    assert r.status_code == 200, r.text
    return r.json()


def _ids(data):
    return [x["movie_id"] for x in data["recommendations"]]


def test_permintaan_lama_tanpa_field_baru_tetap_jalan(client):
    data = _post(client, query="something fun")
    assert _ids(data) == ["1", "2", "3"]
    assert data["excluded_movies"] == []


def test_query_tanpa_judul_tidak_memanggil_analyzer(client):
    _post(client, query="I hate scary movies")
    assert client.analyzer.calls == []


def test_film_ditolak_di_query_dikecualikan(client):
    data = _post(client, query="I hate Film Satu")
    assert _ids(data) == ["2", "3"]
    assert data["excluded_movies"] == [{"title": "Film Satu", "movie_ids": ["1"]}]


def test_klausa_positif_tidak_dikecualikan(client):
    data = _post(client, query="I love Film Satu")
    assert _ids(data) == ["1", "2", "3"]
    assert data["excluded_movies"] == []


def test_kalimat_campuran(client):
    data = _post(client, query="I love Film Satu but hate Film Dua")
    assert _ids(data) == ["1", "3"]
    assert [m["title"] for m in data["excluded_movies"]] == ["Film Dua"]


def test_daftar_dari_klien_dihormati(client):
    data = _post(client, query="something fun", excluded_movie_ids=["2"])
    assert _ids(data) == ["1", "3"]
    assert data["excluded_movies"] == [{"title": "Film Dua", "movie_ids": ["2"]}]


def test_gabungan_klien_dan_deteksi_tanpa_duplikat(client):
    data = _post(client, query="I hate Film Satu", excluded_movie_ids=["2", "1"])
    assert _ids(data) == ["3"]
    assert sorted(m["title"] for m in data["excluded_movies"]) == ["Film Dua", "Film Satu"]
    all_ids = [i for m in data["excluded_movies"] for i in m["movie_ids"]]
    assert sorted(all_ids) == ["1", "2"]


def test_sesi_berlanjut_klien_mengirim_ulang_daftar(client):
    first = _post(client, query="I hate Film Satu")
    sent_back = [i for m in first["excluded_movies"] for i in m["movie_ids"]]
    second = _post(client, query="something else", excluded_movie_ids=sent_back)
    assert _ids(second) == ["2", "3"]


def test_menghapus_film_dari_daftar_memunculkannya_lagi(client):
    data = _post(client, query="something fun", excluded_movie_ids=[])
    assert "1" in _ids(data)


def test_id_tidak_dikenal_tetap_dikecualikan_dan_dilaporkan(client):
    data = _post(client, query="something fun", excluded_movie_ids=["999"])
    assert _ids(data) == ["1", "2", "3"]
    assert data["excluded_movies"] == [{"title": "id 999", "movie_ids": ["999"]}]


def test_query_kosong_tetap_mengembalikan_daftar_klien(client):
    data = _post(client, query="   ", excluded_movie_ids=["1"])
    assert data["status"] == "empty_query"
    assert [m["title"] for m in data["excluded_movies"]] == ["Film Satu"]


def test_analyzer_gagal_tidak_merusak_rekomendasi(client, monkeypatch):
    def boom(texts):
        raise RuntimeError("model tidak bisa dimuat")
    monkeypatch.setattr(main.sentiment, "analyze_many", boom)
    data = _post(client, query="I hate Film Satu")
    assert _ids(data) == ["1", "2", "3"]       # pengecualian dari query dilewati
    assert data["excluded_movies"] == []


def test_analyzer_gagal_daftar_klien_tetap_berlaku(client, monkeypatch):
    monkeypatch.setattr(main.sentiment, "analyze_many", lambda texts: 1 / 0)
    data = _post(client, query="I hate Film Satu", excluded_movie_ids=["2"])
    assert _ids(data) == ["1", "3"]


def test_batas_daftar_klien_200(client):
    r = client.post("/recommend", json={"query": "x", "excluded_movie_ids": [str(i) for i in range(201)]})
    assert r.status_code == 422


# --- group_excluded (fungsi murni) ---

def test_group_excluded_menggabung_id_berjudul_sama():
    idx = build_title_index([[("12", "Beauty and the Beast (1991)"), ("13", "Beauty and the Beast (2017)")]])
    assert group_excluded(["13", "12"], idx) == [{"title": "Beauty and the Beast", "movie_ids": ["12", "13"]}]


def test_group_excluded_judul_tak_terindeks_tetap_punya_nama():
    idx = build_title_index([[("10", "Up (2009)")]])     # 2 huruf: tidak dikenali untuk pencocokan, tetap punya nama
    assert group_excluded(["10"], idx) == [{"title": "Up", "movie_ids": ["10"]}]


def test_group_excluded_id_asing_dan_duplikat():
    idx = build_title_index([[("1", "Film Satu (2000)")]])
    out = group_excluded(["1", "1", "77"], idx)
    assert out == [{"title": "Film Satu", "movie_ids": ["1"]}, {"title": "id 77", "movie_ids": ["77"]}]


@pytest.mark.parametrize("query, enabled, status, new", [
    ("I hate Film Satu", True, "SUCCESS", ["1"]),
    ("I love Film Satu", True, "SUCCESS", []),
    ("nothing here", True, "NOT_APPLICABLE", []),
    ("I hate Film Satu", False, "DISABLED", []),
])
def test_analysis_contract(client, query, enabled, status, new):
    result = _post(client, query=query, k30_enabled=enabled)
    assert result["analysis_status"] == status
    assert result["newly_detected_ids"] == new
    assert len(client.analyzer.calls) == int(status == "SUCCESS")


def test_failed_is_visible_and_private(client, monkeypatch):
    def fail(texts):
        raise RuntimeError("private detail")
    monkeypatch.setattr(main.sentiment, "analyze_many", fail)
    result = _post(client, query="I hate Film Satu", excluded_movie_ids=["2", "2"])
    assert result["analysis_status"] == "FAILED"
    assert "private detail" not in str(result)
    assert _ids(result) == ["1", "3"]
    assert result["newly_detected_ids"] == []


def test_session_capacity(client):
    old = [str(i) for i in range(100, 300)]
    result = _post(client, query="I hate Film Satu", excluded_movie_ids=old)
    assert [i for g in result["excluded_movies"] for i in g["movie_ids"]] == old
    assert result["turn_only_movies"] == [{"title": "Film Satu", "movie_ids": ["1"]}]
    assert _ids(result) == ["2", "3"]


@pytest.mark.parametrize("bad", ["", "  ", "-1", "abc", None, 1])
def test_invalid_id(client, bad):
    response = client.post("/recommend", json={"query": "q", "excluded_movie_ids": [bad]})
    assert response.status_code == 422


@pytest.mark.parametrize("k29", [False, True])
@pytest.mark.parametrize("k30", [False, True])
def test_explicit_variant(client, monkeypatch, k29, k30):
    from backend.app.services import variant_runner as runner
    from backend.app.services.nb import recommend
    store = _data()
    lookup = {(cid, mid): int(mid != "2") for cid, items in zip(store.conv_ids, store.items)
              for mid, _ in items}
    monkeypatch.setattr(runner, "load_liked_lookup", lambda split: lookup)
    emb = store.emb[0]
    run = runner.run_variant(store, [("I hate Film Satu", emb)], k29=k29, k30=k30, n=2)
    assert run["requested"] == run["actual"] == {"k29": k29, "k30": k30, "k": 90, "n": 2}
    _, original = recommend(emb, store, k=90, n=10)
    expected = [r.movie_id for r in original if not (k29 and r.movie_id == "2")
                and not (k30 and r.movie_id == "1")]
    assert run["rows"][0]["ranking"] == expected[:2]
    assert len(client.analyzer.calls) == int(k30)


def test_invalid_variant_never_returns_fallback(monkeypatch):
    from backend.app.services import variant_runner as runner
    def absent(split):
        raise FileNotFoundError
    monkeypatch.setattr(runner, "load_liked_lookup", absent)
    store = _data()
    queries = [("I hate Film Satu", store.emb[0])]
    with pytest.raises(FileNotFoundError):
        runner.run_variant(store, queries, k29=True, k30=False)
    monkeypatch.setattr(main.sentiment, "analyze_many", lambda texts: 1 / 0)
    with pytest.raises(RuntimeError, match="FAILED"):
        runner.run_variant(store, queries, k29=False, k30=True)


def test_invalid_classifier_output(client, monkeypatch):
    monkeypatch.setattr(main.sentiment, "analyze_many", lambda texts: [{}])
    assert _post(client, query="Film Dua")["analysis_status"] == "FAILED"


def test_primary_pair_uses_same_embedding_and_store(client):
    from backend.app.services.variant_runner import run_variant
    from backend.app.services.evaluation import rank_nb
    store = _data()
    queries = [("I hate Film Satu", store.emb[0]), ("no title", store.emb[1])]
    original = run_variant(store, queries, k29=False, k30=False, n=2)
    filtered = run_variant(store, queries, k29=False, k30=True, n=2)
    expected = rank_nb(store.emb[:2], store, k=90, n=2)
    assert [row["ranking"] for row in original["rows"]] == expected
    assert filtered["rows"][0]["ranking"] == ["2", "3"]
    assert filtered["rows"][1]["analysis_status"] == "NOT_APPLICABLE"
    assert filtered["rows"][1]["ranking"] == expected[1]
