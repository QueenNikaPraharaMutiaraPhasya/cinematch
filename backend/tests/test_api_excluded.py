# backend/tests/test_api_excluded.py
"""Tes API K30 (per sesi): /recommend dengan film yang dikecualikan.
Data, model embedding, dan analyzer sentimen (ABSA dan Cardiff) di sini SINTETIS/PALSU (ilustrasi); tidak ada model yang dimuat.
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
    # Jalur utama K30 sekarang ABSA. Di tes, ABSA diganti pengganti palsu yang meminjam penganalisis
    # Cardiff palsu di atas (dicari saat dipanggil, jadi tes yang mengganti analyze_many tetap berlaku).
    monkeypatch.setattr(
        main.absa, "analyze_pairs", lambda pairs: main.sentiment.analyze_many([clause for clause, _ in pairs])
    )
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
    assert _ids(data) == ["9"]
    assert data["excluded_movies"] == [
        {"title": "Film Satu", "movie_ids": ["1"]}
    ]

def test_klausa_positif_tidak_dikecualikan(client):
    data = _post(client, query="I love Film Satu")
    assert _ids(data) == ["1", "2", "3"]
    assert data["excluded_movies"] == []

def test_kalimat_campuran(client):
    data = _post(client, query="I love Film Satu but hate Film Dua")
    assert _ids(data) == ["1", "9"]
    assert [m["title"] for m in data["excluded_movies"]] == ["Film Dua"]


def test_daftar_dari_klien_dihormati(client):
    data = _post(client, query="something fun", excluded_movie_ids=["2"])
    assert _ids(data) == ["1", "9"]
    assert data["excluded_movies"] == [
        {"title": "Film Dua", "movie_ids": ["2"]}
    ]


def test_gabungan_klien_dan_deteksi_tanpa_duplikat(client):
    data = _post(
        client,
        query="I hate Film Satu",
        excluded_movie_ids=["2", "1"],
    )

    assert _ids(data) == ["9"]
    assert sorted(m["title"] for m in data["excluded_movies"]) == [
        "Film Dua", "Film Satu"
    ]

    all_ids = [i for m in data["excluded_movies"] for i in m["movie_ids"]]
    assert sorted(all_ids) == ["1", "2"]

def test_sesi_berlanjut_klien_mengirim_ulang_daftar(client):
    first = _post(client, query="I hate Film Satu")
    sent_back = [
        i for m in first["excluded_movies"] for i in m["movie_ids"]
    ]

    second = _post(
        client,
        query="something else",
        excluded_movie_ids=sent_back,
    )

    assert _ids(second) == ["9"]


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
    data = _post(
        client,
        query="I hate Film Satu",
        excluded_movie_ids=["2"],
    )

    assert _ids(data) == ["1", "9"]



def test_batas_daftar_klien_200(client):
    r = client.post("/recommend", json={"query": "x", "excluded_movie_ids": [str(i) for i in range(201)]})
    assert r.status_code == 422


# --- jalur ABSA dan cadangan Cardiff ---


def test_absa_dipakai_sebagai_jalur_utama(client, monkeypatch):
    seen, cardiff_calls = [], []

    def fake_pairs(pairs):
        seen.append(list(pairs))
        return [
            {"label": "NEGATIVE", "score": 0.9}
            if "hate" in c.lower()
            else {"label": "NEUTRAL", "score": 0.5}
            for c, _ in pairs
        ]

    def cardiff_spy(texts):
        cardiff_calls.append(list(texts))
        return [
            {"label": "NEUTRAL", "score": 0.5}
            for _ in texts
        ]

    monkeypatch.setattr(main.absa, "analyze_pairs", fake_pairs)
    monkeypatch.setattr(main.sentiment, "analyze_many", cardiff_spy)

    data = _post(client, query="I hate Film Satu (2000)")

    assert seen == [[("I hate Film Satu", "Film Satu")]]
    assert cardiff_calls == []
    assert _ids(data) == ["9"]



def test_absa_menilai_per_judul_dalam_klausa_yang_sama(client, monkeypatch):
    def per_target(pairs):
        out = []
        for clause, target in pairs:
            low = clause.lower()
            neg = "hate" in low and low.find(target.lower()) > low.find("hate")
            out.append({
                "label": "NEGATIVE" if neg else "NEUTRAL",
                "score": 0.9,
            })
        return out

    monkeypatch.setattr(main.absa, "analyze_pairs", per_target)

    data = _post(client, query="I love Film Satu and hate Film Dua")

    assert _ids(data) == ["1", "9"]
    assert [m["title"] for m in data["excluded_movies"]] == ["Film Dua"]


def test_absa_gagal_jatuh_ke_cardiff(client, monkeypatch):
    def absa_boom(pairs):
        raise RuntimeError("ABSA tidak tersedia")

    monkeypatch.setattr(main.absa, "analyze_pairs", absa_boom)

    data = _post(client, query="I hate Film Satu")

    assert _ids(data) == ["9"]
    assert len(client.analyzer.calls) == 1

def test_absa_dan_cardiff_gagal_rekomendasi_tetap_jalan(client, monkeypatch):
    def boom(_):
        raise RuntimeError("gagal")

    monkeypatch.setattr(main.absa, "analyze_pairs", boom)
    monkeypatch.setattr(main.sentiment, "analyze_many", boom)

    data = _post(
        client,
        query="I hate Film Satu",
        excluded_movie_ids=["2"],
    )

    assert _ids(data) == ["1", "9"]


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


def test_api_memperluas_movie_id_dan_menghapus_semua_percakapan_pendukung(client):
    # Dua ID berbeda mewakili judul film yang sama.
    data = NBData(
        emb=np.array(
            [
                [1.0, 0.0],
                [0.8, 0.6],
                [0.6, 0.8],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        ),
        conv_ids=["c0", "c1", "c2", "c3"],
        contexts=[
            "Percakapan mendukung Beauty and the Beast versi pertama",
            "Percakapan mendukung Beauty and the Beast versi kedua",
            "Percakapan mendukung Film Lain",
            "Percakapan mendukung Film Jauh",
        ],
        items=[
            [("12", "Beauty and the Beast (1991)")],
            [("13", "Beauty and the Beast (2017)")],
            [("20", "Film Lain (2000)")],
            [("9", "Film Jauh (2009)")],
        ],
    )

    # Ganti recommender dengan datastore sintetis khusus tes integrasi.
    main.app.state.recommender = Recommender(
        data=data,
        model=FakeModel(),
    )

    result = _post(
        client,
        query="something fun",
        excluded_movie_ids=["12"],
        show_neighbors=10,
    )

    # Kedua ID dengan judul bersih sama harus dilaporkan.
    assert result["excluded_movies"] == [
        {
            "title": "Beauty and the Beast",
            "movie_ids": ["12", "13"],
        }
    ]

    # Percakapan yang mendukung ID 12 dan 13 harus sama-sama hilang.
    remaining_conversations = [
        neighbor["conversation_id"]
        for neighbor in result["neighbors"]
    ]

    assert "c0" not in remaining_conversations
    assert "c1" not in remaining_conversations
    assert set(remaining_conversations) == {"c2", "c3"}

    # Film yang dikecualikan tidak boleh muncul dalam rekomendasi.
    recommended_ids = _ids(result)
    assert "12" not in recommended_ids
    assert "13" not in recommended_ids

    # Hanya dua tetangga valid yang tersisa.
    assert result["k"] == 2


def test_manual_like_mengalahkan_deteksi_negatif_otomatis(client):
    data = _post(
        client,
        query="I hate Film Satu",
        liked_movie_ids=["1"],
    )

    # Film Satu boleh kembali karena pengguna memilih Like.
    assert "1" in _ids(data)

    # Tidak ada film yang akhirnya dikecualikan.
    assert data["excluded_movies"] == []

    # Sistem tetap mencatat bahwa query mendeteksi sentimen negatif.
    assert data["detected_disliked_movies"] == [
        {"title": "Film Satu", "movie_ids": ["1"]}
    ]


def test_manual_like_mengalahkan_manual_dont_like(client):
    data = _post(
        client,
        query="something fun",
        excluded_movie_ids=["1"],
        liked_movie_ids=["1"],
    )

    # Like memiliki prioritas lebih tinggi daripada Don't Like.
    assert "1" in _ids(data)
    assert data["excluded_movies"] == []
