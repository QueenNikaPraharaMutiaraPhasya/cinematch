# backend/tests/test_query_sentiment_aspect.py
"""Tes K30 varian ABSA (`detect_disliked_aspect`). Data judul dan penganalisis di sini SINTETIS
(ilustrasi), tanpa memuat model. Penganalisis palsu meniru perilaku per-judul: sebuah judul
NEGATIVE bila kata 'hate' muncul SEBELUM judul itu di klausa yang sama."""

import pytest

from backend.app.services.query_sentiment import (
    build_title_index,
    detect_disliked_aspect,
    detect_with_fallback,
    flagged_ids,
)

ITEMS = [
    [("1", "Inception (2010)"), ("2", "Interstellar (2014)")],
    [("3", "Thor (2011)"), ("4", "Thor")],
    [("12", "Beauty and the Beast (1991)"), ("13", "Beauty and the Beast (2017)")],
    [("14", "Black Panther (2018)")],
]


class FakePairAnalyzer:
    def __init__(self):
        self.calls = []

    def __call__(self, pairs):
        self.calls.append(list(pairs))
        out = []
        for clause, target in pairs:
            low, t = clause.lower(), target.lower()
            pos_hate = low.find("hate")
            pos_t = low.find(t)
            if pos_hate != -1 and pos_t > pos_hate:
                out.append({"label": "NEGATIVE", "score": 0.95})
            elif "love" in low:
                out.append({"label": "POSITIVE", "score": 0.93})
            else:
                out.append({"label": "NEUTRAL", "score": 0.50})
        return out


def _index():
    return build_title_index(ITEMS)


def _titles(flagged):
    return [f.title for f in flagged]


def test_sentimen_dinilai_per_judul_dalam_klausa_sama():
    # satu klausa, dua judul: hanya judul SETELAH kata negatif yang ditolak
    a = FakePairAnalyzer()
    res = detect_disliked_aspect("I love Interstellar and hate Inception", _index(), a)
    assert _titles(res) == ["Inception"]
    assert flagged_ids(res) == ["1"]
    assert len(a.calls[0]) == 2   # dua pasangan, satu per judul


def test_tahun_dihapus_dari_klausa_dan_target():
    a = FakePairAnalyzer()
    res = detect_disliked_aspect("I hate Inception (2010)", _index(), a)
    assert a.calls[0] == [("I hate Inception", "Inception")]
    assert _titles(res) == ["Inception"]
    assert res[0].clause == "I hate Inception"


def test_target_memakai_tulisan_asli_di_query():
    a = FakePairAnalyzer()
    detect_disliked_aspect("I hate INCEPTION", _index(), a)
    assert a.calls[0] == [("I hate INCEPTION", "INCEPTION")]


def test_pasangan_dikirim_sebagai_tuple_klausa_target():
    a = FakePairAnalyzer()
    detect_disliked_aspect("I hate Inception", _index(), a)
    assert all(isinstance(p, tuple) and len(p) == 2 for p in a.calls[0])


def test_tanpa_judul_penganalisis_tidak_dipanggil():
    a = FakePairAnalyzer()
    assert detect_disliked_aspect("I hate scary movies", _index(), a) == []
    assert a.calls == []


def test_query_kosong_atau_bukan_teks():
    a = FakePairAnalyzer()
    assert detect_disliked_aspect("", _index(), a) == []
    assert detect_disliked_aspect("   ", _index(), a) == []
    assert detect_disliked_aspect(None, _index(), a) == []
    assert a.calls == []


def test_klausa_positif_dan_netral_tidak_dikecualikan():
    assert detect_disliked_aspect("I love Interstellar", _index(), FakePairAnalyzer()) == []
    assert detect_disliked_aspect("Interstellar was on TV", _index(), FakePairAnalyzer()) == []


def test_semua_id_berjudul_sama_ikut_dikecualikan():
    res = detect_disliked_aspect("I hate Beauty and the Beast", _index(), FakePairAnalyzer())
    assert flagged_ids(res) == ["12", "13"]


def test_tahun_memilih_versi_film_yang_tepat():
    # tahun yang ditulis pengguna menyaring ke satu versi; tahun tidak ikut ke penganalisis
    a = FakePairAnalyzer()
    res = detect_disliked_aspect("I hate Beauty and the Beast (2017)", _index(), a)
    assert flagged_ids(res) == ["13"]
    assert a.calls[0] == [("I hate Beauty and the Beast", "Beauty and the Beast")]


def test_judul_sama_disebut_dua_kali_hanya_sekali():
    res = detect_disliked_aspect("I hate Inception. I hate Inception", _index(), FakePairAnalyzer())
    assert _titles(res) == ["Inception"]


def test_judul_pendek_harus_persis_seperti_di_detect_disliked():
    idx = _index()
    assert _titles(detect_disliked_aspect("I hate Thor", idx, FakePairAnalyzer())) == ["Thor"]
    assert detect_disliked_aspect("i hate thor", idx, FakePairAnalyzer()) == []


def test_batas_pasangan_memotong_dari_belakang():
    a = FakePairAnalyzer()
    detect_disliked_aspect("I hate Inception, Interstellar, Black Panther", _index(), a, max_pairs=2)
    assert len(a.calls[0]) == 2
    assert [t for _, t in a.calls[0]] == ["Inception", "Interstellar"]


def test_batas_pasangan_bawaan_sepuluh():
    from backend.app.services.query_sentiment import MAX_ASPECT_PAIRS

    assert MAX_ASPECT_PAIRS == 10


def test_jumlah_hasil_salah_ditolak():
    with pytest.raises(ValueError):
        detect_disliked_aspect("I hate Inception", _index(), lambda pairs: [])


def test_skor_diteruskan_ke_hasil():
    res = detect_disliked_aspect("I hate Inception", _index(), FakePairAnalyzer())
    assert res[0].score == pytest.approx(0.95)


# --- detect_with_fallback: ABSA lebih dulu, cadangan Cardiff per klausa ---

class FakeClauseAnalyzer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [
            {"label": "NEGATIVE", "score": 0.9} if "hate" in t.lower() else {"label": "NEUTRAL", "score": 0.5}
            for t in texts
        ]


def _boom(_):
    raise RuntimeError("ABSA tidak tersedia")


def test_fallback_memakai_absa_bila_tersedia():
    clause = FakeClauseAnalyzer()
    res = detect_with_fallback("I hate Inception", _index(), FakePairAnalyzer(), clause)
    assert _titles(res) == ["Inception"]
    assert clause.calls == []   # Cardiff tidak dipanggil


def test_fallback_ke_cardiff_bila_absa_gagal():
    clause = FakeClauseAnalyzer()
    res = detect_with_fallback("I hate Inception", _index(), _boom, clause)
    assert _titles(res) == ["Inception"]
    assert len(clause.calls) == 1


def test_fallback_keduanya_gagal_tidak_melempar():
    assert detect_with_fallback("I hate Inception", _index(), _boom, _boom) == []


def test_fallback_tanpa_judul_tidak_memanggil_siapa_pun():
    pair, clause = FakePairAnalyzer(), FakeClauseAnalyzer()
    assert detect_with_fallback("I hate scary movies", _index(), pair, clause) == []
    assert pair.calls == [] and clause.calls == []


def test_fallback_hasil_cardiff_sama_dengan_detect_disliked():
    from backend.app.services.query_sentiment import detect_disliked

    q = "I love Interstellar but hate Inception"
    via_fallback = detect_with_fallback(q, _index(), _boom, FakeClauseAnalyzer())
    direct = detect_disliked(q, _index(), FakeClauseAnalyzer())
    assert [f.title for f in via_fallback] == [f.title for f in direct]
