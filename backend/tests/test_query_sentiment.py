# backend/tests/test_query_sentiment.py
"""Tes K30 (sentimen sisi query, per sesi). Data judul dan analyzer di sini SINTETIS (ilustrasi):
analyzer palsu menilai NEGATIVE bila klausa memuat 'hate', POSITIVE bila memuat 'love'."""
from dataclasses import dataclass
import pytest
from backend.app.services.query_sentiment import (
    build_title_index,
    clean_title,
    detect_disliked,
    flagged_ids,
    split_clauses,
    expand_movie_ids,
)

# TODO Tahap 4: impor ini belum dipakai tes mana pun dan fungsinya belum ada.
# from backend.app.services.query_sentiment import (
#     detect_preferences_aspect,
#     detect_preferences_with_fallback,
# )

ITEMS = [
    [("1", "Inception (2010)"), ("2", "Interstellar (2014)")],
    [("3", "Thor (2011)"), ("4", "Thor"), ("5", "Her (2013)")],
    [("6", "Hail, Caesar! (2016)"), ("7", "While You Were Sleeping (1995)")],
    [("8", "(2015)")],
    [("9", "300 (2006)"), ("10", "Up (2009)"), ("11", "It (2017)"), ("17", "A (2000)")],
    [("12", "Beauty and the Beast (1991)"), ("13", "Beauty and the Beast (2017)")],
    [("14", "Black Panther (2018)"), ("15", "Panther (1995)")],
    [("16", "Saw (2004)")],
]


class FakeAnalyzer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        out = []
        for t in texts:
            low = t.lower()
            if "hate" in low:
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


def test_clean_title_membuang_tahun():
    assert clean_title("Pulp Fiction (1994)") == "Pulp Fiction"
    assert clean_title("Coco") == "Coco"
    assert clean_title("(2015)") == ""


def test_indeks_melewati_judul_tak_layak():
    idx = _index()
    names = {e["name"] for e in idx.ci.values()} | {e["name"] for e in idx.cs.values()}
    assert "300" not in names        # seluruhnya angka
    assert "Up" not in names         # 2 huruf
    assert "It" not in names
    assert "A" not in names          # 1 huruf
    assert "" not in names           # "(2015)" jadi kosong
    assert "Thor" in names and "Saw" in names and "Her" in names


def test_id_berjudul_sama_digabung():
    idx = _index()
    assert sorted(idx.cs["Thor"]["ids"]) == ["3", "4"]
    assert sorted(idx.ci["beauty and the beast"]["ids"]) == ["12", "13"]


def test_judul_panjang_tanpa_peduli_huruf_besar_kecil():
    res = detect_disliked("i hate inception", _index(), FakeAnalyzer())
    assert _titles(res) == ["Inception"]
    assert res[0].movie_ids == ["1"]


def test_judul_pendek_harus_persis():
    idx = _index()
    assert _titles(detect_disliked("I hate Thor", idx, FakeAnalyzer())) == ["Thor"]
    assert detect_disliked("i hate thor", idx, FakeAnalyzer()) == []


def test_judul_sangat_pendek_dan_angka_tidak_dikenali():
    a = FakeAnalyzer()
    for q in ["I hate Up", "I hate It", "I hate A", "I hate 300"]:
        assert detect_disliked(q, _index(), a) == []
    assert a.calls == []   # tidak ada judul dikenali -> analyzer tidak dipanggil


def test_kalimat_campuran_hanya_klausa_negatif():
    res = detect_disliked("I love Interstellar but hate Inception", _index(), FakeAnalyzer())
    assert _titles(res) == ["Inception"]
    assert flagged_ids(res) == ["1"]


def test_klausa_positif_tidak_dikecualikan():
    assert detect_disliked("I love Interstellar", _index(), FakeAnalyzer()) == []


def test_klausa_netral_tidak_dikecualikan():
    assert detect_disliked("Interstellar was on TV", _index(), FakeAnalyzer()) == []


def test_judul_dengan_koma_tidak_terpotong():
    res = detect_disliked("I hate Hail, Caesar! but love Interstellar", _index(), FakeAnalyzer())
    assert _titles(res) == ["Hail, Caesar!"]
    assert res[0].movie_ids == ["6"]


def test_judul_mengandung_kata_pemisah_tidak_terpotong():
    res = detect_disliked("I hate While You Were Sleeping", _index(), FakeAnalyzer())
    assert _titles(res) == ["While You Were Sleeping"]


def test_judul_lebih_panjang_menang():
    res = detect_disliked("I hate Black Panther", _index(), FakeAnalyzer())
    assert _titles(res) == ["Black Panther"]
    assert flagged_ids(res) == ["14"]


def test_semua_id_judul_sama_ikut_dikecualikan():
    res = detect_disliked("I hate Beauty and the Beast", _index(), FakeAnalyzer())
    assert flagged_ids(res) == ["12", "13"]


def test_expand_movie_ids_satu_id_memperluas_semua_id_judul_sama():
    idx = _index()

    result = expand_movie_ids(["12"], idx)

    assert sorted(result) == ["12", "13"]


def test_expand_movie_ids_id_kedua_juga_memperluas_semua_id():
    idx = _index()

    result = expand_movie_ids(["13"], idx)

    assert sorted(result) == ["12", "13"]


def test_expand_movie_ids_tidak_menghasilkan_duplikasi():
    idx = _index()

    result = expand_movie_ids(["12", "13", "12"], idx)

    assert len(result) == len(set(result))
    assert sorted(result) == ["12", "13"]


def test_expand_movie_ids_id_tidak_dikenal_tetap_dipertahankan():
    idx = _index()

    result = expand_movie_ids(["999"], idx)

    assert result == ["999"]


def test_expand_movie_ids_judul_pendek_menggunakan_pencocokan_persis():
    idx = _index()

    # Thor memiliki dua ID, sedangkan Panther adalah judul berbeda.
    result = expand_movie_ids(["3"], idx)

    assert sorted(result) == ["3", "4"]
    assert "15" not in result



def test_tanpa_judul_analyzer_tidak_dipanggil():
    a = FakeAnalyzer()
    assert detect_disliked("I hate scary movies", _index(), a) == []
    assert a.calls == []


def test_query_kosong_atau_bukan_teks():
    a = FakeAnalyzer()
    assert detect_disliked("", _index(), a) == []
    assert detect_disliked("   ", _index(), a) == []
    assert detect_disliked(None, _index(), a) == []


def test_tanda_kutip_lengkung_disamakan():
    items = [[("90", "Ocean\u2019s Eleven (2001)")]]
    res = detect_disliked("I hate Ocean\u2019s Eleven", build_title_index(items), FakeAnalyzer())
    assert flagged_ids(res) == ["90"]


def test_judul_sama_disebut_dua_kali_hanya_sekali():
    res = detect_disliked("I hate Inception. I hate Inception", _index(), FakeAnalyzer())
    assert _titles(res) == ["Inception"]


def test_hanya_klausa_berjudul_dianalisis():
    a = FakeAnalyzer()
    detect_disliked("I like scary stuff, but I hate Inception", _index(), a)
    assert len(a.calls) == 1 and len(a.calls[0]) == 1
    assert "Inception" in a.calls[0][0]


def test_keterbatasan_daftar_setelah_koma_tidak_ikut():
    # Dicatat sebagai keterbatasan: klausa " Interstellar and Thor" tidak punya kata negatif sendiri.
    res = detect_disliked("I hate Inception, Interstellar and Thor", _index(), FakeAnalyzer())
    assert _titles(res) == ["Inception"]


def test_analyzer_jumlah_hasil_salah_ditolak():
    import pytest
    with pytest.raises(ValueError):
        detect_disliked("I hate Inception", _index(), lambda texts: [])


def test_split_clauses_menghormati_judul():
    text = "I hate Hail, Caesar! but love it"
    start = text.index("Hail")
    end = start + len("Hail, Caesar!")
    bounds = split_clauses(text, [(start, end)])
    assert len(bounds) == 2
    assert "Hail, Caesar!" in text[bounds[0][0]:bounds[0][1]]




