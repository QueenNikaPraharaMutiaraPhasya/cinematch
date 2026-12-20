# Uji aturan "judul umum": judul seperti "They" dilewati bila ditulis tanpa tahun.
from backend.app.services.query_sentiment import (
    build_title_index,
    find_titles,
    load_generic_titles,
    normalize_text,
)

ITEMS = [[("1", "They (2002)"), ("2", "Titanic (1997)"), ("3", "Sad Movie (2006)")]]


def _names(text, index):
    t = normalize_text(text)
    return [e["name"] for _, _, e in find_titles(t, index)]


def test_judul_umum_tanpa_tahun_dilewati():
    idx = build_title_index(ITEMS, generic={"They", "Sad Movie"})
    assert _names("They were scary and I want a sad movie", idx) == []


def test_judul_umum_dengan_tahun_tetap_dikenali():
    idx = build_title_index(ITEMS, generic={"they"})
    assert _names("I hated They (2002)", idx) == ["They"]


def test_judul_biasa_tidak_terpengaruh():
    idx = build_title_index(ITEMS, generic={"they"})
    assert _names("I hated Titanic", idx) == ["Titanic"]


def test_tanpa_daftar_perilaku_lama():
    idx = build_title_index(ITEMS, generic=set())
    assert _names("Sad Movie is bad", idx) == ["Sad Movie"]


def test_muat_daftar(tmp_path):
    f = tmp_path / "g.txt"
    f.write_text("# komentar\nThey\n\nSad Movie\n", encoding="utf-8")
    assert load_generic_titles(f) == frozenset({"they", "sad movie"})
    assert load_generic_titles(tmp_path / "tidak_ada.txt") == frozenset()
