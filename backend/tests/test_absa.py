# backend/tests/test_absa.py
"""Tes modul ABSA tanpa memuat model: pipeline diganti pengganti palsu."""

import pytest

from backend.app.services import absa


class FakePipeline:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def __call__(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return self.outputs.pop(0)


def test_label_diseragamkan_dan_skor_dibulatkan(monkeypatch):
    fake = FakePipeline([[{"label": "Negative", "score": 0.93315637}], {"label": "Positive", "score": 0.5}])
    monkeypatch.setattr(absa, "_get_pipeline", lambda: fake)
    out = absa.analyze_pairs([("I hate X", "X"), ("I love Y", "Y")])
    assert out == [{"label": "NEGATIVE", "score": 0.9332}, {"label": "POSITIVE", "score": 0.5}]


def test_judul_dikirim_sebagai_text_pair(monkeypatch):
    fake = FakePipeline([[{"label": "Neutral", "score": 0.9}]])
    monkeypatch.setattr(absa, "_get_pipeline", lambda: fake)
    absa.analyze_pairs([("something like Inception", "Inception")])
    assert fake.calls == [("something like Inception", {"text_pair": "Inception"})]


def test_label_tak_dikenal_menjadi_netral(monkeypatch):
    fake = FakePipeline([[{"label": "Mixed", "score": 0.7}]])
    monkeypatch.setattr(absa, "_get_pipeline", lambda: fake)
    assert absa.analyze_pairs([("a b c", "b")])[0]["label"] == "NEUTRAL"


def test_daftar_kosong_tidak_memuat_model(monkeypatch):
    def boom():
        raise AssertionError("model tidak boleh dimuat")

    monkeypatch.setattr(absa, "_get_pipeline", boom)
    assert absa.analyze_pairs([]) == []


def test_kegagalan_muat_diingat_dan_gagal_cepat(monkeypatch):
    monkeypatch.setattr(absa, "_pipeline", None)
    monkeypatch.setattr(absa, "_load_error", "ImportError('sentencepiece')")
    with pytest.raises(RuntimeError, match="ABSA tidak tersedia"):
        absa.analyze_pairs([("I hate X", "X")])
