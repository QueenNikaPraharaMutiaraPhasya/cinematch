# backend/app/services/absa.py
"""ABSA untuk K30: sentimen terhadap SATU judul film (aspek) di dalam klausa.

Model: yangheng/deberta-v3-base-absa-v1.1 (bobot sekitar 738 MB; butuh `sentencepiece` dan `protobuf`).
Masukan model: klausa sebagai teks, judul sebagai `text_pair` (aspek), persis seperti eksperimen
validasi. Label diambil dengan argmax, TANPA ambang (juga seperti validasi).

Model dimuat secara malas dan hanya sekali. Bila pemuatan gagal (dependensi hilang, tidak ada
internet), kegagalan diingat sehingga permintaan berikutnya langsung gagal cepat dan pemanggil
(main.py) bisa jatuh kembali ke Cardiff tanpa menunggu lagi.
"""

import logging
import threading

MODEL_NAME = "yangheng/deberta-v3-base-absa-v1.1"

# model mengeluarkan "Negative"/"Neutral"/"Positive"; diseragamkan dengan sentiment.py
_LABELS = {"negative": "NEGATIVE", "neutral": "NEUTRAL", "positive": "POSITIVE"}

logger = logging.getLogger("cinematch")
_lock = threading.Lock()
_pipeline = None
_load_error = None


def _get_pipeline():
    global _pipeline, _load_error
    if _pipeline is not None:
        return _pipeline
    with _lock:
        if _pipeline is not None:
            return _pipeline
        if _load_error is not None:
            raise RuntimeError(f"ABSA tidak tersedia: {_load_error}")
        try:
            from transformers import pipeline  # impor lambat, hanya saat dibutuhkan

            _pipeline = pipeline("text-classification", model=MODEL_NAME, device=-1)
        except Exception as exc:
            _load_error = repr(exc)
            logger.warning("ABSA gagal dimuat: %s", _load_error)
            raise
        return _pipeline


def warmup() -> None:
    """Muat model sekarang (mis. saat server menyala) agar permintaan pertama tidak lambat."""
    _get_pipeline()


def analyze_pairs(pairs) -> list:
    """pairs: daftar (klausa, target). Kembalikan daftar {"label", "score"} dengan urutan sama.
    Label tak dikenal dianggap NEUTRAL. Daftar kosong tidak memuat model."""
    pairs = list(pairs)
    if not pairs:
        return []
    clf = _get_pipeline()
    results = []
    for clause, target in pairs:
        raw = clf(clause, text_pair=target)
        raw = raw[0] if isinstance(raw, list) else raw
        label = _LABELS.get(str(raw["label"]).lower(), "NEUTRAL")
        results.append({"label": label, "score": round(float(raw["score"]), 4)})
    return results
