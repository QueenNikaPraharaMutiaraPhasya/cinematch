# backend/app/services/preferences.py
"""Preferensi otomatis per sesi (Tahap 4, pilihan B).

- Film yang dinilai NEGATIVE di query diingat selama sesi.
- Pujian (POSITIVE) yang lebih baru membatalkannya. Pujian TIDAK memprioritaskan tetangga.
- Sebutan NEUTRAL tidak mengubah apa pun.
- Backend tetap stateless: daftar disimpan klien dan dikirim ulang tiap permintaan.
"""

import logging

from .query_sentiment import (
    MAX_ASPECT_PAIRS,
    _strip_years,
    expand_movie_ids,
    find_titles,
    group_excluded,
    normalize_text,
    split_clauses,
)

logger = logging.getLogger("cinematch")

MAX_HISTORY = 200  # sama dengan batas automatic_preferences di schemas.py


def _mentions(query, index):
    """(teks klausa, potongan judul, entry) untuk tiap judul, urut sesuai query."""
    if not isinstance(query, str) or not query.strip():
        return []
    text = normalize_text(query)
    matches = find_titles(text, index)
    if not matches:
        return []
    out = []
    for c_start, c_end in split_clauses(text, [(s, e) for s, e, _ in matches]):
        for s, e, entry in matches:
            if c_start <= s < c_end:
                out.append((text[c_start:c_end], text[s:e], entry))
    return out


def _labels_absa(mentions, pair_analyzer):
    pairs = [(_strip_years(c), _strip_years(t)) for c, t, _ in mentions]
    return pair_analyzer(pairs)


def _labels_clause(mentions, clause_analyzer):
    clauses = list(dict.fromkeys(c.strip() for c, _, _ in mentions))
    results = clause_analyzer(clauses)
    if len(results) != len(clauses):
        raise ValueError("jumlah hasil analyzer tidak sama dengan jumlah klausa")
    by_clause = dict(zip(clauses, results))
    return [by_clause[c.strip()] for c, _, _ in mentions]


def detect_preferences(query, index, pair_analyzer, clause_analyzer) -> list:
    """Daftar {"title", "movie_ids", "sentiment"} dari query ini.

    ABSA dulu, lalu Cardiff per klausa, lalu daftar kosong. Bila satu film disebut
    beberapa kali, penilaian non-netral yang TERAKHIR yang dipakai."""
    mentions = _mentions(query, index)
    if not mentions:
        return []
    if len(mentions) > MAX_ASPECT_PAIRS:
        logger.warning("Hanya %d sebutan judul pertama yang dinilai", MAX_ASPECT_PAIRS)
        mentions = mentions[:MAX_ASPECT_PAIRS]

    try:
        results = _labels_absa(mentions, pair_analyzer)
        if len(results) != len(mentions):
            raise ValueError("jumlah hasil ABSA tidak sama dengan jumlah pasangan")
    except Exception:
        logger.warning("ABSA gagal; memakai Cardiff per klausa", exc_info=True)
        try:
            results = _labels_clause(mentions, clause_analyzer)
        except Exception:
            logger.warning("Analisis sentimen query gagal", exc_info=True)
            return []

    latest = {}
    for (_, _, entry), res in zip(mentions, results):
        label = res.get("label")
        if label in ("POSITIVE", "NEGATIVE"):
            latest[entry["name"]] = {
                "title": entry["name"],
                "movie_ids": sorted(expand_movie_ids(entry["ids"], index)),
                "sentiment": label,
            }
    return list(latest.values())


def merge_preferences(history, detected, index, manual_ids=()) -> list:
    """Gabungkan riwayat sesi dengan deteksi terbaru. Hasilnya HANYA entri NEGATIVE.

    history : entri kiriman klien, urut lama -> baru.
    detected: hasil detect_preferences untuk query ini (lebih baru dari riwayat).
    manual_ids: film yang sudah diputuskan lewat tombol Like/Don't Like;
                tombol yang menentukan, jadi tidak disimpan di riwayat otomatis."""
    negative = {}  # movie_id -> None, urutan = urutan masuk
    for pref in [*history, *detected]:
        ids = expand_movie_ids(pref["movie_ids"], index)
        for movie_id in ids:
            negative.pop(movie_id, None)
        if pref["sentiment"] == "NEGATIVE":
            negative.update(dict.fromkeys(ids))

    for movie_id in manual_ids:
        negative.pop(movie_id, None)

    groups = group_excluded(list(negative), index)[-MAX_HISTORY:]
    return [{**g, "sentiment": "NEGATIVE"} for g in groups]
