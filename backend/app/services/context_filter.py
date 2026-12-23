# backend/app/services/context_filter.py
"""Cari percakapan yang TEKSNYA menyebut film yang ditolak.

Penyaringan berdasarkan film yang disarankan tidak cukup: teks percakapan (Similar
Conversation) bisa menyebut film itu walau tidak menyarankannya.

Aturan pencocokan (mengikuti aturan judul K30):
- "Judul (tahun)" selalu dicocokkan.
- Judul tanpa tahun: >= 5 huruf tanpa peduli huruf besar-kecil; 3-4 huruf harus persis;
  <= 2 huruf, angka, dan judul umum (generic_titles.txt) tidak dicocokkan tanpa tahun.
"""

import re

from .query_sentiment import (
    MIN_CASE_INSENSITIVE,
    MIN_CASE_SENSITIVE,
    normalize_text,
)


def _patterns(movie_ids, index):
    ignore_case, exact = set(), set()
    for movie_id in movie_ids:
        name = index.names.get(str(movie_id))
        if not name:
            continue
        year = index.years.get(str(movie_id))
        if year:
            ignore_case.add(re.escape(f"{name} ({year})"))
        if (
            len(name) < MIN_CASE_SENSITIVE
            or name.isdigit()
            or name.startswith("(")
            or name.lower() in index.generic
        ):
            continue
        # (?! \(\d) : "Judul (tahun lain)" adalah film lain, jangan ikut.
        bare = re.escape(name) + r"(?!\w)(?!\s*\(\d{4}\))"
        (ignore_case if len(name) >= MIN_CASE_INSENSITIVE else exact).add(bare)

    out = []
    for parts, flags in ((ignore_case, re.IGNORECASE), (exact, 0)):
        if parts:
            out.append(re.compile(r"(?<!\w)(?:" + "|".join(sorted(parts)) + ")", flags))
    return out


def rows_mentioning_movies(movie_ids, index, contexts) -> set:
    """Indeks baris percakapan yang teksnya menyebut salah satu film."""
    patterns = _patterns(movie_ids, index)
    if not patterns:
        return set()
    rows = set()
    for row, context in enumerate(contexts):
        text = normalize_text(context)
        if any(p.search(text) for p in patterns):
            rows.add(row)
    return rows
