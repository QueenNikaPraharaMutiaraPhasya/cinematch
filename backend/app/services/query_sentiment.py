# backend/app/services/query_sentiment.py
"""K30 (per sesi): kenali judul film di query pengguna dan nilai sentimen per klausa.

Film yang disebut dalam klausa berlabel NEGATIVE dianggap ditolak pengguna dan akan
dikecualikan dari hasil pada sesi itu. Tidak ada efek global ke pengguna lain.

Aturan (keputusan pengguna, 11 Des 2026):
- Judul dibersihkan dari tahun, contoh "Pulp Fiction (1994)" -> "Pulp Fiction".
- Judul >= 5 huruf dikenali tanpa peduli huruf besar-kecil.
- Judul 3-4 huruf hanya dikenali bila ditulis persis seperti judulnya (misalnya "Thor").
- Judul <= 2 huruf, judul kosong/diawali "(" (misalnya "(2015)"), dan judul yang seluruhnya
  angka (misalnya "300") tidak dikenali. Ini tambahan konservatif agar kata umum seperti
  "it", "up", "a" tidak salah dikira film.
- Query dipecah di tanda baca (. ! ? ; ,) dan kata but/however/although/though/while/yet.
  Pemecahan TIDAK memotong judul film (misalnya "Hail, Caesar!" atau "While You Were Sleeping").
- Hanya klausa berlabel NEGATIVE (dari sentiment.analyze_many) yang menyebabkan pengecualian.
- Bila beberapa movie_id berjudul bersih sama (misalnya remake), semuanya ikut dikecualikan.

Pemanggil sentimen disuntikkan lewat parameter `analyzer` supaya modul ini bisa dites
tanpa memuat model.
"""

import logging
import re
from enum import StrEnum
from dataclasses import dataclass, field

_YEAR_RE = re.compile(r"\s*\(\d{4}\)\s*$")
_SPLIT_RE = re.compile(r"[.!?;,]+|\b(?:but|however|although|though|while|yet)\b", re.IGNORECASE)

MIN_CASE_INSENSITIVE = 5   # >= 5 huruf: huruf besar-kecil diabaikan
MIN_CASE_SENSITIVE = 3     # 3-4 huruf: harus persis; <= 2 huruf: tidak dikenali


def normalize_text(text: str) -> str:
    """Rapikan spasi dan samakan tanda kutip lengkung dengan tanda kutip biasa."""
    return " ".join((text or "").split()).replace("\u2019", "'")


def clean_title(title: str) -> str:
    """Buang tahun di akhir judul: 'Pulp Fiction (1994)' -> 'Pulp Fiction'."""
    return normalize_text(_YEAR_RE.sub("", title or ""))


def _usable(name: str) -> bool:
    return (
        len(name) >= MIN_CASE_SENSITIVE
        and not name.startswith("(")
        and not name.isdigit()
    )


def _compile(keys, flags=0):
    if not keys:
        return None
    parts = [re.escape(k) for k in sorted(keys, key=len, reverse=True)]
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)", flags)


@dataclass
class TitleIndex:
    ci: dict = field(default_factory=dict)   # kunci huruf kecil -> {"name": str, "ids": list[str]}
    cs: dict = field(default_factory=dict)   # judul persis -> {"name": str, "ids": list[str]}
    ci_regex: re.Pattern | None = None
    cs_regex: re.Pattern | None = None
    names: dict = field(default_factory=dict)  # movie_id -> judul bersih untuk tampilan (semua film)


def build_title_index(items) -> TitleIndex:
    """items = NBData.items: per percakapan, list[(movie_id, movie_title)]."""
    titles = {}
    for conv in items:
        for movie_id, title in conv:
            titles[str(movie_id)] = title

    index = TitleIndex()
    for movie_id, title in titles.items():
        name = clean_title(title)
        index.names[movie_id] = name or normalize_text(title)
        if not _usable(name):
            continue
        if len(name) >= MIN_CASE_INSENSITIVE:
            table, key = index.ci, name.lower()
        else:
            table, key = index.cs, name
        entry = table.setdefault(key, {"name": name, "ids": []})
        entry["ids"].append(movie_id)

    index.ci_regex = _compile(index.ci.keys(), re.IGNORECASE)
    index.cs_regex = _compile(index.cs.keys())
    return index


def find_titles(text: str, index: TitleIndex) -> list:
    """Cari judul film di teks (sudah dinormalisasi). Mengembalikan daftar
    (start, end, entry) tanpa tumpang tindih; judul yang lebih panjang menang
    (misalnya 'Black Panther' mengalahkan 'Panther')."""
    found = []
    if index.ci_regex is not None:
        for m in index.ci_regex.finditer(text):
            entry = index.ci.get(m.group(0).lower())
            if entry is not None:
                found.append((m.start(), m.end(), entry))
    if index.cs_regex is not None:
        for m in index.cs_regex.finditer(text):
            entry = index.cs.get(m.group(0))
            if entry is not None:
                found.append((m.start(), m.end(), entry))

    found.sort(key=lambda f: (f[0], -(f[1] - f[0])))
    kept, last_end = [], -1
    for start, end, entry in found:
        if start >= last_end:
            kept.append((start, end, entry))
            last_end = end
    return kept


def split_clauses(text: str, protected_spans) -> list:
    """Pecah teks menjadi klausa (start, end). Pemisah yang menimpa judul film
    (protected_spans) diabaikan supaya judul tidak terpotong."""
    cuts = [
        m.span()
        for m in _SPLIT_RE.finditer(text)
        if not any(m.start() < e and s < m.end() for s, e in protected_spans)
    ]
    bounds, pos = [], 0
    for a, b in cuts:
        bounds.append((pos, a))
        pos = b
    bounds.append((pos, len(text)))
    return bounds


@dataclass
class FlaggedTitle:
    title: str            # judul bersih (tanpa tahun)
    movie_ids: list       # semua movie_id berjudul bersih ini
    clause: str           # klausa tempat judul disebut
    score: float          # keyakinan model untuk label NEGATIVE


class AnalysisStatus(StrEnum):
    SUCCESS = "SUCCESS"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    DISABLED = "DISABLED"
    FAILED = "FAILED"


def analyze_exclusions(query, index, analyzer, *, enabled):
    """Separate skipped analysis from a valid empty set of rejections."""
    if not enabled:
        return AnalysisStatus.DISABLED, []
    try:
        return _classify_titles(query, index, analyzer)
    except Exception:
        logging.getLogger("cinematch").warning("K30 analysis failed", exc_info=True)
        return AnalysisStatus.FAILED, []


def detect_disliked(query, index: TitleIndex, analyzer) -> list:
    """Compatibility entry point for callers that expect exceptions and a list."""
    return _classify_titles(query, index, analyzer)[1]


def _classify_titles(query, index, analyzer):
    if not isinstance(query, str) or not query.strip():
        return AnalysisStatus.NOT_APPLICABLE, []
    text = normalize_text(query)
    matches = find_titles(text, index)
    if not matches:
        return AnalysisStatus.NOT_APPLICABLE, []

    clauses = split_clauses(text, [(s, e) for s, e, _ in matches])
    per_clause = []   # (teks klausa, [entry, ...])
    for c_start, c_end in clauses:
        entries = [entry for s, _, entry in matches if c_start <= s < c_end]
        if entries:
            per_clause.append((text[c_start:c_end].strip(), entries))

    results = analyzer([clause for clause, _ in per_clause])
    if len(results) != len(per_clause):
        raise ValueError("analyzer mengembalikan jumlah hasil yang tidak sama dengan jumlah klausa")

    flagged, seen = [], set()
    for (clause, entries), res in zip(per_clause, results):
        if res.get("label") not in {"NEGATIVE", "POSITIVE", "NEUTRAL"}:
            raise ValueError("Invalid sentiment label")
        if res["label"] != "NEGATIVE":
            continue
        for entry in entries:
            if entry["name"] in seen:
                continue
            seen.add(entry["name"])
            flagged.append(FlaggedTitle(
                title=entry["name"],
                movie_ids=sorted(entry["ids"]),
                clause=clause,
                score=float(res.get("score", 0.0)),
            ))
    return AnalysisStatus.SUCCESS, flagged


def flagged_ids(flagged) -> list:
    """Gabungan movie_id dari semua film yang ditolak (tanpa duplikat, urutan stabil)."""
    out, seen = [], set()
    for f in flagged:
        for movie_id in f.movie_ids:
            if movie_id not in seen:
                seen.add(movie_id)
                out.append(movie_id)
    return out


def group_excluded(movie_ids, index: TitleIndex) -> list:
    """Kelompokkan movie_id yang dikecualikan per judul bersih, untuk ditampilkan klien
    ("film disembunyikan"). Id yang tidak dikenal indeks tetap dikembalikan dengan
    judul pengganti 'id <movie_id>' supaya klien tidak kehilangan jejaknya."""
    groups = {}
    for movie_id in dict.fromkeys(str(m) for m in movie_ids):
        title = index.names.get(movie_id) or f"id {movie_id}"
        groups.setdefault(title, []).append(movie_id)
    return [{"title": t, "movie_ids": sorted(ids)} for t, ids in groups.items()]
