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

Varian ABSA (`detect_disliked_aspect`): sentimen dinilai per pasangan (klausa, judul), jadi satu
klausa dengan dua judul tidak lagi menyeret kedua-duanya. Tahun "(YYYY)" dihapus dari klausa dan
target agar bentuk keduanya konsisten (uji ketahanan: bentuk ini F1 0,586 pada gold validasi).
"""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("cinematch")

_YEAR_RE = re.compile(r"\s*\(\d{4}\)\s*$")
_YEAR_AFTER_RE = re.compile(r"^\s*\((\d{4})\)")
_YEAR_ANY_RE = re.compile(r"\s*\(\d{4}\)")  # tahun di mana pun dalam teks, untuk ABSA
_SPLIT_RE = re.compile(r"[.!?;,]+|\b(?:but|however|although|though|while|yet)\b", re.IGNORECASE)

MIN_CASE_INSENSITIVE = 5   # >= 5 huruf: huruf besar-kecil diabaikan
MIN_CASE_SENSITIVE = 3     # 3-4 huruf: harus persis; <= 2 huruf: tidak dikenali
MAX_ASPECT_PAIRS = 10      # batas pasangan (klausa, judul) per query untuk ABSA (~150 ms per pasangan)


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
    # Lookahead membuat kecocokan bertumpang tindih tetap terlihat, misalnya
    # "Alien" di dalam "The Alien"; find_titles akan memilih kandidat yang tepat.
    return re.compile(r"(?=(?<!\w)(" + "|".join(parts) + r")(?!\w))", flags)


@dataclass
class TitleIndex:
    ci: dict = field(default_factory=dict)   # kunci huruf kecil -> {"name": str, "ids": list[str]}
    cs: dict = field(default_factory=dict)   # judul persis -> {"name": str, "ids": list[str]}
    ci_regex: re.Pattern | None = None
    cs_regex: re.Pattern | None = None
    names: dict = field(default_factory=dict)  # movie_id -> judul bersih untuk tampilan (semua film)
    years: dict = field(default_factory=dict)  # movie_id -> tahun, untuk menyelesaikan benturan judul ber-tahun
    generic: frozenset = frozenset()           # judul (huruf kecil) yang dilewati bila ditulis TANPA tahun


GENERIC_TITLES_PATH = Path(__file__).resolve().parents[1] / "generic_titles.txt"


def load_generic_titles(path=None) -> frozenset:
    """Baca daftar judul umum (satu judul per baris, baris '#' = komentar), huruf kecil.
    Berkas tidak ada atau tidak terbaca -> daftar kosong (perilaku lama)."""
    try:
        text = Path(path or GENERIC_TITLES_PATH).read_text(encoding="utf-8-sig")
    except OSError:
        return frozenset()
    return frozenset(
        line.strip().lower() for line in text.splitlines() if line.strip() and not line.startswith("#")
    )


def build_title_index(items, generic=None) -> TitleIndex:
    """items = NBData.items: per percakapan, list[(movie_id, movie_title)].
    generic = himpunan judul umum (huruf kecil); None = baca dari generic_titles.txt."""
    titles = {}
    for conv in items:
        for movie_id, title in conv:
            titles[str(movie_id)] = title

    index = TitleIndex()
    index.generic = load_generic_titles() if generic is None else frozenset(g.lower() for g in generic)
    for movie_id, title in titles.items():
        name = clean_title(title)
        index.names[movie_id] = name or normalize_text(title)
        year_match = _YEAR_RE.search(title or "")
        if year_match:
            index.years[movie_id] = year_match.group(0).strip()[1:-1]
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
            matched = m.group(1)
            entry = index.ci.get(matched.lower())
            if entry is not None:
                found.append((m.start(1), m.end(1), entry))
    if index.cs_regex is not None:
        for m in index.cs_regex.finditer(text):
            matched = m.group(1)
            entry = index.cs.get(matched)
            if entry is not None:
                found.append((m.start(1), m.end(1), entry))

    if index.generic:
        # Judul umum ("They", "Sad Movie") hanya dihitung bila ditulis dengan tahun "(YYYY)".
        found = [
            f for f in found
            if f[2]["name"].lower() not in index.generic or _YEAR_AFTER_RE.match(text[f[1]:])
        ]

    found.sort(key=lambda f: (f[0], -(f[1] - f[0])))
    kept = []
    i = 0
    while i < len(found):
        # Kumpulkan kecocokan yang saling tumpang tindih, misalnya "The Alien"
        # dan "Alien" pada teks "the Alien (1979)".
        group = [found[i]]
        group_end = found[i][1]
        j = i + 1
        while j < len(found) and found[j][0] < group_end:
            group.append(found[j])
            group_end = max(group_end, found[j][1])
            j += 1

        # Jika query menyebut tahun tepat setelah judul, dahulukan judul yang
        # memiliki movie_id dengan tahun itu. Tanpa kecocokan tahun, pertahankan
        # aturan lama: kecocokan yang lebih panjang menang.
        by_year = []
        for start, end, entry in group:
            year_match = _YEAR_AFTER_RE.match(text[end:])
            if not year_match:
                continue
            year = year_match.group(1)
            matching_ids = [mid for mid in entry["ids"] if index.years.get(mid) == year]
            if matching_ids:
                resolved = dict(entry)
                resolved["ids"] = matching_ids
                by_year.append((start, end, resolved))

        kept.append(max(by_year or group, key=lambda f: f[1] - f[0]))
        i = j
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
        # Batas zero-width (misalnya sebelum query yang diawali "I hate")
        # tidak boleh membuat klausa kosong.
        if a > pos:
            bounds.append((pos, a))
        pos = b
    if pos < len(text) or not bounds:
        bounds.append((pos, len(text)))
    return bounds


@dataclass
class FlaggedTitle:
    title: str            # judul bersih (tanpa tahun)
    movie_ids: list       # semua movie_id berjudul bersih ini
    clause: str           # klausa tempat judul disebut
    score: float          # keyakinan model untuk label NEGATIVE


def detect_disliked(query, index: TitleIndex, analyzer) -> list:
    """Kembalikan film yang disebut dalam klausa NEGATIVE.

    analyzer: fungsi list[str] -> list[dict] dengan kunci "label" dan "score"
    (di aplikasi: sentiment.analyze_many). Hanya klausa yang memuat judul yang dianalisis;
    bila tidak ada judul, analyzer tidak dipanggil sama sekali."""
    if not isinstance(query, str) or not query.strip():
        return []
    text = normalize_text(query)
    matches = find_titles(text, index)
    if not matches:
        return []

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
        if res.get("label") != "NEGATIVE":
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
    return flagged


def _strip_years(text: str) -> str:
    """Hapus semua tahun '(YYYY)' lalu rapikan spasi."""
    return " ".join(_YEAR_ANY_RE.sub("", text or "").split())


def detect_disliked_aspect(query, index: TitleIndex, pair_analyzer, max_pairs: int = MAX_ASPECT_PAIRS) -> list:
    """Seperti detect_disliked, tetapi sentimen dinilai PER JUDUL (aspek) di dalam klausa.

    pair_analyzer: fungsi list[(klausa, target)] -> list[dict] dengan kunci "label" dan "score"
    (di aplikasi: absa.analyze_pairs). Klausa dikirim tanpa tahun "(YYYY)"; target adalah potongan
    teks yang cocok di query (tanpa tahun), sehingga bentuk keduanya konsisten.
    Paling banyak `max_pairs` pasangan dinilai (yang paling awal); sisanya dilewati dan dicatat.
    Bila tidak ada judul, pair_analyzer tidak dipanggil sama sekali."""
    if not isinstance(query, str) or not query.strip():
        return []
    text = normalize_text(query)
    matches = find_titles(text, index)
    if not matches:
        return []

    clauses = split_clauses(text, [(s, e) for s, e, _ in matches])
    pairs = []   # (klausa bersih, target, entry)
    for c_start, c_end in clauses:
        clause = None
        for s, e, entry in matches:
            if c_start <= s < c_end:
                if clause is None:
                    clause = _strip_years(text[c_start:c_end])
                pairs.append((clause, _strip_years(text[s:e]), entry))

    if len(pairs) > max_pairs:
        logger.warning("K30: %d pasangan (klausa, judul); hanya %d pertama yang dinilai", len(pairs), max_pairs)
        pairs = pairs[:max_pairs]

    results = pair_analyzer([(clause, target) for clause, target, _ in pairs])
    if len(results) != len(pairs):
        raise ValueError("pair_analyzer mengembalikan jumlah hasil yang tidak sama dengan jumlah pasangan")

    flagged, seen = [], set()
    for (clause, _target, entry), res in zip(pairs, results):
        if res.get("label") != "NEGATIVE":
            continue
        if entry["name"] in seen:
            continue
        seen.add(entry["name"])
        flagged.append(FlaggedTitle(
            title=entry["name"],
            movie_ids=sorted(entry["ids"]),
            clause=clause,
            score=float(res.get("score", 0.0)),
        ))
    return flagged


def detect_with_fallback(query, index: TitleIndex, pair_analyzer, clause_analyzer) -> list:
    """K30 utama untuk aplikasi: ABSA per judul lebih dulu; bila gagal (dependensi hilang, model
    tidak bisa dimuat, dll.), jatuh ke Cardiff per klausa; bila itu juga gagal, tidak ada pengecualian
    dari teks query. Kegagalan hanya dicatat; rekomendasi tidak boleh rusak. Tidak melempar Exception.

    pair_analyzer: list[(klausa, target)] -> list[dict]   (di aplikasi: absa.analyze_pairs)
    clause_analyzer: list[str] -> list[dict]              (di aplikasi: sentiment.analyze_many)"""
    try:
        return detect_disliked_aspect(query, index, pair_analyzer)
    except Exception:
        logger.warning("K30: ABSA gagal; memakai Cardiff per klausa", exc_info=True)
    try:
        return detect_disliked(query, index, clause_analyzer)
    except Exception:
        logger.warning("K30: analisis sentimen query gagal; pengecualian dari query dilewati", exc_info=True)
        return []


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


def _group_map(index: TitleIndex) -> dict:
    """movie_id -> daftar semua movie_id sekelompok (judul bersih sama). Dibangun sekali per indeks.
    Kelompok mengikuti tabel deteksi (ci/cs); id yang tidak ada di tabel (judul tak layak dikenali,
    misalnya 2 huruf) dikelompokkan menurut judul bersih yang persis sama."""
    cached = getattr(index, "_group_cache", None)
    if cached is not None:
        return cached
    groups = {}
    for table in (index.ci, index.cs):
        for entry in table.values():
            members = sorted(entry["ids"])
            for movie_id in entry["ids"]:
                groups[movie_id] = members
    by_name = {}
    for movie_id, name in index.names.items():
        if movie_id not in groups and name:
            by_name.setdefault(name, []).append(movie_id)
    for members in by_name.values():
        members.sort()
        for movie_id in members:
            groups[movie_id] = members
    index._group_cache = groups
    return groups


def expand_movie_ids(movie_ids, index: TitleIndex) -> list:
    """Perluas tiap movie_id ke SEMUA movie_id berjudul bersih yang sama (misalnya remake, atau judul
    dengan dan tanpa tahun), agar Like/Don't Like manual berlaku untuk seluruh kelompok judul.

    - Hasil tanpa duplikat; urutan: id masukan dulu, lalu anggota kelompoknya yang terurut.
    - movie_id yang tidak dikenal indeks dipertahankan apa adanya.
    - Judul berbeda tidak ikut (misalnya "Panther" tidak ikut saat memperluas "Black Panther").
    - None atau daftar kosong menghasilkan daftar kosong."""
    groups = _group_map(index)
    out, seen = [], set()
    for raw in movie_ids or []:
        movie_id = str(raw)
        for member in (movie_id, *groups.get(movie_id, ())):
            if member not in seen:
                seen.add(member)
                out.append(member)
    return out
