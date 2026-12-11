# scripts/demo_query_sentiment.py
"""Demo KUALITATIF K30 (sentimen sisi query, per sesi) pada data asli.

Jalankan dari folder cinematch:   python scripts/demo_query_sentiment.py
Query tambahan sendiri (opsional): python scripts/demo_query_sentiment.py "I hated Heat but loved Se7en"

Untuk setiap query skrip menampilkan: klausa berjudul + label sentimen model, film yang
dikecualikan, Top-10 sebelum dan sesudah K30 (k=90, data train + K29 seperti aplikasi), dan
perbandingan dengan penilaian IDEAL yang ditulis di muka (di CASES di bawah, sebelum hasil dilihat).

PENTING: 13 query di bawah adalah ILUSTRASI buatan sendiri, bukan sampel acak. Skrip ini bukan
ukuran akurasi dan tidak boleh dipakai untuk klaim kenaikan kualitas. Laporan ditulis ke
docs/query_sentiment_demo.txt (tidak menimpa laporan lain).
"""

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.services.query_sentiment import detect_disliked, flagged_ids  # noqa: E402

K, N = 90, 10

# "ideal" = film yang menurut penilaian manusia seharusnya dikecualikan (ditulis SEBELUM menjalankan).
# "note" = hal yang memang di luar aturan K30 yang disetujui (diketahui sulit).
CASES = [
    {"query": "I hated Get Out but I loved The Sixth Sense, give me something scary",
     "ideal": ["Get Out"], "note": "kalimat campuran dengan 'but'"},
    {"query": "I really didn't like Wonder Woman, give me a different superhero movie",
     "ideal": ["Wonder Woman"], "note": "negasi"},
    {"query": "I loved Black Panther, show me more like it",
     "ideal": [], "note": "film yang disukai tidak dikecualikan (K30 tidak menangani 'film yang disebut positif')"},
    {"query": "I hate Scarface. I want a good crime movie",
     "ideal": ["Scarface"], "note": "dua kalimat"},
    {"query": "I loved Pulp Fiction but hated Misery",
     "ideal": ["Misery"], "note": "kalimat campuran"},
    {"query": "I want something funny like Anchorman",
     "ideal": [], "note": "netral"},
    {"query": "I can't stand The Boss Baby, I want a family movie with good humor",
     "ideal": ["The Boss Baby"], "note": "ada koma, tetapi klausa pertama memuat judul dan kata negatif"},
    {"query": "I don't hate Get Out, I actually liked it",
     "ideal": [], "note": "jebakan negasi ganda"},
    {"query": "I hated Saw, Scarface and Misery",
     "ideal": ["Saw", "Scarface", "Misery"],
     "note": "DAFTAR: koma memecah klausa, aturan K30 hanya menjamin film pertama"},
    {"query": "Oh great, another Wonder Woman, just what I needed",
     "ideal": ["Wonder Woman"], "note": "SARKASME: model dilatih dari tweet, kemungkinan salah"},
    {"query": "I hate horror movies",
     "ideal": [], "note": "tanpa judul film; analyzer tidak boleh dipanggil"},
    {"query": "I hated It, give me something less scary",
     "ideal": ["It"], "note": "JUDUL 2 HURUF: sengaja tidak dikenali oleh aturan 1B"},
    {"query": "Get Out was terrible but The Sixth Sense was great",
     "ideal": ["Get Out"], "note": "kalimat campuran tanpa kata 'hate'"},
]


class Recorder:
    """Membungkus analyzer agar teks klausa dan hasilnya bisa ditampilkan."""

    def __init__(self, fn):
        self.fn = fn
        self.log = []

    def __call__(self, texts):
        results = self.fn(texts)
        self.log.extend(zip(texts, results))
        return results


def _top_lines(res):
    return [f"    {i:>2}. {r.title}  ({r.votes} suara)" for i, r in enumerate(res.recommendations, 1)]


def run_demo(rec, analyze_many, cases, k=K, n=N):
    """Jalankan semua kasus; kembalikan teks laporan."""
    known = {name.lower() for name in rec.title_index.names.values()}
    out = []
    summary = []
    for i, case in enumerate(cases, 1):
        q, ideal, note = case["query"], case.get("ideal"), case.get("note", "")
        recorder = Recorder(analyze_many)
        t0 = time.perf_counter()
        flagged = detect_disliked(q, rec.title_index, recorder)
        elapsed = time.perf_counter() - t0
        ids = flagged_ids(flagged)

        base = rec.recommend_text(q, k=k, n=n)
        after = rec.recommend_text(q, k=k, n=n, excluded_movie_ids=ids)
        base_titles = [r.title for r in base.recommendations]
        after_titles = [r.title for r in after.recommendations]
        still = any(r.movie_id in set(ids) for r in after.recommendations)

        detected = sorted(f.title for f in flagged)
        if ideal is None:
            status = "TANPA PENILAIAN (query tambahan)"
        else:
            missing = [t for t in ideal if t.lower() not in known]
            if missing:
                status = f"TIDAK BISA DINILAI (judul tidak ada di datastore: {', '.join(missing)})"
            elif {t.lower() for t in detected} == {t.lower() for t in ideal}:
                status = "SESUAI IDEAL"
            else:
                status = "BEDA DARI IDEAL"

        out.append("=" * 78)
        out.append(f"[{i}] {q}")
        if note:
            out.append(f"    Catatan: {note}")
        if recorder.log:
            out.append("    Klausa berjudul dan label model:")
            for text, res in recorder.log:
                out.append(f"      - \"{text}\" -> {res['label']} ({res['score']:.2f})")
        else:
            out.append("    Tidak ada judul film dikenali (analyzer tidak dipanggil).")
        line = f"    Dikecualikan: {', '.join(detected) if detected else '(tidak ada)'}"
        if ideal is not None:
            line += f"   | ideal: {', '.join(ideal) if ideal else '(tidak ada)'}"
        out.append(line)
        out.append(f"    Penilaian: {status}   | waktu deteksi: {elapsed * 1000:.0f} ms")
        out.append("    Top-%d TANPA K30:" % n)
        out.extend(_top_lines(base))
        out.append("    Top-%d DENGAN K30:" % n)
        out.extend(_top_lines(after))
        keluar = [t for t in base_titles if t not in after_titles]
        masuk = [t for t in after_titles if t not in base_titles]
        out.append(f"    Keluar: {', '.join(keluar) if keluar else '-'}")
        out.append(f"    Masuk : {', '.join(masuk) if masuk else '-'}")
        out.append(f"    Cek: film ditolak masih di Top-{n} = {'YA (masalah)' if still else 'tidak'}; "
                   f"jumlah hasil = {len(after.recommendations)}")
        summary.append((i, q, detected, ideal, status, still, len(after.recommendations)))

    out.append("=" * 78)
    out.append("RINGKASAN")
    for i, q, detected, ideal, status, still, count in summary:
        out.append(f"  [{i:>2}] {status:<34} terdeteksi: {', '.join(detected) if detected else '-'}")
    n_ok = sum(1 for s in summary if s[4] == "SESUAI IDEAL")
    n_bad = sum(1 for s in summary if s[4] == "BEDA DARI IDEAL")
    n_na = len(summary) - n_ok - n_bad
    out.append(f"  Sesuai ideal: {n_ok} | Beda dari ideal: {n_bad} | Tidak dinilai: {n_na} dari {len(summary)} query")
    out.append(f"  Film ditolak masih muncul di Top-{n} pada {sum(1 for s in summary if s[5])} query "
               "(seharusnya 0).")
    out.append("PERINGATAN: query ini ILUSTRASI buatan sendiri (bukan sampel acak). Angka di atas bukan "
               "ukuran akurasi dan tidak mendukung klaim peningkatan kualitas.")
    return "\n".join(out)


def main():
    os.chdir(ROOT)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    from backend.app.services import sentiment
    from backend.app.services.recommender import Recommender

    cases = list(CASES) + [{"query": q, "ideal": None, "note": "query tambahan dari pengguna"} for q in sys.argv[1:]]
    print("Memuat model embedding dan datastore (mode aplikasi, K29 aktif)...")
    rec = Recommender()
    print("Menjalankan demo; pemanggilan sentimen pertama memuat model RoBERTa, bisa lambat...\n")
    report = run_demo(rec, sentiment.analyze_many, cases)
    print(report)

    out_path = ROOT / "docs" / "query_sentiment_demo.txt"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(report + "\n", encoding="utf-8")
    print(f"\nLaporan ditulis ke {out_path}")


if __name__ == "__main__":
    main()
