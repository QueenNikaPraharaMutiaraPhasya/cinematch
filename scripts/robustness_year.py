# scripts/robustness_year.py
# Uji KETAHANAN (bukan evaluasi resmi): apakah deteksi negatif tetap baik bila
# judul ditulis TANPA tahun, seperti query pengguna nyata? Hanya data validasi.
#
# Versi A: persis seperti validasi (klausa apa adanya, target "Judul (Tahun)").
# Versi B: tahun "(YYYY)" dihapus dari klausa dan target.
# Hasil versi A harus cocok dengan laporan: ABSA 18/12/8/1335, Cardiff 9/10/17/1337.
#
# Cara pakai (dari folder cinematch, .venv aktif):
#   python scripts/robustness_year.py "<path ke redial_k30_gold_validation.csv>"

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from transformers import pipeline

from backend.app.services import sentiment

if len(sys.argv) < 2:
    sys.exit('Cara pakai: python scripts/robustness_year.py "<path ke redial_k30_gold_validation.csv>"')

g = pd.read_csv(sys.argv[1])
gold = g["gold_negative"].astype(bool).values

YEAR = re.compile(r"\s*\(\d{4}\)")


def squash(s):
    return " ".join(str(s).split())


def strip_year(s):
    return squash(YEAR.sub("", str(s)))


clauses_a = [squash(c) for c in g["clause"]]
targets_a = [squash(t) for t in g["title"]]
clauses_b = [strip_year(c) for c in g["clause"]]
targets_b = [strip_year(t) for t in g["title"]]


def metrics(pred):
    tp = int((pred & gold).sum())
    fp = int((pred & ~gold).sum())
    fn = int((~pred & gold).sum())
    tn = int((~pred & ~gold).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return tp, fp, fn, tn, p, r, f


# ---------- ABSA ----------
print("Memuat model ABSA...")
clf = pipeline("text-classification", model="yangheng/deberta-v3-base-absa-v1.1", device=-1)


def run_absa(clauses, targets, tag):
    out = []
    t0 = time.time()
    for i, (c, t) in enumerate(zip(clauses, targets)):
        r = clf(c, text_pair=t)
        r = r[0] if isinstance(r, list) else r
        out.append(r["label"].upper() == "NEGATIVE")
        if (i + 1) % 200 == 0:
            print(f"  ABSA {tag}: {i + 1}/{len(clauses)} ({time.time() - t0:.0f} dtk)")
    return np.array(out)


absa_a = run_absa(clauses_a, targets_a, "A")
absa_b = run_absa(clauses_b, targets_b, "B")

# ---------- Cardiff (pakai fungsi aplikasi, termasuk ambang 0,70) ----------
print("Menjalankan Cardiff...")
card_a = np.array([r["label"] == "NEGATIVE" for r in sentiment.analyze_many(clauses_a)])
card_b = np.array([r["label"] == "NEGATIVE" for r in sentiment.analyze_many(clauses_b)])

# ---------- hasil ----------
rows = []
for name, pred in [
    ("ABSA   A: seperti validasi", absa_a),
    ("ABSA   B: tanpa tahun", absa_b),
    ("Cardiff A: seperti validasi", card_a),
    ("Cardiff B: tanpa tahun", card_b),
]:
    tp, fp, fn, tn, p, r, f = metrics(pred)
    rows.append((name, tp, fp, fn, tn, p, r, f))

print()
print(f"{'Kondisi':<30}{'TP':>4}{'FP':>5}{'FN':>5}{'TN':>6}{'Prec':>8}{'Recall':>8}{'F1':>8}")
for name, tp, fp, fn, tn, p, r, f in rows:
    print(f"{name:<30}{tp:>4}{fp:>5}{fn:>5}{tn:>6}{p:>8.3f}{r:>8.3f}{f:>8.3f}")

print()
if tuple(rows[0][1:5]) != (18, 12, 8, 1335):
    print("PERINGATAN: ABSA versi A tidak sama dengan laporan (18/12/8/1335). Input belum identik dengan eksperimen validasi.")
if tuple(rows[2][1:5]) != (9, 10, 17, 1337):
    print("PERINGATAN: Cardiff versi A tidak sama dengan laporan (9/10/17/1337).")

out = g[["conversation_id", "movie_id", "title", "liked", "gold_negative"]].copy()
out["absa_A_neg"], out["absa_B_neg"] = absa_a, absa_b
out["cardiff_A_neg"], out["cardiff_B_neg"] = card_a, card_b
out.to_csv("robustness_year_predictions.csv", index=False)
print("Tersimpan: robustness_year_predictions.csv")