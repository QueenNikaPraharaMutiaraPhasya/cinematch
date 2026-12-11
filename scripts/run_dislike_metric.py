# scripts/run_dislike_metric.py
# Tujuan: mengukur seberapa sering Top-K memuat film yang DITOLAK pencarinya (liked=0 di dialog query),
# untuk NB asli vs varian K29. Metrik tambahan, BUKAN metrik protokol K12-K19 / paper.
# Validasi: seluruh grid k (split sama seperti evaluasi resmi). Test: deskriptif, memakai peringkat
# pada setting yang sudah ditetapkan (varian k=120 dari validasi; NB asli k=90 resmi dan k=120).
# Hasil: docs/dislike_metric_report.txt

import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.services.dislike_metric import disliked_sets, evaluate_dislike, paired_hit_difference
from backend.app.services.evaluation import GRID_K, KS, N_LIST, SEED, rank_nb, split_validation, subset
from backend.app.services.liked_filter import drop_disliked, load_liked_lookup
from backend.app.services.nb import load_data

VARIANT_K = 120      # k varian K29 yang terpilih di validasi (docs/evaluation_report_liked.txt)
BASELINE_K = 90      # k NB asli pada evaluasi resmi
REPORT_PATH = Path("docs/dislike_metric_report.txt")
lines = []


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    lines.append(text)


def pct(res, metric, k):
    mean, se = res[metric][k]
    return f"{100 * mean:6.2f} +- {100 * se:4.2f}"


def table(rows):
    cols = [f"Hit@{K}" for K in KS] + [f"Share@{K}" for K in KS]
    log(f"{'Model':<34}" + "".join(f"{c:>15}" for c in cols))
    for name, res in rows:
        cells = [pct(res, "hit", K) for K in KS] + [pct(res, "share", K) for K in KS]
        log(f"{name:<34}" + "".join(f"{c:>15}" for c in cells))


def paired_line(label, base, var, disliked):
    parts = []
    for K in KS:
        m, se, flag = paired_hit_difference(base, var, disliked, K)
        parts.append(f"Hit@{K}: {100 * m:+.2f} +- {100 * se:.2f}{' *' if flag else ''}")
    log(f"  {label}: " + " | ".join(parts) + "   (* = selisih > 2 SE)")


log("METRIK TAMBAHAN: FILM YANG DITOLAK PENCARINYA MUNCUL DI HASIL (bukan metrik paper NBCRS)")
log("Hit@K = persen query (yang punya film liked=0) yang Top-K-nya memuat film itu.")
log("Share@K = rata-rata (jumlah film ditolak di Top-K) / K. LEBIH RENDAH = lebih baik, TAPI baca bersama Recall:")
log("daftar kosong akan bernilai 0. Target dihitung dari data TANPA penyaringan K29.")
log(f"Python {platform.python_version()} | numpy {np.__version__} | seed {SEED} | N = {N_LIST}")

train, test = load_data("train"), load_data("test")
lk_train, lk_test = load_liked_lookup("train"), load_liked_lookup("test")
store_idx, val_idx = split_validation(len(train.conv_ids))
store, val = subset(train, store_idx), subset(train, val_idx)
store_f, _ = drop_disliked(store, lk_train)
train_f, _ = drop_disliked(train, lk_train)
assert not set(store_f.conv_ids) & set(val.conv_ids)

d_val, d_test = disliked_sets(val, lk_train), disliked_sets(test, lk_test)
log(f"Query validasi dengan film ditolak: {sum(1 for d in d_val if d)} dari {len(d_val)}")
log(f"Query test dengan film ditolak: {sum(1 for d in d_test if d)} dari {len(d_test)}")

log("\n=== VALIDASI (semua k) ===")
rows, diffs = [], []
for k in GRID_K:
    rb = rank_nb(val.emb, store, k=k, n=N_LIST)
    rv = rank_nb(val.emb, store_f, k=k, n=N_LIST)
    rows += [(f"NB asli k={k}", evaluate_dislike(rb, d_val)), (f"NB + saring liked=0 k={k}", evaluate_dislike(rv, d_val))]
    diffs.append((k, rb, rv))
    print(f"  selesai k={k}", flush=True)
table(rows)
log("Satuan: persen; rata-rata +- standard error.")
log("\nSelisih berpasangan per query (varian - asli, pada k yang sama):")
for k, rb, rv in diffs:
    paired_line(f"k={k}", rb, rv, d_val)

log(f"\n=== TEST (deskriptif; varian k={VARIANT_K}) ===")
r_var = rank_nb(test.emb, train_f, k=VARIANT_K, n=N_LIST)
r_base_official = rank_nb(test.emb, train, k=BASELINE_K, n=N_LIST)
r_base_same = rank_nb(test.emb, train, k=VARIANT_K, n=N_LIST)
table([
    (f"NB asli k={BASELINE_K} (resmi)", evaluate_dislike(r_base_official, d_test)),
    (f"NB asli k={VARIANT_K}", evaluate_dislike(r_base_same, d_test)),
    (f"NB + saring liked=0 k={VARIANT_K}", evaluate_dislike(r_var, d_test)),
])
log("Selisih berpasangan (varian - asli):")
paired_line(f"vs asli k={VARIANT_K}", r_base_same, r_var, d_test)
paired_line(f"vs asli k={BASELINE_K} (resmi)", r_base_official, r_var, d_test)

log("\n=== KETERBATASAN ===")
log("- Film 'ditolak' hanya diketahui untuk film yang disarankan di dialog itu; film lain tidak punya label.")
log("- Varian hanya membuang suara film yang ditolak pada PERCAKAPAN LAIN; selera pencari pada query tidak diketahui sistem.")
log("- Film populer sering disukai sebagian dan ditolak sebagian; angka dasar tinggi tidak berarti sistem salah.")
log("- Satu split validasi, satu seed; test deskriptif (hasil test NB asli sudah diketahui sebelumnya).")
log("- Metrik ini harus dibaca bersama Recall (docs/evaluation_report_liked.txt).")

REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
print("\nSelesai. Laporan:", REPORT_PATH)
