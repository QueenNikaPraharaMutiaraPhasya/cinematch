# scripts/run_evaluation_liked.py
# Tujuan: mengevaluasi VARIAN K29 (suara dari film liked=0 tidak dihitung) dengan protokol K12-K19.
#   Tahap 1: pilih k pada validasi (dialog train 80/20, seed 42), dibandingkan dengan NB asli pada split yang sama.
#   Tahap 2: evaluasi test SATU kali untuk varian dengan k terpilih.
# Target (item relevan) TIDAK diubah, sama seperti evaluasi resmi.
# Hasil: docs/evaluation_report_liked.txt dan docs/evaluation_results_liked.csv
# Laporan resmi docs/evaluation_report.txt TIDAK disentuh.

import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.services.evaluation import (
    GRID_K,
    KS,
    N_LIST,
    SEED,
    evaluate_rankings,
    mean_se,
    rank_nb,
    recall_at_k,
    relevant_sets,
    split_validation,
    subset,
)
from backend.app.services.liked_filter import drop_disliked, load_liked_lookup
from backend.app.services.nb import load_data

BASELINE_K = 90  # k NB asli pada evaluasi resmi awal
REPORT_PATH = Path("docs/evaluation_report_liked.txt")
CSV_PATH = Path("docs/evaluation_results_liked.csv")
lines, records = [], []


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    lines.append(text)


def pct(res, metric, k):
    mean, se = res[metric][k]
    return f"{100 * mean:6.2f} +- {100 * se:4.2f}"


def add_records(split, model, k_nb, res):
    for metric in ("recall", "hit", "ceiling", "ndcg", "mrr"):
        for K in KS:
            mean, se = res[metric][K]
            records.append({"split": split, "model": model, "k_neighbors": k_nb, "metric": metric,
                            "K": K, "mean_pct": round(100 * mean, 4), "se_pct": round(100 * se, 4),
                            "n_queries": res["n_queries"]})


def paired(base_rank, var_rank, rels, K):
    """Selisih Recall@K per query (varian - asli): (rata-rata, SE, lebih dari 2 SE?)."""
    diffs = [recall_at_k(v, r, K) - recall_at_k(b, r, K) for b, v, r in zip(base_rank, var_rank, rels)]
    mean, se = mean_se(diffs)
    return mean, se, abs(mean) > 2 * se


def paired_line(name, base_rank, var_rank, rels):
    parts = []
    for K in KS:
        mean, se, flag = paired(base_rank, var_rank, rels, K)
        parts.append(f"Recall@{K}: {100 * mean:+.2f} +- {100 * se:.2f}{' *' if flag else ''}")
    log(f"  {name}: " + " | ".join(parts) + "   (* = selisih > 2 SE)")


def full_table(rows):
    cols = [f"{m}@{K}" for m in ("Recall", "Hit", "NDCG", "MRR") for K in KS]
    log(f"{'Model':<34}" + "".join(f"{c:>14}" for c in cols))
    for name, res in rows:
        cells = [pct(res, m, K) for m in ("recall", "hit", "ndcg", "mrr") for K in KS]
        log(f"{name:<34}" + "".join(f"{c:>14}" for c in cells))


log("EVALUASI VARIAN K29 (saring film liked=0) - prototype implementasi konsep NBCRS; bukan replikasi paper")
log("Protokol: docs/evaluation_protocol.md (K12-K19). Target/item relevan TIDAK diubah.")
log("Ini varian baru dan dilaporkan terpisah dari hasil resmi (docs/evaluation_report.txt).")
log("NDCG dan MRR: metrik tambahan kelompok, bukan metrik asli paper.")
log(f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__}")
log(f"Embedding: all-MiniLM-L6-v2 | seed {SEED} | panjang daftar N = {N_LIST} | grid k = {GRID_K}")

train = load_data("train")
test = load_data("test")
lk_train = load_liked_lookup("train")
lk_test = load_liked_lookup("test")
n = len(train.conv_ids)
store_idx, val_idx = split_validation(n)
store, val = subset(train, store_idx), subset(train, val_idx)
store_f, st_store = drop_disliked(store, lk_train)
train_f, st_train = drop_disliked(train, lk_train)
assert not set(store_f.conv_ids) & set(val.conv_ids), "Query validasi masih ada di datastore!"
assert st_store["unlabeled"] == 0 and st_train["unlabeled"] == 0, "Ada item tanpa label liked"
log(f"Train: {n} dialog -> datastore sementara {len(store.conv_ids)}, query validasi {len(val.conv_ids)}")
log(f"Penyaringan datastore sementara: {st_store}")
log(f"Penyaringan datastore akhir (train penuh): {st_train}")
log(f"Test: {len(test.conv_ids)} dialog (query)")

# ---------------- Tahap 1: validasi ----------------
log("\n=== TAHAP 1: PEMILIHAN k PADA VALIDASI ===")
val_rel = relevant_sets(val)
val_base, val_var = {}, {}
rows = []
for k in GRID_K:
    rb = rank_nb(val.emb, store, k=k, n=N_LIST)
    rv = rank_nb(val.emb, store_f, k=k, n=N_LIST)
    val_base[k], val_var[k] = evaluate_rankings(rb, val_rel), evaluate_rankings(rv, val_rel)
    add_records("validation", "NB asli", k, val_base[k])
    add_records("validation", "NB + saring liked=0", k, val_var[k])
    rows += [(f"NB asli k={k}", val_base[k]), (f"NB + saring liked=0 k={k}", val_var[k])]
    print(f"  selesai k={k}", flush=True)
full_table(rows)
log("Satuan: persen; rata-rata +- standard error. Query validasi:", len(val_rel))

chk = round(100 * val_base[90]["recall"][20][0], 2) if 90 in val_base else None
log(f"Cek konsistensi: Recall@20 validasi NB asli k=90 = {chk} (laporan awal: 26.28) -> cocok? {chk == 26.28}")

best_k, best_res = max(val_var.items(), key=lambda kr: (kr[1]["recall"][20][0], -kr[0]))
log(f"\nk terpilih untuk varian (Recall@20 validasi tertinggi; seri: k lebih kecil): k = {best_k}")

# ---------------- Tahap 2: test, satu kali ----------------
log(f"\n=== TAHAP 2: EVALUASI AKHIR PADA TEST (varian k = {best_k}) ===")
test_rel = relevant_sets(test)
rank_var = rank_nb(test.emb, train_f, k=best_k, n=N_LIST)
rank_base = rank_nb(test.emb, train, k=BASELINE_K, n=N_LIST)
res_var = evaluate_rankings(rank_var, test_rel)
res_base = evaluate_rankings(rank_base, test_rel)
add_records("test", "NB + saring liked=0", best_k, res_var)
add_records("test", f"NB asli (resmi)", BASELINE_K, res_base)
trows = [(f"NB asli k={BASELINE_K} (resmi)", res_base), (f"NB + saring liked=0 k={best_k}", res_var)]
extra_base = None
if best_k != BASELINE_K:
    rank_base_k = rank_nb(test.emb, train, k=best_k, n=N_LIST)
    extra_base = evaluate_rankings(rank_base_k, test_rel)
    add_records("test", "NB asli", best_k, extra_base)
    trows.insert(1, (f"NB asli k={best_k} (k sama)", extra_base))
full_table(trows)
chk2 = round(100 * res_base["recall"][20][0], 2)
log(f"Cek konsistensi: Recall@20 test NB asli k={BASELINE_K} = {chk2} (laporan resmi: 19.35) -> cocok? {chk2 == 19.35}")
log("\nSelisih berpasangan per query (varian - NB asli resmi):")
paired_line(f"varian k={best_k} vs asli k={BASELINE_K}", rank_base, rank_var, test_rel)
if extra_base is not None:
    paired_line(f"varian k={best_k} vs asli k={best_k}", rank_base_k, rank_var, test_rel)

# ---------------- Analisis tambahan: target tanpa film liked=0 ----------------
log("\n=== ANALISIS TAMBAHAN (bukan metrik protokol): target tanpa film liked=0 ===")
clean_rel, keep = [], []
for i, (cid, rel) in enumerate(zip(test.conv_ids, test_rel)):
    r2 = {m for m in rel if lk_test[(cid, m)] != 0}
    if r2:
        clean_rel.append(r2)
        keep.append(i)
log(f"Query test dengan target tersisa: {len(keep)} dari {len(test_rel)}")
cb = evaluate_rankings([rank_base[i] for i in keep], clean_rel)
cv = evaluate_rankings([rank_var[i] for i in keep], clean_rel)
full_table([(f"NB asli k={BASELINE_K}", cb), (f"NB + saring liked=0 k={best_k}", cv)])
log("Ini analisis tambahan: target diubah, jadi angkanya TIDAK sebanding dengan tabel resmi.")

log("\n=== KETERBATASAN ===")
log("- Hanya liked=0 yang disaring; liked=2 (tidak disebut, sekitar 16-18%) tetap dihitung.")
log("- Satu split validasi dengan satu seed; tidak ada interval kepercayaan antar-seed.")
log("- Hasil test NB asli sudah diketahui sebelum varian dibuat (evaluasi pasca-hoc); varian ini dipilih berdasarkan alasan konseptual (masukan dosen), bukan hasil test.")
log("- Sekitar 6% target test adalah film liked=0 dan tetap dianggap benar pada tabel utama.")
log("- Pengaturan tidak boleh diubah setelah hasil test dilihat.")

pd.DataFrame(records).to_csv(CSV_PATH, index=False, encoding="utf-8")
REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
print("\nSelesai. Laporan:", REPORT_PATH, "| tabel:", CSV_PATH)
