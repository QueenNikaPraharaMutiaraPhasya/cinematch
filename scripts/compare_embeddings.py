# scripts/compare_embeddings.py
# Eksperimen TERPISAH (bukan evaluasi resmi): membandingkan model embedding pada VALIDASI.
# - Test tidak disentuh. Tidak menimpa docs/evaluation_* maupun file embedding lama.
# - k dipilih per model dari GRID_K berdasarkan Recall@20 validasi (seri: k lebih kecil),
#   sama seperti protokol.
# - Selisih Recall@20 dihitung BERPASANGAN per dialog terhadap embedding tersimpan.
#
# Cara pakai (dari folder cinematch, .venv aktif):
#   python scripts/compare_embeddings.py
#   python scripts/compare_embeddings.py all-MiniLM-L12-v2      # model lain (opsional)

import math
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from backend.app.services.evaluation import (
    GRID_K,
    KS,
    SEED,
    VAL_FRAC,
    evaluate_rankings,
    rank_nb,
    recall_at_k,
    relevant_sets,
    split_validation,
    subset,
)
from backend.app.services.nb import load_data

BASELINE = "all-MiniLM-L6-v2"
DEFAULT_MODELS = [BASELINE, "all-mpnet-base-v2", "BAAI/bge-base-en-v1.5"]

models = sys.argv[1:] or DEFAULT_MODELS
if BASELINE not in models:
    models = [BASELINE] + models
assert 20 in KS, "KS tidak memuat 20; skrip ini memilih k dengan Recall@20."

data = load_data()
n = len(data.conv_ids)
ds_idx, val_idx = split_validation(n, VAL_FRAC, SEED)
relevants = relevant_sets(subset(data, val_idx))
print(f"Dialog: {n} | datastore: {len(ds_idx)} | query validasi: {len(val_idx)}")
print(f"Grid k: {GRID_K}")


def evaluate(emb):
    d = replace(data, emb=emb)
    ds, val = subset(d, ds_idx), subset(d, val_idx)
    best = None
    for k in GRID_K:  # GRID_K menaik: seri memilih k lebih kecil
        ranked = rank_nb(val.emb, ds, k)
        res = evaluate_rankings(ranked, relevants, ks=KS)
        r20 = res["recall"][20][0]
        if best is None or r20 > best["r20"]:
            best = {"k": k, "r20": r20, "res": res, "ranked": ranked}
    per_q = np.array([recall_at_k(r, rel, 20) for r, rel in zip(best["ranked"], relevants)])
    return best, per_q


def pm(res, metric, K):
    mean, se = res[metric][K]
    return f"{100 * mean:5.2f}+-{100 * se:4.2f}"


print("\nMengevaluasi embedding tersimpan (acuan)...")
base_best, base_pq = evaluate(data.emb)
print(
    f"Acuan: k={base_best['k']} | Recall@20 = {pm(base_best['res'], 'recall', 20)} "
    f"| Hit@20 = {pm(base_best['res'], 'hit', 20)}  (laporan: k=90, 26.28+-0.68 / 55.57+-1.14)"
)

rows = [
    {
        "model": "(embedding tersimpan)",
        "dim": data.emb.shape[1],
        "k": base_best["k"],
        "recall@1": pm(base_best["res"], "recall", 1),
        "recall@5": pm(base_best["res"], "recall", 5),
        "recall@20": pm(base_best["res"], "recall", 20),
        "hit@20": pm(base_best["res"], "hit", 20),
        "selisih_recall@20": "-",
        "z": "-",
        "detik_embedding": "-",
    }
]

for name in models:
    print(f"\n=== {name} ===")
    st = SentenceTransformer(name, device="cpu")
    t0 = time.time()
    emb = st.encode(
        list(data.contexts), batch_size=32, normalize_embeddings=True, show_progress_bar=True
    )
    emb = np.asarray(emb, dtype=data.emb.dtype)
    secs = time.time() - t0

    if name == BASELINE:
        if emb.shape != data.emb.shape:
            print(f"PERINGATAN: bentuk embedding ulang {emb.shape} != tersimpan {data.emb.shape}")
        else:
            print(f"Cek: selisih maks embedding ulang vs tersimpan = {np.abs(emb - data.emb).max():.2e}")
            print("     (kecil, mis. di bawah 1e-4: persiapan teks sama; besar: berbeda dari build_embeddings.py)")

    best, pq = evaluate(emb)
    diff = pq - base_pq
    d_mean = float(diff.mean())
    d_se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
    z = d_mean / d_se if d_se > 0 else float("nan")
    print(
        f"k terbaik={best['k']} | Recall@20={pm(best['res'], 'recall', 20)} "
        f"| selisih vs tersimpan={100 * d_mean:+.2f}+-{100 * d_se:.2f} poin (z={z:+.1f})"
    )
    np.save("emb_" + name.replace("/", "_") + ".npy", emb)
    rows.append(
        {
            "model": name,
            "dim": emb.shape[1],
            "k": best["k"],
            "recall@1": pm(best["res"], "recall", 1),
            "recall@5": pm(best["res"], "recall", 5),
            "recall@20": pm(best["res"], "recall", 20),
            "hit@20": pm(best["res"], "hit", 20),
            "selisih_recall@20": f"{100 * d_mean:+.2f}+-{100 * d_se:.2f}",
            "z": f"{z:+.1f}",
            "detik_embedding": f"{secs:.0f}",
        }
    )

df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print("\n" + df.to_string(index=False))
print("\nSatuan: persen (rata-rata+-SE). 'selisih' dan 'z' = Recall@20 berpasangan per dialog terhadap embedding tersimpan.")
print("|z| di bawah 2 dianggap noise. Hanya validasi; test tidak disentuh.")
df.to_csv("embedding_comparison_validation.csv", index=False)
print("Tersimpan: embedding_comparison_validation.csv (+ emb_<model>.npy per model)")