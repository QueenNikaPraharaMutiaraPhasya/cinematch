# scripts/compare_k30_strip.py
# Analisis TERPISAH (bukan evaluasi resmi): apakah membuang klausa yang menolak film dari teks query
# (sebelum di-embed) mengubah ranking, dibanding hanya menyaring film dari hasil akhir.
# Hanya split VALIDASI (train 80/20, seed 42). Test tidak disentuh. Tidak menimpa docs/evaluation_*.
# Klausa yang dibuang = kolom "clause" di CSV gold untuk baris yang ditandai negatif oleh sistem.
#
# Cara pakai (dari folder cinematch, .venv aktif):
#   python scripts/compare_k30_strip.py "<path ke redial_k30_gold_validation.csv>"

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from backend.app.services.evaluation import (
    KS,
    SEED,
    VAL_FRAC,
    evaluate_rankings,
    rank_nb,
    relevant_sets,
    split_validation,
    subset,
)
from backend.app.services.nb import load_data
from backend.app.services.recommender import MODEL_NAME

K_NB = 90
N_CAND = 60
MAXK = max(KS)
MIN_WORDS_LEFT = 3  # bila sisa teks < 3 kata setelah klausa dibuang, pakai teks asli

if len(sys.argv) < 2:
    sys.exit('Cara pakai: python scripts/compare_k30_strip.py "<path ke redial_k30_gold_validation.csv>"')


def norm(t):
    return " ".join((t or "").split()).replace("\u2019", "'")


def remove_clause(ctx, clause):
    """Buang klausa dari konteks (huruf besar-kecil diabaikan). None bila tidak ditemukan."""
    c, cl = norm(ctx), norm(clause)
    pos = c.lower().find(cl.lower())
    if pos < 0:
        return None
    return norm(c[:pos] + " " + c[pos + len(cl):])


gold = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
gold["conv"] = gold["conversation_id"].astype(str)
gold["mid"] = gold["movie_id"].astype(str)

data = load_data()
ds_idx, val_idx = split_validation(len(data.conv_ids), VAL_FRAC, SEED)
datastore = subset(data, ds_idx)
val = subset(data, val_idx)
relevants = relevant_sets(val)
val_conv = [str(c) for c in val.conv_ids]
idx_of = {c: i for i, c in enumerate(val_conv)}
missing = set(gold["conv"]) - set(val_conv)
print(f"Query validasi: {len(val_idx)} | percakapan gold tidak ada di validasi: {len(missing)}")
if missing:
    sys.exit("BERHENTI: split validasi tidak cocok dengan CSV gold. Kirim keluaran ini ke chat.")

rankings = rank_nb(val.emb, datastore, K_NB, n=N_CAND)
base_top = [[str(m) for m in r[:MAXK]] for r in rankings]
liked_of = dict(zip(zip(gold["conv"], gold["mid"]), gold["liked"]))

model = SentenceTransformer(MODEL_NAME, device="cpu")

SYSTEMS = {
    "ABSA": gold[gold["absa_label"] == "NEGATIVE"],
    "Ideal (liked=0)": gold[gold["gold_negative"] == 1],
}

summary, detail = [], []


def metrics(name, ranked, excl):
    res = evaluate_rankings(ranked, relevants, ks=KS)
    ranked_str = [[str(x) for x in r] for r in ranked]
    neg_still = sum(1 for (c, m), lab in liked_of.items() if lab == 0 and m in ranked_str[idx_of[c]])
    row = {"kondisi": name, "ditolak_masih_muncul": neg_still}
    for K in KS:
        row[f"recall@{K}"] = round(100 * res["recall"][K][0], 3)
        row[f"hit@{K}"] = round(100 * res["hit"][K][0], 3)
    return row, ranked_str


def filt(rk, excl):
    return [[m for m in r if str(m) not in excl.get(c, set())][:MAXK] for c, r in zip(val_conv, rk)]


base_row, _ = metrics("Tanpa pengecualian", [r[:MAXK] for r in rankings], {})
summary.append(base_row)

for sysname, df in SYSTEMS.items():
    excl, clauses = {}, {}
    for c, m, cl in zip(df["conv"], df["mid"], df["clause"]):
        excl.setdefault(c, set()).add(m)
        clauses.setdefault(c, [])
        if cl not in clauses[c]:
            clauses[c].append(cl)

    rows, texts, originals, not_found, too_short = [], [], [], 0, 0
    for c, cls in clauses.items():
        i = idx_of[c]
        new = val.contexts[i]
        ok = False
        for cl in cls:
            r = remove_clause(new, cl)
            if r is None:
                not_found += 1
            else:
                new, ok = r, True
        if not ok:
            continue
        if len(new.split()) < MIN_WORDS_LEFT:
            too_short += 1
            continue
        rows.append(i)
        texts.append(new)
        originals.append(val.contexts[i])

    if rows:
        chk = model.encode(originals, normalize_embeddings=True, convert_to_numpy=True)
        cos = (chk * val.emb[rows]).sum(axis=1)
        print(f"[{sysname}] cek embedding: kemiripan embedding ulang vs tersimpan, min {cos.min():.4f}")
        if cos.min() < 0.99:
            sys.exit("BERHENTI: embedding ulang konteks tidak sama dengan embedding tersimpan; teks konteks berbeda dari yang di-embed. Kirim keluaran ini ke chat.")
        new_emb = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        new_rank = rank_nb(np.asarray(new_emb, dtype=val.emb.dtype), datastore, K_NB, n=N_CAND)
        stripped = list(rankings)
        for j, i in enumerate(rows):
            stripped[i] = new_rank[j]
    else:
        stripped = list(rankings)

    print(f"[{sysname}] percakapan dengan klausa: {len(clauses)} | query diubah: {len(rows)} | "
          f"klausa tidak ditemukan di konteks: {not_found} | terlalu pendek, teks asli dipakai: {too_short}")

    only_filter = filt(rankings, excl)
    with_strip = filt(stripped, excl)
    r1, _ = metrics(f"{sysname}: hanya saring", only_filter, excl)
    r2, s2 = metrics(f"{sysname}: saring + buang klausa dari query", with_strip, excl)
    f_str = [[str(x) for x in r] for r in only_filter]
    r2["query_beda_dari_hanya_saring"] = sum(1 for a, b in zip(f_str, s2) if a != b)
    summary += [r1, r2]
    for i in rows:
        a, b = f_str[i], s2[i]
        detail.append({"sistem": sysname, "conversation_id": val_conv[i],
                       "klausa_dibuang": " | ".join(clauses[val_conv[i]]),
                       "film_top20_berubah": len(set(a) ^ set(b)) // 2,
                       "top5_hanya_saring": " ".join(a[:5]), "top5_dengan_buang_klausa": " ".join(b[:5])})

df_out = pd.DataFrame(summary)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print()
print(df_out.to_string(index=False))
print("\nCatatan: hanya film berlabel di CSV gold yang dihitung; jumlah query terdampak sangat kecil, jadi selisih Recall tidak dapat disimpulkan.")
df_out.to_csv("k30_strip_summary.csv", index=False)
pd.DataFrame(detail).to_csv("k30_strip_detail.csv", index=False)
print("Tersimpan: k30_strip_summary.csv, k30_strip_detail.csv")