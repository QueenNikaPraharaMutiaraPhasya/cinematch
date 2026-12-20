# scripts/compare_k30_ranking.py
# Analisis TERPISAH (bukan evaluasi resmi): dampak pengecualian K30 pada ranking.
# Hanya split VALIDASI (train 80/20, seed 42). Test tidak disentuh.
# Tidak menimpa docs/evaluation_*; keluaran ditulis ke folder kerja saat ini.
#
# Cara pakai (dari folder cinematch, .venv aktif):
#   python scripts/compare_k30_ranking.py "<path ke redial_k30_gold_validation.csv>"

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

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

K_NB = 90  # sama dengan DEFAULT_K aplikasi
N_CAND = 60  # kandidat awal sebelum disaring (aplikasi juga meminta kandidat tambahan)
CARDIFF_THRESHOLD = 0.70  # ambang produksi saat ini
MAXK = max(KS)

if len(sys.argv) < 2:
    sys.exit('Cara pakai: python scripts/compare_k30_ranking.py "<path ke redial_k30_gold_validation.csv>"')

gold = pd.read_csv(sys.argv[1])
gold["conv"] = gold["conversation_id"].astype(str)
gold["mid"] = gold["movie_id"].astype(str)

# ---------- siapkan data persis seperti protokol validasi ----------
data = load_data()
ds_idx, val_idx = split_validation(len(data.conv_ids), VAL_FRAC, SEED)
datastore = subset(data, ds_idx)
val = subset(data, val_idx)
relevants = relevant_sets(val)
val_conv = [str(c) for c in val.conv_ids]
idx_of = {c: i for i, c in enumerate(val_conv)}

print(f"Total percakapan: {len(data.conv_ids)} | datastore: {len(ds_idx)} | query validasi: {len(val_idx)}")
missing = set(gold["conv"]) - set(val_conv)
print(f"Percakapan di CSV gold: {gold['conv'].nunique()} | tidak ada di validasi: {len(missing)}")
if missing:
    sys.exit("BERHENTI: split validasi tidak cocok dengan CSV gold. Kirim keluaran ini ke chat.")

# ---------- ranking dasar (tanpa pengecualian) ----------
rankings = rank_nb(val.emb, datastore, K_NB, n=N_CAND)
check = rank_nb(val.emb, datastore, K_NB, n=MAXK)
same = sum(
    1
    for a, b in zip(rankings, check)
    if [str(x) for x in a[:MAXK]] == [str(x) for x in b[:MAXK]]
)
print(f"Cek: Top-{MAXK} dari n={N_CAND} sama dengan n={MAXK} pada {same}/{len(rankings)} query")

base_top = [[str(m) for m in r[:MAXK]] for r in rankings]
rel_str = [{str(m) for m in s} for s in relevants]
liked_of = dict(zip(zip(gold["conv"], gold["mid"]), gold["liked"]))


def excl_map(df):
    out = {}
    for c, m in zip(df["conv"], df["mid"]):
        out.setdefault(c, set()).add(m)
    return out


neg_cardiff = gold[(gold["cardiff_label"] == "NEGATIVE") & (gold["cardiff_score"] >= CARDIFF_THRESHOLD)]
neg_absa = gold[gold["absa_label"] == "NEGATIVE"]
neg_gold = gold[gold["gold_negative"] == 1]

SYSTEMS = {
    "Tanpa pengecualian": {},
    "Cardiff + ambang 0,70": excl_map(neg_cardiff),
    "DeBERTa ABSA": excl_map(neg_absa),
    "Ideal (liked=0)": excl_map(neg_gold),
}


def apply(excl):
    out = []
    for conv, ranked in zip(val_conv, rankings):
        bad = excl.get(conv, set())
        out.append([m for m in ranked if str(m) not in bad][:MAXK])
    return out


summary, detail = [], []
for name, excl in SYSTEMS.items():
    ranked = apply(excl)
    res = evaluate_rankings(ranked, relevants, ks=KS)
    ranked_str = [[str(x) for x in r] for r in ranked]
    changed = sum(1 for a, b in zip(base_top, ranked_str) if a != b)

    removed = removed_liked = removed_neg = removed_rel = 0
    for conv, mids in excl.items():
        i = idx_of[conv]
        for m in mids:
            if m in base_top[i]:
                removed += 1
                lab = liked_of.get((conv, m))
                if lab == 1:
                    removed_liked += 1
                elif lab == 0:
                    removed_neg += 1
                if m in rel_str[i]:
                    removed_rel += 1
                detail.append(
                    {
                        "sistem": name,
                        "conversation_id": conv,
                        "movie_id": m,
                        "liked": lab,
                        "ada_di_relevan": m in rel_str[i],
                    }
                )

    # film berlabel liked=0 yang MASIH tampil di Top-MAXK setelah pengecualian
    neg_still = sum(
        1
        for (conv, m), lab in liked_of.items()
        if lab == 0 and m in ranked_str[idx_of[conv]]
    )

    row = {"kondisi": name, "query_berubah": changed, "tersaring_dari_top": removed,
           "disukai_tersaring": removed_liked, "ditolak_tersaring": removed_neg,
           "relevan_tersaring": removed_rel, "ditolak_masih_muncul": neg_still}
    for K in KS:
        row[f"recall@{K}"] = round(100 * res["recall"][K][0], 3)
        row[f"hit@{K}"] = round(100 * res["hit"][K][0], 3)
    summary.append(row)

df = pd.DataFrame(summary)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print()
print(df.to_string(index=False))
print()
print("Catatan: hanya film berlabel liked=0/1 di CSV gold yang dikecualikan; liked=2 dan film tanpa label tidak ikut.")
print("'disukai_tersaring' = film liked=1 yang hilang dari Top (kerugian); 'ditolak_tersaring' = liked=0 yang hilang (manfaat).")
print("'relevan_tersaring' = film yang juga ada di jawaban benar dialog itu (langsung menurunkan Recall).")

df.to_csv("k30_ranking_summary.csv", index=False)
pd.DataFrame(detail).to_csv("k30_ranking_detail.csv", index=False)
print("\nTersimpan: k30_ranking_summary.csv, k30_ranking_detail.csv")