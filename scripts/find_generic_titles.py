# scripts/find_generic_titles.py
# Analisis TERPISAH: cari judul film yang berpotensi salah cocok karena sering muncul sebagai kata/frasa
# biasa (mis. "They", "Sad Movie"). Hanya data TRAIN; test tidak disentuh. Tidak mengubah aplikasi.
#
# Ide: di konteks ReDial, film yang disebut diganti "Judul (Tahun)" (K3). Kemunculan judul TANPA tahun
# di teks bebas berarti kemungkinan kata biasa. Judul yang sebagian besar muncul tanpa tahun = "umum".
# Judul yang di data memang tidak punya tahun tidak bisa dinilai dengan cara ini (dilewati).
#
# Cara pakai (dari folder cinematch, .venv aktif):
#   python scripts/find_generic_titles.py [pairs.csv] [K30_pengecualian_untuk_ditinjau.csv]
# Bawaan: data/processed/pairs.csv. Argumen kedua (opsional) = CSV 87 pasangan untuk dicocokkan.

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from backend.app.services.query_sentiment import (
    _YEAR_AFTER_RE,
    build_title_index,
    find_titles,
    normalize_text,
)

pairs_path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/pairs.csv"
review_path = sys.argv[2] if len(sys.argv) > 2 else None

df = pd.read_csv(pairs_path)
need = {"split", "conversation_id", "context", "movie_id", "movie_title"}
if not need <= set(df.columns):
    sys.exit(f"BERHENTI: kolom yang dibutuhkan {sorted(need)}; ditemukan {list(df.columns)}")
df = df[df["split"] == "train"]
print(f"Pasangan train: {len(df)} | percakapan train: {df['conversation_id'].nunique()}")

items = [list(zip(g["movie_id"].astype(str), g["movie_title"])) for _, g in df.groupby("conversation_id")]
index = build_title_index(items)
contexts = df.drop_duplicates("conversation_id")["context"].tolist()

with_year, bare = Counter(), Counter()
for ctx in contexts:
    text = normalize_text(ctx)
    for s, e, entry in find_titles(text, index):
        if not any(index.years.get(mid) for mid in entry["ids"]):
            continue  # judul tanpa tahun di data: tidak bisa dibedakan, dilewati
        (with_year if _YEAR_AFTER_RE.match(text[e:]) else bare)[entry["name"]] += 1

rows = []
for name in set(with_year) | set(bare):
    b, y = bare[name], with_year[name]
    rows.append({"title": name, "bare": b, "with_year": y, "bare_share": round(b / (b + y), 3)})
res = pd.DataFrame(rows).sort_values(["bare", "bare_share"], ascending=False)
res.to_csv("generic_title_candidates.csv", index=False)
print(f"Judul yang dinilai: {len(res)} | tersimpan: generic_title_candidates.csv")
print("\n30 judul dengan kemunculan tanpa tahun terbanyak:")
print(res.head(30).to_string(index=False))

if review_path:
    rv = pd.read_csv(review_path, encoding="utf-8-sig")
    print("Kolom di CSV tinjauan:", list(rv.columns))
    def pick(cands):
        for c in rv.columns:
            if c.lower() in cands:
                return c
        return None
    tcol = pick({"title", "judul", "movie_title", "judul_film"})
    lcol = pick({"label_ai_usulan", "label_ai", "label", "label_usulan"})
    ycol = "judul_ditulis_dengan_tahun"
    if not (tcol and lcol and ycol in rv.columns):
        sys.exit(f"BERHENTI: tidak bisa menebak kolom judul/label (judul={tcol}, label={lcol}). "
                 "Kirim daftar kolom di atas ke saya, jangan diubah sendiri.")
    rv = rv.rename(columns={tcol: "title", lcol: "label_AI_usulan"})
    rv["title"] = rv["title"].astype(str).str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True)
    rv = rv[~rv[ycol].astype(str).str.lower().isin(["true", "1", "ya"])]
    info = res.set_index("title")
    print(f"\n=== Cocokkan dengan {len(rv)} pasangan tanpa tahun di CSV tinjauan (label AI, bukan resmi) ===")
    table = []
    for min_bare in (3, 5, 10):
        for share in (0.5, 0.7):
            def flagged(t):
                return t in info.index and info.loc[t, "bare"] >= min_bare and info.loc[t, "bare_share"] >= share
            f = rv["title"].map(flagged)
            for lab, g in rv.groupby("label_AI_usulan"):
                table.append({"min_bare": min_bare, "min_share": share, "label": lab,
                              "n": len(g), "ditandai_umum": int(f[g.index].sum())})
    print(pd.DataFrame(table).pivot_table(index=["min_bare", "min_share"], columns="label",
                                          values="ditandai_umum", aggfunc="sum").to_string())
    print("\nBaca: 'SALAH KECUALIKAN' yang ditandai = benefit; 'BENAR (ditolak)' yang ditandai = kerugian.")
    print("Judul di CSV tinjauan yang tidak dinilai (tanpa tahun di data atau tidak muncul di train):",
          sorted(set(rv["title"]) - set(res["title"])))