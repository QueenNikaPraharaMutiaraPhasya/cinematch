# scripts/check_generic_on_gold.py
# Ukur KERUGIAN aturan "judul umum": dari mention gold validasi, berapa yang judulnya masuk daftar
# umum DAN ditulis tanpa tahun (berarti akan dilewati). Fokus: apakah negatif sungguhan ikut hilang.
# Pakai: python scripts/check_generic_on_gold.py [gold.csv] [generic_title_candidates.csv] [min_bare] [min_share]
import re
import sys

import pandas as pd

gold_p = sys.argv[1] if len(sys.argv) > 1 else "redial_k30_gold_validation.csv"
gen_p = sys.argv[2] if len(sys.argv) > 2 else "generic_title_candidates.csv"
min_bare = int(sys.argv[3]) if len(sys.argv) > 3 else 3
min_share = float(sys.argv[4]) if len(sys.argv) > 4 else 0.7

d = pd.read_csv(gold_p, encoding="utf-8-sig")
g = pd.read_csv(gen_p)
generic = {t.lower() for t in g[(g.bare >= min_bare) & (g.bare_share >= min_share)].title}
print(f"Judul umum (min_bare={min_bare}, min_share={min_share}): {len(generic)}")

d["name"] = d["title"].astype(str).str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True).str.strip()
d["neg"] = d["gold_negative"].astype(str).str.lower().eq("true")

def bare_hit(row):
    if row["name"].lower() not in generic:
        return False
    # cari judul di klausa; "bare" jika ada kemunculan yang TIDAK diikuti (tahun)
    for m in re.finditer(re.escape(row["name"]), str(row["clause"]), flags=re.I):
        if not re.match(r"\s*\(\d{4}\)", str(row["clause"])[m.end():]):
            return True
    return False

d["skipped"] = d.apply(bare_hit, axis=1)
print(f"Mention gold: {len(d)} | negatif: {int(d.neg.sum())}")
print(f"Mention yang akan dilewati: {int(d.skipped.sum())} | di antaranya negatif: {int((d.skipped & d.neg).sum())}")
lost = d[d.skipped & d.neg]
print("\nNegatif yang HILANG:")
print(lost[["title", "clause"]].to_string(index=False) if len(lost) else "(tidak ada)")
print("\nContoh 15 mention non-negatif yang dilewati (tidak berbahaya, hanya untuk dilihat):")
print(d[d.skipped & ~d.neg][["title", "clause"]].head(15).to_string(index=False))