# scripts/export_generic_titles.py
# Ubah generic_title_candidates.csv menjadi backend/app/generic_titles.txt (dibaca saat server start).
# Pakai: python scripts/export_generic_titles.py [candidates.csv] [output.txt]
# Aturan: bare >= 3 dan bare_share >= 0.7 (dipilih di data train; dicek: 0 dari 26 negatif gold validasi hilang),
# dikurangi daftar VETO (judul yang jelas disengaja disebut pengguna).
import sys

import pandas as pd

MIN_BARE, MIN_SHARE = 3, 0.7
VETO = {"the lord of the rings", "the hobbit"}  # keputusan manual, bukan hasil pengukuran

src = sys.argv[1] if len(sys.argv) > 1 else "generic_title_candidates.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "backend/app/generic_titles.txt"

g = pd.read_csv(src)
g = g[(g.bare >= MIN_BARE) & (g.bare_share >= MIN_SHARE)]
g = g[~g.title.str.lower().isin(VETO)].sort_values("title")
with open(out, "w", encoding="utf-8", newline="\n") as f:
    f.write(f"# Judul umum: dilewati K30 bila ditulis tanpa tahun. Dibuat oleh scripts/export_generic_titles.py\n")
    f.write(f"# Aturan: bare>={MIN_BARE}, bare_share>={MIN_SHARE} di data train; veto: {sorted(VETO)}\n")
    for t in g.title:
        f.write(t + "\n")
print(f"{len(g)} judul ditulis ke {out}")
