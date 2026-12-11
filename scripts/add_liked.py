# scripts/add_liked.py
"""Tambahkan kolom 'liked' (jawaban seeker) ke pasangan yang dipakai. pairs.csv TIDAK diubah."""
import json
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw/redial")
PAIRS = Path("data/processed/pairs.csv")
OUT = Path("data/processed/pairs_liked.csv")
REPORT = Path("docs/liked_pairs_report.txt")
KEY = ["split", "conversation_id", "movie_id"]
lines = []


def log(*a):
    text = " ".join(str(x) for x in a)
    print(text)
    lines.append(text)


def load(name):
    with (RAW_DIR / name).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def qdict(row, key):
    q = row.get(key)
    return q if isinstance(q, dict) else {}


def suggested(row, key):
    return {m for m, lab in qdict(row, key).items()
            if isinstance(lab, dict) and lab.get("suggested") == 1}


rows = []
for split, name in (("train", "train_data.jsonl"), ("test", "test_data.jsonl")):
    for r in load(name):
        cid = str(r.get("conversationId"))
        init = qdict(r, "initiatorQuestions")
        agreed = suggested(r, "initiatorQuestions") & suggested(r, "respondentQuestions")
        for mid in agreed:
            lab = init.get(mid)
            rows.append({
                "split": split, "conversation_id": cid, "movie_id": mid,
                "liked": lab.get("liked") if isinstance(lab, dict) else None,
            })
lookup = pd.DataFrame(rows)
log("Baris label dari data mentah:", len(lookup))
log("Duplikat kunci di label:", int(lookup.duplicated(subset=KEY).sum()))

pairs = pd.read_csv(PAIRS, dtype={"conversation_id": str, "movie_id": str}, encoding="utf-8")
merged = pairs.merge(lookup, on=KEY, how="left", validate="one_to_one")

missing = int(merged["liked"].isna().sum())
log("Pasangan di pairs.csv:", len(pairs))
log("Pasangan tanpa label liked:", missing)
merged["liked"] = merged["liked"].fillna(-1).astype(int)

for split in ("train", "test"):
    sub = merged[merged["split"] == split]
    log(f"\n=== {split.upper()} (pasangan yang dipakai) ===")
    log("Jumlah pasangan:", len(sub))
    for v, n in sub["liked"].value_counts().sort_index().items():
        log(f"  liked = {v}: {n} ({100 * n / len(sub):.1f}%)")
    per_dialog = sub.groupby("conversation_id")["liked"].apply(lambda s: (s == 0).any())
    log("Dialog dengan minimal 1 film liked=0:", int(per_dialog.sum()), "dari", len(per_dialog))

merged.to_csv(OUT, index=False, encoding="utf-8")
REPORT.write_text("\n".join(lines), encoding="utf-8")
print("\nSelesai. Tabel di", OUT, "| laporan di", REPORT)