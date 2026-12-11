# scripts/diagnose_diversity.py
# Tujuan: memeriksa mengapa rekomendasi terasa "itu-itu saja".
# Bagian 1 memakai HANYA data validasi (80/20, seed 42); data test tidak disentuh.
# Hasil: docs/diagnose_diversity_report.txt

import sys
from collections import Counter
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(errors="replace")

from backend.app.services.evaluation import (
    evaluate_rankings,
    popularity_ranking,
    rank_nb,
    relevant_sets,
    split_validation,
    subset,
)
from backend.app.services.nb import load_data
from backend.app.services.recommender import Recommender

REPORT_PATH = Path("docs/diagnose_diversity_report.txt")
K_LIST = (5, 10, 30, 90)
QUERIES = [  # ILUSTRASI; ubah sesuai kebutuhan
    "I want a psychological thriller with a plot twist",
    "something like Inception",
    "a feel-good romantic comedy for a rainy evening",
    "I am looking for a funny movie for a family night",
    "a scary horror movie like The Conjuring",
    "I love sci-fi movies about space travel",
    "a classic war movie based on a true story",
    "an animated movie for kids with great music",
]
lines = []


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    lines.append(text)


train = load_data("train")
title_of = {mid: t for items in train.items for mid, t in items}
store_idx, val_idx = split_validation(len(train.conv_ids))
store, val = subset(train, store_idx), subset(train, val_idx)
val_rel = relevant_sets(val)
pop10 = popularity_ranking(store, n=10)

log(f"Validasi: {len(val.conv_ids)} query | datastore sementara: {len(store.conv_ids)} percakapan")
log("Popularitas top-10 (datastore sementara):", [title_of[m] for m in pop10])

log("\n=== 1. KEBERAGAMAN PER k (data validasi) ===")
details = {}
for k in K_LIST:
    rankings = rank_nb(val.emb, store, k=k, n=20)
    res = evaluate_rankings(rankings, val_rel, ks=(5, 20))
    firsts = Counter(r[0] for r in rankings if r)
    total = sum(firsts.values())
    top1_share = firsts.most_common(1)[0][1] / total
    top5_share = sum(n for _, n in firsts.most_common(5)) / total
    overlap = mean(len(set(r[:10]) & set(pop10)) / 10 for r in rankings)
    distinct10 = len({m for r in rankings for m in r[:10]})
    details[k] = (firsts, total)
    log(
        f"k={k}: Recall@5={100 * res['recall'][5][0]:.2f}% | Recall@20={100 * res['recall'][20][0]:.2f}%"
        f" | film top-1 unik={len(firsts)} dari {total} query"
        f" | porsi film top-1 terbanyak={100 * top1_share:.1f}%"
        f" | porsi 5 film top-1 terbanyak={100 * top5_share:.1f}%"
        f" | irisan rata-rata dengan top-10 populer={100 * overlap:.1f}%"
        f" | film unik di semua top-10={distinct10}"
    )

for k in (10, 90):
    firsts, total = details[k]
    log(f"\n10 film top-1 terbanyak pada k={k}:")
    for mid, n in firsts.most_common(10):
        log(f"  {title_of[mid]}: {100 * n / total:.1f}%")

log("\n=== 2. QUERY CONTOH (ILUSTRASI) ===")
log("Tanda * = film termasuk 10 film paling populer di datastore penuh. Angka dalam kurung = suara.")
pop10_full = set(popularity_ranking(train, n=10))
rec = Recommender(data=train)
for q in QUERIES:
    log(f"\nQuery: {q!r}")
    for k in (10, 90):
        res = rec.recommend_text(q, k=k, n=5)
        items = "; ".join(
            f"{r.title}{'*' if r.movie_id in pop10_full else ''} ({r.votes})"
            for r in res.recommendations
        )
        log(f"  k={k}: top_similarity={res.top_similarity:.3f} | {items}")

REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
print("\nSelesai. Laporan:", REPORT_PATH)