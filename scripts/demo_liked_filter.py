# scripts/demo_liked_filter.py
"""Bandingkan rekomendasi SEBELUM dan SESUDAH menyaring film liked=0 (varian K29).
Hanya demo kualitatif pada beberapa query contoh. BUKAN evaluasi."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # agar 'backend.' bisa diimpor

from backend.app.services.liked_filter import drop_disliked, load_liked_lookup
from backend.app.services.nb import recommend
from backend.app.services.recommender import Recommender

K, N = 90, 10
QUERIES = [  # contoh query buatan sendiri
    "I like action movies like Black Panther",
    "I want a scary movie like The Conjuring",
    "I like funny comedies with Will Ferrell",
]

rec = Recommender()
filtered, stats = drop_disliked(rec.data, load_liked_lookup("train"))
print("Statistik penyaringan (train):", stats)

for q in QUERIES:
    emb = rec.encode(q)
    _, before = recommend(emb, rec.data, k=K, n=N)
    _, after = recommend(emb, filtered, k=K, n=N)
    ids_before = [r.movie_id for r in before]
    ids_after = [r.movie_id for r in after]
    print(f"\n=== {q} (k={K}) ===")
    print(f"{'#':>2}  {'SEBELUM (suara)':<44} SESUDAH (suara)")
    for i in range(N):
        b = f"{before[i].title[:34]} ({before[i].votes})" if i < len(before) else ""
        a = f"{after[i].title[:34]} ({after[i].votes})" if i < len(after) else ""
        print(f"{i + 1:>2}  {b:<44} {a}")
    print("Film top-10 yang berubah:", len(set(ids_before) ^ set(ids_after)) // 2)
