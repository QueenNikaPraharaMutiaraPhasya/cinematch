# backend/app/services/dislike_metric.py
"""Metrik tambahan: seberapa sering daftar rekomendasi memuat film yang DITOLAK pencarinya.

Untuk tiap query (dialog), D = film saran di dialog itu yang berlabel liked=0 (jawaban seeker).
Hanya query dengan D tidak kosong yang dihitung. Metrik ini BUKAN metrik paper NBCRS dan harus
dibaca bersama Recall (daftar kosong akan bernilai 0 di sini).
D harus dihitung dari data TANPA penyaringan K29 (target tidak boleh ikut disaring).
"""

from .evaluation import KS, mean_se


def disliked_sets(data, lookup):
    """Himpunan film liked=0 per percakapan di `data` (data asli, bukan yang sudah disaring)."""
    return [
        {movie_id for movie_id, _ in items if lookup.get((cid, movie_id)) == 0}
        for cid, items in zip(data.conv_ids, data.items)
    ]


def dislike_hit_at_k(ranked, disliked, k):
    """1.0 jika Top-K memuat minimal satu film yang ditolak pencarinya, selain itu 0.0."""
    if k < 1:
        raise ValueError("k harus >= 1")
    if not disliked:
        raise ValueError("Himpunan film ditolak kosong")
    return 1.0 if set(ranked[:k]) & set(disliked) else 0.0


def dislike_share_at_k(ranked, disliked, k):
    """Banyak film ditolak di Top-K dibagi K (dibagi K walau daftar lebih pendek)."""
    if k < 1:
        raise ValueError("k harus >= 1")
    if not disliked:
        raise ValueError("Himpunan film ditolak kosong")
    return len(set(ranked[:k]) & set(disliked)) / k


def evaluate_dislike(rankings, disliked, ks=KS):
    """Rata-rata dan standard error di atas query yang punya film ditolak."""
    if len(rankings) != len(disliked):
        raise ValueError("Jumlah peringkat dan himpunan ditolak berbeda")
    pairs = [(r, d) for r, d in zip(rankings, disliked) if d]
    if not pairs:
        raise ValueError("Tidak ada query dengan film ditolak")
    out = {"n_queries": len(pairs), "hit": {}, "share": {}}
    for k in ks:
        out["hit"][k] = mean_se(dislike_hit_at_k(r, d, k) for r, d in pairs)
        out["share"][k] = mean_se(dislike_share_at_k(r, d, k) for r, d in pairs)
    return out


def paired_hit_difference(base_rankings, var_rankings, disliked, k):
    """Selisih berpasangan hit@k (varian - asli) per query: (rata-rata, SE, lebih dari 2 SE?)."""
    diffs = [
        dislike_hit_at_k(v, d, k) - dislike_hit_at_k(b, d, k)
        for b, v, d in zip(base_rankings, var_rankings, disliked)
        if d
    ]
    if not diffs:
        raise ValueError("Tidak ada query dengan film ditolak")
    mean, se = mean_se(diffs)
    return mean, se, abs(mean) > 2 * se
