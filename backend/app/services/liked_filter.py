# backend/app/services/liked_filter.py
"""Varian K29: suara dari film yang TIDAK disukai pencarinya (liked=0) tidak dihitung.

nb.py tidak diubah. Modul ini membuat salinan NBData dengan daftar item yang sudah disaring.
Label liked berasal dari jawaban seeker di ReDial: 0 = tidak suka, 1 = suka, 2 = tidak disebut.
Hanya liked=0 yang dibuang. Percakapan tetap menjadi tetangga (keputusan K29).
"""

from dataclasses import replace
from pathlib import Path

import pandas as pd

from .nb import NBData

DISLIKED = 0


def load_liked_lookup(split, path="data/processed/pairs_liked.csv"):
    """Kamus {(conversation_id, movie_id): liked} untuk satu split."""
    df = pd.read_csv(
        Path(path),
        dtype={"conversation_id": str, "movie_id": str},
        keep_default_na=False,
    )
    df = df[df["split"] == split]
    return {
        (c, m): int(v)
        for c, m, v in zip(df["conversation_id"], df["movie_id"], df["liked"])
    }


def drop_disliked(data: NBData, lookup: dict):
    """Mengembalikan (NBData baru, statistik). Data asli tidak diubah.
    Item tanpa label tetap dipertahankan dan dihitung di statistik 'unlabeled'."""
    new_items = []
    removed = unlabeled = 0
    for cid, items in zip(data.conv_ids, data.items):
        kept = []
        for movie_id, title in items:
            label = lookup.get((cid, movie_id))
            if label is None:
                unlabeled += 1
                kept.append((movie_id, title))
            elif label == DISLIKED:
                removed += 1
            else:
                kept.append((movie_id, title))
        new_items.append(kept)
    stats = {
        "removed": removed,
        "unlabeled": unlabeled,
        "conversations_without_items": sum(1 for x in new_items if not x),
    }
    return replace(data, items=new_items), stats
