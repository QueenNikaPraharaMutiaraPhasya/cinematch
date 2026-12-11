# backend/app/services/recommender.py
"""Pembungkus NB untuk query teks bebas. Model embedding dimuat sekali.

K29: pada mode aplikasi (data dimuat sendiri dari data train), suara dari film yang tidak disukai
pencarinya (liked=0) tidak dihitung. Lihat docs/decisions.md (K29).

K30 (per sesi): `recommend_text` menerima `excluded_movie_ids`, yaitu film yang dihindari pada sesi
percakapan ini. Bawaannya kosong, sehingga perilaku lama dan evaluasi resmi tidak berubah.
`title_index` adalah indeks judul untuk mengenali film yang disebut di query (query_sentiment.py).
"""

import warnings
from dataclasses import dataclass, field

import numpy as np
from sentence_transformers import SentenceTransformer

from .liked_filter import drop_disliked, load_liked_lookup
from .nb import NBData, load_data, recommend
from .query_sentiment import build_title_index

MODEL_NAME = "all-MiniLM-L6-v2"


@dataclass
class RecommendationResult:
    status: str                      # "ok" atau "empty_query"
    query: str
    k: int
    n: int
    top_similarity: float | None = None
    neighbors: list = field(default_factory=list)
    recommendations: list = field(default_factory=list)
    message: str = ""


class Recommender:
    def __init__(self, data: NBData | None = None, model=None, filter_disliked: bool | None = None):
        """filter_disliked (K29): True = suara film liked=0 tidak dihitung; False = NB asli.
        None (bawaan) = aktif hanya bila data dimuat sendiri di sini (mode aplikasi);
        jika data diberikan dari luar (misalnya tes), tidak disaring kecuali diminta."""
        load_own = data is None
        self.data = data if data is not None else load_data("train")
        if filter_disliked is None:
            filter_disliked = load_own
        self.filter_stats = None
        if filter_disliked:
            try:
                self.data, self.filter_stats = drop_disliked(self.data, load_liked_lookup("train"))
            except FileNotFoundError:
                warnings.warn(
                    "data/processed/pairs_liked.csv tidak ditemukan; penyaringan K29 TIDAK aktif. "
                    "Jalankan: python scripts/add_liked.py",
                    RuntimeWarning,
                )
        self.model = (
            model if model is not None
            else SentenceTransformer(MODEL_NAME, device="cpu")
        )
        self._title_index = None

    @property
    def title_index(self):
        """Indeks judul film untuk K30; dibangun sekali (saat pertama dipakai) dari data aktif,
        yaitu data yang sudah melewati penyaringan K29."""
        if self._title_index is None:
            self._title_index = build_title_index(self.data.items)
        return self._title_index

    def encode(self, text: str) -> np.ndarray:
        emb = self.model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
        return emb.astype(np.float32)

    def recommend_text(self, query, k=10, n=10, excluded_movie_ids=None) -> RecommendationResult:
        if k < 1 or n < 1:
            raise ValueError("k dan n harus >= 1")
        if not isinstance(query, str) or not query.strip():
            return RecommendationResult(
                status="empty_query",
                query="",
                k=k,
                n=n,
                message="Query kosong. Tulis preferensi film Anda dalam bahasa Inggris.",
            )
        clean = " ".join(query.split())  # K10: hanya merapikan spasi
        excluded = {str(m) for m in (excluded_movie_ids or [])}
        # K30: minta n + jumlah_dikecualikan hasil, buang yang dikecualikan, potong ke n.
        # Dengan daftar kosong, ini identik dengan perilaku lama.
        neighbors, recs = recommend(self.encode(clean), self.data, k=k, n=n + len(excluded))
        if excluded:
            recs = [r for r in recs if r.movie_id not in excluded][:n]
        return RecommendationResult(
            status="ok",
            query=clean,
            k=k,
            n=n,
            top_similarity=neighbors[0].similarity,
            neighbors=neighbors,
            recommendations=recs,
        )
