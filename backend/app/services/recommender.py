
# backend/app/services/recommender.py
"""Pembungkus NB untuk query teks bebas. Model embedding dimuat sekali."""

import warnings
from dataclasses import dataclass, field

import numpy as np
from sentence_transformers import SentenceTransformer

from .liked_filter import drop_disliked, load_liked_lookup
from .nb import (
    NBData,
    build_movie_rows_index,
    rows_supporting_movies,
    load_data,
    recommend,
)
from .context_filter import rows_mentioning_movies
from .query_sentiment import build_title_index

MODEL_NAME = "all-MiniLM-L6-v2"


@dataclass
class RecommendationResult:
    status: str
    query: str
    k: int
    n: int
    top_similarity: float | None = None
    neighbors: list = field(default_factory=list)
    recommendations: list = field(default_factory=list)
    message: str = ""


class Recommender:
    def __init__(
        self,
        data: NBData | None = None,
        model=None,
        filter_disliked: bool | None = None,
    ):
        load_own = data is None
        self.data = data if data is not None else load_data("train")

        if filter_disliked is None:
            filter_disliked = load_own

        self.filter_stats = None

        if filter_disliked:
            try:
                self.data, self.filter_stats = drop_disliked(
                    self.data,
                    load_liked_lookup("train"),
                )
            except FileNotFoundError:
                warnings.warn(
                    "data/processed/pairs_liked.csv tidak ditemukan; "
                    "penyaringan K29 TIDAK aktif. "
                    "Jalankan: python scripts/add_liked.py",
                    RuntimeWarning,
                )

        self.model = (
            model
            if model is not None
            else SentenceTransformer(MODEL_NAME, device="cpu")
        )

        self._title_index = None
        self._movie_rows_index = None

    @property
    def title_index(self):
        """Indeks judul film dari data aktif."""
        if self._title_index is None:
            self._title_index = build_title_index(self.data.items)
        return self._title_index

    @property
    def movie_rows_index(self):
        """Indeks percakapan pendukung setiap film."""
        if self._movie_rows_index is None:
            self._movie_rows_index = build_movie_rows_index(self.data)
        return self._movie_rows_index

    def encode(self, text: str) -> np.ndarray:
        emb = self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return emb.astype(np.float32)

    def recommend_text(
        self,
        query,
        k=10,
        n=10,
        excluded_movie_ids=None,
        liked_movie_ids=None,
    ) -> RecommendationResult:
        if k < 1 or n < 1:
            raise ValueError("k dan n harus >= 1")

        if not isinstance(query, str) or not query.strip():
            return RecommendationResult(
                status="empty_query",
                query="",
                k=k,
                n=n,
                message=(
                    "Query kosong. Tulis preferensi film Anda "
                    "dalam bahasa Inggris."
                ),
            )

        clean = " ".join(query.split())

        excluded = {
            str(movie_id)
            for movie_id in (excluded_movie_ids or [])
        }

        liked = {
            str(movie_id)
            for movie_id in (liked_movie_ids or [])
        }

        # Don't Like selalu lebih tinggi daripada Like pada request ini.
        liked -= excluded

        # Semua percakapan yang mendukung film Don't Like dibuang.
        excluded_rows = rows_supporting_movies(
            excluded,
            self.movie_rows_index,
        )
        # Juga percakapan yang hanya MENYEBUT film itu di teksnya.
        if excluded:
            excluded_rows |= rows_mentioning_movies(
                excluded,
                self.title_index,
                self.data.contexts,
            )

        # Semua percakapan yang mendukung film Like diprioritaskan.
        priority_rows = rows_supporting_movies(
            liked,
            self.movie_rows_index,
        )

        neighbors, recs = recommend(
            self.encode(clean),
            self.data,
            k=k,
            n=n,
            exclude_rows=excluded_rows,
            prioritize_rows=priority_rows,
        )

        # Lapisan pengaman: film Don't Like tidak boleh direkomendasikan.
        if excluded:
            recs = [
                recommendation
                for recommendation in recs
                if recommendation.movie_id not in excluded
            ][:n]

        if excluded_rows and not neighbors:
            return RecommendationResult(
                status="no_valid_neighbors",
                query=clean,
                k=0,
                n=n,
                top_similarity=None,
                neighbors=[],
                recommendations=[],
                message=(
                    "Tidak ada percakapan tetangga yang valid setelah "
                    "percakapan pendukung film yang dihindari "
                    "dikecualikan."
                ),
            )

        return RecommendationResult(
            status="ok",
            query=clean,
            k=len(neighbors) if (excluded or liked) else k,
            n=n,
            top_similarity=(
                neighbors[0].similarity if neighbors else None
            ),
            neighbors=neighbors,
            recommendations=recs,
        )
