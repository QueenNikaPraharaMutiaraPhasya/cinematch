# backend/app/main.py
"""API CineMatch (prototype implementasi konsep NBCRS).
Jalankan dari folder proyek (cinematch):  python -m uvicorn backend.app.main:app --port 8000"""

import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    ExcludedMovieOut,
    NeighborOut,
    RecommendationOut,
    RecommendRequest,
    RecommendResponse,
    SentimentRequest,
    SentimentResponse,
    SupporterOut,
)
from .services import absa, sentiment
from .services.query_sentiment import detect_with_fallback, flagged_ids, group_excluded
from .services.recommender import MODEL_NAME, Recommender

logger = logging.getLogger("cinematch")

MAX_SUPPORTERS = 5  # pendukung teratas yang ditampilkan per rekomendasi


def _warmup_absa() -> None:
    """Muat model ABSA di latar belakang supaya /recommend pertama tidak menunggu ~20 detik.
    Gagal muat hanya dicatat; /recommend tetap jatuh ke Cardiff (lihat detect_with_fallback)."""
    try:
        absa.warmup()
    except Exception:
        logger.warning("ABSA warmup gagal; K30 memakai Cardiff per klausa", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Model dan datastore dimuat sekali saat server menyala
    app.state.recommender = Recommender()
    # Set CINEMATCH_WARMUP_ABSA=0 untuk mematikan (mis. di tes yang memakai lifespan).
    if os.getenv("CINEMATCH_WARMUP_ABSA", "1") != "0":
        threading.Thread(target=_warmup_absa, name="absa-warmup", daemon=True).start()
    yield


app = FastAPI(title="CineMatch API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health(request: Request):
    rec = request.app.state.recommender
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "datastore_conversations": len(rec.data.conv_ids),
        "k29_filter_liked0_removed": None if rec.filter_stats is None else rec.filter_stats["removed"],
    }


@app.post("/recommend", response_model=RecommendResponse)
def recommend_endpoint(body: RecommendRequest, request: Request):
    rec = request.app.state.recommender

    # K30 (per sesi): film yang ditolak di query ini digabung dengan daftar kiriman klien.
    # ABSA (judul sebagai aspek) dipakai lebih dulu; bila gagal, jatuh ke Cardiff per klausa.
    # Kegagalan analisis sentimen tidak boleh merusak rekomendasi: dicatat, lalu dilewati.
    flagged = detect_with_fallback(body.query, rec.title_index, absa.analyze_pairs, sentiment.analyze_many)
    excluded_ids = list(dict.fromkeys([*body.excluded_movie_ids, *flagged_ids(flagged)]))

    try:
        res = rec.recommend_text(body.query, k=body.k, n=body.n, excluded_movie_ids=excluded_ids)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    neighbors = [
        NeighborOut(
            rank=i,
            conversation_id=nb.conversation_id,
            similarity=round(nb.similarity, 4),
            context=nb.context,
            items=nb.item_titles,
        )
        for i, nb in enumerate(res.neighbors[: body.show_neighbors], 1)
    ]
    recommendations = [
        RecommendationOut(
            rank=i,
            movie_id=r.movie_id,
            title=r.title,
            votes=r.votes,
            sim_sum=round(r.sim_sum, 4),
            explanation=(
                f"Disarankan di {r.votes} dari {res.k} percakapan serupa "
                f"(total similarity {r.sim_sum:.2f})."
            ),
            supporters=[
                SupporterOut(conversation_id=cid, similarity=round(s, 4))
                for cid, s in r.supporters[:MAX_SUPPORTERS]
            ],
        )
        for i, r in enumerate(res.recommendations, 1)
    ]
    return RecommendResponse(
        status=res.status,
        query=res.query,
        k=res.k,
        n=res.n,
        top_similarity=None if res.top_similarity is None else round(res.top_similarity, 4),
        message=res.message,
        neighbors=neighbors,
        recommendations=recommendations,
        excluded_movies=[ExcludedMovieOut(**g) for g in group_excluded(excluded_ids, rec.title_index)],
    )


@app.post("/sentiment", response_model=SentimentResponse)
def analyze_sentiment(req: SentimentRequest):
    return sentiment.analyze(req.text)