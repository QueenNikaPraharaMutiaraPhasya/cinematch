
"""API CineMatch (prototype implementasi konsep NBCRS).
Jalankan dari folder proyek (cinematch):
python -m uvicorn backend.app.main:app --port 8000
"""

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
from .services.query_sentiment import (
    group_excluded,
    expand_movie_ids,
)
from .services.preferences import detect_preferences, merge_preferences
from .services.recommender import MODEL_NAME, Recommender

logger = logging.getLogger("cinematch")

MAX_SUPPORTERS = 5


def _warmup_absa() -> None:
    """Muat model ABSA di latar belakang."""
    try:
        absa.warmup()
    except Exception:
        logger.warning(
            "ABSA warmup gagal; K30 memakai Cardiff per klausa",
            exc_info=True,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.recommender = Recommender()

    if os.getenv("CINEMATCH_WARMUP_ABSA", "1") != "0":
        threading.Thread(
            target=_warmup_absa,
            name="absa-warmup",
            daemon=True,
        ).start()

    yield


app = FastAPI(
    title="CineMatch API",
    version="0.1.0",
    lifespan=lifespan,
)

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
        "k29_filter_liked0_removed": (
            None
            if rec.filter_stats is None
            else rec.filter_stats["removed"]
        ),
    }


@app.post("/recommend", response_model=RecommendResponse)
def recommend_endpoint(body: RecommendRequest, request: Request):
    rec = request.app.state.recommender

    # 1. Deteksi preferensi dari query (ABSA, cadangan Cardiff).
    detected = detect_preferences(
        body.query,
        rec.title_index,
        absa.analyze_pairs,
        sentiment.analyze_many,
    )

    # 2. Perluas ID manual Don't Like.
    manual_disliked_ids = expand_movie_ids(
        body.excluded_movie_ids,
        rec.title_index,
    )

    # 3. Perluas ID manual Like.
    manual_liked_ids = set(
        expand_movie_ids(
            body.liked_movie_ids,
            rec.title_index,
        )
    )

    # 4. Preferensi otomatis: riwayat sesi + deteksi terbaru.
    detected_disliked_ids, detected_liked_ids = [], []
    for pref in detected:
        target = (
            detected_disliked_ids
            if pref["sentiment"] == "NEGATIVE"
            else detected_liked_ids
        )
        target.extend(pref["movie_ids"])

    automatic = merge_preferences(
        [p.model_dump() for p in body.automatic_preferences],
        detected,
        rec.title_index,
        manual_ids={*manual_liked_ids, *manual_disliked_ids},
    )

    # 5. Gabungkan manual Don't Like dan preferensi otomatis.
    combined_excluded_ids = list(
        dict.fromkeys([
            *manual_disliked_ids,
            *(mid for p in automatic for mid in p["movie_ids"]),
        ])
    )

    # 6. Like manual memiliki prioritas tertinggi.
    # Film yang dipilih Like tidak boleh masuk daftar pengecualian.
    final_excluded_ids = [
        movie_id
        for movie_id in combined_excluded_ids
        if movie_id not in manual_liked_ids
    ]

    try:
        # 7. Filtering dilakukan sebelum voting.
        # Dengan demikian, Similar Conversation dan rekomendasi
        # menggunakan kumpulan tetangga valid yang sama.
        res = rec.recommend_text(
            body.query,
            k=body.k,
            n=body.n,
            excluded_movie_ids=final_excluded_ids,
            liked_movie_ids=manual_liked_ids,
        )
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
        for i, nb in enumerate(
            res.neighbors[:body.show_neighbors],
            1,
        )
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
                SupporterOut(
                    conversation_id=cid,
                    similarity=round(s, 4),
                )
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
        top_similarity=(
            None
            if res.top_similarity is None
            else round(res.top_similarity, 4)
        ),
        message=res.message,
        neighbors=neighbors,
        recommendations=recommendations,

        # Daftar final yang benar-benar dikecualikan.
        excluded_movies=[
            ExcludedMovieOut(**g)
            for g in group_excluded(
                final_excluded_ids,
                rec.title_index,
            )
        ],

        # Deteksi negatif otomatis, meskipun pengguna memilih Like.
        detected_disliked_movies=[
            ExcludedMovieOut(**g)
            for g in group_excluded(
                detected_disliked_ids,
                rec.title_index,
            )
        ],
        detected_liked_movies=[
            ExcludedMovieOut(**g)
            for g in group_excluded(
                detected_liked_ids,
                rec.title_index,
            )
        ],
        automatic_preferences=automatic,
    )


@app.post("/sentiment", response_model=SentimentResponse)
def analyze_sentiment(req: SentimentRequest):
    return sentiment.analyze(req.text)
