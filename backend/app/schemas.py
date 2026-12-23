
"""Bentuk permintaan dan balasan API CineMatch."""

from typing import Literal

from pydantic import BaseModel, Field


class AutomaticPreference(BaseModel):
    title: str
    movie_ids: list[str]
    sentiment: Literal["POSITIVE", "NEGATIVE"]


class RecommendRequest(BaseModel):
    query: str = Field(
        ...,
        max_length=1000,
        description="Preferensi film dalam bahasa Inggris",
    )
    k: int = Field(90, ge=1, le=200)
    n: int = Field(10, ge=1, le=50)
    show_neighbors: int = Field(10, ge=0, le=50)

    excluded_movie_ids: list[str] = Field(
        default_factory=list,
        max_length=200,
        description="ID film yang secara manual dipilih Don't Like",
    )
    liked_movie_ids: list[str] = Field(
        default_factory=list,
        max_length=200,
        description="ID film yang secara manual dipilih Like",
    )

    automatic_preferences: list[AutomaticPreference] = Field(
        default_factory=list,
        max_length=200,
        description="Riwayat preferensi otomatis dalam sesi saat ini",
    )


class NeighborOut(BaseModel):
    rank: int
    conversation_id: str
    similarity: float
    context: str
    items: list[str]


class SupporterOut(BaseModel):
    conversation_id: str
    similarity: float


class RecommendationOut(BaseModel):
    rank: int
    movie_id: str
    title: str
    votes: int
    sim_sum: float
    explanation: str
    supporters: list[SupporterOut]


class ExcludedMovieOut(BaseModel):
    title: str
    movie_ids: list[str]


class RecommendResponse(BaseModel):
    status: str
    query: str
    k: int
    n: int
    top_similarity: float | None = None
    message: str = ""
    neighbors: list[NeighborOut] = Field(default_factory=list)
    recommendations: list[RecommendationOut] = Field(default_factory=list)

    excluded_movies: list[ExcludedMovieOut] = Field(
        default_factory=list
    )

    detected_disliked_movies: list[ExcludedMovieOut] = Field(
        default_factory=list
    )

    detected_liked_movies: list[ExcludedMovieOut] = Field(
        default_factory=list
    )

    automatic_preferences: list[AutomaticPreference] = Field(
        default_factory=list
    )


class SentimentRequest(BaseModel):
    text: str = Field(..., max_length=1000)


class SentimentResponse(BaseModel):
    label: str
    score: float
