# scripts/demo_sentiment.py
"""Uji layanan sentiment secara mandiri (tanpa API)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.services.sentiment import analyze, analyze_many

contoh = [
    "I loved this movie, it was amazing",
    "This film was boring and terrible",
    "I want a movie like Inception",
    "",
]
for t in contoh:
    print(repr(t), "->", analyze(t))

print(analyze_many(contoh[:3]))