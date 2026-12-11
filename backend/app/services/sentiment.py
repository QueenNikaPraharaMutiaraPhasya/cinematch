from functools import lru_cache
from transformers import pipeline

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
NEUTRAL_THRESHOLD = 0.70  # keyakinan di bawah ini dianggap netral


# model mengeluarkan label huruf kecil; diseragamkan ke huruf besar
# supaya endpoint, tes, dan frontend tidak perlu diubah
LABEL_MAP = {
    "positive": "POSITIVE",
    "neutral": "NEUTRAL",
    "negative": "NEGATIVE",
}


@lru_cache(maxsize=1)
def _get_pipeline():
    # model dimuat sekali saja saat pertama dipakai, jalan di CPU
    return pipeline("sentiment-analysis", model=MODEL_NAME, device=-1)

def _to_result(raw: dict) -> dict:
    label = LABEL_MAP.get(raw["label"].lower(), "NEUTRAL")
    score = round(float(raw["score"]), 4)
    if label != "NEUTRAL" and score < NEUTRAL_THRESHOLD:
        label = "NEUTRAL"
    return {"label": label, "score": score}


def analyze(text: str) -> dict:
    text = (text or "").strip()
    if not text:
        return {"label": "NEUTRAL", "score": 0.0}
    raw = _get_pipeline()(text, truncation=True, max_length=512)[0]
    return _to_result(raw)


def analyze_many(texts: list[str]) -> list[dict]:
    clean = [(t or "").strip() or "." for t in texts]
    raws = _get_pipeline()(clean, truncation=True, max_length=512, batch_size=16)
    return [_to_result(r) for r in raws]