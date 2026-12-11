from backend.app.services.sentiment import analyze, analyze_many


def test_positive():
    assert analyze("I absolutely love this movie")["label"] == "POSITIVE"


def test_negative():
    assert analyze("This was terrible and boring")["label"] == "NEGATIVE"


def test_neutral_request():
    assert analyze("I want a movie like Inception")["label"] == "NEUTRAL"


def test_empty():
    assert analyze("")["label"] == "NEUTRAL"


def test_analyze_many():
    results = analyze_many(["I loved it", "This was awful", ""])
    assert len(results) == 3
    assert all("label" in r and "score" in r for r in results)