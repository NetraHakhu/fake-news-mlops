from app.drift import DriftMonitor

REF = {"mean_words": 400.0, "std_words": 250.0, "vocab_coverage": 0.6}


def test_no_score_before_enough_samples():
    monitor = DriftMonitor(REF, {"news"})
    assert monitor.update("short text here") is None


def test_short_texts_raise_drift_score():
    monitor = DriftMonitor(REF, {"news"})
    result = None
    for _ in range(30):
        result = monitor.update("tiny unknown words only")
    assert result["score"] > 1.0