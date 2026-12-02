"""Consent and Clear Image Data (UC-N5, UC-N10): labels are stored only with consent and cleared per session."""
from emotion_ui import session_store as ss

RESULT = {"top": "neutral", "probabilities": {"neutral": 1.0}, "category": "neutral",
          "confidence": 1.0, "not_sure": False}


def test_consent_and_clear(tmp_path):
    store = ss.FeedbackStore(str(tmp_path / "corrections.jsonl"))
    feedback, privacy = ss.FeedbackService(store), ss.PrivacyManager(store)
    a, b, c = ss.Session(), ss.Session(), ss.Session()
    for s in (a, b):
        s.record_reading(RESULT)
        privacy.set_consent(s, True)
        assert feedback.correct(s, "joy", None)
        assert feedback.correct(s, "sadness", "lonely")
    c.record_reading(RESULT)
    assert not feedback.correct(c, "joy", None)  # no consent: nothing stored

    assert privacy.clear(a) == 2
    lines = (tmp_path / "corrections.jsonl").read_text().splitlines()
    assert len(lines) == 2 and all(b.id in line for line in lines)
    assert not a.history and a.current is None
    assert "image" not in lines[0] and "frame" not in lines[0]
