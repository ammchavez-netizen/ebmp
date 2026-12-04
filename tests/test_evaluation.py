"""Tests for calibration, metrics, the release gate and preprocessing (run: python -m pytest tests)."""
import numpy as np
import pytest
from PIL import Image

from emotion_ui import datasets
from emotion_ui.emotion_service import EmotionService
from emotion_ui.evaluation import (apply_temperature, choose_threshold, ece, fit_temperature,
                                   release_gate, selective, stratified_split)

SEED = 42


def _softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _synthetic(n=6000, k=7, overconfidence=2.5, seed=SEED):
    """Labels drawn from softmax(z); the "model" reports softmax(overconfidence * z)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.5, size=(n, k))
    true_p = _softmax(z)
    y = np.array([rng.choice(k, p=p) for p in true_p])
    return _softmax(overconfidence * z), y, true_p


def test_fit_temperature_recovers_overconfidence():
    probs, y, _ = _synthetic(overconfidence=2.5)
    assert fit_temperature(probs, y) == pytest.approx(2.5, rel=0.08)


def test_temperature_lowers_ece_and_keeps_argmax():
    probs, y, _ = _synthetic()
    t = fit_temperature(probs, y)
    cal = apply_temperature(probs, t)
    assert ece(cal, y) < 0.03 < ece(probs, y)
    assert (cal.argmax(1) == probs.argmax(1)).all()


def test_apply_temperature_matches_service():
    probs, _, _ = _synthetic(n=50)
    svc = object.__new__(EmotionService)
    svc.temperature = 1.7
    assert np.allclose(svc.calibrate(probs), apply_temperature(probs, 1.7), atol=1e-6)


def test_ece_is_near_zero_when_calibrated():
    _, y, true_p = _synthetic(n=20000, seed=7)
    assert ece(true_p, y) < 0.02


def test_choose_threshold_meets_target_on_its_data():
    probs, y, _ = _synthetic()
    cal = apply_temperature(probs, fit_temperature(probs, y))
    thr = choose_threshold(cal, y, target_accuracy=0.8, min_coverage=0.1)
    s = selective(cal, y, thr["threshold"])
    assert thr["target_met"] and s["accuracy_when_sure"] >= 0.8 - 0.01 and s["coverage"] >= 0.1


def test_stratified_split_is_disjoint_balanced_and_repeatable():
    y = np.repeat(np.arange(7), [436, 111, 528, 879, 626, 594, 416])
    a, b = stratified_split(y, 0.5, SEED)
    a2, _ = stratified_split(y, 0.5, SEED)
    assert len(np.intersect1d(a, b)) == 0 and len(a) + len(b) == len(y)
    assert (a == a2).all()
    assert np.abs(np.bincount(y[a]) - np.bincount(y[b])).max() <= 1


def test_release_gate():
    assert release_gate({"macro_f1": 0.4, "ece_after": 0.03}, None)["release"]
    assert release_gate({"macro_f1": 0.5, "ece_after": 0.03}, {"macro_f1": 0.45})["release"]
    assert not release_gate({"macro_f1": 0.40, "ece_after": 0.03}, {"macro_f1": 0.45})["release"]


def test_match_training_resize_equals_keras_load_img():
    """Keras load_img(target_size=(224, 224)) resizes with PIL NEAREST; the service must match it."""
    rng = np.random.default_rng(SEED)
    face48 = rng.integers(0, 256, size=(48, 48), dtype=np.uint8)
    svc = object.__new__(EmotionService)
    svc.size, svc.source_size, svc.resize_mode = (224, 224), (48, 48), "match_training"
    ours = svc.preprocess(face48)
    keras_like = np.asarray(Image.fromarray(face48).convert("RGB").resize((224, 224), Image.NEAREST),
                            dtype="float32") / 255.0
    assert ours.shape == (224, 224, 3)
    assert np.array_equal(ours, keras_like)


def test_dataset_filename_parsers():
    assert datasets.parse_jaffe("KA.AN1.39.tiff") == "angry"
    assert datasets.parse_jaffe("YM.SU3.60.tiff") == "surprise"
    assert datasets.parse_kdef("AF01ANS.JPG") == ("angry", "straight")
    assert datasets.parse_kdef("BM23AFHR.JPG") == ("fear", "half right")
    assert datasets.parse_kdef("notes.txt") is None
