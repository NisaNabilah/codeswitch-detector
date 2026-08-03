from pathlib import Path

import pytest

from src.inference import load_baseline, predict_codeswitch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model():
    return load_baseline(ROOT / "models" / "tfidf_logreg_synthetic.joblib")


@pytest.mark.parametrize("text", [
    "I am very tired today",
    "Saya penat hari ini",
    "I rasa assignment ni susah",
])
def test_prediction_has_valid_label_and_probabilities(model, text):
    label, confidence = predict_codeswitch(text, model)
    assert label in {"EN", "MS", "CS"}
    assert set(confidence) == {"EN", "MS", "CS"}
    assert sum(confidence.values()) == pytest.approx(1.0)


def test_empty_input_rejected(model):
    with pytest.raises(ValueError, match="enter a sentence"):
        predict_codeswitch("   ", model)
