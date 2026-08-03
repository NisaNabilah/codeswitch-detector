from pathlib import Path
from typing import Union

import joblib

from src.data_loading import LABELS


def load_baseline(path: Union[str, Path]):
    return joblib.load(path)


def predict_codeswitch(text: str, model):
    text = text.strip()
    if not text:
        raise ValueError("Please enter a sentence.")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([text])[0]
        classes = list(model.classes_)
        confidence = {label: float(probabilities[classes.index(label)]) for label in LABELS}
        return max(confidence, key=confidence.get), confidence

    tokenizer, transformer = model
    import torch
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=64)
    with torch.no_grad():
        logits = transformer(**inputs).logits[0]
    probabilities = torch.softmax(logits, dim=-1).tolist()
    confidence = {transformer.config.id2label[i]: float(value) for i, value in enumerate(probabilities)}
    return max(confidence, key=confidence.get), confidence
