import os
from pathlib import Path

import gradio as gr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.inference import load_baseline, predict_codeswitch

ROOT = Path(__file__).resolve().parent
hf_model_id = os.getenv("HF_MODEL_ID")
if hf_model_id:
    MODEL = (
        AutoTokenizer.from_pretrained(hf_model_id),
        AutoModelForSequenceClassification.from_pretrained(hf_model_id),
    )
    MODEL_SOURCE = f"mBERT: {hf_model_id}"
else:
    MODEL = load_baseline(ROOT / "models" / "tfidf_logreg_synthetic.joblib")
    MODEL_SOURCE = "local TF-IDF + Logistic Regression baseline"


def classify(text):
    label, confidence = predict_codeswitch(text, MODEL)
    return label, {key: round(value, 4) for key, value in confidence.items()}


interface = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=2, placeholder="Type an English, Malay, or mixed sentence..."),
    outputs=[gr.Textbox(label="Predicted Class"), gr.JSON(label="Confidence Scores")],
    title="English-Malay Code-Switching Detector",
    description=f"Classifies Malaysian social text as English (EN), Malay (MS), or code-switched (CS). Model: {MODEL_SOURCE}.",
    examples=[
        ["I am very tired today"],
        ["Saya penat hari ini"],
        ["I rasa assignment ni susah"],
        ["Lowkey penat gila but I trust the process"],
    ],
)

if __name__ == "__main__":
    interface.launch()
