"""Streamlit demo for the Malaysian English-Malay code-switch detector.

Loads the fine-tuned mBERT model from the Hugging Face Hub in fp16 to fit
comfortably within Streamlit Community Cloud's free-tier ~1GB RAM limit.
"""
import os

import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = os.environ.get("HF_MODEL_ID", "NysaaB/codeswitch-mbert-real")

EXAMPLES = [
    "I am very tired today",
    "Saya penat hari ini",
    "I rasa assignment ni susah",
    "Boleh tak you help me settle this later",
]


@st.cache_resource(show_spinner="Loading model (first load only, ~30s)...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16
    )
    model.eval()
    return tokenizer, model


def predict(text: str, tokenizer, model):
    text = text.strip()
    if not text:
        raise ValueError("Please enter a sentence.")
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=64)
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    probabilities = torch.softmax(logits.float(), dim=-1).tolist()
    confidence = {model.config.id2label[i]: float(value) for i, value in enumerate(probabilities)}
    return max(confidence, key=confidence.get), confidence


st.set_page_config(page_title="Malaysian Code-Switch Detector", page_icon="🇲🇾")
st.title("🇲🇾 Malaysian Code-Switch Detector")
st.caption(
    "Classifies short text as English (EN), Malay (MS), or code-switched "
    "English-Malay (CS), using a fine-tuned mBERT model."
)

tokenizer, model = load_model()

selected_example = st.selectbox(
    "Try an example, or write your own below:", ["(write my own)"] + EXAMPLES
)
default_text = "" if selected_example == "(write my own)" else selected_example

text_input = st.text_area("Enter a sentence:", value=default_text, height=100)

if st.button("Detect", type="primary") and text_input.strip():
    with st.spinner("Classifying..."):
        label, confidence = predict(text_input, tokenizer, model)
    label_names = {"EN": "English", "MS": "Malay", "CS": "Code-switched"}
    st.subheader(f"Prediction: **{label_names.get(label, label)}** ({label})")
    st.bar_chart(confidence)

st.divider()
st.caption(
    "Part of a portfolio NLP project comparing TF-IDF baselines against a "
    "fine-tuned mBERT model on Malaysian social media text. "
    "[View the full project on GitHub](https://github.com/NisaNabilah/codeswitch-detector)."
)
