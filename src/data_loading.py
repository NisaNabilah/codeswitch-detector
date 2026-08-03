from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "synthetic": ROOT / "data" / "synthetic_codeswitch_dataset.csv",
    "real": ROOT / "data" / "real_life_codeswitch_dataset.csv",
}
LABELS = ["EN", "MS", "CS"]
ID2LABEL = {0: "EN", 1: "MS", 2: "CS"}
LABEL2ID = {label: index for index, label in ID2LABEL.items()}


def load_dataset(name: str) -> pd.DataFrame:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    frame = pd.read_csv(DATASETS[name])
    required = {"text", "label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{DATASETS[name]} must contain columns {sorted(required)}")
    frame = frame.copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(str).str.strip().str.upper()
    found = set(frame["label"])
    if found != set(LABELS):
        raise ValueError(f"Expected labels {set(LABELS)}, found {found}")
    if frame["text"].eq("").any():
        raise ValueError("Dataset contains empty text rows")
    return frame


def split_dataset(name: str, test_size: float = 0.2, random_state: int = 42):
    frame = load_dataset(name)
    return train_test_split(
        frame["text"], frame["label"], test_size=test_size,
        random_state=random_state, stratify=frame["label"]
    )
