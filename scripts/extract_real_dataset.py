import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
import pdfplumber

EXPECTED_LABELS = {"EN", "MS", "CS"}


def extract(input_pdf: Path, output_csv: Path):
    rows = []
    with pdfplumber.open(input_pdf) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                for row in table:
                    if row and row[0] and str(row[0]).strip().isdigit() and len(row) == 4:
                        rows.append([str(cell or "").replace("\n", " ").strip() for cell in row])
    frame = pd.DataFrame(rows, columns=["id", "text", "label", "Source"])
    frame["id"] = pd.to_numeric(frame["id"], errors="raise")
    frame["label"] = frame["label"].str.strip().str.upper()
    frame = frame.sort_values("id").drop_duplicates(subset="id").reset_index(drop=True)
    expected_ids = list(range(1, len(frame) + 1))
    if frame["id"].tolist() != expected_ids:
        raise ValueError("IDs are missing, duplicated, or out of sequence")
    if set(frame["label"]) != EXPECTED_LABELS:
        raise ValueError(f"Unexpected labels: {set(frame['label'])}")
    if frame["text"].eq("").any():
        raise ValueError("Empty text found")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_csv, index=False)
    balance = Counter(frame["label"])
    print(f"Extracted {len(frame)} rows from {input_pdf}")
    print("Class balance: " + ", ".join(f"{label}={balance[label]}" for label in ("EN", "MS", "CS")))
    print(f"Saved {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_pdf", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/real_life_codeswitch_dataset.csv"))
    args = parser.parse_args()
    extract(args.input_pdf, args.output)
