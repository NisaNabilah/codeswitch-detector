"""Run only after `huggingface-cli login`; this script never embeds credentials."""
import argparse
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_REPO_ID = "YOUR_HF_USERNAME/codeswitch-mbert-msmy"


def main(model_dir: Path, repo_id: str):
    if repo_id.startswith("YOUR_HF_USERNAME/"):
        raise SystemExit("Replace YOUR_HF_USERNAME or pass --repo-id before pushing.")
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.push_to_hub(repo_id)
    tokenizer.push_to_hub(repo_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    args = parser.parse_args()
    main(args.model_dir, args.repo_id)
