import argparse

import numpy as np
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from src.data_loading import ID2LABEL, LABEL2ID, ROOT, load_dataset
from src.evaluation import save_evaluation

BASE_MODEL = "bert-base-multilingual-cased"


def train(dataset: str):
    frame = load_dataset(dataset)
    train_frame, test_frame = train_test_split(
        frame, test_size=0.2, random_state=42, stratify=frame["label"]
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    def prepare(part):
        part = part[["text", "label"]].copy()
        part["labels"] = part["label"].map(LABEL2ID)
        ds = Dataset.from_pandas(part[["text", "labels"]], preserve_index=False)
        return ds.map(
            lambda batch: tokenizer(batch["text"], padding="max_length", truncation=True, max_length=64),
            batched=True,
        )

    train_ds, test_ds = prepare(train_frame), prepare(test_frame)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    )
    output_dir = ROOT / "models" / f"mbert_{dataset}"
    args = TrainingArguments(
        output_dir=str(output_dir), eval_strategy="epoch", learning_rate=2e-5,
        per_device_train_batch_size=8, per_device_eval_batch_size=8,
        num_train_epochs=3, weight_decay=0.01, save_strategy="no",
        report_to="none", seed=42, data_seed=42,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=test_ds)
    trainer.train()
    prediction = trainer.predict(test_ds)
    pred_ids = np.argmax(prediction.predictions, axis=1)
    y_pred = [ID2LABEL[int(i)] for i in pred_ids]
    y_true = [ID2LABEL[int(i)] for i in prediction.label_ids]
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    metrics, plot = save_evaluation("mbert", dataset, y_true, y_pred)
    print(f"Saved local checkpoint to {output_dir} (gitignored)\nSaved {plot}\nAccuracy: {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["synthetic", "real"], required=True)
    train(parser.parse_args().dataset)
