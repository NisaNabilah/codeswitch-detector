import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.data_loading import LABELS, ROOT


def save_evaluation(model_name, dataset, y_true, y_pred):
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    report = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True",
           title=f"{model_name.upper()} - {dataset.title()} dataset")
    fig.tight_layout()
    plot_path = results_dir / f"confusion_matrix_{model_name}_{dataset}.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    metrics_path = results_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics[f"{model_name}:{dataset}"] = {
        "model": model_name,
        "dataset": dataset,
        "accuracy": accuracy_score(y_true, y_pred),
        "classes": {
            label: {key: report[label][key] for key in ("precision", "recall", "f1-score")}
            for label in LABELS
        },
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    write_metrics_markdown(metrics)
    return metrics[f"{model_name}:{dataset}"], plot_path


def write_metrics_markdown(metrics):
    names = {"logreg": "TF-IDF + Logistic Regression", "svm": "TF-IDF + Linear SVM", "mbert": "mBERT"}
    lines = [
        "# Metrics summary", "",
        "All figures below were generated from stratified 80/20 test splits (random seed 42).", "",
        "| Model | Dataset | EN P/R/F1 | MS P/R/F1 | CS P/R/F1 | Accuracy |",
        "|---|---|---:|---:|---:|---:|",
    ]
    order = {"logreg": 0, "svm": 1, "mbert": 2, "synthetic": 0, "real": 1}
    for item in sorted(metrics.values(), key=lambda x: (order[x["model"]], order[x["dataset"]])):
        cells = []
        for label in LABELS:
            m = item["classes"][label]
            cells.append(f'{m["precision"]:.3f}/{m["recall"]:.3f}/{m["f1-score"]:.3f}')
        lines.append(f'| {names[item["model"]]} | {item["dataset"].title()} | {cells[0]} | {cells[1]} | {cells[2]} | {item["accuracy"]:.3f} |')
    (ROOT / "results" / "metrics_summary.md").write_text("\n".join(lines) + "\n")
