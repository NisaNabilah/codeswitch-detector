import argparse

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_loading import ROOT, split_dataset
from src.evaluation import save_evaluation


def train(dataset: str):
    x_train, x_test, y_train, y_test = split_dataset(dataset)
    # sklearn's current multiclass default handles this three-class problem;
    # the deprecated explicit multi_class="ovr" notebook argument was removed.
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, lowercase=True)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(x_train, y_train)
    model_path = ROOT / "models" / f"tfidf_logreg_{dataset}.joblib"
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(model, model_path)
    metrics, plot = save_evaluation("logreg", dataset, y_test, model.predict(x_test))
    print(f"Saved {model_path}\nSaved {plot}\nAccuracy: {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["synthetic", "real"], required=True)
    train(parser.parse_args().dataset)
