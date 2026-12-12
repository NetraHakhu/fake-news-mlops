"""Stage 2: train the model, log to MLflow, write metrics.json."""
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.drift import tokens, vocab_coverage

MODEL_PATH = Path("models/model.joblib")


def main() -> None:
    with open("params.yaml") as f:
        params = yaml.safe_load(f)["train"]
    df = pd.read_csv("data/processed.csv")

    X_train, X_test, y_train, y_test = train_test_split(
        df["content"], df["label"],
        test_size=params["test_size"], random_state=params["seed"], stratify=df["label"],
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=params["max_features"],
            ngram_range=(1, params["ngram_max"]),
            stop_words="english",
        )),
        ("clf", LogisticRegression(C=params["C"], max_iter=1000)),
    ])

    mlflow.set_experiment("fake-news-detector")
    with mlflow.start_run():
        mlflow.log_params(params)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = {
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "f1": round(f1_score(y_test, preds), 4),
        }
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model")
        print(metrics)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))

    # Reference statistics of the training data, used for drift monitoring
    vocab = model.named_steps["tfidf"].vocabulary_
    sample = X_train.sample(min(5000, len(X_train)), random_state=params["seed"])
    toks = sample.map(tokens)
    n_words = toks.map(len)
    coverage = toks.map(lambda t: vocab_coverage(t, vocab))
    reference = {
        "mean_words": round(float(n_words.mean()), 2),
        "std_words": round(float(n_words.std()), 2),
        "vocab_coverage": round(float(coverage.mean()), 4),
    }
    Path("models/reference.json").write_text(json.dumps(reference, indent=2))


if __name__ == "__main__":
    main()