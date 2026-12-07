"""Train a TF-IDF + Logistic Regression fake-news classifier."""
import re
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"

PARAMS = {"max_features": 20000, "ngram_max": 2, "C": 1.0, "test_size": 0.2, "seed": 42}


def clean(text: str) -> str:
    text = str(text)
    # Real articles start with "CITY (Reuters) - ", a label leak. Remove it.
    text = re.sub(r"^.{0,60}\(Reuters\)\s*-\s*", "", text)
    text = re.sub(r"http\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def load_data() -> pd.DataFrame:
    fake = pd.read_csv(DATA_DIR / "Fake.csv")
    real = pd.read_csv(DATA_DIR / "True.csv")
    fake["label"] = 0  # 0 = fake
    real["label"] = 1  # 1 = real
    df = pd.concat([fake, real], ignore_index=True)
    df["content"] = (df["title"].fillna("") + " " + df["text"].fillna("")).map(clean)
    df = df[df["content"].str.len() > 20].drop_duplicates(subset="content")
    return df[["content", "label"]]


def main() -> None:
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df["content"], df["label"],
        test_size=PARAMS["test_size"], random_state=PARAMS["seed"], stratify=df["label"],
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=PARAMS["max_features"],
            ngram_range=(1, PARAMS["ngram_max"]),
            stop_words="english",
        )),
        ("clf", LogisticRegression(C=PARAMS["C"], max_iter=1000)),
    ])

    mlflow.set_experiment("fake-news-detector")
    with mlflow.start_run():
        mlflow.log_params(PARAMS)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        mlflow.log_metrics({"accuracy": acc, "f1": f1})
        mlflow.sklearn.log_model(model, "model")
        print(f"accuracy={acc:.4f}  f1={f1:.4f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"saved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()