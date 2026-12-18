"""Train a baseline ticket classifier."""

import json
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/processed/tickets.parquet")
TEXT_COL = "instruction"
SEED = 42
TEST_SIZE = 0.2
METRICS_PATH = Path("metrics.json")
PARAMS_PATH = Path("params.yaml")


def train(
    label_col: str = "category",
    ngram_max: int = 1,
    analyzer: str = "word",
    C: float = 1.0,
    class_weight: str | None = None,
) -> float:
    mlflow.set_experiment("helpdesk-baseline")
    with mlflow.start_run():
        df = pd.read_parquet(DATA_PATH)
        params = {
            "label_col": label_col,
            "ngram_max": ngram_max,
            "analyzer": analyzer,
            "C": C,
            "class_weight": class_weight,
            "dedup": "normalized",
            "test_size": TEST_SIZE,
            "seed": SEED,
            "n_rows": len(df),
        }
        mlflow.log_params(params)

        X, y = df[TEXT_COL], df[label_col]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
        )

        model = Pipeline(
            [
                ("tfidf", TfidfVectorizer(analyzer=analyzer, ngram_range=(1, ngram_max))),
                ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=1000)),
            ]
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        print(classification_report(y_test, y_pred))
        score = f1_score(y_test, y_pred, average="macro")

        metrics = {
            "cv_macro_f1_mean": float(cv_scores.mean()),
            "cv_macro_f1_std": float(cv_scores.std()),
            "test_macro_f1": score,
        }
        mlflow.log_metrics(metrics)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
        mlflow.sklearn.log_model(model, name="model")
        return score


if __name__ == "__main__":
    params = yaml.safe_load(PARAMS_PATH.read_text())["train"]
    print(f"macro-F1: {train(**params):.4f}")
