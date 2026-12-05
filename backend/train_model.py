"""
Model Training and Evaluation Script for Hotel Review Spam Detection
-------------------------------------------------------------------
Trains and evaluates a Scikit-learn Pipeline (TfidfVectorizer + LogisticRegression)
on the Deceptive Opinion Spam corpus (Ott et al.).

Usage:
    python train_model.py               # Evaluates existing model or trains new if missing
    python train_model.py --force       # Re-trains and overwrites the saved model artifact
    python train_model.py --evaluate    # Evaluates the saved model on held-out test data
"""

import os
import sys
import argparse
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Configuration defaults
DEFAULT_DATASET = os.path.join(os.path.dirname(__file__), "deceptive-opinion.csv")
FALLBACK_DATASET = os.path.join(os.path.dirname(__file__), "dataset.csv")
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "hotel_review_model.joblib")
RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_dataset(dataset_path: str = None) -> pd.DataFrame:
    """Load and validate the review dataset."""
    target_path = dataset_path
    if not target_path or not os.path.exists(target_path):
        if os.path.exists(DEFAULT_DATASET):
            target_path = DEFAULT_DATASET
        elif os.path.exists(FALLBACK_DATASET):
            target_path = FALLBACK_DATASET
        else:
            raise FileNotFoundError("Could not locate deceptive-opinion.csv or dataset.csv in backend directory.")

    print(f"[Dataset] Loading data from: {target_path}")
    df = pd.read_csv(target_path)
    
    # Validation
    required_cols = ["text", "deceptive"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' missing from dataset. Found: {list(df.columns)}")

    df = df.dropna(subset=required_cols)
    print(f"[Dataset] Total samples: {len(df)}")
    print(f"[Dataset] Class breakdown: {dict(df['deceptive'].value_counts())}")
    return df


def build_pipeline() -> Pipeline:
    """Construct Scikit-learn TF-IDF + Logistic Regression pipeline."""
    return Pipeline([
        ('tfidf', TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2
        )),
        ('clf', LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=RANDOM_STATE
        ))
    ])


def evaluate_model(model: Pipeline, X_test, y_test):
    """Evaluate pipeline on held-out test data and display metrics."""
    y_pred = model.predict(X_test)
    labels = ["deceptive", "truthful"]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted")
    rec = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    print("\n" + "=" * 55)
    print("           MODEL TEST EVALUATION RESULTS")
    print("=" * 55)
    print(f"Accuracy:  {acc * 100:.2f}%")
    print(f"Precision: {prec * 100:.2f}% (weighted)")
    print(f"Recall:    {rec * 100:.2f}% (weighted)")
    print(f"F1-Score:  {f1 * 100:.2f}% (weighted)")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion Matrix (rows: true, cols: predicted):")
    print(f"               Pred Deceptive   Pred Truthful")
    print(f"True Deceptive       {cm[0, 0]:<15} {cm[0, 1]}")
    print(f"True Truthful        {cm[1, 0]:<15} {cm[1, 1]}")
    print("=" * 55 + "\n")
    return {"accuracy": acc, "f1": f1, "confusion_matrix": cm.tolist()}


def train_and_save(dataset_path: str = None, model_output_path: str = DEFAULT_MODEL_PATH, force: bool = False):
    """Train new pipeline or evaluate existing."""
    df = load_dataset(dataset_path)
    X = df["text"]
    y = df["deceptive"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
    print(f"[Split] Train size: {len(X_train)}, Test size: {len(X_test)} (stratified)")

    if os.path.exists(model_output_path) and not force:
        print(f"[Model] Existing model found at '{model_output_path}'. Evaluating existing model...")
        model = joblib.load(model_output_path)
    else:
        print("[Model] Fitting pipeline on training set...")
        model = build_pipeline()
        model.fit(X_train, y_train)
        joblib.dump(model, model_output_path)
        print(f"[Model] Saved fitted pipeline to '{model_output_path}'")

    evaluate_model(model, X_test, y_test)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hotel Review Spam Detection Model Trainer")
    parser.add_argument("--force", action="store_true", help="Force re-training and overwrite existing model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate existing model without training")
    parser.add_argument("--dataset", type=str, default=None, help="Path to CSV dataset")
    parser.add_argument("--output", type=str, default=DEFAULT_MODEL_PATH, help="Path to output .joblib file")
    args = parser.parse_args()

    train_and_save(dataset_path=args.dataset, model_output_path=args.output, force=args.force)
