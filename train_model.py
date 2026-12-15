"""Train, compare, test and save real Scikit-learn classification pipelines."""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from src.preprocessing import (
    FEATURES, CATEGORIES, THRESHOLDS, load_dataset, add_experimental_labels,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "air_quality_dataset.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)


def build_models():
    scaled = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    plain = Pipeline([( "imputer", SimpleImputer(strategy="median"))])
    return {
        "Logistic Regression": Pipeline([
            ("prep", scaled),
            ("model", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("prep", plain),
            ("model", DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("prep", plain),
            ("model", RandomForestClassifier(n_estimators=350, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42, n_jobs=-1)),
        ]),
        "K-Nearest Neighbors": Pipeline([
            ("prep", scaled),
            ("model", KNeighborsClassifier(n_neighbors=7, weights="distance")),
        ]),
    }


def main():
    df = load_dataset(DATA_PATH)
    labeled = add_experimental_labels(df)
    X = labeled[FEATURES]
    y = labeled["AirQualityCategory"]
    counts = y.value_counts().reindex(CATEGORIES, fill_value=0)

    if y.nunique() < 2:
        raise RuntimeError("The generated labels contain fewer than two classes; model training is not meaningful.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    n_splits = min(5, int(y_train.value_counts().min()))
    if n_splits < 2:
        raise RuntimeError("Not enough training examples per class for cross-validation.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    results = {}
    fitted = {}
    for name, model in build_models().items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=None)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = {
            "cv_f1_macro_mean": float(np.mean(cv_scores)),
            "cv_f1_macro_std": float(np.std(cv_scores)),
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision_macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, pred, labels=[c for c in CATEGORIES if c in y.unique()]).tolist(),
            "test_labels": [c for c in CATEGORIES if c in y.unique()],
            "report": classification_report(y_test, pred, output_dict=True, zero_division=0),
        }
        fitted[name] = model

    best_name = max(results, key=lambda n: results[n]["cv_f1_macro_mean"])
    final_model = build_models()[best_name]
    final_model.fit(X, y)

    bundle = {
        "model": final_model,
        "model_name": best_name,
        "features": FEATURES,
        "classes_present": list(final_model.named_steps["model"].classes_),
        "class_counts": counts.to_dict(),
        "thresholds": THRESHOLDS,
        "training_min": X.min().to_dict(),
        "training_max": X.max().to_dict(),
        "training_median": X.median().to_dict(),
        "method": "WHO 2021 guideline-based experimental labels; assumptions not verified",
    }
    joblib.dump(bundle, MODEL_DIR / "air_quality_model.joblib")

    report = {
        "dataset_rows": int(len(df)),
        "feature_count": int(len(FEATURES)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_counts": counts.to_dict(),
        "best_model": best_name,
        "models": results,
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "negative_readings": int((df < 0).sum().sum()),
        "pm10_below_pm25_rows": int((df["PM10"] < df["PM2.5"]).sum()),
        "no2_above_nox_rows": int((df["NO2"] > df["NOx"]).sum()),
        "baseline_accuracy": float(y_test.value_counts(normalize=True).max()),
    }
    (MODEL_DIR / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["dataset_rows", "train_rows", "test_rows", "class_counts", "best_model", "negative_readings", "pm10_below_pm25_rows", "no2_above_nox_rows"]}, indent=2))
    print("Saved model:", MODEL_DIR / "air_quality_model.joblib")


if __name__ == "__main__":
    main()
