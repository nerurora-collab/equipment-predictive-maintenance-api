#Imports
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from predictive_maintenance.ml.features import MaintenanceFeatureEngineer, clean_feature_names
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.preprocessing import FunctionTransformer
import joblib
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
    precision_score,
    precision_recall_curve,
    recall_score,
)


# Paths for input raw CSV and output artifact directory
BASE_DIR = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
RAW_CSV_PATH = RAW_DATA_DIR / "ai4i2020.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model_v1.joblib"

#Columns and constants
RANDOM_STATE = 777
DROP_COLS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
TARGET_COL = "Machine failure"
ORDINAL_COL = ["Type"]
ORDINAL_CATEGORIES = [["L", "M", "H"]]

NUMERIC_COLS =  ["Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "temp_diff_k",
    "power_w"]

def build_preprocessor() -> ColumnTransformer:
    """Create the ColumnTransformer for ordinal and numeric features."""
    return ColumnTransformer(
        transformers=[
            (
                "ordinal",
                OrdinalEncoder(
                    categories=ORDINAL_CATEGORIES,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ORDINAL_COL,
            ),
            (
                "numeric",
                StandardScaler(),
                NUMERIC_COLS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_pipelines() -> dict[str, Pipeline]:
    """Assemble Baseline (LogisticRegression) and Challenger (LGBMClassifier) pipelines."""
    baseline_pipeline = Pipeline(
        steps=[
            ("feature_engineer", MaintenanceFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    challenger_pipeline = Pipeline(
        steps=[
            ("feature_engineer", MaintenanceFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("clean_names", FunctionTransformer(clean_feature_names)),
            (
                "classifier",
                LGBMClassifier(
                    random_state=RANDOM_STATE,
                    verbose=-1,
                ),
            ),
        ]
    )

    return {
        "baseline_logreg": baseline_pipeline,
        "challenger_lgbm": challenger_pipeline,
    }

def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_CSV_PATH)
    X = df.drop(columns=[*DROP_COLS, TARGET_COL])
    y = df[TARGET_COL]

    # Split into 80% Train+Val and 20% Holdout Test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,  # remove for regression
        random_state=RANDOM_STATE,
    )

    # Split the 80% chunk into 75% Train (60% overall) and 25% Val (20% overall)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        stratify=y_train_val,  # remove for regression
        random_state=RANDOM_STATE,
    )

    total_rows = len(df)
    splits = {
        "Full Dataset": y,
        "Train (60%)": y_train,
        "Validation (20%)": y_val,
        "Holdout Test (20%)": y_test,
    }

    for name, y_split in splits.items():
        n_rows = len(y_split)
        n_pos = int(y_split.sum())
        pos_pct = y_split.mean() * 100
        split_pct = (n_rows / total_rows) * 100
        print(
            f"{name:<18} | Rows: {n_rows:>5} ({split_pct:5.1f}%) | "
            f"Positives: {n_pos:>4} ({pos_pct:.2f}%)"
        )

    pipelines = build_pipelines()

    results = {}

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        val_pr_auc = float(average_precision_score(y_val, val_probs))

        precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
        p = precisions[:-1]
        r = recalls[:-1]

        denom = 4 * p + r
        f2_scores = np.divide(
            5 * p * r,
            denom,
            out=np.zeros_like(p),
            where=denom > 0,
        )

        best_idx = int(np.argmax(f2_scores))
        best_threshold = float(thresholds[best_idx])
        best_val_f2 = float(f2_scores[best_idx])

        results[name] = {
            "pipeline": pipe,
            "val_pr_auc": val_pr_auc,
            "best_threshold": best_threshold,
            "best_val_f2": best_val_f2,
        }

    # Evaluate pipelines on X_test
    for name, res in results.items():
        pipe = res["pipeline"]
        thresh = res["best_threshold"]

        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= thresh).astype(int)

        test_pr_auc = float(average_precision_score(y_test, test_probs))
        test_precision = float(precision_score(y_test, test_preds, zero_division=0))
        test_recall = float(recall_score(y_test, test_preds, zero_division=0))
        test_f2 = float(fbeta_score(y_test, test_preds, beta=2, zero_division=0))

        res["test_metrics"] = {
            "pr_auc": test_pr_auc,
            "precision": test_precision,
            "recall": test_recall,
            "f2": test_f2,
        }

        print(
            f"[{name}] TEST | PR-AUC: {test_pr_auc:.4f} | "
            f"Precision: {test_precision:.4f} | Recall: {test_recall:.4f} | "
            f"F2: {test_f2:.4f} (threshold={thresh:.4f})"
        )

    # Select the winning pipeline based on validation PR-AUC with val F2 as tie-breaker
    winner_name = max(
        results,
        key=lambda k: (results[k]["val_pr_auc"], results[k]["best_val_f2"]),
    )
    winner = results[winner_name]

    artifact = {
        "pipeline": winner["pipeline"],
        "threshold": winner["best_threshold"],
        "model_name": winner_name,
        "features": X_train.columns.tolist(),
        "metrics": {
            "validation": {
                "pr_auc": winner["val_pr_auc"],
                "f2": winner["best_val_f2"],
            },
            "test": winner["test_metrics"],
        },
    }

    joblib.dump(artifact, MODEL_PATH)
    print(f"\nSaved winning model '{winner_name}' to {MODEL_PATH}")

if __name__ == "__main__":
    main()
