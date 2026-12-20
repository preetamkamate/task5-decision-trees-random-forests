"""Model evaluation, cross-validation, feature importance, and comparison."""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_validate

from .config import CV_SPLITS, RANDOM_STATE
from .train import get_cv_splitter


def evaluate_model(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_names: list[str],
    fit_time_ms: float,
    model_name: str,
) -> Dict:
    """Compute train/test classification metrics, confusion matrix, and latency."""
    start = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_time_ms = (time.perf_counter() - start) * 1000.0

    y_train_pred = model.predict(X_train)

    train_acc = float(accuracy_score(y_train, y_train_pred))
    test_acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    report_str = classification_report(y_test, y_pred, target_names=target_names, digits=4)
    report_dict = classification_report(
        y_test, y_pred, target_names=target_names, output_dict=True
    )

    metrics = {
        "model_name": model_name,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "generalization_gap": train_acc - test_acc,
        "precision_macro": float(precision_score(y_test, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro")),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "precision_weighted": float(precision_score(y_test, y_pred, average="weighted")),
        "recall_weighted": float(recall_score(y_test, y_pred, average="weighted")),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
        "fit_time_ms": round(float(fit_time_ms), 3),
        "predict_time_ms": round(float(predict_time_ms), 3),
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_str,
        "classification_report_dict": report_dict,
        "n_test_errors": int(np.sum(y_pred != y_test)),
    }

    if hasattr(model, "oob_score_"):
        metrics["oob_score"] = float(model.oob_score_)

    return metrics


def run_cross_validation(
    models: Dict[str, object],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, Dict]:
    """Run Stratified K-Fold cross-validation across multiple metrics."""
    cv = get_cv_splitter(n_splits=n_splits, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }

    summary_rows = []
    fold_details = {}

    for name, model in models.items():
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1,
        )

        row = {"model": name}
        model_folds = {}
        for metric_key in scoring:
            test_vals = scores[f"test_{metric_key}"]
            train_vals = scores[f"train_{metric_key}"]
            row[f"{metric_key}_mean"] = float(test_vals.mean())
            row[f"{metric_key}_std"] = float(test_vals.std())
            row[f"train_{metric_key}_mean"] = float(train_vals.mean())
            model_folds[metric_key] = [round(float(v), 4) for v in test_vals]

        summary_rows.append(row)
        fold_details[name] = model_folds

    return pd.DataFrame(summary_rows), fold_details


def compute_feature_importance(
    dt_model,
    rf_model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list[str],
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compute MDI (Gini/Entropy) and Permutation Feature Importance for DT and RF."""
    dt_perm = permutation_importance(
        dt_model,
        X_test,
        y_test,
        n_repeats=30,
        random_state=random_state,
        scoring="accuracy",
    )
    rf_perm = permutation_importance(
        rf_model,
        X_test,
        y_test,
        n_repeats=30,
        random_state=random_state,
        scoring="accuracy",
    )

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "dt_mdi_importance": dt_model.feature_importances_,
            "rf_mdi_importance": rf_model.feature_importances_,
            "dt_perm_mean": dt_perm.importances_mean,
            "dt_perm_std": dt_perm.importances_std,
            "rf_perm_mean": rf_perm.importances_mean,
            "rf_perm_std": rf_perm.importances_std,
        }
    )
    df = df.sort_values("rf_mdi_importance", ascending=False).reset_index(drop=True)
    return df


def build_comparison_table(
    eval_results: Dict[str, Dict],
    cv_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Combine holdout evaluation and cross-validation metrics into one table."""
    cv_lookup = cv_summary_df.set_index("model").to_dict(orient="index")
    rows = []

    for model_name, res in eval_results.items():
        cv_row = cv_lookup.get(model_name, {})
        rows.append(
            {
                "Model": model_name,
                "Train Accuracy": round(res["train_accuracy"], 4),
                "Test Accuracy": round(res["test_accuracy"], 4),
                "Precision (Macro)": round(res["precision_macro"], 4),
                "Recall (Macro)": round(res["recall_macro"], 4),
                "F1-Score (Macro)": round(res["f1_macro"], 4),
                "CV Accuracy Mean": round(cv_row.get("accuracy_mean", float("nan")), 4),
                "CV Accuracy Std": round(cv_row.get("accuracy_std", float("nan")), 4),
                "CV F1-Macro Mean": round(cv_row.get("f1_macro_mean", float("nan")), 4),
                "CV F1-Macro Std": round(cv_row.get("f1_macro_std", float("nan")), 4),
                "OOB Score": round(res["oob_score"], 4) if "oob_score" in res else None,
                "Test Errors": res["n_test_errors"],
                "Fit Time (ms)": res["fit_time_ms"],
                "Predict Time (ms)": res["predict_time_ms"],
            }
        )

    return pd.DataFrame(rows)
