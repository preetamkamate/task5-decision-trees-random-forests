"""Model training, depth-based overfitting sweep, and hyperparameter tuning."""

from __future__ import annotations

import time
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_graphviz, export_text

from .config import (
    CV_SPLITS,
    DEPTH_VALUES,
    DT_PARAM_GRID,
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    RF_PARAM_GRID,
)


def get_cv_splitter(n_splits: int = CV_SPLITS, random_state: int = RANDOM_STATE) -> StratifiedKFold:
    """Return a reproducible Stratified K-Fold splitter."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def train_decision_tree_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> Tuple[DecisionTreeClassifier, float]:
    """Train an unconstrained Decision Tree classifier using Gini impurity."""
    model = DecisionTreeClassifier(criterion="gini", random_state=random_state)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time_ms = (time.perf_counter() - start) * 1000.0
    return model, fit_time_ms


def run_overfitting_analysis(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    depths: list[int | None] = DEPTH_VALUES,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, int]:
    """Evaluate Decision Tree accuracy across max_depth values.

    Best depth is chosen strictly via Stratified K-Fold CV accuracy on the
    training set (preventing test-set leakage). Test accuracy is recorded
    solely for diagnostic visualization of overfitting.
    """
    cv = get_cv_splitter()
    rows = []

    for depth in depths:
        clf = DecisionTreeClassifier(
            criterion="gini",
            max_depth=depth,
            random_state=random_state,
        )
        clf.fit(X_train, y_train)

        cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="accuracy")
        train_acc = float(clf.score(X_train, y_train))
        test_acc = float(clf.score(X_test, y_test))
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())

        label = "None (Unconstrained)" if depth is None else str(depth)
        rows.append(
            {
                "max_depth_label": label,
                "max_depth": depth if depth is not None else -1,
                "actual_depth": int(clf.get_depth()),
                "n_leaves": int(clf.get_n_leaves()),
                "node_count": int(clf.tree_.node_count),
                "train_accuracy": train_acc,
                "cv_val_accuracy_mean": cv_mean,
                "cv_val_accuracy_std": cv_std,
                "test_accuracy": test_acc,
                "generalization_gap_cv": train_acc - cv_mean,
                "generalization_gap_test": train_acc - test_acc,
            }
        )

    df = pd.DataFrame(rows)

    # Select optimal finite depth by highest CV accuracy, breaking ties by shallower depth
    candidates = df[df["max_depth"] > 0].sort_values(
        by=["cv_val_accuracy_mean", "max_depth"],
        ascending=[False, True],
    )
    recommended_depth = int(candidates.iloc[0]["max_depth"])
    return df, recommended_depth


def tune_decision_tree(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> Tuple[DecisionTreeClassifier, Dict, float, float]:
    """Tune Decision Tree hyperparameters using Stratified K-Fold GridSearchCV."""
    cv = get_cv_splitter()
    base = DecisionTreeClassifier(random_state=random_state)
    grid = GridSearchCV(
        estimator=base,
        param_grid=DT_PARAM_GRID,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    # Measure clean refit time for the winning estimator
    timed_model = DecisionTreeClassifier(**grid.best_params_, random_state=random_state)
    start = time.perf_counter()
    timed_model.fit(X_train, y_train)
    fit_time_ms = (time.perf_counter() - start) * 1000.0

    return best_model, dict(grid.best_params_), float(grid.best_score_), fit_time_ms


def train_random_forest_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> Tuple[RandomForestClassifier, float]:
    """Train a baseline Random Forest classifier with default tree depth."""
    model = RandomForestClassifier(
        n_estimators=100,
        oob_score=True,
        random_state=random_state,
        n_jobs=-1,
    )
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time_ms = (time.perf_counter() - start) * 1000.0
    return model, fit_time_ms


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> Tuple[RandomForestClassifier, Dict, float, float]:
    """Tune Random Forest hyperparameters using Stratified K-Fold GridSearchCV."""
    cv = get_cv_splitter()
    base = RandomForestClassifier(random_state=random_state, n_jobs=-1, oob_score=True)
    grid = GridSearchCV(
        estimator=base,
        param_grid=RF_PARAM_GRID,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    timed_model = RandomForestClassifier(
        **grid.best_params_,
        random_state=random_state,
        n_jobs=-1,
        oob_score=True,
    )
    start = time.perf_counter()
    timed_model.fit(X_train, y_train)
    fit_time_ms = (time.perf_counter() - start) * 1000.0

    return best_model, dict(grid.best_params_), float(grid.best_score_), fit_time_ms


def inspect_tree_properties(model: DecisionTreeClassifier) -> Dict:
    """Extract structural properties of a fitted DecisionTreeClassifier."""
    return {
        "criterion": model.criterion,
        "max_depth_param": model.max_depth,
        "actual_depth": int(model.get_depth()),
        "n_leaves": int(model.get_n_leaves()),
        "node_count": int(model.tree_.node_count),
        "n_features_in": int(model.n_features_in_),
        "min_samples_split": int(model.min_samples_split),
        "min_samples_leaf": int(model.min_samples_leaf),
    }


def export_tree_artifacts(
    baseline_dt: DecisionTreeClassifier,
    tuned_dt: DecisionTreeClassifier,
    feature_names: list[str],
    target_names: list[str],
) -> None:
    """Export human-readable text rules and DOT files as Graphviz-free alternatives."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    baseline_rules = export_text(baseline_dt, feature_names=feature_names, show_weights=True)
    tuned_rules = export_text(tuned_dt, feature_names=feature_names, show_weights=True)

    rules_text = (
        "========================================\n"
        "BASELINE DECISION TREE (Unconstrained)\n"
        "========================================\n"
        f"{baseline_rules}\n"
        "========================================\n"
        "TUNED DECISION TREE (GridSearchCV)\n"
        "========================================\n"
        f"{tuned_rules}\n"
    )
    (RESULTS_DIR / "decision_tree_rules.txt").write_text(rules_text, encoding="utf-8")

    for name, tree_model in (
        ("decision_tree_baseline.dot", baseline_dt),
        ("decision_tree_tuned.dot", tuned_dt),
    ):
        dot_data = export_graphviz(
            tree_model,
            feature_names=feature_names,
            class_names=target_names,
            filled=True,
            rounded=True,
            special_characters=True,
        )
        (RESULTS_DIR / name).write_text(dot_data, encoding="utf-8")


def save_models(models: Dict[str, object]) -> None:
    """Persist fitted models to disk using joblib."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, MODELS_DIR / f"{name}.joblib")
