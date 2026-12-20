"""Dataset loading, exploratory analysis, and stratified splitting."""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, RANDOM_STATE, TEST_SIZE


def load_wine_dataset(save_csv: bool = True) -> Tuple[pd.DataFrame, pd.Series, list[str], list[str], Dict]:
    """Load scikit-learn's Wine dataset and compute basic integrity checks.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (178 x 13).
    y : pd.Series
        Target vector (0, 1, 2).
    feature_names : list[str]
        Names of the 13 chemical features.
    target_names : list[str]
        Human-readable names of the 3 wine cultivars.
    summary : dict
        Dataset shape, missing values, duplicates, class distribution, and stats.
    """
    bunch = load_wine(as_frame=True)
    X = bunch.data.copy()
    y = bunch.target.copy()
    y.name = "target"
    feature_names = list(bunch.feature_names)
    target_names = [str(name) for name in bunch.target_names]

    full_df = X.copy()
    full_df["target"] = y
    full_df["class_name"] = y.map(lambda idx: target_names[idx])

    if save_csv:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        full_df.to_csv(DATA_DIR / "wine_dataset.csv", index=False)

    missing_per_feature = {col: int(cnt) for col, cnt in X.isna().sum().items()}
    total_missing = int(X.isna().sum().sum() + y.isna().sum())
    duplicate_rows = int(full_df.duplicated().sum())

    class_counts = y.value_counts().sort_index()
    class_distribution = [
        {
            "class_id": int(cls_id),
            "class_name": target_names[int(cls_id)],
            "count": int(cnt),
            "percentage": round(float(cnt / len(y) * 100), 2),
        }
        for cls_id, cnt in class_counts.items()
    ]

    summary = {
        "dataset_name": "UCI Wine Recognition Dataset (sklearn.datasets.load_wine)",
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(target_names)),
        "feature_names": feature_names,
        "target_names": target_names,
        "missing_values_total": total_missing,
        "missing_values_per_feature": missing_per_feature,
        "duplicate_rows": duplicate_rows,
        "class_distribution": class_distribution,
        "feature_dtypes": {col: str(dtype) for col, dtype in X.dtypes.items()},
        "numeric_summary": X.describe().round(3).to_dict(),
    }

    return X, y, feature_names, target_names, summary


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train/test splitting to preserve class proportions."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
