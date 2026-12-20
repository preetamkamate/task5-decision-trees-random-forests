"""Central configuration for paths, reproducibility, and experiment parameters."""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Reproducibility and splitting
RANDOM_STATE = 42
TEST_SIZE = 0.25
CV_SPLITS = 5

# Overfitting sweep depths (None = unconstrained)
DEPTH_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, None]

# Hyperparameter grid for Random Forest tuning (on training set only)
RF_PARAM_GRID = {
    "n_estimators": [50, 100, 200, 300],
    "max_depth": [3, 5, 8, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", "log2"],
}

# Hyperparameter grid for Decision Tree tuning (on training set only)
DT_PARAM_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [2, 3, 4, 5, 6, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}


def ensure_directories() -> None:
    """Create output directories if they do not exist."""
    for directory in (DATA_DIR, MODELS_DIR, RESULTS_DIR, NOTEBOOKS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
