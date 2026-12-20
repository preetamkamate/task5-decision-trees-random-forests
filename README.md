# Decision Trees and Random Forests for Classification

**Elevate Labs AI & ML Internship — Task 5**

A complete, reproducible, GitHub-ready machine learning project implementing, diagnosing, tuning, visualizing, and comparing **Decision Tree** and **Random Forest** classifiers on Scikit-learn's real **Wine Recognition dataset** (`load_wine()`).

> All metrics, tables, and charts in this repository were produced by executing `main.py` directly on the real dataset—no synthetic data or fabricated numbers.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Objective](#objective)
- [Dataset Details](#dataset-details)
- [Technologies](#technologies)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Execution](#execution)
- [Methodology](#methodology)
  - [Preventing Data Leakage](#preventing-data-leakage)
  - [Decision Tree Classifier](#decision-tree-classifier)
  - [Random Forest Classifier](#random-forest-classifier)
- [Overfitting Analysis](#overfitting-analysis)
- [Cross-Validation Results](#cross-validation-results)
- [Feature Importance Interpretation](#feature-importance-interpretation)
- [Actual Model Comparison](#actual-model-comparison)
- [Visualizations](#visualizations)
- [Interview Questions & Answers](#interview-questions--answers)

---

## Project Overview

Tree-based algorithms remain among the most effective and widely deployed models for structured/tabular data. This project walks through the full supervised classification lifecycle:

1. Exploratory data analysis and integrity checks (shape, missing values, duplicates, class balance, correlations).
2. Leak-free stratified train/test splitting (`test_size=0.25`, `random_state=42`).
3. Baseline and `GridSearchCV`-tuned **DecisionTreeClassifier** models with structural inspection, `plot_tree()` visualization, text-rule exports, and DOT exports.
4. Systematic **overfitting analysis** sweeping `max_depth` from `1` to `10` plus unconstrained (`None`).
5. Baseline and `GridSearchCV`-tuned **RandomForestClassifier** models with Out-of-Bag (OOB) scoring.
6. Comprehensive evaluation: accuracy, macro/weighted precision, recall, F1-score, confusion matrices, classification reports, and timing.
7. **Stratified 5-Fold Cross-Validation** on the training set to measure generalization stability.
8. Dual **feature importance** analysis comparing **Mean Decrease in Impurity (MDI)** with **Permutation Importance**.

---

## Objective

Learn and implement tree-based machine learning models, analyze overfitting as a function of tree depth, visualize decision trees without requiring a native Graphviz binary, compare Random Forest ensemble performance against single Decision Trees, and critically interpret feature importance and its limitations.

---

## Dataset Details

- **Source:** UCI Wine Recognition Dataset via `sklearn.datasets.load_wine(as_frame=True)`
- **Saved Copy:** [`data/wine_dataset.csv`](data/wine_dataset.csv)
- **Samples:** `178`
- **Features:** `13` continuous physicochemical measurements (no missing values, no duplicate rows)
- **Target Classes (3 wine cultivars):**
  - `class_0`: `59` samples (`33.15%`)
  - `class_1`: `71` samples (`39.89%`)
  - `class_2`: `48` samples (`26.97%`)
- **Features:** `alcohol`, `malic_acid`, `ash`, `alcalinity_of_ash`, `magnesium`, `total_phenols`, `flavanoids`, `nonflavanoid_phenols`, `proanthocyanins`, `color_intensity`, `hue`, `od280/od315_of_diluted_wines`, `proline`

![Class Distribution](results/01_class_distribution.png)

---

## Technologies

- **Python 3.13** (compatible with Python 3.10+)
- **Scikit-learn** (`1.9.1`) — models, `GridSearchCV`, `StratifiedKFold`, `plot_tree`, `export_text`, `export_graphviz`, `permutation_importance`
- **Pandas** (`3.1.0`) & **NumPy** (`2.5.4`) — data handling and tabular reporting
- **Matplotlib** (`3.11.2`) & **Seaborn** (`0.13.2`) — publication-grade visualizations
- **Joblib** (`1.6.0`) — model persistence
- **Graphviz-free tree rendering:** Native `dot` is not installed in the execution environment, so tree diagrams are rendered via Scikit-learn's `plot_tree()` alongside exported human-readable rules (`results/decision_tree_rules.txt`) and DOT source files (`results/*.dot`).

---

## Project Structure

```text
task5-decision-trees-random-forests/
├── data/
│   └── wine_dataset.csv                     # Raw dataset copy saved from load_wine()
├── notebooks/
│   └── decision_trees_random_forests.ipynb  # Interactive walkthrough notebook
├── src/
│   ├── __init__.py
│   ├── config.py                            # Paths, seeds, CV splits, hyperparameter grids
│   ├── data_loader.py                       # Dataset loading, integrity checks, stratified split
│   ├── train.py                             # Training, depth sweep, GridSearchCV, tree exports
│   ├── evaluate.py                          # Metrics, CV, MDI & permutation importance, comparison
│   └── visualize.py                         # Publication-quality plots saved to results/
├── models/
│   ├── decision_tree_baseline.joblib
│   ├── decision_tree_tuned.joblib
│   ├── random_forest_baseline.joblib
│   └── random_forest_tuned.joblib
├── results/
│   ├── 01_class_distribution.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_feature_relationships.png
│   ├── 04_decision_tree_baseline.png
│   ├── 05_decision_tree_tuned.png
│   ├── 06_overfitting_analysis.png
│   ├── 07_confusion_matrices.png
│   ├── 08_feature_importance_comparison.png
│   ├── 09_cv_performance_comparison.png
│   ├── 10_model_comparison.png
│   ├── classification_reports.txt
│   ├── cv_results.csv
│   ├── dataset_summary.json
│   ├── decision_tree_baseline.dot
│   ├── decision_tree_rules.txt
│   ├── decision_tree_tuned.dot
│   ├── feature_importance.csv
│   ├── metrics_summary.json
│   ├── model_comparison.csv
│   └── overfitting_analysis.csv
├── .gitignore
├── main.py                                  # End-to-end executable pipeline
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone <your-repo-url>
cd task5-decision-trees-random-forests
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Execution

Run the complete end-to-end pipeline:

```bash
python3 main.py
```

This loads the Wine dataset, performs EDA, runs stratified splitting, sweeps `max_depth` for overfitting analysis, tunes both models with `GridSearchCV` (training set only), runs Stratified 5-Fold Cross-Validation, computes MDI and Permutation feature importances, exports model artifacts to `models/`, and writes all plots, CSVs, JSON summaries, and reports to `results/`.

To explore interactively in Jupyter:

```bash
jupyter notebook notebooks/decision_trees_random_forests.ipynb
```

---

## Methodology

### Preventing Data Leakage
- **Stratified Split First:** Data is split into **133 training samples** (`{0: 44, 1: 53, 2: 36}`) and **45 holdout test samples** (`{0: 15, 1: 18, 2: 12}`) *before* any model selection, depth sweep, or hyperparameter tuning.
- **No Scaling Needed:** Decision Trees and Random Forests split on rank-order thresholds, so they are invariant to monotonic feature scaling (no `StandardScaler` is applied). For linear/distance models, scaling would be placed inside a `Pipeline` fit strictly on training folds.
- **Train-Only Validation:** Both the recommended `max_depth` in the overfitting sweep and all `GridSearchCV` hyperparameter searches optimize **only** Stratified 5-Fold CV on `(X_train, y_train)`. Test accuracy is never used to choose hyperparameters.

### Decision Tree Classifier
A Decision Tree recursively partitions the feature space using axis-aligned threshold rules (e.g., `flavanoids <= 1.575`). At each node, it greedily selects the `(feature, threshold)` pair that maximizes impurity reduction:
- **Gini Impurity** (used in the baseline tree): $G = 1 - \sum_k p_k^2$
- **Entropy / Information Gain** (selected by `GridSearchCV` for the tuned tree): $H = -\sum_k p_k \log_2(p_k)$

**Observed tree structures:**

| Model | Criterion | `max_depth` Param | Actual Depth | Leaves | Nodes |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Decision Tree (Baseline) | `gini` | `None` (Unconstrained) | `4` | `8` | `15` |
| Decision Tree (Tuned) | `entropy` | `3` | `3` | `6` | `11` |

Tuned Decision Tree best parameters (5-fold CV Macro F1 = `0.9351`):
`{'criterion': 'entropy', 'max_depth': 3, 'min_samples_leaf': 2, 'min_samples_split': 2}`

Human-readable split rules for both trees are saved in [`results/decision_tree_rules.txt`](results/decision_tree_rules.txt).

![Tuned Decision Tree](results/05_decision_tree_tuned.png)

### Random Forest Classifier
A Random Forest applies **bagging (bootstrap aggregating)** combined with **random feature subsampling**:
1. Draws $B$ bootstrap samples (sampling with replacement) from the training set.
2. Trains an independent Decision Tree on each bootstrap sample, considering only a random subset of features (`max_features='sqrt'` or `'log2'`) at each split to **decorrelate** the trees.
3. Aggregates class predictions across all trees via majority vote / averaged probabilities.

Because the ensemble averages many low-bias, high-variance, weakly correlated trees, variance drops sharply without substantially increasing bias. Roughly ~36.8% of training samples are omitted from each bootstrap draw, enabling built-in **Out-of-Bag (OOB)** validation:
- **Baseline Random Forest** (`n_estimators=100`, unconstrained depth): OOB Score = **`0.9699`**
- **Tuned Random Forest** (`{'max_depth': 3, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 100}`): OOB Score = **`0.9624`**, CV Macro F1 = **`0.9854`**

---

## Overfitting Analysis

Training accuracy, Stratified 5-Fold CV validation accuracy (train set only), and diagnostic test accuracy across `max_depth` values (Gini criterion):

| `max_depth` | Actual Depth | Leaves | Train Acc | 5-Fold CV Acc (Mean ± Std) | Test Acc (Diagnostic) | Train − CV Gap |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | 1 | 2 | 0.6617 | 0.6393 ± 0.0488 | 0.6000 | +0.0223 |
| `2` | 2 | 4 | 0.9398 | 0.8875 ± 0.0325 | 0.8667 | +0.0524 |
| **`3`** | **3** | **7** | **0.9925** | **0.9103 ± 0.0550** | **0.9556** | **+0.0822** |
| `4` | 4 | 8 | 1.0000 | 0.9026 ± 0.0554 | 0.9556 | +0.0974 |
| `5–10 / None` | 4 | 8 | 1.0000 | 0.9026 ± 0.0554 | 0.9556 | +0.0974 |

**Key takeaway:**
- At `max_depth=1`, the tree **underfits** severely (`0.6617` train / `0.6393` CV).
- At `max_depth=3`, CV validation peaks at **`0.9103`** (`7` leaves).
- Beyond depth `3`, the tree grows one extra split (to depth `4`, `8` leaves) to memorize the final training point, pushing training accuracy to **`1.0000`** while CV accuracy *drops* to `0.9026` and the Train − CV gap widens to **`+0.0974`**. That confirms depth `3` as the validation-optimal complexity limit.

![Overfitting Analysis](results/06_overfitting_analysis.png)

---

## Cross-Validation Results

Stratified 5-Fold Cross-Validation (`shuffle=True`, `random_state=42`) performed on the 133-sample training set:

| Model | CV Accuracy (Mean ± Std) | CV Precision Macro | CV Recall Macro | CV F1 Macro (Mean ± Std) | Fold Accuracies |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Decision Tree (Baseline) | `0.9026 ± 0.0554` | `0.9124 ± 0.0526` | `0.9037 ± 0.0547` | `0.9052 ± 0.0537` | `[0.8148, 0.8889, 0.9630, 0.9615, 0.8846]` |
| Decision Tree (Tuned) | `0.9325 ± 0.0491` | `0.9399 ± 0.0481` | `0.9351 ± 0.0462` | `0.9351 ± 0.0472` | `[0.8519, 0.9259, 1.0000, 0.9615, 0.9231]` |
| Random Forest (Baseline) | **`0.9852 ± 0.0296`** | **`0.9850 ± 0.0300`** | **`0.9879 ± 0.0242`** | **`0.9854 ± 0.0292`** | `[0.9259, 1.0000, 1.0000, 1.0000, 1.0000]` |
| Random Forest (Tuned) | **`0.9852 ± 0.0296`** | **`0.9850 ± 0.0300`** | **`0.9879 ± 0.0242`** | **`0.9854 ± 0.0292`** | `[0.9259, 1.0000, 1.0000, 1.0000, 1.0000]` |

**Why Cross-Validation matters here:** On a small 45-sample holdout test set, a single misclassified wine shifts accuracy by **2.22%**. Stratified K-Fold CV tests every model across 5 balanced partitions, revealing both higher expected accuracy and far lower variance for Random Forest (`±0.0296` vs. `±0.0554` for the baseline tree).

![CV Performance Comparison](results/09_cv_performance_comparison.png)

---

## Feature Importance Interpretation

Top features ranked by **Random Forest MDI (Mean Decrease in Impurity)** alongside **Tuned Decision Tree MDI** and **Random Forest Permutation Importance** (30 repeats on the holdout test set):

| Rank | Feature | RF MDI | DT MDI (Tuned) | RF Permutation (Mean ± Std) |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `flavanoids` | `0.1769` | `0.4220` | `0.0333 ± 0.0248` |
| 2 | `color_intensity` | `0.1739` | `0.0000` | `0.0378 ± 0.0244` |
| 3 | `alcohol` | `0.1532` | `0.3229` | **`0.0741 ± 0.0386`** |
| 4 | `proline` | `0.1261` | `0.0000` | `0.0393 ± 0.0212` |
| 5 | `hue` | `0.1072` | `0.1689` | `0.0104 ± 0.0111` |
| 6 | `od280/od315_of_diluted_wines` | `0.0929` | `0.0000` | `-0.0089 ± 0.0109` |

Full table: [`results/feature_importance.csv`](results/feature_importance.csv).

**What feature importance means & its limitations:**
- **MDI (Impurity importance)** measures the total normalized reduction in Gini/Entropy contributed by splits on each feature during *training*. It is fast to compute, **but**:
  1. It is biased toward continuous/high-cardinality features that offer more candidate split thresholds.
  2. It splits credit arbitrarily among **correlated features** (notice how the tuned single Decision Tree assigns `0.0000` to `color_intensity`, `proline`, and `od280/od315`, even though they are highly informative—Random Forest distributes importance more evenly across correlated predictors).
  3. It reflects *training* splits, not guaranteed out-of-sample generalization gain.
- **Permutation Importance** measures the drop in test-set accuracy when a feature's values are randomly shuffled. Here it elevates **`alcohol` (`0.0741`)** above `flavanoids` (`0.0333`), though strongly correlated features (`od280/od315` and `total_phenols`) can show near-zero or slightly negative scores when backup features compensate during permutation.
- **Correlation ≠ Causation:** Feature importance explains *which signals the model relied on*, not causal chemistry.

![Feature Importance Comparison](results/08_feature_importance_comparison.png)

---

## Actual Model Comparison

| Model | Train Acc | Test Acc | Precision (Macro) | Recall (Macro) | F1 (Macro) | CV Acc (Mean ± Std) | OOB Score | Test Errors | Fit Time (ms) | Predict Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree (Baseline) | `1.0000` | `0.9556` | `0.9667` | `0.9500` | `0.9565` | `0.9026 ± 0.0554` | — | `2 / 45` | `2.389` | `0.591` |
| Decision Tree (Tuned) | `0.9774` | `0.8889` | `0.8944` | `0.8981` | `0.8914` | `0.9325 ± 0.0491` | — | `5 / 45` | `1.091` | `0.536` |
| **Random Forest (Baseline)** | `1.0000` | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.9852 ± 0.0296`** | **`0.9699`** | **`0 / 45`** | `84.419` | `59.874` |
| **Random Forest (Tuned)** | `1.0000` | `0.9778` | `0.9792` | `0.9815` | `0.9797` | **`0.9852 ± 0.0296`** | `0.9624` | `1 / 45` | `79.102` | `14.930` |

### Analysis & Trade-offs
1. **Which model performed better?** **Random Forest** decisively outperformed both Decision Tree models on every reliable generalization metric: **+5.27% to +8.26% higher CV accuracy** (`0.9852` vs. `0.9325` / `0.9026`), nearly **half the CV standard deviation** (`0.0296` vs. `0.0491` / `0.0554`), and `0–1` test errors vs. `2–5`.
2. **Honest note on Tuned vs. Baseline Decision Tree:** Tuning improved the Decision Tree's **5-fold CV accuracy** from `0.9026` to **`0.9325`** (reducing fold variance), yet its single holdout test score fell from `0.9556` (2 errors) to `0.8889` (5 errors). On a 45-sample test set, 3 samples swing accuracy by 6.67%—a concrete demonstration of why **single Decision Trees are high-variance** and why we must *not* peek at the test set to pick a model.
3. **Why Random Forest reduces variance:** Averaging predictions from `100` bootstrapped trees trained with random feature subsets (`max_features='sqrt'`) cancels out individual tree errors caused by noisy splits.
4. **Interpretability:** A single pruned tree can be read directly as 6 if-then rules (`results/05_decision_tree_tuned.png`). A Random Forest aggregates 100 trees, so interpretation relies on global importance (MDI/Permutation) or local post-hoc methods (SHAP/LIME).
5. **Computational cost:** Single Decision Trees train in **~1–2 ms** and predict in **< 0.6 ms**. Random Forest (`100` trees) took **~79–84 ms** to train and **~15–60 ms** to predict on 45 rows (predict latency includes `joblib`/`n_jobs=-1` thread dispatch overhead on tiny batches).
6. **Pros & Cons Summary:**
   - **Decision Tree:** Fast, transparent, easy to audit, handles non-linearities, no scaling needed — *but* high variance, unstable splits, prone to overfitting.
   - **Random Forest:** High accuracy, low variance, robust to noise/outliers, built-in OOB estimate, handles feature interactions effortlessly — *but* slower, larger memory footprint, less directly interpretable.

![Model Comparison Summary](results/10_model_comparison.png)

---

## Visualizations

All generated charts are saved under [`results/`](results/):
1. `01_class_distribution.png` — Wine cultivar sample counts and percentages.
2. `02_correlation_heatmap.png` — Lower-triangle Pearson correlation heatmap across all 13 features.
3. `03_feature_relationships.png` — Pairwise scatter plots (`flavanoids` vs. `color_intensity`, `proline` vs. `od280/od315`) and boxplots (`alcohol`, `proline`).
4. `04_decision_tree_baseline.png` — Unconstrained Gini Decision Tree rendered via `plot_tree()`.
5. `05_decision_tree_tuned.png` — Pruned Entropy Decision Tree (`max_depth=3`) rendered via `plot_tree()`.
6. `06_overfitting_analysis.png` — Train vs. 5-Fold CV vs. Test accuracy and generalization gap across `max_depth`.
7. `07_confusion_matrices.png` — Side-by-side holdout confusion matrices for all 4 models.
8. `08_feature_importance_comparison.png` — Horizontal bar charts comparing DT MDI, RF MDI, and RF Permutation Importance.
9. `09_cv_performance_comparison.png` — 5-Fold Stratified CV mean ± std bar plot and per-fold variance boxplot.
10. `10_model_comparison.png` — Overall summary across holdout metrics and CV accuracy.

![Confusion Matrices](results/07_confusion_matrices.png)

---

## Interview Questions & Answers

**Q1. How does a Decision Tree decide where to split at each node?**  
It performs a greedy search over all candidate `(feature, threshold)` pairs and chooses the split that maximizes impurity reduction—measured using Gini Impurity, Entropy (Information Gain), or Log Loss.

**Q2. Why do Decision Trees tend to overfit?**  
Without constraints (`max_depth`, `min_samples_leaf`, `ccp_alpha`), a tree keeps splitting until every leaf is pure, memorizing noise and rare edge cases in the training data.

**Q3. How does Random Forest reduce overfitting compared to a single Decision Tree?**  
It uses **bagging** (training each tree on a different bootstrap sample) plus **feature bagging** (sampling a random subset of features at every split). This decorrelates the trees so their individual errors cancel out when averaged, dramatically lowering variance.

**Q4. What is the difference between Bagging and Boosting?**  
Bagging (e.g., Random Forest) trains independent trees **in parallel** to reduce **variance**. Boosting (e.g., Gradient Boosting, XGBoost) trains shallow trees **sequentially**, each correcting the previous trees' residual errors, primarily reducing **bias**.

**Q5. What is Out-of-Bag (OOB) error?**  
Each bootstrap draw leaves out roughly ~36.8% of the training samples. Evaluating each tree on its omitted ("out-of-bag") samples provides an unbiased validation estimate without a separate validation split.

**Q6. Do Decision Trees or Random Forests require feature scaling?**  
No. Axis-aligned threshold splits depend only on feature ordering (monotonic transformations don't change split points or accuracy).

**Q7. What are the main limitations of Gini/MDI feature importance?**  
It favors high-cardinality continuous features, dilutes importance across correlated predictors, and reflects training-set splits rather than out-of-sample impact. Permutation importance or SHAP values are stronger complements.

**Q8. Why is Stratified K-Fold CV preferred over a single train/test split for small datasets?**  
It preserves class proportions in every fold and evaluates the model across all folds, reducing dependence on a lucky or unlucky split and quantifying performance variance (`mean ± std`).
