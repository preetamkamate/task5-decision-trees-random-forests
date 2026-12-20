"""Publication-quality visualizations saved to results/."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import plot_tree

from .config import RESULTS_DIR

# Global styling
sns.set_theme(style="whitegrid", context="notebook")
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
DPI = 200


def _save(fig: plt.Figure, filename: str, output_dir: Path = RESULTS_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_class_distribution(y: pd.Series, target_names: list[str]) -> Path:
    """Plot class counts and percentages for the Wine dataset."""
    counts = y.value_counts().sort_index()
    labels = [f"{name}\n(class {idx})" for idx, name in enumerate(target_names)]
    total = len(y)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars = ax.bar(labels, counts.values, color=PALETTE[: len(labels)], edgecolor="#222222", linewidth=0.8)

    for bar, count in zip(bars, counts.values):
        pct = count / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Wine Dataset Class Distribution (n = 178)", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Number of Samples", fontsize=11)
    ax.set_xlabel("Wine Cultivar", fontsize=11)
    ax.set_ylim(0, max(counts.values) * 1.2)
    sns.despine(ax=ax)
    return _save(fig, "01_class_distribution.png")


def plot_correlation_heatmap(X: pd.DataFrame) -> Path:
    """Plot lower-triangle Pearson correlation heatmap of the 13 wine features."""
    corr = X.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix — Wine Dataset", fontsize=14, fontweight="bold", pad=14)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    return _save(fig, "02_correlation_heatmap.png")


def plot_feature_relationships(X: pd.DataFrame, y: pd.Series, target_names: list[str]) -> Path:
    """Visualize key discriminative feature distributions and pairwise separation."""
    df = X.copy()
    df["Cultivar"] = y.map(lambda idx: target_names[idx])

    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))

    # Top-left: flavanoids vs color_intensity
    sns.scatterplot(
        data=df,
        x="flavanoids",
        y="color_intensity",
        hue="Cultivar",
        palette=PALETTE[:3],
        s=65,
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Flavanoids vs. Color Intensity", fontweight="bold")

    # Top-right: proline vs od280/od315_of_diluted_wines
    sns.scatterplot(
        data=df,
        x="proline",
        y="od280/od315_of_diluted_wines",
        hue="Cultivar",
        palette=PALETTE[:3],
        s=65,
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Proline vs. OD280/OD315", fontweight="bold")

    # Bottom-left: alcohol boxplot by cultivar
    sns.boxplot(
        data=df,
        x="Cultivar",
        y="alcohol",
        hue="Cultivar",
        palette=PALETTE[:3],
        legend=False,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Alcohol Distribution by Cultivar", fontweight="bold")

    # Bottom-right: proline boxplot by cultivar
    sns.boxplot(
        data=df,
        x="Cultivar",
        y="proline",
        hue="Cultivar",
        palette=PALETTE[:3],
        legend=False,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Proline Distribution by Cultivar", fontweight="bold")

    for ax in axes.flat:
        sns.despine(ax=ax)

    fig.suptitle("Exploratory Feature Relationships — Wine Dataset", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, "03_feature_relationships.png")


def plot_decision_tree_figure(
    model,
    feature_names: list[str],
    target_names: list[str],
    title: str,
    filename: str,
    figsize: tuple[int, int] = (18, 10),
    fontsize: int = 9,
) -> Path:
    """Render a fitted DecisionTreeClassifier using scikit-learn's plot_tree()."""
    fig, ax = plt.subplots(figsize=figsize)
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=target_names,
        filled=True,
        rounded=True,
        proportion=False,
        impurity=True,
        fontsize=fontsize,
        ax=ax,
    )
    ax.set_title(
        f"{title}\n(depth={model.get_depth()}, leaves={model.get_n_leaves()}, nodes={model.tree_.node_count})",
        fontsize=14,
        fontweight="bold",
        pad=16,
    )
    return _save(fig, filename)


def plot_overfitting_analysis(overfitting_df: pd.DataFrame, recommended_depth: int) -> Path:
    """Plot training, 5-fold CV validation, and test accuracy across max_depth."""
    plot_df = overfitting_df[overfitting_df["max_depth"] > 0].copy()
    x = plot_df["max_depth"].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Accuracy vs max_depth
    ax1.plot(x, plot_df["train_accuracy"], marker="o", linewidth=2.2, color="#1f77b4", label="Training Accuracy")
    ax1.plot(
        x,
        plot_df["cv_val_accuracy_mean"],
        marker="s",
        linewidth=2.2,
        color="#2ca02c",
        label="5-Fold CV Accuracy (Train Set)",
    )
    ax1.fill_between(
        x,
        plot_df["cv_val_accuracy_mean"] - plot_df["cv_val_accuracy_std"],
        plot_df["cv_val_accuracy_mean"] + plot_df["cv_val_accuracy_std"],
        color="#2ca02c",
        alpha=0.15,
        label="CV ± 1 Std Dev",
    )
    ax1.plot(
        x,
        plot_df["test_accuracy"],
        marker="^",
        linestyle="--",
        linewidth=1.8,
        color="#ff7f0e",
        label="Test Accuracy (Diagnostic)",
    )

    ax1.axvline(
        recommended_depth,
        color="#d62728",
        linestyle=":",
        linewidth=2,
        label=f"Recommended max_depth = {recommended_depth}",
    )

    ax1.set_title("Decision Tree Accuracy vs. max_depth", fontsize=12.5, fontweight="bold")
    ax1.set_xlabel("max_depth", fontsize=11)
    ax1.set_ylabel("Accuracy", fontsize=11)
    ax1.set_xticks(x)
    ax1.set_ylim(0.55, 1.04)
    ax1.legend(loc="lower right", fontsize=8.8)

    # Right: Generalization gap & number of leaves
    ax2.bar(
        x - 0.18,
        plot_df["generalization_gap_cv"],
        width=0.35,
        color="#9467bd",
        alpha=0.85,
        label="Train − CV Val Gap",
    )
    ax2.bar(
        x + 0.18,
        plot_df["generalization_gap_test"],
        width=0.35,
        color="#ff7f0e",
        alpha=0.85,
        label="Train − Test Gap",
    )
    ax2.axhline(0, color="#333333", linewidth=0.9)
    ax2.axvline(recommended_depth, color="#d62728", linestyle=":", linewidth=1.8)
    ax2.set_title("Generalization Gap (Overfitting Signal)", fontsize=12.5, fontweight="bold")
    ax2.set_xlabel("max_depth", fontsize=11)
    ax2.set_ylabel("Accuracy Gap (Train − Val/Test)", fontsize=11)
    ax2.set_xticks(x)
    ax2.legend(loc="upper left", fontsize=9)

    for ax in (ax1, ax2):
        sns.despine(ax=ax)

    fig.suptitle("Overfitting Analysis — Decision Tree Depth Sweep", fontsize=14.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save(fig, "06_overfitting_analysis.png")


def plot_confusion_matrices(eval_results: dict, target_names: list[str]) -> Path:
    """Plot confusion matrices side-by-side for all evaluated models."""
    model_names = list(eval_results.keys())
    n_models = len(model_names)
    fig, axes = plt.subplots(1, n_models, figsize=(4.5 * n_models, 4.3))
    if n_models == 1:
        axes = [axes]

    for ax, name in zip(axes, model_names):
        cm = np.array(eval_results[name]["confusion_matrix"])
        acc = eval_results[name]["test_accuracy"]
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"{name}\n(Test Acc: {acc:.3f})", fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlabel("Predicted Label", fontsize=9.5)
        ax.set_ylabel("True Label", fontsize=9.5)
        ax.grid(False)

    fig.suptitle("Confusion Matrices on Holdout Test Set (n = 45)", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    return _save(fig, "07_confusion_matrices.png")


def plot_feature_importance_comparison(fi_df: pd.DataFrame) -> Path:
    """Plot horizontal bar charts comparing MDI and Permutation importance."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), sharey=False)

    # Panel 1: Decision Tree MDI
    dt_df = fi_df.sort_values("dt_mdi_importance", ascending=True)
    axes[0].barh(dt_df["feature"], dt_df["dt_mdi_importance"], color="#1f77b4", edgecolor="#222222", linewidth=0.4)
    axes[0].set_title("Decision Tree (Tuned)\nMDI (Gini/Entropy) Importance", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Normalized Importance")
    for idx, val in enumerate(dt_df["dt_mdi_importance"]):
        if val > 0.005:
            axes[0].text(val + 0.006, idx, f"{val:.3f}", va="center", fontsize=8)

    # Panel 2: Random Forest MDI
    rf_df = fi_df.sort_values("rf_mdi_importance", ascending=True)
    axes[1].barh(rf_df["feature"], rf_df["rf_mdi_importance"], color="#2ca02c", edgecolor="#222222", linewidth=0.4)
    axes[1].set_title("Random Forest (Tuned)\nMDI Importance", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Normalized Importance")
    for idx, val in enumerate(rf_df["rf_mdi_importance"]):
        if val > 0.005:
            axes[1].text(val + 0.004, idx, f"{val:.3f}", va="center", fontsize=8)

    # Panel 3: Random Forest Permutation Importance (Test Set)
    perm_df = fi_df.sort_values("rf_perm_mean", ascending=True)
    axes[2].barh(
        perm_df["feature"],
        perm_df["rf_perm_mean"],
        xerr=perm_df["rf_perm_std"],
        color="#ff7f0e",
        edgecolor="#222222",
        linewidth=0.4,
        capsize=2.5,
        error_kw={"elinewidth": 1},
    )
    axes[2].axvline(0, color="#333333", linewidth=0.8)
    axes[2].set_title("Random Forest (Tuned)\nPermutation Importance (Test Set)", fontsize=11.5, fontweight="bold")
    axes[2].set_xlabel("Mean Accuracy Decrease (± Std)")

    for ax in axes:
        ax.tick_params(axis="y", labelsize=9)
        sns.despine(ax=ax)

    fig.suptitle("Feature Importance Comparison — Impurity vs. Permutation", fontsize=14.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save(fig, "08_feature_importance_comparison.png")


def plot_cv_comparison(cv_summary_df: pd.DataFrame, fold_details: dict) -> Path:
    """Plot Stratified 5-Fold CV mean ± std and per-fold distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    models = list(cv_summary_df["model"])
    x = np.arange(len(models))
    width = 0.36

    acc_means = cv_summary_df["accuracy_mean"].values
    acc_stds = cv_summary_df["accuracy_std"].values
    f1_means = cv_summary_df["f1_macro_mean"].values
    f1_stds = cv_summary_df["f1_macro_std"].values

    bars1 = ax1.bar(
        x - width / 2, acc_means, width, yerr=acc_stds, capsize=4, color="#1f77b4", label="Accuracy", edgecolor="#222222", linewidth=0.5
    )
    bars2 = ax1.bar(
        x + width / 2, f1_means, width, yerr=f1_stds, capsize=4, color="#2ca02c", label="F1-Score (Macro)", edgecolor="#222222", linewidth=0.5
    )

    for bar, mean, std in zip(bars1, acc_means, acc_stds):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            mean + std + 0.006,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    for bar, mean, std in zip(bars2, f1_means, f1_stds):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            mean + std + 0.006,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=15, ha="right", fontsize=9.5)
    ax1.set_ylim(0.75, 1.09)
    ax1.set_ylabel("Cross-Validation Score", fontsize=11)
    ax1.set_title("5-Fold Stratified CV — Mean ± Std Dev", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=9)

    # Right: Boxplot + stripplot of per-fold Accuracy
    fold_rows = []
    for model_name, metrics in fold_details.items():
        for fold_idx, score in enumerate(metrics["accuracy"], start=1):
            fold_rows.append({"Model": model_name, "Fold": fold_idx, "Accuracy": score})
    fold_df = pd.DataFrame(fold_rows)

    sns.boxplot(
        data=fold_df,
        x="Model",
        y="Accuracy",
        hue="Model",
        palette=PALETTE[: len(models)],
        legend=False,
        showfliers=False,
        width=0.5,
        ax=ax2,
    )
    sns.stripplot(
        data=fold_df,
        x="Model",
        y="Accuracy",
        color="#222222",
        size=6,
        alpha=0.8,
        ax=ax2,
    )
    ax2.set_ylim(0.75, 1.03)
    ax2.set_ylabel("Fold Accuracy", fontsize=11)
    ax2.set_xlabel("")
    ax2.tick_params(axis="x", rotation=15, labelsize=9.5)
    ax2.set_title("Per-Fold Accuracy Variance (Stability Check)", fontsize=12, fontweight="bold")

    for ax in (ax1, ax2):
        sns.despine(ax=ax)

    fig.suptitle("Stratified 5-Fold Cross-Validation Performance Comparison", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save(fig, "09_cv_performance_comparison.png")


def plot_model_comparison(comparison_df: pd.DataFrame) -> Path:
    """Plot summary comparison across holdout metrics and CV accuracy."""
    metrics = ["Test Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)", "CV Accuracy Mean"]
    models = comparison_df["Model"].tolist()
    x = np.arange(len(metrics))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(12, 5.6))

    for i, model_name in enumerate(models):
        vals = [comparison_df.loc[i, m] for m in metrics]
        offset = (i - (len(models) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=model_name,
            color=PALETTE[i % len(PALETTE)],
            edgecolor="#222222",
            linewidth=0.5,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0.75, 1.055)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Decision Tree vs. Random Forest — Overall Performance Summary", fontsize=13.5, fontweight="bold", pad=28)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=len(models),
        frameon=False,
        fontsize=9.5,
    )
    sns.despine(ax=ax)
    return _save(fig, "10_model_comparison.png")
