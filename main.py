"""End-to-end execution script for Decision Trees and Random Forests classification."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.config import CV_SPLITS, RANDOM_STATE, RESULTS_DIR, TEST_SIZE, ensure_directories
from src.data_loader import load_wine_dataset, split_data
from src.evaluate import (
    build_comparison_table,
    compute_feature_importance,
    evaluate_model,
    run_cross_validation,
)
from src.train import (
    export_tree_artifacts,
    inspect_tree_properties,
    run_overfitting_analysis,
    save_models,
    train_decision_tree_baseline,
    train_random_forest_baseline,
    tune_decision_tree,
    tune_random_forest,
)
from src.visualize import (
    plot_class_distribution,
    plot_confusion_matrices,
    plot_correlation_heatmap,
    plot_cv_comparison,
    plot_decision_tree_figure,
    plot_feature_importance_comparison,
    plot_feature_relationships,
    plot_model_comparison,
    plot_overfitting_analysis,
)


def main() -> None:
    ensure_directories()

    print("=" * 72)
    print("TASK 5: DECISION TREES AND RANDOM FORESTS FOR CLASSIFICATION")
    print("=" * 72)

    # 1. Dataset loading & analysis
    print("\n[1/7] Loading and analyzing the Wine dataset...")
    X, y, feature_names, target_names, dataset_summary = load_wine_dataset(save_csv=True)
    print(f"  Samples: {dataset_summary['n_samples']} | Features: {dataset_summary['n_features']} | Classes: {dataset_summary['n_classes']}")
    print(f"  Target classes: {target_names}")
    print(f"  Missing values: {dataset_summary['missing_values_total']} | Duplicates: {dataset_summary['duplicate_rows']}")
    print("  Class distribution:")
    for item in dataset_summary["class_distribution"]:
        print(f"    - {item['class_name']} (class {item['class_id']}): {item['count']} ({item['percentage']}%)")

    (RESULTS_DIR / "dataset_summary.json").write_text(
        json.dumps(dataset_summary, indent=2), encoding="utf-8"
    )

    # 2. Stratified train/test split (no data leakage)
    print(f"\n[2/7] Performing stratified train/test split (test_size={TEST_SIZE}, random_state={RANDOM_STATE})...")
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"  Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")
    print(f"  Train class counts: {y_train.value_counts().sort_index().to_dict()}")
    print(f"  Test class counts:  {y_test.value_counts().sort_index().to_dict()}")

    # 3. EDA plots
    print("\n[3/7] Generating EDA visualizations...")
    plot_class_distribution(y, target_names)
    plot_correlation_heatmap(X)
    plot_feature_relationships(X, y, target_names)

    # 4. Decision Tree baseline + overfitting analysis + tuning
    print("\n[4/7] Training Decision Trees and running overfitting analysis...")
    dt_baseline, dt_base_fit_ms = train_decision_tree_baseline(X_train, y_train)
    dt_base_props = inspect_tree_properties(dt_baseline)
    print(
        f"  Baseline DT -> depth={dt_base_props['actual_depth']}, "
        f"leaves={dt_base_props['n_leaves']}, nodes={dt_base_props['node_count']}, "
        f"fit_time={dt_base_fit_ms:.2f} ms"
    )

    overfitting_df, recommended_depth = run_overfitting_analysis(X_train, y_train, X_test, y_test)
    overfitting_df.to_csv(RESULTS_DIR / "overfitting_analysis.csv", index=False)
    print(f"  Recommended max_depth from 5-fold CV (train set only): {recommended_depth}")

    dt_tuned, dt_best_params, dt_cv_best_f1, dt_tuned_fit_ms = tune_decision_tree(X_train, y_train)
    dt_tuned_props = inspect_tree_properties(dt_tuned)
    print(f"  Tuned DT best params: {dt_best_params} (CV Macro F1={dt_cv_best_f1:.4f})")
    print(
        f"  Tuned DT    -> depth={dt_tuned_props['actual_depth']}, "
        f"leaves={dt_tuned_props['n_leaves']}, nodes={dt_tuned_props['node_count']}, "
        f"fit_time={dt_tuned_fit_ms:.2f} ms"
    )

    export_tree_artifacts(dt_baseline, dt_tuned, feature_names, target_names)

    # 5. Random Forest baseline + tuning
    print("\n[5/7] Training and tuning Random Forest classifiers...")
    rf_baseline, rf_base_fit_ms = train_random_forest_baseline(X_train, y_train)
    print(f"  Baseline RF -> n_estimators={rf_baseline.n_estimators}, OOB={rf_baseline.oob_score_:.4f}, fit_time={rf_base_fit_ms:.2f} ms")

    rf_tuned, rf_best_params, rf_cv_best_f1, rf_tuned_fit_ms = tune_random_forest(X_train, y_train)
    print(f"  Tuned RF best params: {rf_best_params} (CV Macro F1={rf_cv_best_f1:.4f})")
    print(f"  Tuned RF    -> OOB={rf_tuned.oob_score_:.4f}, fit_time={rf_tuned_fit_ms:.2f} ms")

    # Persist trained models
    save_models(
        {
            "decision_tree_baseline": dt_baseline,
            "decision_tree_tuned": dt_tuned,
            "random_forest_baseline": rf_baseline,
            "random_forest_tuned": rf_tuned,
        }
    )

    # 6. Evaluation, CV, and Feature Importance
    print("\n[6/7] Evaluating models, running Stratified 5-Fold CV, and computing feature importance...")
    models_map = {
        "Decision Tree (Baseline)": (dt_baseline, dt_base_fit_ms),
        "Decision Tree (Tuned)": (dt_tuned, dt_tuned_fit_ms),
        "Random Forest (Baseline)": (rf_baseline, rf_base_fit_ms),
        "Random Forest (Tuned)": (rf_tuned, rf_tuned_fit_ms),
    }

    eval_results = {}
    reports_text_blocks = []
    for name, (model, fit_ms) in models_map.items():
        res = evaluate_model(model, X_train, y_train, X_test, y_test, target_names, fit_ms, name)
        eval_results[name] = res
        reports_text_blocks.append(
            f"{'=' * 64}\n{name}\n{'=' * 64}\n{res['classification_report_text']}\n"
        )

    (RESULTS_DIR / "classification_reports.txt").write_text(
        "\n".join(reports_text_blocks), encoding="utf-8"
    )

    cv_models = {name: model for name, (model, _) in models_map.items()}
    cv_summary_df, fold_details = run_cross_validation(cv_models, X_train, y_train, n_splits=CV_SPLITS)
    cv_summary_df.to_csv(RESULTS_DIR / "cv_results.csv", index=False)

    comparison_df = build_comparison_table(eval_results, cv_summary_df)
    comparison_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    fi_df = compute_feature_importance(dt_tuned, rf_tuned, X_test, y_test, feature_names)
    fi_df.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    # Save structured metrics JSON
    metrics_payload = {
        "config": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cv_splits": CV_SPLITS,
            "train_samples": int(X_train.shape[0]),
            "test_samples": int(X_test.shape[0]),
        },
        "tree_properties": {
            "baseline": dt_base_props,
            "tuned": dt_tuned_props,
        },
        "recommended_max_depth_cv": recommended_depth,
        "best_params": {
            "decision_tree_tuned": dt_best_params,
            "decision_tree_cv_best_f1_macro": round(dt_cv_best_f1, 4),
            "random_forest_tuned": rf_best_params,
            "random_forest_cv_best_f1_macro": round(rf_cv_best_f1, 4),
        },
        "holdout_evaluation": eval_results,
        "cv_fold_scores": fold_details,
        "top_5_features_rf_mdi": fi_df[["feature", "rf_mdi_importance"]].head(5).to_dict(orient="records"),
        "top_5_features_dt_mdi": (
            fi_df[["feature", "dt_mdi_importance"]]
            .sort_values("dt_mdi_importance", ascending=False)
            .head(5)
            .to_dict(orient="records")
        ),
        "top_5_features_rf_perm": (
            fi_df[["feature", "rf_perm_mean", "rf_perm_std"]]
            .sort_values("rf_perm_mean", ascending=False)
            .head(5)
            .to_dict(orient="records")
        ),
    }
    (RESULTS_DIR / "metrics_summary.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    # 7. Generate model & evaluation visualizations
    print("\n[7/7] Generating model evaluation visualizations...")
    plot_decision_tree_figure(
        dt_baseline,
        feature_names,
        target_names,
        "Baseline Decision Tree (Unconstrained, Gini Impurity)",
        "04_decision_tree_baseline.png",
        figsize=(20, 10),
        fontsize=8,
    )
    plot_decision_tree_figure(
        dt_tuned,
        feature_names,
        target_names,
        f"Tuned Decision Tree (criterion={dt_best_params['criterion']}, max_depth={dt_best_params['max_depth']})",
        "05_decision_tree_tuned.png",
        figsize=(16, 8.5),
        fontsize=9,
    )
    plot_overfitting_analysis(overfitting_df, recommended_depth)
    plot_confusion_matrices(eval_results, target_names)
    plot_feature_importance_comparison(fi_df)
    plot_cv_comparison(cv_summary_df, fold_details)
    plot_model_comparison(comparison_df)

    # Print summary table
    print("\n" + "=" * 72)
    print("ACTUAL MODEL COMPARISON SUMMARY")
    print("=" * 72)
    print(comparison_df.to_string(index=False))
    print("\nTop 5 Features (Random Forest MDI):")
    for _, row in fi_df.head(5).iterrows():
        print(
            f"  - {row['feature']:30s} | RF MDI: {row['rf_mdi_importance']:.4f} "
            f"| DT MDI: {row['dt_mdi_importance']:.4f} | RF Perm: {row['rf_perm_mean']:.4f}"
        )
    print(f"\nAll plots, metrics, and models saved under: {Path(__file__).resolve().parent}")
    print("=" * 72)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
