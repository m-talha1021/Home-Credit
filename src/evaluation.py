"""Phase 5 — evaluation, threshold optimisation, calibration and error analysis."""
from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import Config
from .modeling import FittedModel
from .utils import LOG, save_fig, save_json, save_table

MODEL_COLORS = {
    "LogReg-Vanilla": "#7F7F7F",
    "LogReg-L2-Balanced": "#2E86AB",
    "LogReg-L1-Balanced": "#56B4E9",
    "LogReg-L2-SMOTE": "#8E6C8A",
    "DecisionTree-Balanced": "#8D99AE",
    "RandomForest-Balanced": "#E69F00",
    "GradientBoosting": "#D1495B",
}


def metrics_at_threshold(y: pd.Series | np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_arr = np.asarray(y).astype(int)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_arr, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_arr, prob)),
        "pr_auc": float(average_precision_score(y_arr, prob)),
        "precision_1": float(precision_score(y_arr, pred, zero_division=0)),
        "recall_1": float(recall_score(y_arr, pred, zero_division=0)),
        "f1_1": float(f1_score(y_arr, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_arr, pred)),
        "specificity": float(tn / max(tn + fp, 1)),
        "balanced_accuracy": float(0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))),
        "log_loss": float(log_loss(y_arr, np.clip(prob, 1e-6, 1 - 1e-6))),
        "brier": float(brier_score_loss(y_arr, prob)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "n": int(len(y_arr)),
    }


def build_threshold_table(y: pd.Series, prob: np.ndarray) -> pd.DataFrame:
    thresholds = np.unique(np.round(np.linspace(0.01, 0.99, 197), 4))
    rows = []
    y_arr = np.asarray(y).astype(int)
    for th in thresholds:
        pred = (prob >= th).astype(int)
        rows.append({
            "threshold": float(th),
            "precision": float(precision_score(y_arr, pred, zero_division=0)),
            "recall": float(recall_score(y_arr, pred, zero_division=0)),
            "f1": float(f1_score(y_arr, pred, zero_division=0)),
            "predicted_positive_rate": float(pred.mean()),
        })
    return pd.DataFrame(rows)


def tune_threshold(y: pd.Series, prob: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Maximise class-1 F1 on the validation split."""
    table = build_threshold_table(y, prob)
    best = table.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]
    return float(best["threshold"]), table


def bootstrap_auc_ci(
    y: pd.Series | np.ndarray,
    prob: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y).astype(int)
    n = len(y_arr)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_arr[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_arr[idx], prob[idx]))
    if not scores:
        return float("nan"), float("nan")
    return float(np.quantile(scores, alpha / 2)), float(np.quantile(scores, 1 - alpha / 2))


def evaluate_models(
    fitted: dict[str, FittedModel],
    y_val: pd.Series,
    y_test: pd.Series,
    test_ids: pd.Series,
    config: Config,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    all_metrics: dict[str, Any] = {}
    prediction_frame = pd.DataFrame({"SK_ID_CURR": np.asarray(test_ids)})

    for key, fm in fitted.items():
        threshold, threshold_table = tune_threshold(y_val, fm.val_prob)
        fm.threshold = threshold
        fm.val_metrics = metrics_at_threshold(y_val, fm.val_prob, threshold)
        fm.val_metrics_default = metrics_at_threshold(y_val, fm.val_prob, 0.5)
        fm.test_metrics = metrics_at_threshold(y_test, fm.test_prob, threshold)
        fm.test_metrics_default = metrics_at_threshold(y_test, fm.test_prob, 0.5)
        ci_low, ci_high = bootstrap_auc_ci(y_test, fm.test_prob, n_boot=500, seed=config.seed)

        save_table(
            threshold_table,
            config.tab(f"threshold_curve_{key}.csv"),
        )

        row = {
            "Model Key": key,
            "Model Name": fm.spec.name,
            "Family": fm.spec.family,
            "Imbalance Handling": fm.spec.imbalance,
            "CV ROC-AUC Mean": fm.cv.get("roc_auc_mean", np.nan),
            "CV ROC-AUC Std": fm.cv.get("roc_auc_std", np.nan),
            "Test ROC-AUC": fm.test_metrics["roc_auc"],
            "Test ROC-AUC 95% CI Low": ci_low,
            "Test ROC-AUC 95% CI High": ci_high,
            "Test PR-AUC": fm.test_metrics["pr_auc"],
            "Precision @0.50": fm.test_metrics_default["precision_1"],
            "Recall @0.50": fm.test_metrics_default["recall_1"],
            "F1 @0.50": fm.test_metrics_default["f1_1"],
            "Tuned Threshold": threshold,
            "Precision @Tuned": fm.test_metrics["precision_1"],
            "Recall @Tuned": fm.test_metrics["recall_1"],
            "F1 @Tuned": fm.test_metrics["f1_1"],
            "Log-Loss @Tuned": fm.test_metrics["log_loss"],
            "Brier @Tuned": fm.test_metrics["brier"],
            "Specificity @Tuned": fm.test_metrics["specificity"],
            "Balanced Accuracy @Tuned": fm.test_metrics["balanced_accuracy"],
            "Notes": fm.spec.notes,
        }
        rows.append(row)
        all_metrics[key] = {
            "name": fm.spec.name, "family": fm.spec.family,
            "imbalance": fm.spec.imbalance, "notes": fm.spec.notes,
            "cv": fm.cv, "threshold": threshold,
            "validation": fm.val_metrics, "validation_at_0.5": fm.val_metrics_default,
            "test": fm.test_metrics, "test_at_0.5": fm.test_metrics_default,
            "auc_ci_95": [ci_low, ci_high],
        }

        prediction_frame[f"{key}__prob"] = fm.test_prob
        LOG.info(
            "%-42s test AUC %.5f | F1@0.5 %.4f | F1@%.2f %.4f | logloss %.4f",
            fm.spec.name, fm.test_metrics["roc_auc"],
            fm.test_metrics_default["f1_1"], threshold,
            fm.test_metrics["f1_1"], fm.test_metrics["log_loss"],
        )

    prediction_frame["y_true"] = np.asarray(y_test)
    comparison = pd.DataFrame(rows)
    # Rank by cross-validated ROC-AUC so that the held-out test set remains a
    # genuinely untouched final evaluation.  If CV was skipped, fall back to
    # the test score (and say so in the report footer).
    if comparison["CV ROC-AUC Mean"].notna().any():
        comparison = comparison.sort_values(
            ["CV ROC-AUC Mean", "Test ROC-AUC"], ascending=[False, False]
        )
    else:
        comparison = comparison.sort_values("Test ROC-AUC", ascending=False)
    comparison = comparison.reset_index(drop=True)
    comparison.insert(0, "Rank", np.arange(1, len(comparison) + 1))
    save_table(comparison, config.tab("model_comparison.csv"))
    save_json(all_metrics, config.tab("model_metrics.json"))
    save_table(prediction_frame, config.pred("test_predictions.csv"))
    return comparison, all_metrics


def plot_model_comparison(comparison: pd.DataFrame, config: Config) -> None:
    df = comparison.sort_values("Test ROC-AUC")
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    err_low = df["Test ROC-AUC"] - df["Test ROC-AUC 95% CI Low"]
    err_high = df["Test ROC-AUC 95% CI High"] - df["Test ROC-AUC"]
    colors = [MODEL_COLORS.get(k, "#4C72B0") for k in df["Model Key"]]
    ax.barh(y, df["Test ROC-AUC"], xerr=[err_low, err_high], color=colors, alpha=0.9,
            error_kw={"ecolor": "#333333", "capsize": 3, "lw": 1})
    for i, (auc, name, f1) in enumerate(zip(df["Test ROC-AUC"], df["Model Name"], df["F1 @Tuned"])):
        ax.text(auc - 0.012, i, f"{auc:.4f}  (F1={f1:.3f})", va="center", ha="right",
                fontsize=8, color="white", fontweight="bold")
    ax.set_yticks(y, df["Model Name"], fontsize=8)
    ax.set_xlim(df["Test ROC-AUC 95% CI Low"].min() - 0.04, 1.0)
    ax.set_xlabel("Held-out test ROC-AUC (95% bootstrap CI)")
    ax.set_title("Model leaderboard — held-out test performance")
    save_fig(fig, config.fig("model_02_comparison.png"))


def plot_roc_pr_curves(
    fitted: dict[str, FittedModel], y_test: pd.Series, config: Config
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    for key, fm in fitted.items():
        color = MODEL_COLORS.get(key, "#4C72B0")
        fpr, tpr, _ = roc_curve(y_test, fm.test_prob)
        auc = roc_auc_score(y_test, fm.test_prob)
        axes[0].plot(fpr, tpr, lw=1.7, color=color,
                     label=f"{key.replace('LogReg-', 'LogReg ')} (AUC {auc:.3f})")
        precision, recall, _ = precision_recall_curve(y_test, fm.test_prob)
        ap = average_precision_score(y_test, fm.test_prob)
        axes[1].plot(recall, precision, lw=1.7, color=color,
                     label=f"{key.replace('LogReg-', 'LogReg ')} (AP {ap:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves — held-out test")
    axes[0].legend(fontsize=6.8, loc="lower right")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)

    baseline = np.asarray(y_test).mean()
    axes[1].axhline(baseline, color="black", ls="--", lw=0.8, label=f"Prevalence {baseline:.3f}")
    axes[1].set_xlabel("Recall (class 1)")
    axes[1].set_ylabel("Precision (class 1)")
    axes[1].set_title("Precision–Recall curves — held-out test")
    axes[1].legend(fontsize=6.8, loc="upper right")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    save_fig(fig, config.fig("model_03_roc_pr_curves.png"))


def plot_calibration(
    fitted: dict[str, FittedModel], y_test: pd.Series, comparison: pd.DataFrame, config: Config
) -> None:
    top_keys = comparison.head(3)["Model Key"].tolist()
    if "LogReg-L2-Balanced" not in top_keys:
        top_keys.append("LogReg-L2-Balanced")
    if "LogReg-Vanilla" not in top_keys:
        top_keys.append("LogReg-Vanilla")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for key in top_keys:
        fm = fitted[key]
        prob_true, prob_pred = calibration_curve(y_test, fm.test_prob, n_bins=12, strategy="quantile")
        axes[0].plot(prob_pred, prob_true, marker="o", ms=4, lw=1.6,
                     color=MODEL_COLORS.get(key, "#4C72B0"), label=key)
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_xlabel("Mean predicted probability")
    axes[0].set_ylabel("Observed default rate")
    axes[0].set_title("Calibration (reliability) curves — test")
    axes[0].legend(fontsize=7)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)

    df = comparison.sort_values("Brier @Tuned")
    axes[1].barh(df["Model Key"], df["Brier @Tuned"],
                 color=[MODEL_COLORS.get(k, "#4C72B0") for k in df["Model Key"]])
    for i, v in enumerate(df["Brier @Tuned"]):
        axes[1].text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=8)
    axes[1].set_xlabel("Brier score (lower is better)")
    axes[1].set_title("Probabilistic calibration across models")
    axes[1].tick_params(axis="y", labelsize=8)
    save_fig(fig, config.fig("model_04_calibration.png"))


def plot_confusion_matrices(
    fitted: dict[str, FittedModel], y_test: pd.Series, comparison: pd.DataFrame, config: Config
) -> None:
    keys = comparison.head(4)["Model Key"].tolist()
    fig, axes = plt.subplots(1, len(keys), figsize=(4.0 * len(keys), 3.8))
    if len(keys) == 1:
        axes = [axes]
    for ax, key in zip(axes, keys):
        fm = fitted[key]
        pred = (fm.test_prob >= fm.threshold).astype(int)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        im = ax.imshow(cm, cmap="Blues")
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, f"{value:,}", ha="center", va="center",
                    color="white" if value > cm.max() / 2 else "black", fontsize=11)
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["True 0", "True 1"])
        ax.set_title(f"{key}\nthreshold={fm.threshold:.2f}", fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion matrices at validation-tuned thresholds (held-out test)", y=1.03)
    save_fig(fig, config.fig("model_05_confusion_matrices.png"))


def plot_threshold_analysis(best: FittedModel, y_val: pd.Series, config: Config) -> None:
    table = build_threshold_table(y_val, best.val_prob)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(table["threshold"], table["precision"], label="Precision", color="#2E86AB")
    ax.plot(table["threshold"], table["recall"], label="Recall", color="#D1495B")
    ax.plot(table["threshold"], table["f1"], label="F1", color="#2A9D8F", lw=2)
    ax.axvline(best.threshold, color="black", ls="--", lw=1,
               label=f"Selected threshold = {best.threshold:.2f}")
    ax.axvline(0.5, color="#999999", ls=":", lw=1, label="Default 0.50")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Threshold optimisation on validation — {best.spec.name}")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    save_fig(fig, config.fig("model_06_threshold_optimisation.png"))


def error_analysis(
    best: FittedModel,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_ids: pd.Series,
    config: Config,
) -> dict[str, Any]:
    """Profile false positives / false negatives and cost-sensitive decisions."""
    pred = (best.test_prob >= best.threshold).astype(int)
    y_arr = np.asarray(y_test).astype(int)
    tp = (pred == 1) & (y_arr == 1)
    fp = (pred == 1) & (y_arr == 0)
    fn = (pred == 0) & (y_arr == 1)
    tn = (pred == 0) & (y_arr == 0)

    summary = {
        "model": best.spec.name,
        "threshold": best.threshold,
        "tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum()), "tn": int(tn.sum()),
        "false_negative_rate": float(fn.sum() / max(tp.sum() + fn.sum(), 1)),
        "false_positive_rate": float(fp.sum() / max(fp.sum() + tn.sum(), 1)),
        "precision": float(tp.sum() / max(tp.sum() + fp.sum(), 1)),
        "recall": float(tp.sum() / max(tp.sum() + fn.sum(), 1)),
    }
    save_json(summary, config.tab("error_summary.json"))

    # Feature profile by error quadrant
    key_features = [f for f in [
        "AGE_YEARS", "EMPLOYED_YEARS", "AMT_INCOME_TOTAL", "AMT_CREDIT",
        "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "EXT_SOURCE_MEAN",
        "N_MISSING",
    ] if f in X_test.columns]
    frame = X_test[key_features].copy()
    frame["quadrant"] = np.select(
        [tp, fp, fn, tn],
        ["True positive", "False positive", "False negative", "True negative"],
        default="Unknown",
    )
    profile = frame.groupby("quadrant")[key_features].median().T
    profile["overall_median"] = frame[key_features].median()
    save_table(profile.rename_axis("feature").reset_index(), config.tab("error_feature_profile.csv"))

    # Error rates by interpretable segment (using raw columns available in X_test? not all)
    seg_source = X_test.copy()
    segment_specs = []
    if "NAME_INCOME_TYPE" in seg_source.columns:
        segment_specs.append(("NAME_INCOME_TYPE", None))
    if "NAME_EDUCATION_TYPE" in seg_source.columns:
        segment_specs.append(("NAME_EDUCATION_TYPE", None))
    if "AGE_YEARS" in seg_source.columns:
        segment_specs.append(("AGE_YEARS", [0, 25, 35, 45, 55, 100]))

    seg_rows = []
    for col, bins in segment_specs:
        if bins is not None:
            groups = pd.cut(seg_source[col], bins=bins, right=False)
        else:
            groups = seg_source[col].fillna("Missing")
        temp = pd.DataFrame({
            "group": groups, "y": y_arr, "pred": pred,
            "prob": best.test_prob,
        })
        for group, g in temp.groupby("group", observed=True):
            if len(g) < 100:
                continue
            seg_rows.append({
                "segment_variable": col, "segment": str(group), "n": len(g),
                "default_rate": float(g["y"].mean()),
                "predicted_positive_rate": float(g["pred"].mean()),
                "false_negative_rate": float(((g["y"] == 1) & (g["pred"] == 0)).sum() / max((g["y"] == 1).sum(), 1)),
                "false_positive_rate": float(((g["y"] == 0) & (g["pred"] == 1)).sum() / max((g["y"] == 0).sum(), 1)),
            })
    segment_table = pd.DataFrame(seg_rows)
    save_table(segment_table, config.tab("error_rates_by_segment.csv"))

    # Decile reliability table
    decile_frame = pd.DataFrame({"prob": best.test_prob, "y": y_arr})
    decile_frame["decile"] = pd.qcut(decile_frame["prob"], 10, labels=False, duplicates="drop") + 1
    decile = decile_frame.groupby("decile").agg(
        n=("y", "size"), mean_predicted=("prob", "mean"), observed_default_rate=("y", "mean")
    ).reset_index()
    decile["calibration_gap"] = decile["observed_default_rate"] - decile["mean_predicted"]
    save_table(decile, config.tab("risk_decile_calibration.csv"))

    # Cost-sensitive threshold analysis: FN is assumed 5x more expensive than FP.
    thresholds = np.linspace(0.02, 0.98, 193)
    costs = []
    for th in thresholds:
        p = (best.test_prob >= th).astype(int)
        fn_n = int(((y_arr == 1) & (p == 0)).sum())
        fp_n = int(((y_arr == 0) & (p == 1)).sum())
        costs.append({"threshold": th, "fn": fn_n, "fp": fp_n, "cost": 5 * fn_n + fp_n})
    cost_table = pd.DataFrame(costs)
    best_cost = cost_table.sort_values(["cost", "threshold"]).iloc[0]
    cost_summary = {
        "assumption": "cost(FN) = 5 x cost(FP); normalized FP cost = 1",
        "default_threshold_0.5_cost": float(cost_table.iloc[(cost_table["threshold"] - 0.5).abs().argmin()]["cost"]),
        "f1_threshold": best.threshold,
        "f1_threshold_cost": float(5 * fn.sum() + fp.sum()),
        "cost_optimal_threshold": float(best_cost["threshold"]),
        "cost_optimal_cost": float(best_cost["cost"]),
        "cost_reduction_vs_default_pct": float(
            100 * (1 - best_cost["cost"] / max(cost_table.iloc[(cost_table["threshold"] - 0.5).abs().argmin()]["cost"], 1))
        ),
    }
    save_table(cost_table, config.tab("cost_curve.csv"))
    save_json(cost_summary, config.tab("cost_analysis.json"))
    save_fig(_plot_cost_curve(cost_table, best.threshold, cost_summary), config.fig("model_07_cost_curve.png"))

    # Most confident errors for manual review
    review = X_test.copy()
    review.insert(0, "SK_ID_CURR", np.asarray(test_ids))
    review["y_true"] = y_arr
    review["y_prob"] = best.test_prob
    review["y_pred"] = pred
    fp_review = review[(review.y_true == 0) & (review.y_pred == 1)].sort_values("y_prob", ascending=False).head(25)
    fn_review = review[(review.y_true == 1) & (review.y_pred == 0)].sort_values("y_prob", ascending=True).head(25)
    save_table(fp_review, config.tab("review_false_positives.csv"))
    save_table(fn_review, config.tab("review_false_negatives.csv"))

    return {"summary": summary, "cost": cost_summary, "deciles": decile.to_dict(orient="records")}


def _plot_cost_curve(cost_table: pd.DataFrame, f1_threshold: float, summary: dict[str, Any]):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(cost_table["threshold"], cost_table["cost"] / 1000, color="#D1495B", lw=2)
    ax.axvline(f1_threshold, color="#2E86AB", ls="--", lw=1.2,
               label=f"F1-optimal = {f1_threshold:.2f}")
    ax.axvline(summary["cost_optimal_threshold"], color="black", ls=":", lw=1.2,
               label=f"Cost-optimal = {summary['cost_optimal_threshold']:.2f}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Expected cost (thousand FP-cost units)")
    ax.set_title("Cost-sensitive threshold analysis (FN = 5 x FP)")
    ax.legend(fontsize=8)
    return fig
