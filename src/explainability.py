"""Phase 5 — interpretability: odds ratios, L1 sparsity, SHAP and permutation importance."""
from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .config import Config
from .modeling import FittedModel, extract_coefficients
from .utils import LOG, save_fig, save_json, save_table

try:
    import shap
    HAS_SHAP = True
except Exception:  # pragma: no cover
    shap = None
    HAS_SHAP = False


def _display_name(raw: str) -> str:
    name = str(raw)
    for prefix in ("num__", "cat_low__", "cat_freq__", "cat_target__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    name = name.replace("FREQ_", "")
    return name


def logistic_odds_ratios(
    best_logistic: FittedModel,
    metadata: dict[str, Any],
    config: Config,
) -> pd.DataFrame:
    table = extract_coefficients(best_logistic.pipeline, metadata, top_n=10_000)
    table["display_name"] = table["feature"].map(_display_name)
    table["abs_log_or"] = np.abs(np.log(table["odds_ratio"].clip(lower=1e-12)))
    table = table.sort_values("abs_log_or", ascending=False)
    save_table(table.head(60), config.tab("odds_ratios_top60.csv"))

    top = table.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#D1495B" if v > 1 else "#2E86AB" for v in top["odds_ratio"]]
    ax.barh(top["display_name"], top["odds_ratio"], color=colors)
    ax.axvline(1.0, color="black", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Odds ratio (log scale; logistic coefficients on scaled/encoded features)")
    ax.set_title(f"Odds ratios — {best_logistic.spec.name}\nvalues > 1 increase default odds, < 1 decrease them")
    for i, (v, c) in enumerate(zip(top["odds_ratio"], top["coefficient"])):
        ax.text(v * 1.02, i, f"{v:.2f}", va="center", fontsize=7.5)
    save_fig(fig, config.fig("explain_01_odds_ratios.png"))

    summary = {
        "model": best_logistic.spec.name,
        "n_coefficients": int(len(table)),
        "top_risk_increasing": table[table["coefficient"] > 0].head(10)[[
            "display_name", "coefficient", "odds_ratio"
        ]].to_dict(orient="records"),
        "top_risk_decreasing": table[table["coefficient"] < 0].head(10)[[
            "display_name", "coefficient", "odds_ratio"
        ]].to_dict(orient="records"),
    }
    save_json(summary, config.tab("odds_ratios_summary.json"))
    return table


def lasso_sparsity(l1_model: FittedModel, metadata: dict[str, Any], config: Config) -> dict[str, Any]:
    pipeline = l1_model.pipeline
    coefs = np.asarray(pipeline.named_steps["model"].coef_).ravel()
    names = [_display_name(n) for n in metadata["raw_names"]]
    table = pd.DataFrame({"feature": names, "coefficient": coefs})
    zeroed = table[table["coefficient"] == 0].sort_values("feature")
    selected = table[table["coefficient"] != 0].sort_values("coefficient", key=np.abs, ascending=False)
    save_table(zeroed, config.tab("lasso_zeroed_features.csv"))
    save_table(selected, config.tab("lasso_selected_features.csv"))

    summary = {
        "model": l1_model.spec.name,
        "n_features": int(len(table)),
        "n_selected": int(len(selected)),
        "n_zeroed": int(len(zeroed)),
        "pct_zeroed": float(100 * len(zeroed) / max(len(table), 1)),
        "selected_examples": selected.head(15)[["feature", "coefficient"]].to_dict(orient="records"),
        "zeroed_examples": zeroed["feature"].head(20).tolist(),
    }
    save_json(summary, config.tab("lasso_sparsity.json"))

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.hist(coefs, bins=80, color="#4C72B0", alpha=0.85)
    ax.axvline(0, color="#D1495B", ls="--", lw=1)
    ax.set_title(f"L1 coefficient distribution — {summary['pct_zeroed']:.1f}% of encoded features zeroed")
    ax.set_xlabel("Coefficient value (scaled feature space)")
    ax.set_ylabel("Count")
    save_fig(fig, config.fig("explain_02_lasso_sparsity.png"))
    LOG.info("Lasso: %d/%d features zeroed (%.1f%%)", summary["n_zeroed"],
             summary["n_features"], summary["pct_zeroed"])
    return summary


def permutation_importance_analysis(
    best: FittedModel,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: Config,
) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)
    sample_size = min(5000, len(X_test))
    idx = rng.choice(len(X_test), size=sample_size, replace=False)
    X_sample = X_test.iloc[idx]
    y_sample = y_test.iloc[idx]

    with np.errstate(all="ignore"):
        result = permutation_importance(
            best.pipeline, X_sample, y_sample, scoring="roc_auc",
            n_repeats=3, random_state=config.seed, n_jobs=1,
        )
    table = pd.DataFrame({
        "feature": X_sample.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)
    save_table(table.head(50), config.tab("permutation_importance.csv"))

    top = table.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"],
            color="#2A9D8F", error_kw={"ecolor": "#333333", "capsize": 2})
    ax.set_xlabel("Drop in test ROC-AUC when the raw feature is permuted")
    ax.set_title(f"Permutation importance — {best.spec.name}\n(raw features; 5,000 test rows, 3 repeats)")
    ax.tick_params(axis="y", labelsize=8)
    save_fig(fig, config.fig("explain_03_permutation_importance.png"))
    return table


def _extract_shap_matrix(values: Any) -> np.ndarray:
    if isinstance(values, list):
        # Older SHAP returns [class0, class1].
        arr = values[1] if len(values) > 1 else values[0]
    else:
        arr = values
    arr = np.asarray(arr)
    if arr.ndim == 3:
        # (n_samples, n_features, n_classes)
        arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    return arr


def shap_analysis(
    best_tree: FittedModel,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    metadata: dict[str, Any],
    config: Config,
) -> dict[str, Any] | None:
    if not HAS_SHAP:
        LOG.warning("SHAP package not installed; trying LightGBM's built-in TreeSHAP contributions.")
        return _lgbm_shap_fallback(best_tree, X_test, metadata, config)

    model = best_tree.pipeline.named_steps["model"]
    preprocessor = best_tree.pipeline.named_steps["preprocessor"]
    if not hasattr(model, "predict_proba"):
        return None

    rng = np.random.default_rng(config.seed)
    sample_size = min(1500, len(X_test))
    idx = rng.choice(len(X_test), size=sample_size, replace=False)
    X_sample_raw = X_test.iloc[idx]
    X_sample = preprocessor.transform(X_sample_raw)
    names = metadata["clean_names"]

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        values = _extract_shap_matrix(shap_values)
    except Exception as exc:  # TreeExplainer does not support every estimator
        LOG.warning("TreeExplainer failed (%s); skipping SHAP.", exc)
        return None

    mean_abs = np.abs(values).mean(axis=0)
    importance = pd.DataFrame({
        "feature": names,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False)
    save_table(importance.head(40), config.tab("shap_importance.csv"))

    plt.figure(figsize=(9.5, 7))
    shap.summary_plot(values, X_sample, feature_names=names, max_display=20, show=False)
    plt.title(f"SHAP summary — {best_tree.spec.name} (log-odds impact)", fontsize=11)
    save_fig(plt.gcf(), config.fig("explain_04_shap_beeswarm.png"), tight=False)

    plt.figure(figsize=(9, 5.5))
    shap.summary_plot(values, X_sample, feature_names=names, plot_type="bar",
                      max_display=20, show=False)
    plt.title(f"Mean |SHAP| — {best_tree.spec.name}", fontsize=11)
    save_fig(plt.gcf(), config.fig("explain_05_shap_bar.png"), tight=False)

    summary = {
        "model": best_tree.spec.name,
        "n_explained": int(len(X_sample)),
        "top_features": importance.head(15).to_dict(orient="records"),
    }
    save_json(summary, config.tab("shap_summary.json"))
    return summary


def _lgbm_shap_fallback(
    best_tree: FittedModel,
    X_test: pd.DataFrame,
    metadata: dict[str, Any],
    config: Config,
) -> dict[str, Any] | None:
    """Exact TreeSHAP via LightGBM without the optional ``shap`` package."""
    model = best_tree.pipeline.named_steps["model"]
    if not model.__class__.__name__.startswith("LGBM"):
        LOG.warning("No shap package and the winner is not LightGBM; skipping SHAP.")
        return None
    preprocessor = best_tree.pipeline.named_steps["preprocessor"]
    rng = np.random.default_rng(config.seed)
    sample_size = min(1500, len(X_test))
    idx = rng.choice(len(X_test), size=sample_size, replace=False)
    X_sample = np.asarray(preprocessor.transform(X_test.iloc[idx]))
    names = [str(n) for n in metadata["clean_names"]]

    try:
        contrib = model.predict(X_sample, pred_contrib=True)
        contrib = np.asarray(contrib, dtype=float)
    except Exception as exc:
        LOG.warning("LightGBM pred_contrib failed: %s", exc)
        return None
    if contrib.ndim != 2 or contrib.shape[1] < len(names):
        LOG.warning("Unexpected LightGBM contribution shape %s; skipping.", contrib.shape)
        return None
    values = contrib[:, :len(names)]
    expected_value = float(np.mean(contrib[:, len(names)])) if contrib.shape[1] > len(names) else float("nan")

    mean_abs = np.abs(values).mean(axis=0)
    importance = pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False
    )
    save_table(importance.head(40), config.tab("shap_importance.csv"))

    top_idx = np.argsort(mean_abs)[::-1][:15]
    order = top_idx[::-1]

    # Beeswarm
    fig, ax = plt.subplots(figsize=(9.5, 7))
    rng_jitter = np.random.default_rng(config.seed)
    for row, j in enumerate(order):
        shap_j = values[:, j]
        feat_j = X_sample[:, j].astype(float)
        fmin, fmax = np.nanmin(feat_j), np.nanmax(feat_j)
        color = (feat_j - fmin) / (fmax - fmin) if fmax > fmin else np.zeros_like(feat_j)
        y = row + rng_jitter.normal(0, 0.07, size=len(shap_j))
        sc = ax.scatter(shap_j, y, c=color, cmap="coolwarm", s=4, alpha=0.75,
                        linewidths=0, vmin=0, vmax=1)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(order)), [names[j][:52] for j in order], fontsize=8)
    ax.set_xlabel("SHAP value (impact on log-odds of default)")
    ax.set_title(f"SHAP summary — {best_tree.spec.name} (LightGBM TreeSHAP)", fontsize=11)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Feature value (low → high)", fontsize=8)
    save_fig(fig, config.fig("explain_04_shap_beeswarm.png"))

    # Bar importance
    top = importance.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.barh(top["feature"].str.slice(0, 55), top["mean_abs_shap"], color="#D1495B")
    ax.set_xlabel("Mean |SHAP| (log-odds)")
    ax.set_title(f"Mean absolute SHAP — {best_tree.spec.name}", fontsize=11)
    ax.tick_params(axis="y", labelsize=7.5)
    save_fig(fig, config.fig("explain_05_shap_bar.png"))

    summary = {
        "model": best_tree.spec.name,
        "n_explained": int(len(X_sample)),
        "method": "LightGBM pred_contrib (exact TreeSHAP), shap package unavailable",
        "expected_value_log_odds": expected_value,
        "top_features": importance.head(15).to_dict(orient="records"),
    }
    save_json(summary, config.tab("shap_summary.json"))
    LOG.info("LightGBM TreeSHAP fallback complete: %d applicants, %d features", len(X_sample), len(names))
    return summary


def run_explainability(
    fitted: dict[str, FittedModel],
    comparison: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    metadata: dict[str, Any],
    config: Config,
) -> dict[str, Any]:
    best_key = comparison.iloc[0]["Model Key"]
    best = fitted[best_key]

    logistic_keys = [k for k in fitted if fitted[k].spec.is_linear]
    best_logistic_key = max(
        logistic_keys,
        key=lambda k: fitted[k].cv.get("roc_auc_mean", fitted[k].val_metrics.get("roc_auc", 0.0)),
    )
    best_logistic = fitted[best_logistic_key]
    odds = logistic_odds_ratios(best_logistic, metadata, config)

    l1_summary = None
    if "LogReg-L1-Balanced" in fitted:
        l1_summary = lasso_sparsity(fitted["LogReg-L1-Balanced"], metadata, config)

    permutation = permutation_importance_analysis(best, X_test, y_test, config)

    tree_keys = [k for k in fitted if fitted[k].spec.is_tree]
    best_tree_key = max(
        tree_keys,
        key=lambda k: fitted[k].cv.get("roc_auc_mean", fitted[k].val_metrics.get("roc_auc", 0.0)),
    ) if tree_keys else None
    shap_summary = None
    if best_tree_key is not None and config.run_shap:
        shap_summary = shap_analysis(fitted[best_tree_key], X_test, y_test, metadata, config)

    summary = {
        "best_model": best.spec.name,
        "best_logistic_model": best_logistic.spec.name,
        "odds_ratios": {
            "top_increasing": odds[odds["coefficient"] > 0].head(8)[
                ["display_name", "odds_ratio"]].to_dict(orient="records"),
            "top_decreasing": odds[odds["coefficient"] < 0].head(8)[
                ["display_name", "odds_ratio"]].to_dict(orient="records"),
        },
        "lasso": l1_summary,
        "permutation_top": permutation.head(12).to_dict(orient="records"),
        "shap": shap_summary,
    }
    save_json(summary, config.tab("explainability_summary.json"))
    return summary
