"""Phase 2 — exploratory data analysis and statistical risk profiling."""
from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.stats import chi2_contingency, mannwhitneyu

from .config import Config
from .utils import LOG, pct, save_fig, save_json, save_table

PALETTE = {0: "#2E86AB", 1: "#D1495B"}
TARGET_LABELS = {0: "Repaid on time (0)", 1: "Payment difficulties (1)"}


def _add_rate_annotation(ax, df: pd.DataFrame, column: str, top_n: int, horizontal: bool) -> None:
    s = df[column].fillna("Missing")
    if s.nunique() > top_n:
        keep = s.value_counts().head(top_n).index
        s = s.where(s.isin(keep), "Other")
    temp = df.assign(_group=s).groupby("_group")["TARGET"].agg(["mean", "count"])
    temp = temp.sort_values("mean")
    overall = df["TARGET"].mean()

    if horizontal:
        ax.barh(temp.index, 100 * temp["mean"], color="#4C72B0", alpha=0.9)
        for i, (rate, count) in enumerate(zip(temp["mean"], temp["count"])):
            ax.text(100 * rate + 0.3, i, f"{100 * rate:.1f}%  (n={count:,})", va="center", fontsize=8)
        ax.axvline(100 * overall, color="#D1495B", ls="--", lw=1.2)
        ax.set_xlabel("Default rate (%)")
        ax.tick_params(axis="y", labelsize=8)
    else:
        x = np.arange(len(temp))
        ax.bar(x, 100 * temp["mean"], color="#4C72B0", alpha=0.9)
        for i, (rate, count) in enumerate(zip(temp["mean"], temp["count"])):
            ax.text(i, 100 * rate + 0.6, f"{100 * rate:.1f}%\n(n={count:,})", ha="center", fontsize=7.5)
        ax.set_xticks(x, temp.index, rotation=25, ha="right", fontsize=8)
        ax.axhline(100 * overall, color="#D1495B", ls="--", lw=1.2)
        ax.set_ylabel("Default rate (%)")
    ax.set_title(column, fontsize=10)


def plot_target_imbalance(train: pd.DataFrame, config: Config) -> dict[str, Any]:
    counts = train["TARGET"].value_counts().sort_index()
    rate = train["TARGET"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
    bars = axes[0].bar([TARGET_LABELS[0], TARGET_LABELS[1]], counts.values,
                       color=[PALETTE[0], PALETTE[1]])
    for bar, count in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4000,
                     f"{count:,}\n({100 * count / len(train):.2f}%)", ha="center", fontsize=10)
    axes[0].set_ylabel("Applications")
    axes[0].set_title("Class distribution (training split)")
    axes[0].set_ylim(0, counts.max() * 1.18)

    # Accuracy paradox illustration
    x = np.linspace(0, 1, 200)
    axes[1].plot(x, x, color=PALETTE[1], label="Minority-class recall")
    axes[1].axhline(1 - rate, color=PALETTE[0], ls="--", label=f"Majority-class accuracy = {pct(1 - rate)}")
    axes[1].scatter([0.0], [0.0], color="black", zorder=3)
    axes[1].annotate(
        "All-repaid classifier:\n99.9% accuracy proxy, 0% recall",
        xy=(0.0, 0.0), xytext=(0.15, 0.55),
        arrowprops=dict(arrowstyle="->", lw=1), fontsize=9,
    )
    axes[1].set_xlabel("Threshold on predicted default probability")
    axes[1].set_ylabel("Rate")
    axes[1].set_title("Why accuracy is invalid under 8:92 imbalance")
    axes[1].legend(loc="center right", fontsize=8)
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)

    save_fig(fig, config.fig("eda_01_target_imbalance.png"))
    return {"n": int(len(train)), "positives": int(counts.get(1, 0)),
            "negatives": int(counts.get(0, 0)), "default_rate": float(rate)}


def plot_missingness(taxonomy: pd.DataFrame, config: Config) -> None:
    top = taxonomy[taxonomy["pct_missing"] > 0].head(30).copy()
    top = top.sort_values("pct_missing")
    colors = {"Structural": "#8D99AE", "MAR-consistent": "#E07A5F",
              "MCAR-consistent": "#3D5A80", "Complete": "#2A9D8F"}
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.barh(top["feature"], top["pct_missing"],
            color=[colors.get(m, "#999999") for m in top["mechanism"]])
    for i, v in enumerate(top["pct_missing"]):
        ax.text(v + 0.6, i, f"{v:.1f}%", va="center", fontsize=8)
    ax.axvline(60, color="black", ls="--", lw=1.2)
    ax.text(60.8, 1, "drop threshold\n60%", fontsize=8)
    ax.set_xlabel("Missing values (%)")
    ax.set_title("Missing-value profile and mechanism (training split)")
    ax.legend(handles=[Patch(color=c, label=m) for m, c in colors.items() if m != "Complete"],
              loc="lower right", fontsize=8)
    save_fig(fig, config.fig("eda_02_missingness.png"))


def plot_numeric_distributions(train: pd.DataFrame, config: Config) -> None:
    base = train.copy()
    base["LOG_INCOME"] = np.log1p(base["AMT_INCOME_TOTAL"].clip(lower=0))
    base["LOG_CREDIT"] = np.log1p(base["AMT_CREDIT"].clip(lower=0))
    base["CREDIT_INCOME_RATIO"] = base["AMT_CREDIT"] / base["AMT_INCOME_TOTAL"].replace(0, np.nan)
    specs = [
        ("AGE_YEARS", "Age (years)", False),
        ("LOG_INCOME", "log1p(income)", False),
        ("LOG_CREDIT", "log1p(credit amount)", False),
        ("AMT_ANNUITY", "Annuity", True),
        ("EXT_SOURCE_2", "EXT_SOURCE_2", False),
        ("EXT_SOURCE_3", "EXT_SOURCE_3", False),
        ("CREDIT_INCOME_RATIO", "Credit / income", True),
        ("ID_PUBLISH_YEARS_AGO", "Years since ID published", False),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(13, 13))
    axes = axes.ravel()
    for ax, (col, label, clip) in zip(axes, specs):
        if col not in base.columns:
            ax.axis("off")
            continue
        plot_df = base[[col, "TARGET"]].dropna()
        if len(plot_df) == 0:
            ax.axis("off")
            continue
        if clip:
            lo, hi = plot_df[col].quantile([0.005, 0.995])
            plot_df = plot_df[(plot_df[col] >= lo) & (plot_df[col] <= hi)]
        for cls in (0, 1):
            sns.kdeplot(plot_df.loc[plot_df["TARGET"] == cls, col], ax=ax,
                        fill=True, common_norm=False, alpha=0.35,
                        color=PALETTE[cls], label=TARGET_LABELS[cls], linewidth=1.5)
        ax.set_title(label)
        ax.set_xlabel("")
        ax.legend(fontsize=6.5, loc="upper right")
    fig.suptitle("Risk-conditioned distributions of key continuous variables", y=0.995, fontsize=13)
    save_fig(fig, config.fig("eda_03_numeric_distributions.png"))


def plot_categorical_default_rates(train: pd.DataFrame, config: Config) -> None:
    panels = [
        ("NAME_CONTRACT_TYPE", 10), ("CODE_GENDER", 10),
        ("NAME_EDUCATION_TYPE", 10), ("NAME_INCOME_TYPE", 10),
        ("NAME_FAMILY_STATUS", 10), ("NAME_HOUSING_TYPE", 10),
        ("OCCUPATION_TYPE", 12), ("ORGANIZATION_TYPE", 14),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(14, 17))
    axes = axes.ravel()
    for ax, (col, top_n) in zip(axes, panels):
        if col not in train.columns:
            ax.axis("off")
            continue
        horizontal = col in ("OCCUPATION_TYPE", "ORGANIZATION_TYPE")
        _add_rate_annotation(ax, train, col, top_n, horizontal)
    fig.suptitle("Default rate by categorical segment (red line = portfolio average)", y=0.995, fontsize=13)
    save_fig(fig, config.fig("eda_04_categorical_default_rates.png"))


def plot_correlations(train: pd.DataFrame, config: Config) -> pd.DataFrame:
    numeric = train.select_dtypes(include=[np.number]).drop(columns=["TARGET"], errors="ignore")
    corr_target = numeric.corrwith(train["TARGET"], method="spearman").sort_values()
    corr_table = corr_target.rename("spearman_corr_with_target").to_frame()
    corr_table["abs_corr"] = corr_table["spearman_corr_with_target"].abs()
    corr_table = corr_table.sort_values("abs_corr", ascending=False)
    save_table(
        corr_table.head(40).rename_axis("feature").reset_index(),
        config.tab("eda_correlation_with_target.csv"),
    )

    top_pos = corr_target.tail(12)
    top_neg = corr_target.head(12)
    fig, ax = plt.subplots(figsize=(10, 9))
    selected = pd.concat([top_neg, top_pos])
    colors = ["#D1495B" if v > 0 else "#2E86AB" for v in selected.values]
    ax.barh(selected.index, selected.values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Spearman correlation with TARGET")
    ax.set_title("Strongest univariate risk associations (training split)")
    save_fig(fig, config.fig("eda_05_target_correlations.png"))

    # Heatmap of the most target-relevant numeric features.
    top_features = corr_table.head(22).index.tolist()
    heat = train[top_features + ["TARGET"]].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(heat, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
                linewidths=0.3, cbar_kws={"shrink": 0.7}, ax=ax)
    ax.set_title("Spearman correlation heatmap — top 22 features vs TARGET")
    ax.tick_params(labelsize=8)
    save_fig(fig, config.fig("eda_06_correlation_heatmap.png"))

    # Highly correlated pairs = multicollinearity candidates for linear models.
    corr_full = train[top_features].corr(method="spearman").abs()
    pairs = (
        corr_full.where(np.triu(np.ones(corr_full.shape), k=1).astype(bool))
        .stack().sort_values(ascending=False).head(30)
        .rename("abs_spearman").reset_index()
        .rename(columns={"level_0": "feature_a", "level_1": "feature_b"})
    )
    save_table(pairs, config.tab("eda_high_correlation_pairs.csv"))
    return corr_table


def run_statistical_tests(train: pd.DataFrame, config: Config) -> dict[str, pd.DataFrame]:
    """Mann-Whitney U for numeric fields, chi-square + Cramér's V for categoricals."""
    y = train["TARGET"].to_numpy()
    pos = y == 1
    neg = ~pos

    numeric_rows = []
    numeric_cols = train.select_dtypes(include=[np.number]).columns.drop("TARGET", errors="ignore")
    for col in numeric_cols:
        x = train[col].to_numpy(dtype=float)
        mask = ~np.isnan(x)
        if mask.sum() < 100:
            continue
        x_ok, pos_ok = x[mask], pos[mask]
        n1, n0 = int(pos_ok.sum()), int((~pos_ok).sum())
        if n1 < 10 or n0 < 10:
            continue
        try:
            u_stat, p_value = mannwhitneyu(x_ok[pos_ok], x_ok[~pos_ok], alternative="two-sided",
                                            method="asymptotic")
        except ValueError:
            continue
        effect = 2.0 * u_stat / (n1 * n0) - 1.0
        numeric_rows.append({
            "feature": col,
            "median_target_0": float(np.nanmedian(x[neg])),
            "median_target_1": float(np.nanmedian(x[pos])),
            "rank_biserial_effect": float(effect),
            "abs_effect": abs(float(effect)),
            "p_value": float(p_value),
            "n_non_missing": int(mask.sum()),
        })
    numeric_tests = pd.DataFrame(numeric_rows).sort_values("abs_effect", ascending=False)
    save_table(numeric_tests, config.tab("eda_numeric_tests.csv"))

    cat_rows = []
    for col in train.select_dtypes(include=["object"]).columns:
        group = train[col].fillna("Missing")
        table = pd.crosstab(group, train["TARGET"])
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        chi2, p_value, dof, _ = chi2_contingency(table, correction=False)
        n = int(table.to_numpy().sum())
        cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
        rates = train.assign(_g=group).groupby("_g")["TARGET"].agg(["mean", "count"])
        rates = rates[rates["count"] >= 50].sort_values("mean")
        cat_rows.append({
            "feature": col, "n_categories": int(group.nunique()),
            "chi2": float(chi2), "dof": int(dof), "p_value": float(p_value),
            "cramers_v": float(cramers_v),
            "lowest_rate_group": str(rates.index[0]) if len(rates) else "",
            "lowest_rate": float(rates["mean"].iloc[0]) if len(rates) else np.nan,
            "highest_rate_group": str(rates.index[-1]) if len(rates) else "",
            "highest_rate": float(rates["mean"].iloc[-1]) if len(rates) else np.nan,
        })
    categorical_tests = pd.DataFrame(cat_rows).sort_values("cramers_v", ascending=False)
    save_table(categorical_tests, config.tab("eda_categorical_tests.csv"))

    return {"numeric": numeric_tests, "categorical": categorical_tests}


def run_eda(
    train: pd.DataFrame,
    taxonomy: pd.DataFrame,
    config: Config,
) -> dict[str, Any]:
    from .utils import set_plot_style

    set_plot_style()
    with_target = plot_target_imbalance(train, config)
    plot_missingness(taxonomy, config)
    plot_numeric_distributions(train, config)
    plot_categorical_default_rates(train, config)
    corr = plot_correlations(train, config)
    tests = run_statistical_tests(train, config)

    top_numeric = tests["numeric"].head(10)[["feature", "rank_biserial_effect", "p_value"]]
    top_categorical = tests["categorical"].head(8)[["feature", "cramers_v", "p_value"]]
    summary = {
        "target": with_target,
        "top_numeric_effects": top_numeric.to_dict(orient="records"),
        "top_categorical_effects": top_categorical.to_dict(orient="records"),
        "top_positive_correlations": corr.tail(8).iloc[::-1].rename_axis("feature").reset_index().to_dict(orient="records"),
        "top_negative_correlations": corr.head(8).rename_axis("feature").reset_index().to_dict(orient="records"),
        "high_correlation_pairs": pd.read_csv(config.tab("eda_high_correlation_pairs.csv")).head(10).to_dict(orient="records"),
    }
    save_json(summary, config.tab("eda_summary.json"))
    LOG.info("EDA complete: target rate %.2f%%, %d numeric and %d categorical tests",
             with_target["default_rate"] * 100, len(tests["numeric"]), len(tests["categorical"]))
    return summary
