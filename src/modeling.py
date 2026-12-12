"""Phase 4 — diagnostic OLS, regularised logistic suite and tree ensembles."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from .config import Config
from .features import FeatureSpec
from .preprocessing import build_pipeline, encoded_feature_names, get_xy
from .utils import LOG, save_fig, save_json, save_table, timer

try:  # LightGBM is the primary booster; sklearn HGB is a portable fallback.
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except Exception:  # pragma: no cover
    LGBMClassifier = None
    HAS_LIGHTGBM = False

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBLEARN = True
except Exception:  # pragma: no cover
    SMOTE = None
    ImbPipeline = None
    HAS_IMBLEARN = False


@dataclass
class ModelSpec:
    name: str
    pipeline: Any
    family: str
    imbalance: str
    notes: str
    tuning_grid: tuple[float, ...] = ()
    is_linear: bool = False
    is_tree: bool = False


@dataclass
class FittedModel:
    spec: ModelSpec
    pipeline: Any
    val_prob: np.ndarray
    test_prob: np.ndarray
    val_metrics: dict[str, Any] = field(default_factory=dict)
    test_metrics: dict[str, Any] = field(default_factory=dict)
    threshold: float = 0.5
    cv: dict[str, Any] = field(default_factory=dict)


def _logistic(C: float, penalty: str, class_weight: str | None, config: Config) -> LogisticRegression:
    if penalty == "none":
        # A weak L2 penalty (C=100) keeps the Hessian well conditioned while
        # remaining effectively an unweighted maximum-likelihood baseline.
        # C=1e6 was numerically singular on the collinear encoded matrix.
        return LogisticRegression(
            penalty="l2", C=100.0, solver="newton-cholesky", max_iter=300, tol=1e-5,
            class_weight=class_weight, random_state=config.seed,
        )
    if penalty == "l1":
        return LogisticRegression(
            penalty="l1", C=C, solver="liblinear", max_iter=4000, tol=1e-4,
            class_weight=class_weight, random_state=config.seed,
        )
    return LogisticRegression(
        penalty="l2", C=C, solver="newton-cholesky", max_iter=300, tol=1e-5,
        class_weight=class_weight, random_state=config.seed,
    )


def build_models(spec: FeatureSpec, config: Config) -> dict[str, ModelSpec]:
    """Instantiate the full comparison suite.  Preprocessing lives inside each pipeline."""
    models: dict[str, ModelSpec] = {}

    models["LogReg-Vanilla"] = ModelSpec(
        name="LogReg-Vanilla (unweighted, weak L2)",
        pipeline=build_pipeline(_logistic(1.0, "none", None, config), spec, config),
        family="Logistic regression",
        imbalance="None (natural prior)",
        notes="Unweighted weak-L2 (C=100) baseline, effectively maximum likelihood; establishes the linear benchmark.",
        is_linear=True,
    )

    models["LogReg-L2-Balanced"] = ModelSpec(
        name="LogReg-L2 (Ridge, balanced)",
        pipeline=build_pipeline(_logistic(1.0, "l2", "balanced", config), spec, config),
        family="Logistic regression",
        imbalance="class_weight=balanced",
        notes="L2 shrinkage under multicollinearity; C tuned on the validation split.",
        tuning_grid=config.tune_c_grid_l2,
        is_linear=True,
    )

    models["LogReg-L1-Balanced"] = ModelSpec(
        name="LogReg-L1 (Lasso, balanced)",
        pipeline=build_pipeline(_logistic(0.05, "l1", "balanced", config), spec, config),
        family="Logistic regression",
        imbalance="class_weight=balanced",
        notes="L1 sparsity for embedded feature selection; C tuned on validation.",
        tuning_grid=config.tune_c_grid_l1,
        is_linear=True,
    )

    if HAS_IMBLEARN and config.run_smote:
        smote_pipe = ImbPipeline([
            ("preprocessor", build_pipeline(
                LogisticRegression(max_iter=300), spec, config
            ).named_steps["preprocessor"]),
            ("smote", SMOTE(
                sampling_strategy=0.3, k_neighbors=5, random_state=config.seed,
            )),
            ("model", LogisticRegression(
                penalty="l2", C=1.0, solver="newton-cholesky", max_iter=300,
                class_weight="balanced", random_state=config.seed,
            )),
        ])
        models["LogReg-L2-SMOTE"] = ModelSpec(
            name="LogReg-L2 + SMOTE (0.3)",
            pipeline=smote_pipe,
            family="Logistic regression",
            imbalance="SMOTE (minority:majority = 0.3) + balanced weights",
            notes="Synthetic minority oversampling applied inside every training fold only.",
            is_linear=True,
        )

    models["DecisionTree-Balanced"] = ModelSpec(
        name="Decision Tree (depth 5)",
        pipeline=build_pipeline(
            DecisionTreeClassifier(
                max_depth=5, min_samples_leaf=500, class_weight="balanced",
                random_state=config.seed,
            ),
            spec, config, scale=False, winsorize=False,
        ),
        family="Tree",
        imbalance="class_weight=balanced",
        notes="Depth-constrained interpretable tree; min_samples_leaf=500 prevents memorisation.",
        is_tree=True,
    )

    models["RandomForest-Balanced"] = ModelSpec(
        name=f"Random Forest ({config.rf_trees} trees)",
        pipeline=build_pipeline(
            RandomForestClassifier(
                n_estimators=config.rf_trees, max_depth=config.rf_depth,
                min_samples_leaf=100, max_features="sqrt",
                class_weight="balanced_subsample", n_jobs=config.n_jobs,
                random_state=config.seed,
            ),
            spec, config, scale=False, winsorize=False,
        ),
        family="Bagging ensemble",
        imbalance="class_weight=balanced_subsample",
        notes=f"{config.rf_trees} trees, depth {config.rf_depth}, sqrt feature sampling.",
        is_tree=True,
    )

    if HAS_LIGHTGBM:
        booster = LGBMClassifier(
            n_estimators=config.lgbm_trees,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=100,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            class_weight="balanced",
            n_jobs=config.n_jobs,
            random_state=config.seed,
            verbosity=-1,
            force_col_wise=True,
        )
        name = f"LightGBM ({config.lgbm_trees} trees, balanced)"
        family = "Gradient boosting"
        notes = "Leaf-wise boosting with balanced class weights; strongest nonlinear benchmark."
    else:
        booster = HistGradientBoostingClassifier(
            max_iter=config.lgbm_trees, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=100, l2_regularization=1.0, random_state=config.seed,
        )
        name = "HistGradientBoosting (fallback)"
        family = "Gradient boosting"
        notes = "Portable sklearn booster used because LightGBM is not installed."
    models["GradientBoosting"] = ModelSpec(
        name=name,
        pipeline=build_pipeline(booster, spec, config, scale=False, winsorize=False),
        family=family,
        imbalance="class_weight=balanced" if HAS_LIGHTGBM else "None",
        notes=notes,
        is_tree=True,
    )
    return models


def tune_regularisation(
    models: dict[str, ModelSpec],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: Config,
) -> pd.DataFrame:
    """Select C on the validation split (test remains untouched)."""
    rows: list[dict[str, Any]] = []
    for key, spec in models.items():
        if not spec.tuning_grid:
            continue
        for C in spec.tuning_grid:
            candidate = clone(spec.pipeline)
            candidate.set_params(model__C=C)
            with timer(f"Tune {key} C={C:g}"):
                candidate.fit(X_train, y_train)
            prob = candidate.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, prob)
            n_nonzero = int(np.count_nonzero(candidate.named_steps["model"].coef_))
            coef_l1 = float(np.abs(candidate.named_steps["model"].coef_).sum())
            rows.append({
                "model": key, "C": float(C), "validation_roc_auc": float(auc),
                "nonzero_coefficients": n_nonzero,
                "coefficient_l1_norm": coef_l1,
            })
            LOG.info("  %s C=%g -> val ROC-AUC %.5f", key, C, auc)

    tuning = pd.DataFrame(rows)
    if len(tuning):
        save_table(tuning, config.tab("logistic_regularisation_tuning.csv"))
        for key in tuning["model"].unique():
            subset = tuning[tuning["model"] == key]
            best = subset.sort_values("validation_roc_auc", ascending=False).iloc[0]
            models[key].pipeline.set_params(model__C=float(best["C"]))
            LOG.info("Selected C=%.3g for %s (val AUC %.5f)", best["C"], key, best["validation_roc_auc"])
    return tuning


def cross_validate_model(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: Config,
) -> dict[str, Any]:
    """Stratified k-fold CV on the training split only (no validation/test leakage)."""
    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.seed)
    scoring = {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "neg_log_loss": "neg_log_loss",
        "neg_brier_score": "neg_brier_score",
    }
    with timer(f"CV {spec.name}"):
        result = cross_validate(
            spec.pipeline, X_train, y_train, cv=cv, scoring=scoring,
            n_jobs=1, error_score="raise", return_train_score=False,
        )
    out = {
        "folds": config.cv_folds,
        "roc_auc_mean": float(np.mean(result["test_roc_auc"])),
        "roc_auc_std": float(np.std(result["test_roc_auc"], ddof=1)),
        "average_precision_mean": float(np.mean(result["test_average_precision"])),
        "average_precision_std": float(np.std(result["test_average_precision"], ddof=1)),
        "log_loss_mean": float(-np.mean(result["test_neg_log_loss"])),
        "brier_mean": float(-np.mean(result["test_neg_brier_score"])),
        "fold_roc_auc": [float(v) for v in result["test_roc_auc"]],
        "fit_time_mean": float(np.mean(result["fit_time"])),
    }
    LOG.info("CV %-40s ROC-AUC %.5f +/- %.5f", spec.name,
             out["roc_auc_mean"], out["roc_auc_std"])
    return out


def fit_final_model(spec: ModelSpec, X_train: pd.DataFrame, y_train: pd.Series,
                    X_val: pd.DataFrame, X_test: pd.DataFrame) -> FittedModel:
    with timer(f"Fit {spec.name}"):
        pipeline = clone(spec.pipeline)
        pipeline.fit(X_train, y_train)
    val_prob = pipeline.predict_proba(X_val)[:, 1]
    test_prob = pipeline.predict_proba(X_test)[:, 1]
    LOG.info("Fitted %s", spec.name)
    return FittedModel(spec=spec, pipeline=pipeline, val_prob=val_prob, test_prob=test_prob)


def ols_diagnostic(
    spec: FeatureSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: Config,
) -> dict[str, Any]:
    """Phase 4.1 — empirically show why OLS is invalid for a binary target.

    The diagnostic deliberately uses a parsimonious set of core numeric risk
    drivers rather than the full one-hot/target-encoded matrix.  A full OLS on
    the encoded matrix is rank-deficient (missingness flags and one-hot dummies
    duplicate each other), so its coefficients are numerically unstable and can
    reach millions; that artefact would obscure the statistical point.  The
    parsimonious specification keeps OLS well-posed while still demonstrating
    out-of-range predictions and heteroscedastic residuals.
    """
    preferred = [
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
        "AGE_YEARS", "EMPLOYED_YEARS", "DAYS_EMPLOYED_ANOM",
        "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
        "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_TERM_MONTHS",
        "CNT_FAM_MEMBERS",
    ]
    ols_numeric = [c for c in preferred if c in spec.numeric]
    if len(ols_numeric) < 5:
        ols_numeric = list(spec.numeric[:15])
    ols_spec = replace(
        spec,
        numeric=ols_numeric,
        categorical_low=[],
        categorical_freq=[],
        categorical_target=[],
    )
    pipeline = build_pipeline(LinearRegression(), ols_spec, config)
    with timer("OLS diagnostic regression"):
        pipeline.fit(X_train[ols_numeric], y_train)

    pred_train = pipeline.predict(X_train)
    pred_val = pipeline.predict(X_val)
    pred_test = pipeline.predict(X_test)
    residuals = y_train.to_numpy(dtype=float) - pred_train

    # Outlier sensitivity: refit without winsorising the numeric inputs and
    # compare the income coefficient and test predictions.
    raw_pipeline = build_pipeline(LinearRegression(), ols_spec, config, winsorize=False)
    raw_pipeline.fit(X_train[ols_numeric], y_train)
    raw_pred_test = raw_pipeline.predict(X_test)
    income_pos = ols_numeric.index("AMT_INCOME_TOTAL") if "AMT_INCOME_TOTAL" in ols_numeric else 0
    coef_winsor = float(pipeline.named_steps["model"].coef_[income_pos])
    coef_raw = float(raw_pipeline.named_steps["model"].coef_[income_pos])
    coef_change = (
        float(100 * (coef_raw - coef_winsor) / abs(coef_winsor))
        if abs(coef_winsor) > 1e-12 else None
    )

    outside_train = float(np.mean((pred_train < 0) | (pred_train > 1)))
    outside_val = float(np.mean((pred_val < 0) | (pred_val > 1)))
    outside_test = float(np.mean((pred_test < 0) | (pred_test > 1)))

    # Heteroscedasticity: absolute residuals grow with the fitted risk.
    abs_resid = np.abs(residuals)
    hetero_corr = float(np.corrcoef(pred_train, abs_resid)[0, 1])
    bins = pd.qcut(pred_train, 10, duplicates="drop")
    hetero_table = (
        pd.DataFrame({"fitted": pred_train, "abs_residual": abs_resid, "bin": bins})
        .groupby("bin", observed=True)
        .agg(n=("abs_residual", "size"), mean_fitted=("fitted", "mean"),
             mean_abs_residual=("abs_residual", "mean"), sd_residual=("abs_residual", "std"))
        .reset_index(drop=True)
    )
    hetero_table["bin"] = np.arange(1, len(hetero_table) + 1)

    clipped_train = np.clip(pred_train, 1e-6, 1 - 1e-6)
    clipped_test = np.clip(pred_test, 1e-6, 1 - 1e-6)
    summary = {
        "train_r2": float(1 - np.sum(residuals ** 2) / np.sum((y_train - y_train.mean()) ** 2)),
        "pred_min_train": float(np.min(pred_train)),
        "pred_max_train": float(np.max(pred_train)),
        "pred_min_test": float(np.min(pred_test)),
        "pred_max_test": float(np.max(pred_test)),
        "pct_outside_0_1_train": outside_train,
        "pct_outside_0_1_val": outside_val,
        "pct_outside_0_1_test": outside_test,
        "residual_abs_corr_with_fitted": hetero_corr,
        "mean_residual": float(np.mean(residuals)),
        "residual_sd": float(np.std(residuals, ddof=1)),
        "auc_if_clipped_test": float(roc_auc_score(y_test, clipped_test)),
        "log_loss_if_clipped_test": float(log_loss(y_test, clipped_test)),
        "residual_sd_by_predicted_decile": hetero_table["sd_residual"].round(4).tolist(),
        "outlier_sensitivity": {
            "feature": "AMT_INCOME_TOTAL (scaled)",
            "coefficient_winsorized": coef_winsor,
            "coefficient_unwinsorized": coef_raw,
            "coefficient_change_pct": coef_change,
            "max_abs_prediction_change_test": float(np.max(np.abs(raw_pred_test - pred_test))),
            "pred_range_unwinsorized_test": [float(raw_pred_test.min()), float(raw_pred_test.max())],
        },
    }
    save_json(summary, config.tab("ols_diagnostic.json"))
    save_table(hetero_table, config.tab("ols_heteroscedasticity_deciles.csv"))

    # --- figure: out-of-range predictions + growing residual spread --------------
    rng = np.random.default_rng(config.seed)
    sample_idx = rng.choice(len(pred_train), size=min(20_000, len(pred_train)), replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].hist(pred_train, bins=80, color="#4C72B0", alpha=0.85)
    axes[0].axvline(0, color="#D1495B", ls="--", lw=1.2)
    axes[0].axvline(1, color="#D1495B", ls="--", lw=1.2)
    axes[0].set_title(f"OLS predictions lie outside [0,1] for {outside_train:.1%} of training rows")
    axes[0].set_xlabel("Predicted TARGET (treated as a continuous outcome)")
    axes[0].set_ylabel("Applications")

    axes[1].scatter(pred_train[sample_idx], residuals[sample_idx], s=4, alpha=0.18, color="#4C72B0")
    order = np.argsort(pred_train)
    rolling = pd.Series(abs_resid[order]).rolling(1500, min_periods=200).mean()
    axes[1].plot(pred_train[order], rolling, color="#D1495B", lw=2.2,
                 label="rolling mean |residual|")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_title(f"Heteroscedastic residuals (corr(|e|, ŷ) = {hetero_corr:.2f})")
    axes[1].set_xlabel("Fitted value")
    axes[1].set_ylabel("Residual (y - ŷ)")
    axes[1].legend(fontsize=8)
    save_fig(fig, config.fig("model_01_ols_diagnostic.png"))

    LOG.info(
        "OLS diagnostic: %.1f%% of test predictions outside [0,1]; residual spread corr %.2f",
        outside_test * 100, hetero_corr,
    )
    return summary


def extract_coefficients(
    pipeline: Any,
    meta: dict[str, Any],
    top_n: int = 25,
) -> pd.DataFrame:
    """Odds ratios from a fitted logistic pipeline (features are scaled/encoded)."""
    model = pipeline.named_steps["model"]
    if not hasattr(model, "coef_"):
        raise ValueError("Coefficient extraction requires a linear model.")
    coefs = np.asarray(model.coef_).ravel()
    names = meta.get("raw_names", [f"x{i}" for i in range(len(coefs))])
    odds = np.exp(np.clip(coefs, -30, 30))
    table = pd.DataFrame({
        "feature": names,
        "coefficient": coefs,
        "odds_ratio": odds,
        "direction": np.where(coefs >= 0, "higher risk", "lower risk"),
    })
    table["abs_coef"] = table["coefficient"].abs()
    return table.sort_values("abs_coef", ascending=False).head(top_n).drop(columns="abs_coef")


def fit_smote_exists() -> bool:
    return HAS_IMBLEARN and SMOTE is not None


def save_model(model: Any, path) -> None:
    joblib.dump(model, path)
    LOG.info("Saved model -> %s", path)
