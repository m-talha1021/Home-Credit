"""End-to-end orchestrator.

Usage
-----
    python -m src.run_pipeline                 # full run
    python -m src.run_pipeline --fast          # smoke test (subsample, 2-fold CV)
    python -m src.run_pipeline --data-dir "path/to/csvs"

The pipeline is deterministic given --seed.  Test data is touched exactly once,
after every model and threshold has been frozen.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from .cleaning import apply_cleaning, outlier_audit, prepare_inference_frame
from .config import Config
from .data_loader import load_raw_data, make_splits, validate_shapes
from .eda import run_eda
from .evaluation import (
    error_analysis,
    evaluate_models,
    plot_calibration,
    plot_confusion_matrices,
    plot_model_comparison,
    plot_roc_pr_curves,
    plot_threshold_analysis,
)
from .explainability import run_explainability
from .features import (
    build_feature_spec,
    engineer_features,
    feature_engineering_report,
)
from .modeling import (
    build_models,
    cross_validate_model,
    fit_final_model,
    ols_diagnostic,
    save_model,
    tune_regularisation,
)
from .preprocessing import get_xy, save_preprocessor_metadata
from .utils import (
    LOG,
    configure_logging,
    ensure_utf8_stdout,
    save_json,
    save_table,
    timer,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Home Credit default-risk end-to-end pipeline")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Folder containing application_train.csv / application_test.csv")
    parser.add_argument("--fast", action="store_true",
                        help="Smoke test: stratified subsample, 2-fold CV, fewer trees, no SMOTE/SHAP")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional stratified row cap")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-cv", action="store_true", help="Skip cross-validation (not recommended)")
    parser.add_argument("--no-smote", action="store_true")
    parser.add_argument("--no-shap", action="store_true")
    parser.add_argument("--no-submission", action="store_true")
    parser.add_argument("--no-report", action="store_true")
    return parser.parse_args(argv)


def environment_metadata() -> dict[str, Any]:
    import importlib.metadata as md

    packages = {}
    for pkg in ("pandas", "numpy", "scikit-learn", "scipy", "matplotlib",
                "seaborn", "lightgbm", "imbalanced-learn", "shap", "fpdf2", "pyarrow"):
        try:
            packages[pkg] = md.version(pkg)
        except Exception:
            packages[pkg] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ensure_utf8_stdout()
    config = Config(
        data_dir=args.data_dir,
        seed=args.seed,
        fast=args.fast,
        max_rows=args.max_rows,
        run_smote=not args.no_smote,
        run_shap=not args.no_shap,
        save_submission=not args.no_submission,
        make_report=not args.no_report,
    )
    configure_logging(config.reports_dir / f"run_{config.tag}.log")
    started = time.perf_counter()
    LOG.info("=" * 78)
    LOG.info("HOME CREDIT DEFAULT RISK — END-TO-END PIPELINE (%s mode)", config.tag.upper())
    LOG.info("=" * 78)

    # ---------------------------------------------------------------- Phase 1
    raw = load_raw_data(config)
    shapes = validate_shapes(raw.train, raw.test)

    splits = make_splits(raw.train, config)
    cleaned, cleaning_artifacts = apply_cleaning(splits, config)

    outliers = outlier_audit(cleaned["train"])
    save_table(outliers, config.tab("outlier_audit.csv"))

    # ---------------------------------------------------------------- Phase 3 (deterministic FE)
    engineered = {name: engineer_features(frame) for name, frame in cleaned.items()}
    spec = build_feature_spec(engineered["train"], config)
    fe_summary = feature_engineering_report(cleaned["train"], engineered["train"], spec, config)

    # ---------------------------------------------------------------- Phase 2
    eda_summary = run_eda(engineered["train"], cleaning_artifacts.missing_table, config)

    X_train, y_train = get_xy(engineered["train"], spec)
    X_val, y_val = get_xy(engineered["val"], spec)
    X_test, y_test = get_xy(engineered["test"], spec)
    test_ids = engineered["test"]["SK_ID_CURR"].reset_index(drop=True)
    LOG.info("Feature matrix: train=%s, val=%s, test=%s", X_train.shape, X_val.shape, X_test.shape)

    # ---------------------------------------------------------------- Phase 4
    ols_summary = ols_diagnostic(
        spec, X_train, y_train, X_val, y_val, X_test, y_test, config
    )

    models = build_models(spec, config)
    tuning = tune_regularisation(models, X_train, y_train, X_val, y_val, config)

    fitted = {}
    for key, model_spec in models.items():
        cv_result = {} if args.skip_cv else cross_validate_model(model_spec, X_train, y_train, config)
        fitted_model = fit_final_model(model_spec, X_train, y_train, X_val, X_test)
        fitted_model.cv = cv_result
        fitted[key] = fitted_model

    # ---------------------------------------------------------------- Phase 5
    comparison, all_metrics = evaluate_models(
        fitted, y_val, y_test, test_ids, config
    )
    plot_model_comparison(comparison, config)
    plot_roc_pr_curves(fitted, y_test, config)
    plot_calibration(fitted, y_test, comparison, config)
    plot_confusion_matrices(fitted, y_test, comparison, config)

    best_key = comparison.iloc[0]["Model Key"]
    best = fitted[best_key]
    plot_threshold_analysis(best, y_val, config)
    error_summary = error_analysis(best, X_test, y_test, test_ids, config)
    LOG.info("Best model by CV: %s (CV ROC-AUC %.5f, test ROC-AUC %.5f)",
             best.spec.name, best.cv.get("roc_auc_mean", float("nan")),
             best.test_metrics["roc_auc"])

    logistic_keys = [k for k in fitted if fitted[k].spec.is_linear]
    best_logistic_key = max(
        logistic_keys,
        key=lambda k: fitted[k].cv.get("roc_auc_mean", fitted[k].val_metrics["roc_auc"]),
    )
    logistic_meta = save_preprocessor_metadata(
        fitted[best_logistic_key].pipeline.named_steps["preprocessor"],
        spec, config, tag="best_logistic",
    )
    best_meta = save_preprocessor_metadata(
        best.pipeline.named_steps["preprocessor"], spec, config, tag="best_model",
    )
    explain_summary = run_explainability(
        fitted, comparison, X_test, y_test, logistic_meta, config
    )

    # ---------------------------------------------------------- persist models
    if config.save_models:
        save_model(best.pipeline, config.models_dir / "best_model.joblib")
        save_model(fitted[best_logistic_key].pipeline, config.models_dir / "best_logistic.joblib")
        save_model(fitted["LogReg-L1-Balanced"].pipeline, config.models_dir / "lasso_logistic.joblib")
        save_json({
            "best_model_key": best_key,
            "best_model_name": best.spec.name,
            "decision_threshold": best.threshold,
            "test_roc_auc": best.test_metrics["roc_auc"],
            "test_f1_at_tuned": best.test_metrics["f1_1"],
            "feature_spec": spec.as_dict(),
            "preprocessor_encoded_features": len(best_meta["raw_names"]),
            "note": "Pipeline consumes cleaned + engineered application features; see src/cleaning.py and src/features.py.",
        }, config.models_dir / "best_model_metadata.json")

    # ------------------------------------------------- optional submission
    submission_note = None
    if config.save_submission:
        try:
            LOG.info("Scoring application_test.csv with the refit train+validation model ...")
            test_clean = prepare_inference_frame(raw.test, cleaning_artifacts, config)
            test_engineered = engineer_features(test_clean)
            feature_cols = spec.numeric + spec.categorical_low + spec.categorical_freq + spec.categorical_target
            X_sub = test_engineered.reindex(columns=feature_cols)
            missing_cols = [c for c in feature_cols if c not in test_engineered.columns]
            if missing_cols:
                LOG.warning("application_test is missing %d feature columns; filled with NaN: %s",
                            len(missing_cols), missing_cols[:5])

            X_train_val = pd.concat([X_train, X_val], axis=0)
            y_train_val = pd.concat([y_train, y_val], axis=0)
            final_pipeline = clone(best.spec.pipeline)
            with timer(f"Refit {best.spec.name} on train+validation for submission"):
                final_pipeline.fit(X_train_val, y_train_val)
            sub_prob = final_pipeline.predict_proba(X_sub)[:, 1]
            submission = pd.DataFrame({
                "SK_ID_CURR": test_engineered["SK_ID_CURR"].astype(int).to_numpy(),
                "TARGET": sub_prob,
            })
            save_table(submission, config.reports_dir / "submission.csv")
            submission_note = {
                "rows": int(len(submission)),
                "mean_predicted_probability": float(sub_prob.mean()),
                "predicted_bad_rate_at_threshold": float((sub_prob >= best.threshold).mean()),
                "threshold": best.threshold,
                "model_refit_on": "train + validation",
            }
            save_json(submission_note, config.tab("submission_summary.json"))
        except Exception as exc:  # submission is optional; never hide the main results
            LOG.exception("Submission scoring failed: %s", exc)

    # ---------------------------------------------------------------- Phase 6
    runtime = time.perf_counter() - started
    project_metadata = {
        "title": "Home Credit Default Risk — End-to-End Data Science Project",
        "run_tag": config.tag,
        "seed": config.seed,
        "data_dir": str(config.data_dir),
        "raw_shapes": shapes,
        "split_rows": {k: int(len(v)) for k, v in engineered.items()},
        "feature_matrix": {
            "train": list(X_train.shape), "validation": list(X_val.shape), "test": list(X_test.shape),
        },
        "default_rates": {
            "train": float(y_train.mean()), "validation": float(y_val.mean()), "test": float(y_test.mean()),
        },
        "cleaning": cleaning_artifacts.delete_log,
        "feature_engineering": fe_summary,
        "best_model": {
            "key": best_key, "name": best.spec.name,
            "test_roc_auc": best.test_metrics["roc_auc"],
            "test_pr_auc": best.test_metrics["pr_auc"],
            "test_f1_tuned": best.test_metrics["f1_1"],
            "threshold": best.threshold,
            "cv_roc_auc_mean": best.cv.get("roc_auc_mean"),
            "cv_roc_auc_std": best.cv.get("roc_auc_std"),
        },
        "ols_diagnostic": ols_summary,
        "error_analysis": error_summary["summary"],
        "cost_analysis": error_summary["cost"],
        "submission": submission_note,
        "runtime_seconds": float(runtime),
        "environment": environment_metadata(),
        "config": {k: v for k, v in asdict(config).items() if k != "team"},
    }
    save_json(project_metadata, config.tab("project_metadata.json"))
    save_json(eda_summary, config.tab("eda_summary.json"))  # ensure final copy

    report_ready = False
    if config.make_report:
        from .report_builder import build_report, build_slides, update_readme

        try:
            build_report(config)
            report_ready = True
        except Exception as exc:
            LOG.exception("PDF report generation failed: %s", exc)
        try:
            build_slides(config)
        except Exception as exc:
            LOG.exception("Slide generation failed: %s", exc)
        try:
            update_readme(config)
        except Exception as exc:
            LOG.exception("README leaderboard update failed: %s", exc)

    LOG.info("=" * 78)
    LOG.info("PIPELINE COMPLETE in %.1f min", runtime / 60)
    LOG.info("Leaderboard:\n%s", comparison[[
        "Rank", "Model Name", "CV ROC-AUC Mean", "Test ROC-AUC", "F1 @Tuned", "Brier @Tuned"
    ]].to_string(index=False))
    if report_ready:
        LOG.info("Report: %s", config.reports_dir / "final_report.pdf")
    LOG.info("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
