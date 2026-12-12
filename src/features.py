"""Phase 3 — domain feature engineering and feature-role discovery.

All transformations are deterministic, row-wise functions of a single
application.  No target, validation or test information is used here, so this
module cannot leak.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import Config
from .utils import LOG, save_table

DOCUMENT_FLAGS = [f"FLAG_DOCUMENT_{i}" for i in range(2, 22)]
CONTACT_FLAGS = ["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONTACT", "FLAG_EMAIL"]


@dataclass
class FeatureSpec:
    numeric: list[str]
    categorical_low: list[str]
    categorical_freq: list[str]
    categorical_target: list[str]
    engineered: list[str]
    excluded: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_numeric": len(self.numeric),
            "n_categorical_low": len(self.categorical_low),
            "n_categorical_freq": len(self.categorical_freq),
            "n_categorical_target": len(self.categorical_target),
            "n_engineered": len(self.engineered),
            "numeric": self.numeric,
            "categorical_low": self.categorical_low,
            "categorical_freq": self.categorical_freq,
            "categorical_target": self.categorical_target,
            "engineered": self.engineered,
            "excluded": self.excluded,
        }


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.replace(0, np.nan)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create financially motivated ratios and aggregations (15 new features)."""
    out = df.copy()

    income = out["AMT_INCOME_TOTAL"]
    credit = out["AMT_CREDIT"]
    annuity = out["AMT_ANNUITY"]
    goods = out["AMT_GOODS_PRICE"]
    family = out["CNT_FAM_MEMBERS"]

    # --- affordability / leverage -------------------------------------------------
    out["CREDIT_INCOME_RATIO"] = _safe_div(credit, income)
    out["ANNUITY_INCOME_RATIO"] = _safe_div(annuity, income)
    out["CREDIT_TERM_MONTHS"] = _safe_div(credit, annuity)
    out["GOODS_CREDIT_RATIO"] = _safe_div(goods, credit)
    out["CREDIT_PER_FAMILY_MEMBER"] = _safe_div(credit, family)
    out["ANNUITY_PER_FAMILY_MEMBER"] = _safe_div(annuity, family)
    out["INCOME_PER_FAMILY_MEMBER"] = _safe_div(income, family)
    out["CHILD_RATIO"] = _safe_div(out["CNT_CHILDREN"], family)

    # --- employment / life-cycle --------------------------------------------------
    out["EMPLOYED_AGE_RATIO"] = _safe_div(out["EMPLOYED_YEARS"], out["AGE_YEARS"])
    out["AGE_AT_EMPLOYMENT_START"] = out["AGE_YEARS"] - out["EMPLOYED_YEARS"]

    # --- external bureau-style score aggregation ---------------------------------
    ext_cols = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in out.columns]
    if ext_cols:
        ext = out[ext_cols]
        out["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
        out["EXT_SOURCE_MIN"] = ext.min(axis=1)
        out["EXT_SOURCE_MAX"] = ext.max(axis=1)
        out["EXT_SOURCE_STD"] = ext.std(axis=1, ddof=0)
        out["EXT_SOURCE_PROD"] = ext.prod(axis=1, min_count=1)
        out["EXT_SOURCE_COUNT"] = ext.notna().sum(axis=1).astype(np.int8)

    # --- behavioural completeness -------------------------------------------------
    doc_cols = [c for c in DOCUMENT_FLAGS if c in out.columns]
    if doc_cols:
        out["DOCUMENT_COUNT"] = out[doc_cols].sum(axis=1)
    contact_cols = [c for c in CONTACT_FLAGS if c in out.columns]
    if contact_cols:
        out["CONTACT_COUNT"] = out[contact_cols].sum(axis=1)

    # --- variance-stabilising transforms for linear models -----------------------
    out["LOG_AMT_INCOME_TOTAL"] = np.log1p(out["AMT_INCOME_TOTAL"].clip(lower=0))
    out["LOG_AMT_CREDIT"] = np.log1p(out["AMT_CREDIT"].clip(lower=0))
    out["LOG_AMT_ANNUITY"] = np.log1p(out["AMT_ANNUITY"].clip(lower=0))
    out["LOG_AMT_GOODS_PRICE"] = np.log1p(out["AMT_GOODS_PRICE"].clip(lower=0))

    return out


FEATURE_DOCUMENTATION = [
    ("CREDIT_INCOME_RATIO", "AMT_CREDIT / AMT_INCOME_TOTAL", "Affordability",
     "Total debt relative to annual income; the core leverage measure in credit scoring."),
    ("ANNUITY_INCOME_RATIO", "AMT_ANNUITY / AMT_INCOME_TOTAL", "Affordability",
     "Share of annual income consumed by the loan instalment; proxied debt-service ratio."),
    ("CREDIT_TERM_MONTHS", "AMT_CREDIT / AMT_ANNUITY", "Affordability",
     "Implied repayment horizon in months; long terms increase exposure to income shocks."),
    ("GOODS_CREDIT_RATIO", "AMT_GOODS_PRICE / AMT_CREDIT", "Collateral",
     "Fraction of the purchase covered by the loan; values above 1 imply a cash down-payment."),
    ("INCOME_PER_FAMILY_MEMBER", "AMT_INCOME_TOTAL / CNT_FAM_MEMBERS", "Capacity",
     "Disposable capacity after accounting for household size."),
    ("CREDIT_PER_FAMILY_MEMBER", "AMT_CREDIT / CNT_FAM_MEMBERS", "Capacity",
     "Leverage per household member."),
    ("ANNUITY_PER_FAMILY_MEMBER", "AMT_ANNUITY / CNT_FAM_MEMBERS", "Capacity",
     "Instalment burden per household member."),
    ("CHILD_RATIO", "CNT_CHILDREN / CNT_FAM_MEMBERS", "Capacity",
     "Household dependency ratio; children consume income without contributing."),
    ("EMPLOYED_AGE_RATIO", "EMPLOYED_YEARS / AGE_YEARS", "Stability",
     "Career stability: fraction of life spent in employment."),
    ("AGE_AT_EMPLOYMENT_START", "AGE_YEARS - EMPLOYED_YEARS", "Stability",
     "Age when the applicant started working; early entry can signal lower education."),
    ("EXT_SOURCE_MEAN", "mean(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3)", "Bureau signal",
     "Consensus of the three normalised external risk scores, robust to one missing source."),
    ("EXT_SOURCE_MIN", "min(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3)", "Bureau signal",
     "Worst external score: conservative risk view."),
    ("EXT_SOURCE_MAX", "max(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3)", "Bureau signal",
     "Best external score: captures applicants with at least one strong bureau record."),
    ("EXT_SOURCE_STD", "std(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3)", "Bureau signal",
     "Disagreement between bureaus; high dispersion flags inconsistent credit histories."),
    ("EXT_SOURCE_PROD", "EXT_SOURCE_1 * EXT_SOURCE_2 * EXT_SOURCE_3", "Bureau signal",
     "Multiplicative consensus; punishes any single very weak score."),
    ("EXT_SOURCE_COUNT", "count of non-missing external scores", "Bureau signal",
     "Thin-file indicator: fewer bureau records means less verifiable credit history."),
    ("DOCUMENT_COUNT", "sum(FLAG_DOCUMENT_2..21)", "Verification",
     "Number of documents supplied; more documentation signals a verifiable application."),
    ("CONTACT_COUNT", "sum(FLAG_MOBIL, FLAG_EMP_PHONE, FLAG_WORK_PHONE, FLAG_CONTACT, FLAG_EMAIL)", "Verification",
     "Reachability across contact channels; low reachability raises collection risk."),
    ("LOG_AMT_INCOME_TOTAL", "log1p(AMT_INCOME_TOTAL)", "Transform",
     "Compresses the 117M income outlier and stabilises linear-model residuals."),
    ("LOG_AMT_CREDIT", "log1p(AMT_CREDIT)", "Transform",
     "Compresses the right-skewed credit distribution."),
    ("LOG_AMT_ANNUITY", "log1p(AMT_ANNUITY)", "Transform",
     "Variance-stabilised instalment amount for linear and distance-based models."),
    ("LOG_AMT_GOODS_PRICE", "log1p(AMT_GOODS_PRICE)", "Transform",
     "Variance-stabilised purchase price."),
    ("N_MISSING", "number of missing fields per applicant", "Data quality",
     "Row-level non-response burden; thin files often carry different risk."),
]


def build_feature_spec(df: pd.DataFrame, config: Config) -> FeatureSpec:
    excluded = {"SK_ID_CURR", "TARGET"}
    engineered_names = {name for name, *_ in FEATURE_DOCUMENTATION}

    categorical = [c for c in df.select_dtypes(include=["object"]).columns if c not in excluded]
    numeric = [c for c in df.select_dtypes(include=[np.number]).columns if c not in excluded]

    # Explicit role assignment keeps the encoding policy auditable.
    target_encoded = [c for c in categorical if df[c].nunique(dropna=True) > 20]
    frequency_encoded = [c for c in ("OCCUPATION_TYPE",) if c in categorical]
    low_card = [c for c in categorical if c not in target_encoded and c not in frequency_encoded]

    return FeatureSpec(
        numeric=numeric,
        categorical_low=low_card,
        categorical_freq=frequency_encoded,
        categorical_target=target_encoded,
        engineered=sorted(engineered_names),
        excluded=sorted(excluded),
    )


def save_feature_documentation(config: Config) -> pd.DataFrame:
    table = pd.DataFrame(
        FEATURE_DOCUMENTATION,
        columns=["feature", "definition", "theme", "rationale"],
    )
    save_table(table, config.tab("feature_engineering_dictionary.csv"))
    return table


def feature_engineering_report(before: pd.DataFrame, after: pd.DataFrame, spec: FeatureSpec,
                               config: Config) -> dict[str, Any]:
    summary = {
        "columns_before": int(before.shape[1]),
        "columns_after": int(after.shape[1]),
        "features_created": int(after.shape[1] - before.shape[1]),
        "numeric_features": len(spec.numeric),
        "low_cardinality_categoricals": len(spec.categorical_low),
        "frequency_encoded": spec.categorical_freq,
        "target_encoded": spec.categorical_target,
        "engineered_features": len(FEATURE_DOCUMENTATION),
    }
    save_table(pd.DataFrame([summary]), config.tab("feature_engineering_summary.csv"))
    save_feature_documentation(config)
    LOG.info(
        "Feature engineering: %d -> %d columns (%d documented features)",
        before.shape[1], after.shape[1], len(FEATURE_DOCUMENTATION),
    )
    return summary
