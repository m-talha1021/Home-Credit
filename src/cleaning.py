"""Phase 1 — data audit, cleaning, anomaly fixes and leakage-safe preparation.

Every decision that could learn from the data (drop list, missingness taxonomy,
missing-indicator list) is estimated on the training split only and then applied
unchanged to validation and test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from .config import BUILDING_COLUMNS, STRUCTURAL_MISSING, Config
from .utils import LOG, human_int, save_json, save_table, timer

DAY_COLUMN_MAP = {
    "DAYS_BIRTH": "AGE_YEARS",
    "DAYS_EMPLOYED": "EMPLOYED_YEARS",
    "DAYS_ID_PUBLISH": "ID_PUBLISH_YEARS_AGO",
    "DAYS_REGISTRATION": "REGISTRATION_YEARS_AGO",
    "DAYS_LAST_PHONE_CHANGE": "PHONE_CHANGE_YEARS_AGO",
}

GROUP_DRIVERS = [
    "CODE_GENDER",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_HOUSING_TYPE",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
]


@dataclass
class CleaningArtifacts:
    missing_table: pd.DataFrame
    dropped_columns: list[str]
    missing_flags: list[str]
    anomaly_table: pd.DataFrame
    delete_log: dict[str, Any] = field(default_factory=dict)


def _chi2_p(missing: pd.Series, target: pd.Series) -> float:
    table = pd.crosstab(missing, target)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return float("nan")
    try:
        return float(chi2_contingency(table, correction=False)[1])
    except ValueError:
        return float("nan")


def _max_group_gap(df: pd.DataFrame, column: str) -> tuple[float, str]:
    """Largest spread in missingness across observed population segments."""
    best_gap, best_group = 0.0, ""
    for driver in GROUP_DRIVERS:
        if driver not in df.columns or driver == column:
            continue
        grouped = df.groupby(driver, dropna=True)[column].apply(lambda s: s.isna().mean())
        if len(grouped) < 2:
            continue
        gap = float(grouped.max() - grouped.min())
        if gap > best_gap:
            best_gap, best_group = gap, driver
    # Income quartiles add a continuous-population check.
    if "AMT_INCOME_TOTAL" in df.columns and column != "AMT_INCOME_TOTAL":
        try:
            bins = pd.qcut(df["AMT_INCOME_TOTAL"], 4, duplicates="drop")
            grouped = df.groupby(bins, observed=True)[column].apply(lambda s: s.isna().mean())
            gap = float(grouped.max() - grouped.min())
            if gap > best_gap:
                best_gap, best_group = gap, "AMT_INCOME_TOTAL quartile"
        except (ValueError, TypeError):
            pass
    return best_gap, best_group


def build_missing_taxonomy(train: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Quantify and classify missingness for every raw column.

    Labels are evidence-based but deliberately worded as *MCAR-consistent* or
    *MAR-consistent*: a formal Little's MCAR test assumes multivariate normality
    and is not credible on this many mixed-type, structurally absent fields.
    """
    records: list[dict[str, Any]] = []
    n = len(train)
    y = train["TARGET"]

    for col in train.columns:
        if col == "TARGET":
            continue
        s = train[col]
        n_missing = int(s.isna().sum())
        pct_missing = n_missing / n
        if n_missing == 0:
            records.append({
                "feature": col, "dtype": str(s.dtype), "n_missing": 0,
                "pct_missing": 0.0, "n_unique": int(s.nunique(dropna=True)),
                "target_rate_gap_pp": 0.0, "chi2_p_value": np.nan,
                "max_segment_gap_pp": 0.0, "segment_driver": "",
                "mechanism": "Complete", "rationale": "No missing values.",
                "action": "Keep",
            })
            continue

        missing = s.isna()
        gap_pp = 100.0 * (float(y[missing].mean()) - float(y[~missing].mean()))
        p_value = _chi2_p(missing, y)
        segment_gap_pp, segment_driver = _max_group_gap(train, col)
        segment_gap_pp *= 100.0

        is_building = col in BUILDING_COLUMNS
        if col in STRUCTURAL_MISSING:
            mechanism = "Structural"
            rationale = STRUCTURAL_MISSING[col]
        elif is_building:
            mechanism = "Structural"
            rationale = (
                "Building/apartment record is absent for this application; the field is "
                "not applicable rather than a failed response."
            )
        elif (p_value == p_value and p_value < 0.01 and abs(gap_pp) >= 1.0):
            mechanism = "MAR-consistent"
            rationale = (
                f"Missingness is associated with TARGET (gap {gap_pp:+.2f} pp, "
                f"chi-square p={p_value:.2g}); observed risk differs by response status."
            )
        elif segment_gap_pp >= 5.0:
            mechanism = "MAR-consistent"
            rationale = (
                f"Missingness varies by {segment_driver} (max gap {segment_gap_pp:.1f} pp), "
                "so it is explainable by observed applicant characteristics."
            )
        else:
            mechanism = "MCAR-consistent"
            rationale = (
                f"No material association with TARGET (gap {gap_pp:+.2f} pp) or observed "
                f"segments (max gap {segment_gap_pp:.1f} pp)."
            )

        action = "Keep"
        if pct_missing > config.missing_drop_threshold:
            action = f"Drop (>{config.missing_drop_threshold:.0%} missing)"
        elif mechanism == "MCAR-consistent" and pct_missing < 0.01:
            action = "Keep (negligible missingness)"
        elif pct_missing >= config.missing_flag_threshold:
            how = "mode" if s.dtype == object else "median"
            action = f"Impute {how} + missing indicator"
        elif pct_missing > 0:
            how = "mode" if s.dtype == object else "median"
            action = f"Impute {how}"

        records.append({
            "feature": col, "dtype": str(s.dtype), "n_missing": n_missing,
            "pct_missing": pct_missing, "n_unique": int(s.nunique(dropna=True)),
            "target_rate_gap_pp": gap_pp, "chi2_p_value": p_value,
            "max_segment_gap_pp": segment_gap_pp, "segment_driver": segment_driver,
            "mechanism": mechanism, "rationale": rationale, "action": action,
        })

    table = pd.DataFrame(records).sort_values("pct_missing", ascending=False)
    table["pct_missing"] = (100 * table["pct_missing"]).round(2)
    table["target_rate_gap_pp"] = table["target_rate_gap_pp"].round(2)
    table["max_segment_gap_pp"] = table["max_segment_gap_pp"].round(2)
    return table


def _clean_frame(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Row-wise fixes that do not learn anything from the data."""
    out = df.copy()

    # --- sentinel: 365243 days of employment means "not employed / unknown" ----
    sentinel = out["DAYS_EMPLOYED"] == 365_243
    out["DAYS_EMPLOYED_ANOM"] = sentinel.astype(np.int8)
    out.loc[sentinel, "DAYS_EMPLOYED"] = np.nan

    # --- rare / placeholder categories -----------------------------------------
    if "CODE_GENDER" in out.columns:
        out.loc[out["CODE_GENDER"] == "XNA", "CODE_GENDER"] = np.nan
    if "NAME_FAMILY_STATUS" in out.columns:
        out.loc[out["NAME_FAMILY_STATUS"] == "Unknown", "NAME_FAMILY_STATUS"] = np.nan
    if "ORGANIZATION_TYPE" in out.columns:
        # XNA is a meaningful category here (mostly pensioners / not employed).
        out["ORGANIZATION_TYPE"] = out["ORGANIZATION_TYPE"].replace({"XNA": "Not employed"})

    # --- negative day counters -> positive, interpretable scales ---------------
    for src, dst in DAY_COLUMN_MAP.items():
        if src in out.columns:
            out[dst] = -out[src].astype(float) / 365.25
            out = out.drop(columns=[src])

    return out


def _prepare_frame(
    frame: pd.DataFrame,
    dropped_columns: list[str],
    flag_cols: list[str],
    config: Config,
    has_target: bool = True,
) -> pd.DataFrame:
    """Apply the train-derived cleaning recipe to any application frame."""
    out = frame.drop(columns=[c for c in dropped_columns if c in frame.columns])
    out = _clean_frame(out, config)

    # Row-wise missing count uses the retained, pre-imputation columns only.
    excluded = {"SK_ID_CURR"} | ({"TARGET"} if has_target else set())
    feature_cols = [c for c in out.columns if c not in excluded]
    out["N_MISSING"] = out[feature_cols].isna().sum(axis=1).astype(np.int16)

    # Binary missingness indicators (list learned on train only).
    for col in flag_cols:
        if col in out.columns:
            out[f"MISS_{col}"] = out[col].isna().astype(np.int8)
    return out


def prepare_inference_frame(
    frame: pd.DataFrame, artifacts: CleaningArtifacts, config: Config
) -> pd.DataFrame:
    """Clean application_test.csv with the exact recipe fitted on training data."""
    return _prepare_frame(
        frame, artifacts.dropped_columns, artifacts.missing_flags, config, has_target=False
    )


def apply_cleaning(
    splits: dict[str, pd.DataFrame], config: Config
) -> tuple[dict[str, pd.DataFrame], CleaningArtifacts]:
    train, val, test = splits["train"], splits["val"], splits["test"]

    with timer("Missing-value taxonomy (train split only)"):
        taxonomy = build_missing_taxonomy(train, config)

    drop_mask = taxonomy["action"].str.startswith("Drop")
    dropped_columns = taxonomy.loc[drop_mask, "feature"].tolist()

    # Zero-variance columns are useless and can break some encoders.
    constant = [c for c in train.columns if c != "TARGET" and train[c].nunique(dropna=False) <= 1]
    dropped_columns = sorted(set(dropped_columns) | set(constant))

    flag_cols = [
        r.feature for r in taxonomy.itertuples()
        if r.feature not in dropped_columns
        and r.pct_missing >= 100 * config.missing_flag_threshold
        and r.feature not in DAY_COLUMN_MAP
    ]

    log = {
        "missing_drop_threshold": config.missing_drop_threshold,
        "missing_flag_threshold": config.missing_flag_threshold,
        "dropped_columns": dropped_columns,
        "constant_columns": constant,
        "n_dropped": len(dropped_columns),
        "missing_flags": flag_cols,
        "n_missing_flags": len(flag_cols),
        "group_drivers_used_for_taxonomy": GROUP_DRIVERS,
        "structural_missing_columns": list(STRUCTURAL_MISSING),
        "building_columns_treated_as_structural": list(BUILDING_COLUMNS),
    }

    cleaned: dict[str, pd.DataFrame] = {}
    anomaly_rows: list[dict[str, Any]] = []

    for name, frame in (("train", train), ("val", val), ("test", test)):
        out = _prepare_frame(frame, dropped_columns, flag_cols, config, has_target=True)

        # Audit-only anomalies: never silently deleted.
        checks = {
            "income_zero_or_negative": (out["AMT_INCOME_TOTAL"] <= 0).sum() if "AMT_INCOME_TOTAL" in out else 0,
            "credit_zero_or_negative": (out["AMT_CREDIT"] <= 0).sum() if "AMT_CREDIT" in out else 0,
            "annuity_exceeds_credit": (out["AMT_ANNUITY"] > out["AMT_CREDIT"]).sum() if "AMT_ANNUITY" in out else 0,
            "family_members_zero": (out["CNT_FAM_MEMBERS"] == 0).sum() if "CNT_FAM_MEMBERS" in out else 0,
            "days_employed_sentinel": int(out["DAYS_EMPLOYED_ANOM"].sum()) if "DAYS_EMPLOYED_ANOM" in out else 0,
            "duplicate_rows": int(out.duplicated(subset=["SK_ID_CURR"]).sum()),
        }
        for check, count in checks.items():
            anomaly_rows.append({"split": name, "check": check, "count": int(count)})

        cleaned[name] = out
        LOG.info(
            "Cleaned %-5s -> %s rows | %s -> %s columns | %d missing indicators",
            name, human_int(len(out)), len(frame.columns), out.shape[1], len(flag_cols),
        )

    anomaly_table = pd.DataFrame(anomaly_rows)
    save_table(taxonomy, config.tab("missing_value_taxonomy.csv"))
    save_table(
        taxonomy.head(45)[[
            "feature", "pct_missing", "mechanism", "target_rate_gap_pp",
            "chi2_p_value", "max_segment_gap_pp", "action",
        ]],
        config.tab("missing_value_taxonomy_top45.csv"),
    )
    save_table(anomaly_table, config.tab("anomaly_audit.csv"))
    save_json(log, config.tab("cleaning_log.json"))

    # Persist cleaned splits for reproducibility / external inspection.
    for name, frame in cleaned.items():
        target = config.processed_dir / f"cleaned_{name}.parquet"
        try:
            frame.to_parquet(target, index=False)
        except Exception:
            # Some locked-down lab machines block the parquet DLL; gzip CSV is portable.
            target = config.processed_dir / f"cleaned_{name}.csv.gz"
            frame.to_csv(target, index=False, compression="gzip")
        LOG.info("Saved cleaned %s -> %s", name, target)
    LOG.info("Cleaned splits saved to %s", config.processed_dir)

    return cleaned, CleaningArtifacts(
        missing_table=taxonomy,
        dropped_columns=dropped_columns,
        missing_flags=flag_cols,
        anomaly_table=anomaly_table,
        delete_log=log,
    )


def outlier_audit(df: pd.DataFrame, columns: tuple[str, ...] = (
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
)) -> pd.DataFrame:
    """IQR / percentile audit quoted in the report and used to justify winsorising."""
    rows = []
    for col in columns:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr
        rows.append({
            "feature": col,
            "count": int(s.size),
            "min": float(s.min()),
            "p01": float(s.quantile(0.01)),
            "median": float(s.median()),
            "p99": float(s.quantile(0.99)),
            "p999": float(s.quantile(0.999)),
            "max": float(s.max()),
            "iqr_upper_fence": float(upper_fence),
            "n_above_fence": int((s > upper_fence).sum()),
            "pct_above_fence": float(100 * (s > upper_fence).mean()),
            "max_over_p999": float(s.max() / max(s.quantile(0.999), 1e-9)),
        })
    return pd.DataFrame(rows)
