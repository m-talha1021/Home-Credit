"""Central configuration for the Home Credit project.

All paths are resolved relative to the repository root so the pipeline can run
unchanged on a laptop, on a university lab machine, or on Google Colab.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Folders that have been used to ship the data with the assignment.  The first
# directory that contains application_train.csv wins.  HC_DATA_DIR overrides.
DATA_DIR_CANDIDATES = (
    PROJECT_ROOT / "data",
    PROJECT_ROOT / "data" / "home-credit-default-risk",
    PROJECT_ROOT / "required data" / "home-credit-default-risk" / "home-credit-default-risk",
    PROJECT_ROOT / "required data" / "home-credit-default-risk",
)

TRAIN_FILE = "application_train.csv"
TEST_FILE = "application_test.csv"
DICTIONARY_FILE = "HomeCredit_columns_description.csv"

EXPECTED_TRAIN_SHAPE = (307_511, 122)
EXPECTED_TEST_SHAPE = (48_744, 121)

# Columns whose missingness is caused by the data-collection mechanism rather
# than by a random non-response.  Used by the missing-value taxonomy.
STRUCTURAL_MISSING = {
    "OWN_CAR_AGE": "Only recorded when FLAG_OWN_CAR == 'Y' (no car -> no age).",
    "OCCUPATION_TYPE": "Not collected for pensioners / unemployed applicants; tied to NAME_INCOME_TYPE.",
    "FONDKAPREMONT_MODE": "Building-management field only present in the property register extract.",
    "HOUSETYPE_MODE": "Property-register field; absent when the building record was not matched.",
    "WALLSMATERIAL_MODE": "Property-register field; absent when the building record was not matched.",
    "EMERGENCYSTATE_MODE": "Property-register field; absent when the building record was not matched.",
}

# All building/apartment variables share a single property-register record.
BUILDING_PREFIXES = (
    "COMMONAREA_", "NONLIVINGAPARTMENTS_", "LIVINGAPARTMENTS_", "FLOORSMIN_",
    "YEARS_BUILD_", "LANDAREA_", "BASEMENTAREA_", "NONLIVINGAREA_", "ELEVATORS_",
    "APARTMENTS_", "ENTRANCES_", "LIVINGAREA_", "FLOORSMAX_", "TOTALAREA_",
    "YEARS_BEGINEXPLUATATION_",
)
BUILDING_COLUMNS = (
    "APARTMENTS_AVG", "APARTMENTS_MEDI", "APARTMENTS_MODE", "BASEMENTAREA_AVG",
    "BASEMENTAREA_MEDI", "BASEMENTAREA_MODE", "COMMONAREA_AVG", "COMMONAREA_MEDI",
    "COMMONAREA_MODE", "ELEVATORS_AVG", "ELEVATORS_MEDI", "ELEVATORS_MODE",
    "ENTRANCES_AVG", "ENTRANCES_MEDI", "ENTRANCES_MODE", "FLOORSMAX_AVG",
    "FLOORSMAX_MEDI", "FLOORSMAX_MODE", "FLOORSMIN_AVG", "FLOORSMIN_MEDI",
    "FLOORSMIN_MODE", "LANDAREA_AVG", "LANDAREA_MEDI", "LANDAREA_MODE",
    "LIVINGAPARTMENTS_AVG", "LIVINGAPARTMENTS_MEDI", "LIVINGAPARTMENTS_MODE",
    "LIVINGAREA_AVG", "LIVINGAREA_MEDI", "LIVINGAREA_MODE",
    "NONLIVINGAPARTMENTS_AVG", "NONLIVINGAPARTMENTS_MEDI", "NONLIVINGAPARTMENTS_MODE",
    "NONLIVINGAREA_AVG", "NONLIVINGAREA_MEDI", "NONLIVINGAREA_MODE",
    "TOTALAREA_MODE", "YEARS_BEGINEXPLUATATION_AVG", "YEARS_BEGINEXPLUATATION_MEDI",
    "YEARS_BEGINEXPLUATATION_MODE", "YEARS_BUILD_AVG", "YEARS_BUILD_MEDI",
    "YEARS_BUILD_MODE",
)


def _load_team() -> dict[str, Any]:
    path = PROJECT_ROOT / "config" / "team.json"
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    return {
        "team_name": "Home Credit Default Risk — End-to-End Data Science Project",
        "members": [
            {"name": "Member 1 (edit config/team.json)", "phase": "1 — Data cleaning & leakage-safe split",
             "deliverable": "Missing-value taxonomy, anomaly fixes, audit tables, split manifest"},
            {"name": "Member 2 (edit config/team.json)", "phase": "2 — EDA & statistical testing",
             "deliverable": "Target imbalance, risk profiles, correlation/multicollinearity audit"},
            {"name": "Member 3 (edit config/team.json)", "phase": "3 — Feature engineering & imbalance handling",
             "deliverable": "Engineered ratios, ColumnTransformer, encoder/scaler pipeline, SMOTE/class weights"},
            {"name": "Member 4 (edit config/team.json)", "phase": "4–6 — Modeling, evaluation, explainability, report",
             "deliverable": "OLS diagnostic, Logit/Ridge/Lasso, trees, leaderboard, SHAP, PDF, slides"},
        ],
    }


@dataclass
class Config:
    """Runtime configuration shared by every pipeline stage."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path | None = None
    reports_dir: Path = PROJECT_ROOT / "reports"
    figures_dir: Path = PROJECT_ROOT / "reports" / "figures"
    tables_dir: Path = PROJECT_ROOT / "reports" / "tables"
    predictions_dir: Path = PROJECT_ROOT / "reports" / "predictions"
    models_dir: Path = PROJECT_ROOT / "models"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"

    seed: int = 42
    test_size: float = 0.15
    val_size: float = 0.15            # fraction of the remaining 85%
    cv_folds: int = 5
    fast: bool = False
    max_rows: int | None = None

    missing_drop_threshold: float = 0.60
    missing_flag_threshold: float = 0.10
    low_card_max: int = 20
    winsor_low: float = 0.001
    winsor_high: float = 0.999

    n_jobs: int = -1
    tune_c_grid_l2: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    tune_c_grid_l1: tuple[float, ...] = (0.003, 0.01, 0.05, 0.2)
    rf_trees: int = 250
    rf_depth: int = 14
    lgbm_trees: int = 700
    run_smote: bool = True
    run_shap: bool = True
    save_models: bool = True
    save_submission: bool = True
    make_report: bool = True
    make_slides: bool = True

    team: dict[str, Any] = field(default_factory=_load_team)

    def __post_init__(self) -> None:
        if self.data_dir is not None:
            self.data_dir = Path(self.data_dir)
        if self.fast:
            self.cv_folds = 2
            self.tune_c_grid_l2 = (0.1, 1.0)
            self.tune_c_grid_l1 = (0.01, 0.05)
            self.rf_trees = 80
            self.rf_depth = 10
            self.lgbm_trees = 250
            self.run_smote = False
            self.run_shap = False
            if self.max_rows is None:
                self.max_rows = 60_000
        self.ensure_dirs()

    # ------------------------------------------------------------------ paths
    def ensure_dirs(self) -> None:
        for path in (
            self.reports_dir, self.figures_dir, self.tables_dir,
            self.predictions_dir, self.models_dir, self.processed_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def resolve_data_dir(self) -> Path:
        """Locate the three raw CSV files, with a helpful error message."""
        if self.data_dir is not None:
            candidates = [Path(self.data_dir)]
        elif os.environ.get("HC_DATA_DIR"):
            candidates = [Path(os.environ["HC_DATA_DIR"])]
        else:
            candidates = list(DATA_DIR_CANDIDATES)

        for candidate in candidates:
            if (candidate / TRAIN_FILE).exists() and (candidate / TEST_FILE).exists():
                self.data_dir = candidate
                return candidate
        searched = "\n".join(f"  - {c}" for c in candidates)
        raise FileNotFoundError(
            "Could not find application_train.csv and application_test.csv.\n"
            "Searched:\n" + searched + "\n\n"
            "Fix: set HC_DATA_DIR, pass --data-dir, or place the CSVs in data/."
        )

    # --------------------------------------------------------------- helpers
    @property
    def tag(self) -> str:
        return "fast" if self.fast else "full"

    def fig(self, name: str) -> Path:
        return self.figures_dir / name

    def tab(self, name: str) -> Path:
        return self.tables_dir / name

    def pred(self, name: str) -> Path:
        return self.predictions_dir / name
