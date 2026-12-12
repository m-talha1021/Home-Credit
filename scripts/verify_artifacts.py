"""Verify that a pipeline run produced the artefacts required for submission.

Usage:
    python scripts/verify_artifacts.py

The checks are intentionally read-only.  They confirm that the leaderboard is
internally consistent, that the README headline matches the leaderboard, that
the report opens with a Work Distribution page, and that the optional test
submission has one row per application.  PDF checks are skipped when pypdf is
not installed.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "reports/final_report.pdf",
    "slides/project_walkthrough.pdf",
    "reports/tables/model_comparison.csv",
    "reports/tables/project_metadata.json",
    "reports/tables/split_summary.csv",
    "reports/tables/cleaning_log.json",
    "reports/tables/eda_summary.json",
    "reports/tables/model_metrics.json",
    "reports/tables/explainability_summary.json",
    "reports/figures/model_03_roc_pr_curves.png",
    "models/best_model_metadata.json",
]
EXPECTED_TEST_ROWS = 48_744
EXPECTED_LEADERBOARD_COLUMNS = {
    "Rank", "Model Key", "Model Name", "CV ROC-AUC Mean", "CV ROC-AUC Std",
    "Test ROC-AUC", "Test PR-AUC", "F1 @Tuned", "Brier @Tuned",
}

errors: list[str] = []
warnings: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        errors.append(message)


def main() -> int:
    for rel in REQUIRED:
        path = ROOT / rel
        check(path.exists(), f"missing required artefact: {rel}")
        if path.exists():
            check(path.stat().st_size > 0, f"empty artefact: {rel}")

    comparison_path = ROOT / "reports/tables/model_comparison.csv"
    if not comparison_path.exists():
        print("Cannot continue: model_comparison.csv is missing.")
        return 1

    board = pd.read_csv(comparison_path)
    missing_cols = EXPECTED_LEADERBOARD_COLUMNS - set(board.columns)
    check(not missing_cols, f"leaderboard is missing columns: {sorted(missing_cols)}")
    check(len(board) >= 6, f"leaderboard has only {len(board)} models")
    if "Rank" in board.columns:
        check(list(board["Rank"]) == sorted(board["Rank"]),
              "leaderboard Rank column is not sorted")
    if "CV ROC-AUC Mean" in board.columns:
        cv = board["CV ROC-AUC Mean"].astype(float).tolist()
        check(cv == sorted(cv, reverse=True),
              "leaderboard is not sorted by CV ROC-AUC descending")
        check(cv[0] <= 1.0 and cv[-1] >= 0.0, "CV ROC-AUC outside [0, 1]")

    if {"Model Name", "CV ROC-AUC Mean"} <= set(board.columns):
        best = board.sort_values("CV ROC-AUC Mean", ascending=False).iloc[0]
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        match = re.search(r"\*\*Best model .*?\*\* (.*?) - test ROC-AUC", readme)
        if match:
            check(match.group(1).strip() == str(best["Model Name"]).strip(),
                  "README headline model does not match the CV leaderboard winner")
        else:
            warnings.append("could not parse the README headline block")

    metadata = pd.read_json(ROOT / "reports/tables/project_metadata.json",
                            typ="series")
    check(str(metadata.get("run_tag", "")) in {"full", "fast"},
          "project_metadata.json has no valid run_tag")

    submission = ROOT / "reports/submission.csv"
    if submission.exists():
        sub = pd.read_csv(submission)
        check(list(sub.columns) == ["SK_ID_CURR", "TARGET"],
              "submission columns must be SK_ID_CURR,TARGET")
        check(len(sub) == EXPECTED_TEST_ROWS,
              f"submission has {len(sub)} rows, expected {EXPECTED_TEST_ROWS}")
        check(sub["SK_ID_CURR"].is_unique, "submission SK_ID_CURR is not unique")
        check(sub["TARGET"].between(0, 1).all(),
              "submission TARGET contains values outside [0, 1]")
    else:
        warnings.append("reports/submission.csv is absent (run with --no-submission?)")

    try:
        from pypdf import PdfReader
    except ImportError:
        warnings.append("pypdf not installed; skipping PDF content checks")
    else:
        report_path = ROOT / "reports/final_report.pdf"
        if report_path.exists():
            reader = PdfReader(str(report_path))
            check(len(reader.pages) >= 20,
                  f"report has only {len(reader.pages)} pages")
            if len(reader.pages) >= 2:
                page2 = (reader.pages[1].extract_text() or "").lower()
                check("work distribution" in page2,
                      "page 2 of the report is not the Work Distribution page")
            first = (reader.pages[0].extract_text() or "").lower()
            check("home credit" in first, "cover page does not mention Home Credit")
        slides_path = ROOT / "slides/project_walkthrough.pdf"
        if slides_path.exists():
            check(len(PdfReader(str(slides_path)).pages) >= 8,
                  "slide deck has fewer than 8 slides")

    print("\nLeaderboard (top 6):")
    cols = [c for c in ["Rank", "Model Name", "CV ROC-AUC Mean", "Test ROC-AUC",
                        "Test PR-AUC", "F1 @Tuned", "Brier @Tuned"]
            if c in board.columns]
    print(board[cols].head(6).to_string(index=False))

    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"  - {warning}")
    if errors:
        print("\nFAILED checks:")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("\nAll artefact checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
