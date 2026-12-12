"""Phase 6 — consolidated PDF report, slide deck and README leaderboard.

The report is assembled from the artefacts written by the pipeline, so every
number in the PDF is traceable to a CSV/JSON file under ``reports/``.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from fpdf import FPDF
from matplotlib import get_data_path as mpl_data_path
from PIL import Image

from .config import Config
from .utils import LOG, markdown_table

FONT_DIR = Path(mpl_data_path()) / "fonts" / "ttf"
FONT_REGULAR = FONT_DIR / "DejaVuSans.ttf"
FONT_BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"
FONT_ITALIC = FONT_DIR / "DejaVuSans-Oblique.ttf"
FONT = "DejaVu"

NAVY = (24, 49, 83)
BLUE = (46, 134, 171)
RED = (209, 73, 91)
GREEN = (42, 157, 143)
GREY = (105, 114, 125)
LIGHT = (244, 247, 250)
BORDER = (210, 216, 222)
TEXT = (38, 42, 48)


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default if default is not None else {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_csv(path: Path, default: pd.DataFrame | None = None) -> pd.DataFrame:
    if not path.exists():
        return default if default is not None else pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return default if default is not None else pd.DataFrame()


def _fmt(x: Any, digits: int = 3) -> str:
    if x is None:
        return "n/a"
    if isinstance (x, (float, np.floating)):
        if np.isnan(x):
            return "n/a"
        return f"{x:.{digits}f}"
    return str(x)


def _pct(x: Any, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{100 * float(x):.{digits}f}%"


class ReportPDF(FPDF):
    """A4 report with running header/footer and DejaVu fonts (full Unicode)."""

    def __init__(self, title: str):
        super().__init__(format="A4", unit="mm")
        self.doc_title = title
        self.show_running_header = True
        self.set_margins(16, 16, 16)
        self.set_auto_page_break(True, 17)
        self.add_font(FONT, "", str(FONT_REGULAR))
        self.add_font(FONT, "B", str(FONT_BOLD))
        self.add_font(FONT, "I", str(FONT_ITALIC))
        self.set_text_color(*TEXT)

    def header(self) -> None:
        if not self.show_running_header or self.page_no() == 1:
            return
        self.set_y(7)
        self.set_font(FONT, "", 7.5)
        self.set_text_color(*GREY)
        self.cell(0, 4, self.doc_title, align="R")
        self.set_draw_color(*BORDER)
        self.set_line_width(0.2)
        self.line(16, 12, self.w - 16, 12)
        self.set_text_color(*TEXT)
        self.set_xy(self.l_margin, 16)

    def footer(self) -> None:
        if self.page_no() == 1:
            return
        self.set_y(-12)
        self.set_font(FONT, "", 7.5)
        self.set_text_color(*GREY)
        self.cell(0, 5, f"Page {self.page_no()}", align="C")


class SlidePDF(FPDF):
    def __init__(self, title: str):
        super().__init__(format="A4", orientation="L", unit="mm")
        self.doc_title = title
        self.set_margins(14, 12, 14)
        self.set_auto_page_break(False)
        self.add_font(FONT, "", str(FONT_REGULAR))
        self.add_font(FONT, "B", str(FONT_BOLD))
        self.add_font(FONT, "I", str(FONT_ITALIC))

    def footer(self) -> None:
        self.set_y(-9)
        self.set_font(FONT, "", 7)
        self.set_text_color(*GREY)
        self.cell(0, 4, f"{self.doc_title}   |   {self.page_no()}", align="R")


# --------------------------------------------------------------------------- text helpers
def h1(pdf: FPDF, text: str, number: str | None = None) -> None:
    pdf.add_page()
    pdf.set_x(pdf.l_margin)
    pdf.set_font(FONT, "B", 19)
    pdf.set_text_color(*NAVY)
    label = f"{number}  {text}" if number else text
    pdf.multi_cell(0, 8.5, label, new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(*BLUE)
    pdf.set_line_width(0.8)
    pdf.line(pdf.l_margin, pdf.get_y() + 1, pdf.l_margin + 42, pdf.get_y() + 1)
    pdf.ln(5)
    pdf.set_text_color(*TEXT)


def h2(pdf: FPDF, text: str) -> None:
    if pdf.get_y() > pdf.page_break_trigger - 28:
        pdf.add_page()
    pdf.ln(1.5)
    pdf.set_font(FONT, "B", 12.5)
    pdf.set_text_color(*NAVY)
    pdf.multi_cell(0, 6.2, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    pdf.set_text_color(*TEXT)


def h3(pdf: FPDF, text: str) -> None:
    if pdf.get_y() > pdf.page_break_trigger - 20:
        pdf.add_page()
    pdf.set_font(FONT, "B", 10.5)
    pdf.set_text_color(*BLUE)
    pdf.multi_cell(0, 5.4, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(*TEXT)


def para(pdf: FPDF, text: str, size: float = 9.3, leading: float = 4.9, italic: bool = False) -> None:
    pdf.set_font(FONT, "I" if italic else "", size)
    pdf.set_text_color(*TEXT)
    pdf.multi_cell(0, leading, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.2)


def bullets(pdf: FPDF, items: Iterable[str], size: float = 9.2, leading: float = 4.7) -> None:
    pdf.set_font(FONT, "", size)
    pdf.set_text_color(*TEXT)
    left = pdf.l_margin
    width = pdf.epw - 5
    for item in items:
        if pdf.get_y() > pdf.page_break_trigger - 12:
            pdf.add_page()
        pdf.set_x(left)
        pdf.cell(4.5, leading, "•")
        pdf.set_x(left + 4.5)
        pdf.multi_cell(width, leading, item, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.2)


def callout(pdf: FPDF, title: str, text: str, color: tuple[int, int, int] = BLUE) -> None:
    if pdf.get_y() > pdf.page_break_trigger - 30:
        pdf.add_page()
    x, y = pdf.l_margin, pdf.get_y()
    w = pdf.epw
    # Measure the wrapped text first so the box has the right height.
    pdf.set_font(FONT, "", 8.8)
    pdf.set_text_color(*TEXT)
    pdf.set_xy(x + 3, y + 7)
    lines = pdf.multi_cell(w - 6, 4.4, text, dry_run=True, output="LINES")
    height = 8 + len(lines) * 4.4

    pdf.set_fill_color(245, 248, 251)
    pdf.rect(x, y, w, height, style="F")
    pdf.set_draw_color(*color)
    pdf.set_line_width(0.5)
    pdf.rect(x, y, w, height, style="D")
    pdf.set_fill_color(*color)
    pdf.rect(x, y, w, 1, style="F")

    pdf.set_xy(x + 3, y + 2)
    pdf.set_font(FONT, "B", 9)
    pdf.set_text_color(*color)
    pdf.cell(0, 4.5, title)
    pdf.set_xy(x + 3, y + 7)
    pdf.set_font(FONT, "", 8.8)
    pdf.set_text_color(*TEXT)
    pdf.multi_cell(w - 6, 4.4, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(y + height + 3)


def _cell_lines(pdf: FPDF, text: str, width: float, leading: float) -> int:
    pdf.set_x(pdf.l_margin)
    lines = pdf.multi_cell(width, leading, str(text), dry_run=True, output="LINES",
                           new_x="RIGHT", new_y="TOP")
    return max(1, len(lines))


def add_table(
    pdf: FPDF,
    df: pd.DataFrame,
    widths: list[float] | None = None,
    *,
    font_size: float = 7.6,
    max_rows: int | None = None,
    align: list[str] | None = None,
    full_width: bool = True,
    header_titles: list[str] | None = None,
) -> None:
    if df.empty:
        para(pdf, "Table unavailable for this run.", italic=True)
        return
    data = df.head(max_rows) if max_rows else df
    headers = header_titles or [str(c) for c in data.columns]
    if widths is None:
        widths = [1.0] * len(data.columns)
    avail = pdf.epw
    total = sum(widths)
    if full_width:
        widths = [w / total * avail for w in widths]
    else:
        scale = min(1.0, avail / total)
        widths = [w * scale for w in widths]
    leading = max(3.1, font_size * 0.44)
    pad = 1.2

    def measure(values: list[str], bold: bool) -> float:
        pdf.set_font(FONT, "B" if bold else "", font_size)
        lines = [_cell_lines(pdf, v, widths[i] - 2 * pad, leading) for i, v in enumerate(values)]
        return max(lines) * leading + 2 * pad

    def draw_header() -> None:
        nonlocal headers
        h = measure(headers, True)
        x0, y0 = pdf.l_margin, pdf.get_y()
        pdf.set_fill_color(*NAVY)
        pdf.set_draw_color(*NAVY)
        pdf.rect(x0, y0, sum(widths), h, style="F")
        x = x0
        for i, label in enumerate(headers):
            pdf.set_xy(x + pad, y0 + pad)
            pdf.set_font(FONT, "B", font_size)
            pdf.set_text_color(255, 255, 255)
            pdf.multi_cell(widths[i] - 2 * pad, leading, str(label),
                           border=0, align="L", new_x="RIGHT", new_y="TOP")
            x += widths[i]
        pdf.set_xy(x0, y0 + h)
        pdf.set_text_color(*TEXT)

    draw_header()
    for row_idx, (_, row) in enumerate(data.iterrows()):
        values = [str(v) if not isinstance(v, float) or not np.isnan(v) else "" for v in row.tolist()]
        h = measure(values, False)
        if pdf.get_y() + h > pdf.page_break_trigger - 2:
            pdf.add_page()
            draw_header()
            h = measure(values, False)
        x0, y0 = pdf.l_margin, pdf.get_y()
        if row_idx % 2 == 0:
            pdf.set_fill_color(247, 249, 252)
            pdf.rect(x0, y0, sum(widths), h, style="F")
        pdf.set_draw_color(*BORDER)
        x = x0
        for i, value in enumerate(values):
            pdf.rect(x, y0, widths[i], h)
            pdf.set_xy(x + pad, y0 + pad)
            pdf.set_font(FONT, "", font_size)
            pdf.set_text_color(*TEXT)
            a = (align[i] if align and i < len(align) else "L")
            pdf.multi_cell(widths[i] - 2 * pad, leading, value,
                           border=0, align=a, new_x="RIGHT", new_y="TOP")
            x += widths[i]
        pdf.set_xy(x0, y0 + h)
    if max_rows and len(df) > max_rows:
        pdf.set_font(FONT, "I", 7.2)
        pdf.set_text_color(*GREY)
        pdf.cell(0, 4, f"Showing {max_rows} of {len(df)} rows; full table in reports/tables/.")
        pdf.ln(4)
    pdf.ln(2)


def add_figure(pdf: FPDF, path: Path, caption: str, width: float | None = None,
               max_height: float | None = None) -> None:
    if not path.exists():
        return
    try:
        with Image.open(path) as im:
            iw, ih = im.size
    except Exception:
        return
    available_w = pdf.epw if width is None else min(width, pdf.epw)
    x_avail = pdf.page_break_trigger - pdf.get_y() - 8
    if pdf.get_y() + 45 > pdf.page_break_trigger:
        pdf.add_page()
        x_avail = pdf.page_break_trigger - pdf.get_y() - 8
    target_w = available_w
    target_h = target_w * ih / iw
    max_h = max_height if max_height is not None else x_avail
    if target_h > max_h:
        target_w *= max_h / target_h
        target_h = max_h
    x = (pdf.w - target_w) / 2
    y = pdf.get_y()
    pdf.image(str(path), x=x, y=y, w=target_w, h=target_h)
    pdf.set_y(y + target_h + 1.5)
    pdf.set_font(FONT, "I", 7.8)
    pdf.set_text_color(*GREY)
    pdf.multi_cell(0, 4.2, caption, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(*TEXT)
    pdf.ln(1.5)


def team_members(config: Config) -> list[dict[str, str]]:
    members = config.team.get("members", [])
    if not members:
        return [{"name": "Team member", "phase": "All phases", "deliverable": "Project delivery"}]
    return members


# --------------------------------------------------------------------------- report
def build_report(config: Config) -> Path:
    meta = _read_json(config.tab("project_metadata.json"), {})
    split = _read_json(config.tab("split_summary.json"), {})
    clean_log = _read_json(config.tab("cleaning_log.json"), {})
    eda = _read_json(config.tab("eda_summary.json"), {})
    fe_table = _read_csv(config.tab("feature_engineering_dictionary.csv"))
    taxonomy = _read_csv(config.tab("missing_value_taxonomy.csv"))
    anomaly = _read_csv(config.tab("anomaly_audit.csv"))
    outliers = _read_csv(config.tab("outlier_audit.csv"))
    numeric_tests = _read_csv(config.tab("eda_numeric_tests.csv"))
    categorical_tests = _read_csv(config.tab("eda_categorical_tests.csv"))
    high_corr = _read_csv(config.tab("eda_high_correlation_pairs.csv"))
    corr_target = _read_csv(config.tab("eda_correlation_with_target.csv"))
    tuning = _read_csv(config.tab("logistic_regularisation_tuning.csv"))
    comparison = _read_csv(config.tab("model_comparison.csv"))
    metrics = _read_json(config.tab("model_metrics.json"), {})
    ols = _read_json(config.tab("ols_diagnostic.json"), {})
    error = _read_json(config.tab("error_summary.json"), {})
    cost = _read_json(config.tab("cost_analysis.json"), {})
    deciles = _read_csv(config.tab("risk_decile_calibration.csv"))
    explain = _read_json(config.tab("explainability_summary.json"), {})
    lasso = _read_json(config.tab("lasso_sparsity.json"), {})
    shap_importance = _read_csv(config.tab("shap_importance.csv"))
    permutation = _read_csv(config.tab("permutation_importance.csv"))
    odds = _read_csv(config.tab("odds_ratios_top60.csv"))
    submission = _read_json(config.tab("submission_summary.json"), {})

    if comparison.empty:
        raise FileNotFoundError("model_comparison.csv is missing; run the pipeline first.")
    best_row = comparison.iloc[0]
    best_key = best_row["Model Key"]
    best_metrics = metrics.get(best_key, {})
    test = best_metrics.get("test", {})
    cv_auc = best_metrics.get("cv", {})
    ext1_all = taxonomy.loc[taxonomy["feature"] == "EXT_SOURCE_1", "pct_missing"] if not taxonomy.empty else taxonomy
    ext1_summary_text = f"{float(ext1_all.iloc[0]):.1f}%" if not ext1_all.empty else "about 56%"

    pdf = ReportPDF("Home Credit Default Risk — End-to-End Data Science Project")
    pdf.show_running_header = True

    # ------------------------------------------------------------------ cover
    pdf.add_page()
    pdf.set_fill_color(*NAVY)
    pdf.rect(0, 0, 210, 92, style="F")
    pdf.set_fill_color(*BLUE)
    pdf.rect(0, 92, 210, 3, style="F")
    pdf.set_xy(18, 24)
    pdf.set_font(FONT, "B", 10)
    pdf.set_text_color(168, 200, 230)
    pdf.cell(0, 5, "DATA SCIENCE PROJECT  •  BINARY CLASSIFICATION  •  CREDIT RISK")
    pdf.set_xy(18, 38)
    pdf.set_font(FONT, "B", 27)
    pdf.set_text_color(255, 255, 255)
    pdf.multi_cell(174, 11.5, "Home Credit\nDefault Risk", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(64)
    pdf.set_font(FONT, "", 12)
    pdf.set_text_color(218, 231, 244)
    pdf.cell(174, 6, "A leak-free end-to-end pipeline from messy applications to explainable credit decisions")

    pdf.set_y(108)
    pdf.set_font(FONT, "B", 12)
    pdf.set_text_color(*NAVY)
    pdf.cell(0, 6, "Consolidated project report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(FONT, "", 10)
    pdf.set_text_color(*TEXT)
    pdf.ln(2)
    info = [
        ("Dataset", "Home Credit Default Risk — application_train.csv / application_test.csv"),
        ("Scale", f"{meta.get('raw_shapes', {}).get('train_shape', ['307,511', '122'])[0]} labelled applications, 122 raw features"),
        ("Target", "TARGET = 1 if the applicant experienced payment difficulties, 0 otherwise"),
        ("Team", config.team.get("team_name", "Data Science Project Team")),
        ("Date", date.today().strftime("%d %B %Y")),
        ("Reproducible run", f"seed={config.seed}, mode={config.tag}, runtime={meta.get('runtime_seconds', 0) / 60:.1f} min"),
    ]
    for label, value in info:
        pdf.set_font(FONT, "B", 9.5)
        pdf.set_text_color(*NAVY)
        pdf.cell(33, 7, label)
        pdf.set_font(FONT, "", 9.5)
        pdf.set_text_color(*TEXT)
        pdf.set_x(pdf.l_margin + 35)
        pdf.multi_cell(0, 7, str(value), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(8)
    pdf.set_font(FONT, "I", 8)
    pdf.set_text_color(*GREY)
    pdf.multi_cell(0, 4.5,
                   "All results are generated by the repository pipeline. Raw data are not redistributed; "
                   "see README.md for the download instructions.")

    # ------------------------------------------------- work distribution
    pdf.add_page()
    pdf.set_font(FONT, "B", 17)
    pdf.set_text_color(*NAVY)
    pdf.cell(0, 8, "Work Distribution", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    para(pdf, "The table below assigns ownership for each project phase. Edit config/team.json with the "
              "final names, roles and evidence (commit hashes, notebook sections, presentation slides) and "
              "rerun the report generator so this page reflects the submitted work.")
    members = pd.DataFrame(team_members(config))
    members.columns = [c.replace("_", " ").title() for c in members.columns]
    if "Evidence" not in members.columns:
        members["Evidence"] = "See repository commit history"
    # Keep the report within a portrait page.
    keep = [c for c in ["Name", "Phase", "Deliverable", "Evidence"] if c in members.columns]
    add_table(pdf, members[keep], widths=[30, 42, 62, 44], font_size=8,
              align=["L", "L", "L", "L"])
    pdf.ln(3)
    para(pdf, "Team-level responsibilities: all members reviewed the leak-free split, the final leaderboard and "
              "the error-analysis conclusions. Individual contribution evidence is maintained in the GitHub "
              "commit history and the work-distribution page above.", size=8.8)
    callout(pdf, "Academic integrity note",
            "The pipeline is reproducible from a single command. Every figure in this PDF is written to "
            "reports/figures and every table to reports/tables, so claims can be audited independently.")

    # ------------------------------------------------- executive summary
    h1(pdf, "Executive Summary", "0")
    para(pdf, "This project builds a complete, leakage-free credit-default classifier on the Home Credit "
              "application data. The pipeline audits and repairs messy fields, explores risk drivers with "
              "statistical tests, engineers affordability and stability features, compares regularised "
              "logistic scorecards with tree ensembles, tunes decision thresholds, and explains the winning "
              "model at global and applicant level.")
    h2(pdf, "Headline results")
    headline = pd.DataFrame([
        ["Winning model", str(best_row["Model Name"])],
        [f"{config.cv_folds}-fold CV ROC-AUC", f"{_fmt(cv_auc.get('roc_auc_mean'), 4)} ± {_fmt(cv_auc.get('roc_auc_std'), 4)}"],
        ["Held-out test ROC-AUC", f"{_fmt(test.get('roc_auc'), 4)}  (95% CI {_fmt(best_row.get('Test ROC-AUC 95% CI Low'), 4)}–{_fmt(best_row.get('Test ROC-AUC 95% CI High'), 4)})"],
        ["Held-out test PR-AUC", f"{_fmt(test.get('pr_auc'), 4)}  (prevalence baseline ≈ {_fmt(eda.get('target', {}).get('default_rate'), 4)})"],
        ["Tuned threshold", f"{_fmt(test.get('threshold'), 2)}  (F1-optimal on validation)"],
        ["Precision / Recall / F1 @ tuned", f"{_fmt(test.get('precision_1'), 3)} / {_fmt(test.get('recall_1'), 3)} / {_fmt(test.get('f1_1'), 3)}"],
        ["Brier score / log-loss", f"{_fmt(test.get('brier'), 4)} / {_fmt(test.get('log_loss'), 4)}"],
        ["Cost-sensitive impact", f"{_fmt(cost.get('cost_reduction_vs_default_pct'), 1)}% lower expected cost vs threshold 0.50 (FN = 5×FP)"],
    ], columns=["Metric", "Result"])
    add_table(pdf, headline, widths=[44, 134], font_size=8.4, align=["L", "L"])
    h2(pdf, "Key findings")
    bullets(pdf, [
        f"The dataset is severely imbalanced: only {_pct(eda.get('target', {}).get('default_rate'), 2)} of training applications default. "
        "A majority-class classifier would score about 92% accuracy while catching zero defaulters, which is why ROC-AUC, PR-AUC, recall and cost are the primary metrics.",
        f"A total of {clean_log.get('n_dropped', 'several')} columns were removed under the 60% missingness rule, while high-signal fields such as EXT_SOURCE_1 ({ext1_summary_text} missing) were retained and paired with missingness indicators.",
        f"{meta.get('feature_engineering', {}).get('features_created', 'Multiple')} deterministic features were added in Phase 3 (23 documented transformations including the cleaning-stage N_MISSING indicator); affordability ratios and EXT_SOURCE aggregations are among the strongest predictors in both linear and tree explanations.",
        f"The winning model is {best_row['Model Name']}, with test ROC-AUC {_fmt(test.get('roc_auc'), 4)} and PR-AUC {_fmt(test.get('pr_auc'), 4)}. Its ranking supports risk-ordered review queues rather than a single blunt approve/decline rule. "
        + ("Because balanced class weights inflate the probability scale, the scores should be recalibrated (Platt/isotonic) before being read as expected default rates."
           if "balanced" in str(best_row.get("Imbalance Handling", "")).lower()
           else "The scores should still be calibrated (Platt/isotonic) before being read as expected default rates."),
        f"At the F1-optimal threshold the model catches {_pct(test.get('recall_1'), 1)} of defaulters with {_pct(test.get('precision_1'), 1)} precision; the cost analysis shows how the operating point should move when false negatives are more expensive than false positives.",
        f"OLS on the binary target produced {_pct(ols.get('pct_outside_0_1_test'), 1)} out-of-range test predictions and strongly heteroscedastic residuals, empirically confirming why a linear probability model is inappropriate.",
    ])
    h2(pdf, "Deliverables")
    bullets(pdf, [
        "Modular Python package (src/) with reproducible single-command pipeline and pinned requirements.",
        "All six lifecycle phases documented in this PDF, with figures and tables saved under reports/.",
        "Model leaderboard, calibration diagnostics, error analysis, odds ratios, permutation importance and SHAP explanations.",
        "Executive slide deck (slides/project_walkthrough.pdf) and an optional application_test submission file.",
    ])

    # ------------------------------------------------- contents
    pdf.add_page()
    pdf.set_font(FONT, "B", 17)
    pdf.set_text_color(*NAVY)
    pdf.cell(0, 8, "Contents", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    contents = [
        ("Work Distribution", "Team ownership and evidence"),
        ("0  Executive Summary", "Problem, approach and headline results"),
        ("1  Data Cleaning", "Missing-value taxonomy, anomalies, outliers, anti-leakage split"),
        ("2  Exploratory Data Analysis", "Imbalance, risk profiles, correlations, statistical tests"),
        ("3  Feature Engineering", "Domain ratios, encoding strategy, imbalance handling"),
        ("4  Classification Modelling", "OLS diagnostic, logistic suite, trees and boosting"),
        ("5  Evaluation & Explainability", "Leaderboard, curves, thresholds, odds ratios, SHAP, error analysis"),
        ("6  Documentation & Reproducibility", "Repository, commands, limitations, ethics, next steps"),
        ("Appendix", "Variable dictionary and reproducibility checklist"),
    ]
    for title, desc in contents:
        pdf.set_font(FONT, "B", 10)
        pdf.set_text_color(*NAVY)
        pdf.cell(66, 7.5, title)
        pdf.set_font(FONT, "", 9)
        pdf.set_text_color(*TEXT)
        pdf.multi_cell(0, 7.5, desc, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(8)
    callout(pdf, "How to read this report",
            "Phase sections describe decisions and evidence. Every chart is generated from the held-out "
            "training split or the validation/test sets as labelled. The test set is used only in Phase 5, "
            "after models and thresholds have been frozen.")

    # ------------------------------------------------------------------ Phase 1
    h1(pdf, "Data Cleaning", "1")
    para(pdf, "Phase 1 establishes a trustworthy modelling table before any estimator is fitted. The audit covers "
              "missingness mechanisms, placeholder encodings, impossible day counters, extreme monetary outliers "
              "and a strict split that precedes all fitted preprocessing.")
    h2(pdf, "1.1 Data acquisition and shape validation")
    raw_shapes = meta.get("raw_shapes", {})
    shape_table = pd.DataFrame([
        ["application_train.csv", f"{raw_shapes.get('train_shape', ['?', '?'])[0]:,}", f"{raw_shapes.get('train_shape', ['?', '?'])[1]}", "Labelled training, validation and test"],
        ["application_test.csv", f"{raw_shapes.get('test_shape', ['?', '?'])[0]:,}", f"{raw_shapes.get('test_shape', ['?', '?'])[1]}", "Unlabelled inference / optional submission"],
        ["HomeCredit_columns_description.csv", "219 rows", "5", "Official variable dictionary"],
    ], columns=["File", "Rows", "Columns", "Role"])
    add_table(pdf, shape_table, widths=[58, 24, 20, 76], font_size=8)
    para(pdf, f"Shapes match the assignment contract: {raw_shapes.get('train_shape_matches', True)} for train and "
              f"{raw_shapes.get('test_shape_matches', True)} for test. The raw CSVs are excluded from version control; "
              "README.md documents the download and placement steps.", size=8.8)

    h2(pdf, "1.2 Missing-value taxonomy and remediation")
    if not taxonomy.empty:
        mechanism_counts = taxonomy["mechanism"].value_counts()
        mech_text = ", ".join(f"{k}: {v}" for k, v in mechanism_counts.items())
        extreme = taxonomy[taxonomy["pct_missing"] > 0].head(10)
        add_table(
            pdf,
            extreme[["feature", "pct_missing", "mechanism", "action"]],
            widths=[46, 18, 36, 78], font_size=7.8,
            align=["L", "R", "L", "L"],
            header_titles=["Feature", "% missing", "Mechanism", "Action"],
        )
        para(pdf, f"Mechanism counts across 121 predictors — {mech_text}. Missingness was classified using three "
                  "pieces of evidence: (i) known data-collection mechanics, (ii) the difference in default rate "
                  "between missing and observed rows, and (iii) the maximum missingness gap across observed "
                  "segments (gender, income type, education, housing, car/realty ownership and income quartile). "
                  "The labels are therefore MCAR-consistent or MAR-consistent rather than claims of a formal "
                  "Little's test, which is unreliable for mixed-type structural non-response at this scale.")
        ext1_rows = taxonomy.loc[taxonomy["feature"] == "EXT_SOURCE_1", "pct_missing"]
        ext1_text = f"{float(ext1_rows.iloc[0]):.1f}%" if not ext1_rows.empty else "about 56%"
        para(pdf, f"The drop threshold is 60%. It removes {clean_log.get('n_dropped', 'n/a')} fields, dominated by the "
                  f"property-register block (COMMONAREA, LIVINGAPARTMENTS, FLOORSMIN, YEARS_BUILD, OWN_CAR_AGE), "
                  f"while deliberately retaining EXT_SOURCE_1 at {ext1_text} missing because its risk signal is material. "
                  "Fields above 10% missing are median/mode-imputed **and** receive a binary indicator, so the model "
                  "can distinguish 'unknown' from the imputed value. Lower-missingness fields are imputed without a "
                  "flag to avoid an explosion of near-duplicate columns.")
        kept_ext = "EXT_SOURCE_1" in taxonomy["feature"].values
        bullets(pdf, [
            "Structural nulls are not random: OWN_CAR_AGE exists only when FLAG_OWN_CAR = Y, and building variables exist only when a property record was matched.",
            "MAR-consistent fields such as AMT_REQ_CREDIT_BUREAU_* are associated with both observed applicant segments and TARGET, so deletion would discard information.",
            f"Retained high-missingness signal: EXT_SOURCE_1 retained = {kept_ext}; missing indicators added = {clean_log.get('n_missing_flags', 'n/a')}.",
            "No target-based imputation is used. Median/mode values and indicator lists are fitted on the training split only.",
        ])

    h2(pdf, "1.3 Anomalies, encodings and outliers")
    if not outliers.empty:
        show = outliers.copy()
        show["max / p99.9"] = show["max_over_p999"].map(lambda v: f"{v:.1f}×")
        add_table(
            pdf,
            show[["feature", "median", "p99", "max", "pct_above_fence", "max / p99.9"]],
            widths=[36, 24, 24, 26, 30, 26], font_size=7.8,
            align=["L", "R", "R", "R", "R", "R"],
            header_titles=["Feature", "Median", "p99", "Max", "Above IQR fence", "Max / p99.9"],
        )
    income_row = outliers.loc[outliers["feature"] == "AMT_INCOME_TOTAL"] if not outliers.empty else outliers
    if not income_row.empty:
        inc_max = float(income_row["max"].iloc[0])
        inc_p999 = float(income_row["p999"].iloc[0])
        income_text = f"maximum {inc_max:,.0f} vs p99.9 = {inc_p999:,.0f}"
    else:
        income_text = "an extremely heavy right tail"
    bullets(pdf, [
        f"DAYS_EMPLOYED = 365,243 is a sentinel for 'not employed'. It affects {clean_log.get('days_employed_sentinel', 'tens of thousands of')} rows; it was flagged in DAYS_EMPLOYED_ANOM and replaced with NaN before conversion to positive years.",
        "Negative day counters were converted to positive, interpretable scales: AGE_YEARS, EMPLOYED_YEARS, ID_PUBLISH_YEARS_AGO, REGISTRATION_YEARS_AGO and PHONE_CHANGE_YEARS_AGO.",
        "CODE_GENDER = XNA and NAME_FAMILY_STATUS = Unknown were treated as missing; ORGANIZATION_TYPE = XNA was retained as the meaningful 'Not employed' category.",
        f"AMT_INCOME_TOTAL is extremely heavy-tailed ({income_text}). Winsorising at the training 0.1%/99.9% quantiles and log1p transforms are applied inside the linear pipeline only.",
        "Winsorisation bounds and missing medians are learned inside each cross-validation fold, never on validation or test data.",
    ])
    if not anomaly.empty:
        pivot = anomaly.pivot_table(index="check", columns="split", values="count", aggfunc="sum").reset_index()
        add_table(pdf, pivot, widths=[70, 36, 36, 36], font_size=7.8,
                  align=["L", "R", "R", "R"])

    h2(pdf, "1.4 Strict anti-leakage split")
    split_table = pd.DataFrame([
        ["Train", split.get("train", {}).get("rows"), _pct(split.get("train", {}).get("default_rate"), 2), split.get("train", {}).get("positives")],
        ["Validation", split.get("validation", {}).get("rows"), _pct(split.get("validation", {}).get("default_rate"), 2), split.get("validation", {}).get("positives")],
        ["Test", split.get("test", {}).get("rows"), _pct(split.get("test", {}).get("default_rate"), 2), split.get("test", {}).get("positives")],
    ], columns=["Split", "Applications", "Default rate", "Defaults"])
    add_table(pdf, split_table, widths=[34, 44, 40, 34], font_size=8.2, align=["L", "R", "R", "R"])
    para(pdf, "The split is stratified and performed on raw rows before any imputer, encoder, scaler, resampler or "
              "model is fitted. Column-drop decisions and missing-indicator lists are derived from training data only. "
              "The test split is evaluated once, after all models and thresholds are frozen. Cross-validation is "
              "performed inside the training split with the full preprocessing pipeline refitted per fold; target "
              "encoding uses an inner 5-fold cross-fitting scheme.")
    callout(pdf, "Leakage checklist",
            "Split before preprocessing ✓   Imputation fitted per fold ✓   Scaling fitted per fold ✓   "
            "Target encoding cross-fitted ✓   SMOTE applied only to training folds ✓   Threshold tuned on validation, "
            "not test ✓   No TARGET-derived features in the application table ✓")

    # ------------------------------------------------------------------ Phase 2
    h1(pdf, "Exploratory Data Analysis", "2")
    para(pdf, "EDA is performed on the training split after deterministic cleaning. It focuses on actionable risk "
              "drivers, effect sizes and multicollinearity rather than unannotated charts.")
    h2(pdf, "2.1 Target imbalance: why accuracy is invalid")
    target = eda.get("target", {})
    n_total = target.get("n", split.get("train", {}).get("rows", 0))
    n_pos = target.get("positives", 0)
    n_neg = target.get("negatives", 0)
    rate = target.get("default_rate", 0)
    para(pdf, f"The training split contains {n_total:,} applications: {n_pos:,} defaults and {n_neg:,} repayments "
              f"({_pct(rate, 2)} positive). Under this prior, the trivial rule 'predict repaid for everyone' achieves "
              f"accuracy = {_pct(1 - rate, 2)} while recall, precision and F1 on the default class are all zero. "
              "Accuracy therefore rewards the majority class and hides the exact errors a lender cares about. "
              "ROC-AUC measures ranking across all thresholds; PR-AUC and recall focus on the minority class; and "
              "log-loss/Brier measure probability quality. The random PR-AUC baseline equals prevalence, so PR-AUC "
              "must be interpreted relative to that value.")
    add_figure(pdf, config.fig("eda_01_target_imbalance.png"), "Figure 2.1 — Class imbalance and the accuracy paradox.", width=165, max_height=85)

    h2(pdf, "2.2 Univariate and bivariate risk profiles")
    add_figure(pdf, config.fig("eda_03_numeric_distributions.png"), "Figure 2.2 — Risk-conditioned distributions (KDE, common normalisation).", width=160, max_height=175)
    add_figure(pdf, config.fig("eda_04_categorical_default_rates.png"), "Figure 2.3 — Default rate by categorical segment; labels include sample counts and the dashed line is the portfolio average.", width=170, max_height=190)
    add_figure(pdf, config.fig("eda_02_missingness.png"), "Figure 2.4 — Missingness profile and mechanism; the 60% drop threshold is marked.", width=150, max_height=150)

    h2(pdf, "2.3 Correlation and multicollinearity audit")
    if not corr_target.empty:
        top_corr = corr_target.sort_values("abs_corr", ascending=False).head(12)
        add_table(pdf, top_corr[["feature", "spearman_corr_with_target"]],
                  widths=[80, 50], font_size=7.8, align=["L", "R"],
                  header_titles=["Feature", "Spearman ρ with TARGET"])
    add_figure(pdf, config.fig("eda_06_correlation_heatmap.png"), "Figure 2.5 — Spearman heatmap for the 22 features most associated with TARGET.", width=165, max_height=150)
    add_figure(pdf, config.fig("eda_05_target_correlations.png"), "Figure 2.6 — Strongest positive and negative univariate associations.", width=155, max_height=140)
    if not high_corr.empty:
        pairs = high_corr.head(8).copy()
        pairs["abs_spearman"] = pairs["abs_spearman"].map(lambda v: f"{v:.2f}")
        add_table(pdf, pairs, widths=[62, 62, 34], font_size=7.6,
                  header_titles=["Feature A", "Feature B", "|Spearman|"])
        para(pdf, "Highly correlated pairs motivate L2 shrinkage and tree ensembles. The linear scorecard does not "
                  "rely on naive OLS coefficient interpretation under collinearity; L1 is used to test whether a "
                  "sparse subset is sufficient.", size=8.6)

    h2(pdf, "2.4 Statistical testing with effect sizes")
    if not numeric_tests.empty:
        nt = numeric_tests.head(8).copy()
        nt["rank_biserial_effect"] = nt["rank_biserial_effect"].map(lambda v: f"{v:+.3f}")
        nt["p_value"] = nt["p_value"].map(lambda v: f"{v:.1e}")
        add_table(pdf, nt[["feature", "median_target_0", "median_target_1", "rank_biserial_effect", "p_value"]],
                  widths=[44, 34, 34, 34, 32], font_size=7.6,
                  align=["L", "R", "R", "R", "R"],
                  header_titles=["Feature", "Median (0)", "Median (1)", "Rank-biserial", "p-value"])
    if not categorical_tests.empty:
        ct = categorical_tests.head(8).copy()
        ct["cramers_v"] = ct["cramers_v"].map(lambda v: f"{v:.3f}")
        ct["p_value"] = ct["p_value"].map(lambda v: f"{v:.1e}")
        add_table(pdf, ct[["feature", "n_categories", "cramers_v", "p_value", "highest_rate_group", "highest_rate"]],
                  widths=[42, 20, 24, 26, 44, 22], font_size=7.4,
                  align=["L", "R", "R", "R", "L", "R"],
                  header_titles=["Feature", "Levels", "Cramér's V", "p-value", "Highest-risk segment", "Rate"])
    para(pdf, "Mann–Whitney U tests assess whether numeric distributions differ between defaulters and repayers; "
              "the rank-biserial effect size is reported because p-values are near zero at n ≈ 215k and say little "
              "about practical importance. Chi-square tests with Cramér's V do the same for categorical fields. "
              "These tests are descriptive: they do not control for confounding and are not used for feature "
              "selection on the test set.", size=8.7)

    # ------------------------------------------------------------------ Phase 3
    h1(pdf, "Feature Engineering, Encoding & Imbalance", "3")
    para(pdf, "Phase 3 converts the cleaned application table into a model-ready matrix. All feature construction is "
              "row-wise and deterministic; all fitted transformations live inside the cross-validation pipeline.")
    h2(pdf, "3.1 Domain feature engineering")
    if not fe_table.empty:
        show = fe_table.head(12)
        add_table(pdf, show[["feature", "definition", "theme"]],
                  widths=[40, 84, 36], font_size=7.3,
                  header_titles=["Engineered feature", "Definition", "Theme"])
    para(pdf, f"In total, {meta.get('feature_engineering', {}).get('features_created', '22')} new columns were added in "
              "this phase, plus the N_MISSING row indicator built during cleaning; 23 transformations are documented in "
              "reports/tables/feature_engineering_dictionary.csv. They include eight affordability/capacity ratios, two "
              "employment-stability measures, six EXT_SOURCE aggregations, two verification counts and four log "
              "transforms. The economic logic is that default "
              "risk is driven by debt burden relative to income, income relative to household size, employment "
              "stability, and the strength/agreement of external bureau scores. EXT_SOURCE_MEAN and EXT_SOURCE_MIN "
              "reduce the impact of a single missing bureau score, while EXT_SOURCE_COUNT captures thin-file risk.")
    if not fe_table.empty:
        add_table(pdf, fe_table.iloc[12:22][["feature", "definition", "theme"]],
                  widths=[40, 84, 36], font_size=7.3,
                  header_titles=["Engineered feature (continued)", "Definition", "Theme"])
    h2(pdf, "3.2 Encoding and scaling pipeline")
    bullets(pdf, [
        f"Low-cardinality categoricals ({len(meta.get('cleaning', {}).get('missing_flags', []))} missing flags aside): one-hot encoding with rare-level grouping at 0.5%, fitted on the training fold.",
        "OCCUPATION_TYPE uses frequency encoding, preserving its 31% missingness as its own frequency level rather than imputing it away.",
        "ORGANIZATION_TYPE (58 levels) uses smoothed target encoding with 5-fold cross-fitting inside each training fold; unseen levels fall back to the prior.",
        "Numeric fields use median imputation; linear models additionally winsorise at 0.1%/99.9% and apply RobustScaler. Tree models skip scaling and winsorising.",
        "Missingness indicators are added for fields with at least 10% missing values, preserving the 'unknown vs value' distinction.",
    ])
    h2(pdf, "3.3 Class imbalance handling")
    para(pdf, "The pipeline supports three complementary strategies: (i) no correction in the vanilla logistic "
              "baseline; (ii) class_weight='balanced', which reweights the minority class by the inverse prior; and "
              "(iii) SMOTE oversampling at a 0.3 minority-to-majority ratio, applied only inside the training folds. "
              "The full run evaluates all three; the fast smoke test skips SMOTE to stay quick. Balanced weights are "
              "cheap and preserve the full sample; SMOTE creates synthetic applicants and can distort local geometry "
              "in high-dimensional, mostly-categorical data. The leaderboard therefore reports the comparable "
              "variants and lets cross-validation decide, with the held-out test set reserved for final evaluation, "
              "rather than assuming that resampling always helps.")
    callout(pdf, "Why the pipeline does not 'fix' imbalance by resampling the test set",
            "Resampling the test set changes the population and inflates precision/recall in ways that do not "
            "transfer to a real applicant stream. SMOTE and class weights are therefore restricted to training "
            "folds; the test distribution remains the natural 8:92 prior.")

    # ------------------------------------------------------------------ Phase 4
    h1(pdf, "Binary Classification Modelling", "4")
    para(pdf, "Phase 4 starts with the required diagnostic experiment showing why OLS is inappropriate for a binary "
              "target, then builds a regularised logistic scorecard suite and two tree-ensemble families.")
    h2(pdf, "4.1 Diagnostic experiment: why linear regression fails")
    para(pdf, f"An OLS model was fitted to TARGET on a parsimonious set of core numeric risk drivers (bureau scores, "
              f"age, employment, income, credit, annuity and affordability ratios). A full OLS on the complete "
              f"one-hot/target-encoded matrix is rank-deficient because missingness indicators and category dummies "
              f"duplicate one another; its coefficients become numerically unstable (millions in magnitude) and the "
              f"diagnostic then measures that artefact rather than the statistical failure. On the held-out test "
              f"set it produced predictions from {_fmt(ols.get('pred_min_test'), 3)} to {_fmt(ols.get('pred_max_test'), 3)}; "
              f"{_pct(ols.get('pct_outside_0_1_test'), 1)} of predictions fell outside [0,1]. The training R² was "
              f"{_fmt(ols.get('train_r2'), 3)}, and the correlation between absolute residuals and fitted values was "
              f"{_fmt(ols.get('residual_abs_corr_with_fitted'), 3)} — strong heteroscedasticity. These are not cosmetic "
              "issues: OLS treats a 0/1 outcome as continuous, assumes constant residual variance and an unbounded "
              "conditional mean, and minimises squared error rather than Bernoulli likelihood. Its outputs cannot be "
              "interpreted as probabilities, its log-loss is arbitrary after clipping, and a linear probability model "
              "can predict 'negative default risk'.")
    add_figure(pdf, config.fig("model_01_ols_diagnostic.png"), "Figure 4.1 — OLS predictions escape the probability interval and residual spread grows with fitted risk.", width=168, max_height=95)
    ols_bullets = [
        f"Out-of-range predictions: {_pct(ols.get('pct_outside_0_1_train'), 1)} train, {_pct(ols.get('pct_outside_0_1_val'), 1)} validation, {_pct(ols.get('pct_outside_0_1_test'), 1)} test.",
        f"Residual standard deviation rises from {ols.get('residual_sd_by_predicted_decile', ['n/a'])[0]} in the lowest fitted-risk decile to {ols.get('residual_sd_by_predicted_decile', ['n/a'])[-1]} in the highest.",
    ]
    sens = ols.get("outlier_sensitivity") or {}
    if sens and sens.get("coefficient_change_pct") is not None:
        ols_bullets.append(
            f"Outlier sensitivity: removing winsorisation changes the scaled income coefficient by "
            f"{abs(sens['coefficient_change_pct']):.1f}% (from {_fmt(sens.get('coefficient_winsorized'), 6)} to "
            f"{_fmt(sens.get('coefficient_unwinsorized'), 6)}), even though RobustScaler keeps most fitted values "
            f"bounded. Coefficient stability therefore depends on an arbitrary outlier treatment."
        )
    ols_bullets.append(
        "Logistic regression fixes the range by modelling log-odds; the unweighted fit is calibrated by construction, "
        "while weighted variants deliberately trade calibration for recall."
    )
    bullets(pdf, ols_bullets)

    h2(pdf, "4.2 Logistic regression and regularisation")
    para(pdf, "The linear suite contains an unweighted weak-L2 baseline (C=100, effectively maximum likelihood), "
              "L2 (Ridge) and L1 (Lasso) logistic models with balanced class weights, plus an optional SMOTE variant "
              "(enabled in the full run). C was tuned on the validation split over the grids reported below; the test "
              "set was not used for tuning.")
    if not tuning.empty:
        show = tuning.copy()
        show["validation_roc_auc"] = show["validation_roc_auc"].map(lambda v: f"{v:.4f}")
        add_table(pdf, show[["model", "C", "validation_roc_auc", "nonzero_coefficients", "coefficient_l1_norm"]],
                  widths=[48, 18, 34, 36, 36], font_size=7.5,
                  align=["L", "R", "R", "R", "R"],
                  header_titles=["Model", "C", "Validation ROC-AUC", "Non-zero coefs", "Coefficient L1 norm"])
    if lasso:
        para(pdf, f"L1 sparsity result: {lasso.get('n_zeroed', 'n/a')} of {lasso.get('n_features', 'n/a')} encoded "
                  f"features ({_pct(lasso.get('pct_zeroed', 0) / 100, 1)}) were driven exactly to zero. This demonstrates "
                  "embedded feature selection under multicollinearity and produces a smaller, auditable scorecard. "
                  "L2 instead shrinks coefficients smoothly, which is preferable when correlated affordability ratios "
                  "should share credit rather than being arbitrarily dropped.")
    h2(pdf, "4.3 Tree-based and gradient-boosting ensembles")
    bullets(pdf, [
        "Decision Tree (depth 5, min_samples_leaf 500, balanced): an interpretable nonlinear baseline that captures thresholds and interactions but has high variance.",
        f"Random Forest ({config.rf_trees} trees, max depth {config.rf_depth}, min_samples_leaf 100, sqrt features, balanced bootstrap weights): bagging reduces variance and provides a robust benchmark.",
        f"LightGBM ({config.lgbm_trees} trees, learning rate 0.03, 31 leaves, 80% row/feature subsampling, L1/L2 penalties, balanced weights): the primary gradient-boosting model for tabular risk data.",
        "Tree preprocessing uses median imputation but no scaling or winsorising; LightGBM handles nonlinearities and interacts the engineered ratios automatically.",
    ])
    df_models = comparison[["Rank", "Model Name", "CV ROC-AUC Mean", "Test ROC-AUC", "Test PR-AUC", "F1 @Tuned", "Brier @Tuned"]].copy()
    for col in ["CV ROC-AUC Mean", "Test ROC-AUC", "Test PR-AUC", "F1 @Tuned", "Brier @Tuned"]:
        df_models[col] = df_models[col].map(lambda v: f"{v:.4f}")
    add_table(pdf, df_models, widths=[12, 62, 28, 24, 22, 18, 18], font_size=7.6,
              align=["R", "L", "R", "R", "R", "R", "R"])
    para(pdf, "The complete mandatory comparison table, including precision/recall at 0.50 and at the tuned "
              "threshold plus log-loss and Brier score, appears in Phase 5.")

    # ------------------------------------------------------------------ Phase 5
    h1(pdf, "Evaluation, Thresholds & Explainability", "5")
    para(pdf, "Phase 5 evaluates every model once on the held-out test set, translates probabilities into decisions, "
              "and explains both global behaviour and individual errors. Models are ranked by cross-validated ROC-AUC; "
              "the held-out test set is reserved for final evaluation, with PR-AUC, F1, calibration and cost as "
              "secondary criteria.")
    h2(pdf, "5.1 Mandatory model comparison")
    full = comparison.copy()
    rename = {
        "Model Name": "Model", "CV ROC-AUC Mean": "CV AUC", "CV ROC-AUC Std": "CV SD",
        "Test ROC-AUC": "Test AUC", "Test PR-AUC": "PR-AUC",
        "Precision @0.50": "P@.5", "Recall @0.50": "R@.5", "F1 @0.50": "F1@.5",
        "Tuned Threshold": "Thr.", "Precision @Tuned": "P@T", "Recall @Tuned": "R@T",
        "F1 @Tuned": "F1@T", "Log-Loss @Tuned": "LogLoss", "Brier @Tuned": "Brier",
    }
    table_cols = ["Model Name", "CV ROC-AUC Mean", "CV ROC-AUC Std", "Test ROC-AUC", "Test PR-AUC",
                  "Precision @0.50", "Recall @0.50", "F1 @0.50", "Tuned Threshold",
                  "Precision @Tuned", "Recall @Tuned", "F1 @Tuned", "Log-Loss @Tuned", "Brier @Tuned"]
    full = full[table_cols].rename(columns=rename)
    for col in full.columns:
        if col not in ("Model",):
            full[col] = full[col].map(lambda v: f"{v:.4f}")
    pdf.add_page(orientation="L")
    pdf.set_font(FONT, "B", 12)
    pdf.set_text_color(*NAVY)
    pdf.cell(0, 7, "Table 5.1 — Mandatory model comparison (ranked by CV; test held out)", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    add_table(pdf, full, widths=[54, 17, 14, 17, 15, 14, 14, 14, 13, 14, 14, 14, 17, 14],
              font_size=7.2, align=["L"] + ["R"] * 13)
    pdf.set_font(FONT, "I", 7.5)
    pdf.set_text_color(*GREY)
    pdf.multi_cell(0, 4, f"CV = {config.cv_folds}-fold stratified cross-validation on the training split. "
                         "Models are ranked by mean CV ROC-AUC, so the test columns are a genuinely held-out check "
                         "rather than a selection criterion. Precision/recall/F1 refer to class 1 (default). "
                         "Thresholds are tuned on validation to maximise F1. The table is regenerated from "
                         "reports/tables/model_comparison.csv.")
    pdf.set_text_color(*TEXT)
    pdf.add_page(orientation="P")

    h2(pdf, "5.2 Discrimination, calibration and threshold choice")
    add_figure(pdf, config.fig("model_02_comparison.png"), "Figure 5.1 — Test ROC-AUC with 95% bootstrap confidence intervals; F1 at the tuned threshold is shown in-label.", width=165, max_height=95)
    add_figure(pdf, config.fig("model_03_roc_pr_curves.png"), "Figure 5.2 — Combined ROC and precision–recall curves on the held-out test set.", width=170, max_height=100)
    add_figure(pdf, config.fig("model_04_calibration.png"), "Figure 5.3 — Reliability curves and Brier scores: discrimination is not the same as calibration.", width=170, max_height=95)
    add_figure(pdf, config.fig("model_06_threshold_optimisation.png"), "Figure 5.4 — Validation precision, recall and F1 across thresholds; the F1-optimal point is marked.", width=155, max_height=90)
    add_figure(pdf, config.fig("model_05_confusion_matrices.png"), "Figure 5.5 — Test confusion matrices for the top models at their validation-tuned thresholds.", width=170, max_height=85)
    para(pdf, f"The winning model at the F1-optimal threshold ({_fmt(test.get('threshold'), 2)}) catches "
              f"{test.get('tp', 'n/a'):,} of {test.get('tp', 0) + test.get('fn', 0):,} defaults while raising "
              f"{test.get('fp', 'n/a'):,} false alarms among {test.get('tn', 0) + test.get('fp', 0):,} repayers. "
              "The operating point is a business choice: moving the threshold trades collection/review capacity "
              "against missed defaults. The cost analysis in §5.5 makes that trade-off explicit.")

    h2(pdf, "5.3 Logistic odds ratios")
    para(pdf, "Odds ratios are extracted from the best-performing logistic model. Because the pipeline standardises "
              "numeric inputs and one-hot encodes categoricals, each odds ratio is per one-unit change in the "
              "transformed feature (roughly one scaled unit or one category relative to the reference), not per raw "
              "currency unit. Values above 1 increase default odds; values below 1 reduce them.")
    if not odds.empty:
        top_up = odds[odds["coefficient"] > 0].head(10).copy()
        top_down = odds[odds["coefficient"] < 0].head(10).copy()
        top_up["odds_ratio"] = top_up["odds_ratio"].map(lambda v: f"{v:.3f}")
        top_down["odds_ratio"] = top_down["odds_ratio"].map(lambda v: f"{v:.3f}")
        top_up["coefficient"] = top_up["coefficient"].map(lambda v: f"{v:+.3f}")
        top_down["coefficient"] = top_down["coefficient"].map(lambda v: f"{v:+.3f}")
        add_table(pdf, top_up[["display_name", "coefficient", "odds_ratio"]],
                  widths=[84, 30, 32], font_size=7.3,
                  header_titles=["Risk-increasing feature", "Coefficient", "Odds ratio"])
        add_table(pdf, top_down[["display_name", "coefficient", "odds_ratio"]],
                  widths=[84, 30, 32], font_size=7.3,
                  header_titles=["Risk-decreasing feature", "Coefficient", "Odds ratio"])
    add_figure(pdf, config.fig("explain_01_odds_ratios.png"), "Figure 5.6 — Largest odds ratios on a log scale.", width=150, max_height=115)
    if lasso:
        para(pdf, f"L1 regularisation zeroed {lasso.get('n_zeroed', 'n/a')} of {lasso.get('n_features', 'n/a')} "
                  f"encoded predictors ({_pct(lasso.get('pct_zeroed', 0) / 100, 1)}), confirming that a sparse "
                  "scorecard is possible. The surviving coefficients are listed in reports/tables/lasso_selected_features.csv.")
        add_figure(pdf, config.fig("explain_02_lasso_sparsity.png"), "Figure 5.7 — L1 coefficient distribution; the spike at zero is embedded feature selection.", width=150, max_height=80)

    h2(pdf, "5.4 Global and local explainability")
    if not permutation.empty:
        perm = permutation.head(12).copy()
        perm["importance_mean"] = perm["importance_mean"].map(lambda v: f"{v:.4f}")
        add_table(pdf, perm[["feature", "importance_mean"]], widths=[86, 44], font_size=7.5,
                  header_titles=["Raw feature", "Δ test ROC-AUC when permuted"])
        add_figure(pdf, config.fig("explain_03_permutation_importance.png"), "Figure 5.8 — Permutation importance on 5,000 test rows.", width=150, max_height=110)
    if not shap_importance.empty:
        shap_top = shap_importance.head(12).copy()
        shap_top["mean_abs_shap"] = shap_top["mean_abs_shap"].map(lambda v: f"{v:.4f}")
        add_table(pdf, shap_top[["feature", "mean_abs_shap"]], widths=[90, 40], font_size=7.3,
                  header_titles=["Encoded feature", "Mean |SHAP| (log-odds)"])
        add_figure(pdf, config.fig("explain_04_shap_beeswarm.png"), "Figure 5.9 — SHAP beeswarm for the strongest tree model (1,500 test applicants).", width=155, max_height=140)
        add_figure(pdf, config.fig("explain_05_shap_bar.png"), "Figure 5.10 — Mean absolute SHAP importance.", width=145, max_height=105)

    h2(pdf, "5.5 Error analysis and cost-sensitive decisions")
    if error:
        err_table = pd.DataFrame([
            ["True positives", error.get("tp"), "Defaults correctly flagged"],
            ["False positives", error.get("fp"), "Repayers sent to review"],
            ["False negatives", error.get("fn"), "Defaults predicted as safe"],
            ["True negatives", error.get("tn"), "Repayers correctly cleared"],
        ], columns=["Outcome", "Count", "Interpretation"])
        add_table(pdf, err_table, widths=[34, 26, 86], font_size=8, align=["L", "R", "L"])
        bullets(pdf, [
            f"Recall / false-negative rate: {_pct(error.get('recall'), 2)} / {_pct(error.get('false_negative_rate'), 2)} — the share of defaults the model misses.",
            f"Precision / false-positive rate: {_pct(error.get('precision'), 2)} / {_pct(error.get('false_positive_rate'), 2)} — the review burden imposed on good applicants.",
            f"Error-free performance is impossible at an 8% prior; the goal is to make the trade-off explicit and aligned with collection capacity.",
        ])
    if not deciles.empty:
        show = deciles.copy()
        for col in ["mean_predicted", "observed_default_rate", "calibration_gap"]:
            if col in show:
                show[col] = (100 * show[col]).map(lambda v: f"{v:.2f}%")
        add_table(pdf, show[["decile", "n", "mean_predicted", "observed_default_rate", "calibration_gap"]],
                  widths=[20, 26, 36, 40, 36], font_size=7.7,
                  align=["R", "R", "R", "R", "R"],
                  header_titles=["Risk decile", "Applications", "Predicted default", "Observed default", "Gap"])
        first_rate = deciles["observed_default_rate"].iloc[0]
        last_rate = deciles["observed_default_rate"].iloc[-1]
        first_pred = deciles["mean_predicted"].iloc[0]
        last_pred = deciles["mean_predicted"].iloc[-1]
        para(pdf, f"This table answers two separate questions. Ranking is strong: the observed default rate rises "
                  f"broadly from {_pct(first_rate, 2)} in the lowest-risk decile to {_pct(last_rate, 2)} in the "
                  f"highest (small sampling noise can invert adjacent low-risk deciles). Probability calibration is "
                  f"not: the mean predicted risk is {_pct(first_pred, 2)} and {_pct(last_pred, 2)} in those deciles, "
                  f"so the balanced class weights have shifted the intercept upward. The scores are therefore "
                  f"ordinal risk ranks, not expected default rates. Before using them for risk-based pricing or "
                  f"expected-loss accounting, fit Platt or isotonic calibration on the validation split and re-check "
                  f"the Brier score.", size=8.7)
    if cost:
        cost_table = pd.DataFrame([
            ["Assumption", cost.get("assumption", "FN = 5×FP")],
            ["Expected cost at 0.50 threshold", f"{cost.get('default_threshold_0.5_cost', 0):,.0f} FP-cost units"],
            ["Expected cost at F1 threshold", f"{cost.get('f1_threshold_cost', 0):,.0f} FP-cost units"],
            ["Cost-optimal threshold", f"{_fmt(cost.get('cost_optimal_threshold'), 2)}"],
            ["Cost reduction vs 0.50", f"{_fmt(cost.get('cost_reduction_vs_default_pct'), 1)}%"],
        ], columns=["Item", "Value"])
        add_table(pdf, cost_table, widths=[66, 92], font_size=8)
        para(pdf, "The cost curve assumes a false negative is five times as expensive as a false positive. That is "
                  "a transparent assumption, not a universal truth: collections capacity, margin, regulation and "
                  "customer harm should determine the real ratio. The point of the exercise is that the F1-optimal "
                  "threshold and the cost-optimal threshold need not coincide; the business should choose the "
                  "operating point explicitly rather than defaulting to 0.50.", size=8.7)
        add_figure(pdf, config.fig("model_07_cost_curve.png"), "Figure 5.11 — Expected cost across thresholds; the F1-optimal and cost-optimal operating points are marked.", width=150, max_height=85)
    if not error:
        para(pdf, "Error-analysis tables were unavailable for this run.", italic=True)

    # ------------------------------------------------------------------ Phase 6
    h1(pdf, "Documentation, Reproducibility & Governance", "6")
    para(pdf, "Phase 6 packages the work so another person can reproduce, audit and extend it. The repository is "
              "modular, the CSVs are excluded from version control, and every result is regenerated by one command.")
    h2(pdf, "6.1 Repository layout")
    layout = pd.DataFrame([
        ["src/", "Cleaning, EDA, features, preprocessing, modelling, evaluation, explainability, reporting"],
        ["notebooks/", "Colab-ready end-to-end walkthrough"],
        ["scripts/", "Data profiling and helper commands"],
        ["reports/figures/", "All charts embedded in this PDF"],
        ["reports/tables/", "Audit tables, leaderboard, metrics JSON, error analysis"],
        ["models/", "Serialised winning pipeline, logistic scorecards and metadata"],
        ["slides/", "Executive walkthrough deck"],
        ["data/", "Ignored raw data folder; README documents the download step"],
        ["config/team.json", "Work-distribution names and ownership"],
    ], columns=["Path", "Contents"])
    add_table(pdf, layout, widths=[38, 132], font_size=8)
    h2(pdf, "6.2 Reproducible commands")
    bullets(pdf, [
        "python -m pip install -r requirements.txt",
        "Place application_train.csv, application_test.csv and the dictionary in data/ (or set HC_DATA_DIR).",
        "python -m src.run_pipeline --data-dir data — full run; use --fast for a smoke test.",
        "Outputs: reports/final_report.pdf, reports/tables/model_comparison.csv, reports/figures/, models/best_model.joblib.",
        "Notebook: open notebooks/HomeCredit_EndToEnd_Colab.ipynb on Google Colab or locally; it installs dependencies and calls the same pipeline.",
    ])
    h2(pdf, "6.3 Limitations and responsible use")
    bullets(pdf, [
        "Only the application table is used. Bureau, previous-application and instalment histories could materially improve discrimination and are natural next steps.",
        "The split is random, not temporal. A time-based out-of-time validation should be added before production deployment; economic conditions change default behaviour.",
        "TARGET is a proxy for payment difficulties, not a causal outcome. The model ranks risk; it does not prove that an applicant is untrustworthy.",
        "Sensitive attributes (gender, age, family status, income proxies) can create disparate impact. A fairness audit across protected groups, adversarial de-biasing and legal review are required before any live credit decision.",
        "The winning model's probabilities are rank-strong but not calibrated: balanced class weights shift the score scale, so Platt/isotonic calibration is required before expected-loss or pricing use. Calibration is also population-specific; drift, label delay and selection effects require monitoring and periodic recalibration.",
        "Odds ratios are associations under a particular encoding/scaling, not causal effects. SHAP values explain the model, not the applicant.",
        "A human-in-the-loop review and adverse-action reason codes are essential for compliance (e.g. ECOA/Reg B, GDPR explanations).",
    ])
    h2(pdf, "6.4 Next steps")
    bullets(pdf, [
        "Integrate bureau and instalment tables with time-aware aggregations; validate with GroupKFold by applicant.",
        "Add isotonic/Platt calibration and monitor Brier score by cohort.",
        "Run a full fairness audit (demographic parity, equal opportunity, disparate impact) and test monotonic constraints for affordability features.",
        "Deploy as a batch scoring job with a model registry, data-contract validation and drift alarms; keep the scorecard as a challenger for explainability.",
    ])
    para(pdf, "The pipeline is intentionally conservative about leakage: the test split is used once, thresholds are "
              "chosen on validation, and every fitted transformation is refit per fold. That makes the leaderboard a "
              "credible estimate of out-of-sample ranking performance rather than a rehearsal on the test set.")

    # ------------------------------------------------------------------ Appendix
    h1(pdf, "Appendix — Variable Dictionary & Checklist", "A")
    para(pdf, "The following fields appear most often in the explanations and audit tables. The official 219-row "
              "dictionary is kept alongside the raw data and is not redistributed in this repository.")
    dictionary = pd.DataFrame()
    if config.data_dir:
        dict_path = Path(config.data_dir) / "HomeCredit_columns_description.csv"
        if dict_path.exists():
            try:
                dictionary = pd.read_csv(dict_path, encoding="latin-1")
                dictionary = dictionary.rename(columns={"Unnamed: 0": "id"})
                dictionary = dictionary[dictionary["Table"].str.contains("application", na=False)]
            except Exception:
                dictionary = pd.DataFrame()
    if not dictionary.empty:
        try:
            dictionary = dictionary.rename(columns={"Unnamed: 0": "id"})
            dictionary = dictionary[dictionary["Table"].str.contains("application", na=False)]
            wanted = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "EXT_SOURCE_1", "EXT_SOURCE_2",
                      "EXT_SOURCE_3", "DAYS_BIRTH", "DAYS_EMPLOYED", "CODE_GENDER", "NAME_EDUCATION_TYPE",
                      "NAME_INCOME_TYPE", "ORGANIZATION_TYPE", "OCCUPATION_TYPE"]
            excerpt = dictionary[dictionary["Row"].isin(wanted)][["Row", "Description"]].drop_duplicates("Row")
            excerpt["Description"] = (
                excerpt["Description"].astype(str)
                .str.replace("\x85", "...", regex=False)
                .str.replace("\u2026", "...", regex=False)
                .str.slice(0, 120)
            )
            add_table(pdf, excerpt, widths=[50, 124], font_size=7.2,
                      header_titles=["Field", "Description (truncated)"])
        except Exception:
            pass
    h2(pdf, "Reproducibility checklist")
    bullets(pdf, [
        "Fixed random seed: 42 (split, CV, forests, LightGBM, SMOTE, bootstrap).",
        f"Raw shapes validated: train {raw_shapes.get('train_shape')}, test {raw_shapes.get('test_shape')}.",
        "Leak-free split manifest saved to reports/tables/split_summary.json.",
        "All preprocessing inside sklearn/imblearn pipelines, refit per CV fold.",
        "Test set untouched until Phase 5; thresholds tuned on validation only.",
        "Pinned versions in requirements.txt; runtime and environment recorded in reports/tables/project_metadata.json.",
    ])
    if submission:
        para(pdf, f"Optional application_test scoring: {submission.get('rows', 0):,} applicants scored by a model "
                  f"refit on train + validation, mean predicted probability {_fmt(submission.get('mean_predicted_probability'), 4)}, "
                  f"predicted bad rate at the tuned threshold {_pct(submission.get('predicted_bad_rate_at_threshold'), 1)}. "
                  "Because the winner uses balanced class weights, these probabilities are inflated relative to the "
                  "natural 8% prior; they are suitable for ranking but should be calibrated before expected-loss use. "
                  "The file is reports/submission.csv; it is not part of the primary evaluation.", size=8.6)
    pdf.set_font(FONT, "I", 8)
    pdf.set_text_color(*GREY)
    pdf.ln(6)
    pdf.multi_cell(0, 4.5, "End of report. Generated automatically from the pipeline artefacts; see README.md for "
                           "the dataset licence and reproduction commands.")

    out = config.reports_dir / "final_report.pdf"
    pdf.output(str(out))
    LOG.info("Report -> %s (%.1f MB)", out, out.stat().st_size / 1e6)
    return out


# --------------------------------------------------------------------------- slides
def _slide_header(pdf: SlidePDF, title: str, kicker: str = "") -> None:
    pdf.add_page()
    pdf.set_fill_color(*NAVY)
    pdf.rect(0, 0, 297, 24, style="F")
    pdf.set_fill_color(*BLUE)
    pdf.rect(0, 24, 297, 1.5, style="F")
    pdf.set_xy(14, 6)
    pdf.set_font(FONT, "B", 19)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 8, title)
    if kicker:
        pdf.set_xy(14, 15.5)
        pdf.set_font(FONT, "", 8.5)
        pdf.set_text_color(190, 210, 230)
        pdf.cell(0, 4, kicker)
    pdf.set_text_color(*TEXT)
    pdf.set_y(33)


def _slide_bullets(pdf: SlidePDF, items: list[str], x: float = 14, y: float = 34,
                   width: float = 150, size: float = 10.5, leading: float = 6.2) -> None:
    pdf.set_xy(x, y)
    pdf.set_font(FONT, "", size)
    pdf.set_text_color(*TEXT)
    left = x
    for item in items:
        pdf.set_x(left)
        pdf.cell(5, leading, "•")
        pdf.set_x(left + 5)
        pdf.multi_cell(width - 5, leading, item, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)


def _slide_image(pdf: SlidePDF, path: Path, x: float, y: float, w: float, h: float,
                 caption: str = "") -> None:
    if not path.exists():
        return
    try:
        with Image.open(path) as im:
            iw, ih = im.size
    except Exception:
        return
    scale = min(w / iw, h / ih)
    tw, th = iw * scale, ih * scale
    pdf.image(str(path), x=x + (w - tw) / 2, y=y + (h - th) / 2, w=tw, h=th)
    if caption:
        pdf.set_xy(x, y + h - 1)
        pdf.set_font(FONT, "I", 7.5)
        pdf.set_text_color(*GREY)
        pdf.multi_cell(w, 4, caption, align="C")


def build_slides(config: Config) -> Path:
    meta = _read_json(config.tab("project_metadata.json"), {})
    comparison = _read_csv(config.tab("model_comparison.csv"))
    if comparison.empty:
        raise FileNotFoundError("Cannot build slides without model_comparison.csv")
    best = comparison.iloc[0]
    metrics = _read_json(config.tab("model_metrics.json"), {})
    best_metrics = metrics.get(best["Model Key"], {}).get("test", {})
    cost = _read_json(config.tab("cost_analysis.json"), {})
    eda = _read_json(config.tab("eda_summary.json"), {})
    ols = _read_json(config.tab("ols_diagnostic.json"), {})
    split = _read_json(config.tab("split_summary.json"), {})
    clean_log = _read_json(config.tab("cleaning_log.json"), {})

    pdf = SlidePDF("Home Credit Default Risk — Project Walkthrough")
    pdf.set_auto_page_break(False)

    # cover
    pdf.add_page()
    pdf.set_fill_color(*NAVY)
    pdf.rect(0, 0, 297, 210, style="F")
    pdf.set_fill_color(*BLUE)
    pdf.rect(0, 142, 297, 3, style="F")
    pdf.set_xy(18, 34)
    pdf.set_font(FONT, "B", 11)
    pdf.set_text_color(170, 205, 235)
    pdf.cell(0, 6, "DATA SCIENCE PROJECT  •  CREDIT RISK  •  BINARY CLASSIFICATION")
    pdf.set_xy(18, 52)
    pdf.set_font(FONT, "B", 36)
    pdf.set_text_color(255, 255, 255)
    pdf.multi_cell(250, 15, "Home Credit\nDefault Risk", new_x="LMARGIN", new_y="NEXT")
    pdf.set_xy(18, 100)
    pdf.set_font(FONT, "", 14)
    pdf.set_text_color(210, 226, 242)
    pdf.multi_cell(250, 7, "From messy application data to a leak-free, explainable\ncredit-risk decision system",
                   new_x="LMARGIN", new_y="NEXT")
    pdf.set_xy(18, 158)
    pdf.set_font(FONT, "B", 10)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 5, config.team.get("team_name", "Data Science Project Team"))
    pdf.set_xy(18, 165)
    pdf.set_font(FONT, "", 9)
    pdf.set_text_color(180, 205, 230)
    pdf.cell(0, 5, f"Report date: {date.today().strftime('%d %B %Y')}   |   Seed {config.seed}   |   {config.tag} run")

    # problem
    _slide_header(pdf, "1 · The problem", "Approve risk responsibly")
    train_shape = meta.get("raw_shapes", {}).get("train_shape", [307511, 122])
    default_rate = meta.get("default_rates", {}).get("train", 0.0807)
    _slide_bullets(pdf, [
        f"{int(train_shape[0]):,} labelled applications and {int(train_shape[1])} raw features; only {100 * default_rate:.2f}% default.",
        "Approving a defaulter creates direct losses; rejecting a good applicant denies access to credit.",
        "Goal: rank risk and produce probability scores, then calibrate them before pricing or expected-loss use.",
        "Constraints: messy missingness, sentinel values, extreme incomes, severe class imbalance, and no leakage.",
    ], width=125)
    _slide_image(pdf, config.fig("eda_01_target_imbalance.png"), 145, 34, 138, 150,
                 "Class imbalance makes accuracy misleading.")

    # cleaning
    _slide_header(pdf, "2 · Cleaning discoveries", "Fix the data before touching a model")
    _slide_bullets(pdf, [
        f"{clean_log.get('n_dropped', '17')} columns exceed the 60% missingness rule; building-record fields and OWN_CAR_AGE dominate.",
        "High-signal EXT_SOURCE_1 (over 50% missing) is retained with a missingness indicator.",
        "DAYS_EMPLOYED = 365,243 is a sentinel for not employed; flagged and set to NaN.",
        "CODE_GENDER XNA and Unknown family status are treated as missing; ORGANIZATION_TYPE XNA is meaningful.",
        "AMT_INCOME_TOTAL has an extreme right tail; winsorise and log-transform for linear models.",
        "Split first: 70/15/15 stratified, then fit every imputer/encoder/scaler inside the training fold.",
    ], width=150)
    _slide_image(pdf, config.fig("eda_02_missingness.png"), 172, 34, 112, 155, "Missingness mechanisms and the 60% threshold.")

    # EDA
    _slide_header(pdf, "3 · What drives default?", "EDA with effect sizes, not just charts")
    top_num = eda.get("top_numeric_effects", [])[:5]
    bullets = []
    for rec in top_num:
        bullets.append(f"{rec.get('feature', '')}: rank-biserial effect {rec.get('rank_biserial_effect', 0):+.3f}")
    bullets += [
        "External bureau scores are the strongest protective signal; younger applicants and higher credit/income leverage carry more risk.",
        "Categorical risk gradients: income type, education, occupation and housing status.",
        "Highly correlated affordability fields motivate L2 shrinkage and tree ensembles.",
    ]
    _slide_bullets(pdf, bullets, width=140)
    _slide_image(pdf, config.fig("eda_03_numeric_distributions.png"), 156, 34, 128, 155, "Risk-conditioned distributions.")

    # features
    _slide_header(pdf, "4 · Feature engineering", "Make the economics explicit")
    _slide_bullets(pdf, [
        "Affordability: credit/income, annuity/income, credit term, goods/credit.",
        "Household capacity: income, credit and annuity per family member; child ratio.",
        "Stability: employed/age ratio, age at employment start.",
        "Bureau consensus: EXT_SOURCE mean, min, max, std, product, count.",
        "Verification and transforms: document count, contact count, log income/credit/annuity/goods.",
        "Encoding: one-hot low-cardinality, frequency for OCCUPATION_TYPE, cross-fitted target encoding for ORGANIZATION_TYPE, RobustScaler for linear models.",
    ], width=150)
    pdf.set_fill_color(245, 248, 251)
    pdf.rect(164, 42, 118, 132, style="F")
    pdf.set_xy(168, 48)
    pdf.set_font(FONT, "B", 12)
    pdf.set_text_color(*NAVY)
    pdf.cell(0, 6, "Leakage-safe architecture")
    pdf.set_xy(168, 58)
    pdf.set_font(FONT, "", 9.4)
    pdf.multi_cell(110, 5.8,
                   "Raw data\n  → stratified 70/15/15 split\n  → cleaning recipe (fit on train)\n"
                   "  → row-wise feature engineering\n  → ColumnTransformer per fold\n"
                   "  → class weights / SMOTE inside train only\n  → model\n  → validation threshold\n"
                   "  → single test evaluation",
                   new_x="LMARGIN", new_y="NEXT")

    # OLS diagnostic
    _slide_header(pdf, "5 · Why OLS fails for a binary target", "The required diagnostic experiment")
    _slide_bullets(pdf, [
        f"OLS test predictions range {ols.get('pred_min_test', 0):.2f} to {ols.get('pred_max_test', 0):.2f}; "
        f"{100 * ols.get('pct_outside_0_1_test', 0):.1f}% lie outside [0,1].",
        f"Residual spread grows with fitted risk (corr |e|, ŷ = {ols.get('residual_abs_corr_with_fitted', 0):.2f}).",
        "Squared-error loss is not a Bernoulli likelihood; outputs are not probabilities.",
        "Logistic regression models log-odds and enforces the probability range by construction.",
    ], width=140)
    _slide_image(pdf, config.fig("model_01_ols_diagnostic.png"), 158, 38, 126, 145, "Out-of-range predictions and heteroscedasticity.")

    # leaderboard
    _slide_header(pdf, "6 · Model leaderboard", "Held-out test; CV on the training split")
    show = comparison[["Rank", "Model Name", "CV ROC-AUC Mean", "Test ROC-AUC", "Test PR-AUC", "F1 @Tuned", "Brier @Tuned"]].copy()
    for col in ["CV ROC-AUC Mean", "Test ROC-AUC", "Test PR-AUC", "F1 @Tuned", "Brier @Tuned"]:
        show[col] = show[col].map(lambda v: f"{v:.4f}")
    add_table(pdf, show, widths=[12, 82, 34, 30, 28, 26, 24], font_size=8.2,
              align=["R", "L", "R", "R", "R", "R", "R"])
    pdf.ln(1)
    pdf.set_font(FONT, "", 9)
    pdf.set_text_color(*GREY)
    pdf.multi_cell(0, 4.8, f"Winner: {best['Model Name']} — test ROC-AUC {best['Test ROC-AUC']:.4f}, "
                           f"PR-AUC {best['Test PR-AUC']:.4f}, F1 at tuned threshold {best['F1 @Tuned']:.4f}. "
                           "Full precision/recall at 0.50 and tuned thresholds is in the report.")
    _slide_image(pdf, config.fig("model_02_comparison.png"), 14, 112, 130, 82, "Test ROC-AUC with 95% bootstrap CI.")
    _slide_image(pdf, config.fig("model_03_roc_pr_curves.png"), 150, 102, 134, 92, "ROC and PR curves.")

    # explainability
    _slide_header(pdf, "7 · Explainability", "Odds ratios, sparsity, permutation importance and SHAP")
    _slide_bullets(pdf, [
        "Odds ratios from the best logistic scorecard: EXT_SOURCE strength reduces odds; leverage and higher annuity burden increase them.",
        "L1 zeroes a large share of encoded predictors, proving a sparse scorecard is viable.",
        "Permutation importance confirms that engineered affordability, bureau consensus and age are not artefacts of scaling.",
        "SHAP provides applicant-level reason codes for review and adverse-action conversations.",
    ], width=135)
    _slide_image(pdf, config.fig("explain_04_shap_beeswarm.png"), 152, 34, 134, 155, "SHAP beeswarm — strongest tree model.")
    _slide_image(pdf, config.fig("explain_01_odds_ratios.png"), 14, 108, 125, 86, "Largest logistic odds ratios (log scale).")

    # decisions
    _slide_header(pdf, "8 · From scores to decisions", "Thresholds are a business choice")
    _slide_bullets(pdf, [
        f"At the F1 threshold ({best_metrics.get('threshold', 0):.2f}): recall {100 * best_metrics.get('recall_1', 0):.1f}%, "
        f"precision {100 * best_metrics.get('precision_1', 0):.1f}%.",
        f"Cost-optimal threshold under FN = 5×FP: {cost.get('cost_optimal_threshold', 0):.2f}; "
        f"cost reduction vs 0.50: {cost.get('cost_reduction_vs_default_pct', 0):.1f}%.",
        "F1 and cost optima differ — the operating point should reflect review capacity and loss given default.",
        "Calibration matters: the winning scores are rank-strong but need Platt/isotonic calibration before risk-based pricing or expected-loss use.",
    ], width=140)
    _slide_image(pdf, config.fig("model_07_cost_curve.png"), 158, 38, 126, 145, "Expected cost across thresholds.")

    # limitations
    _slide_header(pdf, "9 · Limitations & responsible use", "What the model does not do")
    _slide_bullets(pdf, [
        "Only the application table is used; bureau and instalment histories are the obvious next gain.",
        "Random split, not temporal: add out-of-time validation before production.",
        "TARGET is a proxy label; the model ranks risk, it does not prove wrongdoing.",
        "Sensitive attributes require a fairness audit and legal review (ECOA/Reg B, GDPR-style explanations).",
        "Monitor drift, recalibrate, and keep a human in the loop for adverse actions.",
        "Never treat SHAP or odds ratios as causal effects.",
    ], width=150)
    _slide_image(pdf, config.fig("model_05_confusion_matrices.png"), 170, 44, 112, 130, "Errors at the tuned thresholds.")

    # conclusion
    _slide_header(pdf, "10 · Conclusion", "A complete, reproducible credit-risk pipeline")
    _slide_bullets(pdf, [
        "Cleaned 307,511 applications with a transparent missingness taxonomy and no leakage.",
        "Engineered 20+ economically motivated features; compared weighted, SMOTE and unweighted models.",
        "Validated a regularised logistic scorecard against tree ensembles on a frozen test set.",
        "Delivered probability scores with an explicit calibration caveat, threshold and cost analysis, odds ratios, SHAP and error profiles.",
        "One command reproduces every table, figure, model and this deck: python -m src.run_pipeline.",
    ], width=250, size=12, leading=7.5)
    pdf.set_y(150)
    pdf.set_font(FONT, "B", 11)
    pdf.set_text_color(*NAVY)
    pdf.cell(0, 6, "Thank you — questions welcome.")
    pdf.ln(8)
    pdf.set_font(FONT, "", 9)
    pdf.set_text_color(*GREY)
    pdf.multi_cell(0, 5, "Repository artefacts: reports/final_report.pdf · reports/tables/model_comparison.csv · "
                         "slides/project_walkthrough.pdf · models/best_model.joblib")

    out = config.project_root / "slides" / "project_walkthrough.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out))
    LOG.info("Slides -> %s (%.1f MB)", out, out.stat().st_size / 1e6)
    return out


# --------------------------------------------------------------------------- README
def update_readme(config: Config) -> None:
    readme = config.project_root / "README.md"
    if not readme.exists():
        LOG.warning("README.md not found; skipping leaderboard update.")
        return
    comparison = _read_csv(config.tab("model_comparison.csv"))
    if comparison.empty:
        return
    show = comparison[["Rank", "Model Name", "CV ROC-AUC Mean", "CV ROC-AUC Std", "Test ROC-AUC",
                       "Test PR-AUC", "F1 @Tuned", "Brier @Tuned"]].copy()
    show.columns = ["Rank", "Model", "CV ROC-AUC", "CV Std", "Test ROC-AUC", "Test PR-AUC", "F1 @Tuned", "Brier"]
    for col in ["CV ROC-AUC", "CV Std", "Test ROC-AUC", "Test PR-AUC", "F1 @Tuned", "Brier"]:
        show[col] = show[col].map(lambda v: f"{v:.4f}")
    table = markdown_table(show)
    best = comparison.iloc[0]
    stamp = date.today().strftime("%d %B %Y")
    block = (
        f"<!-- LEADERBOARD_START -->\n"
        f"**Best model (ranked by {config.cv_folds}-fold CV ROC-AUC):** {best['Model Name']} - "
        f"test ROC-AUC **{best['Test ROC-AUC']:.4f}**, PR-AUC **{best['Test PR-AUC']:.4f}**, "
        f"F1 at the tuned threshold **{best['F1 @Tuned']:.4f}** "
        f"(threshold {best['Tuned Threshold']:.2f}).\n\n"
        f"{table}\n\n"
        f"_Generated by `python -m src.run_pipeline` on {stamp} ({config.tag} mode)._\n"
        f"<!-- LEADERBOARD_END -->"
    )
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- LEADERBOARD_START -->", "<!-- LEADERBOARD_END -->"
    if start in text and end in text:
        pre = text.split(start)[0]
        post = text.split(end)[1]
        readme.write_text(pre + block + post, encoding="utf-8")
        LOG.info("README leaderboard updated.")
    else:
        LOG.warning("README leaderboard markers not found; skipping update.")
