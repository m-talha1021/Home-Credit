"""Build the Colab-ready walkthrough notebook (keeps the repo self-contained)."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "HomeCredit_EndToEnd_Colab.ipynb"

cells = []

cells.append(nbf.v4.new_markdown_cell("""# Home Credit Default Risk — End-to-End Walkthrough

This notebook runs the **same** modular pipeline as `python -m src.run_pipeline` and displays its artefacts.
It is designed for **Google Colab**, a university lab machine, or a local environment.

## What the project does
- Cleans the 307,511 × 122 application table with a documented missingness taxonomy and anomaly fixes.
- Explores default risk with KDE profiles, categorical default rates, correlations and statistical tests.
- Engineers affordability, stability and bureau-consensus features.
- Compares regularised logistic scorecards with a decision tree, random forest and LightGBM.
- Tunes thresholds on validation, evaluates once on a frozen test set, and explains the winner with odds ratios, permutation importance and SHAP.
- Produces a consolidated PDF report, slides, a model artefact and an optional submission.

## Runtime
- `FAST = True`: stratified 60k subsample, 2-fold CV, fewer trees — about 5–10 minutes.
- `FAST = False`: full data, 5-fold CV, SMOTE and SHAP — about 25–50 minutes on Colab CPU.
"""))

cells.append(nbf.v4.new_markdown_cell("""## 1. Setup

If you opened this notebook from the repository, `PROJECT_ROOT` is the folder above `notebooks/`.
In Colab you can either clone the GitHub repository (set `REPO_URL`) or upload the project folder to
`/content`. The next cell installs the pinned requirements.
"""))

cells.append(nbf.v4.new_code_cell("""import os, sys, subprocess, pathlib

IN_COLAB = "google.colab" in sys.modules
PROJECT_ROOT = pathlib.Path.cwd()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
os.chdir(PROJECT_ROOT)

# Set this to your repository if you want the notebook to clone it in Colab.
REPO_URL = "https://github.com/<your-user>/<your-repo>.git"

if IN_COLAB and not (PROJECT_ROOT / "src").exists() and "<your-user>" not in REPO_URL:
    subprocess.run(["git", "clone", REPO_URL, "/content/home-credit-project"], check=True)
    PROJECT_ROOT = pathlib.Path("/content/home-credit-project")
    os.chdir(PROJECT_ROOT)

print("Python:", sys.version.split()[0])
print("Project root:", PROJECT_ROOT)
print("Colab:", IN_COLAB)

# Install pinned dependencies (already present on most Colab images, so this is quick).
if not (PROJECT_ROOT / "requirements.txt").exists():
    raise FileNotFoundError("requirements.txt not found. Run this notebook from the project root.")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
print("Dependencies ready.")
"""))

cells.append(nbf.v4.new_markdown_cell("""## 2. Locate the data

The raw CSVs are not committed. Three options:

1. **Google Drive (Colab):** uncomment the Drive mount and set `DATA_DIR` to the folder containing the CSVs.
2. **Kaggle API (Colab):** upload `kaggle.json`, accept the competition rules, and download the competition zip.
3. **Local / lab:** put `application_train.csv`, `application_test.csv` and `HomeCredit_columns_description.csv`
   in `data/` or set the `HC_DATA_DIR` environment variable.

The pipeline also auto-detects the assignment layout under
`required data/home-credit-default-risk/home-credit-default-risk/`.
"""))

cells.append(nbf.v4.new_code_cell("""#@title Choose the data folder
DATA_DIR = pathlib.Path(os.environ.get("HC_DATA_DIR", PROJECT_ROOT / "data"))

# --- Option A: Google Drive -------------------------------------------------
# from google.colab import drive
# drive.mount("/content/drive")
# DATA_DIR = pathlib.Path("/content/drive/MyDrive/home-credit-default-risk")

# --- Option B: Kaggle CLI ---------------------------------------------------
# from google.colab import files
# files.upload()  # upload kaggle.json
# !mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
# !kaggle competitions download -c home-credit-default-risk -p /content/raw
# !unzip -o /content/raw/home-credit-default-risk.zip -d /content/raw
# DATA_DIR = pathlib.Path("/content/raw")

# Fall back to the assignment layout if data/ is empty.
if not (DATA_DIR / "application_train.csv").exists():
    candidates = [
        PROJECT_ROOT / "required data" / "home-credit-default-risk" / "home-credit-default-risk",
        PROJECT_ROOT / "required data" / "home-credit-default-risk",
    ]
    for candidate in candidates:
        if (candidate / "application_train.csv").exists():
            DATA_DIR = candidate
            break

print("Data folder:", DATA_DIR)
print("application_train.csv:", (DATA_DIR / "application_train.csv").exists())
print("application_test.csv :", (DATA_DIR / "application_test.csv").exists())
if not (DATA_DIR / "application_train.csv").exists():
    print("\\nSet DATA_DIR or upload the CSVs before running the pipeline.")
"""))

cells.append(nbf.v4.new_markdown_cell("""## 3. Run the pipeline

The pipeline performs the six project phases in order:

1. **Cleaning** — missingness taxonomy, sentinel/anomaly fixes, winsorisation audit, stratified 70/15/15 split.
2. **EDA** — target imbalance, KDE profiles, categorical default rates, correlation heatmap, Mann–Whitney/chi-square tests.
3. **Feature engineering** — affordability, household capacity, employment stability, EXT_SOURCE aggregations, encoders and SMOTE/class weights.
4. **Modelling** — OLS diagnostic, Logistic MLE/Ridge/Lasso, decision tree, random forest, LightGBM.
5. **Evaluation** — 5-fold CV ROC-AUC, test ROC/PR, calibration, tuned thresholds, odds ratios, SHAP, cost analysis.
6. **Reporting** — PDF, slides, leaderboard, optional submission.

**Leakage controls:** the split happens before any fitted transformation; preprocessing is refit per fold; target
encoding is cross-fitted; thresholds are tuned on validation; the test set is scored once.
"""))

cells.append(nbf.v4.new_code_cell("""#@title Run the end-to-end pipeline
FAST = False         # set True for a 5-10 minute smoke test on a 60k subsample
SKIP_INSTALL = True  # dependencies were installed above

cmd = [sys.executable, "-m", "src.run_pipeline", "--data-dir", str(DATA_DIR), "--seed", "42"]
if FAST:
    cmd.append("--fast")
print("Running:", " ".join(cmd))
subprocess.run(cmd, check=True)
print("\\nPipeline finished.")
"""))

cells.append(nbf.v4.new_markdown_cell("""## 4. Leaderboard

The comparison table contains the mandatory columns: model name, 5-fold CV ROC-AUC mean ± std, held-out test
ROC-AUC, precision/recall/F1 at both 0.50 and the tuned threshold, log-loss and Brier score.
"""))

cells.append(nbf.v4.new_code_cell("""import pandas as pd
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)

comparison = pd.read_csv(PROJECT_ROOT / "reports" / "tables" / "model_comparison.csv")
cols = ["Rank", "Model Name", "CV ROC-AUC Mean", "CV ROC-AUC Std", "Test ROC-AUC", "Test PR-AUC",
        "Precision @0.50", "Recall @0.50", "F1 @0.50", "Tuned Threshold",
        "Precision @Tuned", "Recall @Tuned", "F1 @Tuned", "Log-Loss @Tuned", "Brier @Tuned"]
comparison[cols].round(4)
"""))

cells.append(nbf.v4.new_markdown_cell("""## 5. Visual diagnostics

The report embeds the full set of figures. Below are the headline charts.
"""))

cells.append(nbf.v4.new_code_cell("""from IPython.display import Image as IPyImage, display

fig_dir = PROJECT_ROOT / "reports" / "figures"
for name in [
    "eda_01_target_imbalance.png",
    "model_01_ols_diagnostic.png",
    "model_03_roc_pr_curves.png",
    "model_04_calibration.png",
    "model_07_cost_curve.png",
    "explain_04_shap_beeswarm.png",
]:
    path = fig_dir / name
    if path.exists():
        print(name)
        display(IPyImage(filename=str(path), width=850))
    else:
        print("missing (optional):", name)
"""))

cells.append(nbf.v4.new_markdown_cell("""## 6. Report and reproducibility artefacts

- `reports/final_report.pdf` — consolidated report with the work-distribution page.
- `slides/project_walkthrough.pdf` — executive deck.
- `reports/tables/` — audit tables and metrics JSON.
- `models/best_model.joblib` — fitted winner; its metadata records the feature spec and decision threshold.
- `reports/submission.csv` — optional `application_test.csv` probabilities.

The pipeline records the environment, split and runtime in `reports/tables/project_metadata.json`.
"""))

cells.append(nbf.v4.new_code_cell("""from IPython.display import HTML, display
import json

report = PROJECT_ROOT / "reports" / "final_report.pdf"
slides = PROJECT_ROOT / "slides" / "project_walkthrough.pdf"
print("Report exists:", report.exists(), report)
print("Slides exists:", slides.exists(), slides)

meta = json.loads((PROJECT_ROOT / "reports" / "tables" / "project_metadata.json").read_text())
print("\\nBest model:", meta.get("best_model", {}).get("name"))
print("Test ROC-AUC:", round(meta.get("best_model", {}).get("test_roc_auc", float("nan")), 4))
print("Runtime (min):", round(meta.get("runtime_seconds", 0) / 60, 1))

if report.exists():
    display(HTML(f'<a href="{report.as_posix()}" target="_blank">Open the consolidated PDF report</a>'))
"""))

cells.append(nbf.v4.new_markdown_cell("""## 7. Work distribution

Before submitting, edit `config/team.json` with the real team names, phase ownership and commit evidence, then
regenerate the report:

```python
from src.config import Config
from src.report_builder import build_report, build_slides, update_readme
c = Config()
build_report(c); build_slides(c); update_readme(c)
```

The report's Work Distribution page is rendered directly from that file.

## 8. Notes and troubleshooting

- The raw CSVs are git-ignored; never commit them.
- If Parquet support is blocked by an application-control policy, the cleaner automatically writes compressed CSV.
- Use `--no-shap` if SHAP cannot be installed; the rest of the report still runs.
- LightGBM on Linux needs `libgomp1`; on Windows install the Visual C++ Redistributable.
- All results use seed 42. Re-running the pipeline should reproduce the same leaderboard up to library-level
  nondeterminism.
"""))

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
    "colab": {"provenance": [], "toc_visible": True},
})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, str(OUT))
print("Wrote", OUT)
