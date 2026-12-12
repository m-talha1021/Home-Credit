#!/usr/bin/env bash
# One-command runner for the Home Credit project (Linux / macOS).
#
# Usage:
#   bash scripts/run_all.sh --data-dir /path/to/csvs
#   bash scripts/run_all.sh --fast
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "== Home Credit pipeline =="
echo "Project root: $ROOT"

if [[ "${SKIP_INSTALL:-0}" != "1" ]]; then
  echo "Installing pinned dependencies..."
  python3 -m pip install --disable-pip-version-check -r requirements.txt
fi

python3 -m src.run_pipeline "$@"
echo
echo "Done. Open reports/final_report.pdf and slides/project_walkthrough.pdf"
