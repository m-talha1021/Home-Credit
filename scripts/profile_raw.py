"""Quick profiling of the raw Home Credit application files.

Run:  python scripts/profile_raw.py
Outputs a compact report to stdout and CSVs under reports/tables/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "required data" / "home-credit-default-risk" / "home-credit-default-risk"
OUT = ROOT / "reports" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    train = pd.read_csv(DATA_DIR / "application_train.csv")
    test = pd.read_csv(DATA_DIR / "application_test.csv")
    print("train", train.shape, "test", test.shape)
    print("target rate", round(train["TARGET"].mean(), 5), train["TARGET"].value_counts().to_dict())

    miss = (
        train.isna()
        .mean()
        .mul(100)
        .sort_values(ascending=False)
        .rename("pct_missing")
        .to_frame()
    )
    miss["n_missing"] = train.isna().sum()
    miss.to_csv(OUT / "raw_missingness.csv")

    print("\nMissingness buckets:")
    bins = [0, 0.001, 1, 5, 10, 20, 40, 50, 60, 80, 101]
    print(pd.cut(miss["pct_missing"], bins=bins, right=False).value_counts().sort_index())

    print("\nColumns > 40% missing:")
    print(miss[miss.pct_missing > 40].to_string())

    nunique = train.nunique(dropna=False).sort_values()
    const = nunique[nunique <= 1]
    print("\nConstant columns:", const.to_dict())

    print("\nCategorical cardinality:")
    cats = train.select_dtypes("object").columns
    for c in cats:
        print(f"  {c}: {train[c].nunique()} -> {train[c].value_counts(dropna=False).head(12).to_dict()}")

    print("\nRare category counts:")
    for c in cats:
        vc = train[c].value_counts(dropna=False)
        print(f"  {c}: XNA={vc.get('XNA', 0)}, Unknown={vc.get('Unknown', 0)}")

    # Sentinel / negative day columns
    print("\nDAYS_EMPLOYED sentinel:", int((train["DAYS_EMPLOYED"] == 365243).sum()))
    for c in ["DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_ID_PUBLISH", "DAYS_REGISTRATION", "DAYS_LAST_PHONE_CHANGE"]:
        s = train[c]
        print(f"  {c}: min={s.min()}, max={s.max()}, mean={s.mean():.1f}")

    # Target missingness gaps
    gaps = []
    y = train["TARGET"]
    for c in train.columns:
        if c == "TARGET":
            continue
        m = train[c].isna()
        if m.any():
            gap = y[m].mean() - y[~m].mean()
            gaps.append((c, round(100 * m.mean(), 2), round(100 * gap, 2)))
    gaps.sort(key=lambda t: abs(t[2]), reverse=True)
    print("\nLargest missingness-TARGET gaps (pp):", gaps[:15])

    # Income / credit outlier stats
    for c in ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]:
        q = train[c].quantile([0.001, 0.01, 0.5, 0.99, 0.999, 1.0])
        print(f"\n{c}:\n{q.to_string()}")

    # save quick dtypes
    pd.DataFrame({"dtype": train.dtypes.astype(str)}).to_csv(OUT / "raw_dtypes.csv")
    print("\nDone.")


if __name__ == "__main__":
    sys.exit(main())
