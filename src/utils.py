"""Small shared helpers: logging, timing, serialisation, plotting style."""
from __future__ import annotations

import json
import logging
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")  # headless-safe on lab servers and Colab
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOGGER_NAME = "home_credit"


def configure_logging(log_file: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:  # already configured (notebooks re-import modules)
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


LOG = logging.getLogger(LOGGER_NAME)


@contextmanager
def timer(label: str):
    start = time.perf_counter()
    LOG.info("%s ...", label)
    try:
        yield
    finally:
        LOG.info("%s done in %.1f s", label, time.perf_counter() - start)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)
    LOG.info("Wrote %s", path)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_table(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8-sig")
    LOG.info("Wrote %s (%d rows)", path, len(df))


def set_plot_style() -> None:
    """Consistent, readable figures for the report."""
    try:
        import seaborn as sns

        sns.set_theme(style="whitegrid", context="notebook")
        sns.set_palette("deep")
    except Exception:  # pragma: no cover - seaborn optional
        plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.autolayout": False,
    })


def save_fig(fig: plt.Figure, path: Path, tight: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOG.info("Figure -> %s", path.name)


def safe_feature_names(names: Iterable[str]) -> list[str]:
    """LightGBM rejects JSON-special characters in feature names."""
    out = []
    for name in names:
        clean = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name)).strip("_")
        out.append(clean or "feature")
    return out


def pct(x: float, digits: int = 2) -> str:
    return f"{100.0 * x:.{digits}f}%"


def human_int(x: float | int) -> str:
    return f"{int(round(x)):,}"


def markdown_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    """Render a small DataFrame as a GitHub-flavoured markdown table."""
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return floatfmt.format(v)
        return str(v)

    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |"]
    lines.append("| " + " | ".join("---" for _ in cols) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def ensure_utf8_stdout() -> None:
    """Windows consoles default to cp1252; avoid UnicodeEncodeError in logs."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
