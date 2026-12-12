"""Data loading, shape validation and the anti-leakage split."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    DICTIONARY_FILE,
    EXPECTED_TEST_SHAPE,
    EXPECTED_TRAIN_SHAPE,
    TEST_FILE,
    TRAIN_FILE,
    Config,
)
from .utils import LOG, human_int, save_json, save_table, timer


@dataclass
class RawData:
    train: pd.DataFrame
    test: pd.DataFrame
    dictionary: pd.DataFrame


def validate_shapes(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Confirm the shape contract from the project brief and log any drift."""
    report = {
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "expected_train_shape": list(EXPECTED_TRAIN_SHAPE),
        "expected_test_shape": list(EXPECTED_TEST_SHAPE),
        "train_shape_matches": list(train.shape) == list(EXPECTED_TRAIN_SHAPE),
        "test_shape_matches": list(test.shape) == list(EXPECTED_TEST_SHAPE),
        "train_columns": len(train.columns),
        "test_columns": len(test.columns),
    }
    if report["train_shape_matches"] and report["test_shape_matches"]:
        LOG.info("Shape check OK: train=%s, test=%s", train.shape, test.shape)
    else:
        LOG.warning(
            "Shape drift detected: train=%s (expected %s), test=%s (expected %s)",
            train.shape, EXPECTED_TRAIN_SHAPE, test.shape, EXPECTED_TEST_SHAPE,
        )
    return report


def load_raw_data(config: Config, use_dictionary: bool = True) -> RawData:
    data_dir = config.resolve_data_dir()
    LOG.info("Reading data from %s", data_dir)

    with timer("Load application_train.csv"):
        train = pd.read_csv(data_dir / TRAIN_FILE, low_memory=False)
    with timer("Load application_test.csv"):
        test = pd.read_csv(data_dir / TEST_FILE, low_memory=False)

    if "TARGET" not in train.columns:
        raise ValueError("application_train.csv must contain the TARGET column.")
    if "TARGET" in test.columns:
        LOG.warning("application_test.csv unexpectedly contains TARGET; dropping it.")
        test = test.drop(columns=["TARGET"])

    dictionary = pd.DataFrame()
    if use_dictionary and (data_dir / DICTIONARY_FILE).exists():
        dictionary = pd.read_csv(data_dir / DICTIONARY_FILE, encoding="latin-1")
        dictionary = dictionary.rename(columns={"Unnamed: 0": "id"})
        dictionary = dictionary[dictionary["Table"].str.contains("application", na=False)]
        LOG.info("Loaded data dictionary with %d application-variable rows", len(dictionary))

    return RawData(train=train, test=test, dictionary=dictionary)


def maybe_subsample(train: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Stratified row cap used by --fast and by quick smoke tests."""
    if config.max_rows is None or config.max_rows >= len(train):
        return train
    sampled, _ = train_test_split(
        train,
        train_size=config.max_rows,
        stratify=train["TARGET"],
        random_state=config.seed,
    )
    LOG.info("Subsampled %s rows to %s (stratified)", human_int(len(train)), human_int(len(sampled)))
    return sampled.sort_index()


def make_splits(train: pd.DataFrame, config: Config) -> dict[str, pd.DataFrame]:
    """Stratified 70/15/15 train / validation / test split on raw columns.

    The split happens **before** any imputation, encoding, scaling, resampling or
    feature selection.  All later artefacts are fitted on ``train`` only.
    """
    train = maybe_subsample(train, config)
    y = train["TARGET"]

    holdout_size = config.test_size + config.val_size
    train_df, holdout_df = train_test_split(
        train,
        test_size=holdout_size,
        stratify=y,
        random_state=config.seed,
    )
    relative_test = config.test_size / holdout_size
    val_df, test_df = train_test_split(
        holdout_df,
        test_size=relative_test,
        stratify=holdout_df["TARGET"],
        random_state=config.seed + 1,
    )

    train_df = train_df.sort_index()
    val_df = val_df.sort_index()
    test_df = test_df.sort_index()

    summary = {
        "split_policy": "stratified train/validation/test split on raw data before any fitted preprocessing",
        "seed": config.seed,
        "train": {
            "rows": int(len(train_df)), "default_rate": float(train_df["TARGET"].mean()),
            "positives": int(train_df["TARGET"].sum()),
        },
        "validation": {
            "rows": int(len(val_df)), "default_rate": float(val_df["TARGET"].mean()),
            "positives": int(val_df["TARGET"].sum()),
        },
        "test": {
            "rows": int(len(test_df)), "default_rate": float(test_df["TARGET"].mean()),
            "positives": int(test_df["TARGET"].sum()),
        },
        "total": int(len(train_df) + len(val_df) + len(test_df)),
    }
    save_json(summary, config.tab("split_summary.json"))
    save_table(
        pd.DataFrame([
            {"split": k, **{kk: vv for kk, vv in v.items()}}
            for k, v in summary.items() if k in ("train", "validation", "test")
        ]),
        config.tab("split_summary.csv"),
    )
    LOG.info(
        "Split sizes -> train %s | val %s | test %s",
        human_int(len(train_df)), human_int(len(val_df)), human_int(len(test_df)),
    )

    # Keep the untouched labelled holdout for the optional submission model.
    return {"train": train_df, "val": val_df, "test": test_df}
