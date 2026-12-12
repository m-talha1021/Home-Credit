"""Phase 3 — leak-free preprocessing with a scikit-learn ColumnTransformer.

Encoding policy
---------------
* low-cardinality categoricals  -> most-frequent imputation + one-hot encoding
* OCCUPATION_TYPE               -> frequency encoding
* ORGANIZATION_TYPE (>20 levels)-> smoothed, cross-fitted target encoding
* numeric                       -> median imputation (+ winsorising and RobustScaler
                                   for linear models)

All transformers are fitted inside the training fold / training split only.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, TargetEncoder

from .config import Config
from .features import FeatureSpec
from .utils import LOG, safe_feature_names, save_json


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category with its training-set relative frequency.

    Unseen categories map to 0.  Missing values are treated as a category so
    that non-response keeps its own frequency instead of being imputed away.
    """

    def __init__(self, columns: list[str] | None = None, missing_token: str = "__MISSING__"):
        self.columns = columns
        self.missing_token = missing_token

    def fit(self, X: pd.DataFrame, y=None):
        frame = self._frame(X)
        self.columns_ = list(self.columns) if self.columns is not None else list(frame.columns)
        self.maps_: dict[str, dict[str, float]] = {}
        for col in self.columns_:
            values = frame[col].fillna(self.missing_token)
            self.maps_[col] = values.value_counts(normalize=True).to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        frame = self._frame(X)
        encoded = np.zeros((len(frame), len(self.columns_)), dtype=float)
        for j, col in enumerate(self.columns_):
            values = frame[col].fillna(self.missing_token)
            encoded[:, j] = values.map(self.maps_[col]).fillna(0.0).to_numpy(dtype=float)
        return encoded

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        cols = getattr(self, "columns_", self.columns or [])
        return np.asarray([f"FREQ_{c}" for c in cols], dtype=object)

    def _frame(self, X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        cols = self.columns
        if cols is None:
            raise ValueError("FrequencyEncoder needs a DataFrame or explicit columns.")
        return pd.DataFrame(X, columns=cols)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip numeric columns at training-set quantiles (outlier control)."""

    def __init__(self, lower: float = 0.001, upper: float = 0.999):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        with np.errstate(all="ignore"):
            self.lower_ = np.nanquantile(arr, self.lower, axis=0)
            self.upper_ = np.nanquantile(arr, self.upper, axis=0)
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)


def build_preprocessor(
    spec: FeatureSpec,
    config: Config,
    *,
    scale: bool = True,
    winsorize: bool = True,
) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if winsorize:
        numeric_steps.append(("winsorizer", Winsorizer(config.winsor_low, config.winsor_high)))
    if scale:
        numeric_steps.append(("scaler", RobustScaler()))

    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", Pipeline(numeric_steps), spec.numeric),
    ]

    if spec.categorical_low:
        transformers.append((
            "cat_low",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.005,
                                         sparse_output=False, dtype=np.float32)),
            ]),
            spec.categorical_low,
        ))

    if spec.categorical_freq:
        transformers.append((
            "cat_freq",
            FrequencyEncoder(columns=spec.categorical_freq),
            spec.categorical_freq,
        ))

    if spec.categorical_target:
        transformers.append((
            "cat_target",
            TargetEncoder(
                cv=5,
                smooth="auto",
                target_type="binary",
                shuffle=True,
                random_state=config.seed,
            ),
            spec.categorical_target,
        ))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )
    return preprocessor


def build_pipeline(model: Any, spec: FeatureSpec, config: Config, *,
                   scale: bool = True, winsorize: bool = True) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor(spec, config, scale=scale, winsorize=winsorize)),
        ("model", model),
    ])


def get_xy(df: pd.DataFrame, spec: FeatureSpec) -> tuple[pd.DataFrame, pd.Series | None]:
    cols = spec.numeric + spec.categorical_low + spec.categorical_freq + spec.categorical_target
    X = df[cols].copy()
    y = df["TARGET"] if "TARGET" in df.columns else None
    return X, y


def fit_preprocessor(X: pd.DataFrame, y: pd.Series, spec: FeatureSpec, config: Config, *,
                     scale: bool = True, winsorize: bool = True) -> ColumnTransformer:
    pre = build_preprocessor(spec, config, scale=scale, winsorize=winsorize)
    pre.fit(X, y)
    return pre


def encoded_feature_names(preprocessor: ColumnTransformer) -> tuple[list[str], list[str]]:
    """Return (readable, sanitised) names for downstream models and SHAP."""
    raw = [str(n) for n in preprocessor.get_feature_names_out()]
    clean = safe_feature_names(raw)
    # Preserve uniqueness after sanitisation.
    seen: dict[str, int] = {}
    unique = []
    for name in clean:
        if name in seen:
            seen[name] += 1
            unique.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            unique.append(name)
    return raw, unique


def save_preprocessor_metadata(
    preprocessor: ColumnTransformer, spec: FeatureSpec, config: Config, tag: str
) -> dict[str, Any]:
    raw, clean = encoded_feature_names(preprocessor)
    meta = {
        "tag": tag,
        "n_input_features": len(spec.numeric) + len(spec.categorical_low)
        + len(spec.categorical_freq) + len(spec.categorical_target),
        "n_encoded_features": len(raw),
        "raw_names": raw,
        "clean_names": clean,
        "spec": spec.as_dict(),
        "policy": {
            "numeric": "median imputation + winsorising + RobustScaler (linear) / median imputation (trees)",
            "low_cardinality": "most-frequent imputation + one-hot (min_frequency=0.5%)",
            "frequency_encoded": spec.categorical_freq,
            "target_encoded": spec.categorical_target,
            "target_encoder": "sklearn TargetEncoder, 5-fold cross-fitting, smoothing=auto",
        },
    }
    save_json(meta, config.tab(f"preprocessor_metadata_{tag}.json"))
    LOG.info("Preprocessor %s: %d inputs -> %d encoded features", tag,
             meta["n_input_features"], meta["n_encoded_features"])
    return meta
