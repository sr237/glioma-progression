"""Fold-local preprocessing for the approved clinical predictor columns."""

from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def clinical_frame(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Select only the approved clinical predictors; labels are never inputs."""
    columns = list(cfg["numeric_cols"]) + list(cfg["categorical_cols"])
    missing = [col for col in columns if col not in df]
    if missing:
        raise KeyError(f"Missing approved clinical predictor columns: {missing}")
    x = df.loc[:, columns].copy()
    for col in cfg["numeric_cols"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    for col in cfg["categorical_cols"]:
        x[col] = x[col].where(x[col].notna(), np.nan).astype("object")
    return x


def make_encoder(cfg: dict) -> ColumnTransformer:
    """Create a new encoder. Call fit on training patients in each fold only."""
    numeric = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="missing"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    return ColumnTransformer(
        [("numeric", numeric, cfg["numeric_cols"]),
         ("categorical", categorical, cfg["categorical_cols"])],
        remainder="drop",
        verbose_feature_names_out=False,
    )
