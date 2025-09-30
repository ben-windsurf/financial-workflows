from __future__ import annotations
import pandas as pd
import numpy as np
import re
from dataclasses import dataclass

@dataclass
class CleaningOptions:
    drop_duplicates: bool = True
    impute_strategy: str = "median"
    outlier_z_thresh: float = 5.0
    normalize_columns: bool = True
    lower_snake_case: bool = True

def normalize_column_names(cols):
    def to_snake(s: str) -> str:
        s = re.sub(r"[^0-9a-zA-Z_]+", "_", s.strip())
        s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
        return s.lower()
    return [to_snake(c) for c in cols]

def impute_missing(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    num_cols = df.select_dtypes(include=[np.number]).columns
    if strategy == "median":
        df[num_cols] = df[num_cols].fillna(df[num_cols].median(numeric_only=True))
    elif strategy == "mean":
        df[num_cols] = df[num_cols].fillna(df[num_cols].mean(numeric_only=True))
    else:
        raise ValueError("Unsupported impute strategy: {strategy}")
    return df

def remove_outliers_zscore(df: pd.DataFrame, z_thresh: float = 5.0) -> pd.DataFrame:
    num = df.select_dtypes(include=[np.number])
    z = (num - num.mean(numeric_only=True)) / num.std(ddof=0, numeric_only=True)
    mask = (z.abs() > z_thresh).any(axis=1)
    return df.loc[~mask].reset_index(drop=True)

def clean(df: pd.DataFrame, options: CleaningOptions) -> pd.DataFrame:
    out = df.copy()
    if options.normalize_columns:
        out.columns = normalize_column_names(out.columns)
    if options.drop_duplicates:
        out = out.drop_duplicates().reset_index(drop=True)
    out = impute_missing(out, strategy=options.impute_strategy)
    if options.outlier_z_thresh is not None and options.outlier_z_thresh > 0:
        out = remove_outliers_zscore(out, z_thresh=options.outlier_z_thresh)
    return out
