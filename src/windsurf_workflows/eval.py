from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Dict
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.linear_model import LinearRegression, LogisticRegression

@dataclass
class EvalResult:
    task: str
    metrics: Dict[str, float]
    feature_importance: Optional[Dict[str, float]]
    y_true: np.ndarray
    y_pred: np.ndarray
    y_proba: Optional[np.ndarray] = None

def train_evaluate(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Optional[List[str]] = None,
    task: str = "regression",
    test_size: float = 0.2,
    random_state: int = 42,
    classification_threshold: float = 0.0
) -> EvalResult:
    if feature_cols is None:
        feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target_col]

    X = df[feature_cols].fillna(0.0).values
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True
    )

    if task == "regression":
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = {
            "r2": float(r2_score(y_test, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "mae": float(mean_absolute_error(y_test, y_pred)),
        }
        fi = {name: float(coef) for name, coef in zip(feature_cols, model.coef_)}
        return EvalResult(task=task, metrics=metrics, feature_importance=fi, y_true=y_test, y_pred=y_pred)
    elif task == "classification":
        y_bin = (y > classification_threshold).astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_bin, test_size=test_size, random_state=random_state, shuffle=True
        )
        model = LogisticRegression(max_iter=200)
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_test)[:,1]
        y_pred = (y_proba >= 0.5).astype(int)
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_proba)),
        }
        return EvalResult(task=task, metrics=metrics, feature_importance=None, y_true=y_test, y_pred=y_pred, y_proba=y_proba)
    else:
        raise ValueError("Unsupported task: {task}")
