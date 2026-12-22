"""
Utility test: how well does a model trained on released data predict income
for people it has never seen?

The held-out people are never suppressed, so every release is scored on the
same test set. Their age and country are generalised only to match the format
the model was trained on.
"""

from typing import Dict

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "income"
POSITIVE = ">50K"


def to_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn an age bin such as "30-39" into its midpoint, so the model has the
    same shape on raw and generalised data. Missing categories become a value.
    """
    X = df.drop(columns=TARGET)
    if not is_numeric_dtype(X["age"]):
        bounds = X["age"].astype(str).str.split("-", expand=True).astype(float)
        X["age"] = bounds.mean(axis=1)
    text = X.columns[[not is_numeric_dtype(t) for t in X.dtypes]]
    X[text] = X[text].astype(object).where(X[text].notna(), "Missing")
    return X


def _models(X: pd.DataFrame) -> Dict[str, object]:
    numeric = [c for c in X if is_numeric_dtype(X[c])]
    text = [c for c in X if c not in numeric]
    ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return {
        "logistic": make_pipeline(
            make_column_transformer(
                (StandardScaler(), numeric),
                (OneHotEncoder(handle_unknown="ignore"), text),
            ),
            LogisticRegression(max_iter=1000),
        ),
        "boosting": make_pipeline(
            make_column_transformer((ordinal, text), remainder="passthrough"),
            HistGradientBoostingClassifier(random_state=0),
        ),
    }


def score_release(
    train: pd.DataFrame, test: pd.DataFrame, subgroup: pd.Series
) -> Dict[str, float]:
    """
    Accuracy and ROC AUC for both models, plus always guessing <=50K.

    subgroup marks test people to score separately as well.
    """
    X, y = to_features(train), train[TARGET] == POSITIVE
    X_test, y_test = to_features(test), test[TARGET] == POSITIVE

    out = {"baseline_accuracy": float(1 - np.mean(y_test))}
    for name, model in _models(X).items():
        p = model.fit(X, y).predict_proba(X_test)[:, 1]
        out[f"{name}_accuracy"] = accuracy_score(y_test, p >= 0.5)
        out[f"{name}_auc"] = roc_auc_score(y_test, p)
        out[f"{name}_auc_subgroup"] = roc_auc_score(y_test[subgroup], p[subgroup])
    return out
