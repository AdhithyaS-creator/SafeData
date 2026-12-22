"""
Utility test: how well does a model trained on released data predict income
for people it has never seen?

The held-out people are never suppressed, so every release is scored on the
same test set. Their values are generalised only to match the format the model
was trained on.
"""

from typing import Dict

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from safedata.core.mondrian import MISSING, SEPARATOR

TARGET = "income"
POSITIVE = ">50K"
NUMERIC = ["age", "hours-per-week", "capital-gain", "capital-loss"]


def to_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn any release into numbers the same way, so only the data differs.

    A range such as "30-39" becomes its midpoint. A category becomes 0/1
    columns, and a list such as "Bachelors | Masters" shares the 1 equally.
    """
    parts = []
    for col in df.columns.drop(TARGET):
        values = df[col]
        if col in NUMERIC:
            if not is_numeric_dtype(values):
                bounds = values.astype(str).str.split("-", expand=True).astype(float)
                values = bounds.mean(axis=1)
            parts.append(values.astype(float).rename(col))
            continue
        text = values.astype(object).where(values.notna(), MISSING)
        distinct = pd.Series(text.unique())
        shares = distinct.str.get_dummies(SEPARATOR).astype(float)
        shares = shares.div(shares.sum(axis=1), axis=0).set_axis(distinct)
        parts.append(shares.loc[text].set_axis(df.index).add_prefix(f"{col}="))
    return pd.concat(parts, axis=1)


def _models() -> Dict[str, object]:
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "boosting": HistGradientBoostingClassifier(random_state=0),
    }


def score_release(
    train: pd.DataFrame, test: pd.DataFrame, subgroup: pd.Series
) -> Dict[str, float]:
    """
    Accuracy and ROC AUC for both models, plus always guessing <=50K.

    subgroup marks test people to score separately as well.
    """
    X, y = to_features(train), train[TARGET] == POSITIVE
    X_test = to_features(test).reindex(columns=X.columns, fill_value=0.0)
    y_test = test[TARGET] == POSITIVE

    out = {"baseline_accuracy": float(1 - np.mean(y_test))}
    for name, model in _models().items():
        p = model.fit(X, y).predict_proba(X_test)[:, 1]
        out[f"{name}_accuracy"] = accuracy_score(y_test, p >= 0.5)
        out[f"{name}_auc"] = roc_auc_score(y_test, p)
        out[f"{name}_auc_subgroup"] = roc_auc_score(y_test[subgroup], p[subgroup])
    return out
