"""
Mondrian k-anonymity (LeFevre, DeWitt, Ramakrishnan, 2006).

Start with everyone in one group and keep splitting it in two, on the column
that is still the most spread out, as long as both halves keep at least k
people. Each final group is published as the range of values it covers.

Common people end up in tight ranges and rare people in wide ones, instead of
being deleted.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

SEPARATOR = " | "
MISSING = "Missing"
TOLERANCE = 1e-9  # so rounding does not refuse a split that lands exactly on t

# Splitting cuts an ordered list in two, so similar values should sit together.
ORDER = {
    "education": [
        "Preschool", "1st-4th", "5th-6th", "7th-8th", "9th", "10th", "11th", "12th",
        "HS-grad", "Some-college", "Assoc-voc", "Assoc-acdm", "Bachelors", "Masters",
        "Prof-school", "Doctorate",
    ],
    "marital-status": [
        "Married-civ-spouse", "Married-AF-spouse", "Married-spouse-absent",
        "Separated", "Divorced", "Widowed", "Never-married",
    ],
    "occupation": [
        "Exec-managerial", "Prof-specialty", "Tech-support", "Sales", "Adm-clerical",
        "Protective-serv", "Armed-Forces", "Craft-repair", "Transport-moving",
        "Machine-op-inspct", "Handlers-cleaners", "Farming-fishing", "Other-service",
        "Priv-house-serv",
    ],
    "native-country": [
        "United-States", "Outlying-US(Guam-USVI-etc)", "Puerto-Rico", "Canada",
        "England", "Scotland", "Ireland", "France", "Holand-Netherlands", "Germany",
        "Italy", "Portugal", "Greece", "Yugoslavia", "Hungary", "Poland",
        "Mexico", "Guatemala", "El-Salvador", "Honduras", "Nicaragua",
        "Cuba", "Dominican-Republic", "Haiti", "Jamaica", "Trinadad&Tobago",
        "Columbia", "Ecuador", "Peru",
        "Philippines", "Vietnam", "Cambodia", "Laos", "Thailand",
        "China", "Hong", "Taiwan", "Japan", "South", "India", "Iran",
    ],
}


def distance_from_everyone(group: np.ndarray, everyone: np.ndarray) -> float:
    """
    Total variation distance between a group's sensitive values and everyone's.

    group holds one value code per person; everyone holds the overall share of
    each code. 0 means the same mix of values, 1 means nothing in common.
    """
    shares = np.bincount(group, minlength=len(everyone)) / len(group)
    return float(0.5 * np.abs(shares - everyone).sum())


class Mondrian:
    """
    Fit on the people to publish, then call release() for the anonymised table.

    With a sensitive column and L > 1, a split is also refused if either half
    would hold fewer than L distinct sensitive values, so the release is
    l-diverse without deleting anyone.

    With t set, a split is also refused if the sensitive values in either half
    are further than t from those of everyone fitted (t-closeness, treating all
    values as equally different from each other).
    """

    def __init__(
        self,
        qids: List[str],
        k: int,
        sensitive: Optional[str] = None,
        L: int = 1,
        t: Optional[float] = None,
    ) -> None:
        self.qids = qids
        self.k = k
        self.sensitive = sensitive
        self.L = L
        self.t = t

    def fit(self, df: pd.DataFrame) -> "Mondrian":
        if len(df) < self.k:
            raise ValueError(f"Cannot make {len(df)} records {self.k}-anonymous.")
        if self.sensitive and df[self.sensitive].nunique() < self.L:
            raise ValueError(f"'{self.sensitive}' has fewer than L={self.L} values.")
        if self.t is not None:
            if not self.sensitive:
                raise ValueError("t-closeness needs a sensitive column.")
            if not 0 <= self.t <= 1:
                raise ValueError(f"t must be between 0 and 1, not {self.t}.")
            if df[self.sensitive].isna().any():
                raise ValueError(f"'{self.sensitive}' has missing values, so t cannot be used.")

        self._levels: Dict[str, List[str]] = {}
        for col in self.qids:
            if is_numeric_dtype(df[col]):
                if df[col].isna().any():
                    raise ValueError(f"Numeric QID '{col}' has missing values.")
                continue
            values = set(df[col].dropna())
            known = [v for v in ORDER.get(col, []) if v in values]
            self._levels[col] = known + sorted(values - set(known)) + [MISSING]

        self._df = df
        self._sensitive = (
            pd.factorize(df[self.sensitive])[0] if self.sensitive else None
        )
        if self.t is not None:
            self._everyone = np.bincount(self._sensitive) / len(df)
        codes = self._encode(df)
        self._spread = [self._width(codes[:, j], j) or 1 for j in range(codes.shape[1])]
        self._cuts: List[Tuple] = []  # (column, threshold, left, right) or (group,)
        self._labels: List[List[str]] = []
        self._group = np.empty(len(df), dtype=int)
        self._split(codes, np.arange(len(df)))
        return self

    def release(self) -> pd.DataFrame:
        """The fitted people, with every QID replaced by its group's range."""
        return self._publish(self._df, self._group)

    def generalise(self, df: pd.DataFrame) -> pd.DataFrame:
        """Put other people into the same groups, to match the release's format."""
        codes = self._encode(df)
        group = np.empty(len(df), dtype=int)
        stack = [(0, np.arange(len(df)))]
        while stack:
            node, idx = stack.pop()
            cut = self._cuts[node]
            if len(cut) == 1:
                group[idx] = cut[0]
                continue
            col, threshold, left, right = cut
            low = codes[idx, col] <= threshold
            stack += [(left, idx[low]), (right, idx[~low])]
        return self._publish(df, group)

    def _encode(self, df: pd.DataFrame) -> np.ndarray:
        out = []
        for col in self.qids:
            if col in self._levels:
                levels = self._levels[col]
                text = df[col].astype(object).where(df[col].notna(), MISSING)
                # A value never seen in fitting is treated as missing.
                code = pd.Categorical(text, categories=levels).codes
                out.append(np.where(code < 0, len(levels) - 1, code))
            else:
                out.append(df[col].to_numpy())
        return np.column_stack(out)

    def _width(self, values: np.ndarray, col: int) -> float:
        if self.qids[col] in self._levels:
            return len(np.unique(values)) - 1
        return values.max() - values.min()

    def _best_cut(self, values: np.ndarray, idx: np.ndarray) -> Optional[float]:
        """The allowed cut that leaves the two halves closest in size."""
        points, counts = np.unique(values, return_counts=True)
        left = np.cumsum(counts)[:-1]
        smaller = np.minimum(left, len(values) - left)
        for i in np.argsort(-smaller, kind="stable"):
            if smaller[i] < self.k:
                return None
            if self._sensitive is None or self._allowed(values <= points[i], idx):
                return points[i]
        return None

    def _allowed(self, low: np.ndarray, idx: np.ndarray) -> bool:
        """Whether both halves of a split are l-diverse and, if t is set, t-close."""
        s = self._sensitive[idx]
        halves = (s[low], s[~low])
        if any(len(np.unique(p[p >= 0])) < self.L for p in halves):
            return False
        return self.t is None or all(
            distance_from_everyone(p, self._everyone) <= self.t + TOLERANCE for p in halves
        )

    def _split(self, codes: np.ndarray, everyone: np.ndarray) -> None:
        self._cuts.append(())
        stack = [(0, everyone)]
        while stack:
            node, idx = stack.pop()
            sub = codes[idx]
            width = [self._width(sub[:, j], j) / s for j, s in enumerate(self._spread)]
            for col in np.argsort(-np.array(width), kind="stable"):
                cut = self._best_cut(sub[:, col], idx) if width[col] > 0 else None
                if cut is not None:
                    low = sub[:, col] <= cut
                    left = len(self._cuts)
                    self._cuts += [(), ()]
                    self._cuts[node] = (col, cut, left, left + 1)
                    stack += [(left, idx[low]), (left + 1, idx[~low])]
                    break
            else:
                self._cuts[node] = (len(self._labels),)
                self._group[idx] = len(self._labels)
                self._labels.append([self._label(sub[:, j], j) for j in range(sub.shape[1])])

    def _label(self, values: np.ndarray, col: int) -> str:
        name = self.qids[col]
        if name in self._levels:
            return SEPARATOR.join(self._levels[name][c] for c in np.unique(values))
        low, high = values.min(), values.max()
        return f"{low}" if low == high else f"{low}-{high}"

    def _publish(self, df: pd.DataFrame, group: np.ndarray) -> pd.DataFrame:
        out = df.copy()
        labels = np.array(self._labels, dtype=object)
        for j, col in enumerate(self.qids):
            out[col] = labels[group, j]
        return out
