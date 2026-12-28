"""
Attribute inference: learn a sensitive value without finding the exact record.

The attacker knows which QID group the target is in and looks at the sensitive
values in that group.

  - Homogeneity attack: everyone in the group shares one value.
  - Background-knowledge attack: the attacker can also rule some values out
    ("she is not a doctor"), which may leave only one.

The last two functions ask about one value, such as a high income: how many of
the people who have it can be picked out, and how sure the attacker can be.
"""

from typing import List

import numpy as np
import pandas as pd


def exposed_share(
    release: pd.DataFrame,
    qids: List[str],
    sensitive: str,
    ruled_out: int = 0,
    confidence: float = 1.0,
) -> float:
    """
    Share of released people whose true sensitive value the attacker can state
    with at least the given confidence.

    ruled_out is how many wrong values the attacker can exclude. This is the
    worst case: the excluded values are the most common wrong ones in the group.

    ruled_out=0 with confidence=1.0 is the homogeneity attack.
    People with a missing sensitive value are left out.
    """
    data = release.dropna(subset=[sensitive])
    if data.empty:
        return 0.0

    group = data.groupby(qids, observed=True, dropna=False).ngroup()
    counts = pd.crosstab(group, data[sensitive]).to_numpy()
    total = counts.sum(axis=1)

    exposed = 0
    for v in range(counts.shape[1]):
        true = counts[:, v]
        wrong = np.sort(np.delete(counts, v, axis=1), axis=1)[:, ::-1]
        remaining = total - wrong[:, :ruled_out].sum(axis=1)
        exposed += true[(true > 0) & (true >= confidence * remaining)].sum()
    return float(exposed / len(data))


def _value_share(release: pd.DataFrame, qids: List[str], sensitive: str, value) -> pd.Series:
    """For each person, the fraction of their whole group that has the value."""
    has_value = release[sensitive] == value
    return has_value.groupby(
        [release[q] for q in qids], observed=True, dropna=False
    ).transform("mean")


def identified_share(
    release: pd.DataFrame,
    qids: List[str],
    sensitive: str,
    value,
    confidence: float,
) -> float:
    """
    Of the released people whose true value is the given one, the share in a
    group where at least the given fraction of people has it.

    Groups count everyone in them, including people with a missing value.
    """
    has_value = release[sensitive] == value
    if not has_value.any():
        return 0.0
    return float((_value_share(release, qids, sensitive, value)[has_value] >= confidence).mean())


def highest_confidence(release: pd.DataFrame, qids: List[str], sensitive: str, value) -> float:
    """The highest fraction of people with the given value in any group."""
    if release.empty:
        return 0.0
    return float(_value_share(release, qids, sensitive, value).max())
