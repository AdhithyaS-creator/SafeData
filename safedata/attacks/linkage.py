"""
Linkage attack: match a released dataset against an identified outside list.

The attacker holds a register (think voter roll) with exact values for people
they can name. The register is simulated from the same source data, because no
real identified list exists for UCI Adult. That gives ground truth: the
DataFrame index is the person, and it is used only to score the attack, never
to match.

Only part of the population is released, so some people in the register are not
in the release at all and a single match can still be the wrong person.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from safedata.core.mondrian import SEPARATOR


def split_population(
    df: pd.DataFrame, release_frac: float = 0.7, seed: int = 0
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (people to release, register covering everyone)."""
    if not df.index.is_unique:
        raise ValueError("The index identifies people, so it must be unique.")
    return df.sample(frac=release_frac, random_state=seed), df


def linkage_attack(
    release: pd.DataFrame,
    register: pd.DataFrame,
    known: List[str],
    n_published: int,
) -> Dict[str, float]:
    """
    Match every person in the register to the release on the `known` columns.

    The register must be at the same level of detail as the release. An
    attacker can do this, since the released values show the bins.

    n_published is the number of people before suppression, so that rates for
    different k share one denominator.

    People whose known values are missing cannot be matched. They count as
    not re-identified.

    Returns:
      - singled_out: people in the register with exactly one match
      - correct: singled-out people whose match really is them
      - precision: correct / singled_out
      - reid_rate: correct / n_published
      - expected_rate: chance of success when picking at random among the
        matches, averaged over everyone published
    """
    # Compare as text: age bins from two tables are different categoricals.
    rel = release[known].dropna().astype(str)
    reg = register[known].dropna().astype(str)

    matches = rel.groupby(known).size().rename("matches")
    reg = reg.join(matches, on=known)
    reg["matches"] = reg["matches"].fillna(0)
    return _score(reg["matches"].to_numpy(), reg.index.isin(rel.index), n_published)


def _score(
    matches: np.ndarray, in_release: np.ndarray, n_published: int
) -> Dict[str, float]:
    single = matches == 1
    singled_out = int(single.sum())
    correct = int((single & in_release).sum())
    return {
        "singled_out": singled_out,
        "correct": correct,
        "precision": correct / singled_out if singled_out else float("nan"),
        "reid_rate": correct / n_published,
        "expected_rate": float((1 / matches[in_release]).sum()) / n_published,
    }


def _covers(published: str, values: pd.Series) -> np.ndarray:
    """Which exact values fall inside a published range or list of values."""
    if is_numeric_dtype(values):
        low, _, high = published.partition("-")
        return values.between(float(low), float(high or low)).to_numpy()
    return values.isin(published.split(SEPARATOR)).to_numpy()


def range_linkage_attack(
    release: pd.DataFrame,
    register: pd.DataFrame,
    known: List[str],
    qids: List[str],
    n_published: int,
) -> Dict[str, float]:
    """
    linkage_attack for a Mondrian release, where QIDs are ranges ("21-25") or
    lists ("Bachelors | Masters").

    The register holds exact values. A person matches every record whose ranges
    contain all their known values and whose other known columns are equal.
    Only the published text is used, never Mondrian's internal state.
    """
    ranged = [c for c in known if c in qids]
    exact = [c for c in known if c not in qids]
    reg = register[known].dropna()
    rel = release.dropna(subset=exact)

    cache: Dict[Tuple[str, str], np.ndarray] = {}
    people, box = [], []
    boxes = rel.groupby(ranged, sort=False)
    for number, key in enumerate(boxes.size().index):
        idx = None
        for col, text in zip(ranged, key if isinstance(key, tuple) else (key,)):
            if (col, text) not in cache:
                cache[col, text] = _covers(text, reg[col])
            mask = cache[col, text]
            idx = np.flatnonzero(mask) if idx is None else idx[mask[idx]]
        people.append(idx)
        box.append(np.full(len(idx), number))

    pairs = reg[exact].iloc[np.concatenate(people)].copy()
    pairs["_person"] = np.concatenate(people)
    pairs["_box"] = np.concatenate(box)
    counts = rel[exact].assign(_box=boxes.ngroup()).groupby(["_box"] + exact).size()
    pairs = pairs.merge(counts.rename("_n").reset_index(), on=["_box"] + exact)
    matches = np.bincount(pairs["_person"], weights=pairs["_n"], minlength=len(reg))

    return _score(matches, reg.index.isin(rel.index), n_published)


def row_order_attack(release: pd.DataFrame, source: pd.DataFrame) -> float:
    """
    Guess that row i of the release is person i of the source list.

    source holds the people meant for release, in their original order. Returns
    the share of them matched correctly. People with no row at their position,
    because the release is shorter, count as not matched.

    The release's index must still say who each record is. It is used only to
    score the guesses, never to make them. Do not pass a table whose index has
    been reset: its row numbers would look like perfect guesses.

    This is the simplest version of the attack. One deleted person shifts every
    later row, so a low score does not show that the order is hidden.
    """
    if not source.index.is_unique:
        raise ValueError("The index identifies people, so it must be unique.")
    n = min(len(release), len(source))
    guesses = source.index[:n].to_numpy()
    truth = release.index[:n].to_numpy()
    return float((guesses == truth).sum()) / len(source)
