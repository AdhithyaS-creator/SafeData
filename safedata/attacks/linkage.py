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

from safedata.core.mondrian import MISSING, SEPARATOR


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


def _could_be(published: str, value: object) -> bool:
    """Whether a published range or list of values could stand for an exact value."""
    if isinstance(value, str):
        return value in published.split(SEPARATOR)
    low, _, high = published.partition("-")
    return float(low) <= value <= float(high or low)


def _count_matches(
    release: pd.DataFrame, register: pd.DataFrame, ranged: List[str], exact: List[str]
) -> np.ndarray:
    """
    For each person in the register, how many released records could be theirs.

    A record could be theirs if its `ranged` columns contain their values and its
    `exact` columns are equal. Neither table may have missing values in them.
    """
    if not ranged:
        sizes = release.groupby(exact).size().rename("_n")
        return register[exact].join(sizes, on=exact)["_n"].fillna(0).to_numpy()

    # Check each distinct value once, then look the answer up for every person.
    codes = {col: pd.factorize(register[col]) for col in ranged}
    cache: Dict[Tuple[str, str], np.ndarray] = {}
    people, box = [], []
    boxes = release.groupby(ranged, sort=False)
    for number, key in enumerate(boxes.size().index):
        idx = None
        for col, text in zip(ranged, key if isinstance(key, tuple) else (key,)):
            if (col, text) not in cache:
                code, values = codes[col]
                cache[col, text] = np.array([_could_be(text, v) for v in values])[code]
            mask = cache[col, text]
            idx = np.flatnonzero(mask) if idx is None else idx[mask[idx]]
        people.append(idx)
        box.append(np.full(len(idx), number))

    pairs = register[exact].iloc[np.concatenate(people)].copy()
    pairs["_person"] = np.concatenate(people)
    pairs["_box"] = np.concatenate(box)
    counts = release[exact].assign(_box=boxes.ngroup()).groupby(["_box"] + exact).size()
    pairs = pairs.merge(counts.rename("_n").reset_index(), on=["_box"] + exact)
    return np.bincount(pairs["_person"], weights=pairs["_n"], minlength=len(register))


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
    matches = _count_matches(release.dropna(subset=exact), reg, ranged, exact)
    return _score(matches, reg.index.isin(release.index), n_published)


def _with_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Turn missing into a value of its own, as it is when groups are made."""
    text = [c for c in df if df[c].isna().any() or not is_numeric_dtype(df[c])]
    return df.assign(**{c: df[c].astype(object).where(df[c].notna(), MISSING) for c in text})


def match_counts(
    release: pd.DataFrame, register: pd.DataFrame, known: List[str], ranged: List[str]
) -> pd.Series:
    """
    For each person in the register, how many released records could be theirs.

    ranged lists the columns published as ranges or lists; the others must be
    equal, so the register needs the same level of detail there. Unlike the
    attacks above, a missing value is a value that can match, not a reason to
    skip the person.

    Every published group is compared with the person's own values. Comparing
    published text between records would miss groups that overlap.
    """
    counts = _count_matches(
        _with_missing(release[known]),
        _with_missing(register[known]),
        [c for c in known if c in ranged],
        [c for c in known if c not in ranged],
    )
    return pd.Series(counts, index=register.index).astype(int)


def singled_out_share(
    release: pd.DataFrame, register: pd.DataFrame, known: List[str], ranged: List[str]
) -> float:
    """
    The share of the register with exactly one match that really is them.

    A released person always matches their own record, so a single match is
    theirs. The index is used only for this check.
    """
    single = match_counts(release, register, known, ranged) == 1
    return float((single & register.index.isin(release.index)).mean())


def matching_records(
    release: pd.DataFrame, person: pd.Series, known: List[str], ranged: List[str]
) -> pd.DataFrame:
    """The released records that could be this one person, as match_counts counts them."""
    published = _with_missing(release[known])
    match = np.ones(len(release), dtype=bool)
    for col in known:
        value = MISSING if pd.isna(person[col]) else person[col]
        if col in ranged:
            fits = [text for text in published[col].unique() if _could_be(text, value)]
            match &= published[col].isin(fits).to_numpy()
        else:
            match &= (published[col] == value).to_numpy()
    return release[match]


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
