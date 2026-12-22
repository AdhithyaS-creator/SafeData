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

import pandas as pd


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
    in_release = reg.index.isin(rel.index)

    single = reg["matches"] == 1
    singled_out = int(single.sum())
    correct = int((single & in_release).sum())
    expected = float((1 / reg.loc[in_release, "matches"]).sum())

    return {
        "singled_out": singled_out,
        "correct": correct,
        "precision": correct / singled_out if singled_out else float("nan"),
        "reid_rate": correct / n_published,
        "expected_rate": expected / n_published,
    }
