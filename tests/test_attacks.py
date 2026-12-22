import math

import pandas as pd
import pytest

from safedata.attacks.inference import exposed_share
from safedata.attacks.linkage import linkage_attack, split_population
from safedata.core.kanon import enforce_k_anonymity, generalise
from safedata.core.ldiversity import enforce_l_diversity


def test_linkage_by_hand():
    # Persons 0-3 are released; person 4 is only in the register.
    register = pd.DataFrame({"zone": ["a", "b", "b", "c", "c"]})
    release = register.loc[[0, 1, 2, 3]]
    out = linkage_attack(release, register, ["zone"], n_published=4)
    # Single matches: 0 (right), 3 (right), 4 (wrong: matches 3's record).
    assert out["singled_out"] == 3
    assert out["correct"] == 2
    assert out["precision"] == pytest.approx(2 / 3)
    assert out["reid_rate"] == pytest.approx(2 / 4)
    # Random pick: 1 + 1/2 + 1/2 + 1 = 3 of 4 people.
    assert out["expected_rate"] == pytest.approx(3 / 4)


def test_linkage_skips_missing_values():
    register = pd.DataFrame({"zone": ["a", None]})
    out = linkage_attack(register, register, ["zone"], n_published=2)
    assert out["singled_out"] == 1
    assert out["reid_rate"] == pytest.approx(0.5)


def test_split_needs_unique_people():
    with pytest.raises(ValueError):
        split_population(pd.DataFrame({"a": [1, 2]}, index=[0, 0]))


@pytest.mark.parametrize("k", [2, 5, 10, 20])
def test_nobody_singled_out_on_protected_columns(adult, policy_qids, k):
    people, register = split_population(adult)
    release = enforce_k_anonymity(people, policy_qids, k)
    out = linkage_attack(release, generalise(register), policy_qids, len(people))
    assert out["singled_out"] == 0
    assert math.isnan(out["precision"])
    assert out["expected_rate"] <= 1 / k


def test_extra_knowledge_defeats_the_release(adult, policy_qids):
    people, register = split_population(adult)
    release = enforce_k_anonymity(people, policy_qids, 5)
    known = policy_qids + ["marital-status", "occupation"]
    out = linkage_attack(release, generalise(register), known, len(people))
    assert out["reid_rate"] > 0.01


@pytest.fixture
def groups():
    # g1: everyone X.  g2: three X, one Y.  g3: two X, one Y, one Z.
    return pd.DataFrame(
        {
            "q": ["g1"] * 4 + ["g2"] * 4 + ["g3"] * 4,
            "s": list("XXXX") + list("XXXY") + list("XXYZ"),
        }
    )


def test_homogeneity_by_hand(groups):
    assert exposed_share(groups, ["q"], "s") == pytest.approx(4 / 12)


def test_background_knowledge_by_hand(groups):
    # One value ruled out settles g1 and g2; two settle every group.
    assert exposed_share(groups, ["q"], "s", ruled_out=1) == pytest.approx(8 / 12)
    assert exposed_share(groups, ["q"], "s", ruled_out=2) == 1.0


def test_confidence_by_hand(groups):
    # At 75%: all of g1, and the three X in g2.
    assert exposed_share(groups, ["q"], "s", confidence=0.75) == pytest.approx(7 / 12)


@pytest.mark.parametrize("level", [2, 3, 4])
def test_l_diversity_resists_l_minus_2_facts(adult, policy_qids, level):
    release = enforce_k_anonymity(adult, policy_qids, 5)
    out, _ = enforce_l_diversity(release, policy_qids, "occupation", L=level)
    assert exposed_share(out, policy_qids, "occupation", ruled_out=level - 2) == 0.0
