import math

import pandas as pd
import pytest

from safedata.attacks.inference import (
    exposed_share,
    highest_confidence,
    identified_share,
)
from safedata.attacks.linkage import (
    linkage_attack,
    match_counts,
    matching_records,
    singled_out_share,
    split_population,
)
from safedata.core.kanon import enforce_k_anonymity, generalise
from safedata.core.ldiversity import enforce_l_diversity
from safedata.core.mondrian import Mondrian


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


def test_same_attacker_by_hand():
    known, ranged = ["age", "job", "zone"], ["age", "job"]
    register = pd.DataFrame(
        {
            "age": [25, 30, 41, 30, 60],
            "job": ["cook", "cook", None, "cook", "nurse"],
            "zone": ["a", "a", None, "b", "a"],
        }
    )
    # Person 4 was deleted. The first two groups overlap on ages 28-32.
    release = pd.DataFrame(
        {
            "age": ["20-32", "28-35", "41", "28-35"],
            "job": ["cook", "clerk | cook", "Missing | nurse", "clerk | cook"],
            "zone": ["a", "a", None, "b"],
        }
    )
    # 0 fits only the first record, but 1 fits the first two. 2 matches on two
    # missing values. 3 is told apart from 1 by the unprotected zone alone.
    assert match_counts(release, register, known, ranged).tolist() == [1, 2, 1, 1, 0]
    assert singled_out_share(release, register, known, ranged) == pytest.approx(3 / 5)
    for person, records in enumerate([[0], [0, 1], [2], [3], []]):
        found = matching_records(release, register.loc[person], known, ranged)
        assert found.index.tolist() == records


def could_be(exact, published) -> bool:
    """A second, separate version of the rule, for the brute-force check."""
    if pd.isna(exact):
        return pd.isna(published) or "Missing" in str(published).split(" | ")
    if pd.isna(published):
        return False
    if isinstance(exact, str) or not isinstance(published, str):
        return str(exact) in str(published).split(" | ")
    ends = [int(x) for x in published.split("-")]
    return ends[0] <= exact <= ends[-1]


@pytest.mark.parametrize("method", ["mondrian", "deletion"])
@pytest.mark.parametrize("protected", ["four", "all"])
def test_same_attacker_agrees_with_brute_force(adult, policy_qids, method, protected):
    people = adult.sample(1500, random_state=1)
    known = [c for c in adult.columns if c != "income"]
    qids = policy_qids if protected == "four" else list(adult.columns)
    if method == "mondrian":
        release, register = Mondrian(qids, 5).fit(people).release(), people
        ranged = [c for c in known if c in qids]
    else:
        release, register, ranged = enforce_k_anonymity(people, qids, 2), generalise(people), []
    records = release[known].to_dict("records")
    counts = match_counts(release, register, known, ranged)
    missing = register.index[register["workclass"].isna()][:5].tolist()
    for person in register.index[:25].tolist() + missing:
        row = register.loc[person]
        expected = sum(all(could_be(row[c], rec[c]) for c in known) for rec in records)
        assert counts[person] == expected
        assert len(matching_records(release, row, known, ranged)) == expected


def test_protecting_income_too_gives_it_away(adult):
    """The README figure: incomes that are certain when every column is protected."""
    known = [c for c in adult.columns if c != "income"]
    release = Mondrian(list(adult.columns), 5).fit(adult).release()
    total = match_counts(release, adult, known, known)
    certain = sum(
        match_counts(release[release["income"] == value], adult, known, known) == total
        for value in ("<=50K", ">50K")
    )
    assert certain.mean() == pytest.approx(0.6826, abs=5e-5)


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


def test_identified_share_by_hand(groups):
    # X is 4 of 4 in g1, 3 of 4 in g2 and 2 of 4 in g3: nine X in all.
    assert identified_share(groups, ["q"], "s", "X", 0.75) == pytest.approx(7 / 9)
    assert identified_share(groups, ["q"], "s", "X", 0.8) == pytest.approx(4 / 9)
    assert identified_share(groups, ["q"], "s", "Z", 0.75) == 0.0


def test_highest_confidence_by_hand(groups):
    assert highest_confidence(groups, ["q"], "s", "X") == 1.0
    assert highest_confidence(groups, ["q"], "s", "Y") == pytest.approx(1 / 4)


def test_groups_count_people_with_missing_values():
    # One of the two known values is X, but the group holds four people.
    df = pd.DataFrame({"q": ["g"] * 4, "s": ["X", "Y", None, None]})
    assert highest_confidence(df, ["q"], "s", "X") == pytest.approx(1 / 4)
    assert identified_share(df, ["q"], "s", "X", 0.5) == 0.0


def test_new_measures_on_empty_release(groups):
    empty = groups.iloc[:0]
    assert identified_share(empty, ["q"], "s", "X", 0.75) == 0.0
    assert highest_confidence(empty, ["q"], "s", "X") == 0.0
