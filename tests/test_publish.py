from collections import Counter

import pandas as pd
import pytest

from safedata.attacks.linkage import row_order_attack
from safedata.core.kanon import enforce_k_anonymity
from safedata.core.ldiversity import enforce_l_diversity
from safedata.core.mondrian import Mondrian
from safedata.core.publish import prepare_release, published_order


@pytest.fixture(scope="module")
def releases(adult):
    qids = ["age", "sex", "education", "native-country"]
    deletion, _ = enforce_l_diversity(enforce_k_anonymity(adult, qids, 5), qids, "income", L=2)
    return {
        "mondrian": Mondrian(qids, 5, "income", 2).fit(adult).release(),
        "deletion": deletion,
    }


# ---------- The attack ----------
def test_row_order_attack_by_hand():
    source = pd.DataFrame({"v": list("abcd")}, index=[10, 11, 12, 13])
    assert row_order_attack(source, source) == 1.0
    # People 10 and 13 are still in their own rows.
    assert row_order_attack(source.loc[[10, 12, 11, 13]], source) == 0.5


def test_row_order_attack_on_a_shorter_release():
    source = pd.DataFrame({"v": list("abcd")}, index=[10, 11, 12, 13])
    # Without the last person, the other three keep their rows.
    assert row_order_attack(source.loc[[10, 11, 12]], source) == 0.75
    # Without person 11, everyone after them moves up a row.
    assert row_order_attack(source.loc[[10, 12, 13]], source) == 0.25
    assert row_order_attack(source.iloc[:0], source) == 0.0


def test_row_order_attack_ignores_the_values():
    source = pd.DataFrame({"v": list("abcd")})
    hidden = source.assign(v="*")
    assert row_order_attack(hidden, source) == 1.0


def test_row_order_attack_needs_unique_people():
    source = pd.DataFrame({"v": ["a", "b"]}, index=[0, 0])
    with pytest.raises(ValueError):
        row_order_attack(source, source)


def test_sorting_defeats_the_attack_on_adult(adult, releases):
    release = releases["mondrian"]
    assert row_order_attack(release, adult) == 1.0
    assert row_order_attack(published_order(release), adult) < 0.01


# ---------- The published table ----------
def test_prepare_release_by_hand():
    release = pd.DataFrame(
        {"age": ["30-39", "20-29", "20-29", "20-29"], "job": ["x", None, "z", "y"]},
        index=[7, 3, 9, 4],
    )
    out = prepare_release(release)
    assert out["age"].tolist() == ["20-29", "20-29", "20-29", "30-39"]
    assert out["job"].fillna("none").tolist() == ["y", "z", "none", "x"]
    assert out.index.tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("method", ["mondrian", "deletion"])
def test_the_csv_does_not_depend_on_the_input_order(releases, method):
    release = releases[method]
    assert release.isna().any().any()  # missing values must be covered too
    expected = prepare_release(release).to_csv(index=False)
    for seed in range(3):
        shuffled = release.sample(frac=1, random_state=seed)
        assert prepare_release(shuffled).to_csv(index=False) == expected


@pytest.mark.parametrize("method", ["mondrian", "deletion"])
def test_sorting_changes_only_the_order(releases, method):
    release = releases[method]
    before = release.copy()
    # The index says who each record is, so this checks every record is intact.
    pd.testing.assert_frame_equal(published_order(release).sort_index(), release)
    lines = [t.to_csv(index=False).splitlines() for t in (release, prepare_release(release))]
    assert Counter(lines[0]) == Counter(lines[1])
    pd.testing.assert_frame_equal(release, before)  # the input is left alone
