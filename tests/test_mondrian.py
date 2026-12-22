import numpy as np
import pandas as pd
import pytest

from safedata.attacks.linkage import range_linkage_attack, split_population
from safedata.core.income_model import to_features
from safedata.core.mondrian import Mondrian
from safedata.core.utility import information_loss

EIGHT = ["age", "sex", "education", "native-country",
         "marital-status", "occupation", "race", "hours-per-week"]


@pytest.fixture
def ages():
    return pd.DataFrame({"age": [21, 23, 25, 38, 41, 44, 67, 82]})


def test_splits_by_hand(ages):
    out = Mondrian(["age"], k=2).fit(ages).release()["age"].tolist()
    assert out == ["21-23", "21-23", "25-38", "25-38", "41-44", "41-44", "67-82", "67-82"]


def test_new_people_join_existing_groups(ages):
    model = Mondrian(["age"], k=2).fit(ages)
    out = model.generalise(pd.DataFrame({"age": [18, 24, 90]}))["age"].tolist()
    assert out == ["21-23", "25-38", "67-82"]


def test_refuses_impossible_requests(ages):
    with pytest.raises(ValueError):
        Mondrian(["age"], k=9).fit(ages)
    with pytest.raises(ValueError):
        Mondrian(["age"], k=2, sensitive="s", L=2).fit(ages.assign(s="same"))


def test_splits_keep_l_distinct_values(ages):
    data = ages.assign(s=list("aaaabbbb"))
    out = Mondrian(["age"], k=2, sensitive="s", L=2).fit(data).release()
    assert out["age"].unique().tolist() == ["21-82"]


@pytest.mark.parametrize("k", [2, 5, 20])
def test_adult_release(adult, k):
    out = Mondrian(EIGHT, k).fit(adult).release()
    assert len(out) == len(adult)
    assert out.groupby(EIGHT).size().min() >= k
    # Columns that are not protected are untouched.
    rest = adult.columns.difference(EIGHT)
    pd.testing.assert_frame_equal(out[rest], adult[rest])


def test_published_ranges_contain_the_truth(adult):
    sample = adult.sample(500, random_state=0)
    out = Mondrian(EIGHT, 5).fit(sample).release()
    for col in ["age", "hours-per-week"]:
        bounds = out[col].str.split("-", expand=True).astype(float)
        high = bounds[1].fillna(bounds[0])
        assert sample[col].between(bounds[0], high).all()
    for col in ["education", "native-country", "occupation"]:
        truth = sample[col].fillna("Missing")
        assert all(t in p.split(" | ") for t, p in zip(truth, out[col]))


def test_range_attack_by_hand():
    # Ages are protected, zone is published as it is. Person 4 is not published.
    register = pd.DataFrame({"age": [20, 22, 40, 45, 21], "zone": list("abaab")})
    release = pd.DataFrame(
        {"age": ["20-22", "20-22", "40-45", "40-45"], "zone": list("abaa")}
    )
    on_age = range_linkage_attack(release, register, ["age"], ["age"], 4)
    assert on_age["singled_out"] == 0
    assert on_age["expected_rate"] == pytest.approx(0.5)
    both = range_linkage_attack(release, register, ["age", "zone"], ["age"], 4)
    # 0 and 1 are found; 4 wrongly matches 1's record; 2 and 3 hide each other.
    assert (both["singled_out"], both["correct"]) == (3, 2)


def test_range_attack_agrees_with_brute_force(adult):
    people, register = split_population(adult.sample(300, random_state=1))
    known = ["age", "education", "race", "sex"]
    qids = ["age", "education"]
    release = Mondrian(qids, 3).fit(people).release()

    def hit(person, record):
        low, _, high = record["age"].partition("-")
        return (
            int(low) <= person["age"] <= int(high or low)
            and person["education"] in record["education"].split(" | ")
            and person["race"] == record["race"]
            and person["sex"] == record["sex"]
        )

    records = release.to_dict("records")
    matches = np.array([sum(hit(p, r) for r in records) for p in register.to_dict("records")])
    out = range_linkage_attack(release, register, known, qids, len(people))
    assert out["singled_out"] == (matches == 1).sum()
    assert out["correct"] == (matches[register.index.isin(people.index)] == 1).sum()


@pytest.mark.parametrize("k", [2, 5])
def test_nobody_singled_out_on_protected_columns(adult, k):
    people, register = split_population(adult)
    release = Mondrian(EIGHT, k).fit(people).release()
    out = range_linkage_attack(release, register, EIGHT, EIGHT, len(people))
    assert out["singled_out"] == 0
    assert out["expected_rate"] <= 1 / k


def test_lists_become_shares():
    df = pd.DataFrame({"age": ["20-30", "41"], "sex": ["Female | Male", "Male"], "income": "x"})
    out = to_features(df)
    assert out["age"].tolist() == [25, 41]
    assert out["sex=Male"].tolist() == [0.5, 1.0]


def test_missing_inside_a_list_costs_something():
    raw = pd.DataFrame({"c": ["a", None, "b"]})
    general = pd.DataFrame({"c": ["a | Missing", "a | Missing", "b"]})
    # The list covers 2 of 3 values, so those two cells cost 1/2 each.
    assert information_loss(raw, general, raw.index) == pytest.approx(1 / 3)
