import numpy as np
import pandas as pd
import pytest

from safedata.core.kanon import (
    enforce_k_anonymity,
    generalise_age,
    generalise_native_country,
)
from safedata.core.ldiversity import enforce_l_diversity
from safedata.core.risk import RiskAssessor


@pytest.mark.parametrize(
    "age, label",
    [(0, "0-9"), (19, "10-19"), (20, "20-29"), (29, "20-29"), (30, "30-39"), (90, "90-99")],
)
def test_age_falls_inside_its_label(age, label):
    out = generalise_age(pd.DataFrame({"age": [age, 90]}))
    assert out["age"].iloc[0] == label


def test_missing_country_is_not_relabelled():
    df = pd.DataFrame({"native-country": ["United-States", "India", np.nan]})
    out = generalise_native_country(df)["native-country"]
    assert out.iloc[0] == "United-States"
    assert out.iloc[1] == "Non-US"
    assert pd.isna(out.iloc[2])


def test_unique_record_with_missing_value_counts_as_risk():
    df = pd.DataFrame({"a": ["x", "x", np.nan]})
    risk = RiskAssessor(df, ["a"])
    assert risk.equivalence_class_sizes().sum() == 3
    assert risk.uniqueness_ratio() == pytest.approx(1 / 3)


def test_risk_report_on_empty_release():
    report = RiskAssessor(pd.DataFrame({"a": []}), ["a"]).risk_report()
    assert report["records"] == 0
    assert report["uniqueness_ratio"] == 0.0


def test_suppression_drops_only_small_classes():
    df = pd.DataFrame({"q": ["a"] * 3 + ["b"] * 2 + [np.nan] * 3, "v": range(8)})
    out = enforce_k_anonymity(df, ["q"], k=3)
    assert out["v"].tolist() == [0, 1, 2, 5, 6, 7]


def test_l_diversity_ignores_empty_groups():
    # Two groups hold records; "30-39" is a category with none.
    df = pd.DataFrame(
        {
            "age": pd.Categorical(
                ["10-19", "10-19", "20-29", "20-29"],
                categories=["10-19", "20-29", "30-39"],
            ),
            "income": ["low", "low", "low", "high"],
        }
    )
    out, report = enforce_l_diversity(df, ["age"], "income", L=2)
    assert report["total_groups"] == 2
    assert report["violating_groups"] == 1
    assert out["age"].tolist() == ["20-29", "20-29"]


@pytest.mark.parametrize("k", [2, 5, 10, 20])
def test_adult_release_is_k_anonymous(adult, policy_qids, k):
    release = enforce_k_anonymity(adult, policy_qids, k)
    sizes = release.groupby(policy_qids, observed=True, dropna=False).size()
    assert sizes.min() >= k
    assert len(release) > 0.95 * len(adult)


def test_adult_release_is_l_diverse(adult, policy_qids):
    release = enforce_k_anonymity(adult, policy_qids, 5)
    diverse, _ = enforce_l_diversity(release, policy_qids, "income", L=2)
    groups = diverse.groupby(policy_qids, observed=True, dropna=False)["income"]
    assert groups.nunique().min() >= 2
