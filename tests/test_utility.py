import numpy as np
import pandas as pd
import pytest

from safedata.core.income_model import score_release, to_features
from safedata.core.kanon import enforce_k_anonymity, generalise
from safedata.core.utility import information_loss


@pytest.fixture
def raw():
    return pd.DataFrame({"n": [0, 5, 10, 20], "c": ["a", "b", "c", "c"]})


def test_untouched_data_loses_nothing(raw):
    assert information_loss(raw, raw, raw.index) == 0.0


def test_everything_suppressed_loses_everything(raw):
    assert information_loss(raw, raw, raw.index[:0]) == 1.0


def test_information_loss_by_hand(raw):
    general = pd.DataFrame({"n": ["low", "low", "high", "high"], "c": ["ab", "ab", "c", "c"]})
    # n: low spans 5 of 20, high spans 10 of 20 -> (.25 + .25 + .5 + .5) / 4 = .375
    # c: "ab" covers 2 of 3 values -> 1/2; "c" is exact -> (.5 + .5 + 0 + 0) / 4 = .25
    assert information_loss(raw, general, raw.index) == pytest.approx((0.375 + 0.25) / 2)
    # Suppressing the last record makes its two cells cost 1.
    expected = ((0.25 + 0.25 + 0.5 + 1) / 4 + (0.5 + 0.5 + 0 + 1) / 4) / 2
    assert information_loss(raw, general, raw.index[:3]) == pytest.approx(expected)


def test_missing_value_costs_nothing():
    df = pd.DataFrame({"c": ["a", "b", np.nan]})
    assert information_loss(df, df, df.index) == 0.0


def test_loss_grows_with_k(adult, policy_qids):
    general = generalise(adult)
    loss = [
        information_loss(adult, general, enforce_k_anonymity(adult, policy_qids, k).index)
        for k in (2, 5, 10, 20)
    ]
    assert 0 < loss[0] and loss == sorted(loss)


def test_age_bins_become_midpoints(adult):
    sample = adult.head(50)
    ages = to_features(generalise(sample))["age"]
    assert ((ages - sample["age"]).abs() <= 4.5).all()


def test_model_beats_guessing(adult):
    train, test = adult.iloc[:4000], adult.iloc[4000:6000]
    everyone = pd.Series(True, index=test.index)
    scores = score_release(train, test, everyone)
    for name in ("logistic", "boosting"):
        assert scores[f"{name}_accuracy"] > scores["baseline_accuracy"]
        assert scores[f"{name}_auc"] == pytest.approx(scores[f"{name}_auc_subgroup"])
