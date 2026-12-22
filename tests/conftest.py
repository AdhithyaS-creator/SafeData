from pathlib import Path

import pandas as pd
import pytest

POLICY_QIDS = ["age", "sex", "education", "native-country"]


@pytest.fixture(scope="session")
def adult():
    return pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "adult.csv")


@pytest.fixture
def policy_qids():
    return list(POLICY_QIDS)
