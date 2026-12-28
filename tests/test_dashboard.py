from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


def run(method: int, mode: int = 1, ldiv: bool = True, t: float = None) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.sidebar.radio[0].set_value(app.sidebar.radio[0].options[mode])
    app.sidebar.radio[1].set_value(app.sidebar.radio[1].options[method])
    app.sidebar.checkbox[0].set_value(ldiv)
    if t is not None:
        app.run()  # selecting Mondrian enables the t-closeness checkbox
        app.sidebar.checkbox[1].set_value(True).run()
        app.sidebar.slider[1].set_value(t)
    app.sidebar.button[0].click()
    return app.run()


@pytest.mark.parametrize("method", [0, 1])
@pytest.mark.parametrize("ldiv", [False, True])
def test_both_methods_run(method, ldiv):
    app = run(method, ldiv=ldiv)
    assert not app.exception
    table = app.table[-1].value
    assert table.loc["Mondrian (adaptive ranges)", "Records deleted"] == "0.00%"
    revealed = table["People whose income is revealed"]
    assert (revealed == "0.00%").all() == ldiv


def test_mode_d_protects_everything_except_income():
    app = run(method=1, mode=3)
    assert not app.exception
    assert app.table[-1].value.loc["Mondrian (adaptive ranges)", "Records deleted"] == "0.00%"
    code = " ".join(m.value for m in app.markdown if "Active QIDs" in m.value)
    assert "capital-loss" in code and "income" not in code


@pytest.mark.parametrize("method", [0, 1])
def test_income_as_qid_switches_l_diversity_off(method):
    app = run(method, mode=0)
    assert not app.exception
    assert len(app.warning) == 1
    assert "People whose income is revealed" not in app.table[-1].value


@pytest.mark.parametrize("ldiv", [False, True])
def test_t_closeness_on(ldiv):
    app = run(method=1, ldiv=ldiv, t=0.3)
    assert not app.exception
    # Without l-diversity, warn that some incomes may still be certain.
    assert [("fully certain" in w.value) for w in app.warning] == ([] if ldiv else [True])
    table = app.table[-1].value
    assert table["t-closeness"].tolist() == ["not applied", "t = 0.3"]
    confidence = table["Highest confidence of >50K"].str.rstrip("%").astype(float)
    # 23.93% of everyone earns >50K, so t = 0.3 caps Mondrian at 53.93%.
    assert confidence["Mondrian (adaptive ranges)"] <= 53.93
    assert table.loc["Mondrian (adaptive ranges)", ">50K earners identified at ≥75%"] == "0.00%"
    assert "Income known at ≥90% confidence" in table


def test_t_closeness_is_only_offered_with_mondrian():
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert app.sidebar.checkbox[1].disabled and app.sidebar.slider[1].disabled
    # A box ticked under Mondrian must not carry over to deletion.
    app = run(method=1, t=0.3)
    app.sidebar.radio[1].set_value(app.sidebar.radio[1].options[0])
    app.sidebar.button[0].click()
    app.run()
    assert not app.exception
    assert app.sidebar.checkbox[1].disabled
    assert "t-closeness" not in app.table[-1].value


def test_income_as_qid_switches_t_closeness_off():
    app = run(method=1, mode=0, ldiv=False, t=0.3)
    assert not app.exception
    assert ["t-closeness on income does not apply" in w.value for w in app.warning] == [True]
    assert "t-closeness" not in app.table[-1].value
