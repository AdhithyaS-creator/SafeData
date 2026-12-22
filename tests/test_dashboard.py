from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


def run(method: int, mode: int = 1, ldiv: bool = True) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.sidebar.radio[0].set_value(app.sidebar.radio[0].options[mode])
    app.sidebar.radio[1].set_value(app.sidebar.radio[1].options[method])
    app.sidebar.checkbox[0].set_value(ldiv)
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
