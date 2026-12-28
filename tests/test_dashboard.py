import io
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.dashboard import (
    BASIC,
    BASIC_COLUMNS,
    CUSTOM,
    DELETION,
    EVERY,
    MEASURES,
    MONDRIAN,
    NOT_INCOME,
    build_release,
    measure_release,
    pct,
)
from safedata.core.publish import prepare_release

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")
STALE = "Settings changed. Run again to update."


def start() -> AppTest:
    return AppTest.from_file(APP, default_timeout=120).run()


def run(
    method: str = DELETION, columns: str = BASIC, ldiv: bool = True, t: float = None
) -> AppTest:
    app = start()
    app.radio(key="columns_mode").set_value(columns)
    app.radio(key="method").set_value(method)
    app.checkbox(key="l_diversity").set_value(ldiv)
    if t is not None:
        app.run()  # selecting Mondrian shows the t-closeness checkbox
        app.checkbox(key="t_closeness").set_value(True).run()
        app.slider(key="t").set_value(t)
    app.button(key="run").click().run()
    assert not app.exception
    return app


def comparison(app: AppTest) -> pd.DataFrame:
    """Measures as rows, methods as columns."""
    return next(t.value for t in app.table if "Mondrian" in t.value.columns)


def warnings(app: AppTest) -> list:
    return [w.value for w in app.warning]


def notices(app: AppTest) -> list:
    return [i.value for i in app.info]


def page_text(app: AppTest) -> str:
    text = [e.value for kind in (app.markdown, app.caption, app.info) for e in kind]
    return " ".join(text + [m.label for m in app.metric] + [str(t.value) for t in app.table])


def has(app: AppTest, collection: str, key: str) -> bool:
    return any(w.key == key for w in getattr(app, collection))


@pytest.fixture
def downloads(monkeypatch):
    """The CSV behind the download button, each time the page is drawn."""
    import streamlit as st

    original, seen = st.download_button, []

    def spy(label, data, *args, **kwargs):
        seen.append(data)
        return original(label, data, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", spy)
    return seen


# ---------- What is shown ----------
def test_explains_what_to_do_before_the_first_run():
    app = start()
    assert not app.exception
    assert "Run Analysis" in app.info[0].value
    assert not app.metric and not app.table


def test_default_settings():
    app = start()
    assert app.radio(key="columns_mode").value == BASIC
    assert app.radio(key="method").value == DELETION
    assert app.slider(key="k").value == 5
    assert not app.checkbox(key="l_diversity").value
    app.radio(key="method").set_value(MONDRIAN).run()
    assert not app.checkbox(key="t_closeness").value
    app.checkbox(key="t_closeness").set_value(True).run()
    assert app.slider(key="t").value == 0.5


@pytest.mark.parametrize("method", [DELETION, MONDRIAN])
@pytest.mark.parametrize("ldiv", [False, True])
def test_both_methods_run(method, ldiv):
    table = comparison(run(method, ldiv=ldiv))
    assert table.loc[MEASURES["deleted"], "Mondrian"] == "0.0%"
    assert (table.loc[MEASURES["certain"]] == "0.0%").all() == ldiv


def test_all_except_income_leaves_only_income_unprotected():
    app = run(MONDRIAN, NOT_INCOME)
    assert comparison(app).loc[MEASURES["deleted"], "Mondrian"] == "0.0%"
    protected = next(c.value for c in app.caption if c.value.startswith("Protected:"))
    assert "capital-loss" in protected and "income" not in protected
    assert "`income`" in [m.value for m in app.markdown]


@pytest.mark.parametrize("method", [DELETION, MONDRIAN])
def test_income_figures_are_hidden_when_income_is_protected(method):
    app = run(method, EVERY)
    assert len(app.warning) == 1
    assert "l-diversity on income does not apply" in app.warning[0].value
    assert not any("confidence" in m.label for m in app.metric)
    shown = " ".join(comparison(app).index)
    assert "Income" not in shown and "High earners" not in shown


def test_custom_columns():
    app = run(DELETION, CUSTOM)
    app.multiselect(key="custom_columns").set_value(["age", "race"]).run()
    app.button(key="run").click().run()
    assert "Protected: age, race" in [c.value for c in app.caption]
    # An empty choice is refused and the last results stay.
    app.multiselect(key="custom_columns").set_value([]).run()
    app.button(key="run").click().run()
    assert "at least one column" in app.error[0].value
    assert "Protected: age, race" in [c.value for c in app.caption]


def test_dataset_view_and_run_returns_to_results():
    app = start()
    app.segmented_control(key="view").set_value("Dataset").run()
    assert not app.exception
    assert app.metric[0].value == "48,842"
    assert len(app.dataframe[0].value) == 13
    app.button(key="run").click().run()
    assert app.segmented_control(key="view").value == "Results"
    assert "Records deleted" in [m.label for m in app.metric]


def test_never_claims_a_release_is_safe():
    for method in (DELETION, MONDRIAN):
        app = run(method)
        assert not app.success
        text = page_text(app).replace("SafeData", "").lower()
        assert "safe" not in text and "anonymous" not in text


# ---------- t-closeness ----------
@pytest.mark.parametrize("ldiv", [False, True])
def test_t_closeness_on(ldiv):
    app = run(MONDRIAN, ldiv=ldiv, t=0.3)
    # Without l-diversity, warn that some incomes may still be certain.
    assert [("fully certain" in w) for w in warnings(app)] == ([] if ldiv else [True])
    table = comparison(app)
    assert table.loc["t-closeness"].tolist() == ["not applied", "t = 0.3"]
    # 23.93% of everyone earns >50K, so t = 0.3 caps Mondrian at 53.93%.
    shares = measure_release(MONDRIAN, tuple(BASIC_COLUMNS), 5, ldiv, 0.3)["shares"]
    assert shares["confidence"] <= 0.5393
    assert shares["identified"] == 0.0
    assert table.loc[MEASURES["known"], "Mondrian"] == pct(shares["known"])


def test_t_closeness_is_only_offered_with_mondrian():
    app = start()
    assert not has(app, "checkbox", "t_closeness")
    # A box ticked under Mondrian must not carry over to deletion.
    app = run(MONDRIAN, t=0.3)
    app.radio(key="method").set_value(DELETION).run()
    assert not has(app, "checkbox", "t_closeness") and not has(app, "slider", "t")
    app.button(key="run").click().run()
    assert "t-closeness" not in comparison(app).index
    # Going back to Mondrian brings the setting back.
    app.radio(key="method").set_value(MONDRIAN).run()
    assert app.slider(key="t").value == 0.3


def test_income_as_protected_column_switches_t_closeness_off():
    app = run(MONDRIAN, EVERY, ldiv=False, t=0.3)
    assert ["t-closeness on income does not apply" in w for w in warnings(app)] == [True]
    assert "t-closeness" not in comparison(app).index


# ---------- Results stay with the last run ----------
def test_results_survive_a_sidebar_change():
    app = run(DELETION)
    before = comparison(app)
    assert STALE not in notices(app)

    app.slider(key="k").set_value(20).run()
    assert STALE in notices(app)
    pd.testing.assert_frame_equal(comparison(app), before)
    assert any("k = 5" in m.value for m in app.markdown)

    # Putting the setting back removes the notice; running again updates.
    app.slider(key="k").set_value(5).run()
    assert STALE not in notices(app)
    app.slider(key="k").set_value(20).run()
    app.button(key="run").click().run()
    assert STALE not in notices(app)
    assert not comparison(app).equals(before)


def test_results_survive_a_redraw_and_a_change_of_view():
    app = run(MONDRIAN)
    before = comparison(app)
    app.run()
    pd.testing.assert_frame_equal(comparison(app), before)
    app.segmented_control(key="view").set_value("Dataset").run()
    app.segmented_control(key="view").set_value("Results").run()
    pd.testing.assert_frame_equal(comparison(app), before)


def test_csv_matches_the_last_run_not_the_sidebar(downloads):
    app = run(MONDRIAN, ldiv=True, t=0.5)
    app.radio(key="method").set_value(DELETION).run()
    app.slider(key="k").set_value(20).run()
    assert STALE in notices(app)

    columns = tuple(BASIC_COLUMNS)
    expected = prepare_release(build_release(MONDRIAN, columns, 5, True, 0.5))
    assert downloads[-1] == expected.to_csv(index=False).encode("utf-8")
    assert len(pd.read_csv(io.BytesIO(downloads[-1]))) == 48842

    app.button(key="run").click().run()
    expected = prepare_release(build_release(DELETION, columns, 20, True, None))
    assert downloads[-1] == expected.to_csv(index=False).encode("utf-8")


@pytest.mark.parametrize("method", [DELETION, MONDRIAN])
def test_csv_and_preview_are_in_the_published_order(method, downloads):
    app = run(method)
    release = build_release(method, tuple(BASIC_COLUMNS), 5, True, None)
    expected = prepare_release(release)
    csv = downloads[-1].decode("utf-8")
    assert csv == expected.to_csv(index=False)
    assert csv != release.to_csv(index=False)

    preview = app.dataframe[0].value
    assert preview.index.tolist() == list(range(50))  # no original row numbers
    assert csv.startswith(preview.to_csv(index=False))


# ---------- Values ----------
def test_values_are_unchanged_by_the_redesign(adult):
    columns = tuple(c for c in adult.columns if c != "income")
    expected = {
        (MONDRIAN, 0.5): (0, 0.1584, 2860, 0.5121, 0.7392),
        (DELETION, None): (0.8489, 0.8504, 579, 0.0134, 0.9565),
    }
    for (method, t), (deleted, lost, groups, known, confidence) in expected.items():
        out = measure_release(method, columns, 5, True, t)
        shares = out["shares"]
        assert out["risk"]["num_equivalence_classes"] == groups
        assert shares["deleted"] == pytest.approx(deleted, abs=5e-5)
        assert shares["lost"] == pytest.approx(lost, abs=5e-5)
        assert shares["known"] == pytest.approx(known, abs=5e-5)
        assert shares["confidence"] == pytest.approx(confidence, abs=5e-5)


@pytest.mark.parametrize(
    "value, text",
    [(0, "0.0%"), (0.00002, "<0.1%"), (0.001, "0.1%"), (0.1584, "15.8%"),
     (0.9994, ">99.9%"), (1, "100.0%")],
)
def test_percentages(value, text):
    assert pct(value) == text


def test_chart_and_table_agree():
    app = run(MONDRIAN)
    chart = app.echarts_chart[0]
    source = chart.datasets[chart.spec["dataset"]["source"]["name"]].set_index("Measure")
    table = comparison(app)
    for method in ("Deletion", "Mondrian"):
        assert source[method].map(pct).tolist() == table.loc[source.index, method].tolist()
