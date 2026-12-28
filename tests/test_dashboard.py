import io
import random
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.dashboard import (
    BALANCED,
    BASIC,
    BASIC_COLUMNS,
    CUSTOM,
    DELETION,
    EVERY,
    FIRST_PERSON,
    LIGHT,
    MEASURES,
    MONDRIAN,
    NOT_INCOME,
    STRICT,
    build_release,
    find_matches,
    income_guess,
    measure_release,
    pct,
    per_hundred,
    readable,
)
from safedata.core.mondrian import SEPARATOR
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
    # On first load t-closeness is on, so both of its controls are there.
    app.checkbox(key="t_closeness").set_value(t is not None)
    if t is not None:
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
    kinds = (app.header, app.subheader, app.markdown, app.caption, app.info)
    text = [e.value for kind in kinds for e in kind]
    return " ".join(text + [m.label for m in app.metric] + [str(t.value) for t in app.table])


def preset(app: AppTest) -> str:
    return app.segmented_control(key="preset").value


def last_run(app: AppTest) -> tuple:
    return tuple(app.session_state["last_run"])


def card(app: AppTest, name: str) -> str:
    """The text of the "original" or "release" card."""
    box = app.container(key=f"{name}_card")
    return " ".join(e.value for kind in (box.markdown, box.caption) for e in kind)


def follow(app: AppTest, person: int) -> AppTest:
    app.session_state["person"] = person
    app.run()
    assert not app.exception
    return app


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
def test_first_load_shows_the_balanced_results(adult):
    app = start()
    assert not app.exception and not app.info
    assert preset(app) == BALANCED
    twelve = tuple(c for c in adult.columns if c != "income")
    assert last_run(app) == (MONDRIAN, twelve, 5, True, 0.5)
    assert "these 12 facts could single out :orange[77]" in app.header[0].value
    assert "In this release: :blue[none]" in app.header[0].value
    assert "does not mean the release is risk-free" in page_text(app)
    assert [m.value for m in app.metric] == ["0.0%", "15.8%", "73.9%"]


# ---------- Presets ----------
def test_each_preset_gives_its_settings(adult):
    twelve = tuple(c for c in adult.columns if c != "income")
    expected = {
        LIGHT: (DELETION, tuple(BASIC_COLUMNS), 5, False, None),
        STRICT: (MONDRIAN, twelve, 10, True, 0.3),
        BALANCED: (MONDRIAN, twelve, 5, True, 0.5),
    }
    app = start()
    for name, settings in expected.items():
        app.segmented_control(key="preset").set_value(name).run()
        assert preset(app) == name
        app.button(key="run").click().run()
        assert not app.exception
        assert last_run(app) == settings


@pytest.mark.parametrize(
    "kind, key, value",
    [
        ("radio", "columns_mode", BASIC),
        ("radio", "method", DELETION),
        ("slider", "k", 6),
        ("checkbox", "l_diversity", False),
        ("checkbox", "t_closeness", False),
        ("slider", "t", 0.45),
    ],
)
def test_changing_a_control_shows_custom(kind, key, value):
    app = start()
    control = getattr(app, kind)(key=key)
    before = control.value
    control.set_value(value).run()
    assert preset(app) == CUSTOM
    # Putting it back names the preset again.
    getattr(app, kind)(key=key).set_value(before).run()
    assert preset(app) == BALANCED
    assert not app.exception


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
    assert not any("income" in m.label for m in app.metric)
    # The person's cards make no guess either.
    cards = card(app, "original") + card(app, "release")
    assert "guess" not in cards and "their income" not in cards
    assert "guess" not in " ".join(c.value for c in app.caption)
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
    assert "People removed" in [m.label for m in app.metric]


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
    app.segmented_control(key="preset").set_value(LIGHT).run()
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


# ---------- Follow one person ----------
def group_sizes(table: pd.DataFrame, columns: tuple) -> pd.Series:
    groups = table.groupby(list(columns), observed=True, dropna=False)
    return groups[columns[0]].transform("size")


def fits(exact, published) -> bool:
    """Whether an exact value is one the published value could stand for."""
    if pd.isna(exact):
        return pd.isna(published) or "Missing" in str(published).split(SEPARATOR)
    if isinstance(exact, str):
        if published == "Non-US":
            return exact != "United-States"
        return exact in published.split(SEPARATOR)
    low, _, high = str(published).partition("-")
    return int(low) <= exact <= int(high or low)


def test_first_person_is_unique_and_then_in_a_group_of_10_to_20(adult):
    columns = tuple(c for c in adult.columns if c != "income")
    assert find_matches(adult, columns, FIRST_PERSON).count == 1
    release = build_release(MONDRIAN, columns, 5, True, 0.5)
    assert 10 <= find_matches(release, columns, FIRST_PERSON).count <= 20


@pytest.mark.parametrize(
    "method, every, t", [(DELETION, False, None), (MONDRIAN, False, 0.5), (MONDRIAN, True, 0.5)]
)
def test_matches_are_the_real_group_and_the_same_person(adult, method, every, t):
    columns = tuple(c for c in adult.columns if c != "income") if every else tuple(BASIC_COLUMNS)
    release = build_release(method, columns, 5, True, t)
    before, after = group_sizes(adult, columns), group_sizes(release, columns)
    people = release.sample(25, random_state=0).index.tolist()
    people += release.index[release["native-country"].isna()][:5].tolist()
    for person in people:
        original = find_matches(adult, columns, person)
        published = find_matches(release, columns, person)
        assert original.count == before[person]
        assert published.count == after[person] >= 5
        assert sum(published.incomes.values()) == pytest.approx(1)
        for col in columns:
            assert fits(adult.at[person, col], published.values[col]), (person, col)


def test_cards_for_the_first_person():
    app = start()
    original, release = card(app, "original"), card(app, "release")
    assert "Age: **48**" in original and "Age: **38-48**" in release
    assert original.count(":material/person:") == 1 and "### :orange[" in original
    assert "**1 match.** The attacker has found them, and their income" in original
    assert "over $50K" in original
    assert release.count(":material/person:") == 15 and "### :blue[" in release
    assert "**15 matches.** The attacker cannot tell which one is them." in release
    assert "Best guess at income: **over $50K**, 73% likely." in release
    # Facts that changed are shown first, with long lists cut short.
    assert "Occupation: **Adm-clerical or 4 others**" in release
    assert original.count("  \n") == release.count("  \n") == 5  # six facts each
    full = next(t.value for t in app.table if "This release" in t.value.columns)
    assert len(full) == 12
    assert "Machine-op-inspct" in full.loc["Occupation", "This release"]


def test_several_matches_in_the_original_are_not_called_found():
    app = run(DELETION, ldiv=False)
    original = card(app, "original")
    assert "**145 matches.** The attacker cannot tell which one is them." in original
    assert "found" not in original and ":orange[" not in original
    assert original.count(":material/person:") == 40 and "and 105 more" in original


def test_a_deleted_person_is_said_to_be_deleted(adult):
    release = build_release(DELETION, tuple(BASIC_COLUMNS), 5, False, None)
    person = adult.index.difference(release.index)[0]
    app = follow(run(DELETION, ldiv=False), person)
    text = card(app, "release")
    assert "**Deleted.**" in text
    assert "match" not in text and "guess" not in text and ":material/person:" not in text


def test_a_group_with_one_income_is_known_for_certain():
    columns = tuple(BASIC_COLUMNS)
    release = build_release(DELETION, columns, 5, False, None)
    groups = release.groupby(list(columns), observed=True, dropna=False)["income"]
    person = release.index[groups.transform("nunique") == 1][0]
    text = card(follow(run(DELETION, ldiv=False), person), "release")
    assert "cannot tell which one is them" in text
    assert "the attacker knows it for certain" in text and "likely" not in text


def test_the_same_person_is_kept_when_settings_change(monkeypatch):
    app = start()
    monkeypatch.setattr(random, "choice", lambda people: people[100])
    app.button(key="another_person").click().run()
    assert app.session_state["person"] == 100
    original, release = card(app, "original"), card(app, "release")
    assert "Age: **48**" not in original

    # Nothing changes until the new settings are run.
    app.segmented_control(key="preset").set_value(STRICT).run()
    assert STALE in notices(app)
    assert (card(app, "original"), card(app, "release")) == (original, release)
    app.button(key="run").click().run()
    assert app.session_state["person"] == 100
    assert card(app, "release") != release
    age = original.split("Age: **")[1].split("**")[0]
    assert f"Age: **{age}**" in card(app, "original")


def test_income_guess_by_hand():
    assert "over $50K**, 73% likely" in income_guess({">50K": 11 / 15, "<=50K": 4 / 15})
    assert "$50K or less**, more than 99% likely" in income_guess({"<=50K": 0.996, ">50K": 0.004})
    assert "coin toss" in income_guess({">50K": 0.5, "<=50K": 0.5})
    assert "for certain: :orange[**$50K or less**]" in income_guess({"<=50K": 1.0})


@pytest.mark.parametrize(
    "value, short, full",
    [
        (48, "48", "48"),
        ("2829-15024", "2,829-15,024", "2,829-15,024"),
        ("9th | HS-grad", "9th or HS-grad", "9th or HS-grad"),
        ("a | b | c", "a or 2 others", "a, b, c"),
        (None, "Missing", "Missing"),
    ],
)
def test_readable_values(value, short, full):
    assert readable(value) == short
    assert readable(value, full=True) == full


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


@pytest.mark.parametrize(
    "share, text",
    [(0, "none"), (0.004, "fewer than 1"), (0.0665, "7"), (0.7712, "77"),
     (0.996, "more than 99"), (1, "100")],
)
def test_people_in_every_hundred(share, text):
    assert per_hundred(share) == text


def test_chart_and_table_agree():
    app = run(MONDRIAN)
    chart = app.echarts_chart[0]
    source = chart.datasets[chart.spec["dataset"]["source"]["name"]].set_index("Measure")
    table = comparison(app)
    for method in ("Deletion", "Mondrian"):
        assert source[method].map(pct).tolist() == table.loc[source.index, method].tolist()
