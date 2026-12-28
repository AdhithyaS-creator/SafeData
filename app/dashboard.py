"""
SafeData dashboard.

    streamlit run app/dashboard.py

The settings of the last run are kept in session state, and everything in the
results, including the CSV, is drawn from those rather than from the sidebar.
Slow steps are cached by their settings, so redrawing the page is quick.
"""

from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple
import random
import re
import sys

import pandas as pd
import streamlit as st

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from safedata.attacks.inference import exposed_share, highest_confidence, identified_share
from safedata.attacks.linkage import matching_records, singled_out_share
from safedata.core.kanon import enforce_k_anonymity, generalise
from safedata.core.ldiversity import enforce_l_diversity
from safedata.core.mondrian import MISSING, SEPARATOR, Mondrian
from safedata.core.profiler import DataProfiler
from safedata.core.publish import prepare_release
from safedata.core.qid_selector import analyse_qid_candidates
from safedata.core.risk import RiskAssessor
from safedata.core.utility import (
    categorical_tv_distance,
    information_loss,
    numeric_mean_std_error,
    suppression_rate,
)

DELETION = "Fixed bins + deletion"
MONDRIAN = "Mondrian (adaptive ranges)"
SHORT = {DELETION: "Deletion", MONDRIAN: "Mondrian"}

BASIC = "Basic (4 columns)"
NOT_INCOME = "All except income"
EVERY = "Every column (stress test)"
CUSTOM = "Custom"

RESULTS, DATASET = "Results", "Dataset"

BASIC_COLUMNS = ["age", "sex", "education", "native-country"]
SENSITIVE = "income"
HIGH_INCOME = ">50K"
L = 2

# Shares between 0 and 1, in the order they are shown.
MEASURES = {
    "deleted": "People removed",
    "lost": "Detail lost",
    "certain": "Incomes known for certain",
    "known": "Incomes known at 90% confidence or more",
    "identified": "High earners (over $50K) identified at 75% confidence or more",
    "confidence": "Highest confidence that someone is a high earner (over $50K)",
}


LIGHT, BALANCED, STRICT = "Light", "Balanced", "Strict"

# The value each preset gives to every control, by widget key.
PRESETS = {
    LIGHT: {
        "columns_mode": BASIC, "method": DELETION, "k": 5,
        "l_diversity": False, "t_closeness": False, "t": 0.5,
    },
    BALANCED: {
        "columns_mode": NOT_INCOME, "method": MONDRIAN, "k": 5,
        "l_diversity": True, "t_closeness": True, "t": 0.5,
    },
    STRICT: {
        "columns_mode": NOT_INCOME, "method": MONDRIAN, "k": 10,
        "l_diversity": True, "t_closeness": True, "t": 0.3,
    },
}
PRESET_NOTES = {
    LIGHT: "Protects 4 facts and leaves the other 8 as they are.",
    BALANCED: "Hides all 12 facts and limits guessing about income.",
    STRICT: "Hides all 12 facts in larger groups and limits guessing further.",
    CUSTOM: "Your own settings, chosen under Fine-tune.",
}

# Unique in the original data, and in a group of 10 to 20 in the Balanced release.
FIRST_PERSON = 14
FACTS_SHOWN = 6
MAX_ICONS = 40
INCOME_NAMES = {">50K": "over $50K", "<=50K": "$50K or less"}


class Settings(NamedTuple):
    # A tuple rather than a dataclass: Streamlit redefines this class on every
    # rerun, and dataclasses of different classes never compare equal.
    method: str
    columns: Tuple[str, ...]
    k: int
    l_diversity: bool
    t: Optional[float]


def pct(x: float) -> str:
    """One decimal place, without rounding a small value to 0% or a large one to 100%."""
    if 1e-9 < x < 0.001:
        return "<0.1%"
    if 0.999 < x < 1 - 1e-9:
        return ">99.9%"
    return f"{x * 100:.1f}%"


def per_hundred(x: float) -> str:
    """How many people in every 100, without rounding a small value to none."""
    if x == 0:
        return "none"
    if x < 0.01:
        return "fewer than 1"
    if 0.99 < x < 1:
        return "more than 99"
    return f"{x * 100:.0f}"


# ------------------------------------------
# DATA AND CACHED WORK
# ------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "adult.csv")


def known_facts() -> List[str]:
    """What the attacker knows about a person, whatever the release protects."""
    return [c for c in load_data().columns if c != SENSITIVE]


@st.cache_data
def dataset_profile() -> dict:
    return DataProfiler(load_data()).summary_dict()


@st.cache_data(show_spinner="Building the release...", max_entries=20)
def build_release(
    method: str, columns: Tuple[str, ...], k: int, l_diversity: bool, t: Optional[float]
) -> pd.DataFrame:
    """The release in source order, for measuring. t is ignored by the deletion method."""
    df, qids = load_data(), list(columns)
    if method == MONDRIAN:
        sensitive = SENSITIVE if l_diversity or t is not None else None
        return Mondrian(qids, k, sensitive, L if l_diversity else 1, t).fit(df).release()
    release = enforce_k_anonymity(df, qids=qids, k=k)
    if l_diversity:
        release, _ = enforce_l_diversity(release, qids, SENSITIVE, L=L)
    return release


@st.cache_data(max_entries=20)
def comparable_people(method: str, columns: Tuple[str, ...], k: int) -> pd.DataFrame:
    """Everyone, at the level of detail an attacker would compare with the release."""
    df = load_data()
    if method == MONDRIAN:
        return df  # exact values are compared with the published ranges
    # enforce_k_anonymity leaves data alone if it is already k-anonymous.
    already = RiskAssessor(df, list(columns)).equivalence_class_sizes().min() >= k
    return df if already else generalise(df)


def ranged_facts(method: str, columns: Tuple[str, ...]) -> List[str]:
    """The known facts that the release publishes as ranges or lists."""
    return [c for c in known_facts() if method == MONDRIAN and c in columns]


@st.cache_data
def original_singled_out() -> float:
    return singled_out_share(load_data(), load_data(), known_facts(), [])


@st.cache_data(show_spinner="Attacking the release...", max_entries=20)
def release_singled_out(
    method: str, columns: Tuple[str, ...], k: int, l_diversity: bool, t: Optional[float]
) -> float:
    """The share of everyone that the 12-fact attacker singles out correctly."""
    return singled_out_share(
        build_release(method, columns, k, l_diversity, t),
        comparable_people(method, columns, k),
        known_facts(),
        ranged_facts(method, columns),
    )


@st.cache_data(show_spinner="Measuring the release...", max_entries=20)
def measure_release(
    method: str, columns: Tuple[str, ...], k: int, l_diversity: bool, t: Optional[float]
) -> Dict[str, dict]:
    """Group sizes, and the shares in MEASURES. Deleted people count as safe."""
    df, qids = load_data(), list(columns)
    release = build_release(method, columns, k, l_diversity, t)
    general = release if method == MONDRIAN else comparable_people(method, columns, k)

    shares = {
        "deleted": suppression_rate(df, release),
        "lost": information_loss(df, general, release.index),
    }
    if SENSITIVE not in qids:
        kept = len(release) / len(df)
        earners = (df[SENSITIVE] == HIGH_INCOME).sum()
        kept_earners = (release[SENSITIVE] == HIGH_INCOME).sum() / earners
        known = exposed_share(release, qids, SENSITIVE, confidence=0.9)
        identified = identified_share(release, qids, SENSITIVE, HIGH_INCOME, 0.75)
        shares["certain"] = exposed_share(release, qids, SENSITIVE) * kept
        shares["known"] = known * kept
        shares["identified"] = identified * kept_earners
        shares["confidence"] = highest_confidence(release, qids, SENSITIVE, HIGH_INCOME)
    return {"risk": RiskAssessor(release, qids).risk_report(), "shares": shares}


@st.cache_data(max_entries=20)
def original_risk(columns: Tuple[str, ...]) -> dict:
    return RiskAssessor(load_data(), list(columns)).risk_report()


@st.cache_data(show_spinner="Preparing the release...", max_entries=5)
def published_release(
    method: str, columns: Tuple[str, ...], k: int, l_diversity: bool, t: Optional[float]
) -> pd.DataFrame:
    """The table to publish, which no longer shows the source order."""
    return prepare_release(build_release(method, columns, k, l_diversity, t))


@st.cache_data(show_spinner="Preparing the CSV...", max_entries=5)
def release_csv(
    method: str, columns: Tuple[str, ...], k: int, l_diversity: bool, t: Optional[float]
) -> bytes:
    release = published_release(method, columns, k, l_diversity, t)
    return release.to_csv(index=False).encode("utf-8")


@st.cache_data(max_entries=20)
def deletion_steps(columns: Tuple[str, ...], k: int, l_diversity: bool) -> dict:
    """The deletion method step by step: ranges only, then small groups deleted."""
    df, qids = load_data(), list(columns)
    ranges = enforce_k_anonymity(df, qids=qids, k=k, suppress=False)
    deleted = enforce_k_anonymity(df, qids=qids, k=k)
    steps = {"Ranges only": ranges, "Small groups deleted": deleted}
    changes = {}
    for name, step in steps.items():
        errors = numeric_mean_std_error(df, step, "hours-per-week")
        changes[name] = {
            f"TV distance: {col}": categorical_tv_distance(df, step, col)
            for col in ["education", "native-country", "income"]
        } | {
            "Error in mean hours per week": errors["mean_rel_error"],
            "Error in spread (standard deviation) of hours per week": errors["std_rel_error"],
        }
    return {
        "risk": {name: RiskAssessor(step, qids).risk_report() for name, step in steps.items()},
        "changes": changes,
        "l_diversity": enforce_l_diversity(deleted, qids, SENSITIVE, L=L)[1]
        if l_diversity
        else None,
    }


# ------------------------------------------
# SIDEBAR
# ------------------------------------------
def settings_from(controls, all_columns: List[str], suggested: List[str]) -> Settings:
    """The settings that a set of control values stands for."""
    columns = {
        BASIC: BASIC_COLUMNS,
        NOT_INCOME: [c for c in all_columns if c != SENSITIVE],
        EVERY: suggested,
    }.get(controls["columns_mode"])
    if columns is None:
        columns = controls.get("custom_columns", BASIC_COLUMNS)
    # Only Mondrian can apply t.
    use_t = controls["method"] == MONDRIAN and controls["t_closeness"]
    return Settings(
        controls["method"],
        tuple(columns),
        controls["k"],
        controls["l_diversity"],
        controls["t"] if use_t else None,
    )


def apply_preset() -> None:
    st.session_state.update(PRESETS.get(st.session_state["preset"], {}))


def show_sidebar(all_columns: List[str], suggested: List[str]) -> Tuple[Settings, bool]:
    """Draw the controls. Returns the chosen settings and whether Run was clicked."""
    state = st.session_state
    for key, value in PRESETS[BALANCED].items():
        state.setdefault(key, value)

    # Session state already holds the latest choices, so the preset can be named
    # before the controls below it are drawn.
    current = settings_from(state, all_columns, suggested)
    names = {settings_from(p, all_columns, suggested): name for name, p in PRESETS.items()}
    state["preset"] = names.get(current, CUSTOM)

    with st.sidebar:
        st.subheader("How much protection?", anchor=False)
        st.segmented_control(
            "How much protection?",
            list(PRESETS) + ([CUSTOM] if state["preset"] == CUSTOM else []),
            key="preset",
            required=True,
            on_change=apply_preset,
            label_visibility="collapsed",
            width="stretch",
        )
        st.caption(PRESET_NOTES[state["preset"]])
        with st.expander("Fine-tune", icon=":material/tune:", key="fine_tune"):
            show_controls(all_columns)
        clicked = st.button("Run Analysis", type="primary", width="stretch", key="run")
        st.divider()
        st.markdown(
            ":orange[:material/person:] Exposed  \n:blue[:material/person:] Hidden in a group"
        )
    return current, clicked


def show_controls(all_columns: List[str]) -> None:
    state = st.session_state
    st.radio("Columns to protect", [BASIC, NOT_INCOME, EVERY, CUSTOM], key="columns_mode")
    if state["columns_mode"] == CUSTOM:
        st.multiselect(
            "Choose columns",
            all_columns,
            default=BASIC_COLUMNS,
            key="custom_columns",
            persist_state="page",
        )
    st.radio("Method", [DELETION, MONDRIAN], key="method")
    st.slider(
        "k (smallest group size)", 2, 20, key="k",
        help="Everyone shares their protected values with at least k - 1 other people. "
        "A higher k hides people in larger groups but loses more detail.",
    )
    st.checkbox(
        "l-diversity (L = 2)", key="l_diversity",
        help="Every group must contain both income values, so nobody's income is "
        "certain from their group. It can still be very likely.",
    )
    if state["method"] == MONDRIAN:
        st.checkbox(
            "t-closeness", key="t_closeness", persist_state="page",
            help="Keeps each group's mix of incomes close to everyone's, which limits "
            "how confidently an income can be guessed.",
        )
        if state["t_closeness"]:
            st.slider(
                "t (lower is stricter)", 0.05, 0.75, step=0.05, key="t", persist_state="page"
            )


# ------------------------------------------
# FOLLOW ONE PERSON
# ------------------------------------------
class Matches(NamedTuple):
    values: Dict[str, object]  # what the table says about the person
    count: int  # records that could be theirs
    incomes: Dict[str, int]  # how many of those records publish each income


def find_matches(
    table: pd.DataFrame, people: pd.DataFrame, person: int, ranged: List[str]
) -> Optional[Matches]:
    """
    The records that could be this person, to an attacker who knows the 12 facts.

    people holds everyone at the detail an attacker compares with. The table's
    index must still say who each record is, so this needs the output of
    build_release, never the published table. Returns None if they were deleted.
    """
    if person not in table.index:
        return None
    facts = known_facts()
    matches = matching_records(table, people.loc[person], facts, ranged)
    values = {c: table.at[person, c] for c in facts}
    return Matches(values, len(matches), matches[SENSITIVE].value_counts().to_dict())


def readable(value: object, full: bool = False) -> str:
    """A value or published range in plain words. Long lists are cut unless full."""
    if pd.isna(value):
        return MISSING
    options = re.sub(r"\d{4,}", lambda m: f"{int(m[0]):,}", str(value)).split(SEPARATOR)
    if len(options) < 3:
        return " or ".join(options)
    return ", ".join(options) if full else f"{options[0]} or {len(options) - 1} others"


def income_name(value: str) -> str:
    return INCOME_NAMES.get(value, value)


def income_result(incomes: Dict[str, int]) -> str:
    """What the matching records give away about income, from published values only."""
    total = sum(incomes.values())
    # A record that lists several incomes does not say which one is right.
    says = {v: n for v, n in incomes.items() if SEPARATOR not in v}
    unsure = total - sum(says.values())
    if not says:
        return "None of these records says which income is right."
    ranked = sorted(says, key=says.get, reverse=True)
    best = income_name(ranked[0])
    if unsure:
        rest = [f"{says[v]:,} say {income_name(v)}" for v in ranked[1:]]
        rest.append(f"{unsure:,} could be either")
        end = f", {rest[0]}, and {rest[1]}" if len(rest) == 2 else f", and {rest[0]}"
        return f"{says[ranked[0]]:,} of {total:,} matching records say **{best}**{end}."
    if len(says) == 1:
        return (
            f"All {total:,} matching records say :orange[**{best}**], "
            "so the attacker knows it for certain."
        )
    if says[ranked[0]] == says[ranked[1]]:
        return "Their incomes are evenly split, so a guess is no better than a coin toss."
    share = says[ranked[0]] / total
    likely = "more than 99" if share > 0.99 else f"{share * 100:.0f}"
    return f"Best guess at income: **{best}**, {likely}% likely."


def show_matches(found: Matches, facts: List[str], notes: Dict[str, str]) -> None:
    """notes holds what to say after a fact, if anything."""
    lines = [f"{fact_name(c)}: **{readable(found.values[c])}**{notes.get(c, '')}" for c in facts]
    st.markdown("  \n".join(lines))
    exposed = found.count == 1
    icons = " ".join([":material/person:"] * min(found.count, MAX_ICONS))
    st.markdown(f"### :{'orange' if exposed else 'blue'}[{icons}]", anchors=False)
    if found.count > MAX_ICONS:
        st.caption(f"and {found.count - MAX_ICONS:,} more")
    if not exposed:
        st.markdown(
            f"**{found.count:,} matches.** The attacker cannot tell which one is them. "
            + income_result(found.incomes)
        )
        return
    income = next(iter(found.incomes))
    if SEPARATOR in income:
        end = ". Their record does not say which income is right."
    else:
        end = f", and their income: :orange[**{income_name(income)}**]."
    st.markdown(f"**1 match.** The attacker has found them{end}")


def fact_name(column: str) -> str:
    return column.replace("-", " ").capitalize()


def another_person() -> None:
    st.session_state["person"] = random.choice(load_data().index.tolist())


def facts_to_show(facts: List[str], protected: List[str], changed: List[str]) -> List[str]:
    """
    A few facts, in the order of the data. Changed facts are chosen first, and
    when some facts are not protected, both kinds are shown.
    """
    ranked = sorted(facts, key=lambda c: c not in changed)
    kept = [c for c in ranked if c in protected]
    others = [c for c in ranked if c not in protected]
    n_others = max(min(len(others), FACTS_SHOWN // 2), FACTS_SHOWN - len(kept))
    chosen = kept[: FACTS_SHOWN - n_others] + others[:n_others]
    return [c for c in facts if c in chosen]


def show_person(settings: Settings) -> None:
    """What an attacker who knows 12 facts about one person learns from the release."""
    st.subheader("Follow one person", anchor=False)
    if SENSITIVE in settings.columns:
        st.caption(
            "Income is a protected column here, so l-diversity and t-closeness do not apply, "
            "and matching records can still give it away."
        )
    person = st.session_state.setdefault("person", FIRST_PERSON)
    df, facts = load_data(), known_facts()
    before = find_matches(df, df, person, [])
    # In source order, where the index still says who each record is.
    after = find_matches(
        build_release(*settings),
        comparable_people(settings.method, settings.columns, settings.k),
        person,
        ranged_facts(settings.method, settings.columns),
    )

    protected = [c for c in facts if c in settings.columns]
    changed = [
        c for c in facts if after and readable(before.values[c]) != readable(after.values[c])
    ]
    status = {}
    if len(protected) < len(facts):
        for c in facts:
            # Deletion widens age and country even when they are not protected.
            open_status = "not protected" if c in changed else "published unchanged"
            status[c] = "protected" if c in protected else open_status
    shown = facts_to_show(facts, protected, changed)

    left, right = st.columns(2, gap="medium")
    with left.container(border=True, height="stretch", key="original_card"):
        st.markdown("**Original data**")
        show_matches(before, shown, {})
    with right.container(border=True, height="stretch", key="release_card"):
        st.markdown("**This release**")
        if after is None:
            st.markdown(
                "**Deleted.** This person was removed, so the attacker cannot find them "
                "here. Anyone using the data loses their record too."
            )
        else:
            show_matches(after, shown, {c: f" ({text})" for c, text in status.items()})

    st.button(
        "Try another person", icon=":material/shuffle:", on_click=another_person,
        key="another_person",
    )
    table = {
        "Original data": [readable(before.values[c], True) for c in facts],
        "This release": [readable(after.values[c], True) if after else "Deleted" for c in facts],
    }
    if status and after:
        table["Status"] = [status[c].capitalize() for c in facts]
    with st.expander(f"All {len(facts)} facts in full", key="all_facts"):
        st.table(
            pd.DataFrame(table, index=[fact_name(c) for c in facts]),
            alt="Every fact the attacker knows about this person, before and after",
        )


# ------------------------------------------
# RESULTS
# ------------------------------------------
def describe(settings: Settings) -> str:
    n = len(settings.columns)
    parts = [
        f"**{settings.method}**",
        f"{n} protected column{'s' if n != 1 else ''}",
        f"k = {settings.k}",
        f"L = {L}" if settings.l_diversity else "no l-diversity",
    ]
    if settings.t is not None:
        parts.append(f"t = {settings.t:g}")
    return " · ".join(parts)


def show_warnings(settings: Settings) -> Settings:
    """Explain settings that cannot apply, and return the ones that were used."""
    if SENSITIVE in settings.columns:
        for name, on in [
            ("l-diversity", settings.l_diversity),
            ("t-closeness", settings.t is not None),
        ]:
            if on:
                st.warning(f"`income` is a protected column, so {name} on income does not apply.")
        return settings._replace(l_diversity=False, t=None)
    if settings.t is not None and not settings.l_diversity:
        st.warning(
            "t-closeness is on without l-diversity, so some incomes may still be fully certain."
        )
    return settings


def show_answer(settings: Settings) -> None:
    """The main result in one sentence, for the same attacker whatever the settings."""
    facts = known_facts()
    before, after = (
        f":{'orange' if x else 'blue'}[{per_hundred(x)}]"
        for x in (original_singled_out(), release_singled_out(*settings))
    )
    st.header(
        f"Of every 100 people, an attacker who knows {len(facts)} facts about them could "
        f"single out {before}. In this release: {after}.",
        anchor=False,
    )
    open_facts = [c for c in facts if c not in settings.columns]
    if not open_facts:
        note = f"This release protects all {len(facts)} facts."
    else:
        n = len(open_facts)
        # Deletion widens age and country even when they are not protected.
        widened = settings.method == DELETION and {"age", "native-country"} & set(open_facts)
        note = (
            f"This release protects {len(facts) - n} of the {len(facts)} facts. The other {n} "
            f"{'is' if n == 1 else 'are'} {'not protected' if widened else 'published unchanged'}."
        )
    st.caption(
        f"{note} This result does not mean the release is risk-free. The attacker could "
        "still guess some incomes: see below."
    )


def show_cost(settings: Settings, measured: dict) -> None:
    st.subheader("What it cost", anchor=False)
    shares = measured["shares"]
    with st.container(horizontal=True, key="cost"):
        st.metric("People removed", pct(shares["deleted"]), border=True)
        st.metric(
            "Detail lost", pct(shares["lost"]), border=True,
            help="From 0% (published exactly) to 100% (nothing left), averaged over all "
            "columns. People who were removed count as fully lost.",
        )
        if "confidence" in shares:
            st.metric(
                "Best an attacker can do on a high income", pct(shares["confidence"]),
                border=True,
                help="The most certain an attacker can be, from the protected columns, that "
                "any one person earns over $50K. Lower is better.",
            )
    if "confidence" in shares and not set(known_facts()) <= set(settings.columns):
        st.caption("The income figure assumes an attacker who knows only the protected columns.")


def show_comparison(settings: Settings) -> None:
    """Both methods on the same data and settings."""
    st.subheader("Method comparison")
    st.markdown(describe(settings))
    st.caption("Protected: " + ", ".join(settings.columns))
    measured = {
        DELETION: measure_release(*settings._replace(method=DELETION, t=None)),
        MONDRIAN: measure_release(*settings._replace(method=MONDRIAN)),
    }
    shares = {SHORT[m]: result["shares"] for m, result in measured.items()}
    names = [name for key, name in MEASURES.items() if key in shares["Deletion"]]
    chart = pd.DataFrame({"Measure": names})
    for method, values in shares.items():
        chart[method] = list(values.values())
        chart[f"{method} (rounded)"] = [pct(v) for v in values.values()]

    if "known" in shares["Deletion"]:
        st.markdown(
            "The income measures here assume an attacker who knows **only the protected "
            f"columns**. The results above use one who always knows {len(known_facts())} facts."
        )
    st.echarts_chart(
        {
            "legend": {"top": 0, "left": 0},
            "grid": {"left": 0, "right": 56, "top": 36, "bottom": 0, "containLabel": True},
            "dataset": {"source": chart},
            "xAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
            "yAxis": {
                "type": "category",
                "inverse": True,
                "axisLabel": {"width": 230, "overflow": "break"},
            },
            "series": [
                {
                    "type": "bar",
                    "name": method,
                    "encode": {"x": method, "y": "Measure"},
                    "label": {
                        "show": True,
                        "position": "right",
                        "formatter": f"{{@{method} (rounded)}}",
                    },
                }
                for method in shares
            ],
        },
        height=70 + 56 * len(names),
        key="comparison_chart",
        alt="Privacy and cost measures for deletion and Mondrian: "
        + "; ".join(
            f"{r['Measure']}, {r['Deletion (rounded)']} against {r['Mondrian (rounded)']}"
            for r in chart.to_dict("records")
        ),
    )

    table = chart[["Deletion (rounded)", "Mondrian (rounded)"]].set_axis(names)
    table.columns = list(shares)
    risks = [result["risk"] for result in measured.values()]
    table.loc["Records released"] = [f"{r['records']:,}" for r in risks]
    table.loc["Groups"] = [f"{r['num_equivalence_classes']:,}" for r in risks]
    if settings.t is not None:
        table.loc["t-closeness"] = ["not applied", f"t = {settings.t:g}"]
    st.table(table, alt="The same measures as numbers, with one column per method")
    if settings.t is not None:
        st.caption(f"t = {settings.t:g} applies to Mondrian only.")
    st.caption(
        "Lower is better for every percentage. Mondrian keeps more detail, so columns left "
        "unprotected matter more."
    )


def show_unprotected(settings: Settings) -> None:
    st.subheader("Columns not protected")
    others = [c for c in load_data().columns if c not in settings.columns]
    if not others:
        st.markdown("None. Every column was protected.")
        return
    st.markdown(", ".join(f"`{c}`" for c in others))
    st.caption(
        "These are released unchanged. An attacker may know them and use them to "
        "single people out or learn more about them."
    )


def show_release(settings: Settings) -> None:
    st.subheader("Release")
    release = published_release(*settings)
    st.dataframe(
        release.head(50), hide_index=True, height=300, key="preview",
        alt="The first 50 records of the release",
    )
    st.caption(
        f"First 50 of {len(release):,} records, sorted by their published values so that "
        "the original row order is not released."
    )
    st.download_button(
        "Download CSV",
        release_csv(*settings),
        "safedata_release.csv",
        "text/csv",
        icon=":material/download:",
        on_click="ignore",
        key="download",
    )


def risk_table(risks: Dict[str, dict]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            name: {
                "Records": f"{r['records']:,}",
                "Groups": f"{r['num_equivalence_classes']:,}",
                "Smallest group": f"{r['min_equiv_class_size']:,}",
                "Average group": f"{r['avg_equiv_class_size']:,.1f}",
                "Largest group": f"{r['max_equiv_class_size']:,}",
                "Unique people (protected columns only)": pct(r["uniqueness_ratio"]),
            }
            for name, r in risks.items()
        }
    )


def show_details(settings: Settings, measured: dict) -> None:
    risks = {"Original": original_risk(settings.columns)}
    steps = None
    if settings.method == DELETION:
        steps = deletion_steps(settings.columns, settings.k, settings.l_diversity)
        risks |= steps["risk"]
    if steps is None or settings.l_diversity:
        risks["Release"] = measured["risk"]

    with st.expander("Details", key="details"):
        st.markdown("**Group sizes**")
        st.table(risk_table(risks), alt="Group sizes in the original data and at each step")
        st.caption("A group is everyone who shares the same values in the protected columns.")
        if steps is None:
            return

        st.markdown("**Change from the original data**")
        changes = pd.DataFrame(steps["changes"]).map(pct)
        st.table(changes, alt="How far each step moves the data from the original")
        st.caption(
            "TV distance runs from 0% (same mix of values) to 100% (nothing in common). "
            "Replacing countries with US or Non-US counts as a change. Measured before l-diversity."
        )
        report = steps["l_diversity"]
        if report:
            st.markdown("**l-diversity**")
            rows = {
                "Groups checked": f"{report['total_groups']:,}",
                f"Groups with fewer than {L} income values": f"{report['violating_groups']:,}",
                "Share of groups deleted": pct(report["violation_ratio"]),
                "Records before": f"{report['records_before']:,}",
                "Records after": f"{report['records_after']:,}",
                "Records deleted": f"{report['records_removed']:,}",
                "Share of records deleted at this step": pct(report["suppression_rate"]),
            }
            st.table(
                pd.DataFrame({"l-diversity step": rows}),
                alt="What the l-diversity step checked and deleted",
            )


def show_results(current: Settings) -> None:
    last = Settings(*st.session_state["last_run"])
    if last != current:
        st.info("Settings changed. Run again to update.")
    used = show_warnings(last)

    measured = measure_release(*used)
    show_answer(used)
    show_person(used)
    show_cost(used, measured)
    show_comparison(used)
    show_unprotected(used)
    show_release(used)
    show_details(used, measured)


# ------------------------------------------
# DATASET
# ------------------------------------------
def show_dataset() -> None:
    df, profile = load_data(), dataset_profile()
    with st.container(horizontal=True):
        st.metric("Records", f"{profile['rows']:,}", border=True)
        st.metric("Columns", profile["cols"], border=True)
        st.metric("File", "adult.csv", border=True)

    st.subheader("Which columns could identify people?")
    st.caption(
        "Based only on how many different values a column has and how many are missing. "
        "Deciding what to protect is still a judgement about what an attacker could know."
    )
    groups = analyse_qid_candidates(df, profile["suggested_qids"])
    verdicts = {
        "strong_candidates": "Strong candidate",
        "weak_candidates": "Weak or optional",
        "avoid_as_qid": "Avoid",
    }
    verdict = {row["column"]: verdicts[g] for g, rows in groups.items() for row in rows}
    st.dataframe(
        pd.DataFrame(
            {
                "Column": df.columns,
                "As a protected column": [verdict.get(c, "Not suggested") for c in df.columns],
                "Different values": [profile["unique"][c] for c in df.columns],
                "Missing values": [profile["missing"][c] for c in df.columns],
                "Share missing": [pct(profile["missing"][c] / len(df)) for c in df.columns],
            }
        ),
        hide_index=True,
        height="content",
        column_config={
            "Different values": st.column_config.NumberColumn(format="localized"),
            "Missing values": st.column_config.NumberColumn(format="localized"),
        },
        key="columns_table",
        alt="How suitable each column is as a protected column",
    )


# ------------------------------------------
# STREAMLIT MAIN UI
# ------------------------------------------
def main():
    st.set_page_config(
        page_title="SafeData",
        page_icon=":material/shield_person:",
        layout="wide",
        initial_sidebar_state=360,  # wide enough for the presets and Custom on one row
    )
    st.title("SafeData", anchor=False)

    st.session_state.setdefault("view", RESULTS)
    current, clicked = show_sidebar(list(load_data().columns), dataset_profile()["suggested_qids"])
    st.session_state.setdefault("last_run", tuple(current))  # Balanced on first load
    if clicked and current.columns:
        st.session_state["last_run"] = tuple(current)
        st.session_state["view"] = RESULTS

    view = st.segmented_control(
        "View", [RESULTS, DATASET], key="view", required=True, label_visibility="collapsed"
    )
    if clicked and not current.columns:
        st.error("Choose at least one column to protect.")

    if view == DATASET:
        show_dataset()
    else:
        show_results(current)


if __name__ == "__main__":
    main()
