"""
SafeData dashboard.

    streamlit run app/dashboard.py

The settings of the last run are kept in session state, and everything in the
results, including the CSV, is drawn from those rather than from the sidebar.
Slow steps are cached by their settings, so redrawing the page is quick.
"""

from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple
import sys

import pandas as pd
import streamlit as st

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from safedata.attacks.inference import exposed_share, highest_confidence, identified_share
from safedata.core.kanon import enforce_k_anonymity, generalise
from safedata.core.ldiversity import enforce_l_diversity
from safedata.core.mondrian import Mondrian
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
    "deleted": "Records deleted",
    "lost": "Information lost",
    "certain": "Incomes known for certain",
    "known": "Incomes known at 90% confidence or more",
    "identified": "High earners (over $50K) identified at 75% confidence or more",
    "confidence": "Highest confidence that someone is a high earner (over $50K)",
}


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


# ------------------------------------------
# DATA AND CACHED WORK
# ------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "adult.csv")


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


@st.cache_data(show_spinner="Measuring the release...", max_entries=20)
def measure_release(
    method: str, columns: Tuple[str, ...], k: int, l_diversity: bool, t: Optional[float]
) -> Dict[str, dict]:
    """Group sizes, and the shares in MEASURES. Deleted people count as safe."""
    df, qids = load_data(), list(columns)
    release = build_release(method, columns, k, l_diversity, t)
    general = release
    if method == DELETION:
        # enforce_k_anonymity leaves data alone if it is already k-anonymous.
        already = RiskAssessor(df, qids).equivalence_class_sizes().min() >= k
        general = df if already else generalise(df)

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
def show_sidebar(all_columns: List[str], suggested: List[str]) -> Tuple[Settings, bool]:
    """Draw the controls. Returns the chosen settings and whether Run was clicked."""
    with st.sidebar:
        st.subheader("Columns to protect")
        choice = st.radio(
            "Columns to protect",
            [BASIC, NOT_INCOME, EVERY, CUSTOM],
            key="columns_mode",
            label_visibility="collapsed",
        )
        columns = {
            BASIC: BASIC_COLUMNS,
            NOT_INCOME: [c for c in all_columns if c != SENSITIVE],
            EVERY: suggested,
        }.get(choice)
        if columns is None:
            columns = st.multiselect(
                "Choose columns",
                all_columns,
                default=BASIC_COLUMNS,
                key="custom_columns",
                persist_state="page",
            )

        st.subheader("Method")
        method = st.radio(
            "Method", [DELETION, MONDRIAN], key="method", label_visibility="collapsed"
        )

        st.subheader("Protection level")
        k = st.slider(
            "k (smallest group size)", 2, 20, 5, key="k",
            help="Everyone shares their protected values with at least k - 1 other people. "
            "A higher k hides people in larger groups but loses more detail.",
        )
        l_diversity = st.checkbox(
            "l-diversity (L = 2)", key="l_diversity",
            help="Every group must contain both income values, so nobody's income is "
            "certain from their group. It can still be very likely.",
        )
        t = None
        if method == MONDRIAN:  # only Mondrian can apply t
            if st.checkbox(
                "t-closeness", key="t_closeness", persist_state="page",
                help="Keeps each group's mix of incomes close to everyone's, which limits "
                "how confidently an income can be guessed.",
            ):
                t = st.slider(
                    "t (lower is stricter)", 0.05, 0.75, 0.5, step=0.05,
                    key="t", persist_state="page",
                )

        clicked = st.button("Run Analysis", type="primary", width="stretch", key="run")
    return Settings(method, tuple(columns), k, l_diversity, t), clicked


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


def show_headlines(settings: Settings, measured: dict) -> None:
    before = original_risk(settings.columns)["uniqueness_ratio"]
    shares = measured["shares"]
    with st.container(horizontal=True, key="headlines"):
        st.metric(
            "Unique before", pct(before), border=True,
            help="People whose combination of protected values nobody else has, "
            "in the original data.",
        )
        st.metric(
            "Unique after", pct(measured["risk"]["uniqueness_ratio"]), border=True,
            help="The same count in the release. k-anonymity always brings this to zero, "
            "so it says nothing about columns that were not protected.",
        )
        st.metric("Records deleted", pct(shares["deleted"]), border=True)
        st.metric(
            "Information lost", pct(shares["lost"]), border=True,
            help="From 0% (published exactly) to 100% (nothing left), averaged over all "
            "columns. Deleted records count as fully lost.",
        )
        if "confidence" in shares:
            st.metric(
                "Highest confidence, over $50K", pct(shares["confidence"]), border=True,
                help="The most certain an attacker can be, from the protected columns, that "
                "any one person is a high earner.",
            )
    st.caption("Unique people are counted on the protected columns only.")


def show_comparison(settings: Settings) -> None:
    """Both methods on the same data and settings."""
    st.subheader("Method comparison")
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
    notes = ["Lower is better for every percentage."]
    if "known" in shares["Deletion"]:
        notes.append("Income measures assume the attacker knows only the protected columns.")
    notes.append("Mondrian keeps more detail, so columns left unprotected matter more.")
    st.caption(" ".join(notes))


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
                "Unique people": pct(r["uniqueness_ratio"]),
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
    last = st.session_state.get("last_run")
    if last is None:
        st.info(
            "1. In the sidebar, choose the columns an attacker could know.\n"
            "2. Choose a method and how strong the protection should be.\n"
            "3. Select **Run Analysis**.\n\n"
            "You will see what the release protects, what it costs and how the two methods "
            "compare. You can then download the release as a CSV.",
            title="How to start",
        )
        return

    last = Settings(*last)
    if last != current:
        st.info("Settings changed. Run again to update.")
    st.markdown(describe(last))
    used = show_warnings(last)
    st.caption("Protected: " + ", ".join(used.columns))

    measured = measure_release(*used)
    show_headlines(used, measured)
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
    st.set_page_config(page_title="SafeData", page_icon=":material/shield_person:", layout="wide")
    st.title("SafeData", anchor=False)
    st.caption("See what anonymising a dataset protects, and what it costs.")

    st.session_state.setdefault("view", RESULTS)
    current, clicked = show_sidebar(list(load_data().columns), dataset_profile()["suggested_qids"])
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
