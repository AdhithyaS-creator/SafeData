from pathlib import Path
from typing import Optional
import sys
import pandas as pd
import streamlit as st

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from safedata.core.profiler import DataProfiler
from safedata.core.risk import RiskAssessor
from safedata.core.kanon import enforce_k_anonymity, generalise
from safedata.core.mondrian import Mondrian
from safedata.attacks.inference import exposed_share, highest_confidence, identified_share
from safedata.core.utility import (
    information_loss,
    suppression_rate,
    categorical_tv_distance,
    numeric_mean_std_error,
)
from safedata.core.qid_selector import analyse_qid_candidates
from safedata.core.ldiversity import enforce_l_diversity

SUPPRESSION = "Fixed bins + deletion"
MONDRIAN = "Mondrian (adaptive ranges)"
SENSITIVE = "income"
HIGH_INCOME = ">50K"


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


@st.cache_data
def load_data() -> pd.DataFrame:
    data_path = ROOT / "data" / "adult.csv"
    return pd.read_csv(data_path)


# ------------------------------------------
# SECTION: DATASET PROFILE
# ------------------------------------------
def show_profile(df: pd.DataFrame) -> dict:
    profiler = DataProfiler(df)
    summary = profiler.summary_dict()

    st.subheader("Dataset Profile")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", summary["rows"])
    c2.metric("Columns", summary["cols"])
    c3.metric("File", "adult.csv")

    with st.expander("Missing values per column"):
        st.dataframe(
            pd.DataFrame.from_dict(
                summary["missing"], orient="index", columns=["missing"]
            )
        )

    with st.expander("Unique values per column"):
        st.dataframe(
            pd.DataFrame.from_dict(
                summary["unique"], orient="index", columns=["nunique"]
            )
        )

    st.markdown("Suggested QIDs (statistical candidates inferred from uniqueness):")
    st.code(summary["suggested_qids"])

    return summary


# ------------------------------------------
# SECTION: QID CANDIDATE ANALYSIS
# ------------------------------------------
def show_qid_analysis(df: pd.DataFrame, suggested_qids):
    st.subheader("QID Candidate Analysis")

    st.caption(
        "Columns are grouped based on re-identification potential and data quality. "
        "This is a data-driven recommendation — final QIDs are policy-driven."
    )

    qid_analysis = analyse_qid_candidates(df, suggested_qids)

    strong = qid_analysis["strong_candidates"]
    weak = qid_analysis["weak_candidates"]
    avoid = qid_analysis["avoid_as_qid"]

    st.markdown("Strong candidates (high uniqueness & low missingness):")
    if strong:
        st.dataframe(pd.DataFrame(strong))
    else:
        st.info("No strong candidates detected.")

    st.markdown("Weak / optional candidates:")
    if weak:
        st.dataframe(pd.DataFrame(weak))
    else:
        st.info("No weak candidates detected.")

    st.markdown("Columns to avoid as QIDs:")
    if avoid:
        st.dataframe(pd.DataFrame(avoid))
    else:
        st.info("No avoid-as-QID columns detected.")

    return qid_analysis


# ------------------------------------------
# CORE PIPELINE RUNNER
# ------------------------------------------
def show_risk(risk: dict) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", risk["records"])
    c2.metric("Equivalence Classes", risk["num_equivalence_classes"])
    c3.metric("Uniqueness", pct(risk["uniqueness_ratio"]))

    c4, c5, c6 = st.columns(3)
    c4.metric("Avg Class Size", f"{risk['avg_equiv_class_size']:.2f}")
    c5.metric("Min Class Size", risk["min_equiv_class_size"])
    c6.metric("Max Class Size", risk["max_equiv_class_size"])


@st.cache_data(show_spinner="Running Mondrian...")
def mondrian_release(
    df, qids, k_value: int, enable_ldiv: bool, t: Optional[float] = None
) -> pd.DataFrame:
    sensitive = SENSITIVE if enable_ldiv or t is not None else None
    return Mondrian(qids, k_value, sensitive, 2 if enable_ldiv else 1, t).fit(df).release()


def income_measures(df, release, qids) -> dict:
    """What an attacker learns about income. Deleted people count as safe."""
    kept = len(release) / len(df)
    kept_earners = (release[SENSITIVE] == HIGH_INCOME).sum() / (df[SENSITIVE] == HIGH_INCOME).sum()
    known = exposed_share(release, qids, SENSITIVE, confidence=0.9)
    identified = identified_share(release, qids, SENSITIVE, HIGH_INCOME, 0.75)
    return {
        "People whose income is revealed": pct(exposed_share(release, qids, SENSITIVE) * kept),
        "Income known at ≥90% confidence": pct(known * kept),
        ">50K earners identified at ≥75%": pct(identified * kept_earners),
        "Highest confidence of >50K": pct(
            highest_confidence(release, qids, SENSITIVE, HIGH_INCOME)
        ),
    }


def show_comparison(
    df, qids, k_value: int, enable_ldiv: bool, t: Optional[float] = None
) -> None:
    """Both methods on the same data and settings."""
    deleted = enforce_k_anonymity(df, qids=qids, k=k_value)
    if enable_ldiv:
        deleted, _ = enforce_l_diversity(deleted, qids, SENSITIVE, L=2)
    ranges = mondrian_release(df, qids, k_value, enable_ldiv, t)

    # enforce_k_anonymity leaves data alone if it is already k-anonymous.
    already = RiskAssessor(df, qids).equivalence_class_sizes().min() >= k_value
    fixed = df if already else generalise(df)

    rows = []
    for name, release, general in [
        (SUPPRESSION, deleted, fixed),
        (MONDRIAN, ranges, ranges),
    ]:
        row = {"Method": name}
        if t is not None:
            row["t-closeness"] = f"t = {t:g}" if name == MONDRIAN else "not applied"
        row |= {
            "Records deleted": pct(suppression_rate(df, release)),
            "Information lost": pct(information_loss(df, general, release.index)),
            "Groups": RiskAssessor(release, qids).risk_report()["num_equivalence_classes"],
        }
        if SENSITIVE not in qids:
            row |= income_measures(df, release, qids)
        rows.append(row)

    with st.container(border=True):
        st.markdown(f"### Method Comparison (k = {k_value}, L = {2 if enable_ldiv else 1})")
        st.table(pd.DataFrame(rows).set_index("Method"))
        if t is not None:
            st.caption(f"t = {t:g} applies to the Mondrian row only.")
        st.caption(
            "Mondrian keeps more detail, so columns you do not select as QIDs matter more. "
            "Select every column an attacker could know, and turn on l-diversity."
        )


def run_mondrian(
    df, qids, k_value: int, enable_ldiv: bool, t: Optional[float] = None
) -> pd.DataFrame:
    release = mondrian_release(df, qids, k_value, enable_ldiv, t)
    label = f"k = {k_value}" + (", L = 2" if enable_ldiv else "")
    label += f", t = {t:g}" if t is not None else ""
    with st.container(border=True):
        st.markdown(f"### Mondrian (Final Released Dataset) — {label}")
        show_risk(RiskAssessor(release, qids).risk_report())
        c1, c2 = st.columns(2)
        c1.metric("Records Deleted", pct(suppression_rate(df, release)))
        c2.metric("Information Lost", pct(information_loss(df, release, release.index)))
        st.markdown("Preview of Final Anonymised Data")
        st.dataframe(release.head(50))
    return release


def run_pipeline(
    df,
    qids,
    k_value: int,
    enable_ldiv: bool,
    method: str = SUPPRESSION,
    t: Optional[float] = None,
):
    st.subheader("Risk–Utility Analysis")

    if not qids:
        st.error("No QIDs selected.")
        return None

    st.markdown(f"**Active QIDs:** `{qids}`")
    st.markdown(f"**k-anonymity parameter:** `{k_value}`")

    if enable_ldiv and SENSITIVE in qids:
        st.warning("`income` is one of the QIDs, so l-diversity on income does not apply.")
        enable_ldiv = False

    if t is not None and SENSITIVE in qids:
        st.warning("`income` is one of the QIDs, so t-closeness on income does not apply.")
        t = None

    if t is not None and not enable_ldiv:
        st.warning(
            "t-closeness is on without l-diversity, so some incomes may still be fully certain."
        )

    # ---------- 1) RAW RISK ----------
    assessor_raw = RiskAssessor(df, qids)
    risk_raw = assessor_raw.risk_report()

    with st.container(border=True):
        st.markdown("### Raw Data — Baseline Re-identification Risk")

        show_risk(risk_raw)

        st.caption("Baseline risk prior to anonymisation.")

    if method == MONDRIAN:
        release = run_mondrian(df, qids, k_value, enable_ldiv, t)
        show_comparison(df, qids, k_value, enable_ldiv, t)
        return release

    # ---------- 2) K-ANON (GENERALISATION ONLY) ----------
    df_k_gen = enforce_k_anonymity(df, qids=qids, k=k_value, suppress=False)
    assessor_gen = RiskAssessor(df_k_gen, qids)
    risk_gen = assessor_gen.risk_report()

    suppr_gen = suppression_rate(df, df_k_gen)

    tv_gen_rows = [
        {
            "column": col,
            "tv_distance (%)": categorical_tv_distance(df, df_k_gen, col) * 100,
        }
        for col in ["education", "native-country", "income"]
        if col in df.columns
    ]

    num_err_gen = numeric_mean_std_error(df, df_k_gen, "hours-per-week")

    with st.container(border=True):
        st.markdown(f"### K-Anonymity — Generalisation Only (k = {k_value})")

        show_risk(risk_gen)

        st.markdown("**Utility vs Raw (after generalisation)**")
        st.metric("Suppression", pct(suppr_gen))

        with st.expander("Categorical TV Distance (Generalised vs Raw)"):
            st.table(pd.DataFrame(tv_gen_rows))

        c1, c2 = st.columns(2)
        c1.metric("Mean Error (hours/week)", pct(num_err_gen["mean_rel_error"]))
        c2.metric("Std Error (hours/week)", pct(num_err_gen["std_rel_error"]))

    # ---------- 3) K-ANON + SUPPRESSION (FINAL) ----------
    df_k_sup = enforce_k_anonymity(df, qids=qids, k=k_value, suppress=True)
    assessor_sup = RiskAssessor(df_k_sup, qids)
    risk_sup = assessor_sup.risk_report()

    suppr_final_raw = suppression_rate(df, df_k_sup)
    suppr_final_gen = suppression_rate(df_k_gen, df_k_sup)

    tv_sup_rows = [
        {
            "column": col,
            "tv_distance (%)": categorical_tv_distance(df, df_k_sup, col) * 100,
        }
        for col in ["education", "native-country", "income"]
        if col in df.columns
    ]

    num_err_sup = numeric_mean_std_error(df, df_k_sup, "hours-per-week")

    with st.container(border=True):
        st.markdown(f"### K-Anonymity + Suppression (Final Released Dataset) — k = {k_value}")

        show_risk(risk_sup)

        st.markdown("**Suppression Impact**")
        c1, c2 = st.columns(2)
        c1.metric("Suppression vs Raw", pct(suppr_final_raw))
        c2.metric("Suppression vs Generalised", pct(suppr_final_gen))

        with st.expander("Categorical TV Distance (Final vs Raw)"):
            st.table(pd.DataFrame(tv_sup_rows))

        c1, c2 = st.columns(2)
        c1.metric("Mean Error (hours/week)", pct(num_err_sup["mean_rel_error"]))
        c2.metric("Std Error (hours/week)", pct(num_err_sup["std_rel_error"]))

        st.markdown("Preview of Final Anonymised Data")
        st.dataframe(df_k_sup.head(50))

    # ---------- 4) OPTIONAL L-DIVERSITY ----------
    if enable_ldiv:
        st.markdown("----")

        with st.container(border=True):
            st.markdown("### L-Diversity (Distinct) — Sensitive Attribute = income")

            df_ldiv, l_report = enforce_l_diversity(
                df_k_sup,
                qids=qids,
                sensitive_attr="income",
                L=2,
                suppress=True,
            )

            st.json(l_report)

            st.metric("Records After L-Diversity", len(df_ldiv))
            st.metric("Suppression Rate", pct(l_report["suppression_rate"]))

        df_k_sup = df_ldiv

    show_comparison(df, qids, k_value, enable_ldiv)
    return df_k_sup


# ------------------------------------------
# STREAMLIT MAIN UI
# ------------------------------------------
def main():
    st.set_page_config(
        page_title="SafeData — Privacy Utility Dashboard",
        layout="wide",
    )

    st.title("SafeData — Privacy & Utility Preserving Framework")

    df = load_data()
    summary = show_profile(df)

    tab1, tab2 = st.tabs(["Dataset & QID Candidates", "Risk–Utility Explorer"])

    with tab1:
        show_qid_analysis(df, summary["suggested_qids"])

    with tab2:
        default_policy_qids = [
            q for q in ["age", "sex", "education", "native-country"]
            if q in df.columns
        ]

        st.sidebar.header("Configuration")

        mode = st.sidebar.radio(
            "QID Selection Mode",
            [
                "Full Suggested (Mode A)",
                "Policy QIDs (Mode B)",
                "Custom (Mode C)",
                "All except income (Mode D)",
            ],
            index=1,
        )

        method = st.sidebar.radio("Anonymisation Method", [SUPPRESSION, MONDRIAN])

        k_value = st.sidebar.slider("k-Anonymity (k value)", 2, 20, 5, step=1)

        enable_ldiv = st.sidebar.checkbox("Apply L-Diversity (Distinct)", value=False)

        # Only Mondrian can apply t, so the download would not match with deletion.
        is_mondrian = method == MONDRIAN
        enable_t = st.sidebar.checkbox(
            "Apply t-Closeness (Mondrian only)", value=False, disabled=not is_mondrian
        )
        t_value = st.sidebar.slider(
            "t (lower is stricter)", 0.05, 0.75, 0.5, step=0.05,
            disabled=not (is_mondrian and enable_t),
        )
        t = t_value if is_mondrian and enable_t else None

        if mode == "Full Suggested (Mode A)":
            qids = summary["suggested_qids"]

        elif mode == "Policy QIDs (Mode B)":
            qids = default_policy_qids

        elif mode == "All except income (Mode D)":
            qids = [c for c in df.columns if c != SENSITIVE]

        else:
            qids = st.sidebar.multiselect(
                "Select QIDs",
                options=list(df.columns),
                default=default_policy_qids,
            )

        if st.sidebar.button("Run Analysis"):
            df_final = run_pipeline(df, qids, k_value, enable_ldiv, method, t)

            if df_final is not None:
                st.markdown("### Download Final Anonymised Dataset")
                st.download_button(
                    "Download CSV",
                    df_final.to_csv(index=False).encode("utf-8"),
                    "anonymised_output.csv",
                    "text/csv",
                )


if __name__ == "__main__":
    main()
