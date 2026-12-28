"""
Measure what each release costs in usefulness, next to what it buys in privacy,
for both anonymisation methods.

    python -m scripts.run_utility

Writes results/utility.csv, results/suppression_by_group.csv,
results/loss_by_group.csv, docs/privacy_utility.png, docs/methods.png and
docs/t_closeness.png.
Seeds are fixed, so the numbers are reproducible.
"""

from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from safedata.attacks.inference import (
    exposed_share,
    highest_confidence,
    identified_share,
)
from safedata.attacks.linkage import (
    linkage_attack,
    range_linkage_attack,
    split_population,
)
from safedata.core.income_model import score_release
from safedata.core.kanon import enforce_k_anonymity, generalise
from safedata.core.ldiversity import enforce_l_diversity
from safedata.core.mondrian import Mondrian
from safedata.core.utility import information_loss, record_loss
from scripts.run_attacks import KS, POLICY, ROOT, WIDER, WIDEST

EVERYTHING = WIDEST + [
    "workclass", "relationship", "capital-gain", "capital-loss"
]
PROTECTED = {
    "4 columns": POLICY,
    "6 columns": WIDER,
    "8 columns": WIDEST,
    "12 columns": EVERYTHING,
}
SEEDS = range(10)
TS = [0.5, 0.4, 0.3, 0.2, 0.13]


def birthplace(df: pd.DataFrame) -> pd.Series:
    return generalise(df)["native-country"].fillna("Unknown")


def by_group(people: pd.DataFrame, values: pd.Series) -> pd.Series:
    """Mean of a per-person value within each group."""
    groups = {"birthplace": birthplace(people), "race": people["race"], "sex": people["sex"]}
    return pd.concat({name: values.groupby(g).mean() for name, g in groups.items()})


def run_seed(seed: int) -> tuple:
    df = pd.read_csv(ROOT / "data" / "adult.csv")
    people, register = split_population(df, seed=seed)
    held_out = df.drop(people.index)
    n = len(people)
    earners = (people["income"] == ">50K").sum()
    born_abroad = birthplace(held_out) == "Non-US"
    rows, deleted, loss = [], {}, {}

    def record(method, name, k, level, release, general, test, attack, t=None):
        """general: everyone in the release's format, before any deletion."""
        qids = PROTECTED[name]
        released_earners = (release["income"] == ">50K").sum()
        scores = score_release(release, test, born_abroad)
        rows.append(
            {
                "seed": seed, "method": method, "protected": name, "k": k, "L": level, "t": t,
                "suppressed": 1 - len(release) / n,
                "information_loss": information_loss(people, general, release.index),
                "reid_6_known": attack(release, WIDER),
                "reid_8_known": attack(release, WIDEST),
                "reid_12_known": attack(release, EVERYTHING),
                # Share of everyone, like the rates above: deleted people are safe.
                "income_certain": exposed_share(release, qids, "income")
                * len(release) / n,
                "income_known_90": exposed_share(release, qids, "income", confidence=0.9)
                * len(release) / n,
                "high_income_known_75": identified_share(release, qids, "income", ">50K", 0.75)
                * released_earners / earners,
                "high_income_confidence": highest_confidence(release, qids, "income", ">50K"),
                **scores,
            }
        )

    def exact_attack(reg):
        return lambda release, known: linkage_attack(release, reg, known, n)["reid_rate"]

    raw_attack = exact_attack(register)
    record("raw", "4 columns", 0, 1, people, people, held_out, raw_attack)

    general, test = generalise(people), generalise(held_out)
    attack = exact_attack(generalise(register))
    for name, qids in PROTECTED.items():
        for k in KS if name != "12 columns" else [5]:
            release = enforce_k_anonymity(people, qids, k)
            record("suppression", name, k, 1, release, general, test, attack)
            if k == 5:
                gone = pd.Series(~people.index.isin(release.index), index=people.index)
                deleted[name] = by_group(people, gone)
                diverse, _ = enforce_l_diversity(release, qids, "income", L=2)
                record("suppression", name, k, 2, diverse, general, test, attack)
                if name == "8 columns":
                    lost = record_loss(people, general, release.index)
                    loss["suppression"] = by_group(people, lost)

    for name, qids in PROTECTED.items():
        def range_attack(release, known, qids=qids):
            return range_linkage_attack(release, register, known, qids, n)["reid_rate"]

        settings = [(k, 1, None) for k in (KS if name == "8 columns" else [5])]
        settings.append((5, 2, None))
        if name == "12 columns":
            settings += [(5, 2, t) for t in TS] + [(5, 1, 0.5)]
        for k, level, t in settings:
            sensitive = "income" if level > 1 or t is not None else None
            model = Mondrian(qids, k, sensitive, level, t).fit(people)
            release = model.release()
            record("mondrian", name, k, level, release, release,
                   model.generalise(held_out), range_attack, t)
            if name == "8 columns" and k == 5:
                lost = record_loss(people, release, release.index)
                loss[f"mondrian_L{level}"] = by_group(people, lost)
    return rows, pd.DataFrame(deleted), pd.DataFrame(loss)


def average(tables: list) -> pd.DataFrame:
    out = pd.concat(tables).groupby(level=[0, 1]).mean()
    out.index.names = ["attribute", "group"]
    return out


def plot_methods(loss: pd.DataFrame, path) -> None:
    ink, muted, grid = "#191919", "#666666", "#e5e5e5"
    groups = {
        "Born in the US": ("birthplace", "United-States"),
        "Born elsewhere": ("birthplace", "Non-US"),
        "White": ("race", "White"),
        "Black": ("race", "Black"),
        "Asian or Pacific Islander": ("race", "Asian-Pac-Islander"),
        "American Indian or Eskimo": ("race", "Amer-Indian-Eskimo"),
    }
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=160, facecolor="#ffffff")
    bars = [("suppression", "#257de0", "Delete rare records", -0.19),
            ("mondrian_L1", "#f47230", "Mondrian", 0.19)]
    for col, colour, label, shift in bars:
        values = [loss.loc[key, col] * 100 for key in groups.values()]
        y = [i + shift for i in range(len(groups))]
        ax.barh(y, values, height=0.34, color=colour, label=label, zorder=3)
        for yi, v in zip(y, values):
            ax.annotate(f"{v:.1f}%", (v, yi), xytext=(5, 0), textcoords="offset points",
                        va="center", color=ink, fontsize=9)
    ax.set_yticks(range(len(groups)), list(groups))
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])
    ax.grid(axis="x", color=grid, lw=1)
    ax.tick_params(length=0, colors=muted)
    ax.tick_params(axis="y", labelcolor=ink)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(0.03, 0.94, "Mondrian keeps the people the old method deleted",
             fontsize=13, weight="bold", color=ink)
    fig.text(0.03, 0.89, "Information lost per person, 8 columns protected at k = 5",
             fontsize=10, color=muted)
    fig.legend(loc="upper left", bbox_to_anchor=(0.02, 0.875), ncol=2, frameon=False,
               fontsize=9.5, labelcolor=ink)
    fig.subplots_adjust(left=0.25, right=0.97, top=0.79, bottom=0.07)
    fig.savefig(path)
    plt.close(fig)


def plot(out: pd.DataFrame, path) -> None:
    ink, muted, grid = "#191919", "#666666", "#e5e5e5"
    colours = {"4 columns": "#257de0", "6 columns": "#f47230", "8 columns": "#00b894"}
    panels = [
        ("boosting_auc", 1, "Income model quality (ROC AUC, axis starts at 0.89)"),
        ("information_loss", 100, "Information lost (%)"),
    ]
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), dpi=160, facecolor="#ffffff")
    raw = out[out["method"] == "raw"].iloc[0]
    data = out[(out["method"] == "suppression") & (out["L"] == 1)]
    for ax, (col, scale, title) in zip(axes, panels):
        for name, colour in colours.items():
            d = data[data["protected"] == name]
            ax.plot(d["reid_8_known"] * 100, d[col] * scale, color=colour, lw=2,
                    marker="o", ms=8, mec="#ffffff", mew=1.5, label=f"{name} protected",
                    clip_on=False, zorder=3)
            if name == "4 columns":  # points too close together to label each
                e = d.iloc[1]
                ax.annotate("k=2 to 20", (e["reid_8_known"] * 100, e[col] * scale),
                            xytext=(-14, -20) if scale == 1 else (12, 6),
                            textcoords="offset points", color=muted, fontsize=8.5)
                continue
            for i in (0, -1):
                e = d.iloc[i]
                offset = (9, 4)
                if name == "6 columns" and i == 0:  # keep clear of the blue line
                    offset = (-26, 8) if scale == 1 else (-26, -13)
                ax.annotate(f"k={int(e['k'])}", (e["reid_8_known"] * 100, e[col] * scale),
                            xytext=offset, textcoords="offset points",
                            color=muted, fontsize=8.5)
        ax.plot(raw["reid_8_known"] * 100, raw[col] * scale, "D", color=ink, ms=7,
                label="Raw data", clip_on=False, zorder=3)
        ax.set_title(title, loc="left", fontsize=10, color=ink, pad=10)
        ax.set_xlabel("People re-identified by an attacker who knows 8 facts (%)",
                      color=muted, fontsize=9)
        ax.set_xlim(-2, 62)
        ax.grid(color=grid, lw=1)
        ax.tick_params(length=0, colors=muted)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylim(0.89, 0.931)
    axes[1].set_ylim(-3, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.045, 0.925), ncol=4,
               frameon=False, fontsize=9.5, labelcolor=ink)
    fig.text(0.055, 0.945, "Model quality hides most of the cost of anonymisation",
             fontsize=13, weight="bold", color=ink)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.79, bottom=0.12, wspace=0.16)
    fig.savefig(path)
    plt.close(fig)


def plot_t_closeness(out: pd.DataFrame, path) -> None:
    ink, muted, grid = "#191919", "#666666", "#e5e5e5"
    data = out[(out["method"] == "mondrian") & (out["protected"] == "12 columns")
               & (out["L"] == 2)]
    data = data.sort_values("t", ascending=False, na_position="first")
    lines = [
        ("high_income_confidence", "#f47230", "Highest confidence that someone earns >50K"),
        ("boosting_accuracy", "#257de0", "Income model accuracy"),
        ("income_known_90", "#00b894", "Incomes known at 90% confidence or more"),
    ]
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=160, facecolor="#ffffff")
    x = range(len(data))
    # Labels go above the points, except where lines run close together.
    below = {("high_income_confidence", 1), ("high_income_confidence", 4),
             ("income_known_90", 2), ("income_known_90", 3)}
    for col, colour, label in lines:
        values = data[col].to_numpy() * 100
        ax.plot(x, values, color=colour, lw=2, marker="o", ms=8, mec="#ffffff", mew=1.5,
                label=label, clip_on=False, zorder=3)
        for i, v in enumerate(values):
            ax.annotate(f"{v:.0f}%", (i, v), xytext=(0, -17 if (col, i) in below else 9),
                        textcoords="offset points", ha="center", color=ink, fontsize=9)
    ax.axhline(data["baseline_accuracy"].iloc[0] * 100, color=muted, lw=1.2, ls="--",
               label="Accuracy of always guessing \u226450K", zorder=2)
    ax.set_xticks(x, ["no t" if pd.isna(t) else f"{t:g}" for t in data["t"]])
    ax.set_xlabel("t (stricter to the right)", color=muted, fontsize=9)
    ax.set_xlim(-0.3, len(data) - 0.7)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.grid(axis="y", color=grid, lw=1)
    ax.tick_params(length=0, colors=muted)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(0.03, 0.94, "A strict t hides incomes and takes the income model with it",
             fontsize=13, weight="bold", color=ink)
    fig.text(0.03, 0.89, "Mondrian, 12 columns protected at k = 5 with L = 2",
             fontsize=10, color=muted)
    fig.legend(loc="upper left", bbox_to_anchor=(0.02, 0.875), ncol=2, frameon=False,
               fontsize=9.5, labelcolor=ink)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.74, bottom=0.11)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run_seed, SEEDS))
    runs = pd.DataFrame([row for rows, _, _ in results for row in rows])
    deleted = average([d for _, d, _ in results])
    loss = average([g for _, _, g in results])

    # Splits differ in difficulty, so compare each release with raw on its own split.
    raw = runs[runs["method"] == "raw"].set_index("seed")["boosting_auc"]
    runs["auc_drop"] = runs["seed"].map(raw) - runs["boosting_auc"]
    # dropna=False keeps the rows where t is empty.
    grouped = runs.drop(columns="seed").groupby(
        ["method", "protected", "k", "L", "t"], sort=False, dropna=False
    )
    out = grouped.mean()
    out["auc_drop_sd"] = grouped["auc_drop"].std()
    out = out.reset_index()
    out.loc[out["method"] == "raw", "protected"] = "none"

    results_dir = ROOT / "results"
    out.to_csv(results_dir / "utility.csv", index=False, float_format="%.4f")
    deleted.to_csv(results_dir / "suppression_by_group.csv", float_format="%.4f")
    loss.to_csv(results_dir / "loss_by_group.csv", float_format="%.4f")
    plot(out, ROOT / "docs" / "privacy_utility.png")
    plot_methods(loss, ROOT / "docs" / "methods.png")
    plot_t_closeness(out, ROOT / "docs" / "t_closeness.png")

    with pd.option_context("display.width", 300, "display.max_columns", None):
        print(out.round(4).to_string(index=False), deleted.round(4), loss.round(4), sep="\n\n")


if __name__ == "__main__":
    main()
