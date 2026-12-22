"""
Measure what each release costs in usefulness, next to what it buys in privacy.

    python -m scripts.run_utility

Writes results/utility.csv, results/suppression_by_group.csv and
docs/privacy_utility.png. Seeds are fixed, so the numbers are reproducible.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from safedata.attacks.linkage import linkage_attack, split_population
from safedata.core.income_model import score_release
from safedata.core.kanon import enforce_k_anonymity, generalise
from safedata.core.ldiversity import enforce_l_diversity
from safedata.core.utility import information_loss
from scripts.run_attacks import KS, POLICY, ROOT, WIDER, WIDEST

PROTECTED = {"4 columns": POLICY, "6 columns": WIDER, "8 columns": WIDEST}
SEEDS = range(10)


def birthplace(df: pd.DataFrame) -> pd.Series:
    return generalise(df)["native-country"].fillna("Unknown")


def suppressed_by_group(people: pd.DataFrame, release: pd.DataFrame) -> pd.Series:
    """Share of each group that was deleted from the release."""
    gone = pd.Series(~people.index.isin(release.index), index=people.index)
    groups = {"birthplace": birthplace(people), "race": people["race"], "sex": people["sex"]}
    return pd.concat({name: gone.groupby(g).mean() for name, g in groups.items()})


def run_seed(df: pd.DataFrame, seed: int) -> tuple:
    people, register = split_population(df, seed=seed)
    held_out = df.drop(people.index)
    general = generalise(people)

    releases = [("raw", 0, 1, people)]
    for name, qids in PROTECTED.items():
        for k in KS:
            releases.append((name, k, 1, enforce_k_anonymity(people, qids, k)))
    k5 = enforce_k_anonymity(people, POLICY, 5)
    releases.append(
        ("4 columns", 5, 2, enforce_l_diversity(k5, POLICY, "income", L=2)[0])
    )

    rows, by_group = [], {}
    born_abroad = birthplace(held_out) == "Non-US"
    for name, k, level, release in releases:
        raw = name == "raw"
        reg = register if raw else generalise(register)
        n = len(people)
        rows.append(
            {
                "seed": seed,
                "protected": name,
                "k": k,
                "L": level,
                "suppressed": 1 - len(release) / n,
                "information_loss": information_loss(
                    people, people if raw else general, release.index
                ),
                "reid_6_known": linkage_attack(release, reg, WIDER, n)["reid_rate"],
                "reid_8_known": linkage_attack(release, reg, WIDEST, n)["reid_rate"],
                **score_release(
                    release, held_out if raw else generalise(held_out), born_abroad
                ),
            }
        )
        if k == 5 and level == 1:
            by_group[name] = suppressed_by_group(people, release)
    return rows, pd.DataFrame(by_group)


def plot(out: pd.DataFrame, path) -> None:
    ink, muted, grid = "#191919", "#666666", "#e5e5e5"
    colours = {"4 columns": "#257de0", "6 columns": "#f47230", "8 columns": "#00b894"}
    panels = [
        ("boosting_auc", 1, "Income model quality (ROC AUC, axis starts at 0.89)"),
        ("information_loss", 100, "Information lost (%)"),
    ]
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), dpi=160, facecolor="#ffffff")
    data = out[out["L"] == 1]
    raw = data[data["protected"] == "raw"].iloc[0]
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


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "adult.csv")
    results = [run_seed(df, seed) for seed in SEEDS]
    runs = pd.DataFrame([row for rows, _ in results for row in rows])
    by_group = pd.concat([g for _, g in results]).groupby(level=[0, 1]).mean()
    by_group.index.names = ["attribute", "group"]
    by_group.to_csv(ROOT / "results" / "suppression_by_group.csv", float_format="%.4f")
    keys = ["protected", "k", "L"]
    grouped = runs.drop(columns="seed").groupby(keys, sort=False)
    out = grouped.mean()

    # Splits differ in difficulty, so compare each release with raw on its own split.
    raw = runs[runs["protected"] == "raw"].set_index("seed")["boosting_auc"]
    runs["auc_drop"] = runs["seed"].map(raw) - runs["boosting_auc"]
    out["auc_drop"] = runs.groupby(keys, sort=False)["auc_drop"].mean()
    out["auc_drop_sd"] = runs.groupby(keys, sort=False)["auc_drop"].std()
    out = out.reset_index()
    out.to_csv(ROOT / "results" / "utility.csv", index=False, float_format="%.4f")
    plot(out, ROOT / "docs" / "privacy_utility.png")

    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(out.round(4).to_string(index=False))
        print()
        print(by_group.round(4).to_string())


if __name__ == "__main__":
    main()
