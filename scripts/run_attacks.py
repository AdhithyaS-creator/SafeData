"""
Attack SafeData's own output and save the results.

    python -m scripts.run_attacks

Writes results/linkage.csv, results/inference.csv and docs/attacks.png.
Every random choice uses a fixed seed, so the numbers are reproducible.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from safedata.attacks.inference import exposed_share
from safedata.attacks.linkage import linkage_attack, split_population
from safedata.core.kanon import enforce_k_anonymity, generalise
from safedata.core.ldiversity import enforce_l_diversity

ROOT = Path(__file__).resolve().parents[1]
POLICY = ["age", "sex", "education", "native-country"]
WIDER = POLICY + ["marital-status", "occupation"]
WIDEST = WIDER + ["race", "hours-per-week"]
ATTACKERS = {
    "4 policy QIDs": POLICY,
    "+ marital status, occupation": WIDER,
    "+ race, hours per week": WIDEST,
}
KS = [2, 5, 10, 20]
SEEDS = range(10)


def run_linkage(df: pd.DataFrame) -> pd.DataFrame:
    register_general = generalise(df)
    rows = []
    for seed in SEEDS:
        people, register = split_population(df, seed=seed)
        n = len(people)

        # (label, QIDs protected, k, release, register at matching detail)
        releases = [("raw", 0, people, register)]
        for k in KS:
            releases.append(
                ("policy", k, enforce_k_anonymity(people, POLICY, k), register_general)
            )
        releases.append(
            ("wider", 5, enforce_k_anonymity(people, WIDER, 5), register_general)
        )

        for protected, k, release, reg in releases:
            for attacker, known in ATTACKERS.items():
                rows.append(
                    {
                        "seed": seed,
                        "protected": protected,
                        "k": k,
                        "attacker": attacker,
                        "suppressed": 1 - len(release) / n,
                        **linkage_attack(release, reg, known, n),
                    }
                )
    runs = pd.DataFrame(rows).drop(columns="seed")
    grouped = runs.groupby(["protected", "k", "attacker"], sort=False)
    out = grouped.mean()
    out.insert(len(out.columns), "reid_rate_sd", grouped["reid_rate"].std())
    return out.reset_index()


def run_inference(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    release = enforce_k_anonymity(df, POLICY, k)
    rows = []
    for sensitive, levels in {"income": [1, 2], "occupation": [1, 2, 3, 4]}.items():
        for level in levels:
            out, _ = enforce_l_diversity(release, POLICY, sensitive, L=level)
            row = {"sensitive": sensitive, "k": k, "L": level, "records": len(out)}
            for ruled_out in range(4 if sensitive == "occupation" else 2):
                row[f"certain_ruled_out_{ruled_out}"] = exposed_share(
                    out, POLICY, sensitive, ruled_out
                )
            row["confident_90"] = exposed_share(
                out, POLICY, sensitive, confidence=0.9
            )
            rows.append(row)
    out = pd.DataFrame(rows)
    return out[[c for c in out if c != "confident_90"] + ["confident_90"]]


def plot_linkage(linkage: pd.DataFrame, path: Path) -> None:
    ink, muted, grid = "#191919", "#666666", "#e5e5e5"
    colours = ["#257de0", "#f47230", "#00b894"]
    data = linkage[linkage["protected"] != "wider"]
    labels = ["Raw"] + [f"k = {k}" for k in KS]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160, facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    for attacker, colour in zip(ATTACKERS, colours):
        y = (data.loc[data["attacker"] == attacker, "reid_rate"] * 100).tolist()
        ax.plot(labels, y, color=colour, lw=2, marker="o", ms=8,
                mec="#ffffff", mew=2, clip_on=False, zorder=3)
        name = attacker if attacker[0] != "+" else "… " + attacker
        ax.annotate(name, (4, y[-1]), xytext=(18, 0), textcoords="offset points",
                    va="center", color=ink, fontsize=10)
        for i in (0, 2, 4):
            if i == 4 and y[i] == 0:
                continue  # would sit on the line above; the axis shows it
            ax.annotate(f"{y[i]:.1f}%", (i, y[i]), xytext=(0, 10),
                        textcoords="offset points", ha="center", color=ink, fontsize=9)
    ax.set_ylim(-3, 63)
    ax.set_yticks(range(0, 61, 20), [f"{t}%" for t in range(0, 61, 20)])
    ax.grid(axis="y", color=grid, lw=1)
    ax.tick_params(length=0, colors=muted)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    fig.text(0.06, 0.94, "k-anonymity stops only the attacker it was designed for",
             fontsize=13, weight="bold", color=ink)
    fig.text(0.06, 0.89, "Published people correctly re-identified, by what the attacker knows",
             fontsize=10, color=muted)
    fig.subplots_adjust(left=0.06, right=0.70, top=0.83, bottom=0.08)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "adult.csv")
    (ROOT / "results").mkdir(exist_ok=True)

    linkage = run_linkage(df)
    linkage.to_csv(ROOT / "results" / "linkage.csv", index=False, float_format="%.4f")
    inference = run_inference(df)
    inference.to_csv(
        ROOT / "results" / "inference.csv", index=False, float_format="%.4f"
    )
    plot_linkage(linkage, ROOT / "docs" / "attacks.png")

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(linkage.round(4).to_string(index=False))
        print()
        print(inference.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
