"""Fig. 4 (RQ3): share of ignored tasks with a plan note, and the note types among those with one.

Reads out/analysis_<run>/rq2_rq3_table.csv (written by 50_analysis.py).
Writes out/analysis_<run>/rq3_reasons.pdf and .png.
Usage: python 52_rq3_figure.py [--run full_sonnet]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="full_sonnet")
    a = ap.parse_args()
    d = Path(f"out/analysis_{a.run}")
    t = pd.read_csv(d / "rq2_rq3_table.csv")
    pn = t[t.label == "plan_note"].set_index("value")
    n_ign = int(pn.ignored.sum())
    n_note = int(pn.drop("none").ignored.sum())
    ignored = {"none": 100 * pn.loc["none", "ignored"] / n_ign}
    ignored["note"] = 100 - ignored["none"]
    zoom = {k.capitalize(): 100 * pn.loc[k, "ignored"] / n_note for k in ["deferred", "blocked", "optional"]}

    grey, note = "#c7c7c7", "#3a78b5"
    zoom_colors = {"Deferred": "#2b5d8f", "Blocked": "#3a78b5", "Optional": "#7fb0dc"}
    h, y_ign, y_zoom = 0.5, 1.4, 0.0
    plt.rcParams.update({"font.family": "serif", "font.size": 7.5})
    fig, ax = plt.subplots(figsize=(3.5, 1.6))

    ax.barh(y_ign, ignored["none"], height=h, color=grey, edgecolor="white", linewidth=0.5)
    ax.barh(y_ign, ignored["note"], left=ignored["none"], height=h, color=note, edgecolor="white", linewidth=0.5)
    ax.text(ignored["none"] / 2, y_ign, f"no plan note: {ignored['none']:.1f}%", ha="center", va="center")
    ax.text(101.5, y_ign, f"{ignored['note']:.1f}%\nwith a note", ha="left", va="center")

    left = 0
    for cat, v in zoom.items():
        ax.barh(y_zoom, v, left=left, height=h, color=zoom_colors[cat], edgecolor="white", linewidth=0.5)
        ax.text(left + v / 2, y_zoom, f"{cat}\n{v:.1f}%", ha="center", va="center", color="white", fontweight="bold")
        left += v

    top, bottom = y_ign - h / 2, y_zoom + h / 2
    for x_from, x_to in [(ignored["none"], 0), (100, 100)]:
        ax.plot([x_from, x_to], [top, bottom], color="#777777", linestyle="--", linewidth=0.7)

    ax.set_yticks([y_ign, y_zoom], [f"Ignored tasks\n(n = {n_ign:,})", f"Ignored tasks\nwith a note\n(n = {n_note:,})"])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.4, 1.8)
    ax.set_xlabel("Share of tasks (%)")
    ax.tick_params(axis="y", length=0)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    fig.savefig(d / "rq3_reasons.pdf", bbox_inches="tight")
    fig.savefig(d / "rq3_reasons.png", dpi=300, bbox_inches="tight")
    print(f"ignored {n_ign:,}: no note {ignored['none']:.1f}%, note {ignored['note']:.1f}% ({n_note:,}); "
          + ", ".join(f"{k} {v:.1f}%" for k, v in zoom.items()) + f" -> {d}/rq3_reasons.pdf")


if __name__ == "__main__":
    main()
