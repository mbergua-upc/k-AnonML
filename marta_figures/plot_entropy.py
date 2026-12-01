"""
Plots the entropy l-diversity reached by the anonymized tables (computed by
l_diversity_entropy.py) against k: one subplot per dataset in a 2x2 figure, and a
horizontal line with the theoretical entropy.

Everything is configured in the CONFIGURATION block below (no command line needed):
  - FOLDERS: folders (relative to the project root, or absolute) that contain an l_entropy.csv.
    Each one is drawn with its own color; the label is optional.
  - Y_COLUMN: what is drawn in the left y axis. For the entropy columns the right axis shows the
    same curve in the other scale (entropy l = exp(min entropy), or min entropy = ln(l)), so the
    value of l can be read for every entropy. Options: the keys of LABELS.
Run it from the editor or with: python marta_figures/plot_entropy.py
"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent

# ----------------------------- CONFIGURATION -----------------------------
# folder with an l_entropy.csv -> label in the legend (None = "<folder> (<variant> l=<l>)")
FOLDERS = {
    "results": None,
}
METHOD = "arx_sample"  # anonymization method to plot
Y_COLUMN = "min_entropy_no_suppressed"  # left y axis; the right axis shows the equivalent entropy l (l = exp(H))
THRESHOLD = 1.75  # theoretical entropy l (in a min_entropy axis it is drawn at ln(THRESHOLD))
OUTPUT = Path(__file__).resolve().parent / "entropy_l.png"
# --------------------------------------------------------------------------

DATASETS = {"adult": "ADULT", "cahousing": "CAHOUSING", "cmc": "CMC", "mgm": "MGM"}
COLORS = ["tab:blue", "tab:red", "tab:green", "tab:orange", "tab:purple", "tab:brown"]
LABELS = {
    "entropy_l_no_suppressed": "Entropy l",
    "min_entropy_no_suppressed": "Min entropy (ln)",
    "distinct_l_no_suppressed": "Distinct l",
}
def _log(values):
    with np.errstate(divide="ignore", invalid="ignore"):  # matplotlib also evaluates it at 0
        return np.log(values)


# column -> (function to the other scale, its inverse, label of the right axis)
SECONDARY_AXIS = {
    "min_entropy_no_suppressed": (np.exp, _log, "Entropy l = exp(H)"),
    "entropy_l_no_suppressed": (_log, np.exp, "Min entropy H = ln(l)"),
}


def threshold_for(column):
    """Theoretical value in the scale of `column` (None if it has no theoretical value)."""
    if column.startswith("min_entropy"):
        return math.log(THRESHOLD)
    return THRESHOLD if column.startswith("entropy_l") else None


def load(folders, method):
    """Returns {label: DataFrame} with the rows of `method` of the l_entropy.csv of every folder."""
    series = {}
    for folder, label in folders.items():
        folder = Path(folder)
        path = (folder if folder.is_absolute() else ROOT / folder) / "l_entropy.csv"
        if not path.is_file():
            print(f"No l_entropy.csv in {path.parent}")
            continue
        df = pd.read_csv(path)
        df = df[df["method"] == method]
        if df.empty:
            print(f"No rows for method '{method}' in {path}")
            continue
        for (variant, l_target), group in df.groupby(["l_variant", "l_target"]):
            series[label or f"{folder.name} ({variant} l={l_target})"] = group
    return series


def main():
    if Y_COLUMN not in LABELS:
        raise SystemExit(f"Y_COLUMN must be one of {list(LABELS)}")
    series = load(FOLDERS, METHOD)
    if not series:
        raise SystemExit("Nothing to plot")
    conversion = SECONDARY_AXIS.get(Y_COLUMN)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (dataset, title) in zip(axes.flat, DATASETS.items()):
        for color, df in zip(COLORS, series.values()):
            df = df[df["dataset"] == dataset].sort_values("k")
            ax.plot(df["k"], df[Y_COLUMN], marker="o", markersize=3, color=color)
        value = threshold_for(Y_COLUMN)
        if value is not None:
            ax.axhline(value, color="black", linestyle="--", linewidth=1)
        ax.set_ylabel(LABELS[Y_COLUMN])
        if conversion is not None:
            # same curve read in the other scale: the ticks of this axis are not evenly spaced
            forward, inverse, label = conversion
            ax.secondary_yaxis("right", functions=(forward, inverse)).set_ylabel(label)
        ax.set_title(title)
        ax.set_xlabel("k")
        ax.grid(alpha=0.3)

    handles = [Line2D([], [], color=c, label=name) for c, name in zip(COLORS, series)]
    handles.append(Line2D([], [], color="black", linestyle="--", linewidth=1,
                          label=f"Theoretical entropy l = {THRESHOLD}"))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 4))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUTPUT, dpi=150)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
