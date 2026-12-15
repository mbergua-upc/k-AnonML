
"""
Plots entropy l-diversity against k, with one subplot per dataset.
The l_entropy.csv inputs store Shannon entropy in nats; this plot converts it to bits.

Colors identify anonymization methods.
Line styles identify the type of l-diversity:
  - results_l-diversity: dashed line (l-diversity, l=2)
  - results_entropy: dash-dot line (entropy l-diversity, l=threshold)

The horizontal theoretical threshold lines are also dotted.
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

# Folder -> (legend label, line style)
FOLDERS = {
    "results_l-diversity": ("l-diversity (l=2)", "--"),
    "results_entropy": ("entropy l-diversity (l=threshold)", "-."),
}

# Method -> (legend label, color, marker)
METHODS = {
    "arx_sample": ("ARX genetic", "tab:pink", "o"),
    "arx_optimal": ("ARX optimal", "tab:green", "o"),
    "incognito": ("Incognito", "tab:purple", "s"),
    "mondrian": ("Mondrian", "tab:red", "^"),
}

Y_COLUMN = "min_entropy_no_suppressed"

K_VALUES = range(2, 103, 5)

# Theoretical entropy l for each dataset
THRESHOLD = {
    "adult": 1.3,
    "cahousing": 1.75,
    "cmc": 2.2,
    "mgm": 1.6,
}

# Theoretical threshold for each dataset (if needed)
# THRESHOLD = {"adult": None, "cahousing": None, "cmc": None, "mgm": None}

OUTPUT = Path(__file__).resolve().parent / "entropy_l.png"

# --------------------------------------------------------------------------

DATASETS = {
    "adult": "ADULT",
    "cahousing": "CAHOUSING",
    "cmc": "CMC",
    "mgm": "MGM",
}

LABELS = {
    "entropy_l_no_suppressed": "Entropy diversity (l = 2^H)",
    "min_entropy_no_suppressed": "Minimum entropy H (bits)",
    "distinct_l_no_suppressed": "Distinct l",
}


def _log(values):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log2(values)


SECONDARY_AXIS = {
    "min_entropy_no_suppressed": (
        np.exp2, _log, "Entropy l = 2^H"
    ),
    "entropy_l_no_suppressed": (
        _log, np.exp2, "Minimum entropy H (bits)"
    ),
}


def threshold_for(column, dataset):
    """Theoretical threshold in the scale of the selected column."""
    if column.startswith("min_entropy") & (dataset in THRESHOLD) & (THRESHOLD[dataset] is not None):
        return math.log2(THRESHOLD[dataset])

    if column.startswith("entropy_l"):
        return THRESHOLD[dataset]

    return None


def load():
    """Load each folder independently, preserving its line style."""

    groups = {}

    for folder, (label, linestyle) in FOLDERS.items():

        path = ROOT / folder / "l_entropy.csv"

        if not path.is_file():
            print(f"WARNING: No l_entropy.csv in {path.parent}")
            continue

        df = pd.read_csv(path)

        # Normalize dataset names to avoid case-sensitive filtering.
        df["dataset"] = df["dataset"].astype(str).str.strip().str.lower()

        # Normalize method names.
        df["method"] = df["method"].astype(str).str.strip().str.lower()

        # Ensure numerical columns are numeric.
        df["k"] = pd.to_numeric(df["k"], errors="coerce")
        df[Y_COLUMN] = pd.to_numeric(df[Y_COLUMN], errors="coerce")
        if Y_COLUMN.startswith("min_entropy"):
            df[Y_COLUMN] = df[Y_COLUMN] / math.log(2)

        df = df.dropna(subset=["k", Y_COLUMN])

        # Keep only configured methods and k values.
        df = df[df["method"].isin(METHODS) & df["k"].isin(K_VALUES)]

        if df.empty:
            print(f"WARNING: No valid data in {path}")
            continue

        groups[folder] = {
            "data": df,
            "label": label,
            "linestyle": linestyle,
        }

        print(f"\nLoaded: {path}")
        print(f"Total rows: {len(df)}")

        # Diagnostic information, particularly useful for CMC.
        for dataset in DATASETS:
            dataset_df = df[df["dataset"] == dataset]
            print(f"  {dataset.upper()}: {len(dataset_df)} rows")

            for method in METHODS:
                count = len(
                    dataset_df[dataset_df["method"] == method]
                )
                print(f"    {method}: {count} rows")

    return groups


def main():

    if Y_COLUMN not in LABELS:
        raise SystemExit(
            f"Y_COLUMN must be one of {list(LABELS)}"
        )

    groups = load()

    if not groups:
        raise SystemExit("Nothing to plot")

    conversion = SECONDARY_AXIS.get(Y_COLUMN)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    for ax, (dataset, title) in zip(axes.flat, DATASETS.items()):

        # Plot each folder using its own line style.
        for folder_info in groups.values():

            df_group = folder_info["data"]
            linestyle = folder_info["linestyle"]

            for method, (_, color, marker) in METHODS.items():

                df = df_group[
                    (df_group["dataset"] == dataset)
                    & (df_group["method"] == method)
                ].copy()

                if df.empty:
                    continue

                # Keep different l_variant/l_target configurations
                # as separate curves, without changing the folder style.
                config_columns = ["l_variant", "l_target"]

                if all(col in df.columns for col in config_columns):
                    configurations = df.groupby(
                        config_columns, dropna=False
                    )
                else:
                    configurations = [(None, df)]

                for _, config_df in configurations:

                    config_df = config_df.sort_values("k")

                    ax.plot(
                        config_df["k"],
                        config_df[Y_COLUMN],
                        color=color,
                        linestyle=linestyle,
                        marker=marker,
                        markersize=3,
                        linewidth=1.5,
                    )

        # Horizontal theoretical threshold.
        value = threshold_for(Y_COLUMN, dataset)

        if value is not None:
            ax.axhline(
                value,
                color="black",
                linestyle=":",
                linewidth=1.2,
            )

        ax.set_ylabel(LABELS[Y_COLUMN])

        if conversion is not None:
            forward, inverse, label = conversion

            ax.secondary_yaxis(
                "right",
                functions=(forward, inverse)
            ).set_ylabel(label)

        ax.set_title(title)
        ax.set_xlabel("k")
        ax.grid(alpha=0.3)

    # -------------------------- LEGEND --------------------------

    # First: method colors.
    method_handles = [
        Line2D(
            [],
            [],
            color=color,
            marker=marker,
            linestyle="-",
            markersize=4,
            linewidth=1.5,
            label=label,
        )
        for label, color, marker in METHODS.values()
    ]

    # Second: diversity model / folder line styles.
    style_handles = [
        Line2D(
            [],
            [],
            color="gray",
            linestyle=linestyle,
            linewidth=1.8,
            label=label,
        )
        for label, linestyle in FOLDERS.values()
    ]

    # Third: theoretical threshold.
    threshold_handle = Line2D(
        [],
        [],
        color="black",
        linestyle=":",
        linewidth=1.2,
        label="Theoretical threshold",
    )

    handles = (
        method_handles
        + style_handles
        + [threshold_handle]
    )

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=True,
    )

    fig.tight_layout(rect=(0, 0.10, 1, 1))

    fig.savefig(OUTPUT, dpi=150, bbox_inches="tight")

    print(f"\nSaved {OUTPUT}")


if __name__ == "__main__":
    main()

