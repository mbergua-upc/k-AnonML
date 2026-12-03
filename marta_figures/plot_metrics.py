"""
Generate plots for the metrics in the results tables.
Plot for each dataset and classifier, the metric vs k for each anonymizer, 
with the baselines (original and zero-rule) as horizontal lines.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
import math

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results_k-anonymity"
RESULTS_ENTROPY = ROOT / "results_entropy"
RESULTS_L = ROOT / "results_l-diversity"
OUT_DIR = Path(__file__).resolve().parent

DATASETS = {"adult": "ADULT", "cahousing": "CAHOUSING", "cmc": "CMC", "mgm": "MGM"}
CLASSIFIERS = {"rf": "RF", "xgb": "XGBoost", "knn": "k-NN", "svm": "SVM"}

# anonymizer (folder name) -> (legend label, color); the color is the same for every variant
ANONYMIZERS = {
    "mondrian": ("Mondrian", "tab:red"),
    "incognito": ("Incognito", "tab:purple"),
    "arx_sample": ("ARX optimal", "tab:green"),
}
# variant -> (legend label, results folder, line style)
VARIANTS = {
    "k": ("k-anonymity", RESULTS, ":"),
    "l": ("l-diversity", RESULTS_L, "-"),
    "ent": ("entropy l-diversity", RESULTS_ENTROPY, "--"),
}
SERIES = [(a, v) for a in ANONYMIZERS for v in VARIANTS]

METRICS = {
    "accuracy": ("accuracy", "accuracy", "Accuracy (%)", (0, 100)),
    "precision": ("precision", "precision", "Precision", (0, 1)),
    "recall": ("recall", "recall", "Recall", (0, 1)),
    "f1_score": ("f1", "f1_score", "F1 score", (0, 1)),
}

START_K = 2
STOP_K = {"adult": 15000, "cahousing": 10000, "cmc": 735, "mgm": 415}
STEP_K = {"adult": 198, "cahousing": 132, "cmc": 10, "mgm": 6}


STOP_K = {"adult": 102, "cahousing": 102, "cmc": 102, "mgm": 102}
STEP_K = {"adult": 5, "cahousing": 5, "cmc": 5, "mgm": 5}

N = {
    "adult": 30162,
    "cahousing": 20640,
    "cmc": 1473,
    "mgm": 830,
}


def load_table(dataset, anonymizer, variant, classifier):
    folder = VARIANTS[variant][1] / dataset / anonymizer / classifier
    files = sorted(folder.glob(f"{dataset}_{anonymizer}_{classifier}_k_*.csv"))
    if not files:
        raise FileNotFoundError(f"No hay tabla en {folder}")
    df = pd.read_csv(files[0])
    df["k"] = range(START_K, STOP_K[dataset] + 1, STEP_K[dataset])
    return df


def main():
    baseline = pd.read_csv(RESULTS_L / "original_baseline_summary.csv")
    tables = {
        (d, a, v, c): load_table(d, a, v, c)
        for d in DATASETS
        for a, v in SERIES
        for c in CLASSIFIERS
    }

    for name, (col, base_col, title, ylim) in METRICS.items():
        fig, axes = plt.subplots(4, 4, figsize=(30, 16), sharex=False, sharey=True)
        for i, (c, c_label) in enumerate(CLASSIFIERS.items()):
            for j, (d, d_label) in enumerate(DATASETS.items()):

                ax = axes[i, j]
                for a, v in SERIES:
                    df = tables[(d, a, v, c)]
                    ax.plot(df["k"], df[col], color=ANONYMIZERS[a][1],
                            linestyle=VARIANTS[v][2], linewidth=1.5)

                base = baseline[(baseline["dataset"] == d) & (baseline["classifier"] == c)]
                zero = base.loc[base["predictor"] == "zero_rule_baseline", base_col].iloc[0]
                orig = base.loc[base["predictor"] == "original_data", base_col].iloc[0]
                ax.axhline(zero, color="black", linestyle=":", linewidth=1.5)
                ax.axhline(orig, color="gray", linestyle="-.", linewidth=1.5)

                ax.set_xlim(START_K, STOP_K[d])
                ax.set_ylim(*ylim)
                ax.set_title(f"{d_label} - {c_label}", fontsize=12)
                ax.grid(alpha=0.3)

                if i == 3:
                    ax.set_xlabel("k")

                    # Secondary X-axis: n/k
                    secax = ax.secondary_xaxis("bottom")

                    # Use exactly the same tick positions as the main x-axis
                    k_ticks = ax.get_xticks()
                    k_ticks = k_ticks[(k_ticks >= START_K) & (k_ticks <= STOP_K[d])]

                    secax.set_xticks(k_ticks)
                    secax.set_xticklabels(
                        [str(math.floor(N[d] / k)) for k in k_ticks]
                    )

                    # Move the secondary axis below the main x-axis
                    secax.spines["bottom"].set_position(("outward", 40))
                    secax.set_xlabel("Number of equivalence classes (floor(n/k))", labelpad=5)

                if j == 0:
                    ax.set_ylabel(title)

        handles = [
            Line2D([0], [0], color=color, linewidth=2, label=label)
            for label, color in ANONYMIZERS.values()
        ]
        handles += [
            Line2D([0], [0], color="gray", linestyle=style, linewidth=2, label=label)
            for label, _, style in VARIANTS.values()
        ]
        handles += [
            Line2D([0], [0], color="black", linestyle=":", linewidth=2, label="Zero-Rule baseline"),
            Line2D([0], [0], color="gray", linestyle="-.", linewidth=2, label="Non-Anonymized baseline"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=13, frameon=False)
        fig.suptitle(f"{title} vs k", fontsize=18)
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        out = OUT_DIR / f"{name}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Guardada {out}")


if __name__ == "__main__":
    main()
