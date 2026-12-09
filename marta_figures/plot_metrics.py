"""
Generate plots for the metrics in the results tables.
Plot for each dataset and classifier, the metric vs k for each anonymizer, 
with the baselines (original and zero-rule) as horizontal lines.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS_ENTROPY = ROOT / "results_entropy"
RESULTS_L = ROOT / "results_l-diversity"
RESULTS_K = ROOT / "results_k-anonymity_trends"
OUT_DIR = Path(__file__).resolve().parent

DATASETS = {"adult": "ADULT", "cahousing": "CA Housing", "cmc": "CMC", "mgm": "MGM"}
CLASSIFIERS = {"rf": "RF", "xgb": "XGBoost", "knn": "k-NN", "svm": "SVM"}

# anonymizer (folder name) -> (legend label, color); the color is the same for every variant
ANONYMIZERS = {
    "mondrian": ("Mondrian", "tab:red"),
    "arx_optimal": ("ARX optimal", "tab:green"),
    "arx_sample": ("ARX genetic", "tab:pink"),
    "incognito": ("Incognito", "tab:purple"),
    "mdav": ("MDAV", "tab:orange"),
    "datafly": ("Datafly", "tab:blue"),
    "ola": ("OLA", "tab:cyan"),
    "tdg": ("TDG", "tab:brown")

}
# variant -> (legend label, results folder, line style)
VARIANTS = {
    "k": ("k-anonymity", RESULTS_K, "-"),
    # "l": ("l-diversity", RESULTS_L, "--"),
    # "ent": ("entropy l-diversity", RESULTS_ENTROPY, ":"),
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


#STOP_K = {"adult": 102, "cahousing": 102, "cmc": 102, "mgm": 102}
#STEP_K = {"adult": 1, "cahousing": 1, "cmc": 5, "mgm": 5}

# quasi-identifier columns (same as QI_INDEX in baseline_with_repetitions.py)
QI = {
    "adult": ["sex", "age", "race", "marital-status", "education", "native-country", "workclass", "occupation"],
    "cahousing": ["longitude", "latitude", "housing_median_age", "median_income", "median_house_value"],
    "cmc": ["age", "Weducation", "children"],
    "mgm": ["bi_rads_assessment", "age", "shape", "margin", "density"],
}

# series (anonymizer, variant) used to count the equivalence classes of the secondary axis
CLASS_SERIES = ("mdav", "k")
# approximate number of k values labelled with their number of equivalence classes
N_CLASS_TICKS = 10
Y_MARGIN = 0.1


def class_ticks(dataset):
    """About N_CLASS_TICKS evenly spaced k values (within START_K..STOP_K) with an anonymized table,
    paired with the real number of equivalence classes of that table."""
    anonymizer, variant = CLASS_SERIES
    folder = VARIANTS[variant][1] / dataset / anonymizer / "anon_tables"
    files = {}
    for f in folder.glob(f"*/s_*/{dataset}_anonymized_*_0.csv"):
        k = int(f.stem.split("_")[2])
        if START_K <= k <= STOP_K[dataset]:
            files[k] = f
    if not files:
        raise FileNotFoundError(f"No hay tablas anonimizadas en {folder}")
    ks = np.array(sorted(files))
    targets = np.linspace(START_K, STOP_K[dataset], N_CLASS_TICKS)
    ks = sorted({int(ks[np.abs(ks - t).argmin()]) for t in targets})
    return ks, [count_classes(files[k], dataset) for k in ks]


def count_classes(path, dataset):
    """Number of equivalence classes (distinct QI combinations) of an anonymized table."""
    anon = pd.read_csv(path, delimiter=";", usecols=QI[dataset])
    return anon.groupby(QI[dataset], dropna=False).ngroups


def y_limits(values, bounds):
    low, high = min(values), max(values)
    pad = (high - low) * Y_MARGIN or 0.01 * (bounds[1] - bounds[0])
    return max(bounds[0], low - pad), min(bounds[1], high + pad)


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

    classes = {d: class_ticks(d) for d in DATASETS}

    for name, (col, base_col, title, bounds) in METRICS.items():
        fig, axes = plt.subplots(4, 4, figsize=(30, 16), sharex=False, sharey=False)
        for i, (c, c_label) in enumerate(CLASSIFIERS.items()):
            for j, (d, d_label) in enumerate(DATASETS.items()):

                ax = axes[i, j]
                values = []
                for a, v in SERIES:
                    df = tables[(d, a, v, c)]
                    ax.plot(df["k"], df[col], color=ANONYMIZERS[a][1],
                            linestyle=VARIANTS[v][2], linewidth=1.5)
                    values += list(df[col])

                base = baseline[(baseline["dataset"] == d) & (baseline["classifier"] == c)]
                zero = base.loc[base["predictor"] == "zero_rule_baseline", base_col].iloc[0]
                orig = base.loc[base["predictor"] == "original_data", base_col].iloc[0]
                ax.axhline(zero, color="black", linestyle=":", linewidth=1.5)
                ax.axhline(orig, color="gray", linestyle="-.", linewidth=1.5)
                values += [zero, orig]

                ax.set_xlim(START_K, STOP_K[d])
                ax.set_ylim(*y_limits(values, bounds))
                ax.set_title(f"{d_label} - {c_label}", fontsize=12)
                ax.grid(alpha=0.3)

                if i == 3:
                    ax.set_xlabel("k")

                    # Secondary X-axis: real number of equivalence classes at each table k
                    secax = ax.secondary_xaxis("bottom")
                    class_ks, class_counts = classes[d]
                    secax.set_xticks(class_ks)
                    secax.set_xticklabels([str(n) for n in class_counts], fontsize=8)

                    # Move the secondary axis below the main x-axis
                    secax.spines["bottom"].set_position(("outward", 40))
                    secax.set_xlabel(
                        f"Number of equivalence classes ({ANONYMIZERS[CLASS_SERIES[0]][0]}, "
                        f"{VARIANTS[CLASS_SERIES[1]][0]})", labelpad=5)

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
