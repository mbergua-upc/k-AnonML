"""
Plot classification metrics against k for the t-closeness experiments.

Each figure represents one dataset and metric. Rows are classifiers, columns
are anonymization methods, and colors/markers distinguish the five t values.
Dashed horizontal lines show the original-data and zero-rule baselines.

Run from the repository root: python marta_figures/plot_t_closeness.py
The figures are saved in marta_figures/t_closeness/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results_t-closeness"
OUT_DIR = Path(__file__).resolve().parent / "t_closeness"

DATASETS = {"adult": "Adult", "cahousing": "CA Housing", "cmc": "CMC", "mgm": "MGM"}
CLASSIFIERS = {"rf": "RF", "xgb": "XGBoost", "knn": "k-NN", "svm": "SVM"}
METHODS = {
    "arx_optimal": "ARX optimal",
    "arx_sample": "ARX genetic",
    "incognito": "Incognito",
    "mondrian": "Mondrian",
}
T_VALUES = {
    "0.05": ("tab:blue", "o"),
    "0.1": ("tab:orange", "s"),
    "0.2": ("tab:green", "^"),
    "0.3": ("tab:red", "D"),
    "0.4": ("tab:purple", "v"),
}
METRICS = {
    "accuracy": ("accuracy", "Accuracy (%)"),
    "precision": ("precision", "Precision"),
    "recall": ("recall", "Recall"),
    "f1": ("f1_score", "F1 score"),
}

# The CSVs contain no k column; these are the settings used for these runs.
K_VALUES = list(range(2, 103, 20))


def load_results():
    tables = {}
    for dataset in DATASETS:
        for classifier in CLASSIFIERS:
            for method in METHODS:
                for t in T_VALUES:
                    suffix = "_s_3" if method.startswith("arx_") else ""
                    filename = f"{dataset}_{method}_{classifier}_k_102_t_{t}{suffix}.csv"
                    path = RESULTS / dataset / method / classifier / filename
                    table = pd.read_csv(path)
                    if len(table) != len(K_VALUES):
                        raise ValueError(
                            f"{path}: expected {len(K_VALUES)} rows for k={K_VALUES}, "
                            f"found {len(table)}"
                        )
                    table = table[list(METRICS)].apply(pd.to_numeric, errors="raise")
                    if table.isna().any().any():
                        raise ValueError(f"{path}: missing metric values")
                    tables[dataset, classifier, method, t] = table
    return tables


def main():
    tables = load_results()
    baseline = pd.read_csv(RESULTS / "original_baseline_summary.csv")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    handles = [
        Line2D([], [], color=color, marker=marker, linewidth=1.5, label=f"t = {t}")
        for t, (color, marker) in T_VALUES.items()
    ]
    handles.extend([
        Line2D([], [], color="black", linestyle="--", label="Original data"),
        Line2D([], [], color="gray", linestyle=":", label="Zero-rule"),
    ])

    for dataset, dataset_label in DATASETS.items():
        for metric, (baseline_column, metric_label) in METRICS.items():
            fig, axes = plt.subplots(4, 4, figsize=(18, 13), sharex=True, sharey="row")
            for row, (classifier, classifier_label) in enumerate(CLASSIFIERS.items()):
                subset = baseline[
                    (baseline["dataset"] == dataset) & (baseline["classifier"] == classifier)
                ].set_index("predictor")
                for col, (method, method_label) in enumerate(METHODS.items()):
                    ax = axes[row, col]
                    for t, (color, marker) in T_VALUES.items():
                        table = tables[dataset, classifier, method, t]
                        ax.plot(
                            K_VALUES, table[metric], color=color, marker=marker,
                            markersize=4, linewidth=1.4,
                        )
                    ax.axhline(subset.loc["original_data", baseline_column],
                               color="black", linestyle="--", linewidth=1)
                    ax.axhline(subset.loc["zero_rule_baseline", baseline_column],
                               color="gray", linestyle=":", linewidth=1.2)
                    ax.grid(alpha=0.25)
                    ax.set_xticks(K_VALUES)
                    if row == 0:
                        ax.set_title(method_label)
                    if col == 0:
                        ax.set_ylabel(f"{classifier_label}\n{metric_label}")
                    if row == len(CLASSIFIERS) - 1:
                        ax.set_xlabel("k")

            fig.suptitle(f"{dataset_label} - {metric_label} vs k (t-closeness)", fontsize=16)
            fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
            fig.tight_layout(rect=(0, 0.05, 1, 0.96))
            output = OUT_DIR / f"{dataset}_{metric}.png"
            fig.savefig(output, dpi=150)
            plt.close(fig)
            print(f"Guardada {output}")


if __name__ == "__main__":
    main()
