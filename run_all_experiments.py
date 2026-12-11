#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Runs baseline_with_repetitions.py for every combination of dataset, classifier
and anonymization method defined below.
    - Datasets: adult, cahousing, cmc, mgm
    - Classifiers: knn, rf, svm, xgb
    - Anonymization methods: mondrian (k-anonymity, optionally l-diversity and t-closeness), tdg, cb (Default: knn),
      ola (Default: suppresion 3%, gweight), mdav, datafly,
      incognito (k-anonymity, optionally l-diversity or t-closeness) and the arx_* methods
"""

import csv
import subprocess
import sys
from itertools import product
from pathlib import Path

DATASETS = ['adult','cahousing', 'cmc', 'mgm']
CLASSIFIERS = ['knn', 'rf', 'svm', 'xgb']
# METHODS = ['mondrian', 'tdg', 'cb', 'ola', 'mdav', 'datafly', 'incognito', 'arx_sample', 'arx_optimal', 'arx_bottom_up']
METHODS = ['arx_optimal', 'arx_sample', 'incognito', 'mondrian']

START_K = 2
STOP_K = {"adult": 15000, "cahousing": 10000, "cmc": 735, "mgm": 415}
STEP_K = {"adult": 198, "cahousing": 132, "cmc": 10, "mgm": 6}

STOP_K = {"adult": 102, "cahousing": 102, "cmc": 102, "mgm": 102}
STEP_K = {"adult": 20, "cahousing": 20, "cmc": 20, "mgm": 20}

# Clustering-based anonymization (CB) algorithm to use: 'knn', 'kmember' or 'kmeans'
CB_ALG = 'kmember'

# OLA parameters: start, stop and step for suppression percentage (s) and metric to use: 'aecs', 'gweight', 'prec' or 'dm'
OLA_START_S = 3
OLA_STOP_S = 3
OLA_STEP_S = 1
OLA_METRIC = 'gweight'

# Mondrian: k-anonymity only (None) or also l-diversity (l, 'distinct' or 'entropy') and/or t-closeness (t, 0-1).
MONDRIAN_L_DIVERSITY = {"adult": None, "cahousing": None, "cmc": None, "mgm": None}
MONDRIAN_L_VARIANT = 'distinct'  # 'distinct' or 'entropy'
MONDRIAN_T_CLOSENESS = 0.40 

# Incognito: k-anonymity only (None, None), Incognito_L (l, 'distinct', 'entropy' or 'recursive') or Incognito_T (t, 0-1).
# Use only one of INCOGNITO_L_DIVERSITY and INCOGNITO_T_CLOSENESS.
INCOGNITO_L_DIVERSITY = {"adult": None, "cahousing": None, "cmc": None, "mgm": None}
INCOGNITO_L_VARIANT = 'distinct'  # 'distinct', 'entropy' or 'recursive'
INCOGNITO_C = 3.0  # only for the recursive variant
INCOGNITO_T_CLOSENESS = 0.40

# ARX parameters: start, stop and step for suppression percentage (s), l-diversity (l, 'distinct' or 'entropy') and t-closeness (t, 0-1).
ARX_START_S = 3
ARX_STOP_S = 3
ARX_STEP_S = 1
ARX_L_DIVERSITY = {"adult": None, "cahousing": None, "cmc": None, "mgm": None}
ARX_L_VARIANT = 'entropy'  # 'distinct' or 'entropy'
ARX_T_CLOSENESS = 0.40  # None or 0-1

SCRIPT = Path(__file__).resolve().parent / 'baseline_with_repetitions.py'
RESULTS_DIR = SCRIPT.parent / 'results'
BASELINE_DIR = RESULTS_DIR / 'original_baseline'
SUMMARY_PATH = RESULTS_DIR / 'original_baseline_summary.csv'


def build_command(dataset, classifier, method):
    cmd = [
        sys.executable, str(SCRIPT),
        '--dataset', dataset,
        '--classifier', classifier,
        '--start-k', str(START_K),
        '--stop-k', str(STOP_K[dataset]),
        '--step-k', str(STEP_K[dataset]),
        method,
    ]
    if method == 'cb':
        cmd += ['--cb-alg', CB_ALG]
    elif method == 'mondrian':
        if MONDRIAN_L_DIVERSITY[dataset] is not None:
            cmd += ['--l-diversity', str(MONDRIAN_L_DIVERSITY[dataset]), '--l-variant', MONDRIAN_L_VARIANT]
        if MONDRIAN_T_CLOSENESS is not None:
            cmd += ['--t-closeness', str(MONDRIAN_T_CLOSENESS)]
    elif method == 'ola':
        cmd += [
            '--start-s', str(OLA_START_S),
            '--stop-s', str(OLA_STOP_S),
            '--step-s', str(OLA_STEP_S),
            '--metric', OLA_METRIC,
        ]
    elif method == 'arx_sample' or method == 'arx_optimal' or method == 'arx_bottom_up':
        cmd += [
            '--start-s', str(ARX_START_S),
            '--stop-s', str(ARX_STOP_S),
            '--step-s', str(ARX_STEP_S),
        ]
        if ARX_L_DIVERSITY[dataset] is not None:
            cmd += ['--l-diversity', str(ARX_L_DIVERSITY[dataset]), '--l-variant', ARX_L_VARIANT]   
        if ARX_T_CLOSENESS is not None:
            cmd += ['--t-closeness', str(ARX_T_CLOSENESS)]
    elif method == 'incognito':
        if INCOGNITO_L_DIVERSITY[dataset] is not None:
            cmd += ['--l-diversity', str(INCOGNITO_L_DIVERSITY[dataset]), '--l-variant', INCOGNITO_L_VARIANT]
            if INCOGNITO_L_VARIANT == 'recursive':
                cmd += ['--c', str(INCOGNITO_C)]
        if INCOGNITO_T_CLOSENESS is not None:
            cmd += ['--t-closeness', str(INCOGNITO_T_CLOSENESS)]
    return cmd


def write_original_baseline_summary():
    with open(SUMMARY_PATH, 'w', newline='') as summary_file:
        writer = csv.writer(summary_file)
        writer.writerow(['dataset', 'classifier', 'predictor', 'accuracy', 'precision', 'recall', 'f1_score'])
        for dataset, classifier in product(DATASETS, CLASSIFIERS):
            source = BASELINE_DIR / f'{dataset}_{classifier}.csv'
            if not source.exists():
                print(f'WARNING: missing baseline file for {dataset} {classifier}: {source}', flush=True)
                continue
            with open(source, newline='') as source_file:
                for row in csv.DictReader(source_file):
                    writer.writerow([dataset, classifier, row['predictor'], row['accuracy'],
                                     row['precision'], row['recall'], row['f1_score']])
    print(f'Original-data baseline summary written to {SUMMARY_PATH}', flush=True)


def main():
    failures = []
    for dataset, classifier, method in product(DATASETS, CLASSIFIERS, METHODS): 
        cmd = build_command(dataset, classifier, method)
        print(f'Running: {" ".join(cmd)}', flush=True)
        result = subprocess.run(cmd, cwd=SCRIPT.parent)
        if result.returncode != 0:
            failures.append((dataset, classifier, method, result.returncode))
            print(f'FAILED (exit code {result.returncode}): {dataset} {classifier} {method}', flush=True)

    write_original_baseline_summary()

    if failures:
        print(f'\n{len(failures)} run(s) failed:')
        for dataset, classifier, method, code in failures:
            print(f'  {dataset} {classifier} {method} (exit code {code})')
        sys.exit(1)

    print('\nAll runs finished successfully.')


if __name__ == '__main__':
    main()

# To run this script (with the .venv activado), use the command: python run_all_experiments.py