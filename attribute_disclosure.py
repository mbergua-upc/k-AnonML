#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Attribute disclosure metrics of the anonymized tables.

Threat model: the attacker knows the quasi-identifiers (QIs) of a person that is in the table,
finds the equivalence class (same generalized QIs) and guesses the most frequent sensitive value
of that class (Bayes-optimal attacker). Without the table the best guess is the global majority value.

Table layout read (same as l_diversity_entropy.py):
    <results_dir>/<dataset>/<method>/anon_tables/<config>/s_<S>/<dataset>_anonymized_<K>_<REP>.csv
<config> is either 'default' (the sensitive attribute is the dataset target, see SENSITIVE) or
'sensitive-<SA>_l_diversity-<L>_l_variant-<V>_t_closeness-<T>'.
The original table (datasets/<dataset>/<dataset>.csv, QIs without generalization) is added as
method 'original' with k=1 as the upper reference of the curves.

Per-table columns:
    rows, classes, min_class_size
    suppressed_pct       % of records with all the QIs generalized to '*'
    prior                accuracy of the attacker that does not see the QIs (global majority value)
    disclosure           accuracy of the attacker that uses the equivalence class:
                         sum_C max_s n(C, s) / N = E[max_s p(s | class of the record)]
    gain                 (disclosure - prior) / (1 - prior): 0 = learns nothing, 1 = learns everything
    homogeneous_pct      % of records in classes with a single sensitive value (homogeneity attack)
    high_risk_pct        % of records in classes where max_s p(s | class) >= --threshold
    max_class_prob       worst case: max over classes of max_s p(s | class)
    cond_entropy         H(SA | class) = sum_C |C|/N * H(C), in nats (record-weighted, not the worst class)
    global_entropy       H(SA)
    norm_mutual_info     1 - H(SA | class) / H(SA): fraction of the uncertainty about SA removed by the QIs

A second CSV (<output>_summary.csv) averages the per-table metrics over the seeds (s_*) and
repetitions for every (dataset, method, config, k).

Usage (from the repository root):
    python attribute_disclosure.py
    python attribute_disclosure.py --results-dir results_l-diversity --output results_l-diversity/attribute_disclosure.csv
    python attribute_disclosure.py --datasets adult mgm --methods mondrian incognito --threshold 0.8
"""

import argparse
import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from l_diversity_entropy import CONFIG_RE, QI_INDEX, TABLE_RE

ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = ROOT / 'results_k-anonymity_trends'
# Sensitive attribute used by the tables of the 'default' config
SENSITIVE = {
    'adult': 'salary-class',
    'cahousing': 'ocean_proximity',
    'cmc': 'method',
    'mgm': 'severity',
}
METRICS = ['rows', 'classes', 'min_class_size', 'suppressed_pct', 'prior', 'disclosure', 'gain',
           'homogeneous_pct', 'high_risk_pct', 'max_class_prob', 'cond_entropy', 'global_entropy',
           'norm_mutual_info']
KEY_FIELDS = ['dataset', 'method', 'sensitive', 'l_target', 'l_variant', 't_target']
FIELDS = KEY_FIELDS + ['s', 'k'] + METRICS


def entropy(counter):
    """Shannon entropy (natural log) of the values counted in `counter`."""
    total = sum(counter.values())
    return -sum(c / total * math.log(c / total) for c in counter.values())



def table_metrics(classes, suppressed_key, threshold):
    """Attribute disclosure metrics of a table given as {QI tuple: Counter of sensitive values}."""
    sizes = {key: sum(c.values()) for key, c in classes.items()}
    rows = sum(sizes.values())
    overall = Counter()
    for c in classes.values():
        overall.update(c)

    prior = max(overall.values()) / rows
    disclosure = sum(max(c.values()) for c in classes.values()) / rows
    global_entropy = entropy(overall)
    cond_entropy = sum(sizes[key] * entropy(c) for key, c in classes.items()) / rows
    class_prob = {key: max(c.values()) / sizes[key] for key, c in classes.items()}

    return {
        'rows': rows,
        'classes': len(classes),
        'min_class_size': min(sizes.values()),
        'suppressed_pct': 100 * sizes.get(suppressed_key, 0) / rows,
        'prior': prior,
        'disclosure': disclosure,
        'gain': (disclosure - prior) / (1 - prior) if prior < 1 else 0.0,
        'homogeneous_pct': 100 * sum(sizes[key] for key, c in classes.items() if len(c) == 1) / rows,
        'high_risk_pct': 100 * sum(sizes[key] for key, p in class_prob.items() if p >= threshold) / rows,
        'max_class_prob': max(class_prob.values()),
        'cond_entropy': cond_entropy,
        'global_entropy': global_entropy,
        'norm_mutual_info': 1 - cond_entropy / global_entropy if global_entropy > 0 else 0.0,
    }


def analyze_table(path, qi_names, sensitive, threshold):
    classes = defaultdict(Counter)
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.reader(f, delimiter=';')
        header = next(reader)
        qi_index = [header.index(name) for name in qi_names]
        sa_col = header.index(sensitive)
        for row in reader:
            classes[tuple(row[i] for i in qi_index)][row[sa_col]] += 1
    return table_metrics(classes, ('*',) * len(qi_index), threshold)


def qi_names(dataset):
    """Names of the QI columns, taken from the header of the original dataset."""
    with open(ROOT / 'datasets' / dataset / f'{dataset}.csv', newline='', encoding='utf-8-sig') as f:
        header = next(csv.reader(f, delimiter=';'))
    return [header[i] for i in QI_INDEX[dataset]]


def collect(results_dir, datasets, methods, threshold):
    """Yields one result dict per anonymized table found in `results_dir` (plus the original tables)."""
    names = {dataset: qi_names(dataset) for dataset in QI_INDEX}
    for dataset in sorted(datasets):
        if dataset not in QI_INDEX:
            continue
        stats = analyze_table(ROOT / 'datasets' / dataset / f'{dataset}.csv', names[dataset],
                              SENSITIVE[dataset], threshold)
        yield {'dataset': dataset, 'method': 'original', 'sensitive': SENSITIVE[dataset],
               'l_target': 'None', 'l_variant': 'None', 't_target': 'None', 's': '0', 'k': 1, **stats}

    for path in sorted(Path(results_dir).glob('*/*/anon_tables/*/s_*/*_anonymized_*.csv')):
        table = TABLE_RE.fullmatch(path.name)
        dataset, method = path.parents[4].name, path.parents[3].name
        if table is None or dataset not in datasets or dataset not in QI_INDEX:
            continue
        if methods and method not in methods:
            continue
        config = CONFIG_RE.fullmatch(path.parent.parent.name)
        sensitive, l_target, l_variant, t_target = (
            (config['sensitive'], config['l'], config['variant'], config['t'])
            if config else (SENSITIVE[dataset], 'None', 'None', 'None'))
        stats = analyze_table(path, names[dataset], sensitive, threshold)
        yield {'dataset': dataset, 'method': method, 'sensitive': sensitive, 'l_target': l_target,
               'l_variant': l_variant, 't_target': t_target, 's': path.parent.name.split('_', 1)[1],
               'k': int(table['k']), **stats}


def summarize(rows):
    """Mean and std of every metric over seeds/repetitions for each (config, k)."""
    groups = defaultdict(list)
    for row in rows:
        groups[(*(row[f] for f in KEY_FIELDS), row['k'])].append(row)
    summary = []
    for key, group in sorted(groups.items()):
        out = dict(zip(KEY_FIELDS + ['k'], key))
        out['n_tables'] = len(group)
        for metric in METRICS:
            values = [r[metric] for r in group]
            out[metric] = statistics.mean(values)
            out[metric + '_std'] = statistics.pstdev(values)
        summary.append(out)
    return summary


def write_csv(path, rows, fields):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f'{v:.6f}' if isinstance(v, float) else v for key, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description='Attribute disclosure metrics of the anonymized tables.')
    parser.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS_DIR,
                        help='folder with the anonymized tables (default: results_k-anonymity_trends)')
    parser.add_argument('--output', type=Path, default=None,
                        help='output CSV (default: <results-dir>/attribute_disclosure.csv)')
    parser.add_argument('--datasets', nargs='+', default=sorted(QI_INDEX), help='datasets to analyze')
    parser.add_argument('--methods', nargs='+', default=None, help='methods to analyze (default: all)')
    parser.add_argument('--threshold', type=float, default=0.9,
                        help='max_s p(s | class) from which a record counts as high risk (default: 0.9)')
    args = parser.parse_args()
    output = args.output or args.results_dir / 'attribute_disclosure.csv'

    rows = sorted(collect(args.results_dir, set(args.datasets), args.methods, args.threshold),
                  key=lambda r: (r['dataset'], r['method'], r['sensitive'], r['l_target'], r['t_target'],
                                 r['s'], r['k']))
    write_csv(output, rows, FIELDS)
    summary_path = output.with_name(output.stem + '_summary.csv')
    summary = summarize(rows)
    write_csv(summary_path, summary,
              KEY_FIELDS + ['k', 'n_tables'] + [m + suffix for m in METRICS for suffix in ('', '_std')])
    print(f'{len(rows)} tables analyzed -> {output}\n{len(summary)} groups -> {summary_path}')


if __name__ == '__main__':
    main()
