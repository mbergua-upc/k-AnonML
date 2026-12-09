#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Computes the entropy l-diversity of the anonymized tables stored in results_l-diver/
(by default) and saves one row per table in a CSV file, together with k, s and the
l that was requested when the table was created.

Table layout read:
    <results_dir>/<dataset>/<method>/anon_tables/sensitive-<SA>_l_diversity-<L>_l_variant-<V>_t_closeness-<T>/s_<S>/<dataset>_anonymized_<K>_<REP>.csv

For every table the records are grouped in equivalence classes by their quasi-identifiers
(same QI columns as baseline_with_repetitions.py) and the Shannon entropy of the sensitive
attribute is computed in each class: H = -sum(p * ln p).
A table is entropy l-diverse when every class has H >= ln(l), so the l that the table really
reaches is:
    entropy_l = exp(min over classes of H)
This value can be compared directly with the l used to generate entropy l-diverse tables.
The distinct l-diversity (min number of different sensitive values per class) is also saved.

ARX leaves the suppressed records out of the privacy checks. They appear as records whose
quasi-identifiers are all '*', so the *_no_suppressed columns ignore that class (when the whole
table is generalized to '*' there is nothing else to ignore and they are equal to the other ones).

Output columns:
    dataset, method, sensitive, l_target, l_variant, s, k, rows, classes, min_class_size,
    suppressed_rows, distinct_l, min_entropy, entropy_l, distinct_l_no_suppressed,
    min_entropy_no_suppressed, entropy_l_no_suppressed

Usage:
    python l_diversity_entropy.py [--results-dir results_l-diver] [--output results_l-diver/l_entropy.csv]
"""

import argparse
import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = ROOT / 'results_entropy'
DEFAULT_OUTPUT = DEFAULT_RESULTS_DIR / 'l_entropy.csv'
# Quasi-identifier columns of every dataset (same as baseline_with_repetitions.py)
QI_INDEX = {
    'adult': [1, 2, 3, 4, 5, 6, 7, 8],
    'cahousing': [1, 2, 3, 8, 9],
    'cmc': [1, 2, 4],
    'mgm': [1, 2, 3, 4, 5],
}

CONFIG_RE = re.compile(r'sensitive-(?P<sensitive>.+)_l_diversity-(?P<l>.+)_l_variant-(?P<variant>[^_]+)_t_closeness-(?P<t>.+)')
TABLE_RE = re.compile(r'(?P<dataset>.+)_anonymized_(?P<k>\d+)_(?P<rep>\d+)\.csv')

FIELDS = ['dataset', 'method', 'sensitive', 'l_target', 'l_variant', 's', 'k', 'rows', 'classes',
          'min_class_size', 'suppressed_rows', 'distinct_l', 'min_entropy', 'entropy_l',
          'distinct_l_no_suppressed', 'min_entropy_no_suppressed', 'entropy_l_no_suppressed']


def entropy(counter):
    """Shannon entropy (natural log) of the values counted in `counter`."""
    total = sum(counter.values())
    return -sum(c / total * math.log(c / total) for c in counter.values())


def class_stats(classes):
    """Min entropy and min number of distinct values of the equivalence classes in `classes`."""
    min_entropy = min(entropy(c) for c in classes.values())
    return min(len(c) for c in classes.values()), min_entropy, math.exp(min_entropy)


def analyze_table(path, qi_index, sensitive):
    """Returns the statistics of one anonymized table."""
    classes = defaultdict(Counter)
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter=';')
        header = next(reader)
        sa_col = header.index(sensitive)
        for row in reader:
            classes[tuple(row[i] for i in qi_index)][row[sa_col]] += 1

    suppressed_key = ('*',) * len(qi_index)
    remaining = {key: c for key, c in classes.items() if key != suppressed_key} or classes
    distinct, min_entropy, entropy_l = class_stats(classes)
    distinct_ns, min_entropy_ns, entropy_l_ns = class_stats(remaining)
    return {
        'rows': sum(sum(c.values()) for c in classes.values()),
        'classes': len(classes),
        'min_class_size': min(sum(c.values()) for c in classes.values()),
        'suppressed_rows': sum(classes[suppressed_key].values()) if suppressed_key in classes else 0,
        'distinct_l': distinct,
        'min_entropy': min_entropy,
        'entropy_l': entropy_l,
        'distinct_l_no_suppressed': distinct_ns,
        'min_entropy_no_suppressed': min_entropy_ns,
        'entropy_l_no_suppressed': entropy_l_ns,
    }


def collect(results_dir):
    """Yields one result dict per anonymized table found in `results_dir`."""
    for path in sorted(Path(results_dir).glob('*/*/anon_tables/*/s_*/*_anonymized_*.csv')):
        config = CONFIG_RE.fullmatch(path.parent.parent.name)
        table = TABLE_RE.fullmatch(path.name)
        dataset = path.parents[4].name
        if config is None or table is None or dataset not in QI_INDEX:
            continue
        stats = analyze_table(path, QI_INDEX[dataset], config['sensitive'])
        yield {
            'dataset': dataset,
            'method': path.parents[3].name,
            'sensitive': config['sensitive'],
            'l_target': config['l'],
            'l_variant': config['variant'],
            's': path.parent.name.split('_', 1)[1],
            'k': int(table['k']),
            **stats,
        }


def main():
    parser = argparse.ArgumentParser(description='Entropy l-diversity of the anonymized tables.')
    parser.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS_DIR,
                        help='folder with the anonymized tables (default: results_l-diver)')
    parser.add_argument('--output', type=Path, default=None,
                        help='output CSV (default: <results-dir>/l_entropy.csv)')
    args = parser.parse_args()
    output = args.output or args.results_dir / 'l_entropy.csv'

    rows = sorted(collect(args.results_dir), key=lambda r: (r['dataset'], r['method'], r['s'], r['k']))
    with open(output, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f'{v:.6f}' if isinstance(v, float) else v for key, v in row.items()})
    print(f'{len(rows)} tables analyzed -> {output}')


if __name__ == '__main__':
    main()
