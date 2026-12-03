# -*- coding: utf-8 -*-
"""
Entry point used by the experiment script to run basic Mondrian k-anonymity,
optionally with l-diversity (distinct or entropy) and t-closeness.

`get_result_one` takes the raw dataset (list of rows), the generalization
hierarchies (att_trees), the value of k and the indexes of the quasi-identifiers
(QI) and non-QI attributes, plus the optional privacy models and the column of the
sensitive attribute they apply to. It works in three steps:
  1. Moves the QI columns to the front of every row (`reorder_columns`), which is
     the layout expected by `basic_mondrian.mondrian.mondrian`.
  2. Runs Mondrian on a deep copy of the data, so the original dataset is not
     modified, and prints k, the NCP (information loss) and the running time.
  3. Restores the original column order (`restore_column_order`) and returns the
     anonymized rows, with the QI values generalized.
"""
import copy
import sys
import os

from basic_mondrian.mondrian import mondrian

sys.path.insert(1, os.path.join(sys.path[0], '..'))
from utils.data import reorder_columns, restore_column_order


DATA_SELECT = 'a'
DEFAULT_K = 10


def extend_result(val):
    """
    separated with ',' if it is a list
    """
    if isinstance(val, list):
        return ','.join(val)
    return val


def get_result_one(att_trees, data, k, path, qi_index, SA_index,
                   sensitive_index=None, l_diversity=None, l_variant='distinct', t_closeness=None):
    """
    run basic_mondrian for one time, with k-anonymity and optionally l-diversity
    (l_variant 'distinct' or 'entropy') and t-closeness on the sensitive attribute,
    whose column index in `data` is `sensitive_index` (a non-QI column)
    """
    print("K=%d" % k)
    print("Mondrian")
    sensitive_pos = None
    if l_diversity is not None or t_closeness is not None:
        if sensitive_index is None or sensitive_index in qi_index:
            raise ValueError("l-diversity / t-closeness need a sensitive attribute that is not a quasi-identifier")
        # reorder_columns puts the QI first and keeps the order of the other columns
        sensitive_pos = len(qi_index) + sum(1 for i in range(sensitive_index) if i not in qi_index)
    result, eval_result = mondrian(att_trees, reorder_columns(
        copy.deepcopy(data), qi_index), k, len(qi_index), SA_index,
        l=l_diversity, l_variant=l_variant, t=t_closeness, sensitive_pos=sensitive_pos)
    print("NCP %0.2f" % eval_result[0] + "%")
    print("Running time %0.2f" % eval_result[1] + "seconds")
    return restore_column_order(result, qi_index)
