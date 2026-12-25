"""Route only when the leading intent has enough support."""

import numpy as np
import pandas as pd


def sweep(truth, prediction, margin):
    """Evaluate cutoffs on validation, including ties.

    Args:
        truth: Reference categories.
        prediction: Estimated categories.
        margin: Gap between best and next score.

    Returns:
        Thresholds and conditional accuracy by coverage.
    """
    rows = []
    for threshold in np.unique(np.quantile(margin, np.linspace(0, 0.9, 46))):
        auto = margin >= threshold
        rows.append((threshold, auto.mean(), (truth[auto] == prediction[auto]).mean()))
    return pd.DataFrame(rows, columns=["threshold", "coverage", "accuracy"])


def choose(table):
    """Return the most inclusive cutoff meeting the validation target.

    Args:
        table: Candidate routing policies.

    Returns:
        A row and whether the target was met.
    """
    feasible = table[table.accuracy >= 0.9]
    if feasible.empty:
        return table.loc[table.accuracy.idxmax()], False
    return feasible.loc[feasible.coverage.idxmax()], True
