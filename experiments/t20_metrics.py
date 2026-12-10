"""Rolling prequential, structural and raw-gap metrics."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .t20_config import WINDOW


def rolling(values, window=WINDOW):
    series = pd.Series(values, dtype=float)
    result = series.rolling(window, min_periods=1).mean()
    result.iloc[:window-1] = np.nan
    return result


def add_curves(rows):
    scored = rows.loc[rows.evaluated]
    rows.loc[scored.index, "cumulative_accuracy"] = scored.correct.expanding().mean()
    rows.loc[scored.index, "rolling_accuracy"] = rolling(scored.correct)
    rows["rolling_error_rate"] = 1 - rows.rolling_accuracy
    for gap in ("raw_gap", "normalized_gap"):
        rows.loc[scored.index, f"rolling_{gap}"] = rolling(scored[gap])
    rows["rolling_creations_per_500"] = rows.created.rolling(WINDOW, min_periods=WINDOW).sum()
    return rows


def future_creation(events, horizon):
    """Flag creation in t+1 through t+h. Censor the last h observations."""
    events = np.asarray(events)
    result = np.full(len(events), np.nan)
    if len(events) > horizon:
        cumulative = np.r_[0, np.cumsum(events)]
        result[:-horizon] = cumulative[horizon+1:] > cumulative[1:-horizon]
    return result


def auc_for_small_gap(gaps, outcomes):
    gaps, outcomes = np.asarray(gaps, dtype=float), np.asarray(outcomes)
    valid = np.isfinite(gaps) & np.isfinite(outcomes)
    ranks = rankdata(-gaps[valid])
    positive = outcomes[valid] == 1
    n_positive, n_negative = positive.sum(), (~positive).sum()
    if not n_positive or not n_negative:
        return np.nan
    return (ranks[positive].sum() - n_positive * (n_positive+1)/2) / (n_positive*n_negative)


def summarize(rows, rules):
    scored = rows[rows.evaluated]
    defined_agreement = scored.loc[scored.agreement.isin(("agree", "disagree")), "agreement"]
    result = dict(
        n_observations=len(rows), n_evaluated=len(scored), n_errors=int(scored.error.sum()),
        prequential_accuracy=scored.correct.mean(), overall_error_rate=scored.error.mean(),
        final_rules=int(rows.n_rules_after.iloc[-1]), max_rules_observed=int(rows.n_rules_after.max()),
        total_created=int(rows.created.sum()), total_pruned=int(rows.pruned.sum()),
        evaluated_created=int(scored.created.sum()), creations_per_500=WINDOW*scored.created.mean(),
        creations_per_500_last=WINDOW*scored.created.tail(WINDOW).mean(),
        surviving_rule_slot_shifts=int(scored.surviving_rule_slot_shift.sum()),
        median_final_support=rules.support.median(), max_final_support=rules.support.max(),
        total_execution_s=(rows.update_ms.sum() + rows.prediction_ms.sum()) / 1000,
        prediction_ms=scored.prediction_ms.mean(), update_ms=scored.update_ms.mean(),
        processing_ms=(scored.prediction_ms+scored.update_ms).mean(),
        warmup_update_s=rows.loc[~rows.evaluated, "update_ms"].sum() / 1000,
        abstentions=int(scored.predicted_class.isna().sum()),
        defined_rule_agreement=len(defined_agreement),
        rule_agreement_rate=(defined_agreement == "agree").mean(),
    )
    for gap in ("raw_gap", "normalized_gap"):
        result[f"mean_{gap}"] = scored[gap].mean()
        result[f"valid_{gap}"] = int(scored[gap].notna().sum())
        result[f"auc_{gap}_small_predicts_error"] = auc_for_small_gap(scored[gap], scored.error)
    return result
