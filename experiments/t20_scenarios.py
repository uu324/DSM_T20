"""Shared calibration, legacy labels, event outcomes and continuous bins."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .t20_config import POSITION, WIDTH
from .t20_metrics import future_creation

MIN_GROUP = 30
DRIFT_START, DRIFT_END = POSITION - WIDTH//2, POSITION + WIDTH//2


@dataclass(frozen=True)
class Thresholds:
    low: float
    high: float
    gap: float


def valid_pair(rows: pd.DataFrame) -> pd.Series:
    a1, a2 = rows.top1_activation, rows.top2_activation
    return ((rows.n_rules_before >= 2) & np.isfinite(a1) & np.isfinite(a2)
            & np.isfinite(rows.raw_gap) & (a1 >= a2) & (a2 >= 0) & (rows.raw_gap >= 0))


def split_calibration(scored: pd.DataFrame, dataset: str):
    """Use only the initial scored prefix, leaving observations before Agrawal drift for evaluation."""
    available = int((scored.time_step <= DRIFT_START).sum()) if dataset == "ConceptDrift_Agrawal" else len(scored)
    if available < 2:
        raise ValueError(f"{dataset}: need at least two observations in the calibration-eligible prefix")
    stop = max(1, available//5)
    return scored.iloc[:stop].copy(), scored.iloc[stop:].copy()


def fit_thresholds(calibration: pd.DataFrame, quantiles: tuple[float, float, float]) -> Thresholds:
    pairs = calibration.loc[valid_pair(calibration)]
    if pairs.empty:
        return Thresholds(np.nan, np.nan, np.nan)
    pooled = pairs[["top1_activation", "top2_activation"]].to_numpy().ravel()
    low, high = np.quantile(pooled, quantiles[:2])
    return Thresholds(low, high, pairs.raw_gap.quantile(quantiles[2]))


def classify(rows: pd.DataFrame, thresholds: Thresholds) -> pd.DataFrame:
    pair = valid_pair(rows)
    strong = pair & (rows.top2_activation >= thresholds.high)
    weak = pair & (rows.top1_activation <= thresholds.low)
    boundary = strong & weak
    strong, weak = strong & ~boundary, weak & ~boundary
    small = pair & (rows.raw_gap <= thresholds.gap)
    enough = rows.n_rules_before >= 2
    strength = np.select(
        [boundary, strong, weak, ~pair, np.full(len(rows), not np.isfinite(thresholds.gap))],
        ["boundary_tie", "strong_pair", "weak_pair", "missing_pair", "unclassified"],
        default="intermediate",
    )
    scenario = np.select(
        [~enough, ~pair, small & strong & (rows.agreement == "agree"),
         small & strong & (rows.agreement == "disagree"), small & weak],
        ["Insufficient rules", "Undefined activation", "A", "B", "C"], default="Other",
    )
    return rows.assign(valid_pair=pair, small_gap=small, strength_group=strength, scenario=scenario)


def add_creation_outcomes(scored: pd.DataFrame) -> pd.DataFrame:
    created = scored.created > 0
    retained = created & (scored.created_rule_id != scored.pruned_rule_id)
    return scored.assign(rule_created=created, retained_created=retained,
                         retained_next_10=future_creation(retained, 10),
                         retained_next_50=future_creation(retained, 50))


def fit_bins(values, n_bins: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    cuts = np.unique(np.quantile(values, np.arange(1, n_bins)/n_bins)) if len(values) else []
    return np.r_[-np.inf, cuts, np.inf]


def bin_ids(values, edges) -> np.ndarray:
    return np.searchsorted(edges[1:-1], values, side="left")+1


def conditional_bins(rows, gap_edges, activation_edges=None):
    """Calibrated interval bins with identical boundaries across agreement panels."""
    data = rows.loc[rows.valid_pair].copy()
    data["gap_bin"] = bin_ids(data.raw_gap, gap_edges)
    if activation_edges is not None:
        data["activation_bin"] = bin_ids(data.top1_activation, activation_edges)
    dims = ["gap_bin"] if activation_edges is None else ["gap_bin", "activation_bin"]
    grid = [range(1, len(gap_edges))]
    if activation_edges is not None:
        grid.append(range(1, len(activation_edges)))
    index = pd.MultiIndex.from_product([("agree", "disagree"), *grid], names=["agreement", *dims])
    counts = data.groupby(["agreement", *dims]).error.agg(n="size", errors="sum").reindex(index, fill_value=0)
    counts["error_rate"] = counts.errors/counts.n.replace(0, np.nan)
    counts["sparse"] = counts.n < MIN_GROUP
    counts = counts.reset_index()
    counts["gap_lower"] = gap_edges[counts.gap_bin-1]
    counts["gap_upper"] = gap_edges[counts.gap_bin]
    if activation_edges is not None:
        counts["top1_lower"] = activation_edges[counts.activation_bin-1]
        counts["top1_upper"] = activation_edges[counts.activation_bin]
    return counts


def add_periods(rows: pd.DataFrame, dataset: str, stream_end: int) -> pd.DataFrame:
    steps = rows.time_step
    if dataset == "ConceptDrift_Agrawal":
        period = np.select([steps <= DRIFT_START, steps <= DRIFT_END], ["before", "during"], default="after")
    elif dataset == "RandomRBFDrift_synth":
        period = "block_" + pd.Series(np.minimum((steps-1)*4//stream_end+1, 4), index=rows.index).astype(str)
    else:
        period = "no_marked_drift"
    return rows.assign(period=period)
