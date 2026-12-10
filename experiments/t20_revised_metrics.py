"""Label strength, agreement and gap separately in the revised T20 analysis."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .t20_metrics import auc_for_small_gap
from .t20_scenarios import MIN_GROUP, valid_pair, fit_bins, conditional_bins

STRENGTHS = ("Strong", "Weak", "Mixed")
AGREEMENTS = ("Same", "Different")
GAPS = ("Small", "Medium", "Large")
SCENARIOS = dict(zip("ABCDEF", ((s, a) for s in STRENGTHS for a in AGREEMENTS)))
LABELS = {code: f"{s} / {a}" for code, (s, a) in SCENARIOS.items()}
EXCLUSIONS = ("Insufficient rules", "Invalid activation pair", "Undefined preference", "Calibration unavailable")
SCHEMES = {"primary": (.25, .75), "alternative_a": (.20, .80), "alternative_b": (.30, .70)}


@dataclass(frozen=True)
class Cutoffs:
    activation_low: float
    activation_high: float
    gap_low: float
    gap_high: float


def thresholds(calibration, quantiles):
    valid = calibration.loc[valid_pair(calibration)]
    if valid.empty:
        return Cutoffs(*(np.nan,)*4)
    a = valid[["top1_activation", "top2_activation"]].to_numpy().ravel()
    return Cutoffs(*np.quantile(a, quantiles), *np.quantile(valid.raw_gap, quantiles))


def classify_revised(rows, cutoffs):
    pair = valid_pair(rows)
    calibrated = np.isfinite(list(vars(cutoffs).values())).all()
    strong = pair & calibrated & (rows.top2_activation >= cutoffs.activation_high)
    weak = pair & calibrated & (rows.top1_activation <= cutoffs.activation_low)
    # A boundary tie qualifies as Mixed, keeping the strength groups exhaustive and disjoint.
    strength = pd.Series(pd.NA, index=rows.index, dtype="string")
    strength.loc[pair & calibrated] = "Mixed"
    strength.loc[strong & ~weak] = "Strong"
    strength.loc[weak & ~strong] = "Weak"
    defined = pair & np.isfinite(rows.top1_class) & np.isfinite(rows.top2_class)
    agrees = rows.top1_class.eq(rows.top2_class)
    agreement = pd.Series(pd.NA, index=rows.index, dtype="string")
    agreement.loc[defined & agrees] = "Same"
    agreement.loc[defined & ~agrees] = "Different"
    small = pair & calibrated & (rows.raw_gap <= cutoffs.gap_low)
    large = pair & calibrated & ~small & (rows.raw_gap >= cutoffs.gap_high)
    gap = pd.Series(pd.NA, index=rows.index, dtype="string")
    gap.loc[pair & calibrated] = "Medium"
    gap.loc[small] = "Small"
    gap.loc[large] = "Large"
    scenario = pd.Series(pd.NA, index=rows.index, dtype="string")
    for code, (s, a) in SCENARIOS.items():
        scenario.loc[strength.eq(s) & agreement.eq(a)] = code
    status = np.select(
        [rows.n_rules_before < 2, ~pair, agreement.isna(), np.full(len(rows), not calibrated)],
        EXCLUSIONS, default="Eligible",
    )
    return rows.assign(valid_pair=pair, activation_strength_group=strength,
                       rule_agreement_group=agreement, gap_category=gap, competition_scenario=scenario,
                       scenario_gap_group=scenario + "-" + gap, eligibility=status)


def group_stats(rows):
    n = len(rows)
    errors = int(rows.error.sum())
    attempted = int(rows.rule_created.sum())
    retained = int(rows.retained_created.sum())
    cap_n = int(rows.at_rule_cap.sum())
    cap_attempts = int((rows.rule_created & rows.at_rule_cap).sum())
    future = rows.creation_next_10.dropna()
    future_retained = rows.retained_next_10.dropna()
    return dict(n=n, n_correct=n-errors, n_errors=errors, error_rate=rows.error.mean(),
                accuracy=rows.correct.mean(), mean_raw_gap=rows.raw_gap.mean(), median_raw_gap=rows.raw_gap.median(),
                mean_normalized_gap=rows.normalized_gap.mean(), mean_top1_activation=rows.top1_activation.mean(),
                mean_top2_activation=rows.top2_activation.mean(), mean_rules=rows.n_rules_before.mean(),
                creation_attempts=attempted, attempt_rate=rows.rule_created.mean(),
                retained_creations=retained, retained_rate=rows.retained_created.mean(),
                at_cap_n=cap_n, attempts_at_cap=cap_attempts, attempts_below_cap=attempted-cap_attempts,
                attempt_rate_at_cap=cap_attempts/cap_n if cap_n else np.nan,
                attempt_rate_below_cap=(attempted-cap_attempts)/(n-cap_n) if n>cap_n else np.nan,
                future_attempt_n=len(future), future_attempt_rate=future.mean(),
                future_retained_n=len(future_retained), future_retained_rate=future_retained.mean(),
                limited=n<MIN_GROUP)


def scenario_tables(rows):
    stats, strata = [], []
    eligible = rows.loc[rows.eligibility.eq("Eligible")]
    eligible_n = len(eligible)
    global_error_rate_pct = 100 * eligible.error.mean()
    for code, (strength, agreement) in SCENARIOS.items():
        selection = eligible.loc[eligible.competition_scenario.eq(code)]
        key = dict(scenario=code, label=f"{code} — {LABELS[code]}", strength=strength, agreement=agreement)
        stats.append(dict(**key, share_eligible=len(selection)/eligible_n if eligible_n else np.nan,
                          **group_stats(selection)))
        for gap in GAPS:
            cell = group_stats(selection.loc[selection.gap_category.eq(gap)])
            n, errors = cell["n"], cell["n_errors"]
            strata.append(dict(**key, gap=gap,
                              share_eligible=n / eligible_n if eligible_n else np.nan, **cell,
                              n_observations=n, n_incorrect=errors, n_total_observations=eligible_n,
                              conditional_error_rate_pct=100 * errors / n if n else np.nan,
                              observation_distribution_pct=100 * n / eligible_n if eligible_n else np.nan,
                              global_error_contribution_pct=100 * errors / eligible_n if eligible_n else np.nan,
                              global_error_rate_pct=global_error_rate_pct))
    cells = pd.DataFrame(strata)
    assert cells.n_observations.sum() == eligible_n
    assert cells.n_incorrect.sum() == eligible.error.sum()
    assert cells.n_correct.sum() == eligible.correct.sum()
    if eligible_n:
        np.testing.assert_allclose(cells.observation_distribution_pct.sum(), 100)
        np.testing.assert_allclose(cells.global_error_contribution_pct.sum(), global_error_rate_pct)
        occupied = cells.loc[cells.n_observations.gt(0)]
        np.testing.assert_allclose(occupied.global_error_contribution_pct,
                                   occupied.conditional_error_rate_pct * occupied.observation_distribution_pct / 100)
    return pd.DataFrame(stats), cells


def context_comparisons(rows):
    result = []
    for strength in STRENGTHS:
        band = rows.loc[rows.activation_strength_group.eq(strength)]
        for gap in ("All", *GAPS):
            selection = band if gap == "All" else band.loc[band.gap_category.eq(gap)]
            same = selection.loc[selection.rule_agreement_group.eq("Same")]
            diff = selection.loc[selection.rule_agreement_group.eq("Different")]
            delta = diff.error.mean() - same.error.mean()
            result.append(dict(strength=strength, gap=gap, same_n=len(same), different_n=len(diff),
                               same_error=same.error.mean(), different_error=diff.error.mean(),
                               different_minus_same=delta, different_minus_same_pp=100 * delta,
                               limited=min(len(same),len(diff))<MIN_GROUP))
    return pd.DataFrame(result)


def weak_creation_comparisons(rows):
    eligible = rows.loc[rows.competition_scenario.notna()]
    results = []
    for gap in ("All", *GAPS):
        comparison = eligible if gap == "All" else eligible.loc[eligible.gap_category.eq(gap)]
        weak = comparison.activation_strength_group.eq("Weak")
        for label, group in (("Weak", comparison.loc[weak]), ("Strong or Mixed", comparison.loc[~weak])):
            results.append(dict(gap=gap, strength=label, **group_stats(group)))
    return pd.DataFrame(results)


def conditional_auc_table(rows):
    data = rows.loc[rows.valid_pair]
    groups = [("Global", "All", data)]
    for scope, column, classes in (
        ("Strength", "activation_strength_group", STRENGTHS),
        ("Agreement", "rule_agreement_group", AGREEMENTS),
        ("Scenario", "competition_scenario", SCENARIOS),
    ):
        groups.extend((scope, name, data.loc[data[column].eq(name)]) for name in classes)
    return pd.DataFrame([
        dict(scope=scope, group=name, n=len(part), errors=int(part.error.sum()),
             correct=len(part)-int(part.error.sum()), auc=auc_for_small_gap(part.raw_gap, part.error),
             limited=len(part)<MIN_GROUP)
        for scope, name, part in groups
    ])


def continuous_tables(calibration, assessment):
    valid = calibration.loc[valid_pair(calibration)]
    edges = fit_bins(valid.raw_gap, 8)
    curves = pd.concat([conditional_bins(assessment.loc[assessment.activation_strength_group.eq(strength)],
                                         edges).assign(strength=strength) for strength in STRENGTHS])
    heatmap = conditional_bins(assessment, fit_bins(valid.raw_gap, 6), fit_bins(valid.top1_activation, 6))
    return curves, heatmap
