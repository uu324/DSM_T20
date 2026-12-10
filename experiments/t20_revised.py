"""Reanalyse the original baseline logs under the six-scenario T20 taxonomy."""

from dataclasses import asdict
import json
from os.path import relpath
from pathlib import Path

import numpy as np
import pandas as pd

from .t20_config import DRIFT_DATASETS, MODEL_SETTINGS, PHASE_SEED
from .t20_revised_metrics import (
    SCENARIOS, GAPS, STRENGTHS, AGREEMENTS, EXCLUSIONS, SCHEMES,
    thresholds, classify_revised, group_stats, scenario_tables, context_comparisons,
    conditional_auc_table, continuous_tables, weak_creation_comparisons,
)
from .t20_scenarios import (
    add_creation_outcomes, add_periods, classify, fit_thresholds, split_calibration, valid_pair,
)


def inspect_run(rows, rules):
    """Fail visibly if a saved run violates the scoring or structural accounting."""
    np.testing.assert_array_equal(rows.time_step, np.arange(1, len(rows)+1))
    np.testing.assert_array_equal(rows.n_rules_before.iloc[1:], rows.n_rules_after.iloc[:-1])
    np.testing.assert_array_equal(rows.n_rules_before + rows.created - rows.pruned, rows.n_rules_after)
    np.testing.assert_array_equal(rows.created.cumsum(), rows.created_cumulative)
    assert rows.n_rules_after.iloc[-1] == len(rules)
    scored = rows.loc[rows.evaluated].copy()
    assert rows.loc[~rows.evaluated, "predicted_class"].isna().all()
    np.testing.assert_array_equal(scored.predicted_class == scored.true_class, scored.correct)
    np.testing.assert_array_equal(1-scored.correct, scored.error)
    with_two = scored.dropna(subset=["top2_activation"])
    np.testing.assert_allclose(with_two.top1_activation - with_two.top2_activation, with_two.raw_gap, atol=1e-15)
    two_positive = with_two[(with_two.top1_activation+with_two.top2_activation) > 0]
    np.testing.assert_allclose(
        (two_positive.top1_activation-two_positive.top2_activation)
        / (two_positive.top1_activation+two_positive.top2_activation), two_positive.normalized_gap, atol=1e-15,
    )
    prefs = scored.dropna(subset=["top1_class", "top2_class"])
    np.testing.assert_array_equal(prefs.agreement, np.where(prefs.top1_class == prefs.top2_class, "agree", "disagree"))
    return scored


def seed42_metrics(source, datasets=None):
    rows = pd.read_csv(source / "final_metrics.csv")
    selected = rows.loc[rows.seed.eq(PHASE_SEED)]
    if datasets is not None:
        selected = selected.loc[selected.dataset.isin(datasets)]
    have = selected.groupby("dataset").model.agg(list)
    if selected.empty or any(sorted(models) != ["pa_baseline", "safe_baseline"] for models in have):
        raise ValueError("Each requested dataset must have both original baselines at seed 42")
    if datasets is not None and set(have.index) != set(datasets):
        raise ValueError("A requested dataset is missing at seed 42")
    return selected


def legacy_tables(rows):
    results = []
    for field in ("legacy_competition_scenario", "competition_scenario"):
        labels = rows[field].fillna("Not eligible")
        for label in labels.unique():
            results.append(dict(method="legacy" if field.startswith("legacy") else "revised",
                                scenario=label, share_all=labels.eq(label).mean(),
                                **group_stats(rows.loc[labels.eq(label)])))
    transitions = []
    for (old, new), data in rows.groupby(["legacy_competition_scenario", "competition_scenario"], dropna=False):
        denominator = rows.legacy_competition_scenario.eq(old).sum()
        transitions.append(dict(legacy_scenario=old, revised_scenario=new if pd.notna(new) else "Not eligible",
                                share_of_legacy_group=len(data)/denominator, **group_stats(data)))
    return pd.DataFrame(results), pd.DataFrame(transitions)


def imagesegments_diagnostics(calibration, assessment, legacy_cutoffs):
    distributions, margins, gates = [], [], []
    for split, rows in (("calibration", calibration), ("assessment", assessment)):
        for field in ("top1_activation", "top2_activation", "raw_gap", "normalized_gap"):
            values = rows[field].dropna()
            q = values.quantile([0, .25, .50, .75, 1]).tolist()
            distributions.append(dict(split=split, variable=field, n=len(values), distinct=values.nunique(),
                                      zero_count=int(values.eq(0).sum()), q0=q[0], q25=q[1], q50=q[2],
                                      q75=q[3], q100=q[4], mean_n_rules=rows.n_rules_before.mean()))
        for column, categories in (
            ("activation_strength_group", STRENGTHS), ("rule_agreement_group", AGREEMENTS),
            ("gap_category", GAPS), ("competition_scenario", tuple(SCENARIOS)),
            ("scenario_gap_group", tuple(f"{s}-{g}" for s in SCENARIOS for g in GAPS)),
            ("top1_class", sorted(rows.top1_class.dropna().unique())),
            ("top2_class", sorted(rows.top2_class.dropna().unique())),
            ("true_class", sorted(rows.true_class.dropna().unique())),
        ):
            counts = rows[column].value_counts(dropna=True)
            for value in categories:
                n = counts.get(value, 0)
                margins.append(dict(split=split, variable=column, category=value, n=n, share=n/len(rows)))
            if rows[column].isna().any():
                n = rows[column].isna().sum()
                margins.append(dict(split=split, variable=column, category="Undefined", n=n, share=n/len(rows)))
        pair = rows.valid_pair
        small = pair & rows.raw_gap.le(legacy_cutoffs.gap)
        strong = pair & rows.top2_activation.ge(legacy_cutoffs.high)
        weak = pair & rows.top1_activation.le(legacy_cutoffs.low)
        for label, mask in (
            ("valid_pair", pair), ("equal_activations", pair & rows.top1_activation.eq(rows.top2_activation)),
            ("both_activations_zero", pair & rows.top1_activation.eq(0) & rows.top2_activation.eq(0)),
            ("all_rules_equal", rows.all_rules_equal), ("tied_at_top2_with_other_rule", rows.tied_at_top2),
            ("legacy_small", small), ("legacy_strong_before_overlap_check", strong),
            ("legacy_weak_before_overlap_check", weak), ("legacy_strong_and_small", strong & small),
            ("legacy_weak_and_small", weak & small), ("legacy_overlap", weak & strong),
        ):
            gates.append(dict(split=split, group=label, n=mask.sum(), share=mask.mean()))
    return tuple(map(pd.DataFrame, (distributions, margins, gates)))


def inspect_imagesegments_activations(rows, other_path):
    """Check saved ranking against the other rules from each pre-update snapshot."""
    other_rules = pd.read_csv(other_path).set_index("time_step")
    checks = []
    for row in rows.itertuples(index=False):
        others = other_rules.loc[row.time_step, "activations"] if row.time_step in other_rules.index else "[]"
        activations = np.asarray(json.loads(others), dtype=float)
        valid = activations[np.isfinite(activations) & (activations >= 0)]
        if np.isfinite(row.top2_activation):
            assert (valid <= row.top2_activation + 1e-15).all()
        checks.append((len(valid) == row.n_rules_before - 2 and row.n_rules_before >= 2
                       and row.top1_activation == row.top2_activation and (valid == row.top2_activation).all(),
                       np.isclose(valid, row.top2_activation, rtol=0, atol=1e-15).any()))
    all_equal, top2_tie = zip(*checks)
    return rows.assign(all_rules_equal=all_equal, tied_at_top2=top2_tie)


def bananas_diagnostics(rows):
    strong_same = rows.loc[rows.competition_scenario.eq("A")].copy()
    strong_same["time_block"] = ((strong_same.time_step-1)//500*500+1).astype(int)
    strongest = strong_same.top1_rule_id.astype("Int64")
    second = strong_same.top2_rule_id.astype("Int64")
    strong_same["rule_pair"] = (strongest.where(strongest <= second, second).astype(str)
                                + "/" + second.where(strongest <= second, strongest).astype(str))
    strong_same["support_true"] = strong_same.top1_class.eq(strong_same.true_class)
    output = []
    for dimension, grouped in (
        ("overall", [("All", strong_same)]),
        ("gap", [(gap, strong_same.loc[strong_same.gap_category.eq(gap)]) for gap in GAPS]),
        ("legacy_membership", strong_same.groupby("legacy_competition_scenario")),
        ("true_class", strong_same.groupby("true_class")),
        ("supported_class", strong_same.groupby("top1_class")),
        ("time_block", strong_same.groupby("time_block")),
        ("rule_pair", strong_same.groupby("rule_pair")),
    ):
        for value, data in grouped:
            correct_support = data.support_true
            output.append(dict(dimension=dimension, group=value, n=len(data), n_errors=int(data.error.sum()),
                               error_rate=data.error.mean(), support_true_n=correct_support.sum(),
                               support_wrong_n=(~correct_support).sum(),
                               errors_with_true_support=int(data.loc[correct_support, "error"].sum()),
                               errors_with_wrong_support=int(data.loc[~correct_support, "error"].sum())))
    return pd.DataFrame(output)


def analyze_revised(source: Path, output: Path, datasets=None):
    manifest = json.loads((source / "manifest.json").read_text())
    expected = {key: MODEL_SETTINGS[key] for key in ("safe_baseline", "pa_baseline")}
    if not manifest.get("safe_merge_enabled") or manifest.get("models") != expected:
        raise ValueError("Use phase logs collected with the original SAFE / PA baselines")
    metrics = seed42_metrics(source, datasets)
    output.mkdir(parents=True, exist_ok=(source.resolve() == output.resolve()))
    analysis = output / "analysis"
    analysis.mkdir(exist_ok=False)
    table_dir = analysis / "tables"
    table_dir.mkdir()
    tables = {}

    def add(name, frame, identity):
        tables.setdefault(name, []).append(frame.assign(**identity))

    for record in metrics.itertuples(index=False):
        dataset, model = record.dataset, record.model
        identity = dict(dataset=dataset, model=model, seed=PHASE_SEED)
        source_run = source / dataset / f"seed_{PHASE_SEED}" / model
        full = pd.read_csv(source_run / "observations.csv")
        assert full.seed.eq(PHASE_SEED).all() and full.dataset.eq(dataset).all() and full.model.eq(model).all()
        scored = inspect_run(full, pd.read_csv(source_run / "final_rules.csv"))
        scored = add_periods(add_creation_outcomes(scored), dataset, len(full))
        if dataset == "ImageSegments_real":
            scored = inspect_imagesegments_activations(scored, source_run / "other_rule_activations.csv.gz")
        scored["at_rule_cap"] = scored.n_rules_before.ge(expected[model]["max_rules"])
        calibration, assessment = split_calibration(scored, dataset)
        old_cutoffs = fit_thresholds(calibration, (.25, .75, .25))
        old = classify(assessment, old_cutoffs).scenario
        old_path = source/"analysis"/"phase1"/"observation_logs"/dataset/model/f"seed_{PHASE_SEED}"/"observations.csv"
        if old_path.is_file():
            known = pd.read_csv(old_path, usecols=["time_step","phase_split","scenario"])
            known = known.loc[known.phase_split.eq("assessment")]
            np.testing.assert_array_equal(known.time_step, assessment.time_step)
            np.testing.assert_array_equal(known.scenario, old)
        assessment["legacy_competition_scenario"] = old
        for scheme, q in SCHEMES.items():
            cutoffs = thresholds(calibration, q)
            rows = classify_revised(assessment, cutoffs)
            scenarios, strata = scenario_tables(rows)
            assert scenarios.n.sum() == strata.n.sum() == rows.eligibility.eq("Eligible").sum()
            comparisons = context_comparisons(rows)
            add("thresholds", pd.DataFrame([dict(
                scheme=scheme, q_low=q[0], q_high=q[1], calibration_start=calibration.time_step.iloc[0],
                calibration_end=calibration.time_step.iloc[-1], calibration_n=len(calibration),
                valid_calibration_pairs=int(valid_pair(calibration).sum()), assessment_n=len(rows), **asdict(cutoffs),
            )]), identity)
            add("sensitivity_scenarios", scenarios.assign(scheme=scheme), identity)
            add("sensitivity_scenario_gap", strata.assign(scheme=scheme), identity)
            add("sensitivity_context", comparisons.assign(scheme=scheme), identity)
            if scheme == "primary":
                primary, primary_cutoffs = rows, cutoffs
                add("scenarios", scenarios, identity)
                add("scenario_gap", strata, identity)
                add("matched_agreement", comparisons, identity)

        eligible = primary.competition_scenario.notna()
        assert primary.eligibility.eq("Eligible").equals(eligible)
        assert not primary.loc[eligible, "scenario_gap_group"].isna().any()
        exclusions = [dict(group="Eligible", **group_stats(primary.loc[eligible])),
                      dict(group="Global", **group_stats(primary))]
        exclusions.extend(dict(group=reason, **group_stats(primary.loc[primary.eligibility.eq(reason)]))
                          for reason in EXCLUSIONS)
        add("coverage", pd.DataFrame(exclusions), identity)
        cap_rows = []
        for label in ("Global", *SCENARIOS):
            group = primary if label == "Global" else primary.loc[primary.competition_scenario.eq(label)]
            for gap in ("All", *GAPS):
                conditioned = group if gap == "All" else group.loc[group.gap_category.eq(gap)]
                for at_cap in (False, True):
                    subset = conditioned.loc[conditioned.at_rule_cap.eq(at_cap)]
                    cap_rows.append(dict(scenario=label, gap=gap, at_rule_cap=at_cap, **group_stats(subset)))
        add("creation_cap_status", pd.DataFrame(cap_rows), identity)
        add("weak_creation_comparisons", weak_creation_comparisons(primary), identity)
        add("conditional_auc", conditional_auc_table(primary), identity)
        curves, heatmap = continuous_tables(calibration, primary)
        add("gap_bins", curves, identity)
        add("gap_activation_heatmap", heatmap, identity)
        sums, transfers = legacy_tables(primary)
        add("legacy_scenarios", sums, identity)
        add("legacy_transitions", transfers, identity)

        reference = classify_revised(calibration, primary_cutoffs)
        reference["legacy_competition_scenario"] = "Calibration"
        joined = pd.concat([reference.assign(phase_split="calibration"), primary.assign(phase_split="assessment")])
        log_path = analysis/"observation_logs"/dataset/model
        log_path.mkdir(parents=True)
        joined.to_csv(log_path/"observations.csv", index=False)

        if dataset == "ImageSegments_real":
            for name, frame in zip(("imagesegments_distributions", "imagesegments_marginals", "imagesegments_legacy_gates"),
                                   imagesegments_diagnostics(reference, primary, old_cutoffs)):
                add(name, frame, identity)
        if dataset == "Bananas_real" and model == "safe_baseline":
            add("bananas_safe_strong_same", bananas_diagnostics(primary), identity)
        if dataset in DRIFT_DATASETS:
            for period, group in primary.groupby("period", sort=False):
                period_scenarios, period_strata = scenario_tables(group)
                add("drift_period_scenarios", period_scenarios.assign(period=period,
                    time_start=group.time_step.min(), time_end=group.time_step.max(), period_n=len(group),
                    eligible_n=group.competition_scenario.notna().sum(), period_error_rate=group.error.mean()), identity)
                add("drift_period_scenario_gap", period_strata.assign(period=period), identity)
                add("drift_period_auc", conditional_auc_table(group).assign(period=period), identity)
        print(f"Revised {dataset} / {model} / seed {PHASE_SEED}", flush=True)

    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in tables.items()}
    keys = ["dataset", "model", "seed", "scenario"]
    auc = tables["conditional_auc"].loc[lambda data: data.scope.eq("Scenario")].rename(
        columns={"group": "scenario", "auc": "raw_gap_error_auc"})
    columns = ["label", "n", "share_eligible", "error_rate", "mean_raw_gap", "attempt_rate", "retained_rate"]
    tables["final_results"] = tables["scenarios"][keys + columns].merge(
        auc[keys + ["raw_gap_error_auc"]], on=keys, validate="one_to_one")
    tables["agreement_error_differences"] = tables["matched_agreement"].query('gap == "All"')
    for name, frame in tables.items():
        frame.to_csv(table_dir/f"{name}.csv", index=False)
    metrics.to_csv(output/"baseline_metrics_seed42.csv", index=False)
    (output/"revision_manifest.json").write_text(json.dumps({
        "source": relpath(source, output), "seed": PHASE_SEED,
        "datasets": metrics.dataset.unique().tolist(), "models": expected,
        "warmup": manifest["warmup"],
        "preprocessing": manifest.get("preprocessing", "warmup_min_max"),
        "rolling_window": manifest["rolling_window"],
        "assessment": "first scored chronological prefix excluded from assessment",
    }, indent=2), encoding="utf-8")
    from .t20_revised_plots import plot_all
    from .t20_revised_report import write_revised_report
    plot_all(analysis, metrics, tables)
    write_revised_report(analysis, metrics, tables, warmup=manifest["warmup"])
