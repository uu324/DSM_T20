"""Write the revised phase report from the tables used in the figures."""

import numpy as np

from .t20_config import MODEL_LABELS, WINDOW
from .t20_revised_metrics import SCENARIOS, LABELS, SCHEMES
from .t20_scenarios import MIN_GROUP


def table(lines, headers, data):
    lines.extend(("", "| " + " | ".join(headers) + " |",
                  "| " + " | ".join("---" for _ in headers) + " |"))
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in data)
    lines.append("")


def p(value):
    return f"{value:.2%}" if np.isfinite(value) else "N/A"


def d(value, digits=3):
    return f"{value:.{digits}g}" if np.isfinite(value) else "N/A"


def describe_error_contributions(lines, strata):
    lines.extend((
        "## Conditional risk, frequency and contribution to eligible global error",
        "",
        "Conditional error divides a cell's errors by its own observations. Observation distribution divides "
        "its observations by all eligible assessment observations in the run. Global error contribution divides "
        "its errors by that same eligible total, so it is measured in percentage points of global error. "
        "The 18 frequency shares sum to 100%, and their contributions sum to the eligible global error rate.",
        "",
        "The highest conditional rate below requires at least 30 observations. Frequency and contribution rankings "
        "use all populated cells. The heatmaps include every cell. Each pair of model panels shares a color scale. "
        "Frequency and contribution limits can vary by dataset, so cross-dataset comparisons use the printed values.",
    ))

    def leading_cell(cells, metric):
        if cells.empty:
            return "N/A"
        row = cells.nlargest(1, metric).iloc[0]
        return f"{row.scenario} / {row.gap} · {row[metric]:.2f}% (n={row.n_observations:,})"

    summary, agreement = [], []
    for (dataset, model), data in strata.groupby(["dataset", "model"], sort=False):
        occupied = data.loc[data.n_observations.gt(0)]
        if occupied.empty:
            continue
        scenario_shares = occupied.groupby("scenario").observation_distribution_pct.sum()
        common_scenario = f"{scenario_shares.idxmax()} · {scenario_shares.max():.2f}%"
        summary.append((
            dataset, MODEL_LABELS[model], common_scenario,
            leading_cell(occupied, "observation_distribution_pct"),
            leading_cell(occupied.loc[occupied.n_observations.ge(MIN_GROUP)], "conditional_error_rate_pct"),
            leading_cell(occupied, "global_error_contribution_pct"),
            leading_cell(occupied.loc[occupied.gap.eq("Small")], "global_error_contribution_pct"),
            f"{occupied.global_error_rate_pct.iloc[0]:.2f}%",
        ))
        same = occupied.loc[occupied.agreement.eq("Same")]
        different = occupied.loc[occupied.agreement.eq("Different")]
        agreement.append((
            dataset, MODEL_LABELS[model],
            *(f"{group.observation_distribution_pct.sum():.2f}%" for group in (same, different)),
            *(f"{group.global_error_contribution_pct.sum():.2f}" for group in (same, different)),
            p(same.n_incorrect.sum() / occupied.n_incorrect.sum()) if occupied.n_incorrect.sum() else "N/A",
        ))

    table(lines, ("Dataset", "Model", "Most frequent scenario", "Most frequent cell", "Highest conditional risk",
                  "Largest contribution", "Largest Small-gap contribution", "Eligible global error"), summary)
    table(lines, ("Dataset", "Model", "Same observations", "Different observations", "Same contribution (pp)",
                  "Different contribution (pp)", "Share of errors in Same"), agreement)

    observed = strata.loc[strata.n_observations.gt(0)]
    largest = observed.sort_values("global_error_contribution_pct", ascending=False).drop_duplicates(["dataset", "model"])
    if not largest.empty:
        mixed = largest.strength.eq("Mixed").sum()
        medium = largest.gap.eq("Medium").sum()
        lines.extend((
            f"The largest contribution came from a Mixed cell in {mixed} of {len(largest)} runs and from "
            f"a Medium gap cell in {medium} of those runs. The Small-gap column shows which scenario "
            "contributed most within Small, including cases where a different gap band led overall.",
            "",
        ))

    bananas = observed.loc[observed.dataset.eq("Bananas_real") & observed.model.eq("safe_baseline")]
    if not bananas.empty:
        highest = bananas.nlargest(1, "conditional_error_rate_pct").iloc[0]
        largest_burden = bananas.nlargest(1, "global_error_contribution_pct").iloc[0]
        lines.extend((
            f"For Bananas SAFE, the highest observed conditional rate was {highest.conditional_error_rate_pct:.2f}% "
            f"in {highest.scenario} / {highest.gap} (n={highest.n_observations:,}), contributing "
            f"{highest.global_error_contribution_pct:.2f} percentage points. The largest contribution came from "
            f"{largest_burden.scenario} / {largest_burden.gap}, which covered "
            f"{largest_burden.observation_distribution_pct:.2f}% of the evaluation. With "
            f"{largest_burden.conditional_error_rate_pct:.2f}% conditional error, it contributed "
            f"{largest_burden.global_error_contribution_pct:.2f} points.",
            "",
        ))

    same_shares = strata.loc[strata.agreement.eq("Same")].groupby(
        ["dataset", "model"]).observation_distribution_pct.sum(min_count=1).unstack("model").dropna()
    if not same_shares.empty:
        closer = (same_shares.pa_baseline.sub(50).abs() < same_shares.safe_baseline.sub(50).abs()).sum()
        lines.extend((
            f"The PA agreement split was closer to 50/50 in {closer} of {len(same_shares)} datasets. "
            "The agreement table shows how the frequency of Same can account for a large fraction of total "
            "errors even when specific Different cells have a higher conditional rate.",
            "",
        ))
    lines.extend(("[All cell metrics and denominators](tables/scenario_gap.csv) · [Heatmap index](#figures)", ""))


def write_revised_report(analysis, metrics, tables, *, warmup):
    scenarios = tables["scenarios"]
    strata = tables["scenario_gap"]
    comparisons = tables["matched_agreement"]
    coverage = tables["coverage"]
    global_rows = coverage.loc[coverage.group.eq("Global")]
    aucs = tables["conditional_auc"]
    transitions = tables["legacy_transitions"]
    if warmup:
        protocol = (
            f"The original traces used a {warmup}-observation warm-up, which also supplied the fixed Min–Max bounds. "
            f"Prequential scoring starts at step {warmup + 1:,}."
        )
    else:
        protocol = (
            "The original benchmark's Min–Max transform uses each feature's minimum and maximum across the whole "
            "stream before scoring. Those bounds use future feature values relative to early predictions. "
            "SAFE and PA predict before updating from the first observation, with zero warm-up steps."
        )
    lines = [
        "# T20 — Revised Competition Scenarios and Conditional Gap Analysis",
        "",
        "> What can the gap between the strongest and second-strongest rule activation tell us about ambiguous regions, errors, or future structural changes?",
        "",
        f"This analysis covers {len(metrics)} SAFE and PA baseline traces at seed 42. "
        f"It assesses {global_rows.n.sum():,} predictions after calibration. Each dataset and model is reported "
        "separately. The seed restriction leaves variation across synthetic streams unmeasured.",
        f"The six scenarios characterize {coverage.loc[coverage.group.eq('Eligible'), 'n'].sum():,} eligible predictions. "
        "The earlier small-gap requirement combined two questions about the strength of the rules and the margin "
        "between them. The revision estimates error and creation rates in each combination.",
        "",
        "## Methods",
        "",
        protocol,
        "",
        "Agrawal uses 20% of the scored prefix through step 2,000 "
        "and the other streams use the first 20% of their scored observations. Quantiles were computed on the "
        "pooled absolute top-1 and top-2 activations of valid pairs. Strong requires top-2 ≥ Q75 and Weak requires "
        "top-1 ≤ Q25. Mixed covers remaining pairs, including a tie where both strength cutoffs coincide.",
        "",
        "Same and Different use the logged preferred rule classes. SAFE uses local class probabilities and PA "
        "uses the coefficient row for the current rule. Zero activation and preference ties may leave a class "
        "undefined. The six scenarios depend on strength and agreement. Raw gap separately uses Small ≤ Q25, "
        "Medium between Q25 and Q75, and Large ≥ Q75. At coincident gap cutoffs, equality goes to Small. "
        "The raw gap depends on both activations, so strength and gap are mathematically related. Strong and Weak "
        "are relative to calibration and do not guarantee coverage or predictive confidence. Rows with incomplete pairs, "
        "undefined preferences or unavailable calibration are counted separately.",
        "",
        "All scenario shares use eligible predictions. Global error uses every assessment prediction. "
        "Calibration predictions have retrospective labels for diagnostics and are excluded from assessment summaries. "
        "A creation attempt may be followed by immediate pruning. Retention uses the rule ID after the update. "
        "The cap status uses the rule count before the update. Empty rates are N/A, and n < 30 is marked as limited.",
        "",
        "[Thresholds](tables/thresholds.csv) · [Coverage and exclusions](tables/coverage.csv) · "
        "[Observation logs](observation_logs/)",
        "",
    ]
    table(lines, ("Scenario", "Activation strength", "Rule agreement"), (
        (f"{code} — {LABELS[code]}", strength, agreement) for code, (strength, agreement) in SCENARIOS.items()
    ))
    lines.extend(("## Predictive results by dataset and model", ""))
    predictive = global_rows.pivot(index="dataset", columns="model", values="error_rate")
    table(lines, ("Dataset", "SAFE global error", "PA global error", "PA − SAFE (pp)"), (
        (dataset, p(r.safe_baseline), p(r.pa_baseline), f"{100 * (r.pa_baseline-r.safe_baseline):+.2f}")
        for dataset, r in predictive.iterrows()
    ))
    agreement_share = scenarios.loc[scenarios.agreement.eq("Same")].groupby(
        ["model", "dataset"], sort=False).share_eligible.sum(min_count=1).groupby("model").agg(["min", "max"])
    lines.append("The share of eligible observations with agreeing top rules was "
                 + " for SAFE and ".join(f"{p(agreement_share.loc[m, 'min'])}–{p(agreement_share.loc[m, 'max'])}"
                                          for m in ("safe_baseline", "pa_baseline"))
                 + " for PA across the datasets.")
    lines.append("")
    lines.extend(("## Phase 1 — The six scenarios", ""))
    table(lines, ("Dataset", "Model", "Scenario", "n", "Eligible share", "Error", "Mean raw gap",
                  "Mean rules", "Attempt rate", "Retained rate"), (
        (r.dataset, MODEL_LABELS[r.model], r.label, f"{r.n:,}", p(r.share_eligible),
         p(r.error_rate), d(r.mean_raw_gap), d(r.mean_rules), p(r.attempt_rate), p(r.retained_rate))
        for r in scenarios.itertuples(index=False)
    ))
    lines.extend(("[Consolidated results including AUC](tables/final_results.csv) · [All scenario metrics](tables/scenarios.csv) · "
                  "[Cap status and creation outcomes](tables/creation_cap_status.csv)", ""))
    all_gap = comparisons.loc[comparisons.gap.eq("All")]
    for strength in ("Strong","Weak","Mixed"):
        runs = all_gap.loc[all_gap.strength.eq(strength) & ~all_gap.limited & all_gap.different_minus_same.notna()]
        lines.append(f"- **{strength}.** Among {len(runs)} comparable dataset–model runs, Different had higher "
                     f"error in {(runs.different_minus_same > 0).sum()} and lower error in "
                     f"{(runs.different_minus_same < 0).sum()}.")
    a = scenarios.loc[scenarios.scenario.eq("A")]
    lines.append("")
    table(lines, ("Dataset", "Model", "Strength", "Same n", "Different n", "Different − Same (pp)"), (
        (r.dataset, MODEL_LABELS[r.model], r.strength, f"{r.same_n:,}", f"{r.different_n:,}",
         f"{r.different_minus_same_pp:+.2f}{' *' if r.limited else ''}"
         if np.isfinite(r.different_minus_same_pp) else "N/A")
        for r in all_gap.itertuples(index=False)
    ))
    lines.extend(("An asterisk marks a group with fewer than 30 observations.",
                  "[Agreement differences in percentage points](tables/agreement_error_differences.csv)"))
    paired = scenarios.pivot(index=["dataset","model"], columns="scenario",
                             values=["n","error_rate","attempt_rate"])
    lines.extend(("", f"Across runs, A had {a.n_errors.sum():,} errors and {a.n_correct.sum():,} correct predictions. "
                  "Agreement can coexist with errors because both rules can support the wrong class or the final "
                  "prediction can reflect the rest of the rule base. Redundancy requires additional structural evidence.", ""))
    table(lines, ("Dataset", "Model", "Same error A / C / E", "Different error B / D / F",
                  "Same attempts A / C / E", "Different attempts B / D / F"), (
        (dataset, MODEL_LABELS[model], *(
            " / ".join(p(r[(metric,c)]) for c in order)
            for metric in ("error_rate","attempt_rate") for order in ("ACE","BDF")
        )) for (dataset,model), r in paired.iterrows()
    ))
    at_cap = global_rows.at_cap_n.sum()
    lines.extend((
        f"The cap was already reached on {at_cap:,} of {global_rows.n.sum():,} assessed observations. "
        f"The logs recorded {global_rows.creation_attempts.sum():,} attempts and "
        f"{global_rows.retained_creations.sum():,} retained creations. Comparisons before the cap depend on the "
        "available assessment rows. A recorded attempt is a call to the original creation routine. "
        "The capped baselines can append a rule and prune it during the same update.",
        "",
        "## Phase 2 — Raw gap conditional on strength and agreement",
        "",
        "All continuous evaluated gaps in each group contribute to the AUC. The positive class is prediction error "
        "and the ranking score is minus the raw gap. Ties count as half, and groups with a single outcome have "
        "undefined AUC. AUC above 0.5 points toward higher risk at smaller gaps, while AUC below 0.5 points "
        "toward higher risk at larger gaps. These subsets represent distinct populations.",
    ))
    auc_display = aucs.loc[aucs.scope.isin(["Global","Scenario"])].copy()
    auc_display["value"] = [
        f"{x:.3f}{' *' if sparse else ''} (n={n:,})" if np.isfinite(x) else f"N/A (n={n:,})"
        for x,sparse,n in zip(auc_display.auc,auc_display.limited,auc_display.n)
    ]
    pivot = auc_display.pivot(index=["dataset","model"],columns="group",values="value")
    table(lines, ("Dataset","Model","Global","A","B","C","D","E","F"), (
        (dataset, MODEL_LABELS[model], *(row[c] for c in ("All",*SCENARIOS))) for (dataset,model),row in pivot.iterrows()
    ))
    bands = strata.pivot(index=["dataset","model","scenario"],columns="gap",values=["n","error_rate"])
    supported = bands.loc[(bands[("n","Small")]>=30)&(bands[("n","Large")]>=30)]
    shift = supported[("error_rate","Small")]-supported[("error_rate","Large")]
    comparable = comparisons.loc[comparisons.gap.ne("All") & ~comparisons.limited]
    lines.extend((
        f"Among {len(shift)} scenario comparisons with at least 30 Small and 30 Large observations, "
        f"Small had higher error in {(shift>0).sum()} and Large in {(shift<0).sum()}. "
        f"With strength and gap category held fixed, Different had higher error in "
        f"{(comparable.different_minus_same>0).sum()} of {len(comparable)} supported comparisons. "
        "Comparing these rates can help interpret competition. Assessing a new global uncertainty score "
        "would require a separate validation.",
        "",
        "[Scenario × gap table](tables/scenario_gap.csv) · [Matched agreement contrasts](tables/matched_agreement.csv) · "
        "[AUCs, errors and correct predictions](tables/conditional_auc.csv) · [Continuous bins](tables/gap_bins.csv)",
        "",
    ))
    for dataset, model, code in shift.loc[shift.lt(0)].index:
        row = supported.loc[(dataset, model, code)]
        lines.append(f"- For {dataset} with {MODEL_LABELS[model]}, {code} had {p(row['error_rate', 'Small'])} error "
                     f"on Small gaps (n={int(row['n', 'Small']):,}) and {p(row['error_rate', 'Large'])} "
                     f"on Large gaps (n={int(row['n', 'Large']):,}).")
    banana_auc = aucs.loc[aucs.dataset.eq("Bananas_real") & aucs.model.eq("safe_baseline")].set_index(["scope", "group"])
    if not banana_auc.empty:
        global_auc, weak_auc = banana_auc.loc[("Global", "All")], banana_auc.loc[("Scenario", "C")]
        if np.isfinite(weak_auc.auc):
            lines.extend(("", f"For Bananas SAFE, the global AUC was {d(global_auc.auc)}. In Weak / Same "
                          f"it was {d(weak_auc.auc)} (n={weak_auc.n:,}), indicating that larger gaps ranked errors "
                          "higher within that group.", ""))
    describe_error_contributions(lines, strata)
    lines.extend(("", "## Same-observation comparison with the earlier taxonomy", ""))
    legacy = tables["legacy_scenarios"]
    values = []
    for (dataset,model), group in legacy.groupby(["dataset","model"],sort=False):
        old = group.loc[group.method.eq("legacy") & group.scenario.eq("Other")]
        new = group.loc[group.method.eq("revised") & group.scenario.eq("Not eligible")].n.sum()
        subset = transitions.loc[transitions.dataset.eq(dataset)&transitions.model.eq(model)&transitions.legacy_scenario.eq("Other")]
        distribution = subset.set_index("revised_scenario").n
        values.append((dataset,MODEL_LABELS[model],int(old.n.sum()),p(old.share_all.sum()),int(new),
                       *(int(distribution.get(c,0)) for c in SCENARIOS)))
    table(lines, ("Dataset","Model","Legacy Other n","Legacy Other share","Revised excluded","→ A","→ B","→ C","→ D","→ E","→ F"), values)
    lines.extend((
        "[Counts, errors and attempts under both methods](tables/legacy_scenarios.csv) · "
        "[Transitions from earlier labels](tables/legacy_transitions.csv)",
        "",
        "## ImageSegments diagnosis",
        "",
    ))
    if "imagesegments_legacy_gates" in tables:
        gates=tables["imagesegments_legacy_gates"].query('split == "assessment"').pivot(index="model",columns="group",values="n")
        iv=coverage.loc[coverage.dataset.eq("ImageSegments_real") & coverage.group.eq("Global")].set_index("model")
        values=[]
        for model,row in gates.iterrows():
            values.append((MODEL_LABELS[model],int(iv.loc[model,"n"]),int(row.legacy_small),
                           int(row.legacy_strong_before_overlap_check),int(row.legacy_weak_before_overlap_check),
                           int(row.legacy_strong_and_small),int(row.legacy_weak_and_small),int(row.legacy_overlap),
                           int(row.equal_activations),int(row.tied_at_top2_with_other_rule),int(row.all_rules_equal)))
        table(lines, ("Model","Assessment n","Small","Strong gate","Weak gate","Strong ∩ Small",
                      "Weak ∩ Small","Overlapping gates","Equal top two","Other rule tied at top-2","All rules equal"), values)
        cutoffs = tables["thresholds"].query('dataset == "ImageSegments_real" and scheme == "primary"')
        table(lines, ("Model", "Activation low", "Activation high", "Gap low", "Gap high"), (
            (MODEL_LABELS[r.model], d(r.activation_low, 8), d(r.activation_high, 8), d(r.gap_low), d(r.gap_high))
            for r in cutoffs.itertuples(index=False)
        ))
        for model, row in gates.iterrows():
            both_gates = (iv.loc[model, "n"] == row.valid_pair
                          and row.legacy_small == row.legacy_overlap
                          == row.legacy_strong_and_small == row.legacy_weak_and_small)
            if both_gates and row.legacy_overlap:
                lines.append(f"- For {MODEL_LABELS[model]}, both legacy strength gates fired on every small gap. "
                             "The legacy overlap rule assigned those ties to Other. All remaining rows failed the "
                             "small-gap gate.")
        lines.extend((
            "",
            "The revised method labels coincident-cutoff ties Mixed. The saved pre-update activations outside "
            "the top two were checked against the logged ranking. "
            "Tied top scores use rule position as the stable tie-break, so agreement reflects the two selected rules "
            "even where additional rules shared their level of activation.",
            "",
            "[Activation distributions](tables/imagesegments_distributions.csv) · "
            "[Marginal counts and rule classes](tables/imagesegments_marginals.csv) · "
            "[Legacy gates](tables/imagesegments_legacy_gates.csv) · [Cutoffs](tables/thresholds.csv)",
            "",
        ))
    if "bananas_safe_strong_same" in tables:
        lines.extend(("## Bananas SAFE diagnosis", ""))
        sample=tables["bananas_safe_strong_same"]
        overall=sample.query('dimension == "overall"').iloc[0]
        old=legacy.query('dataset == "Bananas_real" and model == "safe_baseline" and method == "legacy" and scenario == "A"')
        rate=old.error_rate.iloc[0] if len(old) else np.nan
        banana_global=global_rows.query('dataset == "Bananas_real" and model == "safe_baseline"').error_rate.iloc[0]
        lines.append(f"Revised A had {overall.n:,} observations and {p(overall.error_rate)} error, compared with "
                     f"{p(rate)} under the earlier A definition and {p(banana_global)} globally. "
                     f"Of {overall.n_errors:,} errors in revised A, "
                     f"{overall.errors_with_wrong_support:,} occurred when both top rules supported the wrong class. "
                     f"{overall.errors_with_true_support:,} occurred even though both supported the true class.")
        small=sample.loc[sample.dimension.eq("gap")]
        table(lines, ("Gap","n","Error","Both support truth","Errors with true support","Errors with wrong support"), (
            (r.group,r.n,p(r.error_rate),r.support_true_n,r.errors_with_true_support,r.errors_with_wrong_support)
            for r in small.itertuples(index=False)
        ))
        for dim,label in (("true_class","true class"),("supported_class","supported class"),
                          ("time_block","500-step block starting at"),("rule_pair","unordered rule-ID pair")):
            part=sample.loc[sample.dimension.eq(dim)].sort_values(["n_errors","n"],ascending=False)
            if len(part) and part.n_errors.iloc[0] > 0:
                x=part.iloc[0]
                lines.append(f"- The largest number of A errors by {label} came from {x.group} "
                             f"({x.n_errors:,} errors in {x.n:,} observations).")
        blocks = sample.loc[sample.dimension.eq("time_block")]
        if not blocks.empty:
            lines.append(f"- Across populated 500-step blocks, the A error rate ranged from "
                         f"{p(blocks.error_rate.min())} to {p(blocks.error_rate.max())}.")
        lines.extend(("", "[Class, temporal and rule-pair detail](tables/bananas_safe_strong_same.csv)", ""))
    lines.extend(("## Threshold sensitivity and drift", ""))
    values=[]
    for scheme, ct in tables["sensitivity_context"].groupby("scheme",sort=False):
        ct=ct.loc[ct.gap.eq("All") & ~ct.limited]
        st=tables["sensitivity_scenario_gap"].loc[tables["sensitivity_scenario_gap"].scheme.eq(scheme)]
        q=st.pivot(index=["dataset","model","scenario"],columns="gap",values=["n","error_rate"])
        q=q.loc[(q[("n","Small")]>=30)&(q[("n","Large")]>=30)]
        values.append((scheme,*(
            f"{(part.different_minus_same>0).sum()} / {len(part)}"
            for part in (ct.loc[ct.strength.eq(s)] for s in ("Strong","Weak","Mixed"))
        ), f"{(q[('error_rate','Small')]>q[('error_rate','Large')]).sum()} / {len(q)}"))
    table(lines, ("Scheme","B > A","D > C","F > E","Small error > Large"),values)
    sensitivity = tables["sensitivity_context"]
    directions = sensitivity.loc[sensitivity.gap.eq("All") & ~sensitivity.limited].pivot(
        index=["dataset", "model", "strength"], columns="scheme", values="different_minus_same")
    directions = directions.reindex(columns=SCHEMES).dropna()
    stable = np.sign(directions).nunique(axis=1).eq(1).sum()
    lines.extend(("Counts above use groups of at least 30 observations. Changing the quantiles changes occupancy "
                  f"and the set of estimable comparisons. Among {len(directions)} agreement comparisons supported "
                  f"under all three schemes, {stable} kept the same direction or stayed tied.", "",
                  "[Scenario sensitivity](tables/sensitivity_scenarios.csv) · "
                  "[Gap sensitivity](tables/sensitivity_scenario_gap.csv) · "
                  "[Agreement sensitivity](tables/sensitivity_context.csv)", ""))
    if "drift_period_scenarios" in tables:
        drift = tables["drift_period_scenarios"]
        lines.append(f"Temporal plots use trailing {WINDOW}-observation windows. The shaded Agrawal range is the "
                     "nominal gradual transition window. RandomRBF moves centroids continuously and is described "
                     "in chronological blocks. Changes in scenario shares can accompany drift, learning and changing "
                     "coverage.")
        values=[]
        for (dataset,model,period), group in drift.groupby(["dataset","model","period"],sort=False):
            indexed=group.set_index("scenario")
            values.append((dataset, MODEL_LABELS[model], period, p(group.period_error_rate.iloc[0]),
                           *(p(indexed.loc[s, "share_eligible"]) for s in SCENARIOS)))
        table(lines, ("Dataset","Model","Period","Global error","A","B","C","D","E","F"), values)
        coverage_by_period = drift.drop_duplicates(["dataset", "model", "period"])
        if coverage_by_period.eligible_n.eq(coverage_by_period.period_n).all():
            lines.extend(("Every assessed row remained eligible in every synthetic period. The fixed thresholds "
                          "continued to distinguish multiple contexts, while some scenarios were absent in specific "
                          "periods.", ""))
        period_auc = tables["drift_period_auc"].query('scope == "Global"')
        table(lines, ("Dataset", "Model", "Period", "Valid gaps", "Raw gap–error AUC"), (
            (r.dataset, MODEL_LABELS[r.model], r.period, f"{r.n:,}", d(r.auc))
            for r in period_auc.itertuples(index=False)
        ))
        lines.extend(("[Temporal scenario data](tables/drift_period_scenarios.csv) · "
                      "[Scenario–gap occupancy by period](tables/drift_period_scenario_gap.csv) · "
                      "[Period and scenario AUCs](tables/drift_period_auc.csv)", ""))
    lines.extend(("## Conclusions for H1, H2 and H3", ""))
    a_small = strata.loc[strata.scenario.eq("A") & strata.gap.eq("Small")]
    strong = all_gap.loc[all_gap.strength.eq("Strong") & ~all_gap.limited]
    strong_matched = comparable.loc[comparable.strength.eq("Strong")]
    lines.extend((
        f"- **H1, agreement with small gaps.** A-Small included {a_small.n_correct.sum():,} correct predictions "
        f"and {a_small.n_errors.sum():,} errors. Its contribution weights those errors by the size of each run's "
        "eligible population. Agreement can accompany either outcome. A merge decision also needs "
        "evidence about rule similarity and the effect on predictions.",
        f"- **H2, strong disagreement and higher error.** B exceeded A in "
        f"{strong.different_minus_same.gt(0).sum()} of {len(strong)} runs with sufficient counts for both. "
        f"Within comparable strong gap bands, Different had higher error in "
        f"{strong_matched.different_minus_same.gt(0).sum()} of {len(strong_matched)} comparisons. The agreement "
        "distribution shows how rare Different is in SAFE, which limits its overall contribution there.",
    ))
    creation = tables["weak_creation_comparisons"].pivot(
        index=["dataset", "model", "gap"], columns="strength",
        values=["n", "attempt_rate", "future_attempt_n", "future_attempt_rate"])
    supported = creation.loc[(creation["n"] >= MIN_GROUP).all(axis=1)]
    comparisons_h3 = []
    for band in ("All", "Small"):
        rates = supported.loc[supported.index.get_level_values("gap") == band, "attempt_rate"]
        comparisons_h3.append(f"{rates.Weak.gt(rates['Strong or Mixed']).sum()} of {len(rates)}")
    future = creation.loc[(creation["future_attempt_n"] >= MIN_GROUP).all(axis=1), "future_attempt_rate"]
    future = future.loc[future.index.get_level_values("gap") == "All"]
    lines.extend((
        f"- **H3, weak activation and creation.** The Weak group had higher same-update attempt rates in "
        f"{comparisons_h3[0]} supported runs overall and {comparisons_h3[1]} when restricted to Small gaps. "
        f"For the next ten updates, it had a higher probability of any attempt in "
        f"{future.Weak.gt(future['Strong or Mixed']).sum()} of {len(future)} supported overall comparisons. "
        f"Across assessment there were {global_rows.retained_creations.sum():,} retained creations. "
        "The cap and the number of comparable strata constrain conclusions about structural change.",
        "", "[Weak versus Strong or Mixed creation outcomes](tables/weak_creation_comparisons.csv)", "",
        "## Limitations", "",
        "The two synthetic streams have one realization each, and each real benchmark has one fixed order. "
        "Successive predictions are dependent. Sparse strata and changing occupancy limit cross-context comparisons. "
        "PA preference describes the current coefficient row. A surviving rule can shift positions after pruning, "
        "which limits a longitudinal interpretation of that coefficient as a property of the same rule. "
        "The observed associations do not establish causal effects or predictive gains.", "",
    ))
    lines.extend(("## Implications for Phase 3", "",
                  "Compare potential merge candidates within the same strength and agreement context. Log the "
                  "similarity and support checks and measure retained structural change alongside post-merge error. "
                  "Use conditional error to audit risk in candidate contexts and global contribution to identify "
                  "contexts carrying more of the observed error. High-volume Same cells warrant checking whether "
                  "the rules actually cover similar inputs and whether their agreement supports the true class. "
                  "Weak-pair creation attempts and retained creations remain separate outcomes for H3. "
                  "The current comparisons remain descriptive, "
                  "and sparse cells and one synthetic seed limit generalization.", "",
                  "## Figures", ""))
    for folder in sorted({path.parent for path in (analysis/"figures").rglob("*.png")}):
        relative = folder.relative_to(analysis)
        pictures = sorted(
            ("07" if path.stem == "04_gap_activation_heatmap" else path.stem[:2], path)
            for path in folder.glob("*.png")
        )
        links = []
        for number, path in pictures:
            figure = relative / path.name
            link = f"[{number} {path.stem[3:].replace('_', ' ')}]({figure.as_posix()})"
            if path.stem.startswith("04_scenario_gap") and path.with_suffix(".pdf").exists():
                link += f" ([PDF]({figure.with_suffix('.pdf').as_posix()}))"
            links.append(link)
        lines.append(f"- **{' / '.join(relative.parts[1:])}** · " + " · ".join(links))
    lines.extend(("", "[All figures by dataset and model](figures/)", ""))
    (analysis/"report.md").write_text("\n".join(lines),encoding="utf-8")
