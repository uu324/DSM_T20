"""Checks for the six scenarios and the independent raw-gap categories."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.run_t20_phases import main
from experiments.t20_revised import bananas_diagnostics, seed42_metrics
from experiments.t20_revised_metrics import (
    GAPS, SCENARIOS, Cutoffs, classify_revised, conditional_auc_table,
    context_comparisons, scenario_tables, thresholds,
)
from experiments.t20_scenarios import split_calibration


def observations(pairs):
    rows = pd.DataFrame(pairs, columns=["top1_activation", "top2_activation", "top1_class", "top2_class"])
    error = np.arange(len(rows)) % 2
    return rows.assign(
        raw_gap=rows.top1_activation - rows.top2_activation,
        normalized_gap=(rows.top1_activation - rows.top2_activation) / (rows.top1_activation + rows.top2_activation),
        time_step=np.arange(201, 201 + len(rows)), n_rules_before=5,
        error=error, correct=1 - error, rule_created=False, retained_created=False,
        at_rule_cap=True, creation_next_10=np.nan, retained_next_10=np.nan,
        true_class=1, top1_rule_id=2, top2_rule_id=3,
    )


class RevisedScenarioTests(unittest.TestCase):
    def test_six_scenarios_cross_all_three_gap_categories(self):
        pairs = []
        for top1 in (.95, .20, .60):
            for other_class in (1, 4):
                pairs.extend((top1, top1 - gap, 1, other_class) for gap in (.01, .05, .15))
        rows = classify_revised(observations(pairs), Cutoffs(.25, .75, .02, .10))
        self.assertEqual(rows.scenario_gap_group.tolist(), [f"{s}-{g}" for s in SCENARIOS for g in GAPS])
        self.assertTrue(rows.eligibility.eq("Eligible").all())
        for code, (strength, agreement) in SCENARIOS.items():
            subset = rows[rows.competition_scenario.eq(code)]
            self.assertTrue(subset.activation_strength_group.eq(strength).all())
            self.assertTrue(subset.rule_agreement_group.eq(agreement).all())

    def test_inclusive_boundaries_and_coincident_cutoffs(self):
        rows = observations([(.25, .125, 1, 1), (.875, .75, 1, 2), (.50, .25, 1, 1), (.50, .50, 1, 1)])
        result = classify_revised(rows, Cutoffs(.25, .75, .125, .25))
        self.assertEqual(result.activation_strength_group.tolist(), ["Weak", "Strong", "Mixed", "Mixed"])
        self.assertEqual(result.gap_category.tolist(), ["Small", "Small", "Large", "Small"])
        tied = classify_revised(rows, Cutoffs(.50, .50, .125, .125))
        self.assertEqual(tied.activation_strength_group.tolist(), ["Weak", "Strong", "Weak", "Mixed"])
        self.assertEqual(tied.gap_category.tolist(), ["Small", "Small", "Large", "Small"])

    def test_invalid_missing_zero_and_undefined_pairs(self):
        rows = observations([(.4, np.nan, 1, np.nan), (.4, -.1, 1, 1), (.2, .4, 1, 1),
                             (np.inf, .1, 1, 1), (.0, .0, np.nan, np.nan), (.1, .05, 2, np.nan)])
        rows.loc[0, "n_rules_before"] = 1
        result = classify_revised(rows, Cutoffs(.25, .75, .02, .10))
        self.assertTrue(result.top2_activation.isna().iloc[0])
        self.assertTrue(result.competition_scenario.isna().all())
        self.assertEqual(result.eligibility.tolist(), ["Insufficient rules"] + ["Invalid activation pair"] * 3
                         + ["Undefined preference"] * 2)
        self.assertEqual(result.activation_strength_group.iloc[4], "Weak")
        self.assertEqual(result.gap_category.iloc[4], "Small")
        self.assertTrue(pd.isna(result.normalized_gap.iloc[4]))
        uncalibrated = classify_revised(observations([(.8, .7, 0, 0)]), thresholds(rows.iloc[:4], (.25, .75)))
        self.assertEqual(uncalibrated.eligibility.iloc[0], "Calibration unavailable")

    def test_calibration_only_uses_the_initial_valid_pairs(self):
        rows = observations([(.75, .5, 1, 1), (.50, .375, 1, 1)] + [(10, 9, 1, 1)] * 8)
        calibration, assessment = split_calibration(rows, "Bananas_real")
        self.assertEqual((calibration.time_step.max(), assessment.time_step.min()), (202, 203))
        self.assertEqual(thresholds(calibration, (.25, .75)), Cutoffs(.46875, .5625, .15625, .21875))

    def test_empty_groups_and_aggregate_accounting(self):
        source = observations([(.90, .85, 1, 1), (.95, .80, 1, 4), (.48, .47, 1, np.nan)])
        rows = classify_revised(source, Cutoffs(.25, .75, .02, .10))
        pd.testing.assert_frame_equal(rows[source.columns], source)
        scenarios, strata = scenario_tables(rows)
        self.assertEqual((len(scenarios), len(strata)), (6, 18))
        self.assertEqual(scenarios.n.sum(), rows.eligibility.eq("Eligible").sum())
        self.assertEqual(strata.n.sum(), scenarios.n.sum())
        self.assertAlmostEqual(strata.share_eligible.sum(), 1)
        self.assertTrue(strata.loc[strata.n.eq(1), "share_eligible"].eq(.5).all())
        self.assertTrue(strata.loc[strata.n.eq(0), "share_eligible"].eq(0).all())
        self.assertTrue((strata.n == strata.n_correct + strata.n_errors).all())
        self.assertTrue(strata.loc[strata.n.eq(0), "error_rate"].isna().all())
        _, empty_strata = scenario_tables(rows.iloc[[-1]])
        self.assertTrue(empty_strata.share_eligible.isna().all())
        auc = conditional_auc_table(rows).set_index(["scope", "group"])
        self.assertEqual(auc.loc[("Global", "All"), "n"], 3)
        self.assertTrue(np.isnan(auc.loc[("Scenario", "A"), "auc"]))
        self.assertTrue(auc.limited.all())
        contrasts = context_comparisons(rows)
        self.assertEqual(contrasts.query('strength == "Strong" and gap == "All"').different_minus_same_pp.iloc[0], 100)
        banana = bananas_diagnostics(rows.assign(legacy_competition_scenario="Other"))
        self.assertEqual(banana.query('dimension == "overall"').n_errors.iloc[0], 0)

    def test_scenario_gap_rates_use_the_eligible_assessment_population(self):
        source = observations([(.9, .89, 1, 1)] * 4 + [(.2, .19, 1, 4), (.48, .47, 1, np.nan)])
        calibration, assessment = split_calibration(source, "Bananas_real")
        self.assertEqual(len(calibration), 1)
        rows = classify_revised(assessment, Cutoffs(.25, .75, .02, .10))
        _, table = scenario_tables(rows)
        cells = table.set_index(["scenario", "gap"])

        self.assertEqual(rows.eligibility.value_counts().to_dict(), {"Eligible": 4, "Undefined preference": 1})
        self.assertTrue(cells.n_total_observations.eq(4).all())
        self.assertEqual(cells.n_observations.sum(), 4)
        self.assertTrue(cells.n_observations.eq(cells.n_correct + cells.n_incorrect).all())
        self.assertEqual(cells.n_incorrect.sum(), 2)
        self.assertAlmostEqual(cells.observation_distribution_pct.sum(), 100)
        self.assertTrue(cells.global_error_rate_pct.eq(50).all())
        self.assertAlmostEqual(cells.global_error_contribution_pct.sum(), 50)

        occupied = cells.loc[cells.n_observations.gt(0)]
        np.testing.assert_allclose(occupied.global_error_contribution_pct,
                                   occupied.conditional_error_rate_pct * occupied.observation_distribution_pct / 100)
        np.testing.assert_allclose(cells.loc[("A", "Small"), [
            "n_observations", "n_correct", "n_incorrect", "conditional_error_rate_pct",
            "observation_distribution_pct", "global_error_contribution_pct",
        ]].to_numpy(dtype=float), [3, 1, 2, 200 / 3, 75, 50])
        self.assertEqual(cells.loc[("D", "Small"), "global_error_contribution_pct"], 0)
        self.assertEqual(cells.loc[("D", "Small"), "conditional_error_rate_pct"], 0)
        self.assertTrue(np.isnan(cells.loc[("D", "Large"), "conditional_error_rate_pct"]))
        self.assertEqual(cells.loc[("D", "Large"), "observation_distribution_pct"], 0)
        self.assertEqual(cells.loc[("D", "Large"), "global_error_contribution_pct"], 0)

    def test_scenario_gap_rates_are_undefined_without_eligible_observations(self):
        rows = classify_revised(observations([(.8, .7, 0, np.nan)]), Cutoffs(.25, .75, .02, .10))
        _, cells = scenario_tables(rows)
        self.assertTrue(cells.n_total_observations.eq(0).all())
        self.assertTrue(cells.n_observations.eq(0).all())
        rates = ["conditional_error_rate_pct", "observation_distribution_pct",
                 "global_error_contribution_pct", "global_error_rate_pct"]
        self.assertTrue(cells[rates].isna().all().all())

    def test_collection_and_log_reuse_only_select_seed_42(self):
        args = ["run_t20_phases", "--output-dir", "unused", "--collect-only"]
        with patch("sys.argv", args), patch("builtins.print"), patch("experiments.run_t20_phases.collect") as collect:
            main()
            collect.assert_called_once()
        with patch("sys.argv", args + ["--seeds", "42", "43"]), patch("sys.stderr"):
            with self.assertRaises(SystemExit) as failure:
                main()
            self.assertEqual(failure.exception.code, 2)
        with TemporaryDirectory() as directory:
            source = Path(directory)
            pd.DataFrame([(dataset, model, seed)
                          for dataset in ("ConceptDrift_Agrawal", "RandomRBFDrift_synth")
                          for model in ("safe_baseline", "pa_baseline")
                          for seed in (42, 43, 44)], columns=["dataset", "model", "seed"]).to_csv(
                              source / "final_metrics.csv", index=False)
            selected = seed42_metrics(source, ["ConceptDrift_Agrawal", "RandomRBFDrift_synth"])
            self.assertEqual(selected.seed.tolist(), [42] * 4)


if __name__ == "__main__":
    unittest.main()
