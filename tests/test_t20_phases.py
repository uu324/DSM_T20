"""Regression checks for the original-baseline scenario study."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.t20_config import LENGTHS, PHASE_SEED, load_stream, scale_stream
from experiments.t20_execution import evaluate, make_model
from experiments.t20_metrics import auc_for_small_gap
from experiments.t20_scenarios import Thresholds, bin_ids, classify, fit_bins, fit_thresholds, split_calibration
from src.ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from src.ENF_UnimNeuron_PA import EvolvingNeuroFuzzyUnimPA


class OriginalBaselineTests(unittest.TestCase):
    @staticmethod
    def pairs():
        return pd.DataFrame({
            "time_step": range(201, 208),
            "n_rules_before": [3, 3, 3, 3, 1, 3, 3],
            "top1_activation": [.9, .8, .15, .55, .8, 0., .4],
            "top2_activation": [.85, .8, .13, .3, np.nan, 0., .39],
            "raw_gap": [.05, 0., .02, .25, np.nan, 0., .01],
            "agreement": ["agree", "disagree", "undefined", "agree", "undefined", "undefined", "disagree"],
        })

    def test_scenarios_missing_pairs_and_equal_activations(self):
        pairs = self.pairs()
        categories = classify(pairs, Thresholds(.2, .75, .1))
        self.assertEqual(categories.scenario.tolist(), ["A", "B", "C", "Other", "Insufficient rules", "C", "Other"])
        self.assertFalse(categories.valid_pair.iloc[4])
        boundary = classify(pairs.iloc[[5]], Thresholds(0., 0., 0.))
        self.assertEqual(boundary.strength_group.iloc[0], "boundary_tie")
        self.assertEqual(boundary.scenario.iloc[0], "Other")

    def test_quantiles_use_only_the_initial_scored_prefix(self):
        all_rows = self.pairs().iloc[[0, 1, 2, 3, 5, 6]*500].reset_index(drop=True)
        all_rows["time_step"] = np.arange(1, 3001)
        calibration, assessment = split_calibration(all_rows, "ConceptDrift_Agrawal")
        self.assertEqual(calibration.time_step.iloc[-1], 400)
        self.assertEqual(assessment.time_step.iloc[0], 401)
        initial = fit_thresholds(calibration.iloc[:2], (.25, .75, .25))
        self.assertEqual(initial.low, .8)
        self.assertAlmostEqual(initial.high, .8625)
        self.assertAlmostEqual(initial.gap, .0125)
        all_rows.loc[all_rows.time_step >= 401, ["top1_activation", "top2_activation", "raw_gap"]] = 0.
        changed, _ = split_calibration(all_rows, "ConceptDrift_Agrawal")
        self.assertEqual(fit_thresholds(calibration, (.25,.75,.25)), fit_thresholds(changed, (.25,.75,.25)))

    def test_bins_keep_equal_gaps_in_one_group_and_cover_tail_values(self):
        edges = fit_bins([0., 0., 0., 0.2, 0.4], 5)
        np.testing.assert_array_equal(bin_ids([0., 0., 5.], edges), [1, 1, len(edges)-1])

    def test_min_max_uses_the_complete_stream_and_handles_constant_features(self):
        x = np.array([[10., 4.], [20., 4.], [50., 4.], [-10., 4.]])
        scaled, metadata = scale_stream(x)
        np.testing.assert_allclose(scaled[:, 0], [1 / 3, .5, 1., 0.])
        np.testing.assert_array_equal(scaled[:, 1], 0.)
        self.assertEqual(metadata["min"], [-10., 4.])
        self.assertEqual(metadata["max"], [50., 4.])
        self.assertEqual(metadata["constant_features"], [1])

    def test_instrumentation_keeps_original_predictions_and_updates(self):
        stream = load_stream("Bananas_real", 42, 460)
        x, _ = scale_stream(stream.X)
        specifications = (
            ("safe_baseline", EvolvingNeuroFuzzyUnimSafe, {"max_rules": 5, "tau_merge": .62}),
            ("pa_baseline", EvolvingNeuroFuzzyUnimPA, {"max_rules": 5, "tau_merge": .68, "C": .25}),
        )
        for name, cls, settings in specifications:
            with self.subTest(model=name), TemporaryDirectory() as temp:
                model = make_model(name, x.shape[1], stream.n_classes, 42)
                reference = cls(x.shape[1], stream.n_classes, random_state=42, **settings)
                log, _ = evaluate(model, x, stream.y, Path(temp) / "detail.csv.gz")
                self.assertTrue(log.evaluated.all())
                self.assertEqual(log.iloc[0].n_rules_before, 0)
                self.assertEqual(log.iloc[0].predicted_class, 0)
                self.assertTrue(pd.isna(log.iloc[0].raw_gap))
                expected = []
                for i, (row, label) in enumerate(zip(x, stream.y)):
                    expected.append(reference.predict(row[None, :])[0])
                    if reference.n_rules_ >= 2:
                        activations, _ = reference._compute_rule_activations_and_dists(row)
                        strongest, second = sorted(activations, reverse=True)[:2]
                        self.assertEqual(log.iloc[i].top1_activation, strongest)
                        self.assertEqual(log.iloc[i].top2_activation, second)
                    reference.partial_fit(row[None, :], np.array([label]))
                np.testing.assert_array_equal(log.loc[log.evaluated, "predicted_class"], expected)
                np.testing.assert_array_equal(model.global_mean, reference.global_mean)
                for observed, original in zip(model.rules, reference.rules, strict=True):
                    np.testing.assert_array_equal(observed.center, original.center)
                    self.assertEqual(observed.support, original.support)
                    if hasattr(original, "class_counts"):
                        np.testing.assert_array_equal(observed.class_counts, original.class_counts)
                self.assertEqual(model.rng.bit_generator.state, reference.rng.bit_generator.state)
                if name == "safe_baseline":
                    self.assertGreater(model.merge_checks, 0)
                    self.assertEqual(model.merged_rules, 0)
                else:
                    np.testing.assert_array_equal(model.W, reference.W)

    def test_full_streams_match_reference_hashes(self):
        hashes = {
            "ConceptDrift_Agrawal": "cda60c5fe486998dcaee271c68ae2bf3ec6786b59d41d441b82b4b283cb54625",
            "RandomRBFDrift_synth": "5f9bffedf3cb0d9708ad4ac9bd766ea61e0899a89326670878fcd310b12a2361",
            "ImageSegments_real": "60af322e86467bea5ff16c7263197adb01ce6f823b8505abdbb56b6a5e2b1d8c",
            "Bananas_real": "34eb31766a78a26450aa0ee8507997aac55e7a2ba6481e8f03a69fd845aba4e9",
        }
        self.assertEqual(set(hashes), set(LENGTHS))
        for dataset, expected in hashes.items():
            with self.subTest(dataset=dataset):
                stream = load_stream(dataset, PHASE_SEED)
                self.assertEqual(stream.metadata["stream_sha256"], expected)

    def test_auc_direction_ties_and_single_outcome(self):
        self.assertEqual(auc_for_small_gap([0.0, 0.2, 0.6, 1.0], [1, 1, 0, 0]), 1.0)
        self.assertEqual(auc_for_small_gap([0.2, 0.2], [1, 0]), .5)
        self.assertTrue(np.isnan(auc_for_small_gap([0.1, 0.2], [1, 1])))
        self.assertTrue(np.isnan(auc_for_small_gap([None, None], [0, 1])))


if __name__ == "__main__":
    unittest.main()
