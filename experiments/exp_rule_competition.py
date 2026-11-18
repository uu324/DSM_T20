"""Log pre-update rule competition and export the analysis and final Safe-FULL rules."""

import argparse
import csv
import pickle
from contextlib import chdir
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import ENF_UnimNeuron_Safe as safe
from analyze_rule_competition import OUTPUTS as ANALYSIS_OUTPUTS, analyze


RESULTS_DIR = Path(__file__).resolve().parent / "results_rule_competition"
DATASET = "Bananas_real"
N_OBSERVATIONS = 5000
LOG_FIELDS = (
    "observation_id", "a1", "a2", "activation_gap",
    "predicted_class", "true_class", "prediction_error", "n_rules_before_prediction",
    "top1_rule_id", "top2_rule_id", "top1_preferred_class", "top2_preferred_class",
    "top1_preferred_class_prob", "top2_preferred_class_prob", "top_rules_disagree",
    "top1_preferred_class_tied", "top2_preferred_class_tied",
)


def preferred_class(probabilities: np.ndarray) -> tuple[int | None, float]:
    maximum = float(probabilities.max())
    preferred = np.flatnonzero(probabilities == maximum)
    return (int(preferred[0]) if preferred.size == 1 else None), maximum


class RuleLogger:
    def __init__(self):
        self.live_ids: dict[int, tuple[safe.ENFRuleSafe, int]] = {}
        self.next_id = 1

    def sync_rules(self, rules: list[safe.ENFRuleSafe]) -> list[int]:
        live_ids = {}
        for rule in rules:
            key = id(rule)
            if key not in self.live_ids:
                live_ids[key] = (rule, self.next_id)
                self.next_id += 1
            else:
                live_ids[key] = self.live_ids[key]
        # Keep references to the live objects so a recycled Python identity gets a new ID.
        self.live_ids = live_ids
        return [rule_id for _, rule_id in live_ids.values()]

    def snapshot(self, model: safe.EvolvingNeuroFuzzyUnimSafe, x: np.ndarray) -> dict:
        activations, _ = model._compute_rule_activations_and_dists(x)
        rule_ids = self.sync_rules(model.rules)
        row = {"n_rules_before_prediction": model.n_rules_}
        # Stable sorting breaks equal activations by the current prediction order.
        top_indices = np.argsort(-activations, kind="stable")[:2]
        for rank, index in enumerate(top_indices, start=1):
            rule = model.rules[index]
            preferred, probability = preferred_class(rule.class_probs())
            row[f"a{rank}"] = float(activations[index])
            row[f"top{rank}_rule_id"] = rule_ids[index]
            row[f"top{rank}_preferred_class"] = preferred
            row[f"top{rank}_preferred_class_prob"] = probability
            row[f"top{rank}_preferred_class_tied"] = int(preferred is None)

        if top_indices.size == 2:
            row["activation_gap"] = row["a1"] - row["a2"]
            first = row["top1_preferred_class"]
            second = row["top2_preferred_class"]
            if first is not None and second is not None:
                row["top_rules_disagree"] = int(first != second)
        return row


def load_baseline():
    # The professor's module creates its output folder on import.
    with TemporaryDirectory() as directory, chdir(directory):
        import exp_ablation
    return exp_ablation


def new_model(X: np.ndarray, y: np.ndarray) -> safe.EvolvingNeuroFuzzyUnimSafe:
    return safe.EvolvingNeuroFuzzyUnimSafe(
        n_features=X.shape[1],
        n_classes=int(np.unique(y).size),
        max_rules=5,
        safe_threshold=0.07,
        min_firing_for_update=0.05,
        tau_merge=0.62,
        drift_sensitivity=0.35,
    )


def run_logged(
    model, X: np.ndarray, y: np.ndarray, log_path: Path, logger: RuleLogger | None = None,
):
    if logger is None:
        logger = RuleLogger()
    rows = []
    after_update = []
    with log_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=LOG_FIELDS)
        writer.writeheader()
        for index in range(len(X)):
            x = X[index:index + 1]
            row = logger.snapshot(model, x[0])
            predicted = int(model.predict(x)[0])
            true = int(y[index])
            row.update(
                observation_id=index + 1,
                predicted_class=predicted,
                true_class=true,
                prediction_error=int(predicted != true),
            )
            writer.writerow(row)
            rows.append(row)
            model.partial_fit(x, np.array([true]))
            after_update.append(model.n_rules_)
    return rows, after_update


def write_final_rules(
    path: Path, dataset_name: str, model: safe.EvolvingNeuroFuzzyUnimSafe,
    feature_names: list, logger: RuleLogger,
) -> None:
    # Include any rule retained after the very last update, using the same ID sequence.
    rule_ids = logger.sync_rules(model.rules)
    rules = sorted(zip(rule_ids, model.rules), key=lambda item: (-item[1].support, item[0]))
    header = (
        "dataset", "rule_id", "support", "sigma", "preferred_class",
        "preferred_class_prob", "preferred_class_tied",
        *(f"center_{name}" for name in feature_names),
        *(f"weight_{name}" for name in feature_names),
        *(f"prob_class_{index}" for index in range(model.n_classes)),
    )
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for rule_id, rule in rules:
            probabilities = rule.class_probs()
            preferred, probability = preferred_class(probabilities)
            writer.writerow((
                dataset_name, rule_id, rule.support, rule.sigma, preferred,
                probability, int(preferred is None), *rule.center, *rule.w, *probabilities,
            ))


def learned_state(model) -> bytes:
    # Safe initializes an RNG from entropy but never uses it during learning.
    return pickle.dumps({name: value for name, value in vars(model).items() if name != "rng"})


def write_validation(
    output_dir: Path, reference, y: np.ndarray, rows: list[dict], after_update: list[int],
    reference_model, logged_model, previous_trace: Path | None,
) -> None:
    checks = []

    def compare(check, expected, observed):
        expected, observed = np.asarray(expected), np.asarray(observed)
        matches = np.array_equal(expected, observed)
        if expected.shape != observed.shape:
            detail = f"shape {expected.shape} vs {observed.shape}"
        elif expected.ndim:
            mismatches = np.flatnonzero(expected != observed)
            detail = f"{mismatches.size} mismatches across {expected.size} observations"
            if mismatches.size:
                detail += f", first at observation {mismatches[0] + 1}"
        else:
            detail = f"reference={expected.item()}, logged={observed.item()}"
        checks.append((check, "PASS" if matches else "FAIL", detail))

    predicted = np.asarray([row["predicted_class"] for row in rows])
    true = np.asarray([row["true_class"] for row in rows])
    reference_rules = reference["n_rules_time"].astype(int)
    accuracy = float(np.mean(predicted == true))
    compare("reference_observation_count", len(y), len(reference["y_pred"]))
    compare("logged_observation_count", len(y), len(rows))
    compare("observation_ids", np.arange(1, len(y) + 1), [row["observation_id"] for row in rows])
    compare("predicted_classes", reference["y_pred"], predicted)
    compare("true_classes", y, true)
    compare("rules_before_prediction", np.r_[0, reference_rules[:-1]],
            [row["n_rules_before_prediction"] for row in rows])
    compare("rules_after_update", reference_rules, after_update)
    compare("final_accuracy", reference["accuracy"][-1], accuracy)
    compare("reference_training_updates", len(y), reference_model.K)
    compare("logged_training_updates", len(y), logged_model.K)
    compare("reference_prediction_fallbacks", 0, reference["pred_fallbacks"])
    compare("final_learned_state", True, learned_state(reference_model) == learned_state(logged_model))

    if previous_trace is not None:
        with previous_trace.open(newline="", encoding="utf-8") as stream:
            historical = list(csv.DictReader(stream))
        compare("historical_observation_ids", np.arange(1, len(y) + 1),
                [int(row["observation"]) for row in historical])
        compare("historical_cumulative_accuracy", reference["accuracy"],
                [float(row["cumulative_accuracy"]) for row in historical])
        compare("historical_rules_after_update", reference_rules,
                [int(row["rules_after_update"]) for row in historical])

    with (output_dir / "baseline_validation.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("check", "status", "detail"))
        writer.writerows(checks)
    failed = [check for check, status, _ in checks if status == "FAIL"]
    if failed:
        raise RuntimeError(f"Baseline validation failed: {', '.join(failed)}")
    print(f"{len(checks)} validation checks passed. Final accuracy: {accuracy:.2%}.")


def sample_limit(ablation, dataset_name: str) -> int:
    if dataset_name == DATASET:
        return N_OBSERVATIONS
    limit = ablation.get_n_max_for_dataset(dataset_name, "complete")
    available = ablation.DATASETS_ALL[dataset_name].n_samples
    return limit if available is None else min(limit, available)


def run(
    output_dir: Path | None = None, previous_trace: Path | None = None,
    *, dataset_name: str | None = None,
) -> None:
    if output_dir is None:
        output_dir = RESULTS_DIR if dataset_name is None else RESULTS_DIR / dataset_name
    if dataset_name is None:
        dataset_name = DATASET
    ablation = load_baseline()
    if dataset_name not in ablation.DATASETS_ALL:
        available = ", ".join(sorted(ablation.DATASETS_ALL))
        raise ValueError(f"Unknown dataset {dataset_name!r}. Available datasets: {available}")
    dataset_stem = dataset_name.removesuffix("_real").removesuffix("_synth").lower()
    log_path = output_dir / f"{dataset_stem}_rule_competition.csv"
    outputs = (log_path.name, "baseline_trace.csv", "baseline_validation.csv",
               "final_rules.csv", *ANALYSIS_OUTPUTS)
    for name in outputs:
        if (output_dir / name).exists():
            raise FileExistsError(f"{output_dir / name} already exists. Choose a new --output-dir.")
    dataset = ablation.DATASETS_ALL[dataset_name]
    expected_count = sample_limit(ablation, dataset_name)
    raw_X, y, feature_names = ablation.load_stream_to_numpy(dataset, n_max=expected_count)
    if len(y) != expected_count:
        raise ValueError(f"Expected {expected_count} observations for {dataset_name}, got {len(y)}.")
    X = ablation.min_max_scale(raw_X)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_model = new_model(X, y)
    # Experiment A uses the professor's FULL ablation operator and evaluator.
    with patch.object(safe, "unim_aggregate", ablation.make_fixed_aggregate("FULL")):
        reference = ablation.prequential_nf_generic(reference_model, X, y, desc="Safe FULL reference")
    logged_model = new_model(X, y)
    logger = RuleLogger()
    rows, after_update = run_logged(logged_model, X, y, log_path, logger)

    with (output_dir / "baseline_trace.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("observation_id", "predicted_class", "true_class", "n_rules_after_update"))
        writer.writerows(zip(range(1, len(y) + 1), reference["y_pred"], y,
                             reference["n_rules_time"].astype(int)))

    write_validation(output_dir, reference, y, rows, after_update,
                     reference_model, logged_model, previous_trace)
    write_final_rules(output_dir / "final_rules.csv", dataset_name, logged_model, feature_names, logger)
    analyze(output_dir, log_path=log_path)
    print(f"{dataset_name} | {len(y):,} observations | Safe FULL"
          f" | River {version('river')} | NumPy {np.__version__}")
    print(f"Results: {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help=f"Benchmark dataset (default: {DATASET}).")
    parser.add_argument("--list-datasets", action="store_true", help="List datasets and sample counts.")
    parser.add_argument("--output-dir", type=Path,
                        help="Defaults to results_rule_competition, with a subfolder for --dataset.")
    parser.add_argument("--previous-trace", type=Path, help="Optional CSV from the earlier reproduction.")
    args = parser.parse_args()
    if args.list_datasets:
        ablation = load_baseline()
        for name in sorted(ablation.DATASETS_ALL):
            print(f"{name}\t{sample_limit(ablation, name):,} observations")
        return
    try:
        run(args.output_dir, args.previous_trace, dataset_name=args.dataset)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
