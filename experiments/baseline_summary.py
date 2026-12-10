"""Print an equal-dataset-weight summary of the no-warm-up baselines."""

import argparse
import json
from pathlib import Path

import pandas as pd


DEFAULT_SOURCE = Path(__file__).resolve().parents[1] / "results" / "t20_no_warmup"
MODEL_NAMES = {"safe_baseline": "SAFE Baseline", "pa_baseline": "PA Baseline"}


def macro_f1(observations: pd.DataFrame) -> float:
    actual = observations["true_class"]
    predicted = observations["predicted_class"]
    classes = sorted(set(actual) | set(predicted.dropna()))
    scores = []
    for label in classes:
        true_positive = ((actual == label) & (predicted == label)).sum()
        false_positive = ((actual != label) & (predicted == label)).sum()
        false_negative = ((actual == label) & (predicted != label)).sum()
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
    return sum(scores) / len(scores)


def summarize(source: Path) -> pd.DataFrame:
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["warmup"] != 0:
        raise ValueError("The source must contain no-warm-up results")

    runs = pd.read_csv(source / "final_metrics.csv")
    datasets = {stream["dataset"] for stream in manifest["streams"]}
    expected = {(dataset, model) for dataset in datasets for model in MODEL_NAMES}
    actual = set(zip(runs["dataset"], runs["model"]))
    if len(runs) != len(expected) or actual != expected:
        raise ValueError("The source must contain one run per dataset and baseline model")

    records = []
    for run in runs.itertuples(index=False):
        path = source / run.dataset / f"seed_{run.seed}" / run.model / "observations.csv"
        observations = pd.read_csv(path, usecols=["evaluated", "true_class", "predicted_class"])
        scored = observations.loc[observations["evaluated"]]
        if len(scored) != run.n_evaluated:
            raise ValueError(f"Observation count differs from final_metrics.csv: {path}")
        records.append({
            "model": run.model,
            "accuracy": run.prequential_accuracy,
            "macro_f1": macro_f1(scored),
            "raw_gap_error_auc": run.auc_raw_gap_small_predicts_error,
            "prediction_ms": run.prediction_ms,
            "update_ms": run.update_ms,
        })

    return pd.DataFrame(records).groupby("model").mean(numeric_only=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    results = summarize(args.source_dir)

    print("Mean of four datasets; each dataset has equal weight. Times are milliseconds per observation.")
    print("| Model | Accuracy (%) | Macro-F1 | Raw Gap–Error AUC | Prediction time mean (ms) | Update time mean (ms) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for model, name in MODEL_NAMES.items():
        row = results.loc[model]
        print(f"| {name} | {row.accuracy:.2%} | {row.macro_f1:.3f} | "
              f"{row.raw_gap_error_auc:.3f} | {row.prediction_ms:.3f} | {row.update_ms:.3f} |")


if __name__ == "__main__":
    main()
