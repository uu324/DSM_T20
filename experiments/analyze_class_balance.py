"""Show class distributions for full datasets and synthetic experiment streams."""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

from exp_rule_competition import load_baseline, sample_limit


RBF_DATASET = "RandomRBFDrift_synth"
RBF_PROFILE_SEED = 42
RBF_SEEDS = (RBF_PROFILE_SEED, 1, 2, 3, 4)
N_BLOCKS = 5


def class_counts(labels: list) -> dict[str, int]:
    return dict(Counter(map(str, labels)))


def read_rbf_labels(dataset, limit: int, seed: int) -> list:
    # The benchmark leaves these seeds unset. Keep its other settings.
    stream = type(dataset)(
        seed_model=seed,
        seed_sample=seed,
        n_classes=dataset.n_classes,
        n_features=dataset.n_features,
        n_centroids=dataset.n_centroids,
        change_speed=dataset.change_speed,
        n_drift_centroids=dataset.n_drift_centroids,
    )
    return [label for _, label in islice(stream, limit)]


def summarize(labels: list, limit: int, total_available: int | None) -> dict:
    expected = total_available if total_available is not None else limit
    if len(labels) != expected or None in labels:
        raise ValueError(f"Expected {expected:,} observations with labels, got {len(labels):,} rows.")
    prefix = labels[:limit]
    blocks = []
    for index in range(N_BLOCKS):
        start = index * limit // N_BLOCKS
        end = (index + 1) * limit // N_BLOCKS
        blocks.append({
            "start": start + 1,
            "end": end,
            "counts": class_counts(prefix[start:end]),
        })
    return {
        "n": limit,
        "class_encoding": list(dict.fromkeys(map(str, prefix))),
        "counts": class_counts(prefix),
        "full_counts": class_counts(labels) if total_available is not None else None,
        "blocks": blocks,
    }


def describe_counts(counts: dict[str, int]) -> str:
    total = sum(counts.values())
    return ", ".join(f"{label}={count:,} ({count / total:.2%})" for label, count in counts.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional path for a new JSON result file.")
    parser.add_argument("--details", action="store_true",
                        help="Also show experiment prefixes, blocks, and RandomRBF seed comparisons.")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    baseline = load_baseline()
    summaries = {}
    rbf_seeds = {}
    for name, dataset in sorted(baseline.DATASETS_ALL.items()):
        limit = sample_limit(baseline, name)
        if args.details:
            print(f"Reading {name} ({limit:,} observations in the experiment)", flush=True)
        if name == RBF_DATASET:
            seeds = RBF_SEEDS if args.details or args.output is not None else (RBF_PROFILE_SEED,)
            samples = {seed: read_rbf_labels(dataset, limit, seed) for seed in seeds}
            labels = samples[RBF_PROFILE_SEED]
            rbf_seeds = {seed: class_counts(sample) for seed, sample in samples.items()}
        else:
            stop = None if dataset.n_samples is not None else limit
            labels = [label for _, label in islice(dataset, stop)]
        summaries[name] = summarize(labels, limit, dataset.n_samples)

    for name, summary in summaries.items():
        counts = summary["counts"]
        full_counts = summary["full_counts"]
        scope = ""
        if not args.details:
            if full_counts is not None:
                counts = full_counts
                scope = ", full dataset"
            else:
                scope = ", experiment prefix"
                if name == RBF_DATASET:
                    scope += f", seed {RBF_PROFILE_SEED}"
        print(f"\n{name} ({sum(counts.values()):,} observations{scope})")
        print(f"  Classes: {describe_counts(counts)}")
        if len(counts) > 1:
            ratio = max(counts.values()) / min(counts.values())
            print(f"  Most frequent / least frequent: {ratio:.2f}:1")
        else:
            print("  Only one class observed.")
        if not args.details:
            continue
        for block in summary["blocks"]:
            block_counts = {label: block["counts"].get(label, 0) for label in counts}
            print(f"  Rows {block['start']:,}–{block['end']:,}: {describe_counts(block_counts)}")
        if full_counts is not None:
            print(f"  Full dataset: {describe_counts(full_counts)}")

    if args.details:
        print("\nRandomRBF class distribution by seed")
        for seed, counts in rbf_seeds.items():
            print(f"  Seed {seed}: {describe_counts(counts)}")

    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump({"datasets": summaries, "rbf_seeds": rbf_seeds}, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
