"""Collect the eight seed-42 prequential baseline traces and stream metadata."""

from importlib.metadata import version
import json
import platform

import pandas as pd

from .t20_config import MODEL_SETTINGS, PHASE_SEED, WINDOW, load_stream, scale_stream
from .t20_execution import evaluate, make_model
from .t20_metrics import add_curves, future_creation, summarize


def collect(root, dataset_names, limit):
    root.mkdir(parents=True, exist_ok=False)
    summaries, manifest = [], []
    seed = PHASE_SEED
    for dataset in dataset_names:
        stream = load_stream(dataset, seed, limit)
        X, scaling = scale_stream(stream.X)
        location = root / dataset / f"seed_{seed}"
        location.mkdir(parents=True)
        metadata = dict(dataset=dataset, **stream.metadata, scaling=scaling)
        manifest.append(metadata)
        if not stream.drift_trace.empty:
            stream.drift_trace.to_csv(location / "drift_signal.csv", index=False)
        labels = pd.DataFrame({"time_step": range(1, len(stream.y)+1), "class_id": stream.y})
        labels["block_start"] = (labels.time_step - 1) // WINDOW * WINDOW + 1
        labels.groupby(["block_start", "class_id"]).size().rename("n").to_csv(location / "class_profile.csv")
        for name in MODEL_SETTINGS:
            run = location / name
            run.mkdir()
            model = make_model(name, X.shape[1], stream.n_classes, seed)
            rows, rules = evaluate(model, X, stream.y, run / "other_rule_activations.csv.gz")
            add_curves(rows)
            scored = rows.evaluated
            for horizon in (10, 50):
                rows.loc[scored, f"creation_next_{horizon}"] = future_creation(rows.loc[scored, "created"], horizon)
            key = {"dataset": dataset, "seed": seed, "model": name}
            summaries.append(dict(**key, **summarize(rows, rules)))
            summaries[-1].update(
                original_merge_checks=getattr(model, "merge_checks", 0),
                merged_rules=getattr(model, "merged_rules", 0),
            )
            for i, (column, value) in enumerate(key.items()):
                rows.insert(i, column, value)
            rows.to_csv(run / "observations.csv", index=False)
            rules.to_csv(run / "final_rules.csv", index=False)
            summary = summaries[-1]
            print(f"{dataset} / seed {seed} / {name}: "
                  f"accuracy {summary['prequential_accuracy']:.2%}, "
                  f"{summary['final_rules']} rules, {summary['total_execution_s']:.1f}s model time", flush=True)
    pd.DataFrame(summaries).to_csv(root / "final_metrics.csv", index=False)
    with (root / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump({
            "python": platform.python_version(), "platform": platform.platform(),
            "package_versions": {package: version(package) for package in ("numpy", "pandas", "scipy", "matplotlib", "river")},
            "warmup": 0, "preprocessing": "full_stream_min_max", "rolling_window": WINDOW, "seeds": [seed],
            "safe_merge_enabled": True, "models": MODEL_SETTINGS, "streams": manifest,
        }, handle, indent=2)
