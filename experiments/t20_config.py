"""Stream and model settings for the T20 prequential experiment."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import islice

import numpy as np
import pandas as pd
from river import datasets
from river.datasets import synth

WINDOW = 500
PHASE_SEED = 42
DRIFT_DATASETS = ("ConceptDrift_Agrawal", "RandomRBFDrift_synth")
POSITION = 2500
WIDTH = 1000
RBF_SPEED = .001
LENGTHS = {
    "ConceptDrift_Agrawal": 20_000,
    "RandomRBFDrift_synth": 20_000,
    "ImageSegments_real": 2_310,
    "Bananas_real": 5_000,
}
PA_SETTINGS = {"C": .25, "tau_merge": .68}
MODEL_SETTINGS = {
    "safe_baseline": {"max_rules": 5, "tau_merge": .62},
    "pa_baseline": {"max_rules": 5, **PA_SETTINGS},
}
MODEL_LABELS = {
    "safe_baseline": "Safe Baseline",
    "pa_baseline": "PA Baseline",
}


@dataclass
class Stream:
    X: np.ndarray
    y: np.ndarray
    n_classes: int
    metadata: dict
    drift_trace: pd.DataFrame


def load_stream(name: str, seed: int, limit: int | None = None) -> Stream:
    """Read each stream once, preserving River's order and first-seen label encoding."""
    n = LENGTHS[name] if limit is None else min(limit, LENGTHS[name])
    info = {"seed": seed, "n_observations": n}
    if name == "ConceptDrift_Agrawal":
        source_seeds = (seed - 41, seed - 40)
        source = synth.ConceptDriftStream(
            stream=synth.Agrawal(classification_function=0, seed=source_seeds[0]),
            drift_stream=synth.Agrawal(classification_function=2, seed=source_seeds[1]),
            seed=seed, position=POSITION, width=WIDTH,
        )
        info.update(drift="gradual sigmoid transition", drift_position=POSITION, drift_width=WIDTH,
                    classification_functions=[0, 2], source_seeds=source_seeds)
        n_classes = 2
    elif name == "RandomRBFDrift_synth":
        source = synth.RandomRBFDrift(seed_model=seed, seed_sample=seed, n_centroids=50,
                                     n_drift_centroids=50, change_speed=RBF_SPEED)
        info.update(drift="continuous centroid movement", n_centroids=50, drifting_centroids=50,
                    change_speed=RBF_SPEED, seed_model=seed, seed_sample=seed)
        n_classes = 2
    else:
        source = datasets.ImageSegments() if name == "ImageSegments_real" else datasets.Bananas()
        info.update(drift="no injected drift", available_observations=source.n_samples)
        n_classes = 7 if name == "ImageSegments_real" else 2

    X, y, feature_names, class_ids, drift_trace = [], [], [], {}, []
    previous_centres = None
    for step, (x, label) in enumerate(islice(source, n), 1):
        if step == 1:
            feature_names = list(x)
        if set(x) != set(feature_names):
            raise ValueError(f"{name}: feature schema changed at observation {step}")
        X.append([x[feature] for feature in feature_names])
        y.append(class_ids.setdefault(label, len(class_ids)))
        if name == "RandomRBFDrift_synth" and (step == 1 or step % WINDOW == 0):
            centres = np.array([c.centre for c in source.centroids])
            if previous_centres is not None:
                distance = float(np.linalg.norm(centres - previous_centres, axis=1).mean())
                drift_trace.append((step, distance))
            previous_centres = centres

    features = np.asarray(X, dtype=float)
    labels = np.asarray(y, dtype=int)
    if len(labels) != n or not np.isfinite(features).all() or len(class_ids) > n_classes:
        raise ValueError(f"{name}: unexpected stream length, invalid features or class count")
    if name == "ConceptDrift_Agrawal":
        steps = np.arange(1, n + 1)
        drift_trace = zip(steps, 1 / (1 + np.exp(-4.0 * (steps - POSITION) / WIDTH)))
    info.update(
        feature_names=[str(f) for f in feature_names],
        class_labels=[str(label) for label in class_ids],
        n_classes=n_classes,
        stream_sha256=sha256(features.astype("<f8").tobytes() + labels.astype("<i8").tobytes()).hexdigest(),
    )
    return Stream(features, labels, n_classes, info,
                  pd.DataFrame(drift_trace, columns=["time_step", "drift_signal"]))


def scale_stream(X: np.ndarray) -> tuple[np.ndarray, dict]:
    """Apply the original benchmark's Min–Max transform over the whole stream."""
    low, high = X.min(axis=0), X.max(axis=0)
    constant = high == low
    scaled = (X - low) / np.where(constant, 1., high - low)
    metadata = {
        "min": low.tolist(), "max": high.tolist(),
        "constant_features": np.flatnonzero(constant).tolist(),
    }
    return scaled, metadata
