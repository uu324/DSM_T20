"""Measure the professor's predictors and rule events through their original APIs."""

import csv
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.ENF_UnimNeuron_PA import EvolvingNeuroFuzzyUnimPA
from src.ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe

from .t20_config import MODEL_SETTINGS


class RuleTracking:
    """Observe rule creation even when the same update immediately prunes the new rule."""

    created_count = 0
    captured_activations = None
    capture_prediction = False

    def _create_rule(self, *args, **kwargs):
        super()._create_rule(*args, **kwargs)
        self.created_count += 1
        if not hasattr(self.rules[-1], "t20_id"):
            self.rules[-1].t20_id = self.created_count

    def _compute_rule_activations_and_dists(self, x):
        acts, dists = super()._compute_rule_activations_and_dists(x)
        if self.capture_prediction:
            self.captured_activations = acts
        return acts, dists


class TrackedSafe(RuleTracking, EvolvingNeuroFuzzyUnimSafe):
    merge_checks = 0
    merged_rules = 0

    def _maybe_merge_last_rule(self):
        before = self.n_rules_
        super()._maybe_merge_last_rule()
        self.merge_checks += 1
        self.merged_rules += before - self.n_rules_


class TrackedPA(RuleTracking, EvolvingNeuroFuzzyUnimPA):
    pass


def make_model(name: str, n_features: int, n_classes: int, seed: int):
    cls = {"safe_baseline": TrackedSafe, "pa_baseline": TrackedPA}[name]
    return cls(n_features=n_features, n_classes=n_classes, random_state=seed, **MODEL_SETTINGS[name])


def gap_snapshot(activations: np.ndarray):
    """Pick strongest finite, nonnegative values. Stable ties follow rule order."""
    valid = np.flatnonzero(np.isfinite(activations) & (activations >= 0.))
    top = valid[np.argsort(-activations[valid], kind="stable")[:2]]
    if len(top) < 2:
        return (int(top[0]) if len(top) else None), None, None, None
    first, second = map(int, top)
    a1, a2 = float(activations[first]), float(activations[second])
    raw = a1 - a2
    return first, second, raw, raw / (a1 + a2) if a1 + a2 > 0 else None


def preferred_class(scores: np.ndarray, activation: float) -> int | None:
    """An inactive rule or a tied winner has no unique preferred class."""
    if activation <= 0 or not np.isfinite(scores).all():
        return None
    winners = np.flatnonzero(scores == scores.max())
    return int(winners[0]) if len(winners) == 1 else None


def predict(model, x: np.ndarray):
    model.captured_activations = None
    model.capture_prediction = True
    started = perf_counter()
    try:
        prediction = int(model.predict(x)[0])
    finally:
        elapsed = perf_counter() - started
        model.capture_prediction = False
    acts = model.captured_activations
    return prediction, elapsed * 1000, np.empty(0) if acts is None else acts


def competition(model, activations: np.ndarray) -> tuple[dict, tuple]:
    first, second, raw, normalized = gap_snapshot(activations)
    row = {"raw_gap": raw, "normalized_gap": normalized, "agreement": "undefined"}
    classes = []
    for rank, index in enumerate((first, second), 1):
        if index is None:
            classes.append(None)
            continue
        rule = model.rules[index]
        scores = rule.class_probs() if isinstance(model, EvolvingNeuroFuzzyUnimSafe) else model.W[index + 1]
        preference = preferred_class(scores, activations[index])
        classes.append(preference)
        row.update({
            f"top{rank}_rule_id": rule.t20_id, f"top{rank}_rule_position": index,
            f"top{rank}_activation": activations[index], f"top{rank}_support": rule.support,
            f"top{rank}_class": preference,
        })
    if None not in classes:
        row["agreement"] = "agree" if classes[0] == classes[1] else "disagree"
    return row, (first, second)


def update(model, x: np.ndarray, y: np.ndarray, before: list[int], created_before: int):
    started = perf_counter()
    model.partial_fit(x, y)
    elapsed = (perf_counter() - started) * 1000
    after = model.n_rules_
    created = model.created_count - created_before
    pruned = len(before) + created - after
    removed = None
    shifted = False
    if pruned:
        after_ids = [rule.t20_id for rule in model.rules]
        removed = next((uid for uid in before if uid not in after_ids), model.created_count)
        old_positions = {uid: position for position, uid in enumerate(before)}
        shifted = any(uid in old_positions and old_positions[uid] != position
                      for position, uid in enumerate(after_ids))
    return {
        "update_ms": elapsed, "n_rules_after": after,
        "created": created, "created_cumulative": model.created_count,
        "created_rule_id": model.created_count if created else None,
        "pruned": pruned, "pruned_rule_id": removed, "surviving_rule_slot_shift": shifted,
    }


COMPETITION_COLUMNS = (
    "predicted_class", "correct", "error", "prediction_ms", "agreement", "raw_gap", "normalized_gap",
    "top1_rule_id", "top1_rule_position", "top1_activation", "top1_support", "top1_class",
    "top2_rule_id", "top2_rule_position", "top2_activation", "top2_support", "top2_class",
)


def evaluate(model, X: np.ndarray, y: np.ndarray, detail_path: Path):
    """Log pre-update inference and post-update events, including calibration rows."""
    rows = []
    with gzip.open(detail_path, "xt", encoding="utf-8", newline="", compresslevel=1) as detail:
        writer = csv.writer(detail)
        writer.writerow(("time_step", "rule_ids_in_position_order", "activations", "supports"))
        for i in range(len(y)):
            x, target = X[i:i+1], y[i:i+1]
            before = [rule.t20_id for rule in model.rules]
            created_before = model.created_count
            row = dict.fromkeys(COMPETITION_COLUMNS)
            row.update(time_step=i+1, evaluated=True, true_class=int(y[i]), n_rules_before=len(before))
            prediction, elapsed, acts = predict(model, x)
            correct = prediction == y[i]
            row.update(predicted_class=prediction, correct=int(correct), error=int(not correct),
                       prediction_ms=elapsed)
            snapshot, top = competition(model, acts)
            row.update(snapshot)
            other = [j for j in range(len(acts)) if j not in top]
            if other:
                ids = [before[j] for j in other]
                values = [float(acts[j]) if np.isfinite(acts[j]) else None for j in other]
                supports = [model.rules[j].support for j in other]
                writer.writerow((i+1, json.dumps(ids), json.dumps(values), json.dumps(supports)))
            row.update(update(model, x, target, before, created_before))
            rows.append(row)

    final_rules = pd.DataFrame(
        [{"rule_id": r.t20_id, "position": i, "support": r.support, "sigma": r.sigma}
         for i, r in enumerate(model.rules)],
        columns=["rule_id", "position", "support", "sigma"],
    )
    return pd.DataFrame(rows), final_rules
