"""T20 — prequential logging for UnimNeuron Safe/PA only.

Run in the same directory as ENF_UnimNeuron_Safe.py and ENF_UnimNeuron_PA.py:
    python exp_t20_unimneuron_corrected.py

Methodology:
- The FIRST WARMUP observations calibrate a frozen Min-Max scaler and train both
  models, in stream order. Warm-up predictions do NOT enter the evaluation.
- Every later observation is measured -> predicted -> scored -> used to update.
- Rule activations, logical regimes and competition are measured BEFORE update.
- Rule identity follows the rule object, not its transient list position.
- Both models use the same streams, preprocessing and evaluation indices.
- Structural event = change in the set of surviving rule object IDs across one
  update. Internal creation-then-deletion within one update cannot be detected.
- Does NOT modify the model's learning policy or add gap-based interventions.

This is a NEW experiment, not a reproduction of the original full-stream scores.
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from river import datasets
from river.datasets import synth
from tqdm.auto import tqdm

from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from ENF_UnimNeuron_PA import EvolvingNeuroFuzzyUnimPA

# Configuration --------------------------------------------------------------
EXPERIMENT_MODE = "prelim"  # change to 'complete' for final experiments
WARMUP = 200
MAX_RULES = 5          # preserved from the original experiment
OUTDIR = Path("results_t20_corrected")
FUTURE_HORIZONS = (10, 50)
SEED = 42
RBF_CHANGE_SPEED = 0.0  # original generator default: NO true RBF drift

STREAM_LENGTHS = {
    "prelim": {
        "Elec2_real": 3000, "CreditCard_real": 3000,
        "Phishing_real": 3000, "Bananas_real": 3000,
        "ConceptDrift_Agrawal": 3000, "Agrawal_synth": 5000,
        "RandomRBFDrift_synth": 5000, "Sine_synth": 5000,
    },
    "complete": {
        "Elec2_real": 10000, "CreditCard_real": 5000,
        "Phishing_real": 5000, "Bananas_real": 5000,
        "ConceptDrift_Agrawal": 20000, "Agrawal_synth": 20000,
        "RandomRBFDrift_synth": 20000, "Sine_synth": 40000,
    },
}


def make_datasets() -> dict[str, Any]:
    """Create a fresh dataset/generator collection for each run."""
    return {
        "Elec2_real": datasets.Elec2(),
        "CreditCard_real": datasets.CreditCard(),
        "Phishing_real": datasets.Phishing(),
        "Bananas_real": datasets.Bananas(),
        "ConceptDrift_Agrawal": synth.ConceptDriftStream(
            stream=synth.Agrawal(seed=1),
            drift_stream=synth.Agrawal(seed=2),
            seed=42, position=2500, width=1000,
        ),
        "Agrawal_synth": synth.Agrawal(seed=42),
        "RandomRBFDrift_synth": synth.RandomRBFDrift(
            seed_model=42, seed_sample=42, change_speed=RBF_CHANGE_SPEED,
        ),
        "Sine_synth": synth.Sine(seed=42),
    }


def load_stream(ds: Any, n_max: int):
    iterator = iter(ds)
    try:
        x0, y0 = next(iterator)
    except StopIteration as exc:
        raise RuntimeError("Stream vazio") from exc
    feature_names = list(x0.keys())
    raw = [np.asarray([x0[f] for f in feature_names], dtype=float)]
    labels = [y0]
    for i, (xi, yi) in enumerate(iterator, start=1):
        if i >= n_max:
            break
        if set(xi.keys()) != set(feature_names):
            raise ValueError("O conjunto de features mudou no decorrer do stream")
        raw.append(np.asarray([xi[f] for f in feature_names], dtype=float))
        labels.append(yi)
    X = np.stack(raw)
    if not np.isfinite(X).all():
        raise ValueError("Há valores NaN/inf nas features; é necessária imputação causal")
    # The number of possible classes is public dataset metadata for this study.
    unique = list(dict.fromkeys(labels))
    y = np.asarray([unique.index(v) for v in labels], dtype=int)
    return X, y, [str(f) for f in feature_names], [str(v) for v in unique]


def frozen_warmup_scale(X: np.ndarray, warmup: int):
    """Fit min/max only on the unscored initial warm-up; freeze thereafter."""
    if warmup < 2 or warmup >= len(X):
        raise ValueError("WARMUP deve ter pelo menos 2 observações e ser < N")
    x_min = X[:warmup].min(axis=0)
    x_max = X[:warmup].max(axis=0)
    span = x_max - x_min
    constant = span == 0
    safe_span = np.where(constant, 1.0, span)
    unbounded = (X - x_min) / safe_span
    outside = (unbounded < 0) | (unbounded > 1)
    X_scaled = np.clip(unbounded, 0.0, 1.0)
    meta = {
        "warmup": int(warmup),
        "x_min_warmup": x_min.tolist(),
        "x_max_warmup": x_max.tolist(),
        "constant_features_in_warmup": np.where(constant)[0].tolist(),
        "evaluation_clipped_cell_fraction": float(outside[warmup:].mean()),
        "evaluation_clipped_observation_fraction": float(outside[warmup:].any(axis=1).mean()),
        "scaling_policy": "warmup-only frozen minmax; clip subsequent values to [0,1]",
    }
    return X_scaled, meta


def make_models(n_features: int, n_classes: int):
    # Only arguments actually accepted by the published model implementations.
    return {
        "ENF_Unim_Safe": EvolvingNeuroFuzzyUnimSafe(
            n_features=n_features, n_classes=n_classes, max_rules=MAX_RULES,
            tau_merge=0.62, random_state=SEED,
        ),
        "ENF_Unim_PA": EvolvingNeuroFuzzyUnimPA(
            n_features=n_features, n_classes=n_classes, max_rules=MAX_RULES,
            C=0.25, tau_merge=0.68, random_state=SEED,
        ),
    }


class RuleRegistry:
    """Stable, run-local IDs for surviving rule objects (no learning changes)."""
    def __init__(self):
        self._next = 1

    def uid(self, rule: Any) -> int:
        # Both reference implementations use ordinary mutable dataclasses.
        if not hasattr(rule, "_t20_uid"):
            setattr(rule, "_t20_uid", self._next)
            self._next += 1
        return int(getattr(rule, "_t20_uid"))

    def ids(self, rules: list) -> list[int]:
        return [self.uid(rule) for rule in rules]


@dataclass
class RuleStats:
    total_activation: float = 0.0
    rho_weighted_sum: float = 0.0
    and_weight: float = 0.0
    or_weight: float = 0.0
    comp_weight: float = 0.0
    n: int = 0

    def add(self, activation: float, rho: float, regime: str):
        weight = max(0.0, float(activation))
        self.total_activation += weight
        self.rho_weighted_sum += weight * float(rho)
        if regime == "AND":
            self.and_weight += weight
        elif regime == "OR":
            self.or_weight += weight
        else:
            self.comp_weight += weight
        self.n += 1

    def as_dict(self):
        den = self.total_activation
        return {
            "n_pre_predictions_seen": self.n,
            "rho_mean_activation_weighted": self.rho_weighted_sum / den if den else None,
            "AND_pct_activation_weighted": 100 * self.and_weight / den if den else None,
            "OR_pct_activation_weighted": 100 * self.or_weight / den if den else None,
            "COMP_pct_activation_weighted": 100 * self.comp_weight / den if den else None,
        }


def rule_regime(rule: Any, x: np.ndarray, neutral: float):
    c = np.asarray(rule.center, dtype=float).ravel()
    w = np.asarray(rule.w, dtype=float).ravel()
    sigma = max(float(rule.sigma), 1e-6)
    a = np.exp(-((x - c) ** 2) / (2 * sigma**2))
    h = w * a + (1.0 - w) * neutral
    le = np.all(h <= neutral)
    ge = np.all(h >= neutral)
    regime = "AND" if le and not ge else "OR" if ge and not le else "COMP"
    rho = float(np.mean((h >= neutral).astype(float) - (h <= neutral).astype(float)))
    return regime, rho


def rule_preferred_class(rule: Any):
    # Valid for Safe class histogram; PA's W rows are not independent class probs.
    if not hasattr(rule, "class_probs"):
        return None
    probs = np.asarray(rule.class_probs(), dtype=float)
    return int(probs.argmax()) if probs.size else None


def structural_event(before_ids: list[int], after_ids: list[int]):
    before, after = set(before_ids), set(after_ids)
    added = sorted(after - before)
    removed = sorted(before - after)
    if added and removed:
        typ = "replacement_or_mixed"  # not a claim about exact internal cause
    elif added:
        typ = "net_addition"
    elif removed:
        typ = "net_removal"
    else:
        typ = "no_surviving_identity_change"
    return added, removed, typ


def add_future_outcomes(rows: list[dict], horizons=FUTURE_HORIZONS):
    """At time t, 'next_h' uses events from t+1 through t+h, not t."""
    s = np.asarray([row["structural_change"] for row in rows], dtype=int)
    prefix = np.concatenate(([0], np.cumsum(s)))
    for i, row in enumerate(rows):
        for h in horizons:
            row[f"struct_change_next_{h}"] = (
                int(prefix[i + h + 1] - prefix[i + 1] > 0)
                if i + h < len(rows) else ""
            )


def write_csv(path: Path, rows: list[dict], columns: list[str]):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_model(model, X, y, warmup, model_name, dataset_name, outdir):
    """Both models: same warm-up, same post-warm-up test-then-train protocol."""
    n = len(y)
    registry = RuleRegistry()
    stats_by_id = defaultdict(RuleStats)

    # Train sequentially. These samples are NOT included in reported accuracy.
    for t in range(warmup):
        model.partial_fit(X[t:t+1], y[t:t+1])
    registry.ids(model.rules)

    competition_rows = []
    activation_fields = [
        "observation", "rule_id", "rule_position", "activation",
        "sigma", "support", "regime", "rho", "preferred_class",
    ]
    activation_file = outdir / f"{model_name}_rule_activations_prequential.csv"
    predict_seconds = 0.0
    update_seconds = 0.0
    start = time.perf_counter()
    total_correct = 0

    with activation_file.open("w", newline="", encoding="utf-8") as f:
        actwriter = csv.DictWriter(f, fieldnames=activation_fields)
        actwriter.writeheader()

        for t in tqdm(range(warmup, n), desc=f"{dataset_name} {model_name}", leave=False):
            x = X[t]
            yt = int(y[t])
            before_rules = list(model.rules)
            before_ids = registry.ids(before_rules)
            before_centers = {
                rid: np.asarray(r.center, dtype=float).copy()
                for rid, r in zip(before_ids, before_rules)
            }
            acts_pre, _ = model._compute_rule_activations_and_dists(x)
            acts_pre = np.asarray(acts_pre, dtype=float).ravel()
            if len(acts_pre) != len(before_rules) or not np.isfinite(acts_pre).all():
                raise ValueError(f"Ativações inválidas na observação {t+1}")

            preferred = []
            for pos, (rule, rid, act) in enumerate(zip(before_rules, before_ids, acts_pre), start=1):
                regime, rho = rule_regime(rule, x, float(model.e))
                stats_by_id[rid].add(float(act), rho, regime)
                pref = rule_preferred_class(rule)
                preferred.append(pref)
                actwriter.writerow({
                    "observation": t + 1, "rule_id": rid,
                    "rule_position": pos, "activation": float(act),
                    "sigma": float(rule.sigma), "support": int(rule.support),
                    "regime": regime, "rho": rho,
                    "preferred_class": "" if pref is None else pref,
                })

            order = np.argsort(-acts_pre, kind="stable")
            top1_idx = int(order[0]) if len(order) >= 1 else None
            top2_idx = int(order[1]) if len(order) >= 2 else None
            a1 = float(acts_pre[top1_idx]) if top1_idx is not None else float("nan")
            a2 = float(acts_pre[top2_idx]) if top2_idx is not None else float("nan")
            gap = a1 - a2 if top2_idx is not None else float("nan")
            disagree = (
                int(preferred[top1_idx] != preferred[top2_idx])
                if top2_idx is not None and
                   preferred[top1_idx] is not None and
                   preferred[top2_idx] is not None else ""
            )

            # Prediction MUST use exactly the pre-update model state.
            tic = time.perf_counter()
            pred_array = np.asarray(model.predict(x.reshape(1, -1))).ravel()
            predict_seconds += time.perf_counter() - tic
            if pred_array.size != 1 or not np.isfinite(pred_array[0]):
                raise ValueError(f"Previsão inválida na observação {t+1}")
            yh = int(pred_array[0])
            if not 0 <= yh < model.n_classes:
                raise ValueError(f"Classe prevista fora do intervalo: {yh}")
            correct = int(yh == yt)
            total_correct += correct

            # Update occurs AFTER prediction, labels and all pre-update logs.
            tic = time.perf_counter()
            model.partial_fit(x.reshape(1, -1), np.asarray([yt], dtype=int))
            update_seconds += time.perf_counter() - tic
            after_rules = list(model.rules)
            after_ids = registry.ids(after_rules)
            added, removed, event_type = structural_event(before_ids, after_ids)
            shared_ids = set(before_ids) & set(after_ids)
            max_shift = max((
                float(np.max(np.abs(np.asarray(r.center) - before_centers[rid])))
                for rid, r in zip(after_ids, after_rules) if rid in shared_ids
            ), default=0.0)

            competition_rows.append({
                "observation": t + 1,
                "n_rules_before_prediction": len(before_ids),
                "n_rules_after_update": len(after_ids),
                "top1_rule_id": before_ids[top1_idx] if top1_idx is not None else "",
                "top2_rule_id": before_ids[top2_idx] if top2_idx is not None else "",
                "top1_activation": a1, "top2_activation": a2,
                "activation_gap": gap,
                "relative_gap": gap / max(abs(a1), 1e-12) if np.isfinite(gap) else float("nan"),
                "top_rules_disagree": disagree,
                "y_true": yt, "y_pred": yh, "correct": correct,
                "error": 1 - correct,
                "acc_cumulative_post_warmup": total_correct / (t - warmup + 1),
                "n_rule_ids_added": len(added),
                "n_rule_ids_removed": len(removed),
                "added_rule_ids": ";".join(map(str, added)),
                "removed_rule_ids": ";".join(map(str, removed)),
                "event_type": event_type,
                "structural_change": int(bool(added or removed)),
                "max_existing_rule_center_shift": max_shift,
            })

    duration = time.perf_counter() - start
    add_future_outcomes(competition_rows)
    comp_path = outdir / f"{model_name}_competition_prequential.csv"
    write_csv(comp_path, competition_rows, list(competition_rows[0]))

    # Stats attached to STABLE rule IDs, exported for rules present at stream end.
    exported_rules = []
    for rid, rule in zip(registry.ids(model.rules), model.rules):
        exported_rules.append({
            "rule_id": rid, "support": int(rule.support),
            "sigma": float(rule.sigma),
            "center": np.asarray(rule.center, dtype=float).tolist(),
            "w": np.asarray(rule.w, dtype=float).tolist(),
            "class_preference": rule_preferred_class(rule),
            "prequential_semantics": stats_by_id[rid].as_dict(),
        })
    (outdir / f"{model_name}_final_rules.json").write_text(
        json.dumps(exported_rules, indent=2, allow_nan=False), encoding="utf-8"
    )
    finite_gap = np.array([
        r["activation_gap"] for r in competition_rows
        if np.isfinite(r["activation_gap"])
    ])
    return competition_rows, {
        "mode": EXPERIMENT_MODE, "dataset": dataset_name, "model": model_name,
        "N_total": n, "N_warmup": warmup, "N_evaluated": len(competition_rows),
        "accuracy": total_correct / len(competition_rows),
        "n_rules_final": len(model.rules),
        "structural_changes_detected": sum(r["structural_change"] for r in competition_rows),
        "n_valid_gaps": len(finite_gap),
        "gap_median": float(np.median(finite_gap)) if len(finite_gap) else float("nan"),
        "gap_p90": float(np.quantile(finite_gap, 0.9)) if len(finite_gap) else float("nan"),
        "prediction_ms_per_evaluated_obs": predict_seconds / len(competition_rows) * 1000,
        "update_ms_per_evaluated_obs": update_seconds / len(competition_rows) * 1000,
        "evaluation_walltime_s_including_logging": duration,
    }


def plot_dataset(ds_name: str, all_rows: dict[str, list[dict]], outdir: Path):
    for key, ylabel, file_suffix in (
        ("acc_cumulative_post_warmup", "Prequential accuracy (after warm-up)", "accuracy"),
        ("n_rules_after_update", "Number of surviving rules", "rules"),
    ):
        fig, ax = plt.subplots(figsize=(6.3, 3.2))
        for model_name, rows in all_rows.items():
            ax.plot(
                [r["observation"] for r in rows],
                [r[key] for r in rows],
                label=model_name, lw=1.1,
            )
        if ds_name == "ConceptDrift_Agrawal":
            ax.axvspan(2000, 3000, color="gray", alpha=0.10)
            ax.axvline(2500, ls="--", color="gray", alpha=0.6)
        ax.set_xlabel("Original stream observation")
        ax.set_ylabel(ylabel)
        ax.set_title(ds_name)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / f"{ds_name}_{file_suffix}.png", dpi=180)
        plt.close(fig)


def main():
    if EXPERIMENT_MODE not in STREAM_LENGTHS:
        raise ValueError("EXPERIMENT_MODE tem de ser 'prelim' ou 'complete'")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    all_summary = []
    for ds_name, ds in make_datasets().items():
        ds_out = OUTDIR / ds_name
        ds_out.mkdir(parents=True, exist_ok=True)
        X_raw, y, features, labels = load_stream(ds, STREAM_LENGTHS[EXPERIMENT_MODE][ds_name])
        X, scale_meta = frozen_warmup_scale(X_raw, WARMUP)
        scale_meta.update({"features": features, "class_labels_in_encoded_order": labels})
        (ds_out / "scaling_metadata.json").write_text(
            json.dumps(scale_meta, indent=2), encoding="utf-8"
        )
        if scale_meta["evaluation_clipped_observation_fraction"] > 0.20:
            print(f"[WARNING] {ds_name}: "
                  f"{scale_meta['evaluation_clipped_observation_fraction']:.1%} "
                  "of evaluated observations had values outside warm-up feature ranges")
        all_rows = {}
        for model_name, model in make_models(X.shape[1], len(np.unique(y))).items():
            rows, summary = evaluate_model(model, X, y, WARMUP, model_name, ds_name, ds_out)
            summary["eval_clipped_observation_fraction"] = scale_meta["evaluation_clipped_observation_fraction"]
            all_rows[model_name] = rows
            all_summary.append(summary)
            print(f"[RESULT] {ds_name} {model_name} | N_eval={summary['N_evaluated']} "
                  f"| accuracy={summary['accuracy']:.4f} "
                  f"| rules={summary['n_rules_final']} "
                  f"| structural_changes={summary['structural_changes_detected']} "
                  f"| median_gap={summary['gap_median']:.5f}")
        plot_dataset(ds_name, all_rows, ds_out)
    write_csv(OUTDIR / "t20_summary.csv", all_summary, list(all_summary[0]))
    print(f"\nSaved T20 data to: {OUTDIR.resolve()}")


if __name__ == "__main__":
    main()
