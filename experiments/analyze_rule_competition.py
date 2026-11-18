"""Analyze logged predictions without fitting the model."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


RESULTS_DIR = Path(__file__).resolve().parent / "results_rule_competition"
BLUE = "#176b87"
ORANGE = "#ae521d"
RATE_FIELDS = ("n_observations", "n_errors", "error_rate")
GAP_FIELDS = ("n_with_gap", "gap_p25", "gap_median", "gap_p75")
OUTPUTS = (
    "gap_error_summary.csv", "rule_agreement_summary.csv",
    "gap_by_a1_summary.csv", "rule_count_summary.csv",
    "gap_vs_error.png", "gap_distribution.png", "rule_agreement_error.png",
    "gap_vs_a1.png", "gap_vs_n_rules.png",
)


@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float
    lower_inclusive: bool
    mask: np.ndarray

    def label(self, precision: int = 3) -> str:
        bracket = "[" if self.lower_inclusive else "("
        return f"{bracket}{self.lower:.{precision}g}, {self.upper:.{precision}g}]"

    def bounds(self) -> tuple[float, float, bool]:
        return self.lower, self.upper, self.lower_inclusive


def quantile_groups(values: np.ndarray) -> list[Interval]:
    if not values.size:
        return []
    # Merge repeated cut points and keep observations with the same value together.
    cuts = np.unique(np.quantile(values, [0.25, 0.50, 0.75]))
    cuts = cuts[cuts < values.max()]
    edges = np.r_[values.min(), cuts, values.max()]
    assignments = np.searchsorted(cuts, values, side="left")
    groups = []
    for i, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        mask = assignments == i
        if mask.any():
            groups.append(Interval(float(lower), float(upper), i == 0, mask))
    return groups


def interval_labels(groups: list[Interval]) -> list[str]:
    # Use shared precision so neighbouring intervals display the same cut point.
    edges = {edge for group in groups for edge in (group.lower, group.upper)}
    precision = 3
    while len({f"{edge:.{precision}g}" for edge in edges}) < len(edges):
        precision += 1
    return [group.label(precision) for group in groups]


def read_log(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No observations in {path}")

    def numeric(field):
        return np.array([float(row[field]) if row[field] else np.nan for row in rows])

    return {
        "gap": numeric("activation_gap"),
        "a1": numeric("a1"),
        "error": np.array([int(row["prediction_error"]) for row in rows]),
        "rules": np.array([int(row["n_rules_before_prediction"]) for row in rows]),
        "disagree": numeric("top_rules_disagree"),
        "tied": (numeric("top1_preferred_class_tied") == 1)
                | (numeric("top2_preferred_class_tied") == 1),
    }


def rate_stats(errors: np.ndarray) -> tuple[int, int, float | None]:
    n = int(errors.size)
    incorrect = int(errors.sum())
    return n, incorrect, incorrect / n if n else None


def gap_stats(gaps: np.ndarray) -> tuple:
    defined = gaps[np.isfinite(gaps)]
    if not defined.size:
        return 0, None, None, None
    return (int(defined.size), *np.quantile(defined, [0.25, 0.50, 0.75]))


def write_table(path: Path, header: tuple, rows) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def save_figure(fig, path: Path) -> None:
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=170)
    plt.close(fig)


def plot_rates(ax, labels, stats, overall, color=BLUE) -> None:
    x = np.arange(len(labels))
    rates = [rate if rate is not None else np.nan for _, _, rate in stats]
    bars = ax.bar(x, rates, color=color, width=0.65)
    annotations = [f"{rate:.1%}" if np.isfinite(rate) else "" for rate in rates]
    ax.bar_label(bars, labels=annotations, padding=3, fontsize=9)
    ax.set_xticks(x, [f"{label}\nn={item[0]:,}" for label, item in zip(labels, stats)])
    ax.axhline(overall, color="#59636d", linestyle="--", linewidth=1, label=f"Overall {overall:.1%}")
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylabel("Prediction error rate")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)


def plot_gaps(ax, labels, distributions) -> None:
    observed = [(i, values) for i, values in enumerate(distributions) if values.size]
    if observed:
        positions, values = zip(*observed)
        ax.boxplot(values, positions=positions, widths=0.58, patch_artist=True,
                   manage_ticks=False, boxprops={"facecolor": "#cce5ec"},
                   medianprops={"color": BLUE, "linewidth": 1.8},
                   flierprops={"markersize": 2, "alpha": 0.25})
    ax.set_xticks(range(len(labels)), [
        f"{label}\nn={values.size:,}" for label, values in zip(labels, distributions)
    ])
    ax.set_ylabel("Raw activation gap")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)


def analyze(output_dir: Path, *, log_path: Path | None = None) -> None:
    for name in OUTPUTS:
        if (output_dir / name).exists():
            raise FileExistsError(f"{output_dir / name} already exists. Choose a fresh run directory.")
    if log_path is None:
        logs = sorted(path for path in output_dir.glob("*_rule_competition.csv") if path.is_file())
        if len(logs) != 1:
            raise ValueError(f"Expected one *_rule_competition.csv in {output_dir}, found {len(logs)}.")
        log_path = logs[0]
    data = read_log(log_path)
    errors, gaps, a1 = data["error"], data["gap"], data["a1"]
    rules, disagreement, tied = data["rules"], data["disagree"], data["tied"]
    defined = np.isfinite(gaps)
    _, _, overall = rate_stats(errors)
    eligible_gaps, eligible_errors = gaps[defined], errors[defined]
    _, _, eligible_error_rate = rate_stats(eligible_errors)
    print(f"Observations: {errors.size:,} | defined gaps: {defined.sum():,} | overall error: {overall:.2%}")

    groups = quantile_groups(eligible_gaps)
    gap_labels = interval_labels(groups)
    gap_rates = [rate_stats(eligible_errors[group.mask]) for group in groups]
    write_table(output_dir / "gap_error_summary.csv",
                ("group", "gap_lower", "gap_upper", "lower_inclusive", *RATE_FIELDS,
                 "overall_error_rate", "defined_gap_error_rate"),
                [(i, *group.bounds(), *stats, overall, eligible_error_rate)
                 for i, (group, stats) in enumerate(zip(groups, gap_rates), start=1)])

    fig, ax = plt.subplots(figsize=(8.0, 4.3), layout="constrained")
    plot_rates(ax, gap_labels, gap_rates, overall)
    ax.set_title("Prediction error by activation-gap group")
    ax.set_xlabel("Raw activation gap, grouped by quartile cut points")
    ax.legend(frameon=False, loc="upper right")
    save_figure(fig, output_dir / "gap_vs_error.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.3), layout="constrained")
    plot_gaps(ax, ["Correct", "Incorrect"],
              [eligible_gaps[eligible_errors == outcome] for outcome in (0, 1)])
    ax.set_title("Activation gaps for correct and incorrect predictions")
    save_figure(fig, output_dir / "gap_distribution.png")

    agreement = defined & (disagreement == 0)
    conflict = defined & (disagreement == 1)
    tied_preferences = defined & tied
    other_undefined = defined & ~tied & ~np.isfinite(disagreement)
    categories = [
        ("agree", agreement), ("disagree", conflict),
        ("excluded_tied_preferred_class", tied_preferences),
        ("excluded_missing_gap", ~defined),
        ("excluded_other_undefined", other_undefined),
    ]
    write_table(output_dir / "rule_agreement_summary.csv",
                ("comparison_group", *RATE_FIELDS, *GAP_FIELDS),
                [(label, *rate_stats(errors[mask]), *gap_stats(gaps[mask]))
                 for label, mask in categories])
    excluded = int((~(agreement | conflict)).sum())
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), layout="constrained")
    fig.suptitle(f"Top-two rule preferences · {excluded:,} observations excluded")
    plot_rates(axes[0], ["Agree", "Disagree"],
               [rate_stats(errors[mask]) for mask in (agreement, conflict)], overall)
    axes[0].legend(frameon=False, loc="upper right")
    plot_gaps(axes[1], ["Agree", "Disagree"], [gaps[mask] for mask in (agreement, conflict)])
    save_figure(fig, output_dir / "rule_agreement_error.png")

    a1_groups = quantile_groups(a1[defined])
    strata = []
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), layout="constrained", sharey=True)
    fig.suptitle("Prediction error by gap within strongest-activation groups")
    for stratum, (a1_group, label, ax) in enumerate(
        zip(a1_groups, interval_labels(a1_groups), axes.flat), start=1,
    ):
        local_gaps = eligible_gaps[a1_group.mask]
        local_errors = eligible_errors[a1_group.mask]
        local_groups = quantile_groups(local_gaps)
        local_rates = [rate_stats(local_errors[group.mask]) for group in local_groups]
        local_error_rate = rate_stats(local_errors)[2]
        for group_id, (group, stats) in enumerate(zip(local_groups, local_rates), start=1):
            strata.append((stratum, *a1_group.bounds(), group_id, *group.bounds(), *stats,
                           local_error_rate))
        ax.set_title(f"a1 {label}")
        plot_rates(ax, [str(i) for i in range(1, len(local_groups) + 1)],
                   local_rates, overall, ORANGE)
        ax.set_xlabel("Gap group, smallest to largest")
        if stratum == 1:
            ax.legend(frameon=False, loc="upper right")
    for ax in list(axes.flat)[len(a1_groups):]:
        ax.set_axis_off()
    write_table(output_dir / "gap_by_a1_summary.csv",
                ("a1_group", "a1_lower", "a1_upper", "a1_lower_inclusive",
                 "gap_group", "gap_lower", "gap_upper", "gap_lower_inclusive",
                 *RATE_FIELDS, "a1_group_error_rate"), strata)
    save_figure(fig, output_dir / "gap_vs_a1.png")

    rule_counts = np.unique(rules)
    count_masks = [rules == count for count in rule_counts]
    count_rates = [rate_stats(errors[mask]) for mask in count_masks]
    count_gaps = [gaps[mask & defined] for mask in count_masks]
    write_table(output_dir / "rule_count_summary.csv",
                ("n_rules_before_prediction", *RATE_FIELDS, *GAP_FIELDS),
                [(int(count), *stats, *gap_stats(distribution))
                 for count, stats, distribution in zip(rule_counts, count_rates, count_gaps)])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), layout="constrained")
    fig.suptitle("Gap and prediction error by number of existing rules")
    labels = [str(count) for count in rule_counts]
    plot_rates(axes[0], labels, count_rates, overall)
    axes[0].set_ylim(top=max(1.08, max(rate for _, _, rate in count_rates) + 0.16))
    axes[0].legend(frameon=False, loc="upper right")
    plot_gaps(axes[1], labels, count_gaps)
    for ax in axes:
        ax.set_xlabel("Rules before prediction")
    save_figure(fig, output_dir / "gap_vs_n_rules.png")

    for label, (n, incorrect, rate) in zip(gap_labels, gap_rates):
        print(f"Gap {label}: {incorrect:,}/{n:,} errors ({rate:.2%})")
    for label, mask in categories:
        n, incorrect, rate = rate_stats(errors[mask])
        print(f"{label}: {incorrect:,}/{n:,} errors" + (f" ({rate:.2%})" if n else ""))
    print(f"Tables and figures: {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    try:
        analyze(args.output_dir)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
