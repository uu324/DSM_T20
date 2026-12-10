"""Run T20 phases 1 and 2 using the unchanged professor baselines."""

import argparse
from pathlib import Path

from .t20_collection import collect
from .t20_config import LENGTHS, PHASE_SEED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=list(LENGTHS), default=list(LENGTHS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[PHASE_SEED])
    parser.add_argument("--limit", type=int, help="Shorten streams for a smoke test")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--collect-only", action="store_true")
    stages.add_argument("--analyze-only", action="store_true")
    stages.add_argument("--source-dir", type=Path, help="Reuse existing baseline observations in a new output directory")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 2:
        parser.error("--limit must allow at least one calibration and one assessment observation")
    if args.seeds != [PHASE_SEED]:
        parser.error("T20 phases 1 and 2 use seed 42 exclusively")
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("Each dataset may be specified once")
    if args.source_dir is not None and args.limit is not None:
        parser.error("--limit only applies when collecting new model observations")
    if not args.analyze_only and args.source_dir is None:
        collect(args.output_dir, args.datasets, args.limit)
    if not args.collect_only:
        from .t20_revised import analyze_revised
        analyze_revised(args.source_dir or args.output_dir, args.output_dir, args.datasets)
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
