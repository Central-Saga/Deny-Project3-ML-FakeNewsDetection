"""ml/prepare.py — Canonical dataset preparation & anti-leakage split entrypoint (ML-10.09).

Delegates to `src/build_splits.py` to build or verify deterministic train/val/test
splits (`data/splits/train.csv`, `val.csv`, `test.csv`, `split_summary.json`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import build_splits  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and verify deterministic anti-leakage train/val/test splits."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "contract_test_set.jsonl",
        help="Path to source contract evaluation snapshot JSONL.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "splits",
        help="Target directory for train.csv, val.csv, test.csv, and split_summary.json.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=build_splits.RANDOM_SEED,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing split files without overwriting production artifacts.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.is_file():
        print(f"[prepare] Missing input snapshot: {args.input}", file=sys.stderr)
        return 1

    forwarded: list[str] = ["--out-dir", str(args.output_dir)]
    if args.verify_only:
        forwarded.append("--check")

    old_argv = sys.argv
    try:
        sys.argv = ["build_splits.py", *forwarded]
        rc = build_splits.main()
        return 0 if rc is None else int(rc)
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    raise SystemExit(main())
