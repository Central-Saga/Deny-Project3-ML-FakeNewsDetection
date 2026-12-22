"""ml/evaluate.py — Canonical model evaluation entrypoint (ML-10.09 & Issue #65).

Delegates evaluation of `ml-contract/model.onnx` against the contract test split
to `src/evaluate_contract.py` and validates primary metrics, baselines, and thresholds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import evaluate_contract  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate exported ONNX model against contract test split and thresholds."
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=ROOT / "data" / "splits",
        help="Directory containing split metadata CSVs.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=ROOT / "ml-contract" / "model.onnx",
        help="Path to exported ONNX model.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=ROOT / "reports" / "evaluation_report.json",
        help="Path to evaluation report JSON.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing evaluation report, predictions CSV, and thresholds without overwriting.",
    )
    return parser


def verify_existing_report(splits_dir: Path, model_path: Path, report_path: Path) -> int:
    for required in (splits_dir / "test.csv", model_path, report_path, ROOT / "reports" / "test_predictions.csv"):
        if not required.is_file():
            print(f"[evaluate] Missing required artifact: {required}", file=sys.stderr)
            return 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report.get("all_thresholds_passed", False):
        print("[evaluate] Evaluation thresholds did not pass.", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "status": "verified",
                "accuracy": report["metrics"]["accuracy"],
                "macro_f1": report["metrics"]["macro_f1"],
                "roc_auc": report["metrics"]["roc_auc"],
                "brier_score": report["metrics"]["brier_score"],
                "all_thresholds_passed": report["all_thresholds_passed"],
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify_only:
        return verify_existing_report(args.splits_dir, args.model_path, args.report_path)

    old_argv = sys.argv
    try:
        sys.argv = ["evaluate_contract.py"]
        rc = evaluate_contract.main()
        return 0 if rc is None else int(rc)
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    raise SystemExit(main())
