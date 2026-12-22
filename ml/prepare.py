"""ml/prepare.py — Canonical dataset preparation & anti-leakage split entrypoint (ML-10.09, ML-04.10).

Delegates to `src/build_splits.py` to build or verify deterministic train/val/test
splits (`data/splits/train.csv`, `val.csv`, `test.csv`, `split_summary.json`), and
supports `--check-split` to verify zero cross-split leakage and exact `test_digest`
parity against `ml/model_card.json`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import build_splits  # noqa: E402

REQUIRED_SPLIT_COLUMNS = ("id", "label", "sha256", "group")
SPLIT_NAMES = ("train", "val", "test")


def compute_test_digest(test_csv_path: Path) -> str:
    """Compute canonical SHA-256 of newline-joined lexicographically sorted test IDs."""
    if not test_csv_path.is_file():
        raise FileNotFoundError(f"Missing test split file: {test_csv_path}")
    with test_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "id" not in reader.fieldnames:
            raise ValueError(f"Missing required 'id' column in {test_csv_path}")
        ids = sorted(str(row["id"]).strip() for row in reader)
    if not ids:
        raise ValueError(f"Test split is empty: {test_csv_path}")
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def check_splits_and_digest(
    splits_dir: Path,
    model_card_path: Path,
) -> dict[str, Any]:
    """Verify split columns, zero id/sha256/group leakage, and exact test_digest match."""
    rows_by_split: dict[str, list[dict[str, str]]] = {}
    sets_by_col: dict[str, dict[str, set[str]]] = {
        col: {} for col in ("id", "sha256", "group")
    }

    for split_name in SPLIT_NAMES:
        csv_path = splits_dir / f"{split_name}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing split file: {csv_path}")
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            missing_cols = [c for c in REQUIRED_SPLIT_COLUMNS if c not in fieldnames]
            if missing_cols:
                raise ValueError(
                    f"Split {csv_path} missing required columns: {missing_cols}"
                )
            rows = list(reader)
        if not rows:
            raise ValueError(f"Split file has 0 rows: {csv_path}")
        rows_by_split[split_name] = rows

        for col in ("id", "sha256", "group"):
            values = [str(r[col]).strip() for r in rows]
            if any(not v for v in values):
                raise ValueError(f"Split {csv_path} contains empty value in column '{col}'")
            if col in ("id", "sha256") and len(values) != len(set(values)):
                raise ValueError(f"Split {csv_path} contains duplicate '{col}' values")
            sets_by_col[col][split_name] = set(values)

    overlaps: dict[str, int] = {}
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for col in ("id", "sha256", "group"):
        total_overlap = 0
        for a, b in pairs:
            inter = sets_by_col[col][a] & sets_by_col[col][b]
            total_overlap += len(inter)
        overlaps[col] = total_overlap
        if total_overlap > 0:
            raise ValueError(
                f"Cross-split leakage detected in column '{col}': {total_overlap} overlapping values"
            )

    computed_digest = compute_test_digest(splits_dir / "test.csv")

    if not model_card_path.is_file():
        raise FileNotFoundError(f"Missing model card: {model_card_path}")
    model_card = json.loads(model_card_path.read_text(encoding="utf-8"))
    card_digest = model_card.get("test_digest")
    if not isinstance(card_digest, str) or not card_digest.strip():
        raise ValueError(
            f"model_card.json missing non-empty top-level 'test_digest' (got {card_digest!r})"
        )
    if card_digest != computed_digest:
        raise ValueError(
            f"test_digest mismatch: computed={computed_digest} vs model_card={card_digest}"
        )

    return {
        "counts": {name: len(rows) for name, rows in rows_by_split.items()},
        "overlaps": overlaps,
        "computed_test_digest": computed_digest,
        "model_card_test_digest": card_digest,
        "match": True,
    }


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
        "--model-card",
        type=Path,
        default=ROOT / "ml" / "model_card.json",
        help="Path to model_card.json used by --check-split.",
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
    parser.add_argument(
        "--check-split",
        action="store_true",
        help="Verify zero id/sha256/group leakage across splits and test_digest match in model_card.json.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.check_split:
        try:
            result = check_splits_and_digest(args.output_dir, args.model_card)
        except Exception as exc:  # noqa: BLE001
            print(f"[prepare --check-split] FAILED: {exc}", file=sys.stderr)
            return 1
        counts = result["counts"]
        overlaps = result["overlaps"]
        print(
            f"SPLITS train={counts['train']} val={counts['val']} test={counts['test']} "
            f"OVERLAP_ID={overlaps['id']} OVERLAP_SHA256={overlaps['sha256']} OVERLAP_GROUP={overlaps['group']}"
        )
        print(f"computed_test_digest={result['computed_test_digest']}")
        print(f"model_card_test_digest={result['model_card_test_digest']}")
        print(f"MATCH={result['match']}")
        return 0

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
