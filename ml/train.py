"""ml/train.py — Canonical TF-IDF + LinearSVC training entrypoint (ML-10.09).

Delegates full training to `src/train.py` and supports deterministic `--dry-run` /
`--verify-only` validation against committed splits and model card metadata.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Fake News Detection Dual TF-IDF + LinearSVC models."
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=ROOT / "data" / "splits",
        help="Directory containing train.csv, val.csv, and test.csv.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="Directory containing raw training CSVs (Fake.csv, True.csv, id_political.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "models",
        help="Output directory for trained model checkpoints.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate split readiness, checkpoint criteria, and config without retraining.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Alias for --dry-run: verify training configuration and splits only.",
    )
    return parser


def verify_training_readiness(splits_dir: Path, seed: int) -> dict[str, object]:
    counts: dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        csv_path = splits_dir / f"{split_name}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing required split file: {csv_path}")
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            raise ValueError(f"Split file is empty: {csv_path}")
        counts[split_name] = len(rows)

    card_path = ROOT / "ml" / "model_card.json"
    if not card_path.is_file():
        raise FileNotFoundError(f"Missing model card: {card_path}")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    selected_checkpoint = card["checkpoint_selection"]["selected_checkpoint"]

    return {
        "status": "verified",
        "seed": seed,
        "split_counts": counts,
        "checkpoint_selection_split": "val",
        "selected_model_version": selected_checkpoint["model_version"],
        "selected_model_sha256": selected_checkpoint["model_sha256"],
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run or args.verify_only:
        summary = verify_training_readiness(args.splits_dir, args.seed)
        print(json.dumps(summary, indent=2))
        return 0

    import train as src_train  # noqa: E402

    args.output_dir.mkdir(parents=True, exist_ok=True)
    src_train.train_english(str(args.data_dir), str(args.output_dir), args.seed)
    src_train.train_indonesian(str(args.data_dir), str(args.output_dir), args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
