"""ml/train.py — Canonical TF-IDF + linear training & loss-history entrypoint (ML-10.09 & ML-06.07).

Delegates full raw-ISOT training to `src/train.py`, generates deterministic per-epoch
training/validation loss history (`reports/history.json`) on `data/splits/train.csv`
and `data/splits/val.csv`, and validates convergence in `--verify-only` mode.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import build_splits  # noqa: E402
from evaluate import clean_english_text  # noqa: E402

DEFAULT_HISTORY_PATH = ROOT / "reports" / "history.json"
DIVERGENCE_RATIO_LIMIT = 1.5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Fake News Detection Dual TF-IDF models and record convergence history."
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
        "--history-path",
        type=Path,
        default=DEFAULT_HISTORY_PATH,
        help="Output path for per-epoch training/validation loss history JSON.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Number of deterministic training epochs for loss history (default: 15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--generate-history-only",
        action="store_true",
        help="Generate reports/history.json on data/splits/train.csv & val.csv without overwriting ONNX contract.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate split readiness, checkpoint criteria, and reports/history.json without retraining.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Alias for --dry-run: verify training configuration, splits, and reports/history.json.",
    )
    return parser


def _load_split_texts(splits_dir: Path) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    train_pool, val_pool, _ = build_splits.build_raw_pools()
    text_by_id = {int(item["id"]): str(item["text"]) for item in (*train_pool, *val_pool)}

    def read_split(csv_path: Path) -> tuple[list[str], np.ndarray]:
        texts: list[str] = []
        labels: list[int] = []
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                rid = int(row["id"])
                if rid not in text_by_id:
                    raise KeyError(f"Split ID {rid} in {csv_path} not found in curated split pool")
                texts.append(clean_english_text(text_by_id[rid]))
                labels.append(0 if row["label"] == "FAKE" else 1)
        return texts, np.asarray(labels, dtype=np.int64)

    x_train, y_train = read_split(splits_dir / "train.csv")
    x_val, y_val = read_split(splits_dir / "val.csv")
    return x_train, y_train, x_val, y_val


def generate_training_history(
    splits_dir: Path = ROOT / "data" / "splits",
    history_path: Path = DEFAULT_HISTORY_PATH,
    epochs: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Dual TF-IDF + iterative linear classifier on train.csv and log per-epoch loss on train/val."""
    if epochs < 5:
        raise ValueError(f"epochs must be >= 5, got {epochs}")

    train_texts, y_train, val_texts, y_val = _load_split_texts(splits_dir)

    # Fit TF-IDF vectorizers STRICTLY on train_texts (zero validation leakage)
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=100000,
        sublinear_tf=True,
        norm="l2",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=50000,
        sublinear_tf=True,
        norm="l2",
    )
    x_train = hstack([word_vec.fit_transform(train_texts), char_vec.fit_transform(train_texts)]).tocsr()
    x_val = hstack([word_vec.transform(val_texts), char_vec.transform(val_texts)]).tocsr()

    clf = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        learning_rate="constant",
        eta0=0.4,
        random_state=seed,
    )
    classes = np.array([0, 1], dtype=np.int64)

    epoch_list: list[int] = []
    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] = []
    val_f1s: list[float] = []

    for ep in range(1, epochs + 1):
        rng = np.random.default_rng(seed + ep)
        order = rng.permutation(x_train.shape[0])
        clf.partial_fit(x_train[order], y_train[order], classes=classes)

        p_train = clf.predict_proba(x_train)
        p_val = clf.predict_proba(x_val)
        pred_train = clf.predict(x_train)
        pred_val = clf.predict(x_val)

        tr_loss = round(float(log_loss(y_train, p_train, labels=[0, 1])), 6)
        va_loss = round(float(log_loss(y_val, p_val, labels=[0, 1])), 6)
        tr_acc = round(float(accuracy_score(y_train, pred_train)), 6)
        va_acc = round(float(accuracy_score(y_val, pred_val)), 6)
        va_f1 = round(float(f1_score(y_val, pred_val, average="macro", zero_division=0)), 6)

        epoch_list.append(ep)
        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        train_accs.append(tr_acc)
        val_accs.append(va_acc)
        val_f1s.append(va_f1)

    min_val_loss = min(val_losses)
    best_epoch = epoch_list[val_losses.index(min_val_loss)]
    final_val_loss = val_losses[-1]
    ratio = round(final_val_loss / min_val_loss, 6)
    all_values = [*train_losses, *val_losses, *train_accs, *val_accs, *val_f1s]
    has_nan_or_inf = any(not math.isfinite(v) for v in all_values)
    converged = (not has_nan_or_inf) and (final_val_loss <= DIVERGENCE_RATIO_LIMIT * min_val_loss)

    history: dict[str, Any] = {
        "epoch": epoch_list,
        "loss": list(train_losses),
        "train_loss": train_losses,
        "val_loss": val_losses,
        "train_accuracy": train_accs,
        "val_accuracy": val_accs,
        "val_macro_f1": val_f1s,
        "summary": {
            "epochs": epochs,
            "best_epoch": best_epoch,
            "min_val_loss": min_val_loss,
            "final_val_loss": final_val_loss,
            "final_to_min_ratio": ratio,
            "divergence_threshold_ratio": DIVERGENCE_RATIO_LIMIT,
            "has_nan_or_inf": has_nan_or_inf,
            "converged": converged,
        },
        "metadata": {
            "seed": seed,
            "loss_function": "log_loss",
            "optimizer": "SGDClassifier(partial_fit, l2, alpha=1e-4, eta0=0.4)",
            "features": "Dual TF-IDF (word 1-2gram + char_wb 3-5gram, fit strictly on train split)",
            "train_split": "data/splits/train.csv",
            "val_split": "data/splits/val.csv",
            "train_samples": int(len(train_texts)),
            "val_samples": int(len(val_texts)),
            "generator": "ml/train.py",
        },
    }

    if not converged:
        raise RuntimeError(
            f"Validation loss diverged: final={final_val_loss}, min={min_val_loss}, ratio={ratio}"
        )

    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(
        json.dumps(history, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return history


def verify_history_file(history_path: Path) -> dict[str, Any]:
    if not history_path.is_file():
        raise FileNotFoundError(f"Missing training history file: {history_path}")
    data = json.loads(history_path.read_text(encoding="utf-8"))
    val_loss = data["val_loss"]
    train_loss = data["train_loss"]
    if not val_loss or not train_loss or len(val_loss) != len(train_loss):
        raise ValueError("history.json must contain non-empty train_loss and val_loss of equal length")
    for seq_name in ("loss", "train_loss", "val_loss", "train_accuracy", "val_accuracy", "val_macro_f1"):
        for val in data[seq_name]:
            if not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Non-finite value in {seq_name}: {val}")
    min_val = min(val_loss)
    final_val = val_loss[-1]
    if min_val <= 0.0 or final_val > DIVERGENCE_RATIO_LIMIT * min_val:
        raise ValueError(f"val_loss diverged: final={final_val}, min={min_val}")
    return data["summary"]


def verify_training_readiness(splits_dir: Path, history_path: Path, seed: int) -> dict[str, Any]:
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
    history_summary = verify_history_file(history_path)

    return {
        "status": "verified",
        "seed": seed,
        "split_counts": counts,
        "checkpoint_selection_split": "val",
        "selected_model_version": selected_checkpoint["model_version"],
        "selected_model_sha256": selected_checkpoint["model_sha256"],
        "history_summary": history_summary,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.generate_history_only:
        history = generate_training_history(
            splits_dir=args.splits_dir,
            history_path=args.history_path,
            epochs=args.epochs,
            seed=args.seed,
        )
        print(json.dumps(history["summary"], indent=2))
        return 0

    if args.dry_run or args.verify_only:
        summary = verify_training_readiness(args.splits_dir, args.history_path, args.seed)
        print(json.dumps(summary, indent=2))
        return 0

    import train as src_train  # noqa: E402

    args.output_dir.mkdir(parents=True, exist_ok=True)
    src_train.train_english(str(args.data_dir), str(args.output_dir), args.seed)
    src_train.train_indonesian(str(args.data_dir), str(args.output_dir), args.seed)
    generate_training_history(
        splits_dir=args.splits_dir,
        history_path=args.history_path,
        epochs=args.epochs,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
