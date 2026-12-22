"""ml/evaluate.py — Standalone lightweight ONNX evaluation runner (ML-10.07 & Issue #65).

Requires ONLY Python standard library + numpy + onnxruntime (ml/requirements-eval.txt).
Zero dependencies on pandas, scikit-learn, scipy, TensorFlow, or PyTorch.

Usage:
  python -m ml.evaluate --model ml-contract/model.onnx --split test --out pred.csv
  python -m ml.evaluate --verify-only
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent

URL_RE = re.compile(r"http\S+|www\S+")
HTML_RE = re.compile(r"<.*?>")
REUTERS_RE = re.compile(r"\breuters\b")
NUM_RE = re.compile(r"\d+")
WHITESPACE_RE = re.compile(r"\s+")
WORD_TOKEN_RE = re.compile(r"[\w]{2,}")
PUNCTUATION_TABLE = str.maketrans("", "", "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


def clean_english_text(text: str) -> str:
    s = text.lower()
    s = URL_RE.sub(" ", s)
    s = HTML_RE.sub(" ", s)
    s = REUTERS_RE.sub(" ", s)
    s = NUM_RE.sub(" ", s)
    s = s.translate(PUNCTUATION_TABLE)
    return WHITESPACE_RE.sub(" ", s).strip()


def english_word_counts(text: str, stop_words: set[str]) -> Counter[str]:
    tokens = [tok for tok in WORD_TOKEN_RE.findall(text) if tok not in stop_words]
    counts: Counter[str] = Counter(tokens)
    for i in range(len(tokens) - 1):
        counts[f"{tokens[i]} {tokens[i + 1]}"] += 1
    return counts


def english_char_wb_counts(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    if not text:
        return counts
    for word in text.split(" "):
        if not word:
            continue
        padded = f" {word} "
        length = len(padded)
        for n in (3, 4, 5):
            if length < n:
                counts[padded] += 1
                break
            for offset in range(0, length - n + 1):
                counts[padded[offset : offset + n]] += 1
    return counts


def create_tfidf_vector(
    counts: Counter[str],
    vocabulary: dict[str, int],
    idf: list[float],
    expected_dim: int,
) -> np.ndarray:
    vec = np.zeros(expected_dim, dtype=np.float32)
    for term, tf in counts.items():
        idx = vocabulary.get(term)
        if idx is not None and 0 <= idx < expected_dim:
            vec[idx] = float((1.0 + math.log(tf)) * idf[idx])
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


def vectorize_english(
    text: str,
    cfg: dict[str, Any],
    word_dim: int,
    char_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    cleaned = clean_english_text(text)
    word_stop = set(cfg["word"].get("stop_words", []))
    word_vec = create_tfidf_vector(
        english_word_counts(cleaned, word_stop),
        cfg["word"]["vocabulary"],
        cfg["word"]["idf"],
        word_dim,
    )
    char_vec = create_tfidf_vector(
        english_char_wb_counts(cleaned),
        cfg["char"]["vocabulary"],
        cfg["char"]["idf"],
        char_dim,
    )
    return word_vec.reshape(1, word_dim), char_vec.reshape(1, char_dim)


def _load_text_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    jsonl_candidates = [
        ROOT / "data" / "contract_test_set.jsonl",
        ROOT / "ml-contract" / "golden" / "cases.jsonl",
    ]
    for path in jsonl_candidates:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rid = str(row["id"])
            if "text" in row:
                lookup[rid] = str(row["text"])
            elif isinstance(row.get("input"), dict) and "text" in row["input"]:
                lookup[rid] = str(row["input"]["text"])
    return lookup


def _resolve_split_csv(split_arg: str, splits_dir: Path) -> Path:
    candidate = Path(split_arg)
    if candidate.is_file():
        return candidate
    by_name = splits_dir / f"{split_arg}.csv"
    if by_name.is_file():
        return by_name
    raise FileNotFoundError(f"Split CSV not found for '{split_arg}' (checked {candidate} and {by_name})")


def _compute_metrics(labels: list[str], preds: list[str], class_order: list[str]) -> tuple[float, float]:
    if not labels:
        return 0.0, 0.0
    correct = sum(1 for y, p in zip(labels, preds) if y == p)
    accuracy = correct / len(labels)
    f1s: list[float] = []
    for cls in class_order:
        tp = sum(1 for y, p in zip(labels, preds) if y == cls and p == cls)
        fp = sum(1 for y, p in zip(labels, preds) if y != cls and p == cls)
        fn = sum(1 for y, p in zip(labels, preds) if y == cls and p != cls)
        denom = (2 * tp) + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    return accuracy, macro_f1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate exported ONNX model standalone (stdlib + numpy + onnxruntime)."
    )
    parser.add_argument(
        "--model",
        "--model-path",
        dest="model",
        type=Path,
        default=ROOT / "ml-contract" / "model.onnx",
        help="Path to exported ONNX model (default: ml-contract/model.onnx).",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Split name ('test', 'val', 'train') or direct path to split CSV (default: test).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV path with header id,label,pred,score.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=ROOT / "data" / "splits",
        help="Directory containing split metadata CSVs.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "ml-contract" / "tokenizer" / "vectorizer_en_v13.json.gz",
        help="Path to compressed TF-IDF tokenizer bundle.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "ml-contract" / "model_manifest.json",
        help="Path to model_manifest.json.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=ROOT / "reports" / "evaluation_report.json",
        help="Path to evaluation report JSON (used in --verify-only mode).",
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


def run_evaluation(
    model_path: Path,
    split_arg: str,
    out_path: Path | None,
    splits_dir: Path,
    tokenizer_path: Path,
    manifest_path: Path,
) -> int:
    if not model_path.is_file():
        print(f"[evaluate] Model not found: {model_path}", file=sys.stderr)
        return 1
    if not tokenizer_path.is_file():
        print(f"[evaluate] Tokenizer not found: {tokenizer_path}", file=sys.stderr)
        return 1

    split_csv = _resolve_split_csv(split_arg, splits_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    class_order: list[str] = manifest.get("artifacts", {}).get("labels", {}).get("classes", ["FAKE", "REAL"])

    with gzip.open(tokenizer_path, "rt", encoding="utf-8") as fh:
        tok_cfg = json.load(fh)

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    input_names = [inp.name for inp in inputs]
    word_name = "word_tfidf" if "word_tfidf" in input_names else input_names[0]
    char_name = "char_tfidf" if "char_tfidf" in input_names else input_names[1]
    word_dim = int(inputs[input_names.index(word_name)].shape[-1])
    char_dim = int(inputs[input_names.index(char_name)].shape[-1])
    output_name = session.get_outputs()[0].name

    text_lookup = _load_text_lookup()

    with split_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    predictions_out: list[tuple[str, str, str, str]] = []
    true_labels: list[str] = []
    pred_labels: list[str] = []

    for row in rows:
        rid = str(row["id"]).strip()
        label = str(row["label"]).strip()
        if "text" in row and row["text"]:
            text = row["text"]
        elif "content" in row and row["content"]:
            title = row.get("title", "")
            text = f"{title} {row['content']}".strip()
        elif rid in text_lookup:
            text = text_lookup[rid]
        else:
            raise KeyError(f"Text not found for split row id={rid} in {split_csv}")

        w_vec, c_vec = vectorize_english(text, tok_cfg, word_dim, char_dim)
        probs = np.asarray(
            session.run([output_name], {word_name: w_vec, char_name: c_vec})[0],
            dtype=np.float32,
        )[0]
        p_fake = float(probs[0])
        p_real = float(probs[1])
        if not (math.isfinite(p_fake) and math.isfinite(p_real)):
            raise ValueError(f"Non-finite ONNX output for id={rid}: {probs}")

        pred_idx = 1 if p_real >= p_fake else 0
        pred_label = class_order[pred_idx]
        score = round(p_real, 6)

        true_labels.append(label)
        pred_labels.append(pred_label)
        predictions_out.append((rid, label, pred_label, f"{score:.6f}"))

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(["id", "label", "pred", "score"])
            writer.writerows(predictions_out)

    accuracy, macro_f1 = _compute_metrics(true_labels, pred_labels, class_order)
    print(
        json.dumps(
            {
                "status": "ok",
                "split": str(split_csv),
                "num_samples": len(predictions_out),
                "accuracy": round(accuracy, 6),
                "macro_f1": round(macro_f1, 6),
                "out": str(out_path) if out_path is not None else "stdout_only",
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify_only:
        return verify_existing_report(args.splits_dir, args.model, args.report_path)
    return run_evaluation(
        model_path=args.model,
        split_arg=args.split,
        out_path=args.out,
        splits_dir=args.splits_dir,
        tokenizer_path=args.tokenizer,
        manifest_path=args.manifest,
    )


if __name__ == "__main__":
    raise SystemExit(main())
