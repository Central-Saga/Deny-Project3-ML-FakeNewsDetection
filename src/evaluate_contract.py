"""evaluate_contract.py — Evaluasi menyeluruh model ekspor ml-contract/model.onnx.

Menghitung:
  - Metrik kualitas utama & per-kelas (accuracy, macro_f1, weighted_f1, precision/recall/f1 per kelas,
    ROC-AUC, Brier score, ECE)
  - Confusion matrix dengan urutan label persis sama dengan ml-contract/labels.txt ([FAKE, REAL])
  - Profil selective prediction / abstain (coverage, abstain_rate, selective_risk, confident_accuracy)
  - Perbandingan baseline (majority-class DummyClassifier, keyword heuristic, + baseline ISOT historis)
  - Verifikasi terhadap ambang kualitas (thresholds)
  - Menyimpan laporan evaluasi ke reports/evaluation_report.json

Penggunaan:
  python src/evaluate_contract.py
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from build_ml_contract import run_inference, vectorize_english  # noqa: E402

# Ambang evaluasi audit standar untuk klasifikasi biner teks (Fake News Detection)
DEFAULT_THRESHOLDS = {
    "min_accuracy": 0.85,
    "min_macro_f1": 0.85,
    "min_per_class_f1": 0.80,
    "min_roc_auc": 0.90,
    "max_brier_score": 0.15,
    "min_coverage": 0.80,
    "max_abstain_rate": 0.20,
    "max_selective_risk": 0.05,
    "min_margin_over_majority_f1": 0.30,
}

SENSATIONAL_KEYWORDS = (
    "shocking",
    "bombshell",
    "exposed",
    "secret",
    "alien",
    "microchip",
    "miracle",
    "hoax",
    "conspiracy",
    "banned",
)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def load_contract(contract_dir: Path) -> tuple[dict[str, Any], list[str], dict[str, Any], ort.InferenceSession]:
    manifest = json.loads((contract_dir / "model_manifest.json").read_text(encoding="utf-8"))
    labels = [
        line.strip()
        for line in (contract_dir / manifest["labels_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    vec_path = contract_dir / manifest["preprocessing"]["vectorizer_path"]
    with gzip.open(vec_path, "rt", encoding="utf-8") as f:
        vec_cfg = json.load(f)
    session = ort.InferenceSession(
        str(contract_dir / manifest["model_path"]),
        providers=["CPUExecutionProvider"],
    )
    return manifest, labels, vec_cfg, session


def load_test_split(test_path: Path) -> list[dict[str, Any]]:
    rows = []
    with test_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ml-contract/model.onnx on test split.")
    parser.add_argument("--contract-dir", default=str(ROOT / "ml-contract"))
    parser.add_argument("--test-file", default=str(ROOT / "data" / "contract_test_set.jsonl"))
    parser.add_argument("--out-file", default=str(ROOT / "reports" / "evaluation_report.json"))
    args = parser.parse_args()

    contract_dir = Path(args.contract_dir)
    test_path = Path(args.test_file)
    out_path = Path(args.out_file)

    manifest, labels, vec_cfg, session = load_contract(contract_dir)
    test_rows = load_test_split(test_path)
    confidence_threshold = float(manifest["abstain"]["confidence_threshold"])

    y_true_list: list[int] = []
    probs_list: list[list[float]] = []
    keyword_preds: list[int] = []

    for row in test_rows:
        text = row["text"]
        y_true_list.append(int(row["label"]))

        word_vec, char_vec = vectorize_english(text, vec_cfg)
        probs = run_inference(session, word_vec, char_vec)[0]
        if not np.all(np.isfinite(probs)):
            raise RuntimeError(f"Non-finite output on test id={row['id']}: {probs}")
        probs_list.append([float(probs[0]), float(probs[1])])

        lowered = text.lower()
        keyword_preds.append(0 if any(k in lowered for k in SENSATIONAL_KEYWORDS) else 1)

    y_true = np.asarray(y_true_list, dtype=np.int64)
    probs_arr = np.asarray(probs_list, dtype=np.float64)
    y_pred = np.argmax(probs_arr, axis=1)
    confidences = np.max(probs_arr, axis=1)

    label_indices = list(range(len(labels)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", labels=label_indices, zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", labels=label_indices, zero_division=0))
    prec, rec, f1_per_class, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_indices).tolist()
    roc_auc = float(roc_auc_score(y_true, probs_arr[:, 1]))
    brier = float(brier_score_loss(y_true, probs_arr[:, 1]))
    ece = compute_ece(y_true, probs_arr)

    # Selective prediction / abstain profile
    confident_mask = confidences >= confidence_threshold
    coverage = float(np.mean(confident_mask))
    abstain_rate = float(1.0 - coverage)
    if np.any(confident_mask):
        conf_acc = float(accuracy_score(y_true[confident_mask], y_pred[confident_mask]))
        conf_macro_f1 = float(
            f1_score(
                y_true[confident_mask],
                y_pred[confident_mask],
                average="macro",
                labels=label_indices,
                zero_division=0,
            )
        )
        selective_risk = float(1.0 - conf_acc)
        conf_cm = confusion_matrix(
            y_true[confident_mask], y_pred[confident_mask], labels=label_indices
        ).tolist()
    else:
        conf_acc = 0.0
        conf_macro_f1 = 0.0
        selective_risk = 1.0
        conf_cm = [[0, 0], [0, 0]]

    # Baselines
    majority_class = int(np.bincount(y_true).argmax())
    y_majority = np.full_like(y_true, majority_class)
    maj_acc = float(accuracy_score(y_true, y_majority))
    maj_macro_f1 = float(f1_score(y_true, y_majority, average="macro", labels=label_indices, zero_division=0))

    y_kw = np.asarray(keyword_preds, dtype=np.int64)
    kw_acc = float(accuracy_score(y_true, y_kw))
    kw_macro_f1 = float(f1_score(y_true, y_kw, average="macro", labels=label_indices, zero_division=0))

    per_class_metrics = {
        labels[i]: {
            "class_id": i,
            "precision": round(float(prec[i]), 6),
            "recall": round(float(rec[i]), 6),
            "f1": round(float(f1_per_class[i]), 6),
            "support": int(supp[i]),
        }
        for i in label_indices
    }

    checks = {
        "accuracy_pass": acc >= DEFAULT_THRESHOLDS["min_accuracy"],
        "macro_f1_pass": macro_f1 >= DEFAULT_THRESHOLDS["min_macro_f1"],
        "per_class_f1_pass": all(
            float(f1_per_class[i]) >= DEFAULT_THRESHOLDS["min_per_class_f1"] for i in label_indices
        ),
        "roc_auc_pass": roc_auc >= DEFAULT_THRESHOLDS["min_roc_auc"],
        "brier_score_pass": brier <= DEFAULT_THRESHOLDS["max_brier_score"],
        "coverage_pass": coverage >= DEFAULT_THRESHOLDS["min_coverage"],
        "abstain_rate_pass": abstain_rate <= DEFAULT_THRESHOLDS["max_abstain_rate"],
        "selective_risk_pass": selective_risk <= DEFAULT_THRESHOLDS["max_selective_risk"],
        "beats_majority_baseline": (macro_f1 - maj_macro_f1) >= DEFAULT_THRESHOLDS["min_margin_over_majority_f1"],
        "beats_keyword_baseline": macro_f1 >= kw_macro_f1,
    }
    all_thresholds_passed = all(checks.values())

    report = {
        "schema_version": manifest["schema_version"],
        "model_name": manifest["model_name"],
        "model_version": manifest["model_version"],
        "model_path": f"ml-contract/{manifest['model_path']}",
        "model_sha256": manifest["model_sha256"],
        "labels": labels,
        "test_split": {
            "path": str(test_path.relative_to(ROOT)).replace("\\", "/"),
            "num_samples": len(test_rows),
            "class_counts": {labels[i]: int(np.sum(y_true == i)) for i in label_indices},
        },
        "metrics": {
            "accuracy": round(acc, 6),
            "macro_f1": round(macro_f1, 6),
            "weighted_f1": round(weighted_f1, 6),
            "roc_auc": round(roc_auc, 6),
            "brier_score": round(brier, 6),
            "ece": round(ece, 6),
            "per_class": per_class_metrics,
        },
        "confusion_matrix": {
            "labels": labels,
            "matrix": cm,
        },
        "selective_prediction": {
            "confidence_threshold": confidence_threshold,
            "margin_threshold": float(manifest["abstain"]["margin_threshold"]),
            "confident_count": int(np.sum(confident_mask)),
            "abstain_count": int(np.sum(~confident_mask)),
            "coverage": round(coverage, 6),
            "abstain_rate": round(abstain_rate, 6),
            "selective_risk": round(selective_risk, 6),
            "confident_accuracy": round(conf_acc, 6),
            "confident_macro_f1": round(conf_macro_f1, 6),
            "confident_confusion_matrix": {
                "labels": labels,
                "matrix": conf_cm,
            },
        },
        "baselines": {
            "majority_class": {
                "predicted_class": labels[majority_class],
                "accuracy": round(maj_acc, 6),
                "macro_f1": round(maj_macro_f1, 6),
            },
            "keyword_heuristic": {
                "accuracy": round(kw_acc, 6),
                "macro_f1": round(kw_macro_f1, 6),
            },
            "isot_full_split_reference": {
                "test_samples": 8980,
                "multinomial_nb_accuracy": 0.9349,
                "multinomial_nb_f1": 0.9311,
                "logistic_regression_accuracy": 0.9794,
                "logistic_regression_f1": 0.9784,
                "linear_svc_onnx_confident_accuracy": 0.9892,
                "linear_svc_onnx_confident_f1": 0.9889,
                "linear_svc_onnx_coverage": 0.8842,
                "linear_svc_onnx_abstain_rate": 0.1158,
                "linear_svc_onnx_selective_risk": 0.0108,
                "linear_svc_onnx_confusion_matrix": {
                    "labels": labels,
                    "matrix": [[4320, 52], [41, 4127]],
                },
            },
        },
        "thresholds": DEFAULT_THRESHOLDS,
        "threshold_checks": checks,
        "all_thresholds_passed": all_thresholds_passed,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print("=== Evaluation Report (ml-contract/model.onnx) ===")
    print(f"  Samples          : {len(test_rows)} ({report['test_split']['class_counts']})")
    print(f"  Accuracy         : {acc:.4f} (threshold >= {DEFAULT_THRESHOLDS['min_accuracy']})")
    print(f"  Macro F1         : {macro_f1:.4f} (threshold >= {DEFAULT_THRESHOLDS['min_macro_f1']})")
    print(f"  Per-class F1     : FAKE={f1_per_class[0]:.4f}, REAL={f1_per_class[1]:.4f} (threshold >= {DEFAULT_THRESHOLDS['min_per_class_f1']})")
    print(f"  ROC-AUC          : {roc_auc:.4f} (threshold >= {DEFAULT_THRESHOLDS['min_roc_auc']})")
    print(f"  Brier / ECE      : brier={brier:.4f} (<= {DEFAULT_THRESHOLDS['max_brier_score']}), ece={ece:.4f}")
    print(f"  Confusion Matrix : {labels} -> {cm}")
    print(f"  Selective Pred   : coverage={coverage:.4f}, abstain_rate={abstain_rate:.4f}, selective_risk={selective_risk:.4f}")
    print(f"  Baselines        : majority_f1={maj_macro_f1:.4f}, keyword_f1={kw_macro_f1:.4f}")
    print(f"  All Thresholds   : {'PASS' if all_thresholds_passed else 'FAIL'}")
    print(f"  Report written   : {out_path}")

    if not all_thresholds_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
