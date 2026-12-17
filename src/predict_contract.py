"""predict_contract.py — Batch inference menggunakan ml-contract/model.onnx -> CSV prediksi.

Menghasilkan reports/test_predictions.csv dengan cakupan 100% ID test, 0 NaN/Inf,
dan format kolom terstruktur untuk audit & pengujian kontrak.

Penggunaan:
  python src/predict_contract.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from build_ml_contract import run_inference, vectorize_english  # noqa: E402
from evaluate_contract import load_contract, load_test_split  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch predict test split with ml-contract/model.onnx.")
    parser.add_argument("--contract-dir", default=str(ROOT / "ml-contract"))
    parser.add_argument("--test-file", default=str(ROOT / "data" / "contract_test_set.jsonl"))
    parser.add_argument("--out-csv", default=str(ROOT / "reports" / "test_predictions.csv"))
    args = parser.parse_args()

    contract_dir = Path(args.contract_dir)
    test_path = Path(args.test_file)
    out_csv = Path(args.out_csv)

    manifest, labels, vec_cfg, session = load_contract(contract_dir)
    test_rows = load_test_split(test_path)
    confidence_threshold = float(manifest["abstain"]["confidence_threshold"])
    abstain_label = str(manifest["abstain"]["abstain_label"])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "true_class_id",
        "true_label",
        "prob_fake",
        "prob_real",
        "pred_class_id",
        "pred_label",
        "decision",
        "confidence",
        "abstain",
    ]

    written_ids: list[int] = []
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in test_rows:
            row_id = int(row["id"])
            true_class_id = int(row["label"])
            true_label = labels[true_class_id]

            word_vec, char_vec = vectorize_english(row["text"], vec_cfg)
            probs = run_inference(session, word_vec, char_vec)[0]
            if not np.all(np.isfinite(probs)):
                raise RuntimeError(f"Non-finite output on test id={row_id}: {probs}")

            prob_fake = float(probs[0])
            prob_real = float(probs[1])
            pred_class_id = int(np.argmax(probs))
            pred_label = labels[pred_class_id]
            confidence = float(np.max(probs))
            abstain = bool(confidence < confidence_threshold)
            decision = abstain_label if abstain else pred_label

            writer.writerow(
                {
                    "id": row_id,
                    "true_class_id": true_class_id,
                    "true_label": true_label,
                    "prob_fake": f"{prob_fake:.6f}",
                    "prob_real": f"{prob_real:.6f}",
                    "pred_class_id": pred_class_id,
                    "pred_label": pred_label,
                    "decision": decision,
                    "confidence": f"{confidence:.6f}",
                    "abstain": str(abstain).lower(),
                }
            )
            written_ids.append(row_id)

    expected_ids = [int(r["id"]) for r in test_rows]
    if written_ids != expected_ids:
        raise RuntimeError(f"Mismatch between written IDs ({len(written_ids)}) and test IDs ({len(expected_ids)})")

    print("=== Batch Prediction CSV Complete ===")
    print(f"  Test IDs expected : {len(expected_ids)}")
    print(f"  CSV rows written  : {len(written_ids)} (100.0% coverage)")
    print(f"  Output CSV        : {out_csv}")


if __name__ == "__main__":
    main()
