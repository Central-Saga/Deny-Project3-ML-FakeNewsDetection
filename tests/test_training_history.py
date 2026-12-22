"""Automated verification tests for reports/history.json convergence (Issue #53 — ML-06.07)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
HISTORY_PATH = ROOT / "reports" / "history.json"


def _assert_all_numbers_finite(obj: Any, path: str = "$") -> list[str]:
    errors: list[str] = []
    if isinstance(obj, bool):
        return errors
    if isinstance(obj, (int, float)):
        if not math.isfinite(obj):
            errors.append(f"{path}: non-finite number {obj!r}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            errors.extend(_assert_all_numbers_finite(item, f"{path}[{i}]"))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            errors.extend(_assert_all_numbers_finite(v, f"{path}.{k}"))
    return errors


class TestTrainingHistory(unittest.TestCase):
    def test_history_json_exists_utf8_no_bom_and_no_nan_or_inf(self) -> None:
        self.assertTrue(HISTORY_PATH.is_file(), f"Missing {HISTORY_PATH}")
        raw = HISTORY_PATH.read_bytes()
        self.assertGreater(len(raw), 0)
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), "reports/history.json must not have UTF-8 BOM")
        text = raw.decode("utf-8")
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)

        data = json.loads(text)
        self.assertIsInstance(data, dict)
        non_finite = _assert_all_numbers_finite(data)
        self.assertEqual(non_finite, [], f"Non-finite values found: {non_finite}")

    def test_val_loss_does_not_diverge_within_1_5x_minimum(self) -> None:
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        required_arrays = (
            "epoch",
            "loss",
            "train_loss",
            "val_loss",
            "train_accuracy",
            "val_accuracy",
            "val_macro_f1",
        )
        lengths = set()
        for key in required_arrays:
            self.assertIn(key, data, f"Missing key '{key}' in reports/history.json")
            arr = data[key]
            self.assertIsInstance(arr, list)
            self.assertGreaterEqual(len(arr), 10, f"Expected >= 10 epochs in '{key}'")
            lengths.add(len(arr))
        self.assertEqual(len(lengths), 1, f"Inconsistent array lengths: {lengths}")
        self.assertEqual(data["loss"], data["train_loss"])

        val_loss = data["val_loss"]
        min_val = min(val_loss)
        final_val = val_loss[-1]
        self.assertGreater(min_val, 0.0)
        self.assertLessEqual(
            final_val,
            1.5 * min_val,
            f"Validation loss diverged: final={final_val} > 1.5 * min={min_val}",
        )

        summary = data["summary"]
        self.assertEqual(summary["epochs"], len(val_loss))
        self.assertEqual(summary["min_val_loss"], min_val)
        self.assertEqual(summary["final_val_loss"], final_val)
        self.assertFalse(summary["has_nan_or_inf"])
        self.assertTrue(summary["converged"])

    def test_train_entrypoint_verify_only_validates_history_json(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "ml" / "train.py"), "--verify-only"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"ml/train.py --verify-only failed:\n{proc.stderr}")
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["status"], "verified")
        self.assertTrue(parsed["history_summary"]["converged"])


if __name__ == "__main__":
    unittest.main()
