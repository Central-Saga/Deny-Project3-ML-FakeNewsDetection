"""Verification tests for standalone ml.evaluate runner & ml/requirements-eval.txt (Issue #65 — ML-10.07)."""

from __future__ import annotations

import ast
import csv
import math
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQ_EVAL_PATH = ROOT / "ml" / "requirements-eval.txt"
EVALUATE_PATH = ROOT / "ml" / "evaluate.py"
TEST_SPLIT_CSV = ROOT / "data" / "splits" / "test.csv"
REF_PRED_CSV = ROOT / "reports" / "test_predictions.csv"


class TestStandaloneEvalRunner(unittest.TestCase):
    def test_requirements_eval_txt_exists_lightweight_and_no_tf_or_torch(self) -> None:
        self.assertTrue(REQ_EVAL_PATH.is_file(), f"Missing {REQ_EVAL_PATH}")
        raw = REQ_EVAL_PATH.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), "ml/requirements-eval.txt must not have UTF-8 BOM")
        self.assertNotIn(b"\r", raw, "ml/requirements-eval.txt must use LF line endings")

        lines = [
            ln.strip()
            for ln in raw.decode("utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        pin_re = re.compile(r"^[A-Za-z0-9_.-]+==[A-Za-z0-9_.+-]+$")
        pkgs: set[str] = set()
        for ln in lines:
            self.assertRegex(ln, pin_re, f"Eval dependency must be pinned with '==': {ln}")
            pkgs.add(ln.split("==", 1)[0].lower())

        self.assertIn("numpy", pkgs)
        self.assertIn("onnxruntime", pkgs)
        forbidden = {"tensorflow", "torch", "keras", "jax", "pandas", "scikit-learn", "sklearn", "scipy"}
        self.assertEqual(pkgs & forbidden, set(), f"Heavy packages forbidden in requirements-eval.txt: {pkgs & forbidden}")

    def test_ml_evaluate_imports_no_heavy_packages_in_ast(self) -> None:
        tree = ast.parse(EVALUATE_PATH.read_text(encoding="utf-8"), filename=str(EVALUATE_PATH))
        forbidden_roots = {"pandas", "sklearn", "scipy", "tensorflow", "torch", "keras", "jax"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])

        self.assertEqual(imported & forbidden_roots, set(), f"Forbidden heavy imports in ml/evaluate.py: {imported & forbidden_roots}")
        self.assertIn("numpy", imported)
        self.assertIn("onnxruntime", imported)

    def test_ml_evaluate_cli_writes_complete_predictions_csv_for_all_test_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = Path(tmpdir) / "pred.csv"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ml.evaluate",
                    "--model",
                    str(ROOT / "ml-contract" / "model.onnx"),
                    "--split",
                    "test",
                    "--out",
                    str(out_csv),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, f"ml.evaluate failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertTrue(out_csv.is_file(), "Expected output pred.csv to be created")

            with out_csv.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.reader(fh)
                header = next(reader)
                rows = list(reader)

            self.assertEqual(header, ["id", "label", "pred", "score"])

            with TEST_SPLIT_CSV.open("r", encoding="utf-8", newline="") as fh:
                expected_ids = [r["id"] for r in csv.DictReader(fh)]
            with REF_PRED_CSV.open("r", encoding="utf-8", newline="") as fh:
                ref_pred_by_id = {r["id"]: r["pred_label"] for r in csv.DictReader(fh)}

            actual_ids = [r[0] for r in rows]
            self.assertEqual(actual_ids, expected_ids)
            self.assertEqual(len(rows), len(expected_ids))

            correct = 0
            for rid, label, pred, score_str in rows:
                score = float(score_str)
                self.assertTrue(math.isfinite(score), f"Non-finite score for id={rid}")
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 1.0)
                self.assertEqual(pred, ref_pred_by_id[rid], f"Prediction mismatch vs reports/test_predictions.csv for id={rid}")
                if pred == label:
                    correct += 1

            self.assertGreaterEqual(correct / len(rows), 0.85)


if __name__ == "__main__":
    unittest.main()
