"""Verification tests for golden parity dataset & manifest version/tolerance (Issue #67 — DEV-02.01)."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_DIR = ROOT / "ml-contract"
MANIFEST_PATH = CONTRACT_DIR / "model_manifest.json"
GOLDEN_PATH = CONTRACT_DIR / "golden" / "cases.jsonl"

sys.path.insert(0, str(ROOT / "src"))
from build_ml_contract import run_inference, vectorize_english  # noqa: E402

EMAIL_PHONE_PATTERN = re.compile(
    r"(\+62|08)[0-9]{8,}|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}"
)
NIK_PATTERN = re.compile(r"\b\d{16}\b")


class TestGoldenContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        vec_path = CONTRACT_DIR / cls.manifest["preprocessing"]["vectorizer_path"]
        with gzip.open(vec_path, "rt", encoding="utf-8") as f:
            cls.vec_cfg = json.load(f)
        cls.session = ort.InferenceSession(
            str(CONTRACT_DIR / cls.manifest["model_file"]),
            providers=["CPUExecutionProvider"],
        )

    def test_manifest_declares_non_empty_golden_version_and_tolerance(self) -> None:
        golden_version = self.manifest.get("golden_version")
        self.assertIsInstance(golden_version, str, "Top-level golden_version must be a string")
        self.assertGreater(len(golden_version.strip()), 0, "Top-level golden_version must be non-empty")

        golden_tolerance = self.manifest.get("golden_tolerance")
        self.assertIsInstance(golden_tolerance, (int, float), "Top-level golden_tolerance must be numeric")
        self.assertTrue(math.isfinite(float(golden_tolerance)))
        self.assertGreater(float(golden_tolerance), 0.0)
        self.assertLessEqual(float(golden_tolerance), 1e-2)

        tol_obj = self.manifest.get("tolerance")
        self.assertIsInstance(tol_obj, dict)
        atol = float(tol_obj["atol"])
        self.assertTrue(math.isfinite(atol) and 0.0 < atol <= 1e-2)
        self.assertEqual(float(golden_tolerance), atol)

        nested_golden = self.manifest["artifacts"]["golden"]
        self.assertEqual(nested_golden["version"], golden_version)
        self.assertEqual(nested_golden["golden_version"], golden_version)
        self.assertEqual(float(nested_golden["tolerance"]), float(golden_tolerance))

        actual_sha = hashlib.sha256(GOLDEN_PATH.read_bytes()).hexdigest()
        self.assertEqual(self.manifest["golden_sha256"], actual_sha)
        self.assertEqual(nested_golden["sha256"], actual_sha)

    def test_golden_cases_cover_all_classes_boundary_cases_tolerance_and_zero_pii(self) -> None:
        raw_text = GOLDEN_PATH.read_text(encoding="utf-8")
        lines = [line for line in raw_text.splitlines() if line.strip()]
        self.assertGreaterEqual(len(lines), 20, "Golden dataset must contain at least 20 cases")

        expected_gv = self.manifest["golden_version"]
        expected_tol = float(self.manifest["golden_tolerance"])
        labels_seen: set[str] = set()
        boundary_count = 0

        for line in lines:
            rec = json.loads(line)
            input_text = rec["input"]["text"]
            self.assertIsNone(
                EMAIL_PHONE_PATTERN.search(input_text),
                f"Golden input id={rec['id']} must contain 0 email/phone PII",
            )
            self.assertIsNone(NIK_PATTERN.search(input_text), f"Golden input id={rec['id']} must contain 0 NIK")
            self.assertEqual(rec.get("golden_version"), expected_gv)
            case_tol = rec.get("tolerance")
            self.assertIsInstance(case_tol, (int, float))
            self.assertTrue(math.isfinite(float(case_tol)) and 0.0 < float(case_tol) <= 1e-2)
            self.assertEqual(float(case_tol), expected_tol)

            expected_out = rec.get("expected_output")
            self.assertIsInstance(expected_out, list)
            self.assertEqual(len(expected_out), 2)
            self.assertTrue(all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in expected_out))

            labels_seen.add(rec["expected_label"])
            if rec.get("abstain") is True or "borderline" in str(rec.get("category", "")):
                boundary_count += 1

        self.assertEqual(labels_seen, {"FAKE", "REAL"}, "Golden cases must cover both FAKE and REAL classes")
        self.assertGreaterEqual(boundary_count, 1, "Golden cases must include boundary/edge cases")

    def test_golden_cases_match_actual_onnx_model_within_tolerance(self) -> None:
        rtol = float(self.manifest["tolerance"]["rtol"])
        lines = [line for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(lines), 20)

        for line in lines:
            rec = json.loads(line)
            w_vec, c_vec = vectorize_english(rec["input"]["text"], self.vec_cfg)
            live = run_inference(self.session, w_vec, c_vec)[0]
            expected = np.asarray(rec["expected_output"], dtype=np.float32)
            atol = float(rec["tolerance"])

            self.assertTrue(np.all(np.isfinite(live)))
            np.testing.assert_allclose(live, expected, rtol=rtol, atol=atol)
            self.assertEqual(int(np.argmax(live)), int(rec["expected_class_id"]))


if __name__ == "__main__":
    unittest.main()
