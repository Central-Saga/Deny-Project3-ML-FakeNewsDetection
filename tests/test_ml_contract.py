"""Automated ML Contract verification suite (Issue #35 — 31 indicators).

Compatible with both `pytest` and `python -m unittest -v tests/test_ml_contract.py`.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_DIR = ROOT / "ml-contract"
REPORTS_DIR = ROOT / "reports"
DATA_DIR = ROOT / "data"
ANDROID_ASSETS_DIR = ROOT / "android-app" / "app" / "src" / "main" / "assets"

sys.path.insert(0, str(ROOT / "src"))
from build_ml_contract import run_inference, vectorize_english  # noqa: E402
from evaluate import score_en_onnx  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


class TestMLContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest_path = CONTRACT_DIR / "model_manifest.json"
        cls.model_path = CONTRACT_DIR / "model.onnx"
        cls.labels_path = CONTRACT_DIR / "labels.txt"
        cls.golden_path = CONTRACT_DIR / "golden" / "cases.jsonl"
        cls.eval_report_path = REPORTS_DIR / "evaluation_report.json"
        cls.preds_csv_path = REPORTS_DIR / "test_predictions.csv"
        cls.test_split_path = DATA_DIR / "contract_test_set.jsonl"

        cls.manifest = json.loads(cls.manifest_path.read_text(encoding="utf-8"))
        cls.labels = [
            line.strip()
            for line in cls.labels_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        vec_path = CONTRACT_DIR / cls.manifest["preprocessing"]["vectorizer_path"]
        with gzip.open(vec_path, "rt", encoding="utf-8") as f:
            cls.vec_cfg = json.load(f)
        cls.session = ort.InferenceSession(
            str(cls.model_path), providers=["CPUExecutionProvider"]
        )

    def test_contract_files_exist_locally(self) -> None:
        required = [
            self.manifest_path,
            self.model_path,
            self.labels_path,
            CONTRACT_DIR / "tokenizer" / "vectorizer_en_v13.json.gz",
            CONTRACT_DIR / "tokenizer" / "config.json",
            self.golden_path,
            self.eval_report_path,
            self.preds_csv_path,
            self.test_split_path,
        ]
        for path in required:
            self.assertTrue(path.exists(), f"Missing required contract artifact: {path}")
            self.assertGreater(path.stat().st_size, 0, f"Empty artifact: {path}")

        # Ensure model stays compact (< 50 MB for safe GitHub push)
        self.assertLess(self.model_path.stat().st_size, 50 * 1024 * 1024)

    def test_manifest_required_fields_non_empty(self) -> None:
        required_top = [
            "schema_version",
            "contract_version",
            "model_name",
            "model_version",
            "task",
            "modality",
            "created_at",
            "author",
            "repository",
            "dataset",
            "format",
            "opset_version",
            "export_pipeline",
            "model_path",
            "model_sha256",
            "labels_path",
            "labels_sha256",
            "golden_path",
            "golden_sha256",
            "artifacts",
            "inputs",
            "outputs",
            "preprocessing",
            "tolerance",
            "baseline_backend",
            "abstain",
            "evaluation",
        ]
        for key in required_top:
            self.assertIn(key, self.manifest, f"Missing manifest key: {key}")
            val = self.manifest[key]
            self.assertIsNotNone(val, f"Manifest key is null: {key}")
            if isinstance(val, (str, list, dict)):
                self.assertGreater(len(val), 0, f"Manifest key is empty: {key}")

        self.assertEqual(self.manifest["format"], "onnx")
        self.assertEqual(self.manifest["task"], "text_classification")
        self.assertEqual(self.manifest["modality"], "text")
        self.assertIn("atol", self.manifest["tolerance"])
        self.assertIn("rtol", self.manifest["tolerance"])
        self.assertIn("runtime", self.manifest["baseline_backend"])
        self.assertIn("version", self.manifest["baseline_backend"])

    def test_sha256_digests_and_model_binding(self) -> None:
        actual_model_sha = sha256_file(self.model_path)
        actual_labels_sha = sha256_file(self.labels_path)
        actual_golden_sha = sha256_file(self.golden_path)

        self.assertEqual(self.manifest["model_sha256"], actual_model_sha)
        self.assertEqual(self.manifest["artifacts"]["model"]["sha256"], actual_model_sha)

        self.assertEqual(self.manifest["labels_sha256"], actual_labels_sha)
        self.assertEqual(self.manifest["artifacts"]["labels"]["sha256"], actual_labels_sha)
        # Labels explicitly bound to the exact same model SHA-256
        self.assertEqual(self.manifest["artifacts"]["labels"]["model_sha256"], actual_model_sha)

        self.assertEqual(self.manifest["golden_sha256"], actual_golden_sha)
        self.assertEqual(self.manifest["artifacts"]["golden"]["sha256"], actual_golden_sha)
        self.assertEqual(self.manifest["artifacts"]["golden"]["model_sha256"], actual_model_sha)

        for prep in self.manifest["artifacts"]["preprocessing"]:
            p_path = CONTRACT_DIR / prep["path"]
            self.assertTrue(p_path.exists(), f"Missing preprocessing file: {p_path}")
            self.assertEqual(prep["sha256"], sha256_file(p_path))
            self.assertEqual(prep["model_sha256"], actual_model_sha)

    def test_labels_format_and_classification_head_dimension(self) -> None:
        raw_lines = self.labels_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(raw_lines, ["FAKE", "REAL"])
        self.assertEqual(len(self.labels), 2)

        ort_outputs = self.session.get_outputs()
        self.assertEqual(len(ort_outputs), 1)
        self.assertEqual(ort_outputs[0].shape[-1], len(self.labels))

    def test_onnx_runtime_signatures_match_manifest(self) -> None:
        # Validate ONNX graph integrity
        onnx_model = onnx.load(str(self.model_path))
        onnx.checker.check_model(onnx_model)

        ort_dtype_map = {"tensor(float)": "float32", "tensor(double)": "float64", "tensor(int64)": "int64"}

        ort_inputs = self.session.get_inputs()
        manifest_inputs = self.manifest["inputs"]
        self.assertEqual(len(ort_inputs), len(manifest_inputs))
        for idx, (ort_in, man_in) in enumerate(zip(ort_inputs, manifest_inputs)):
            self.assertEqual(man_in["index"], idx)
            self.assertEqual(man_in["name"], ort_in.name)
            self.assertEqual(man_in["dtype"], ort_dtype_map[ort_in.type])
            self.assertEqual(man_in["shape"], list(ort_in.shape))
            self.assertTrue(man_in["layout"])

        ort_outputs = self.session.get_outputs()
        manifest_outputs = self.manifest["outputs"]
        self.assertEqual(len(ort_outputs), len(manifest_outputs))
        for idx, (ort_out, man_out) in enumerate(zip(ort_outputs, manifest_outputs)):
            self.assertEqual(man_out["index"], idx)
            self.assertEqual(man_out["name"], ort_out.name)
            self.assertEqual(man_out["dtype"], ort_dtype_map[ort_out.type])
            self.assertEqual(man_out["shape"], list(ort_out.shape))
            self.assertEqual(man_out["semantics"], "probabilities")
            self.assertEqual(man_out["class_order"], "labels.txt")
            self.assertEqual(man_out["classes"], self.labels)

    def test_preprocessing_bundle_self_contained(self) -> None:
        cfg_path = CONTRACT_DIR / self.manifest["preprocessing"]["config_path"]
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["word_vectorizer"]["max_features"], 100000)
        self.assertEqual(cfg["char_vectorizer"]["max_features"], 50000)
        self.assertEqual(len(self.vec_cfg["word"]["vocabulary"]), 100000)
        self.assertEqual(len(self.vec_cfg["word"]["idf"]), 100000)
        self.assertEqual(len(self.vec_cfg["char"]["vocabulary"]), 50000)
        self.assertEqual(len(self.vec_cfg["char"]["idf"]), 50000)

    def test_determinism_and_finite_outputs_on_golden(self) -> None:
        lines = [line for line in self.golden_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(lines), 10)

        for line in lines:
            rec = json.loads(line)
            w, c = vectorize_english(rec["input"]["text"], self.vec_cfg)
            out1 = run_inference(self.session, w, c)
            out2 = run_inference(self.session, w, c)

            # Bit-exact determinism
            self.assertTrue(np.array_equal(out1, out2), f"Non-deterministic output on golden id={rec['id']}")
            # Finite check (0 NaN, 0 Inf)
            self.assertTrue(np.all(np.isfinite(out1)), f"Non-finite output on golden id={rec['id']}: {out1}")
            # Probability invariants
            self.assertTrue(np.all((out1 >= 0.0) & (out1 <= 1.0)))
            self.assertAlmostEqual(float(np.sum(out1[0])), 1.0, places=5)

    def test_golden_cases_schema_tolerance_coverage_and_anti_constant(self) -> None:
        atol = float(self.manifest["tolerance"]["atol"])
        rtol = float(self.manifest["tolerance"]["rtol"])
        conf_thresh = float(self.manifest["abstain"]["confidence_threshold"])
        expected_version = self.manifest["model_version"]
        input_sig = {inp["name"]: inp for inp in self.manifest["inputs"]}

        lines = [line for line in self.golden_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        seen_ids: set[int] = set()
        predicted_classes: set[int] = set()
        raw_outputs: list[list[float]] = []
        abstain_count = 0

        for line in lines:
            rec = json.loads(line)
            # Integer id (strictly int, not bool or str)
            self.assertIs(type(rec["id"]), int, f"Golden id must be int, got {type(rec['id'])}")
            self.assertNotIn(rec["id"], seen_ids)
            seen_ids.add(rec["id"])

            # Non-empty required fields
            for field in (
                "id",
                "version",
                "contract_version",
                "input",
                "expected_output",
                "expected_class_id",
                "expected_label",
                "expected_decision",
                "confidence",
                "abstain",
            ):
                self.assertIn(field, rec, f"Missing golden field '{field}' on id={rec['id']}")
                self.assertIsNotNone(rec[field])

            self.assertEqual(rec["version"], expected_version)
            self.assertTrue(isinstance(rec["input"]["text"], str) and len(rec["input"]["text"].strip()) > 0)

            # Tensor specs match manifest signature
            specs = rec["input"]["tensor_specs"]
            for name, sig in input_sig.items():
                self.assertEqual(specs[name]["shape"], sig["shape"])
                self.assertEqual(specs[name]["dtype"], sig["dtype"])
                self.assertEqual(specs[name]["layout"], sig["layout"])

            # Live inference matches expected_output within tolerance
            w, c = vectorize_english(rec["input"]["text"], self.vec_cfg)
            live = run_inference(self.session, w, c)[0]
            expected = np.asarray(rec["expected_output"], dtype=np.float32)

            self.assertEqual(expected.shape, (len(self.labels),))
            self.assertTrue(np.all(np.isfinite(expected)))
            np.testing.assert_allclose(live, expected, rtol=rtol, atol=atol)

            live_class = int(np.argmax(live))
            self.assertEqual(live_class, rec["expected_class_id"])
            self.assertEqual(self.labels[live_class], rec["expected_label"])
            self.assertEqual(bool(float(np.max(live)) < conf_thresh), bool(rec["abstain"]))

            predicted_classes.add(live_class)
            raw_outputs.append([float(live[0]), float(live[1])])
            if rec["abstain"]:
                abstain_count += 1

        # Full class coverage (at least 1 case per class actually predicts that class)
        self.assertEqual(predicted_classes, set(range(len(self.labels))))
        self.assertGreaterEqual(abstain_count, 1)

        # Anti-constant check: outputs vary meaningfully across cases
        arr = np.asarray(raw_outputs, dtype=np.float64)
        self.assertGreater(float(np.std(arr[:, 0])), 0.1)
        self.assertGreater(float(np.std(arr[:, 1])), 0.1)

    def test_evaluation_report_thresholds_baselines_confusion_matrix_and_abstain(self) -> None:
        report = json.loads(self.eval_report_path.read_text(encoding="utf-8"))

        self.assertTrue(report["all_thresholds_passed"], f"Threshold checks failed: {report['threshold_checks']}")
        for check_name, passed in report["threshold_checks"].items():
            self.assertTrue(passed, f"Evaluation check failed: {check_name}")

        # Confusion matrix matches labels.txt order
        cm_obj = report["confusion_matrix"]
        self.assertEqual(cm_obj["labels"], self.labels)
        cm = np.asarray(cm_obj["matrix"], dtype=np.int64)
        self.assertEqual(cm.shape, (len(self.labels), len(self.labels)))
        self.assertEqual(int(cm.sum()), int(report["test_split"]["num_samples"]))

        # Selective prediction profile
        sp = report["selective_prediction"]
        self.assertGreaterEqual(sp["coverage"], 0.80)
        self.assertLessEqual(sp["abstain_rate"], 0.20)
        self.assertLessEqual(sp["selective_risk"], 0.05)

        # Model outperforms majority-class baseline
        self.assertGreater(
            report["metrics"]["macro_f1"],
            report["baselines"]["majority_class"]["macro_f1"],
        )

    def test_batch_predictions_csv_completeness(self) -> None:
        expected_ids = [
            int(json.loads(line)["id"])
            for line in self.test_split_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        with self.preds_csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        actual_ids = [int(r["id"]) for r in rows]
        self.assertEqual(len(actual_ids), len(expected_ids))
        self.assertEqual(actual_ids, expected_ids)

        for r in rows:
            pf = float(r["prob_fake"])
            pr = float(r["prob_real"])
            conf = float(r["confidence"])
            self.assertTrue(math.isfinite(pf) and math.isfinite(pr) and math.isfinite(conf))
            self.assertAlmostEqual(pf + pr, 1.0, places=4)
            self.assertIn(r["pred_label"], self.labels)
            self.assertIn(r["decision"], (*self.labels, "UNCERTAIN"))

    def test_android_assets_sync_and_parity(self) -> None:
        android_onnx = ANDROID_ASSETS_DIR / "fake_news_model_en_v13.onnx"
        self.assertTrue(android_onnx.exists())
        android_sess = ort.InferenceSession(str(android_onnx), providers=["CPUExecutionProvider"])

        lines = [line for line in self.golden_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for line in lines[:5]:
            rec = json.loads(line)
            w, c = vectorize_english(rec["input"]["text"], self.vec_cfg)
            contract_probs = run_inference(self.session, w, c)[0]
            android_score = score_en_onnx(android_sess, w[0], c[0])
            expected_p_real = 1.0 / (1.0 + math.exp(-android_score))
            self.assertAlmostEqual(float(contract_probs[1]), expected_p_real, places=5)
            self.assertAlmostEqual(float(contract_probs[0]), 1.0 - expected_p_real, places=5)


if __name__ == "__main__":
    unittest.main()
