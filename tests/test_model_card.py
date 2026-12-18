"""Automated Model Card verification suite (Issue #36 — 18 indicators).

Compatible with both `pytest` and `python -m unittest -v tests/test_model_card.py`.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parent.parent
MODEL_CARD_PATH = ROOT / "ml" / "model_card.json"
CONTRACT_DIR = ROOT / "ml-contract"
MANIFEST_PATH = CONTRACT_DIR / "model_manifest.json"
LABELS_PATH = CONTRACT_DIR / "labels.txt"
ONNX_PATH = CONTRACT_DIR / "model.onnx"
EVAL_REPORT_PATH = ROOT / "reports" / "evaluation_report.json"
SPLIT_SUMMARY_PATH = ROOT / "data" / "splits" / "split_summary.json"
DATASET_CARD_PATH = ROOT / "ml" / "dataset_card.json"

FORBIDDEN_PLACEHOLDERS = (
    "TODO",
    "TBD",
    "FIXME",
    "<isi>",
    "N/A",
    "PLACEHOLDER",
    "LOREM",
    "COMING SOON",
    "XXX",
    "???",
)


def find_invalid_values(obj: Any, path: str = "$") -> list[str]:
    """Recursively detect None, empty string/list/dict, or placeholder strings."""
    errors: list[str] = []
    if obj is None:
        errors.append(f"{path}: value is null")
    elif isinstance(obj, str):
        if not obj.strip():
            errors.append(f"{path}: empty or whitespace string")
        upper = obj.upper()
        for token in FORBIDDEN_PLACEHOLDERS:
            if token.upper() in upper:
                errors.append(f"{path}: contains forbidden placeholder '{token}'")
    elif isinstance(obj, list):
        if len(obj) == 0:
            errors.append(f"{path}: empty list")
        for idx, item in enumerate(obj):
            errors.extend(find_invalid_values(item, f"{path}[{idx}]"))
    elif isinstance(obj, dict):
        if len(obj) == 0:
            errors.append(f"{path}: empty dict")
        for key, val in obj.items():
            if not isinstance(key, str) or not key.strip():
                errors.append(f"{path}: empty key")
            errors.extend(find_invalid_values(val, f"{path}.{key}"))
    return errors


class TestModelCard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.labels = [
            line.strip()
            for line in LABELS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.eval_report = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        cls.split_summary = json.loads(SPLIT_SUMMARY_PATH.read_text(encoding="utf-8"))
        cls.dataset_card = json.loads(DATASET_CARD_PATH.read_text(encoding="utf-8"))

    def test_model_card_file_exists_and_is_valid_json(self) -> None:
        self.assertTrue(MODEL_CARD_PATH.exists(), f"Missing {MODEL_CARD_PATH}")
        self.assertGreater(MODEL_CARD_PATH.stat().st_size, 0)
        parsed = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(parsed, dict)
        self.assertGreater(len(parsed), 0)

    def test_model_card_has_no_empty_null_or_placeholder_values(self) -> None:
        invalid = find_invalid_values(self.card)
        self.assertEqual(invalid, [], f"Invalid/empty/placeholder values found: {invalid}")

    def test_model_card_covers_all_18_audit_indicators(self) -> None:
        c = self.card

        # 1. ML-01.01: intended_use (users, decision, input, output)
        for field in ("users", "decision", "input", "output"):
            self.assertIn(field, c["intended_use"])

        # 2. ML-01.02: explicit label IDs and definitions
        self.assertEqual(len(c["labels"]), 2)
        for idx, item in enumerate(c["labels"]):
            self.assertEqual(item["id"], idx)
            self.assertIn("name", item)
            self.assertIn("definition", item)

        # 3. ML-01.03: per-class error impact with priority
        self.assertGreaterEqual(len(c["error_impact"]), 2)
        priorities = {e["priority"] for e in c["error_impact"]}
        self.assertTrue(any("P0" in p or "High" in p for p in priorities))
        for e in c["error_impact"]:
            for field in ("error_type", "actual_class", "predicted_class", "priority", "impact", "mitigation"):
                self.assertIn(field, e)

        # 4. ML-01.04: out-of-scope categories and concrete examples (>= 5)
        self.assertGreaterEqual(len(c["out_of_scope"]["categories"]), 5)
        self.assertGreaterEqual(len(c["out_of_scope"]["out_of_scope_examples"]), 5)

        # 5. ML-01.05: primary metric & thresholds locked before test evaluation
        mt = c["metrics_targets"]
        self.assertTrue(mt["locked_before_test_evaluation"])
        self.assertEqual(mt["primary_metric"], "macro_f1")
        for key in ("min_macro_f1", "min_accuracy", "min_per_class_f1", "min_roc_auc", "max_brier_score"):
            self.assertIn(key, mt["pre_registered_thresholds"])

        # 6. ML-01.06: simple baselines evaluated on the same split
        self.assertTrue(c["baselines"]["same_split"])
        comp_names = {b["name"] for b in c["baselines"]["contract_test_split"]["comparators"]}
        self.assertIn("majority_class", comp_names)
        self.assertIn("keyword_heuristic", comp_names)

        # 7. ML-05.01: ordered preprocessing steps, dtypes, shapes, parameters
        steps = c["preprocessing"]["steps"]
        self.assertGreaterEqual(len(steps), 4)
        self.assertEqual([s["order"] for s in steps], list(range(1, len(steps) + 1)))
        self.assertEqual(len(c["preprocessing"]["output_tensors"]), 2)

        # 8. ML-05.04: rules per input type
        for rule_key in (
            "empty_or_whitespace_only",
            "very_short_text",
            "very_long_text",
            "urls_html_numbers_and_special_chars",
            "mixed_case_capitalization",
            "out_of_vocabulary_tokens",
        ):
            self.assertIn(rule_key, c["input_rules"])

        # 9. ML-06.03: checkpoint selection with validation & documented criteria
        cs = c["checkpoint_selection"]
        self.assertGreaterEqual(len(cs["candidates_evaluated"]), 2)
        self.assertGreaterEqual(len(cs["selection_criteria"]), 2)
        self.assertEqual(sum(1 for cand in cs["candidates_evaluated"] if cand["selected"]), 1)

        # 10. ML-07.01: architecture blocks, inputs, outputs, exact parameter_count
        arch = c["architecture"]
        self.assertGreaterEqual(len(arch["blocks"]), 5)
        self.assertGreater(arch["parameter_count"], 0)
        self.assertGreaterEqual(len(arch["inputs"]), 1)
        self.assertGreaterEqual(len(arch["outputs"]), 1)

        # 11. ML-07.02: pretrained weights version & license explicitly documented
        pw = c["pretrained_weights"]
        self.assertIsInstance(pw["used"], bool)
        for field in ("source", "version", "license"):
            self.assertIn(field, pw)

        # 12. ML-08.01: label universe, averaging, explicit zero_division
        ep = c["evaluation_protocol"]
        self.assertEqual(ep["label_universe"], self.labels)
        self.assertEqual(ep["averaging"], "macro")
        self.assertIn("zero_division", ep)

        # 13. ML-08.02: critical field conditions & min_samples per slice
        fc = c["field_conditions"]
        self.assertGreaterEqual(fc["min_samples_per_slice"], 10)
        self.assertGreaterEqual(len(fc["critical_slices"]), 3)
        for sl in fc["critical_slices"]:
            self.assertGreaterEqual(sl["min_samples"], 10)
            self.assertGreaterEqual(len(sl["monitored_metrics"]), 1)

        # 14. ML-09.01: raw_score vs probabilities vs calibrated_confidence distinguished
        ss = c["score_semantics"]
        for field in ("raw_score", "probabilities", "calibrated_confidence"):
            self.assertIn(field, ss)

        # 15. ML-09.02: abstain user action specified
        aua = c["abstain_user_action"]
        for field in ("trigger_condition", "abstain_label", "ui_behavior", "recommended_user_steps"):
            self.assertIn(field, aua)

        # 16. Threshold policy: value, source, policy_version
        tp = c["threshold_policy"]
        for field in ("confidence_threshold", "source", "policy_version"):
            self.assertIn(field, tp)

        # 17. Reproducibility: git commit, config files, dataset version
        rep = c["reproducibility"]
        self.assertEqual(len(rep["git_commit"]), 40)
        self.assertGreaterEqual(len(rep["config_files"]), 2)
        self.assertIn("version", rep["dataset"])

        # 18. Summary / Governance: purpose, data, metrics, limitations, owner
        sm = c["summary"]
        for field in ("purpose", "data", "metrics", "limitations", "owner"):
            self.assertIn(field, sm)

    def test_model_card_is_cross_consistent_with_ml_contract_and_reports(self) -> None:
        c = self.card
        m = self.manifest
        r = self.eval_report

        # Labels order matches ml-contract/labels.txt
        self.assertEqual([item["name"] for item in c["labels"]], self.labels)
        self.assertEqual(c["evaluation_protocol"]["label_universe"], self.labels)
        self.assertEqual(c["evaluation_protocol"]["confusion_matrix_order"], self.labels)

        # Manifest cross-consistency: model_version, SHA-256, threshold, input/output signatures
        self.assertEqual(c["model_name"], m["model_name"])
        self.assertEqual(c["model_version"], m["model_version"])
        self.assertEqual(c["threshold_policy"]["policy_version"], m["model_version"])
        self.assertEqual(c["threshold_policy"]["confidence_threshold"], m["abstain"]["confidence_threshold"])
        self.assertEqual(c["reproducibility"]["artifact_digests"]["model_sha256"], m["model_sha256"])
        self.assertEqual(c["reproducibility"]["artifact_digests"]["labels_sha256"], m["labels_sha256"])
        self.assertEqual(c["reproducibility"]["artifact_digests"]["golden_sha256"], m["golden_sha256"])
        self.assertEqual(c["checkpoint_selection"]["selected_checkpoint"]["model_sha256"], m["model_sha256"])

        for card_in, man_in in zip(c["architecture"]["inputs"], m["inputs"]):
            self.assertEqual(card_in["name"], man_in["name"])
            self.assertEqual(card_in["dtype"], man_in["dtype"])
            self.assertEqual(card_in["shape"], man_in["shape"])
            self.assertEqual(card_in["layout"], man_in["layout"])

        for card_out, man_out in zip(c["architecture"]["outputs"], m["outputs"]):
            self.assertEqual(card_out["name"], man_out["name"])
            self.assertEqual(card_out["dtype"], man_out["dtype"])
            self.assertEqual(card_out["shape"], man_out["shape"])
            self.assertEqual(card_out["layout"], man_out["layout"])
            self.assertEqual(card_out["semantics"], man_out["semantics"])

        # Exact parameter_count matches ONNX initializers directly
        onnx_model = onnx.load(str(ONNX_PATH))
        actual_learnable = 0
        actual_total_inits = 0
        for init in onnx_model.graph.initializer:
            numel = int(numpy_helper.to_array(init).size)
            actual_total_inits += numel
            if init.name != "const_one":
                actual_learnable += numel

        self.assertEqual(c["architecture"]["parameter_count"], actual_learnable)
        self.assertEqual(c["architecture"]["total_initializer_elements"], actual_total_inits)

        # Evaluation report cross-consistency: metrics, thresholds, baselines
        card_m = c["summary"]["metrics"]["contract_test_split"]
        self.assertEqual(card_m["accuracy"], r["metrics"]["accuracy"])
        self.assertEqual(card_m["macro_f1"], r["metrics"]["macro_f1"])
        self.assertEqual(card_m["roc_auc"], r["metrics"]["roc_auc"])
        self.assertEqual(card_m["brier_score"], r["metrics"]["brier_score"])
        self.assertEqual(card_m["ece"], r["metrics"]["ece"])
        self.assertEqual(c["score_semantics"]["calibrated_confidence"]["observed_brier_score"], r["metrics"]["brier_score"])
        self.assertEqual(c["score_semantics"]["calibrated_confidence"]["observed_ece"], r["metrics"]["ece"])

        for k, v in r["thresholds"].items():
            self.assertEqual(c["metrics_targets"]["pre_registered_thresholds"][k], v)

        comp_map = {b["name"]: b for b in c["baselines"]["contract_test_split"]["comparators"]}
        self.assertEqual(comp_map["majority_class"]["macro_f1"], r["baselines"]["majority_class"]["macro_f1"])
        self.assertEqual(comp_map["keyword_heuristic"]["macro_f1"], r["baselines"]["keyword_heuristic"]["macro_f1"])

        # Cross-consistency with ml/dataset_card.json and data/splits/split_summary.json
        self.assertEqual(c["reproducibility"]["dataset"]["version"], self.dataset_card["dataset_version"])
        split_counts = c["reproducibility"]["dataset"]["audit_split_counts"]
        self.assertEqual(split_counts["train"], self.split_summary["splits"]["train"]["num_rows"])
        self.assertEqual(split_counts["val"], self.split_summary["splits"]["val"]["num_rows"])
        self.assertEqual(split_counts["test"], self.split_summary["splits"]["test"]["num_rows"])


if __name__ == "__main__":
    unittest.main()
