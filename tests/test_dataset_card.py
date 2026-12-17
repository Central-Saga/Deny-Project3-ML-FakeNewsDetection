"""Automated Dataset Card verification suite (Issue #37 — 11 indicators).

Compatible with both `pytest` and `python -m unittest -v tests/test_dataset_card.py`.
"""

from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATASET_CARD_PATH = ROOT / "ml" / "dataset_card.json"
MODEL_CARD_PATH = ROOT / "ml" / "model_card.json"
CONTRACT_DIR = ROOT / "ml-contract"
MANIFEST_PATH = CONTRACT_DIR / "model_manifest.json"
LABELS_PATH = CONTRACT_DIR / "labels.txt"
GOLDEN_PATH = CONTRACT_DIR / "golden" / "cases.jsonl"
TEST_SPLIT_PATH = ROOT / "data" / "contract_test_set.jsonl"

FORBIDDEN_PLACEHOLDERS = ("TODO", "TBD", "FIXME", "<isi>", "PLACEHOLDER")
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_REGEX = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s-]?\d{2,4}[\s-]?\d{3,4}[\s-]?\d{3,4}|\(?\d{3}\)?[\s-]\d{3}[\s-]\d{4}|08\d{8,11})(?!\d)"
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


class TestDatasetCard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.card = json.loads(DATASET_CARD_PATH.read_text(encoding="utf-8"))
        cls.model_card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.labels = [
            line.strip()
            for line in LABELS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.test_rows = [
            json.loads(line)
            for line in TEST_SPLIT_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_dataset_card_file_exists_and_is_valid_json(self) -> None:
        self.assertTrue(DATASET_CARD_PATH.exists(), f"Missing {DATASET_CARD_PATH}")
        self.assertGreater(DATASET_CARD_PATH.stat().st_size, 0)
        parsed = json.loads(DATASET_CARD_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(parsed, dict)
        self.assertGreater(len(parsed), 0)

    def test_dataset_card_has_no_empty_null_or_placeholder_values(self) -> None:
        invalid = find_invalid_values(self.card)
        self.assertEqual(invalid, [], f"Invalid/empty/placeholder values found: {invalid}")

    def test_dataset_card_covers_all_11_audit_indicators(self) -> None:
        c = self.card

        # ML-02.01, ML-02.02, ML-02.03: sources named & traceable, usage rights, version/digest
        self.assertGreaterEqual(len(c["sources"]), 2)
        for src in c["sources"]:
            for field in ("source_id", "name", "provider", "collection_period", "traceability_notes", "version", "digest", "usage_rights"):
                self.assertIn(field, src, f"Missing '{field}' in source {src.get('source_id')}")
            self.assertTrue("url" in src or "repo_path" in src)
            ur = src["usage_rights"]
            for field in ("license", "permitted_use", "redistribution_restrictions", "privacy_compliance"):
                self.assertIn(field, ur)

        # ML-02.05: lawful procedure or controlled snapshot
        acq = c["acquisition_and_snapshot"]
        self.assertGreaterEqual(len(acq["public_dataset_procedure"]), 2)
        self.assertTrue(acq["controlled_offline_snapshots"]["enabled"])
        self.assertGreaterEqual(len(acq["controlled_offline_snapshots"]["files"]), 2)

        # ML-02.07: storage location, owner, retention policy
        sr = c["storage_and_retention"]
        for field in ("storage_location", "owner", "data_steward", "retention_policy"):
            self.assertIn(field, sr)

        # ML-03.01: positive, contrastive, and ambiguous examples per class
        guidelines_by_name = {g["class_name"]: g for g in c["labeling_guidelines"]}
        self.assertEqual(set(guidelines_by_name.keys()), set(self.labels))
        for idx, label_name in enumerate(self.labels):
            g = guidelines_by_name[label_name]
            self.assertEqual(g["class_id"], idx)
            for field in ("definition", "positive_example", "contrastive_example", "ambiguous_example"):
                self.assertIn(field, g)
                if field != "definition":
                    self.assertIn("text", g[field])
                    self.assertIn("rationale", g[field])

        # ML-03.02: label conflicts flagged & resolved before final split
        lcr = c["label_conflict_resolution"]
        self.assertTrue(lcr["resolved_before_final_split"])
        for field in ("conflict_detection_method", "conflict_flag_field", "adjudication_policy", "cross_split_overlap_verification"):
            self.assertIn(field, lcr)

        # TXT-01.01: text unit and stable unique ID schema
        tus = c["text_unit_and_schema"]
        for field in ("text_unit", "id_policy", "schema_fields"):
            self.assertIn(field, tus)
        schema_names = {f["name"] for f in tus["schema_fields"]}
        self.assertTrue({"id", "text", "label"}.issubset(schema_names))

        # TXT-01.02: supported languages, domains, and unsupported boundaries
        lds = c["language_and_domain_scope"]
        lang_codes = {lang["code"] for lang in lds["supported_languages"]}
        self.assertIn("en", lang_codes)
        self.assertGreaterEqual(len(lds["supported_domains"]), 2)
        self.assertGreaterEqual(len(lds["unsupported_boundaries"]), 4)

        # TXT-01.03: template/thread/sender grouping & anti-leakage control
        glc = c["grouping_and_leakage_control"]
        self.assertTrue(glc["group_before_split"])
        for field in ("template_and_wire_header_handling", "thread_and_syndication_grouping", "near_duplicate_deduplication"):
            self.assertIn(field, glc)

        # TXT-01.04: PII removal while preserving relevant linguistic artifacts
        pii = c["pii_handling"]
        self.assertGreaterEqual(len(pii["redacted_private_pii_categories"]), 3)
        self.assertGreaterEqual(len(pii["preserved_linguistic_artifacts"]), 3)
        self.assertIn("on_device_privacy_guarantee", pii)

    def test_dataset_card_is_cross_consistent_with_model_card_contract_and_snapshot(self) -> None:
        c = self.card
        mc = self.model_card

        # Label order matches ml-contract/labels.txt & ml/model_card.json
        self.assertEqual([item["name"] for item in c["labels"]], self.labels)
        self.assertEqual(
            [item["name"] for item in c["labels"]],
            [item["name"] for item in mc["labels"]],
        )

        # Dataset version & owner match ml/model_card.json
        self.assertEqual(c["dataset_version"], mc["reproducibility"]["dataset"]["version"])
        self.assertEqual(c["model_name"], mc["model_name"])
        self.assertEqual(c["model_version"], mc["model_version"])
        self.assertEqual(c["storage_and_retention"]["owner"], mc["summary"]["owner"]["organization"])

        # SHA-256 digests match actual files on disk
        actual_test_sha = sha256_file(TEST_SPLIT_PATH)
        actual_golden_sha = sha256_file(GOLDEN_PATH)
        actual_labels_sha = sha256_file(LABELS_PATH)

        sources_by_id = {s["source_id"]: s for s in c["sources"]}
        ct_src = sources_by_id["contract_test_set"]
        self.assertEqual(ct_src["digest"]["sha256"], actual_test_sha)
        self.assertEqual(ct_src["digest"]["size_bytes"], TEST_SPLIT_PATH.stat().st_size)

        g_src = sources_by_id["golden_reference_cases"]
        self.assertEqual(g_src["digest"]["sha256"], actual_golden_sha)
        self.assertEqual(g_src["digest"]["labels_sha256"], actual_labels_sha)

        snap_by_path = {f["path"]: f for f in c["acquisition_and_snapshot"]["controlled_offline_snapshots"]["files"]}
        self.assertEqual(snap_by_path["data/contract_test_set.jsonl"]["sha256"], actual_test_sha)
        self.assertEqual(snap_by_path["ml-contract/golden/cases.jsonl"]["sha256"], actual_golden_sha)
        self.assertEqual(snap_by_path["ml-contract/labels.txt"]["sha256"], actual_labels_sha)

        # Sample count, class balance, and unique integer IDs in data/contract_test_set.jsonl
        ids = [r["id"] for r in self.test_rows]
        self.assertTrue(all(type(i) is int for i in ids))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(self.test_rows), ct_src["digest"]["num_samples"])
        self.assertEqual(sum(1 for r in self.test_rows if r["label"] == 0), ct_src["digest"]["class_counts"]["FAKE"])
        self.assertEqual(sum(1 for r in self.test_rows if r["label"] == 1), ct_src["digest"]["class_counts"]["REAL"])

        # Zero overlap between contract_test_set and golden/cases.jsonl
        golden_texts = {
            json.loads(line)["input"]["text"].strip().lower()
            for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        test_texts = {r["text"].strip().lower() for r in self.test_rows}
        self.assertEqual(golden_texts & test_texts, set())

        # SEC check: zero real private PII (emails/phones) in contract_test_set.jsonl & dataset_card.json
        raw_card_text = DATASET_CARD_PATH.read_text(encoding="utf-8")
        self.assertIsNone(EMAIL_REGEX.search(raw_card_text), "Email pattern leaked in ml/dataset_card.json")
        self.assertIsNone(PHONE_REGEX.search(raw_card_text), "Phone pattern leaked in ml/dataset_card.json")

        for r in self.test_rows:
            self.assertIsNone(EMAIL_REGEX.search(r["text"]), f"Email pattern leaked in test id={r['id']}")
            self.assertIsNone(PHONE_REGEX.search(r["text"]), f"Phone pattern leaked in test id={r['id']}")


if __name__ == "__main__":
    unittest.main()
