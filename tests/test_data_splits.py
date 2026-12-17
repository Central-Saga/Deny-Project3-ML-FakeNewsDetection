"""Automated Dataset Split & Anti-Leakage verification suite (Issue #38 — 8 indicators).

Compatible with both `pytest` and `python -m unittest -v tests/test_data_splits.py`.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT / "data" / "splits"
LABELS_PATH = ROOT / "ml-contract" / "labels.txt"
GOLDEN_PATH = ROOT / "ml-contract" / "golden" / "cases.jsonl"
TEST_SPLIT_JSONL = ROOT / "data" / "contract_test_set.jsonl"
TEST_PREDICTIONS_CSV = ROOT / "reports" / "test_predictions.csv"

sys.path.insert(0, str(ROOT / "src"))
from build_splits import (  # noqa: E402
    CSV_COLUMNS,
    NEAR_DUP_THRESHOLD,
    build_raw_pools,
    build_splits,
    count_cross_split_near_duplicates,
    resolve_near_duplicates,
    sha256_file,
    sha256_text,
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
INVALID_STRINGS = {"", "nan", "none", "null", "n/a", "todo", "tbd"}


class TestDataSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.contract_labels = [
            line.strip()
            for line in LABELS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.summary = json.loads((SPLITS_DIR / "split_summary.json").read_text(encoding="utf-8"))
        cls.splits: dict[str, list[dict[str, str]]] = {}
        for name in ("train", "val", "test"):
            with (SPLITS_DIR / f"{name}.csv").open("r", encoding="utf-8", newline="") as f:
                cls.splits[name] = list(csv.DictReader(f))

    def test_split_files_exist_with_required_columns_and_tracked_in_git(self) -> None:
        for name in ("train", "val", "test"):
            path = SPLITS_DIR / f"{name}.csv"
            self.assertTrue(path.exists(), f"Missing split file: {path}")
            self.assertGreater(path.stat().st_size, 0, f"Empty split file: {path}")
            with path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, CSV_COLUMNS)

            # Ensure file is NOT ignored by .gitignore
            proc = subprocess.run(
                ["git", "check-ignore", str(path.relative_to(ROOT))],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0, f"{path} is ignored by .gitignore: {proc.stdout}")

    def test_labels_strictly_within_contract_and_balanced_across_splits(self) -> None:
        allowed = set(self.contract_labels)
        for name, rows in self.splits.items():
            seen = set()
            for idx, r in enumerate(rows, start=1):
                self.assertIn(r["label"], allowed, f"{name}.csv row {idx}: out-of-contract label {r['label']!r}")
                seen.add(r["label"])
            self.assertEqual(seen, allowed, f"{name}.csv does not contain all contract classes")

    def test_no_invalid_rows_empty_fields_or_malformed_hashes(self) -> None:
        for name, rows in self.splits.items():
            for idx, r in enumerate(rows, start=1):
                for col in CSV_COLUMNS:
                    val = (r.get(col) or "").strip()
                    self.assertNotIn(val.lower(), INVALID_STRINGS, f"{name}.csv row {idx}: invalid {col}={r.get(col)!r}")
                self.assertIsNotNone(SHA256_RE.match(r["sha256"]), f"{name}.csv row {idx}: invalid sha256 {r['sha256']!r}")
                self.assertTrue(r["group"].strip(), f"{name}.csv row {idx}: empty group")
                self.assertTrue(r["template"].strip(), f"{name}.csv row {idx}: empty template")

    def test_zero_overlap_for_id_sha256_group_and_template_across_splits(self) -> None:
        sets_by_col: dict[str, dict[str, set[str]]] = {
            col: {} for col in ("id", "sha256", "group", "template")
        }
        for name, rows in self.splits.items():
            ids = [r["id"] for r in rows]
            hashes = [r["sha256"] for r in rows]
            self.assertEqual(len(ids), len(set(ids)), f"Duplicate id inside {name}.csv")
            self.assertEqual(len(hashes), len(set(hashes)), f"Duplicate sha256 inside {name}.csv")
            sets_by_col["id"][name] = set(ids)
            sets_by_col["sha256"][name] = set(hashes)
            sets_by_col["group"][name] = {r["group"] for r in rows}
            sets_by_col["template"][name] = {r["template"] for r in rows}

        for col in ("id", "sha256", "group", "template"):
            for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
                overlap = sets_by_col[col][a] & sets_by_col[col][b]
                self.assertEqual(overlap, set(), f"Overlap on '{col}' between {a} and {b}: {overlap}")

        # Zero golden leakage in train/val
        golden_hashes = {
            sha256_text(json.loads(line)["input"]["text"])
            for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        self.assertEqual((sets_by_col["sha256"]["train"] | sets_by_col["sha256"]["val"]) & golden_hashes, set())

    def test_near_duplicate_candidates_resolved_before_evaluation(self) -> None:
        nd = self.summary["near_duplicate_policy"]
        self.assertGreaterEqual(nd["candidates_detected_and_resolved"], 1)
        self.assertEqual(nd["cross_split_near_duplicates_remaining"], 0)

        train_raw, val_raw, test_raw = build_raw_pools()
        train_clean, _ = resolve_near_duplicates(train_raw, NEAR_DUP_THRESHOLD)
        val_clean, _ = resolve_near_duplicates(val_raw, NEAR_DUP_THRESHOLD)
        test_clean, _ = resolve_near_duplicates(test_raw, NEAR_DUP_THRESHOLD)

        self.assertEqual(count_cross_split_near_duplicates(train_clean, val_clean, NEAR_DUP_THRESHOLD), 0)
        self.assertEqual(count_cross_split_near_duplicates(train_clean, test_clean, NEAR_DUP_THRESHOLD), 0)
        self.assertEqual(count_cross_split_near_duplicates(val_clean, test_clean, NEAR_DUP_THRESHOLD), 0)

    def test_test_split_exact_parity_with_predictions_and_deterministic_reproducibility(self) -> None:
        # Exact parity with reports/test_predictions.csv & data/contract_test_set.jsonl
        with TEST_PREDICTIONS_CSV.open("r", encoding="utf-8", newline="") as f:
            pred_ids = [r["id"] for r in csv.DictReader(f)]
        jsonl_ids = [
            str(json.loads(line)["id"])
            for line in TEST_SPLIT_JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        test_ids = [r["id"] for r in self.splits["test"]]

        self.assertEqual(test_ids, pred_ids)
        self.assertEqual(test_ids, jsonl_ids)

        # SHA-256 matches split_summary.json
        for name in ("train", "val", "test"):
            self.assertEqual(
                sha256_file(SPLITS_DIR / f"{name}.csv"),
                self.summary["splits"][name]["sha256"],
            )

        # Deterministic byte-for-byte reproducibility when rebuilt to a temp directory
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            build_splits(tmp_path)
            for name in ("train", "val", "test"):
                self.assertEqual(
                    (SPLITS_DIR / f"{name}.csv").read_bytes(),
                    (tmp_path / f"{name}.csv").read_bytes(),
                    f"Non-deterministic rebuild for {name}.csv",
                )


if __name__ == "__main__":
    unittest.main()
