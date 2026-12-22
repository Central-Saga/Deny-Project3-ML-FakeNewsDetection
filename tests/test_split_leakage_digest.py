"""Verification tests for test_digest lock & zero cross-split leakage (Issue #68 — ML-04.10)."""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT / "data" / "splits"
MODEL_CARD_PATH = ROOT / "ml" / "model_card.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.prepare import REQUIRED_SPLIT_COLUMNS, check_splits_and_digest, compute_test_digest  # noqa: E402

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_DIGEST_PREFIX = "32ad0c1effac"


class TestSplitLeakageAndDigest(unittest.TestCase):
    def test_model_card_test_digest_matches_sorted_test_ids_sha256(self) -> None:
        model_card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
        self.assertIn("test_digest", model_card, "ml/model_card.json must declare top-level 'test_digest'")

        card_digest = model_card["test_digest"]
        self.assertIsInstance(card_digest, str)
        self.assertIsNotNone(SHA256_RE.match(card_digest), f"Invalid SHA-256 hex in test_digest: {card_digest!r}")
        self.assertTrue(
            card_digest.startswith(EXPECTED_DIGEST_PREFIX),
            f"Expected test_digest prefix {EXPECTED_DIGEST_PREFIX}, got {card_digest}",
        )

        computed = compute_test_digest(SPLITS_DIR / "test.csv")
        self.assertEqual(card_digest, computed)

    def test_splits_have_required_columns_and_zero_id_sha256_group_overlap(self) -> None:
        result = check_splits_and_digest(SPLITS_DIR, MODEL_CARD_PATH)
        self.assertTrue(result["match"])
        self.assertEqual(result["overlaps"], {"id": 0, "sha256": 0, "group": 0})
        self.assertEqual(result["counts"]["test"], 60)

        for name in ("train", "val", "test"):
            with (SPLITS_DIR / f"{name}.csv").open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for col in REQUIRED_SPLIT_COLUMNS:
                    self.assertIn(col, reader.fieldnames or [], f"Missing column '{col}' in {name}.csv")

    def test_ml_prepare_check_split_cli_exits_zero_and_detects_mismatch(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "ml.prepare", "--check-split"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"python -m ml.prepare --check-split failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("MATCH=True", proc.stdout)
        self.assertIn(EXPECTED_DIGEST_PREFIX, proc.stdout)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tmp_splits = tmp / "splits"
            shutil.copytree(SPLITS_DIR, tmp_splits)

            # 1. Tampered test_digest must be rejected
            bad_card_path = tmp / "model_card.json"
            card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
            card["test_digest"] = "0" * 64
            bad_card_path.write_text(json.dumps(card), encoding="utf-8")
            with self.assertRaises(ValueError):
                check_splits_and_digest(tmp_splits, bad_card_path)

            # 2. Cross-split sha256 leakage must be rejected
            with (tmp_splits / "test.csv").open("r", encoding="utf-8", newline="") as f:
                test_rows = list(csv.DictReader(f))
            with (tmp_splits / "train.csv").open("r", encoding="utf-8", newline="") as f:
                train_reader = csv.DictReader(f)
                fieldnames = list(train_reader.fieldnames or [])
                train_rows = list(train_reader)
            train_rows[0]["sha256"] = test_rows[0]["sha256"]
            with (tmp_splits / "train.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(train_rows)

            with self.assertRaises(ValueError):
                check_splits_and_digest(tmp_splits, MODEL_CARD_PATH)


if __name__ == "__main__":
    unittest.main()
