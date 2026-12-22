"""Automated PII hygiene verification suite (Issue #49 — ML-02.08).

Ensures 0 literal emails or Indonesian phone numbers exist in any git-tracked
dataset, fixture, tokenizer vocabulary, documentation, or source file.
"""

from __future__ import annotations

import gzip
import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}")
PHONE_ID_RE = re.compile(r"(?<![0-9a-fA-F.])(?:\+62|08)[0-9]{8,}\b")

BINARY_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".onnx",
    ".jar",
    ".zip",
    ".gz",
    ".ico",
    ".ttf",
    ".otf",
}


class TestPiiHygiene(unittest.TestCase):
    def test_zero_literal_email_or_indonesian_phone_in_git_tracked_files(self) -> None:
        tracked = subprocess.check_output(
            ["git", "ls-files"], cwd=str(ROOT), text=True
        ).splitlines()
        self.assertGreater(len(tracked), 0)

        hits: list[str] = []
        for rel in tracked:
            path = ROOT / rel
            if not path.is_file() or path.suffix.lower() in BINARY_EXTENSIONS:
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for idx, line in enumerate(content.splitlines(), 1):
                if EMAIL_RE.search(line):
                    hits.append(f"{rel}:{idx} [email]")
                if PHONE_ID_RE.search(line):
                    hits.append(f"{rel}:{idx} [phone]")

        self.assertEqual(hits, [], f"PII literals found in git-tracked files: {hits}")

    def test_zero_pii_tokens_in_compressed_tokenizer_vocabularies(self) -> None:
        gz_files = [
            ROOT / "ml-contract" / "tokenizer" / "vectorizer_en_v13.json.gz",
            ROOT / "android-app" / "app" / "src" / "main" / "assets" / "fake_news_model_en_v13.json.gz",
            ROOT / "android-app" / "app" / "src" / "main" / "assets" / "fake_news_model_id_political_v3.json.gz",
        ]
        checked = 0
        hits: list[str] = []
        for gz_path in gz_files:
            if not gz_path.is_file():
                continue
            checked += 1
            with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
                data = json.load(fh)

            def scan(obj: object) -> None:
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if isinstance(k, str) and (EMAIL_RE.search(k) or PHONE_ID_RE.search(k)):
                            hits.append(f"{gz_path.name}:{k[:3]}***")
                        scan(v)
                elif isinstance(obj, list):
                    for item in obj:
                        if isinstance(item, str) and (EMAIL_RE.search(item) or PHONE_ID_RE.search(item)):
                            hits.append(f"{gz_path.name}:{item[:3]}***")

            scan(data)

        self.assertGreaterEqual(checked, 1, "Expected at least 1 compressed tokenizer vocabulary")
        self.assertEqual(hits, [], f"PII tokens found in tokenizer vocabularies: {hits}")

    def test_zero_pii_in_dataset_splits_and_golden_cases(self) -> None:
        targets = [
            ROOT / "data" / "splits" / "train.csv",
            ROOT / "data" / "splits" / "val.csv",
            ROOT / "data" / "splits" / "test.csv",
            ROOT / "data" / "contract_test_set.jsonl",
            ROOT / "ml-contract" / "golden" / "cases.jsonl",
        ]
        hits: list[str] = []
        for path in targets:
            self.assertTrue(path.is_file(), f"Missing dataset/golden file: {path}")
            for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if EMAIL_RE.search(line):
                    hits.append(f"{path.name}:{idx} [email]")
                if PHONE_ID_RE.search(line):
                    hits.append(f"{path.name}:{idx} [phone]")

        self.assertEqual(hits, [], f"PII found in splits/golden files: {hits}")


if __name__ == "__main__":
    unittest.main()
