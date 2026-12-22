"""Verification tests for max_length, truncation, and padding policies (Issue #73 — TXT-02.03)."""

from __future__ import annotations

import hashlib
import json
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_DIR = ROOT / "ml-contract"
MANIFEST_PATH = CONTRACT_DIR / "model_manifest.json"
TOKENIZER_CONFIG_PATH = CONTRACT_DIR / "tokenizer" / "config.json"
MODEL_CARD_PATH = ROOT / "ml" / "model_card.json"
DEBUG_APK_PATH = ROOT / "android-app" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"

FROZEN_MODEL_SHA256 = "b5b4ade43cd0ae3552d008ed87a48aab19c8a6e24a44ec2b191a0407480bbde6"
FROZEN_GOLDEN_SHA256 = "c16d50861bdffb900a5ccf3b28c8dd92c9f41b58f306da97f57857c41065f93b"
FROZEN_TEST_DIGEST = "32ad0c1effacd28df28d65137d1250261fb320f57653f6f84fa8e7eb3dceeb8f"


class TestTruncationPolicyContract(unittest.TestCase):
    def test_truncation_policy_fields_non_null_and_valid_types(self) -> None:
        tok_cfg = json.loads(TOKENIZER_CONFIG_PATH.read_text(encoding="utf-8"))

        max_length = tok_cfg.get("max_length")
        truncation = tok_cfg.get("truncation")
        padding = tok_cfg.get("padding")

        self.assertIs(type(max_length), int, f"max_length must be pure int, got {type(max_length)}")
        self.assertGreater(max_length, 0, "max_length must be > 0")
        self.assertIsInstance(truncation, str, f"truncation must be str, got {type(truncation)}")
        self.assertGreater(len(truncation.strip()), 0, "truncation must be non-empty")
        self.assertIsInstance(padding, str, f"padding must be str, got {type(padding)}")
        self.assertGreater(len(padding.strip()), 0, "padding must be non-empty")

    def test_truncation_policy_consistent_across_tokenizer_config_and_model_manifest(self) -> None:
        tok_cfg = json.loads(TOKENIZER_CONFIG_PATH.read_text(encoding="utf-8"))
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        prep = manifest.get("preprocessing", {})

        for key in ("max_length", "truncation", "padding"):
            self.assertEqual(manifest.get(key), tok_cfg[key], f"Top-level manifest[{key!r}] mismatch")
            self.assertEqual(prep.get(key), tok_cfg[key], f"manifest.preprocessing[{key!r}] mismatch")

        actual_cfg_sha = hashlib.sha256(TOKENIZER_CONFIG_PATH.read_bytes()).hexdigest()
        cfg_entries = [
            item
            for item in manifest["artifacts"]["preprocessing"]
            if item.get("path") == "tokenizer/config.json"
        ]
        self.assertEqual(len(cfg_entries), 1)
        self.assertEqual(cfg_entries[0]["sha256"], actual_cfg_sha)
        self.assertEqual(cfg_entries[0]["size_bytes"], TOKENIZER_CONFIG_PATH.stat().st_size)

    def test_apk_manifest_bundles_matching_truncation_policy_and_frozen_hashes_intact(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        model_card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))

        self.assertEqual(manifest["model_sha256"], FROZEN_MODEL_SHA256)
        self.assertEqual(manifest["golden_sha256"], FROZEN_GOLDEN_SHA256)
        self.assertEqual(model_card["test_digest"], FROZEN_TEST_DIGEST)
        self.assertEqual(
            manifest["special_tokens"],
            {"<PAD>": 100000, "<UNK>": 100001, "<BOS>": 100002, "<EOS>": 100003},
        )

        if not DEBUG_APK_PATH.is_file():
            self.skipTest("app-debug.apk not built yet")

        with zipfile.ZipFile(DEBUG_APK_PATH) as zf:
            apk_manifest = json.loads(zf.read("assets/model_manifest.json").decode("utf-8"))

        for key in ("max_length", "truncation", "padding"):
            self.assertEqual(apk_manifest.get(key), manifest[key])
            self.assertEqual(apk_manifest.get("preprocessing", {}).get(key), manifest[key])
        self.assertEqual(apk_manifest, manifest)


if __name__ == "__main__":
    unittest.main()
