"""Verification tests for special token integer IDs across tokenizer config, manifest, and APK (Issue #72 — TXT-02.02)."""

from __future__ import annotations

import gzip
import hashlib
import json
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_DIR = ROOT / "ml-contract"
MANIFEST_PATH = CONTRACT_DIR / "model_manifest.json"
TOKENIZER_CONFIG_PATH = CONTRACT_DIR / "tokenizer" / "config.json"
VECTORIZER_GZ_PATH = CONTRACT_DIR / "tokenizer" / "vectorizer_en_v13.json.gz"
MODEL_CARD_PATH = ROOT / "ml" / "model_card.json"
DEBUG_APK_PATH = ROOT / "android-app" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"

FROZEN_MODEL_SHA256 = "b5b4ade43cd0ae3552d008ed87a48aab19c8a6e24a44ec2b191a0407480bbde6"
FROZEN_GOLDEN_SHA256 = "c16d50861bdffb900a5ccf3b28c8dd92c9f41b58f306da97f57857c41065f93b"
FROZEN_TEST_DIGEST = "32ad0c1effacd28df28d65137d1250261fb320f57653f6f84fa8e7eb3dceeb8f"


class TestSpecialTokensContract(unittest.TestCase):
    def test_special_tokens_non_empty_with_unique_non_negative_integer_ids(self) -> None:
        tok_cfg = json.loads(TOKENIZER_CONFIG_PATH.read_text(encoding="utf-8"))
        special_tokens = tok_cfg.get("special_tokens")

        self.assertIsInstance(special_tokens, dict, "tokenizer/config.json must declare dict 'special_tokens'")
        self.assertGreaterEqual(len(special_tokens), 2, "special_tokens must contain at least 2 entries")
        self.assertIn("<PAD>", special_tokens)
        self.assertIn("<UNK>", special_tokens)

        seen_ids: set[int] = set()
        for token, token_id in special_tokens.items():
            self.assertIsInstance(token, str)
            self.assertGreater(len(token.strip()), 0)
            self.assertIs(type(token_id), int, f"Token {token!r} ID must be pure int, got {type(token_id)}")
            self.assertGreaterEqual(token_id, 0, f"Token {token!r} ID must be non-negative")
            self.assertNotIn(token_id, seen_ids, f"Duplicate special token ID: {token_id}")
            seen_ids.add(token_id)

        with gzip.open(VECTORIZER_GZ_PATH, "rt", encoding="utf-8") as f:
            vec_cfg = json.load(f)
        active_word_ids = set(vec_cfg["word"]["vocabulary"].values())
        self.assertEqual(
            seen_ids & active_word_ids,
            set(),
            "Special token IDs must not collide with active word_tfidf vocabulary indices",
        )

    def test_special_tokens_consistent_across_tokenizer_config_and_model_manifest(self) -> None:
        tok_cfg = json.loads(TOKENIZER_CONFIG_PATH.read_text(encoding="utf-8"))
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

        tok_special = tok_cfg["special_tokens"]
        self.assertEqual(manifest.get("special_tokens"), tok_special)
        self.assertEqual(manifest.get("preprocessing", {}).get("special_tokens"), tok_special)

        actual_cfg_sha = hashlib.sha256(TOKENIZER_CONFIG_PATH.read_bytes()).hexdigest()
        cfg_entries = [
            item
            for item in manifest["artifacts"]["preprocessing"]
            if item.get("path") == "tokenizer/config.json"
        ]
        self.assertEqual(len(cfg_entries), 1)
        self.assertEqual(cfg_entries[0]["sha256"], actual_cfg_sha)
        self.assertEqual(cfg_entries[0]["size_bytes"], TOKENIZER_CONFIG_PATH.stat().st_size)

    def test_apk_manifest_bundles_matching_special_tokens_and_frozen_hashes_intact(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        model_card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))

        self.assertEqual(manifest["model_sha256"], FROZEN_MODEL_SHA256)
        self.assertEqual(manifest["golden_sha256"], FROZEN_GOLDEN_SHA256)
        self.assertEqual(model_card["test_digest"], FROZEN_TEST_DIGEST)

        if not DEBUG_APK_PATH.is_file():
            self.skipTest("app-debug.apk not built yet")

        with zipfile.ZipFile(DEBUG_APK_PATH) as zf:
            apk_manifest = json.loads(zf.read("assets/model_manifest.json").decode("utf-8"))

        self.assertEqual(apk_manifest.get("special_tokens"), manifest["special_tokens"])
        self.assertEqual(apk_manifest.get("preprocessing", {}).get("special_tokens"), manifest["special_tokens"])
        self.assertEqual(apk_manifest, manifest)


if __name__ == "__main__":
    unittest.main()
