"""Verification tests for preprocessing_version & normalization parameters (Issue #70 — ML-05.03)."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import unittest
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_DIR = ROOT / "ml-contract"
MANIFEST_PATH = CONTRACT_DIR / "model_manifest.json"
TOKENIZER_CONFIG_PATH = CONTRACT_DIR / "tokenizer" / "config.json"
VECTORIZER_GZ_PATH = CONTRACT_DIR / "tokenizer" / "vectorizer_en_v13.json.gz"
NORMALIZATION_PATH = CONTRACT_DIR / "normalization.json"
DEBUG_APK_PATH = ROOT / "android-app" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"


def _assert_all_numbers_finite(test: unittest.TestCase, obj: Any, path: str = "$") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        test.assertTrue(math.isfinite(float(obj)), f"Non-finite number at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_numbers_finite(test, v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_numbers_finite(test, item, f"{path}[{idx}]")


class TestPreprocessingContract(unittest.TestCase):
    def test_manifest_declares_preprocessing_version_and_normalization_metadata(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

        preproc_version = manifest.get("preprocessing_version")
        self.assertIsInstance(preproc_version, str, "manifest must declare string 'preprocessing_version'")
        self.assertGreater(len(preproc_version.strip()), 0)

        norm = manifest.get("normalization")
        self.assertIsInstance(norm, dict, "manifest must declare dict 'normalization'")
        self.assertGreater(len(norm), 0)
        self.assertEqual(norm.get("preprocessing_version"), preproc_version)
        self.assertEqual(norm.get("params_file"), "normalization.json")
        self.assertEqual(norm.get("norm"), "l2")
        self.assertTrue(norm.get("sublinear_tf"))

        actual_norm_sha = hashlib.sha256(NORMALIZATION_PATH.read_bytes()).hexdigest()
        self.assertEqual(norm.get("params_sha256"), actual_norm_sha)

        # Preserve prior contracts (#66, #67)
        self.assertEqual(manifest.get("model_file"), "model.onnx")
        self.assertTrue(manifest.get("model_sha256"))
        self.assertTrue(manifest.get("golden_version"))

    def test_normalization_json_matches_actual_tokenizer_and_is_all_finite(self) -> None:
        raw_bytes = NORMALIZATION_PATH.read_bytes()
        self.assertFalse(raw_bytes.startswith(b"\xef\xbb\xbf"), "normalization.json must not have UTF-8 BOM")
        norm_doc = json.loads(raw_bytes.decode("utf-8"))
        _assert_all_numbers_finite(self, norm_doc)

        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        tok_cfg = json.loads(TOKENIZER_CONFIG_PATH.read_text(encoding="utf-8"))

        self.assertEqual(norm_doc["preprocessing_version"], manifest["preprocessing_version"])
        self.assertEqual(tok_cfg.get("preprocessing_version"), manifest["preprocessing_version"])
        self.assertEqual(
            tok_cfg["normalization"]["params_sha256"],
            hashlib.sha256(raw_bytes).hexdigest(),
        )

        with gzip.open(VECTORIZER_GZ_PATH, "rt", encoding="utf-8") as f:
            vec_cfg = json.load(f)

        feat = norm_doc["feature_normalization"]
        self.assertEqual(feat["norm"], "l2")
        self.assertEqual(feat["word_tfidf"]["vocab_size"], len(vec_cfg["word"]["vocabulary"]))
        self.assertEqual(feat["char_tfidf"]["vocab_size"], len(vec_cfg["char"]["vocabulary"]))
        self.assertEqual(feat["tokenizer_sha256"], hashlib.sha256(VECTORIZER_GZ_PATH.read_bytes()).hexdigest())

    def test_apk_bundles_updated_manifest_and_normalization_params(self) -> None:
        if not DEBUG_APK_PATH.is_file():
            self.skipTest("app-debug.apk not built yet")

        expected_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        expected_norm_sha = hashlib.sha256(NORMALIZATION_PATH.read_bytes()).hexdigest()

        with zipfile.ZipFile(DEBUG_APK_PATH) as zf:
            names = set(zf.namelist())
            self.assertIn("assets/model_manifest.json", names)
            self.assertIn("assets/normalization.json", names)

            apk_manifest = json.loads(zf.read("assets/model_manifest.json").decode("utf-8"))
            self.assertEqual(apk_manifest.get("preprocessing_version"), expected_manifest["preprocessing_version"])
            self.assertEqual(apk_manifest.get("normalization"), expected_manifest["normalization"])

            apk_norm_sha = hashlib.sha256(zf.read("assets/normalization.json")).hexdigest()
            self.assertEqual(apk_norm_sha, expected_norm_sha)


if __name__ == "__main__":
    unittest.main()
