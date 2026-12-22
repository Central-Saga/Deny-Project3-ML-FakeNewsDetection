"""Verification tests for explicit text normalization order across contract, Python, and Kotlin (Issue #71 — TXT-02.01)."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_DIR = ROOT / "ml-contract"
MANIFEST_PATH = CONTRACT_DIR / "model_manifest.json"
TOKENIZER_CONFIG_PATH = CONTRACT_DIR / "tokenizer" / "config.json"
NORMALIZATION_PATH = CONTRACT_DIR / "normalization.json"
KOTLIN_PREPROCESSOR_PATH = (
    ROOT / "android-app" / "app" / "src" / "main" / "java" / "com" / "example" / "fakenewsdetection" / "TextPreprocessor.kt"
)
DEBUG_APK_PATH = ROOT / "android-app" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.evaluate import clean_english_text  # noqa: E402

EXPECTED_ORDER = [
    "lowercase",
    "remove_urls",
    "remove_html",
    "remove_reuters",
    "remove_numbers",
    "delete_punctuation",
    "collapse_whitespace",
]


class TestTextNormalizationOrder(unittest.TestCase):
    def test_normalization_order_is_non_null_and_consistent_across_manifest_tokenizer_and_normalization_json(
        self,
    ) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        tok_cfg = json.loads(TOKENIZER_CONFIG_PATH.read_text(encoding="utf-8"))
        norm_doc = json.loads(NORMALIZATION_PATH.read_text(encoding="utf-8"))

        top_norm = manifest.get("normalization")
        prep_norm = manifest.get("preprocessing", {}).get("normalization")
        tok_norm = tok_cfg.get("normalization")
        text_norm = norm_doc.get("text_normalization")

        for label, obj in (
            ("manifest.normalization", top_norm),
            ("manifest.preprocessing.normalization", prep_norm),
            ("tokenizer/config.json.normalization", tok_norm),
            ("normalization.json.text_normalization", text_norm),
        ):
            self.assertIsInstance(obj, dict, f"{label} must be a non-null dict")
            self.assertGreater(len(obj), 0, f"{label} must be non-empty")

        self.assertEqual(top_norm["steps"], EXPECTED_ORDER)
        self.assertEqual(top_norm["order"], EXPECTED_ORDER)
        self.assertEqual(top_norm["text_steps"], EXPECTED_ORDER)
        self.assertEqual(prep_norm["steps"], EXPECTED_ORDER)
        self.assertEqual(prep_norm["order"], EXPECTED_ORDER)
        self.assertEqual(tok_norm["steps"], EXPECTED_ORDER)
        self.assertEqual(tok_norm["order"], EXPECTED_ORDER)
        self.assertEqual(text_norm["steps"], EXPECTED_ORDER)
        self.assertEqual(text_norm["order"], EXPECTED_ORDER)

        actual_norm_sha = hashlib.sha256(NORMALIZATION_PATH.read_bytes()).hexdigest()
        self.assertEqual(top_norm["params_sha256"], actual_norm_sha)
        self.assertEqual(prep_norm["params_sha256"], actual_norm_sha)
        self.assertEqual(tok_norm["params_sha256"], actual_norm_sha)

    def test_python_and_kotlin_normalization_implementations_follow_declared_order(self) -> None:
        # Order-sensitive PII-free test input: uppercase URL, HTML tag, Reuters tag, numbers, punctuation, extra spaces
        raw = "  (REUTERS) - <p>BREAKING</p> Visit HTTPS://EXAMPLE.INVALID/NEWS/2026 for   2026 report!!!  "
        cleaned = clean_english_text(raw)
        self.assertEqual(cleaned, "breaking visit for report")

        # Verify Kotlin TextPreprocessor.cleanEnglishText executes the exact same 7 operations in the same order
        kotlin_src = KOTLIN_PREPROCESSOR_PATH.read_text(encoding="utf-8")
        fn_start = kotlin_src.index("fun cleanEnglishText(")
        fn_end = kotlin_src.index("fun cleanIndonesianText(", fn_start)
        fn_body = kotlin_src[fn_start:fn_end]

        ordered_markers = [
            "lowercase(",
            "enUrlRegex",
            "enHtmlRegex",
            "enReutersRegex",
            "enNumberRegex",
            "punctuationChars",
            "whitespaceRegex",
        ]
        positions = [fn_body.index(marker) for marker in ordered_markers]
        self.assertEqual(
            positions,
            sorted(positions),
            f"Kotlin cleanEnglishText step order drifted from declared contract: {list(zip(ordered_markers, positions))}",
        )

    def test_apk_assets_carry_updated_normalization_order_in_manifest_and_normalization_json(self) -> None:
        if not DEBUG_APK_PATH.is_file():
            self.skipTest("app-debug.apk not built yet")

        expected_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        expected_norm_sha = hashlib.sha256(NORMALIZATION_PATH.read_bytes()).hexdigest()

        with zipfile.ZipFile(DEBUG_APK_PATH) as zf:
            apk_manifest = json.loads(zf.read("assets/model_manifest.json").decode("utf-8"))
            apk_norm_bytes = zf.read("assets/normalization.json")
            apk_norm_doc = json.loads(apk_norm_bytes.decode("utf-8"))

        self.assertEqual(apk_manifest["normalization"]["steps"], EXPECTED_ORDER)
        self.assertEqual(apk_manifest["normalization"]["order"], EXPECTED_ORDER)
        self.assertEqual(apk_manifest["preprocessing"]["normalization"]["steps"], EXPECTED_ORDER)
        self.assertEqual(apk_manifest["normalization"]["params_sha256"], expected_norm_sha)
        self.assertEqual(apk_norm_doc["text_normalization"]["order"], EXPECTED_ORDER)
        self.assertEqual(hashlib.sha256(apk_norm_bytes).hexdigest(), expected_norm_sha)
        self.assertEqual(apk_manifest, expected_manifest)


if __name__ == "__main__":
    unittest.main()
