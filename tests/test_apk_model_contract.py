"""Verification tests for bundled APK model contract & ONNX Runtime signature (Issue #66 — DEV-01.07, DEV-01.08)."""

from __future__ import annotations

import hashlib
import json
import unittest
import zipfile
from pathlib import Path

import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_DIR = ROOT / "ml-contract"
MANIFEST_PATH = CONTRACT_DIR / "model_manifest.json"
APP_BUILD_GRADLE = ROOT / "android-app" / "app" / "build.gradle.kts"
DEBUG_APK_PATH = ROOT / "android-app" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"

ORT_TYPE_TO_MANIFEST_DTYPE = {
    "tensor(float)": "float32",
    "tensor(double)": "float64",
    "tensor(int64)": "int64",
    "tensor(int32)": "int32",
}


class TestApkModelContract(unittest.TestCase):
    def test_manifest_declares_top_level_model_file_and_matching_sha256(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertIn("model_file", manifest, "model_manifest.json must declare top-level 'model_file'")
        self.assertEqual(manifest["model_file"], "model.onnx")
        self.assertEqual(manifest["model_file"], manifest["model_path"])

        model_path = CONTRACT_DIR / manifest["model_file"]
        self.assertTrue(model_path.is_file(), f"Missing model file: {model_path}")
        actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self.assertEqual(manifest["model_sha256"], actual_sha)
        self.assertEqual(manifest["artifacts"]["model"]["sha256"], actual_sha)

    def test_onnx_model_loads_and_matches_manifest_signature(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        model_path = CONTRACT_DIR / manifest["model_file"]
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

        ort_inputs = session.get_inputs()
        ort_outputs = session.get_outputs()
        self.assertEqual(len(ort_inputs), len(manifest["inputs"]))
        self.assertEqual(len(ort_outputs), len(manifest["outputs"]))

        for ort_in, man_in in zip(ort_inputs, manifest["inputs"]):
            self.assertEqual(ort_in.name, man_in["name"])
            self.assertEqual(list(ort_in.shape), man_in["shape"])
            self.assertEqual(ORT_TYPE_TO_MANIFEST_DTYPE[ort_in.type], man_in["dtype"])

        for ort_out, man_out in zip(ort_outputs, manifest["outputs"]):
            self.assertEqual(ort_out.name, man_out["name"])
            self.assertEqual(list(ort_out.shape), man_out["shape"])
            self.assertEqual(ORT_TYPE_TO_MANIFEST_DTYPE[ort_out.type], man_out["dtype"])

    def test_gradle_defines_sync_ml_assets_task_and_apk_contains_matching_model(self) -> None:
        gradle_text = APP_BUILD_GRADLE.read_text(encoding="utf-8")
        self.assertIn("syncMlAssets", gradle_text)
        self.assertIn("ml-contract", gradle_text)
        self.assertIn("model.onnx", gradle_text)

        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        expected_asset = f"assets/{manifest['model_file']}"
        expected_sha = manifest["model_sha256"]

        if DEBUG_APK_PATH.is_file():
            with zipfile.ZipFile(DEBUG_APK_PATH) as zf:
                names = set(zf.namelist())
                self.assertIn(expected_asset, names, f"{expected_asset} missing from {DEBUG_APK_PATH}")
                apk_sha = hashlib.sha256(zf.read(expected_asset)).hexdigest()
                self.assertEqual(apk_sha, expected_sha, "SHA-256 of assets/model.onnx in APK must match manifest")


if __name__ == "__main__":
    unittest.main()
