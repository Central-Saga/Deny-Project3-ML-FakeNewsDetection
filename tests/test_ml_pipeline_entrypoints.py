"""Verification tests for ML pipeline entrypoints, requirements.txt, and CI emulator script (Issue #50)."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS_PATH = ROOT / "requirements.txt"
ML_DIR = ROOT / "ml"
EMULATOR_SCRIPT_PATH = ROOT / ".github" / "scripts" / "run-emulator-tests.sh"
ANDROID_WORKFLOW_PATH = ROOT / ".github" / "workflows" / "android.yml"


class TestMlPipelineEntrypoints(unittest.TestCase):
    def test_requirements_txt_exists_non_empty_and_pinned(self) -> None:
        self.assertTrue(REQUIREMENTS_PATH.is_file(), f"Missing {REQUIREMENTS_PATH}")
        raw = REQUIREMENTS_PATH.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), "requirements.txt must not have UTF-8 BOM")
        lines = [
            ln.strip()
            for ln in raw.decode("utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        self.assertGreaterEqual(len(lines), 6, "requirements.txt must list core ML dependencies")

        pin_re = re.compile(r"^[A-Za-z0-9_.-]+==[A-Za-z0-9_.+-]+$")
        pkgs: set[str] = set()
        for ln in lines:
            self.assertRegex(ln, pin_re, f"Dependency must be pinned with '==': {ln}")
            pkgs.add(ln.split("==", 1)[0].lower())

        for required_pkg in ("numpy", "pandas", "scikit-learn", "onnx", "onnxruntime"):
            self.assertIn(required_pkg, pkgs, f"Missing required ML package: {required_pkg}")

    def test_all_four_ml_entrypoints_exist_compile_and_expose_cli_help(self) -> None:
        self.assertTrue((ML_DIR / "__init__.py").is_file(), "ml/__init__.py must exist")
        for script_name in ("prepare.py", "train.py", "evaluate.py", "export.py"):
            script_path = ML_DIR / script_name
            self.assertTrue(script_path.is_file(), f"Missing entrypoint: {script_path}")
            src = script_path.read_text(encoding="utf-8")
            self.assertGreater(len(src.strip()), 100, f"Entrypoint looks empty/stub: {script_path}")
            ast.parse(src, filename=str(script_path))

            proc = subprocess.run(
                [sys.executable, str(script_path), "--help"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"{script_name} --help failed: {proc.stderr}")
            self.assertIn("usage:", proc.stdout.lower())

    def test_ml_entrypoints_verify_mode_passes_against_repo_artifacts(self) -> None:
        for module_name in ("ml.prepare", "ml.train", "ml.evaluate", "ml.export"):
            proc = subprocess.run(
                [sys.executable, "-m", module_name, "--verify-only"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"python -m {module_name} --verify-only failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )

    def test_ci_emulator_runner_uses_single_line_script_and_valid_shell(self) -> None:
        self.assertTrue(EMULATOR_SCRIPT_PATH.is_file(), f"Missing {EMULATOR_SCRIPT_PATH}")
        raw = EMULATOR_SCRIPT_PATH.read_bytes()
        self.assertNotIn(b"\r", raw, "run-emulator-tests.sh must use LF line endings (no CRLF)")
        script_text = raw.decode("utf-8")
        self.assertTrue(script_text.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("set -euo pipefail", script_text)
        self.assertIn("connectedDebugAndroidTest", script_text)

        wf_text = ANDROID_WORKFLOW_PATH.read_text(encoding="utf-8")
        self.assertIn("reactivecircus/android-emulator-runner@v2", wf_text)
        self.assertIn("script: bash ../.github/scripts/run-emulator-tests.sh", wf_text)
        self.assertNotIn("script: |", wf_text)


if __name__ == "__main__":
    unittest.main()
