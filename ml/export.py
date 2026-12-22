"""ml/export.py — Canonical ONNX contract export & SHA-256 verification entrypoint (ML-10.09).

Delegates contract generation to `src/build_ml_contract.py` and supports
`--verify-only` to check SHA-256 digests and contract artifact completeness
without modifying committed production files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import build_ml_contract  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export and verify deterministic ONNX ML contract artifacts in ml-contract/."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "ml-contract",
        help="Target contract directory containing model.onnx, labels.txt, golden/, tokenizer/, and manifest.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify SHA-256 digests and contract files without regenerating artifacts.",
    )
    return parser


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_contract_export(contract_dir: Path) -> int:
    manifest_path = contract_dir / "model_manifest.json"
    if not manifest_path.is_file():
        print(f"[export] Missing manifest: {manifest_path}", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    checks = [
        (contract_dir / manifest["model_path"], manifest["model_sha256"]),
        (contract_dir / manifest["labels_path"], manifest["labels_sha256"]),
        (contract_dir / manifest["golden_path"], manifest["golden_sha256"]),
    ]
    for prep in manifest["artifacts"]["preprocessing"]:
        checks.append((contract_dir / prep["path"], prep["sha256"]))

    for file_path, expected_sha in checks:
        if not file_path.is_file():
            print(f"[export] Missing artifact: {file_path}", file=sys.stderr)
            return 1
        actual_sha = sha256_file(file_path)
        if actual_sha != expected_sha:
            print(
                f"[export] SHA-256 mismatch for {file_path}: expected {expected_sha}, got {actual_sha}",
                file=sys.stderr,
            )
            return 1

    print(
        json.dumps(
            {
                "status": "verified",
                "model_name": manifest["model_name"],
                "model_version": manifest["model_version"],
                "artifacts_verified": len(checks),
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify_only:
        return verify_contract_export(args.output_dir)

    old_argv = sys.argv
    try:
        sys.argv = ["build_ml_contract.py"]
        rc = build_ml_contract.main()
        return 0 if rc is None else int(rc)
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    raise SystemExit(main())
