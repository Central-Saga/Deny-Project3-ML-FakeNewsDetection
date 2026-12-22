"""build_ml_contract.py — Bangun kontrak ML deterministik di ml-contract/.

Menghasilkan secara reproducible:
  - ml-contract/model.onnx                       (2-class probability head [1, 2], opset 17)
  - ml-contract/labels.txt                       (0=FAKE, 1=REAL)
  - ml-contract/tokenizer/vectorizer_en_v13.json.gz
  - ml-contract/tokenizer/config.json
  - ml-contract/golden/cases.jsonl               (20 kasus dieksekusi langsung dari model.onnx)
  - ml-contract/model_manifest.json              (metadata lengkap + digest SHA-256 terverifikasi)

Penggunaan:
  python src/build_ml_contract.py
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluate import (  # noqa: E402
    PUNCTUATION_CHARS,
    clean_english_text,
    create_english_char_counts,
    create_english_word_counts,
    create_tfidf_vector,
)

SCHEMA_VERSION = "1.0.0"
CONTRACT_VERSION = "1.0.0"
MODEL_NAME = "fake_news_detection_en_v13"
MODEL_VERSION = "1.3.0"
GOLDEN_VERSION = MODEL_VERSION
PREPROCESSING_VERSION = MODEL_VERSION
SPECIAL_TOKENS_RESERVED_OFFSET = 100000
SPECIAL_TOKENS: dict[str, int] = {
    "<PAD>": 100000,
    "<UNK>": 100001,
    "<BOS>": 100002,
    "<EOS>": 100003,
}
MAX_LENGTH = 512
TRUNCATION_POLICY = "right"
PADDING_POLICY = "right"
SEED = 42
LABELS = ["FAKE", "REAL"]
MARGIN_THRESHOLD = 0.20
# sigmoid(0.20) = 1 / (1 + exp(-0.20)) = 0.549833997312478
CONFIDENCE_THRESHOLD = round(float(1.0 / (1.0 + np.exp(-MARGIN_THRESHOLD))), 6)
ATOL = 1e-4
RTOL = 1e-3

# 20 clean, PII-free representative English news cases:
#   - 8 clear FAKE (class 0)
#   - 8 clear REAL (class 1)
#   - 4 borderline/abstain (|score| < 0.20 => max(prob) < 0.549834)
GOLDEN_CASES_RAW: list[dict[str, Any]] = [
    # --- Clear FAKE (ids 1..8) ---
    {
        "id": 1,
        "category": "clear_fake",
        "text": (
            "BREAKING BOMBSHELL: Secret underground alien base discovered beneath "
            "Washington DC and mainstream media is hiding the shocking truth from patriots!"
        ),
    },
    {
        "id": 2,
        "category": "clear_fake",
        "text": (
            "WATCH: Doctors are FURIOUS because this one bizarre miracle drink cures "
            "every disease overnight and Big Pharma wants it banned immediately!"
        ),
    },
    {
        "id": 3,
        "category": "clear_fake",
        "text": (
            "EXPOSED: Leaked secret emails prove globalist elites are using 5G towers "
            "and microchips to control the minds of ordinary citizens!"
        ),
    },
    {
        "id": 4,
        "category": "clear_fake",
        "text": (
            "SHOCKING VIDEO: Chemtrails sprayed by secret unmarked planes are actually "
            "a government mind control experiment, anonymous insider reveals!"
        ),
    },
    {
        "id": 5,
        "category": "clear_fake",
        "text": (
            "UNBELIEVABLE: Moon landing was completely faked on a Hollywood soundstage "
            "and NASA employees just confessed everything before deleting the post!"
        ),
    },
    {
        "id": 6,
        "category": "clear_fake",
        "text": (
            "MUST SHARE BEFORE DELETED: Billionaire cabal secretly controls every bank "
            "on Earth and plans to replace all paper money with tracking chips next week!"
        ),
    },
    {
        "id": 7,
        "category": "clear_fake",
        "text": (
            "OUTRAGEOUS: Drinking industrial bleach mixed with lemon juice cures every "
            "viral infection in 24 hours, fake doctors claim on viral social media post!"
        ),
    },
    {
        "id": 8,
        "category": "clear_fake",
        "text": (
            "COVER-UP EXPOSED: Time travelers from the year 2099 secretly met with world "
            "leaders at a hidden mountain bunker, conspiracy blog claims without evidence!"
        ),
    },
    # --- Clear REAL (ids 9..16) ---
    {
        "id": 9,
        "category": "clear_real",
        "text": (
            "WASHINGTON - The U.S. Senate approved a bipartisan federal budget bill on "
            "Thursday, lawmakers said in a statement after months of negotiations between "
            "Republican and Democratic leaders."
        ),
    },
    {
        "id": 10,
        "category": "clear_real",
        "text": (
            "LONDON - Britain central bank held interest rates steady on Thursday as "
            "policymakers monitored inflation and economic growth, officials said in a statement."
        ),
    },
    {
        "id": 11,
        "category": "clear_real",
        "text": (
            "GENEVA - The United Nations refugee agency said on Tuesday that humanitarian "
            "funding shortfalls have affected aid operations across several regions, "
            "according to an official report."
        ),
    },
    {
        "id": 12,
        "category": "clear_real",
        "text": (
            "BRUSSELS - European Union trade ministers met on Wednesday to discuss tariff "
            "reductions and digital commerce regulations, a European Commission spokeswoman said."
        ),
    },
    {
        "id": 13,
        "category": "clear_real",
        "text": (
            "TOKYO - Japan Ministry of Finance reported on Monday that exports rose in the "
            "third quarter, supported by stronger overseas demand for automobiles and "
            "industrial machinery."
        ),
    },
    {
        "id": 14,
        "category": "clear_real",
        "text": (
            "BERLIN - German coalition lawmakers reached an agreement on Thursday to expand "
            "renewable energy grid capacity, the Economy Ministry said in a statement."
        ),
    },
    {
        "id": 15,
        "category": "clear_real",
        "text": (
            "OTTAWA - Canadian trade officials said on Friday that bilateral talks on "
            "agricultural tariffs will resume next month, according to a government spokesperson."
        ),
    },
    {
        "id": 16,
        "category": "clear_real",
        "text": (
            "PARIS - France finance ministry lowered its annual fiscal deficit forecast on "
            "Wednesday following higher corporate tax receipts, officials told reporters."
        ),
    },
    # --- Borderline / Abstain (ids 17..20) ---
    {
        "id": 17,
        "category": "borderline_abstain",
        "text": "European Union agrees on new climate change targets",
    },
    {
        "id": 18,
        "category": "borderline_abstain",
        "text": "United Nations holds emergency session on famine crisis",
    },
    {
        "id": 19,
        "category": "borderline_abstain",
        "text": "WHO issues new guidelines on COVID-19 prevention",
    },
    {
        "id": 20,
        "category": "borderline_abstain",
        "text": "Health agency releases updated guidance on seasonal flu vaccination",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def build_two_class_onnx_from_production(src_onnx_path: Path, dst_onnx_path: Path) -> dict[str, Any]:
    """Build 2-class probability ONNX model [1, 2] from exact production LinearSVC weights."""
    src_model = onnx.load(str(src_onnx_path))
    inits = {init.name: numpy_helper.to_array(init) for init in src_model.graph.initializer}

    # Support initializer names from both production ONNX and export_android.py
    coef_word = inits.get("coef_word")
    coef_char = inits.get("coef_char")
    bias = inits.get("bias")

    if coef_word is None or coef_char is None or bias is None:
        # Inspect initializers by shape fallback
        for name, arr in inits.items():
            if arr.shape == (100000, 1):
                coef_word = arr
            elif arr.shape == (50000, 1):
                coef_char = arr
            elif arr.size == 1:
                bias = arr.reshape(1, 1)

    if coef_word is None or coef_char is None or bias is None:
        raise RuntimeError(
            f"Tidak menemukan bobot LinearSVC pada {src_onnx_path}. "
            f"Initializers ditemukan: {[(k, v.shape) for k, v in inits.items()]}"
        )

    coef_word = np.asarray(coef_word, dtype=np.float32).reshape(100000, 1)
    coef_char = np.asarray(coef_char, dtype=np.float32).reshape(50000, 1)
    bias = np.asarray(bias, dtype=np.float32).reshape(1, 1)
    one = np.array([[1.0]], dtype=np.float32)

    if not (np.all(np.isfinite(coef_word)) and np.all(np.isfinite(coef_char)) and np.all(np.isfinite(bias))):
        raise ValueError("Bobot model sumber mengandung NaN atau Inf.")

    cw_init = numpy_helper.from_array(coef_word, name="coef_word")
    cc_init = numpy_helper.from_array(coef_char, name="coef_char")
    bias_init = numpy_helper.from_array(bias, name="bias")
    one_init = numpy_helper.from_array(one, name="const_one")

    nodes = [
        helper.make_node("MatMul", inputs=["word_tfidf", "coef_word"], outputs=["score_word"]),
        helper.make_node("MatMul", inputs=["char_tfidf", "coef_char"], outputs=["score_char"]),
        helper.make_node("Add", inputs=["score_word", "score_char"], outputs=["score_wc"]),
        helper.make_node("Add", inputs=["score_wc", "bias"], outputs=["score"]),
        helper.make_node("Sigmoid", inputs=["score"], outputs=["prob_real"]),
        helper.make_node("Sub", inputs=["const_one", "prob_real"], outputs=["prob_fake"]),
        helper.make_node("Concat", inputs=["prob_fake", "prob_real"], outputs=["probabilities"], axis=1),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="FakeNewsLinearSVC_Probabilities",
        inputs=[
            helper.make_tensor_value_info("word_tfidf", TensorProto.FLOAT, [1, 100000]),
            helper.make_tensor_value_info("char_tfidf", TensorProto.FLOAT, [1, 50000]),
        ],
        outputs=[
            helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 2]),
        ],
        initializer=[cw_init, cc_init, bias_init, one_init],
    )

    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )
    model.doc_string = (
        "FakeNewsDetection EN v1.3 (LinearSVC dual TF-IDF) with 2-class probability head "
        "[P(FAKE), P(REAL)] aligned with ml-contract/labels.txt."
    )
    onnx.checker.check_model(model)

    dst_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_onnx_path.open("wb") as f:
        f.write(model.SerializeToString())

    return {
        "n_word_features": int(coef_word.shape[0]),
        "n_char_features": int(coef_char.shape[0]),
        "bias": float(bias[0, 0]),
        "opset_version": 17,
        "ir_version": 9,
    }


def vectorize_english(text: str, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    cleaned = clean_english_text(text)
    word_stop = set(cfg["word"].get("stop_words", []))
    word_vec = create_tfidf_vector(
        create_english_word_counts(cleaned, word_stop),
        cfg["word"]["vocabulary"],
        cfg["word"]["idf"],
    )
    char_vec = create_tfidf_vector(
        create_english_char_counts(cleaned),
        cfg["char"]["vocabulary"],
        cfg["char"]["idf"],
    )
    return word_vec.reshape(1, -1).astype(np.float32), char_vec.reshape(1, -1).astype(np.float32)


def run_inference(session: ort.InferenceSession, word_vec: np.ndarray, char_vec: np.ndarray) -> np.ndarray:
    outputs = session.run(
        ["probabilities"],
        {"word_tfidf": word_vec, "char_tfidf": char_vec},
    )
    return np.asarray(outputs[0], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ml-contract/ artifacts deterministically.")
    parser.add_argument(
        "--assets-dir",
        default=str(ROOT / "android-app" / "app" / "src" / "main" / "assets"),
        help="Directory containing production ONNX & JSON.GZ assets.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "ml-contract"),
        help="Target ml-contract directory.",
    )
    args = parser.parse_args()

    assets_dir = Path(args.assets_dir)
    out_dir = Path(args.out_dir)
    tokenizer_dir = out_dir / "tokenizer"
    golden_dir = out_dir / "golden"

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    golden_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build ml-contract/model.onnx
    src_onnx = assets_dir / "fake_news_model_en_v13.onnx"
    dst_onnx = out_dir / "model.onnx"
    model_meta = build_two_class_onnx_from_production(src_onnx, dst_onnx)

    # 2. Write ml-contract/labels.txt (LF, no extra blank lines)
    labels_path = out_dir / "labels.txt"
    labels_path.write_text("\n".join(LABELS) + "\n", encoding="utf-8", newline="\n")

    # 3. Bundle preprocessing artifacts in ml-contract/tokenizer/
    src_vec_gz = assets_dir / "fake_news_model_en_v13.json.gz"
    dst_vec_gz = tokenizer_dir / "vectorizer_en_v13.json.gz"
    shutil.copyfile(src_vec_gz, dst_vec_gz)

    with gzip.open(dst_vec_gz, "rt", encoding="utf-8") as f:
        vec_cfg = json.load(f)

    word_idf = np.asarray(vec_cfg["word"]["idf"], dtype=np.float64)
    char_idf = np.asarray(vec_cfg["char"]["idf"], dtype=np.float64)
    vec_gz_sha256_early = sha256_file(dst_vec_gz)

    text_steps = [
        "lowercase",
        "remove_urls",
        "remove_html",
        "remove_reuters",
        "remove_numbers",
        "delete_punctuation",
        "collapse_whitespace",
    ]
    normalization_doc = {
        "schema_version": SCHEMA_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "modality": "text",
        "language": "en",
        "text_normalization": {
            "unicode_normalization": "none",
            "lowercase": True,
            "strip_accents": False,
            "remove_urls": True,
            "remove_html": True,
            "remove_reuters": True,
            "remove_numbers": True,
            "delete_punctuation": True,
            "collapse_whitespace": True,
            "join_title_content_separator": " ",
            "steps": text_steps,
            "order": text_steps,
        },
        "feature_normalization": {
            "type": "tfidf_l2",
            "norm": "l2",
            "sublinear_tf": True,
            "use_idf": True,
            "smooth_idf": True,
            "tokenizer_file": "tokenizer/vectorizer_en_v13.json.gz",
            "tokenizer_sha256": vec_gz_sha256_early,
            "word_tfidf": {
                "analyzer": "word",
                "vocab_size": len(vec_cfg["word"]["vocabulary"]),
                "ngram_range": [1, 2],
                "norm": "l2",
                "sublinear_tf": True,
                "stop_words_count": len(vec_cfg["word"].get("stop_words", [])),
                "idf_min": round(float(word_idf.min()), 6),
                "idf_max": round(float(word_idf.max()), 6),
                "idf_mean": round(float(word_idf.mean()), 6),
            },
            "char_tfidf": {
                "analyzer": "char_wb",
                "vocab_size": len(vec_cfg["char"]["vocabulary"]),
                "ngram_range": [3, 5],
                "norm": "l2",
                "sublinear_tf": True,
                "idf_min": round(float(char_idf.min()), 6),
                "idf_max": round(float(char_idf.max()), 6),
                "idf_mean": round(float(char_idf.mean()), 6),
            },
        },
        "score_calibration": {
            "type": "sigmoid_binary_complement",
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "margin_threshold": MARGIN_THRESHOLD,
            "abstain_label": "UNCERTAIN",
            "abstain_class_id": -1,
        },
    }
    normalization_path = out_dir / "normalization.json"
    normalization_path.write_text(
        json.dumps(normalization_doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    normalization_sha256 = sha256_file(normalization_path)

    preproc_config = {
        "schema_version": SCHEMA_VERSION,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "language": "en",
        "vectorizer_file": "tokenizer/vectorizer_en_v13.json.gz",
        "cleaning": {
            "lowercase": True,
            "remove_urls": True,
            "url_regex": r"http\S+|www\S+",
            "remove_html": True,
            "html_regex": r"<.*?>",
            "remove_reuters": True,
            "reuters_regex": r"\breuters\b",
            "remove_numbers": True,
            "number_regex": r"\d+",
            "delete_punctuation": True,
            "punctuation_chars": "".join(sorted(PUNCTUATION_CHARS)),
            "collapse_whitespace": True,
        },
        "word_vectorizer": {
            "analyzer": "word",
            "token_pattern": r"[\w]{2,}",
            "ngram_range": [1, 2],
            "max_features": len(vec_cfg["word"]["vocabulary"]),
            "sublinear_tf": True,
            "norm": "l2",
            "stop_words_count": len(vec_cfg["word"].get("stop_words", [])),
            "oov_policy": "ignore",
            "padding": "none",
            "truncation": "none",
        },
        "char_vectorizer": {
            "analyzer": "char_wb",
            "ngram_range": [3, 5],
            "max_features": len(vec_cfg["char"]["vocabulary"]),
            "sublinear_tf": True,
            "norm": "l2",
            "oov_policy": "ignore",
            "padding": "word_boundary_space",
            "truncation": "none",
        },
        "decision_policy": {
            "class_order": LABELS,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "margin_threshold": MARGIN_THRESHOLD,
            "abstain_label": "UNCERTAIN",
            "abstain_class_id": -1,
        },
        "normalization": {
            "params_file": "normalization.json",
            "params_sha256": normalization_sha256,
            "type": "tfidf_l2",
            "norm": "l2",
            "sublinear_tf": True,
            "use_idf": True,
            "smooth_idf": True,
            "unicode_normalization": "none",
            "lowercase": True,
            "steps": text_steps,
            "order": text_steps,
        },
        "special_tokens_reserved_offset": SPECIAL_TOKENS_RESERVED_OFFSET,
        "special_tokens": SPECIAL_TOKENS,
        "max_length": MAX_LENGTH,
        "truncation": TRUNCATION_POLICY,
        "padding": PADDING_POLICY,
    }
    preproc_config_path = tokenizer_dir / "config.json"
    preproc_config_path.write_text(
        json.dumps(preproc_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # 4. Generate ml-contract/golden/cases.jsonl USING THE EXPORTED ml-contract/model.onnx
    session = ort.InferenceSession(str(dst_onnx), providers=["CPUExecutionProvider"])
    golden_path = golden_dir / "cases.jsonl"

    golden_records: list[dict[str, Any]] = []
    predicted_classes: set[int] = set()
    abstain_count = 0

    for item in GOLDEN_CASES_RAW:
        case_id = int(item["id"])
        text = item["text"]
        word_vec, char_vec = vectorize_english(text, vec_cfg)

        # Determinism check: run twice and assert bit-exact equality
        probs_1 = run_inference(session, word_vec, char_vec)
        probs_2 = run_inference(session, word_vec, char_vec)
        if not np.array_equal(probs_1, probs_2):
            raise RuntimeError(f"Non-deterministic output detected on golden case id={case_id}")

        if not np.all(np.isfinite(probs_1)):
            raise RuntimeError(f"Non-finite output detected on golden case id={case_id}: {probs_1}")

        probs_list = [float(probs_1[0, 0]), float(probs_1[0, 1])]
        class_id = int(np.argmax(probs_1[0]))
        label = LABELS[class_id]
        confidence = float(np.max(probs_1[0]))
        abstain = bool(confidence < CONFIDENCE_THRESHOLD)
        decision = "UNCERTAIN" if abstain else label

        predicted_classes.add(class_id)
        if abstain:
            abstain_count += 1

        record = {
            "id": case_id,
            "version": MODEL_VERSION,
            "golden_version": GOLDEN_VERSION,
            "contract_version": CONTRACT_VERSION,
            "category": item["category"],
            "input": {
                "text": text,
                "language": "en",
                "tensor_specs": {
                    "word_tfidf": {
                        "shape": list(word_vec.shape),
                        "dtype": "float32",
                        "layout": "BF",
                        "nnz": int(np.count_nonzero(word_vec)),
                    },
                    "char_tfidf": {
                        "shape": list(char_vec.shape),
                        "dtype": "float32",
                        "layout": "BF",
                        "nnz": int(np.count_nonzero(char_vec)),
                    },
                },
            },
            "expected_output": probs_list,
            "expected_class_id": class_id,
            "expected_label": label,
            "expected_decision": decision,
            "confidence": round(confidence, 6),
            "tolerance": ATOL,
            "abstain": abstain,
        }
        golden_records.append(record)

    # Anti-constant & full class coverage assertions
    if predicted_classes != {0, 1}:
        raise RuntimeError(f"Golden cases do not cover all classes: predicted={predicted_classes}")

    with golden_path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in golden_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 5. Compute verified SHA-256 digests
    model_sha256 = sha256_file(dst_onnx)
    labels_sha256 = sha256_file(labels_path)
    vec_gz_sha256 = sha256_file(dst_vec_gz)
    preproc_cfg_sha256 = sha256_file(preproc_config_path)
    golden_sha256 = sha256_file(golden_path)

    # 6. Build ml-contract/model_manifest.json
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "task": "text_classification",
        "modality": "text",
        "language": "en",
        "created_at": created_at,
        "author": "Central-Saga",
        "repository": "Central-Saga/Deny-Project3-ML-FakeNewsDetection",
        "license": "MIT",
        "dataset": {
            "name": "ISOT Fake News Dataset",
            "source": "ISOT Research Lab, University of Victoria",
            "split_strategy": "stratified_train_test_80_20",
            "random_seed": SEED,
            "total_samples": 44898,
            "train_samples": 35918,
            "test_samples": 8980,
            "contract_eval_split": "data/contract_test_set.jsonl",
        },
        "format": "onnx",
        "opset_version": model_meta["opset_version"],
        "ir_version": model_meta["ir_version"],
        "export_pipeline": {
            "script": "src/build_ml_contract.py",
            "training_script": "src/train.py",
            "android_export_script": "src/export_android.py",
            "source_artifact": "android-app/app/src/main/assets/fake_news_model_en_v13.onnx",
            "architecture": "LinearSVC + Dual TF-IDF (100k word 1-2gram + 50k char_wb 3-5gram) + Sigmoid 2-class head",
            "quantization": "fp32_compact_linear",
            "deterministic": True,
            "random_seed": SEED,
            "frameworks": {
                "onnx": onnx.__version__,
                "onnxruntime": ort.__version__,
                "numpy": np.__version__,
            },
        },
        # Top-level canonical paths & digests
        "model_file": "model.onnx",
        "model_path": "model.onnx",
        "model_sha256": model_sha256,
        "labels_path": "labels.txt",
        "labels_sha256": labels_sha256,
        "golden_version": GOLDEN_VERSION,
        "golden_path": "golden/cases.jsonl",
        "golden_sha256": golden_sha256,
        "golden_tolerance": ATOL,
        "artifacts": {
            "model": {
                "path": "model.onnx",
                "sha256": model_sha256,
                "size_bytes": dst_onnx.stat().st_size,
                "format": "onnx",
            },
            "labels": {
                "path": "labels.txt",
                "sha256": labels_sha256,
                "size_bytes": labels_path.stat().st_size,
                "model_sha256": model_sha256,
                "num_classes": len(LABELS),
                "classes": LABELS,
            },
            "preprocessing": [
                {
                    "path": "tokenizer/vectorizer_en_v13.json.gz",
                    "sha256": vec_gz_sha256,
                    "size_bytes": dst_vec_gz.stat().st_size,
                    "role": "tfidf_vocabulary_idf_stopwords",
                    "model_sha256": model_sha256,
                },
                {
                    "path": "tokenizer/config.json",
                    "sha256": preproc_cfg_sha256,
                    "size_bytes": preproc_config_path.stat().st_size,
                    "role": "preprocessing_config",
                    "model_sha256": model_sha256,
                },
                {
                    "path": "normalization.json",
                    "sha256": normalization_sha256,
                    "size_bytes": normalization_path.stat().st_size,
                    "role": "normalization_parameters",
                    "model_sha256": model_sha256,
                },
            ],
            "golden": {
                "path": "golden/cases.jsonl",
                "sha256": golden_sha256,
                "size_bytes": golden_path.stat().st_size,
                "version": GOLDEN_VERSION,
                "golden_version": GOLDEN_VERSION,
                "tolerance": ATOL,
                "num_cases": len(golden_records),
                "abstain_cases": abstain_count,
                "classes_covered": sorted(predicted_classes),
                "model_sha256": model_sha256,
            },
        },
        "inputs": [
            {
                "name": "word_tfidf",
                "index": 0,
                "dtype": "float32",
                "shape": [1, model_meta["n_word_features"]],
                "layout": "BF",
                "description": "L2-normalized sublinear TF-IDF word unigram+bigram feature vector",
            },
            {
                "name": "char_tfidf",
                "index": 1,
                "dtype": "float32",
                "shape": [1, model_meta["n_char_features"]],
                "layout": "BF",
                "description": "L2-normalized sublinear TF-IDF char_wb 3-5gram feature vector",
            },
        ],
        "outputs": [
            {
                "name": "probabilities",
                "index": 0,
                "dtype": "float32",
                "shape": [1, len(LABELS)],
                "layout": "BC",
                "semantics": "probabilities",
                "activation": "sigmoid_binary_complement",
                "class_order": "labels.txt",
                "classes": LABELS,
            }
        ],
        "preprocessing": {
            "config_path": "tokenizer/config.json",
            "vectorizer_path": "tokenizer/vectorizer_en_v13.json.gz",
            "lowercase": True,
            "remove_urls": True,
            "remove_html": True,
            "remove_reuters": True,
            "remove_numbers": True,
            "delete_punctuation": True,
            "collapse_whitespace": True,
            "word_ngram_range": [1, 2],
            "char_ngram_range": [3, 5],
            "sublinear_tf": True,
            "norm": "l2",
            "oov_policy": "ignore",
            "max_features_word": model_meta["n_word_features"],
            "max_features_char": model_meta["n_char_features"],
            "preprocessing_version": PREPROCESSING_VERSION,
            "normalization_path": "normalization.json",
            "normalization": {
                "preprocessing_version": PREPROCESSING_VERSION,
                "type": "tfidf_l2",
                "norm": "l2",
                "sublinear_tf": True,
                "use_idf": True,
                "smooth_idf": True,
                "unicode_normalization": "none",
                "lowercase": True,
                "text_steps": text_steps,
                "steps": text_steps,
                "order": text_steps,
                "params_file": "normalization.json",
                "params_sha256": normalization_sha256,
            },
            "special_tokens": SPECIAL_TOKENS,
            "max_length": MAX_LENGTH,
            "truncation": TRUNCATION_POLICY,
            "padding": PADDING_POLICY,
        },
        "normalization": {
            "preprocessing_version": PREPROCESSING_VERSION,
            "type": "tfidf_l2",
            "norm": "l2",
            "sublinear_tf": True,
            "use_idf": True,
            "smooth_idf": True,
            "unicode_normalization": "none",
            "lowercase": True,
            "text_steps": text_steps,
            "steps": text_steps,
            "order": text_steps,
            "params_file": "normalization.json",
            "params_sha256": normalization_sha256,
        },
        "special_tokens": SPECIAL_TOKENS,
        "max_length": MAX_LENGTH,
        "truncation": TRUNCATION_POLICY,
        "padding": PADDING_POLICY,
        "tolerance": {
            "atol": ATOL,
            "rtol": RTOL,
        },
        "baseline_backend": {
            "runtime": "onnxruntime",
            "version": ort.__version__,
            "python_version": platform.python_version(),
            "provider": "CPUExecutionProvider",
        },
        "abstain": {
            "enabled": True,
            "strategy": "max_probability_threshold",
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "margin_threshold": MARGIN_THRESHOLD,
            "abstain_label": "UNCERTAIN",
            "abstain_class_id": -1,
            "target_coverage_min": 0.80,
            "target_abstain_rate_max": 0.20,
            "target_selective_risk_max": 0.05,
        },
        "evaluation": {
            "report_path": "reports/evaluation_report.json",
            "predictions_csv_path": "reports/test_predictions.csv",
            "confusion_matrix_order": LABELS,
        },
    }

    manifest_path = out_dir / "model_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print("=== ml-contract/ built successfully ===")
    print(f"  model.onnx   : {dst_onnx.stat().st_size:,} bytes | sha256={model_sha256}")
    print(f"  labels.txt   : {labels_path.stat().st_size:,} bytes | sha256={labels_sha256}")
    print(f"  golden cases : {len(golden_records)} total | classes={sorted(predicted_classes)} | abstain={abstain_count}")
    for rec in golden_records:
        print(
            f"    id={rec['id']:2d} [{rec['category']:18s}] "
            f"probs={[round(p, 4) for p in rec['expected_output']]} "
            f"pred={rec['expected_label']:4s} decision={rec['expected_decision']:9s}"
        )


if __name__ == "__main__":
    main()
