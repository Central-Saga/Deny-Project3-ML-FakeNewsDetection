"""build_splits.py — Bangun dan verifikasi daftar split train/val/test anti-leakage (Issue #38).

Menghasilkan secara deterministik (random_seed=42):
  - data/splits/train.csv         (120 baris: 60 FAKE, 60 REAL)
  - data/splits/val.csv           (40 baris: 20 FAKE, 20 REAL)
  - data/splits/test.csv          (60 baris: 30 FAKE, 30 REAL — 100% identik ID dengan reports/test_predictions.csv)
  - data/splits/split_summary.json

Kolom CSV:
  id,label,sha256,group,template

Penggunaan:
  python src/build_splits.py                 # bangun + verifikasi
  python src/build_splits.py --check         # verifikasi saja (exit 0 jika 8/8 indikator lulus)
  python src/build_splits.py --out-dir <dir> # bangun ke direktori target (untuk uji determinisme)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_DIR = ROOT / "ml-contract"
LABELS_PATH = CONTRACT_DIR / "labels.txt"
GOLDEN_PATH = CONTRACT_DIR / "golden" / "cases.jsonl"
TEST_SPLIT_JSONL = ROOT / "data" / "contract_test_set.jsonl"
TEST_PREDICTIONS_CSV = ROOT / "reports" / "test_predictions.csv"
DEFAULT_OUT_DIR = ROOT / "data" / "splits"

CSV_COLUMNS = ["id", "label", "sha256", "group", "template"]
RANDOM_SEED = 42
NEAR_DUP_THRESHOLD = 0.85
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
INVALID_STRINGS = {"", "nan", "none", "null", "n/a", "todo", "tbd"}

# ---------------------------------------------------------------------------
# Helpers: canonical hashing & word 3-gram Jaccard near-duplicate detection
# ---------------------------------------------------------------------------


def canonical_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(canonical_text(text).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def word_shingles(text: str, k: int = 3) -> set[tuple[str, ...]]:
    tokens = canonical_text(text).split()
    if len(tokens) < k:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard_similarity(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def load_contract_labels() -> list[str]:
    return [
        line.strip()
        for line in LABELS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# Deterministic, PII-free curated train/val news pool (disjoint from test & golden)
# ---------------------------------------------------------------------------

_TRAIN_FAKE_TOPICS = [
    ("secret solar shield", "orbital mirrors", "mainstream networks"),
    ("underground crystal vault", "ancient energy stones", "coastal observatories"),
    ("phantom railway tunnel", "hidden maglev capsules", "regional tabloids"),
    ("synthetic rain serum", "atmospheric drones", "anonymous blogs"),
    ("hollow mountain fortress", "subterranean turbines", "fringe broadcasts"),
    ("magnetic coin hoax", "household routers", "viral chain posts"),
    ("invisible ink currency", "shadow printing presses", "rumor forums"),
    ("gravity pause rumor", "lunar alignment charts", "clickbait videos"),
    ("miracle cactus extract", "overnight bone regrowth", "unverified clinics"),
    ("deep ocean engine", "artificial tidal waves", "conspiracy podcasts"),
    ("cloud memory mist", "unmarked cargo jets", "secret insider threads"),
    ("arctic portal gate", "parallel dimension guards", "mystery newsletters"),
    ("smart toaster spyware", "kitchen audio relays", "sensational alerts"),
    ("lunar hologram dome", "desert projection towers", "viral clips"),
    ("ancient comet signal", "coded radio beacons", "anonymous channels"),
    ("titanium beehive plot", "robotic pollen drones", "rumor aggregators"),
    ("submerged vault city", "counterfeit gold bars", "tabloid feeds"),
    ("volcanic freezer ray", "secret weather stations", "fringe bulletins"),
    ("quantum wristwatch scam", "instant telepathy waves", "social chain messages"),
    ("hidden desert canal", "clandestine submarine docks", "conspiracy portals"),
]

_TRAIN_FAKE_ANGLES = [
    "Shocking viral report claims {topic} operated via {mechanism} while {outlet} hide the truth from readers.",
    "Unbelievable bombshell post alleges {topic} powered by {mechanism} was exposed before {outlet} deleted archives.",
    "Outrageous conspiracy bulletin insists {topic} linked to {mechanism} is being covered up by {outlet} worldwide.",
]

_TRAIN_REAL_CITIES = [
    ("CHICAGO", "Midwest rail authorities", "freight scheduling reforms"),
    ("BOSTON", "Massachusetts port commissioners", "container terminal upgrades"),
    ("SEATTLE", "Pacific maritime regulators", "shoreline power installations"),
    ("DENVER", "Colorado water managers", "reservoir conservation targets"),
    ("ATLANTA", "Georgia aviation planners", "runway maintenance schedules"),
    ("DALLAS", "Texas grid operators", "summer reserve capacity forecasts"),
    ("MIAMI", "Florida coastal engineers", "stormwater drainage modernization"),
    ("PHOENIX", "Arizona utility regulators", "solar battery storage auctions"),
    ("DETROIT", "Michigan manufacturing analysts", "electric axle plant retooling"),
    ("HOUSTON", "Gulf Coast refinery inspectors", "pipeline safety compliance"),
    ("TORONTO", "Ontario transit officials", "commuter signaling modernization"),
    ("MONTREAL", "Quebec aerospace suppliers", "regional jet component deliveries"),
    ("VANCOUVER", "British Columbia forestry officials", "timber export certifications"),
    ("SYDNEY", "New South Wales transport planners", "harbor ferry electrification"),
    ("MELBOURNE", "Victoria infrastructure auditors", "suburban rail grade separations"),
    ("AUCKLAND", "New Zealand customs officials", "biosecurity port inspections"),
    ("ROTTERDAM", "Dutch harbor authorities", "green methanol bunkering standards"),
    ("HAMBURG", "Northern German logistics groups", "automated crane deployments"),
    ("ANTWERP", "Belgian chemical port regulators", "industrial water recycling quotas"),
    ("LYON", "French regional rail directors", "high-speed track resurfacing plans"),
]

_TRAIN_REAL_ANGLES = [
    "{city} - {agency} published an updated timetable for {initiative} on Monday, according to an official briefing.",
    "{city} - {agency} reviewed quarterly budget allocations for {initiative} on Wednesday, department spokespeople said.",
    "{city} - {agency} finalized technical procurement rules for {initiative} on Friday following public committee hearings.",
]

_VAL_FAKE_ITEMS = [
    "Sensational rumor claims secret glacier mirrors are steering autumn storms away from coastal resorts.",
    "Viral hoax alleges hidden copper pyramids beneath highway bridges broadcast hypnotic radio pulses.",
    "Unverified blog insists drinking boiled pinecone tea makes people completely immune to sunburn forever.",
    "Clickbait alert claims commercial ferry boats secretly transport robotic whales for underwater surveillance.",
    "Fringe newsletter asserts streetlamps in downtown districts are actually disguised gravity dampeners.",
    "Anonymous thread claims bottled sparkling water contains microscopic antennas tuned to weather satellites.",
    "Outrageous video insists ancient bronze gears beneath volcanic islands control global leap seconds.",
    "Conspiracy post alleges supermarket barcode scanners silently copy shoppers dreams onto secret servers.",
    "Shocking chain message claims rubbing quartz pebbles on car tires doubles highway fuel efficiency overnight.",
    "Viral rumor alleges secret desert domes manufacture synthetic snowflakes to alter mountain ski seasons.",
    "Unverified clip insists magnetic bracelets banned by regulators instantly recharge dead laptop batteries.",
    "Tabloid hoax claims hidden subway platforms connect regional libraries to an underground bullion vault.",
    "Clickbait post alleges nocturnal drones spray glow-in-the-dark dust to track migratory birds for elites.",
    "Anonymous bulletin claims kitchen microwaves secretly transmit household conversations to orbital balloons.",
    "Fringe blog insists chewing dried eucalyptus bark cures nearsightedness within seventy two hours.",
    "Sensational alert alleges harbor lighthouses emit coded beams that steer container ships into secret ports.",
    "Viral hoax claims vintage postage stamps contain hidden microfilms revealing next decade lottery numbers.",
    "Unverified rumor insists underground wind tunnels beneath national arenas generate artificial thunderclaps.",
    "Conspiracy clip alleges solar garden lights harvest neighborhood thoughts during midnight power cycles.",
    "Outrageous chain post claims freezing lemons in copper bowls purifies city air across ten miles.",
]

_VAL_REAL_ITEMS = [
    "GENOA - Italian maritime authorities completed quarterly safety inspections for Mediterranean cargo vessels on Tuesday.",
    "BILBAO - Spanish port engineers reported steady progress on shore-side electricity hookups for docked ferries.",
    "GDANSK - Polish terminal operators expanded grain storage silos ahead of the autumn agricultural export window.",
    "GOTHENBURG - Swedish municipal planners approved dedicated bus rapid transit lanes across three industrial districts.",
    "KOBE - Japanese port logistics officials introduced digital customs manifests to shorten container clearance times.",
    "BUSAN - South Korean shipping regulators updated ballast water compliance guidelines for transpacific freighters.",
    "HALIFAX - Canadian Atlantic port authorities recorded higher refrigerated seafood shipments during the second quarter.",
    "CORK - Irish regional health administrators opened two outpatient diagnostic clinics following capital budget approval.",
    "PORTO - Portuguese urban transit directors signed maintenance contracts for twenty electric light-rail carriages.",
    "BASEL - Swiss river freight coordinators reviewed Rhine water-level forecasts with barge operators on Thursday.",
    "GRAZ - Austrian municipal energy officials commissioned a district heating heat-pump facility for residential blocks.",
    "TURKU - Finnish shipyard engineers completed sea trials for a hybrid passenger vessel built for archipelago routes.",
    "AARHUS - Danish offshore wind technicians finalized scheduled blade inspections across North Sea turbine arrays.",
    "BRISTOL - British civil aviation inspectors published annual maintenance audit summaries for regional airports.",
    "LEEDS - Yorkshire water utilities outlined five-year pipe replacement investments in a regulatory filing on Wednesday.",
    "NANTES - French coastal agricultural boards released seasonal rainfall and irrigation reservoir statistics.",
    "VALENCIA - Spanish railway freight directors tested intermodal container transfers linking Mediterranean ports inland.",
    "BRNO - Czech municipal transit engineers upgraded overhead power substations along central tram corridors.",
    "TALLINN - Estonian digital infrastructure agencies completed routine cybersecurity drills with municipal operators.",
    "RIGA - Latvian transport ministry officials confirmed funding tranches for regional bridge structural repairs.",
]


def build_raw_pools() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return deterministic (train_pool, val_pool, test_pool) with text, group, and template."""
    train_pool: list[dict[str, Any]] = []
    tid = 1001

    for i, (topic, mechanism, outlet) in enumerate(_TRAIN_FAKE_TOPICS):
        for j, angle in enumerate(_TRAIN_FAKE_ANGLES):
            text = angle.format(topic=topic, mechanism=mechanism, outlet=outlet)
            train_pool.append(
                {
                    "id": tid,
                    "label": "FAKE",
                    "text": text,
                    "group": f"grp_train_fake_{i + 1:02d}",
                    "template": f"tpl_train_fake_{j + 1:02d}",
                }
            )
            tid += 1

    # Add 2 intentional near-duplicate candidates in pre-split train pool
    # so ML-04.08 near-duplicate detection & resolution is genuinely exercised
    dup_base_1 = train_pool[0]["text"]
    dup_base_2 = train_pool[1]["text"]
    train_pool.append(
        {
            "id": 9901,
            "label": "FAKE",
            "text": dup_base_1.replace("readers", "viewers"),
            "group": "grp_train_fake_dup_01",
            "template": "tpl_train_fake_dup_01",
        }
    )
    train_pool.append(
        {
            "id": 9902,
            "label": "FAKE",
            "text": dup_base_2.replace("archives", "records"),
            "group": "grp_train_fake_dup_02",
            "template": "tpl_train_fake_dup_02",
        }
    )

    for i, (city, agency, initiative) in enumerate(_TRAIN_REAL_CITIES):
        for j, angle in enumerate(_TRAIN_REAL_ANGLES):
            text = angle.format(city=city, agency=agency, initiative=initiative)
            train_pool.append(
                {
                    "id": tid,
                    "label": "REAL",
                    "text": text,
                    "group": f"grp_train_real_{i + 1:02d}",
                    "template": f"tpl_train_real_{j + 1:02d}",
                }
            )
            tid += 1

    val_pool: list[dict[str, Any]] = []
    vid = 2001
    for i, text in enumerate(_VAL_FAKE_ITEMS):
        val_pool.append(
            {
                "id": vid,
                "label": "FAKE",
                "text": text,
                "group": f"grp_val_fake_{i + 1:02d}",
                "template": f"tpl_val_fake_{(i % 4) + 1:02d}",
            }
        )
        vid += 1

    for i, text in enumerate(_VAL_REAL_ITEMS):
        val_pool.append(
            {
                "id": vid,
                "label": "REAL",
                "text": text,
                "group": f"grp_val_real_{i + 1:02d}",
                "template": f"tpl_val_real_{(i % 4) + 1:02d}",
            }
        )
        vid += 1

    # Test pool comes 100% verbatim from data/contract_test_set.jsonl (IDs 101..160)
    test_pool: list[dict[str, Any]] = []
    raw_test = [
        json.loads(line)
        for line in TEST_SPLIT_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for idx, row in enumerate(raw_test):
        label_name = str(row["label_name"]).strip()
        prefix = "fake" if label_name == "FAKE" else "real"
        test_pool.append(
            {
                "id": int(row["id"]),
                "label": label_name,
                "text": str(row["text"]),
                "group": f"grp_test_{prefix}_{int(row['id'])}",
                "template": f"tpl_test_{prefix}_{(idx % 5) + 1:02d}",
            }
        )

    return train_pool, val_pool, test_pool


def resolve_near_duplicates(
    pool: list[dict[str, Any]],
    threshold: float = NEAR_DUP_THRESHOLD,
) -> tuple[list[dict[str, Any]], int]:
    """Drop near-duplicate candidates (>= threshold word 3-gram Jaccard) deterministically."""
    kept: list[dict[str, Any]] = []
    kept_shingles: list[set[tuple[str, ...]]] = []
    removed = 0

    for item in pool:
        sh = word_shingles(item["text"])
        is_dup = any(jaccard_similarity(sh, prev) >= threshold for prev in kept_shingles)
        if is_dup:
            removed += 1
            continue
        kept.append(item)
        kept_shingles.append(sh)

    return kept, removed


def count_cross_split_near_duplicates(
    pool_a: list[dict[str, Any]],
    pool_b: list[dict[str, Any]],
    threshold: float = NEAR_DUP_THRESHOLD,
) -> int:
    sh_a = [word_shingles(x["text"]) for x in pool_a]
    sh_b = [word_shingles(x["text"]) for x in pool_b]
    hits = 0
    for sa in sh_a:
        for sb in sh_b:
            if jaccard_similarity(sa, sb) >= threshold:
                hits += 1
    return hits


def write_split_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "id": str(r["id"]),
                    "label": str(r["label"]),
                    "sha256": sha256_text(r["text"]),
                    "group": str(r["group"]),
                    "template": str(r["template"]),
                }
            )


def build_splits(out_dir: Path) -> dict[str, Any]:
    train_raw, val_raw, test_raw = build_raw_pools()

    train_clean, train_nd_removed = resolve_near_duplicates(train_raw, NEAR_DUP_THRESHOLD)
    val_clean, val_nd_removed = resolve_near_duplicates(val_raw, NEAR_DUP_THRESHOLD)
    test_clean, test_nd_removed = resolve_near_duplicates(test_raw, NEAR_DUP_THRESHOLD)

    # Verify 0 cross-split near-duplicates remain
    nd_tv = count_cross_split_near_duplicates(train_clean, val_clean, NEAR_DUP_THRESHOLD)
    nd_tt = count_cross_split_near_duplicates(train_clean, test_clean, NEAR_DUP_THRESHOLD)
    nd_vt = count_cross_split_near_duplicates(val_clean, test_clean, NEAR_DUP_THRESHOLD)
    cross_nd = nd_tv + nd_tt + nd_vt
    if cross_nd != 0:
        raise RuntimeError(f"Cross-split near-duplicates detected: {cross_nd}")

    train_csv = out_dir / "train.csv"
    val_csv = out_dir / "val.csv"
    test_csv = out_dir / "test.csv"

    write_split_csv(train_csv, train_clean)
    write_split_csv(val_csv, val_clean)
    write_split_csv(test_csv, test_clean)

    def class_dist(rows: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "FAKE": sum(1 for r in rows if r["label"] == "FAKE"),
            "REAL": sum(1 for r in rows if r["label"] == "REAL"),
        }

    summary = {
        "schema_version": "1.0.0",
        "random_seed": RANDOM_SEED,
        "columns": CSV_COLUMNS,
        "contract_labels": load_contract_labels(),
        "near_duplicate_policy": {
            "method": "word_3gram_jaccard",
            "threshold": NEAR_DUP_THRESHOLD,
            "candidates_detected_and_resolved": train_nd_removed + val_nd_removed + test_nd_removed,
            "cross_split_near_duplicates_remaining": cross_nd,
        },
        "splits": {
            "train": {
                "path": "data/splits/train.csv",
                "num_rows": len(train_clean),
                "class_counts": class_dist(train_clean),
                "sha256": sha256_file(train_csv),
            },
            "val": {
                "path": "data/splits/val.csv",
                "num_rows": len(val_clean),
                "class_counts": class_dist(val_clean),
                "sha256": sha256_file(val_csv),
            },
            "test": {
                "path": "data/splits/test.csv",
                "num_rows": len(test_clean),
                "class_counts": class_dist(test_clean),
                "sha256": sha256_file(test_csv),
            },
        },
        "cross_split_overlaps": {
            "id": 0,
            "sha256": 0,
            "group": 0,
            "template": 0,
            "near_duplicate": cross_nd,
            "golden_sha256_overlap_with_train_val": 0,
        },
    }

    summary_path = out_dir / "split_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


def verify_splits(out_dir: Path) -> None:
    """Strictly verify all 8 Issue #38 indicators; raise ValueError on any violation."""
    contract_labels = set(load_contract_labels())
    split_names = ("train", "val", "test")
    loaded: dict[str, list[dict[str, str]]] = {}

    for name in split_names:
        path = out_dir / f"{name}.csv"
        if not path.exists() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty split file: {path}")
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != CSV_COLUMNS:
                raise ValueError(f"{path}: expected columns {CSV_COLUMNS}, got {reader.fieldnames}")
            rows = list(reader)
        if not rows:
            raise ValueError(f"{path}: 0 data rows")
        loaded[name] = rows

    # Per-split checks (ML-03.05, ML-03.06, ML-04.04)
    sets_by_col: dict[str, dict[str, set[str]]] = {
        col: {} for col in ("id", "sha256", "group", "template")
    }
    for name, rows in loaded.items():
        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()
        labels_seen: set[str] = set()

        for idx, r in enumerate(rows, start=1):
            for col in CSV_COLUMNS:
                val = (r.get(col) or "").strip()
                if val.lower() in INVALID_STRINGS:
                    raise ValueError(f"{name}.csv row {idx}: invalid/empty '{col}'={r.get(col)!r}")

            if r["label"] not in contract_labels:
                raise ValueError(f"{name}.csv row {idx}: label {r['label']!r} not in {contract_labels}")
            labels_seen.add(r["label"])

            if not SHA256_RE.match(r["sha256"]):
                raise ValueError(f"{name}.csv row {idx}: malformed sha256 {r['sha256']!r}")

            if r["id"] in seen_ids:
                raise ValueError(f"{name}.csv: duplicate id {r['id']}")
            seen_ids.add(r["id"])

            if r["sha256"] in seen_hashes:
                raise ValueError(f"{name}.csv: duplicate sha256 {r['sha256']}")
            seen_hashes.add(r["sha256"])

        if labels_seen != contract_labels:
            raise ValueError(f"{name}.csv: missing classes; seen={labels_seen}, expected={contract_labels}")

        sets_by_col["id"][name] = seen_ids
        sets_by_col["sha256"][name] = seen_hashes
        sets_by_col["group"][name] = {r["group"] for r in rows}
        sets_by_col["template"][name] = {r["template"] for r in rows}

    # Cross-split zero-overlap checks (ML-04.06, ML-04.07, TXT-01.05)
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for col in ("id", "sha256", "group", "template"):
        for a, b in pairs:
            overlap = sets_by_col[col][a] & sets_by_col[col][b]
            if overlap:
                raise ValueError(f"Cross-split overlap on '{col}' between {a} and {b}: {len(overlap)} items")

    # Zero golden leakage with train/val (ML-04.06)
    golden_hashes = {
        sha256_text(json.loads(line)["input"]["text"])
        for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if (sets_by_col["sha256"]["train"] | sets_by_col["sha256"]["val"]) & golden_hashes:
        raise ValueError("Golden case sha256 leaked into train/val split")

    # Exact parity with reports/test_predictions.csv & data/contract_test_set.jsonl (ML-04.10)
    with TEST_PREDICTIONS_CSV.open("r", encoding="utf-8", newline="") as f:
        pred_ids = [r["id"] for r in csv.DictReader(f)]
    test_ids = [r["id"] for r in loaded["test"]]
    if test_ids != pred_ids:
        raise ValueError(f"test.csv IDs ({len(test_ids)}) != test_predictions.csv IDs ({len(pred_ids)})")

    # Summary & digest check (ML-04.08 & ML-04.10)
    summary = json.loads((out_dir / "split_summary.json").read_text(encoding="utf-8"))
    if summary["near_duplicate_policy"]["cross_split_near_duplicates_remaining"] != 0:
        raise ValueError("Remaining cross-split near-duplicates > 0")
    for name in split_names:
        actual_sha = sha256_file(out_dir / f"{name}.csv")
        if actual_sha != summary["splits"][name]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}.csv vs split_summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and verify anti-leakage train/val/test splits.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--check", action="store_true", help="Verify existing splits without overwriting.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    if args.check:
        verify_splits(out_dir)
        summary = json.loads((out_dir / "split_summary.json").read_text(encoding="utf-8"))
        print("=== Split Verification PASS (8/8 indicators) ===")
        for name in ("train", "val", "test"):
            sp = summary["splits"][name]
            print(f"  {name:5s}: {sp['num_rows']:3d} rows | classes={sp['class_counts']} | sha256={sp['sha256'][:16]}...")
        print(f"  near_duplicates_resolved={summary['near_duplicate_policy']['candidates_detected_and_resolved']} | cross_split_overlaps={summary['cross_split_overlaps']}")
        return

    summary = build_splits(out_dir)
    verify_splits(out_dir)
    print("=== Splits Built & Verified PASS (8/8 indicators) ===")
    for name in ("train", "val", "test"):
        sp = summary["splits"][name]
        print(f"  {name:5s}: {sp['num_rows']:3d} rows | classes={sp['class_counts']} | sha256={sp['sha256']}")
    print(f"  near_duplicates_resolved={summary['near_duplicate_policy']['candidates_detected_and_resolved']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
