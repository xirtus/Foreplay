#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Read-only ANSUR II external validation probe for the six body presets.

Data: the public ANSUR II 2012 CSVs (4,082 male + 1,986 female adult US Army
personnel). Raw rows stay local and are never written into the output. The
script hash-checks them and emits aggregate statistics only.

What it does
------------
1. Deterministic 80/20 split by SHA-256(sex + subjectid). All error numbers
   are measured on the 20% held-out split; quantiles and the OLS baseline are
   fit on the 80% train split.
2. Per sex, p5..p95 summary of ANSUR measures.
3. For each of the six City Crowds ShapeLadder presets, select held-out
   subjects of the same sex within +/-2.5 cm stature, compare the preset's
   measured stature/chest/waist/hip against them, and report median and P90
   absolute/relative error. Shoulder span, upper arm and arm length are
   *definition-adjacent only* (see definitions below) and are reported as
   percentiles/medians, not folded into the core error.
4. A sex-specific height-only OLS baseline fit on train, evaluated on heldout.
5. Coverage metrics for the six-preset set.
6. Percentiles of the A2 Humanoit macro default measurements (committed
   `humanoit-macro-probe.json`), and optionally the 69-fixture macro envelope.

No MHR asset is needed for this script: it reads committed derived measurement
vectors plus the ANSUR CSVs supplied with --ansur-dir.

Run:
  /opt/homebrew/bin/python3.13 scripts/probe_persona_ansur2_validation.py \
      --ansur-dir /tmp/ansur2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "docs" / "persona" / "research" / "ansur-ii-validation.json"
DEFAULT_LADDER = ROOT / "docs" / "persona" / "city-crowd-body-shape-ladder.json"
DEFAULT_COMPARISON = ROOT / "docs" / "persona" / "city-crowd-body-shape-ladder-comparison.json"
DEFAULT_MACRO_PROBE = ROOT / "docs" / "persona" / "research" / "humanoit-macro-probe.json"

SPLIT_SALT = "foreplay-ansur2-r16"
HEIGHT_BAND_CM = 2.5

CSV_FILES = {
    "Male": {
        "file": "ANSUR_II_MALE_Public.csv",
        "url": "https://tools.openlab.psu.edu/publicData/ANSUR_II_MALE_Public.csv",
        "sha256": "0547aea0170e5293de519389981135e75803f02e6d40c77ace740decc0caac64",
        "bytes": 2_000_794,
        "rows": 4_082,
    },
    "Female": {
        "file": "ANSUR_II_FEMALE_Public.csv",
        "url": "https://tools.openlab.psu.edu/publicData/ANSUR_II_FEMALE_Public.csv",
        "sha256": "ed7e800aa97a4d42f8286b988be2fe1883a2e789588169db959864b707d1757a",
        "bytes": 976_573,
        "rows": 1_986,
    },
}

# Our 7-vector measurement names → ANSUR II raw columns (all linear measures mm).
CORE_COLUMNS = {
    "stature_cm": "stature",
    "chest_cm": "chestcircumference",
    "waist_cm": "waistcircumference",
    "hip_cm": "buttockcircumference",
}
ANALOG_COLUMNS = {
    "biacromial_cm": "biacromialbreadth",
    "bideltoid_cm": "bideltoidbreadth",
    "acromion_radiale_cm": "acromionradialelength",
    "shoulder_elbow_cm": "shoulderelbowlength",
    "radiale_stylion_cm": "radialestylionlength",
    "crotch_height_cm": "crotchheight",
}
ALL_COLUMNS = {**CORE_COLUMNS, **ANALOG_COLUMNS}

PRESET_ORDER = [
    "male_under",
    "male_normal",
    "male_over",
    "female_under",
    "female_normal",
    "female_over",
]

# The other six-preset family in the tree: the calibrated reference-character
# presets in `body_mhr.rs` (`PersonaBodyPreset::measurements()`). Hard-coded
# here (values are the documented const measurements) so this probe does not
# need a Rust binding. A Rust pin test checks the committed JSON numbers, not
# this table's drift against body_mhr.rs.
PERSONA_PRESETS = [
    {
        "key": "female_petite_slender",
        "sex": "Female",
        "measurements_cm": {
            "stature_cm": 158.0,
            "chest_cm": 80.0,
            "waist_cm": 60.0,
            "hips_cm": 86.0,
            "inseam_cm": 73.0,
            "shoulder_width_cm": 36.0,
            "arm_length_cm": 54.0,
        },
    },
    {
        "key": "female_athletic_toned",
        "sex": "Female",
        "measurements_cm": {
            "stature_cm": 170.0,
            "chest_cm": 90.0,
            "waist_cm": 68.0,
            "hips_cm": 96.0,
            "inseam_cm": 80.0,
            "shoulder_width_cm": 41.0,
            "arm_length_cm": 59.0,
        },
    },
    {
        "key": "female_curvy_heavy",
        "sex": "Female",
        "measurements_cm": {
            "stature_cm": 174.0,
            "chest_cm": 108.0,
            "waist_cm": 88.0,
            "hips_cm": 118.0,
            "inseam_cm": 79.0,
            "shoulder_width_cm": 43.0,
            "arm_length_cm": 60.0,
        },
    },
    {
        "key": "male_lean_slender",
        "sex": "Male",
        "measurements_cm": {
            "stature_cm": 176.0,
            "chest_cm": 91.0,
            "waist_cm": 74.0,
            "hips_cm": 90.0,
            "inseam_cm": 82.0,
            "shoulder_width_cm": 42.5,
            "arm_length_cm": 62.0,
        },
    },
    {
        "key": "male_athletic_muscular",
        "sex": "Male",
        "measurements_cm": {
            "stature_cm": 185.0,
            "chest_cm": 112.0,
            "waist_cm": 84.0,
            "hips_cm": 101.0,
            "inseam_cm": 86.0,
            "shoulder_width_cm": 51.0,
            "arm_length_cm": 65.5,
        },
    },
    {
        "key": "male_broad_heavy",
        "sex": "Male",
        "measurements_cm": {
            "stature_cm": 190.0,
            "chest_cm": 124.0,
            "waist_cm": 108.0,
            "hips_cm": 116.0,
            "inseam_cm": 86.5,
            "shoulder_width_cm": 53.5,
            "arm_length_cm": 67.5,
        },
    },
]

# How the PersonaBodyPreset fields map to ANSUR. These are closer definitions
# than the City Crowds outfit-shell vectors, but are still model measurement
# targets rather than the ANSUR caliper/tape on the same person.
PERSONA_DEFINITIONS = {
    "shoulder_width_cm": (
        "BodyMeasurements field doc: 'Biacromial shoulder width in centimeters'. "
        "Closest ANSUR comparator: biacromialbreadth (right-left acromion "
        "landmarks, beam caliper, seated). Closest available match in this "
        "probe; still a model measurement target vs a measured surface landmark."
    ),
    "arm_length_cm": (
        "BodyMeasurements field doc: 'Acromion-to-wrist arm length in "
        "centimeters'. Compared with ANSUR acromionradialelength + "
        "radialestylionlength (acromion -> radiale -> stylion, sum of two beam "
        "caliper lengths). Same general path, but sum of surface segments vs a "
        "single solver target; treat as a close proxy, not identical."
    ),
    "inseam_cm": (
        "BodyMeasurements field doc: 'Inseam (crotch-to-ankle) length in "
        "centimeters'. Compared with ANSUR crotchheight (floor to crotch, "
        "anthropometer). Related but not explicitly the same endpoint; proxy."
    ),
}

DEFINITIONS = {
    "stature": (
        "Our six presets: explicit City Crowds convention head_joint_y + 0.115 m "
        "(not a measured height). A2 macro probe: mesh y extent. ANSUR stature: "
        "anthropometer to top of head, Frankfurt plane, feet together. Comparable "
        "only as a stature proxy; the six-preset height is not a tape stature."
    ),
    "chest": (
        "Ours: convex hull perimeter of the City Crowds garment shell (jeans + "
        "turtleneck + loafers) at spine_05.y - 0.02, arm-dominant triangles "
        "removed. ANSUR chestcircumference: tape at chest point, anterior "
        "(fullest part of the chest; nipple level for males). Clothing ease, slice "
        "height and convex-hull-vs-tape differ."
    ),
    "waist": (
        "Ours: convex hull perimeter of the outfit shell at spine_03.y + 0.05. "
        "ANSUR waistcircumference: tape at the omphalion (navel) landmarks, not "
        "the natural waist. The slice height is not verified against omphalion; "
        "definition mismatch, plus clothing ease and convex hull."
    ),
    "hip": (
        "Ours: convex hull perimeter of the outfit shell at pelvis.y + 0.02. "
        "ANSUR buttockcircumference: tape at the buttock point posterior/lateral "
        "landmarks (greatest buttock prominence). Not the same landmark; plus "
        "clothing ease and convex hull."
    ),
    "shoulder_joint_span": (
        "Ours: skeleton upperarm_l <-> upperarm_r joint-origin distance (joint "
        "centers). ANSUR has no equivalent. biacromialbreadth is acromion-tip to "
        "acromion-tip (seated, beam caliper); bideltoidbreadth is outer deltoid "
        "to outer deltoid. Both are different landmarks and the preset span is "
        "much smaller; DO NOT treat as an ANSUR validation error."
    ),
    "upper_arm_length": (
        "Ours: skeleton shoulder joint -> elbow joint (joint centers). ANSUR "
        "acromionradialelength = acromion landmark -> radiale (elbow), beam "
        "caliper parallel to the arm; shoulderelbowlength = acromion -> "
        "olecranon bottom with elbow flexed 90 deg. Different endpoints; preset "
        "value is predictably shorter, so proxy only."
    ),
    "lower_arm_length": (
        "Ours: skeleton elbow joint -> wrist joint. ANSUR radialestylionlength = "
        "radiale (elbow) -> stylion (wrist), beam caliper. Closest analogue, but "
        "still joint centers vs surface landmarks; proxy only."
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile_rank(values: np.ndarray, x: float) -> float:
    """Mid-rank percentile (0..100) of x within values."""
    values = np.asarray(values)
    return float(100.0 * (np.sum(values < x) + 0.5 * np.sum(values == x)) / len(values))


def round3(x: float) -> float:
    return round(float(x), 3)


def describe(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    q = np.percentile(values, [5, 10, 25, 50, 75, 90, 95])
    return {
        "n": int(len(values)),
        "mean": round3(values.mean()),
        "sd": round3(values.std(ddof=1)),
        "p5": round3(q[0]),
        "p10": round3(q[1]),
        "p25": round3(q[2]),
        "p50": round3(q[3]),
        "p75": round3(q[4]),
        "p90": round3(q[5]),
        "p95": round3(q[6]),
    }


def load_ansur_sex(ansur_dir: Path, sex: str) -> list[dict]:
    meta = CSV_FILES[sex]
    path = ansur_dir / meta["file"]
    if not path.is_file():
        raise SystemExit(
            f"missing ANSUR II file {path}; download {meta['url']} into {ansur_dir}"
        )
    got_size = path.stat().st_size
    got_sha = sha256_file(path)
    if got_size != meta["bytes"] or got_sha != meta["sha256"]:
        raise SystemExit(
            f"ANSUR II {sex} file mismatch: bytes {got_size} (expected {meta['bytes']}), "
            f"sha256 {got_sha} (expected {meta['sha256']})"
        )
    # The male file is cp1252 (one Latin-1 byte in a free-text column) and the
    # female file is UTF-8. latin-1 decodes both losslessly for our numeric use.
    with path.open("r", encoding="latin-1", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if len(rows) != meta["rows"]:
        raise SystemExit(f"{sex}: expected {meta['rows']} rows, found {len(rows)}")
    records = []
    for row in rows:
        sid = row.get("subjectid") or row.get("SubjectId")
        if sid is None:
            raise SystemExit(f"{sex}: missing subject id column")
        rec = {"subject_id": str(sid), "sex": sex}
        rec["age"] = float(row["Age"])
        for name, col in ALL_COLUMNS.items():
            rec[name] = float(row[col]) * 0.1  # mm -> cm
        rec["arm_sum_cm"] = rec["acromion_radiale_cm"] + rec["radiale_stylion_cm"]
        # ANSUR's weightkg field is actually hectograms (OpenLab page note).
        rec["weight_kg"] = float(row["weightkg"]) * 0.1
        rec["bmi"] = rec["weight_kg"] / (rec["stature_cm"] / 100.0) ** 2
        if any(not np.isfinite(rec[k]) for k in [*ALL_COLUMNS, "arm_sum_cm", "age", "bmi"]):
            raise SystemExit(f"{sex}: non-finite numeric value for subject {sid}")
        rec["heldout"] = (
            int.from_bytes(
                hashlib.sha256(
                    f"{SPLIT_SALT}|{sex}|{sid}".encode("utf-8")
                ).digest()[:1],
                "big",
            )
            % 5
            == 0
        )
        records.append(rec)
    if len({rec["subject_id"] for rec in records}) != len(records):
        raise SystemExit(f"{sex}: duplicate subject ids")
    return records


def load_presets(ladder_path: Path, comparison_path: Path) -> list[dict]:
    ladder = json.loads(ladder_path.read_text())
    if ladder.get("schema") != "city-crowd-body-shape-ladder/1":
        raise SystemExit("unexpected ladder schema")
    presets = []
    for tier in ladder["tiers"].values():
        sex = tier["sex"]
        tier_name = tier["tier"]
        key = f"{sex.lower()}_{tier_name.lower().replace('weight', '')}"
        slices = tier["slices"]
        landmarks = tier["landmarks_m"]
        presets.append(
            {
                "key": key,
                "sex": sex,
                "tier": tier_name,
                "measurements_cm": {
                    "stature_cm": round3(tier["estimated_stature_cm"]),
                    "chest_cm": round3(slices["chest"]["perimeter_m"] * 100.0),
                    "waist_cm": round3(slices["waist"]["perimeter_m"] * 100.0),
                    "hip_cm": round3(slices["hip"]["perimeter_m"] * 100.0),
                    "shoulder_joint_span_cm": round3(landmarks["shoulder_joint_span"] * 100.0),
                    "upper_arm_length_cm": round3(landmarks["upperarm_len"] * 100.0),
                    "lower_arm_length_cm": round3(landmarks["lowerarm_len"] * 100.0),
                },
                "slice_provenance": "outfit shell (jeans+turtleneck+loafers) convex-hull perimeters",
            }
        )
    presets.sort(key=lambda p: PRESET_ORDER.index(p["key"]))
    if [p["key"] for p in presets] != PRESET_ORDER:
        raise SystemExit("preset keys/order do not match the expected six")

    # The committed comparison JSON says these six presets measure exactly their
    # ladder targets with the 128-control body-controls model. Check that the
    # numbers we compare are the measured preset outputs, not a separate design
    # copy (the comparison writes "measured.*").
    if comparison_path.is_file():
        comparison = json.loads(comparison_path.read_text())
        by_key = {p["key"]: p for p in comparison.get("presets", [])}
        for p in presets:
            measured = by_key[p["key"]]["measured"]
            checks = {
                "stature_cm": "height_cm",
                "chest_cm": "chest_cm",
                "waist_cm": "waist_cm",
                "hip_cm": "hips_cm",
                "shoulder_joint_span_cm": "shoulder_width_cm",
            }
            for ours, theirs in checks.items():
                if abs(p["measurements_cm"][ours] - float(measured[theirs])) > 0.01:
                    raise SystemExit(
                        f"preset {p['key']} {ours} disagrees with comparison measured {theirs}: "
                        f"{p['measurements_cm'][ours]} vs {measured[theirs]}"
                    )
    return presets


def compare_band(values: np.ndarray, preset: float) -> dict:
    abs_err = np.abs(values - preset)
    rel_err = abs_err / values * 100.0
    return {
        "median_abs_error_cm": round3(np.median(abs_err)),
        "p90_abs_error_cm": round3(np.percentile(abs_err, 90)),
        "median_relative_error_pct": round3(np.median(rel_err)),
        "p90_relative_error_pct": round3(np.percentile(rel_err, 90)),
        "median_signed_error_cm": round3(np.median(preset - values)),
    }


def fit_height_ols(train: list[dict], heldout: list[dict], target: str) -> dict:
    x_train = np.array([r["stature_cm"] for r in train], dtype=np.float64)
    y_train = np.array([r[target] for r in train], dtype=np.float64)
    design = np.column_stack([np.ones_like(x_train), x_train])
    coef, *_ = np.linalg.lstsq(design, y_train, rcond=None)
    x_test = np.array([r["stature_cm"] for r in heldout], dtype=np.float64)
    y_test = np.array([r[target] for r in heldout], dtype=np.float64)
    pred = coef[0] + coef[1] * x_test
    abs_err = np.abs(pred - y_test)
    rel_err = abs_err / y_test * 100.0
    return {
        "n_train": len(train),
        "n_heldout": len(heldout),
        "intercept_cm": round3(coef[0]),
        "slope_per_cm": round3(coef[1]),
        "median_abs_error_cm": round3(np.median(abs_err)),
        "p90_abs_error_cm": round3(np.percentile(abs_err, 90)),
        "median_relative_error_pct": round3(np.median(rel_err)),
        "p90_relative_error_pct": round3(np.percentile(rel_err, 90)),
    }


def preset_analysis(
    presets: list[dict], records: dict[str, list[dict]]
) -> tuple[list[dict], dict]:
    out = []
    for preset in presets:
        sex = preset["sex"]
        m = preset["measurements_cm"]
        train = [r for r in records[sex] if not r["heldout"]]
        heldout = [r for r in records[sex] if r["heldout"]]
        band = [r for r in heldout if abs(r["stature_cm"] - m["stature_cm"]) <= HEIGHT_BAND_CM]
        if len(band) < 30:
            raise SystemExit(f"preset {preset['key']} holdout band too small: {len(band)}")
        entry = {
            "key": preset["key"],
            "sex": sex,
            "tier": preset["tier"],
            "measurements_cm": m,
            "height_band_cm": HEIGHT_BAND_CM,
            "band_holdout_n": len(band),
        }
        core = {}
        for name, ansur_col in (
            ("chest_cm", "chestcircumference"),
            ("waist_cm", "waistcircumference"),
            ("hip_cm", "buttockcircumference"),
        ):
            values = np.array([r[name] for r in band], dtype=np.float64)
            train_values = np.array([r[name] for r in train], dtype=np.float64)
            core[name] = {
                "ansur_column": ansur_col,
                "ansur_band_p10_cm": round3(np.percentile(values, 10)),
                "ansur_band_median_cm": round3(np.median(values)),
                "ansur_band_p90_cm": round3(np.percentile(values, 90)),
                "preset_train_percentile": round3(percentile_rank(train_values, m[name])),
                **compare_band(values, m[name]),
            }
        entry["core"] = core

        # Definition-adjacent proxies: reported descriptively, NOT as a gate.
        adj = {}
        for name, candidates in {
            "shoulder_joint_span_cm": ["biacromial_cm", "bideltoid_cm"],
            "upper_arm_length_cm": ["acromion_radiale_cm", "shoulder_elbow_cm"],
            "lower_arm_length_cm": ["radiale_stylion_cm"],
        }.items():
            cand = {}
            for cname in candidates:
                values = np.array([r[cname] for r in band], dtype=np.float64)
                train_values = np.array([r[cname] for r in train], dtype=np.float64)
                cand[cname] = {
                    "ansur_column": ANALOG_COLUMNS[cname],
                    "ansur_band_p5_cm": round3(np.percentile(values, 5)),
                    "ansur_band_median_cm": round3(np.median(values)),
                    "ansur_band_p95_cm": round3(np.percentile(values, 95)),
                    "preset_train_percentile": round3(percentile_rank(train_values, m[name])),
                    "ratio_preset_to_band_median": round3(m[name] / np.median(values)),
                }
            adj[name] = {
                "comparable": False,
                "reason": "definition mismatch: joint-center/outfit measurement has no ANSUR equivalent; see definitions",
                "candidates": cand,
            }
        entry["definition_adjacent"] = adj
        out.append(entry)

    ranges = {}
    for name in ("chest_cm", "waist_cm", "hip_cm"):
        med = np.array([e["core"][name]["median_abs_error_cm"] for e in out])
        p90 = np.array([e["core"][name]["p90_abs_error_cm"] for e in out])
        rel = np.array([e["core"][name]["median_relative_error_pct"] for e in out])
        ranges[name] = {
            "median_abs_error_cm_min": round3(med.min()),
            "median_abs_error_cm_max": round3(med.max()),
            "p90_abs_error_cm_min": round3(p90.min()),
            "p90_abs_error_cm_max": round3(p90.max()),
            "median_relative_error_pct_min": round3(rel.min()),
            "median_relative_error_pct_max": round3(rel.max()),
        }
    return out, ranges


def persona_preset_analysis(records: dict[str, list[dict]]) -> tuple[list[dict], dict]:
    """Same-sex +/-2.5 cm band comparison for the six PersonaBodyPreset values."""
    specs = [
        ("stature_cm", "stature_cm", "stature"),
        ("chest_cm", "chest_cm", "chestcircumference"),
        ("waist_cm", "waist_cm", "waistcircumference"),
        ("hips_cm", "hip_cm", "buttockcircumference"),
        ("shoulder_width_cm", "biacromial_cm", "biacromialbreadth"),
        ("arm_length_cm", "arm_sum_cm", "acromionradialelength + radialestylionlength"),
        ("inseam_cm", "crotch_height_cm", "crotchheight"),
    ]
    out = []
    for preset in PERSONA_PRESETS:
        sex = preset["sex"]
        m = preset["measurements_cm"]
        train = [r for r in records[sex] if not r["heldout"]]
        heldout = [r for r in records[sex] if r["heldout"]]
        band = [r for r in heldout if abs(r["stature_cm"] - m["stature_cm"]) <= HEIGHT_BAND_CM]
        if len(band) < 25:
            raise SystemExit(
                f"persona preset {preset['key']} holdout band too small: {len(band)}"
            )
        comparisons = {}
        for our_name, ansur_field, ansur_label in specs:
            values = np.array([r[ansur_field] for r in band], dtype=np.float64)
            train_values = np.array([r[ansur_field] for r in train], dtype=np.float64)
            comparisons[our_name] = {
                "our_value_cm": round3(m[our_name]),
                "ansur_reference": ansur_label,
                "ansur_band_median_cm": round3(np.median(values)),
                "ansur_band_p5_cm": round3(np.percentile(values, 5)),
                "ansur_band_p95_cm": round3(np.percentile(values, 95)),
                "preset_train_percentile": round3(percentile_rank(train_values, m[our_name])),
                **compare_band(values, m[our_name]),
            }
        out.append(
            {
                "key": preset["key"],
                "sex": sex,
                "measurements_cm": m,
                "height_band_cm": HEIGHT_BAND_CM,
                "band_holdout_n": len(band),
                "comparisons": comparisons,
            }
        )

    ranges = {}
    for name, _, _ in specs:
        med = np.array([e["comparisons"][name]["median_abs_error_cm"] for e in out])
        p90 = np.array([e["comparisons"][name]["p90_abs_error_cm"] for e in out])
        rel = np.array([e["comparisons"][name]["median_relative_error_pct"] for e in out])
        ranges[name] = {
            "median_abs_error_cm_min": round3(med.min()),
            "median_abs_error_cm_max": round3(med.max()),
            "p90_abs_error_cm_min": round3(p90.min()),
            "p90_abs_error_cm_max": round3(p90.max()),
            "median_relative_error_pct_min": round3(rel.min()),
            "median_relative_error_pct_max": round3(rel.max()),
        }
    return out, ranges


def coverage_metrics(presets: list[dict], records: dict[str, list[dict]]) -> dict:
    result = {}
    for sex in ("Male", "Female"):
        train = [r for r in records[sex] if not r["heldout"]]
        heldout = [r for r in records[sex] if r["heldout"]]
        same = [p for p in presets if p["sex"] == sex]
        core_names = ["stature_cm", "chest_cm", "waist_cm", "hip_cm"]
        lo = {n: min(p["measurements_cm"][n] for p in same) for n in core_names}
        hi = {n: max(p["measurements_cm"][n] for p in same) for n in core_names}
        inside_matrix = np.array(
            [[lo[n] <= r[n] <= hi[n] for n in core_names] for r in heldout],
            dtype=bool,
        )
        means = {n: float(np.mean([r[n] for r in train])) for n in core_names}
        stds = {n: float(np.std([r[n] for r in train], ddof=1)) for n in core_names}
        dists = []
        chosen = {p["key"]: 0 for p in same}
        for r in heldout:
            best_key = None
            best = float("inf")
            for p in same:
                z = np.array(
                    [
                        (r[n] - means[n]) / stds[n]
                        - (p["measurements_cm"][n] - means[n]) / stds[n]
                        for n in core_names
                    ]
                )
                d = float(np.sqrt(np.mean(z * z)))
                if d < best:
                    best = d
                    best_key = p["key"]
            dists.append(best)
            chosen[best_key] += 1
        dists = np.array(dists)
        result[sex] = {
            "heldout_n": len(heldout),
            "same_sex_preset_envelope": {
                "bounds_cm": {
                    n: {"min": lo[n], "max": hi[n]} for n in core_names
                },
                "fraction_stature_inside": round3(inside_matrix[:, 0].mean()),
                "fraction_chest_inside": round3(inside_matrix[:, 1].mean()),
                "fraction_waist_inside": round3(inside_matrix[:, 2].mean()),
                "fraction_hip_inside": round3(inside_matrix[:, 3].mean()),
                "fraction_all3_girths_inside": round3(inside_matrix[:, 1:].all(axis=1).mean()),
                "fraction_all4_inside": round3(inside_matrix.all(axis=1).mean()),
            },
            "nearest_preset_rms_z": {
                "dimensions": core_names,
                "median": round3(np.median(dists)),
                "p90": round3(np.percentile(dists, 90)),
                "fraction_le_1_0": round3(np.mean(dists <= 1.0)),
                "fraction_le_2_0": round3(np.mean(dists <= 2.0)),
                "chosen_counts": chosen,
            },
            "bmi": {
                "train_median": round3(np.median([r["bmi"] for r in train])),
                "train_p10": round3(np.percentile([r["bmi"] for r in train], 10)),
                "train_p90": round3(np.percentile([r["bmi"] for r in train], 90)),
                "heldout_fraction_bmi_ge_25": round3(
                    np.mean([r["bmi"] >= 25.0 for r in heldout])
                ),
            },
        }
    return result


def macro_context(macro_probe_path: Path, records: dict[str, list[dict]]) -> dict:
    probe = json.loads(macro_probe_path.read_text())
    order = probe["evaluator"]["measurement_order"]
    values = probe["default_state"]["measurements_cm"]
    if order != [
        "stature",
        "chest_girth",
        "waist_girth",
        "hip_girth",
        "shoulder_joint_span",
        "upper_arm_length",
        "lower_arm_length",
    ]:
        raise SystemExit("unexpected macro probe measurement order")
    if len(values) != 7:
        raise SystemExit("macro default measurement vector must have 7 entries")
    out = {
        "source": "docs/persona/research/humanoit-macro-probe.json default_state.measurements_cm",
        "note": "Humanoit defaults: height=173, others 0 -> identity[0] = -0.1; not zero identity and not sex-labelled.",
        "measurement_order": order,
        "measurements_cm": [round3(v) for v in values],
        "percentiles_train": {},
        "definition_notes": {
            "shoulder_joint_span": DEFINITIONS["shoulder_joint_span"],
            "upper_arm_length": DEFINITIONS["upper_arm_length"],
            "lower_arm_length": DEFINITIONS["lower_arm_length"],
        },
    }
    for sex in ("Male", "Female"):
        train = [r for r in records[sex] if not r["heldout"]]
        table = {
            "stature": ["stature_cm"],
            "chest_girth": ["chest_cm"],
            "waist_girth": ["waist_cm"],
            "hip_girth": ["hip_cm"],
            "shoulder_joint_span": ["biacromial_cm", "bideltoid_cm"],
            "upper_arm_length": ["acromion_radiale_cm", "shoulder_elbow_cm"],
            "lower_arm_length": ["radiale_stylion_cm"],
        }
        pct = {}
        for j, name in enumerate(order):
            ansur_fields = table[name]
            pct[name] = {
                "value_cm": round3(values[j]),
                "ansur_percentiles": {
                    f: round3(percentile_rank(np.array([r[f] for r in train]), values[j]))
                    for f in ansur_fields
                },
            }
        out["percentiles_train"][sex] = pct
    return out


def macro_fixture_envelope(
    arrays: np.ndarray, records: dict[str, list[dict]], source: dict
) -> dict:
    order = [
        "stature",
        "chest_girth",
        "waist_girth",
        "hip_girth",
        "shoulder_joint_span",
        "upper_arm_length",
        "lower_arm_length",
    ]
    names = ["stature", "chest_girth", "waist_girth", "hip_girth",
             "shoulder_joint_span", "upper_arm_length", "lower_arm_length"]
    if order != names:
        raise SystemExit("unexpected macro-69 measurement order")
    out = {
        "source": source,
        "cases": len(arrays),
        "measurement_order": order,
        "range": {},
        "spectrum": {},
        "coverage_heldout": {},
    }
    for i, name in enumerate(names):
        v = arrays[:, i]
        out["range"][name] = {
            "min": round3(v.min()),
            "max": round3(v.max()),
        }
        out["spectrum"][name] = {
            "p5": round3(np.percentile(v, 5)),
            "median": round3(np.median(v)),
            "p95": round3(np.percentile(v, 95)),
        }
    for sex in ("Male", "Female"):
        heldout = [r for r in records[sex] if r["heldout"]]
        names_core = ["stature", "chest_girth", "waist_girth", "hip_girth"]
        idx = [names.index(n) for n in names_core]
        lo = arrays[:, idx].min(0)
        hi = arrays[:, idx].max(0)
        ansur = np.array([[r[n + "_cm"] for n in ["stature", "chest", "waist", "hip"]] for r in heldout])
        inside = np.all((ansur >= lo) & (ansur <= hi), axis=1)
        out["coverage_heldout"][sex] = {
            "fraction_all4_inside_envelope": round3(inside.mean()),
            "p5_p95_inside_envelope": {
                n: bool(lo[k] <= np.percentile(ansur[:, k], 5) and np.percentile(ansur[:, k], 95) <= hi[k])
                for k, n in enumerate(names_core)
            },
            "core_ranges": {
                n: {
                    "envelope_min": round3(lo[k]),
                    "envelope_max": round3(hi[k]),
                    "heldout_p5": round3(np.percentile(ansur[:, k], 5)),
                    "heldout_p95": round3(np.percentile(ansur[:, k], 95)),
                }
                for k, n in enumerate(names_core)
            },
        }
    return out


def macro_fixture_measurements(mhr_rig: Path, mhr_lod1: Path, ladder_path: Path) -> np.ndarray:
    """Evaluate the 69 committed macro states and apply the 7-vector operator."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import probe_persona_humanoit_macro_v122 as macro_probe
    import probe_persona_mhr_identity_v122 as identity_probe

    ladder = json.loads(ladder_path.read_text())
    fixture_path = ROOT / "docs" / "persona" / "research" / "humanoit-macro-parity-fixtures.json"
    fixture = json.loads(fixture_path.read_text())
    m = identity_probe.MhrEval(mhr_rig, mhr_lod1)
    tm = identity_probe.TierMeasurer(m, ladder["tiers"][macro_probe.REFERENCE_TIER])
    measured = []
    for case in fixture["cases"]:
        vertices, state = macro_probe.evaluate_identity45(m, case["identity"], case["skeleton"])
        measured.append(macro_probe.measure_from_arrays(tm, vertices, state))
    return np.array(measured, dtype=np.float64)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ansur-dir", type=Path, default=Path("/tmp/ansur2"))
    ap.add_argument("--ladder", type=Path, default=DEFAULT_LADDER)
    ap.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    ap.add_argument("--macro-probe", type=Path, default=DEFAULT_MACRO_PROBE)
    ap.add_argument("--mhr-rig", type=Path, default=None)
    ap.add_argument("--mhr-lod1", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    records = {sex: load_ansur_sex(args.ansur_dir, sex) for sex in ("Male", "Female")}
    split = {}
    for sex in ("Male", "Female"):
        n_hold = sum(r["heldout"] for r in records[sex])
        split[sex] = {
            "total": len(records[sex]),
            "heldout": n_hold,
            "train": len(records[sex]) - n_hold,
        }
    presets = load_presets(args.ladder, args.comparison)

    train_summary = {}
    for sex in ("Male", "Female"):
        train = [r for r in records[sex] if not r["heldout"]]
        measures = {
            name: describe(np.array([r[name] for r in train]))
            for name in [*ALL_COLUMNS, "arm_sum_cm"]
        }
        train_summary[sex] = {
            "n": len(train),
            "age_years": describe(np.array([r["age"] for r in train])),
            "bmi": describe(np.array([r["bmi"] for r in train])),
            "measures_cm": measures,
        }

    preset_entries, error_ranges = preset_analysis(presets, records)
    persona_entries, persona_ranges = persona_preset_analysis(records)
    baseline = {}
    for sex in ("Male", "Female"):
        train = [r for r in records[sex] if not r["heldout"]]
        heldout = [r for r in records[sex] if r["heldout"]]
        baseline[sex] = {
            "n_train": len(train),
            "n_heldout": len(heldout),
            "model": "per-sex OLS: target_cm = a + b * stature_cm; fit on train, evaluated on heldout",
            "targets": {
                target: fit_height_ols(train, heldout, target)
                for target in ("chest_cm", "waist_cm", "hip_cm")
            },
        }

    result = {
        "schema": "foreplay.persona.ansur2-validation-probe/1",
        "captured": "2026-12-21",
        "read_only": True,
        "raw_data_committed": False,
        "sources": {
            "dataset_page": "https://www.openlab.psu.edu/datasets/ansur2/",
            "report": {
                "citation": (
                    "Gordon, C.C., Blackwell, C.L., Bradtmiller, B., Parham, J.L., "
                    "Barrientos, P., Paquette, S.P., Corner, B.D., Carson, J.M., "
                    "Venezia, J.C., Rockwell, B.M., Mucher, M., and Kristensen, S., "
                    "2015, '2012 Anthropometric Survey of U.S. Army Personnel: "
                    "Methods and Summary Statistics.' Report No. NATICK/TR-15/007."
                ),
                "url": "https://tools.openlab.psu.edu/publicData/ANSURII-TR15-007.pdf",
            },
            "csv_files": CSV_FILES,
            "licence_note": (
                "ANSUR II data are publicly posted by Penn State's OPEN Design Lab "
                "and the report is marked approved for public release, distribution "
                "unlimited (2014). The dataset landing page has no explicit licence "
                "statement; raw CSV rows are not redistributed here, only aggregates."
            ),
            "not_a_probability_sample": (
                "Adult US Army/military sample (17-58; includes reservists), not a "
                "civilian-representative sample; mostly BMI >= 25. Use for shape "
                "ordering and ranges, not a universal body claim."
            ),
            "units_note": "ANSUR linear measures are mm; this probe converts mm -> cm (/10). weightkg is hectograms -> kg (/10).",
        },
        "split": {
            "salt": SPLIT_SALT,
            "rule": (
                "sha256('foreplay-ansur2-r16|' + sex + '|' + subjectid)[0] % 5 == 0 "
                "-> heldout (about 20%); all other rows train. Percentile reference and "
                "OLS are train; band errors are heldout."
            ),
            "counts": split,
        },
        "definitions": DEFINITIONS,
        "alignment": {
            "core": {
                "stature": "proxy",
                "chest_girth": "not_like_for_like",
                "waist_girth": "not_like_for_like",
                "hip_girth": "not_like_for_like",
            },
            "definition_adjacent_only": [
                "shoulder_joint_span",
                "upper_arm_length",
                "lower_arm_length",
            ],
            "note": "No ANSUR-equivalent measurement operator exists for ours yet; do not treat these errors as an A3 gate pass.",
        },
        "ansur_summary_train": train_summary,
        "preset_comparisons": preset_entries,
        "aggregate_preset_error_ranges": error_ranges,
        "persona_body_preset_source": (
            "crates/foreplay-persona/src/body_mhr.rs PersonaBodyPreset::measurements() "
            "(six calibrated reference-character presets)"
        ),
        "persona_body_preset_definitions": PERSONA_DEFINITIONS,
        "persona_body_preset_comparisons": persona_entries,
        "aggregate_persona_preset_error_ranges": persona_ranges,
        "height_ols_baseline": baseline,
        "coverage_heldout": coverage_metrics(presets, records),
        "macro_default": macro_context(args.macro_probe, records),
    }
    if args.mhr_rig is not None and args.mhr_lod1 is not None:
        arrays = macro_fixture_measurements(args.mhr_rig, args.mhr_lod1, args.ladder)
        result["macro_fixture_envelope"] = macro_fixture_envelope(
            arrays,
            records,
            {
                "generated_by": "scripts/probe_persona_ansur2_validation.py --mhr-rig --mhr-lod1",
                "fixture": "docs/persona/research/humanoit-macro-parity-fixtures.json",
                "evaluator": "scripts/probe_persona_humanoit_macro_v122.py evaluate_identity45 + measure_from_arrays",
                "slice_tier": "Male/NormalWeight",
                "note": "69 fixture states = default, all_min, all_max, 29 single-control min/max pairs, 8 random; not a population sample.",
            },
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    print("split:", {s: v for s, v in split.items()})
    print("aggregate preset error ranges:", json.dumps(error_ranges))
    return 0


if __name__ == "__main__":
    sys.exit(main())
