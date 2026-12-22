#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""ANSUR-landmark-matched surface measurement operator on MHR skin (round 17).

What this adds over the round-16 ANSUR probe
-------------------------------------------
Round 16 compared ANSUR tape measures with the City Crowds outfit-shell
operators (fixed joint-derived slice heights, convex hull, garment ease). This
probe builds the first bounded **ANSUR landmark-matched surface operator** on
the MHR skin mesh:

* slice height is the *subject's own* ANSUR vertical landmark height above the
  standing surface:
  - chest  -> `chestheight`  (vertical height of chest point, anterior)
  - waist  -> `waistheightomphalion` (vertical height of the anterior
              omphalion)
  - hip    -> `buttockheight` (vertical height of the buttock point, right
              lateral landmark)
  relative to the MHR mesh floor = min(y) after skinning;
* the contour is the actual horizontal **surface loop** from intersecting MHR
  triangles with the plane (segment stitching; not a convex hull). The torso
  loop is the loop with the largest projected perimeter; separate arm/hand
  loops at the tested heights are ignored (loop counts are recorded);
* perimeter = closed polygon length in cm; width/depth = x/z extent of that
  loop; area = polygon (shoelace) area in cm^2. ANSUR `chestbreadth` /
  `chestdepth`, `waistbreadth` / `waistdepth`, `hipbreadth` / `buttockdepth`
  are reported as secondary (caliper) comparators with explicit caveats:
  ANSUR chest breadth is measured with hands-on-hips and compressed at
  maximal inspiration, so it is not a like-for-like tape girth.
* the six MHR skin states are the six fitted MHR states from
  `mhr-identity-parity-probe.json` (`fit.tiers[].identity20` + `skeleton`),
  which reproduce the six City Crowds ladder measurement targets under the
  old operator to <0.01 cm (checked here again). They are not the City Crowds
  source characters; they are MHR bodies fitted to those six measurement
  vectors. identity45 = identity20 + zeros for head/hand identity.

What remains unmatched (explicit)
---------------------------------
- No exact omphalion / chest point anterior / buttock point *surface landmark*
  on the MHR skin: we match the subject's measured **vertical height** of that
  landmark; we do not identify a glTF vertex. Horizontal slice is the
  definition's natural plane.
- ANSUR chest circumference is measured at quiet respiration; MHR is its rest
  pose. Tape follows skin surface with light tension; our contour is exact
  geometric boundary, but breath/posture/compression are not modelled.
- Shoulder widths (biacromial / bideltoid) and limb lengths still have no
  landmark-matched surface operator here; not part of this probe's errors.
- Six fixed MHR presets vs held-out same-sex adults ±2.5 cm of the preset
  stature (the round-16 band). NOT refitted to ANSUR. No continuous body model
  or per-subject latent fit is attempted.

Inputs: public ANSUR II CSVs (hash-checked, local only) + official MHR
v1.2.2 rig.npz/lod1.npz (local only). Aggregate numbers only are written.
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
sys.path.insert(0, str(ROOT / "scripts"))

import probe_persona_ansur2_validation as ansur  # noqa: E402
import probe_persona_mhr_identity_v122 as identity_probe  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "persona" / "research" / "ansur-ii-landmark-validation.json"
DEFAULT_LADDER = ROOT / "docs" / "persona" / "city-crowd-body-shape-ladder.json"
DEFAULT_IDENTITY_PROBE = (
    ROOT / "docs" / "persona" / "research" / "mhr-identity-parity-probe.json"
)
DEFAULT_ANSUR_VALIDATION = (
    ROOT / "docs" / "persona" / "research" / "ansur-ii-validation.json"
)
DEFAULT_ANSUR_DIR = Path("/tmp/ansur2")
DEFAULT_RIG = Path("/tmp/mhr-common/rig.npz")
DEFAULT_LOD = Path("/tmp/mhr-lod1/lod1.npz")

# per-part ANSUR landmark columns (all linear values mm -> cm by /10)
LANDMARK_FIELDS = {
    "chest": {
        "height": "chestheight",
        "circumference": "chestcircumference",
        "breadth": "chestbreadth",
        "depth": "chestdepth",
        "height_field": "chest_height_cm",
        "breadth_field": "chest_breadth_cm",
        "depth_field": "chest_depth_cm",
    },
    "waist": {
        "height": "waistheightomphalion",
        "circumference": "waistcircumference",
        "breadth": "waistbreadth",
        "depth": "waistdepth",
        "height_field": "waist_height_omphalion_cm",
        "breadth_field": "waist_breadth_cm",
        "depth_field": "waist_depth_cm",
    },
    "hip": {
        "height": "buttockheight",
        "circumference": "buttockcircumference",
        "breadth": "hipbreadth",
        "depth": "buttockdepth",
        "height_field": "buttock_height_cm",
        "breadth_field": "hip_breadth_cm",
        "depth_field": "buttock_depth_cm",
    },
}
EXTRA_FIELDS = {
    "chest_height_cm": "chestheight",
    "waist_height_omphalion_cm": "waistheightomphalion",
    "buttock_height_cm": "buttockheight",
    "chest_breadth_cm": "chestbreadth",
    "chest_depth_cm": "chestdepth",
    "waist_breadth_cm": "waistbreadth",
    "waist_depth_cm": "waistdepth",
    "hip_breadth_cm": "hipbreadth",
    "buttock_depth_cm": "buttockdepth",
    "acromial_height_cm": "acromialheight",
    "crotch_height_cm": "crotchheight",
}

# The official arrays were locally verified by the previous probes.
EXPECTED_MHR_NPZ = {
    "rig": "58edb549bda280c0f42a991b5d7f623cf5193c95afc524b252bf0c546de276b7",
    "lod1": "c49cbd7cb05938c9c650b8f52a267769b23eb3a901c4eba272a66336eedebef4",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def r3(value: float) -> float:
    return round(float(value), 3)


def add_extra_columns(ansur_dir: Path) -> dict[str, list[dict]]:
    """Load round-16 records (same hash-check and split) + landmark columns."""
    records = {sex: ansur.load_ansur_sex(ansur_dir, sex) for sex in ("Male", "Female")}
    for sex in ("Male", "Female"):
        path = ansur_dir / ansur.CSV_FILES[sex]["file"]
        with path.open("r", encoding="latin-1", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != len(records[sex]):
            raise SystemExit(f"{sex}: extra-column row count mismatch")
        for rec, row in zip(records[sex], rows):
            sid = row.get("subjectid") or row.get("SubjectId")
            if str(sid) != rec["subject_id"]:
                raise SystemExit(f"{sex}: extra-column row order mismatch")
            for field, column in EXTRA_FIELDS.items():
                rec[field] = float(row[column]) * 0.1  # mm -> cm
    return records


def polygon_area(points_xz: np.ndarray) -> float:
    x = points_xz[:, 0]
    z = points_xz[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))))


def slice_surface_loops(vertices_cm: np.ndarray, faces: np.ndarray, y_cm: float) -> dict:
    """Horizontal plane-section on the MHR skin mesh.

    Returns all closed loops and the largest-perimeter (torso) loop. No convex
    hull: intersection points are connected by the actual triangle adjacency
    (shared mesh edge id). Vertices are cm, y_cm is cm from the mesh origin
    (caller adds floor). The plane is horizontal (y = const).
    """
    tri_y = vertices_cm[faces, 1] - y_cm
    has_cross = (tri_y.min(axis=1) < 0.0) & (tri_y.max(axis=1) > 0.0)
    crossing_faces = np.flatnonzero(has_cross)

    node_of_edge: dict[int, int] = {}
    points: list[np.ndarray] = []
    adjacency: dict[int, list[int]] = {}

    for face_index in crossing_faces:
        fv = faces[face_index]
        d = tri_y[face_index]
        ids = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            da, db = d[a], d[b]
            if (da < 0.0) != (db < 0.0):
                va, vb = int(fv[a]), int(fv[b])
                key = min(va, vb) * 100_000 + max(va, vb)
                if key not in node_of_edge:
                    t = da / (da - db)
                    node_of_edge[key] = len(points)
                    points.append(vertices_cm[va] + t * (vertices_cm[vb] - vertices_cm[va]))
                ids.append(node_of_edge[key])
        if len(ids) == 2:
            a, b = ids
            adjacency.setdefault(a, []).append(b)
            adjacency.setdefault(b, []).append(a)
        elif len(ids) != 2:
            raise RuntimeError(
                f"non-manifold plane crossing at face {face_index}: {len(ids)} crossings"
            )

    if any(len(neighbours) != 2 for neighbours in adjacency.values()):
        raise RuntimeError("plane-section graph is not a disjoint union of cycles")

    seen: set[int] = set()
    loops = []
    for start in adjacency:
        if start in seen:
            continue
        cycle: list[int] = []
        previous = -1
        current = start
        while current not in seen:
            seen.add(current)
            cycle.append(current)
            neighbours = [n for n in adjacency[current] if n != previous]
            if not neighbours:
                raise RuntimeError("open plane-section loop")
            previous, current = current, neighbours[0]
        p3 = np.array([points[i] for i in cycle], dtype=np.float64)
        p2 = p3[:, [0, 2]]
        d2 = np.diff(np.vstack([p2, p2[0]]), axis=0)
        loops.append(
            {
                "perimeter_cm": float(np.sqrt((d2 * d2).sum(axis=1)).sum()),
                "area_cm2": polygon_area(p2),
                "width_cm": float(np.ptp(p2[:, 0])),
                "depth_cm": float(np.ptp(p2[:, 1])),
                "centroid_x_cm": float(p2[:, 0].mean()),
                "centroid_z_cm": float(p2[:, 1].mean()),
                "points": p2,
                "point_count": int(len(cycle)),
            }
        )
    loops.sort(key=lambda loop: loop["perimeter_cm"], reverse=True)
    if not loops:
        raise RuntimeError("plane section produced no loops")
    main = loops[0]
    return {
        "main": main,
        "loop_count": len(loops),
        "other_perimeters_cm": [r3(x["perimeter_cm"]) for x in loops[1:]],
        "main_point_count": main["point_count"],
    }


def compare(measured: np.ndarray, actual: np.ndarray) -> dict:
    """Median/P90 absolute and relative error + signed bias (measured - actual)."""
    abs_err = np.abs(measured - actual)
    rel = abs_err / actual * 100.0
    return {
        "median_abs_error_cm": r3(np.median(abs_err)),
        "p90_abs_error_cm": r3(np.percentile(abs_err, 90)),
        "median_relative_error_pct": r3(np.median(rel)),
        "p90_relative_error_pct": r3(np.percentile(rel, 90)),
        "median_signed_error_cm": r3(np.median(measured - actual)),
    }


def load_fitted_states(identity_probe_path: Path) -> dict:
    probe = json.loads(identity_probe_path.read_text())
    if probe.get("schema") != "foreplay.persona.mhr-identity-parity-probe/1":
        raise SystemExit("unexpected identity probe schema")
    return {t["key"]: t for t in probe["fit"]["tiers"]}


def evaluate_fit(m, fit: dict) -> tuple[np.ndarray, np.ndarray, float, float]:
    identity20 = np.asarray(fit["identity20"], dtype=np.float64)
    skeleton68 = np.array(
        [float(fit["skeleton"].get(name, 0.0)) for name in m.param_names[136:204]],
        dtype=np.float64,
    )
    vertices_cm, _state = m.vertices(identity20, skeleton68)
    floor_cm = float(vertices_cm[:, 1].min())
    stature_cm = float(vertices_cm[:, 1].max() - floor_cm)
    return vertices_cm, skeleton68, floor_cm, stature_cm


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ansur-dir", type=Path, default=DEFAULT_ANSUR_DIR)
    ap.add_argument("--ladder", type=Path, default=DEFAULT_LADDER)
    ap.add_argument("--identity-probe", type=Path, default=DEFAULT_IDENTITY_PROBE)
    ap.add_argument("--ansur-validation", type=Path, default=DEFAULT_ANSUR_VALIDATION)
    ap.add_argument("--mhr-rig", type=Path, default=DEFAULT_RIG)
    ap.add_argument("--mhr-lod1", type=Path, default=DEFAULT_LOD)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    for label, path in (
        ("mhr rig", args.mhr_rig),
        ("mhr lod1", args.mhr_lod1),
        ("identity probe", args.identity_probe),
    ):
        if not path.is_file():
            print(f"missing {label}: {path}", file=sys.stderr)
            return 2

    rig_sha = sha256_file(args.mhr_rig)
    lod_sha = sha256_file(args.mhr_lod1)
    if rig_sha != EXPECTED_MHR_NPZ["rig"] or lod_sha != EXPECTED_MHR_NPZ["lod1"]:
        raise SystemExit(
            "MHR npz digest mismatch: "
            f"rig {rig_sha} lod1 {lod_sha} (expected {EXPECTED_MHR_NPZ})"
        )

    records = add_extra_columns(args.ansur_dir)
    split_counts = {
        sex: {
            "total": len(records[sex]),
            "heldout": sum(r["heldout"] for r in records[sex]),
            "train": sum(not r["heldout"] for r in records[sex]),
        }
        for sex in ("Male", "Female")
    }

    ladder = json.loads(args.ladder.read_text())
    presets = ansur.load_presets(args.ladder, ansur.DEFAULT_COMPARISON)
    fits = load_fitted_states(args.identity_probe)

    # The round-16 receipt is referenced for provenance; its preset errors are
    # re-derived below from the same fitted bodies and same held-out bands.
    round16 = json.loads(args.ansur_validation.read_text())
    round16_errors = {
        e["key"]: {part: (e["core"][part + "_cm"]["median_abs_error_cm"],
                           e["core"][part + "_cm"]["p90_abs_error_cm"])
                   for part in ("chest", "waist", "hip")}
        for e in round16["preset_comparisons"]
    }

    m = identity_probe.MhrEval(args.mhr_rig, args.mhr_lod1)
    face_keep = ~identity_probe.arm_vertex_mask(
        m.joint_names, m.skin_idx, m.skin_w
    )[m.faces].any(axis=1)

    per_preset = []
    # Aggregate diagnostics pooled over all band subjects and parts.
    surface_minus_hull = []
    loop_counts = []
    hull_at_ansur_height_errors = {p: ([], []) for p in ("chest", "waist", "hip")}
    old_errors = {p: ([], []) for p in ("chest", "waist", "hip")}
    new_errors = {p: ([], []) for p in ("chest", "waist", "hip")}

    for preset in presets:
        key = preset["key"]
        sex = preset["sex"]
        tier = preset["tier"]
        target_stature = preset["measurements_cm"]["stature_cm"]
        fit = fits[key]
        vertices_cm, skeleton68, floor_cm, mhr_stature_cm = evaluate_fit(m, fit)

        # Old operator on this very body: tier slice heights, hull after
        # arm-dominant triangle removal. Reproduces the City Crowds ladder
        # targets (checked below with TierMeasurer).
        tier_obj = ladder["tiers"][f"{sex}/{tier}"]
        tm = identity_probe.TierMeasurer(m, tier_obj)
        old_vec = tm.measure(np.asarray(fit["identity20"]), skeleton68)
        old_girths = old_vec[1:4]
        target_girths = np.array(
            [
                preset["measurements_cm"]["chest_cm"],
                preset["measurements_cm"]["waist_cm"],
                preset["measurements_cm"]["hip_cm"],
            ]
        )
        old_max_delta = float(np.max(np.abs(old_girths - target_girths)))
        if old_max_delta > 0.01:
            raise SystemExit(f"{key}: old operator does not reproduce target: {old_max_delta:.4f} cm")

        heldout = [r for r in records[sex] if r["heldout"]]
        band = [r for r in heldout if abs(r["stature_cm"] - target_stature) <= ansur.HEIGHT_BAND_CM]
        n = len(band)
        if n < 25:
            raise SystemExit(f"{key}: band too small ({n})")

        part_entries = {}
        for part in ("chest", "waist", "hip"):
            f = LANDMARK_FIELDS[part]
            measured_perimeter = np.empty(n)
            measured_width = np.empty(n)
            measured_depth = np.empty(n)
            measured_area = np.empty(n)
            hull_loop = np.empty(n)
            hull_ansur_h = np.empty(n)
            actual = np.empty(n)
            actual_breadth = np.empty(n)
            actual_depth = np.empty(n)
            subj_loop_counts = []
            for i, rec in enumerate(band):
                y_cm = floor_cm + rec[f["height_field"]]
                section = slice_surface_loops(vertices_cm, m.faces, y_cm)
                main = section["main"]
                measured_perimeter[i] = main["perimeter_cm"]
                measured_width[i] = main["width_cm"]
                measured_depth[i] = main["depth_cm"]
                measured_area[i] = main["area_cm2"]
                hull_loop[i] = identity_probe.convex_hull_perimeter(main["points"])
                # Same ANSUR plane, old hull algorithm over non-arm faces (m).
                hull_ansur_h[i] = (
                    identity_probe.slice_hull_perimeter(
                        vertices_cm * 0.01, m.faces, y_cm * 0.01, face_keep
                    )[0]
                    * 100.0
                )
                actual[i] = rec[part + "_cm"]
                actual_breadth[i] = rec[f["breadth_field"]]
                actual_depth[i] = rec[f["depth_field"]]
                subj_loop_counts.append(section["loop_count"])
                surface_minus_hull.append(measured_perimeter[i] - hull_loop[i])
                loop_counts.append(section["loop_count"])

            new_stats = compare(measured_perimeter, actual)
            old_array = np.full(n, old_girths[("chest", "waist", "hip").index(part)])
            old_stats = compare(old_array, actual)
            old_errors[part][0].append(old_stats["median_abs_error_cm"])
            old_errors[part][1].append(old_stats["p90_abs_error_cm"])
            new_errors[part][0].append(new_stats["median_abs_error_cm"])
            new_errors[part][1].append(new_stats["p90_abs_error_cm"])
            hull_ansur_stats = compare(hull_ansur_h, actual)
            hull_at_ansur_height_errors[part][0].append(hull_ansur_stats["median_abs_error_cm"])
            hull_at_ansur_height_errors[part][1].append(hull_ansur_stats["p90_abs_error_cm"])
            old_vs_new = (
                "improved" if new_stats["median_abs_error_cm"] < old_stats["median_abs_error_cm"] else "worse"
            )
            ellipse_area = np.pi / 4.0 * actual_breadth * actual_depth
            part_entries[part] = {
                "ansur_height_column": f["height"],
                "ansur_circumference_column": f["circumference"],
                "ansur_breadth_column": f["breadth"],
                "ansur_depth_column": f["depth"],
                "old_operator": {
                    "girth_cm": r3(old_girths[("chest", "waist", "hip").index(part)]),
                    **old_stats,
                },
                "matched_surface_loop": {
                    **new_stats,
                    "mhr_median_cm": r3(np.median(measured_perimeter)),
                    "ansur_band_median_cm": r3(np.median(actual)),
                    "ansur_band_p10_cm": r3(np.percentile(actual, 10)),
                    "ansur_band_p90_cm": r3(np.percentile(actual, 90)),
                },
                "width": {
                    "mhr_median_cm": r3(np.median(measured_width)),
                    "ansur_band_median_cm": r3(np.median(actual_breadth)),
                    **compare(measured_width, actual_breadth),
                },
                "depth": {
                    "mhr_median_cm": r3(np.median(measured_depth)),
                    "ansur_band_median_cm": r3(np.median(actual_depth)),
                    **compare(measured_depth, actual_depth),
                },
                "area_cm2": {
                    "mhr_median": r3(np.median(measured_area)),
                    "ansur_ellipse_reference_median": r3(np.median(ellipse_area)),
                    "median_abs_error_cm2": r3(
                        np.median(np.abs(measured_area - ellipse_area))
                    ),
                },
                "hull_of_same_loop": {
                    "median_abs_error_cm": r3(
                        np.median(np.abs(hull_loop - actual))
                    ),
                    **compare(hull_loop, actual),
                },
                "hull_at_ansur_height_old_algorithm": hull_ansur_stats,
                "loop_count": {
                    "min": int(min(subj_loop_counts)),
                    "median": float(np.median(subj_loop_counts)),
                    "max": int(max(subj_loop_counts)),
                },
                "old_vs_matched": old_vs_new,
            }

        per_preset.append(
            {
                "key": key,
                "sex": sex,
                "tier": tier,
                "band_holdout_n": n,
                "height_band_cm": ansur.HEIGHT_BAND_CM,
                "target_stature_cm": target_stature,
                "mhr_stature_cm": r3(mhr_stature_cm),
                "old_operator_target_max_delta_cm": r3(old_max_delta),
                "parts": part_entries,
            }
        )

    deltas_median = []
    deltas_p90 = []
    for key in [p["key"] for p in per_preset]:
        for part in ("chest", "waist", "hip"):
            entry = next(p for p in per_preset if p["key"] == key)["parts"][part]
            deltas_median.append(
                entry["matched_surface_loop"]["median_abs_error_cm"]
                - entry["old_operator"]["median_abs_error_cm"]
            )
            deltas_p90.append(
                entry["matched_surface_loop"]["p90_abs_error_cm"]
                - entry["old_operator"]["p90_abs_error_cm"]
            )
    deltas_median = np.array(deltas_median)
    deltas_p90 = np.array(deltas_p90)

    result = {
        "schema": "foreplay.persona.ansur2-landmark-operator-probe/1",
        "captured": "2026-12-21",
        "read_only": True,
        "raw_data_committed": False,
        "sources": {
            "ansur_validation": {
                "path": str(args.ansur_validation.relative_to(ROOT))
                if args.ansur_validation.is_relative_to(ROOT)
                else str(args.ansur_validation),
                "sha256": sha256_file(args.ansur_validation),
            },
            "identity_probe": {
                "path": str(args.identity_probe.relative_to(ROOT))
                if args.identity_probe.is_relative_to(ROOT)
                else str(args.identity_probe),
                "sha256": sha256_file(args.identity_probe),
            },
            "mhr_rig_npz_sha256": rig_sha,
            "mhr_lod1_npz_sha256": lod_sha,
            "ansur_csv_files": ansur.CSV_FILES,
            "note": "ANSUR CSVs and MHR NPZ arrays are local-only and not redistributed; this receipt is aggregates only.",
        },
        "split": {
            "rule": "same round-16 deterministic salt/sha split: sha256('foreplay-ansur2-r16|'+sex+'|'+subjectid)[0] % 5 == 0 -> heldout",
            "counts": split_counts,
        },
        "operator": {
            "name": "ANSUR-height + horizontal surface-loop torso circumference",
            "height_rule": (
                "y_slice_cm = min_y(MHR skinned vertices) + subject's own ANSUR vertical landmark height "
                "(chestheight / waistheightomphalion / buttockheight, mm->cm). Not stature-normalised; "
                "same absolute height from the standing surface as the ANSUR definition."
            ),
            "contour_rule": (
                "Intersect MHR triangles with horizontal plane; stitch crossing edges by shared mesh edge; "
                "closed loops; choose loop with largest projected perimeter (torso). Limb loops are ignored. "
                "Perimeter is the closed polygon length (true surface section), not convex hull."
            ),
            "secondary_rule": (
                "width = x extent of chosen loop; depth = z extent; area = polygon shoelace area. "
                "ANSUR breadth/depth are caliper measures: chest breadth was taken with hands on hips "
                "and tissue compressed at maximal inspiration; these secondary comparisons are not "
                "a validation pass/fail criterion."
            ),
            "landmark_slices": {
                p: {k: v for k, v in LANDMARK_FIELDS[p].items() if k != "height_field"}
                for p in ("chest", "waist", "hip")
            },
            "fit_states": (
                "six mhr-identity-parity-probe.json fit.tiers states: identity20 + skeleton68, identity45 = "
                "identity20 + zeros for head/hand; these MHR skins reproduce the City Crowds ladder target "
                "vector under the old operator to <0.01 cm (recorded per preset)."
            ),
            "remaining_unmatched": [
                "exact omphalion / chest point anterior / buttock point surface landmarks are not located on the MHR mesh; only their subject-specific vertical heights are matched",
                "respiration, posture and tape compression are not modelled (MHR rest pose; ANSUR chest breadth compressed at maximal inspiration)",
                "shoulder biacromial/bideltoid widths and limb lengths are not measured by this operator",
                "the six MHR bodies are fits to City Crowds ladder targets from round 16, not re-fit to ANSUR",
            ],
        },
        "six_mhr_presets": per_preset,
        "aggregate": {
            "old_vs_matched": {
                "cells": 18,
                "median_cells_improved": int((deltas_median < 0).sum()),
                "p90_cells_improved": int((deltas_p90 < 0).sum()),
                "mean_old_median_abs_error_cm": r3(np.mean([v for k in old_errors for v in old_errors[k][0]])),
                "mean_new_median_abs_error_cm": r3(np.mean([v for k in new_errors for v in new_errors[k][0]])),
                "mean_old_p90_abs_error_cm": r3(np.mean([v for k in old_errors for v in old_errors[k][1]])),
                "mean_new_p90_abs_error_cm": r3(np.mean([v for k in new_errors for v in new_errors[k][1]])),
                "median_old_median_abs_error_cm": r3(np.median([v for k in old_errors for v in old_errors[k][0]])),
                "median_new_median_abs_error_cm": r3(np.median([v for k in new_errors for v in new_errors[k][0]])),
                "deltas_median_cm": [r3(x) for x in deltas_median],
                "deltas_p90_cm": [r3(x) for x in deltas_p90],
                "note": "delta = matched_surface_loop - old_operator (negative = improved); 18 = 6 presets x 3 parts. Old operator values were re-measured on the same fitted MHR bodies (TierMeasurer), not copied from the preset ladder."
            },
            "surface_vs_hull_same_loop": {
                "median_abs_difference_cm": r3(np.median(np.abs(surface_minus_hull))),
                "p90_abs_difference_cm": r3(np.percentile(np.abs(surface_minus_hull), 90)),
                "n_slices": len(surface_minus_hull),
            },
            "hulls_at_ansur_height_old_algorithm_median_abs_error_cm": {
                p: [r3(v) for v in hull_at_ansur_height_errors[p][0]]
                for p in hull_at_ansur_height_errors
            },
            "loop_count": {
                "n_slices": len(loop_counts),
                "min": int(min(loop_counts)),
                "median": float(np.median(loop_counts)),
                "max": int(max(loop_counts)),
            },
            "round16_old_error_pin": {
                e["key"]: round16_errors[e["key"]] for e in round16["preset_comparisons"]
            },
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    print("split", split_counts)
    print("improved cells median", int((deltas_median < 0).sum()), "of", len(deltas_median))
    print("mean old/new med abs", result["aggregate"]["old_vs_matched"]["mean_old_median_abs_error_cm"], result["aggregate"]["old_vs_matched"]["mean_new_median_abs_error_cm"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
