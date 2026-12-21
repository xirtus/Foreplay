#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Round-19 broader per-subject ANSUR->MHR fit + additional held-out measures.

Adds, on a stature-stratified expanded pilot (default 20 male + 20 female):

* three new held-out circumferences never used in the objective:
  - wrist: plane through the MHR `r_wrist` joint perpendicular to the
    lowarm->wrist axis; loop nearest the wrist joint (ANSUR wristcircumference
    is at the stylion perpendicular to the forearm);
  - calf: maximum horizontal leg-loop perimeter over a 24-level scan from
    above the lateral malleolus height to below the kneeheightmidpatella;
  - thigh: maximum leg-loop perimeter (when the two legs are still separate)
    between knee and crotch;
* definition-adjacent limb lengths from MHR skeleton joint origins:
  upper arm (uparm->lowarm), lower arm (lowarm->wrist), arm total; compared to
  ANSUR acromionradialelength / radialestylionlength and shoulderelbowlength.
  Shoulder joint span is retained as a descriptive shoulder-definition
  comparator only (ANSUR biacromial = acromion tips, bideltoid = deltoid
  margins; neither equals joint-center span, so NOT a gate);
* replicate the round-18 4-target fit (stature + chest + waist + hip) with the
  same 31-variable solver, now on 40 subjects, and re-check the original six
  width/depth held-out fields.

Unavailable/unresolved ANSUR names: biceps and forearm circumference are
flexed-pose measurements (ANSUR definition), MHR here is rest pose; ANSUR has
no knee or elbow circumference column; no infrathyroid height column to anchor
neck circumference; shoulder biacromial has no MHR surface landmark. These are
recorded as gaps rather than silently replaced.

No runtime changes. Raw rows and MHR arrays stay local; receipt is aggregate
only (no ids or per-subject rows).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, "/tmp/mhr-probe-scipy")

import probe_persona_ansur2_subject_fit as sf  # noqa: E402
import probe_persona_ansur2_landmark_operator as landmark  # noqa: E402
import probe_persona_mhr_identity_v122 as identity_probe  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "persona" / "research" / "ansur-ii-subject-fit-extended.json"

# Extra ANSUR columns needed by the new held-out measures (all linear mm -> cm;
# height fields are already attached by landmark.add_extra_columns for some).
EXTRA_ANSUR = {
    "wrist_circ_cm": "wristcircumference",
    "calf_circ_cm": "calfcircumference",
    "thigh_circ_cm": "thighcircumference",
    "acromion_radiale_cm": "acromionradialelength",
    "radiale_stylion_cm": "radialestylionlength",
    "shoulder_elbow_cm": "shoulderelbowlength",
    "biacromial_cm": "biacromialbreadth",
    "bideltoid_cm": "bideltoidbreadth",
    "knee_height_cm": "kneeheightmidpatella",
    "ankle_height_cm": "lateralmalleolusheight",
    "crotch_height_cm": "crotchheight",
    "acromial_height_cm": "acromialheight",
    "wrist_height_cm": "wristheight",
    "neck_circ_cm": "neckcircumference",
    "neck_circ_base_cm": "neckcircumferencebase",
    "span_cm": "span",
    "head_circ_cm": "headcircumference",
    "biceps_flexed_cm": "bicepscircumferenceflexed",
    "forearm_flexed_cm": "forearmcircumferenceflexed",
}


def attach_extra(records: dict[str, list[dict]], ansur_dir: Path) -> None:
    for sex in ("Male", "Female"):
        path = ansur_dir / landmark.ansur.CSV_FILES[sex]["file"]
        with path.open("r", encoding="latin-1", newline="") as handle:
            rows = list(csv.DictReader(handle))
        by_id = {(r.get("subjectid") or r.get("SubjectId")): r for r in rows}
        if len(by_id) != len(records[sex]):
            raise SystemExit("extra-column join size mismatch")
        for rec in records[sex]:
            row = by_id[rec["subject_id"]]
            for field, col in EXTRA_ANSUR.items():
                rec[field] = float(row[col]) * 0.1
        # convenience aggregate columns used as limb-length comparators
        for rec in records[sex]:
            rec["arm_surface_sum_cm"] = rec["acromion_radiale_cm"] + rec["radiale_stylion_cm"]


def plane_loops(vertices_cm: np.ndarray, faces: np.ndarray, p0: np.ndarray, normal: np.ndarray) -> list[dict]:
    """All closed loops from a general 3-D plane section (n . (p - p0) = 0)."""
    d = (vertices_cm - p0) @ normal
    tri_d = d[faces]
    has_cross = (tri_d.min(axis=1) < 0.0) & (tri_d.max(axis=1) > 0.0)
    crossing = np.flatnonzero(has_cross)
    node_of: dict[int, int] = {}
    points: list[np.ndarray] = []
    adjacency: dict[int, list[int]] = {}
    for fi in crossing:
        fv = faces[fi]
        td = tri_d[fi]
        ids = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            da, db = td[a], td[b]
            if (da < 0.0) != (db < 0.0):
                va, vb = int(fv[a]), int(fv[b])
                key = min(va, vb) * 100_000 + max(va, vb)
                if key not in node_of:
                    node_of[key] = len(points)
                    t = da / (da - db)
                    points.append(vertices_cm[va] + t * (vertices_cm[vb] - vertices_cm[va]))
                ids.append(node_of[key])
        if len(ids) == 2:
            a, b = ids
            adjacency.setdefault(a, []).append(b)
            adjacency.setdefault(b, []).append(a)
    seen: set[int] = set()
    loops = []
    for start in adjacency:
        if start in seen:
            continue
        cyc = []
        prev = -1
        cur = start
        while cur not in seen:
            seen.add(cur)
            cyc.append(cur)
            nbs = [n for n in adjacency[cur] if n != prev]
            if not nbs:
                break
            prev, cur = cur, nbs[0]
        if len(cyc) < 3:
            continue
        p3 = np.array([points[i] for i in cyc], dtype=np.float64)
        d3 = np.diff(np.vstack([p3, p3[0]]), axis=0)
        loops.append(
            {
                "perimeter_cm": float(np.sqrt((d3 * d3).sum(axis=1)).sum()),
                "centroid": p3.mean(axis=0),
                "point_count": int(len(cyc)),
            }
        )
    return loops


def extended_metrics(records: list[dict], x: np.ndarray, m) -> dict[str, np.ndarray]:
    """All measures on one state for each record (targets, heldout, definitions)."""
    v, st = m.vertices(x[:20], x[20:])
    floor = float(v[:, 1].min())
    n = len(records)
    keys = [
        "stature_cm", "chest_cm", "waist_cm", "hip_cm",
        "chest_breadth_cm", "chest_depth_cm", "waist_breadth_cm", "waist_depth_cm",
        "hip_breadth_cm", "buttock_depth_cm",
        "wrist_cm", "calf_cm", "thigh_cm",
        "upper_arm_joint_cm", "lower_arm_joint_cm", "arm_total_joint_cm",
        "shoulder_joint_span_cm",
    ]
    out = {k: np.empty(n) for k in keys}
    jn = m.joint_names
    i_r_lowarm, i_r_wrist = jn.index("r_lowarm"), jn.index("r_wrist")
    i_l_lowarm, i_l_wrist = jn.index("l_lowarm"), jn.index("l_wrist")
    i_up_r, i_up_l = jn.index("r_uparm"), jn.index("l_uparm")

    for i, rec in enumerate(records):
        out["stature_cm"][i] = v[:, 1].max() - floor
        for part in ("chest", "waist", "hip"):
            f = landmark.LANDMARK_FIELDS[part]
            main = landmark.slice_surface_loops(
                v, m.faces, floor + rec[f["height_field"]]
            )["main"]
            out[part + "_cm"][i] = main["perimeter_cm"]
            out[f["breadth_field"]][i] = main["width_cm"]
            out[f["depth_field"]][i] = main["depth_cm"]

        # wrist: plane through r_wrist joint, normal to forearm axis; choose
        # the loop nearest that joint (the other loops are the body/arms).
        p0 = st[i_r_wrist, :3]
        axis = p0 - st[i_r_lowarm, :3]
        nrm = axis / np.linalg.norm(axis)
        wloops = plane_loops(v, m.faces, p0, nrm)
        if not wloops:
            raise RuntimeError(f"no wrist loop for subject {rec['subject_id']}")
        chosen = min(wloops, key=lambda z: float(np.linalg.norm(z["centroid"] - p0)))
        out["wrist_cm"][i] = chosen["perimeter_cm"]

        # calf: maximum of a 24-point horizontal scan on the lower leg.
        calf_heights = np.linspace(
            rec["ankle_height_cm"] + 0.5, rec["knee_height_cm"] - 0.5, 24
        )
        calf_values = []
        for h in calf_heights:
            sec = landmark.slice_surface_loops(v, m.faces, floor + h)
            calf_values.append(sec["main"]["perimeter_cm"])
        out["calf_cm"][i] = max(calf_values)

        # thigh: maximum leg-loop perimeter while the two legs are separate.
        thigh_heights = np.linspace(
            rec["knee_height_cm"] + 2.0, rec["crotch_height_cm"] - 0.5, 20
        )
        thigh_values = []
        for h in thigh_heights:
            sec = landmark.slice_surface_loops(v, m.faces, floor + h)
            if sec["loop_count"] >= 2:
                thigh_values.append(sec["main"]["perimeter_cm"])
        if not thigh_values:
            raise RuntimeError(f"no separate-leg loop for subject {rec['subject_id']}")
        out["thigh_cm"][i] = max(thigh_values)

        up_r = float(np.linalg.norm(st[i_up_r, :3] - st[i_r_lowarm, :3]))
        up_l = float(np.linalg.norm(st[i_up_l, :3] - st[i_l_lowarm, :3]))
        lo_r = float(np.linalg.norm(st[i_r_lowarm, :3] - st[i_r_wrist, :3]))
        lo_l = float(np.linalg.norm(st[i_l_lowarm, :3] - st[i_l_wrist, :3]))
        out["upper_arm_joint_cm"][i] = 0.5 * (up_r + up_l)
        out["lower_arm_joint_cm"][i] = 0.5 * (lo_r + lo_l)
        out["arm_total_joint_cm"][i] = out["upper_arm_joint_cm"][i] + out["lower_arm_joint_cm"][i]
        out["shoulder_joint_span_cm"][i] = float(
            np.linalg.norm(st[i_up_l, :3] - st[i_up_r, :3])
        )
    return out


def stats(values: np.ndarray, actual: np.ndarray) -> dict:
    err = np.abs(values - actual)
    rel = err / actual * 100.0
    return {
        "median_abs_error_cm": sf.r3(np.median(err)),
        "p90_abs_error_cm": sf.r3(np.percentile(err, 90)),
        "median_relative_error_pct": sf.r3(np.median(rel)),
        "p90_relative_error_pct": sf.r3(np.percentile(rel, 90)),
    }


def improvement(before: np.ndarray, after: np.ndarray, actual: np.ndarray) -> dict:
    eb = np.abs(before - actual)
    ea = np.abs(after - actual)
    return {
        "median_abs_before_cm": sf.r3(np.median(eb)),
        "median_abs_after_cm": sf.r3(np.median(ea)),
        "p90_abs_before_cm": sf.r3(np.percentile(eb, 90)),
        "p90_abs_after_cm": sf.r3(np.percentile(ea, 90)),
        "subjects_improved": int(np.sum(ea < eb)),
        "median_abs_improvement_cm": sf.r3(np.median(eb) - np.median(ea)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ansur-dir", type=Path, default=landmark.DEFAULT_ANSUR_DIR)
    ap.add_argument("--mhr-rig", type=Path, default=landmark.DEFAULT_RIG)
    ap.add_argument("--mhr-lod1", type=Path, default=landmark.DEFAULT_LOD)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-per-sex", type=int, default=20)
    ap.add_argument("--prior", type=float, default=0.05)
    ap.add_argument("--max-nfev", type=int, default=60)
    args = ap.parse_args(argv)

    records_by_sex = landmark.add_extra_columns(args.ansur_dir)
    attach_extra(records_by_sex, args.ansur_dir)
    all_records = records_by_sex["Male"] + records_by_sex["Female"]
    pilot = sf.pick_pilot(all_records, args.n_per_sex, sf.DEFAULT_PILOT_SALT)
    n = len(pilot)

    m = identity_probe.MhrEval(args.mhr_rig, args.mhr_lod1)
    lb, ub = identity_probe.make_bounds(m)
    skeleton_indices = [m.param_names.index(name) for name in sf.SKELETON_SUBSET]
    free_i = np.array(list(range(20)) + [20 + (i - 136) for i in skeleton_indices])

    targets = {
        "wrist_cm": np.array([r["wrist_circ_cm"] for r in pilot]),
        "calf_cm": np.array([r["calf_circ_cm"] for r in pilot]),
        "thigh_cm": np.array([r["thigh_circ_cm"] for r in pilot]),
        "upper_arm_joint_cm": np.array([r["acromion_radiale_cm"] for r in pilot]),
        "lower_arm_joint_cm": np.array([r["radiale_stylion_cm"] for r in pilot]),
        "arm_total_joint_cm": np.array([r["arm_surface_sum_cm"] for r in pilot]),
        "shoulder_joint_span_cm": np.array([r["biacromial_cm"] for r in pilot]),
    }
    girth_targets = {
        "chest_cm": np.array([r["chest_cm"] for r in pilot]),
        "waist_cm": np.array([r["waist_cm"] for r in pilot]),
        "hip_cm": np.array([r["hip_cm"] for r in pilot]),
    }
    widthdepth_targets = {
        "chest_breadth_cm": np.array([r["chest_breadth_cm"] for r in pilot]),
        "chest_depth_cm": np.array([r["chest_depth_cm"] for r in pilot]),
        "waist_breadth_cm": np.array([r["waist_breadth_cm"] for r in pilot]),
        "waist_depth_cm": np.array([r["waist_depth_cm"] for r in pilot]),
        "hip_breadth_cm": np.array([r["hip_breadth_cm"] for r in pilot]),
        "buttock_depth_cm": np.array([r["buttock_depth_cm"] for r in pilot]),
    }

    neutral = extended_metrics(pilot, np.zeros(88), m)
    before_new = {}
    for name in ("wrist_cm", "calf_cm", "thigh_cm"):
        before_new[name] = stats(neutral[name], targets[name])
    before_limb = {
        name: stats(neutral[name], targets[name])
        for name in ("upper_arm_joint_cm", "lower_arm_joint_cm", "arm_total_joint_cm",
                     "shoulder_joint_span_cm")
    }
    before_wd = {name: stats(neutral[name], arr) for name, arr in widthdepth_targets.items()}

    after = {k: np.empty(n) for k in neutral}
    max_train = np.empty(n)
    elapsed = np.empty(n)
    nfevs = np.empty(n, dtype=int)
    success = 0
    bounds_counts: dict[str, int] = {}

    t0 = time.time()
    for i, rec in enumerate(pilot):
        sol = sf.solve_subject(m, rec, (lb, ub), free_i, args.prior, args.max_nfev)
        x = sol["x"]
        fm = extended_metrics([rec], x, m)
        for k in after:
            after[k][i] = fm[k][0]
        max_train[i] = sol["max_train_residual_cm"]
        elapsed[i] = sol["elapsed_s"]
        nfevs[i] = sol["nfev"]
        if sol["success"]:
            success += 1
        for name in sol["at_limit"]:
            bounds_counts[name] = bounds_counts.get(name, 0) + 1
        print(
            f"[{i + 1:2d}/{n}] {rec['sex']:6s} max_train={max_train[i]:.3f} "
            f"nfev={nfevs[i]:2d} t={elapsed[i]:.1f}s "
            f"wrist {neutral['wrist_cm'][i]:.1f}->{after['wrist_cm'][i]:.1f}/{targets['wrist_cm'][i]:.1f} "
            f"calf {neutral['calf_cm'][i]:.1f}->{after['calf_cm'][i]:.1f}/{targets['calf_cm'][i]:.1f} "
            f"thigh {neutral['thigh_cm'][i]:.1f}->{after['thigh_cm'][i]:.1f}/{targets['thigh_cm'][i]:.1f}",
            flush=True,
        )

    after_new = {name: stats(after[name], targets[name]) for name in ("wrist_cm", "calf_cm", "thigh_cm")}
    after_limb = {
        name: stats(after[name], targets[name])
        for name in ("upper_arm_joint_cm", "lower_arm_joint_cm", "arm_total_joint_cm",
                     "shoulder_joint_span_cm")
    }
    after_wd = {name: stats(after[name], arr) for name, arr in widthdepth_targets.items()}

    new_improve = {
        name: improvement(neutral[name], after[name], targets[name])
        for name in ("wrist_cm", "calf_cm", "thigh_cm")
    }
    limb_improve = {
        name: improvement(neutral[name], after[name], targets[name])
        for name in ("upper_arm_joint_cm", "lower_arm_joint_cm", "arm_total_joint_cm",
                     "shoulder_joint_span_cm")
    }
    wd_improve = {
        name: improvement(neutral[name], after[name], arr)
        for name, arr in widthdepth_targets.items()
    }

    wd_before_med = np.array([before_wd[k]["median_abs_error_cm"] for k in widthdepth_targets])
    wd_after_med = np.array([after_wd[k]["median_abs_error_cm"] for k in widthdepth_targets])
    wd_before_p90 = np.array([before_wd[k]["p90_abs_error_cm"] for k in widthdepth_targets])
    wd_after_p90 = np.array([after_wd[k]["p90_abs_error_cm"] for k in widthdepth_targets])
    new_before_med = np.array([before_new[k]["median_abs_error_cm"] for k in ("wrist_cm", "calf_cm", "thigh_cm")])
    new_after_med = np.array([after_new[k]["median_abs_error_cm"] for k in ("wrist_cm", "calf_cm", "thigh_cm")])
    new_before_p90 = np.array([before_new[k]["p90_abs_error_cm"] for k in ("wrist_cm", "calf_cm", "thigh_cm")])
    new_after_p90 = np.array([after_new[k]["p90_abs_error_cm"] for k in ("wrist_cm", "calf_cm", "thigh_cm")])

    result = {
        "schema": "foreplay.persona.ansur2-subject-fit-extended/1",
        "captured": "2026-12-21",
        "read_only": True,
        "raw_data_committed": False,
        "sources": {
            "ansur_csv_files": landmark.ansur.CSV_FILES,
            "mhr_rig_npz_sha256": landmark.sha256_file(args.mhr_rig),
            "mhr_lod1_npz_sha256": landmark.sha256_file(args.mhr_lod1),
            "scipy_version": sf.scipy_version,
            "note": "aggregate-only receipt; no subject ids or per-subject rows written",
        },
        "pilot": {
            "n": n,
            "n_per_sex": args.n_per_sex,
            "sex_counts": {"Male": args.n_per_sex, "Female": args.n_per_sex},
            "selection": (
                "round-16 heldout pool; per sex sort by (stature_cm, "
                "sha256('" + sf.DEFAULT_PILOT_SALT + "|'+sex+'|'+subjectid)); take "
                "room decile-centre ranks floor((i+0.5)*n_pool/n_per_sex)"
            ),
            "stature_range_cm": [sf.r3(min(r["stature_cm"] for r in pilot)),
                                  sf.r3(max(r["stature_cm"] for r in pilot))],
            "note": "expanded cohort (n=40 by default), new subjects relative to the round-18 n=20 pilot; per-subject generative fits, no cross-subject model",
        },
        "fit_problem": {
            "operator": "round-17 ANSUR landmark-matched surface loop",
            "fit_targets": ["stature_cm", "chest_cm", "waist_cm", "hip_cm"],
            "heldout_measures": [
                "chest_breadth_cm", "chest_depth_cm", "waist_breadth_cm", "waist_depth_cm",
                "hip_breadth_cm", "buttock_depth_cm", "wrist_cm", "calf_cm", "thigh_cm",
            ],
            "definition_adjacent": [
                "upper_arm_joint_cm", "lower_arm_joint_cm", "arm_total_joint_cm",
                "shoulder_joint_span_cm",
            ],
            "free_variables": int(len(free_i)),
            "identity_axes": 20,
            "skeleton_subset": sf.SKELETON_SUBSET,
            "prior": args.prior,
            "max_nfev": args.max_nfev,
            "solver": "scipy least_squares trf, x_scale=jac, diff_step=1e-5",
            "initialization": "height-matched skeleton bisection then joint optimization (same as round 18)",
        },
        "measurement_definitions": {
            "wrist_cm": (
                "plane through r_wrist joint centre, normal = lowarm->wrist axis; "
                "select loop nearest the joint; ANSUR wristcircumference is tape "
                "perpendicular to forearm at stylion; the stylion point itself is not identified"
            ),
            "calf_cm": (
                "maximum horizontal leg-loop perimeter over 24 levels from "
                "lateralmalleolusheight+0.5 to kneeheightmidpatella-0.5; ANSUR calf is max horizontal circumference"
            ),
            "thigh_cm": (
                "maximum leg-loop perimeter with two separate legs over 20 levels "
                "from kneeheightmidpatella+2 to crotchheight-0.5; ANSUR thigh is at the gluteal furrow (height not in dataset)"
            ),
            "limb_lengths": (
                "MHR skeleton joint-origin distances: upper=uparm->lowarm, lower=lowarm->wrist, "
                "arm=sum, shoulder joint span=uparm_l<->uparm_r; ANSUR comparators are surface "
                "acromionradialelength, radialestylionlength, their sum, and biacromialbreadth"
            ),
            "not_implemented_gaps": [
                "bicepscircumferenceflexed and forearmcircumferenceflexed: ANSUR flexed pose (elbow 90 deg, fist tensed) cannot be matched by MHR rest pose",
                "no knee or elbow circumference column in ANSUR II public CSVs",
                "no infrathyroid height column for neckcircumference; not implemented",
                "biacromial/bideltoid shoulder width has no MHR acromion/deltoid surface landmark; shoulder joint span is only descriptive (not a gate)",
            ],
        },
        "fit_quality": {
            "n_attempted": n,
            "n_converged_max_train_le_0_5cm": success,
            "max_train_residual_cm": {
                "median": sf.r3(np.median(max_train)),
                "p90": sf.r3(np.percentile(max_train, 90)),
                "max": sf.r3(max_train.max()),
            },
            "elapsed_s_total": sf.r3(elapsed.sum()),
            "nfev_max": int(nfevs.max()),
            "bounds_hit_counts": dict(sorted(bounds_counts.items())),
        },
        "width_depth_heldout_before": before_wd,
        "width_depth_heldout_after": after_wd,
        "width_depth_improvement_per_field": wd_improve,
        "new_heldout_circumferences_before": before_new,
        "new_heldout_circumferences_after": after_new,
        "new_heldout_circumference_improvement": new_improve,
        "definition_adjacent_limb_lengths_before": before_limb,
        "definition_adjacent_limb_lengths_after": after_limb,
        "definition_adjacent_limb_lengths_improvement": limb_improve,
        "aggregate": {
            "width_depth_fields_improved_median": int((wd_after_med < wd_before_med).sum()),
            "width_depth_fields_improved_p90": int((wd_after_p90 < wd_before_p90).sum()),
            "width_depth_mean_median_before_cm": sf.r3(wd_before_med.mean()),
            "width_depth_mean_median_after_cm": sf.r3(wd_after_med.mean()),
            "width_depth_mean_p90_before_cm": sf.r3(wd_before_p90.mean()),
            "width_depth_mean_p90_after_cm": sf.r3(wd_after_p90.mean()),
            "new_circ_fields_improved_median": int((new_after_med < new_before_med).sum()),
            "new_circ_fields_improved_p90": int((new_after_p90 < new_before_p90).sum()),
            "new_circ_mean_median_before_cm": sf.r3(new_before_med.mean()),
            "new_circ_mean_median_after_cm": sf.r3(new_after_med.mean()),
            "new_circ_mean_p90_before_cm": sf.r3(new_before_p90.mean()),
            "new_circ_mean_p90_after_cm": sf.r3(new_after_p90.mean()),
        },
        "limitations": [
            "expanded pilot n=40 (20M/20F) from round-16 heldout pool, stature-stratified; not population-representative",
            "per-subject generative fit, no cross-subject learned prior; 31 free vars for 4 targets is under-determined",
            "new heldout wrist/calf/thigh are proxy definitions; wrist uses wrist joint + forearm normal, not stylion point; calf/thigh use scanned maxima and ANSUR lacks gluteal-furrow/infrathyroid heights",
            "limb lengths are joint-origin vs surface-landmark comparisons (definition-adjacent only; not part of gate)",
            "biceps/forearm flexed, knee/elbow circumference, neck circumference not implemented (dataset/pose gaps)",
            "breathing, posture, tape compression and exact surface landmarks are not modelled",
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(
        "wrote", args.out, args.out.stat().st_size, "bytes",
        "converged", success, "/", n,
        "wd mean med", result["aggregate"]["width_depth_mean_median_before_cm"], "->",
        result["aggregate"]["width_depth_mean_median_after_cm"],
        "new circ mean med", result["aggregate"]["new_circ_mean_median_before_cm"], "->",
        result["aggregate"]["new_circ_mean_median_after_cm"],
        "wall", round(time.time() - t0, 1), "s",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
