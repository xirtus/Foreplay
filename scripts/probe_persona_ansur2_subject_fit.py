#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Per-subject ANSUR II -> MHR identity20+skeleton fit pilot (round 18).

For a bounded, sex/stature-stratified pilot of held-out ANSUR II adults:

1. Target measurements (fit inputs): stature, chest circumference, waist
   circumference, buttock circumference, all measured with the round-17
   ANSUR-landmark-matched surface-loop operator (subject's own
   `chestheight` / `waistheightomphalion` / `buttockheight`, MHR floor).
2. Fit `identity20` + 11 non-finger skeleton body-scale parameters (bounds from
   the official MHR limit_min/limit_max; identity [-3,3]) to those four values
   with bounded scipy least_squares and a weak L2 prior.
3. Evaluate **held-out measures not in the objective**: chest/waist/hip
   breadth and depth (ANSUR caliper measures) at the same planes. Compare
   neutral MHR (identity=0, skeleton=0) vs fitted. No re-fitting to these.

This is a generative per-subject fit; no cross-subject model is trained.
'Training subset' here means the four fit-target measures; 'held-out measures'
means the six width/depth measures excluded from the objective. We also record
training error. All 20 pilot subjects come from the round-16 held-out pool.

Requires local official MHR rig.npz/lod1.npz, local ANSUR II CSVs (hash
checked), and scipy (set --scipy-path to /tmp/mhr-probe-scipy if not installed).
No runtime changes. Aggregate receipt only; no raw subject rows or ids written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, "/tmp/mhr-probe-scipy")  # local scipy 1.18.1 for probes

import probe_persona_ansur2_landmark_operator as landmark  # noqa: E402
import probe_persona_mhr_identity_v122 as identity_probe  # noqa: E402

from scipy import __version__ as scipy_version  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "persona" / "research" / "ansur-ii-subject-fit-pilot.json"
DEFAULT_PILOT_SALT = "foreplay-ansur2-r18-pilot"
TARGET_FIELDS = ["stature_cm", "chest_cm", "waist_cm", "hip_cm"]
TARGET_LABELS = ["stature_cm", "chest_cm", "waist_cm", "hip_cm"]

# 20 identity + 11 non-finger skeleton body scales; fingers/eyes not needed for
# stature + three torso girths. Bounds still come from the official MHR limits.
SKELETON_SUBSET = [
    "scale_spine_length",
    "scale_neck_length",
    "scale_shoulder_width",
    "scale_uparms",
    "scale_lowarms",
    "scale_hip_width",
    "scale_uplegs",
    "scale_lowlegs",
    "scale_foot_length",
    "scale_r_hands",
    "scale_l_hands",
]

# held-out measures: 3 parts x (width, depth). The objective never uses them.
HELDOUT_FIELDS = [
    ("chest_cm", "width", "chest_breadth_cm"),
    ("chest_cm", "depth", "chest_depth_cm"),
    ("waist_cm", "width", "waist_breadth_cm"),
    ("waist_cm", "depth", "waist_depth_cm"),
    ("hip_cm", "width", "hip_breadth_cm"),
    ("hip_cm", "depth", "buttock_depth_cm"),
]


def r3(v: float) -> float:
    return round(float(v), 3)


def pick_pilot(records: list[dict], n_per_sex: int, salt: str) -> list[dict]:
    """Stratified by sex and stature; deterministic. No ids are written out."""
    picked = []
    for sex in ("Male", "Female"):
        pool = [r for r in records if r["sex"] == sex and r["heldout"]]
        pool.sort(
            key=lambda r: (
                r["stature_cm"],
                hashlib.sha256(f"{salt}|{sex}|{r['subject_id']}".encode()).digest(),
            )
        )
        if n_per_sex > len(pool):
            raise SystemExit("not enough heldout subjects for requested pilot size")
        for i in range(n_per_sex):
            index = int((i + 0.5) * len(pool) / n_per_sex)
            picked.append(pool[index])
    return picked


def metric_arrays(records: list[dict], x: np.ndarray, m) -> dict[str, np.ndarray]:
    """Evaluate a state for every pilot subject at their own landmark heights.

    Returns arrays keyed like the four target measures and six held-out
    width/depth measures (plus derived area for information only).
    """
    v, _state = m.vertices(x[:20], x[20:])
    floor = float(v[:, 1].min())
    stature = float(v[:, 1].max() - floor)
    out = {name: np.empty(len(records)) for name in TARGET_FIELDS}
    for _part, _kind, field in HELDOUT_FIELDS:
        out[field] = np.empty(len(records))
    out["area_chest_cm2"] = np.empty(len(records))
    out["area_waist_cm2"] = np.empty(len(records))
    out["area_hip_cm2"] = np.empty(len(records))

    for i, rec in enumerate(records):
        out["stature_cm"][i] = stature
        for part in ("chest", "waist", "hip"):
            field = landmark.LANDMARK_FIELDS[part]
            section = landmark.slice_surface_loops(
                v, m.faces, floor + rec[field["height_field"]]
            )
            main = section["main"]
            out[part + "_cm"][i] = main["perimeter_cm"]
            out[field["breadth_field"]][i] = main["width_cm"]
            out[field["depth_field"]][i] = main["depth_cm"]
            out["area_" + part + "_cm2"][i] = main["area_cm2"]
    return out


def solve_subject(
    m, rec, bounds, free_i, prior: float, max_nfev: int, target_fields=None
) -> dict:
    """Fit identity20 + skeleton subset to the requested target measures."""
    if target_fields is None:
        target_fields = TARGET_FIELDS
    target = np.array([rec[k] for k in target_fields], dtype=np.float64)
    lb = bounds[0][free_i]
    ub = bounds[1][free_i]

    def full_vector(xf: np.ndarray) -> np.ndarray:
        x = np.zeros(88)
        x[free_i] = xf
        return x

    def measure_fit(xf: np.ndarray) -> np.ndarray:
        x = full_vector(xf)
        v, _state = m.vertices(x[:20], x[20:])
        floor = float(v[:, 1].min())
        out = [float(v[:, 1].max() - floor)]
        for part in ("chest", "waist", "hip"):
            main = landmark.slice_surface_loops(
                v, m.faces, floor + rec[landmark.LANDMARK_FIELDS[part]["height_field"]]
            )["main"]
            out.append(main["perimeter_cm"])
        all_values = dict(
            zip(("stature_cm", "chest_cm", "waist_cm", "hip_cm"), out)
        )
        return np.array([all_values[name] for name in target_fields], dtype=np.float64)

    # Initial state: match target stature by scaling the height-sensitive MHR
    # skeleton scales between zero and their bound (bisection on a uniform
    # fraction). This avoids the zero-start local minimum seen for a 182.6 cm
    # subject. Other parameters start at zero.
    neutral_v, _ = m.vertices(np.zeros(20), np.zeros(68))
    neutral_stature = float(neutral_v[:, 1].max() - neutral_v[:, 1].min())
    free_pos = {int(b): i for i, b in enumerate(free_i)}
    height_sensitive = []
    for b, fi in free_pos.items():
        if b < 20:
            continue
        if ub[fi] == lb[fi]:
            continue
        x = np.zeros(88)
        x[b] = 1.0
        v, _ = m.vertices(x[:20], x[20:])
        sens = float(v[:, 1].max() - v[:, 1].min()) - neutral_stature
        if abs(sens) > 0.5:
            height_sensitive.append((b, sens))

    x0 = np.zeros(88)
    if abs(target[0] - neutral_stature) > 1e-4:
        sign = 1.0 if target[0] > neutral_stature else -1.0
        chosen = [
            (b, ub[free_pos[b]] if sign > 0 else lb[free_pos[b]])
            for b, sens in height_sensitive
            if (sens > 0) == (sign > 0)
        ]
        if chosen:
            lo_t, hi_t = 0.0, 1.0

            def stature_at(t: float) -> float:
                x = np.zeros(88)
                for b, bound in chosen:
                    x[b] = t * bound
                vv, _ = m.vertices(x[:20], x[20:])
                return float(vv[:, 1].max() - vv[:, 1].min())

            for _ in range(30):
                mid = (lo_t + hi_t) / 2.0
                s_mid = stature_at(mid)
                if (s_mid < target[0]) == (sign > 0):
                    lo_t = mid
                else:
                    hi_t = mid
            x0 = np.zeros(88)
            for b, bound in chosen:
                x0[b] = ((lo_t + hi_t) / 2.0) * bound
    x0f = np.clip(x0[free_i], lb, ub)

    def fun(xf: np.ndarray) -> np.ndarray:
        return np.concatenate([measure_fit(xf) - target, prior * xf])

    started = time.time()
    res = least_squares(
        fun,
        x0f,
        bounds=(lb, ub),
        x_scale="jac",
        max_nfev=max_nfev,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        diff_step=1e-5,
        verbose=0,
    )
    elapsed = time.time() - started
    x = full_vector(res.x)
    fit = measure_fit(res.x)
    residual = fit - target
    at_limit = []
    for j in range(68):
        pos = 20 + j
        if pos not in set(free_i.tolist()):
            continue
        fi = int(np.where(free_i == pos)[0][0])
        if ub[fi] > lb[fi] and abs(x[pos] - lb[fi]) <= 1e-6:
            at_limit.append(m.param_names[136 + j] + ":min")
        elif ub[fi] > lb[fi] and abs(x[pos] - ub[fi]) <= 1e-6:
            at_limit.append(m.param_names[136 + j] + ":max")
    return {
        "x": x,
        "residual_cm": residual,
        "max_train_residual_cm": float(np.max(np.abs(residual))),
        "nfev": int(res.nfev),
        "elapsed_s": elapsed,
        "status": int(res.status),
        "optimality": float(res.optimality),
        "at_limit": at_limit,
        "success": bool(np.max(np.abs(residual)) <= 0.5),
    }


def stats(values_cm: np.ndarray, targets_cm: np.ndarray) -> dict:
    err = np.abs(values_cm - targets_cm)
    rel = err / targets_cm * 100.0
    return {
        "median_abs_error_cm": r3(np.median(err)),
        "p90_abs_error_cm": r3(np.percentile(err, 90)),
        "median_relative_error_pct": r3(np.median(rel)),
        "p90_relative_error_pct": r3(np.percentile(rel, 90)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ansur-dir", type=Path, default=landmark.DEFAULT_ANSUR_DIR)
    ap.add_argument("--mhr-rig", type=Path, default=landmark.DEFAULT_RIG)
    ap.add_argument("--mhr-lod1", type=Path, default=landmark.DEFAULT_LOD)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-per-sex", type=int, default=10)
    ap.add_argument("--prior", type=float, default=0.05)
    ap.add_argument("--max-nfev", type=int, default=60)
    args = ap.parse_args(argv)

    if not args.mhr_rig.is_file() or not args.mhr_lod1.is_file():
        raise SystemExit("local official MHR rig.npz/lod1.npz missing")
    for path, expected in (
        (args.mhr_rig, landmark.EXPECTED_MHR_NPZ["rig"]),
        (args.mhr_lod1, landmark.EXPECTED_MHR_NPZ["lod1"]),
    ):
        if landmark.sha256_file(path) != expected:
            raise SystemExit(f"MHR npz digest mismatch: {path}")

    records_by_sex = landmark.add_extra_columns(args.ansur_dir)
    all_records = records_by_sex["Male"] + records_by_sex["Female"]
    pilot = pick_pilot(all_records, args.n_per_sex, DEFAULT_PILOT_SALT)
    n = len(pilot)

    m = identity_probe.MhrEval(args.mhr_rig, args.mhr_lod1)
    lb, ub = identity_probe.make_bounds(m)
    skeleton_indices = [m.param_names.index(name) for name in SKELETON_SUBSET]
    free_i = np.array(list(range(20)) + [20 + (i - 136) for i in skeleton_indices])
    lb_sel, ub_sel = lb[free_i], ub[free_i]

    target_arrays = {k: np.array([r[k] for r in pilot], dtype=np.float64) for k in TARGET_FIELDS}
    heldout_arrays = {field: np.array([r[field] for r in pilot], dtype=np.float64)
                      for _, _, field in HELDOUT_FIELDS}

    # Neutral baseline (identity20=0/skeleton68=0), same landmark heights.
    neutral_metrics = metric_arrays(pilot, np.zeros(88), m)
    before_train = {k: stats(neutral_metrics[k], target_arrays[k]) for k in TARGET_FIELDS}
    before_heldout = {field: stats(neutral_metrics[field], heldout_arrays[field])
                      for _, _, field in HELDOUT_FIELDS}

    fitted_metrics = {k: np.empty(n) for k in TARGET_FIELDS}
    fitted_heldout = {field: np.empty(n) for field in heldout_arrays}
    per_fit = []
    for i, rec in enumerate(pilot):
        result = solve_subject(m, rec, (lb, ub), free_i, args.prior, args.max_nfev)
        per_fit.append(result)
        x = result["x"]
        fm = metric_arrays([rec], x, m)
        for k in TARGET_FIELDS:
            fitted_metrics[k][i] = fm[k][0]
        for field in fitted_heldout:
            fitted_heldout[field][i] = fm[field][0]
        print(
            f"[{i + 1:2d}/{n}] {rec['sex']:6s} max_train={result['max_train_residual_cm']:.3f} "
            f"nfev={result['nfev']:2d} t={result['elapsed_s']:.1f}s success={result['success']}",
            flush=True,
        )

    after_train = {k: stats(fitted_metrics[k], target_arrays[k]) for k in TARGET_FIELDS}
    after_heldout = {field: stats(fitted_heldout[field], heldout_arrays[field])
                     for _, _, field in HELDOUT_FIELDS}

    # before -> after improvement per heldout field (count of subjects).
    heldout_delta = {}
    for _, _, field in HELDOUT_FIELDS:
        b = np.abs(neutral_metrics[field] - heldout_arrays[field])
        a = np.abs(fitted_heldout[field] - heldout_arrays[field])
        heldout_delta[field] = {
            "median_abs_before_cm": r3(np.median(b)),
            "median_abs_after_cm": r3(np.median(a)),
            "p90_abs_before_cm": r3(np.percentile(b, 90)),
            "p90_abs_after_cm": r3(np.percentile(a, 90)),
            "subjects_improved": int(np.sum(a < b)),
            "median_abs_improvement_cm": r3(np.median(b) - np.median(a)),
        }

    max_train = np.array([r["max_train_residual_cm"] for r in per_fit])
    elapsed = np.array([r["elapsed_s"] for r in per_fit])
    nfevs = np.array([r["nfev"] for r in per_fit])
    success = np.array([r["success"] for r in per_fit])
    bounds_counts = {}
    for r in per_fit:
        for name in r["at_limit"]:
            bounds_counts[name] = bounds_counts.get(name, 0) + 1

    # Aggregate summary: mean of the 6 per-metric medians before/after,
    # per-subject improvement count (all six together), and before/after P90s.
    before_all = np.array([before_heldout[f]["median_abs_error_cm"] for _, _, f in HELDOUT_FIELDS])
    after_all = np.array([after_heldout[f]["median_abs_error_cm"] for _, _, f in HELDOUT_FIELDS])
    before_all_p90 = np.array([before_heldout[f]["p90_abs_error_cm"] for _, _, f in HELDOUT_FIELDS])
    after_all_p90 = np.array([after_heldout[f]["p90_abs_error_cm"] for _, _, f in HELDOUT_FIELDS])

    result = {
        "schema": "foreplay.persona.ansur2-subject-fit-pilot/1",
        "captured": "2026-12-21",
        "read_only": True,
        "raw_data_committed": False,
        "sources": {
            "ansur_csv_files": landmark.ansur.CSV_FILES,
            "mhr_rig_npz_sha256": landmark.sha256_file(args.mhr_rig),
            "mhr_lod1_npz_sha256": landmark.sha256_file(args.mhr_lod1),
            "scipy_version": scipy_version,
            "note": "ANSUR CSV rows and MHR NPZ arrays remain local-only; this receipt is aggregates only (no subject ids or per-subject rows).",
        },
        "pilot": {
            "n": n,
            "n_per_sex": args.n_per_sex,
            "sex_counts": {"Male": args.n_per_sex, "Female": args.n_per_sex},
            "selection": (
                "round-16 heldout pool only; within each sex sort by (stature_cm, "
                "sha256('" + DEFAULT_PILOT_SALT + "|'+sex+'|'+subjectid)); take ranks "
                "floor((i+0.5)*n_pool/n_per_sex) for i=0..n_per_sex-1 (stature-stratified deciles)."
            ),
            "pilot_salt": DEFAULT_PILOT_SALT,
            "stature_range_cm": [r3(min(r["stature_cm"] for r in pilot)),
                                  r3(max(r["stature_cm"] for r in pilot))],
            "note": "per-subject generative fit; no cross-subject training parameter was fitted; all pilot subjects are from the round-16 heldout cohort. 'Held-out' below means measures excluded from each subject's objective.",
        },
        "fit_problem": {
            "operator": "round-17 ANSUR landmark-matched surface loop (chestheight / waistheightomphalion / buttockheight; MHR floor; torso largest loop)",
            "target_measures": TARGET_LABELS,
            "heldout_measures": [f for _, _, f in HELDOUT_FIELDS],
            "identity_axes": 20,
            "identity_bounds": [-3.0, 3.0],
            "skeleton_subset": SKELETON_SUBSET,
            "free_variables": int(len(free_i)),
            "skeleton_bounds": "official MHR rig limit_min/limit_max",
            "objective": (
                "minimize sum_i (measure_i - target_i)^2 + (prior*x)^2, x = free vector; "
                f"prior={args.prior}, scipy least_squares trf, x_scale=jac, diff_step=1e-5, max_nfev={args.max_nfev}"
            ),
            "initialization": (
                "zero identity; skeleton height-sensitive scales (spine_length, neck_length, "
                "uplegs, lowlegs, foot_length) set by bisection on a uniform fraction of their bounds "
                "to match target stature before joint optimization."
            ),
            "convergence_rule": "max absolute training residual <= 0.5 cm (post-fit, not prior-weighted)",
        },
        "fit_measurements_train_before": before_train,
        "fit_measurements_train_after": after_train,
        "heldout_measures_before": before_heldout,
        "heldout_measures_after": after_heldout,
        "heldout_improvement_per_field": heldout_delta,
        "aggregate": {
            "n_attempted": n,
            "n_converged_max_train_le_0_5cm": int(success.sum()),
            "max_train_residual_cm": {
                "median": r3(np.median(max_train)),
                "p90": r3(np.percentile(max_train, 90)),
                "max": r3(max_train.max()),
            },
            "elapsed_s_total": r3(elapsed.sum()),
            "seconds_per_fit": {"median": r3(np.median(elapsed)), "max": r3(elapsed.max())},
            "nfev": {"median": float(np.median(nfevs)), "max": int(nfevs.max())},
            "bounds_hit_counts": dict(sorted(bounds_counts.items())),
            "heldout_median_error_mean_across_6_fields_before_cm": r3(before_all.mean()),
            "heldout_median_error_mean_across_6_fields_after_cm": r3(after_all.mean()),
            "heldout_p90_error_mean_across_6_fields_before_cm": r3(before_all_p90.mean()),
            "heldout_p90_error_mean_across_6_fields_after_cm": r3(after_all_p90.mean()),
            "heldout_fields_improved_median": int((after_all < before_all).sum()),
            "heldout_fields_improved_p90": int((after_all_p90 < before_all_p90).sum()),
            "heldout_fields_total": len(HELDOUT_FIELDS),
        },
        "limitations": [
            "pilot n=20 (10 male + 10 female); not a population estimate",
            "fit targets = stature + chest/waist/hip circumferences only; heldout = width/depth (6 caliper comparators), no held-out girth or limb length",
            "ANSUR chest breadth was taken at maximal inspiration with tissue compression; breadth/depth calipers are not identical to surface extents",
            "no exact omphalion/chest-point/buttock-point surface landmark; only the subject's own vertical heights are matched",
            "breathing, posture and tape compression are not modelled; MHR rest pose",
            "11 body-scale skeleton parameters + identity20 only (finger/eye/hand scales fixed at 0); bounds are the official MHR limits",
            "no ANSUR training-subject regression: per-subject generative fit only; no cross-subject train/heldout split",
            "shoulder/limb-length and other circumference definitions remain unresolved",
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(
        "wrote",
        args.out,
        "size",
        args.out.stat().st_size,
        "converged",
        int(success.sum()),
        "/",
        n,
        "heldout mean med before/after",
        result["aggregate"]["heldout_median_error_mean_across_6_fields_before_cm"],
        result["aggregate"]["heldout_median_error_mean_across_6_fields_after_cm"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
