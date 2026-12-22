#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Leave-one-girth-out held-out check for the round-18 per-subject MHR fit.

Uses the same 20-subject pilot and the same identity20 + 11-skeleton-scale
bounded least-squares solver as `probe_persona_ansur2_subject_fit.py`, but
holds **one girth out of the fit objective per subject** (cycling chest,
waist, hip by pilot index; each subject is fit only to stature + the other
two girths). The withheld girth is then measured on the fitted MHR skin with
the round-17 ANSUR landmark operator and compared with ANSUR.

This supplies a genuinely held-out girth (not just width/depth) for the
per-subject pilot. It is a small n=20 diagnostic, not the full A3
40-subject/8-measure protocol; no subject ids are written.
"""

from __future__ import annotations

import argparse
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

DEFAULT_OUT = ROOT / "docs" / "persona" / "research" / "ansur-ii-subject-fit-loo-pilot.json"
HELD_GIRTHS = ["chest_cm", "waist_cm", "hip_cm"]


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

    records_by_sex = landmark.add_extra_columns(args.ansur_dir)
    all_records = records_by_sex["Male"] + records_by_sex["Female"]
    pilot = sf.pick_pilot(all_records, args.n_per_sex, sf.DEFAULT_PILOT_SALT)
    n = len(pilot)

    m = identity_probe.MhrEval(args.mhr_rig, args.mhr_lod1)
    lb, ub = identity_probe.make_bounds(m)
    skeleton_indices = [m.param_names.index(name) for name in sf.SKELETON_SUBSET]
    free_i = np.array(list(range(20)) + [20 + (i - 136) for i in skeleton_indices])

    neutral_metrics = sf.metric_arrays(pilot, np.zeros(88), m)
    targets = {k: np.array([r[k] for r in pilot], dtype=np.float64) for k in HELD_GIRTHS}

    heldout_errors = np.empty(n)
    neutral_errors = np.empty(n)
    heldout_names: list[str] = []
    max_train = np.empty(n)
    elapsed = np.empty(n)
    nfevs = np.empty(n, dtype=int)
    all_converged = 0
    bounds_counts: dict[str, int] = {}

    for i, rec in enumerate(pilot):
        held = HELD_GIRTHS[i % 3]
        heldout_names.append(held)
        fields = ["stature_cm"] + [g for g in HELD_GIRTHS if g != held]
        sol = sf.solve_subject(m, rec, (lb, ub), free_i, args.prior, args.max_nfev, target_fields=fields)
        metrics = sf.metric_arrays([rec], sol["x"], m)
        heldout_errors[i] = abs(metrics[held][0] - rec[held])
        neutral_errors[i] = abs(neutral_metrics[held][i] - rec[held])
        max_train[i] = sol["max_train_residual_cm"]
        elapsed[i] = sol["elapsed_s"]
        nfevs[i] = sol["nfev"]
        if sol["success"]:
            all_converged += 1
        for name in sol["at_limit"]:
            bounds_counts[name] = bounds_counts.get(name, 0) + 1
        print(
            f"[{i + 1:2d}/{n}] {rec['sex']:6s} heldout={held:8s} "
            f"err {neutral_errors[i]:6.2f} -> {heldout_errors[i]:6.2f} cm  "
            f"max_train={max_train[i]:.3f} nfev={sol['nfev']:2d} t={sol['elapsed_s']:.1f}s",
            flush=True,
        )

    by_girth = {}
    for g in HELD_GIRTHS:
        mask = np.array([name == g for name in heldout_names])
        before = neutral_errors[mask]
        after = heldout_errors[mask]
        by_girth[g] = {
            "n": int(mask.sum()),
            "neutral_median_abs_error_cm": sf.r3(np.median(before)),
            "after_median_abs_error_cm": sf.r3(np.median(after)),
            "neutral_p90_abs_error_cm": sf.r3(np.percentile(before, 90)),
            "after_p90_abs_error_cm": sf.r3(np.percentile(after, 90)),
            "subjects_improved": int(np.sum(after < before)),
        }

    overall_before = neutral_errors
    overall_after = heldout_errors

    result = {
        "schema": "foreplay.persona.ansur2-subject-fit-loo-pilot/1",
        "captured": "2026-12-21",
        "read_only": True,
        "raw_data_committed": False,
        "parent_pilot": {
            "path": "docs/persona/research/ansur-ii-subject-fit-pilot.json",
            "sha256": landmark.sha256_file(sf.DEFAULT_OUT),
            "note": "same pilot/sample/solver; only the objective holds out one girth per subject",
        },
        "pilot": {
            "n": n,
            "n_per_sex": args.n_per_sex,
            "sex_counts": {"Male": args.n_per_sex, "Female": args.n_per_sex},
            "selection": "same round-18 pilot: round-16 heldout pool, per-sex stature-stratified deciles",
            "heldout_assignment": "HELD_GIRTHS[i % 3] over the pilot index (deterministic); no subject ids written",
            "heldout_counts": {g: int(sum(name == g for name in heldout_names)) for g in HELD_GIRTHS},
        },
        "fit_problem": {
            "operator": "round-17 ANSUR landmark-matched surface loop",
            "fit_inputs": "stature + the other two girths",
            "heldout_measure": "withheld girth (chest/waist/hip rotating)",
            "free_variables": int(len(free_i)),
            "identity_axes": 20,
            "skeleton_subset": sf.SKELETON_SUBSET,
            "prior": args.prior,
            "max_nfev": args.max_nfev,
            "solver": "scipy least_squares trf, x_scale=jac, diff_step=1e-5",
        },
        "heldout_girth_results": {
            "overall_n": n,
            "neutral_median_abs_error_cm": sf.r3(np.median(overall_before)),
            "after_median_abs_error_cm": sf.r3(np.median(overall_after)),
            "neutral_p90_abs_error_cm": sf.r3(np.percentile(overall_before, 90)),
            "after_p90_abs_error_cm": sf.r3(np.percentile(overall_after, 90)),
            "subjects_improved": int(np.sum(overall_after < overall_before)),
            "by_withheld_girth": by_girth,
        },
        "fit_quality": {
            "n_converged_max_train_le_0_5cm": all_converged,
            "max_train_residual_cm": {
                "median": sf.r3(np.median(max_train)),
                "p90": sf.r3(np.percentile(max_train, 90)),
                "max": sf.r3(max_train.max()),
            },
            "elapsed_s_total": sf.r3(elapsed.sum()),
            "nfev_max": int(nfevs.max()),
            "bounds_hit_counts": dict(sorted(bounds_counts.items())),
        },
        "limitations": [
            "n=20 pilot; only one withheld girth per subject (7 chest, 7 waist, 6 hip roughly - see heldout_counts)",
            "2 training girths + stature for 31 free variables is heavily under-determined; prior regularizes; the withheld girth is the only honest generalization check",
            "no exact omphalion/chest-point/buttock-point surface landmark; only vertical height matched",
            "breathing, posture and tape compression not modelled; MHR rest pose",
            "width/depth held-out check is in the parent pilot; shoulder/limb lengths remain unresolved",
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(
        "wrote", args.out, "size", args.out.stat().st_size,
        "overall heldout girth median", result["heldout_girth_results"]["neutral_median_abs_error_cm"],
        "->", result["heldout_girth_results"]["after_median_abs_error_cm"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
