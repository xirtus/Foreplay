#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Round-20 training-cohort latent fits for a learned MHR prior.

Fits the same per-subject identity20 + 11-skeleton-scale model (same 31
variables, same 4 targets = stature + chest + waist + hip, same solver/prior)
to a **new** stature-stratified training cohort from the round-16 training
split (not the heldout pool used in rounds 18/19).

Writes (1) an aggregate-only receipt, and (2) a temp .npz with the per-subject
latents/measures ONLY for the local prior-learning script (not committed).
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
sys.path.insert(0, "/tmp/mhr-probe-scipy")

import probe_persona_ansur2_subject_fit as sf  # noqa: E402
import probe_persona_ansur2_landmark_operator as landmark  # noqa: E402
import probe_persona_mhr_identity_v122 as identity_probe  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "persona" / "research" / "ansur-ii-train-prior-fits.json"
DEFAULT_TMP = Path("/tmp/ansur2-r20-train-latents.npz")
SALT = "foreplay-ansur2-r20-train"
TARGETS = ["stature_cm", "chest_cm", "waist_cm", "hip_cm"]


def pick_train(records: list[dict], n_per_sex: int, salt: str) -> list[dict]:
    """Per-sex stature-stratified deciles from the round-16 training split."""
    picked = []
    for sex in ("Male", "Female"):
        pool = [r for r in records if r["sex"] == sex and not r["heldout"]]
        pool.sort(
            key=lambda r: (
                r["stature_cm"],
                hashlib.sha256(f"{salt}|{sex}|{r['subject_id']}".encode()).digest(),
            )
        )
        if n_per_sex > len(pool):
            raise SystemExit("not enough training subjects")
        for i in range(n_per_sex):
            index = int((i + 0.5) * len(pool) / n_per_sex)
            picked.append(pool[index])
    return picked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ansur-dir", type=Path, default=landmark.DEFAULT_ANSUR_DIR)
    ap.add_argument("--mhr-rig", type=Path, default=landmark.DEFAULT_RIG)
    ap.add_argument("--mhr-lod1", type=Path, default=landmark.DEFAULT_LOD)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--tmp-latents", type=Path, default=DEFAULT_TMP)
    ap.add_argument("--n-per-sex", type=int, default=20)
    ap.add_argument("--prior", type=float, default=0.05)
    ap.add_argument("--max-nfev", type=int, default=60)
    args = ap.parse_args(argv)

    records_by_sex = landmark.add_extra_columns(args.ansur_dir)
    all_records = records_by_sex["Male"] + records_by_sex["Female"]
    train = pick_train(all_records, args.n_per_sex, SALT)
    n = len(train)
    if any(r["heldout"] for r in train):
        raise SystemExit("training selection leaked a heldout subject")

    m = identity_probe.MhrEval(args.mhr_rig, args.mhr_lod1)
    lb, ub = identity_probe.make_bounds(m)
    skeleton_indices = [m.param_names.index(name) for name in sf.SKELETON_SUBSET]
    free_i = np.array(list(range(20)) + [20 + (i - 136) for i in skeleton_indices])
    assert ub[free_i].max() > lb[free_i].min()

    names = [f"identity_{i:02d}" for i in range(20)] + sf.SKELETON_SUBSET
    x_free = np.empty((n, len(free_i)))
    x_full = np.zeros((n, 88))
    targets = np.empty((n, 4))
    max_res = np.empty(n)
    elapsed = np.empty(n)
    nfevs = np.empty(n, dtype=int)
    n_conv = 0
    bounds_counts: dict[str, int] = {}
    for i, rec in enumerate(train):
        sol = sf.solve_subject(m, rec, (lb, ub), free_i, args.prior, args.max_nfev)
        x = sol["x"]
        x_free[i] = x[free_i]
        x_full[i] = x
        targets[i] = [rec[k] for k in TARGETS]
        max_res[i] = sol["max_train_residual_cm"]
        elapsed[i] = sol["elapsed_s"]
        nfevs[i] = sol["nfev"]
        if sol["success"]:
            n_conv += 1
    # bounds hits are not recorded per fit by solve_subject apart from at_limit,
    # so collect again cheaply only in the receipt from the returned values? We
    # call solve_subject above already and lost its at_limit; record from x.
    lb_sel, ub_sel = lb[free_i], ub[free_i]
    for i in range(n):
        for j in range(68):
            pos = 20 + j
            if pos not in set(free_i.tolist()):
                continue
            fi = int(np.where(free_i == pos)[0][0])
            if ub_sel[fi] > lb_sel[fi]:
                if abs(x_full[i, pos] - lb_sel[fi]) <= 1e-6:
                    bounds_counts[m.param_names[136 + j] + ":min"] = (
                        bounds_counts.get(m.param_names[136 + j] + ":min", 0) + 1
                    )
                elif abs(x_full[i, pos] - ub_sel[fi]) <= 1e-6:
                    bounds_counts[m.param_names[136 + j] + ":max"] = (
                        bounds_counts.get(m.param_names[136 + j] + ":max", 0) + 1
                    )

    np.savez(
        args.tmp_latents,
        x_free=x_free,
        x_full=x_full,
        targets=targets,
        sex_male=np.array([r["sex"] == "Male" for r in train]),
        free_index=free_i,
        param_names=np.array(names),
    )

    stats = {}
    for j, name in enumerate(names):
        stats[name] = {
            "mean": sf.r3(x_free[:, j].mean()),
            "std": sf.r3(x_free[:, j].std()),
            "min": sf.r3(x_free[:, j].min()),
            "max": sf.r3(x_free[:, j].max()),
        }

    result = {
        "schema": "foreplay.persona.ansur2-train-prior-fits/1",
        "captured": "2026-12-21",
        "read_only": True,
        "raw_data_committed": False,
        "training_cohort": {
            "n": n,
            "n_per_sex": args.n_per_sex,
            "source": "round-16 training split (heldout=false), never used for the round-18/19 heldout evaluations",
            "selection": (
                "per sex sort training subjects by (stature_cm, sha256('" + SALT
                + "|'+sex+'|'+subjectid)); take decile-centre ranks floor((i+0.5)*n_pool/n_per_sex)"
            ),
            "salt": SALT,
            "stature_range_cm": [sf.r3(min(r["stature_cm"] for r in train)),
                                  sf.r3(max(r["stature_cm"] for r in train))],
            "n_heldout_subjects": 0,
        },
        "fit_problem": {
            "targets": TARGETS,
            "free_variables": int(len(free_i)),
            "identity_axes": 20,
            "skeleton_subset": sf.SKELETON_SUBSET,
            "prior": args.prior,
            "max_nfev": args.max_nfev,
            "solver": "scipy least_squares trf, x_scale=jac, diff_step=1e-5, same as round 18/19",
        },
        "fit_quality": {
            "n_attempted": n,
            "n_converged_max_train_le_0_5cm": n_conv,
            "max_train_residual_cm": {
                "median": sf.r3(np.median(max_res)),
                "p90": sf.r3(np.percentile(max_res, 90)),
                "max": sf.r3(max_res.max()),
            },
            "elapsed_s_total": sf.r3(elapsed.sum()),
            "nfev_max": int(nfevs.max()),
            "bounds_hit_counts": dict(sorted(bounds_counts.items())),
        },
        "latent_summary": stats,
        "note": "Per-subject latents saved only to a local /tmp npz for the prior-learning script, not to the repo. This receipt is aggregate-only and has no subject ids.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", args.out, args.out.stat().st_size, "tmp", args.tmp_latents, "converged", n_conv, "/", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
