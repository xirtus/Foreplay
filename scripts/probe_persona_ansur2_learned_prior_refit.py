#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Round 21: learned-prior refit of MHR latents from training statistics.

Model:
  mu(z) = ridge prediction from sex + z(stature, chest, waist, hip), learned
          from the round-20 40-subject training-split latent fits.
  sigma_i = standard deviation of the training residuals x_i - mu_i(z).
  minimize ||measure(x) - target||^2 + w^2 * sum_i ((x_i - mu_i(z))/sigma_i)^2
  over the same 31 free variables with the official MHR bounds.

Initial point = clipped ridge prediction. Compared with:
  * round-20 direct ridge map (no per-subject optimization);
  * rounds 18/19 baseline per-subject fits (same 4 targets, weak prior 0.05).

This is the literal "learned-prior refit"; there is no new training fit for
the prior (reuses /tmp/ansur2-r20-train-latents.npz).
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

import probe_persona_ansur2_learned_prior as lp  # noqa: E402
import probe_persona_ansur2_subject_fit as sf  # noqa: E402
import probe_persona_ansur2_subject_fit_extended as ext  # noqa: E402
import probe_persona_ansur2_landmark_operator as landmark  # noqa: E402
import probe_persona_ansur2_train_prior_fit as trainmod  # noqa: E402
import probe_persona_mhr_identity_v122 as identity_probe  # noqa: E402

DEFAULT_TRAIN = Path("/tmp/ansur2-r20-train-latents.npz")
DEFAULT_OUT = ROOT / "docs" / "persona" / "research" / "ansur-ii-learned-prior-refit.json"
SIGMA_FLOOR = 0.02


def load_ridge():
    d = np.load(DEFAULT_TRAIN)
    x_free = d["x_free"].astype(np.float64)
    targets = d["targets"].astype(np.float64)
    sex = d["sex_male"].astype(bool)
    free_i = d["free_index"].astype(int)
    names = [str(n) for n in d["param_names"]]
    Tmu = targets.mean(0)
    Tsd = targets.std(0)
    Ztr = np.column_stack([np.ones(len(targets)), sex.astype(float), (targets - Tmu) / Tsd])
    lam = 0.1
    W = np.linalg.solve(Ztr.T @ Ztr + lam * np.eye(Ztr.shape[1]), Ztr.T @ x_free)
    resid = x_free - Ztr @ W
    sigma = resid.std(0)
    sigma_safe = np.maximum(sigma, SIGMA_FLOOR)
    return d, x_free, targets, sex, free_i, names, Tmu, Tsd, W, sigma, sigma_safe


def features(records, Tmu, Tsd):
    T = np.array([[r[k] for k in sf.TARGET_FIELDS] for r in records], dtype=np.float64)
    sex = np.array([r["sex"] == "Male" for r in records], dtype=float)
    Z = np.column_stack([np.ones(len(records)), sex, (T - Tmu) / Tsd])
    return Z, T


def measure4(m, rec, xf, free_i, face_cache=None):
    x = np.zeros(88)
    x[free_i] = xf
    v, _st = m.vertices(x[:20], x[20:])
    floor = float(v[:, 1].min())
    out = [float(v[:, 1].max() - floor)]
    for part in ("chest", "waist", "hip"):
        main = landmark.slice_surface_loops(
            v, m.faces, floor + rec[landmark.LANDMARK_FIELDS[part]["height_field"]]
        )["main"]
        out.append(main["perimeter_cm"])
    return np.array(out)


def solve_prior(m, rec, lb_sel, ub_sel, free_i, center, sigma, weight, max_nfev, x0=None):
    from scipy.optimize import least_squares

    target = np.array([rec[k] for k in sf.TARGET_FIELDS], dtype=np.float64)
    if x0 is None:
        x0 = np.clip(center, lb_sel, ub_sel)
    else:
        x0 = np.clip(x0, lb_sel, ub_sel)

    def fun(xf):
        z = measure4(m, rec, xf, free_i) - target
        return np.concatenate([z, weight * (xf - center) / sigma])

    t0 = time.time()
    res = least_squares(
        fun,
        x0,
        bounds=(lb_sel, ub_sel),
        x_scale="jac",
        max_nfev=max_nfev,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        diff_step=1e-5,
    )
    elapsed = time.time() - t0
    xf = res.x
    z = measure4(m, rec, xf, free_i) - target
    return {
        "x_free": xf,
        "residual_cm": z,
        "max_train_residual_cm": float(np.max(np.abs(z))),
        "nfev": int(res.nfev),
        "elapsed_s": elapsed,
        "status": int(res.status),
        "optimality": float(res.optimality),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-per-sex", type=int, default=20)
    ap.add_argument("--weight", type=float, default=0.05)
    ap.add_argument("--max-nfev", type=int, default=60)
    args = ap.parse_args(argv)

    d, x_free, targets, sex, free_i, names, Tmu, Tsd, W, sigma, sigma_safe = load_ridge()

    records_by_sex = landmark.add_extra_columns(landmark.DEFAULT_ANSUR_DIR)
    ext.attach_extra(records_by_sex, landmark.DEFAULT_ANSUR_DIR)
    all_records = records_by_sex["Male"] + records_by_sex["Female"]
    heldout = sf.pick_pilot(all_records, args.n_per_sex, sf.DEFAULT_PILOT_SALT)
    n = len(heldout)

    m = identity_probe.MhrEval(landmark.DEFAULT_RIG, landmark.DEFAULT_LOD)
    lb, ub = identity_probe.make_bounds(m)
    lb_sel, ub_sel = lb[free_i], ub[free_i]

    Zho, T_ho = features(heldout, Tmu, Tsd)
    centers = np.clip(Zho @ W, lb_sel, ub_sel)

    after = {k: np.empty(n) for k in lp.ALL_FIELDS}
    maxres = np.empty(n)
    elapsed = np.empty(n)
    nfevs = np.empty(n, dtype=int)
    nconv = 0
    n_fallback = 0
    for i, rec in enumerate(heldout):
        sol = solve_prior(m, rec, lb_sel, ub_sel, free_i, centers[i], sigma_safe, args.weight, args.max_nfev)
        if sol["max_train_residual_cm"] > 0.5:
            # Ridge-start local minimum: fall back to the same baseline per-subject
            # fit used in rounds 18/19 as the initialization, then re-run the prior refit.
            base_sol = sf.solve_subject(m, rec, (lb, ub), free_i, 0.05, args.max_nfev)
            sol = solve_prior(
                m, rec, lb_sel, ub_sel, free_i, centers[i], sigma_safe,
                args.weight, args.max_nfev, x0=base_sol["x"][free_i],
            )
            n_fallback += 1
        x = np.zeros(88)
        x[free_i] = sol["x_free"]
        fm = ext.extended_metrics([rec], x, m)
        for k in lp.ALL_FIELDS:
            after[k][i] = fm[k][0]
        maxres[i] = sol["max_train_residual_cm"]
        elapsed[i] = sol["elapsed_s"]
        nfevs[i] = sol["nfev"]
        if maxres[i] <= 0.5:
            nconv += 1
        print(
            f"[{i + 1:2d}/{n}] maxres={maxres[i]:.3f} nfev={nfevs[i]:2d} "
            f"t={elapsed[i]:.1f}s",
            flush=True,
        )

    after_stats = {}
    for k in lp.ALL_FIELDS:
        actual = np.array([r[lp.ACTUAL_KEY.get(k, k)] for r in heldout])
        after_stats[k] = lp.stats(after[k], actual)

    # compare to round-19 baseline & round-20 direct map for n=40 (or round18 for n=20)
    if args.n_per_sex == 20:
        base_path = ROOT / "docs" / "persona" / "research" / "ansur-ii-subject-fit-extended.json"
        base = json.loads(base_path.read_text())
        base_wd_med = float(np.mean([base["width_depth_heldout_after"][k]["median_abs_error_cm"] for k in lp.WD_FIELDS]))
        base_wd_p90 = float(np.mean([base["width_depth_heldout_after"][k]["p90_abs_error_cm"] for k in lp.WD_FIELDS]))
        base_new_med = float(np.mean([base["new_heldout_circumferences_after"][k]["median_abs_error_cm"] for k in lp.NEW_FIELDS]))
        base_new_p90 = float(np.mean([base["new_heldout_circumferences_after"][k]["p90_abs_error_cm"] for k in lp.NEW_FIELDS]))
        direct = json.loads((ROOT / "docs" / "persona" / "research" / "ansur-ii-learned-prior.json").read_text())["direct_ridge_heldout"]
        direct_ref = direct["aggregate"]
        base_label = "round19_baseline"
    elif args.n_per_sex == 10:
        base_path = ROOT / "docs" / "persona" / "research" / "ansur-ii-subject-fit-pilot.json"
        base = json.loads(base_path.read_text())
        base_wd_med = base["aggregate"]["heldout_median_error_mean_across_6_fields_after_cm"]
        base_wd_p90 = base["aggregate"]["heldout_p90_error_mean_across_6_fields_after_cm"]
        base_new_med = None
        base_new_p90 = None
        direct = json.loads((ROOT / "docs" / "persona" / "research" / "ansur-ii-learned-prior.json").read_text())["direct_ridge_heldout_n20"]
        direct_ref = direct["aggregate"]
        base_label = "round18_baseline"
    else:
        base_wd_med = base_wd_p90 = base_new_med = base_new_p90 = None
        direct_ref = {}
        base_label = "n/a"

    wd_med = np.array([after_stats[k]["median_abs_error_cm"] for k in lp.WD_FIELDS])
    wd_p90 = np.array([after_stats[k]["p90_abs_error_cm"] for k in lp.WD_FIELDS])
    new_med = np.array([after_stats[k]["median_abs_error_cm"] for k in lp.NEW_FIELDS])
    new_p90 = np.array([after_stats[k]["p90_abs_error_cm"] for k in lp.NEW_FIELDS])

    result = {
        "schema": "foreplay.persona.ansur2-learned-prior-refit/1",
        "captured": "2026-12-21",
        "read_only": True,
        "raw_data_committed": False,
        "model": {
            "training_latents_tmp": str(DEFAULT_TRAIN),
            "ridge_lambda": 0.1,
            "weight": args.weight,
            "sigma_floor": SIGMA_FLOOR,
            "sigma_min": float(sigma.min()),
            "sigma_median": float(np.median(sigma_safe)),
            "sigma_max": float(sigma.max()),
            "prior_center": "mu(z) = ridge conditional prediction from sex+4 measures",
            "prior_scale": "std of training residuals x-mu(z), floored at sigma_floor",
            "objective": "||measure(x)-target||^2 + weight^2*sum(((x-mu(z))/sigma)^2)",
            "initialization": "clipped ridge prediction mu(z)",
            "solver": "scipy least_squares trf, x_scale=jac, diff_step=1e-5, max_nfev=60",
            "free_variables": 31,
        },
        "cohort": {
            "n": n,
            "n_per_sex": args.n_per_sex,
            "source": "round-19 n=40 heldout cohort" if n == 40 else "round-18 n=20 heldout cohort",
        },
        "fit_quality": {
            "n_attempted": n,
            "n_converged_max_train_le_0_5cm": nconv,
            "n_fallback_from_baseline_start": n_fallback,
            "max_train_residual_cm": {
                "median": sf.r3(np.median(maxres)),
                "p90": sf.r3(np.percentile(maxres, 90)),
                "max": sf.r3(maxres.max()),
            },
            "elapsed_s_total": sf.r3(elapsed.sum()),
            "nfev_max": int(nfevs.max()),
        },
        "heldout_after": {k: after_stats[k] for k in lp.WD_FIELDS + lp.NEW_FIELDS + ["stature_cm"]},
        "aggregate": {
            "width_depth_mean_median_cm": sf.r3(float(wd_med.mean())),
            "width_depth_mean_p90_cm": sf.r3(float(wd_p90.mean())),
            "new_circ_mean_median_cm": sf.r3(float(new_med.mean())),
            "new_circ_mean_p90_cm": sf.r3(float(new_p90.mean())),
            "stature_median_abs_error_cm": after_stats["stature_cm"]["median_abs_error_cm"],
            "stature_p90_abs_error_cm": after_stats["stature_cm"]["p90_abs_error_cm"],
        },
        "comparison": {
            "baseline_label": base_label,
            "per_subject_fit_baseline": {
                "width_depth_mean_median_cm": base_wd_med,
                "width_depth_mean_p90_cm": base_wd_p90,
                "new_circ_mean_median_cm": base_new_med,
                "new_circ_mean_p90_cm": base_new_p90,
            },
            "direct_ridge_round20": direct_ref,
        },
        "limitations": [
            "reuses n=40 training latents from round 20 (not new training data)",
            "weight is a fixed a-priori strength, not cross-validated",
            "prior sigma estimated from 40 in-sample training residuals; small/shrunk for several axes (floor 0.02)",
            "n=20 or n=40 heldout was evaluated in earlier rounds; no fresh data",
            "same definition gaps as prior rounds (landmarks, chest breadth, 8-name coverage)",
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", args.out, "n", n, "conv", nconv, "wd med/p90", result["aggregate"]["width_depth_mean_median_cm"], result["aggregate"]["width_depth_mean_p90_cm"], "new", result["aggregate"]["new_circ_mean_median_cm"], "stature p90", result["aggregate"]["stature_p90_abs_error_cm"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
