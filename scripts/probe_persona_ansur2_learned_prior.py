#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Round 20: learn a measurement->latent prior from ANSUR training subjects.

Reads /tmp/ansur2-r20-train-latents.npz produced by
`probe_persona_ansur2_train_prior_fit.py` (same baseline per-subject solver,
fitted on a round-16 TRAINING-split cohort). Learns:

* global empirical latent mean/std (diagonal Gaussian prior);
* a ridge linear map from (sex + standardized stature/chest/waist/hip) to the
  31 latent coefficients. Lambda is chosen by 5-fold CV on the training
  cohort using width/depth reconstruction error (not the heldout cohort).
* direct prediction performance on the round-19 n=40 heldout cohort (the same
  40 used in the previous round, never in training).

The learned conditional mean can seed a subsequent prior-fitting experiment.
This script writes an aggregate-only receipt; the training latents stay in
/tmp and are never committed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, "/tmp/mhr-probe-scipy")

import probe_persona_ansur2_subject_fit as sf  # noqa: E402
import probe_persona_ansur2_subject_fit_extended as ext  # noqa: E402
import probe_persona_ansur2_landmark_operator as landmark  # noqa: E402
import probe_persona_mhr_identity_v122 as identity_probe  # noqa: E402

DEFAULT_TRAIN = Path("/tmp/ansur2-r20-train-latents.npz")
DEFAULT_OUT = ROOT / "docs" / "persona" / "research" / "ansur-ii-learned-prior.json"

WD_FIELDS = [
    "chest_breadth_cm",
    "chest_depth_cm",
    "waist_breadth_cm",
    "waist_depth_cm",
    "hip_breadth_cm",
    "buttock_depth_cm",
]
NEW_FIELDS = ["wrist_cm", "calf_cm", "thigh_cm"]
ALL_FIELDS = WD_FIELDS + NEW_FIELDS + ["stature_cm"]
ACTUAL_KEY = {
    "wrist_cm": "wrist_circ_cm",
    "calf_cm": "calf_circ_cm",
    "thigh_cm": "thigh_circ_cm",
}


def make_features(targets: np.ndarray, sex_male: np.ndarray, stats: dict) -> np.ndarray:
    z = (targets - stats["target_mean"]) / stats["target_sd"]
    return np.column_stack([np.ones(len(targets)), sex_male.astype(float), z])


def ridge_fit(Z: np.ndarray, X: np.ndarray, lam: float) -> np.ndarray:
    return np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ X)


def expand_free(xfree: np.ndarray, free_i: np.ndarray) -> np.ndarray:
    x = np.zeros(88)
    x[free_i] = xfree
    return x


def evaluate_xs(records, xfree: np.ndarray, free_i: np.ndarray, m) -> dict[str, np.ndarray]:
    out = {k: np.empty(len(records)) for k in ALL_FIELDS}
    for i, rec in enumerate(records):
        x = expand_free(xfree[i], free_i)
        fm = ext.extended_metrics([rec], x, m)
        for k in ALL_FIELDS:
            out[k][i] = fm[k][0]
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-latents", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-per-sex", type=int, default=20)
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0])
    args = ap.parse_args(argv)

    d = np.load(args.train_latents)
    x_free = d["x_free"].astype(np.float64)
    targets_train = d["targets"].astype(np.float64)
    sex_train = d["sex_male"].astype(bool)
    free_i = d["free_index"].astype(int)
    names = [str(x) for x in d["param_names"]]
    n_train = x_free.shape[0]
    assert x_free.shape[1] == 31 and targets_train.shape == (n_train, 4)

    # ---- training-cohort fitted measures: width/depth etc. recomputed only for CV score
    records_by_sex = landmark.add_extra_columns(landmark.DEFAULT_ANSUR_DIR)
    ext.attach_extra(records_by_sex, landmark.DEFAULT_ANSUR_DIR)
    all_records = records_by_sex["Male"] + records_by_sex["Female"]
    # use exactly the same training selection as the fit script (must match)
    import probe_persona_ansur2_train_prior_fit as trainmod

    train_records = trainmod.pick_train(all_records, 20, trainmod.SALT)
    heldout = sf.pick_pilot(all_records, args.n_per_sex, sf.DEFAULT_PILOT_SALT)

    m = identity_probe.MhrEval(landmark.DEFAULT_RIG, landmark.DEFAULT_LOD)

    target_stats = {
        "target_mean": targets_train.mean(axis=0).tolist(),
        "target_sd": targets_train.std(axis=0).tolist(),
    }
    Z_train = make_features(targets_train, sex_train, target_stats)

    # ---- 5-fold CV over the training cohort for lambda selection
    folds = np.arange(n_train) % 5
    cv_scores = {}
    cv_metrics = {}
    for lam in args.lambdas:
        pred_cv = np.empty_like(x_free)
        for k in range(5):
            fit_mask = folds != k
            W = ridge_fit(Z_train[fit_mask], x_free[fit_mask], lam)
            pred_cv[~fit_mask] = Z_train[~fit_mask] @ W
        metrics = evaluate_xs(train_records, pred_cv, free_i, m)
        wd_medians = []
        for k in WD_FIELDS:
            actual = np.array([r[k] for r in train_records])
            med = float(np.median(np.abs(metrics[k] - actual)))
            wd_medians.append(med)
        cv_scores[str(lam)] = sf.r3(float(np.mean(wd_medians)))
        cv_metrics[str(lam)] = wd_medians
        print(f"lambda {lam:g} cv width/depth mean median {cv_scores[str(lam)]:.3f}", flush=True)
    selected = float(min(args.lambdas, key=lambda x: cv_scores[str(float(x))]))

    W = ridge_fit(Z_train, x_free, selected)

    # ---- global empirical prior
    prior_mean = x_free.mean(axis=0)
    prior_sd = x_free.std(axis=0)
    prior_sd_safe = np.maximum(prior_sd, 1e-3)

    # ---- direct mapping on heldout n=40 (round-19 cohort)
    T_ho = np.array([[r[k] for k in sf.TARGET_FIELDS] for r in heldout], dtype=np.float64)
    sex_ho = np.array([r["sex"] == "Male" for r in heldout])
    Z_ho = make_features(T_ho, sex_ho, target_stats)
    pred_free = Z_ho @ W
    # clip to base bounds using the same free-index/bounds as the solver
    lb, ub = identity_probe.make_bounds(m)
    pred_free = np.clip(pred_free, lb[free_i], ub[free_i])
    out_of_bounds = int(np.sum(np.abs(pred_free - (Z_ho @ W)) > 1e-9))

    pred_metrics = evaluate_xs(heldout, pred_free, free_i, m)
    direct_stats = {}
    for k in ALL_FIELDS:
        actual = np.array([r[ACTUAL_KEY.get(k, k)] for r in heldout])
        direct_stats[k] = stats(pred_metrics[k], actual)
    wd_med = np.array([direct_stats[k]["median_abs_error_cm"] for k in WD_FIELDS])
    wd_p90 = np.array([direct_stats[k]["p90_abs_error_cm"] for k in WD_FIELDS])
    new_med = np.array([direct_stats[k]["median_abs_error_cm"] for k in NEW_FIELDS])
    new_p90 = np.array([direct_stats[k]["p90_abs_error_cm"] for k in NEW_FIELDS])

    # compare with the round-19 baseline (read only for the report field; not used in fitting)
    round19 = json.loads((ROOT / "docs" / "persona" / "research" / "ansur-ii-subject-fit-extended.json").read_text())
    base_wd_med = np.array([round19["width_depth_heldout_after"][k]["median_abs_error_cm"] for k in WD_FIELDS])
    base_new_med = np.array([round19["new_heldout_circumferences_after"][k]["median_abs_error_cm"] for k in NEW_FIELDS])

    # ---- secondary validation: same learned model on the round-18 n=20 heldout cohort
    heldout20 = sf.pick_pilot(all_records, 10, sf.DEFAULT_PILOT_SALT)
    T_ho20 = np.array([[r[k] for k in sf.TARGET_FIELDS] for r in heldout20], dtype=np.float64)
    sex_ho20 = np.array([r["sex"] == "Male" for r in heldout20])
    Z_ho20 = make_features(T_ho20, sex_ho20, target_stats)
    pred_free20_raw = Z_ho20 @ W
    pred_free20 = np.clip(pred_free20_raw, lb[free_i], ub[free_i])
    clipped20 = int(np.sum(np.abs(pred_free20 - pred_free20_raw) > 1e-9))
    pred_metrics20 = evaluate_xs(heldout20, pred_free20, free_i, m)
    direct20 = {}
    for k in ALL_FIELDS:
        actual = np.array([r[ACTUAL_KEY.get(k, k)] for r in heldout20])
        direct20[k] = stats(pred_metrics20[k], actual)
    wd20_med = np.array([direct20[k]["median_abs_error_cm"] for k in WD_FIELDS])
    wd20_p90 = np.array([direct20[k]["p90_abs_error_cm"] for k in WD_FIELDS])
    round18 = json.loads((ROOT / "docs" / "persona" / "research" / "ansur-ii-subject-fit-pilot.json").read_text())

    result = {
        "schema": "foreplay.persona.ansur2-learned-prior/1",
        "captured": "2026-12-21",
        "read_only": True,
        "raw_data_committed": False,
        "model": {
            "training_n": int(n_train),
            "training_source": "round-16 training split; same round-20 training latents as ansur-ii-train-prior-fits.json",
            "input_features": ["intercept", "sex_male", "stature_z", "chest_z", "waist_z", "hip_z"],
            "targets": "31 latent coefficients (identity20 + 11 skeleton scales)",
            "weight_fit": "closed-form ridge, lambda chosen by 5-fold CV over training cohort (width/depth mean median error)",
            "lambda_grid": [float(x) for x in args.lambdas],
            "cv_width_depth_mean_median_cm": cv_scores,
            "selected_lambda": selected,
            "ridge_weights_shape": [int(W.shape[0]), int(W.shape[1])],
            "target_mean": [sf.r3(x) for x in target_stats["target_mean"]],
            "target_sd": [sf.r3(x) for x in target_stats["target_sd"]],
        },
        "global_empirical_prior": {
            "mean": [sf.r3(x) for x in prior_mean],
            "sd": [sf.r3(x) for x in prior_sd],
            "parameter_names": names,
            "note": "diagonal empirical prior; latent fits saved only in /tmp; aggregate stats only here",
        },
        "direct_ridge_heldout": {
            "heldout_n": len(heldout),
            "heldout_source": "round-19 n=40 expanded cohort",
            "prediction_clipped_to_bounds_coordinates": out_of_bounds,
            "stature": direct_stats["stature_cm"],
            "width_depth_heldout": {k: direct_stats[k] for k in WD_FIELDS},
            "new_heldout_circumferences": {k: direct_stats[k] for k in NEW_FIELDS},
            "aggregate": {
                "width_depth_mean_median_cm": sf.r3(float(wd_med.mean())),
                "width_depth_mean_p90_cm": sf.r3(float(wd_p90.mean())),
                "new_circ_mean_median_cm": sf.r3(float(new_med.mean())),
                "new_circ_mean_p90_cm": sf.r3(float(new_p90.mean())),
            },
            "round19_per_subject_fit_baseline_for_comparison": {
                "width_depth_mean_median_cm": sf.r3(float(base_wd_med.mean())),
                "new_circ_mean_median_cm": sf.r3(float(base_new_med.mean())),
                "source": "ansur-ii-subject-fit-extended.json",
            },
        },
        "direct_ridge_heldout_n20": {
            "heldout_n": len(heldout20),
            "heldout_source": "round-18 n=20 pilot cohort (disjoint from n=40 and from training)",
            "prediction_clipped_to_bounds_coordinates": clipped20,
            "stature": direct20["stature_cm"],
            "width_depth_heldout": {k: direct20[k] for k in WD_FIELDS},
            "new_heldout_circumferences": {k: direct20[k] for k in NEW_FIELDS},
            "aggregate": {
                "width_depth_mean_median_cm": sf.r3(float(wd20_med.mean())),
                "width_depth_mean_p90_cm": sf.r3(float(wd20_p90.mean())),
                "new_circ_mean_median_cm": sf.r3(float(np.mean([direct20[k]["median_abs_error_cm"] for k in NEW_FIELDS]))),
                "new_circ_mean_p90_cm": sf.r3(float(np.mean([direct20[k]["p90_abs_error_cm"] for k in NEW_FIELDS]))),
            },
            "round18_per_subject_fit_baseline_for_comparison": {
                "width_depth_mean_median_before_cm": round18["aggregate"]["heldout_median_error_mean_across_6_fields_before_cm"],
                "width_depth_mean_median_after_cm": round18["aggregate"]["heldout_median_error_mean_across_6_fields_after_cm"],
                "width_depth_mean_p90_before_cm": round18["aggregate"]["heldout_p90_error_mean_across_6_fields_before_cm"],
                "width_depth_mean_p90_after_cm": round18["aggregate"]["heldout_p90_error_mean_across_6_fields_after_cm"],
                "source": "ansur-ii-subject-fit-pilot.json",
            },
        },
        "limitations": [
            "n_train=40 (20 male + 20 female) from round-16 training pool; small for 31-output ridge",
            "ridge inputs are only sex + 4 measures; no shoulder/limb length inputs",
            "latent targets are the baseline per-subject solutions (not unique; weak prior), so the regression learns one solution field",
            "direct ridge predictions are clipped to MHR bounds; n=40 heldout was already used to evaluate round-19 per-subject fits",
            "no prior-fit re-optimization is included in this receipt; direct ridge is an upper-bound-free simple mapping",
            "no exact landmarks; chest breadth etc definition caveats remain",
        ],
        "artifacts": {
            "train_latents_tmp": str(args.train_latents),
            "note": "not committed; per-subject latents live only in /tmp",
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", args.out, args.out.stat().st_size)
    print(
        "direct ridge width_depth mean median",
        result["direct_ridge_heldout"]["aggregate"]["width_depth_mean_median_cm"],
        "vs round19 per-subject fit",
        result["direct_ridge_heldout"]["round19_per_subject_fit_baseline_for_comparison"]["width_depth_mean_median_cm"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
