#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Read-only geometry probe for Humanoit's 29 body macros over MHR v1.2.2.

Consumes the committed, upstream-JS-generated mapping fixture
(docs/persona/research/humanoit-macro-parity-fixtures.json), applies each
single-control extreme through the MHR identity-45 + skeleton path with the
same numpy evaluator as scripts/probe_persona_mhr_identity_v122.py, and records
what actually moves in geometry.

Honest scope: this measures only Humanoit's parameter-mapping layer
(parameters.js -> identity[0..44] + model_parameters[136..203]).  It does NOT
recreate shape.js local sculpt, headScale, the outer height rescale, etc.  A
control with zero effect here may still work in upstream Humanoit — the report
names the layer that owns it.

The MHR archives stay local: the same SHA-256 checks as the identity probe
guard them and lod1.npz is extracted only into a temporary directory.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import probe_persona_mhr_identity_v122 as identity_probe  # noqa: E402

DEFAULT_FIXTURE = ROOT / "docs" / "persona" / "research" / "humanoit-macro-parity-fixtures.json"
DEFAULT_LADDER = ROOT / "docs" / "persona" / "city-crowd-body-shape-ladder.json"
DEFAULT_OUT = ROOT / "docs" / "persona" / "research" / "humanoit-macro-probe.json"

MEASURE_ORDER = identity_probe.MEASURE_ORDER
# The measurement vector below uses the Male/NormalWeight slice heights, like a
# fixed-height tape measure. It is a probe of relative change, not a calibrated
# body-type claim.
REFERENCE_TIER = "Male/NormalWeight"


def measure_from_arrays(tm, verts_cm, skel_cm):
    """The identity probe's 7-vector measure applied to explicit vertices/state."""
    v = verts_cm * 0.01
    st = skel_cm * 0.01
    out = [float(v[:, 1].max() - v[:, 1].min()) * 100.0]
    for nm in ("chest", "waist", "hip"):
        per, _ = identity_probe.slice_hull_perimeter(
            v, tm.m.faces, tm.tier["slices"][nm]["y_m"], tm.face_keep
        )
        out.append(per * 100.0)
    J = st[:, :3]
    out.append(float(np.linalg.norm(J[tm.i_up_l] - J[tm.i_up_r]) * 100.0))
    out.append(
        float(
            0.5
            * (
                np.linalg.norm(J[tm.i_up_l] - J[tm.i_low_l])
                + np.linalg.norm(J[tm.i_up_r] - J[tm.i_low_r])
            )
            * 100.0
        )
    )
    out.append(
        float(
            0.5
            * (
                np.linalg.norm(J[tm.i_low_l] - J[tm.i_wr_l])
                + np.linalg.norm(J[tm.i_low_r] - J[tm.i_wr_r])
            )
            * 100.0
        )
    )
    return np.array(out)


def evaluate_identity45(m, identity45, skeleton68):
    """MHR rest path: full 45-identity blend -> skeleton state -> LBS."""
    rest = m.base + np.einsum("nvd,n->vd", m.shape_vectors[:45], np.asarray(identity45, dtype=np.float64))
    st = m.skeleton_state(np.asarray(skeleton68, dtype=np.float64))
    return m.skin(st, rest), st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    ap.add_argument("--ladder", type=Path, default=DEFAULT_LADDER)
    ap.add_argument("--mhr-common-zip", type=Path, default=Path("/tmp/mhr-common.zip"))
    ap.add_argument("--mhr-lod1-zip", type=Path, default=Path("/tmp/mhr-lod1.zip"))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    t0 = time.time()

    for p in (args.fixture, args.ladder, args.mhr_common_zip, args.mhr_lod1_zip):
        if not p.is_file():
            print(f"missing required input: {p}", file=sys.stderr)
            return 2
    for label, path, name in (
        ("common", args.mhr_common_zip, "mhr-assets-v1-common.zip"),
        ("lod1", args.mhr_lod1_zip, "mhr-assets-v1-lod1.zip"),
    ):
        want = identity_probe.EXPECTED_ZIPS[name]
        got = identity_probe.sha256_file(path)
        if got != want["sha256"] or path.stat().st_size != want["bytes"]:
            print(f"digest mismatch for {path}: {got}", file=sys.stderr)
            return 2
        print(f"{label} sha256 OK: {got}")

    fixture = json.loads(args.fixture.read_text())
    ladder = json.loads(args.ladder.read_text())
    if fixture.get("schema") != "foreplay.persona.humanoit-macro-parity-fixtures/1":
        print(f"unexpected fixture schema: {fixture.get('schema')}", file=sys.stderr)
        return 2
    if ladder.get("schema") != "city-crowd-body-shape-ladder/1":
        print("unexpected ladder schema", file=sys.stderr)
        return 2

    controls = fixture["controls"]
    cases = {c["name"]: c for c in fixture["cases"]}
    assert len(controls) == 29
    assert "default" in cases

    with tempfile.TemporaryDirectory(prefix="foreplay-humanoit-macro-probe-") as td:
        td = Path(td)
        with zipfile.ZipFile(args.mhr_common_zip) as z:
            z.extract("rig.npz", td)
        with zipfile.ZipFile(args.mhr_lod1_zip) as z:
            print("extracting lod1.npz (~692 MB) to temporary directory ...")
            z.extract("lod1.npz", td)
        m = identity_probe.MhrEval(td / "rig.npz", td / "lod1.npz")
        tm = identity_probe.TierMeasurer(m, ladder["tiers"][REFERENCE_TIER])

        def eval_case(case):
            return evaluate_identity45(m, case["identity"], case["skeleton"])

        d_v, d_s = eval_case(cases["default"])
        d_meas = measure_from_arrays(tm, d_v, d_s)

        rows = []
        for c in controls:
            cid = c["id"]
            hi = cases.get("single_max_" + cid)
            lo = cases.get("single_min_" + cid)
            if hi is None or lo is None:
                print(f"fixture missing single-control cases for {cid}", file=sys.stderr)
                return 2
            hv, hs = eval_case(hi)
            lv, ls = eval_case(lo)
            dv_hi = float(np.linalg.norm(hv - d_v, axis=1).max() * 10.0)  # cm -> mm
            dv_lo = float(np.linalg.norm(lv - d_v, axis=1).max() * 10.0)
            mh = measure_from_arrays(tm, hv, hs)
            ml = measure_from_arrays(tm, lv, ls)
            dh = mh - d_meas
            dl = ml - d_meas
            param_changed = (hi["identity"] != cases["default"]["identity"]) or (
                hi["skeleton"] != cases["default"]["skeleton"]
            ) or (lo["identity"] != cases["default"]["identity"]) or (
                lo["skeleton"] != cases["default"]["skeleton"]
            )
            geom_active = max(dv_hi, dv_lo) > 0.01  # mm
            rows.append(
                {
                    "id": cid,
                    "label": c["label"],
                    "group": c["group"],
                    "min": c["min"],
                    "max": c["max"],
                    "parameter_layer_active": bool(param_changed),
                    "geometry_active": bool(geom_active),
                    "max_vertex_delta_mm_at_min": round(dv_lo, 3),
                    "max_vertex_delta_mm_at_max": round(dv_hi, 3),
                    "deltas_at_min_cm": [round(float(x), 3) for x in dl],
                    "deltas_at_max_cm": [round(float(x), 3) for x in dh],
                    "max_abs_measure_delta_cm": round(float(max(np.abs(dh).max(), np.abs(dl).max())), 3),
                }
            )
            print(
                f"{cid:12s} param_active={param_changed!s:5s} geom_active={geom_active!s:5s} "
                f"vertex_max_mm={max(dv_hi, dv_lo):6.1f} measure_max_cm={rows[-1]['max_abs_measure_delta_cm']:6.2f}"
            )

        active = [r["id"] for r in rows if r["parameter_layer_active"]]
        inactive = [r["id"] for r in rows if not r["parameter_layer_active"]]
        inactive_reasons = {
            "height": "outer uniform height rescale (not an MHR parameter write)",
            "chest": "shape.js chest/rib sculpt field (parameter write only affects pose arm-opening; pose is zero here)",
            "ankles": "shape.js ankle/calf sculpt field",
            "footWidth": "shape.js foot-width field",
            "arch": "shape.js arch field",
            "forearms": "shape.js forearm field",
            "wrists": "shape.js wrist field",
            "neckWidth": "shape.js neck field",
            "headSize": "headScale path, not an MHR parameter write",
        }
        out = {
            "schema": "foreplay.persona.humanoit-macro-probe/1",
            "captured": "2026-12-20",
            "read_only": True,
            "assets_committed": False,
            "source": {
                "fixture": "docs/persona/research/humanoit-macro-parity-fixtures.json",
                "fixture_sha256": identity_probe.sha256_file(args.fixture),
                "humanoit_commit": fixture["source"]["commit"],
                "humanoit_parameters_js_sha256": fixture["source"]["file_sha256"]["src/body/parameters.js"],
                "ladder_sha256": identity_probe.sha256_file(args.ladder),
                "note": "Fixture outputs are generated by the pinned upstream Humanoit JavaScript; this probe only evaluates geometry from them.",
            },
            "inputs": {
                "mhr_common_zip_sha256": identity_probe.sha256_file(args.mhr_common_zip),
                "mhr_lod1_zip_sha256": identity_probe.sha256_file(args.mhr_lod1_zip),
            },
            "evaluator": {
                "implementation": "numpy port of MHR v1.2.2 rest path (same as scripts/probe_persona_mhr_identity_v122.py); full 45 identity coefficients + skeleton68, pose zero, correctives off",
                "reference_tier_slice_heights": REFERENCE_TIER,
                "measurement_order": MEASURE_ORDER,
                "measurement_note": "7-vector from the identity probe: stature=y extent; chest/waist/hip=x-z convex-hull cross-section perimeter at the reference tier's slice y (arm-dominant triangles removed); shoulder span=l/r uparm origin distance; arm lengths=bilateral joint-origin means.",
            },
            "default_state": {
                "note": "Humanoit defaults: height=173, others 0 -> identity[0] = -0.1. This is NOT the MHR zero-identity state.",
                "measurements_cm": [round(float(x), 3) for x in d_meas],
            },
            "controls": rows,
            "summary": {
                "total_controls": len(rows),
                "parameter_layer_active": len(active),
                "parameter_layer_inactive": len(inactive),
                "active_ids": active,
                "inactive_ids": inactive,
                "inactive_reasons": inactive_reasons,
                "all_controls_geometry_active": all(r["geometry_active"] for r in rows),
                "parameter_layer_active_geometry_active": all(r["geometry_active"] for r in rows if r["parameter_layer_active"]),
                "gate_29_of_29": False,
                "gate_interpretation": "20/29 controls move geometry through the ported parameters.js mapping alone. The other 9 need Humanoit shape.js/headScale/outer-height layers that the Rust A2 module explicitly does not port. A full 29/29 claim is not made.",
            },
            "elapsed_s": round(time.time() - t0, 1),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    print(
        f"A2 parameter layer: {len(active)}/29 active, inactive={inactive}; "
        f"every active control moves geometry={out['summary']['parameter_layer_active_geometry_active']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
