#!/usr/bin/env python3
"""Verify the Wave K G4k Continuum C-02 closure gate table (read-only).

This does NOT run GPU code and does not make a closure claim. It checks that

  * docs/design/continuum-c02-closure-v1/gates.json is internally consistent:
    the seven C-02 gates are present and the overall verdict is closed only when
    every gate says PASS;
  * every evidence file it cites still matches the SHA-256 recorded there;
  * the machine-checkable numbers in the gate table (alive counts, allocations,
    readbacks, wall times, p95 stage times, pixel delta, adapter) are exactly
    the values in the two primary receipts (100k runtime + native GPU timing);
  * the receipts' own trust predicates hold (status pass, all checks pass,
    hardware adapter, BlockingCapture timing config vs runtime recipe, etc.);
  * the source anchors quoted in the table are still present in the working tree;
  * the documented source-manifest drift is still what is recorded.

The verdict logic is fail-closed: a gate may be called PASS only if the
corresponding receipt evidence exists.  A non-PASS gate forces ``closed=false``.

Exit status: 0 = gate table verifies, 1 = verification error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GATE_DOC = "docs/design/continuum-c02-closure-v1/gates.json"
RUNTIME_RECEIPT = "docs/design/continuum-100k-runtime-v1/receipt.json"
TIMING_RECEIPT = "docs/design/continuum-gpu-timing-native-v1/receipt.json"
TIMING_SERIES = "docs/design/continuum-gpu-timing-native-v1/series.json"
RUNTIME_MANIFEST = "docs/design/continuum-100k-runtime-v1/manifest.json"
RUNTIME_README = "docs/design/continuum-100k-runtime-v1/README.md"
GATE_IDS = ["G1", "G2", "G3", "G4", "G5", "G6", "G7"]
VERDICTS = {"PASS", "PARTIAL", "FAIL", "NOT_MEASURED"}
BUDGET_MS = 16.666668
P95_LIMIT_MS = 2.0


class VerificationError(RuntimeError):
    pass


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise VerificationError(message)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text())


def _nearest_rank(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def validate_overall(doc: dict) -> dict:
    """Verdict logic only: closed iff all seven gates PASS."""
    gates = doc.get("gates")
    _check(isinstance(gates, list) and len(gates) == 7, "there must be exactly seven gates")
    _check([g.get("id") for g in gates] == GATE_IDS, "gate ids/order are not G1..G7")
    counts = {v: 0 for v in VERDICTS}
    for g in gates:
        _check(g.get("verdict") in VERDICTS, f"bad verdict on {g.get('id')}")
        counts[g["verdict"]] += 1
    overall = doc.get("overall", {})
    _check(
        overall.get("verdict_counts") == counts,
        f"overall.verdict_counts {overall.get('verdict_counts')} != recomputed {counts}",
    )
    should_close = counts["PASS"] == 7 and not any(
        v in ("FAIL", "NOT_MEASURED", "PARTIAL") for v in (g["verdict"] for g in gates)
    )
    _check(
        overall.get("closed") is should_close,
        f"overall.closed {overall.get('closed')} contradicts gate verdicts {counts}",
    )
    _check(
        bool(overall.get("closed")) == (overall.get("verdict") == "CLOSED"),
        "overall.verdict must be CLOSED exactly when overall.closed is true",
    )
    _check(
        overall.get("closure_claim") is overall.get("closed"),
        "overall.closure_claim must equal overall.closed",
    )
    return {
        "closed": bool(overall.get("closed")),
        "overall_verdict": overall.get("verdict"),
        "verdict_counts": counts,
    }


def verify(root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    doc = _load(root / GATE_DOC)
    _check(doc.get("schema") == "foreplay.continuum.c02-closure-gates/v1", "gate-table schema")
    result = validate_overall(doc)
    gates = {g["id"]: g for g in doc["gates"]}

    # ---- evidence hashes recorded in the gate table --------------------------------
    for e in doc["evidence_files"]:
        p = root / e["path"]
        _check(p.exists(), f"evidence file missing: {e['path']}")
        _check(p.stat().st_size == e["bytes"], f"evidence byte size changed: {e['path']}")
        _check(_sha(p) == e["sha256"], f"evidence sha256 changed: {e['path']}")

    # ---- dossier manifest (hashes of this dossier's README/gates/scripts) -------------
    manifest = _load(root / "docs/design/continuum-c02-closure-v1/manifest.json")
    _check(manifest.get("schema") == "foreplay.continuum.c02-closure-manifest/v1", "manifest schema")
    _check(manifest.get("base_commit") == doc.get("base_commit"), "manifest base_commit != gate table")
    _check(manifest.get("gate_table_sha256") == _sha(root / GATE_DOC), "manifest gate_table_sha256 stale")
    for f in manifest.get("files", []):
        _check(_sha(root / f["path"]) == f["sha256"], f"dossier file hash stale: {f['path']}")
        _check((root / f["path"]).stat().st_size == f["bytes"], f"dossier file size stale: {f['path']}")

    # ---- source anchors -------------------------------------------------------------
    for a in doc["source_anchors"]:
        text = (root / a["path"]).read_text()
        _check(a["contains"] in text, f"source anchor missing in {a['path']}: {a['contains']!r}")

    # ---- primary receipts ----------------------------------------------------------
    rr = _load(root / RUNTIME_RECEIPT)
    nt = _load(root / TIMING_RECEIPT)
    series = _load(root / TIMING_SERIES)
    rows = rr["step_rows"]

    _check(rr["status"] == "pass", "100k runtime receipt status is not pass")
    _check(len(rr["checks"]) == 19 and all(c["pass"] for c in rr["checks"]), "runtime checks")
    _check(rr["hardware_accelerated"] is True, "runtime receipt is not hardware accelerated")
    ai = rr["adapter_info"]
    _check(
        ai.get("name") == "Apple M5"
        and ai.get("backend") == "Metal"
        and ai.get("device_type") == "IntegratedGpu",
        f"unexpected runtime adapter: {ai}",
    )

    rec = rr["recipe"]
    _check(rec["particle_count"] == rec["budget_particle_cap"] == 100000, "100k recipe count")
    _check(rec["trail_capacity"] == 8 and rec["ribbon_sections"] == 6, "100k recipe trail layout")
    _check(rec["seed"] == 1337, "100k recipe seed")
    _check(abs(rec["dt_seconds"] - 1.0 / 60.0) < 1e-6, "100k recipe dt is not 1/60")
    _check(rec["budget_tier"] == "target_100k_60hz", "100k recipe tier")
    _check(rec["budget_target_frame_time_ms"] == BUDGET_MS, "100k recipe frame budget")
    _check(rec["sha256"] == _sha(root / "docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json"), "recipe sha")
    _check(rec["ir_recipe_matches_on_disk"] is True, "recipe does not match disk")

    _check(len(rows) == 24, "expected 24 100k runtime step rows")
    _check([row["step"] for row in rows] == list(range(1, 25)), "step numbering")
    _check(rows[0]["compaction_readback"]["alive_count"] == 100000, "alive step 1")
    _check(rows[-1]["compaction_readback"]["alive_count"] == 47420, "alive step 24")
    _check(
        all(row["compaction_readback"]["alive_count"] == row["expected_alive_from_seed_lifetimes"] for row in rows),
        "alive count does not equal seed-lifetime predicate",
    )

    # zero per-frame allocation / stable pipeline cache (post-seed frames)
    for field in ("buffers_created", "textures_created", "bind_groups_created", "buffer_bytes_allocated"):
        _check(sum(row["gpu_alloc_delta"][field] for row in rows[1:]) == 0, f"steady {field} != 0")
    _check(
        len({tuple(row["pipeline_counts"].values()) for row in rows}) == 1,
        "pipeline counts are not constant across the 24 rows",
    )
    _check(
        rows[0]["pipeline_counts"] == {"compute_pipeline_count": 7, "render_pipeline_count": 6, "shader_module_count": 12},
        "unexpected seed pipeline counts",
    )
    _check(
        sum(row["residency_delta"]["particle_state_uploads"] for row in rows[1:]) == 0,
        "post-seed state upload",
    )
    _check(
        sum(row["residency_delta"]["uniform_uploads"] for row in rows[1:]) == 23,
        "expected one uniform upload per post-seed frame",
    )
    _check(
        sum(row["residency_delta"]["resident_steps"] for row in rows[1:]) == 23,
        "expected one resident step per post-seed frame",
    )

    # readback split: frame path zero; harness one per step; staging allocated once
    frame_rb = sum(row["compaction_metrics_delta"]["compaction_readbacks"] for row in rows)
    harness_rb = sum(row["verification_readback_compaction_delta"]["compaction_readbacks"] for row in rows)
    _check(frame_rb == 0, "frame-path readback count != 0")
    _check(harness_rb == 24, "expected 24 harness readbacks (one per step)")
    _check(
        sum(row["compaction_metrics_delta"]["indirect_arg_cpu_uploads"] for row in rows) == 0,
        "indirect args uploaded from CPU",
    )
    seed_rb = rows[0]["verification_readback_gpu_alloc_delta"]
    _check(seed_rb["buffers_created"] == 4 and seed_rb["buffer_bytes_allocated"] == 800032, "seed staging allocation")
    _check(
        sum(row["verification_readback_gpu_alloc_delta"]["buffers_created"] for row in rows[1:]) == 0,
        "harness readback allocated a new buffer after the seed",
    )

    # wall clock and pixel evidence
    steady = rr["timing"]["steady_frames_wall_summary_ms"]
    _check(steady["count"] == 23, "steady wall sample count")
    _check(abs(steady["p50_ms"] - 140.735875) < 1e-9 and abs(steady["p95_ms"] - 242.246083) < 1e-9, "steady wall p50/p95 changed")
    _check(steady["p50_ms"] > BUDGET_MS and steady["p95_ms"] > BUDGET_MS, "steady wall inside 60 Hz budget")
    _check(
        str(rr["timing"]["gpu_full_frame_timing"]).startswith("NOT_MEASURED"),
        "100k runtime receipt claims a GPU full-frame timing",
    )
    _check(
        str(rr["timing"]["gpu_particle_compute_timing_for_this_path"]).startswith("NOT_MEASURED"),
        "100k runtime receipt claims a GPU particle timing",
    )
    pd = rr["pixel_diff"]
    _check((pd["changed_pixels"], pd["total_pixels"]) == (19842, 36864), "pixel delta changed")
    _check(len({row["hdr_sha256"] for row in rows}) == 24, "expected 24 distinct HDR hashes")
    _check(all(row["particles_output_present"] for row in rows), "an on frame has no particles_output")
    _check(all(row["draw_calls"] == 4 for row in rows), "expected 4 draw calls on every on frame")

    # ---- native timing receipt -------------------------------------------------------
    _check(nt["status"] == "pass", "native timing receipt is not pass")
    _check(nt["checks"]["all_pass"] is True and nt["checks"]["passed"] == nt["checks"]["total"] == 16, "native timing checks")
    _check(nt["hardware_accelerated"] is True, "native timing not hardware accelerated")

    cfg = nt["config"]
    _check(cfg["particles"] == 100000, "timing capacity is not 100k")
    _check(cfg["trail_capacity"] == 2 and cfg["ribbon_sections"] == 1, "timing trail layout")
    _check(cfg["seed"] == 20261221, "timing seed")
    _check(cfg["size_px"] == 192 and cfg["rounds"] == 3 and cfg["frames_per_round"] == 120, "timing config")
    _check(cfg["measured_frames_per_round"] == 119, "timing measured frame count")
    _check(
        "capture_frame_with_blocking_readback" in cfg["frame_api"],
        "timing is not the documented BlockingCapture path",
    )
    _check(
        not any(g["verdict"] == "PASS" for g in gates.values() if g["id"] == "G3")
        or "NOT_MEASURED" not in str(rr["timing"]["gpu_particle_compute_timing_for_this_path"]),
        "G3 PASS without a production-path GPU timing",
    )

    alive = [x for rd in nt["rounds"] for x in rd["alive_measured"]]
    _check(len(alive) == 357, "expected 357 measured on frames")
    _check(max(alive) == 90000 and min(alive) == 0, "timing alive range is not 90000..0")
    _check(alive[0] == 90000 and alive[-1] == 0, "timing alive endpoints")
    _check(100000 not in alive, "timing series contains a 100k-alive frame")
    _check(sum(1 for v in alive if v > 0) == 345, "alive>0 frame count")
    _check(sum(1 for v in alive if v == 0) == 12, "zero-alive frame count")

    on = nt["aggregate"]["on"]
    headline = nt["aggregate"]["headline"]
    stage = on["stage_busy_union_ms"]
    ps_p95 = headline["on_particle_step_busy_ms"]["p95"]
    so_p95 = headline["on_surface_overlay_busy_ms"]["p95"]
    total_p95 = headline["on_total_gpu_busy_union_ms"]["p95"]
    _check(ps_p95 == 1.146875 and headline["on_particle_step_busy_ms"]["p50"] == 1.071292, "particle_step p50/p95 changed")
    _check(so_p95 == 2.690333, "surface_overlay p95 changed")
    _check(total_p95 == 4.247460, "total busy p95 changed")
    _check(ps_p95 < P95_LIMIT_MS, "particle_step p95 is no longer under 2 ms")
    _check(so_p95 > P95_LIMIT_MS, "surface_overlay p95 is no longer over 2 ms")
    _check(nt["aggregate"]["p95_spread_max_over_min"] == 1.018667, "p95 round spread")
    _check(nt["aggregate"]["alive_vs_surface_overlay_busy_pearson_r"] == 0.966617, "alive correlation")

    series_p95 = _nearest_rank([f["stage_busy_union_ms"]["particle_step"] for f in series["on"]], 0.95)
    _check(abs(series_p95 - ps_p95) < 1e-6, "per-frame series p95 does not reproduce receipt p95")
    _check(max(f["alive"] for f in series["on"]) == 90000, "series max alive != 90000")
    _check(
        any("presentation" in s for s in nt["not_measured"]),
        "native timing receipt no longer records presentation as not measured",
    )

    # cross-cutting numeric fields in the gate table must match the receipts
    cc = doc["cross_cutting_findings"]
    tt = cc["timing_config_is_not_runtime_recipe"]
    _check(tt["native_timing"]["capacity"] == 100000, "cross-cutting native capacity")
    _check(tt["native_timing"]["alive_first_measured"] == 90000, "cross-cutting alive first")
    _check(tt["native_timing"]["trail_capacity"] == 2, "cross-cutting trail capacity")
    _check(tt["native_timing"]["ribbon_sections"] == 1, "cross-cutting sections")
    _check(tt["native_timing"]["seed"] == 20261221, "cross-cutting native seed")
    _check(tt["runtime_recipe"]["particle_count"] == 100000, "cross-cutting runtime count")
    _check(tt["runtime_recipe"]["trail_capacity"] == 8, "cross-cutting runtime trail")
    _check(tt["runtime_recipe"]["ribbon_sections"] == 6, "cross-cutting runtime sections")
    _check(tt["runtime_recipe"]["seed"] == 1337, "cross-cutting runtime seed")
    _check(tt["runtime_recipe"]["alive_step1"] == 100000, "cross-cutting runtime alive start")
    _check(tt["runtime_recipe"]["alive_step24"] == 47420, "cross-cutting runtime alive end")

    hr = cc["harness_verification_readback"]
    _check(hr["frame_path_readbacks"] == frame_rb == 0, "harness frame-path readbacks")
    _check(hr["harness_readbacks"] == harness_rb == 24, "harness readbacks")
    _check(hr["seed_staging_buffers"] == 4 and hr["seed_staging_bytes"] == 800032, "harness staging")

    ft = cc["full_frame_time"]
    _check(ft["runtime_steady_wall_ms_p50"] == steady["p50_ms"], "wall p50 cross-check")
    _check(ft["runtime_steady_wall_ms_p95"] == steady["p95_ms"], "wall p95 cross-check")
    _check(ft["native_on_total_gpu_busy_union_ms_p95"] == headline["on_total_gpu_busy_union_ms"]["p95"], "busy p95 cross-check")
    _check(ft["native_on_cpu_wall_ms_p95"] == headline["on_cpu_wall_ms"]["p95"], "cpu wall p95 cross-check")
    _check(ft["native_on_total_gpu_envelope_ms_p95"] == on["total_gpu_envelope_ms"]["p95"], "envelope p95 cross-check")
    _check(ft["frame_budget_ms"] == BUDGET_MS, "budget constant")
    _check(cc["producer_and_scratch_cpu_overhead"]["frame_input_seed_clone_bytes_per_enabled_frame"] == 19200000, "producer clone bytes")

    # documented source-manifest drift
    drift = cc["source_manifest_drift"]
    _check(drift["evidence_files_all_match"] is True, "evidence drift flag")
    recomputed: dict[str, list[str]] = {}
    for name in (
        "continuum-100k-runtime-v1",
        "continuum-gpu-timing-native-v1",
        "continuum-indirect-scale-v1",
        "continuum-production-producer-v1",
    ):
        m = _load(root / f"docs/design/{name}/manifest.json")
        bad = [e["path"] for e in m.get("source_files", []) if _sha(root / e["path"]) != e["sha256"]]
        if bad:
            recomputed[name] = bad
    _check(recomputed == drift["source_hashes_not_matching_HEAD"], "recorded source drift is stale")

    result["gate_table"] = GATE_DOC
    result["gates"] = {g["id"]: {"gate": g["gate"], "verdict": g["verdict"]} for g in doc["gates"]}
    result["total_pixels"] = pd["total_pixels"]
    result["changed_pixels"] = pd["changed_pixels"]
    result["particle_step_p95_ms"] = ps_p95
    result["surface_overlay_p95_ms"] = so_p95
    result["runtime_steady_wall_p95_ms"] = steady["p95_ms"]
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", action="store_true", help="print the verification summary as JSON")
    args = parser.parse_args(argv)
    try:
        result = verify(args.root)
    except VerificationError as exc:
        print(f"C-02 gate verification FAILED: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print("C-02 gate-table verification OK (read-only, no GPU run)")
        print(f"overall: {result['overall_verdict']}  closed={result['closed']}  counts={result['verdict_counts']}")
        for gid in GATE_IDS:
            g = result["gates"][gid]
            print(f"  {gid} {g['verdict']:<8} {g['gate']}")
        print(f"  p95 particle_step={result['particle_step_p95_ms']} ms, surface_overlay={result['surface_overlay_p95_ms']} ms")
        print(f"  steady runtime wall p95={result['runtime_steady_wall_p95_ms']} ms, pixels={result['changed_pixels']}/{result['total_pixels']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
