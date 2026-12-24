#!/usr/bin/env python3
"""Verify the Wave P G4t Continuum C-02 closure gate table v2 (read-only).

This does NOT run GPU code and does not make a closure claim. It checks that

  * docs/design/continuum-c02-closure-v2/gates.json is internally consistent:
    the seven C-02 gates are present, the overall verdict is closed only when
    every gate says PASS, and the recorded snapshot is
    G1 PARTIAL / G2 FAIL / G3..G7 PASS = 5 PASS / 1 PARTIAL / 1 FAIL;
  * every evidence file the table cites still matches its SHA-256 and byte size;
  * the dossier manifest's gate-table hash and file hashes are current;
  * the numbers quoted in the v2 table are the numbers recomputed from the
    primary receipts (scene node, exact timing, sim optimization, readback-free,
    zero-copy parity, release 60 Hz, pipelined throughput) and, where a gate
    uses v1 evidence (G5/G6/G7), from the v1 100k runtime receipt;
  * the pipelined repeats are 1 PASS / 3 FAIL, the serial G4r-comparable 24-step
    frame wall fails in all four repeats, and repeat A's earlier-revision
    synchronous gate field was computed over the diluted 120-step window;
  * the source anchors quoted in the table are still present in the working tree.

Verdict logic is fail-closed: a non-PASS gate forces closed=false. A PASS for
G2 with only 1/4 pipelined repeats passing is rejected.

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
GATE_DOC = "docs/design/continuum-c02-closure-v2/gates.json"
MANIFEST_DOC = "docs/design/continuum-c02-closure-v2/manifest.json"
V1_GATE_DOC = "docs/design/continuum-c02-closure-v1/gates.json"
D = "docs/design/"
GATE_IDS = ["G1", "G2", "G3", "G4", "G5", "G6", "G7"]
VERDICTS = {"PASS", "PARTIAL", "FAIL", "NOT_MEASURED"}
BUDGET_MS = 16.666668
P95_LIMIT_MS = 2.0
EXPECTED_VERDICTS = {
    "G1": "PARTIAL",
    "G2": "FAIL",
    "G3": "PASS",
    "G4": "PASS",
    "G5": "PASS",
    "G6": "PASS",
    "G7": "PASS",
}
EXPECTED_COUNTS = {"PASS": 5, "PARTIAL": 1, "FAIL": 1, "NOT_MEASURED": 0}


class VerificationError(RuntimeError):
    pass


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise VerificationError(message)


def _eq(actual: Any, expected: Any, what: str) -> None:
    _check(actual == expected, f"{what}: {actual!r} != {expected!r}")


def _close(actual: float, expected: float, what: str, tol: float = 1e-6) -> None:
    _check(abs(actual - expected) <= tol, f"{what}: {actual!r} != {expected!r}")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text())


def _nearest_rank(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def _p95(values: list[float]) -> float:
    return _nearest_rank(values, 0.95)


def validate_overall(doc: dict) -> dict:
    """Verdict logic only: closed iff all seven gates are PASS."""
    gates = doc.get("gates")
    _check(isinstance(gates, list) and len(gates) == 7, "there must be exactly seven gates")
    _check([g.get("id") for g in gates] == GATE_IDS, "gate ids/order are not G1..G7")
    counts = {v: 0 for v in VERDICTS}
    for g in gates:
        _check(g.get("verdict") in VERDICTS, f"bad verdict on {g.get('id')}")
        counts[g["verdict"]] += 1
    overall = doc.get("overall", {})
    _eq(overall.get("verdict_counts"), counts, "overall.verdict_counts vs recomputed")
    should_close = counts["PASS"] == 7
    _eq(overall.get("closed"), should_close, "overall.closed vs gate verdicts")
    _check(
        bool(overall.get("closed")) == (overall.get("verdict") == "CLOSED"),
        "overall.verdict must be CLOSED exactly when overall.closed is true",
    )
    _check(
        overall.get("closure_claim") == overall.get("closed"),
        "overall.closure_claim must equal overall.closed",
    )
    return {
        "closed": bool(overall.get("closed")),
        "overall_verdict": overall.get("verdict"),
        "verdict_counts": counts,
    }


def validate_snapshot(doc: dict) -> None:
    """Enforce the recorded v2 verdict snapshot (G1 PARTIAL, G2 FAIL, G3..G7 PASS)."""
    gates = {g["id"]: g for g in doc["gates"]}
    _eq({gid: gates[gid]["verdict"] for gid in GATE_IDS}, EXPECTED_VERDICTS, "v2 gate verdicts")
    _eq(doc["overall"]["verdict_counts"], EXPECTED_COUNTS, "v2 verdict counts")
    _check(doc["overall"]["closed"] is False and doc["overall"]["verdict"] == "NOT_CLOSED",
           "v2 must be NOT_CLOSED")
    _check(doc["overall"]["closure_claim"] is False, "v2 makes no closure claim")


def verify(root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    doc = _load(root / GATE_DOC)
    _eq(doc.get("schema"), "foreplay.continuum.c02-closure-gates/v2", "gate-table schema")
    result = validate_overall(doc)
    gates = {g["id"]: g for g in doc["gates"]}
    validate_snapshot(doc)

    # ---- evidence hashes recorded in the gate table ----------------------------------
    for e in doc["evidence_files"]:
        p = root / e["path"]
        _check(p.exists(), f"evidence file missing: {e['path']}")
        _eq(p.stat().st_size, e["bytes"], f"evidence byte size changed: {e['path']}")
        _eq(_sha(p), e["sha256"], f"evidence sha256 changed: {e['path']}")

    # ---- dossier manifest (hashes of this dossier's README/gates/scripts) -------------
    manifest = _load(root / MANIFEST_DOC)
    _eq(manifest.get("schema"), "foreplay.continuum.c02-closure-manifest/v2", "manifest schema")
    _eq(manifest.get("verdict"), doc["overall"]["verdict"], "manifest verdict")
    _eq(manifest.get("verdict_counts"), doc["overall"]["verdict_counts"], "manifest verdict_counts")
    _eq(manifest.get("gate_table_sha256"), _sha(root / GATE_DOC), "manifest gate_table_sha256")
    for f in manifest.get("files", []):
        _eq(_sha(root / f["path"]), f["sha256"], f"dossier file hash stale: {f['path']}")
        _eq((root / f["path"]).stat().st_size, f["bytes"], f"dossier file size stale: {f['path']}")

    # ---- superseded v1 snapshot ------------------------------------------------------
    v1 = _load(root / V1_GATE_DOC)
    _eq(v1.get("schema"), "foreplay.continuum.c02-closure-gates/v1", "v1 gate-table schema")
    v1v = {g["id"]: g["verdict"] for g in v1["gates"]}
    _eq(
        v1v,
        {"G1": "PARTIAL", "G2": "PARTIAL", "G3": "PARTIAL", "G4": "PARTIAL",
         "G5": "PASS", "G6": "PASS", "G7": "PASS"},
        "v1 gate verdicts (superseded snapshot)",
    )
    sup = doc["supersedes"]
    _eq(sup["gate_table"], V1_GATE_DOC, "supersedes.gate_table")
    _eq(sup["v1_verdict_counts"], v1["overall"]["verdict_counts"], "supersedes v1 counts")
    _eq(
        sup["verdict_transition"],
        {gid: [v1v[gid], gates[gid]["verdict"]] for gid in GATE_IDS},
        "supersedes verdict transition",
    )

    # ---- source anchors -------------------------------------------------------------
    for a in doc["source_anchors"]:
        text = (root / a["path"]).read_text()
        _check(a["contains"] in text, f"source anchor missing in {a['path']}: {a['contains']!r}")

    # =============================================================================
    # G1 - production scene path (PARTIAL): scene node delivered, no windowed/editor
    # =============================================================================
    scene = _load(root / D / "continuum-scene-node-v1/receipt.json")
    _eq(scene["status"], "pass", "G1 scene-node receipt status")
    _eq((scene["checks_passed"], scene["checks_total"]), (11, 11), "G1 scene-node checks")
    _check(len(scene["checks"]) == 11 and all(c["pass"] for c in scene["checks"]), "G1 scene-node checks list")
    g1 = gates["G1"]["numbers"]
    _eq((scene["scene"]["bytes"], g1["scene_file_bytes"]), (851, 851), "G1 scene file bytes")
    _eq(scene["scene"]["sha256"], g1["scene_file_sha256"], "G1 scene file sha")
    _eq(
        _sha(root / D / "continuum-scene-node-v1" / scene["scene"]["file"]),
        g1["scene_file_sha256"],
        "G1 scene file on-disk sha",
    )
    _check(
        any(n.get("class") == "ContinuumEffect3D" and n.get("continuum_enabled") is True
            for n in scene["scene"]["nodes"]),
        "G1 scene has no enabled ContinuumEffect3D node",
    )
    _eq(scene["primary_scene_enabled_run"]["alive_step01"], 100000, "G1 scene alive step 1")
    _eq(scene["primary_scene_enabled_run"]["alive_step_last"], 47420, "G1 scene alive step 24")
    pd1 = scene["pixel_diff"]
    _eq((pd1["changed_pixels"], pd1["total_pixels"]), (19847, 36864), "G1 scene pixel delta")
    _close(pd1["changed_fraction"], g1["changed_fraction"], "G1 scene changed fraction")
    _eq(scene["parity_with_100k_attach_receipt"]["hdr_series_equal"], True, "G1 parity hdr")
    _eq(scene["parity_with_100k_attach_receipt"]["final_rgba8_equal"], True, "G1 parity rgba8")
    _eq(scene["parity_with_100k_attach_receipt"]["recorded_steps"], 24, "G1 parity steps")
    _eq(scene["parity_with_explicit_attach_twin"]["hdr_series_equal"], True, "G1 attach-twin hdr")
    _eq(scene["parity_with_explicit_attach_twin"]["rgba8_series_equal"], True, "G1 attach-twin rgba8")
    nc = " ".join(scene.get("not_claimed", [])).lower()
    _check("windowed" in nc and "editor" in nc, "G1 scene receipt no longer disclaims windowed/editor capture")
    _check(
        "windowed" in sup["note"].lower() or "windowed" in gates["G1"]["gaps"][0].lower(),
        "G1 gap must mention windowed/editor",
    )

    # =============================================================================
    # G2 - 100k particles 60 Hz (FAIL)
    # =============================================================================
    rel = _load(root / D / "continuum-c02-release-60hz-v1/receipt.json")
    _eq(rel["status"], "pass", "G2 release receipt status")
    _check(rel["release_build"] is True, "G2 release receipt is not a release build")
    _eq((rel["checks_passed"], rel["checks_total"]), (22, 22), "G2 release checks")
    _check(all(v["pass"] for v in rel["checks"].values()), "G2 release checks list")
    g2r = rel["gates"]["G2_frame_wall_60hz"]
    _eq(g2r["pass"], False, "G2 release gate pass")
    _eq(g2r["measured_p50_ms"], 10.173916, "G2 release frame wall p50")
    _eq(g2r["measured_p95_ms"], 67.296791, "G2 release frame wall p95")
    _eq(g2r["steady_p95_ms"], 30.357416, "G2 release steady frame wall p95")
    _eq(g2r["encode_wall_p95_ms_no_gpu_wait"], 11.807542, "G2 release encode p95")
    _eq(g2r["gpu_busy_union_p95_ms"], 8.353666, "G2 release gpu busy p95")
    _check(g2r["measured_p95_ms"] > BUDGET_MS, "G2 release frame wall no longer exceeds budget")
    _eq(rel["aggregates"]["frame_wall_ms"]["p50"], 10.173916, "G2 agg frame wall p50")
    _eq(rel["aggregates"]["frame_wall_ms"]["p95"], 67.296791, "G2 agg frame wall p95")
    _eq(rel["aggregates"]["steady"]["frame_wall_ms"]["p95"], 30.357416, "G2 agg steady p95")
    _eq(rel["aggregates"]["encode_wall_ms_no_gpu_wait"]["p95"], 11.807542, "G2 agg encode p95")
    _eq(rel["aggregates"]["gpu_busy_union_ms"]["p95"], 8.353666, "G2 agg gpu busy p95")
    _eq(
        [r["frame_wall_ms"]["p95"] for r in rel["aggregates"]["per_round"]],
        [18.743542, 67.296791, 19.454125],
        "G2 release per-round frame wall p95",
    )
    _eq(rel["gates"]["G3_particle_step_p95_lt_2ms"]["measured_p95_ms"], 1.782999, "G2 receipt G3 p95")
    _check(rel["gates"]["G3_particle_step_p95_lt_2ms"]["pass"] is True, "G2 receipt G3 pass")
    _eq(gates["G2"]["numbers"]["release_frame_wall_p95_ms"], 67.296791, "G2 table frame wall p95")
    _eq(gates["G2"]["numbers"]["release_frame_wall_p50_ms"], 10.173916, "G2 table frame wall p50")
    _eq(gates["G2"]["numbers"]["budget_ms"], BUDGET_MS, "G2 table budget")

    pipe_files = ["receipt-repeat-a.json", "receipt-repeat-b.json", "receipt-repeat-c.json", "receipt.json"]
    series_files = ["series-repeat-a.json", "series-repeat-b.json", "series-repeat-c.json", "series.json"]
    exp_pass = [True, False, False, False]
    exp_post = [11.848, 59.819542, 38.91075, 16.860875]
    exp_heavy = [12.304916, 41.2285, 17.636917, 43.887333]
    exp_all = [12.532292, 66.865458, 46.8125, 24.28975]
    exp_fps = [143.29460287332557, 56.83783201143724, 78.39737751364531, 100.8191912580496]
    exp_enc = [9.048333, 54.866916, 35.556125, 11.549667]
    exp_gpu = [6.395622, 7.56554, 7.38854, 5.262791]
    exp_ser24 = [31.282208, 31.712334, 23.064625, 45.185417]
    exp_ser_g3 = [1.455584, 1.388166, 1.519875, 1.457791]
    cc_pipe = doc["cross_cutting_findings"]["g2_pipelined_repeats"]
    _eq(cc_pipe["pass_count"], 1, "G2 pipelined pass count")
    _eq(cc_pipe["fail_count"], 3, "G2 pipelined fail count")
    pipes = []
    for i in range(4):
        pipe = _load(root / D / "continuum-c02-pipelined-throughput-v1" / pipe_files[i])
        pipes.append(pipe)
        series = _load(root / D / "continuum-c02-pipelined-throughput-v1" / series_files[i])
        _eq(pipe["status"], "pass", f"G2 pipelined {i} status")
        _check(pipe["release_build"] is True, f"G2 pipelined {i} release build")
        _eq((pipe["checks_passed"], pipe["checks_total"]), (24, 24), f"G2 pipelined {i} checks")
        _check(all(v["pass"] for v in pipe["checks"].values()), f"G2 pipelined {i} checks list")
        _check(
            pipe["checks"]["zero_per_frame_blocking_readback"]["pass"] is True,
            f"G2 pipelined {i} readback-free check",
        )
        gp = pipe["gates"]["G2_pipelined_steady_throughput"]
        _eq(gp["pass"], exp_pass[i], f"G2 pipelined {i} G2-P pass")
        _close(gp["inter_submission_post_seed_p95_ms"], exp_post[i], f"G2 pipelined {i} post-seed p95")
        _close(gp["min_round_steady_completion_fps"], exp_fps[i], f"G2 pipelined {i} min fps")
        _close(
            pipe["aggregates"]["encode_wall_post_seed_ms"]["p95"], exp_enc[i],
            f"G2 pipelined {i} encode p95",
        )
        _close(
            pipe["aggregates"]["gpu_busy_union_all_ms"]["p95"], exp_gpu[i],
            f"G2 pipelined {i} gpu busy p95",
        )
        frames = series["frames"]
        heavy = [f["since_prev_submit_ms"] for f in frames
                 if 4 <= f["step"] <= 24 and f["since_prev_submit_ms"] is not None]
        post = [f["since_prev_submit_ms"] for f in frames
                if 3 <= f["step"] <= 120 and f["since_prev_submit_ms"] is not None]
        allx = [f["since_prev_submit_ms"] for f in frames
                if 2 <= f["step"] <= 120 and f["since_prev_submit_ms"] is not None]
        _close(_p95(heavy), exp_heavy[i], f"G2 pipelined {i} heavy p95 (series)")
        _close(_p95(post), exp_post[i], f"G2 pipelined {i} post-seed p95 (series)")
        _close(_p95(allx), exp_all[i], f"G2 pipelined {i} all-frames p95 (series)")
        sc = series["serial_control_frames"]
        ser24 = [x["frame_wall_ms"] for x in sc if 1 <= x["step"] <= 24]
        serg3 = [x["particle_step_ms"] for x in sc if 1 <= x["step"] <= 120]
        _close(_p95(ser24), exp_ser24[i], f"G2 pipelined {i} serial 24-step frame wall p95")
        _close(_p95(serg3), exp_ser_g3[i], f"G2 pipelined {i} serial G3 p95")
        _check(exp_ser24[i] > BUDGET_MS, f"G2 pipelined {i} serial frame wall inside budget")
        _check(exp_ser_g3[i] < P95_LIMIT_MS, f"G2 pipelined {i} serial G3 not under 2 ms")
        row = cc_pipe["repeats"][i]
        _eq(row["g2_p_pass"], exp_pass[i], f"G2 table repeat {i} pass")
        _close(row["post_seed_p95_ms"], exp_post[i], f"G2 table repeat {i} post-seed p95")
        _close(row["heavy_4_to_24_p95_ms"], exp_heavy[i], f"G2 table repeat {i} heavy p95")
        _close(row["serial_24_step_frame_wall_p95_ms"], exp_ser24[i], f"G2 table repeat {i} serial p95")
        _close(row["serial_control_particle_step_p95_ms"], exp_ser_g3[i], f"G2 table repeat {i} serial G3")
    _eq(sum(1 for p in exp_pass if p), 1, "G2 one of four repeats pass")

    # Repeat A's earlier-revision synchronous gate field is stale (120-step diluted window).
    pa = _load(root / D / "continuum-c02-pipelined-throughput-v1/receipt-repeat-a.json")
    sync_a = pa["gates"]["G2_synchronous_per_frame_wait_definition"]
    _eq(sync_a["pass"], True, "G2 repeat A stale sync gate field")
    _eq(sync_a["serial_control_frame_wall_p95_ms"], 11.677333, "G2 repeat A stale sync field p95")
    _eq(pa["serial_control"]["frame_wall_ms"]["n"], 120, "G2 repeat A stale sync field window")
    stale = cc_pipe["repeat_a_stale_sync_gate"]
    _eq(stale["receipt_field_pass"], True, "G2 repeat A stale-sync note field")
    _eq(stale["receipt_field_serial_control_frame_wall_p95_ms"], 11.677333, "G2 repeat A stale-sync note p95")
    _close(stale["receipt_field_n"], 120, "G2 repeat A stale-sync note n")

    # =============================================================================
    # G3 - p95 GPU sim < 2 ms (PASS, exact-production particle_step after G4o)
    # =============================================================================
    sim = _load(root / D / "continuum-c02-sim-optimization-v1/receipt.json")
    exact = _load(root / D / "continuum-c02-exact-timing-v1/receipt.json")
    _eq(sim["status"], "pass", "G3 sim-opt receipt status")
    chk = sim["checks"]
    _check(chk["all_pass"] is True and chk["passed"] == 20 and chk["total"] == 20, "G3 sim-opt checks")
    ag = sim["aggregate"]
    _eq(ag["particle_step_busy_ms"]["p50"], 1.40671, "G3 particle_step p50")
    _eq(ag["particle_step_busy_ms"]["p95"], 1.596292, "G3 particle_step p95")
    _eq(ag["particle_step_busy_ms"]["max"], 4.844416, "G3 particle_step max")
    _eq(ag["particle_step_busy_ms"]["n"], 72, "G3 particle_step n")
    _eq(ag["particle_step_busy_ms_steady"]["p95"], 1.485874, "G3 particle_step steady p95")
    _eq(ag["alive"]["first"], 100000, "G3 alive first")
    _eq(ag["alive"]["last"], 47420, "G3 alive last")
    _eq(ag["particle_step_plus_surface_overlay_busy_ms"]["p95"], 8.995916, "G3 sim+draw p95")
    _eq(ag["headline"]["surface_overlay_busy_ms"]["p95"], 7.503749, "G3 surface_overlay p95")
    _eq(ag["total_gpu_busy_union_ms"]["p95"], 10.199417, "G3 total busy p95")
    ge = sim["gate_evaluation"]["G3_p95_gpu_sim_lt_2ms"]
    _eq(ge["verdict"], "PASS", "G3 gate verdict")
    _eq(ge["pass"], True, "G3 gate pass")
    _eq(ge["p95_ms"], 1.596292, "G3 gate p95")
    _eq(ge["alternative_including_particle_draw"]["pass"], False, "G3 alt gate pass")
    _eq(ge["alternative_including_particle_draw"]["p95_ms"], 8.995916, "G3 alt gate p95")
    _check(1.596292 < P95_LIMIT_MS, "G3 p95 no longer under 2 ms")
    _eq(sim["gate_evaluation"]["G2_100k_60hz"]["pass"], False, "G3 sim-opt receipt still fails G2")
    _eq(exact["checks"]["all_pass"], True, "G3 exact-timing checks")
    _eq(exact["gate_evaluation"]["G3_p95_gpu_sim_lt_2ms"]["p95_ms"], 3.591958, "G3 before p95")
    _eq(exact["gate_evaluation"]["G3_p95_gpu_sim_lt_2ms"]["pass"], False, "G3 before pass")

    # =============================================================================
    # G4 - zero map/readback per frame (PASS, shared-content zero-copy scope)
    # =============================================================================
    rb = _load(root / D / "continuum-c02-readback-free-v1/receipt.json")
    parity = _load(root / D / "continuum-c02-zero-copy-parity-v1/receipt.json")
    _eq(rb["status"], "pass", "G4 readback-free status")
    _check(len(rb["checks"]) == 20 and all(c["pass"] for c in rb["checks"]), "G4 readback-free checks")
    rf = rb["readback_free"]
    _eq(rf["timed_frames"], 29, "G4 timed zero-copy frames")
    _eq(rf["timed_frame_map_batches_total"], 0, "G4 timed map batches")
    _eq(rf["timed_frame_mapped_buffers_total"], 0, "G4 timed mapped buffers")
    _eq(len(rf["per_step_timed_frame_map_batches"]), 24, "G4 per-step map list")
    _check(all(v == 0 for v in rf["per_step_timed_frame_map_batches"]), "G4 per-step map batches nonzero")
    _eq(rf["output_cpu_vectors_empty_every_frame"], True, "G4 output vectors empty")
    vf = rf["verification"]
    _eq((vf["bridge_readbacks"], vf["compaction_readbacks"]), (4, 2), "G4 verification readbacks")
    _eq((vf["verification_map_batches_total"], vf["verification_mapped_buffers_total"]), (6, 12), "G4 verification maps")
    _eq(vf["outside_timed_window"], True, "G4 verification outside timed window")
    _eq(rb["final_compaction_metrics"]["compaction_readbacks"], 2, "G4 final compaction readbacks")
    rows_rb = rb["step_rows"]
    _eq(len(rows_rb), 24, "G4 step rows")
    _eq(sum(r["blocking_map_batches_during_frame"] for r in rows_rb), 0, "G4 step-row map batches")
    _eq(sum(r["compaction_metrics_delta"].get("compaction_readbacks", 0) for r in rows_rb), 0, "G4 step-row compaction readbacks")
    _check(all(all(v == 0 for v in r["zero_copy_output_cpu_vec_lens"].values()) for r in rows_rb),
           "G4 step-row output vectors not empty")

    _eq(parity["status"], "pass", "G4 parity status")
    _eq((parity["passed"], parity["checks_total"], parity["failed"]), (17, 17, 0), "G4 parity checks")
    _check(all(c["pass"] for c in parity["checks"]), "G4 parity checks list")
    zshared = parity["comparisons"]["zero_copy_shared_vs_blocking_shared"]
    _eq(zshared["all_frames_bitwise_equal"], True, "G4 shared parity all frames")
    _eq(zshared["frames_compared"], 29, "G4 shared parity frames")
    _eq(zshared["changed_pixels_max"], 0, "G4 shared parity changed pixels max")
    _eq(zshared["hdr_f16_all_frames_equal"], True, "G4 shared parity HDR f16")
    _eq(zshared["capture_step"]["changed_pixels"], 0, "G4 shared parity capture pixels")
    zdefault = parity["comparisons"]["zero_copy_default_vs_blocking_default"]
    _eq(zdefault["capture_step"]["changed_pixels"], 9275, "G4 default gap changed pixels")
    _eq(zdefault["capture_step"]["total_pixels"], 36864, "G4 default gap total pixels")
    _eq(zdefault["capture_step"]["changed_percent"], 25.160047743055557, "G4 default gap percent")
    _eq(zdefault["capture_step"]["mean_abs_channel_delta"], 3.2612711588541665, "G4 default gap mean")
    _eq(zdefault["capture_step"]["max_abs_channel_delta"], 57, "G4 default gap max")
    _eq(parity["comparisons"]["zero_copy_default_vs_zero_copy_shared"]["all_frames_bitwise_equal"], True,
        "G4 zero-copy invariant to blocking-only flags")
    _eq(rel["checks"]["zero_per_frame_blocking_readback"]["pass"], True, "G4 release zero readback check")
    _eq(doc["cross_cutting_findings"]["g4_scope"]["shared_zero_copy_vs_blocking_changed_pixels"], 0,
        "G4 scope shared changed pixels")
    _eq(doc["cross_cutting_findings"]["g4_scope"]["default_gap_changed_pixels"], 9275, "G4 scope default gap")

    # =============================================================================
    # G5 - zero per-frame pipeline/buffer creation (PASS, v1 + new evidence)
    # =============================================================================
    rr = _load(root / D / "continuum-100k-runtime-v1/receipt.json")
    _eq(rr["status"], "pass", "G5 v1 100k runtime status")
    _check(len(rr["checks"]) == 19 and all(c["pass"] for c in rr["checks"]), "G5 v1 checks")
    vrows = rr["step_rows"]
    _eq(len(vrows), 24, "G5 v1 step rows")
    for field in ("buffers_created", "textures_created", "bind_groups_created", "buffer_bytes_allocated"):
        _eq(sum(r["gpu_alloc_delta"][field] for r in vrows[1:]), 0, f"G5 v1 post-seed {field}")
        _eq(sum(r["gpu_alloc_delta"].get(field, 0) for r in rows_rb[1:]), 0, f"G5 readback post-seed {field}")
    _eq(len({tuple(r["pipeline_counts"].values()) for r in vrows}), 1, "G5 v1 pipeline counts constant")
    _eq(vrows[0]["pipeline_counts"], gates["G5"]["numbers"]["pipeline_counts"], "G5 pipeline counts")
    _eq(len({tuple(r["pipeline_counts"].values()) for r in rows_rb}), 1, "G5 readback pipeline counts constant")
    _eq(rows_rb[0]["gpu_alloc_delta"]["buffers_created"], 16, "G5 readback seed buffers")
    _eq(rows_rb[0]["gpu_alloc_delta"]["buffer_bytes_allocated"], 197613200, "G5 readback seed bytes")
    _eq(rows_rb[0]["gpu_alloc_delta"]["bind_groups_created"], 4, "G5 readback seed bind groups")
    _eq(rows_rb[0]["gpu_alloc_delta"].get("textures_created", 0), 0, "G5 readback seed textures")
    _eq(gates["G5"]["numbers"]["v1_post_seed_frames"], 23, "G5 v1 post-seed frames")
    _eq(gates["G5"]["numbers"]["readback_post_seed_frames"], 23, "G5 readback post-seed frames")

    # =============================================================================
    # G6 - visible pixels (PASS)
    # =============================================================================
    _eq((rr["pixel_diff"]["changed_pixels"], rr["pixel_diff"]["total_pixels"]), (19842, 36864), "G6 v1 pixels")
    _eq(rr["pixel_diff"]["mean_abs_channel_delta"], 0.8686897347332914, "G6 v1 mean delta")
    _eq(rr["pixel_diff"]["max_abs_channel_delta"], 13.32875, "G6 v1 max delta")
    _eq((rb["pixel_diff"]["changed_pixels"], rb["pixel_diff"]["total_pixels"]), (19612, 36864), "G6 readback pixels")
    _eq(rb["pixel_diff"]["mean_abs_channel_delta"], 39.933865017361114, "G6 readback mean delta")
    _eq(rb["pixel_diff"]["max_abs_channel_delta"], 147, "G6 readback max delta")
    _eq((pd1["changed_pixels"], pd1["total_pixels"]), (19847, 36864), "G6 scene pixels")
    _eq(pd1["mean_abs_channel_delta"], 0.8698866410439778, "G6 scene mean delta")
    _eq(pd1["on_peak_channel"], 13.34375, "G6 scene on peak")
    _eq(pd1["off_peak_channel"], 1.0, "G6 scene off peak")
    _eq(len({row["hdr_sha256"] for row in vrows}), 24, "G6 24 distinct HDR hashes")
    _check(all(row["particles_output_present"] for row in vrows), "G6 an on frame has no particles_output")
    _check(all(row["draw_calls"] == 4 for row in vrows), "G6 expected 4 draw calls on every on frame")

    # =============================================================================
    # G7 - no fallback counted as pass (PASS)
    # =============================================================================
    _check(rr["hardware_accelerated"] is True, "G7 v1 runtime not hardware accelerated")
    _eq(rr["adapter_info"]["name"], "Apple M5", "G7 v1 adapter")
    _eq(rr["adapter_info"]["backend"], "Metal", "G7 v1 backend")
    _eq(rr["adapter_info"]["device_type"], "IntegratedGpu", "G7 v1 device type")
    _check(scene["hardware_accelerated"] is True and "Apple M5" in scene["adapter"] and "Metal" in scene["adapter"],
           "G7 scene-node adapter")
    _check(rb["hardware_accelerated"] is True and "Apple M5" in rb["adapter"] and "Metal" in rb["adapter"],
           "G7 readback-free adapter")
    _check(sim["hardware_accelerated"] is True and sim["adapter_info"]["name"] == "Apple M5"
           and sim["adapter_info"]["backend"] == "Metal", "G7 sim-opt adapter")
    _check(parity["hardware_accelerated"] is True and "Apple M5" in parity["adapter"]
           and "Metal" in parity["adapter"], "G7 parity adapter")
    _check(rel["host"]["hardware_accelerated"] is True and rel["host"]["adapter_info"]["name"] == "Apple M5"
           and rel["host"]["adapter_info"]["backend"] == "Metal", "G7 release adapter")
    for i, p in enumerate(pipes):
        _check(p["host"]["hardware_accelerated"] is True and "Apple M5" in p["host"]["adapter"],
               f"G7 pipelined {i} adapter")
    _eq(gates["G7"]["numbers"]["adapter"], "Apple M5", "G7 table adapter")
    _eq(gates["G7"]["numbers"]["backend"], "Metal", "G7 table backend")
    _eq(gates["G7"]["numbers"]["on_frames_draw_calls"], 4, "G7 table draw calls")

    result["gate_table"] = GATE_DOC
    result["gates"] = {g["id"]: {"gate": g["gate"], "verdict": g["verdict"]} for g in doc["gates"]}
    result["g3_particle_step_p95_ms"] = 1.596292
    result["g2_release_frame_wall_p95_ms"] = 67.296791
    result["g2_pipelined_pass_count"] = 1
    result["g4_shared_changed_pixels"] = 0
    result["g6_scene_changed_pixels"] = 19847
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", action="store_true", help="print the verification summary as JSON")
    args = parser.parse_args(argv)
    try:
        result = verify(args.root)
    except VerificationError as exc:
        print(f"C-02 v2 gate verification FAILED: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print("C-02 v2 gate-table verification OK (read-only, no GPU run)")
        print(f"overall: {result['overall_verdict']}  closed={result['closed']}  counts={result['verdict_counts']}")
        for gid in GATE_IDS:
            g = result["gates"][gid]
            print(f"  {gid} {g['verdict']:<8} {g['gate']}")
        print(f"  G2 release frame-wall p95={result['g2_release_frame_wall_p95_ms']} ms; "
              f"G2 pipelined pass={result['g2_pipelined_pass_count']}/4")
        print(f"  G3 particle_step p95={result['g3_particle_step_p95_ms']} ms; "
              f"G4 shared changed px={result['g4_shared_changed_pixels']}; "
              f"G6 scene changed px={result['g6_scene_changed_pixels']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
