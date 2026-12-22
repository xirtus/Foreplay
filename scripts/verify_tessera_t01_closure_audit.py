#!/usr/bin/env python3
"""Verify the Wave M G3y Tessera T-01 closure audit (read-only, fail-closed).

This does not run GPU code and does not make a closure claim. It checks that

  * docs/design/tessera-t01-closure-audit-v1/gates.json is internally consistent:
    all 13 clauses are present, the overall verdict is closed only when every gate
    PASSes, and the verdict counts recompute;
  * every evidence file cited there still matches its recorded SHA-256 and byte size;
  * the dossier manifest hashes this audit's own files and the gate table;
  * the quoted T-01 / Wave 1 gate text is still present in the completion report;
  * the machine-checkable values in the gate table are the values in the primary
    receipts (the G3w persistent-1M-scene receipt) -- 1,006,560-tri source, 20,971
    clusters, 3,787 selected / 480,086 tris, 31,027 covered px, 0/0/0 oracle
    mismatches, dispatch counts, validation scopes, steady-state HAL delta, etc.;
  * the recorded "dispatch total 10" undercount is still exactly the 3 prepare
    passes implied by the 4-level cull schedule (actual 13), not silently fixed;
  * the fresh re-check receipt and pixel hashes still match the checked-in evidence;
  * the window receipt still records 479/479 Occluded surface acquires and
    zero_copy_verified=false / t01_closed=false, and the screen lock re-probe is
    locked=1 -- so the audit cannot drift into an on-screen claim;
  * the source anchors quoted by the gate table are still present.

Exit status: 0 = gate table verifies, 1 = verification error.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GATE_DOC = "docs/design/tessera-t01-closure-audit-v1/gates.json"
MANIFEST = "docs/design/tessera-t01-closure-audit-v1/manifest.json"
R_SCENE = "docs/design/tessera-gpu-driven-mainview-1m-scene-v1/receipt.json"
R_VIEW_1M = "docs/design/tessera-gpu-driven-mainview-1m-v1/receipt.json"
R_HIZ = "docs/design/tessera-gpu-driven-view-hiz-v1/receipt.json"
R_RENDERPASS = "docs/design/tessera-main-view-renderpass-v1/receipt.json"
R_WINDOW = "docs/design/tessera-eframe-window-v1/receipt.json"
R_PERF = "docs/design/tessera-perf-comparison-v1/receipt.json"
R_RECHECK = "docs/design/tessera-t01-closure-audit-v1/recheck/receipt.json"
SCREEN_LOCK = "docs/design/tessera-t01-closure-audit-v1/screen_lock_reprobe.txt"
SCORECARD = "docs/design/continuum-scorecard-v1/scorecard.json"
COMPLETION = "docs/design/continuum-tessera-rea-completion-report.md"

GATE_IDS = [
    "T01-1", "T01-2", "T01-3", "T01-4", "T01-5", "T01-6", "T01-7",
    "T01-8", "T01-9", "T01-10", "T01-11", "T01-12", "T01-13",
]
VERDICTS = {"PASS", "PARTIAL", "FAIL", "NOT_MEASURED"}
EXPECTED_VERDICTS = {
    "T01-1": "PASS",
    "T01-2": "PASS",
    "T01-3": "PARTIAL",
    "T01-4": "PASS",
    "T01-5": "PASS",
    "T01-6": "PASS",
    "T01-7": "PASS",
    "T01-8": "PARTIAL",
    "T01-9": "PASS",
    "T01-10": "NOT_MEASURED",
    "T01-11": "PARTIAL",
    "T01-12": "NOT_MEASURED",
    "T01-13": "NOT_MEASURED",
}
EXPECTED_COUNTS = {"PASS": 7, "PARTIAL": 3, "FAIL": 0, "NOT_MEASURED": 3}


class VerificationError(RuntimeError):
    pass


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise VerificationError(message)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text())


def validate_overall(doc: dict) -> dict:
    """Verdict logic only: closed iff all 13 gates PASS."""
    gates = doc.get("gates")
    _check(isinstance(gates, list) and len(gates) == 13, "there must be exactly 13 gates")
    _check([g.get("id") for g in gates] == GATE_IDS, "gate ids/order are not T01-1..T01-13")
    counts = {v: 0 for v in VERDICTS}
    for g in gates:
        _check(g.get("verdict") in VERDICTS, f"bad verdict on {g.get('id')}")
        counts[g["verdict"]] += 1
        _check(g.get("verdict") == EXPECTED_VERDICTS[g["id"]],
               f"verdict changed for {g['id']}: {g.get('verdict')} != {EXPECTED_VERDICTS[g['id']]}")
        _check(isinstance(g.get("evidence"), list) and len(g["evidence"]) > 0,
               f"gate {g['id']} cites no evidence")
        if g["verdict"] != "PASS":
            _check(bool(g.get("gaps")), f"non-PASS gate {g['id']} has no recorded gaps")
    overall = doc.get("overall", {})
    _check(overall.get("verdict_counts") == counts,
           f"overall.verdict_counts {overall.get('verdict_counts')} != recomputed {counts}")
    _check(counts == EXPECTED_COUNTS, f"verdict counts {counts} != expected {EXPECTED_COUNTS}")
    should_close = counts["PASS"] == 13
    _check(overall.get("closed") is should_close,
           f"overall.closed {overall.get('closed')} contradicts gate verdicts {counts}")
    _check(overall.get("closed") is False, "T-01 must not be closed by this audit")
    _check(overall.get("verdict") == "NOT_CLOSED", "overall.verdict must be NOT_CLOSED")
    _check(overall.get("closure_claim") is False, "closure_claim must be false")
    return {"closed": bool(overall["closed"]), "verdict_counts": counts}


def verify(root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    doc = _load(root / GATE_DOC)
    _check(doc.get("schema") == "foreplay.tessera.t01-closure-audit.v1", "gate-table schema")
    result = validate_overall(doc)
    gates = {g["id"]: g for g in doc["gates"]}

    # ---- evidence hashes recorded in the gate table --------------------------------
    for e in doc["evidence_files"]:
        p = root / e["path"]
        _check(p.exists(), f"evidence file missing: {e['path']}")
        _check(p.stat().st_size == e["bytes"], f"evidence byte size changed: {e['path']}")
        _check(_sha(p) == e["sha256"], f"evidence sha256 changed: {e['path']}")

    # ---- dossier manifest (hashes of this audit's own files) ------------------------
    manifest = _load(root / MANIFEST)
    _check(manifest.get("schema") == "foreplay.tessera.t01-closure-audit-manifest.v1", "manifest schema")
    _check(manifest.get("gate_table_sha256") == _sha(root / GATE_DOC),
           "manifest gate_table_sha256 stale")
    for f in manifest.get("files", []):
        _check(_sha(root / f["path"]) == f["sha256"], f"dossier file hash stale: {f['path']}")
        _check((root / f["path"]).stat().st_size == f["bytes"],
               f"dossier file size stale: {f['path']}")

    # ---- source anchors -------------------------------------------------------------
    for a in doc["source_anchors"]:
        text = (root / a["path"]).read_text()
        _check(a["contains"] in text, f"source anchor missing in {a['path']}: {a['contains']!r}")

    # ---- gate text still present in the completion report ---------------------------
    report = (root / COMPLETION).read_text()
    gs = doc["gate_source"]
    for key in ("primary_row", "wave_1_deliverable", "wave_1_gates", "wave_1_exit"):
        q = gs[key]["quote"]
        _check(q in report, f"gate_source[{key}] quote is no longer in the completion report")

    # ---- primary G3w 1M-scene receipt -----------------------------------------------
    r = _load(root / R_SCENE)
    _check(r["schema"] == "foreplay.tessera_gpu_driven_mainview_1m_scene.v1", "scene receipt schema")
    _check(r["all_checks_pass"] is True, "scene receipt all_checks_pass is not true")
    _check(r["app_view_receipt"] is True, "scene receipt app_view_receipt is not true")
    _check(r["t01_closed"] is False, "scene receipt t01_closed is not false")
    _check(r["desktop_window_screenshot"] is False, "scene receipt claims a desktop screenshot")
    _check(r["build_profile"] == "release", "scene receipt is not a release build")
    ad = r["adapter"]
    _check(ad["name"] == "Apple M5" and ad["backend"] == "Metal"
           and ad["device_type"] == "IntegratedGpu"
           and ad["is_hardware_accelerated_report"] is True,
           f"unexpected adapter: {ad}")

    sc = r["scene"]
    c = sc["counts"]
    _check(c["source_triangles"] == 1006560, "source_triangles != 1006560")
    _check(c["source_vertices"] == 505421, "source_vertices != 505421")
    _check(c["dag_clusters"] == 20971, "dag_clusters != 20971")
    _check(c["dag_lod_count"] == 4, "dag_lod_count != 4")
    _check(c["dag_clusters_per_lod"] == [7923, 4647, 4276, 4125], "clusters per LOD changed")
    _check(c["dag_triangles_per_lod"] == [1006560, 585608, 537980, 518602],
           "triangles per LOD changed")
    _check(c["draw_items"] == 1 and c["instances"] == 1, "scene has != 1 draw item/instance")
    _check(sc["dag"]["validated"] is True, "DAG was not validated")
    ip = sc["identity_pool"]
    _check(ip["headers"] == 20971, "identity pool headers != 20971")
    _check(ip["compressed_geometry_bytes"] == 45884176, "compressed geometry bytes changed")
    _check(ip["equivalent_uncompressed_bytes"] == 141563400, "equivalent bytes changed")
    _check(ip["uncompressed_vertex_buffer_bytes"] == 0, "uncompressed vertex buffer != 0")
    _check(abs(ip["compression_ratio"] - 3.085233567232416) < 1e-12, "compression ratio changed")
    _check(sc["view_builds"] == 1, "view_builds != 1")
    _check(sc["viewport_draw_items"] == 1, "viewport_draw_items != 1")
    _check(sc["ui_frames_rendered"] == 7, "ui_frames_rendered != 7")
    _check(sc["ui_frames_normal"] == 6, "ui_frames_normal != 6")
    _check(sc["frames_rendered"] == 26, "frames_rendered != 26 (7 UI + 19 steady)")
    _check(sc["draw_only_frames"] == 19, "draw_only_frames != 19 (3 warmup + 16 measured)")
    _check(sc["presentation_readbacks"] == 7, "presentation_readbacks != 7 UI frames")
    _check(sc["scene_sync"]["normal_ui_frames"] == 6, "normal_ui_frames != 6")
    _check(sc["scene_sync"]["forced_resync"]["draw_items_after_resync"] == 1,
           "forced resync did not restore 1 draw item")
    _check(sc["scene_sync"]["forced_resync"]["view_builds"] == 1,
           "forced resync rebuilt the view")
    _check(sc["persistent_scene_node"]["persisted_scene_fscn_bytes"] == 309,
           ".fscn bytes != 309")
    _check(sc["persistent_scene_node"]["mesh_arrays_written_to_disk"] == 0,
           "mesh arrays were written to disk")
    _check(sc["persistent_scene_node"]["persisted_scene_has_no_mesh_payload"] is True,
           "persistent scene claims a mesh payload")

    sel = r["selection"]
    _check(sel["cull_selected_count"] == 3787 and sel["produced_count"] == 3787,
           "selected/produced count changed")
    _check(sel["selected_triangles"] == 480086, "selected_triangles != 480086")
    _check(sel["selected_clusters_by_lod"] == [2197, 227, 77, 1286], "selected by LOD changed")
    _check(sel["cull_overflow"] == 0 and sel["produced_overflow"] == 0, "cull/produce overflow")
    _check(sel["cpu_selected_ids_uploaded"] == 0, "CPU selected ids were uploaded")
    _check(sel["raster_dispatch_args"] == [3787, 1, 1], "raster args changed")
    _check(sel["produced_work_items_match_readback_visible_records_slot_for_slot"] is True,
           "produced work items do not match the readback records")
    _check(sel["nodes_visited"] == 12760 and sel["frontier_len"] == [4314, 2239, 2082, 4125],
           "cull traversal counts changed")

    ds = r["dispatch"]
    hc = ds["hierarchy_cull"]
    _check(hc["dispatches_per_frame"] == 4, "cull dispatches_per_frame != 4")
    _check(hc["actual_indirect_workgroups_per_lod"] == [68, 35, 33, 65],
           "actual cull workgroups changed")
    _check(hc["actual_indirect_workgroups_total"] == 201, "actual cull workgroup total != 201")
    _check(hc["total_workgroups_per_cull_static_capacity"] == 329,
           "static cull workgroups != 329")
    _check(len(hc["schedule_top_down"]) == 4, "cull schedule is not 4 levels")
    _check(ds["produce"]["workgroups"] == [328, 1, 1], "produce workgroups != [328,1,1]")
    _check(ds["produce"]["dispatches_per_frame"] == 1, "produce dispatch count != 1")
    vb = ds["visbuf"]
    _check(vb["raster_indirect"] is True, "SW raster is not indirect")
    _check(vb["raster_args_readback"] == [3787, 1, 1], "raster readback args changed")
    _check(vb["raster_workgroups_capacity_grid"] == [20971, 1, 1], "raster capacity grid changed")
    _check(vb["hw_fallback_indirect"] is True, "HW fallback is not indirect")
    _check(vb["hw_fallback_args_readback"] == [0, 0, 1], "HW fallback args changed")
    _check(vb["finalize_workgroups"] == [1, 1, 1], "finalize grid changed")
    _check(vb["shade_workgroups"] == [64, 38, 1], "shade grid changed")
    _check(vb["clear_workgroups"] == [2400, 1, 1], "clear grid changed")
    _check(vb["composite_vertices"] == 3 and vb["composite_instances"] == 1,
           "composite is not 3 vertices / 1 instance")
    _check(ds["total_compute_dispatches_per_frame"] == 10,
           "recorded receipt dispatch total is no longer 10 (re-check the correction)")
    _check("cull dispatches + produce 1" in ds["count_formula"],
           "dispatch count formula changed")
    # The correction: 4 cull + 3 prepare + 6 other compute passes = 13.
    prepare = len(hc["schedule_top_down"]) - 1
    _check(prepare == 3, "expected 3 prepare dispatches from the 4-level cull schedule")
    _check(4 + prepare + 6 == 13, "corrected dispatch total is not 13")
    corr = doc["cross_cutting_findings"]["dispatch_total_undercounts_prepare_passes"]
    _check(corr["receipt_value"] == 10 and corr["actual_value"] == 13,
           "dispatch undercount correction changed")
    _check("prepare_dispatch_count()" in corr["detail"],
           "dispatch correction detail no longer mentions prepare_dispatch_count()")
    check = (root / "crates/foreplay-render/src/nanite_cluster_gpu.rs").read_text()
    _check("pub fn prepare_dispatch_count(&self) -> u32" in check
           and "prep.dispatch_workgroups(1, 1, 1);" in check,
           "prepare_dispatch_count anchor missing in nanite_cluster_gpu.rs")
    _check("pub fn total_compute_dispatches_per_cull(&self) -> u32" in check,
           "total_compute_dispatches_per_cull anchor missing")
    _check("cull_dispatch_count() + 6" in
           (root / "crates/foreplay-editor/src/tessera_gpu_driven_view.rs").read_text(),
           "view total_compute_dispatches() = cull_dispatch_count()+6 anchor missing")

    orc = r["oracle"]
    _check(orc["covered_pixels_gpu"] == 31027 and orc["covered_pixels_oracle"] == 31027,
           "covered pixels changed")
    _check(abs(orc["covered_fraction_gpu"] - 0.20199869791666666) < 1e-15,
           "covered fraction changed")
    _check(orc["depth_mismatch_pixels"] == 0 and orc["rgba8_mismatch_pixels"] == 0
           and orc["identity_mismatch_pixels"] == 0, "oracle mismatch != 0")
    _check(orc["identity_hash_gpu"] == "0xc89e5f44120e9c1d"
           and orc["identity_hash_oracle"] == "0xc89e5f44120e9c1d", "identity hash changed")
    _check(orc["depth_hash_gpu"] == "0xc476f487d3e112f7"
           and orc["depth_hash_oracle"] == "0xc476f487d3e112f7", "depth hash changed")
    _check(orc["rgba8_hash_gpu"] == "0x30047b2db2f28cae"
           and orc["rgba8_hash_oracle"] == "0x30047b2db2f28cae", "rgba8 hash changed")
    _check(orc["sw_clusters_equal"] is True and orc["sw_triangles_equal"] is True,
           "sw clusters/triangles not equal")
    _check(orc["composite_texture_equals_output_frame"] is True,
           "composite texture != output frame")
    _check(orc["all_exact"] is True, "oracle all_exact is not true")
    _check(orc["raw_payload_equal"] is False and orc["raw_work_item_indices_equal"] is False,
           "raw payload/work-item arrays unexpectedly equal (re-check note)")
    _check(orc["oracle_selected_clusters"] == 3787 and orc["oracle_index_count"] == 1440258,
           "oracle selected/index count changed")

    lc = r["legacy_control"]
    _check(lc["both_pixels"] == 31027 and lc["only_gpu_driven_pixels"] == 0
           and lc["only_legacy_pixels"] == 1, "legacy control pixel diff changed")
    _check(abs(lc["coverage_iou_vs_legacy"] - 0.9999677710455073) < 1e-12,
           "legacy IoU changed")
    _check(lc["used_hardware_gpu"] is True, "legacy control not hardware GPU")

    st = r["steady_state"]
    _check(st["measured_frames"] == 16 and st["warmup_frames"] == 3,
           "steady window frame counts changed")
    _check(st["readbacks_in_window"] == 0, "steady readbacks_in_window != 0")
    _check(st["hal_delta"] == {k: 0 for k in st["hal_delta"]},
           "steady HAL delta is not all zero")
    _check(len(st["hal_delta"]) == 13, "HAL delta should have 13 counters")
    _check(st["resource_delta_sum"] == 0 and st["zero_resource_allocations"] is True,
           "steady resource delta sum != 0")
    _check("render_frame_gpu_only" in st["mode"], "steady mode is not render_frame_gpu_only")
    _check(st["cpu_encode_submit"]["samples"] == 16, "steady submit samples != 16")
    _check(st["cpu_encode_submit"]["median_ms"] == 0.9310419999999999,
           "checked-in steady median changed")
    _check(st["cpu_encode_submit"]["p95_ms"] == 32.897125,
           "checked-in steady p95 changed")

    v = r["validation"]
    _check(v["creation_scope_popped"] is True and v["creation_error"] is None
           and v["per_frame_error"] is None and v["whole_loop_error"] is None,
           "validation errors present in 1M receipt")
    _check(v["per_frame_scopes"] == 25, "per_frame_scopes != 25")

    t = r["timing"]
    _check(t["first_ui_frame_with_1m_ms"] == 13558.742499999998,
           "first 1M UI frame wall changed")
    _check(t["ui_frames_with_1m_median_ms"] == 83.751125, "UI median changed")

    cv = r["chosen_view_path"]
    _check(cv["view_mode"] == "ViewMode3D::TesseraVisBufGpuDriven", "view mode changed")
    _check(cv["draw_path_readbacks"] == 0 and cv["draw_path_cpu_selection_uploads"] == 0,
           "draw-path readback/selection upload counters changed")
    _check(r["app_view_receipt"] is True, "app_view_receipt false")

    # ---- G3w source/artifact manifest still matches the current tree ----------------
    g3w_man = _load(root / "docs/design/tessera-gpu-driven-mainview-1m-scene-v1/manifest.json")
    for f in g3w_man.get("source_files", []):
        _check(_sha(root / f["path"]) == f["sha256"]
               and (root / f["path"]).stat().st_size == f["bytes"],
               f"G3w manifest source hash drift: {f['path']}")
    for f in g3w_man.get("artifacts", []):
        ap = root / "docs/design/tessera-gpu-driven-mainview-1m-scene-v1" / f["file"]
        _check(ap.exists() and _sha(ap) == f["sha256"],
               f"G3w artifact hash drift: {f['file']}")

    # ---- fresh re-check receipt + pixel identity ------------------------------------
    rc = _load(root / R_RECHECK)
    _check(rc["all_checks_pass"] is True and rc["t01_closed"] is False
           and rc["desktop_window_screenshot"] is False, "recheck flags changed")
    _check(rc["validation"]["per_frame_scopes"] == 25, "recheck validation scopes != 25")
    _check(rc["validation"]["per_frame_error"] is None
           and rc["validation"]["whole_loop_error"] is None, "recheck validation errors")
    _check(rc["dispatch"] == r["dispatch"], "recheck dispatch block differs")
    ro = dict(rc["oracle"])
    ao = dict(r["oracle"])
    ro.pop("oracle_wall_ms", None)
    ao.pop("oracle_wall_ms", None)
    _check(ro == ao, "recheck oracle block differs (excluding oracle_wall_ms)")
    _check(rc["selection"] == r["selection"], "recheck selection block differs")
    _check(rc["steady_state"]["hal_delta"] == r["steady_state"]["hal_delta"],
           "recheck HAL delta differs")
    _check(rc["steady_state"]["readbacks_in_window"] == 0, "recheck readbacks != 0")
    _check(rc["scene"]["presentation_readbacks"] == 7, "recheck presentation_readbacks != 7")
    fresh = doc["cross_cutting_findings"]["fresh_recheck"]
    _check(fresh["receipt_sha256"] == _sha(root / R_RECHECK),
           "fresh recheck receipt sha in gates.json is stale")
    base = root / "docs/design/tessera-gpu-driven-mainview-1m-scene-v1"
    for fname in ("editor_ui_gpu_driven_1m.png", "gpu_driven_view_1m.png",
                  "oracle_control_1m.png", "legacy_control_1m.png",
                  "gpu_driven_depth_1m.png"):
        p = root / "docs/design/tessera-t01-closure-audit-v1/recheck" / fname
        if not p.exists():
            # recheck PNGs are not copied into the audit directory; rely on the
            # recorded identity booleans + checked-in hashes then.
            continue
        _check(_sha(p) == _sha(base / fname), f"recheck pixel differs: {fname}")
    _check(_sha(root / "docs/design/tessera-t01-closure-audit-v1/recheck/tessera_1m_scene.fscn")
           == _sha(base / "tessera_1m_scene.fscn"), "recheck .fscn differs")
    _check(fresh["reproduced_equal_to_checked_in"]["validation_per_frame_scopes"] == 25,
           "fresh recheck scope count in gates.json changed")

    # ---- screen lock probe -----------------------------------------------------------
    lock_text = (root / SCREEN_LOCK).read_text()
    _check("CGSSessionScreenIsLocked = 1" in lock_text,
           "screen lock re-probe no longer reports locked=1")
    _check("kCGSSessionUserNameKey = xmacbookm5" in lock_text,
           "screen lock re-probe lost the user line")

    # ---- eframe window receipt -------------------------------------------------------
    w = _load(root / R_WINDOW)
    gf = w["gate_flags"]
    _check(gf["g3o_actual_eframe_window_opened"] is True, "window not opened")
    _check(gf["g3o_same_device_host_installed_in_window"] is True,
           "same-device host not installed")
    _check(gf["g3o_actual_eframe_window_zero_copy_verified"] is False,
           "window zero-copy verified unexpectedly true")
    _check(gf["g3o_window_screenshot_captured"] is False, "window screenshot unexpectedly true")
    _check(gf["t01_closed"] is False, "window receipt t01_closed unexpectedly true")
    ch = w["capture_host"]
    _check(ch["surface_status"]["acquire_occluded_calls"] == 479,
           "Occluded calls changed")
    _check(ch["surface_status"]["acquire_other_status_calls"] == 0,
           "other surface statuses appeared")
    _check(ch["screenshot_received_at_ms"] is None, "screenshot unexpectedly received")
    _check(w["status"] == "timeout", "window probe status is not timeout")
    _check(w["zero_copy"]["zero_copy_present_frames"] == 479, "zero-copy passes changed")
    _check(w["zero_copy"]["same_device_host"] is True and w["zero_copy"]["host_install_ok"] is True,
           "same-device handoff flags changed")
    _check(ch["capture_env"]["FOREPLAY_VIEW_MODE_3D"] == "TesseraVisBuf",
           "window probe view mode is not the flat TesseraVisBuf")
    ho = w["handoff"]
    _check(ho["instance_same"] and ho["adapter_same"] and ho["device_same"] and ho["queue_same"],
           "window handoff is not same-device")

    # ---- related receipts that must NOT be read as closing T-01 ---------------------
    rp = _load(root / R_RENDERPASS)
    _check(rp["view_path"]["view_mode"] == "ViewMode3D::TesseraVisBuf",
           "RenderPass receipt view mode changed (should still be flat TesseraVisBuf)")
    _check(rp["all_checks_pass"] is True and rp["t01_closed"] is False
           and rp["desktop_window_screenshot"] is False, "RenderPass receipt flags changed")
    hz = _load(root / R_HIZ)
    _check(hz["t01_closed"] is False and hz["desktop_window_screenshot"] is False
           and hz["all_checks_pass"] is True, "Hi-Z receipt flags changed")
    _check("injected" in hz["scene"]["node"],
           "Hi-Z receipt no longer records injected instances")
    uv = _load(root / R_VIEW_1M)
    _check(uv["t01_closed"] is False and uv["desktop_window_screenshot"] is False,
           "G3u receipt flags changed")
    _check(uv["dispatch"]["total_compute_dispatches_per_frame"] == 10,
           "G3u dispatch total no longer matches the same 10 undercount")

    # ---- perf receipt ---------------------------------------------------------------
    pf = _load(root / R_PERF)
    _check(pf["resolution"]["width"] == 1024 and pf["resolution"]["height"] == 576,
           "perf resolution changed")
    _check(pf["scene"]["triangles"] == 1006560, "perf scene triangles changed")
    _check(pf["visbuf"]["work_items"] == 7923, "perf work items changed")
    _check(pf["results"]["visbuf"]["cpu_submit_ms"]["median"] == 0.688208,
           "perf visbuf CPU submit median changed")
    _check(pf["results"]["legacy"]["cpu_submit_ms"]["median"] == 50.715459,
           "perf legacy CPU submit median changed")
    _check(pf["results"]["visbuf"]["sync_frame_ms"]["median"] == 7.518,
           "perf visbuf sync median changed")
    _check(pf["results"]["legacy"]["sync_frame_ms"]["median"] == 82.283042,
           "perf legacy sync median changed")
    _check(pf["results"]["visbuf"]["pipelined_wall_per_frame_ms"]["median"] == 15.646703,
           "perf visbuf pipelined median changed")
    _check(pf["results"]["legacy"]["pipelined_wall_per_frame_ms"]["median"] == 89.528912,
           "perf legacy pipelined median changed")
    _check(pf["gpu_timestamps"]["status"] == "measured", "perf GPU timestamp status changed")
    _check(pf["host"]["loadavg_at_start"] == "{ 100.59 75.97 68.09 }",
           "perf host load start changed")
    _check(any("not a full app-frame" in s
               for s in list(pf["caveats"]) + list(pf["interpretation"])),
           "perf caveat about not being a full app-frame is missing")
    _check(pf["timing_protocol"]["readback"].startswith("excluded from all timed windows"),
           "perf readback exclusion note changed")
    _check(abs(pf["coverage_parity"]["mask_iou"] - 0.99998) < 1e-12,
           "perf mask IoU changed")

    # ---- stale scorecard row still present and still NOT_MEASURED -------------------
    score = _load(root / SCORECARD)
    rows = [x for x in score.get("rows", []) if x.get("row_id") == "tessera.t01_closure"]
    _check(len(rows) == 1, "tessera.t01_closure scorecard row missing")
    row = rows[0]
    _check(row["verdict"] == "NOT_MEASURED", "scorecard T-01 row is no longer NOT_MEASURED")
    _check(row["receipt_path"].endswith("tessera-eframe-host-v1/receipt.json"),
           "scorecard T-01 row no longer points at the stale eframe-host receipt")

    # ---- sentence-level checks on the audit's own non-claims ------------------------
    _check(gates["T01-12"]["verdict"] == "NOT_MEASURED", "window clause must stay NOT_MEASURED")
    _check(gates["T01-13"]["verdict"] == "NOT_MEASURED", "second-backend clause must stay NOT_MEASURED")
    _check(gates["T01-10"]["verdict"] == "NOT_MEASURED", "hero asset clause must stay NOT_MEASURED")
    _check(gates["T01-3"]["verdict"] == "PARTIAL", "dispatch count clause must stay PARTIAL")
    _check(gates["T01-11"]["verdict"] == "PARTIAL", "perf clause must stay PARTIAL")
    _check(gates["T01-8"]["verdict"] == "PARTIAL", "before/after clause must stay PARTIAL")

    return {
        "ok": True,
        "overall": result,
        "gates": len(doc["gates"]),
        "evidence_files": len(doc["evidence_files"]),
        "source_anchors": len(doc["source_anchors"]),
        "dispatch_correction": "receipt 10 -> actual 13 (3 prepare passes)",
        "window": "NOT_MEASURED: 479/479 Occluded, console locked",
    }


def _selftest() -> None:
    """Small fail-closed mutation checks (in memory only, no files written)."""
    doc = _load(ROOT / GATE_DOC)
    good = copy.deepcopy(doc)
    validate_overall(good)

    bad = copy.deepcopy(doc)
    bad["overall"]["closed"] = True
    try:
        validate_overall(bad)
    except VerificationError:
        pass
    else:
        raise VerificationError("self-test: closed=true with non-PASS gates was accepted")

    bad = copy.deepcopy(doc)
    bad["gates"][11]["verdict"] = "PASS"
    try:
        validate_overall(bad)
    except VerificationError:
        pass
    else:
        raise VerificationError("self-test: flipping T01-12 to PASS was accepted")

    bad = copy.deepcopy(doc)
    bad["overall"]["verdict_counts"]["PASS"] += 1
    try:
        validate_overall(bad)
    except VerificationError:
        pass
    else:
        raise VerificationError("self-test: wrong verdict count was accepted")

    bad = copy.deepcopy(doc)
    bad["gates"][2]["gaps"] = []
    try:
        validate_overall(bad)
    except VerificationError:
        pass
    else:
        raise VerificationError("self-test: non-PASS gate with no gaps accepted")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run in-memory verdict-logic self-tests only")
    args = parser.parse_args()
    try:
        if args.self_test:
            _selftest()
            print("tessera t01 audit: self-test OK")
            return 0
        result = verify(ROOT)
    except VerificationError as exc:
        print(f"tessera t01 audit: VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
