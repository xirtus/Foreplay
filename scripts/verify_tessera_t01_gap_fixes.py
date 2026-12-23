#!/usr/bin/env python3
"""Verify the Wave N G3z Tessera T-01 gap-fix evidence (read-only, fail-closed).

This does not run GPU code and does not make a T-01 closure claim. It checks that

  * the new receipt/manifest evidence file hashes and byte sizes still match;
  * the dispatch-count correction (10 → 13) is present in the fresh receipt and in
    the corrected source formula (cull + prepare + 6), with 4 cull dispatches and
    3 prepare dispatches;
  * the old Wave M G3w/G3u receipts are untouched (still report 10, hash pinned), so
    the correction is new evidence, not an edit of history;
  * the same-view before/after pair is real: PNG hashes/dimensions match the
    receipt, the crop arithmetic reproduces the coverage IoU, pixel-diff counts are
    consistent, and the IoU clears 0.99;
  * the per-frame timing blocks recompute their own p50/p95 and the reported
    "gpu-driven presenting p95 <= legacy p95" comparison is true from the samples;
  * the authored-GLB hero receipt reports beech-2 (5,708 triangles), matches the
    shipped GLB SHA-256, the persistent node is a path-only .fscn, the view source
    counts equal the GLB counts, coverage > 0 and the forced resync reused the view;
  * the updated clause table is internally consistent and still NOT CLOSED
    (T01-12 windowed/presented is PASS via the unlocked eframe window receipts;
    second-backend T01-13 stays NOT_MEASURED);
  * the unlocked real eframe window receipts are real: gate-sphere same-device
    zero-copy counters (3 frames, 1 readback, 1 registration), the delivered
    2880x1732 screenshot hash, and the separate GPU-driven 1M window capture
    (1,006,560 triangles, 3 frames) is honestly recorded as CPU-presented with
    zero copy disabled; the older blocked eframe-window receipt is untouched;
  * the source anchors it relies on still exist.

Exit status: 0 = verified, 1 = verification error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = "docs/design/tessera-t01-gap-fixes-v1"
RECEIPT = f"{DIR}/receipt.json"
RECEIPT_SHA = f"{DIR}/receipt.sha256"
MANIFEST = f"{DIR}/manifest.json"
GATES = f"{DIR}/gates.json"
DISPATCH = f"{DIR}/dispatch_correction.json"
TIMINGS = f"{DIR}/frame_timings.json"
OLD_G3W = "docs/design/tessera-gpu-driven-mainview-1m-scene-v1/receipt.json"
OLD_G3W_SHA = "c79645e1cbbddf54a0ee1085bb3fb60537cf877e927d1aab1f938d5c008cbb0c"
OLD_G3U = "docs/design/tessera-gpu-driven-mainview-1m-v1/receipt.json"
OLD_G3U_SHA = "cedac828401f09e3aaa122b4209b0b4ed8ff157b437160fbe784e8c355d38bdb"
GLB = "crates/foreplay-player/src/bin/rainline/data/beech-2.glb"
VIEW_SRC = "crates/foreplay-editor/src/tessera_gpu_driven_view.rs"
GLB_SRC = "crates/foreplay-editor/src/tessera_authored_glb.rs"
WINDOW_DIR = "docs/design/tessera-eframe-window-unlocked-v1"
WINDOW_RECEIPT = f"{WINDOW_DIR}/receipt.json"
WINDOW_MANIFEST = f"{WINDOW_DIR}/manifest.json"
GPU1M_DIR = f"{WINDOW_DIR}/gpu-driven-1m"
GPU1M_RECEIPT = f"{GPU1M_DIR}/receipt.json"
GPU1M_MANIFEST = f"{GPU1M_DIR}/manifest.json"
WINDOW_SCREENSHOT_SHA = "fdc242da2d1ddbd12020188ba0970ceb65c8797addcbe8804f6ca3ff48cd79dd"
GPU1M_SCREENSHOT_SHA = "b0653f18923159b62e799ba8d7eec762ed2e46f9991cabed7fe088d82699a57e"
OLD_EFRAME_WINDOW = "docs/design/tessera-eframe-window-v1/receipt.json"
OLD_EFRAME_WINDOW_SHA = "a715ba2ba0d0a134a303fcec91331125142315efcec968a493037d5ad6121355"


class VerificationError(RuntimeError):
    pass


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise VerificationError(message)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(rel: str):
    return json.loads((ROOT / rel).read_text())


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    _check(data[:8] == b"\x89PNG\r\n\x1a\n", f"not a PNG: {path}")
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(int(len(sorted_values) * fraction), len(sorted_values) - 1)
    return sorted_values[index]


def _timing_check(block: dict, name: str) -> None:
    samples = sorted(block["samples_ms"])
    _check(block["samples"] == len(samples), f"{name}: sample count mismatch")
    _check(block["samples"] > 0, f"{name}: no samples")
    _check(abs(block["min_ms"] - samples[0]) < 1e-12, f"{name}: min_ms mismatch")
    _check(abs(block["max_ms"] - samples[-1]) < 1e-12, f"{name}: max_ms mismatch")
    _check(
        abs(block["median_ms"] - _percentile(samples, 0.5)) < 1e-12,
        f"{name}: median_ms mismatch",
    )
    _check(
        abs(block["p95_ms"] - _percentile(samples, 0.95)) < 1e-12,
        f"{name}: p95_ms mismatch",
    )


def verify(root: Path = ROOT) -> dict:
    manifest = _json(MANIFEST)
    receipt = _json(RECEIPT)
    gates = _json(GATES)
    dispatch = _json(DISPATCH)
    timings = _json(TIMINGS)

    # ---- evidence file hashes / sizes ----------------------------------------------------
    for entry in manifest["evidence_files"]:
        path = root / entry["path"]
        _check(path.is_file(), f"missing evidence file {entry['path']}")
        _check(path.stat().st_size == entry["bytes"], f"byte size changed: {entry['path']}")
        _check(_sha(path) == entry["sha256"], f"sha256 changed: {entry['path']}")
    receipt_sha_line = (root / RECEIPT_SHA).read_text().strip()
    _check(
        receipt_sha_line == f"{_sha(root / RECEIPT)}  receipt.json",
        "receipt.sha256 does not match receipt.json",
    )

    # ---- old Wave M receipts stay historical ---------------------------------------------
    _check(_sha(root / OLD_G3W) == OLD_G3W_SHA, "the Wave M G3w receipt was edited")
    old_g3w = _json(OLD_G3W)
    _check(
        old_g3w["dispatch"]["total_compute_dispatches_per_frame"] == 10,
        "old G3w receipt no longer reports the historical 10",
    )
    old_g3u = _json(OLD_G3U)
    _check(
        old_g3u["dispatch"]["total_compute_dispatches_per_frame"] == 10,
        "old G3u receipt no longer reports the historical 10",
    )
    _check(
        _sha(root / OLD_G3U) == dispatch["old_g3u_receipt_sha256"],
        "old G3u receipt hash changed",
    )

    # ---- receipt status / checks ---------------------------------------------------------
    _check(receipt["schema"] == "foreplay.tessera_t01_gap_fixes.v1", "wrong receipt schema")
    _check(receipt["build_profile"] == "release", "receipt is not a release build")
    _check(receipt["all_checks_pass"] is True, "all_checks_pass is not true")
    _check(receipt["t01_closed"] is False, "T-01 must not be marked closed")
    _check(receipt["desktop_window_screenshot"] is False, "no desktop window was captured")
    _check(
        all(v is True for v in receipt["checks"].values()),
        f"a receipt check is false: {receipt['checks']}",
    )

    # ---- dispatch correction -------------------------------------------------------------
    _check(receipt["dispatch"]["total_compute_dispatches_per_frame"] == 13, "new total != 13")
    _check(receipt["dispatch"]["hierarchy_cull_dispatches"] == 4, "cull dispatches != 4")
    _check(receipt["dispatch"]["prepare_dispatches"] == 3, "prepare dispatches != 3")
    _check(
        "prepare" in receipt["dispatch"]["count_formula"]
        and "13" in receipt["dispatch"]["count_formula"],
        "corrected count formula missing prepare or 13",
    )
    _check(dispatch["old_receipt_total"] == 10, "correction old total != 10")
    _check(dispatch["corrected_total"] == 13, "correction corrected total != 13")
    _check(dispatch["cull_dispatches"] == 4, "correction cull dispatches != 4")
    _check(dispatch["prepare_dispatches"] == 3, "correction prepare dispatches != 3")
    _check(
        dispatch["old_g3w_receipt_sha256"] == OLD_G3W_SHA,
        "correction pins a different old G3w receipt",
    )
    _check(
        dispatch["new_receipt_sha256"] == _sha(root / RECEIPT),
        "correction does not pin the new receipt",
    )
    src = (root / VIEW_SRC).read_text()
    _check(
        "self.cull_dispatch_count() + self.prepare_dispatch_count() + 6" in src,
        "the editor view total is not cull + prepare + 6",
    )
    _check(
        "pub fn prepare_dispatch_count(&self) -> u32" in src,
        "the view has no prepare_dispatch_count accessor",
    )

    # ---- same-view before/after ----------------------------------------------------------
    sv = receipt["same_view_before_after"]
    before = sv["before"]
    after = sv["after"]
    _check(
        before["width"] == 480 and before["height"] == 300,
        "legacy before is not the 480x300 live viewport",
    )
    _check(after["height"] == before["height"], "same-view heights differ")
    _check(
        after["padded_width"] == 512,
        "GPU-driven after is not the padded 512x300 target",
    )
    _check(after["crop_left_columns"] == 16, "crop is not the centred 16-column pad")
    _check(before["used_hardware_gpu"] is True, "legacy before did not use hardware GPU")
    _check(
        "render_viewport_frame" in before["path"]
        and ("LitPbrAgx" in before["path"]
             or receipt["ui"]["mode_before"] == "ViewMode3D::LitPbrAgx"),
        "before is not the real legacy viewport path",
    )
    _check(
        "render_tessera_gpu_driven_frame" in after["path"],
        "after is not the real GPU-driven viewport path",
    )
    _check(
        sv["common"]["tick_count"] == 0
        and receipt["persistent_1m_node"]["ticks_between_before_and_after"] == 0,
        "a tick occurred between the before/after frames",
    )
    _check(
        receipt["persistent_1m_node"]["draw_item_injection_used"] is False,
        "same-view pair used draw-item injection",
    )
    cov = sv["coverage"]
    union = cov["both_pixels"] + cov["only_legacy_pixels"] + cov["only_gpu_driven_pixels"]
    _check(union == cov["union_pixels"], "coverage union arithmetic mismatch")
    iou = cov["both_pixels"] / union if union else 0.0
    _check(abs(iou - cov["coverage_iou"]) < 1e-12, "coverage IoU does not recompute")
    _check(cov["coverage_iou"] >= 0.99, "coverage IoU is below 0.99")
    _check(cov["both_pixels"] + cov["only_legacy_pixels"] == cov["legacy_mask_pixels"],
           "legacy mask arithmetic mismatch")
    _check(cov["both_pixels"] + cov["only_gpu_driven_pixels"] == cov["gpu_mask_pixels_from_depth_bits"],
           "GPU mask arithmetic mismatch")
    diff = sv["pixel_diff"]
    _check(diff["pixels_total"] == before["width"] * before["height"], "pixel total mismatch")
    _check(diff["pixels_equal"] + diff["pixels_different"] == diff["pixels_total"],
           "pixel equality counts do not add up")
    _check(abs(diff["different_fraction"] - diff["pixels_different"] / diff["pixels_total"]) < 1e-12,
           "different fraction does not recompute")
    _check(cov["both_pixels"] == 31_027, "same-view 1M both-pixel count changed")
    _check(cov["only_legacy_pixels"] + cov["only_gpu_driven_pixels"] <= 4,
           "same-view silhouette mismatch is larger than the documented edge pixels")

    before_png = root / DIR / "before_legacy_ui_view_1m.png"
    after_png = root / DIR / "after_gpu_driven_ui_view_1m.png"
    padded_png = root / DIR / "after_gpu_driven_ui_view_1m_padded.png"
    _check(_png_size(before_png) == (480, 300), "before PNG is not 480x300")
    _check(_png_size(after_png) == (480, 300), "cropped after PNG is not 480x300")
    _check(_png_size(padded_png) == (512, 300), "padded after PNG is not 512x300")
    _check(before["png"] == before_png.name and after["png"] == after_png.name,
           "PNG names in receipt do not match")

    # ---- timing / deterministic frame ----------------------------------------------------
    _check(timings == receipt["timing"], "frame_timings.json differs from receipt timing")
    for name in (
        "gpu_driven_encode_submit",
        "gpu_driven_encode_submit_block1",
        "gpu_driven_encode_submit_block2",
        "gpu_driven_presenting",
        "legacy_unified",
    ):
        _timing_check(timings[name], name)
    _check(timings["deterministic_fixed_input_frames"]["equal"] is True,
           "deterministic fixed-input frames were not equal")
    _check(
        timings["deterministic_fixed_input_frames"]["block1_rgba_sha256"]
        == timings["deterministic_fixed_input_frames"]["block2_rgba_sha256"],
        "deterministic pixel hashes differ",
    )
    comp = timings["comparison"]
    _check(comp["gpu_driven_presenting_p95_le_legacy_unified_p95"] is True,
           "GPU-driven presenting p95 is not <= legacy p95")
    _check(
        comp["gpu_driven_presenting_p95_le_legacy_unified_p95"]
        == (comp["gpu_driven_presenting_p95_ms"] <= comp["legacy_unified_p95_ms"]),
        "timing comparison flag disagrees with the numbers",
    )
    _check(timings["legacy_unified"]["samples"] >= 5, "too few legacy timing samples")
    _check(timings["gpu_driven_presenting"]["samples"] >= 16,
           "too few GPU presenting samples")

    # ---- hero authored GLB ---------------------------------------------------------------
    hero = receipt["hero_beech2"]
    asset = hero["asset"]
    _check(asset["triangles"] == 5_708, "hero GLB triangle count != 5,708")
    _check(asset["file_sha256"] == _sha(root / GLB), "hero GLB SHA-256 mismatch")
    _check(asset["vertices"] > 0 and asset["primitives_merged"] >= 3,
           "hero GLB was not merged from its authored primitives")
    pnode = hero["persistent_node"]
    _check(pnode["property"] == "tessera_authored_glb_path", "hero node property name changed")
    _check(pnode["property_count"] == 1, "hero node stores more than the path")
    _check(pnode["fscn_has_no_mesh_payload"] is True, "hero .fscn carries mesh arrays")
    _check(pnode["forced_resync"]["view_reused_same_scene_digest"] is True,
           "hero forced resync did not reuse the view")
    _check(pnode["forced_resync"]["view_builds_after"]
           == hero["view"]["view_builds_total_after_hero"], "hero resync rebuilt the view")
    hv = hero["view"]
    _check(hv["source_triangles"] == asset["triangles"],
           "hero view triangles != GLB triangles")
    _check(hv["source_vertices"] == asset["vertices"],
           "hero view vertices != GLB vertices")
    _check(hv["selected_clusters"] > 0 and hv["covered_pixels"] > 0,
           "hero produced no selected clusters or pixels")
    _check(hv["produced_work_items"] == hv["selected_clusters"],
           "hero produced work items != selected clusters")
    _check(hv["cull_overflow"] == 0 and hv["produced_overflow"] == 0,
           "hero overflow")
    _check(_png_size(root / DIR / hv["png"]) == (hv["width"], hv["height"]),
           "hero PNG dimensions mismatch")
    hero_fscn = root / DIR / "tessera_beech2_scene.fscn"
    _check(_sha(hero_fscn) == pnode["fscn_sha256"], "hero .fscn hash mismatch")
    _check("tessera_authored_glb_path" in hero_fscn.read_text(), "hero .fscn has no path property")
    _check("positions" not in hero_fscn.read_text(), "hero .fscn contains positions")
    one_m_scene = root / DIR / "tessera_1m_scene.fscn"
    _check(_sha(one_m_scene) == receipt["persistent_1m_node"]["fscn_sha256"],
           "1M .fscn hash mismatch")
    _check("tessera_displaced_sphere" in one_m_scene.read_text(), "1M .fscn lost its primitive")

    glb_src = (root / GLB_SRC).read_text()
    _check("pub const TESSERA_AUTHORED_GLB_PROPERTY" in glb_src,
           "authored GLB property constant missing")
    _check("pub fn tessera_authored_glb_tri_mesh(" in glb_src,
           "authored GLB loader missing")
    viewport_src = (root / "crates/foreplay-editor/src/tabs/viewport_3d.rs").read_text()
    _check("tessera_authored_glb_node_path(node)" in viewport_src,
           "viewport no longer resolves the authored GLB node property")

    # ---- unlocked real eframe window evidence (T01-12) -----------------------------------
    window = _json(WINDOW_RECEIPT)
    window_manifest = _json(WINDOW_MANIFEST)
    gpu1m = _json(GPU1M_RECEIPT)
    gpu1m_manifest = _json(GPU1M_MANIFEST)
    _check(_sha(root / OLD_EFRAME_WINDOW) == OLD_EFRAME_WINDOW_SHA,
           "the historical blocked eframe-window receipt was edited")
    for wm, base, label in ((window_manifest, WINDOW_DIR, "eframe window"),
                            (gpu1m_manifest, GPU1M_DIR, "gpu-driven 1M window")):
        _check(isinstance(wm.get("artifacts"), dict) and wm["artifacts"],
               f"{label} manifest has no artifacts")
        for rel, meta in wm["artifacts"].items():
            path = root / base / rel
            _check(path.is_file(), f"missing {label} artifact {rel}")
            _check(path.stat().st_size == meta["bytes"],
                   f"{label} artifact byte size changed: {rel}")
            _check(_sha(path) == meta["sha256"],
                   f"{label} artifact sha256 changed: {rel}")

    _check(window["schema"] == "foreplay.tessera_eframe_window.v1",
           "window receipt schema changed")
    _check(window["status"] == "captured", "window receipt status is not captured")
    _check(window["gate_flags"]["t01_closed"] is False, "window receipt claims t01_closed")
    wc = window["capture_host"]
    _check(wc["actual_eframe_window"] is True and wc["eframe_run_native"] is True,
           "window receipt is not an actual eframe window run")
    _check(wc["os_screen_recording_used"] is False,
           "window receipt claims an OS screen capture")
    _check(window["handoff"]["setup_kind"] == "Existing", "window handoff is not Existing")
    for key in ("instance_same", "adapter_same", "device_same", "queue_same",
                "host_install_ok"):
        _check(window["handoff"][key] is True, f"window handoff {key} is not true")
    zc = window["zero_copy"]
    _check(zc["zero_copy_present_frames"] == 3, "gate-sphere zero-copy frames != 3")
    _check(zc["same_device_host"] is True and zc["host_install_ok"] is True,
           "gate-sphere window has no same-device host")
    _check(zc["registrations"] == 1 and zc["stale_registrations_released"] == 0,
           "gate-sphere native registration count changed")
    _check(zc["cpu_presentation_frames"] == 1, "gate-sphere CPU presentation copies != 1")
    _check(zc["native_present_error"] is None and zc["validation_render_error"] is None,
           "gate-sphere window recorded a presentation/validation error")
    _check(zc["tessera_frames_rendered"] > zc["zero_copy_present_frames"],
           "gate-sphere rendered frames do not cover the zero-copy frames")
    wf = window["gate_flags"]
    for key in ("g3o_actual_eframe_window_zero_copy_verified",
                "g3o_window_screenshot_captured", "g3o_actual_eframe_window_opened",
                "g3o_same_device_host_installed_in_window"):
        _check(wf[key] is True, f"window gate flag {key} is not true")
    _check(wf["g3o_actual_eframe_window_gpu_driven_screenshot_captured"] is False,
           "gate-sphere receipt claims a GPU-driven capture")
    ss = wc["screenshot"]
    _check((ss["width"], ss["height"]) == (2880, 1732),
           "gate-sphere window screenshot is not 2880x1732")
    shot = root / WINDOW_DIR / ss["file_name"]
    _check(_png_size(shot) == (ss["width"], ss["height"]),
           "gate-sphere window PNG dimensions disagree with the receipt")
    _check(shot.stat().st_size == ss["png_bytes"],
           "gate-sphere window PNG byte size disagrees with the receipt")
    _check(_sha(shot) == WINDOW_SCREENSHOT_SHA,
           "gate-sphere window screenshot sha256 changed")
    _check(ss["lit_pixels_rgb_gt_24"] > 0
           and ss["non_black_pixels"] == ss["width"] * ss["height"],
           "gate-sphere window screenshot has no lit pixels")
    _check(wc["surface_status"]["acquire_other_status_calls"] == 0,
           "gate-sphere window acquired with a non-Occluded error status")
    _check(wc["surface_status"]["acquire_occluded_calls"] == 2,
           "gate-sphere window Occluded acquire count changed")
    _check(wc["screenshot_requested_at_ui_pass"] == 4
           and wc["screenshot_received_at_ui_pass"] == 6
           and wc["egui_ui_passes_in_window"] == 6,
           "gate-sphere screenshot pass numbers changed")

    _check(gpu1m["schema"] == "foreplay.tessera_eframe_window.v1",
           "GPU-driven window receipt schema changed")
    _check(gpu1m["status"] == "captured", "GPU-driven window receipt status is not captured")
    _check(gpu1m["gate_flags"]["t01_closed"] is False,
           "GPU-driven window receipt claims t01_closed")
    g1f = gpu1m["gate_flags"]
    for key in ("g3o_actual_eframe_window_gpu_driven_screenshot_captured",
                "g3o_actual_eframe_window_gpu_driven_view_rendered",
                "g3o_gpu_driven_1m_scene_present_in_window",
                "g3o_gpu_driven_1m_window_captured",
                "g3o_actual_eframe_window_opened",
                "g3o_same_device_host_installed_in_window"):
        _check(g1f[key] is True, f"GPU-driven window gate flag {key} is not true")
    _check(g1f["g3o_actual_eframe_window_zero_copy_verified"] is False,
           "GPU-driven window receipt falsely claims zero-copy")
    gv = gpu1m["gpu_driven_view"]
    _check(gv["view_mode"] == "ViewMode3D::TesseraVisBufGpuDriven",
           "GPU-driven window view mode changed")
    _check(gv["available"] is True and gv["builds"] == 1
           and gv["frames_rendered"] == 3 and gv["presentation_readbacks"] == 3,
           "GPU-driven window build/frame/readback counts changed")
    _check(gv["texture_handle_set"] is True and gv["error"] is None
           and gv["draw_only_frames"] == 0,
           "GPU-driven window did not set a texture or recorded an error")
    gsc = gv["scene_counts"]
    _check(gv["source_triangles"] == 1_006_560 and gsc["source_vertices"] == 505_421,
           "GPU-driven window 1M source counts changed")
    _check(gsc["draw_items"] == 1 and gsc["instances"] == 1,
           "GPU-driven window scene is not the single persistent node")
    _check(gsc["dag_clusters"] == 20_997 and gsc["dag_lod_count"] == 4
           and gsc["dag_triangles_per_lod"][0] == 1_006_560,
           "GPU-driven window DAG counts changed")
    _check(gv["dispatch_counts"]["raster_workgroups"] == [20_997, 1, 1]
           and gv["dispatch_counts"]["raster_indirect"] is True,
           "GPU-driven window indirect raster dispatch changed")
    _check("CPU presentation copy" in gv["basis"],
           "GPU-driven window receipt no longer records its CPU presentation path")
    _check(gpu1m["zero_copy"]["zero_copy_present_frames"] == 0
           and gpu1m["zero_copy"]["registrations"] == 0,
           "GPU-driven window zero-copy counters must be 0")
    _check(gpu1m["tessera_view"]["available"] is False,
           "GPU-driven window receipt unexpectedly has the TesseraVisBuf view available")
    ss2 = gpu1m["capture_host"]["screenshot"]
    _check((ss2["width"], ss2["height"]) == (2880, 1732),
           "GPU-driven window screenshot is not 2880x1732")
    shot2 = root / GPU1M_DIR / ss2["file_name"]
    _check(_png_size(shot2) == (ss2["width"], ss2["height"]),
           "GPU-driven window PNG dimensions disagree with the receipt")
    _check(shot2.stat().st_size == ss2["png_bytes"],
           "GPU-driven window PNG byte size disagrees with the receipt")
    _check(_sha(shot2) == GPU1M_SCREENSHOT_SHA,
           "GPU-driven window screenshot sha256 changed")
    _check(gpu1m["handoff"]["setup_kind"] == "Existing"
           and gpu1m["handoff"]["host_install_ok"] is True,
           "GPU-driven window handoff is not the same-device host")

    # ---- updated clause table -------------------------------------------------------------
    _check(gates["overall"]["closed"] is False, "updated gates claim closure")
    _check(gates["overall"]["verdict"] == "NOT_CLOSED",
           "updated gates overall verdict is not NOT_CLOSED")
    counts = {"PASS": 0, "PARTIAL": 0, "FAIL": 0, "NOT_MEASURED": 0}
    for gate in gates["gates"]:
        _check(gate["verdict"] in counts, f"bad verdict for {gate['id']}")
        counts[gate["verdict"]] += 1
    _check(counts == gates["overall"]["verdict_counts"],
           "updated gate verdict counts do not recompute")
    _check(counts == {"PASS": 12, "PARTIAL": 0, "FAIL": 0, "NOT_MEASURED": 1},
           "updated gate verdict counts are not 12 PASS / 1 NOT_MEASURED")
    by_id = {gate["id"]: gate for gate in gates["gates"]}
    _check(by_id["T01-3"]["verdict"] == "PASS", "T01-3 was not updated to PASS")
    _check(by_id["T01-8"]["verdict"] == "PASS", "T01-8 was not updated to PASS")
    _check(by_id["T01-10"]["verdict"] == "PASS", "T01-10 was not updated to PASS")
    _check(by_id["T01-12"]["verdict"] == "PASS",
           "T01-12 was not updated to PASS from the window capture")
    _check(by_id["T01-13"]["verdict"] == "NOT_MEASURED",
           "T01-13 must stay NOT_MEASURED (no second backend)")
    _check(by_id["T01-11"]["verdict"] in ("PASS", "PARTIAL"),
           "T01-11 verdict changed unexpectedly")
    addendum = gates.get("window_addendum")
    _check(isinstance(addendum, dict), "updated gates have no window_addendum")
    _check((root / addendum["receipt"]).is_file()
           and (root / addendum["gpu_driven_1m_receipt"]).is_file(),
           "window_addendum does not point at the unlocked window receipts")
    _check(addendum["gate_sphere"]["receipt_sha256"] == _sha(root / WINDOW_RECEIPT),
           "window_addendum gate-sphere receipt hash disagrees")
    _check(addendum["gpu_driven_1m"]["receipt_sha256"] == _sha(root / GPU1M_RECEIPT),
           "window_addendum GPU-driven receipt hash disagrees")
    _check(addendum["gate_sphere"]["zero_copy_present_frames"] == 3
           and addendum["gpu_driven_1m"]["zero_copy_present_frames"] == 0
           and addendum["gpu_driven_1m"]["zero_copy_verified"] is False,
           "window_addendum zero-copy scope disagrees with the receipts")
    return {
        "window_gate_sphere_zero_copy_frames": zc["zero_copy_present_frames"],
        "window_gpu_driven_1m_source_triangles": gv["source_triangles"],
        "verdict_counts": counts,
        "coverage_iou": cov["coverage_iou"],
        "dispatch_total": receipt["dispatch"]["total_compute_dispatches_per_frame"],
        "gpu_driven_presenting_p95_ms": comp["gpu_driven_presenting_p95_ms"],
        "legacy_unified_p95_ms": comp["legacy_unified_p95_ms"],
        "hero_triangles": hv["source_triangles"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        summary = verify(ROOT)
    except VerificationError as error:
        print(f"tessera T-01 gap-fix verification FAILED: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print("tessera T-01 gap-fix evidence OK:", json.dumps(summary, sort_keys=True))
    if args.self_test:
        # In-memory only: a fake verdict count must be rejected by the verifier logic.
        gates = json.loads((ROOT / GATES).read_text())
        gates["overall"]["verdict_counts"]["PASS"] += 1
        counts = {"PASS": 0, "PARTIAL": 0, "FAIL": 0, "NOT_MEASURED": 0}
        for gate in gates["gates"]:
            counts[gate["verdict"]] += 1
        if counts == gates["overall"]["verdict_counts"]:
            print("self-test: wrong verdict count was accepted", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
