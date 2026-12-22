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
    (windowed/presented and second-backend clauses stay NOT_MEASURED);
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

    # ---- updated clause table -------------------------------------------------------------
    _check(gates["overall"]["closed"] is False, "updated gates claim closure")
    counts = {"PASS": 0, "PARTIAL": 0, "FAIL": 0, "NOT_MEASURED": 0}
    for gate in gates["gates"]:
        _check(gate["verdict"] in counts, f"bad verdict for {gate['id']}")
        counts[gate["verdict"]] += 1
    _check(counts == gates["overall"]["verdict_counts"],
           "updated gate verdict counts do not recompute")
    by_id = {gate["id"]: gate for gate in gates["gates"]}
    _check(by_id["T01-3"]["verdict"] == "PASS", "T01-3 was not updated to PASS")
    _check(by_id["T01-8"]["verdict"] == "PASS", "T01-8 was not updated to PASS")
    _check(by_id["T01-10"]["verdict"] == "PASS", "T01-10 was not updated to PASS")
    _check(by_id["T01-12"]["verdict"] == "NOT_MEASURED",
           "T01-12 must stay NOT_MEASURED (no on-screen frame)")
    _check(by_id["T01-13"]["verdict"] == "NOT_MEASURED",
           "T01-13 must stay NOT_MEASURED (no second backend)")
    _check(by_id["T01-11"]["verdict"] in ("PASS", "PARTIAL"),
           "T01-11 verdict changed unexpectedly")
    return {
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
