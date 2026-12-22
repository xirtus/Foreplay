#!/usr/bin/env python3
"""Verify MatSynth trim-sheet evidence manifests and artifact hashes (stdlib only).

Exit 0 only if every evidence file exists, every declared SHA-256 matches, and the
baseline fixture still reports full coverage at the recorded density.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "docs" / "design"


def load(rel: str):
    path = DESIGN / rel
    return json.loads(path.read_text())


def verify_hash(base: Path, rel: str, expected: str, problems: list[str]):
    path = base / rel
    if not path.is_file():
        problems.append(f"missing file: {path}")
        return
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != expected:
        problems.append(f"hash mismatch: {path} (expected {expected[:12]}, got {got[:12]})")


def main() -> int:
    problems: list[str] = []
    checked = 0

    fixture = DESIGN / "matsynth-trim-baseline-fixture"
    manifest = load("matsynth-trim-baseline-fixture/trim_sheet_manifest.json")
    for artifact in manifest["artifacts"]:
        verify_hash(fixture, artifact["file"], artifact["sha256"], problems)
        checked += 1
    atlas = manifest["atlas"]
    if manifest["region_count"] != 12:
        problems.append(f"baseline region_count = {manifest['region_count']} != 12")
    if atlas["uncovered_pixels"] != 0 or atlas["covered_pixels"] != atlas["width"] * atlas["height"]:
        problems.append("baseline atlas is not fully covered")
    if atlas["px_per_m"] != atlas["target_px_per_m"]:
        problems.append("baseline px_per_m != target_px_per_m")

    density = load("matsynth-trim-baseline-fixture/texel_density_report.json")
    if density.get("region_count") != 12 or density.get("compliance_fraction") != 1.0:
        problems.append("texel density report is not 12/12 target-compliant")
    if density.get("max_px_per_m", 0.0) - density.get("min_px_per_m", 0.0) > 1.0e-4 * max(1.0, density.get("target_px_per_m") or 0.0):
        problems.append("texel density report has non-uniform densities")
    if not (fixture / "texel_density_map.svg").is_file():
        problems.append("missing texel density map SVG")

    cpu = DESIGN / "matsynth-trim-proof-v1"
    cpu_manifest = load("matsynth-trim-proof-v1/proof_manifest.json")
    for region in cpu_manifest["regions"]:
        for artifact in region["artifacts"]:
            verify_hash(cpu, artifact["file"], artifact["sha256"], problems)
            checked += 1

    engine = DESIGN / "matsynth-trim-engine-proof-v1"
    engine_manifest = load("matsynth-trim-engine-proof-v1/engine_proof_manifest.json")
    for region in engine_manifest["regions"]:
        for artifact in region["artifacts"]:
            verify_hash(engine, artifact["file"], artifact["sha256"], problems)
            checked += 1

    mip_proof = DESIGN / "matsynth-trim-engine-mip-proof-v1"
    mip_proof_manifest = load("matsynth-trim-engine-mip-proof-v1/engine_proof_manifest.json")
    for region in mip_proof_manifest["regions"]:
        if not region.get("mips") or region["mips"].get("level_count", 0) < 2:
            problems.append(f"mip proof for {region['region_id']} has no uploaded mips")
        for artifact in region["artifacts"]:
            verify_hash(mip_proof, artifact["file"], artifact["sha256"], problems)
            checked += 1

    audit = load("matsynth-trim-mips-v1/mip_audit_manifest.json")
    if audit.get("atlas_padding_has_any_safe_region_through_mip6") is not False:
        problems.append("mip audit unexpectedly reports a gutter-safe packed region")
    for row in audit["region_gutter_audit"]:
        if row["min_border_gap_px"] != 0:
            problems.append(f"gutter audit changed: {row['region_id']} gap={row['min_border_gap_px']}")
    for region in audit["per_region_demo"]:
        for level in region["levels"]:
            for key in ("albedo", "normal_from_height", "normal_naive", "roughness"):
                path = DESIGN / "matsynth-trim-mips-v1" / level[key]
                if not path.is_file():
                    problems.append(f"missing mip: {path}")
                else:
                    checked += 1

    tail = DESIGN / "matsynth-trim-mip-tail-contract-v1"
    tail_manifest = load("matsynth-trim-mip-tail-contract-v1/mip_tail_manifest.json")
    if tail_manifest.get("max_mip_level") != 6 or len(tail_manifest.get("regions", [])) != 12:
        problems.append("mip-tail manifest is not 12 regions through mip 6")
    for region in tail_manifest.get("regions", []):
        levels = region.get("levels", [])
        if len(levels) != 7:
            problems.append(f"mip-tail region {region.get('region_id')} has {len(levels)} levels")
        for level in levels:
            for channel in ("albedo", "normal_from_height", "roughness", "ao"):
                artifact = level.get(channel, {})
                verify_hash(tail, artifact.get("path", ""), artifact.get("sha256", ""), problems)
                checked += 1
    if not (tail / "mip_tail_validation.json").is_file():
        problems.append("missing mip-tail validation report")

    mesh = DESIGN / "matsynth-trim-engine-mesh-proof-v1"
    mesh_manifest = load("matsynth-trim-engine-mesh-proof-v1/engine_mesh_proof_manifest.json")
    if len(mesh_manifest.get("views", [])) != 2:
        problems.append("mesh proof does not contain 2 views")
    for view in mesh_manifest.get("views", []):
        for artifact in view.get("artifacts", []):
            verify_hash(mesh, artifact["file"], artifact["sha256"], problems)
            checked += 1
        for key in ("flat_frame_used_hardware_gpu", "full_frame_used_hardware_gpu",
                    "ao_off_frame_used_hardware_gpu", "ao_on_frame_used_hardware_gpu"):
            if view.get(key) is not True:
                problems.append(f"mesh proof {view.get('view_id')} {key} is not true")
    for rel in ("matsynth-trim-external-reference-review.md",
                "matsynth-trim-dense-truth-v1/README.md",
                "matsynth-trim-dense-truth-v1/dense_truth_report.json",
                "continuum-tessera-next-wave-brief.md"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-B document: {rel}")

    mt_engine = DESIGN / "matsynth-trim-mip-tail-engine-proof-v1"
    mt_engine_manifest = load("matsynth-trim-mip-tail-engine-proof-v1/manifest.json")
    mt_regions = mt_engine_manifest.get("regions", [])
    if len(mt_regions) != 12:
        problems.append(f"mip-tail engine proof covers {len(mt_regions)} regions, expected 12")
    for region in mt_regions:
        if region.get("mip_levels_uploaded") != 7 or region.get("used_hardware_gpu") is not True:
            problems.append(f"mip-tail proof {region.get('region_id')} missing 7 levels or hardware GPU")
        for artifact in region.get("artifacts", []):
            verify_hash(mt_engine, artifact["file"], artifact["sha256"], problems)
            checked += 1
    for rel in ("matsynth-causal-relief-parity-fix-v1/README.md",
                "matsynth-causal-relief-parity-fix-v1/manifest.json",
                "tessera-gpu-first-slice-v1/receipt.json",
                "continuum-persistent-runtime-v1/receipt.json",
                "matsynth-trim-dense-truth-v2/README.md",
                "matsynth-trim-dense-truth-v2/dense_truth_report_v2.json",
                "continuum-tessera-closure-board.md"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-C document: {rel}")
    for rel in ("docs/ports/convergence/rea/manifest.json",
                "docs/ports/convergence/rea/schema.json",
                ".github/workflows/convergence-gates.yml"):
        if not (ROOT / rel).is_file():
            problems.append(f"missing REA ledger file: {rel}")
    for rel in ("tessera-main-view-slice-v1/receipt.json",
                "tessera-main-view-slice-v1/manifest.json",
                "continuum-production-producer-v1/receipt.json",
                "continuum-production-producer-v1/manifest.json",
                "matsynth-causal-relief-parity-residual-v1/README.md",
                "matsynth-trim-mip-tail-route-v1/README.md",
                "continuum-tessera-ir-recipes-v1/README.md"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-D document: {rel}")
    for rel in ("tessera-gate-t-v1/receipt.json",
                "tessera-gate-t-v1/manifest.json",
                "tessera-dag-first-slice-v1/receipt.json",
                "continuum-indirect-scale-v1/receipt.json",
                "continuum-ir-recipe-consumer-v1/receipt.json",
                "matsynth-trim-dense-truth-t3-v1/dense_truth_t3_report_v1.json",
                "continuum-ci-cargo-gates-v1/receipt.json"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-E document: {rel}")
    for rel in ("tessera-dag-hierarchy-v1/receipt.json",
                "tessera-work-item-cap-v1/receipt.json",
                "tessera-eframe-host-v1/receipt.json",
                "continuum-spawn-channel-v1/receipt.json",
                "matsynth-trim-dense-truth-t3-ao-v1/dense_truth_t3_ao_report_v1.json",
                "matsynth-trim-mip-tail-runtime-proof-v1/receipt.json"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-F document: {rel}")
    for rel in ("tessera-holes-fix-v1/receipt.json",
                "tessera-million-draw-slice-v1/receipt.json",
                "continuum-resident-subemitter-v1/receipt.json",
                "continuum-gpu-timing-v1/receipt.json",
                "matsynth-trim-gutter-repack-v1/validation_report.json"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-G document: {rel}")
    for rel in ("tessera-gpu-hierarchy-v1/receipt.json",
                "tessera-hwqueue-consumer-v1/receipt.json",
                "tessera-page-streaming-v1/receipt.json",
                "continuum-gpu-timing-v2/receipt.json",
                "continuum-subemitter-cascade-v1/receipt.json",
                "tessera-perf-comparison-v1/receipt.json"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-H document: {rel}")
    for rel in ("tessera-gpu-driven-visbuf-v1/receipt.json",
                "tessera-eframe-window-v1/receipt.json",
                "continuum-100k-runtime-v1/receipt.json",
                "continuum-five-effects-v1/receipt.json",
                "continuum-scorecard-v1/scorecard.json",
                "continuum-cook-artifact-v1/receipt.json"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-I document: {rel}")
    for rel in ("tessera-hw-render-pass-v1/receipt.json",
                "tessera-gpu-page-feedback-v1/receipt.json",
                "tessera-gpu-hierarchy-indirect-v1/receipt.json",
                "tessera-gpu-driven-mainview-v1/receipt.json",
                "continuum-gpu-timing-native-v1/receipt.json"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-J document: {rel}")
    for rel in ("tessera-gpu-hierarchy-hiz-v1/receipt.json",
                "tessera-gpu-driven-mainview-1m-v1/receipt.json",
                "tessera-main-view-renderpass-v1/receipt.json",
                "continuum-c02-closure-v1/gates.json",
                "continuum-cascade-unified-pixels-v1/receipt.json"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-K document: {rel}")
    for rel in ("continuum-c02-exact-timing-v1/receipt.json",
                "continuum-c02-readback-free-v1/receipt.json",
                "tessera-gpu-driven-mainview-1m-scene-v1/receipt.json",
                "tessera-gpu-driven-view-hiz-v1/receipt.json"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-L document: {rel}")
    for rel in ("continuum-c02-sim-optimization-v1/receipt.json",
                "continuum-scene-node-v1/receipt.json",
                "continuum-c02-zero-copy-parity-v1/receipt.json",
                "tessera-t01-closure-audit-v1/gates.json"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-M document: {rel}")
    for rel in ("continuum-c02-release-60hz-v1/receipt.json",
                "tessera-t01-gap-fixes-v1/receipt.json"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-N document: {rel}")
    for rel in ("continuum-c02-pipelined-throughput-v1/receipt.json",
                "tessera-second-backend-probe-v1/receipt.json"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-O document: {rel}")
    for rel in ("continuum-c02-closure-v2/gates.json",
                "continuum-tessera-final-closure-verdict-v1/gates.json",
                "tessera-eframe-window-unlocked-v1/receipt.json"):
        if not (DESIGN / rel).is_file():
            problems.append(f"missing Wave-P/Q document: {rel}")
    if not (ROOT / "scripts/run_convergence_ci.sh").is_file():
        problems.append("missing scripts/run_convergence_ci.sh")

    if problems:
        print("MatSynth trim evidence: FAILED", file=sys.stderr)
        for problem in problems:
            print(" -", problem, file=sys.stderr)
        return 1
    print(f"MatSynth trim evidence: OK ({checked} files checked; 12 regions; hashes/coverage/mips verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
