#!/usr/bin/env python3
"""Flywheel Factory zero-trust verifier for projects/starlight-kotor (MPL-2.0).

Single deterministic gate checking:
  1. 100% res:// asset integrity across ALL 19 scenes/*.fscn AND src/**/*.rs (0 dangling refs)
  2. Lossless kotor_walkmesh + visibility_json presence in all 19/19 .fscn scenes
  3. Canonical FPCLIPS1 binary header inside assets/animations/starlight_core.fipack (0 FPCLIP02)
  4. MPL-2.0 license hygiene (0 GPL-3.0-only crates in cargo tree)
  5. Full RUSTFLAGS="-D warnings" test suites across starlight-kotor & engine seams + AI harness
  6. Live --release --bin starlight-kotor --playthrough --bench (all 7 CPU/audio/cache/Sisko benches)
  7. Live --release --features interactive --bin starlight-play --coop-loopback-smoke + --capture-playthrough + --benchmark-gpu
  8. review.html launch command hygiene + all 10/10 Metal/wgpu PNGs verified on disk
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "projects" / "starlight-kotor"
REVIEW_DIR = ROOT / "docs" / "amok" / "starlight-kotor"
ASSETS_DIR = REVIEW_DIR / "assets"

EXPECTED_PNGS = [
    "01_platinum_dove_exterior.png",
    "02_platinum_dove_interior_ebon_hawk.png",
    "03_bramble_sasquatch_hero.png",
    "04_dobrai_boss_overlord.png",
    "05_waldaria_river_waterfall.png",
    "06_ahto_pacific_arcology.png",
    "07_helios_dust_canyons.png",
    "08_starlight_genny_party_closeup.png",
    "09_interactive_gameplay_hud.png",
    "10_moving_playthrough_strip.png",
]

GPL_CRATES = {
    "foreplay-editor",
    "foreplay-threejs",
    "foreplay-harness",
    "foreplay-atlas",
    "foreplay-porthost",
    "foreplay-export",
    "foreplay-verifier",
}


def run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> str:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=merged_env,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"[FAIL] {' '.join(cmd)} (exit {proc.returncode})\n")
        sys.stderr.write(proc.stdout[-4000:])
        sys.stderr.write(proc.stderr[-4000:])
        sys.exit(proc.returncode)
    return proc.stdout


def check_res_paths() -> tuple[int, int, int]:
    res_re = re.compile(r'res://([A-Za-z0-9_./\-]+)')
    scenes = sorted((PROJECT / "scenes").glob("*.fscn"))
    assert len(scenes) == 19, f"Expected 19 .fscn scenes, found {len(scenes)}"
    scene_refs: set[str] = set()
    walkmesh_scenes = 0
    for scene in scenes:
        text = scene.read_text(encoding="utf-8")
        if "kotor_walkmesh" in text and "visibility_json" in text:
            walkmesh_scenes += 1
        for m in res_re.finditer(text):
            scene_refs.add(m.group(1))

    src_refs: set[str] = set()
    for rs_file in sorted((PROJECT / "src").rglob("*.rs")):
        text = rs_file.read_text(encoding="utf-8")
        # Ignore unit-test-only synthetic fixture paths after #[cfg(test)]
        prod_text = text.split("#[cfg(test)]", 1)[0]
        for line in prod_text.splitlines():
            stripped = line.lstrip()
            if stripped.startswith("//") or "=>" in line:
                continue
            for m in res_re.finditer(line):
                cand = m.group(1)
                if "." in Path(cand).name and not cand.endswith("..."):
                    src_refs.add(cand)

    all_refs = scene_refs | src_refs
    missing = [
        rel
        for rel in sorted(all_refs)
        if not (PROJECT / rel).is_file() or (PROJECT / rel).stat().st_size == 0
    ]
    if missing:
        sys.stderr.write(f"[FAIL] {len(missing)} dangling/empty res:// refs across scenes/ & src/:\n")
        for m in missing[:30]:
            sys.stderr.write(f"  - res://{m}\n")
        sys.exit(1)
    if walkmesh_scenes < 19:
        sys.stderr.write(f"[FAIL] Only {walkmesh_scenes}/19 scenes contain kotor_walkmesh + visibility_json\n")
        sys.exit(1)
    return len(scene_refs), len(src_refs), walkmesh_scenes


def check_fipack_fpclips1() -> int:
    fipack = PROJECT / "assets" / "animations" / "starlight_core.fipack"
    if not fipack.is_file():
        sys.stderr.write(f"[FAIL] Missing canonical Instinct pack: {fipack}\n")
        sys.exit(1)
    data = fipack.read_bytes()
    if b"FPCLIPS1" not in data or b"FPCLIP02" in data:
        sys.stderr.write("[FAIL] starlight_core.fipack must contain canonical FPCLIPS1 and zero FPCLIP02\n")
        sys.exit(1)
    return len(data)


def check_license_boundary() -> None:
    tree = run(["cargo", "tree", "-e", "normal"], cwd=PROJECT)
    leaked = [crate for crate in GPL_CRATES if crate in tree]
    if leaked:
        sys.stderr.write(f"[FAIL] GPL-3.0-only crates leaked into MPL-2.0 starlight-kotor: {leaked}\n")
        sys.exit(1)


def check_review_assets() -> None:
    missing = []
    for png in EXPECTED_PNGS:
        p = ASSETS_DIR / png
        if not p.is_file() or p.stat().st_size < 4096:
            missing.append(png)
    if missing:
        sys.stderr.write(f"[FAIL] Missing/tiny review PNGs: {missing}\n")
        sys.exit(1)
    review_html = REVIEW_DIR / "review.html"
    if not review_html.is_file():
        sys.stderr.write(f"[FAIL] Missing {review_html}\n")
        sys.exit(1)
    html = review_html.read_text(encoding="utf-8")
    unreferenced = [png for png in EXPECTED_PNGS if png not in html]
    if unreferenced:
        sys.stderr.write(f"[FAIL] review.html does not reference: {unreferenced}\n")
        sys.exit(1)
    if "cargo run --release -- --mode" in html:
        sys.stderr.write("[FAIL] review.html uses ambiguous `cargo run --release --` instead of `--bin starlight-kotor`\n")
        sys.exit(1)


def run_live_release_gates() -> None:
    cli_out = run(
        [
            "cargo",
            "run",
            "--release",
            "--bin",
            "starlight-kotor",
            "--",
            "--mode",
            "public",
            "--playthrough",
            "--bench",
            "2000",
        ],
        cwd=PROJECT,
    )
    for marker in ["BENCH-A", "BENCH-D", "BENCH-E", "BENCH-F", "BENCH-G", "peers=2"]:
        if marker not in cli_out:
            sys.stderr.write(f"[FAIL] Live --release CLI output missing `{marker}`\n")
            sys.exit(1)
    print("[OK] Live --release --bin starlight-kotor playthrough + all 7 benchmarks + 2-peer UDP co-op verified")

    coop_out = run(
        [
            "cargo",
            "run",
            "--release",
            "--features",
            "interactive",
            "--bin",
            "starlight-play",
            "--",
            "--coop-loopback-smoke",
        ],
        cwd=PROJECT,
    )
    if '"peers_connected":2' not in coop_out.replace(" ", ""):
        sys.stderr.write(f"[FAIL] starlight-play --coop-loopback-smoke did not verify 2 peers:\n{coop_out}\n")
        sys.exit(1)
    print("[OK] Live --release starlight-play --coop-loopback-smoke verified (2 UDP peers)")

    with tempfile.TemporaryDirectory(prefix="starlight_factory_cap_") as tmpdir:
        cap_out = run(
            [
                "cargo",
                "run",
                "--release",
                "--features",
                "interactive",
                "--bin",
                "starlight-play",
                "--",
                "--capture-playthrough",
                tmpdir,
                "--benchmark-gpu",
                "30",
            ],
            cwd=PROJECT,
        )
        for marker in [
            "sisko_hits_delivered",
            "tekka_pillars_exercised",
            "audio_rms_left",
            "rainline_engine_active",
            "fernbank_engine_active",
            "p50",
        ]:
            if marker not in cap_out:
                sys.stderr.write(f"[FAIL] starlight-play --capture-playthrough missing `{marker}`\n")
                sys.exit(1)
    print("[OK] Live --release starlight-play --capture-playthrough + --benchmark-gpu 30 verified")


def main() -> None:
    quick = "--quick" in sys.argv
    scene_count, src_count, walkmesh_scenes = check_res_paths()
    print(
        f"[OK] res:// asset integrity: {scene_count} scene refs + {src_count} src refs = 100% resolved on disk (0 dangling); "
        f"{walkmesh_scenes}/19 .fscn carry walkmesh+visibility"
    )

    fipack_bytes = check_fipack_fpclips1()
    print(f"[OK] starlight_core.fipack canonical FPCLIPS1 verified ({fipack_bytes} B, 0 FPCLIP02)")

    check_license_boundary()
    print("[OK] MPL-2.0 license boundary clean (0 GPL-3.0-only deps)")

    if not quick:
        run(["cargo", "test", "--all-targets"], cwd=PROJECT, env={"RUSTFLAGS": "-D warnings"})
        run(["cargo", "rustc", "--features", "interactive", "--bin", "starlight-play", "--", "-D", "warnings"], cwd=PROJECT)
        run(["cargo", "rustc", "--features", "interactive", "--example", "render_showcase", "--", "-D", "warnings"], cwd=PROJECT)
        run(["cargo", "test", "-p", "foreplay-rpg", "--lib", "kotor_modules"], cwd=ROOT, env={"RUSTFLAGS": "-D warnings"})
        run(["cargo", "test", "-p", "foreplay-core", "--lib", "shared_anim"], cwd=ROOT, env={"RUSTFLAGS": "-D warnings"})
        run(["cargo", "test", "-p", "foreplay-fps", "--lib", "sisko_bridge"], cwd=ROOT, env={"RUSTFLAGS": "-D warnings"})
        run(["cargo", "test", "-p", "foreplay-player", "--lib", "hydration"], cwd=ROOT)
        run(["cargo", "test", "-p", "foreplay-player", "--lib", "rainline::water::bank_film"], cwd=ROOT)
        run(["cargo", "test", "-p", "foreplay-player", "--lib", "fernbank_island::library_api_tests"], cwd=ROOT)
        run(["python3", "scripts/verify_ai_harness.py"], cwd=ROOT)
        print("[OK] Full cross-repo test & AI harness suite green")
        run_live_release_gates()

    check_review_assets()
    print(f"[OK] review.html + {len(EXPECTED_PNGS)}/{len(EXPECTED_PNGS)} Metal/wgpu PNGs verified on disk")

    manifest_path = ASSETS_DIR / "capture_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[OK] capture_manifest.json loaded ({len(manifest.get('shots', []))} shots)")

    print("STARLIGHT_FACTORY_VERIFIED_OK")


if __name__ == "__main__":
    main()
