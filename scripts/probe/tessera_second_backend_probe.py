#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Wave O G3aa — run the Tessera second-backend probe matrix on this macOS host.

Standalone probe crate: scripts/probe/tessera_second_backend (own cargo workspace).
No engine crate or engine feature is changed. CARGO_TARGET_DIR defaults to
/tmp/foreplay-tessera-second-backend-target (isolated from the repo target/).

Phases (all build in the same isolated target dir, one after another, because Cargo
replaces target/release/<bin> when wgpu feature flags change):

  default-all            plain `cargo build`: Metal baseline + compile-time errors for GL/Vulkan
  vulkan-portability     `--features vulkan-portability`: without ICD / without loader / MoltenVK 1M
  angle                  `--features angle`: without libEGL / with a host Electron ANGLE bundle
  swift-shader (opt)     Vulkan software ICD fallback, small DAG only

Each run writes runs/<label>/{receipt.json,receipt.sha256,run.log,run_meta.json}
(+ gpu_driven_primary.png when the GPU-driven view ran).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "scripts" / "probe" / "tessera_second_backend"
OUT = ROOT / "docs" / "design" / "tessera-second-backend-probe-v1"
RUNS = OUT / "runs"
LOGS = OUT / "logs"
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", "/tmp/foreplay-tessera-second-backend-target"))
BIN = TARGET / "release" / "tessera-second-backend-probe"

MOLTENVK_DIR = Path("/opt/homebrew/etc/vulkan/icd.d")
MOLTENVK_ICD = MOLTENVK_DIR / "MoltenVK_icd.json"
BREW_LIB = Path("/opt/homebrew/lib")

# ANGLE dylibs ship inside the Electron/CEF bundles of some installed apps (not a
# system framework and not installed by this probe). Try the first existing one.
ANGLE_BUNDLE_CANDIDATES = [
    Path("/Applications/VidBee.app/Contents/Frameworks/Electron Framework.framework/Versions/A/Libraries"),
    Path("/Applications/OBS.app/Contents/Frameworks/Chromium Embedded Framework.framework/Versions/A/Libraries"),
    Path("/Applications/IK Product Manager.app/Contents/Frameworks/Electron Framework.framework/Versions/A/Libraries"),
]

SWIFTSHADER_ICD_CANDIDATES = [
    Path("/Applications/VidBee.app/Contents/Frameworks/Electron Framework.framework/Versions/A/Libraries/vk_swiftshader_icd.json"),
    Path("/Applications/OBS.app/Contents/Frameworks/Chromium Embedded Framework.framework/Versions/A/Libraries/vk_swiftshader_icd.json"),
]

DROP_ENV = (
    "VK_DRIVER_FILES",
    "VK_ICD_FILENAMES",
    "VK_LOADER_DRIVERS_SELECT",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
    "WGPU_BACKEND",
    "WGPU_ADAPTER_NAME",
)


def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for k in DROP_ENV:
        env.pop(k, None)
    env["CARGO_TARGET_DIR"] = str(TARGET)
    if extra:
        env.update(extra)
    return env


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def cargo_build(features: str | None, tag: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"build-{tag}.log"
    cmd = ["cargo", "build", "--release", "--offline", "--locked"]
    if features:
        cmd += ["--features", features]
    print(f"[build] {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with log.open("w") as f:
        f.write(f"$ {' '.join(cmd)}\n# cwd={CRATE} CARGO_TARGET_DIR={TARGET} started={now()}\n\n")
        f.flush()
        p = subprocess.run(cmd, cwd=CRATE, env=clean_env(), stdout=f, stderr=subprocess.STDOUT)
        f.write(f"\n# exit={p.returncode} elapsed_s={time.time() - t0:.1f}\n")
    if p.returncode != 0:
        print(f"[build] FAILED (see {log})", flush=True)
        sys.exit(1)


def probe(label: str, probe_args: list[str], env_extra: dict[str, str] | None = None) -> dict:
    outdir = RUNS / label
    if outdir.exists():
        shutil.rmtree(outdir)
    outdir.mkdir(parents=True)
    env = clean_env(env_extra)
    cmd = [str(BIN), "--out", str(outdir), "--label", label, *probe_args]
    log = outdir / "run.log"
    print(f"[run] {label}: {' '.join(probe_args)}", flush=True)
    t0 = time.time()
    with log.open("w") as f:
        f.write(f"$ {label}: {cmd}\n# cwd={ROOT} started={now()}\n")
        for k in DROP_ENV:
            f.write(f"# env {k}={env.get(k)!r}\n")
        f.write("\n")
        f.flush()
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        f.write(f"\n# exit={p.returncode} elapsed_s={time.time() - t0:.1f}\n")
    meta = {
        "label": label,
        "command": cmd,
        "cwd": str(ROOT),
        "env": {
            k: env.get(k)
            for k in sorted(set(DROP_ENV) | set((env_extra or {}).keys()))
        },
        "exit_code": p.returncode,
        "elapsed_s": round(time.time() - t0, 2),
        "started_utc": now(),
    }
    (outdir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    receipt_path = outdir / "receipt.json"
    if not receipt_path.exists():
        print(f"[run] {label}: no receipt (exit {p.returncode}); see {log}", flush=True)
        return {}
    return json.loads(receipt_path.read_text())


def phase_summary(receipt: dict, name: str) -> dict:
    for p in receipt.get("phases", []):
        if p.get("backend") == name:
            return p
    return {}


def main() -> int:
    assert Path("/tmp/foreplay-tessera-second-backend-target") == TARGET or TARGET.exists()
    RUNS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1. default build
    cargo_build(None, "default")
    default_receipt = probe(
        "default-all",
        ["--backend", "all", "--stacks", "700", "--slices", "720",
         "--width", "1024", "--height", "576", "--warmup", "1"],
    )

    # ------------------------------------------------------------------ 2. Vulkan portability
    cargo_build("vulkan-portability", "vulkan-portability")
    # loader not on the dyld search path either -> see the compile-vs-runtime distinction
    probe("vulkan-portability-no-loader", ["--backend", "vulkan", "--skip-dag"])
    # loader present only: the Homebrew Vulkan loader auto-discovers the Homebrew
    # MoltenVK ICD (it is in the loader's compiled-in icd.d search path).
    probe(
        "vulkan-loader-only-autodiscovered-moltenvk",
        ["--backend", "vulkan", "--skip-dag"],
        env_extra={"DYLD_LIBRARY_PATH": str(BREW_LIB)},
    )
    # Homebrew Vulkan loader + MoltenVK ICD -> the actual attempt at the 1M DAG view
    if MOLTENVK_ICD.is_file():
        probe(
            "vulkan-moltenvk-1m",
            ["--backend", "vulkan", "--stacks", "700", "--slices", "720",
             "--width", "1024", "--height", "576", "--warmup", "1"],
            env_extra={
                "VK_DRIVER_FILES": str(MOLTENVK_ICD),
                "VK_ICD_FILENAMES": str(MOLTENVK_ICD),
                "DYLD_LIBRARY_PATH": str(BREW_LIB),
                # capture MoltenVK's MSL compile error text in run.log (the GPU-driven path
                # fails with VK_ERROR_INITIALIZATION_FAILED, see README)
                "MVK_CONFIG_LOG_LEVEL": "4",
                "TESSERA_PROBE_LOG_UNCAPTURED": "1",
            },
        )
        # CPU-selected capability fallback (NOT the GPU-driven path): CPU hierarchy cull ->
        # compressed VisBuf GPU raster/shade pipeline, isolated in its own process because the
        # failed culler shader invalidates the first device.
        probe(
            "vulkan-moltenvk-cpu-selected-fallback-1m",
            ["--backend", "vulkan", "--cpu-selected-fallback", "--stacks", "700",
             "--slices", "720", "--width", "1024", "--height", "576", "--warmup", "0"],
            env_extra={
                "VK_DRIVER_FILES": str(MOLTENVK_ICD),
                "VK_ICD_FILENAMES": str(MOLTENVK_ICD),
                "DYLD_LIBRARY_PATH": str(BREW_LIB),
                "MVK_CONFIG_LOG_LEVEL": "4",
                "TESSERA_PROBE_LOG_UNCAPTURED": "1",
            },
        )
    else:
        print(f"[skip] no MoltenVK ICD at {MOLTENVK_ICD}")

    # ------------------------------------------------------------------ 3. ANGLE / GL backend
    cargo_build("angle", "angle")
    probe("angle-no-libegl", ["--backend", "gl", "--skip-dag"])
    angle_dir = next((p for p in ANGLE_BUNDLE_CANDIDATES if (p / "libEGL.dylib").is_file()), None)
    if angle_dir is not None:
        gl_receipt = probe(
            "angle-host-electron-minimal",
            ["--backend", "gl", "--skip-dag"],
            env_extra={"DYLD_LIBRARY_PATH": str(angle_dir)},
        )
        gl_phase = phase_summary(gl_receipt, "gl")
        # The host ANGLE bundles expose GLES 3.0 only: adapter OK, device only with WebGL2
        # downlevel limits, and the compute readback fails (storage-buffer / compute limit 0).
        if gl_phase.get("minimal_ok") is True:
            # Adapter exists: try the GPU-driven DAG view (small first, then the 1M view)
            small = probe(
                "angle-host-electron-dag-small",
                ["--backend", "gl", "--stacks", "96", "--slices", "96",
                 "--width", "256", "--height", "144", "--warmup", "1"],
                env_extra={"DYLD_LIBRARY_PATH": str(angle_dir)},
            )
            sp = phase_summary(small, "gl")
            if sp.get("minimal_ok") and sp.get("dag_ok"):
                probe(
                    "angle-host-electron-dag-1m",
                    ["--backend", "gl", "--stacks", "700", "--slices", "720",
                     "--width", "1024", "--height", "576", "--warmup", "1"],
                    env_extra={"DYLD_LIBRARY_PATH": str(angle_dir)},
                )
    else:
        print("[skip] no host Electron/CEF ANGLE bundle found")

    print(f"[done] evidence under {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
