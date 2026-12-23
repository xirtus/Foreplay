# Tessera second-backend probe — Wave O G3aa (v1)

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave O **G3aa** — try wgpu GL/Vulkan on this macOS host or document the
explicit unsupported fallback.
**Status:** **NO second-backend GPU-driven Tessera frame.** T-01 is **not closed**; T01-13
("non-Apple backend or explicit unsupported fallback") stays **NOT_MEASURED**. No core
engine code or feature was changed.

Authoritative numbers: [`receipt.json`](receipt.json) (SHA-256 in [`receipt.sha256`](receipt.sha256)),
file digests in [`manifest.json`](manifest.json). Per-run receipts and logs are under
[`runs/`](runs/); compile logs under [`logs/`](logs/).

## Verdict in one table

| Path | Adapter | Device | Minimal compute readback | Minimal render readback | 1M DAG GPU-driven view |
|---|---|---|---|---|---|
| Metal, default build (reference) | Apple M5 / Metal | OK | **PASS** | **PASS** | **PASS** — reproduces G3n hashes exactly |
| Vulkan, `wgpu/vulkan-portability` + MoltenVK 1.4.2 | Apple M5 / Vulkan / MoltenVK 1.4.2 | OK | **PASS** | **PASS** | **FAIL** — MoltenVK MSL compile error in hierarchy-culler compute shader |
| Vulkan, CPU-selected VisBuf capability fallback | same | OK | **PASS** | **PASS** | **FAIL** — MoltenVK MSL compile error in VisBuf raster shader (not GPU-driven) |
| GL/GLES, `wgpu/angle` + host Electron ANGLE | ANGLE (Apple, Apple M5, OpenGL 4.1 Metal - 91.7) / Gl / OpenGL ES 3.0.0 (ANGLE 2.1.25848) | only with `downlevel_webgl2_defaults` limits | **FAIL** — compute/storage limits all 0 | **PASS** | not attempted (no compute capability) |

The adapter exists, but neither non-Metal backend can run the GPU-driven Tessera compute
path on this host/build. This is **not** a cross-backend frame receipt; no gate is flipped.

## 1. Compile-time gate (what "support not compiled in" means here)

The engine workspace still pins `wgpu = "30.0.2"` with default features
([`Cargo.toml:57`](../../../Cargo.toml)) and the device init is plain
`wgpu::Instance::default()` with `force_fallback_adapter: false`
([`wgpu_backend.rs:1609-1616`](../../../crates/foreplay-render/src/wgpu_backend.rs)).

In wgpu 30.0.2 on Apple the default feature set gives **Metal only**
(`Instance::enabled_backend_features()` = `Backends(METAL)`). The opt-ins are not the
names one might assume:

* Vulkan on Apple requires **`wgpu/vulkan-portability`** (→
  `wgpu-core/vulkan-portability` → `wgpu-core-deps-apple/vulkan-portability` →
  `wgpu-hal/vulkan`). Plain `wgpu/vulkan` maps to Windows/Linux/Android only.
* GL/GLES on Apple requires **`wgpu/angle`** (→ `wgpu-core/angle` →
  `wgpu-core-deps-apple/angle` → `wgpu-hal/gles`). Plain `wgpu/gles` is not compiled for
  Apple.

The standalone probe therefore opts in per build; no engine manifest was edited.

`runs/default-all/receipt.json` (compile-time `Backends(METAL)`) records the exact
`request_adapter` errors:

* Vulkan: `No suitable graphics adapter found; ... vulkan support not compiled in ...`
* GL: `No suitable graphics adapter found; ... gl support not compiled in ...`

## 2. Vulkan via MoltenVK — adapter + minimal readbacks pass, GPU-driven 1M fails

Built with `--features vulkan-portability` (feature set `Backends(VULKAN | METAL)`).
Runtime on this host: Homebrew Vulkan loader (`DYLD_LIBRARY_PATH=/opt/homebrew/lib`) and
MoltenVK 1.4.2 ICD (`/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json` via
`VK_DRIVER_FILES`/`VK_ICD_FILENAMES`; the loader also auto-discovers it with only
`DYLD_LIBRARY_PATH` set — see `runs/vulkan-loader-only-autodiscovered-moltenvk`).
Without the loader the exact failure is `missing Vulkan entry points`
(`dlopen(libvulkan.dylib ... no such file)`), see `runs/vulkan-portability-no-loader`.

Adapter (`runs/vulkan-moltenvk-1m/receipt.json`):

* `name: Apple M5`, `backend: Vulkan`, `driver: MoltenVK`, `driver_info: 1.4.2`,
  `device_type: IntegratedGpu`, `vendor: 4203`, `device: 452985354`, subgroup 4..32.
* Adapter limits: `max_compute_workgroup_size_x 1024`,
  `max_storage_buffers_per_shader_stage 31`, `max_compute_workgroup_storage_size 32768`,
  `max_buffer_size 4294967295`.
* Device requested successfully on the first attempt
  (`stable_desired_features__raised_limits`), no validation error in the minimal tests.

Minimal readbacks match the Metal reference byte-for-byte:

* compute `w[i] = 3*w[i] + 1` over 256 u32 → readback SHA-256
  `538b7db3936aef9c447b129b975538c4b7a05869113e10f4589c7a75a346a908` (== expected == Metal)
* render fullscreen triangle, `[0.25, 0.5, 0.75, 1.0]` on `Rgba8Unorm` → uniform
  `[64,128,191,255]`, readback SHA-256
  `41579a8914f35e22ff6b363be418f3e119496facbb7657f99c99967d2f108e17` (== Metal)

### The failure — MoltenVK shader compile in `NaniteClusterHierarchyCullerGpu::new`

The 1M DAG is built and the identity pool is created; the probe then constructs the GPU
hierarchy culler. Its compute pipeline fails in MoltenVK's MSL compilation (naga WGSL
validation had passed). `MVK_CONFIG_LOG_LEVEL=4` in `runs/vulkan-moltenvk-1m/run.log`:

```
[mvk-error] VK_ERROR_INITIALIZATION_FAILED: Shader library compile failed (Error code 3):
program_source:561:27: error: use of undeclared identifier 'gl_WorkGroupSize'
        uint _77_stride = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
program_source:589:9: error: no matching function for call to 'spvArrayCopyFromConstantToThreadGroup'
        spvArrayCopyFromConstantToThreadGroup(_77.elements, _99((*spvDescriptorSet0.m_42)._m0._m0));
...
[mvk-error] VK_ERROR_INITIALIZATION_FAILED: Compute shader function could not be compiled into pipeline.
```

wgpu maps that to `DeviceError::Unexpected` / device lost
(`[probe-device-lost] reason=Unknown message=Unexpected error variant (driver implementation is at fault)`).
The next `create_buffer_init` for `nanite_hierarchy_frame_uniforms` then sees an invalid
buffer and panics:

```
Failed to get mapped range for buffer created with mapped_at_creation: MapRangeError("Validation Error

Caused by:
  Buffer with 'nanite_hierarchy_frame_uniforms' label is invalid
")
```

Exact run: [`runs/vulkan-moltenvk-1m/run.log`](runs/vulkan-moltenvk-1m/run.log) (receipt
written because the probe catches the panic and records it). The shader source is
`NANITE_HIERARCHY_CULL_WGSL` in `crates/foreplay-render/src/nanite_cluster_gpu.rs`
(uses a workgroup array `wg_planes` and a workgroup copy). This is a
MoltenVK/SPIRV-Cross MSL emission problem, not a missing wgpu feature flag.

### CPU-selected capability fallback (also fails, not GPU-driven)

To isolate the rest of the compressed VisBuf GPU path, the probe also runs: CPU hierarchy
cull (`hierarchical_cull_clusters_top_down`) → `TesseraDagVisBufSelection` →
`HardwareCompressedVisBufPipeline::execute` (CPU-uploaded work items; this is **not**
the GPU-driven cull/produce path). It, too, fails in MoltenVK MSL compile — this time the
compressed VisBuf raster shader:

```
[mvk-error] VK_ERROR_INITIALIZATION_FAILED: Shader library compile failed (Error code 3):
program_source:361:35: error: no viable conversion from 'float4[8]' to 'spvUnsafeArray<float4, 8>'
        spvUnsafeArray<float4, 8> _754 = _709._m0;
```

(`runs/vulkan-moltenvk-cpu-selected-fallback-1m/run.log`; receipt error is the later
invalid `nanite_compressed_raster_uniforms` buffer panic.) So there is no working
Vulkan-compressed-VisBuf fallback in this build either.

## 3. GL/GLES via wgpu's GL backend (ANGLE)

Built with `--features angle` (`Backends(GL | METAL)`). On macOS wgpu-hal GLES loads
`libEGL.dylib` by filename (no libEGL in the default dyld paths), so with no ANGLE
libraries: `gl drivers/libraries could not be loaded`; the debug log says
`Instance::new: failed to create Gl backend: InstanceError { message: "unable to open libEGL", ... }`
(`runs/angle-no-libegl/run.log`).

This host has no system ANGLE, but some installed Electron/CEF apps bundle ANGLE
`libEGL.dylib` + `libGLESv2.dylib`. Pointing `DYLD_LIBRARY_PATH` at the VidBee Electron
bundle Libraries directory gives an adapter:

* `name: ANGLE (Apple, Apple M5, OpenGL 4.1 Metal - 91.7)`, `backend: Gl`,
  `driver_info: OpenGL ES 3.0.0 (ANGLE 2.1.25848 git hash: 59f3324df832)`.
* **GLES 3.0 only**, so the adapter reports zero compute capability:
  `max_compute_workgroups_per_dimension 0`, `max_compute_workgroup_size_x 0`,
  `max_compute_invocations_per_workgroup 0`, `max_compute_workgroup_storage_size 0`,
  `max_storage_buffers_per_shader_stage 0`, `max_storage_buffer_binding_size 0`.
* Default and fallback-limit device requests fail with:
  `Limit 'max_compute_workgroups_per_dimension' value 65535 is better than allowed 0`.
* Requesting `wgpu::Limits::downlevel_webgl2_defaults()` produces a device. Then:
  * **render readback PASSES** — same uniform `[64,128,191,255]`, same SHA-256 as Metal
    (`41579a89…`);
  * **compute readback FAILS** — `validation_error`:
    `In Device::create_bind_group_layout, label = 'probe_min_compute_bgl' Too many bindings of type StorageBuffers in Stage ShaderStages(COMPUTE), limit is 0, count was 1. Check the limit max_storage_buffers_per_shader_stage passed to Adapter::request_device`.

Three further host ANGLE bundles were tried with the same result (all ES 3.0, compute
limits 0): `runs/angle-other-host-bundles/{obs-cef,ik-product-manager,bionic}/receipt.json`.

A GL adapter therefore exists, but only because app-bundled dylibs were borrowed via
`DYLD_LIBRARY_PATH`; it is GLES 3.0 and has no compute shaders/storage buffers. Tessera's
GPU-driven hierarchy cull, VisBuf raster/shade and work-item produce all require compute,
so GL cannot run it.

## 4. What is safe to claim / safe fallback

* **Default Metal path is the only working GPU-driven Tessera path here.** The probe's
  Metal 1M run (`runs/default-all`) reproduces the G3n receipt exactly: selected 4096 /
  519,658 tris / visited 15,210 / by-lod `[2840,200,75,981]` / covered 114,396 px /
  identity `0x365700ccda0f82f7` / rgba8 `0x4bbdd0e26f5805f5` / depth `0xf82540e5c1c87093`.
  It is the safe capability fallback and is unchanged.
* **Vulkan/MoltenVK is a valid adapter + device for basic compute and render** (both
  minimal readbacks equal Metal), but its driver cannot compile the Tessera WGSL → MSL
  compute shaders; the GPU-driven view fails before any frame is submitted.
* **GL/ANGLE is render-only at best on this host** (downlevel WebGL2 limits); no compute.
* `T01-13`, `t01_closed`, and the scorecard are **not** changed by this probe. Vulkan
  via MoltenVK is still the same Apple M5 via Metal underneath, so even a success would
  not be an independent non-Apple GPU proof.

No engine source, manifest, or feature was changed. Everything lives in the new
standalone probe workspace `scripts/probe/tessera_second_backend` (own `[workspace]`)
plus the new orchestrator `scripts/probe/tessera_second_backend_probe.py`.

## 5. Reproduce

```sh
# full matrix, isolated target dir, writes runs/ + logs/ under this directory
CARGO_TARGET_DIR=/tmp/foreplay-tessera-second-backend-target \
  python3 scripts/probe/tessera_second_backend_probe.py

# one backend / one shape (the binary is built by the orchestrator)
TARGET=/tmp/foreplay-tessera-second-backend-target/release/tessera-second-backend-probe
DYLD_LIBRARY_PATH=/opt/homebrew/lib \
VK_DRIVER_FILES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json \
  "$TARGET" --out /tmp/probe-vk --backend vulkan \
  --stacks 700 --slices 720 --width 1024 --height 576 --warmup 1
```

The probe has no engine changes and does not need a window or a surface
(`compatible_surface: None`). The 1M framing is the G3n primary view (index 18:
`dist=radius*10`, fov 15°, err 1.0 px) at 1024×576, same as
`foreplay-render/examples/tessera_gpu_driven_visbuf.rs`.

## 6. Evidence map

| path | what |
|---|---|
| `receipt.json` / `receipt.sha256` | combined verdict, all measured values + exact errors |
| `manifest.json` | digest list for every evidence/source file |
| `runs/default-all/` | Metal reference: adapter, minimal readbacks, full 1M GPU-driven result + PNG |
| `runs/vulkan-portability-no-loader/` | Vulkan compiled in, loader missing → exact adapter error |
| `runs/vulkan-loader-only-autodiscovered-moltenvk/` | loader only; MoltenVK auto-discovered; minimal only |
| `runs/vulkan-moltenvk-1m/` | Vulkan adapter + minimal PASS; 1M hierarchy-culler MSL compile failure |
| `runs/vulkan-moltenvk-cpu-selected-fallback-1m/` | CPU-selected VisBuf fallback fails on raster shader MSL compile |
| `runs/angle-no-libegl/` | GL compiled in, no libEGL → exact adapter error |
| `runs/angle-host-electron-minimal/` | ANGLE adapter, downlevel device, render PASS, compute FAIL |
| `runs/angle-other-host-bundles/` | three more host ANGLE bundles, all ES 3.0 / compute 0 |
| `logs/build-*.log` | cargo build logs for default / vulkan-portability / angle |

## 7. Limits (do not overstate)

* No cross-backend GPU-driven frame. No T-01 closure. T01-13 remains NOT_MEASURED.
* Vulkan via MoltenVK uses the same Apple M5 Metal GPU underneath — not an independent
  non-Apple device.
* The GL adapter relies on third-party app-bundled ANGLE dylibs found on this host (not
  installed or fetched by this probe) and is ES 3.0 without compute.
* Minimal readbacks are verification-only (map_async + poll); no steady-state,
  zero-readback or frame-time claim. Host was under load (many parallel builds/authors);
  timings are host wall only and not a performance result.
* No presentation / on-screen frame was attempted.
