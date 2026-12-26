<div align="center">

# Foreplay Game Engine

**The AI-Native Rust & Three.js (`3JSE`) Game Engine, Godot 4-Compatible Studio, Zero-Export 3D Modeler, and SexOS Single-Address-Space GPU Runtime**

[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-orange?logo=rust)](https://www.rust-lang.org/)
[![wgpu 30](https://img.shields.io/badge/GPU-wgpu_30_%2B_SexOS_Satin-38BDF8)](crates/foreplay-render)
[![Godot 4 Parity](https://img.shields.io/badge/Godot_4-471_ClassDB_%2B_GDScript_2.0-A855F7)](PLAN.md)
[![Tests](https://img.shields.io/badge/Tests-563%2B_Passing_%2B_10%2F10_Gates-10B981)](HARNESS.md)
[![License](https://img.shields.io/badge/License-MPL--2.0_Runtime_%2F_GPL--3.0_Studio-F59E0B)](#copyleft-licensing-model-commercial-game-friendly)

<br/>

<img src="docs/assets/foreplay-hero-studio.jpg" alt="Foreplay Studio Obsidian & Chroma IDE — Real-time CWBVH8 + SVGF Path-Traced Viewport, SceneTree, Inspector & Shader Graph" width="100%" />

*Foreplay's **Studio Obsidian & Chroma** IDE: live hardware `wgpu` / SexOS Satin viewport, CWBVH8 + SVGF path-tracing, GPU-driven Meshlet culling, SceneTree, Inspector, Polyamour 3D modeler, and AI Harness in one unified native binary.*

</div>

---

> **Building a game or changing the engine?** Start with the
> [Foreplay AI field guide](docs/ai/README.md): the system lookup table,
> current pins, and the GAME vs ENGINE R&D contract are written for agents.

## Why Foreplay?

Modern game engines force you into painful trade-offs: **Unreal Engine 5** takes gigabytes and minutes to recompile; **Unity** locks you into C# GC pauses and proprietary runtime fees; **Godot 4** lacks native GPU path-tracing, integrated 3D sculpting, and AI-verifiable feel loops; and **Bevy** has no visual studio IDE or Godot ecosystem compatibility.

**Foreplay** fuses **19 modular Rust crates (`98,000+ LoC`, `563+` passing tests, `52` adversarial `proptest` suites, `10/10` verification gates)** into a single sub-second creative engine that runs everywhere — **macOS (Metal)**, **Linux / SteamOS (Vulkan)**, **Windows (DX12)**, **WebGPU / Three.js**, and **natively on SexOS** with zero-syscall GPU submission and zero-copy Single-Address-Space memory sharing.

| Capability | **Foreplay (`v1.1+`)** | Unreal Engine 5 | Unity | Godot 4 | Bevy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Native Rust + Sub-Second Hot-Reload** | **Yes** (`.dylib`/`.so` + `IrValue` state migration) | C++ (slow) | C# (GC) | GDScript / C++ | Rust (compile-bound) |
| **Godot 4 `ClassDB` + GDScript 2.0 + `GDExtension`** | **Yes** (471 classes, 444 builtins, 82-proc C ABI) | No | No | Native | No |
| **Zero-Export 120Hz 3D Modeler Live-Link** | **Yes** (Polymour / `poly://` & SexOS 0-Copy SAS) | Plugin / `.fbx` | `.fbx`/`.glb` | `.glb` reimport | External |
| **GPU Path-Tracer + CWBVH8 + SVGF + Radiance Cascades** | **Built-in** (`wgpu` + SexOS Satin) | Lumen (heavy) | HDRP (partial) | SDFGI / Lightmap | Plugin |
| **GPU-Driven Meshlet Indirect Culling** | **Built-in** (`WGSL_MESHLET_CULL_COMPUTE`) | Nanite | SRP Batcher | CPU / Cluster | Experimental |
| **Export to Standalone Three.js / `3JSE` TypeScript** | **One-Click** (Vite + WebGPU + Runtime Modifiers) | No | WebGL (huge) | WASM only | WASM only |
| **AI-Native `FeelSpec` Closed-Loop Verification** | **Built-in** (`foreplay-harness` + deterministic ticks) | No | No | No | No |
| **Zero-Syscall GPU & Zero-Copy SAS OS Integration** | **SexOS Native** (Satin GPFIFO + Syscall 90 GPUDirect) | POSIX/Win32 | POSIX/Win32 | POSIX/Win32 | POSIX/Win32 |

---

## The whole stack

These grow and move the world inside Foreplay. Each one also has a page of its own.

| | What it makes | |
| --- | --- | --- |
| **[Foreplay](https://github.com/xirtus/Foreplay)** | The game engine where all of these meet | You are here |
| **[Genny](https://github.com/xirtus/genny)** | People, from bones to skin | The people in your world |
| **[Fauna](https://github.com/xirtus/fauna)** | Animals, from bones to fur and feathers | The animals around them |
| **[Uvea](https://github.com/xirtus/uvea)** | Eyes for people and animals, grown and lit by real optics | What they look at you with |
| **[Flora](https://github.com/xirtus/flora)** | Trees, plants and forests | Where both can hide |
| **[Instinct](https://github.com/xirtus/instinct)** | How bodies move: walking, swimming, flying, faces | Moves people and animals |
| **[Eris](https://github.com/xirtus/eris)** | What people and animals want, and what they decide to do | Makes a lion hunt |
| **[MapSynth](https://github.com/xirtus/mapsynth)** | Materials grown from math, no photo textures | Bark, soil, rock |
| **[Tessera](https://github.com/xirtus/Tessera)** | A million small things, each at the detail you can see | Moss, leaves, stones |
| **[Iguazu](https://github.com/xirtus/iguazu)** | Particles that touch the world and stay where they land | Dust, spray, sparks |
| **[Neptune](https://github.com/xirtus/neptune)** | Water: oceans, rivers and waterfalls | Something to swim in |
| **[RockForge](https://github.com/xirtus/rockforge)** | Rocks that split, weather and crack | Something to climb |
| **[Miss Daisy](https://github.com/xirtus/missdaisy)** | Cars, suspension and driving | Something to drive |

Take one, or take Foreplay and have them all.

---

## Visual Tour of the Interface

### 1. Zero-Export 120Hz Polyamour Live-Link (`poly://` & SexOS Zero-Copy SAS)

<img src="docs/assets/foreplay-polyamour-livelink.jpg" alt="120Hz Zero-Export Polyamour Live-Link — Edit meshes on the left while the live path-traced game updates colliders and grind rails on the right" width="100%" />

Stop exporting `.glb` files just to tweak a ramp angle. Foreplay links directly to **Polymour** (`sex-3d`):
- **Sub-Object Modeling Inside or Alongside Your Game:** Exact Möller–Trumbore `[1] Vertex` / `[2] Edge` / `[3] Face` picking, `Alt+Click` quad edge-loop select, proportional editing (`O`), BVH sculpt brushes (`Grab`, `ClayStrips`, `Crease`, `Smooth`, `Inflate`, `Flatten`), Laplacian auto-rigging, and Smart UV2 lightmap packing.
- **Zero Momentum Loss Hot-Rebuild:** Moving a vertex or edge loop hot-rebuilds `RapierSpace3D` colliders and `"grind_edge"` `CatmullRomSpline3D` rails mid-frame while you keep playing.
- **Live Runtime Modifiers Everywhere:** Ship procedural modifier stacks and morph targets directly inside native Rust builds **and** exported Three.js (`src/polyamour_runtime.ts`) web games.

---

### 2. SexOS Single-Address-Space (SASOS) GPU Supremacy

<img src="docs/assets/foreplay-sexos-sas-pipeline.jpg" alt="SexOS Non-POSIX Rust Single-Address-Space GPU Pipeline vs Legacy POSIX macOS/Windows/Linux" width="100%" />

On macOS, Windows, and Linux, game engines lose massive latency to POSIX VFS copies, kernel page caches, TCP/IPC serialization, and per-submit kernel GPU `ioctl` calls. On **SexOS**, Foreplay unlocks a completely different hardware architecture (`crates/foreplay-render/src/sexos_gpu.rs`):

```mermaid
flowchart LR
    NVMe["NVMe SSD\n(Meshlets + CWBVH8 + 8K UDIM)"] -->|"Syscall 90 OP_LEND\n0 CPU Bounce Copies"| BAR1["BAR1 VRAM\n(Shared GpuMemory Cap)"]
    Polymour["Polymour 3D\n(Same GLOBAL_VAS)"] -->|"PKU Read/Write Cap\n0-Copy Live-Link"| BAR1
    BAR1 --> Satin["SexOS Satin + Bobbin\n8-Stage GPFIFO Frame Batch"]
    Satin -->|"VOLTA_USERMODE_A Doorbell\n0 Syscalls / Frame"| GPU["NVIDIA Ampere GPU\nCWBVH8 + Wavefront PT + SVGF"]
    GPU -->|"GpuMemory Cap\n0-Copy Scanout"| Silk["Silk Compositor\n120Hz UiIR Display"]
```

- **Zero-Syscall Frame Submission (`SatinFrameBatch` + `UsermodeSubmitRing`):** Batches all 8 Foreplay GPU stages (`MeshletCull` → `ClusteredForwardPlus` → `WavefrontRayGen` → `CwbvhIntersect` → `RestirDi` → `SvgfTemporal` → `SvgfATrous` → `AgxPresent`) into a single Ampere pushbuffer with inline `0x280`-byte `SatinRootTable` uploads and rings `VOLTA_USERMODE_A` directly from user space (**0 syscalls per frame**).
- **80-Byte Compressed 8-Wide BVH (`Cwbvh8`) + Persistent `TlasBlasCache`:** Matches `sex-3d::gpu::cwbvh::CwbvhNode` bit-for-bit, slashing BVH bandwidth by ~2.5× while caching static BLASes across frames.
- **GPUDirect NVMe → BAR1 Streaming (`GpuDirectAssetStreamer`):** Uses SexOS syscall 90 IOMMU lends to stream meshlets and textures straight into VRAM with zero CPU RAM bounce copies.
- **Single-Address-Space Zero-Copy Studio Bus (`SasStudioBus`):** Shares live geometry, `Moan` audio stems, `Splicy` cutscene EDLs, and `Silk` scanout surfaces across domains in one `GLOBAL_VAS` with hardware PKU enforcement and O(1) capability revocation.

> Read the full engineering deep dive & competitive optimization roadmap in [`docs/GPU_AND_SEXOS_SAS_REPORT.md`](docs/GPU_AND_SEXOS_SAS_REPORT.md).

---

### 3. Studio Obsidian & Chroma IDE Workspaces

Foreplay ships with **8 full-screen workspaces**, **7 bottom docks**, and **5 workflow modals** powered by `egui 0.36` + `egui_dock` + `ZeroCopyViewportBridge` (native GPU texture binding at 120Hz with zero CPU readback):

| Workspace | What You Build There |
| :--- | :--- |
| **`2D` Viewport** | `CanvasItem` batching, 2D SDF lighting & real-time shadows, `TileMap` Wang/bitmask autotiling, skeletal 2D polygons. |
| **`3D` Viewport** | Clustered Forward+ PBR, GPU-driven `GpuMeshletCuller`, CWBVH8 + SVGF Path-Tracer, Radiance Cascades GI, 64-bone skinning. |
| **`Polyamour` Modeler** | Integrated half-edge sub-object modeling, BVH sculpting, auto-rigging, and live `"grind_edge"` semantic tagging. |
| **`Script` IDE** | Quad-frontend editor with GDScript 2.0 LSP (`GdLspAnalyzer`), sub-second Rust `.dylib`/`.so` hot-reload, TypeScript/JS, and `GDExtension`. |
| **`Shader` Graph** | Node-based `VisualShaderGraph` + `.gdshader` → WGSL / SPIR-V live compiler with instant viewport preview. |
| **`Three.js / 3JSE` Studio** | Live preview & one-click Vite + TypeScript + WebGPU export preserving runtime Polyamour modifiers and splines. |
| **`AI Harness`** | Declarative `FeelSpec` assertions, deterministic frame stepping, SSIM/PSNR visual diffs, and automated gameplay verification. |
| **`Port Diff`** | Clean-room `PortFaithful` physics/rendering side-by-side verifier for porting classic engines & games. |

---

## REA Cloning Program — Unreal Canvas AI Map & Content Builder

Epic's Unreal Engine 5.9 ships **Unreal Canvas** (experimental): a shared
agentic workspace where humans and AI generate and refine images, video, 3D
meshes, Gaussian splats and audio from prompts, reference media or a live UE
scene, organised as canvases, cards, decks, graphs and agent conversations.
The editor bridge sends viewport captures, render passes, live
colour/depth/normal/object-mask streams, selected assets and spatial
annotations, and editor tools (via Unreal MCP) can import/place generated
content back into the level ([Epic overview](https://dev.epicgames.com/documentation/unreal-engine/unreal-canvas-overview-in-unreal-engine)).

Foreplay's plan is to **REA (reverse-engineer-anything) that map/content
building workflow and clone it natively into Foreplay** as an original
Rust/egui/WebGPU **AI map and content-building workspace** — spec-first and
clean-room, no Epic code or assets copied — built on `foreplay-editor`,
`foreplay-harness` (MCP), `foreplay-atlas` (diegetic AI director),
`foreplay-ai`, `foreplay-render`, `foreplay-ir`, `foreplay-export` and
Foreplay's PCG/procedural map systems. This is our path to AI-driven map
building inside our own engine, not a wrapper around Unreal. Full plan:
[docs/ports/unreal-canvas/README.md](docs/ports/unreal-canvas/README.md).

---

## Code Examples

### Write Gameplay in GDScript 2.0 (Godot 4 Compatible)

```gdscript
extends CharacterBody3D

@export var grind_speed: float = 18.0
@export var jump_velocity: float = 9.5

func _physics_process(delta: float) -> void:
    if not is_on_floor():
        velocity.y -= 24.0 * delta
    if Input.is_action_just_pressed("jump") and is_on_floor():
        velocity.y = jump_velocity
    move_and_slide()
```

### Or Drop Straight into Zero-Overhead Rust + GPU Meshlet Culling

```rust
use foreplay_render::{
    build_meshlets, Frustum, GpuMeshletCuller, PerspectiveCamera3D, WgpuRenderDevice,
};
use bevy_math::Vec3;

// Partition geometry into 64-vertex / 124-triangle Micro-Nanite meshlets
let meshlets = build_meshlets(&positions, &indices);

// Cull frustum + normal cones directly on the GPU (Metal / Vulkan / DX12 / WebGPU)
let gpu = WgpuRenderDevice::new_or_fallback();
let cam = PerspectiveCamera3D::new(Vec3::new(0.0, 2.0, 6.0), 60.0, 16.0 / 9.0);
let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());

let (indirect_draws, hw_accelerated) =
    GpuMeshletCuller::cull_to_indirect_draws(&gpu, &meshlets, &frustum, cam.position);
```

### Or Batch a Zero-Syscall SexOS Satin Frame (`0` Syscalls / Frame)

```rust
use foreplay_render::{
    Cwbvh8, ForeplaySatinStage, SatinFrameBatch, SatinRootTable, SatinStageDispatch,
    TlasBlasCache, UsermodeSubmitRing,
};

let mut accel = TlasBlasCache::new();
accel.upsert_mesh(mesh_id, &scene_triangles); // Cached 80-byte CWBVH8 BLAS

let batch = SatinFrameBatch::build(stage_dispatches, semaphore_va, frame_index);
let mut ring = UsermodeSubmitRing::new(64, work_submit_token);
ring.submit_batch(pushbuf_gpu_va, &batch); // Rings VOLTA_USERMODE_A: 0 kernel syscalls!
```

---

## 30-Second Quick Start

[Foreplay Project Review](docs/PROJECT_REVIEW.md) brings plans, reports, visual evidence, trajectory logs, and current checkout activity into one live dashboard. [Open the local dashboard](http://127.0.0.1:8767/).

For a new Rust game, [start with an editable Foreplay template](docs/FOREPLAY_GAME_STARTER.md).
The guide lists the existing playable references and the remaining work for
the all-in-one sandbox.

```bash
# 1. Clone the repository
git clone https://github.com/xirtus/Foreplay.git
cd Foreplay

# 2. Launch the interactive Studio Obsidian & Chroma IDE (hardware wgpu)
cargo run -p foreplay-editor -- --gui

# 3. Run all 563+ unit, integration & 52 adversarial proptest suites across all 19 crates
cargo test --workspace

# 4. Run all 10 automated end-to-end verification gates (<1s)
cargo run -p foreplay-harness -- verify-all-gates
```

### Additional Modes & One-Click Packaging

```bash
# Headless smoke verification across all 8 IDE workspaces, 7 bottom docks & 5 modals
cargo run -p foreplay-editor -- --headless

# Standalone native player 6-stage hardware + TCP PIE IPC + FPCKEXEC + poly:// self-test
cargo run -p foreplay-player -- --self-test

# Build native macOS Universal2 (arm64 + x86_64) Foreplay.app, .dmg & .zip in dist/macos/
bash scripts/package-macos.sh

# Build native Linux x86_64 (SteamOS / Desktop) & ARM64 .tar.gz AppDirs and .deb packages
bash scripts/package-linux.sh
```

**6 + 1 Export Targets:** `macOS .app` · `Linux / SteamOS` · `Windows` · `SexOS .sexpkg` · `WASM WebGPU + PWA` · `Three.js / 3JSE Vite + TypeScript`

---

## Copyleft Licensing Model (Commercial Game Friendly)

Foreplay uses a **strict copyleft studio + commercial-friendly runtime** split (no MIT giveaway to Big Tech, zero royalties on your games):

- **Studio IDE, 3JSE Compiler, AI Harness, Atlas, Exporter, Verifier & Porting Suite (`GPL-3.0-only`):** `foreplay-editor`, `foreplay-threejs`, `foreplay-harness`, `foreplay-atlas`, `foreplay-porthost`, `foreplay-export`, and `foreplay-verifier`.
- **Engine Runtime, Player, GDExtension & Procedural 3D Crates (`MPL-2.0`):** `foreplay-ir`, `foreplay-core`, `foreplay-polyamour`, `foreplay-platform`, `foreplay-render`, `foreplay-physics`, `foreplay-audio`, `foreplay-net`, `foreplay-script`, `foreplay-gdscript`, `foreplay-gdext`, and `foreplay-player`.

---

## Key Documents

- [`docs/GPU_AND_SEXOS_SAS_REPORT.md`](docs/GPU_AND_SEXOS_SAS_REPORT.md) — Deep dive on GPU optimization, SexOS Single-Address-Space advantages over macOS/Windows/Linux, and how to overshadow Unreal/Unity/Godot/Bevy.
- [`PLAN.md`](PLAN.md) — Phases 0–21 master roadmap, crate DAG, C++-to-Rust idiom map, and verified exit gates.
- [`HARNESS.md`](HARNESS.md) — 3JSE-style Agent API surface, `FeelSpec` specification, and Carbon/Hydrogen verification gates.
- [`AGENTS.md`](AGENTS.md) — Multi-agent operating rules (Carbon vs. Hydrogen track boundaries).
