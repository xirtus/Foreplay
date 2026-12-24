# Foreplay R&D Architecture Report: Intel Neural Texture Compression (NTC) & Sculta Headless Agentic 3D Modeling

**Document Path:** `docs/ports/rd-ntc-and-sculta/01_architecture_report.md`  
**Target Engine:** Foreplay (`foreplay-render`, `foreplay-export`, `foreplay-polyamour`, `foreplay-harness`, `wgpu 30.0.2`, SexOS SASOS)  
**Upstream Repositories Audited:**
1. `GameTechDev/TextureSetNeuralCompressionSample` (Intel® Texture Set Neural Compression — GDC 2025, MIT License, archived)
2. `wrong-nebula/sculta` (`v0.4.8-dev` — Pure-Rust Headless Polyhedral Modeling Engine & MCP Server, `GPL-3.0-or-later`)

---

## Executive Summary & Go/No-Go Verdicts

| Technology | Verdict | Licensing Fit (Foreplay Boundary) | Recommended Foreplay Integration Path |
|---|---|---|---|
| **Intel NTC (Per-Pixel Fragment Inference)** | **NO-GO** (as default PBR path) | **MIT** (compatible with `MPL-2.0` `foreplay-render`) | Blocked on `wgpu 30.0.2` / WGSL by missing Cooperative Vectors (`dx::linalg` / `VK_NV_cooperative_vector`); scalar FP16 fallback costs ~2–4 ms on M-series/mid-dGPU and ~8–15 ms on Steam Deck/iGPU. |
| **Intel NTC (Compute-Decoded Storage / VT Cache)** | **GO (Tiered Hybrid)** | **MIT** → Clean-room WGSL `@compute` decoder in `foreplay-render` (`MPL-2.0`) | Store heavy 4K multi-map UE material packs as `.fntc` blobs inside `.fpck` (4.0× smaller than 5× BC6/BC7; **26.69 MiB** vs **106.67 MiB**), decode on-demand 256×256 VT tiles via WGSL `@compute` (`var<workgroup>` fits all **12.28 KiB** of FP16 MLP weights inside WebGPU's 16 KiB limit) into BC7/ASTC/RGBA8 physical cache; pair with **KTX2 (UASTC + Zstd)** for standard 1–3 map assets. |
| **Sculta Architecture (`Sculta-Pipe` + 4-Tool MCP + Transactional CoW Kernel)** | **STRONG GO (Clean-Room Adaptation)** | **`GPL-3.0-or-later`** — **NEVER** copy code into `MPL-2.0` `foreplay-polyamour`! Clean-room re-implement patterns in `foreplay-polyamour` (`MPL-2.0`) and wire MCP surface in `foreplay-harness` (`GPL-3.0-only`). | Upgrade `polyops 1/v2` to a declarative pipe DSL with semantic selectors (`top_rim`, `vertical`, `seam`), `Arc<PolyMesh>` O(1) CoW transactions + strict manifold/self-intersection certificates, delta-first `observe()`, progressive-disclosure 4-tool MCP (`eval`/`inspect`/`tx`/`export`), and zero-GPU studio PNG preview emitting directly into `.fscn` via `EditorCommand`. |

---

# Part I: Deep Analysis of Intel Texture Set Neural Compression (`TextureSetNeuralCompressionSample`)

## 1. Latent-Grid + MLP Architecture

Intel's GDC 2025 sample (`dino_danger`, `sdk/include/network/tsnc.h`, `sdk/src/network/tsnc.cpp`, `sdk/src/network/mlp.cpp`, `shaders/shader_lib/inference_utils.hlsl`) compresses an entire **multi-channel PBR material texture set jointly** rather than compressing each texture independently.

### 1.1 Joint 13-Channel Material Tensor (`shaders/shader_lib/common.hlsl`)
Instead of storing separate albedo, normal, roughness, metallic, AO, displacement, mask, and thickness maps, the decoder outputs a single 13-channel surface vector per texel (padded to 16 channels by `mlp::align_dimensions()` for hardware matrix alignment):

| Output Offset | Channels | Material Attribute |
|---|---:|---|
| `0` (`AO_OFFSET`) | 1 | Ambient Occlusion |
| `1..3` (`DIFFUSE_OFFSET`) | 3 | Base Color / Albedo RGB |
| `4` (`DISPLACEMENT_OFFSET`) | 1 | Height / Displacement |
| `5..6` (`MASK_OFFSET`) | 2 | Material / Detail Masks |
| `7` (`METALNESS_OFFSET`) | 1 | Metalness |
| `8..10` (`NORMAL_OFFSET`) | 3 | Tangent-Space Normal XYZ |
| `11` (`ROUGHNESS_OFFSET`) | 1 | Perceptual Roughness |
| `12` (`THICKNESS_OFFSET`) | 1 | Subsurface Scattering Thickness |
| `13..15` | 3 | Zero padding (16-lane alignment) |

### 1.2 Multi-Resolution BC1 Latent Pyramid (`TSNC::reload_network`)
For each material set `matID`, NTC stores **four BC1-compressed `Texture2DArray` latent grids** (`_LS0Texture`..`_LS3Texture`, format `BC1_RGB`, 4 bpp, 3 latent channels per texture):
- **High-res pair (`_LS0`, `_LS1`):** Full resolution (`4096×4096`, full mipchain) → 6 high-frequency latent features.
- **Half-res pair (`_LS2`, `_LS3`):** Half resolution (`2048×2048`, full mipchain) → 6 medium/low-frequency latent features.
- **Learned Sub-Texel UV Offsets (`_UVOffsetBuffer`):** Each of the 4 grids carries a per-material `float2` UV offset (`_UVOffsetBuffer[4 * matID + k]`), breaking BC1 4×4 block boundary alignment across the 4 grids so block artifacts decorrelate before entering the MLP.
- **Hardware Filtering:** All 4 latent grids are sampled with native hardware `SampleGrad(bc1_linear_clamp_sampler, float3(uv + offset_k, matID), uvDX, uvDY)`. This preserves hardware anisotropic filtering and mip selection at zero shader cost.
- **LOD Conditioning:** The 12 sampled latent scalars (`infVector[0..11]`) are concatenated with `infVector[12] = float16_t(compute_lod(uv, uvDX, uvDY))` (explicit mip-level conditioning) and 3 zero-padded lanes (`infVector[13..15]`), forming a **16-element `f16` input vector**.

### 1.3 Per-Material 3-Layer MLP Decoder (`models/michel/bc1_mip/mlp_0.bin`)
Direct binary inspection of the shipped `mlp_0.bin` asset (`23,640` bytes FP32) reveals the exact network topology (`nbMlp = 3`, `finalChannelCount = 13`, `finalBlockWidth = 1`):

| Layer | Raw Dimensions (`in → out`) | Aligned Dimensions (`align_dimensions`) | Activation | Weights (FP16) | Biases (FP16) | Total GPU Bytes (FP16) |
|---|---|---|---|---:|---:|---:|
| **MLP0** | `13 → 64` | `16 → 64` | `ReLU(x)` | 1,024 | 64 | 2,176 B |
| **MLP1** | `64 → 64` | `64 → 64` | `ReLU(x)` | 4,096 | 64 | 8,320 B |
| **MLP2** | `64 → 13` | `64 → 16` | Linear | 1,024 | 16 | 2,080 B |
| **Total** | — | — | — | **6,144** | **144** | **12,576 B (12.28 KiB)** |

**Critical Insight:** The entire MLP weight + bias footprint for a 4K 13-channel PBR material is only **12.28 KiB** in FP16—small enough to reside **entirely in GPU L1 cache or WGSL `var<workgroup>` shared memory** (WebGPU guarantees ≥ 16 KiB `maxComputeWorkgroupStorageSize`).

---

## 2. Empirical Compression Ratios: NTC vs. BC6/BC7 vs. ASTC vs. KTX2

Measured directly from the Git LFS object headers in `models/michel/` (4096×4096 with complete mipchains, 13 active channels packed into 5 RGBA textures in the baseline):

| Format / Packing | Per-Map Layout (4K + Mips) | Effective bpp (Total Set) | Bits / Channel / Texel (13 ch) | Disk Size | GPU VRAM Size | Ratio vs. Uncompressed | Ratio vs. 5× BC6/BC7 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Uncompressed RGBA8** (`tex0..4.tex_bin`) | 5 × 85.33 MiB | 160.0 bpp | 12.31 bpc | 426.67 MiB | 426.67 MiB | 1.0× | 0.25× |
| **BC6H / BC7 (5× RGBA)** (`tex0..4.bc6`) | 5 × 21.33 MiB (8 bpp ea) | 40.0 bpp | 3.08 bpc | 106.67 MiB | 106.67 MiB | 4.0× | 1.00× |
| **UE5 Standard 4-Map Pack** (BC7 Albedo + BC5 Norm + BC7 ORM + BC7 Disp/Mask) | 4 × 21.33 MiB (8 bpp ea) | 32.0 bpp | 2.46 bpc | 85.33 MiB | 85.33 MiB | 5.0× | 1.25× |
| **KTX2 (UASTC + Zstd)** (5 maps) | UASTC+Zstd on disk → BC7/ASTC4×4 in VRAM | 40.0 bpp (VRAM) | 3.08 bpc (VRAM) | ~48–68 MiB | **106.67 MiB** | 4.0× (VRAM) | 1.00× (VRAM) |
| **ASTC 6×6** (5 maps) | 5 × 9.48 MiB (3.56 bpp ea) | 17.8 bpp | 1.37 bpc | 47.41 MiB | 47.41 MiB | 9.0× | 2.25× |
| **Intel NTC (`bc1_mip`)** | 2×4K BC1 (10.67 MiB) + 2×2K BC1 (2.67 MiB) + MLP (23 KiB) | **10.0 bpp** | **0.77 bpc** | **26.69 MiB** (~18–22 MiB w/ Zstd) | **26.69 MiB** | **16.0×** | **4.00×** |

### Why NTC Beats KTX2/BC7 on Heavy UE Material Packs
1. **Cross-Channel Correlation:** In PBR assets, albedo, normal, roughness, AO, and height share strong spatial correlation (e.g., mortar grooves in brick appear simultaneously in albedo darkening, normal tilt, AO occlusion, roughness spike, and negative height). BC7/ASTC/KTX2 compress each map independently, wasting bits encoding the same edges 4–5 times. NTC's shared 12D latent space + MLP exploits cross-channel redundancy.
2. **VRAM Savings (Where KTX2 Cannot Help):** KTX2 UASTC+Zstd shrinks *download/disk size* by ~1.6×–2.2×, but **transcodes back to 8 bpp BC7/ASTC4×4 in VRAM**. On a 4K UE5 scene with 80 hero materials (~8.5 GiB in BC7), KTX2 still OOMs an 8 GiB GPU or Steam Deck, whereas NTC keeps the resident footprint at **~2.1 GiB**.

---

## 3. Shader Inference Cost & Wave-Coherent Pipeline Architecture

### 3.1 Exact Arithmetic Cost per Pixel
- **Aligned MLP (`16 → 64 → 64 → 16`):**
  - Layer 0: `16 × 64 = 1,024` FMAs
  - Layer 1: `64 × 64 = 4,096` FMAs
  - Layer 2: `64 × 16 = 1,024` FMAs
  - **Total:** **6,144 FP16 FMAs (12,288 FLOPs) + 144 bias adds + 128 `max(x, 0)` ReLUs + 4 BC1 `SampleGrad` fetches** per decoded pixel.
- **Weight Memory Traffic (Uncached):** `6,144 × 2 B = 12,288 B` per thread if divergent across `matID`, or **~384 B/thread amortized** if all 32 lanes in a wave share the same `matID` (100% L1/shared-memory broadcast).

### 3.2 Intel's Visibility-Buffer + 2-Pass Tile Classification (`shaders/Classification/`)
Intel's sample avoids running NTC in a standard forward fragment shader (where overdraw and mixed-material 2×2 quads destroy wave coherence). Instead, it uses a **4-stage compute pipeline**:
1. **`VisibilityPass.graphics`:** Rasterizes only `uint32` visibility IDs (`primitiveID`). Zero overdraw on inference.
2. **`Classification/FirstPass.compute` (`[numthreads(8, 4, 1)]` = 32-lane wave):** Uses `WaveActiveMin(matID) == WaveActiveMax(matID)` to partition screen tiles into:
   - **Uniform tiles** (`_UniformTileBufferRW`): all 32 pixels share one `matID` → dispatched directly with `main`.
   - **Complex/mixed tiles** (`_ComplexTileBufferRW`): multiple `matID`s → counted per-`matID` in `_MLPUsageBufferRW`.
3. **`Classification/SecondPass.compute`:** Compacts pixels from complex tiles into homogeneous 32-pixel buckets per `matID` (`_IndexedTilesBufferRW`), dispatched with `main_repacked`.
4. **`MaterialPass.compute` (or `GBuffer/Inference.compute`):** Runs `sample_latent_space_bc1` + `mlp_evaluation` with **100% wave-uniform `matID`**, followed immediately by fused PBR lighting (`evaluate_bsdf_data` + `evaluate_lighting`) to avoid writing a fat 13-channel G-Buffer to VRAM.

### 3.3 Cooperative Vectors vs. Standard ALU Fallback
| Execution Path | Hardware Mechanism | Register Pressure | Est. 1440p Cost (3.69M VisBuffer pixels, 0 overdraw) |
|---|---|---|---|
| **DX12 CoopVec (`dx::linalg::MulAdd`) / `VK_NV_cooperative_vector`** | Intel XMX (Lunar Lake/Battlemage), NVIDIA Tensor Cores, AMD WMMA; `MATRIX_LAYOUT_MUL_OPTIMAL` pre-swizzled weights | Low (hardware vector/matrix registers) | **~0.2–0.5 ms** |
| **Standard FP16 ALU Fallback (`inference_utils.hlsl:130–169`)** | Unrolled scalar `fma(f16, f16, f16)` loops; `pongMemoryA[64]` + `pongMemoryB[64]` | **Very High** (~64–80 32-bit VGPRs; limits occupancy to 25–50%) | **~1.8–3.5 ms** (M4/M5, RTX 4070) · **~7–14 ms** (Steam Deck RDNA2 / iGPU / WebGPU) |
| **On-Demand Compute VT Tile Decode (256×256 tile = 65,536 texels)** | WGSL `@compute` with `var<workgroup>` weights (12.28 KiB) + `vec4<f16>` `dot()` | Moderate (tiled output, 0 overdraw, amortized across frames) | **~0.08–0.25 ms per 256×256 page** (only on cache miss / camera pan!) |

---

## 4. Exact Feasibility in `foreplay-render` (`wgpu 30.0.2`)

### 4.1 Platform Matrix for WGSL NTC Decoder
| Target Backend | `SHADER_F16` (`enable f16;`) | `TEXTURE_COMPRESSION_BC` (BC1) | `SUBGROUP` (Wave Uniformity) | Cooperative Vectors in `wgpu 30` | WGSL `@compute` VT Tile Decoder Feasibility |
|---|---|---|---|---|---|
| **macOS (Metal / Apple Silicon)** | Yes (native FP16 2× rate) | Yes (macOS supports BC1–BC7) | Yes (`simd_min`/`simd_max`) | No (Metal has `simdgroup_matrix`, not exposed in WGSL) | **HIGH** — fast FP16 + 32 KiB threadgroup memory |
| **Linux / Steam Deck (Vulkan)** | Yes (`VK_KHR_shader_float16_int8`) | Yes | Yes (`subgroupMin`/`Max`) | No (`VK_NV_cooperative_vector` not in `wgpu 30`) | **HIGH** — fast FP16 + 32–64 KiB shared memory |
| **Windows (DX12)** | Yes (SM 6.2+) | Yes | Yes (`WaveActiveMin`/`Max`) | No (DX12 SM 6.9 CoopVec not in `wgpu 30`) | **HIGH** — fast FP16 + 32 KiB groupshared |
| **WebGPU (Chrome / Safari / Firefox)** | Optional (`shader-f16` feature; fallback `f32` needed) | Desktop only (`texture-compression-bc`); Mobile uses ASTC | Experimental (`subgroups`) | No | **MEDIUM** — requires `f32` shader variant + ASTC/RGBA8 latent fallback on mobile WebGPU |
| **SexOS (`sexos_gpu.rs` / `sexgpu-nv` + `sex-satin`)** | Yes (Ampere native FP16) | Yes (NV hardware BC1) | Yes (Warp 32) | **YES (Native Bypass!)** — Ampere `mma.sync` / Tensor Core kernels via `sex-satin` pushbuffer | **SUPREME** — can run *both* WGSL VT decode AND native zero-syscall Tensor Core VisBuffer inference + Syscall 90 GPUDirect NVMe→BAR1 streaming |

### 4.2 WGSL Implementation Mechanics (`var<workgroup>` Shared-Memory MLP)
In WGSL (`foreplay-render/src/ntc_decoder.wgsl`), we avoid Intel's scalar `StructuredBuffer<float16_t>` per-lane reads by cooperatively staging the entire **12.28 KiB** MLP into `var<workgroup>` once per `@workgroup_size(8, 8, 1)` (64-thread) tile:

```wgsl
enable f16; // Guarded by runtime feature check; generate f32 fallback via naga/template

const MLP0_W_LEN: u32 = 16u * 64u / 4u; // 256 vec4<f16> (2,048 B)
const MLP1_W_LEN: u32 = 64u * 64u / 4u; // 1,024 vec4<f16> (8,192 B)
const MLP2_W_LEN: u32 = 64u * 16u / 4u; // 256 vec4<f16> (2,048 B)

var<workgroup> wg_w0: array<vec4<f16>, 256>;
var<workgroup> wg_w1: array<vec4<f16>, 1024>;
var<workgroup> wg_w2: array<vec4<f16>, 256>;
var<workgroup> wg_b0: array<vec4<f16>, 16>;
var<workgroup> wg_b1: array<vec4<f16>, 16>;
var<workgroup> wg_b2: array<vec4<f16>, 4>;
// Total workgroup storage: 12,576 bytes (< 16,384 B WebGPU minimum limit!)
```

- Using `vec4<f16>` `dot()` cuts loop iterations by 4× and maps to dual-issue FP16 FMA/dot instructions on Metal, RDNA, and Ampere.
- **No `SampleGrad` needed in VT tile decode:** When decoding a fixed mip level `mip` of a 256×256 physical page, `textureSampleLevel(ls_tex, linear_sampler, uv + offset, f32(mip))` works natively in `@compute` across all `wgpu` backends including WebGPU!

---

## 5. Recommended `.fpck` Hybrid Architecture: Pairing NTC with KTX2/BC7

### 5.1 Go / No-Go Decision
- **NO-GO** on replacing standard forward/clustered PBR texture sampling with live per-pixel NTC fragment inference on `wgpu 30`.
- **GO** on a **Two-Tier Texture Asset Pipeline** inside `.fpck` (`foreplay-export/src/archive.rs`) and `foreplay-render/src/textures.rs`:

```mermaid
flowchart TD
    UE["4K UE5 Material Pack (Albedo + Normal + ORM + Height + SSS)"] --> CLASS{"Channel Count & Resolution?"}
    CLASS -- "1–3 maps or <= 1K UI/Icons" --> KTX2["Tier 1: KTX2 (UASTC + Zstd)"]
    CLASS -- "4+ PBR maps at 2K/4K (Hero Materials)" --> FNTC["Tier 2: .fntc (4x BC1 Latent + FP16 MLP + Zstd)"]
    KTX2 --> FPCK[".fpck Archive (Version 2 TOC + Codec Tag)"]
    FNTC --> FPCK
    FPCK --> LOAD["foreplay-render Asset Streamer"]
    LOAD -- "KTX2" --> TRANS["CPU/GPU Transcode -> BC7 / ASTC 4x4"]
    LOAD -- ".fntc (Desktop/WebGPU)" --> VTC["WGSL @compute VT Page Decoder (256x256 -> BC7/RGBA8 Cache)"]
    LOAD -- ".fntc (SexOS sexgpu-nv)" --> TENSOR["Native Satin Tensor-Core VisBuffer Inference (Zero VT Cache)"]
```

### 5.2 `.fpck` Integration Spec
1. **Bump `FPCK_CURRENT_VERSION` (backward-compatible v2 TOC flags) or convention-based extensions:**
   - `textures/*.ktx2`: Standard single/dual/triple textures (UI, decals, 1K/2K props, skyboxes) stored as **KTX2 UASTC + Zstd** (transcoded at load to BC7 on desktop, ASTC 4×4 on mobile/Apple Silicon, ETC2/RGBA8 fallback).
   - `materials/*.fntc`: Joint PBR material sets (4K UE Megascans / Fab packs with ≥ 4 maps) stored in a single deterministic binary container:
     - Header: magic `b"FNTC"`, version `u16`, `channel_mask: u32` (maps output slots 0..15 to Albedo/Normal/ORM/Height/Emissive/SSS), `base_width/height`, `uv_offsets: [[f32; 2]; 4]`.
     - Payload: Zstd-compressed `mlp_fp16` (~12 KiB) + 4 mipmapped BC1 latent pyramids (2× full-res + 2× half-res = ~26.7 MiB raw, ~18–22 MiB Zstd).
2. **Offline Encoder Tooling (Non-Runtime):** Intel's repo ships *only* the inference runtime (not the PyTorch trainer; Intel's trainer was closed/separate, while NVIDIA's open-source `RTX-Neural-Texture-Compression` SDK uses a similar multi-res latent-grid + MLP design). Foreplay should build a clean-room offline compressor CLI (`foreplay-export` / optional Python/Burn/Candle GPU trainer) that ingests UE5/glTF 4K material folders and emits `.fntc` blobs, falling back automatically to KTX2 UASTC+Zstd when offline training isn't requested.
3. **Runtime Memory Budget Win:** A 4K UE5 level with 50 hero materials drops from **~5.3 GiB** (BC7) to **~1.33 GiB** (`.fntc` latent resident) + **256 MiB** fixed physical VT cache = **~1.58 GiB total VRAM**—fitting comfortably on 8 GiB laptops, Steam Deck, and WebGPU!

---

# Part II: Deep Analysis of `wrong-nebula/sculta`

## 6. Architecture & Philosophy: Why Sculta Outperforms Headless Blender for AI Agents

Sculta (`v0.4.8-dev`) is a pure-Rust (`f64` double-precision) headless 3D polyhedral modeling engine specifically engineered for **AI agent token efficiency, geometric determinism, and zero-GPU verification**. Across 12 frontier LLMs (67 paired trials vs. stock headless Blender 5.3 `bpy`), Sculta achieves:
- **95.5%–100% Pass@3** vs. **79.1%** for `bpy` (+16.4 pp)
- **3.49×–15.5× fewer completion tokens** (median `115` `o200k` tokens vs. `644` for `bpy`)
- **~77×–89× faster cold-start** (`15.3 ms` 8-model suite vs. `1,306.8 ms` for Blender)
- **~1.7 MB native / ~0.8 MB WASM** binary with **6–14 MB RSS** (vs. 953 MB / 223 MB for Blender)

### 6.1 Crate Topology
- **`sculta-core`:** Double-precision `PolyMesh`, semantic `FaceSelector`/`EdgeSelector`, BVH-localized tolerance-guided CSG booleans (`LocalPatch` + exact CDT `split_tri_arrangement` + incremental self-intersection & manifold certificates), `Scene` with `O(1)` `Arc<CachedPart>` copy-on-write snapshots, `MeshInvariants`, `extract_features` (planes, bores, symmetry, wall thickness), Layer A craftsmanship lint + pairwise contact graph (`INTERSECTING`, `CONTACT`, `NEAR_GAP`, `DISJOINT`), pure-Rust zero-GPU 4-view software PNG rasterizer (~2.8 ms at 512×512 with branchless SSAO-lite + silhouettes) and vector SVG drafter, plus `.glb`/`.step`/`.3mf`/`.stl`/`.obj` codecs.
- **`sculta-lang`:** Two dialects (`Sculta-Pipe` declarative pipeline and `Sculta-DSL` positional compact), compiled `SPEC_PIPE` (~485 `o200k` tokens), progressive `spec_topic()` on-demand docs, and embedded `grammar/sculta_pipe.gbnf` for constrained decoding.
- **`sculta-mcp`:** Stdio JSON-RPC 2.0 MCP server (`2024-11-05`) with **4 tools in ~723–900 `o200k` tokens**, opt-in `--root DIR` filesystem confinement, 16 MiB frame cap, and `--log` JSONL session journaling.
- **`sculta-server` / `sculta-wasm`:** Optional hardened HTTP/1.1 microservice and zero-dependency WASM/Edge runtime.

---

## 7. Headless MCP Server Architecture & Tool Catalog

Sculta's single most transferable innovation for `foreplay-harness` is **Extreme MCP Schema Discipline + Progressive Disclosure + Fused Multi-Output Turns**:

| MCP Tool | Arguments | Design Pattern & Token Impact |
|---|---|---|
| **`eval`** | `code`, `strict=true`, `out?[]`, `part?`, `scene?`, `size?`, `view?` | Embeds the entire ~485-token `SPEC_PIPE` grammar directly in the tool description. **Fused 1-turn execution:** evaluates script, runs strict manifold gate (auto-rolling back on error), auto-lints (0 tokens on clean builds), exports files in `out[]`, and returns any `.png` previews **inline as base64 image blocks**. Cuts median agent turns across 100 scenes from **6.0 → 1.0**! |
| **`inspect`** | `topic?`, `part?`, `lint?` | **Progressive disclosure:** Advanced ops (`deform`, `curves`, `uv`, `normals`, `remesh`, `scene`) cost **0 base prompt tokens** until requested via `inspect(topic=...)`. Also exposes single-part compiled CAD features (`-82.4%` tokens vs full dump) and Layer A craftsmanship lint + assembly contact graph. |
| **`tx`** | `action` (`checkpoint`\|`rollback`\|`undo`\|`reset`), `tag?` | O(1) `Arc`-backed branching snapshots covering geometry, groups, instances, scalar variables, and active unit. |
| **`export`** | `path?`, `paths?[]`, `part?`, `scene?`, `size?`, `view?` | Batched multi-format export (`.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.svg`, `.blend`, `.png` with `quad\|front\|back\|right\|left\|top\|iso` camera views). |

### Key Agent-UX (AX) Patterns Worth Stealing Verbatim (Conceptually)
1. **Delta-First `observe()`:** Instead of dumping the full scene tree on every call (which bloats context on 10+ part scenes), `observe()` emits a compact diff of only created/modified/deleted parts (`-77.8%` tokens on incremental edits; `~166` tokens median).
2. **Inline Usage Hints on Error (`op_usage_hint`):** When an agent calls an advanced topic op with wrong arguments, the error message embeds the 1-line signature directly, saving an entire `inspect(topic=...)` round-trip.
3. **Zero-Token Clean Lint (`--critique`):** Craftsmanship checks (wall thickness, non-manifold edges, floating/intersecting parts via pairwise contact graph) run automatically and emit **0 extra tokens** when clean, surfacing only actionable diagnostics when broken.
4. **Strict Argument Validation Before Mutation:** Unknown kwargs trigger Levenshtein `"did you mean '...'"` hints; type mismatches fail cleanly before touching scene state.

---

## 8. Geometry, Modeling & Worldbuilding Primitives

### 8.1 Solving the Topological Naming Problem (`selector.rs`)
LLMs constantly fail when editing meshes by raw integer face/edge indices (which shift after every bevel or boolean). Sculta replaces integer indices with **composable semantic selectors**:
- **Face selectors:** `top`, `bottom`, `front`, `back`, `left`, `right`, `sides`, `max_z`/`min_z`, `z>val`, `tag:<name>`, `op:<id>`, `normal(dir, tol)`, plus boolean combinators `And`/`Or`/`Not`.
- **Edge selectors:** `vertical`, `horizontal`, `top_rim`, `bottom_rim`, `outer_rim`, `sharp(min_deg)`, `seam` (intersection loop from the most recent boolean!), `boundary`, `on_faces(F)`, `between(F1, F2)`.
- Every operator propagates lineage face tags (`top`, `bottom`, `hole`, `bevel`, `side`), so `box | cut(cyl) | bevel(seam, 0.05)` works reliably without ever mentioning a vertex index.

### 8.2 Parametric & Worldbuilding Primitives (`SPEC_PIPE`)
- **Solids & Profiles:** `box`, `cyl`, `cone`, `sphere`, `icosphere`, `torus`, `pipe`, `revolve`, `extrude2d(..., holes=...)`, `loft`, `sheet`, `gear`, `arc_tube`, `tube`, `thread`, `text3d`.
- **Operations & Modifiers:** `add`/`cut`/`intersect` (with `at=[(x,y,z),...]` batch placement), `mirror`, `array`, `radial`, `shell`, `solidify`, `subsurf(crease=...)`, `bevel`, `extrude`, `inset`, `deform("bend"|"twist"|"taper"|"curve"|"lattice")`, `bezier`/`nurbs`/`sweep`, `unwrap` (LSCM + MikkTSpace tangents), `vcolor` (procedural AO/gradient/sun baking), `decimate` (QEM), `remesh` (Surface Nets voxel heal), `bisect`.
- **Relational Spatial Placement (Crucial for Worldbuilding!):**
  - `| on(base)` — drops part flush onto `base`'s max-Z surface (no manual arithmetic errors!).
  - `| align(axis, min|center|max, val)` and `| align_z0(z)` — exact boundary alignment.
  - `clearance(a, b)` (BVH exact 3D distance) and `section(part, z)` (2D cross-section area/loops).
- **Multi-Part World Assembly & Instancing:**
  - Hierarchical `group("pavilion/drum", ["a", "b"], pivot="base")`
  - Lightweight `inst(proto, at=[...], rot=[...], scale=[...], group=...)` sharing one `Arc<PolyMesh>` prototype (O(1) RAM, 1-line observe summary, shared glTF mesh)
  - `decal_anchor(name, size, at, normal, up, mode)` for projected decals/stickers
  - `_tmp` local variables + Pythonic list comprehensions (`[box(...) for (x,z) in pairs]`) + reusable `def f(a=1) = expr` macros for procedural kitbashing!

### 8.3 Session & State Model (`scene.rs`)
- **`BTreeMap<String, Arc<CachedPart>>`:** Every part is an immutable `Arc` wrapping the mesh, `MeshInvariants`, manifold/self-intersection certificates, and lazy `OnceLock` caches (`overlap`, `self_ix`, `sealed_cavities`, `features`).
- **Isolated `SceneTransaction`:** `eval_script` captures a `SceneTransaction` (snapshot + revision + history) *outside* the user's `undo_stack` so an in-script `undo()` or runtime invariant failure cannot corrupt atomic rollback.
- **Localized CSG + Certificates (`boolean.rs`):** For kitbashing/worldbuilding chains (20–100 boolean cuts/unions), `LocalPatch` restricts triangulation/classification to a padded AABB window around the tool, keeping untouched faces bit-identical and carrying fingerprint-keyed manifold & self-intersection certificates so `O(n²)` chains drop to `O(n)`.

---

## 9. Adaptation Plan: Bringing Sculta's Best Ideas into `foreplay-polyamour` + `foreplay-harness`

### 9.1 Licensing Guardrail (Non-Negotiable)
Per `AGENTS.md`:
- `foreplay-polyamour` is **`MPL-2.0`** (runtime crate). **Zero code** may be copied from `wrong-nebula/sculta` (`GPL-3.0-or-later`). Every geometry/DSL enhancement in `foreplay-polyamour` MUST be a **100% clean-room Rust implementation** inspired solely by the architectural patterns above.
- `foreplay-harness` is **`GPL-3.0-only`**, and owns the MCP JSON-RPC server (`crates/foreplay-harness/src/rpc.rs`).

### 9.2 What Foreplay Already Has vs. What to Add

Foreplay already has strong foundations:
- `foreplay-polyamour`: `PolyMesh`, `HalfEdgeMesh`, `PolyScene`, `polyops 1` + `parse_polyops_v2`, `PolyamourSemanticAttributes` (`grind_edge`, `sharp_crease`, `uv_seam`, `collision_convex`, `collision_trimesh`, `walkable_nav`), level-design primitives (`primitive_quarterpipe`, `primitive_stair_set`), and a SAH BVH AgX path tracer (`pathtracer.rs`).
- `foreplay-harness`: `HarnessRpcServer` with `foreplay/observe`, `foreplay/insert_node`, `foreplay/batch`, `foreplay/undo`, `foreplay/redo`, `foreplay/export_fscn`, and `foreplay/polyamour_ops_v2` (which already routes mutations through `EditorCommand::SetProperty`!).

### 9.3 Concrete 4-Phase Integration Roadmap into `.fscn` Worlds

```mermaid
flowchart LR
    AGENT["AI Agent (MCP Client)"] --> MCP["foreplay-harness MCP (4-Tool Compact Mode + Legacy BRP)"]
    MCP -- "eval(code, strict, out[])" --> DSL["foreplay-polyamour::pipe_dsl (Clean-Room PolyPipe)"]
    DSL --> KERNEL["PolyScene CoW (Arc<PolyMesh> + Semantic Selectors + Manifold Gate)"]
    KERNEL -- "Compile Game Bundle" --> SEM["semantic_tags (Colliders, NavMesh, Grind Splines, UV2)"]
    KERNEL -- "Zero-GPU Preview" --> RAST["Fast 4-View Software/Pathtracer PNG (Inline Base64)"]
    SEM -- "Strictly via EditorCommand::Batch" --> IR["foreplay-ir Active Scene (.fscn)"]
    IR --> EXPORT["foreplay/export_fscn + .fpck"]
```

#### Phase 1: `foreplay-polyamour` Clean-Room `PolyPipe` DSL & Semantic Selectors (`MPL-2.0`)
1. **Unify `PolyamourSemanticAttributes` with Geometric Selectors (`selector.rs`):** Extend `foreplay-polyamour/src/semantic_tags.rs` with clean-room `FaceSelector` (`Top`, `Bottom`, `Sides`, `MaxY`/`MinY` — note Foreplay/Godot/glTF uses **Y-up**!, `Tag`, `Normal`, boolean combinators) and `EdgeSelector` (`Vertical`, `TopRim`, `Sharp`, `Seam`, `Between`). Automatically tag `grind_edge` on `top_rim` of quarterpipes/ledges and `walkable_nav` on `top` faces!
2. **Declarative `PolyPipe` (`polyops 3`):** Layer a clean-room pipe syntax (`ramp = quarterpipe(2, 4, 8) | align_y0(0) | bevel(top_rim, 0.04) | tag_edges(top_rim, "grind_edge") | tag_faces(top, "walkable_nav")`) with relational worldbuilding ops (`| on(floor)`, `| align(axis, min|center|max, val)`, `inst(proto, at=[...], rot=[...])`, list comprehensions, and `def` kitbash macros).
3. **`Arc<PolyMesh>` CoW `PolyScene` + `MeshInvariants` Gate:** Wrap `PolyObject::base_mesh` in `Arc<PolyMesh>` with O(1) snapshot cloning, watertight/non-manifold verification, and `clearance(a, b)` / assembly contact-graph lint (`INTERSECTING`, `CONTACT`, `NEAR_GAP`, `DISJOINT`) so AI agents never produce floating props or z-fighting walls in `.fscn` levels.

#### Phase 2: Headless Worldbuilding Bridge into `foreplay-ir` `.fscn` (`EditorCommand`)
Every named part, group, and `inst(...)` from `PolyPipe` compiles deterministically into `foreplay-ir` scene nodes **strictly via `EditorCommand::Batch`** (preserving full Editor undo/redo):
- `group("city/plaza")` → `Node3D` hierarchy in `.fscn`.
- Named `PolyObject` → `MeshInstance3D` (with `polyamour_ops` script property + baked mesh/UV2 resource) + automatic `StaticBody3D` / `CollisionShape3D` child generated from `compile_polyamour_game_bundle()` (`collision_convex` / `collision_trimesh`), plus `NavigationRegion3D` from `walkable_nav` and skate `Path3D` from `grind_edge`!
- `inst(lamp_post, at=[...])` → `MultiMeshInstance3D` (or shared-mesh `MeshInstance3D` instances) in `.fscn` for O(1) VRAM/scene-size world dressing.
- `decal_anchor(...)` → `Decal` node in `.fscn`.

#### Phase 3: Compact 4-Tool Agentic MCP Profile in `foreplay-harness` (`GPL-3.0-only`)
Alongside the existing 27 fine-grained `foreplay/*` BRP JSON-RPC methods in `crates/foreplay-harness/src/rpc.rs`, expose a **token-budgeted (< 950 `o200k` tokens) MCP Tool Profile** (`--mcp-compact` / `tools/list`):
1. **`foreplay_eval`:** Executes `PolyPipe` + scene/world statements transactionally into `HarnessSession` (via `EditorCommand`), auto-rolls back on invariant/manifold errors, runs zero-token clean assembly lint, optionally emits `.fscn`/`.glb` in `out[]`, and returns a **delta-first `observe()` diff** + **inline 4-view PNG preview** (rendered headlessly via `foreplay-polyamour::pathtracer` or a fast CPU software depth/SSAO rasterizer so it works in driverless CI/Docker!).
2. **`foreplay_inspect`:** Progressive-disclosure topic docs (`poly_deform`, `world_kitbash`, `semantic_tags`, `feel_spec`, `gdscript`), single-node/part geometric feature summary, or full craftsmanship + contact-graph lint.
3. **`foreplay_tx`:** Named `checkpoint` / `rollback` / `undo` / `reset` wrapping `HarnessSession`'s `EditorCommand` history + `PolyScene` CoW snapshots.
4. **`foreplay_export`:** Batched export of `.fscn`, `.fpck`, `.glb`, `.threejs`, or multi-view `.png` snapshots.

#### Phase 4: Security & Constrained Decoding
- Add Sculta-style `--root DIR` / `FOREPLAY_MCP_ROOT` symlink-resolving path confinement to `foreplay-harness` before exposing headless MCP to autonomous agents.
- Ship an embedded `poly_pipe.gbnf` grammar via `foreplay/spec` so local/open-weights models (Qwen, Llama, Gemma) can generate zero-syntax-error 3D worlds for Foreplay.

---

## Summary of Actionable Next Steps

1. **`foreplay-render` + `foreplay-export` (Track A/D):** Implement `.fntc` container spec + WGSL `@compute` `var<workgroup>` FP16/FP32 VT tile decoder alongside KTX2 UASTC+Zstd in `textures.rs` and `archive.rs` (v2 TOC). Reserve direct VisBuffer Tensor-Core NTC inference for SexOS `sexos_gpu.rs`.
2. **`foreplay-polyamour` (Track A, `MPL-2.0` clean-room):** Implement Y-up `FaceSelector`/`EdgeSelector`, `Arc<PolyMesh>` CoW transactions, `MeshInvariants` + contact-graph lint, and `PolyPipe` (`on()`, `align()`, `inst()`, `group()`).
3. **`foreplay-harness` (Track D, `GPL-3.0-only`):** Add the 4-tool progressive-disclosure MCP profile (`foreplay_eval`, `foreplay_inspect`, `foreplay_tx`, `foreplay_export`) with fused inline PNG previews, delta-first `observe()`, `--root` sandboxing, and automatic `EditorCommand` emission to `.fscn`.
