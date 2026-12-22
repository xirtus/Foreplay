# Wave R4: `ChrisColeTech/nxrs`, `openkumite`, `melee-pc` & `TheForceEngine` — Stage A Feature Audit & Stage C Clean-Room Architecture

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Stage C Implementations:**
> - [static_recomp_hal.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-porthost/src/static_recomp_hal.rs) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-porthost/src/lib.rs) (`GPL-3.0-only`, `foreplay-porthost::static_recomp_hal`)
> - [imuse.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-audio/src/imuse.rs) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-audio/src/lib.rs) (`MPL-2.0`, `foreplay-audio::imuse`)
> **Cleanup Status:** Temporary shallow clones under `/tmp/foreplay-research/wave_r4/` were deleted immediately after inspection.

---

## 1. Executive Summary & Licensing Quarantine Matrix

Wave R4 audited four upstream repositories spanning **pure-Rust static recompilation (`nxrs`)**, **deterministic `wgpu` + WASM 3D fighting rollback (`openkumite`)**, **big-endian PowerPC decomp-host shimming (`melee-pc`)**, and **interactive iMUSE music + sector rendering (`TheForceEngine`)**.

Per Foreplay's strict dual-license rule (`AGENTS.md`):
- **Runtime crates (`MPL-2.0`):** `foreplay-audio`, `foreplay-abilities`, `foreplay-physics`, `foreplay-core`, `foreplay-net`, `foreplay-render`, `foreplay-platform`, `foreplay-ir`, `foreplay-polyamour`, `foreplay-script`, `foreplay-gdscript`. **Zero GPL/unlicensed code may enter runtime crates.**
- **PortHost / Tooling crates (`GPL-3.0-only`):** `foreplay-porthost`, `foreplay-editor`, `foreplay-harness`, `foreplay-export`, `foreplay-verifier`.

| Repository | Subject & Scope | Upstream License | Foreplay Reuse Policy | Foreplay Target Crates |
| :--- | :--- | :--- | :--- | :--- |
| `ChrisColeTech/nxrs` | Pure-Rust Switch ARM64 AOT static recompiler + HLE OS/NVN-Vulkan/WASM64 runtime + experimental 3DS lane | `MIT` (third-party `RenHDrum` `MIT OR Apache-2.0`; no games/keys/firmware) | Direct `MIT`-compatible architectural blueprint for AOT dispatch, SVC routing & checked memory | `foreplay-porthost` (`GPL-3.0-only`), `foreplay-export` |
| `openkumite/openkumite` | Rust (`wgpu 30` + `winit 0.30` + WASM) 3D fighter engine (Tekken 3/TTT/T4, VF4, DOA2, Bloody Roar 1–3) with `ggrs` rollback | `MIT` (`LICENSE-MIT`; user supplies own disc images) | `MIT`-compatible reference for `DetMath` cross-platform determinism, `ggrs` packet hardening & BYO-disc manifest fingerprinting | `foreplay-abilities::duel`, `foreplay-net`, `foreplay-porthost` |
| `999sian/melee-pc` | Native PC/WebGPU (*Dawn*) port of *Super Smash Bros. Melee* (`doldecomp/melee` + `encounter/aurora`) | **Mixed:** `src/pc/` `GPL-3.0-or-later`; `extern/aurora/` `MIT`; `src/melee/` & `src/sysdolphin/` **Unlicensed** | **Behavioral/host-layer patterns only** (`src/pc/` big-endian `DISC_STRUCT`, `VIWaitForRetrace`, snapshot sections); zero game code copied | `foreplay-porthost` (`GPL-3.0-only`), `foreplay-abilities::duel` (clean-room spec) |
| `TheForceEngine/TheForceEngine` | *Dark Forces* / *Outlaws* 2.5D sector/portal engine + reverse-engineered `TFE_Jedi/IMuse` | `GPL-2.0` (`TFE_Jedi/` derived from LucasArts *Dark Forces*) | **Clean-room behavioral spec ONLY** for `foreplay-audio::imuse` (`MPL-2.0`); zero code/assets copied | `foreplay-audio::imuse` (`MPL-2.0`), `foreplay-render` (clean-room spec) |

---

## 2. Stage A: Upstream Repository Audits

### 2.1 `ChrisColeTech/nxrs` (`MIT`) — Switch ARM64 Static Recompiler & HLE Runtime

Inspected `Cargo.toml`, `LICENSE`, `README.md`, `docs/INTERFACES.md`, `src/translator/README.md`, `src/translator/runtime/cpu.h`, `src/translator/src/xlate/mod.rs`, `src/runtime/src/{cpu,mem,web,dispatch,svc,kernel,hostfn,rt,interp/mod}.rs`, `src/os/src/{lib,hle,svc,services/vi}.rs`, and `src/graphics/src/lib.rs`:

1. **Workspace & Package Architecture (`src/translator/`):**
   - Pure-Rust package loader (`package/`) reads dumped folders, plain/encrypted `.nsp`, `.xci` (including compressed NCA storage with LZ4/zero/plain runs in `compressed.rs`), `.nup` (with zstd 256 MiB LRU cache), homebrew `.nro`, update patches via BKTR indirect/AesCtrEx tables, and Switch 2 `ZBIC` segments (`loader/zbic.rs`) unpacked into standard zstd/unpacked `.text`.
   - `xlate/` + `aot/` lifts AArch64 instructions to C matching `mkw-recomp`'s generator byte-for-byte plus four critical additions (`src/translator/README.md`):
     1. Functions holding C++ `.eh_frame` LSDA landing pads are built resumable (`rt_sj_owner`) with every instruction labeled.
     2. Libunwind `jumpto` returns (`x30`/`sp` restored from non-frame registers) lower as `c->pc = x30` + indirect dispatch.
     3. Module entry points and `.text` relocation/untyped global symbols (e.g., MK8D `nndetailCryptoBignum*`) are added to AOT function seeds.
2. **Guest CPU ABI (`cpu.h` & `src/runtime/src/cpu.rs`):**
   - `#[repr(C, align(16))]` 1,024-byte `Cpu` struct verified by both C `_Static_assert` and Rust `offset_of!` tests: `x: [u64; 32]` (offset `0`), `sp` (`256`), `pc` (`264`), `nzcv` (`272`, bits `31..28`), `tpidr` (`280`), `tpidrro` (`288`), `excl_addr` (`296`), `excl_val` (`304`), `thread` (`312`), `fpcr` (`320`), `fpsr` (`328`), `excl_val_hi` (`336`), `sj` (`344`), `excl_seq` (`352`), and `v: [u128; 32]` (`512`).
   - Host FP state mirrors guest `FPCR.FZ` bit 24 into host `MXCSR` FTZ|DAZ (`0x8040`) on x86_64 or `fpcr` on AArch64 (`Cpu::sync_mxcsr`).
   - Exclusive monitor `rt_excl_mon` uses a $2^{16}$-bucket atomic sequence table to defeat ABA bugs on Switch 1 titles while allowing disablement for Switch 2 performance (`set_exclusive_monitor`).
3. **O(1) Indirect Dispatch & Iterative Coverage (`dispatch.rs`, `hostfn.rs`, `interp/mod.rs`):**
   - `dispatch::Table` allocates one `u32` slot per 4-byte guest instruction across `[lo, hi)` (storing `host_fn_addr - anchor` within a 4 GiB span, sealed read-only).
   - Slow-path dispatch resolves host functions (`hostfn::HOSTFN_BASE` + `16 * i`, aliases, `Force`/`Hle`/`Alias` overrides in `os/src/hle.rs`), setjmp owners (`sjlj`), or falls back to the instruction interpreter (`interp/mod.rs`).
   - Crucially, `interp/mod.rs` appends every unlifted module address plus a **4-instruction-word stamp** to `<data>/discovered.tsv` so subsequent `nxrs` builds lift those indirect-branch targets into native AOT code.
4. **Memory Model & WASM64 Target (`mem.rs`, `web.rs`):**
   - Desktop native uses `ADDRESS_LIMIT` (`1 << 39` Windows/Linux; `1 << 47` macOS above `libmalloc`'s reserved `63 GiB..448 GiB` region) and `MEM_WRITE_WATCH` dirty-page tracking for GPU pool synchronization.
   - Emscripten `wasm64` uses `NXRT_LAYOUT=compact` inside a 16 GiB linear memory (`web::LINEAR_LIMIT`), claiming pages from `sbrk` and tracking `P_FREE`/`P_NONE`/`P_READ`/`P_RW` in a 4 KiB software page table (`web.rs`).
5. **HLE Services & NVN-on-Vulkan (`svc.rs`, `os/src/svc.rs`, `os/src/services/vi.rs`, `graphics/`):**
   - `nxrt::svc::set_handler` / `set_fallback` dispatches Switch SVCs (`0x01` SetHeapSize, `0x04/0x05` Map/UnmapMemory, `0x06` QueryMemory, `0x0B` SleepThread, `0x1E` GetSystemTick at `19.2 MHz` Switch 1 / `31.25 MHz` Switch 2, `0x2C/0x2D` MapPhysicalMemory enforcing `ResultLimitReached`), logging unhandled SVCs/imports via `os/src/watch.rs` `gaps` instead of silent fake success.
   - `nxgfx` records NVN command memory and replays pipelines onto Vulkan (`vk/`) or WebGPU/WASM (`web/`), pre-warming pipeline caches and decoding ASTC/BC textures.

### 2.2 `openkumite/openkumite` (`MIT`) — Multi-Game `wgpu` + WASM Fighter & Rollback Engine

Inspected `Cargo.toml`, `LICENSE-MIT`, `README.md`, `crates/kumite_sim/src/{lib,detmath}.rs`, `crates/kumite_net/src/lib.rs`, `crates/kumite_game/src/lib.rs`, `crates/kumite_doa2/src/lib.rs`, and `app/src/netplay.rs`:

1. **Workspace Discipline & Zero-Panic Policy:**
   - Workspace `Cargo.toml` sets `unsafe_code = "deny"` and denies/warns on `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, and `dbg_macro` across all crates, paired with `fuzz/` targets for untrusted file/network parsing.
2. **Cross-Platform Bit-Exact Math (`kumite_sim::detmath`):**
   - Avoids `std::f32::{sin,cos,atan2,asin}` (whose ULP rounding differs across Windows/macOS/Linux/WASM) by routing all simulation trigonometry through pure-Rust `libm` (`DetMath` trait) and configuring `glam` with `features = ["libm", "scalar-math"]` so vector reductions execute in identical scalar order on desktop, mobile, and browser.
3. **Decoupled Simulation & BYO-Disc Packs:**
   - `kumite_sim`, `kumite_doa2`, `kumite_vf4`, and `kumite_game` contain zero GPU/windowing dependencies and run deterministic `60 Hz` fights headlessly (`BodyVolumes` hurt/push spheres passed in; move/frame state returned).
   - User-owned discs (PS1/PS2 CUE/BIN, CHD, CCD, ISO) are converted client-side into local `packs/` + `manifest.json` without shipping proprietary game data.
4. **Hardened `ggrs` Rollback & Wire Protocol (`kumite_net`, `app/src/netplay.rs`):**
   - `LobbyMsg::Hello` checks both `PROTOCOL` (`8`), `build` fingerprint, and converted `assets` manifest hash to prevent cross-version desyncs.
   - `ggrs_message` performs bounded `bincode` deserialization (`with_limit(64 * 1024)`) plus manual pre-validation (`ggrs_fields_ok`) rejecting out-of-range frames (`MAX_FRAME = 1 << 24`), oversized input RLE runs (`MAX_INPUT_BYTES = 16 KiB`), and forged peer disconnects before `ggrs` allocates.
   - `NetGame::checksum()` hashes full fight state (`Bout`, `TagGame`, `ForceState`) for `--net-synctest` rollback verification and live desync detection; `LossySocket` injects deterministic delay/jitter/loss for CI tests.

### 2.3 `999sian/melee-pc` (`GPL-3.0-or-later` Host / `MIT` `aurora` / Unlicensed Decomp) — Big-Endian PowerPC Host Shimming

Inspected `README.md`, `licenses/LICENSE.md`, `docs/{architecture,porting-notes}.md`, and `src/pc/{disc.h,vi.c,os.c,melee_state.h,net_snapshot.c}`:

1. **Strict Licensing Separation:**
   - Explicitly isolates `src/melee/` + `src/sysdolphin/` (unlicensed GameCube decomp, zero redistribution license) from original `GPL-3.0-or-later` host code (`src/pc/`, `tools/`, `platforms/`) and `MIT` `extern/aurora` (Dolphin SDK + WebGPU/Dawn over D3D12/Metal/Vulkan). Zero proprietary assets are bundled; retail NTSC-U `GALE01` rev 2 discs are read via `nod` and SHA-1 checked against Redump (`d4e70c064cc714ba8400a849cf299dbd1aa326fc`).
2. **Big-Endian Memory Model (`src/pc/disc.h`):**
   - Retail `.dat`/`.usd` archives remain big-endian verbatim inside `24 MiB` MEM1 (`0x80000000`) + `16 MiB` ARAM (`< 0x01000000`).
   - On macOS ARM64/PIE (where `4 GiB` `__PAGEZERO` prevents `MAP_32BIT`), `OSBaseAddress` shifts MEM1 into high memory while `DISC_PTR(T)` keeps 32-bit guest slots intact and `pc_resolve_dp` restores `(OSBaseAddress & ~0xFFFFFFFFULL)` (or resolves `0x02xxxxxx` external pointer IDs).
   - Porting bug taxonomy (`docs/porting-notes.md`) highlights `-fsigned-char` parity (ARM unsigned `char` broke `-1` countdown checks), pointer-size expansion inside `union` views, and explicit `GXEnd()` draw submission.
3. **Frame Boundary, Interrupt Bridging & Rollback Snapshots (`vi.c`, `os.c`, `melee_state.h`, `net_snapshot.c`):**
   - `VIWaitForRetrace` (`pc_frame_boundary`) anchors the deterministic `60 Hz` loop boundary, paces frames (`SDL_DelayPrecise` / `emscripten_sleep`), and flushes deferred OS alarms safely on the game thread when `OSEnableInterrupts` drains recursive interrupt locks (`s_intr_mutex`).
   - `melee_state.h` isolates guest mutable globals via linker section bounds (`__melee_data_start..end`, `__melee_bss_start..end`) for atomic rollback state capture + `xxhash` checksums; `net_snapshot.c` demonstrates non-perturbing buffered `FrameRecord` logging (`MELEE_NET_STATE_LOG`) after discovering that per-frame `fflush` altered alarm timing and shifted divergence from frame `1376` to `1359`.

### 2.4 `TheForceEngine/TheForceEngine` (`GPL-2.0` / Reverse-Engineered `TFE_Jedi`) — iMUSE Music & Sector Architecture

Inspected `LICENSE`, `ProjectStructure.md`, `TFE_Jedi/IMuse/{imuse.h,imConst.h,imTrigger.h,imSoundFader.h,imSoundFader.cpp,imMidiPlayer.cpp,imDigitalSound.h}`, `TFE_DarkForces/gameMusic.{h,cpp}`, and `TFE_Jedi/Level/rsector.h`:

1. **Licensing Quarantine:**
   - `ProjectStructure.md` explicitly warns that `TFE_Jedi/` and `TFE_DarkForces/` contain reverse-engineered LucasArts *Dark Forces* code unsuitable for commercial reuse. Foreplay therefore extracts **clean-room behavioral specifications only** into `MPL-2.0` `foreplay-audio`.
2. **iMUSE Behavioral Mechanics (`TFE_Jedi/IMuse/`, `gameMusic.cpp`):**
   - **Packed Musical Time (`imConst.h`, `imMidiPlayer.cpp`):** Tracks `(measure [12 bits], beat [4 bits], tick [16 bits])` at `480 ticks/beat` and `4 beats/measure`, normalizing carry-over cleanly in `ImFixupSoundTick`.
   - **Smooth Parameter Faders (`imSoundFader.cpp`):** `ImFadeParam` executes ramps at a `60 Hz` iMuse clock (`1/60 s` ticks), stepping values with an integer Bresenham error accumulator (`errAccum += unsignedStep`) and triggering stop-on-zero when fading `soundVol` to `0`.
   - **Marker Triggers & Deferred Commands (`imTrigger.h`, `gameMusic.cpp`):** Dynamic state transitions (`MUS_STATE_STALK` ↔ `MUS_STATE_FIGHT` ↔ `MUS_STATE_BOSS`) install callbacks at musical markers (`"to A"`, `"to slow"`, `"start new"`), save `(savedMeasure, savedBeat)` on exit so returning to stalking resumes musically, defer `ImStopSound` by `15` ticks (`ImDeferCommand`), and hand off active channels (`ImShareParts`).
   - **Digital Audio Mixer (`imDigitalSound.h`):** Supports multi-channel digital mixing (`11 kHz` / `22 kHz` legacy rates, up to `16` wave mix channels) alongside MIDI synth/SoundFont playback.
3. **Sector Dirty-Flag Caching (`rsector.h`):**
   - `RSector` pairs geometry/walls/heights with granular `SectorDirtyFlags` (`SDF_WALL_OFFSETS`, `SDF_FLAT_OFFSETS`, `SDF_VERTICES`, `SDF_HEIGHTS`, `SDF_AMBIENT`) so GPU/float renderers rebuild only modified sector vertex/flat buffers.

---

## 3. Stage C: Clean-Room Foreplay Implementations

### 3.1 Multi-ISA Static Recompilation Host HAL ([static_recomp_hal.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-porthost/src/static_recomp_hal.rs), `GPL-3.0-only`)

Synthesizes **`nxrs`** (ARM64), **`z-rust`** (x86_32), **`N64Recomp`** (MIPS64), and **`XenonRecomp`** (PPC64) behind a safe, zero-`unsafe` `foreplay-porthost` HAL:

| Foreplay Symbol | Architectural Synthesis & Guarantees |
| :--- | :--- |
| `GuestIsa` | Enumerates `X86_32` (LE, 32-bit, 8 GPR / 8 XMM), `Mips64N64` (BE, 64-bit, 32 GPR / 32 FPR), `Ppc64Xenon` (BE, 64-bit, 32 GPR / 128 VMX128), and `Arm64Aarch64` (LE, 64-bit, 32 GPR / 32 NEON), providing `endianness()`, `insn_alignment()`, and `default_tick_hz()`. |
| `CpuContextRegs` | Unified safe register file (`gpr: [u64; 32]`, `vec_regs: [u128; 128]`, `pc`, `sp`, `lr`, `ctr_or_hi`, `xer_or_lo`, `flags` / `NZCV`, `fpcr`, `fpsr`, `tpidr`/`tpidrro`, `excl_addr: Option<u64>`). Enforces MIPS64 `$zero` hardwiring, x86 32-bit masking, ARM64 `XZR` invariance, `f32x4` lane helpers, and ISA-aware ABI argument/return helpers (`abi_arg_reg`, `set_abi_return_u64`). |
| `GuestPagedMemory` | Bounds-checked, endian-aware virtual page table (`BTreeMap<u64, GuestPage>`, default `4 KiB` pages) with **zero `unsafe` host pointer casts**. Enforces `PagePermissions` (`R`/`W`/`X`), strict `W^X` (`WxPolicy::Strict` rejects simultaneous `W+X` mappings/protections), cross-page atomic reads/writes, optional pool caps (`MemoryLimitExceeded`), and structured `MemoryFault` logging (`UnmappedPage`, `PermissionDenied`, `WriteExecuteViolation`). |
| `AotDispatchTable` | Maps guest virtual PCs (`u64`) to `LiftedFnId`s and pure-Rust `LiftedFnHandler` callbacks while verifying ISA instruction alignment. Unlifted indirect-branch targets are cleanly recorded in `UnliftedTargetRecord` (with caller PC, hit count, and 4-word `insn_stamp`) and exported via `export_discovered_tsv()` for iterative decomp coverage (`nxrs` `discovered.tsv` workflow). |
| `HleServiceRouter` | `nxrs`-inspired SVC/HLE kernel router (`svc_map_memory`, `svc_unmap_memory`, `svc_set_memory_permission`, `svc_get_system_tick`, `svc_sleep`, `svc_wait_vsync`, custom overrides, and `unimplemented_svcs()` gap tracking). `svc_sleep` and `svc_wait_vsync` **never** call OS wall-clock sleep; instead they advance `virtual_clock_ns` and drain/step deterministic `60 Hz` / `2 × 120 Hz` [`OracleClock`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-porthost/src/recomp_manifest.rs#L451) permits cleanly. |

### 3.2 Clean-Room `iMUSE` Interactive Music Director ([imuse.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-audio/src/imuse.rs), `MPL-2.0`)

Implemented from first principles inside `crates/foreplay-audio` (`MPL-2.0`) with zero `TheForceEngine`/LucasArts source copied:

| Foreplay Symbol | Clean-Room Capability |
| :--- | :--- |
| `ImuseDirector` & `MusicalPosition` | Exact `f64` sample-to-beat tracking (`sample_rate`, `bpm`, `beats_per_bar`, `current_sample_pos`) yielding deterministic `(bar, beat, sub_beat_phase)` (`sub_beat_phase` in `[0.0, 1.0)`) and drift-free next-beat / next-bar sample boundary calculation (`snap_beat_to_sample`). |
| `TransitionQuantize` | Supports horizontal cue switches aligned to `NextBeat`, `NextBar`, or `ImmediateCrossfade` using equal-power ($\sin / \cos$ over $\pi/2$) crossfading for constant loudness and zero clicks. |
| `StemRole` & `StemMixRule` | Vertical stem layering (`ExploreStem`, `StealthPulseStem`, `CombatPercussionStem`, `BossChoirStem`, `Custom(u16)`) driven by normalized gameplay intensity `0.0..=1.0`. Combines smoothstep fade-in + optional intensity-based ducking (`StemMixRule::explore()`, `stealth_pulse()`, `combat_percussion()`, `boss_choir()`) with bounded per-sample gain slewing (`stem_slew_ms`, default `60 ms`) so abrupt intensity jumps produce zero audible clicks. |
| `StingerClip` & `StingerQuantize` | Queues one-shot stingers quantized to `NextBeat`, `NextBar`, or `Immediate`, mixing cleanly at exact boundary sample indices and applying optional slewed music-bed ducking (`music_duck_db`). |

---

## 4. Verification & Follow-On Wave R4 Roadmap

### 4.1 Stage C Verification Results (Observed After Final Edit)
Command executed:
```sh
cargo test -p foreplay-porthost -p foreplay-audio && cargo clippy -p foreplay-porthost -p foreplay-audio --all-targets -- -D warnings
```
- **`foreplay-audio` (`33/33` passed, 0 failed):** Verified exact `bar`/`beat`/`sub_beat_phase` tracking at `120 BPM` / `48 kHz`, `NextBar` / `NextBeat` / `ImmediateCrossfade` quantized cue transitions, click-free `0.0 -> 1.0` vertical stem intensity ramps (`max_step_delta < 0.002`), and exact beat/bar-aligned stinger injection with smooth music-bed ducking (`imuse::tests::*`).
- **`foreplay-porthost` (`50/50` passed, 0 failed):** Verified all four `GuestIsa` endian/register invariants (`X86_32`, `Mips64N64`, `Ppc64Xenon`, `Arm64Aarch64`), cross-page big/little-endian reads/writes, `W^X` and unmapped fault reporting with zero `unsafe`, `AotDispatchTable` indirect-branch discovery (`discovered.tsv`), and `HleServiceRouter` `svc_wait_vsync` / `svc_sleep` synchronization against `OracleClock` (`static_recomp_hal::tests::*`).
- **`clippy --all-targets -- -D warnings`:** Passed with **0 warnings** across both crates under Rust `edition = "2024"` and workspace `missing_debug_implementations = "warn"`.

### 4.2 Follow-On Clean-Room Integration Targets (Out of Scope for This Patch)
1. **`foreplay-abilities::duel` + `foreplay-net` (`MPL-2.0`):** Adopt `openkumite`'s `DetMath` (`libm` scalar trigonometry) for rollback-safe 3D/platform fighter frame-data + `ggrs` bounded packet pre-validation, and formalize `melee-pc`'s ECB diamond + hitlag/SDI behavioral specs.
2. **`foreplay-render` (`MPL-2.0`):** Adopt `TheForceEngine`'s `SectorDirtyFlags` pattern for incremental sector/portal vertex buffer updates in retro 2.5D templates.
3. **`foreplay-editor` (`GPL-3.0-only`):** Surface `AotDispatchTable::export_discovered_tsv()` and `HleServiceRouter::unimplemented_svcs()` inside the **Port Diff** workspace to guide iterative decompilation coverage.
