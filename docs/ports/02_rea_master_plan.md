# Foreplay Master REA & Genre Mechanics Blueprint (`02_rea_master_plan.md`)

> **Engine Root:** `/Users/xmacbookm5/Projects/sexlife/Foreplay`  
> **Aligned Capabilities Baseline:** [02_master_engine_capabilities.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/02_master_engine_capabilities.md) · [rust-ports-and-decomps/01_feature_audit.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/rust-ports-and-decomps/01_feature_audit.md) · [rust-ports-and-decomps/02_rea_master_plan.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/rust-ports-and-decomps/02_rea_master_plan.md) · [hyper-gamedev-suite/01_feature_audit.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/hyper-gamedev-suite/01_feature_audit.md)  
> **Local References Inspected (Read-Only):** [`Claude-of-Duty`](file:///Users/xmacbookm5/Projects/_refs/Claude-of-Duty/ARCHITECTURE.md) · [`source_material/README.md`](file:///Users/xmacbookm5/Projects/source_material/README.md) · [`source_material/UNREAL-IMPORT.md`](file:///Users/xmacbookm5/Projects/source_material/UNREAL-IMPORT.md)  
> **Licensing Guardrail (`AGENTS.md`):** Runtime crates are strictly **`MPL-2.0`** (`foreplay-ir`, `foreplay-core`, `foreplay-polyamour`, `foreplay-platform`, `foreplay-render`, `foreplay-physics`, `foreplay-audio`, `foreplay-net`, `foreplay-script`, `foreplay-gdscript`, `foreplay-gdext`, `foreplay-abilities`, `foreplay-ai`, `foreplay-rpg`, `foreplay-fps`, `foreplay-player`). Tooling, PortHost, Compiler, Editor, and Verifier crates are strictly **`GPL-3.0-only`** (`foreplay-editor`, `foreplay-threejs`, `foreplay-harness`, `foreplay-atlas`, `foreplay-porthost`, `foreplay-export`, `foreplay-verifier`).

---

## 1. Legal & Clean-Room REA Pipeline Architecture

Foreplay treats reverse engineering (REA) and static recompilation strictly as **specification & oracle generation**, separated from the **`MPL-2.0`** runtime by a two-stage clean-room boundary.

### 1.1 Two-Stage Chinese-Wall Separation

```mermaid
flowchart LR
    subgraph S1["Stage 1: Offline & GPL-3.0-only Extraction"]
        BIN["User-Owned Binaries / ROMs / Refs"]
        MANIFEST["foreplay-porthost RecompManifest + SHA-256"]
        REA["REA Analysis (rea-agents) + N64/Xenon/PS2Recomp"]
        CLOCK["OracleClock 60 Hz / 120 Hz + Trace Capture"]
        BIN --> MANIFEST --> REA --> CLOCK
    end

    subgraph WALL["Clean-Room Spec Boundary (Zero Retail Code or Media)"]
        SPEC["Equations + State Tables + Frame Data + 1,000-Frame Oracle Traces"]
    end

    subgraph S2["Stage 2: Clean-Room MPL-2.0 Runtime"]
        CRATES["foreplay-physics / foreplay-fps / foreplay-abilities / foreplay-rpg / foreplay-core"]
        KNOBS["foreplay-ir FeelSpecKnob + Rollback Snapshots"]
        CRATES <--> KNOBS
    end

    subgraph S3["Stage 3: GPL-3.0-only Verification Gate"]
        VER["foreplay-porthost DifferentialTraceReport + foreplay-verifier proptest"]
        LIC["audit_workspace_mpl_gpl_license_boundary"]
    end

    CLOCK --> SPEC --> CRATES
    SPEC --> VER
    CRATES --> VER
    CRATES --> LIC
```

#### Stage 1 — Offline REA, Static Recompilation & `foreplay-porthost` (`GPL-3.0-only`)
1. **User-Owned Binary Verification (`RecompManifest`):**
   - Implemented in [recomp_manifest.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-porthost/src/recomp_manifest.rs) (`RecompManifest` schema v1) alongside `ByoRomWizard` in [streaming.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-porthost/src/streaming.rs).
   - `validate_policy()` hard-rejects `bundles_copyrighted_assets == true`, path traversal (`..` / absolute paths), or non-`port://` mounts, and verifies user-supplied retail files (`default.xex`, `sk82_na_m.xex`, etc.) via `DigestAlgorithm::Sha256` / `Fnv1a64` before mounting `VirtualMountRule` read-only paths.
2. **Targeted REA & Static Recompilation Stack:**
   - **REA (`reverse-engineer-anything` / `rea-agents`):** Used only on shipped artifacts or runtime captures where clean source does not exist (`open_binary`, Ghidra/IDA/Hopper native analysis, `analyze_javascript_application`, `inspect_managed_artifact`, `inspect_binary_layout`, `export_evidence_bundle`). Every finding records Evidence IDs separating direct observations from inferences and unknowns.
   - **Static Recompilers:** `N64Recomp` (MIPS64/N64), `XenonRecomp` (PowerPC Xbox 360), `PS2Recomp` (Emotion Engine MIPS), and `retro-gaming-tools/z-rust` (`MIT` `recompiler/` + `runtime/` HAL + `recomp.json` manifest architecture) lift user-owned executables offline or inside isolated `GPL-3.0-only` host sandboxes to record deterministic memory/physics telemetry—never to copy lifted guest code into Foreplay.
3. **Deterministic Permit Clock & 1,000-Frame Oracle Traces:**
   - `OracleClock` ([recomp_manifest.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-porthost/src/recomp_manifest.rs#L451-L561)) enforces exact fixed ratios (`DEFAULT_INPUT_HZ = 60` -> `DEFAULT_PHYSICS_HZ = 120`, issuing `2` `PhysicsPermit`s per input frame) with `UnconsumedPhysicsPermits` guards to eliminate wall-clock jitter.
   - `oracle.rs` captures 1,000-frame `OracleFrameSample` sequences (`frame_index`, `position`, `velocity`, `rotation`, `state_tag`) and evaluates candidates via `DifferentialTraceReport::compare()` and `evaluate_trace()` with exact `FirstDivergence` pinpointing.
   - For C/C++ reference subsystems, `foreplay-porthost` follows `sunsided/room`'s **strangler-fig** verification pattern: side-by-side execution of upstream/reference routine vs. clean-room Rust replacement across identical inputs until 100% parity is proven.
4. **Asset Hygiene & `source_material/` Isolation Boundary:**
   - Per [02_master_engine_capabilities.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/02_master_engine_capabilities.md) and [source_material/README.md](file:///Users/xmacbookm5/Projects/source_material/README.md) / [UNREAL-IMPORT.md](file:///Users/xmacbookm5/Projects/source_material/UNREAL-IMPORT.md):
     - Zero `.uasset`, `.umap`, `.pdb`, retail ROMs, or third-party media enter Git (eliminating ~97% bloat, e.g., 12.6 GB of Hyper's 13.0 GB UE footprint).
     - Private/adult/unresolved assets (e.g., `source_material/rosebud/`, ~129 GB disk / 140.7 GB logical) remain strictly isolated in separate private mounts and never enter public repos or `MPL-2.0` engine crates.
     - Offline asset preparation reads `MANIFEST.tsv` rather than ad-hoc drags, preserves raw `.blend`/`.fbx` rigs instead of lossy baked web GLBs, and converts UE centimeter scale (`1 unit = 1 cm` against a `180 cm` reference) into Foreplay meters (`1 unit = 1 m`, `1.80 m`).

#### Stage 2 — Clean-Room `MPL-2.0` Rust Runtime & Evidence Hygiene
- **Allowed Crossings Across the Boundary:** Only pure mathematical equations, SI constants tagged with provenance (`[V]` verified vs. 1,000-frame oracle, `[S]` static disassembly/source, `[D]` data-table constant, `[?]` hypothesis), state-transition tables, frame-data windows (`startup/active/recovery/iframe/cancel/hitstop`), RON/TOML schemas, and anonymous `OracleFrameSample` test traces cross into Stage 2.
- **Runtime Implementation Rule:** All runtime crates implement mechanics from scratch in `MPL-2.0` Rust over `bevy_ecs 0.20`, `bevy_math`, `rapier2d/3d`, and `wgpu 30` WGSL, exposing every feel parameter via `foreplay_ir::FeelSpecKnob` and supporting bit-exact rollback snapshots.
- **CI Enforcement:** `foreplay-verifier::wave5_suites::audit_workspace_mpl_gpl_license_boundary` audits every `crates/*/Cargo.toml` on CI to guarantee zero `GPL-3.0-only` or copyleft transitive leakage into `MPL-2.0` runtime crates.

---

## 2. Head-to-Head Genre Mechanics Comparison & Synthesis

### 2.1 Skate & Extreme Sports (`THPS 1+2/3/4` + `Skate 2/3` + `SSX Tricky`)

#### What Foreplay Already Has
In [skate/mod.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/skate/mod.rs), [skate/board.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/skate/board.rs), and [skate/flickit.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/skate/flickit.rs):
- **Deterministic 60/120 Hz Clock & Rollback:** `SkateWorld::step_input_frame` runs `2` `120 Hz` (`FIXED_DT`) physics ticks per `60 Hz` pad poll; `SkateSnapshot::state_hash()` hashes exact IEEE-754 float bits and state enums via FNV-1a.
- **Zero-Allocation Flick-It Recognizer (`FlickItRecognizer`):** `201`-sample `StickRingBuffer`, radial deadzone (`0.25`), radial gain (`1.4285715`), `anti_deadzone`, `component_filter` (`0.1`), `anticipation_gate` (`0.9`), `stick_multiplier` (`0.40..=1.20`), `MirrorState` (`Regular`, `Goofy`, `Switch`, `Fakie`), and deterministic candidate arbitration over `10` `TRICK_PATTERNS` (`Ollie`, `Nollie`, `Kickflip`, `Heelflip`, `PopShuvit`, `FrontsideShuvit`, `TreFlip`, `LaserFlip`, `Hardflip`, `InwardHeelflip`).
- **Surface, Manual, Grind & 24-Bone Ragdoll Core:** `6` `SurfaceMaterial` physics profiles (`AsphaltSmooth`, `CoralStone`, `Granite`, `Marble`, `Brick`, `MetalRail`), `ManualBalancePid` (`kp=14.0`, `ki=1.5`, `kd=3.2`, inverted-pendulum `instability_torque=0.65`), `GrindSpline` lock-in + `6` `GrindKind`s, and `SkaterRagdollState` 24-bone Mixamo inverse-mass/inertia cache swap.

#### Concrete Gaps vs. All-Time Greats
1. **Flat-Plane Landing Only (`DECK_GROUND_HEIGHT = 0.095`):** `step_grounded`, `step_manual`, and `step_airborne` hardcode `position.y = DECK_GROUND_HEIGHT` and immediately bank `combo_points` on clean landing—no curved transition/vert pumping, spine transfers, acid drops, or bank-drop energy conservation.
2. **No Revert-to-Manual Bridge:** Landing a vert or big spin cannot revert into a decaying manual grace window (`THPS`), breaking vert-to-street combo flow.
3. **No Wallride / Wallplant Arc:** Only linear `GrindSpline` rails exist; vertical walls cannot be ridden along a parabolic arc or kicked off (`Wallie` / `Wallplant`).
4. **Linear Unscaled Balance Meter:** `step_grinding` (`balance + (balance * 0.8 + left_stick.x * 1.4) * dt`) and `ManualBalancePid` lack chain-repeat penalty scaling, so repeated grinds/manuals in one combo do not tighten instability.
5. **No `SSX Tricky` Flow/Uber Layer:** `input.grab` only damps `angular_velocity` without grab trick classification, held-tweak multipliers, repeat-trick point decay (`xtricky` pattern), or an **Uber/Flow** boost tier.

#### Head-to-Head Matrix & Unified `SkateHybridMode` Specification

| Mechanic | `Skate 2/3` Sim Strength | `THPS 1+2/3/4` Arcade Strength | `SSX Tricky` Freestyle Strength | Foreplay Unified Design (`SkateHybridMode`) |
| :--- | :--- | :--- | :--- | :--- |
| **Pop & Trick Input** | Analog Flick-It stick gesture (`flick_velocity` scales pop & spin) | Instant directional + face-button flips, zero wind-up miss | Preload + directional grab tweaks + Uber unlock | `PureSim`: Flick-It only · `HybridPro`: Flick-It + optional quick-pop chord · `ArcadeCombo`: directional button flips + Flick-It |
| **Revert-to-Manual** | Powerslide speed scrub on landing | Revert pivot opens decaying manual window to chain vert -> street | `CHAIN_GRACE` forgiving transition buffer | `RevertWindow` (`dur = 0.55 s * 0.85^k` on $k$-th revert) bridges landing pitch into `Manual` without banking combo |
| **Spine Transfer & Acid Drop** | Realistic lip pump & coping stall | Auto pitch-level across spine; vertical drop speed converts to down-ramp speed | Steep slope carving + air-brake stomp | `TransitionSurface` query computes spline/SDF tangent $\mathbf{t}$ and speed conversion (equations below) |
| **Wallride / Wallplant** | Subtle wall-push carve | Parabolic upward arc along wall + instant normal kick-off | Wall-bank speed maintenance | `WallRide` attaches for $|n_y| < 0.25, \theta \in [12^\circ, 65^\circ]$; pop triggers `Wallplant` impulse |
| **Balance Penalty Scaling** | Physical torque + board lean | Each repeat grind/manual narrows sweet spot & boosts wobble | Flow meter drops on repeat tricks | `ManualBalancePid` & `GrindBalance` scale `instability_torque` and drift by `(1 + alpha * chain_repeats)^p` |
| **Grab / Uber / Flow** | Clean catch & board bone damp | Held grabs + special meter | **Tricky/Uber** tier boosts speed & tricks | `FlowMeter` (`0..100`) tracks unique trick diversity (`1 / (1 + 0.5 * repeats)`); `>= 100` unlocks `Uber` tweaks & landing burst |

#### Clean-Room Mathematical Spec (`foreplay-physics::skate` Extension)
Add `pub enum SkateHybridMode { PureSim, HybridPro, ArcadeCombo }` to `SkateTuning` with `FeelSpecKnob`s:
1. **Acid-Drop / Bank-Drop Speed Conversion (on ramp normal $\mathbf{n}_r$, surface angle $\phi = \arccos(n_{r,y})$):**
   When landing with velocity $\mathbf{v}_{\text{in}}$ onto a sloped transition ($\phi > 8^\circ$) while aligned within landing cone ($\cos\Delta\psi \ge \cos\psi_{\max}$):
   $$v_{\text{conv}} = \sqrt{v_{x}^2 + v_{z}^2 + \eta_{\text{drop}} \cdot \max(0, -v_y)^2}, \qquad \mathbf{v}_{\text{out}} = \operatorname{proj}_{\mathbf{n}_r}(\mathbf{v}_{\text{in}})_{\text{norm}} \cdot \min(v_{\text{conv}}, v_{\text{ramp\_cap}})$$
   where $\eta_{\text{drop}} = 0.35$ (`PureSim`), $0.75$ (`HybridPro`), $0.95$ (`ArcadeCombo`), preventing flatground wipeouts on steep transitions.
2. **Spine Transfer Vertical Leveling:**
   When pressing transfer near coping ($\|\mathbf{x} - \mathbf{x}_{\text{lip}}\| < r_{\text{lip}}$ and vertical speed exceeds lip threshold), mirror board forward vector across the spine plane normal $\mathbf{n}_s$ and smoothly slerp deck pitch toward the opposite slope tangent ($\tau_{\text{level}} \in [0.08\text{ s}, 0.16\text{ s}]$), conserving tangential speed $v_{\text{out}} = 0.94 \|\mathbf{v}_{\text{in}}\|$.
3. **Revert-to-Manual Decay & Balance Penalty Scaling:**
   - Landing in `HybridPro` / `ArcadeCombo` opens `revert_grace_secs = base_grace * 0.85_f32.powi(revert_count)` (`0.55 s` base, `0.0 s` in `PureSim`). Triggering powerslide within that window enters `BoardMotionState::Reverting`, scrubs speed by $k_{\text{scrub}} = 0.88$, and accepts a stick/manual input to transition directly into `Manual` preserving `combo_count` and `combo_points`.
   - Each consecutive manual or grind entry within the same unbanked combo increments `balance_chain_uses`, scaling instability drift:
     $$\tau_{\text{drift}}(\theta, n) = k_{\text{base}} \cdot (1 + \alpha_{\text{mode}} \, n)^{1.35} \cdot (\theta - \theta_{\text{target}}) + A_{\text{wobble}}(n)\sin(\omega_n t)$$
     where $\alpha_{\text{mode}} = 0.0$ (`PureSim`), $0.28$ (`HybridPro`), $0.40$ (`ArcadeCombo`), preventing infinite static balances.
4. **Wallride & Wallplant:**
   Contacting a wall ($|n_y| < 0.25$) airborne within $\theta \in [12^\circ, 65^\circ]$ enters `WallRiding` with tangent velocity $v_t = \mathbf{v}_{xz} \cdot \mathbf{t}_{\text{wall}}$ and parabolic vertical lift $v_y \leftarrow \max(v_y, v_{\text{wall\_pop}}) - g_{\text{wall}} t$ ($g_{\text{wall}} = 0.45 g$). Triggering pop during `WallRiding` executes `Wallplant`: $\mathbf{v}_{\text{out}} = \mathbf{t}_{\text{wall}} v_t + k_{\text{kick}}\mathbf{n}_{\text{wall}} + v_{\text{pop}}\hat{\mathbf{y}}$ and sets `wallplant_cooldown` per wall ID to prevent multi-pop exploits.

---

### 2.2 First-Person Shooters (`Quake III` / `Titanfall 2` + `CoD MW` + `Halo` + `DOOM Eternal` + `_refs/Claude-of-Duty`)

#### What Foreplay Already Has (and Exact Codebase Findings)
In [foreplay-fps](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-fps/src/lib.rs) and [character_controller.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/character_controller.rs):
- **`foreplay-fps`:** `PerspectiveRig` (`FppLock`/`FppToTpp`), `ProceduralWeaponRig` (single-stage Euler sway/recoil springs, ADS FOV/sensitivity interpolation), `BallisticSolver` (quadratic drag, parabolic gravity, `BallisticObstacle` disc penetration, ricochet, `HitZone` multipliers, `HitboxHistoryRing` rewind), `TacticalLocomotion` (Q/E lean, downhill slide, hurdle/vault/mantle, dash, ladder), `WeaponBuild` (10-slot attachment validation), and `heroic_combat` (`ContinuousBeamWeapon`, `OrbitalMeteorSpawner`, `SupersonicScreenFx`).
- **`foreplay-physics` Mover 2.0 Status:** Note that `crates/foreplay-physics/src/mover2.rs` **does not yet exist**; UE5 `Mover 2.0` parity is currently split between Godot-4 `CharacterBody3DController::move_and_slide` (`character_controller.rs`) and `TacticalLocomotion` (`foreplay-fps/src/locomotion.rs`). Unifying them into a composable `foreplay-physics::mover2` layered-movement pipeline is a key structural opportunity.

#### Concrete Lessons Harvested from Local [`_refs/Claude-of-Duty`](file:///Users/xmacbookm5/Projects/_refs/Claude-of-Duty/ARCHITECTURE.md)
Comparing `foreplay-fps` line-by-line against `Claude-of-Duty` reveals **6 immediate clean-room upgrades**:
1. **Two-Layer `RecoilAxis` + Sub-Stepped Springs ([springs.js](file:///Users/xmacbookm5/Projects/_refs/Claude-of-Duty/src/player/springs.js#L86-L176)):**
   - `foreplay-fps` integrates recoil with a single-stage `dt` Euler spring, which either overshoots on low tick rates or settles linearly.
   - `Claude-of-Duty` pairs an under-damped fast spring (`freq = 9.5 Hz`, `damping = 0.50`, sub-stepped at `MAX_SUB_DT = 1/360 s` with denormal cutoff `< 1e-7`) **plus** an exponential residual (`residualTau = 0.28 s`, `residualShare = 0.34`). Result: instant snap kick, fast primary return, and realistic lingering climb settle—deterministic even under frame hitches.
2. **Dual-Channel Camera vs. Viewmodel Kick + Viewmodel Lag ([camera.js](file:///Users/xmacbookm5/Projects/_refs/Claude-of-Duty/src/player/camera.js#L45-L343), [viewmodel.js](file:///Users/xmacbookm5/Projects/_refs/Claude-of-Duty/src/weapons/viewmodel.js#L25-L36)):**
   - Separates camera-owned recoil (`recoilPitch/Yaw/Roll`) from weapon-driven kick (`kickPitch/Yaw/Roll`), adds gait-synchronized 1:2 Lissajous bob (`bobPhase = stepPhase + pi/2`), `hashNoise` `trauma^2` shake, dual incommensurate breathing sines (`0.235 Hz` + `0.155 Hz`) scaled by `lowHealthScale = 2.6` and `suppressionScale = 2.2`, and spring-damped viewmodel rotational lag trailing camera yaw/pitch.
3. **Learnable Recoil Snake vs. Spread Cone ([defs.js](file:///Users/xmacbookm5/Projects/_refs/Claude-of-Duty/src/weapons/defs.js#L275-L318)):**
   - `ProceduralWeaponRig::fire_shot` only alternates `yaw_sign_bias` left/right every shot. `defs.js` splits recoil into a **memorizable seeded pattern** (`climbShape` early-shot taper + dual-sine horizontal snake) and a **dynamic stance-scaled spread cone** (`SPREAD_MODS`: `prone 0.6`, `crouch 0.78`, `still 0.82`, `walk 1.15`, `airborne 2.0`, `sprint 2.2`).
4. **Dual-Ray Backface Thickness Penetration & Exit Deflection ([penetration.js](file:///Users/xmacbookm5/Projects/_refs/Claude-of-Duty/src/physics/penetration.js#L58-L216)):**
   - `foreplay-fps::ballistics` requires pre-authored circular `BallisticObstacle { face_radius, thickness }` structs and performs no exit deflection.
   - `penetration.js` shoots a reverse/forward probe past entry (`EXIT_PROBE = 1.6 m`) looking for `!h.frontFace` on the same collider (falling back to oblique single-sided sheet thickness `0.018 / max(0.2, cos)`), emits distinct entry vs. exit (`exit: true`) impacts, scales penetration budget `penDepth * power`, and applies deterministic seeded Gaussian exit yaw/pitch deflection.
5. **Bore-Axis Pose Solving & Eye-Relief Aperture Framing ([defs.js](file:///Users/xmacbookm5/Projects/_refs/Claude-of-Duty/src/weapons/defs.js#L71-L133)):**
   - Derives hipfire offset from bore convergence (`~4.0 deg`) and optic `eyeRelief` (`0.104–0.34 m`) rather than ad-hoc coordinates, keeping muzzle flash, optic aperture, and magwell naturally framed.
6. **3-Question Capsule-Proven Mantle + Tac-Sprint ([mantle.js](file:///Users/xmacbookm5/Projects/_refs/Claude-of-Duty/src/player/mantle.js), [tuning.js](file:///Users/xmacbookm5/Projects/_refs/Claude-of-Duty/src/player/tuning.js)):**
   - Adds `coyoteTime = 0.09 s`, `jumpBuffer = 0.13 s`, double-tap `tacSprint` (`8.38 m/s`, `6.0 s` budget), and verifies `(1) wall face -> (2) walkable lip ray -> (3) destination & soffit capsule clearance` before committing a C2-continuous `smootherstep` rooted mantle.

#### Head-to-Head Matrix: Synthesizing All-Time FPS Greats with `Claude-of-Duty` & `foreplay-fps`

| Pillar | `Quake III` / `Titanfall 2` | `CoD MW` + `Claude-of-Duty` | `Halo` | `DOOM Eternal` | Unified Foreplay Design (`mover2` + `foreplay-fps`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ground / Air Kinetic Flow** | `PM_AirAccelerate` strafe curve + slide-hop + wallrun + double-jump | Snappy `92 m/s^2` accel, downhill slide, tac-sprint, Q/E lean | High-jump consistency + sprint-slide curb boost | Mid-air dash + double-jump + meat-hook momentum | **Mode-switched `Mover2Pipeline`:** `Tactical` (`CoD` + `Claude-of-Duty`) vs. `KineticArena` (`Quake III` air-accel + `Titanfall 2` wallrun/slide-hop) |
| **Gunfeel & Ballistics** | Projectile + hitscan determinism | `RecoilAxis`, viewmodel lag, seeded snake + spread, backface ray-pair pen | Hip-accurate precision + descope-on-hit | Quick-swap cancel, zero reload, weakpoint pop | **`ProceduralWeaponRig` v2** (`RecoilAxis`, `LagSpring`, `build_recoil_pattern`) + **World-Collider Backface Penetration** in `BallisticSolver` |
| **Aim / Melee Tuning** | Pure raw input (mouse) | Responsive ADS FOV & sensitivity scale | **Red-Reticle Dual-Cone Magnetism** + **Melee Coyote Lunge** | Dash-strike melee stagger | Device-tagged `AimAssistSpec` (disabled on mouse, active on pad within red-reticle range) + `MeleeLungeSolver` arc |
| **Combat Loop & Survivability** | Armor/Mega control + speed positioning | HP regen after `4.6 s` + suppression sway | Shield recharge (`4 s` delay) + bleedthrough | **Push-Forward Loop** (Glory Kill -> HP, Flame -> Armor, Saw -> Ammo) | Optional `PushForwardDrops` bridge in `foreplay-abilities` coupling enemy stagger/elemental kill tags to deterministic resource drops |

#### Key Unified Equations (`foreplay-physics::mover2` + `foreplay-fps`)
1. **Quake III / Titanfall 2 Bounded Air-Strafe Acceleration:**
   $$v_{\text{proj}} = \mathbf{v} \cdot \hat{\mathbf{w}}, \qquad v_{\text{add}} = \operatorname{clamp}\!\big(v_{\text{air\_cap}} - v_{\text{proj}}, \; 0, \; a_{\text{air}} \cdot v_{\text{wish}} \cdot \Delta t\big), \qquad \mathbf{v}' = \mathbf{v} + v_{\text{add}} \hat{\mathbf{w}}$$
   Using $v_{\text{air\_cap}} = 1.0\text{–}1.8\text{ m/s}$ with high $a_{\text{air}}$ enables clean source-style air strafing and `Titanfall 2` slide-hops without inflating flat sprint speed.
2. **Titanfall 2 Wallrun & Wall-Kick:**
   Side capsule probes detect wall normals with $|n_y| < 0.20$ while airborne (`v_horiz > v_wall_min`). Gravity scales to $0.25 g$, camera rolls $14^\circ$ opposite $\mathbf{n}_{\text{wall}}$, and jump triggers wall-kick $\mathbf{v}' = \mathbf{t}_{\text{wall}}\max(\|\mathbf{v}_{xz}\|, v_{\text{run}}) + k_n \mathbf{n}_{\text{wall}} + k_y \hat{\mathbf{y}}$ while refreshing double-jump.
3. **CoD Two-Layer `RecoilAxis` + Sub-Stepped Spring (`MAX_SUB_DT = 1/360 s`):**
   $$\Delta\theta_k = \Delta\theta_{\text{spring}}(t) + r(t), \qquad r(t+\Delta t) = r(t) e^{-\Delta t / \tau_{\text{res}}}, \qquad \Delta\theta_{\text{kick}} \mapsto \{(1 - \rho)\text{ to spring}, \; \rho\text{ to } r\}$$
4. **Halo Dual-Cone Aim Magnetism (Pad-Only) & Melee Coyote Lunge:**
   - Slowdown friction only applies inside inner cone $\alpha < \theta_{\text{red}}$ and range $d < R_{\text{weapon}}$; rotational adhesion scales smoothly with active right-stick deflection so stationary cameras never auto-track.
   - Melee activation checks target cone ($\theta \le 18^\circ$, $d \in [0.8\text{ m}, 3.4\text{ m}]$) + LOS ray, initiating a fixed-duration capped-velocity lunge curve stopping at `standoff_m = 0.85 m`.

---

### 2.3 Soulslikes & Character-Action RPGs (`Elden Ring / Sekiro` + `Devil May Cry 5` + `Monster Hunter`)

#### What Foreplay Already Has
In [foreplay-abilities/src/lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/lib.rs), [duel.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/duel.rs), [foreplay-rpg](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-rpg/src/lib.rs), and [camera_rig.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/camera_rig.rs):
- **`foreplay-abilities::AbilitySystemComponent`:** Rollback-ready UE4 GAS (`GameplayTagContainer`, `AttributeSet` dynamic max-bound scaling, `EffectSpec` cast-time snapshots, `RpgDamageExecution`, `EffectContainer`, `AbilityFrameData` with `startup/active/recovery/iframe_window/cancel_after_tick/hitstop_ticks`, `buffer_ability`, timed `event_triggers`).
- **`foreplay-abilities::duel`:** `DuelState` combining FF7R `CombatStance` (`Operator`/`Punisher`) + `AtbGauge` with Sekiro `PostureState` (`deflect_window_ticks = 8`, `riposte_window_ticks = 60`, `recovery_delay_ticks = 30`), `BossPart` (`stagger_bonus`, `broken`), and anti-cheat `ResourcePool`.
- **`foreplay-core::camera_rig::LockOnController`:** Frustum + distance + LOS lock-on target scoring and screen-space cycling.

#### Concrete Gaps vs. All-Time Greats
1. **No Soulsborne Poise / Hyperarmor or Swing Turn-Rate Cap:** `PostureState` models Sekiro's breakable guard meter (`0 -> max`), not FromSoftware **armor poise + per-attack hyperarmor multiplier** (`hyperarmor_active_window`) or **phase-dependent turn-rate caps** (`turn_rate_rad_s` tight early in startup, near-zero during active swing so strafing/rolling behind a boss works).
2. **No Queue-on-Release Dodge vs. Hold-Sprint Disambiguation or Omni/Locked Roll Geometry:** `buffer_ability` queues immediately on button press; `AbilityFrameData` does not distinguish tap-release Dodge (`hold_ticks <= 11` at 60 Hz) vs. Sprint hold, nor switch dodge kinematics between camera-relative **Omni-Roll** (unlocked) and 8-way/cardinal **Locked Quickstep/Roll** scaled by equip-load ratio (`Light < 30%`, `Med < 70%`, `Heavy < 100%`).
3. **No `DMC5` Aerial Hang Gravity Cut, Enemy-Step Jump-Cancel & Style Rank:** No aerial combo gravity dilation (`g * 0.15..0.35` during air swing active frames), no Enemy-Step hurtbox jump-cancel (resetting air-dash/double-jump budget + micro i-frames + upward bounce), and no variety-weighted Style Rank decay.
4. **No `Monster Hunter` Motion-Value × Sharpness × Hitzone & Asymmetric Hitlag Pipeline:** `RpgDamageExecution` evaluates `(Damage * AttackPower) / DefensePower`; `hitstop_ticks` is flat rather than scaling with Motion Value (`MV`), weapon sharpness color, hitzone softness, and deflection bounce check.

#### Head-to-Head Matrix & Unified Clean-Room Upgrade (`foreplay-abilities::duel` + `AbilityFrameData`)

| Combat Dimension | `Elden Ring / Sekiro` | `Devil May Cry 5` | `Monster Hunter` | Unified Foreplay Extension (`foreplay-abilities::duel`) |
| :--- | :--- | :--- | :--- | :--- |
| **Poise & Hyperarmor** | Passive poise + attack hyperarmor reset during active swing | Super-armor on DT/heavy finishers | Rocksteady/hyperarmor on GS tackle & switch skills | `PoiseState { passive_max, active_pool, hyperarmor_mult, reset_cooldown_ticks }` evaluated against incoming `poise_damage` |
| **Boss/Player Turn Cap** | High early startup tracking -> **0–25 deg/s** active swing lock | Rapid lock-on snap between combo links | Deliberate commitment per swing arc | `TurnRateCurve { startup_deg_s, active_deg_s, recovery_deg_s }` inside `AbilityFrameData` |
| **Dodge Disambiguation** | **Queue-on-Release** (`<= 180 ms`) vs. Hold Sprint; **Omni-Roll** vs. **Locked Roll** | Instant directional Trick/Table-Hopper dash + jump i-frames | Evade Window + Evade Extender roll | `TapHoldActionDisambiguator` + `DodgeTier` (`Light/Med/Heavy/Quickstep`) + `LockOn` frame selector |
| **Aerial Action & Cancels** | Jump attack / plunging attack only | **Air-Hang Gravity Cut**, **Enemy-Step Jump-Cancel**, Style Rank | Insect Glaive / Wirebug aerial resets | `AerialCombatState` (`gravity_scale_while_active`, `enemy_step_overlap`, `air_actions_remaining`, `StyleRankMeter`) |
| **Hitfeel & Part Damage** | Flat hitstop + poise break crit | Freeze frames + camera shake per rank | **Motion Value (`MV`) × Sharpness × Part Hitzone**, bounce, dynamic hitlag | `MeleeExecutionSpec` (`mv`, `sharpness_tier`, `part_hitzone`, `bounce_threshold`, asymmetric `hitlag_ticks`) |

#### Clean-Room Formulas for `foreplay-abilities::duel`
1. **Poise & Hyperarmor Resolution:**
   $$P_{\text{eff}} = P_{\text{armor}} + \mathbf{1}_{\text{in\_hyperarmor\_window}}(t) \cdot P_{\text{weapon\_ha}}, \qquad P_{\text{cur}}' = P_{\text{cur}} - D_{\text{poise}}$$
   Stagger triggers when $P_{\text{cur}}' \le 0$ (selecting `StaggerLevel` from excess poise damage), resetting $P_{\text{cur}} \leftarrow P_{\text{eff}}$ after `poise_reset_ticks` rather than instantaneously on hit.
2. **Monster Hunter Motion-Value, Sharpness & Bounce Gate:**
   $$\text{Damage} = \text{RawAtk} \cdot \text{MV} \cdot M_{\text{sharpness}}^{\text{phys}} \cdot H_{\text{part}}, \qquad \text{Bounce?} \iff (M_{\text{sharpness}}^{\text{phys}} \cdot H_{\text{part}}) < \tau_{\text{bounce}}$$
   (e.g., $\tau_{\text{bounce}} \approx 0.25$ unless `minds_eye` tag is active). Asymmetric hitstop scales as `hitstop_ticks = clamp(round(base_ticks * (0.6 + 0.8 * MV) * (H_part / 0.45)), 1, 14)`.
3. **DMC5 Enemy-Step Jump-Cancel:**
   When `jump_pressed` overlaps any enemy hurtbox sphere/capsule within `enemy_step_radius`, reset `air_combo_count`, restore `double_jump_available = true` & `air_dash_available = true`, cancel current `RunningAbility` regardless of `cancel_after_tick`, grant `iframe_ticks = 6` (100 ms at 60 Hz), and set $v_y \leftarrow v_{\text{enemy\_step}}$.

#### FromSoftware Recomp, HLE, Format & Clean-Room Soulslike Targets
- **Clean-Room Combat, AI, Netcode & WebGPU/Rapier References:**
  - **`garyttierney/ds3-open-re` (`dks3_proto`, `dks3_server`):** Rust crates documenting Dark Souls III's protobuf network protocol & matchmaking/async phantom session architecture (`foreplay-net`).
  - **`grimrukh/soulstruct`:** Parsers/schemas for FromSoftware `MSB` (map), `EMEVD` (event scripts), `ESD` (hierarchical state machines), and `GameParam` tables (`foreplay-porthost`, `foreplay-ai`, `foreplay-rpg`).
  - **`igorjohn/rotten-souls`:** Pure TypeScript + **WebGPU + Three.js TSL + Rapier physics + Web Audio** Soulslike; clean-room reference alongside `dystopia-noir` for `foreplay-threejs` -> `foreplay-physics` (Rapier) + `foreplay-render` WGSL.
  - **`meshoklv/ash`:** C engine cooking DS:R damage tables, animation timings, and enemy AI bytecode for 64 MB PSP (`foreplay-abilities::duel` compact frame-data tables).
  - **`salandered/Godot-Souls-like-Game-Template` & `berkencami/souls-like-boss-fight`:** Godot 4 root-motion blending, bone masks, lock-on camera, 30-state HSM boss AI (`foreplay-gdscript` / `foreplay-core::anim_tree`), plus clean-room input buffering, i-frame rolls, parry/riposte, and **2-phase input-reading boss** (`foreplay-ai`).
- **PS3 Static Recomp & PS4/PS5 HLE Runtimes (`foreplay-porthost` `GPL-3.0-only`):**
  - **`timboat/demons-souls-recomp` & `timboat/dark-souls-ps3-recomp` (*Unhollowed*):** `ps3recomp` PPU/SPU static recompilation (BLUS-30443 / BLUS-30782) to native **Apple Silicon ARM64/Metal**, Vulkan, and D3D12, lifting Dantelion2, Havok, and SPU jobs.
  - **`deadinside28/bloodborne_pc` (`bbport`), `Awakenchan/LanternEngine`, `lapothecary/bloodborne-pc-vulkan`:** PS4 x86-64 HLE runtime + multithreaded Vulkan 1.3 command processor, motion vectors, FSR/DLSS, XPBD cloth, and seamless co-op. *(Also monitor GitHub topic `demons-souls-remake` for Rust HLE/Vulkan loader patterns.)*

---

### 2.4 All-in-One Open-World RPG / Survival / Sandbox (`Hyper Gamedev Suite` + `Tears of the Kingdom` + `Factorio`)

#### What Foreplay Already Has
- **93 Hyper Subsystems Covered Clean-Room:** `foreplay-abilities` + `foreplay-rpg` (`Inventory`, `EquipmentSlots`, `CraftingRegistry`, `QuestLog`, `DialogueGraph`, `SaveLedger::grant_once`, `GearUpgradeTable`, `PerkRegistry`, `SpatialGridInventory`, `CtbTurnTimeline`) + `foreplay-core` (`WorldDirector` 4-tier streaming, `MassCity` traffic signals & 64-byte `VatCrowdBatcher`, `pcg_graph`, `sdf_caves` Surface Nets) + `foreplay-physics::grab_and_time` (`ReplicatedGrabHandle`, `ServerGrabArbiter`, `TimeDilationController`, `TimeBubble`).
- **Automation Core (`foreplay-rpg::factory_waves`):** `FactoryNetwork` (`Miner`, `Smelter`, `Assembler`, `Generator`, `Storage`, `ResearchLab`), `BeltLink` (`Mk1..Mk3`, `item_filter`), `satisfaction_ratio` brownout scaling, `TechResearchTree`, `HordeWaveDirector`, `ScorestreakTracker`.

#### Concrete Gaps vs. `Tears of the Kingdom` & `Factorio`
1. **No `TotK` Multiplicative Chemistry / Elemental Propagation Grid:** Status effects (`StateEffect`) exist only inside individual `AbilitySystemComponent`s; world props, terrain patches, and water bodies cannot exchange temperature, ignition, conductivity, or updrafts multiplicatively.
2. **No `Ultrahand` Multi-Body Weld Graph or `Recall` Per-Object Rewind Ring:** `ReplicatedGrabHandle` manipulates one rigid body (`grab_and_time.rs`) and `TimeDilationController` scales time forward globally/locally (`0.01..=1.0`), without **composable socket/weld assembly graphs** or **reverse-time kinematic playback (`Recall`)** on a single body while the world continues forward.
3. **String-Keyed `FactoryNetwork` Without Belt Transport-Line Compression or Chunk Sleep Masks:** `FactoryNetwork` iterates `BTreeMap<String, MachineNode>` and `BeltLink`s every tick; at large factory scale (10,000+ belts), per-item ticks and active polling of full/idle machines create $O(N)$ overhead instead of `Factorio`'s $O(1)$ transport-line gap compression and sleep-wake bitmasks.

#### Head-to-Head Matrix & Unified Clean-Room Extensions

| Subsystem | Foreplay Current Baseline | `Tears of the Kingdom` Benchmark | `Factorio` Benchmark | Clean-Room Target Upgrade |
| :--- | :--- | :--- | :--- | :--- |
| **World Physics & Chemistry** | `StateEffect` per entity + `ShallowWaterGrid` (`foreplay-render::water`) | **Multiplicative Chemistry Matrix:** Material × Element (`Fire/Ice/Water/Shock/Wind`) propagates across grass, wood, metal, air | Pollution & fire spread on chunk grid | **`foreplay-physics::chemistry`:** Sparse spatial cell/body state `{ material, temp_c, wet, charge, updraft_vec }` with fixed-tick state transitions |
| **Object Assembly & Time Reversal** | Single-body `ReplicatedGrabHandle` + forward-time `TimeBubble` (`grab_and_time.rs`) | **Ultrahand** arbitrary weld assemblies + **Recall** reverse kinematic trajectory per object | Blueprint ghost placement & bot construction | **`WeldAssemblyGraph`** (composite inertia + break-force edges + powered `DeviceSlot`) + **`RecallHistoryRing`** (1,800-tick ring buffer per dynamic body) |
| **Factory & Logistics** | `FactoryNetwork` (`BTreeMap<String>`, single-rate `BeltLink`, brownout ratio) | N/A | **Belt Transport-Line Gap Lists**, 2-lane sideloading, fluid pressure box model, **sleep-wake chunk bitmasks** | **`BeltTransportLine`** contiguous slot-gap compression + `MachineSleepBitset` + `WorldDirector` Tier-3 analytical production rate |

#### Clean-Room Design Specifications
1. **Multiplicative Chemistry Rule Table (`foreplay-physics::chemistry`):**
   - `MaterialClass`: `Wood`, `Metal`, `Stone`, `Water`, `Ice`, `Foliage`, `Explosive`, `Air`.
   - Deterministic fixed-tick propagation rules:
     - `Fire + Wood/Foliage` (dry & $T \ge T_{\text{ignite}}$) -> spawns `Combustion` cell + vertical **thermal updraft** (`WindField` $\mathbf{u}_y \propto \sum \text{fire\_area}$, enabling glider/parachute lift without scripted vents!).
     - `Water + Shock` -> radial conductive sphere ($R = R_0 \sqrt{Q_{\text{charge}}}$, capped at `12 m`), chaining across `Metal` `WeldAssemblyGraph` edges.
     - `Ice + Water` -> crystallizes surface `IceSlab` collider (buoyant via `BuoyancySolver`).
2. **Ultrahand `WeldAssemblyGraph` + `RecallHistoryRing` (`foreplay-physics::grab_and_time`):**
   - Extend `ReplicatedGrabHandle` to attach a dragged body onto a target body's surface normal via a `WeldEdge { body_a, body_b, local_pose, break_force_n }`, recomputing composite mass/inertia tensor via parallel axis theorem (`Rapier` compound collider or high-stiffness fixed joint) and triggering `DeviceSlot` power activation when struck.
   - Add `RecallHistoryRing` (`VecDeque<BodyPoseSample>` capacity `1,800` ticks = 30 s at 60 Hz) recording `(tick, pos, rot, vel, ang_vel)` compressed via delta threshold; activating `Recall` locks the target body into kinematic reverse playback along the ring while `WorldDirector` and all other bodies run forward.
3. **`Factorio`-Grade Logistics Upgrade (`foreplay-rpg::factory_waves`):**
   - Replace per-item string lookups inside hot belt ticks with interned `ItemId(u32)` + **`BeltTransportLine`** (storing `(item_id, gap_to_next)` pairs so only the front blocked item's gap changes, updating an entire 100-tile belt in $O(1)$ per tick).
   - Add `active_machine_bitset` so `OutputFull`, `Idle`, and backed-up `Storage` nodes sleep with zero CPU tick until woken by an inserter or upstream state change.
   - Integrate with `WorldDirector`: factories inside `Tier3BackgroundSim` advance via net steady-state throughput rate multiplied by `accumulated_dt`.

---

### 2.5 3D Platformers & Stylized Traversal (`Super Mario 64 / Odyssey` `libsm64` + `Celeste`)

#### What Foreplay Already Has
- **`foreplay-physics::character_controller`:** `CharacterBody3DController` / `2D` implementing Godot-4 `move_and_slide`, `step_height`, `floor_snap_length`, `floor_max_angle`, `platform_velocity` carryover.
- **`foreplay-physics::parkour_climb`:** `FreeClimbController` (multi-ray probes, curved-wall basis, inner/outer 90° corner wrap, stamina leap, mantle), `GrapplePendulumSolver`, `SwimController`.

#### Concrete Gaps vs. `libsm64` & `Celeste`
1. **Single-Step `move_and_slide` vs. `libsm64` Quarter-Step Subdivision & Surface Categorization:** `CharacterBody3DController` runs `max_slides` over a single full-step `dt`, risking corner snagging or thin-wall tunneling at `Odyssey`/dash velocities, and lacks `SM64`-style explicit wall push-out before floor/ceiling resolution.
2. **No Momentum Jump-Chain / Dive-Roll Move-Set:** Missing `SM64/Odyssey` **Triple Jump** (landing combo window), **Long Jump** (crouch + forward jump), **Backflip / Sideflip**, **Dive -> Roll** chain, and **Wall-Kick** cling window.
3. **No `Celeste` Subpixel/Spatial Forgiveness:** Missing **Head & Ledge Corner Correction** (nudging past minor geometry overhangs instead of halting velocity), **Apex Gravity Halve** (widening peak jump precision), and **Variable Short-Hop Cut**.

#### Clean-Room Synthesis (`foreplay-physics::mover2` / `character_controller` Platformer Preset)

| Feature | `Super Mario 64 / Odyssey` (`libsm64`) | `Celeste` | Foreplay Clean-Room Specification |
| :--- | :--- | :--- | :--- |
| **Collision Stepping** | **4 quarter-steps** per tick (`dx / 4`): wall push-out -> floor height/slope -> ceiling bonk | Subpixel remainder accumulators + **corner correction** | **`quarter_step_move`:** 4-substep collision sweep separating `Wall` ($|n_y| < \cos\theta_{\text{wall}}$), `Floor` ($n_y \ge \cos\theta_{\text{floor}}$), and `Ceiling` ($n_y < -\cos\theta_{\text{ceil}}$) |
| **Corner Correction** | Floor ledge-pop forgiveness | **Head-Bonk & Horizontal Ledge Nudge** (`<= 4 px` / `0.25 m`) | On upward/lateral hit within `corner_nudge_m` (`0.22 m` 3D / `0.15 m` 2D), cast offset clearance probe; if clear, shift laterally/upward and **preserve 100% velocity** |
| **Vertical Jump Feel** | Distinct arc curves per jump state | **Apex Gravity Halve** ($0.5 g$ when $|v_y| < v_{\text{apex}}$ & held) + **Coyote** (`80–100 ms`) + **Buffer** (`120 ms`) | `JumpArcFeelSpec` with `apex_threshold_mps`, `apex_gravity_scale = 0.50`, `release_gravity_scale = 2.2`, `coyote_secs = 0.09`, `buffer_secs = 0.12` |
| **Expressive Move-Set** | **Triple Jump** (`1x -> 1.25x -> 1.65x`), **Long Jump**, **Sideflip** ($\Delta\theta > 135^\circ$), **Dive-Roll**, **Wall-Kick** | **Wave-Dash / Hyper-Dash** (jump out of downward-diagonal dash keeps speed + refreshes dash) | `PlatformerChainState` tracking `jump_chain_step` (`0..=2`), `chain_grace_ticks` (`8` at 60 Hz), `wall_cling_ticks`, and `DiveRoll` momentum carry |

#### Clean-Room Equations (`PlatformerController`)
1. **Triple-Jump & Sideflip State Rules:**
   - Landing sets `chain_grace_ticks = 8` (`133 ms` at 60 Hz). Jumping before expiry while $\|\mathbf{v}_{xz}\| \ge v_{\text{min\_chain}}$ advances `jump_chain_step = (step + 1).min(2)`, scaling $v_{y,0}$ by `[1.00, 1.22, 1.55]`.
   - If horizontal stick $\hat{\mathbf{w}}$ opposes current velocity ($\hat{\mathbf{w}} \cdot \hat{\mathbf{v}}_{xz} < -0.707$, i.e., $> 135^\circ$ turnback) above $v_{\text{sideflip}}$, jumping triggers **Sideflip** ($v_y \leftarrow 1.38 v_{\text{jump}}$, reversing $\mathbf{v}_{xz}$ cleanly).
2. **Celeste Apex Gravity Halve & Corner Correction:**
   $$g_{\text{eff}}(v_y, \text{held}) = \begin{cases} 0.50 \, g & \text{if } |v_y| < v_{\text{apex}} \land \text{jump\_held} \\ 2.25 \, g & \text{if } v_y > 0 \land \neg\text{jump\_held} \\ g & \text{otherwise} \end{cases}$$
   On ceiling collision while $v_y > 0$, test $\pm \Delta x, \pm \Delta z$ shifts up to `corner_nudge_m = 0.22 m` (16 radial/cardinal samples in 3D, 2 in 2D); take the smallest clear offset and keep $v_y$ unzeroed.

---

### 2.6 Cyberpunk Systems, Cyber-City Streaming & WebGPU Noir (`Redscript` + `DYSTOPIA // CODE NULL` + `nxrs`)

#### What Foreplay Already Has
- **Core & Physics:** `foreplay-core::{mass_city, world_director, pcg, pcg_graph}` (4-tier streaming, `MassCity` traffic/crowd batching), `foreplay-physics::{mover2, parkour_climb, grab_and_time, vehicle}` (`TimeDilationController`, `TimeBubble`), `foreplay-abilities::{AbilitySystemComponent, AttributeSet, GameplayTagContainer}`, and `foreplay-render::{pbr_gi, gpu_gi_compute, wavefront_restir, meshlet, wgpu_backend}`.
- **Three.js / WebGPU Tooling (`GPL-3.0-only`):** `foreplay-threejs::{compiler, importer, transpiler, feel}` and `foreplay-export`.

#### New Targets & What to Extract (Including Further-Study Candidates)
1. **`https://dystopia-noir.netlify.app/` (*DYSTOPIA // CODE NULL* — WebGPU + Three.js TSL):**
   - **Why It Matters:** Live browser noir cyber-city patrol game (*fly `SABLE` patrol spinner, launch `KITE` drone, hunt armed robbers across a procedural rain-soaked island city; 10 calls / 10 bosses; `/?freeroam`*). Its Rolldown/Vite bundle exposes un-obfuscated semantic chunk names in HTML `<link rel="modulepreload">` tags:
     - **World & City PCG:** `CityLayout-*.js`, `island-*.js`, `islandBridge-*.js`, `blocks-*.js`, `corridor-*.js`, `plan-*.js`, `ground-*.js`, `roadLevel-*.js`, `staticRoots-*.js`.
     - **Atmosphere & TSL Shaders:** `Atmosphere-*.js`, `Sky-*.js`, `SkyLights-*.js`, `haze-*.js`, `rainBeams-*.js`, `rainField-*.js`, `drops-*.js`, `heroWater-*.js`, `noir-*.js`, `drivers2TSL-*.js`, `materials-*.js`, `decals-*.js`, `fx-*.js`.
     - **Streaming, LOD & Perf:** `perfCuts-*.js`, `qualityTiers-*.js`, `detailRange-*.js`, `attrUpload-*.js`, `atlas-*.js`, `builder-*.js`, `parts-*.js`, `segFont-*.js`.
   - **Clean-Room Rust Optimization Goal:** Extract the procedural city/island math, `detailRange`/`qualityTiers` LOD rules, `SABLE` + `KITE` flight/drone kinematics, and rain/haze/neon TSL equations via REA (`analyze_javascript_application`), then reimplement natively in `MPL-2.0` Rust (`foreplay-core::pcg` + `world_director` multi-threaded chunking, `foreplay-physics::vehicle`, `foreplay-render` pre-compiled WGSL + GPU instancing) with zero JS/GC/bridge overhead and dual native + WASM/WebGPU export.
2. **`0xra0/cyberpunk2077-redscript-decompiled` + `jac3km4/redscript` + `jac3km4/red4ext-rs`:**
   - **Stat Modifier & Status Effect Graph:** How cyberware (Sandevistan, Mantis Blades, cyberdecks) and quickhacks push additive/multiplicative modifiers and state tags onto an entity's stat pool without hardcoded `if/else` spaghetti (`foreplay-abilities::AttributeSet` + `foreplay-rpg`).
   - **`playerStateMachineLocomotion.reds`:** Explicit locomotion states (`Stand`, `Crouch`, `Sprint`, `Slide`, `DoubleJump`, `AirHover`, `Climb`, `Vault`) with strict transition predicates and stamina/cooldown gates (cross-check against `foreplay-physics::mover2`).
   - **Per-Entity Time Dilation (`delta_time * entity.time_scale`):** Extend `foreplay-physics::grab_and_time::TimeDilationController` so player, AI, projectiles, and particles tick at independent time scales.
   - **`jac3km4/redscript`:** Typed, hot-reloadable gameplay scripting VM boundary separated from core Rust engine ticks (`foreplay-script`).
3. **`ChrisColeTech/nxrs`:**
   - Pure-Rust Switch ARM64 static recompiler + OS/Vulkan/WASM runtime; study for `foreplay-porthost` AOT binary lifting and HAL traits.
4. **Further-Study Candidates (Inspect Deeper Before Committing Implementation):**
   - **`horizon-rust/horizon` & `Veloren` (`common` + `world`):** Async background sector loading, spatial hashing, and LOD worker-thread patterns to see if anything outperforms `foreplay-core::world_director`.
   - **`dariulone/cyberpunk-vr-port` & `bevy-tnua`:** Study `cyberpunk-vr-port` for clustered forward+/deferred neon lighting, SSR on wet asphalt, height-based exponential fog, and diegetic 3D UI; study `bevy-tnua` for floating-capsule coyote/buffer/moving-platform patterns vs. `mover2.rs`.

---

### 2.7 Cross-Era "Best-in-Class" Game Feel Synthesis -> Template Defaults

> **Core Principle:** Newer "hyper-realistic" games frequently regress in moment-to-moment *feel* (sluggish input lag, overly punishing physics, rigid animation lock) compared to classic genre peaks (e.g., *Skate 2/3* vs. modern sim-skaters, *Super Mario 64* / *Celeste*, *Titanfall 2*, *Bloodborne* / *Sekiro*, *Burnout 3*). Before locking any `templates/` defaults, a dedicated **Game-Feel Review Agent** audits *why* each classic felt best and encodes those invariants as `foreplay_ir::FeelSpecKnob` presets (`EditorCommand::TuneFeelSpec` + `foreplay-atlas::timetravel::FeelSpecLiveChange`).

| Genre / Template | Classic Peak vs. Modern Regression | Why the Classic "Feels" Better (Invariants to Preserve) | Target Foreplay Default Preset (`FeelSpecKnob`) |
| :--- | :--- | :--- | :--- |
| **Skate (`templates/skate-sandbox/`)** | *Skate 2/3* + *THPS* vs. stiff modern sim-skaters | `120 Hz` Flick-It responsiveness, subtle magnetic rail/coping snap, momentum-conserving acid drops, forgiving bail recovery | `SkateHybridMode::HybridPro` as template default (`PureSim` & `ArcadeCombo` as one-click `FeelSpecKnob` presets) |
| **3D / 2D Platformer** | *SM64* / *Odyssey* / *Celeste* vs. floaty capsule physics | 4-quarter-step wall/floor split, `80–120 ms` coyote & jump buffer, `0.5x` apex gravity halve, head/ledge corner-correction nudge | `PlatformerFeelPreset::ExpressiveClassic` (`corner_nudge_m = 0.22`, `apex_gravity_scale = 0.50`) |
| **FPS / Parkour (`templates/voyager-fps/`, `lyra-modular-shooter/`)** | *Quake III* / *Titanfall 2* / *CoD MW* vs. heavy inertia-locked shooters | Sub-stepped `RecoilAxis` (`1/360 s`), dual-channel camera vs. viewmodel kick, bounded `PM_AirAccelerate` + wallrun momentum carry | `Mover2Pipeline::KineticArena` / `Tactical` presets + `RecoilAxis` defaults |
| **Soulslike / Action (`templates/action-rpg/`)** | *Dark Souls* / *Bloodborne* / *Sekiro* / *DMC5* vs. floaty/spongey clones | Queue-on-release dodge (`<= 180 ms`), phase-locked boss `TurnRateCurve` (0–25°/s active swing), `8`-tick parry + asymmetric hitlag | `DuelFeelPreset::CrispCommitment` (tight hitstop, clear recovery cancel windows, zero-snap boss swings) |
| **Arcade Vehicle / Spinner** | *Burnout 3* / *NFS MW* vs. sterile sim-tires | Counter-steer drift assist, speed-scaled camera FOV/shake, boost-on-near-miss/takedown feedback | `VehicleFeelPreset::ArcadeDrift` (with `SimGrip` toggle for realistic projects) |

**Agent Deliverable:** Produce `docs/ports/03_game_feel_defaults_matrix.md` and wire each genre's winning `FeelSpecKnob` defaults into `templates/*/feel_defaults.ron` so every new Foreplay project starts with "best-in-class" feel out of the box.

---

## 3. Prioritized REA & Recomp Target Execution Matrix

All work follows Foreplay's **Stage A -> Stage B (`MPL-2.0` clean-room) -> Stage C (`foreplay-porthost` + `foreplay-verifier` CI gate)** pipeline:

| Priority | Target Source / Binary / Decomp | Toolchain & Extraction Method | Extracted Invariants & Schemas (`[V]`/`[S]`/`[D]`/`[?]`) | Target Foreplay Crate (`MPL-2.0`) | `foreplay-porthost` 1,000-Frame Oracle & `foreplay-verifier` Gate (`GPL-3.0-only`) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **P0** | **`_refs/Claude-of-Duty` + `ioquake3` / `cormac-obrien/richter` + `Speed-Academy`** | Direct read-only source audit + `ETGold` / `Q3` `PM_AirAccelerate` math + `OracleClock` capture | `[S]` Two-layer `RecoilAxis` (`MAX_SUB_DT = 1/360 s`), `[S]` seeded recoil snake vs. spread cone, `[S]` dual-ray backface penetration + exit deflection, `[V]` `PM_AirAccelerate` & `Titanfall 2` wallrun/slide-hop constants, `[D]` `Halo` red-reticle magnetism & melee lunge, `[S]` `DOOM` Push-Forward drop bus | `foreplay-fps`, `foreplay-physics::mover2` *(new unified module)*, `foreplay-abilities` | **1,000-frame FPS movement & ballistic oracle:** bit-exact `FpsAgentSnapshot` rollback hash parity + energy-conservation `proptest` (`verify_fps_ballistics_energy_monotonicity_and_rollback`) + penetration entry/exit parity |
| **P0** | **`Skate 2/3` (`default.xex` / `sk82_na_m.xex`) + `THPS` / `SSX` (`PS2Recomp` / `XenonRecomp`) + `xtricky`** | `RecompManifest` SHA-256 BYO-ROM + `XenonRecomp`/`PS2Recomp` trace logger + `skate2-rust-port` / `skate3clone` behavioral specs | `[V]` `120 Hz` (`2 × 60 Hz`) physics permits, `[S]` `SkateHybridMode` (`PureSim` / `HybridPro` / `ArcadeCombo`), `[V]` revert-to-manual decay, `[S]` acid-drop & spine-transfer conservation, `[S]` wallride/wallplant, `[D]` balance penalty scaling & `SSX` Flow/Uber meter | `foreplay-physics::skate::{mod, board, flickit, transition}` | **10-scenario 1,000-frame Skate oracle gauntlet** (`run_1000_frame_differential_gate`, `pos <= 1e-4 m`, `vel <= 1e-3 m/s`, `state_enum == exact`) + `prop_skate_flickit_fuzz_and_120hz_rollback_hash_equality` across all 3 `SkateHybridMode`s |
| **P1** | **`openkumite` + `melee-pc` (`doldecomp/melee` / `aurora`) + `tartarus` (`src/combat/ff/`) + Soulslike Suite (`ds3-open-re`, `soulstruct`, `rotten-souls`, `ash`, `Godot-Souls-like`, `souls-like-boss-fight`)** | `openkumite` frame-data audit + `soulstruct`/`ash` schema & AI bytecode extraction + `rotten-souls` TSL/Rapier audit + `ds3-open-re` Rust proto audit | `[S]` Two-tier Soulsborne `PoiseState` + per-attack hyperarmor window, `[S]` `TurnRateCurve` per ability phase, `[D]` queue-on-release dodge + `OmniRoll`/`LockedQuickstep`, `[S]` `DMC5` `EnemyStep` + `MH` `MV × Sharpness × Hitzone`, `[S]` `ESD`/`EMEVD` boss HSM + input-reading counters + DS3 async matchmaking proto | `foreplay-abilities::{lib, duel}`, `foreplay-core::{camera_rig, anim_tree}`, `foreplay-ai`, `foreplay-net`, `foreplay-threejs` | **1,000-frame Duel Combat & Rollback Oracle:** zero NaN/underflow `proptest`, deterministic deflect/posture/poise break transitions, zero-snap boss swing turn-cap verification, `EnemyStep` air reset invariant |
| **P1** | **`nickmass/libsm64-rust` (`N64Recomp` / `libsm64`) + `Celeste` (REA / `inspect_managed_artifact`) + `TRX`** | `N64Recomp` MIPS trace + `libsm64` surface-step spec + REA C# inspection of user-owned `Celeste.exe` (`inspect_managed_artifact`) | `[V]` 4-quarter-step wall/floor/ceiling collision split, `[S]` Triple-Jump (`8`-frame grace) / Long-Jump / Sideflip / Dive-Roll / Wall-Kick FSM, `[V]` `Celeste` corner-correction nudge (`0.22 m` 3D / `4 px` 2D) + `0.5x` apex gravity halve + coyote/buffer | `foreplay-physics::{mover2, character_controller, parkour_climb}` | **1,000-frame Platformer Traversal Oracle:** 0 corner-snags on head-bonk corner-correction sweeps, zero wall-tunneling at `30 m/s` quarter-steps, bit-exact `CharacterBody3D` rollback |
| **P1** | **`https://dystopia-noir.netlify.app/` (*DYSTOPIA // CODE NULL*) + `cyberpunk2077-redscript-decompiled` + `jac3km4/redscript`** | Static fetch of un-obfuscated JS chunks + REA `analyze_javascript_application` + `.reds` state/stat graph audit | `[S]` Island/city grid PCG (`CityLayout`, `island`, `blocks`), `[S]` `perfCuts`/`qualityTiers`/`detailRange` LOD rules, `[S]` `SABLE`/`KITE` flight/drone kinematics, `[S]` TSL rain/haze/neon equations (`drivers2TSL`), `[S]` Cyberware Stat Modifier Graph & `time_scale` | `foreplay-core::{pcg, world_director, mass_city}`, `foreplay-physics::{mover2, vehicle, grab_and_time}`, `foreplay-abilities`, `foreplay-render`, `foreplay-script`, `templates/dystopia-noir/` | **Dystopia-Noir Clean-Room Perf & Parity Gate:** multi-threaded native city chunking + GPU-instanced WGSL pass (`foreplay-render::benchmark`), bit-exact `SABLE`/`KITE` 120 Hz rollback, and Stat-Modifier `proptest` invariants |
| **P2** | **`Hyper Gamedev Suite` + `reone` + `dx-rust` + `mudcrab` + `Factorio`-grade logistics + `TotK` Chemistry** | Offline UE deep-scrape + `reone` / `dx-rust` source patterns + headless simulation profiling | `[D]` Sparse `ChemistryField` (`Fire/Ice/Water/Shock/Wind` updraft & conductivity rules), `[S]` `WeldAssemblyGraph` + `1,800`-tick `RecallHistoryRing`, `[S]` `BeltTransportLine` gap compression + `MachineSleepBitset` + `WorldDirector` Tier-3 analytical factory step | `foreplay-physics::{chemistry, grab_and_time}`, `foreplay-rpg::factory_waves`, `foreplay-core::world_director` | **1,000-frame Sandbox & Megabase Scale Gate:** mass/item conservation `proptest` across 10,000-belt sleep/wake networks, `RecallHistoryRing` exact reverse pose match, `WorldDirector` teleport hysteresis invariance |
| **P2** | **`z-rust` (`MIT`) + `ChrisColeTech/nxrs` + `ps3recomp` (`demons-souls-recomp` / `dark-souls-ps3-recomp`) + PS4 HLE (`bbport` / `LanternEngine` / `bloodborne-pc-vulkan`) + `N64Recomp` / `XenonRecomp` / `PS2Recomp` / `Shipwright` / `sunsided/room`** | `z-rust` `recompiler/` + `nxrs` ARM64 lifter + `ps3recomp` PPU/SPU -> Metal/Vulkan + PS4 x86-64 HLE + `room` strangler-fig `c_tests/` harness | `[S]` Standardized `RecompManifest` v2 (adding input-mapping & frame-budget schema), unified `OracleClock` trace bus, multi-console `HostHal` traits (including PS3 PPU/SPU & PS4 HLE Vulkan/XPBD cloth), and **Port Diff** divergence timeline in `foreplay-editor` | `foreplay-porthost` (`GPL-3.0-only`), `foreplay-editor` (`GPL-3.0-only`), `foreplay-harness` (`GPL-3.0-only`) | **`foreplay-porthost` CLI & License CI Gate:** `foreplay-harness --headless --oracle-run` across all genre traces + `verify_workspace_mpl_gpl_license_boundary` 100% pass |
| **P2 (Study)** | **`horizon-rust/horizon` + `Veloren` (`common`/`world`) + `dariulone/cyberpunk-vr-port` + `bevy-tnua`** | Shallow-clone Stage-A architecture audit against existing Foreplay crates | `[?]` Async spatial-hash sector streaming deltas vs. `world_director.rs`, `[?]` clustered forward+ neon/SSR/volumetric fog tricks vs. `pbr_gi.rs`, `[?]` floating-capsule platform inheritance vs. `mover2.rs` | `foreplay-core::world_director`, `foreplay-render`, `foreplay-physics::mover2` | **Stage-A Audit Report (`docs/ports/`):** harvest only net-new optimizations that beat Foreplay's existing baseline |

---

## 4. Immediate Next Execution Actions

1. **Wave R-FPS (`foreplay-physics::mover2` + `foreplay-fps`):** Port `Claude-of-Duty`'s `RecoilAxis` (`MAX_SUB_DT = 1/360 s`), dual-channel camera/viewmodel kick + lag, seeded recoil snake, and dual-ray backface penetration into `foreplay-fps`, while standing up `foreplay-physics::mover2` unifying `TacticalLocomotion`, `Quake III`/`Titanfall 2` air-accel + wallrun, `Halo` red-reticle magnetism/lunge, and `SM64`/`Celeste` quarter-step + corner-correction.
2. **Wave R-Skate (`foreplay-physics::skate`):** Add `SkateHybridMode` (`PureSim` / `HybridPro` / `ArcadeCombo`), `RevertWindow`, `TransitionSurface` (spine transfer + acid drop), `WallRide` / `Wallplant`, repeat-scaled balance drift, and `FlowMeter` / `Uber` tricks—verified via `foreplay-porthost` 10-scenario 1,000-frame oracle traces.
3. **Wave R-Duel (`foreplay-abilities::duel` + `foreplay-ai` + `foreplay-net`):** Add Soulsborne `PoiseState` + `TurnRateCurve` + queue-on-release `OmniRoll`/`LockedQuickstep`, `DMC5` `AerialCombatState` + `EnemyStep` jump-cancel, and `Monster Hunter` `MV × Sharpness × Hitzone` execution + dynamic hitlag, informed by `soulstruct` (`ESD`/`EMEVD`), `ash`, `Godot-Souls-like-Game-Template`, `souls-like-boss-fight` (input-reading boss), `rotten-souls` (WebGPU/TSL/Rapier), and `ds3-open-re` (`dks3_proto` async netcode).
4. **Wave R-Sandbox (`foreplay-physics::{chemistry, grab_and_time}` + `foreplay-rpg::factory_waves`):** Add `ChemistryField` elemental propagation, `WeldAssemblyGraph` + `RecallHistoryRing`, and `BeltTransportLine` + `MachineSleepBitset` megabase optimization.
5. **Wave R-Cyberpunk & Dystopia-Noir (`foreplay-core::{pcg, world_director, mass_city}` + `foreplay-physics::{vehicle, grab_and_time, mover2}` + `foreplay-abilities` + `foreplay-render`):** Run Stage-A REA (`analyze_javascript_application`) on `https://dystopia-noir.netlify.app/`'s un-obfuscated JS chunks (`CityLayout`, `island`, `blocks`, `Atmosphere`, `haze`, `rainBeams`, `rainField`, `drivers2TSL`, `perfCuts`, `qualityTiers`, `detailRange`) and audit `cyberpunk2077-redscript-decompiled` + `redscript` + `nxrs` + the P2 study targets (`horizon`, `Veloren`, `cyberpunk-vr-port`, `bevy-tnua`), then build a clean-room `MPL-2.0` native + WebGPU `templates/dystopia-noir/` game & cyberpunk stat/time-dilation extensions.
6. **Wave R-FeelDefaults (`foreplay-ir::FeelSpecKnob` + `templates/`):** Assign a Game-Feel Review Agent to audit why classic genre peaks (*Skate 2/3*, *THPS*, *SM64/Celeste*, *Titanfall 2*, *Bloodborne/Sekiro/DMC5*, *Burnout 3*) feel better than stiffer modern counterparts, publish `docs/ports/03_game_feel_defaults_matrix.md`, and encode those winning invariants as default `FeelSpecKnob` presets across `templates/*/feel_defaults.ron`.
