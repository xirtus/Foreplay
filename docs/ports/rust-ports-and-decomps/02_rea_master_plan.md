# Foreplay Engine — Rust Ports & Reverse-Engineering (REA) Master Plan

> **Engine Root:** `/Users/xmacbookm5/Projects/sexlife/Foreplay`  
> **Companion Docs:** [01_feature_audit.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/rust-ports-and-decomps/01_feature_audit.md) · [02_master_engine_capabilities.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/02_master_engine_capabilities.md)  
> **Licensing Guardrail (`AGENTS.md`):** Runtime crates (`foreplay-ir`, `foreplay-core`, `foreplay-abilities`, `foreplay-ai`, `foreplay-rpg`, `foreplay-physics`, `foreplay-render`, `foreplay-audio`, `foreplay-net`, `foreplay-platform`, `foreplay-polyamour`, `foreplay-script`, `foreplay-gdscript`) are strictly **`MPL-2.0`**. Editor/PortHost/Compiler/Verifier crates are **`GPL-3.0-only`**. Never copy GPL/unlicensed source into runtime crates—extract **clean-room behavioral specifications, data schemas, and algorithms** only.

---

## 1. Strategic Goal: Why These Ports Matter for Foreplay

Foreplay already has a strong core (`bevy_ecs 0.20`, `wgpu 30`, `rapier2d/3d`, `foreplay-abilities`, `foreplay-ai`, `foreplay-polyamour`, `foreplay-threejs`, `foreplay-porthost`). What classic/modern **Rust rewrites, clean-room reimplementations, and static recompilations** give us that UE asset packs *cannot* is:

1. **Battle-tested gameplay state machines** (3D fighting frames, KOTOR d20/dialogue/party VFS, open-world vehicle/pedestrian streaming, 6-DOF/platformer traversal).
2. **Rust-native ECS & `wgpu` architecture patterns** (how other Bevy/wgpu ports structure data-driven content pipelines, tag editors, deterministic fixed-point sims, and CLI/AI-first harnesses).
3. **Static recompilation & PortHost tooling** (`pcrecomp`, `aurora`, `RecompOne`, `N64Recomp` patterns for `foreplay-porthost`).
4. **Reusable genre templates** (`templates/`): cRPG/KOTOR-style party RPG, 3D/platform fighter, arcade/sim-arcade racer, immersive sim, and open-world sandbox.

---

## 2. Evaluation of Your Target List (Prioritized by Foreplay ROI)

### Tier 1A — Rust / Bevy / `wgpu` Engine & Rewrite Targets (Highest Priority)

| Repo | What It Is | Key Skills, Tools & Patterns to Extract | Target Foreplay Crates |
| :--- | :--- | :--- | :--- |
| **[renew-engine/renew](https://github.com/renew-engine/renew)** | "AI-first" modular Rust engine (`ash` Vulkan, Q47.16 fixed-point, CLI-first) | Bit-deterministic fixed-point simulation loop, CLI-first agent control & CI verification ergonomics | `foreplay-core::rollback`, `foreplay-harness`, `foreplay-verifier` |
| **[openkumite/openkumite](https://github.com/openkumite/openkumite)** | Rust (`wgpu` + WASM) 3D fighting engine running *Tekken 3* data 1:1 with rollback | 3D fighter frame-data schema, hitbox/hurtbox capsules, sidestep/3D-axis lock, rollback netplay + WASM dual target | `foreplay-abilities::duel`, `foreplay-net`, `foreplay-porthost`, `templates/` |
| **[Grissyelda/dx-rust](https://github.com/Grissyelda/dx-rust)** | Ground-up *Deus Ex* rewrite in Rust + Bevy (with mod support like GMDX) | Immersive-sim systemic world interaction (keypads, hacking, stealth light/noise, augmentations, mod overlay VFS) | `foreplay-ai::perception`, `foreplay-rpg`, `foreplay-porthost` |
| **[Mudcrab-Team/mudcrab](https://github.com/Mudcrab-Team/mudcrab)** | Modern *Skyrim* engine rewrite in Rust + Bevy with asset conversion pipeline | Offline-to-runtime content conversion pipeline, Bevy cell/world streaming, data-driven RPG record registry | `foreplay-core`, `foreplay-rpg`, `foreplay-porthost` |
| **[bcain2121/battalion-wars-2-rust-decomp](https://github.com/bcain2121/battalion-wars-2-rust-decomp)** | Clean-room Rust + Bevy decomp/reimplementation of *Battalion Wars 2* | Hybrid 3rd-person action + squad/RTS command wheel & AI unit orders in Bevy ECS | `foreplay-ai`, `foreplay-core`, `templates/` |
| **[Zoephie/Baboon](https://github.com/Zoephie/Baboon)** | Native Rust GUI tag editor (`blam-tags`) for Halo MCC | Guerilla-style structured tag/schema inspector UX and binary tag reflection | `foreplay-editor`, `foreplay-ir` |
| **[ENDERZOMBI102/BorealisEngine](https://github.com/ENDERZOMBI102/BorealisEngine)** | Rust ECS engine inspired by Valve's Source engine | Source-style entity I/O (`OnTrigger` -> `Input` signal wiring), VPK/BSP/vis-cluster patterns | `foreplay-ir`, `foreplay-core`, `foreplay-render` |
| **[cormac-obrien/richter](https://github.com/cormac-obrien/richter)** | Clean-room Rust + `wgpu` *Quake* engine | Clean `wgpu` BSP/lightmap/PK3 resource loader & console command/cvar architecture | `foreplay-render`, `foreplay-platform` |
| **[monstercameron/LibertyFlux](https://github.com/monstercameron/LibertyFlux)** | AI-agent-assisted function-by-function Rust rewrite of GTA IV RAGE | Agentic decomp/porting workflow patterns + RAGE 64-bit native macOS/ARM64 ABI shimming | `foreplay-porthost`, `docs/ports/` |

---

### Tier 1B — KOTOR / Odyssey Engine Cluster ("Super Key" for cRPG & Co-Op)

KOTOR's Odyssey engine is the cleanest blueprint for **party-based 3D cRPGs, branching dialogue, d20/turn-queue combat, modular area VFS, and drop-in co-op**:

| Repo / Project | Type | What to Extract for Foreplay | Target Foreplay Crates |
| :--- | :--- | :--- | :--- |
| **[seedhartha/reone](https://github.com/seedhartha/reone)** | Clean-room C++ Odyssey engine (with PBR upgrades) | **BIF/KEY/ERF/RIM** archive VFS, **2DA** data tables, **DLG** branching dialogue + camera-cut triggers, **NWScript** bytecode VM/script hooks, d20 combat round queue | `foreplay-rpg`, `foreplay-porthost`, `foreplay-script` |
| **[kotor-coop](https://github.com/McChaffeeFAF/kotor-coop)** | Host-authoritative co-op over `reone` | Party-member ownership assignment, shared vs. per-player dialogue voting, synchronized area transitions | `foreplay-net`, `foreplay-rpg` |
| **[brotor](https://www.reddit.com/r/kotor/comments/1xx8dzc/release_brotor_a_kotor_i_ii_engine_rewrite_in/)** | KOTOR I & II rewrite in **Godot** | Modern controller/UI layout, weapon holstering, speed blur, SSAO/water/grass upgrades — **directly maps to Foreplay's Godot-parity IR** | `foreplay-editor`, `foreplay-ir`, `templates/kotor-crpg/` |
| **[sp00nznet/kotor-recomp](https://github.com/sp00nznet/kotor-recomp)** | Win32 static recomp (`pcrecomp`) of `swkotor.exe` | Uncapped FPS delta fixes, widescreen UI anchoring, shader/grass/lighting patches on top of static recomp | `foreplay-porthost` |
| **[mattlgroff/swkotor1-reconstruction](https://github.com/mattlgroff/swkotor1-reconstruction)** & **[Nexus Mod 1911](https://www.nexusmods.com/kotor/mods/1911?tab=videos)** | KOTOR 1.03 reconstruction & modern overhaul | Exact Odyssey 1.03 combat/AI/camera struct behavior & modern QoL/HUD benchmarks | `foreplay-rpg`, `foreplay-verifier` |
| *(Bonus)* **kjk-engine** | Rust (`Bevy` + `wgpu`) KOTOR data + *Jedi Academy* real-time combat + co-op | Bridging static turn-based KOTOR areas with real-time 3rd-person saber/Force combat in Bevy | `foreplay-abilities::duel`, `foreplay-core` |

---

### Tier 1C — Vehicles, Open-World Streaming & Racing Physics

*(Directly closes Wave 5C's raycast vehicle & open-world streaming gaps)*

| Repo | What It Is | What to Extract | Target Crates |
| :--- | :--- | :--- | :--- |
| **[reburndev/reburn3](https://github.com/reburndev/reburn3)** | *Burnout 3: Takedown* clean-room reimplementation | Arcade drift/boost physics, takedown/crash-camera triggers, traffic AI lanes, spark/deform FX | `foreplay-physics::vehicle`, `templates/` |
| **[007hacky007/nfs-most-wanted-macos-arm64](https://github.com/007hacky007/nfs-most-wanted-macos-arm64)** (+ **nfs-4**, **nfs-porsche**) | Native macOS ARM64 ports of *Need for Speed* | Arcade/sim-arcade tire grip curves, police pursuit heat/rubber-banding, macOS Metal/ARM64 Win32 shims | `foreplay-physics::vehicle`, `foreplay-platform` |
| **[FatalDecomp/ROLLER](https://github.com/FatalDecomp/ROLLER)** | *Whiplash / Fatal Racing* (1995) decomp/rewrite | Loop-de-loop / banked-track spline physics, AI racing lines | `foreplay-physics::vehicle`, `foreplay-core::pcg` |
| **[Kalmarv/rage-engine-formats](https://github.com/Kalmarv/rage-engine-formats)** | RAGE engine file format specs | Drawable/bounds/skeleton/fragment binary layout patterns for `foreplay-porthost` | `foreplay-porthost` |
| **[openrw.org](https://openrw.org/)** (OpenRW) & **[codenamecpp/carnage3d](https://github.com/codenamecpp/carnage3d)** & **[SanAndreasUnity](https://github.com/in0finite/SanAndreasUnity)** | Open-world GTA reimplementations | Pedestrian/traffic spawn rings, wanted-level director, open-world IPL/IDE zone streaming | `foreplay-core::world_director`, `foreplay-porthost` |
| **[SebasKitten/Grand-V](https://github.com/SebasKitten/Grand-V)** | GTA V in Chromium via WASM (`memory64`) + WebGPU | Multi-GB asset range-streaming & WASM memory64 patterns for `foreplay-export` web targets | `foreplay-export::wasm_webgpu`, `foreplay-threejs` |

---

### Tier 1D — Action Combat, Traversal, Porting & Static Recomp Toolchains

| Repo | What It Is | What to Extract | Target Crates |
| :--- | :--- | :--- | :--- |
| **[999sian/melee-pc](https://github.com/999sian/melee-pc)** | *Super Smash Bros. Melee* native PC port (`aurora` + `doldecomp/melee`) | Environmental Collision Box (ECB) diamond, ledge-grab/tech windows, hitlag/SDI/knockback formulas | `foreplay-abilities::duel`, `foreplay-physics` |
| **[kugelrund/Speed-Academy](https://github.com/kugelrund/Speed-Academy)** | *Jedi Academy* speedrun-accurate port | Frame-accurate saber stance/chain physics, strafe-jumping/tickrate determinism | `foreplay-abilities::duel`, `foreplay-physics` |
| **[LostArtefacts/TRX](https://github.com/LostArtefacts/TRX)** / **[TOMB5](https://github.com/TOMB5/TOMB5)** / **[OpenLara](https://github.com/XProger/OpenLara)** | *Tomb Raider* 1–5 clean-room engines | Grid/ledge-grab state machine, underwater/surface camera transitions, room-portal visibility | `foreplay-core::ik_motion`, `foreplay-physics` |
| **[TheForceEngine/TheForceEngine](https://github.com/TheForceEngine/TheForceEngine)** | *Dark Forces / Outlaws* 2.5D engine | Sector/portal rendering, retro INF scripting, iMUSE dynamic music state transitions | `foreplay-audio`, `foreplay-render` |
| **[ZeldaWWHDRecomp](https://github.com/ZeldaWWHDRecomp/ZeldaWWHDRecomp)** / **[EdgeOfTimeRecomp](https://github.com/goliathret/EdgeOfTimeRecomp)** / **[SpideyPS1recomp](https://github.com/GTTeancum/SpideyPS1recomp)** / **[StarFoxSNESRecomp](https://github.com/mstan/StarFoxSNESRecomp)** | Static recompilation ports | Host-layer ABI hooks, widescreen/60fps patches, and `recomp.json` asset-manifest patterns | `foreplay-porthost` |

### Tier 3 — Low Priority / Skip for Now
- **UMK3 iOS Decompiled** (`MaryNCRT`) & **X-Men Mutant Academy 2** (`GTTeancum`): Fighter mechanics are better covered by `openkumite` + `melee-pc`.
- **flipendo** (`kroplabeskidu`): Old UE1 SurrealEngine wrapper—little architectural value over Foreplay's existing UE4/5 ports.
- **awesome-gta6-reverse-engineering** (`Ahmet-Dedeler`): Speculative/leak-tracking index; no usable engine architecture.

---

## 3. What Else to Pull from the Two Awesome Lists

### From `radek-sprta/awesome-game-remakes`
1. **OpenMCM2** *(Rust + WASM)* — *Motocross Madness 2* engine reimplementation: heightfield terrain + dirtbike suspension/air-trick physics in Rust + browser WASM.
2. **cyrus** *(Rust + Bevy)* — *TES Adventures: Redguard* in Bevy: third-person sword combat + island streaming in Bevy ECS.
3. **ETGold** *(Rust + Bevy)* — *Wolfenstein: Enemy Territory* client + dedicated server in Rust/Bevy: FPS netcode, class objectives, lag-compensated hitscan.
4. **vera20k** *(Rust)* — *Red Alert 2* from scratch in Rust: large-scale deterministic lockstep RTS simulation.
5. **OpenMW** *(C++)* — Gold standard for clean-room RPG engine architecture: VFS layering, ESM/ESP plugin overrides, Lua scripting sandbox, and NavMesh streaming.
6. **donut** *(C++)* — *Simpsons: Hit & Run* open-world mission + arcade driving loop.

### From `alexgaoth/awesome-reverse-engineered` (`game-decompilations-reimplementations.md`)
1. **Shipwright / 2Ship2Harkinian** (*Zelda OoT / MM*): Z-targeting lock-on camera, context-sensitive action button, and clean runtime mod/enhancement hooks.
2. **OpenGOAL (`jak-project`)**: Seamless streaming world zones (no loading screens), expressive squash-and-stretch character motion, and custom GC/VM discipline.
3. **OpenRA** / **OpenRCT2**: Deterministic fixed-point / lockstep replay verification (`foreplay-verifier` oracle patterns) and dense simulation UI.
4. **DevilutionX** & **Julius / Augustus**: Tight ARPG dungeon/loot loop & grid/walker city-sim AI.
5. **N64Recomp / XenonRecomp**: Reusable static-recompilation host patterns for `foreplay-porthost`.

---

## 4. Phased REA Execution Plan (Waves R1–R4)

Each wave uses our standard **Stage A (Shallow-Clone Audit → `docs/ports/`) → Stage B (Clean-Room `MPL-2.0` / `GPL-3.0-only` Implementation) → Stage C (`foreplay-verifier` + `cargo test`)** pipeline:

1. **Wave R1 — Rust/Bevy Engine & Tooling Patterns (Fastest Win)**
   - **Targets:** `renew`, `openkumite`, `dx-rust`, `mudcrab`, `Baboon`, `BorealisEngine`.
   - **Goal:** Upgrade `foreplay-harness` CLI/AI-first ergonomics (`renew`), `foreplay-abilities::duel` 3D fighter frame-data & `foreplay-net` rollback (`openkumite`), `foreplay-editor` tag-inspector UX (`Baboon`), and immersive-sim/RPG VFS (`dx-rust`, `mudcrab`).
2. **Wave R2 — KOTOR / Odyssey cRPG + Co-Op Stack**
   - **Targets:** `reone`, `kotor-coop`, `brotor`, `kotor-recomp` (+ `kjk-engine`).
   - **Goal:** Build Foreplay's **cRPG Subsystem** in `foreplay-rpg` (DLG branching dialogue, 2DA data tables, d20/ATB party queue, co-op party ownership & area-transition sync) + `templates/kotor-crpg/` template.
3. **Wave R3 — Vehicles, Open-World Streaming & Traversal**
   - **Targets:** `reburn3`, `OpenMCM2`, `nfs-most-wanted-macos-arm64`, `openrw`, `Grand-V`, `TRX`/`OpenLara`.
   - **Goal:** Ship `foreplay-physics::vehicle` (4-wheel raycast + arcade drift/boost + 2-wheel dirtbike), `foreplay-core::world_director` traffic/pedestrian rings, and `foreplay-export` chunked WASM `memory64`/HTTP range streaming.
4. **Wave R4 — Frame-Accurate Combat & Static Recomp Host**
   - **Targets:** `melee-pc`, `Speed-Academy`, `TheForceEngine`, `Shipwright`, `N64Recomp`/`XenonRecomp`, `ChrisColeTech/nxrs`, `ps3recomp` (`demons-souls-recomp`, `dark-souls-ps3-recomp`), PS4 HLE (`bloodborne_pc`, `LanternEngine`, `bloodborne-pc-vulkan`), plus Soulslike RE/templates (`ds3-open-re`, `soulstruct`, `rotten-souls`, `ash`, `Godot-Souls-like-Game-Template`, `souls-like-boss-fight`).
   - **Goal:** Add ECB/ledge-grab/hitlag/Z-targeting to `foreplay-abilities::duel` & `foreplay-physics`, and standardize `foreplay-porthost` static-recomp/HLE ABI + `recomp.json` manifest loading.
5. **Wave R5 — Cyberpunk Systems & `DYSTOPIA // CODE NULL` WebGPU-to-Rust Optimization** *(Full spec in [02_rea_master_plan.md §2.6](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/02_rea_master_plan.md#L265-L295))*
   - **Targets:** `https://dystopia-noir.netlify.app/` (un-obfuscated Three.js WebGPU/TSL chunks), `0xra0/cyberpunk2077-redscript-decompiled`, `jac3km4/redscript`, `jac3km4/red4ext-rs`, plus further-study audits of `horizon-rust/horizon`, `Veloren`, `dariulone/cyberpunk-vr-port`, and `bevy-tnua`.
   - **Goal:** Extract clean-room procedural city/island streaming, `SABLE`/`KITE` flight/drone physics, noir rain/fog/neon WGSL shaders, and cyberware stat-modifier + per-entity `time_scale` graphs into `MPL-2.0` Foreplay crates + `templates/dystopia-noir/`.
