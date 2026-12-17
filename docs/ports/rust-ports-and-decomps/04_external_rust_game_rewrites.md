# External Rust game rewrites — study and classic-feel register

**Status (2026-12-15):** Study leads only; no code or assets pulled into the
engine. Metadata/licences checked against the GitHub API on 2026-12-15.
These are lessons and candidates, not replacements for the Hyper → Voyager →
Convergence sequence. Keep the current tracks untouched; any integration is a
separate, gated deferred item.

Our rule for all four: study how the classic game *felt* and how its systems
worked, then build our own equivalent with the engine's data-oriented,
deterministic architecture. Do not ship any original game's assets, names,
logos, audio, fonts, maps, UI or other copyrighted content, and verify licence
terms before reusing any code. User-owned game files must stay outside the
repository.

## Register

| Repository | Licence | What it is | Classic feelings/lessons to derive | Relationship to our engine |
| :--- | :--- | :--- | :--- | :--- |
| [`slaterain/nv-rs`](https://github.com/slaterain/nv-rs) | **GPL-3.0-only** | Fallout: New Vegas rebuilt in Rust, aiming to play exactly like the original; own-copy data, quests, dialogue, combat, V.A.T.S., Pip-Boy, saves, mods/DLCs; Vulkan/Metal; ~11k of ~47.8k functions native Rust so far | Open-world RPG feel: dialogue trees/checks, quests, factions/reputation, companions, V.A.T.S.-style targeting, Pip-Boy UI/inventory, equipment condition/repair, survival/Hardcore needs, quest/save state persistence, mod/load-order/plugin compatibility; batch-translation + differential-oracle methodology | Study `foreplay-rpg`/`foreplay-abilities`/`foreplay-ai`/`foreplay-assets` and save/mod compatibility; GPL code can go to Fernbank's GPL layer, not MPL runtime without permission; huge scope — selective lessons only |
| [`tnrjns/faith-runner`](https://github.com/tnrjns/faith-runner) | **MIT** | Mirror's Edge-style first-person movement with a standalone `crates/faith_move` controller (depends only on `glam`) and a Bevy greybox course; game files read from the user's install | First-person parkour feeling: sprint build-up speed curve, momentum-carrying turns, dodge jumps, vault/step-up type selection, wallrun/wallclimb/chains, ledge hang/shimmy/pull-up, slide physics, 180° turns, landing/roll/backward land, first-person body/procedural arms, animation-timed phases. Gemini also highlights the full-body `CameraJoint` rig with a swan-neck camera damper and frame-exact footsteps/cloth/hand-slap/breath cues driven by animation frames and surface material sets (verify in repo) | **Best direct-reuse candidate** (MIT, small separable crate): adapt into `foreplay-fps`/`foreplay-physics`/`foreplay-core` movement modes and first-person body; MIT reuse with notices/attribution is allowed. Its formulas were informed by Ghidra inspection of Mirror's Edge, so treat it as behavioural/architectural reference and tune our own constants in `foreplay-ir`; no Mirror's Edge assets/trademarks; verify optional Bevy/oracle parts separately |
| [`vladtrc/iw4L`](https://github.com/vladtrc/iw4L) (upstream) / [`chasmlol/iw4L`](https://github.com/chasmlol/iw4L) (fork/variant) | **Apache-2.0** | Experimental Call of Duty (MW2/IW4 data) runtime in Rust: upstream `winit + wgpu`, chasmlol variant `Bevy + wgpu`; custom asset IR, D3D9 SM3→WGSL shader translation, sorted drawsurf renderer, fixed 17 ms physics step, explicit server frame over native `SimWorld`, client prediction replaying player commands with shared movement/weapon primitives, custom UDP with deltas/reliability/reconciliation, QUIC master/relay, demos; LLM-written and unstable/no releases | Classic MW2-era FPS feeling: mission variety (bomb plant, tanker explosion, sniper/crossbow moments), weapon handling/loadouts/perks, large-map traversal, multiplayer prediction/replay/rollback, deterministic snapshot funnel, asset/shader translation from legacy data; `docs/SIM-STEP.md`, `docs/RENDER.md`, `docs/GSC-RUNTIME.md`, `docs/BOTS.md` are useful reading | Study `foreplay-net` replay/prediction, `foreplay-fps`, `foreplay-physics`, `foreplay-render`/`foreplay-porthost` (asset/shader translation) alongside the lightyear spike; selective Apache-2.0 reuse is allowed with NOTICE/attribution but code is unstable — study first; no CoD/MW2 assets or trademarks |
| [`sprucey149/openbf`](https://github.com/sprucey149/openbf) | **MIT** | Rust/wgpu reimplementation combining Star Wars Battlefront (2004) and Battlefront II (2005) into one game on Windows/Linux/macOS from the user's own copies, no assets included: Instant Action, Galactic Conquest, splitscreen 2–4, LAN up to 16 + bots, current PLAN includes flying vehicles/space battles and 34 ground maps; launcher builds a self-contained game; offline asset bake; deterministic action-tree IR for missions (no Lua VM at runtime); composable mode rulesets; **F9 saves a playtest snapshot** (`openbf_data/playtest/last.json`); macOS Apple Silicon-only, cross-platform LAN still open | Battlefront-classic large-battle feel: Instant Action, Galactic Conquest, class roles, infantry/vehicles (tanks/speeders/walkers/flyers), space assault (capital ships, boarding, sub-system destruction), splitscreen/LAN, mod/texture-pack support, offline asset baking. Gemini additionally reports a zero-recompile `extensions.ron` + mod-cache conversion pipeline, OpenXR VR extension, 134-scenario parity harness and `pack.py` cross-source asset dedup — **verify in the repo** before relying on those specifics | **Study patterns, not a wholesale engine.** MIT code reuse with notices/attribution is permitted; no Star Wars/Battlefront names, assets, logos or likenesses. Highest-value patterns: F9-style deterministic playtest snapshot for `foreplay-harness`; zero-recompile extension/mod pipeline for player/editor; multi-vehicle/space loop for Convergence Phase 4; cross-source asset bake/dedup for `foreplay-export`/`FpckArchive`; map onto existing systems |
| [`chasmlol/reflex2-warp-lab`](https://github.com/chasmlol/reflex2-warp-lab) | **Other / NOASSERTION** (no NVIDIA files included) | D3D12 aim-trainer testbed calling NVIDIA's real Reflex 2 Frame Warp runtime (`nvngx_latewarp.dll` obtained from the user's Steam copy of THE FINALS) for low-latency frame warp; related `reflex2-framewarp-reshade` project exists (verify separately) | Ultra-low input latency/late-lock feel: warping/rewarping a frame against the latest camera/input so aim feels responsive at low render rates; findings about what the runtime does and how to structure a late-warp pass with disocclusion/inpainting. Gemini's latency numbers are claims to verify | **Study-only:** Windows/D3D12 + RTX20+ + NVIDIA runtime is not our cross-platform wgpu/Metal/Vulkan/WebGPU path and the licence is unresolved. Record the latency idea; the Convergence backlog now has an original vendor-neutral late-warp/reprojection research item with legal/patent review and measurable input-latency/visual gates; no NVIDIA binaries/runtime dependency |

## How they relate / what not to expect

- **`faith-runner`** adds a distinct first-person traversal feel we do not fully
  own yet (Mirror's Edge parkour/body), and its crate is small and MIT. Treat
  it as an integration candidate for `foreplay-fps`/`foreplay-physics`/
  `foreplay-core` under the unity controller modes.
- **`iw4L`** is the closest to the FPS side we already cover with Voyager and
  `foreplay-fps`; take the classic CoD mission/weapon/multiplayer feelings and
  the `TickInput → step → Snapshot` / delta-networking lessons rather than
  replacing Voyager or shipping its engine wholesale.
- **`nv-rs`** is a massive RPG/legacy-data compatibility study. Much of the
  RPG surface already exists in `foreplay-rpg`/`foreplay-abilities`/
  `foreplay-ai`; the unique lessons are save/mod/plugin compatibility, exact
  original-game behavior, and large-scale native rewrite/oracle workflow.
- **`reflex2-warp-lab`** is a latency technique study, not a usable
  cross-platform dependency. Borrow the idea only if we can build an original
  vendor-neutral version and validate its latency/visual-cost gates.
- **`openbf`** is the Battlefront-classic study reference (MIT code, but its
  game IP/assets stay out): take the F9 deterministic playtest snapshot, the
  optional extension/mod pipeline pattern, the multi-vehicle/space-assault
  loop and the offline asset-bake/dedup lessons; do not paste its engine
  wholesale or use Star Wars/Battlefront names/assets/trademarks.

## Possible follow-ups (not committed)

- Time-boxed code review of `crates/faith_move` for portability to our ECS /
  physics interfaces; MIT attribution + own assets; test against our state
  machine/replay.
- Read `iw4L` net/sim pipeline and shader/asset translation for ideas relevant
  to `foreplay-net` and `foreplay-porthost`.
- Read `nv-rs` HANDOVER/NATIVE-BATCHES and save/mod/plugin architecture for
  `foreplay-assets`/`foreplay-porthost` and Fernbank GPL possibilities.
- Read `reflex2-warp-lab` FINDINGS and decide whether an original low-latency
  warp/reprojection is worth a renderer prototype; otherwise keep as notes.
- Read `openbf`'s F9 playtest snapshot, launcher/asset-bake and extension/mod
  pipeline for `foreplay-harness`/`foreplay-player`/`foreplay-export`; verify
  Gemini's `extensions.ron`/OpenXR/parity/pack.py claims in the repo first.
- No repository is vendored into the engine; if downloaded, keep study clones
  outside tracked source or in a licence-reviewed references area, with no
  game assets.
