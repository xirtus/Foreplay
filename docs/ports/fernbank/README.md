# Fernbank GPL project — two-track asset plan

**Status (2026-12-15):** Strategy and planning record. No Fernbank asset has been
replaced yet. The current `Fernbank.app` and `--fernbank` still run the supplied
Hyper assets.

## Two tracks, one player

Foreplay's Rust player runs two things that must not be conflated:

| | **Track H — Hyper port** | **Track F — Fernbank GPL project** |
| :--- | :--- | :--- |
| Goal | Feature, visual and efficiency parity with the supplied Hyper GameDev Suite | An original GPL-3.0-only game on the ported systems, with its own assets |
| Entry | `--hyper`, `hyper-foreplay` | `--fernbank`, `Fernbank.app` |
| Assets | Supplied Hyper content, unchanged: `SKM_Manny`, `SKM_Quinn`, source clips, meshes, materials, audio | Fernbank-remade assets, replaced one at a time |
| Evidence | [Hyper scorecard](../hyper-gamedev-suite/parity.json), [original reference](../hyper-gamedev-suite/original-reference.md), `docs/ports/hyper-gamedev-suite/` | This directory and the [asset register](assets.md) |
| Rule | Never substitute a Fernbank remade asset | Never treat the Hyper source archive as its final asset base |

The plan is sequential: reverse-engineer every part of Hyper into the Rust
Hyper port first, then reverse-engineer every asset for the Fernbank GPL
project one item at a time. **The first Fernbank asset is the NPC/resident
mannequin** (`docs/ports/fernbank/npc-mannequin.md`). The Hyper port keeps
every original model, including the UE5 mannequin bodies.

Fernbank is also the first consumer of selected Foreplay-advantage systems
(better water, weather, rivers, heroic flight) prepared by the
[Convergence track](../convergence/README.md). Those are deliberate
differences from Hyper and are tracked separately from both asset replacement
and Hyper parity.

## Non-negotiable rules

1. **No cross-credit.** A Fernbank replacement check is not evidence for or
   against Hyper parity, and a Hyper source check cannot close a Fernbank
   asset item. `parity.json` stays Hyper-only; Fernbank progress lives in
   [assets.md](assets.md).
2. **Source archive stays source.** Fernbank overrides must not edit or
   rewrite `port_mounts/port-archives/hyper-gamedev-suite` in place. Remade
   assets live in a Fernbank-owned local mount/pack.
3. **Renderer logic is shared; asset data is not.** Ported systems and their
   tests remain the common foundation. Asset identity is what the two tracks
   differ on.
4. **No binary game assets in git.** Original and remade asset binaries stay
   in local mounts (document path and SHA-256 in the register), matching the
   existing Hyper practice. Docs and cook/verify scripts go in the repo.
5. **Licensing boundary.** Keep GPL-only dependencies out of the MPL runtime
   crates per [AGENTS.md](../../../AGENTS.md). Fernbank is the GPL-3.0-only
   project by current direction, but `crates/foreplay-player` is `MPL-2.0`
   today: the exact file/asset GPL boundary must be confirmed before shipping.
6. **Provenance.** Every completed asset records its source identity, authoring
   tool, conversion script and verifier command in [assets.md](assets.md).
7. **Brand isolation (Fernbank only).** Player-facing Fernbank surfaces carry
   no "Unreal Engine"/"Unreal"/"UE"/"Hyper"/source-project names, logos or
   inherited typography; Fernbank must present as its own Rust/Foreplay game.
   Track H keeps source-faithful UI. See [brand-identity.md](brand-identity.md).

## Current reality (verified 2026-12-15)

- `--fernbank` in [main.rs](../../../crates/foreplay-player/src/main.rs) is
  currently rewritten to `--hyper`; [local_apps.rs](../../../crates/foreplay-player/src/local_apps.rs)
  reads the `fernbank` bundle settings, and the built `Fernbank.app` mounts the
  same `port_mounts/port-archives/hyper-gamedev-suite` archive. There is no
  Fernbank asset resolver or override manifest yet.
- Character rendering is source-driven. [hyper_actor.rs](../../../crates/foreplay-player/src/hyper_actor.rs)
  loads `motion/actor.fpa` (player, mesh id `2855` = `SKM_Manny`) and cooked
  `motion/<body>.fpa` bodies with source animation clips; [hyper_residents.rs](../../../crates/foreplay-player/src/hyper_residents.rs)
  builds residents from `placements` using body ids `2855`–`2858`:
  `SKM_Manny`, `SKM_Manny_Simple`, `SKM_Quinn`, `SKM_Quinn_Simple` under
  `Content/Hyper/Locomotion/Chars/Mannequin_UE5/Meshes/`.
- The cooked character caches in the archive are `motion/actor.fpa`,
  `motion/2855.fpa`–`motion/2858.fpa`, `motion/outfit0.fpa`,
  `motion/outfit1.fpa`, `motion/treasure.fpa` and `motion/doe.fpa`. Their
  descriptors are the matching `.json` files plus `motion/catalog.json`.
- All current gates (76 guided walks / 873 checkpoints per style, workspace
  tests, packaged app smoke tests) therefore measure **Track H / source
  assets**. They stay valid for Hyper and do not prove Fernbank asset
  replacement.

## Target design (proposed; not implemented)

1. **Profile separation.** `--hyper` resolves source assets only and never
   consults Fernbank overrides. `--fernbank` / `Fernbank.app` selects the
   Fernbank profile. Profile identity, not a brand string, chooses the asset
   roots.
2. **Override registry.** A Fernbank asset manifest maps a stable source
   identity (for characters, the ids the cooked bindings already reference,
   such as `2855`–`2858` and clip ids) to Fernbank-owned files. Resolution
   order during the transition: Fernbank override → source archive fallback.
   End state: Fernbank has its own archive with no source fallback.
3. **Character contract.** A Fernbank character can be cooked into the same
   data contract the renderer already consumes (`.fpa` skin cache plus
   `.fpclip` tracks keyed to the existing body/clip ids), keeping
   `hyper_actor`/`hyper_residents` logic unchanged. A separate Fernbank GLB
   character renderer is the fallback option if that contract cannot carry
   the new rig. Decide this in the implementation wave, not in the asset
   conversion.
4. **Fernbank app packaging.** The Fernbank bundle eventually mounts a
   Fernbank archive/pack only. The Hyper app/bundle is not repointed.

## Rollout (for returning agents)

| Item | Status | Deliverable |
| :--- | :--- | :--- |
| F0 — Two-track plan docs | **done** (this file set) | README, register, first-asset spec; links from PLAN/AGENTS/play guide |
| F1 — Fernbank asset profile + override contract | **planned** | Profile separation, override manifest/resolution, tests proving Hyper path ignores overrides; no asset swap yet |
| F2 — NPC/resident mannequin (first asset) | **specified, not started** | Cook/retarget the Meshy mannequin for bodies `2855`–`2858`; resident-only scope; see [npc-mannequin.md](npc-mannequin.md) |
| F3 — Player character assets | **planned** | Own spec: player body, `outfit0`/`outfit1`, equipment/accessories, player clips |
| F4+ — Other asset groups | **planned** | Enumerate from the source index, then replace group by group; update [assets.md](assets.md) per item |
| FX — Foreplay-advantage substitutions | **planned** | Replace Hyper water in Fernbank, upgrade weather/atmosphere, add river generator and heroic flight; see below and [Convergence](../convergence/README.md) |
| FB — Brand identity, typography and gallery polish | **planned** | Remove all player-visible Unreal/Hyper/source references; Foreplay/Fernbank type system, modern interaction/motion identity and slick gallery effects; see [brand-identity.md](brand-identity.md) |

## Foreplay-advantage substitutions for Fernbank (planned)

The playable [Surf Cove showcase](../convergence/RAYSYNAPSE_PORT_REPORT.md#fernbanks-native-surf-cove-showcase) exercises native nearshore waves, RockForge wetness, flame and weather effects, campsite recovery, and autonomous dragon flight in the Fernbank Island player. It is a dedicated entry point and has an [original asset register](assets.md#original-surf-cove-showcase).

These intentionally replace Hyper behaviour/looks in Fernbank; they are not
Hyper parity evidence and do not modify Track H. They are early adopters of
components prepared by the [Convergence track](../convergence/README.md),
which starts after the Hyper port baseline per current direction.

| Item | Fernbank change | Existing Foreplay base | Status |
| :--- | :--- | :--- | :--- |
| FX-1 Water | Use the FluxFluid-derived local solver + upgraded 6-cascade IFFT ocean/CDLOD instead of Hyper's water | `foreplay-render::water` (`ShallowWaterGrid`, `BuoyancySolver`, …) | planned |
| FX-2 Weather / atmosphere | Unified atmosphere: Hillaire sky LUTs, volumetric clouds, stateless vertex precipitation, PBR wetness/puddles; currently the least realistic-looking part | `foreplay-render::weather_surface` surface fields + new `atmosphere` work | planned |
| FX-3 River generator | Hydrological drainage carving + flow-velocity maps, shared with shader UV scrolling and buoyancy | `foreplay-core::pcg_biome_assemblies::{ProceduralRiverGenerator, PcgWaterRiverSampler}` + stream-power erosion work | planned |
| FX-4 Heroic flight | Add the hover-to-supersonic flight mode to Fernbank's shared controller modes | `foreplay-physics::aerial_armor::AerialFlightController` + `foreplay-core::camera_rig` | planned |

## GPL-3.0-only code integrations (planned)

Fernbank is GPL-3.0-only by current direction and may consume GPL-3.0-only
source — for example the Skate3 Rust rewrite
(`SK8-ENGINE/skate-3-rust-engine`, GPL-3.0-only) — in its own GPL project
layer. Such code must stay out of the dependency graph of the `MPL-2.0` runtime
crates and be distributed with copyright/licence notices, corresponding-source
obligations and modifications under GPL-3.0-only; do not use EA/Skate assets or
trademarks. The exact app/file boundary is the open question below. Keep the
long-term engine-level skate system MPL-2.0 and clean-room.

The SK8-ENGINE devs have confirmed through the user (2026-12-15) that we may
use/study the rewrite; keep the written confirmation with our licence/notes.
The constraint is no EA/Skate trademarks, assets or copyrighted game content.
Fernbank's GPL path and (per that confirmation) engine reuse are permitted;
the goal remains a new, better, leaner engine-level skate system using the
rewrite as a behavioural lesson rather than a vendor dependency.

Suggested ownership (align with the split in [AGENTS.md](../../../AGENTS.md)):

- Renderer/profile and asset-loader work belongs with the player/asset
  owners (Hydrogen + Carbon runtime review, as assigned by the next session).
- Cooker/retarget scripts belong with the scripts/`foreplay-porthost` tooling
  lane (Hydrogen Track D).
- Independent acceptance checks belong to the verifier lane (Carbon Track E).
- Whoever completes an asset updates [assets.md](assets.md) with provenance and
  the exact verifier command. Do not close an item with only a visual claim.

## Candidate tooling (evaluated, not adopted)

- [mesh-2-hair](mesh-2-hair.md) — MIT TypeScript/WebGPU tool that converts a
  chroma-keyed single-mesh `.glb` bust into 5-zone strand grooms (`.json`,
  `.obj`, `.glb`, UE5 `.abc`). Useful as a DCC-side authoring/reference tool
  for future hair-bearing Fernbank characters (F-01's wooden mannequin has no
  hair); not a runtime dependency and not published to npm. See the linked
  report for usage, integration path, and caveats.

First read: `AGENTS.md`, this file, [assets.md](assets.md),
[npc-mannequin.md](npc-mannequin.md), and the Hyper
[motion mount](../hyper-gamedev-suite/motion-mount.md) / [play guide](../hyper-gamedev-suite/play-guide.md)
notes for how the current character data is produced and consumed.

## Definition of done for Fernbank

- No runtime dependency on the Hyper source archive or source `.uasset`
  assets; Fernbank loads only Fernbank-owned/remade assets.
- Every asset group in [assets.md](assets.md) is replaced and verified; no
  source mannequin or other source art is loaded by the Fernbank profile.
- Fernbank-specific verification passes (resident roles, rendering smoke,
  checkpoint/replay stability) and the GPL/license boundary is confirmed.
- Foreplay-advantage substitutions (FX-1…FX-4) are either integrated and
  recorded as Fernbank additions or explicitly deferred; they never count as
  Hyper parity.
- The brand-identity workstream is complete: Fernbank-facing strings, typography,
  interaction and gallery effects carry only Foreplay/Fernbank identity.
- Hyper Track H gates and the original-asset path remain untouched.

## Open questions to settle before/while implementing

- Exact GPL-3.0-only file/asset boundary for Fernbank given the MPL runtime
  crates and `foreplay-player` today.
- Whether Fernbank keeps four resident body identities mapped to one Meshy
  mannequin or needs its own variants.
- Which profile flag the existing walk/gallery gates should use once
  `--fernbank` and `--hyper` diverge, and where Fernbank visual baselines live.
- Whether the first character cook targets the existing `.fpa`/`.fpclip`
  contract or introduces a Fernbank-native character pack.
