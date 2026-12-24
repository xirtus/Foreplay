# Schema-first, behavior-driven extraction (Hyper → Rust)

**Status (2026-12-15):** Methodology, applies to new Hyper work and to
Track F/X extraction immediately; the existing source-backed port stays under
its gates and is migrated incrementally.

## The rule

Hyper is a **design specification and data-schema source**, not code to
translate. "Source-faithful" (Track H) means **observable behavior, data and
asset parity**, not Blueprint-to-Rust shape parity. Always ask "what is the
better way to do this?" before writing Rust, and skip useless heavy bloat and
Unreal abstractions.

A direct Blueprint-to-Rust translation preserves Unreal's OOP assumptions
(Actor hierarchies, heavy `Tick` polling, Event Dispatchers, string
GameplayTags). Those fight Rust's borrow checker and slow down an ECS
architecture.

## Translate intent, not nodes

| 1:1 Blueprint port (avoid) | Schema-first Rust design (better) |
| :--- | :--- |
| Copy Unreal `DataTable` row structs with UE pointers and soft references | Extract pure schemas into typed files (RON/TOML or existing `foreplay-ir` serialization) loaded once into immutable asset handles |
| Mirror Hyper's 70+ ActorComponents as 1:1 Rust structs with mutable cross-references | Split into fine-grained ECS components (`Health`, `Inventory`, `SnapSocket`, …) queried in parallel |
| Translate Blueprint Event Dispatchers and `Tick` loops into callback closures | Typed event queues/messages (`DamageEvent`, `CraftRequest`, …) processed once per tick |
| Replicate every variable with Unreal `OnRep` callbacks | Delta-compress only changed ECS components and send deterministic input commands |
| Look up `GameplayTags` as strings | Bitflags or interned integer IDs (`u32`) |
| Item/inheritance class hierarchies | Composition (`ItemEntity` + `Equippable` + `Consumable` + `Durability`) |
| Poll everything every tick | Dirty-flag change detection |

## Four-step workflow

1. **Spec sheet first.** Scan Hyper's DataTables, Blueprint interfaces and
   component variables; write only inputs, state transitions, edge cases and
   data schemas into [HYPER_SPEC.md](HYPER_SPEC.md) with provenance. Then
   implement from the spec; do not encode Blueprint node graphs in Rust.
2. **Headless simulation first.** Build `foreplay-sim`: pure Rust,
   `bevy_ecs` 0.20.1, zero rendering. Start with inventory grids, crafting
   queues, stat modifiers, building snap math and survival vitals. Initial
   quality gate: a cargo test that simulates **10,000 ticks/second** (target
   to verify on the dev machine; not yet measured).
3. **Native Rust idioms.** Replace string tags with bitflags/interned ids,
   inheritance item classes with composition, and `Tick` polling with
   dirty-flag change detection.
4. **Wire custom tech around `foreplay-sim`.** Once the headless survival core
   passes, plug in wgpu rendering, FluxFluid water, procedural terrain/rivers,
   Voyager FPS / Hyper 3P / Heroic Flight camera modes and overhauled Athena
   AI as separate crates reading the same ECS world.

## Foreplay foundation (verified 2026-12-15)

- **ECS/substrate:** `bevy_ecs` 0.20.1 (+ `bevy_reflect`, `bevy_math`) in the
  workspace. `foreplay-core` already bridges `IrScene` into a
  `bevy_ecs::World` (`SceneTree`); `foreplay-abilities`, `foreplay-ai`,
  `foreplay-fps` and `foreplay-rpg` also use `bevy_ecs`.
- **Rendering/audio/physics:** custom `wgpu` 30 renderer (`foreplay-render`),
  egui 0.36/egui_dock editor, Rapier 0.36 physics, cpal/symphonia audio.
- **Existing crates:** `foreplay-ir` (canonical IR/schemas), `foreplay-core`
  (SceneTree/ECS), `foreplay-assets`, `foreplay-abilities`,
  `foreplay-ai`, `foreplay-rpg`, `foreplay-fps`, `foreplay-render`,
  `foreplay-physics`, `foreplay-audio`, `foreplay-net`, `foreplay-player`
  (integration), plus the GPL tooling crates (editor, harness, porthost,
  export, verifier, …).
- **Current Hyper port:** the source-backed port lives mainly in
  `crates/foreplay-player/src/hyper*` (`Campaign`, `PlayState` and subsystem
  modules), not in an ECS simulation crate. All 93 parity groups have native
  evidence and remain `partial`; 76 guided walks cover 873 checkpoints per
  style. There is no `foreplay-sim` crate yet.

## Proposed crate/module layout

| Home | Holds |
| :--- | :--- |
| `foreplay-sim` (new, `MPL-2.0` runtime) | Headless Hyper behavior from the specs: ECS components, systems, typed events, state machines, inventory/crafting/stat/building/survival logic. `bevy_ecs` + serde/`foreplay-ir`; no render/window/audio/platform deps. Reuse generic primitives from `foreplay-rpg`, `foreplay-abilities`, `foreplay-core` instead of duplicating them. |
| `foreplay-ir` (existing) | Canonical typed schemas and immutable asset handles; schema loaders. |
| `templates/hyper-schema/` (new, text-only) | Pure typed schema data extracted from Hyper (RON/TOML or the existing IR serialization); no binary assets. |
| `foreplay-player` (existing) | Integration/wiring: input, render, audio, menus, modes; consumes the `foreplay-sim` ECS world. Hyper-specific campaign code migrates here only for presentation. |
| `foreplay-render`, `foreplay-physics`, `foreplay-ai`, `foreplay-fps` (existing) | Read the same ECS world for rendering, water/weather, flight/modes, AI; no duplicated gameplay state. |
| `docs/ports/hyper-gamedev-suite/HYPER_SPEC.md` | Live spec sheet: per-system inputs, events, state, transitions, edge cases, schemas, provenance. |
| `foreplay-verifier` (existing) | Headless simulation invariants and parity/regression gates. |

## Migration rules

- **Spec first, one system at a time.** Do not start a Hyper system in Rust
  until its `HYPER_SPEC.md` section exists. Update the spec when new edge
  cases are found.
- **No big-bang rewrite.** Existing source-backed modules keep passing their
  current tests; move a system into `foreplay-sim` only when its spec, tests
  and parity/oracle evidence are ready, then remove the old duplicate path.
  Never keep two live sources of truth.
- **Track H:** extraction must preserve observable behavior, data and assets.
  Behavior changes need evidence, not a cleaner design as justification.
  Track F/X may replace a Hyper system with a better design (Convergence) and
  record it as a deliberate divergence, not parity.
- **Gates:** headless tests (deterministic ticks, rollback, 10k ticks/sec
  target for the sim core), plus the existing Hyper mounted walks, source
  reader, and the eventual Windows oracle comparisons.
- **Plan tracking:** update PLAN.md §13 and the relevant system sections when
  a spec or migration lands.

## Agent checklist

- [ ] Read the source data and write/update the `HYPER_SPEC.md` section before
      coding.
- [ ] No Blueprint OOP, actor hierarchies, `Tick` polling, string
      `GameplayTags`, Event Dispatcher closures or `OnRep` mirrors in Rust.
- [ ] Typed components/events/schemas; immutable asset handles; composition;
      bitflags/interned ids; dirty-flag change detection.
- [ ] Headless test drives the system; `foreplay-sim` stays render-free.
- [ ] Preserve Track H observable parity; cite evidence in the spec/register.
