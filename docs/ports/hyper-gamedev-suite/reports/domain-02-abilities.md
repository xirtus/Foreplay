# Domain 02 — Abilities, Attributes, Health & Status Effects

**Status:** research only (2026-12-15). Schema-first rubric: [../schema-first-porting.md](../schema-first-porting.md). Hyper is a design specification and data-schema source, not a Blueprint-to-Rust translation target. Source-backed observations below are not oracle results; [../oracle-evidence.md](../oracle-evidence.md) records **zero** captured Windows oracle runs. Nothing here changes source, archive, code or other docs.

## 1. Scope and evidence

Scorecard rows in [../parity.json](../parity.json): **#8 AbilitySystem**, **#9 Attribute_System**, **#10 ActorHealth**, **#11 Level_Manager**, **#12 ClassSelection** — all `partial`.

| Row | Name | Directories (files / Blueprint packages) | Documented remaining |
|---|---|---|---|
| 8 | AbilitySystem | core 30 / 4 | other authored effect hierarchies and independent original execution |
| 9 | Attribute_System | core 32 / 13; feature 36 / 27 | all interacting modifiers and long sessions |
| 10 | ActorHealth | core 1 / 1; feature 6 / 3 | other actors and simultaneous recovery rules |
| 11 | Level_Manager | core 8 / 4; feature 16 / 9 | original callback cadence, actual unlock timing, presentation |
| 12 | ClassSelection | core 2 / no Blueprint count | supplied Core class catalog has no populated class table |

Evidence consulted read-only:

- Docs: [../01_feature_audit.md](../01_feature_audit.md) §4 Domain 2 and §5 tag table; [../items.md](../items.md) lines 27, 156–158, 233–235; [../survival.md](../survival.md); [../leveling.md](../leveling.md); [../swimming.md](../swimming.md); [../avatar.md](../avatar.md); [../focus.md](../focus.md); [../wayfarer.md](../wayfarer.md); [../role-audit.md](../role-audit.md); [../checkpoints.md](../checkpoints.md); [../schema-first-porting.md](../schema-first-porting.md).
- Receipts: [../survival.json](../survival.json) (meters 8, effects 32, consumables 60, changes 133, pulses 8, remove pads 16, icons 240); [../progress.json](../progress.json) (29 tracks, 98 intervals, 3 pools, 4 placed pickups); [../skill-scaling.json](../skill-scaling.json) (4 curves, 8 keys); [../wayfarer.json](../wayfarer.json) (§2.4); private `port_mounts/port-archives/hyper-gamedev-suite/recovery.json` (Bleeding, chance 0.75, early 1200, late 14400 ticks).
- Scripts: `scripts/ue_hyper_survival.py`, `ue_hyper_recovery.py`, `ue_hyper_progress.py`, `ue_hyper_scaling.py`, `ue_hyper_magic.py`, `ue_hyper_avatar.py`, `ue_hyper_swimming.py`, `ue_hyper_tags.py`.
- Archive: `reference/index.sqlite` (14,583 files; package ids below), `properties/tables.json.gz`, `properties/properties.jsonl.gz`, `scene/world.json`.
- Package ids (`reference/index.sqlite`): `AC_PC_AbilityManager_Abstract` 183, `BP_Ability_Abstract` 184, `DT_Ability_State_Effects` 185; `AC_CH_Attribute_Manager` 103, `AC_CH_Attribute_Manager_Base` 104, `BP_State_Effect` 106, `LI_Attributes` 136, `DA_SkillAttributeScalingDefault` 138, `F_State_Effects` family 250–252, `DT_Attribute_State_Effects` 246, `DT_Status_Effects` 247 (CompositeDataTable); `AC_Actor_Health` 97, `AC_Actor_Health_Abstract` 211, `LI_ActorHealth` 100; `AC_PS_LevelManager_Abstract` 645, `AC_PS_LevelManager` 1910, `LI_Levels` 1921; `BP_GameInstance_Base` 503, `BPI_ClassSelection_GameInstance` 880; class/level schemas 285–286 (`items.md`).

## 2. How the Hyper systems work

### 2.1 Attribute_System and state effects

`AC_CH_Attribute_Manager_Base` (104) owns `Non-Persistent Attributes` (decoded CDO: 8 entries — Energy, Food, Hydration, Mana, Oxygen, Stamina, Shield, Weight) and `Persistent Attributes` (decoded CDO: 61 entries — maxima, consumption/regeneration rates, armor, armor penetration, stun damage, base damage, critical chance/multiplier, maximum shield, food/hydration stamina multipliers, `.Downed`/`Health On Revive` variants, 28 `Skill.*` entries). It also has `Attribute Max Map`, `Attribute Low Range Threshold` (Energy/Food 5; Health/Hydration/Mana/Oxygen/Stamina 10), low/zero state-effect maps, shield absorption and damage-text settings (`properties/properties.jsonl.gz` CDO; `items.md` 27).

**Discrepancy:** the audit describes ten non-persistent vitals including `Health` and `Magic`; the decoded base CDO has eight rows, includes `Weight`, and has neither. Foreplay exposes `Health` as a meter derived from `Maximum Health` plus effects/scaling (`ue_hyper_survival.py`; `survival.json`); no `Magic` attribute is in the decoded base CDO. This needs source/oracle confirmation, not a guessed schema.

State:

- `DT_Attribute_State_Effects` (246) has 32 `F_State_Effects` rows; `DT_Ability_State_Effects` (185), `DT_Perks`, `DT_Shooter_State_Effects` are empty. `DT_Status_Effects` (247) is a composite table; the decoded receipt rows come from 246.
- Each row has effect tag, category, description, icon, `Duration`/`Istemporary?`, `AssignedAttributes` (persistent/non-persistent add/value changes), `Damage`/`Heal` interval and quantity, `Onactivatedremovetheseeffects`, `Onremovedactivatetheseeffects`, and speed effect. `survival.json` reduces these to duration, signed pulses `(seconds, amount)`, `cancels`, `successor`, multiplicative `speed`, and per-meter `[consumption, regeneration]` deltas.
- Transitions: threshold crossings add/remove low/zero effects; activation cancels listed effects; removing an active effect activates successors (Wet → Damp; `survival.md`); timed effects expire on a fixed tick; pulses fire at their period. A Bleeding pulse costs 2 health per 5 s before exposure scaling. Only Bleeding has auto-recovery: at 120 Hz a SplitMix64 counter chooses 10 s (1200 ticks) with probability 0.75, else 120 s (14400 ticks); a saved remaining deadline overrides (`survival.md`; `recovery.json`).
- Resolved edge behavior: pulses apply before expiry on a coincident tick; removing an absent status does nothing; removing Wet with a successor activates Damp; negative health pulses scale by exposure; movement speed is the product of active effect speeds; thresholds apply to Food/Hydration/Energy and the other meters; consumables change meters and add/remove effects; removing an effect can re-cross thresholds (`survival.rs` tests).

Not in the decoded/verified data: a concrete spell/ability effect roster, combat damage application (no attack implementation in this mount), attribute stacking/precedence across concurrent modifiers, revive/death flow, damage-text/HUD presentation, camera modifiers (`CM_Drunk/Freezing/LowHealth/Poisoned/Stunned/Wet` packages exist but are unmodeled), hit animations, bone damage multipliers, the Unreal random stream, and long-session interactions. Row 9's "all interacting modifiers and long sessions" is accurate.

### 2.2 ActorHealth

`AC_Actor_Health_Abstract` (211) default CDO: `Current Health = 100`, `Max Health = 100`, empty `On Health Zero` and `On Health Changed` delegates. `AC_Actor_Health` (97) is the concrete component; `BP_Health_Example` uses it, and `LI_ActorHealth` (100) places four counters whose overlap handlers call `Server_Apply Damage` with distinct start/max/decrement values. Verification checks inherited defaults, zero-message text and meter color mapping (`avatar.md`; `ue_hyper_avatar.py`). The port reproduces only those four exhibit counters in `hyper_play/avatar.rs` (`actor_health`, `health_screens`); a general component for destructible props/world actors is **not** ported. Row 10 is demonstrated by the exhibit/swimming path, not a general health component.

### 2.3 Level_Manager

`AC_PS_LevelManager` (1910) and abstract parent (645) define 29 `Skill.*` tracks (including `Skill.Character Level`), XP thresholds and three point pools. The concrete manager adds `Skill.Melee` to the abstract's 28; the attribute base CDO has only 28 `Skill.*` persistent attributes. The verifier reads the graph: threshold calculation and `F_SkillLevel_State` defaults yield 98 intervals, start level 1, point increments `[1,1,1]`; `progress.json` records 29 tracks, 3 pools, 4 placed XP pickups (`ue_hyper_progress.py`; `leveling.md`).

Transitions: adding XP advances a track at threshold crossing, carries overflow across possibly several levels, and caps at the final threshold (level 99 in tests). The timed path uses one shared display clock; each active bar interpolates toward its target fraction, rounds up and clamps, and after two accumulated simulated seconds jumps to target (FInterpTo/FCeil/FClamp nodes 443–472; `leveling.md`). XP is credited from the placed pickup, quest/event and craft paths. Authority: BeginPlay tests owner PlayerState → GetPlayerController validity; the abstract starts with the tick flag true, the concrete manager false, and initialization reassigns it. Foreplay exposes `enable_player_level_clock()` only for a fresh local campaign; guests settle immediately (`level_clock.rs`; `progress/transition.rs`).

Tested edge cases: a 250 XP pickup crosses thresholds 50/68/107 and ends at level 4 with 25/130 XP; settled state is distinct from the animated display; reload mid-transition resumes; legacy saves without the display open settled; a full bar promotes on the next update; guest ticks clear pending timed progression; invalid display state is rejected. The 0.000100-second timer literal is **not** evidence of real callback cadence; 120 Hz is Foreplay's fixed local policy (`leveling.md`). Remaining gaps: original callback cadence, actual unlock timing, presentation, XP factors (`Ranged/Melee/Ability/Lockpick = 2.0` in the CDO), external bonus providers, and skill/tech pool purchase flows. The audit's 32 milestone tags are vocabulary only; no populated milestone table was established.

### 2.4 ClassSelection and AbilitySystem

Supplied Core data establishes interfaces, not playable behavior:

- `BPI_ClassSelection_GameInstance` (880) and `BP_GameInstance_Base` (503) expose `Get/Set Selected Class` and `Get/Set Class Attributes`; the class definition default is empty and no populated class table was found (`wayfarer.md`; `ue_hyper_magic.py`).
- `AC_PC_AbilityManager_Abstract` (183) has explicit active-slot sets `[4,0,0]` and 3 passive slots, all unassigned; both `Known Active/Passive Abilities` containers are empty despite `Learn All Active Abilities By Default`. Three query functions (`Find Ability Index In Set`, `Get Cooldown Struct`, `Is Ability On Cooldown?`) have only entry/result nodes. `BP_Ability_Abstract` (184) has one importer and no direct child/placed instance; no placed ability actor or class/ability-named input action was found across 71 maps; `DT_Ability_State_Effects` is empty (`wayfarer.json`; `avatar.md`).
- The tag vocabulary has 12 class tags, 71 `Ability.Active.*`, 8 `Ability.Passive.*`, but declarations grant no effect. The audit's cast-stage/cooldown/damage-curve/AOE/Beam/LineTrace/Projectile enums and `F_Ability_*` structs are schema/interface inventory, not a verified execution model.

Rows 8 and 12 currently demonstrate **original Foreplay work** (Wayfarer chime drill; optional three-class passive system), not supplied Core behavior. They must not be counted as a Hyper spell/class implementation (`wayfarer.md`; `role-audit.md`; feature audits 8/12). This is the domain's largest coverage ambiguity.

## 3. Current Foreplay coverage and what remains

| Area | Existing implementation | Actually covered | Remaining / replace |
|---|---|---|---|
| Attributes/status | `foreplay-player/src/hyper_play/survival.rs` (539 lines), `survival/conditions.rs` (220) | 8 meters, 32 effects, 60 consumables, 133 item changes, 16 remove pads, rate/pulse/cancel/successor/speed, thresholds, pads, save/restore, recovery policy — JSON + `BTreeMap<String, _>` at 120 Hz | persistent armor/crit/stun/revive/downed/shield multipliers; stacking/precedence; damage text/camera; combat damage; long sessions; oracle checks |
| ActorHealth | `hyper_play/avatar.rs` exhibit counters | four `BP_Health_Example` counters and display/save journal | general `AC_Actor_Health` for props/world actors; simultaneous recovery rules |
| Leveling | `hyper_play/progress.rs` (165), `progress/transition.rs` (482), `hyper/session/level_clock.rs` (99) | 29 tracks, 98 intervals, 3 pools, 4 pickups, overflow/cap, timed display, save/replay, scaling curves | XP sources/factors, unlock timing, skill/tech spending, milestone data, original cadence/presentation, external bonuses |
| ClassSelection | `hyper_play/wayfarer/classes.rs` (288), base-class panel | optional original classes only | supplied class catalog is empty; no parity target until source data exists |
| AbilitySystem | `hyper_play/wayfarer.rs` original spells; `focus.rs` chime drill | original Wayfarer abilities/practice | no supplied abilities to port; cast stages/delivery/cooldowns are unverified interfaces |
| ECS/schema | none for this domain | Hyper path uses `PlayState` + serde, not ECS | `foreplay-sim` does not exist; `HYPER_SPEC.md` is empty; `foreplay-abilities` is not wired into `hyper_play` |

Reusable primitives already in the repo (do not duplicate):

- `crates/foreplay-abilities/src/lib.rs`: `AttributeValue`, `AttributeSet`, `ModifierOp`, `GameplayEffect`, `EffectDuration`, `GameplayAbilitySpec`, `AbilitySystemComponent`, cooldowns, effect containers, `AbilityEvent`. Caveats: `String`/`GameplayTag(String)` keys, `BTreeMap`s, and a `step_tick()` component object rather than ECS systems. It needs an interned-id schema layer and ECS systems, not a parallel implementation.
- `crates/foreplay-rpg/src/building_survival.rs`: `SurvivalVitals`, `SurvivalConfig`, `WeatherExposure`; `perks_upgrades.rs`: `GearAttributeMapping`, `PerkDefinition`; `hyper_items/play.rs`: `Hero` (`levels`, `xp`). These are generic/other-system primitives; Hyper's 8-meter model must not be silently replaced by deficit-based `SurvivalVitals` without an explicit Track F/X divergence.
- `crates/foreplay-core/src/experience.rs` is Lyra-style experience/camera data, **not** Hyper `Level_Manager`; do not confuse the names.
- Existing gates: `hyper_play::tests::authored_survival_rates_and_status_pads`, `hyper_play::wayfarer::classes::original_class_passive_and_discontinuities`, `hyper::session::level_clock::player_level_clock_marker_checkpoint_and_old_tape`, `hyper::session::swimming::mounted_pool_crossing_and_exposure`; mounted walks `progression_tour`, `infirmary_tour`, `chime`, `appearance_`.

The plan docs are ahead of implementation: `schema-first-porting.md` proposes `foreplay-sim` and requires `HYPER_SPEC.md` first, but the workspace `Cargo.toml` has no `foreplay-sim` member and `HYPER_SPEC.md` still says "Empty". The source-backed `foreplay-player` path is the only live baseline.

## 4. Better ways in Rust (schema-first)

1. **Typed schemas → immutable handles.** Put extracted data in `foreplay-ir` (or `templates/hyper-schema/` as RON/TOML generated from receipts/source tables) with interned ids: `AttrId(u16)`, `EffectId(u16)`, `SkillId(u16)`, optional `AbilityId(u32)`. `Domain02Schema` holds `AttributeDef`s, `StateEffectDef`s, `AttributeCurve`s, `LevelCurve`s, `ClassDef`s and `AbilityDef`s behind an immutable `Arc` handle loaded once. Preserve provenance (package ids/digests); do not invent entries for the empty class/ability tables.
2. **Fine-grained ECS components in a new headless `foreplay-sim` (MPL-2.0).** Share this ECS directly with rendering/HUD through `foreplay-player`. Use dense `SmallVec`/bitset state: e.g. `Dm02AttributeCatalog` handles + per-entity attributes stored as `AttrBlock` (dense array with `AttrId`), or whatever representation the existing ECS cache/archetype supports, rather than 70 actor components/class inheritance. Separate `Vitals`/`Attributes` from `ActiveEffects` so render/interaction systems can query what they need without cloning every effect or attribute. `Health { current, max }`, `Experience`, `ClassState`, and `AbilitySlots`/`CastState` should be components.
3. **Typed events, once per tick.** Use a `TickQueue` resource for `DamageEvent`, `HealEvent`, `EffectPulse`, `ThresholdChanged`, `EffectAdded/Removed`, `XpGained`, `LevelUp`, `Revive`, and lifecycle events. Gameplay systems run in a fixed order and publish events; presentation/interaction systems read events later. This replaces per-frame Tick, EventDispatcher closures and OnRep.
4. **Ids, bitflags, dirty flags.** Intern tag strings to `AttrId`/`EffectId`/`SkillId`/`ClassNameId` and store active effect membership/threshold state as bitsets; use `u16`/`u8` indices into schema arrays. Mark entities dirty only when a meter crosses a threshold or an effect changes; keep event/component wire payloads as stable ids. Preserve deterministic tick counters; a random policy should be a seeded counter, not engine-global RNG.
5. **ActorHealth/Level remain components, not special systems.** Use `Health` + `Damageable` components for both exhibit counters and destructible props (same path; no duplicate health systems). Keep XP thresholds/curves and point pools as per-entity `Experience` data plus the existing schema assets. Resolve presentation-only effects (camera modifiers, damage text) in presentation systems from events, not in the core.

Crate boundaries and reuse:

| Home | Role in this domain |
|---|---|
| `foreplay-ir` | canonical `Domain02Schema` + interned ids, loaders, provenance; no render/game deps |
| `foreplay-sim` (new) | headless `bevy_ecs` components/systems/events; the single source of truth for this domain |
| `foreplay-abilities` | extend existing attributes/effects/cast/cooldown primitives with id-backed adapters; avoid a second GAS |
| `foreplay-rpg` | reuse generic inventory/weight/perk/gear-modifier types; keep Hyper meters in `foreplay-sim` |
| `foreplay-player` | migrate `hyper_play::{survival,progress,wayfarer}` to the sim world; presentation/HUD only; delete the old duplicate path per schema-first migration |
| `foreplay-verifier` | property tests, deterministic replay, save round-trip, throughput gate and oracle comparison harness |

For the empty ClassSelection/AbilitySystem catalogs, the schema should model the *absence* (empty tables + interface events), and migration should record the parity gap explicitly. Optional Wayfarer/class systems stay outside Track H parity evidence.

## 5. Moonshots and wild bets (speculative; none are achieved)

1. **SIMD/SoA status kernel (speculative 10–100×).** Pack attributes and effect ages into contiguous arrays and evaluate rate sums/threshold crossings over chunks, with no per-entity `BTreeMap`/string hashing or virtual calls. Measure `entities × ticks/s`, ns per entity tick, cache misses; target the 10k simulated-ticks/s gate and 100k entities. Risks: exact Unreal ordering/rounding, effect interaction semantics, overflow/float determinism, complexity for small worlds.
2. **Effect-graph compilation (speculative 10–1000× runtime/authoring).** The 32-effect table and cancel/successor edges can compile to bitset transitions, next-pulse schedules and cached aggregate rates. Measure tick cost, memory and load time against the current 1,200/14,400-tick recovery and pulse timing. Risks: dynamic per-instance modifiers and precedence not expressible statically; semantic mismatch.
3. **Fixed-point rollback/replication format (speculative 100× smaller saves/bandwidth).** Store attributes as integer fixed-point with explicit rounding and effect state as bitset + tick ages; delta-encode only dirty fields. Measure checkpoint bytes, replay verification and rollback convergence; require cross-platform equality. Risks: parity drift from f64 source, long-session rounding, schema versioning.
4. **Tiny content pack / derived curves (speculative 10–1000× authoring/content bytes).** The 98 level intervals are already derived from a graph formula; store the generating curve/step rather than rows, with 32 effect definitions as compact id data. Measure actual domain bytes, parse/load time and diff size (do not claim the plan's whole-project "<5 MB" as domain evidence). Risks: incomplete extraction (empty ability/class tables), curve edge/cap exceptions, tooling.
5. **GPU-compute crowd status evaluation (speculative 100×+ at high entity counts).** Evaluate SoA status updates for 100k+ NPCs in a compute shader while the CPU retains authority for gameplay-changing events and reads back dirty deltas. Measure frame time/occupancy versus CPU ECS at equal semantics. Risks: readback latency, cross-adapter determinism, overkill for an 8-meter player, divergence from rollback.

## 6. Recommended next steps

1. **Spec first, in `HYPER_SPEC.md`:** add four sheets — (a) Attribute_System + State Effects with the exact decoded attribute list, thresholds, pulse/cancel/successor/rate schemas, item/pad inputs and the Health/Magic/Weight discrepancy; (b) ActorHealth with abstract defaults and exhibit-only evidence; (c) Level_Manager with the threshold formula, 29 tracks/98 intervals/point pools, timed authority and interpolation ordering; (d) explicit "no concrete supplied data" boundary sheets for ClassSelection and AbilitySystem, separating optional Wayfarer work. Each sheet cites package ids, receipts and oracle coverage.
2. **Extract schemas before rewriting:** generate validated `Domain02Schema` from `survival.json`, `progress.json`, `skill-scaling.json` and the `DT_Attribute_State_Effects` rows; pin SHA-256/source ids. Do not invent class/ability data. Keep the receipts as the regression oracle for the loader.
3. **Build the headless core in `foreplay-sim` first:** implement attribute/status components, systems and typed events, then port the 8-meter simulation and effect table; add ActorHealth and level/XP components. Reuse/extend `foreplay-abilities` primitives rather than copying them. Migrate `hyper_play::{survival,progress}` only after its spec, headless tests and save/replay tests pass; then delete the old live path (no two sources of truth).
4. **Verification gates:** deterministic 120 Hz tests (no NaN, clamp, pulse-before-expire, cancel/successor, threshold re-entry, cap/overflow, no double point grants); a `cargo test` throughput gate of 10,000 simulated ticks/s for this core; save→reload digest equality; recorded command-tape replay; `foreplay-verifier` property tests for attribute bounds and effect atomicity. Keep existing mounted tests (`authored_survival_rates_and_status_pads`, `progression_tour`, `infirmary_tour`, level-clock and swimming exposure) as Track H gates.
5. **Windows oracle where behavior parity matters:** capture unmodified UE 5.8 runs for the 32-effect transitions (especially Bleeding random deadlines and Wet→Damp), meter/rate timing, level threshold callback cadence, and abstract ActorHealth/class/ability boundaries. Use [../oracle-runbook.md](../oracle-runbook.md); record packs in [../oracle-evidence.md](../oracle-evidence.md). Currently there are zero captured runs, so any parity claim beyond existing source-graph checks is provisional.
6. **Open questions:** Health/Magic/Weight list discrepancy and 8 vs 10 vitals; `Magic` vs `Mana`; whether all 61 persistent attributes are in the first sim slice; stacking and concurrent-modifier rules; exact timer cadence vs the 0.0001 literal; observable XP sources/factors and unlock timing; whether the 32 milestones/class/ability tags are populated in other editions; how to represent presentation-only camera/damage-text/audio effects in the headless spec without importing UE classes.
