# KOTOR (`reone` / `kotor-coop`), `dx-rust` Immersive-Sim & `Factorio` Logistics — Stage A + Stage C Feature Audit

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Audited Upstream Sources (Shallow-Cloned Read-Only & Deleted After Inspection):**
> - `https://github.com/seedhartha/reone` (*Star Wars: KotOR / TSL* clean-room C++17 engine)
> - `https://github.com/McChaffeeFAF/kotor-coop` (Host-authoritative co-op fork of `reone`, UDP protocol v15)
> - `https://github.com/Grissyelda/dx-rust` (*Deus Ex* clean-room Rust + Bevy port: `imsim-core`, `dxview`, `imsim-net`)
> - `02_rea_master_plan.md` §2.4 (*Factorio*-grade $O(1)$ logistics benchmark)
> **Implementation Targets (`MPL-2.0` Runtime):**
> - [crates/foreplay-rpg/src/kotor_immersive.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-rpg/src/kotor_immersive.rs)
> - [crates/foreplay-rpg/src/factory_waves.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-rpg/src/factory_waves.rs)
> - [crates/foreplay-rpg/src/lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-rpg/src/lib.rs)
> - [templates/kotor-crpg/](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/kotor-crpg/README.md)
> **Audit Policy:** Zero GPL code, zero retail `.uasset`/`.bif`/`.rim`/`.dx`/`.dlg`/`.2da` assets enter Foreplay. Every runtime subsystem is clean-room **`MPL-2.0`** Rust derived purely from behavioral specs (`AGENTS.md`).

---

## 1. Executive Summary & Licensing Boundary Matrix

Foreplay enforces a strict dual-licensing boundary (`AGENTS.md`): all runtime crates—including `foreplay-rpg`—must remain **`MPL-2.0`** with zero GPL code or dependencies. All three audited upstream repositories are licensed under **`GPL-3.0`**; therefore, **zero source lines** are copied, and only clean-room behavioral specifications, invariants, and architectural upgrades cross into Foreplay.

| Repository / Benchmark | Subject & Stack | Upstream License | Audit Status | Foreplay Runtime Target (`MPL-2.0`) |
| :--- | :--- | :--- | :--- | :--- |
| **`seedhartha/reone`** | Clean-room C++17 Odyssey engine (*KotOR* / *TSL*, SDL2/OpenGL, archived) | `GPL-3.0-or-later` (`COPYING`) | Cloned, audited, deleted | `foreplay-rpg::kotor_immersive` (`TwoDaTable`, `CinematicDlgSession`, `CameraCutSpec`, `D20CombatRoundQueue`) |
| **`McChaffeeFAF/kotor-coop`** | Host-authoritative *KotOR* co-op engine on `reone` + GameNetworkingSockets (UDP 27015, v0.5.2, protocol v15) | `GPL-3.0-only` (`COPYING`) | Cloned, audited, deleted | `foreplay-rpg::kotor_immersive` (`CoopDialogueVoteConfig`, party slot & ready-check patterns) |
| **`Grissyelda/dx-rust`** | Clean-room Rust + Bevy *Deus Ex* (2000) remake (`imsim-core` + `dxview` + `imsim-net`) | `GPL-3.0` (`LICENSE`) | Cloned, audited, deleted | `foreplay-rpg::kotor_immersive` (`IceHackingGrid`, `BioAugmentationBank`) |
| **`Factorio` Megabase Logistics** | `02_rea_master_plan.md` §2.4 $O(1)$ belt gap-list compression & machine sleep-wake bitsets | Behavioral spec (`02_rea_master_plan.md`) | Synthesized | `foreplay-rpg::factory_waves` (`BeltTransportLine`, `MachineSleepBitset`, `advance_analytical_tier3`) |

---

## 2. Stage A — Deep Subsystem Audit: `seedhartha/reone` (Odyssey Engine)

### 2.1 Binary `2DA V2.b` Data Tables (`include/reone/resource/2da.h`, `src/libs/resource/{2da.cpp, format/2dareader.cpp}`)
- **Binary Layout:** Header `"2DA V2.b\n"`, tab-delimited column names terminated by `\0`, `uint32_t rowCount`, `rowCount` row-name tokens, `rowCount * columnCount` `uint16_t` relative cell offsets, `uint16_t dataSize`, and null-terminated string pool (`readCStringAt(off, 128)`).
- **Deleted / Empty Cell Sentinel:** `kCellValueDeleted = "****"`; any cell matching `"****"` is treated as unset (`std::nullopt`) rather than failing type parsing.
- **Typed Lookups & Indexing:** `TwoDA` provides `getString`, `getInt`, `getHexInt` (base 16), `getFloat`, `getBool` with default fallbacks + `Opt` variants, plus `indexByCellValue(column, value)` and `indexByCellValues(pairs)` for relational lookups (`classes.2da`, `skills.2da`, `dialoganimations.2da`, `baseitems.2da`).
- **Consumer Pattern (`d20/class.cpp`):** `CreatureClass::load` pulls class stats (`hitdie`, `skillpointbase`, base ability scores) and cross-references secondary 2DAs (`skillstable`, `savingthrowtable`, `attackbonustable`) dynamically without hardcoding tables in C++.

### 2.2 Cinematic DLG Graph & Camera Cuts (`dialog.h`, `dlg.cpp`, `gui/{dialog,conversation}.cpp`, `camera/{dialog,animated}.cpp`)
- **Graph Structure (`Dialog` / `parseDLG`):**
  - `EntryList` (NPC lines) and `ReplyList` (PC responses) are indexed via `EntryReplyLink { index, active }` conditional lists, rooted at `StartingList`.
  - Nodes carry `Speaker`, `Listener`, `CameraID`, `CameraAngle`, `CameraAnimation` (mapped to `cut%03dw` via `ordinal - 1200 + 1`), `CamFieldOfView`, `Delay`, `WaitFlags::waitAnimFinish`, `VO_ResRef`/`Sound`, and `AnimList` (`dialoganimations.2da` offset `ordinal - 10000`).
- **Camera Framing (`DialogCamera::updateSceneNode`):**
  - When `cameraModel` is empty and `cameraId == 0`, `DialogCamera` alternates across **5 geometric variants** (`SpeakerClose`, `SpeakerFar`, `ListenerClose`, `ListenerFar`, `Both`) computed from the `talkdummy` bone positions of speaker and listener, followed by a line-of-sight obstacle raycast (`scene.testLineOfSight(target, eye, collision)`) pulling the eye forward on collision.
  - **Bug Observed in `reone` (`src/libs/game/object/camera/animated.cpp:86-92`):** `AnimatedCamera::setFieldOfView` contains `if (_fovy != fovy) { return; }` (inverted guard!), preventing custom `CamFieldOfView` updates from applying when a new FOV differs from `_fovy`.

### 2.3 d20 Combat Round Queue & Tactical Pause (`combat.cpp`, `d20/attributes.cpp`, `creature.cpp`, `object.cpp`, `area.cpp`)
- **3-Second Round Timing & Duel Pairing (`Combat::updateRound`):**
  - `kRoundDuration = 3.0f` seconds, split into `FirstAttack` (`0.0..1.5s`, projectile launch after `kProjectileDelay = 0.5s`) and `SecondAttack` (`1.5..3.0s`).
  - If creature `B` targets `A` while `A`'s round against `B` is before `0.5 * kRoundDuration`, `Combat::addAttack` pairs them into a synchronized **duel** (`round.duel = true`) for matched parry/dodge choreography.
- **d20 Attack & Critical Threat Resolution (`Combat::determineAttackResult`):**
  - Defense AC: `10 + getAbilityModifier(Dexterity)` (`CreatureAttributes::getDefense()`).
  - Attack roll: `roll = randomInt(1, 20)`.
    - `roll == 20` -> `AutomaticHit`.
    - `roll == 1` -> automatic `Miss`.
    - Otherwise hits iff `roll + attacker->getAttackBonus(offHand) >= defense`.
  - Critical threat: `if isAttackSuccessful(result) && roll > 20 - weapon->criticalThreat()` (e.g., threat range `19..=20` when `criticalThreat == 2`, or `20` when `1`), rolls confirmation `criticalRoll = randomInt(1, 20)` and upgrades to `CriticalHit` iff `criticalRoll + getAttackBonus() >= defense` (multiplying damage by `criticalHitMultiplier()`, default `2`).
- **Object Action Queue & Real-Time Pause (`object.cpp`, `area.cpp`, `game.cpp`):**
  - Every `Object` maintains a FIFO `std::deque<std::shared_ptr<Action>> _actions` plus `delayed` actions; `Area::update` early-returns when `_game.isPaused()` is true, freezing simulation while allowing queue manipulation.
- **Honest Gaps Observed in `reone`:**
  1. `src/libs/game/script/routine/impl/main.cpp`: `FortitudeSave`, `ReflexSave`, `WillSave`, and `GetReflexAdjustedDamage` all throw `RoutineNotImplementedException`.
  2. `src/libs/game/combat.cpp`: Explicit `// TODO: additional attacks from Feats and Force Powers`.
  3. `src/libs/game/object/creature.cpp`: Explicit `// TODO: support Dueling and Two-Weapon Fighting feats` (hardcodes `-6`/`-10` dual-wield penalty).
  4. `AnimatedCamera::setFieldOfView` inverted equality check prevents FOV cuts.

---

## 3. Stage A — Deep Subsystem Audit: `McChaffeeFAF/kotor-coop` (Multiplayer cRPG Co-Op)

### 3.1 Host-Authoritative Model & Protocol v15 (`docs/COOP.md`, `include/reone/net/protocol.h`)
- **Authority Split:** Host runs full 30 Hz simulation (scripts, AI, d20 dice, saves); guests are thin viewers loading modules from their own installs, matched via stable load keys (`coopidmap.cpp`), sending validated `Command`s (32 types) and `Steer` packets (`id = 130`, `kMaxSteersPerSecond = 40`, `kSteerTimeoutSeconds = 0.4s`), and receiving delta `Snapshot`s + reliable `EventBatch`es.
- **Party Ownership & Modes (`coopsession.cpp`, `coopcontrol.cpp`, `coopstandin.cpp`):**
  - **Story Mode (up to 3 players):** Host owns PC; guests request companions via `SlotRequest { preferredTag }` and receive `SlotAssign { status: Waiting | Assigned | Released | Declined | StandIn, npc, creatureId, tag }`. If no companion is free, guests receive a tagged stand-in (`coop_standin_<clientId>`). Guests can re-pick via `CommandType::PickSlot`.
  - **Free Mode (up to 8 players, including `--dedicated`):** Each guest brings a serialized `GuestCharacter` (`<= 16 KiB`), keeps instanced container loot (`kVirtualLoot` while plot items still route to host), and can be brought into scripted scenes via `hostMoveGuestsWith` and `hostPullAlongSealedGuests` (`coopscene.cpp`).
- **Area Transition Sync & Ready Check (`coopflow.{h,cpp}`, `coopflows.cpp`):**
  - `CoopReadyCheck`: Initiating an area exit starts a `30.0s` (`kCoopReadyTimeout`) check across all welcomed players (excluding `--dedicated` host).
    - Passes immediately if `ready == players.size()` or host invokes `force()`.
    - Once `now >= deadline`, strict majority passes (`ready * 2 > players.size()`); otherwise cancelled.
  - **Module Load Sync:** Host bumps `ModuleInfo.generation`; `holdConversation` (`kConversationHoldSeconds = 10.0f`) delays opening area-entry dialogues until all welcomed clients confirm `loadedGeneration == _generation`.

### 3.2 Co-Op Dialogue Handling & Honest Gap (`protocol.h`, `coopsession.cpp`)
- **Current `kotor-coop` Behavior:** Enforces **`HostLeadsConversation`** (`CommandReject::HostLeadsConversation = 14`). Guests view replicated `ConversationState` (`active, kind, dialog, entry, speaker, replies, entryEnded, placeableCamera`) and can only execute `CommandType::PickReply` inside a **handed-over terminal session** (`NotYourTerminal`) or when designated `_storyDrivers.driver()` on a dedicated host.
- **Honest Gap:** `kotor-coop` has **no multi-player dialogue reply voting** for Story/Free conversations. Foreplay's `CinematicDlgSession` closes this gap with configurable multi-player reply voting (`CoopDialogueVoteConfig`) and deterministic tie-breaking (`LeaderWins`, `EarliestVoter`, `LowestReplyOrder`).

---

## 4. Stage A — Deep Subsystem Audit: `Grissyelda/dx-rust` (Deus Ex Immersive Sim)

### 4.1 Clean Separation in `imsim-core` vs. `dxview` (`crates/imsim-core/src/`, `crates/dxview/src/`)
- **`imsim-core` (Engine-Neutral Rules):** Houses pure-Rust `augs.rs`, `skills.rs`, `flags.rs`, `inventory.rs`, `movement.rs`, `ballistic.rs`, `reactions.rs`, `alliance.rs`, `heat.rs`, `body.rs`, `loadout.rs`, `rotation.rs`, `view.rs`—decoupled from Unreal package loading (`unreal-pkg`) and rendering (`dxview`).
- **Skills (`imsim-core/src/skills.rs`):** 4 mastery tiers (`UNTRAINED=0`, `TRAINED=1`, `ADVANCED=2`, `MASTER=3`) with per-tier `cost: [i32; 3]` and `values: [f32; 4]`.

### 4.2 Keypads & Multitool Bypass (`dxview/src/{devices.rs, menus.rs, diegetic.rs}`)
- **Keypads (`Keypad1..3`):** 3×4 grid (`1-9, *, 0, #`), `validCode` verification, `bToggleLock` mover toggling (`Event` / `UnTriggerEvent` on success; `FailEvent` on wrong entry), plus `diegetic.rs` 3D camera zoom-in.
- **Multitool Bypass:** Reduces `hackStrength` (`0.0..=1.0`) in `0.01` increments across `n = round(SkillTech * 100)` ticks (`per = HackTime * 10 / n`); reaching `<= 0` triggers `HackAction` permanently.

### 4.3 Terminal Hacking & Security Control (`dxview/src/{computers.rs, security.rs, alarms.rs}`)
- **Timer-Based ICE Breaker (`computers.rs`):**
  - Requires `SkillComputer > Untrained`.
  - Hack completion time: `hack_t = 15.0 / (skill_value * 1.5)` seconds.
  - Detection countdown: `detection = 15.0 * skill_value + hack_t` seconds (persisting elapsed time across re-opens via `last_hack_time`).
  - Expiration triggers 3s `"INTRUDER DETECTED"` warning, `200.0 - 50.0 * skill_level` EMP damage, terminal lockout (`lockout_delay / skill_value`), and 30s Klaxon2 alarm.
- **Security Devices (`security.rs`):** Supports 3 live camera feeds (`CameraStatus`, `DoorAccess`, `DoorOpen`, `TurretStatus` with `Bypassed`/`Allies`/`Enemies`/`Everything` requiring `Advanced` Computer skill when hacked).
- **Honest Gap in `dx-rust`:** Faithful to *Deus Ex* (2000), `ComputerScreenHack` is purely a **passive countdown timer**—there is **no interactive node-graph ICE intrusion puzzle** (probing relays, capturing datastore/turret nodes, or fortifying against an active firewall trace). Foreplay's `IceHackingGrid` closes this gap in pure `MPL-2.0` Rust.

### 4.4 Bio-Electric Augmentations & Stealth (`imsim-core/src/augs.rs`, `dxview/src/{abilities.rs, augcan.rs, stealth.rs}`)
- **Body Locations & Canisters (`augs.rs`, `augcan.rs`):**
  - 7 body slots (`Cranial=1`, `Eyes=1`, `Torso=3`, `Arms=1`, `Legs=1`, `Subdermal=2`, `Default=3` always-on/light).
  - 9 dual-choice canister pairs (`AugCloak`/`AugRadarTrans`, `AugDefense`/`AugDrone`, `AugEMP`/`AugBallistic`, `AugMuscle`/`AugCombat`, `AugPower`/`AugHeartLung`, `AugSpeed`/`AugStealth`, etc.).
- **Bio-Electric Energy Drain (`Augs::energy_use`):**
  - Per-aug drain per second: `(energy_rate / 60.0) * dt`, scaled by `level_value` when `rate_scales == true` (`AugCloak`, `AugRadarTrans`), and multiplied globally by the active `AugPower` (*Power Recirculator*, `0.9..=0.4`).
  - Depleting `bio_energy <= 0.0` automatically triggers `deactivate_all()`. `AugHeartLung` (*Synthetic Heart*) boosts active sibling augs by `+1` level while powered.
- **Light & Acoustic Stealth (`stealth.rs`):**
  - `light_at`: Sums `lum * (1.0 - d / radius) * gain` across ray-tested non-emitter lights; `player_visibility = (brightness + 0.15 * speed^2).clamp(0.0, 1.0)`.
  - `sight_visibility`: Squared distance falloff `visibility * (1.0 - dist / sight_radius).powf(2.0)` checked against `VisibilityThreshold`.
  - `hear`: `volume * (1.0 - d / radius)` halved (`* 0.5`) when wall trace `fraction < 0.98`; `AugStealth` scales footstep noise down to `0.0`.

---

## 5. Stage C — Clean-Room Foreplay Architecture Mapping (`MPL-2.0` Runtime)

| Upstream System / Benchmark | Upstream Gap or Limitation | Foreplay Clean-Room Implementation (`MPL-2.0`) | Template Preset |
| :--- | :--- | :--- | :--- |
| **`reone::TwoDA`** | Binary `2DA V2.b` only; GPL-3.0 C++ | **`TwoDaTable`** (`kotor_immersive.rs`): typed `str`/`i32`/`hex u32`/`f64`/`bool` lookups, `"****"` sentinel, TSV parser, multi-column search | [kotor_crpg_tuning.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/kotor-crpg/kotor_crpg_tuning.json) |
| **`reone::Dialog` + `kotor-coop`** | `reone` `setFieldOfView` inverted guard bug; `kotor-coop` lacks story dialogue voting (`HostLeadsConversation`) | **`CinematicDlgSession`** (`kotor_immersive.rs`): `CameraCutSpec` shot framing (`SpeakerCloseUp`, `TwoShotBoth`, `AnimatedCut`), `[Persuade]`/`[Computer Use]` skill gates, and **`CoopDialogueVoteConfig`** with deterministic tie-breaking | `kotor_crpg_tuning.json` |
| **`reone::Combat` + `SavingThrows`** | Unimplemented NWScript saves (`Fortitude`/`Reflex`/`Will`); incomplete feat attack hooks | **`D20CombatRoundQueue`** (`kotor_immersive.rs`): `d20 + attack_bonus vs defense_ac`, crit threat range `19..=20` + confirmation roll, `Fortitude`/`Reflex`/`Will` saves, 4-slot queue per actor, 3s round ticker + real-time pause toggle | `kotor_crpg_tuning.json` |
| **`dx-rust` Hacking & Augmentations** | `dx-rust` only has passive timer hacking (`ComputerScreenHack`); GPL-3.0 | **`IceHackingGrid`** & **`BioAugmentationBank`** (`kotor_immersive.rs`): BFS-traced node-graph ICE intrusion (capture `Datastore`/`TurretControl` before firewall reaches origin) + bio-electric cell drain across `Cloak`, `BallisticProtection`, `MicrofibralMuscle`, `SpyDrone`, `PowerRecirculator` | `kotor_crpg_tuning.json` |
| **`Factorio` Megabase Logistics (`02_rea_master_plan.md` §2.4)** | `FactoryNetwork` previously scanned every `BTreeMap` machine and moved items one-by-one every tick | **`BeltTransportLine`**, **`MachineSleepBitset`**, & **`FactoryNetwork::advance_analytical_tier3`** (`factory_waves.rs`): $O(1)$ gap-list conveyor compression, bitset skip of `Idle`/`OutputFull`/`TurnedOff` machines, and $O(M+B)$ analytical Tier-3 megabase stepping | — |
