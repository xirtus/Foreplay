# Hyper appearance and actor displays

The showcase has three usable appearance pads in `LI_CharacterVisuals`. Walk onto a pad to change body profile. The reset pad selects the primary profile. Inventory and the five wearable categories stay with the player. This changes appearance only. It grants no abilities, class, XP or equipment.

The local [exhibit cook](../../../scripts/ue_hyper_avatar.py) checks the offline property stream hash against the public index and the fixture mount. It verifies the Blueprint event chains and joins component overrides by owner and export. The ignored `avatar.json` holds eight bindings and scalar trigger parameters. Rebuild it with `python3 -B scripts/ue_hyper_avatar.py --write` after creating the fixture mount. Verify with the following commands.

```sh
python3 -B scripts/ue_hyper_avatar.py
cargo test --release --offline --locked --jobs 2 -p foreplay-player --lib appearance_ -- --ignored --nocapture
```

* `BP_InteractPad_ChangeVisualOverride` receives the server overlap from `BP_InteractionPad_Base`, updates the profile and requests a visual refresh. The [local player](../../../crates/foreplay-player/src/hyper_play/avatar.rs) uses the authored sphere, actor transform and player capsule. A revision counter distinguishes another visit from standing on the same pad. The [appearance walk](../../../crates/foreplay-player/src/hyper_play/navigation/appearance.rs) visits all three using controls only, reloads the second checkpoint during replay and checks the final campaign digest. It exercises profile requests independently of rendering.
* `LI_ActorHealth` places four `BP_Health_Example` counters. Their overlap handlers affect the exhibit's own `AC_Actor_Health`, inheriting omitted values from its abstract parent. The local counters use distinct starting values, maxima and per-entry decrements. A continuous walk checks all four and waits on each. There are no hero or reward effects.
* `LI_AvatarContext` places a `BP_Example_AvatarReadout` stand. Its inherited trigger box starts tracking on contact. The native HUD displays the local walking avatar and current level, then drops tracking at the authored 16 m distance. It does not reproduce the engine's controller/class strings, refresh timer or world text renderer.

The optional exhibit journal is absent until first contact. Untouched saves retain their existing object indexes and digest. A used journal validates its binding hash, trigger mask, profile and counter increments. No online authority or replication is implied by the local overlap tests.

## Class and ability boundaries

The property and package indexes cover 71 mounted maps. The following distinctions matter for the feature audit.

* `BPI_ClassSelection_GameInstance` and `BP_GameInstance_Base` expose class and attribute accessors. No placed chooser or starter class roster was established. The two body profiles provide no evidence of selectable character classes.
* `AC_PC_AbilityManager_Abstract` appears in five importing packages. Its default active and passive slots have no assigned abilities. The index shows one importer for `BP_Ability_Abstract` and no direct child Blueprint or placed instance. An effect-state schema and attribute rows alone do not establish a castable spell. Existing level and attribute controls are covered in [items](items.md).
* `AC_PC_LoadoutManager_Abstract` has an unset selection index, no identified direct child Blueprint or placed instance, and the mounted perks table has no decoded rows. Equipment slot widgets and attachment-manager references do not establish an authored loadout browser. The wearable path uses the 30 mapped rows across five slots, independently of those managers.

These are scoped findings from serialized data. Runtime construction through arbitrary Blueprint graphs or optional external content is outside this audit.
