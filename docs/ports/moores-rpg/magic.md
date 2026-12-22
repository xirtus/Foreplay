# Two-hand magic and learn-by-use progression

The [aggregate receipt](magic.json) records an independent numeric reduction of the local UE 5.9 [property archive](property-index.json). Keep the full ignored `port_mounts/port-archives/moores-rpg/properties/` and `gameplay/` directories. The reader verifies both upstream uncompressed hashes, resolves references, follows selected reciprocal K2 pins and recomputes the two private outputs byte for byte. It does not execute vendor code or retain spell names, dialogue, visual effects or game assets in these outputs.

## Evidence and differences

* `WorldSpellsDataTable` supplies time, duration, cost, magnitude, school and dual capability. `StartingSpellsDataTable` joins to 12 of 14 spells. All seven referenced schools resolve through `SpellSchoolEnum` to level-one entries in `WorldSkillsDataTable`.
* `BP_CombatManager::DoesSpellRequireCharging` resolves 12 switch cases to true or false results. Thirteen rows require a combined 52 seconds of holding. One bypasses charging. `BP_InGamePlayerController::CanSpellBeDualCasted` and `HasEnoughPowerForSpell` use the dual flag and cost ≤ power. Five spells permit both hands.
* `BP_InGamePlayerController::GainSkillForCastingSpell` passes the school and a 0.10 increment to `Increase Non Crafting Skill Progress`. Fatigue multipliers can raise this to 0.11 or 0.12. The comparison is strictly greater than one. Progress resets on a level and `BP_MRPGT_GameInstance` supplies 100 XP per level. This implementation uses exact integer hundredths. Normal progress therefore levels on use 11 and well-rested progress on use 9. Skill ranks begin at 25, 50 and 75.
* `GetPowerRegenRate` multiplies a default 5 by two select chains and rounds. All 35 fatigue and thirst combinations are evaluated locally. The exhausted row always returns zero.
* `IMC_General_Game` contains eight relevant bindings. Left hand uses right mouse or left trigger. Right hand uses left mouse, right trigger or Q. P opens the book. F or gamepad right face button toggles favourites. The host can load the private `controls.json` or provide its own bindings.

Foreplay treats spells as abstract timed effects. The host owns targeting, effects and UI. Simultaneous releases settle left first against one balance. An immediate effect fires once per press. A duplicate refreshes duration. Recovery requires 60 idle ticks. These are original scheduling decisions. No claim is made about identical frame timing, sustained streams, perk effects, actor replication or the full project. The existing Beacon trial retains its separate abilities and checkpoint rules.

## Integration

The MPL module accepts original `Rules` and `Spell` records through `Spellbook::new`. To test the mounted numeric profile, pass the bytes of `gameplay/magic.bin` as follows.

```rust
use foreplay_core::moore_magic::{Condition, Event, Hand, Spellbook};

fn try_first(data: &[u8]) -> Result<u64, &'static str> {
    let mut book = Spellbook::from_bytes(data, 100)?;
    let spell = book.known(false).next().ok_or("empty book")?;
    book.equip(Hand::Left, spell.id)?;
    let condition = Condition::default();
    for _ in 0..spell.hold_ticks {
        book.tick([true, false], condition);
    }
    let events = book.tick([spell.hold_ticks == 0, false], condition);
    assert!(matches!(events[0], Some(Event::Released { .. })));
    Ok(book.xp())
}
```

Pass both held states once per 60 Hz tick. Call `cancel` on focus loss, then sample a released frame before rearming. `active` yields spells with remaining ticks. `favorite` and `known(true)` drive a filtered list. Clone the book with the rest of the world for rollback. The binary decoder validates shape and bounds. Use the Python verifier for authenticity against this local archive.

## Offline verification

```sh
python3 -B scripts/ue_moore_magic.py
python3 -B scripts/ue_moore_magic_tests.py
cargo test --offline --locked --release -j2 -p foreplay-core --lib moore_magic -- --include-ignored
```

Use `python3 -B scripts/ue_moore_magic.py --write` for a deliberate first build from the property archive. No original installation is required. The mounted tests check all fourteen releases, every recovery entry, school training and charge timing. Negative controls break a return link, replace the cost source, duplicate a starting row and remove a required skill. Standalone tests cover malformed profiles, focus interruption, switching, repeated effects, insufficient power and rollback.

## Playable integration

[Tide Mill](../../../templates/tide-mill/README.md) runs the mounted binary beside either SmallWorld story. Its original epilogue uses two hand inputs, 11 releases and three lantern sites. The game keeps its existing P pause binding, using B for the book. It supplies the normal condition for both fatigue and hydration, displays training as school progress and uses effect duration and magnitude for orbiting lights. The scene, spell names and note matching are Foreplay designs. Twelve rows start known. Neither of the two unlearned entries is granted by this story.
