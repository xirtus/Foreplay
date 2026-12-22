# Orchard and companion quests

[Foreplay's story controller](../../../crates/foreplay-rpg/src/moore_story.rs) runs two of the four quests in the supplied project. It combines the existing inventory, quest log, dialogue graph and save ledger. The [public example](../../../crates/foreplay-rpg/examples/orchard.rs) uses a different, original profile. It replays a tide mill harvest and a walk home, ending with 5 fruit, 45 XP and 12 coins.

```sh
cargo run --offline --locked --release -j2 -p foreplay-rpg --example orchard
```

## Verified behavior

The [reader](../../../scripts/ue_moore_story.py) joins the quest, objective, reward, dialogue, perk and item tables with placed exports from both SmallWorld maps. The [receipt](story.json) records counts and hashes. Each private profile keeps numeric identifiers, quantities and timings. It omits authored text, coordinates, art and code.

* Each level contains five trees with fifteen individually addressed fruit each, two loose pickups, three speaker spawns and three waypoint triggers. Names alone cannot identify a pickup. The same role in the alternate map can have a different export ID.
* In `BP_Harvestable_Master::EventGraph` the successful inventory branch starts a one-shot regrowth timer. Each tree fruit becomes available again after 3,600 simulation seconds. A failed pickup leaves its clock and quest unchanged. Loose pickups stay depleted. `BP_MRPGT_GameInstance::QuantityIngredientsHarvested` supplies quantities of two and three for the selected perk tiers, eligible at skill levels 25 and 50. The base grant is one.
* `BP_InGamePlayerController::Waypoint Entered` and `QuestItemTaken` advance the collection chain. Accept, visit the site, complete two successful pickups and return to the giver for 200 XP. A three-fruit grant counts as a single interaction.
* The escort response opens a three-second follow-up and sets a waypoint marker. Visit the meeting site, ask the companion to follow, arrive together and return to the giver. The turn-in row inherits a five-second prompt from `DialogueStepStruct`. The tests reject a reply at four seconds. The numeric `FinishQuest` awards are 300 XP and 20 gold. Turn-in releases the companion and duplicate payment is rejected.

## Host contract

Load `StoryProfile::from_bytes`, then call `Story::new(profile, skill, purchased_tier, capacity)`. Send simulation seconds through `Event::Wait`. Use level-local site IDs for `Talk`, `Take` and `Enter`, and choose a response returned by `replies()`. The host verifies physical reach and supplies the companion's instance ID only on co-arrival. These are authoritative events, unsuitable for accepting unchecked client claims.

The host chooses purchased perks, controls movement, schedules the clock and presents the numeric roles. Waiting for the prompt and requiring actual co-arrival are Foreplay interaction rules. The controller does not run Blueprint code, animate an escort, reconstruct other quests, grant unrelated item rewards or reproduce dialogue, acting and sound. It supports one collection and one escort chain per profile.

## Verify locally

Use the private Moore property archive for regeneration. Run the write step only to generate or refresh the local profiles and public receipt. Normal verification compares without replacing them.

```sh
python3 -B scripts/ue_moore_story.py --write
python3 -B scripts/ue_moore_story.py
python3 -B scripts/ue_moore_story_tests.py
cargo test --offline --locked --release -j2 -p foreplay-rpg --lib -- --include-ignored moore_story::
```

The five Python checks exercise a broken success gate, repeated timer, inherited duration, missing fruit and a misdirected escort. Rust tests cover both variants, blocked inventory insertion, partial timing, declines, rollback, a wrong companion, regrowth boundaries, duplicate payouts and the original profile.

## Play the two errands

[Tide Mill](../../../templates/tide-mill/README.md) hosts both routes in an original 3D scene. It checks walking distance, bridge access, keyboard input and follower co-arrival. Its local mode maps placed export IDs to Foreplay markers. Neither the map layout nor the actors' presentation reproduce the source project.
