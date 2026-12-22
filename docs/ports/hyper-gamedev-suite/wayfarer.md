# Classes and abilities in the mounted Core project

**Audit 8 and 12 · optional Foreplay example.** The supplied project provides class and ability interfaces. The playable rules in [Wayfarer](../../../templates/hyper-wayfarer/) are original and disabled by default. Exclude them from assessments of supplied game behavior.

## What the local data establishes

[The verifier](../../../scripts/ue_hyper_magic.py) reads the private property archive, K2 links, project import index, 71 mounted maps and [tag mapper](tag-mapper.md). Its [receipt](wayfarer.json) records counts and the binding file digest.

* The game instance implements four class-selection interface operations as getters and events. Its class definition starts empty. No corresponding populated class table was identified.
* The abstract ability manager's three sets have four, zero and zero explicit slots. Four active and three passive slot values are unassigned. Both known ability containers are empty even though the learn-all-active default is enabled. The ability state effects table is empty.
* Three manager queries concerning slot lookup and cooldowns contain only entry and result nodes. The local index identifies five direct importers of the manager package and one of the abstract ability package. No direct subclass of either was found. No placed actor class or input action path matched the script's class/ability name probes.
* The registry contains 12 class, 71 active and 8 passive declarations below the respective prefixes. A declaration alone grants no effect. The checks cannot rule out unrelated names, runtime-created references, or functionality in another edition.

## Reproduce

From the repository root with the private archive available, generate the optional links once, then verify their consistency independently. Only the first command writes a sidecar and receipt.

```sh
python3 -B scripts/ue_hyper_magic.py --write
python3 -B scripts/ue_hyper_magic.py --verify
FOREPLAY_HYPER_ARCHIVE="$PWD/port_mounts/port-archives/hyper-gamedev-suite" \
  cargo test --release --offline --locked -j2 -p foreplay-player --lib -- wayfarer:: --include-ignored
```

`Campaign::enable_wayfarer` accepts a fresh local campaign. It verifies private tag bindings, source identity and resource meters. `PlayState::wayfarer()` exposes effects, duration and recharge in 120 Hz steps. `wayfarer_tags()` reports the selected class and passive plus effects still active. Instantaneous healing has no persistent tag. Base slots remain 1–9. Slots 10–12 select a class and 13–16 request a spell only while walking with no open gameplay menu. Attempts during a cable ride or travel are ignored. Remote events are refused.

Checkpoints and command replays include the rule/binding fingerprint in the campaign identity. Base saves retain the existing serialized shape. The mounted tests exercise failed casts, full and partial gauges, inventory edges, the real continuous practice pad, low-mana rejection, timed recovery, movement on the vendor level, replay, direct restore, continued ticks and cross-profile rejection.

## Field work in the optional template

Audits 44–46 are [reserved in the supplied source](survival.md#reserved-systems-4446). Farming component 441 declares load, seed, fertilizer, water and cure events. Equipment 1435 forwards care interactions. Fishing component 463 and equipment 1436 expose primary action start/stop and stop fishing. The field design uses these roles. The project supplies no populated plant table, playable fishing sequence or tree-cutting system. The schedules, site offsets from LI_Vendors, yield rules, mastery, willow propagation, angling pose and procedural garden art are original Foreplay additions. No original level or mesh is modified.

Wayfarer enables Backslash (command slot 19), local-only. It samples real landscape height and water level at the three sites. Ground contact, reach, tool slot and inventory capacity gate work. Production consumes the planted potato or stick and leaves equipped equipment intact. Each harvest grants five Foraging XP and each successful thinning five Woodcutting XP, matching the mounted potato and log gather attributes. Returned cuttings and fish grant no skill XP. The visible mastery count totals successes separately. A refused two-item thinning cannot award a partial log. Perishable clocks and hotbar references track the committed bag.

At 120 Hz, watered potatoes mature at 3,600 growth units. Blight stops untreated crops at 1,800. Fertilizer doubles subsequent growth and gives one extra potato over the two-potato baseline. Cure unblocks a sick crop. Willow takes 2,400 ticks. The deterministic cast counter selects a 240–420 tick bite delay. Players get 150 ticks to set the line, then wait 120 ticks and have 175 ticks to land the fish. There is no offline time credit. Checkpoints before field activity default to an empty journal. The local fishing rod (7547) is constrained to the right palm only while casting and the off hand follows the reel. The line and bobber are decorative and do not simulate water contact or line tension.

Run these checks with the same private archive and any required local motion source as the rest of the mounted suite.

```sh
cargo test --release --offline --locked -j2 -p foreplay-player --lib -- --include-ignored homestead hyper_play::field::
cargo test --release --offline --locked -j2 -p foreplay-player --bin foreplay-player -- --include-ignored field_tools_follow homestead_mesh_budget
foreplay-player --hyper --wayfarer --homestead --style golden --gallery /tmp/foreplay-homestead
```

The guided route uses the placed farmer 1873/116, general vendor 119 and fisher 117. It traverses the rail and north slope from market arrival without warping. Tests cover paid stock, watering, fertilizer, early and missed actions, cure, replanting, equipment, interrupted fishing, save restoration at eight stages and full command replay.
