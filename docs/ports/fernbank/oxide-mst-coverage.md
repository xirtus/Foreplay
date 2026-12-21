# Oxide MST coverage and replacement work

The current player ships the Starter Cavern and Timber Camp survival route
through `--oxide`. The Foreplay lockfile pins the Oxide simulation to
`d2a367d8fb910e78f68eb4c4631d47ad7859f365`.

## Content

| Area | Verified source archive | Native Oxide coverage and remaining work |
| --- | --- | --- |
| UI and item icons | The UI verifier checked 1,024 textures and 226 widget schemas. The item index resolves 331 item rows and includes buildable, input and status artwork references. | Oxide draws its HUD, settings, inventory, crafting, building, fishing, farm and session interfaces in egui. The bag and recipe lists now draw original vector silhouettes from item categories, with dedicated icons for commonly used items. Each remaining widget needs a native interaction mapping or a recorded disposition. Unique item illustrations, input prompts and status art still need an asset pass. |
| Static and skeletal meshes | The world verifier checked 215 base and 707 additional static mesh packets. It resolved all 450 static references found across the item, buildable, crop and fish tables. The motion verifier checked 57 rigs. | The live renderer resolves base placements and curated replacements from the art map. Most table-backed, unplaced objects still need replacement bindings. Prioritize every object players can spawn, equip, plant, catch, harvest or build. Attach collisions, sockets and interaction components to stable catalog IDs. |
| Animation | The motion verifier checked 1,554 cooked sequences and 1,180 curves with the full rig and animation scope enabled. | The native controller samples relaxed idle, walk, run, sprint, takeoff, fall and land on the selected traveler. The gallery also exercises aiming and its lower-body blend. Drive the remaining actions from their runtime state and verify their sockets, contact timing, blend continuity and visibility from client two. |
| Maps and exhibits | The world verifier checked all 34 maps, with 31 additional exhibits contributing 8,306 actors and 13,470 instances. | The player exposes two full map transitions and the embedded small-cave data. Integrate the feature exhibits through equivalent native entry points, starting with farming, fishing, building, lobby and save. Give each a spawn and exit check, an action path and a repeatable test. |

The local source checks ran with the private archive mounted.

```sh
python3 -B scripts/ue_mst_extract_audio_ui.py --archive port_mounts/port-archives/hyper-mst --verify
python3 -B scripts/ue_mst_extract_actors.py --archive port_mounts/port-archives/hyper-mst --all-rigs --all-anims --verify
python3 -B scripts/ue_mst_extract_world_all.py --verify
```

The pinned simulation checkout passed all 74 tests in release mode on this
machine, including the four-player survival, save/reload and delta parity
scenario. An optimized run of the isolated headless gate measured about
1.51 million ticks per second. The concurrent unoptimized run passed the
73 behavior tests and measured 6,201 ticks per second against the 10,000
target. These figures cover the simulation harness.

```sh
CARGO_INCREMENTAL=0 cargo test --offline --locked --release -p oxide-mst
```

## Multiplayer behavior

The shared movement rig comes from the MPL-2.0 `foreplay-gameplay` crate in
Foreplay sandbox PR #5 at `5a2718d`. Oxide adapts its map collision and water
to that crate's `WorldQuery` and retains the current session and combat rules.
Use Shift to sprint, hold Space for a full jump, and use Ctrl to crouch or
dive. J toggles the jetpack. Hold Space to climb or Ctrl to descend with the
jetpack active. X deploys the wingsuit when airborne with enough clearance.

| Feature | Live evidence | Next acceptance case |
| --- | --- | --- |
| LAN join and traversal | The Metal test connects two UDP clients and verifies both remote views. It drives walking, sprinting, jumping and landing. | Exercise reconnect and device disconnect. Compare stamina, position and swim transitions under simulated latency. |
| Survival, gathering and crafting | The host owns vitals, supported harvest nodes, and workbench commands. The LAN test checks that four planks are delivered only to the workbench requester. | Connect all 177 catalog recipes to station capability and unlock state. Exercise interrupted queues, resource contention, cancellation and rejoin with a pending job. |
| Shared storage and farming | The shared chest transfers its contents once. Both farm panels read the host plot and send slot actions to the host. | Exercise every crop stage, crop varieties, sprinklers, UV, harvest and reconnect. |
| Building | The host resolves wheel selections against the island and MST sockets, spends the builder's materials and publishes the committed ID and transform. Clients render the same timber kit and use build collision. Headless checks cover owner-only hammer repair, demolition refunds, full-pack rollback, protection of another builder's attached piece, and sparse station IDs in the view's removal and late-join replay. | Construction replay sends bounded reliable revisions with stable scene IDs. Exercise every wheel piece, placement contention, removal and late join in the live scene. Add matching stone modules for catalog upgrades and verify save/reload. |
| Fishing | Both views share the host's bobber and landed species and quality. The host grants the catch to the angler's backpack and records fishing discovery and XP. The pier uses the native charge, bite, reel and escape state. | Verify two simultaneous anglers, full-pack recovery, all water biomes and spear fishing. |
| Combat, creatures and equipment | The host verifies ownership of the iron dagger and ranged weapons, and debits matching ammunition from Jigsaw inventory at reload completion or bow release. Clients stage the held dagger from the posed right wrist and use snapshots for magazine and reserve values. | Verify revival under latency, gear transfers, a broader creature and ability matrix and packaged replacement combat clips. |
| Inventory, vendors, session and persistence | The dedicated host can write a versioned world checkpoint with credentials, bags, magazines, vitals, constructions, queued crafting, and creature health. Reconnect restores the same traveler and native position. | Wire live inventory transfers and vendor transactions. Verify abrupt shutdown and reconnect under longer-running sessions, networking faults, and world migrations. |

## Release checklist

Every check needs a receipt from the shipping player and content bundle.

- [ ] **Session lifecycle and settings.** Direct LAN joins wait for host admission. The host sends the actual roster and applies the configured capacity. Verify rejection and interruption under loss, clean disconnect and durable reconnect. Discovery, authenticated access and public matchmaking still need their own implementation and gates.
- [ ] **Movement under network conditions.** Exercise walking, sprint, jump stages, swimming, and spawn or travel under latency, loss, reordering, and a peer disconnect. The current transport relays client poses. Verify host movement and placement rules before opening the session to untrusted clients.
- [ ] **Persistence release coverage.** The dedicated LAN host saves and resumes with `--oxide-save`. Check crash recovery, checkpoint migration when authored node IDs change, and same-world reconnect throughout all farming and fishing stages. Active casts and combat input expire at the save boundary.
- [ ] **Inventory and progression.** Check deposits, withdrawals, transfers, held items, durability, vendor buy and sell, progression, and quest interactions using persistent identities and catalog rows. The live backpack and supply chest currently cover a subset of the source inventory workflows.
- [ ] **Crafting and farming.** Enumerate reachable recipes and stations, stock and unlock conditions, and cancel or restart a queued craft. Exercise crop selection and a full growing season with water, fertilizer, harvest, and mature and unripe crops. The current farm command selects potato and the live crafting menu uses a small explicit recipe binding.
- [ ] **Building lifecycle.** Verify all wheel pieces, collision and snap positions, ownership queries, placement contention, repair, demolition without duplicate refunds, late join after removal, and persistence. Catalog stone upgrades also require matching replacement geometry and collision for each exposed module.
- [ ] **Fishing coverage.** Verify two simultaneous anglers, stock contention, water-biome filters, missed casts, full pack, reconnect during a catch, and spear fishing. The existing playable progression is the registered pier's rod interaction.
- [ ] **Maps and packaging.** Give each supported exhibit a player entry and exit, documented behavior, and a test on the finished bundle. Independently validate the archived 31 extra maps and the base maps. The native loader currently uses the base world manifest, and the extra archive does not provide live scene routes. Test startup from a clean checkout or installation without developer paths and audit distribution provenance for every visual, motion, and audio dependency.
- [ ] **Visual and platform acceptance.** Confirm the expected replacement character rigs and clips on both clients without silent fallback, run the scene gates on supported graphics backends, and compare frame times against the recorded build on the same hardware.

- [ ] **Combat release coverage.** Verify loadout transfers, guard and recovery under latency, a broader creature and ability matrix, and distribution of replacement combat clips. The hosted fight is a co-op experience on a trusted LAN.

### Two-client showcase

Run the host and two player windows in separate terminals from the workspace.

```sh
cargo run --locked -p foreplay-player -- --oxide-host 127.0.0.1:7777 --oxide-save oxide-island.json
cargo run --locked -p foreplay-player -- --oxide-join 127.0.0.1:7777 --oxide-name Ranger --oxide-traveler ranger.oxide-key
cargo run --locked -p foreplay-player -- --oxide-join 127.0.0.1:7777 --oxide-name Forester --oxide-traveler forester.oxide-key
```

1. At Timber Camp, use the workbench and craft two plank batches. Aim at a clear, dry patch and use B to place a foundation. Aim at its edge and choose a wall. Both travelers see the committed pieces.
2. Use F5 to reach Tidewater Pier. Face open water and press E at the fishing spot. Release the charged cast when the meter shows the distance you want. Hold and release Space to track the fish in the reel zone. Both travelers see the landing banner and the angler can see the fish in their own pack.
3. Use the cabin supply chest and crop plot to show shared loot and planting. The players can walk, sprint and jump while the other client watches.
4. Aim at a placed piece and open the building wheel to find Repair and Dismantle. Craft a hammer before repairing a damaged piece. Check that a guest's request leaves the piece standing, then confirm the owner's dismantle removes it from both views and refunds only the owner.
5. Go to Giant’s Clearing. Ranger can fire with slot 6, then press R and check the reserve in the backpack. Forester can equip the Hunting Blade with slot 3 and strike up close. Both views show the same enemy health and defeat. The host credits one finisher with loot.
6. Restart the host with the same save path, then relaunch both travelers using their own profile files. Keep those files to resume from a new process. The lobby also remembers an admitted callsign while the current player process stays open.

In the giant capture, both travelers damaged encounter ID 7 and saw 144 of
200 health. Ranger's reload moved one round from the bag to the magazine,
reducing reserve from 60 to 59. Both received defeat event 21 and Ranger alone
received the kill reward. Both travelers resumed at their saved positions
after the host restarted. Forester still had the blade, Ranger kept nine
rounds loaded and 59 in reserve, and the defeated giant stayed down.

The capture test renders each connected client through Apple Metal with selected
camera positions. The session uses the authored island archive with the Oxide
replacements mounted.

```sh
mkdir -p /tmp/oxide-hosted-activities
OXIDE_MST_CAPTURE_DIR=/tmp/oxide-hosted-activities CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-player --bin foreplay-player oxide_mst_lan_two_clients -- --nocapture
```

## Oxide showcase MVP

Use Oxide as the survival and co-op acceptance level for the shared Foreplay
plugins. Fernbank and SupraSurfer can establish the traversal, vegetation,
and island rendering baselines. Neptune can establish the waterfall and
shoreline baselines. Oxide exercises those systems together with its
authoritative survival state in one playable route.

| Route | Acceptance |
| --- | --- |
| Starter Cavern → Timber Camp | Leave the cave, sprint, jump, and land on the shared avatar with the replacement rig. Craft at the cabin, equip the blade and one firearm, and place one snapped timber piece. Both clients observe its stable ID and transform. |
| Waterfall lookout → plunge pool → pier | Launch a wingsuit from one marked route, land or enter the pool, swim, and return to shore. The avatar and fishing use the shared Neptune surface query against the same authored bed. Both clients observe the catch and the host rewards the angler. |
| Giant’s Clearing → reconnect | Switch between first and third person while carrying the same inventory. One client uses blade, dodge and guard, and the other uses the firearm and reloads. Both observe one enemy state and defeat. Restart the host and reconnect both travelers. Equipment, ammo, construction and encounter state resume accurately. |
| Clean install | Boot a packaged host and two packaged clients on one supported platform and complete the same route using the distributed replacement assets and animation. Include a short join/run guide. |

Use one versioned package for the whole route. Record the Foreplay revision,
Oxide and Neptune pins, and the shared avatar revision. The current
integration uses the shared Foreplay avatar from PR #5 (`5a2718d`) and
Neptune `v0.3.0` (`0d57c00`). The shared `sample_water_over_bed` API
queries the authored basin for swimming and cast depth. The falls use
Neptune's eight GPU chutes and the depth-aware plunge vapor pass.
On the existing player, cycle **F5** to **Waterfall Lookout**. Face the inlet,
toggle the jetpack with **J**, hold **Space** to gain clearance, then press
**J** to cut thrust and **X** to deploy the wingsuit. Use **V** to switch
between first and third person, with the same weapon and inventory.
The LAN relay still accepts client movement poses. Host-authoritative
traversal, shared survival consequences for flight and swimming, and clean
packaging have their own release checks.

Capture cave, cabin, inlet and waterfall at **1792 × 1008**. For each view,
provide the prior Oxide frame, the new engine frame and the concept in that
order, with camera, time of day and exposure recorded. Include clips of
locomotion and falling water, plus paired client views of the build, catch
and fight. Profile p50 and p95 CPU/GPU frame time and peak memory on the
same hardware and route. A proposed performance target is 60 fps at 1080p
on the M5 reference machine for a single rendered client. Measure the
host-and-two-clients run separately.

Keep the first route focused on one wingsuit launch, one firearm, one melee
loadout, one encounter and one cabin crafting loop. Additional powers,
weapons, islands, traversal modes and full MST exhibit parity can build on
this package. Post the integration ref and capture receipts on the
[Foreplay engine hub](https://github.com/xirtus/Foreplay/issues/6).

## Definition of complete

1. Resolve every reachable data row and scene reference to a native component
   and a replacement asset with provenance. Record any retired example or
   decorative slot by ID.
2. Walk each feature entry point with two clients. Verify a successful action,
   a denied action, contention over shared state and reconnect after the action.
3. Run a strict replacement build with the source archive unavailable. Preserve
   the test receipts, record camera comparisons and compare frame time against
   the prior build on the same hardware.

## Visual comparison

The camp camera and cabin approach use the same player position, view and
field of view as the previous Rust captures. The bank-height camera adds
a view of shallow absorption, the damp ground and reflected shoreline.
The supplied cave and cabin images establish the intended silhouettes
and composition. The [Fluid Flux coastline reference](../../../port_mounts/oracle-runs/ue59-fluidflux/captures_v23/v2_FluxCoastlineMap.png)
shows the transition from colored water to reflective wet ground, and the
[Electric Dreams study](../electric-dreams-env/biome.md) describes grouped
undergrowth with trail exclusion.

Use matched in-game footage to verify grain at walking distance, material
changes under moving shadows, foliage density between trees, and shallow
water continuity along the bank. Independent source-runtime footage of the
same MST positions is required to close the visual parity check.
