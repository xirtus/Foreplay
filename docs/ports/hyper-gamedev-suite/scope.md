# Hyper Core mounting and inventory inspection

The [inspection receipt](inspection.json) covers this local GDS-C project and its existing [property archive](property-index.json), [reference index](port-archive.json) and [scene mount](surface-runtime.md). Other Hyper editions, optional modules or user-authored levels may provide different implementations.

## Mounting

No concrete rideable actor was identified in the mounted Core showcase.

* The MountSystem directory contains three packages. `BML_MountSystem` provides two lookup macros. `AC_PC_Mounting_Abstract::Can Pawn Be Mounted` and `AC_PS_Mounting_Listener_Abstract::Is Mounted` each have a single unconnected return pin set to false. Lifecycle notifications alone do not implement boarding.
* The locally resolved reverse import set contains only the getter library and `AC_PC_QuestManager`. There is no input action with “mount” in its indexed path and no table matching the ride-related name filter.
* Across 71 exported maps, 10,445 actors and 1,462 class records, the two abstract class names occur in their own class records. No other exported class record or actor mentions either name. A targeted search of actor object and class names found one match, a static horse statue. Its type is `StaticMeshActor`.

These checks cover recorded metadata, explicit links and a finite set of name patterns. They cannot exclude dynamically generated behavior under unrelated names. The default Core showcase keeps the original placements and has no riding interaction.

### Wayfarer extension · trail hart

With `--wayfarer` and the local deer rig available, visit the Ragdoll exhibit (arrival 5722). Approach the larger antlered animal from the side in third person. Press **N** or **semicolon** to board. Use **W/S** to move, **A/D** to steer, and **Shift** to gallop forward. At rest, look around without turning the animal. Release movement, wait for clear ground and press the ride key again to dismount. If N was rebound, use semicolon. The original doe remains a separate exhibit.

The extra steed, starting position, gait, tack, seated pose and controls are original Foreplay work. The renderer adapts the local exhibit mesh (6058) and skeleton (6068), solves planted hooves and rider limb targets and draws the tack procedurally. No authored ride clip or concrete Core boarding implementation was recovered. The expedition controller supplies motion and stamina. [The trail controller](../../../crates/foreplay-player/src/hyper/session/steed.rs) checks dry ground, overhead clearance, construction and turn clearance. Transfers sweep the rider's path for 48 ticks. This is a local dry-ground ride with a bounded collision approximation.

The [guided route](../../../crates/foreplay-player/src/hyper/session/steed/tour.rs) uses normal commands across 1,369 simulation ticks. It checks the stationary orbit, gallop, braking, steering and dismount, restores seven checkpoints including partial transfers and tests a separate continued gallop into the exhibit boundary. The GPU test covers keyboard remapping, pose, hoof contact and rendered motion. From the workspace root with the private archive mounted, run

```sh
export FOREPLAY_HYPER_ARCHIVE="$PWD/port_mounts/port-archives/hyper-gamedev-suite"
export FOREPLAY_HYPER_ROOT="$FOREPLAY_HYPER_ARCHIVE/motion/native"
cargo test --release --offline --locked -j2 -p foreplay-player --bin foreplay-player --lib -- \
  trail_tour mounted_hart mounted_doe mounted_roam --include-ignored --test-threads=1
cargo run --release --offline --locked -j2 -p foreplay-player --bin foreplay-player -- \
  --hyper showcase --wayfarer --trail --style golden --gallery /tmp/wayfarer-trail
```

## Inventory inspection

The controller and item viewer bases are abstract, but the inventory action is concrete.

* `AC_PC_Inspection_Abstract` defaults to adding inspection automatically. `DA_InspectActions` identifies an inspection requirement and the concrete `BP_Inventory_Action_Inspect_Item` action.
* The converter checks the action's `Execute Action` graph. The reciprocal pin paths carry the item name, description, icon and static mesh into the inspection structure, following reroute nodes. The enum defaults on `Create_Inspectable` select item inspection in a fullscreen UI. The converter validates these relationships without executing Blueprint code.
* `DT_Items` has 243 rows. Three lack meshes. The shared exclusion filter removes 54 by model reference, row name, tag or category. All 186 eligible rows resolve by opaque item key to existing local static meshes. These reference 176 distinct models with 738,568 triangles in total. The largest has 38,982 triangles.
* The native viewer presents the inventory display label and the actual mounted geometry, with local color textures, material tints, roughness, simple highlights and alpha masks. The host can call `PlayState::inspection` for the selected inventory row and pass the resulting key and label to `Inspect::open`. An unavailable item yields false and closes any previous model. The viewer has no inventory or persistent-state side effects.
* This is original Foreplay presentation. The referenced viewing settings do not supply useful zoom bounds. The viewer uses a centered orthographic image, pointer or arrow rotation and bounded zoom. It rasterizes into a cached 512 × 512 depth-tested image on open or pose change. It does not reproduce an original vendor widget, material graph, world interaction, audio, document or databank unlock. The native inventory overlay does not display the extracted description or icon.

## Reproduce

Keep the private Hyper archive, including `reference/`, `properties/`, `play.json`, `scene/world.json`, `scene/meshes/` and `scene/inspection.json`. No source installation is needed for the checks. Run from the repository root.

```sh
python3 -B scripts/ue_hyper_inspection.py --verify
cargo test --release --locked --offline -j2 -p foreplay-player --bin foreplay-player -- hyper_inspect:: --include-ignored
```

On first extraction, use `python3 -B scripts/ue_hyper_inspection.py --write` to build the local key-to-mesh map and the aggregate receipt. The script verifies the upstream hashes, mapping, links, mounted mesh headers and extents. It does not copy models. Rust tests check depth ordering and mask holes, then open every distinct eligible mesh, require nonempty pixels and changed pixels after rotation, test zoom and reset and upload a preview to the egui texture manager. They do not exercise a physical mouse or operating-system window.

## Other candidate systems in this placement

This additional read-only check used the same reference database, property stream, `tables.json.gz`, `scene/world.json` and current `narrative.json`. Counts refer to this GDS-C snapshot. They are separate from the automated inspection receipt. The source project may contain related data under other names or implementations supplied by optional plugins.

| System | Positive evidence | Remaining boundary |
|---|---|---|
| Databank | The name search finds two Blueprint packages, eight structures and a base information-panel widget, plus the project tag file. `AC_PC_Databank_Manager_Abstract` includes entry lookup, notification and replication bookkeeping. | No placed manager subclass or matching entry table was identified. The concrete inventory inspection action selects fullscreen UI rather than the databank creation mode. |
| World dialogue | 58 predefined pads and two initialization overlaps across `LI_Dialogue` and `LI_WorldDialogue`. The installed narrative mount resolves 59 sites to 45 distinct pages, containing 171 lines. The concrete character manager includes proximity settings and sentence selection. | The current page join misses one pad in `LI_WorldDialogue` (1061/174). The separate gameplay study found exact text and dialogue-tag matches for 165 lines to eligible voice references. A referenced cue may offer several alternatives. A page match alone cannot establish the original timing, proximity behavior or audio branch. |
| Fishing | `AC_CH_Fishing_Abstract` exposes charging and catch progress plus hook and catch notifications. `BP_Equipment_Fishing` forwards primary-action start and stop calls. There is a fisher in `LI_Vendors`. | No placed fishing equipment actor, dedicated input action named for fishing or fish table was identified. The two abstract component function calls found in the graph dispatch replicated state changes. A vendor alone does not establish a working fishing spot. |
| Farming | `BP_Equipment_Farming` calls initialization hooks for watering, fertilizer and plant care. Growth, season and sickness structures exist. A farmer appears in `LI_Vendors`. | The supplied `DT_Farmables` has zero rows. `AC_CH_Farming_Abstract` exposes five custom events and no function calls. No placed farming equipment actor or dedicated farming-named input action was found. |
| Tree cutting | `BP_Vendor_Child_Woodcutter` appears in `LI_Vendors`. The `LI_GDS_Tree_Pollard` level contains world settings, a brush and a generic actor. | No chopping controller or tree-cut input was found by the tree-cut, chop, cutting-tree and woodcut Blueprint name searches. A pollarded tree in the environment is insufficient evidence for interactive logging. |

For a repeat check, group `files` in the reference index by class after case-insensitive path filtering, inspect the named component defaults and K2 call targets in the private property stream, count actor classes per exported map and count table rows directly. For dialogue coverage, join each actor's owner and export ID to the corresponding narrative binding and group world entries by page ID. The source reader in [ue_hyper_narrative.py](../../../scripts/ue_hyper_narrative.py) shows the local tag and caption normalization used for the sentence join. Do not publish original captions, recordings or scene exports.

### Field equipment and resource processing, audit rows 44–46

The [field-tool verifier](../../../scripts/ue_hyper_field_tools.py) checks the four concrete equipment records, corresponding item actions, 12 profile attachments, nine relevant vendor offers and two material conversions. The [public receipt](field-tools.json) contains counts, length and digest. The small tool map lives beside the other private gameplay tables. No GLB, mesh or third-party source is embedded.

* Buy the rod at the fisher, or a watering can, fertilizer and plant cure at the farmer. Equipping one stows the previous field tool in the bag using the existing inventory transaction. All four use the same authored equipment slot. Bag capacity and weight checks still apply. Restored loadouts reject simultaneous use of that slot. Without the optional overlay, older mounts keep their existing generic equipment behavior.
* Both playable mannequins use the Lyra profile selected by their source garment records. The same-name joint on the final animated skeleton supplies the hand transform. The rendered can, small fertilizer sack and green cure vial use the equipped models. Two of these differ from their inventory previews. The rod uses its mounted static inventory mesh for display. Its equipment record references a separate skeletal asset. The current renderer does not simulate rod bending. GASP and FPS attachment data are checked and retained, but no separate first-person arms rig is introduced.
* Buy raw fish from the fisher, use a cooking station, wait five simulation seconds, then consume the cooked fish. Buy one wooden log from the woodcutter and a second from general goods. Each vendor stocks one. A workbench turns both logs into four planks after five seconds.
* This covers trade, tool handling, food processing and lumber conversion. The vendor table does not supply a catch or planting simulation. The supplied farming hooks lack plant records, the rod input events lack a fish roster and catch implementation, and the indexed TreeCutting directory has one material function. The 44–46 aspirational descriptions remain partial. No new field resource is granted for an unimplemented interaction.

Run with the local Hyper archive in place. Use `--write` once to generate the two receipts before verification. The actor test accepts `FOREPLAY_HYPER_ROOT` for a source-backed motion archive. A fully mounted motion cache is sufficient when available.

```sh
python3 -B scripts/ue_hyper_field_tools.py --verify
cargo test --offline --release --locked -j2 -p foreplay-player --lib -- --include-ignored hyper_play::field_tools
cargo test --offline --release --locked -j2 -p foreplay-player --bin foreplay-player -- --include-ignored hyper_actor::field_tools
```

The station-level test positions the player at authored objects to isolate interactions. The separate [guided routes](../../../crates/foreplay-player/src/hyper_play/navigation/field.rs) walk between sites using the normal 120 Hz player commands, including prompt selection and menus. Neither route grants items or transfers levels. Both start in Showcase at `LI_Vendors`, collect the 3,000-coin pickup, verify every debit and stock change, and replay from a fresh campaign. Each replay checks the campaign digest at every checkpoint and after loading a real save.

* `field_tour` has 14 checkpoints. It equips all four tools in sequence, ignites the stocked campfire using one log, cooks the meal, extinguishes the fire and processes the purchased lumber after eating. The test saves with exactly 300 of the 600 cooking ticks remaining and checks for early payment.
* `outfitter_tour` has eight checkpoints. It buys and wears the weight pack and hat from the tanner and a silver ring and necklace from the jeweler. With the mounted merchant rates, the player also collects the 2,000-coin purse at 1873/108 and spends 4,265. The route saves with all four worn, returns to the starting area and checks the balance of 735 and 100 extra units of carrying capacity.

### Wearable equipment

The [accessory verifier](../../../scripts/ue_hyper_accessories.py) joins the item and equipment records, current vendor offers, Lyra attachment assets and the mannequin skeleton sockets to the existing private mesh cache. All 37 wearable records are accounted for. The wardrobe supplies 30 modular clothing variants. The [seven remaining entries](accessories.json) use six rigid meshes at four sockets. Both packs share a mesh, the hat occupies the existing head group, and the two necklaces and two rings each have one shared slot per jewelry type. The back model is hidden when the jetpack occupies its mount. These are third-person attachments.

The two persistent inventory grants add either 100 weight units or ten slots. Equipment changes validate the complete resulting inventory, including returned gear, before committing. Overloaded swaps and removals leave the hero unchanged. The saved limits must match the equipped pack and progression. Old saves containing a pack without the corresponding capacity or conflicting slot assignments may be rejected. No nested pack inventory or general implementation of all item attributes is claimed.

Generate the optional private `accessories.json` and public receipt once with `python3 -B scripts/ue_hyper_accessories.py --write` after preparing the wardrobe, interactions and scene meshes. For complete checks, prepare both private equipment overlays. The actor test samples 61 steps per mannequin for the four tools and seven accessories, checking joint-relative distances and transform orientation. This is independent of visual review of the final image.

```sh
python3 -B scripts/ue_hyper_accessories.py --verify
cargo test --release --locked --offline -j2 -p foreplay-player --lib -- --include-ignored --nocapture hyper_play::accessories:: hyper_play::navigation::field:: hyper_play::field_tools:: hyper_play::snapshot::
cargo test --release --locked --offline -j2 -p foreplay-player --bin foreplay-player -- --include-ignored hyper_actor::field_tools
```

### Inherited resource pickups

The [resource reader](../../../scripts/ue_hyper_gathering.py) follows the pickup class hierarchy to the inventory item, component and respawn policy. These nine actors had no per-instance item assignment. The [receipt](gathering.json) records the optional private overlay. Keep `gathering.json` beside `pickup-cycle.json`. A mount without the new overlay keeps its previous set of interactions.

* Six loose sticks and two stones in the save exhibit are tagged as PCG-generated actors. The inherited physics pickup overrides respawning to false. The mounted game uses those eight positions and transforms, with one successful grant per actor. No new scatter distribution was inferred from the placements.
* The guide's mushroom inherits a different component path. After collection, the moderate policy returns the mushroom after 120 seconds within a ten-metre radius. Foreplay chooses a deterministic supported site with its existing bounded collision probes, then falls back to the original position. The 15,732-tick test collects it, exercises the mounted consumable's timed effect, restores during the wait and after its return, and walks to the second pickup. Shared-room grants stay one-shot. Storage and construction indices stay ahead of the appended resource list during placement and reclaim.
* The 3,561-tick `hyper_play::navigation::gathering_tour` starts at Showcase arrival 8875. Collect two sticks and two stones, travel via the Item Management map waypoint, collect one fibre and craft a campfire in the player's five-second queue. The test verifies both ingredient balances and command replay. Arrival 1708 gives access to the guide mushroom. Existing meshes hide on collection, and the renewed actor follows the same offset as the interaction.
* This work covers placed resources and one verified return policy. It supplies no fishing simulation, planted crop growth, tree cutting or tree regrowth. The plant table remains empty. The archive has no fish table.

```sh
python3 -B scripts/ue_hyper_gathering.py --write
python3 -B scripts/ue_hyper_gathering.py --verify
FOREPLAY_HYPER_ARCHIVE="$PWD/port_mounts/port-archives/hyper-gamedev-suite" \
  cargo test --offline --locked --release -j2 -p foreplay-player --lib -- \
  --include-ignored hyper_play::navigation::gather:: hyper_play::pickup_cycle:: hyper_play::construction::
```

## Environment placement and PCG

[The graph audit](groundcover.json) checks the island's saved output against the authored `PCG_GDS_IslandGroundcover` graph, package 9466. The showcase PCG volume references a generated, on-demand component with seed 831. Its 14 instanced mesh batches contain 291 coastal and 1,360 inland instances. The volume and all 11 distinct mesh references remain in the existing scene. Every saved root agrees with its height band, selector and exclusion test.

* The active groundcover branch requests 6,000 candidate samples per square kilometre before filtering. Its minimum height is 0.85 m. The selectors split at 3.6 m. The alternate large-rock branch specifies 1,600 samples per square kilometre and a 1.4 m minimum. These are graph inputs. The two branches do not sum to an observed scene density.
* The tagged exhibit selector matches 55 rotated editor boxes. The reader composes the placement chain, keeps metre-scale oriented footprints and adds the six-metre margin from the bounds modifier. No corresponding studio clearance-spline tag appears in the mounted Core showcase. The existing spline renderer still handles 57 route and four bridge actors.
* Golden uses the soft species' relative weights for supplemental near-camera plants on this map. Trees and rocks retain their saved placements. The fine grass below those plants is original rendering detail. One root per 3×3 candidate block can persist into a sparse band, fading out at staggered distances up to 47 m. This preserves the existing instance buffer. The field and construction clearings still apply. Moan and older archives without the optional recipe retain their previous paths.
* The local reader verifies a specific saved graph. It does not regenerate UE PCG, infer new gameplay regions or change world collision. The two `RegionManager` examples (5723 and 5724) are textures with no resolved reverse imports in this index. No `Area.` strings occurred in the mounted map records.
* The mesh swap library and abstract swapper/proxy have a real dependency from `BP_Respawn_Placeholder_Base`. Its default static-mesh toggle is true. The pickup component's spawn input is connected to a function parameter, however. In `AC_Respawn_Actor_Base`, the call at export 76 reads the component flag at 168. The abstract component declares that flag, the recorded pin defaults to false, and no component property setting it true was found. The local resource loop therefore keeps its existing actor respawn behavior. This check does not rule out runtime writes by extensions.

To create the optional local recipe, use `python3 -B scripts/ue_hyper_groundcover.py --write`. To check an existing recipe, run the same command without `--write`. The script verifies the local property digest and scene associations and reads SQLite in immutable read-only mode. It writes only the small numerical profile under the private mount and an aggregate receipt. To exercise the mounted flora checks, use

```sh
cargo test --release --offline --locked -j2 -p foreplay-player --bin foreplay-player -- \
  hyper_draw::flora --include-ignored --test-threads=1 --nocapture
```

## Guide chest and Starwheel practice

LI_Guide actor 91 keeps component 13's inherited settings from package 1790. The project marks this chest eligible for a minigame. In `AC_Lock::Try Unlock`, export 206 tests that eligibility. Export 131's inventory result then controls branch 200. Only the successful side can reach the client minigame call at 139. The [guide check](guide-controls.json) resolves no matching inventory row for the requested tag and no matching loot row for the parent chest. These findings explain the mounted denial even though the project includes the minigame class. **F** still checks the seal. **R** previews the supplied animation independently.

In **Wayfarer only**, walk up to the sealed chest and press **Shift+F** to practice the Starwheel. Turn the ivory pointer with **A/D** or the left and right arrows. Hold **Space** while aligned, or tap **Enter** to toggle charging. The turquoise arc gains charge, the gold shoulder loses it gradually and a wider miss builds heat. A full heat meter forces a one-second recovery. **Backspace** exits at any time. A save made during practice retains the current star, pointer, charge, heat and cooldown.

The [timing reader](../../../scripts/ue_hyper_starwheel.py) verifies the original character gate, the three input roles and the connection from data asset 1932 to the minigame class in 1929. It checks the generation and stop functions in 1928, four difficulty rows, and the turn, engage, release and recovery rates. The [optional local recipe](starwheel.json) drives an original four-round astronomical exercise. The sequence, visuals, keyboard mapping, normalized arc widths and charge model are Foreplay choices. No inventory access, XP grant, chest mutation or minigame bypass is attached to practice. The camera gallery uses the same recorded 120 Hz commands as normal play.

To create the local training recipe, use `python3 -B scripts/ue_hyper_starwheel.py --write`. To verify, omit `--write`. With the same archive environment used for the trail ride, run

```sh
cargo test --release --offline --locked -j2 -p foreplay-player --lib -- \
  starwheel sealed_chest --include-ignored --test-threads=1 --nocapture
cargo run --release --offline --locked -j2 -p foreplay-player --bin foreplay-player -- \
  --hyper showcase --wayfarer --starwheel --style golden --gallery /tmp/wayfarer-wheel
```

The 1,914-tick walk starts outside the exhibit. It deliberately misses, cools, cancels, restarts, completes all four rounds and verifies the original chest still denies the interaction. Save and replay checks include six stops. The separate 7,541-tick guide walk retains its existing sealed-chest assertion.

## Island routes and district cues

The [mounted route reader](../../../crates/foreplay-player/src/hyper/session/regions.rs) follows `BP_Spline_Base` and its island route and bridge children. It resolves each component's actual placement and reconstructs the Hermite centreline in metres. The actor's generated section list gives the path order. Iterating exports by identifier introduced gaps as large as 337 m. Adjacent ordered caps overlap by roughly 10 cm. The reader joins those seams at the midpoint and rejects discontinuities above 20 cm. Source mesh bounds determine the path's horizontal envelope. A height test keeps the cues off elevated or submerged players.

The 1,127 components form 57 roads or paths and four bridges, including four closed road loops. The sampled centrelines span approximately 5,113 m. Press **M** to open the chart and **R** to show or hide the routes from `Campaign::island_routes`. On a path, `Campaign::region` reports distance in the current viewing direction and the relative bearing to a point up to eight metres ahead. The controller reuses `foreplay_core::city_lanes` for distance and directional sampling. These are visual navigation cues. They do not create path connections where two splines cross, alter collisions or move the player.

**Districts are an original Foreplay interpretation.** The tag registry contains 29 explicit `Area.*` entries. The property stream did not tie region volumes to the 13 showcase travel markers. The reader normalizes the marker labels and checks the resulting names against that registry. All 13 resolve to distinct descendants of `Area.GameDevelopmentSuite`. The current district follows the nearest horizontal marker inside the authored chart bounds. A competing marker must be more than five metres closer to change districts during movement. Fast travel resolves afresh. `Campaign::region_transition` exposes one tick of exit and entry indices. Loading a save reclassifies the current location. No region history, extra identity, quest state or route data is stored in the save.

With `FOREPLAY_HYPER_ARCHIVE` pointing at the mounted archive, verify using

```sh
cargo test --release --offline --locked -j2 -p foreplay-player --lib -- \
  hyper::session::regions hyper::travel --include-ignored --test-threads=1 --nocapture
```

The checks cover 549 positions with forward and reverse projections, far-above-road rejection, all 13 fast-travel arrivals, hysteresis, chart exits and a deliberately malformed section list. A 200-tick walk uses normal movement and camera commands guided by the next route point, then replays the recorded commands and verifies the gameplay digest.

## Tide Gates · Wayfarer mesh promotion

This exercise uses the ownership and visibility roles of `Try Swap Mesh To Actor` and `Update ISM Index Transform` from `AC_CH_MeshToActorSwapper_Abstract` and `BP_ISM_Proxy_Manager_Abstract`. The actor dependency and unresolved activation on pickups are described above. The sluice design, locations, timing, interaction and rules are original to Foreplay. They are available only in the local Wayfarer profile and grant no items or XP.

Start **Wayfarer** at **Object Pooler** (LI_Pooling, 5561) and face either star-marked shutter from within 2.35 m. Press the interaction key (**F** by default) to raise it. Walk through or wait under the lintel. Each lift takes 1.2 seconds. The gate stays up for 2.5 seconds after the player clears the threshold. Re-entering during closure reverses it. Both gates share one moving actor, so the other waits until the first has settled. The authored pool pads remain independent.

The [simulation](../../../crates/foreplay-player/src/hyper/session/gates.rs) uses a [lease per promotion](../../../crates/foreplay-core/src/mesh_actor_swap.rs). Each original shutter is a static retained instance. The [renderer](../../../crates/foreplay-player/src/hyper_geometry/gates.rs) hides that slot while drawing the actor with the same mesh and materials. Local collision bounds track the moving shutter, stationary pillars and lintel. Direct saves capture the logical slot and elapsed tick. Restoring mid-lift obtains a new lease so an old handle cannot retire a replacement actor.

With `FOREPLAY_HYPER_ARCHIVE` set to the local mount, use

```sh
cargo test --release --offline --locked -j2 -p foreplay-player --lib --bin foreplay-player -- gates_ --include-ignored --test-threads=1 --nocapture
foreplay-player --hyper showcase --wayfarer --gates --style golden --gallery /tmp/wayfarer-tide-gates
```

The guided walk uses 3,650 movement, camera and action ticks. It tests closed collision, opening, holding for an occupant, passage, release and activation of the other gate. Seven intermediate and final stops exercise save and reload. Separate checks cover invalid and stale handles, capacity, rejected spawns, focus and mid-closing reversal.

An isolated 256 × 256 GPU readback verifies the closed image is identical after promotion at rest and after the final release. The lift changed 20,043 pixels on the test adapter and cleared the centre pixel. Exactly one frame and one shutter reached the visible draw list in each state. The changed-pixel count is a local measurement, not a portable image hash.
