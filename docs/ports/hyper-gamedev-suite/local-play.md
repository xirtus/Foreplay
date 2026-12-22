# Two-player local rooms

In the first Fernbank player window, select **Play → Host Game** and confirm **Open room**. Note the room number above the scene. In the second window on the same computer and map, choose **Play → Browse Games**. Click the matching row, or select it with Up/Down and press Enter. A guest needs clear ground beside the host. Move onto open level ground if the guest cannot spawn. Return to the main menu to leave. Escape or right-click cancels the picker.

Each room accepts a host and one guest. Both run their own campaigns and render the other player with the mounted actor, movement pose, equipment and shadow. The first player to claim an available pickup or world XP node gets its payout. The host checks the nearest object within three metres of the guest's reported position. The guest's normal interaction payout is suppressed. The host replies with the decision for the outstanding request and keeps repeating it. The guest applies the award before marking other consumed objects. A guest's previously taken items remain taken locally. Inventories, crafting, construction and settings stay local. The host sends the active and completed quest journal to the guest.

## Shared quest progress

The host broadcasts quest stages, objective counts and completion state to the guest. This includes late joins. The guest may start or abandon eligible quests from the journal and contribute mounted objective contacts, discovery overlaps and pickups. The host validates contacts and scene identities, advances the shared journal, and records accepted changes for replay. A guest pickup still goes to the guest. Native stage rewards are issued through the host campaign. Joining never grants either player an earlier stage reward. Leaving restores the guest’s offline journal.

The mounted two-seat test opens separate loopback sockets. The host starts the cave chain and reaches stage 3. A late guest receives stage 3 and crosses the cave exit. Both journals advance to stage 4, the host keeps one emblem and receives exactly 100 XP, and the guest receives neither retroactive item nor XP. The guest leaves and joins again at stage 4. Both campaign journals replay to their original gameplay fingerprints.

Guest deliveries, crafting, traversal, and narrative choices still need full shared event handling. The source graphs describe instigator-based reward callbacks, and the original two-player capture is needed to settle how each recipient is rewarded and how saved quest fields apply on reconnect. [Source graph audit](shared-quest-source.md) · [Reference capture cases](original-reference.md)

## Shared controls

Switches, lamps, fires, moving doors and the mounted event relay time requests use one host circuit. On joining, the guest adopts the host's current circuit before checking collision at the spawn point. An unsuccessful spawn restores the previous circuit and collision. A successful join replaces that portion of the guest world, which remains usable on disconnect. The guest may operate ordinary controls when they win the local three-metre interaction test. The host checks the same object, distance and observed state before toggling once. The ordinary switch path rejects stale requests, quest routes and keyed controls. Eligible quest fixtures use the shared quest path and can operate their authored latch when an objective advances.

The host transforms each participant's feet into the authored trigger volumes. A shared pressure plate stays occupied until both leave. A guest's departure removes that guest from the next host step. Clients advance door motion between snapshots and resynchronize against the host. Very fast crossings between movement updates can be missed. The time relay carries its authored request. Window-local presentation clocks, independently placed structures and narrative progress may still differ.

The campaign [checkpoint](checkpoints.md) stores the resulting player and object state. A separate bounded replay records the guest spawn, awarded or consumed pickup IDs, pressure occupancy, accepted controls and changed circuit images. Use separate save slots or profiles where available. Replaying two independent saves does not reconcile divergent branches. A disconnect after host consumption but before the guest receives the grant can lose the payout. There is no distributed transaction or cross-session retry.

## Nearby targets and room messages

When several interactions overlap, scroll up or down while walking to cycle the available contacts. IM_Interaction maps these directions to IA_Cycle_Forward and IA_Cycle_Backward. AC_CH_Interact_Base supplies the 300 cm range. Foreplay starts at the nearest object and cycles in scene order. An explicit selection lasts until it goes out of reach or is consumed. Menus retain their own navigation. Guests use nearest contact because the host independently checks the closest eligible claim.

In a connected two-player room, press Enter to start a message or Slash for commands. Tab completes a command prefix. Enter submits and returns to gameplay, Esc discards the draft. Use `/mute` and `/unmute` for the other window, `/clear` for local history and `/whisper message` or `/w message` to mark a private line. Both channels have the same single recipient in this implementation. The IM_Chat mappings, AC_PC_Chat five-second hide timer and the General and Private modes come from the mounted project. Commands and presentation are a Foreplay adaptation. Text routing is limited to the connected pair. Use `/guild` to see the separate local guild commands. See [room capabilities](session.md) for the provider boundary.

Each direction has one pending line, resent until acknowledged in a movement packet. A ten-byte header carries the acknowledgement, sequence, private flag and byte count. UTF-8 text is limited to 160 bytes, with controls, line separators and directional overrides rejected. Peers accept one new line per 350 ms. Each window retains at most 12 lines in memory for this connection. Muted messages are acknowledged without being shown. Closing a connection drops the conversation. Messages never enter campaign saves or replay logs.

## Transport

- Solo creates no socket. Host opens one UDP socket on 127.0.0.1 in ports 42370–42373. Browse sends probes only to those four loopback ports every half second. The guest uses a loopback ephemeral port. The HYP5 picker requires matching map IDs and a 64-bit compatibility fingerprint of the mounted game inputs. Use matching versions and the same mounted project in both windows.
- Only the exact local IPv4 address is accepted. Room and guest tokens, source port, map, packet length, role, serial, finite bounded transforms and generations are checked. Tokens distinguish sessions. Other local processes are not a trusted security boundary. No internet discovery, authentication service or external traffic is required.
- An appearance selector identifies one of 486 combinations of two fixed local bodies and five ternary finish choices. The receiver rejects other values before loading any resources. It never accepts external mesh identifiers, paths or item grants from this selector.
- Each peer sends movement snapshots at most approximately 30 Hz. The campaign uses 120 Hz simulation ticks. Foreplay's compact replay frame and 16-frame interpolation history smooth five ticks of display delay. A large jump or a tick reset clears interpolation. Animation interpolation never authorizes an interaction.
- The HYP5 header is 44 bytes. Each host movement or welcome payload includes one time-selector byte and two bytes per mounted fixture. The 62-slot showcase uses 125 circuit bytes. Each word holds ten bits of animation time, active and lock flags, and a four-bit selector for an authored colour. Host images are bounded at 256 fixtures and eight pressure volumes. A guest cannot submit a circuit image. Quest images are limited to 4,096 bytes and are carried only in host movement and welcome packets.
- One pickup or switch claim may be outstanding. A sorted snapshot holds at most 1,024 consumed node IDs. Up to 32 datagrams are processed per display update. Five seconds without valid updates releases the room slot. The host is authoritative over the pickup decision and accepts guest-reported movement. This is a local cooperative mode with independent simulations.

Grounded [gestures](motion-mount.md#player-actions-and-traversal) travel as four closed mode codes (16, 32, 48, 64) in the existing movement packet. Values 0–8 retain their original meaning. The receiver checks the full byte before selecting a local clip. Only an action change triggers playback. Each peer uses its own presentation clock, so elapsed motion and idle turns may differ. No gesture affects pickup authority or saved game state.

## Verification

From the workspace, run the first command without project data. The second requires the private Hyper mount, its 31-role character cache and both [wardrobe profiles](motion-mount.md#wearable-leader-pose-equipment). Set `UE_ROOT` to the locally licensed Hyper project to include the remote avatar GPU readback. If the variable `FOREPLAY_HYPER_ROOT` is absent, the campaign test skips only that GPU check.

```sh
cargo test --offline --locked --release -p foreplay-player --bin foreplay-player hyper_link::
FOREPLAY_HYPER_ROOT="$UE_ROOT" cargo test --offline --locked --release -p foreplay-player --bin foreplay-player -- hyper_link:: --include-ignored --nocapture --test-threads 1
```

The integration test starts a second process, uses the host confirmation and browser selection handlers, joins at an actual scene item, verifies there is no immediate guest payout, moves the guest, disconnects and loads independent temporary saves. In the local Apple M5 run the guest had one unit and the host zero. Both consumed the same node. The test checks direct restoration and independently replays both command streams to the original digest. The guest submitted the host's depth and color passes. Its 384 × 512 peer-only image had 18,992 nonblack pixels with the second body in the final finish. This establishes visible avatar output and replay of recorded events, without claiming whole-game lockstep.

A second mounted test starts the host after control 60 in LI_Interaction has inverted lamps 104–106. A separate guest process observes those values on joining, operates 55 to open gate 66, then steps on 61 to switch lamp 82. Both processes check collision at 1,089 locations within two metres on either side of the gate pivot, using a 0.36 m capsule radius. On this mount both observed 53 previously blocked locations become passable. The guest disconnects on the plate and then closes its own gate offline. The host sees the plate release and retains its open gate. Each process checks its own direct save and independent replay. The trial uses recorded collision-checked spawn requests between stations to isolate networking from navigation.

## Survey markers and gallery controls

In the supplied project, start at LI_Ping (5650). Tap **Z** while aiming at a wall or the moving exhibit. To choose a category, hold **Z** for 0.20 seconds, move the mouse toward one of the five labels and release. Releasing in the center cancels. Swimming retains its own rise control. A hit appears in world space and on the chart for five seconds of campaign time. One marker per sender is retained. Misses never create floating coordinates in the sky.

The offline compiler verifies the IM_Ping triggers, the two AC_PC_PingSystem active-camera trace calls, the timing, DT_RadialMenuPings row order and the open-spline selection. The moving exhibit references 15 local Hermite keys on the placed spline at 5650/29. Campaign ticks evaluate the sine-driven open path with a 32-sample arc table per span. The render transform, moving collision hull and attachment position use the same translation. Fixed points use the campaign obstacle and heightfield query with a 10 cm step and six subdivisions at contact. This approximates the original visibility trace. The moving attachment tests its authored one-metre sphere. The 1 m camera start and 1,000 m range come from the source graph.

In a local pair the other window receives a teal marker. An optional 56-byte HPM1 datagram travels over the existing loopback socket, with three attempts spaced 66 ms apart. It checks both connection IDs, sender port, map, game, increasing per-peer sequence, finite world bounds, category, range and age. It carries no commands, asset references, text or rewards, and cannot refresh room liveness. Existing HYP5 movement packets are unchanged. Delivery is best effort. Attached markers track the corresponding local actor, so peers at different simulation ticks can see different path phases. There is no general network actor attachment, voice line, team router or ping history. Pins expire or clear on local reset, and are absent from checkpoints.

At LI_Outliner (5634), walk close to the four handles. The child sphere overlaps on stands 34–37 toggle three individual contours and the scene-depth test. Leave the handle before approaching it again. The 40 cm base sensor radius is a host default because no radius override was serialized. The attached 0.45 scale, local offsets, color assignments, stencil order, material width and switch targets come from the project. The mounted three-color display uses matching mesh silhouettes with two-pixel contour filtering. Its HDR tints are normalized for the player display. Three alpha-tested PaperSprite instances use the same source texture, including one child of a placed sprite. Seven symbol meshes render, six animated with the source cubic height and linear yaw tracks. Of eleven placed symbol actors, one has no mesh assignment and three are outside the import allowlist. Switch and overlap bits are optional in V3 checkpoints. These local visual switches have no authority over the peer.

From the Foreplay workspace, set UE_ROOT to the mounted project and CODEC to the existing local surface codec. Generated files stay inside the private motion directory.

```sh
python3 -B scripts/ue_hyper_ping.py
python3 -B scripts/ue_hyper_outliner.py "$UE_ROOT" --codec "$CODEC"
export FOREPLAY_HYPER_ARCHIVE="$PWD/port_mounts/port-archives/hyper-gamedev-suite"
export FOREPLAY_HYPER_ROOT="$UE_ROOT"
cargo test --release --offline --locked --jobs 2 -p foreplay-player --lib -- mounted_survey_curve_and_trace mounted_outline_switches outline_trip_reloads_all_switches --include-ignored --nocapture --test-threads 1
cargo test --release --offline --locked --jobs 2 -p foreplay-player --bin foreplay-player -- hyper_link:: mounted_outliner_color_and_depth --include-ignored --nocapture --test-threads 1
```
