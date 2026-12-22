# Harbor relay multiplayer trial

[Harbor match](../../../crates/foreplay-net/src/harbor_match/mod.rs) is an original, local two-to-eight-player race between alternating beacons. The first runner to reach three beacons wins. The one-minute limit breaks ties by lowest stable player ID. Each player can move one cell per 20 Hz tick. It is a library trial with scripted clients. No external accounts, network services, sockets, UI or vendor assets are required.

## Reproduce

```sh
cargo test --release --locked --offline -p foreplay-net harbor_match::tests
cargo test --release --locked --offline -p foreplay-net --test harbor_match
```

The [public API test](../../../crates/foreplay-net/tests/harbor_match.rs) pins the result of `foreplay_net::harbor_match::benchmark()`. The run produced **116 ticks, 231 decoded client deliveries, score 3–2 and replay checksum `b1c1a8a01d87290c`**. Player 1 won. Player 2 held both guild and lobby leadership. Both clients compared each received snapshot to authoritative state. One delivery was intentionally absent during a disconnect. FNV-1a across encoded host frames gives a regression checksum, with no integrity or authentication guarantee.

For interactive use call `Host::new(capacity, seed)`, share the local `invite()`, then `join` with distinct display names. Each client sends `Action::Ready(true)`. Advance `Host::tick` once before the leader sends `Action::Start`. After the three-second countdown, send `Action::Step(-1)` or `Action::Step(1)` to move. A missing input holds position. The host consumes at most one queued command per connected actor per tick, in ascending stable ID order. Read `Client::latest()` for the most recent complete scoreboard, guild, chat and positions. Eight queued inputs fill a client ring. A lagging snapshot reader drops older state. A client can fall behind the four-message replicated chat window.

## Contract coverage

The [original scorecard](01_feature_audit.md) names seven related systems. The private package index finds 64 packages in folders named OnlineMultiplayerFramework, 46 SessionManager, 59 PlayerManager, 20 ReplicationSubSystem, 13 ChatSystem and 9 GuildManager. Folder membership indicates content organization. It cannot verify a specific RPC contract or state transition.

| ID | Exercised in Foreplay | Remaining boundary |
| --- | --- | --- |
| 69 | Invite locator, join, capacity, ready barrier and lobby leader start | No lobby browser, party queue or map travel |
| 70 | Local provider, logical leader election, resume and rejection of stale or cross-session endpoints | No Steam, EOS, voice, cloud services, external authentication or replacement server process |
| 71 | Waiting, countdown, race, pause below two online participants, completion and timeout | One mode. No region routing or live matchmaking |
| 72 | Monotonic player IDs, balanced team labels, input ownership, scores, waiting-room kick | Seat reservations last until explicit removal or session end. No account or party service |
| 73 | Bounded versioned [wire format](../../../crates/foreplay-net/src/harbor_match/wire.rs), independent platform rings, invite relay fan-out and authoritative snapshots | No socket, encryption, general component replication, prediction or lag compensation |
| 74 | Bounded UTF-8 messages stored by LobbySession, display names captured at send time | No moderation, voice, slash commands or autocomplete |
| 75 | One guild per session. Create, invite, accept, expel, transfer, leave, succession and membership retained across reconnect | No durable cross-session guild database or external identity |

## Source evidence

Source references below are relative to each inspected Fab installation. The Rust game uses original state and rules.

* Hyper's `Plugins/HyperOnlineIntegration/Source/HyperOnlineIntegration/Private/Adapters/HyperOnlineOssSessionsAdapter.cpp:1914–1966` exposes create, find, join and destroy operations. The local test uses Foreplay's existing invite directory and LobbySession rather than an external provider.
* Under the same private directory, `HostMigration/HyperOnlineHostMigrationCoordinator.cpp:477–549,562–642` reacts to ownership changes, tracks readiness and generation, then coordinates replacing a listen session and map. Here the authoritative process stays alive. A disconnected lobby leader yields to the lowest connected stable ID. Reconnecting requires the exact previous endpoint. Its replacement has fresh queues, so input pending before disconnect cannot affect the new seat. This is leadership transfer within one process.
* Lyra's `Plugins/CommonUser/Source/CommonUser/Private/CommonSessionSubsystem.cpp:509,825,1093,1264` separates hosting, search, cleanup and joining. Its `Source/LyraGame/Teams/LyraTeamCreationComponent.cpp:140–185` uses team size and ID as a tie break. The local game retains team labels and scores in reserved seats during a disconnect. Distinct local handles gate commands, but a display name or short invite does not establish a person's identity.

## Mounted Player Manager exhibit

Open `LI_OMF_Player_Manager` (5661) as a standalone map. It has three PlayerStarts and no child reference from the Core showcase. Walk onto a pad to trigger it once. Step off before using it again. The HUD shows the result, personal score, current team score and local match phase. This exercise changes the player's local campaign only. It never joins an online session or edits a network room.

[The contract reader](../../../scripts/ue_hyper_roster.py) resolves the level's 28 pads against the local Blueprint event, call and component records. Run `python3 -B scripts/ue_hyper_roster.py --write` after the property and world archives have been generated. Omit `--write` to verify the private bindings.

* `GM_PlayerManager` uses `GS_PlayerManager`. Its team component overrides the class defaults in `AC_GS_TeamManager`. Two teams exist initially, with up to four teams, six members each, automatic assignment and a maximum size difference of one. The local player starts on the first team. Adding another member and live network balancing remain outside this exhibit. With one participant, the balance-all action has no transfers to make.
* [Local roster state](../../../crates/foreplay-player/src/hyper_play/roster.rs) supports creation, joining, switching, leaving, removal, empty-team cleanup and balance controls. `AC_GS_ScoreManager` supplies personal deltas of +2, −1 and +1. The team pads add and subtract one. Waiting, start and end change local phase. They do not start a remote timer, close the application or alter real players.
* The five party placements resolve to three Blueprint classes whose overlap paths only print a disconnected notice. The port reports this condition. The player manager contains no working party acceptance flow. The separate companion table has zero rows. Its abstract manager, storage and action schemas do not establish a placed pet or recruitment contract.
* The [continuous walk](../../../crates/foreplay-player/src/hyper_play/navigation/manager.rs) uses the first PlayerStart, creates the third and fourth teams, reaches the cap, visits all four team pads and exercises balance, phase and score changes. It replays 9,353 ticks and restores five checkpoints. The contact mask prevents duplicate scoring on resumed saves. Recordings from before the roster update track their activation tick when re-exported. Run the ignored player library tests matching `roster_walk`, `mounted_manager_contacts` and `mounted_roster` with `FOREPLAY_HYPER_ARCHIVE` pointing at the local mount.

## Local room provider

Run `foreplay-harness project capabilities` or call `project.capabilities` over stdio to inspect the two-person desktop room. The query reports implementation support even when every room is busy. It opens no socket and reads no live account or room state. The Harbor benchmark above is a separate in-process experiment.

The [provider API](../../../crates/foreplay-player/src/hyper/provider.rs) groups the [desktop room](../../../crates/foreplay-player/src/hyper_link/room.rs) operations by capability. Four loopback slots allow one host and one guest per slot. Local discovery checks the campaign and map. A missing, full or expired listing cannot move the browser into the joining state. Text chat requires a connected peer. The room closes on departure.

| Service family | Native scope |
| --- | --- |
| Sessions | Host, join and leave on this computer |
| Server browser | Browse local hosts on the same map and game version |
| Remaining 14 families | Typed unsupported errors, including account identity, account presence, lobbies, matchmaking, friends, external UI, voice, achievements, stats, leaderboards, cloud storage and commerce |

The supplied `HyperOnlineIntegration.uplugin` restricts all five declared modules to Win64. The service taxonomy comes from `Public/Types/HyperOnlineTypes.h` and `Public/Interfaces/IHyperOnlineProvider.h`. The scoped operations correspond to `IHyperOnlineSessionsProvider` creation, join and destruction plus `IHyperOnlineServerBrowserProvider` discovery. External scope always returns `ProviderUnavailable`. This demonstration has no external provider, account authentication, external discovery or live server migration.

```sh
cargo test --release --offline --locked --jobs 2 -p foreplay-player --lib -- hyper::provider
cargo test --release --offline --locked --jobs 2 -p foreplay-player --bin foreplay-player -- hyper_link::room::tests --test-threads=1
```

## Mounted replication walk

The desktop player has a separate two-peer UDP demonstration on `LI_Replication` (5729). Four overlap sensors activate an animation, a latent montage, attached sound and a persistent head decoration. Walk off the last pad and back onto it to detach the cube. [The contract check](../../../scripts/ue_hyper_replication.py) validates the event bindings, cue references, head socket, relative translation of (3, 0, −5) cm, zero rotation and 0.30 uniform scale. The player uses a neutral gesture and a synthesized bell. It preserves the 5.833 s animation and 5.45 s montage windows and the single 0.258 s notification. Original media and general Blueprint execution remain outside the scope of this walk.

The [host](../../../crates/foreplay-player/src/hyper_link.rs) observes peer positions and publishes the two sets of monotonically increasing event counts. Only enabled maps use the HYP5 event flag and 32 extra bytes, with a separate room compatibility key. The receiver rejects missing counters after upgrade, regressing counters, stale serials and guest-authored event payloads. The counters recover attachment parity after lost packets. A brief contact between received poses can still be missed. Repeated audio events before the next sample can coalesce. A replacement guest starts with fresh counters while the host retains its own state. This does not transfer authority to a new server process.

Solo checkpoints retain the player's counters and contact mask. Received room presentation stays transient. The [guided walk](../../../crates/foreplay-player/src/hyper_play/navigation/replication.rs) restores at five stops over 4,370 simulation ticks. A separate test drives two localhost peers in one process through join, pad activation, departure and a fresh join. The offline audio test renders 1,748,000 stereo frames without opening a playback device.

Run from the repository root with the private local archive present. The Python command verifies an existing sidecar. Add `--write` for its initial generation.

```sh
export FOREPLAY_HYPER_ARCHIVE="$PWD/port_mounts/port-archives/hyper-gamedev-suite"
python3 -B scripts/ue_hyper_replication.py
cargo test --release --offline --locked --jobs 2 -p foreplay-player --lib -- replication_tour_restores --include-ignored
cargo test --release --offline --locked --jobs 2 -p foreplay-player --bin foreplay-player -- replica_ --include-ignored --test-threads=2
```
