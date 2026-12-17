# Domain 11 research report — Multiplayer, Sessions, Players, Chat & Guilds

**Status:** research only (2026-12-15). No code, asset, archive or other doc was changed. It applies the [schema-first porting
rubric](../schema-first-porting.md): Hyper is a behavior/data-specification source, not a Blueprint-to-Rust translation target. The supplied edition
is the read-only Fab library copy at `.../Hyper GameDev Suite - Core (GDS-C) V5-6c97ce58` (`$FAB` below); the local archive is
`port_mounts/port-archives/hyper-gamedev-suite`.

## 1. Scope and evidence

**Scorecard rows** (`docs/ports/hyper-gamedev-suite/parity.json`; all seven are `partial`, none `equivalent`):

| Row | Name | Directories counted by the scorecard | Verifier | Remaining as stated |
| --- | --- | --- | --- | --- |
| 69 | `OnlineMultiplayerFramework` | `core` 2 Blueprint packages/6 files; `feature` 47/58 | five-cubes / `network` walk | Remote online-provider flows and full session lifecycle |
| 70 | `HyperOnlineIntegration` | plugin 8 packages/300 files (274 code) | `hyper::provider::tests::exhaustive_local_capabilities` | Accounts, cloud saves, voice, external services |
| 71 | `SessionManager` | `core` 14/36; `feature` 9/10 | `hyper_link::room::tests::two_process_join_roll_leave` | Hosted discovery, service accounts, migration |
| 72 | `PlayerManager` | `core` 15/25; `feature` 29/34 | `hyper::session::tests::guest_spawn_and_contested_items_replay_in_original_order` | Roster changes, spectators, higher player counts |
| 73 | `ReplicationSubSystem` | `core` 6/6; `feature` 8/14 | `hyper_link::room::ledger::tests::a_switch_never_pays_out_or_toggles_twice` | Loss/reconciliation of other replicated state |
| 74 | `ChatSystem` | `core` 4/7; `feature` 2/2 | `hyper_link::chat::tests::commands_retransmit_throttle_and_mute` | Service integration, history, accessibility |
| 75 | `GuildManager` | `core` 3/8 | `hyper_play::guild::guild_authority_and_lifecycle` | No concrete source component, persistent provider or online reference |

**Source assets and code consulted:** `$FAB/Plugins/HyperOnlineIntegration` (five module dirs;
`Public/Types/HyperOnline{Session,Lobby,ServerBrowser,Matchmaking,Social,VoiceChat,Types}.h`,
`Public/Interfaces/IHyperOnline{Provider,Sessions,Lobbies,Matchmaking,ServerBrowser}Provider.h`,
`Private/HostMigration/HyperOnlineHostMigrationCoordinator.cpp`, `HyperOnlineIntegration.uplugin`), and
`$FAB/Content/Hyper/{OnlineMultiplayerFramework,SessionManager,PlayerManager,ReplicationSubSystem,ChatSystem,GuildManager}` plus
`Content/Hyper/Core/<same names>`.
**Archive and receipts:** `reference/index.sqlite` (file ids 146–283, 533–540, 760–810, 849–854, 884–908, 5563–5581, 5725–5738),
`properties/properties.jsonl.gz` (decoded defaults), `properties/tables.json.gz` (`DT_Playable_Maps`: 2 rows), `roster.json`, `replication.json`,
`social.json`, `identity.json`, `deep_uasset_scrape.json` (191 assets in these folders: parents, function names, identifiers, strings, tags). Cookers:
`scripts/ue_hyper_{roster,replication,social,modes,ping}.py`. Docs: `01_feature_audit.md` §4 Domain 11 (lines 203–210), `session.md`, `role-audit.md`,
`oracle-evidence.md`, `HYPER_SPEC.md` (empty).

**Evidence limitations, stated up front:** (a) the public scrape records parents, function/member names, strings, tags and property defaults, **not
Blueprint node graphs**, so operation order for team balancing, chat rate limits, party flow and guild rank-up gates is not decoded — names are
interfaces/hints, not execution specs; (b) **no Windows oracle run is captured** (`oracle-evidence.md`), so no Domain 11 behavior has independent UE
runtime evidence; (c) `HyperOnlineIntegration`'s five modules are all `PlatformAllowList: ["Win64"]`, and the Rust port has no working external
provider; (d) there are no Domain 11 DataTables — defaults live in Blueprint/DataAsset property records, and the 11 game-mode DataAssets' 112
`F_Game_Setting` entries (`role-audit.md` row 79) are not yet normalized into a public schema; (e) `01_feature_audit.md` overstates a few items
(§2.7), and this report prefers package evidence.

## 2. How the Hyper systems work

### 2.1 `HyperOnlineIntegration` (row 70): provider-neutral services, not game rules

An interface/type layer over UE online subsystems (Steam, EOS, Null). `EHyperOnlineCapability` has 16 values: Authentication, Users, Friends,
Presence, AccountLinking, Lobbies, Sessions, Matchmaking, ServerBrowser, ExternalUI, Achievements, VoiceChat, Stats, Leaderboards, CloudStorage,
Commerce. `IHyperOnlineProvider` has one getter per family; sessions (Create/Find/UpdateAdvertising/Join/Destroy/GetActiveSessions/invite), lobbies
(Create/Find/Join/Leave/Update + `LobbyEvent` stream), matchmaking, server-browser, social, voice, cloud, commerce and auth all use the same async
`IHyperOnlineOperation` + typed `FHyperOnlineResult` pattern. Key schemas (`HyperOnlineSessionTypes.h` and siblings):

- Session create options: `SessionName="GameSession"`, `MaxPlayers=4`, `PrivateSlots=0`, `bLocalNetwork=false`, `bAdvertise=true`,
  `bAllowInvites=true`, `bAllowJoinInProgress=true`, `JoinPolicy=Public`, `bAntiCheatProtected=false`. Kinds: ListenServer, DedicatedServer.
- Host migration: mode `Disabled` or `RehostSameMap` (whose comment says "Runtime world state starts fresh"); states
  Inactive/Ready/Electing/Rehosting/Reconnecting/Succeeded/Failed. The coordinator (`HyperOnlineHostMigrationCoordinator.cpp:477–549,562–642`) reacts
  to lobby ownership, readiness and generation, then replaces the listen session/map — it does not preserve world state.
- Server browser query: Source (Public/LocalNetwork/Friends/Favorites/History), MaxResults=100, Population (Any/HasPlayers/Empty),
  `bNotFullOnly=true`, `bSecureOnly=false`, `bExcludePasswordProtected=false`, Sort (LowestLatency/MostPopulated/Name/ProviderOrder). Matchmaking:
  Method (SessionDiscovery/ProviderManaged), Selection (LowestLatency/MostPopulated/MostOpenSlots/ProviderOrder), MaxJoinAttempts=5, Fallback
  (None/HostListenServer), `bTravelOnJoin=true`.
- Lobby settings: MaxMembers=4, JoinPolicy, Joinable; search MaxResults=50, MinimumAvailableSlots=1; events Updated, MemberJoined/Left/Updated,
  OwnerChanged (host migration), Kicked, Disconnected, Closed. Voice: modes Disabled/PushToTalk/OpenMic, audiences
  Global/Proximity/Team/Party/TeamAndProximity, contexts Automatic/Lobby/Gameplay.

`HyperOnlineOssSessionsAdapter.cpp:1914–1966` exposes create/find/join/destroy. This is all an **abstract integration contract**; the edition has no
game-side evidence that a specific Steam/EOS session was created, so Track H can only specify the contract and local-provider behavior.

### 2.2 `OnlineMultiplayerFramework` (row 69): lobby/example content and browsing glue

Core `OnlineMultiplayerFramework` is only six data/interface packages: `BFL_OMF_Session_Management` (Convert Region String To Enum; Get Game Float
Values From Setting Name; Get Game Type Default Game Settings; Get OMF Key; Get Settings from Dummy Settings based on Category),
`BPI_GameInstance_MainMenu`, `E_Difficulty`, `E_OMF_Keys` (14 keys incl. Type, Games Count, Lan Match, No Lobby Game, Endless Playlist Mode, Voice
Chat, Session Name, Password, Region, playlist/game index, Host, In Game, Current Players), `E_ServerBrowsing_SortType` (Session Name, Gamemode, Ping,
Players, Status) and `F_Server_Details` (Session, Index, SessionName, MapName, GameType, IsPrivate, CanBeJoined, InGame, CurrentPlayers, MaxPlayers,
Ping). The 58 feature files are example game/lobby maps, WBP host/playlist/server-browser/team screens and
`OnlineIntegration/AC_PC_HOI_{Voice,PlayerProgression,Commerce}` glue. `GameType.*` has 11 tags; 74 `GameSettings.*` tags exist overall. Maps include
`LI_OMF_Game`, `Map_OMF_Lobby_HOI`, `LI_Network`, `LI_OnlineIntegration`; `DT_Playable_Maps` has two rows (`HyperDevEdition_CoreIslands`, `OMF_Game`).
No lobby/session policy is implemented here beyond references to the manager components.

### 2.3 `SessionManager` (row 71): playlist/session state machine

Schemas: `F_Session_Settings` — SessionName, Amountofplayers, AllowInvites, AllowJoininProgress, AllowVoicechat, Region (`E_Region`: No
Selection/Asia/North America/South America/Africa/Europe/Australia), Password, LanMatch, NoLobbygame, Endlessplaylistmode (10 session tags exist);
`F_Combined_Session_Info` — ID, Name, SessionType, SessionSettings, Playlists, CurrentPlaylistIndex, CurrentGameIndex; `F_Playlist` — PlaylistName,
PlaylistIndex, Games[]; `F_GameConfig` — ID, Name, Type (`GameType.*`), Map (DataTableRowHandle to `DT_Playable_Maps`), Settings[]; `F_Game_Setting` —
SettingTag, E_GameSetting_Type (String/Float/Bool), String/Number/Bool value, IsEditable, IsVisible, RangeMin/Max, Increment, Prefix, Suffix;
`F_Host_Settings_Visibilities` — per-toggle host visibility flags. Enums: `E_SessionState` = Waiting For Start, Active, Paused, Round Ended, Finished;
`E_Session_Type` = Lobby, Game; `E_Host_Type` = Playlist, SingleGame. 11 game-mode DataAssets (8 Arena + 3 OpenWorld; `GameType` tags Battle Royale,
Capture The Flag, Co-op, Domination, Extraction, Free For All, MMO, Search And Destroy, Survival, Team Deathmatch, Zombies) carry 112 settings entries
— Waiting For Start Time, Game Duration, Points Required To Win, spawn/death handling, bomb/zone timings, kill/assist/death scores, round-based and
team counts.
Defaults (`AC_GS_SessionManager_Base`): Waiting For Start Time=10 s, Session Time=60 s, Delay After Match Finished To Go To Next Game=0.2 s, Session
Time Tick=0.1 s, Default Single Game `GameType.Survival`, Session Settings "My Session"/10 players/invites/join-in-progress/voice on, Host Type
SingleGame, all 11 `GameTypes`. `BP_Save_Session_Configuration` defaults to a playlist containing `Arena_01` as `GameType.Team Deathmatch` and "My
Session"/10 players.
Commands (function names): Host Game/Host Lobby/Host Lobby Or Game (and per-playlist variants), Start Session, Start Waiting For Start Timer,
Pause/Resume/Restart/End Session, Travel To Map, Try Transition To Next Game, Request Game Settings, Save Session Config, Host Prepared Game. Events:
Session State Changed, Session Switched, Transition To Next Game, with `OnRep_Session State`. `AC_PC_Session` adds Join/Leave Session, Try Find
Sessions, Update Session Config, Client Travel To Map and join/find/login failure events. Exact transition guards, playlist wraparound and timer
ownership are not decoded.

### 2.4 `PlayerManager` (row 72): roster, teams and scores

Schemas: `F_Team_Info` (TeamName, GUID, TagName GameplayTag, Members, Description); `F_PlayerScore` (Playername, PlayerScores[] of
`F_Single_Score{ScoreTag, Value}`, GameScore); `F_Added_PlayerScore` (TargetPlayername, ScoreSource tag); `F_Disconnected_Player` (Playername,
TeamIndex); `F_Invite_Info` (TeamName, InvitedBy, Timestamp); `F_Party_Info` (PartyName, Members, InvitedPlayers); `F_Invite_Info_Array`;
`E_ScoringType` = WinBased/Aggregate; `E_PlayerKickActions` = only `Kick`; `PDA_ScoreLabelMap` maps 13 `GameSettings.Arena.*` score tags to labels.
Manager functions track connected/AFK/banned/kicked/timed-out players, host player, LeaveSession, Server_Kick/Ban Player, Freeze Pawn/All, Register
Bot, and events for joined/rejoined/dropped/AFK/timed out/banned/kicked/pawn changed/died/killed; `AC_GS_PlayerManager_Example` builds
ConnectedPlayers from an OnRep/array-diff. Team manager: create/remove/switch/assign/balance players/teams, invite/join/kick, cleanup empty teams,
cycle attacking team, team name/description, Find Teams With Alive Pawns, Find Team Index/By GUID/From Playername. `AC_GS_TeamManager` defaults Max
Teams=2, initial teams=2, Max Team Members=6, balance difference=2, allow friendly fire; the level `GS_PlayerManager` overrides teams to 4 and
difference to 1 (`roster.json`). `AC_PS_Team` stores OwnTeamIndex (default −1) with OnRep. Score manager: server add/remove score to player/team, set
team score and game score multiplier, winning team; events for player/team/winning score. Team manager listens to `Event
Triggers.Team.{Invite,Join,Accept Invite,Kick}`; a 1-second timeout timer exists.
The local player-manager level has 28 pads: 23 manager actions plus 5 party pads; `roster.json` fixes the action table and parameters (player score
+2/−1/+1, team +1/−1). The five party pads call only `PrintString("NOT CONNECTED")` (`ue_hyper_roster.py`); `Event Triggers.Party.*` has five tags but
no working placed party flow. `Event Triggers.Player Management.Kick` is the only tag bound to `AC_GS_PlayerManager`. Five `Permissions.*` tags exist
(Global.Move, Manage Information, Manage Members, Manage Requests, Open Doors) but are not bound to any Domain 11 asset in the scrape.

### 2.5 `ReplicationSubSystem` (row 73): presentation-event replication macros

Core has four macro libraries (`BML_Replication_{Actor,Component,Controller,Utility}`), abstract `AC_Replication_Abstract` and
`BP_Generic_Actor_Spawn`. The abstract component exposes about 28 functions: multicast animation/montage init and stop, play-next-section, anim rate,
attach/spawn/stop sound (2D, at location, owning client), spawn Niagara, spawn decal, server spawn/destroy actor, set audio/Niagara active on a
spawned mesh, rep-notify-driven `Spawned Actor Objects`, `Is Actor Spawned`, plus spawned/finished/interrupted/notify events.
`AC_Replication_SubSystem` adds server-to-multicast implementations for those events, spawn/list bookkeeping, and Play Rate=1.0. The `LI_Replication`
map has four overlap triggers (animation, latent montage, attached sound, spawned actor); `replication.json` stores their boxes. This is an **event
fan-out helper**, not general state replication, prediction or interest management.

### 2.6 `ChatSystem` (row 74): manager/controller components + chat UI

Core: `AC_GS_Chat_Manager_Abstract` (Server: Try Submit Chat Message; Server: Send Server Message; Server_Send Message To All Players) and
`AC_PC_Chat_Abstract` (Server: Try Submit Message; Owning Client: Show/Update Chat, Clear Chat, MutePlayer, UnmutePlayer with delegates). Concrete
`AC_GS_Chat_Manager` adds Send Message to all players/specific player/team/private message, Add Chat Message To Submitted Messages, Try Submit Chat
Message; `AC_PC_Chat` binds `IA_FocusChat`, constructs the chat panel on BeginPlay and handles Mute/Unmute/Clear. `E_ChatMode` = General, Team, Party,
Private, Guild; `E_Chat_Message_Type` = Normal, Team, Party, Whisper, System, Guild; `F_Chat_Message` = InstigatingPlayer, DateTime, Message. Seven
`Event Triggers.Chat.*` tags (Guild Message, Private Message, Set Nickname, Team Message, Clear Chat, Mute, Unmute). Concrete `AC_PC_Chat` defaults:
construct panel=true, `Use Hide Chat After Seconds=true`, `Time To Hide Chat=5.0` (abstract default 10.0). UI assets:
`WBP_Chat_Panel/WBP_Chat_Message/WBP_Chat_Canvas_Panel/WBP_Player_Name`. Inputs `IM_Chat` (FocusChat, AutoComplete) and `IM_VoiceChat` (PushToTalk)
exist under Locomotion/Input; `AC_PC_HOI_Voice` is the plugin hook. No message-length cap, throttle, history persistence, slash-command parser or
autocomplete policy is in the decoded properties/strings; those behaviors are not source-verified.

### 2.7 `GuildManager` (row 75): abstract declarations only

Schemas: `E_Guild_Ranks` = Basic, Growing, Established, Advanced, Elite, Legendary (6 tiers); `F_Guild_Instance` = Owner, Members[], JoinRequests[],
CurrentRank, MaximumAmountofMembers (zero=unlimited), GuildInventory (`BP_Inventory_Container_Abstract`), ActiveAnnoucement, Logo; `F_Guild_Member` =
LastSeen, TotalContributed; `F_Join_Request` = Playername, Level, Motivation, SendDateTime; `F_Guild_StageGate` = Rank, StageGateRequirements map
(`GameplayTag -> F_GenericValue`), StageCompletedEvent, Perks. `AC_PC_Guild_Abstract` declares eight Server_ functions (Create Guild, Remove Guild,
Send Join Request, Resolve Join Request, Change Announcement To, Transfer Ownership To, Try Rank Up) and prompt/accept/own-info events.
`BFL_GuildManager` only finds the manager component. There is **no concrete guild blueprint, placed component, DataTable or persistent provider**;
`scripts/ue_hyper_modes.py` asserts no child of `AC_PC_Guild_Abstract` and no guild actor in 71 maps, and `role-audit.md` records "Eight component
event declarations, zero function calls, no direct child or placed component". The audit's "membership persistence" claim is unsupported. Guild
inventory is referenced only by tags (`Event Triggers.Target.Guild Inventory`). The current Rust guild is an original local policy.

**Audit discrepancies found:** (a) audit lists 6 game-mode presets, source has 11; (b) audit's "kick/permissions (5 tags)" conflicts with one
`E_PlayerKickActions` value and five unbound `Permissions.*` tags; (c) audit says guild membership persistence, but no concrete component/table
exists; (d) audit puts push-to-talk voice under ChatSystem, but voice is a separate plugin/OMF hook.

## 3. Current Foreplay coverage and what remains

No `foreplay-sim` crate exists (verified in `Cargo.toml`/`crates/`); the port is source-backed presentation/integration code in
`crates/foreplay-player/src/hyper*`, and `HYPER_SPEC.md` has no sheets.

| Row | Existing implementation (do not duplicate) | Honest gap |
| --- | --- | --- |
| 69 | `hyper_play/roster.rs` local phase pads; session.md walkthroughs; `foreplay-net::harbor_match` local race benchmark | No OMF/server-browser UI, playlist/map travel, host-lobby flow, region routing or real lobby lifecycle |
| 70 | `hyper/provider.rs`: 16 families, only local Sessions (Host/Join/Leave) and ServerBrowser (Browse); `Scope::External` always `ProviderUnavailable`; 14 typed unsupported | No auth/users/friends/presence/linking/lobbies/matchmaking/external UI/achievements/voice/stats/leaderboards/cloud/commerce; no Steam/EOS |
| 71 | `hyper_link::room` two-process two-seat UDP room (4 loopback slots); `hyper/session.rs` waiting/countdown/race/end at 20 Hz; `hyper_link/ledger.rs` host-authoritative request/answer | One mode; no 11-mode data, settings, regions, pause/resume, playlist transition, map travel, 10/60 s timers, host migration, dedicated server or matchmaking |
| 72 | `hyper_play/roster.rs` 28-pad local exercise (one human, 4 teams, 6 members, scores, phase); `hyper/session.rs` stable guest IDs, spawn ordering, input ownership, contested-item order; `harbor_match` teams/scores/kick/ready barrier | No network roster change, spectators, ban/AFK/timeout policy, party service, balance algorithm fidelity, score labels, higher counts or invite/kick flows |
| 73 | HYP5 event counters for four triggers; `hyper_link/ledger.rs` idempotent grants/toggles; `hyper/session/replication.rs` two-avatar `Replica`/`ReplicaTracker`; `foreplay-net` generic `repgraph_netprediction`, `survival_server`, `CompactReplayFrame` | No general component replication, prediction/lag compensation, reliable state over loss, interest/dormancy, or source actor-spawn/sound/Niagara/decal coverage beyond two avatars |
| 74 | `hyper_link/chat.rs`: 160-byte text, 10-byte header, single-outstanding lane, 350 ms cooldown, mute, 5 s hide, 12-line history, `/whisper /mute /unmute /clear /guild`, autocomplete (`hyper/identity.rs::suggestions`); requires a connected peer | No service integration, persisted history, accessibility, team/party/guild routing, message types, source limits, or source server-chat semantics |
| 75 | `hyper_play/guild.rs`: room-local create/invite/request/accept/decline/rank/notice/transfer/leave/remove over the host-authoritative chat sequence; two seats; source declarations mirrored | No 6-tier ranks, join-request level/motivation, member contribution/last-seen, guild inventory, stage gates/perks, logo, persistence or account identity; policy is Foreplay-original |

**Existing generic primitives not wired here:** `foreplay-net::relay` (6-char invite codes, `InviteRelayDirectory`, `SpatialInterestFilter`,
visibility deltas), `foreplay-net` `LobbySession` (8 players, ActiveSkater/SpectatorGhost, 64-message chat ring, 4-state match machine),
`foreplay-net::repgraph_netprediction` (2D dormancy grid, fixed-tick rewind/reconciliation), `foreplay-net::survival_server` (2048-player
zero-allocation 1 kHz server, `PreallocatedPacketRing`), `foreplay-net::harbor_match` (in-process benchmark), `hyper_link` (room, chat, ledger, ping),
`foreplay-platform` packet rings/`HostTarget`, and `foreplay-core`'s `bevy_ecs` `SceneTree`. Caution: `foreplay-net::LobbySession` and
`hyper_link`/`hyper/session.rs` already overlap conceptually; a migration must choose one authority, not add a third.

## 4. Better ways in Rust (schema-first)

Treat the interfaces above as schemas/contracts, not classes to reproduce.

1. **Typed schemas → immutable asset handles.** Add to `foreplay-ir` (or `templates/hyper-schema/online/` for extracted game data): `OnlineCapability`
   bitset, `SessionKind/MigrationMode/SessionState/SessionType/HostType/Region`, `SessionSettings`, `GameConfig`, `Playlist`, `GameSetting` +
   `GameModeDefaults` (11 modes × 112 entries), `TeamRules`, `ScoreSourceId`, `ChatMode/MessageType/ChatMessage`, `GuildRank` (6),
   `GuildDef/GuildMember/GuildRequest`, `ReplicationEventKind`. Intern settings-tag strings to `u32` ids at load; keep tag/package provenance in the
   text asset. Load once; no per-entity dictionaries.
2. **Fine-grained ECS components.** `SessionMember {stable_id, seat, connection}`, `TeamMembership`, `TeamScores`, `PlayerScores`, `PlayerStatus
   (connected/afk/banned/timed_out/kicked)`, `ChatChannel`, `ChatMuteSet`, `GuildMembership`, `GuildState`, `ReplicatedPresentation`; session-wide
   rules (`SessionRules`, `PlaylistCursor`, `SessionClock`) are resources. No "PlayerManager actor" or "GuildManager actor".
3. **Typed events once per tick.** `SessionCommand` (Host/Join/Pause/Resume/Start/End/AdvancePlaylist/SetGameSetting), `PlayerCommand`
   (Join/Leave/AssignTeam/Balance/Kick/Ban/Score), `ChatCommand` (Send/Whisper/Mute/Clear), `GuildCommand`, `ReplicationEvent` are queued and resolved
   in one deterministic phase; presentation consumes snapshots. Replaces Event Dispatchers, `OnRep_*` and timer polls. `hyper_link/ledger.rs`'s
   request/answer is the right idempotent shape.
4. **Composition and stable identity.** A member is data plus components; team rules are a plain asset. Use monotonically assigned stable IDs (already
   in the room) and (connection token, generation) for reconnect; authority is a session rule, not an actor. No inheritance chains.
5. **Bitflags/interned ids and validation.** Capabilities, channels, mute reasons, permissions, team flags and score-source ids become bitsets/dense
   ids; reject invalid enums at schema load, not hot paths.
6. **Dirty flags and bounded codecs.** Replicate only changed components/events; keep the bounded, versioned HYP5-style codec and writer-validated
   lengths; add sequence/ack and reconnect generation. Fixed 20/60 Hz tick counters plus deterministic ordering by stable id (preserve
   `harbor_match`'s rule).
7. **Host authority, rollback-ready commands.** The host orders accepted commands; a guest predicts only local movement/presentation and reconciles
   from snapshots. Chat/roster/guild need idempotence and revisions, not prediction. Reuse `foreplay-net` input queues/`repgraph_netprediction`; do
   not write a second lockstep layer in `foreplay-player`.

**Proposed module boundaries (reuse first):** `foreplay-ir` — typed Domain 11 schemas/ids/loaders; `templates/hyper-schema/online/` — extracted text
data with provenance digests; `foreplay-sim` (new, MPL-2.0, `bevy_ecs`, no render/window/audio/platform deps) — authoritative headless session,
roster/team/score, chat and guild state, command processing, replay/snapshot serialization, using `foreplay-core`'s `SceneTree` world substrate;
`foreplay-net` — transport/protocol only, keep the invite directory, spatial interest, `CompactReplayFrame`, `repgraph_netprediction`,
`survival_server`, make `harbor_match` a regression benchmark and retire duplicate pure session state; `foreplay-player::hyper*` — current
source-backed presentation/local parity and `hyper/provider.rs` capability report, migrating one system at a time and deleting the old authority path;
`foreplay-platform` — loopback/packet rings; `foreplay-verifier` — gates.

## 5. Moonshots and wild bets (speculative; not achieved)

1. **Schema-compiled replication codecs.** Compile typed component/event schemas into delta encoders, interest filters and bounds-checked bitcodecs at
   build time. *Measure:* bits/entity/tick, encode/decode ns, allocations, codec coverage vs schema, rollback divergence. *Risks:* schema
   expressiveness, determinism across float/bit layouts, version skew and migration; must stay optional for Track H.
2. **Model-checked deterministic session/roster/guild machines.** Encode session, team, party, score and guild transitions as pure state machines and
   exhaustively explore schedules (join/leave/kick/reconnect, duplicate and reordered commands); reuse traces as replay tests. *Measure:*
   states/transitions explored, counterexamples, test runtime vs scenario coverage. *Risks:* real providers are async and external; only specified
   rules can be covered.
3. **Fleet-scale headless session service.** Run 1,000–100,000 lightweight sessions per node with SoA ECS state, per-session arenas and preallocated
   packet rings, no per-message allocation, batched scheduling. *Measure:* sessions/node at 20/60 Hz p99 tick time, memory/seat, bytes/seat,
   energy/1,000 sessions. *Risks:* actual provider/transport costs, security/moderation, and keeping one implementation.
4. **Content-addressed, append-only social state.** Store guild/chat/session snapshots as hash-linked event logs plus periodic delta snapshots
   (bounded chat rings, per-guild roots) so reconnect and history replay are cheap and verifiable. *Measure:* bytes/message/member, load/replay time
   for 10^6 events, dedupe cost, growth vs current JSON/journal. *Risks:* privacy/moderation, deletion semantics; signing and identity are external
   and cannot be claimed as provided.
5. **Zero-cost provider facade with compile-time capability routes.** Make the 16 families static traits/feature-gated routes with a loopback backend
   and optional native plugins, so an unavailable service is a typed error; each of the 14 missing families can land behind the same contract.
   *Measure:* call overhead, binary size per feature set, coverage/errors caught at compile time vs runtime. *Risks:* the Steam/EOS surfaces are large
   and platform-specific; real service behavior cannot be validated here.

*(Smaller bet)* **One typed server-browser query plan** shared by loopback, LAN and provider results with stable sort/tie-breaks; measure query time
at 10^5 listings and cross-provider equivalence. It depends on adapters that do not exist yet.

## 6. Recommended next steps

1. **Write the `HYPER_SPEC.md` sheets first**, in this order: `OnlineProvider` (row 70: 16-family capability contract, result/error taxonomy, session
   create/search options, migration modes, external-scope rule); `SessionManager` (row 71: schemas, 5 states, 11 modes, 10/60/0.2/0.1 s defaults,
   11×112 settings, playlist advance and edge cases); `PlayerManager` (row 72: 4 teams/6 members/difference 1, score sources, player status,
   disconnect/ban/kick/AFK, party gap); `ChatSystem` (row 74: channel/message types, mute/clear/hide, source vs local limits); `GuildManager` (row 75:
   six ranks, member/request fields, stage gates, no concrete source); `ReplicationSubSystem` (row 73: presentation-event commands and authority/loss
   semantics). Each sheet cites row id, package paths/ids, feature-audit section, receipt, and whether a value is a source default or local policy.
2. **Extract the missing schema before coding.** Cook the 11 game-mode DataAssets from `properties.jsonl.gz` into a normalized text schema (tag, type,
   value, editable/visible/range/increment) plus session and save defaults; verify 112 entries and defaults against archive receipts. Confirm party
   pads are disconnected, guild has no concrete component, and which `Permissions.*` tags are bound. Do not infer thresholds from function names.
3. **Build the first headless slice in `foreplay-sim`** covering the session state machine/timer, team/roster/score rules, chat channels/commands,
   guild lifecycle and idempotent command log. Use existing `hyper_play::roster`/`guild` and `hyper_link` behavior as golden cases, then make the
   simulator the single source of truth and delete the migrated `hyper_play`/`hyper_link` logic. Keep `foreplay-player` for rendering/input/audio and
   the capability query.
4. **Unify with `foreplay-net` deliberately:** use its invite directory, spatial interest, packet rings and netprediction as transport/protocol and
   retire duplicate lobby/session state rather than growing a third implementation. Preserve the current HYP5 bounded codec/version checks until a
   replacement has equivalent tests.
5. **Verification gates:** headless deterministic 20/60 Hz ticks, command replay bit-exactness, snapshot/restore equality; `foreplay-verifier`
   proptests for duplicate/lost/reordered/stale-connection score/team/guild/chat commands, team caps/balance, stable monotonic player IDs,
   mute/ban/kick immunity and guild authority/rank transitions; two-process and multi-client loopback join/leave/chat/guild/scores/reconnect tests
   (extend current room/ledger/harbor tests); headless throughput target (10,000 ticks/s is a plan target, not measured) and per-tick bytes/CPU for
   2–64 seats; source-reader/receipt scripts (`ue_hyper_{roster,replication,social,modes}.py`) and mounted walks stay green; Windows oracle
   comparisons for every behavior claimed as Track H (session timers/state transitions, team auto-assignment/balance/score, chat hide/mute/rate, party
   absence, guild declarations, voice hooks).
6. **Open questions:** exact per-setting values/inheritance for the 11 mode presets; actual gameplay effects of each session/team setting (many likely
   consumed by GameModeSystem); intended semantics of the five `Permissions.*` and three `GameSettings.Team.*` tags; whether the six guild ranks and stage gates were
   ever implemented outside this edition; how much OMF playlist/UI flow is authoritative vs example; whether a persistent guild database belongs to
   the game or only an external service; how much Track H should preserve the two-seat model versus treating it as a Convergence divergence.

**Bottom line:** the supplied content gives strong, reusable **schemas and command/event contracts** for sessions, rosters/teams/scores, chat channels
and guild declarations, plus a real 16-family provider interface. It gives little executable source for session timing, team balancing, chat policy,
parties or guilds; those are currently Foreplay-original local rules. The next move is to write the spec sheets, extract the mode/session defaults
into typed data, and stand up one deterministic headless session/roster/chat/guild service in `foreplay-sim` — not to add a third Unreal-shaped
manager layer.
