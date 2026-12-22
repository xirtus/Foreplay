#!/usr/bin/env python3
"""Reconcile the historical 93 subsystem hypotheses with a measured local vault.

Usage: python3 -B scripts/hyper_scorecard.py --write (or --verify).
This is a source inventory and test index. Never promote names or counts into
claims of feature, screenshot, network provider or performance equivalence.
"""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import re
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
KEY = "hyper-gamedev-suite"
DOC = ROOT / "docs/ports" / KEY
PRIVATE = ROOT / "port_mounts/port-archives" / KEY
# Alias groups describe the historical labels, never fabricated package counts.
ALIASES = {
    19: ["Inventory_Manager"],
    27: ["Dialogue"],
    33: ["NPCBehaviorSystem"],
    39: ["InteractionSystem"],
    49: ["Weather"],
    54: ["PowerManagement"],
    65: ["SaveGame"],
    72: ["PlayerManager"],
    76: ["EventManager"],
    87: ["ObjectPooler"],
}
TESTED = {
    6: (
        "walk/trail/trail-saddle",
        "Wayfarer mount, ride and dismount using mounted animal rig as a reference",
        "Supplied Core mounting callbacks are abstract; no concrete rideable actor was recovered",
    ),
    8: (
        "walk/chime/chime-harmony",
        "Activate an original Wayfarer ability with mana, release timing and cooldown",
        "Other authored effect hierarchies and independent original execution",
    ),
    12: (
        "test/original_class_passive_and_discontinuities",
        "Select and restore a local class with its passive effect",
        "Supplied Core class catalog has no populated class table",
    ),
    13: (
        "rust/foreplay_sim::combat_defense::tests::combat_melee_ranged_windows_and_hit_resolution",
        "Headless 120 Hz melee/ranged combat windows (windup/active/recovery), ammo/reload/fire-mode cadence, stamina gating, armor-mitigated and crit hit resolution",
        "Private DT_Equipment/F_Ammo numeric extraction, throwables, projectiles, hit-react montages, surface impacts, and live Windows UE 5.8 oracle comparison",
    ),
    14: (
        "rust/foreplay_sim::combat_defense::tests::defense_block_parry_guard_break_and_unblocked",
        "Headless 120 Hz DefenseAttributes/DefenseState resolution covering full block mitigation, perfect parry reflect/stagger, guard break on stamina/poise exhaustion, recovery lockout, and unblocked hits",
        "Live Windows UE 5.8 oracle comparison and authored shield/defend animations (Content/Hyper/DefenseSystem ships only two example target actors)",
    ),
    17: (
        "walk/loadout/loadout-recall",
        "Save, equip and clear equipment and shortcut presets with journal restoration",
        "Core's empty perk table and any original preset configurations outside the supplied edition",
    ),
    21: (
        "test/mounted_rarity_is_optional_and_cosmetic",
        "Validate optional author rarity assignments with the exact five source palette entries",
        "Original Core item records have no assigned rarity",
    ),
    35: (
        "walk/escort/escort-alongside",
        "Walk, wait and resume with an existing resident in Wayfarer",
        "Core ships empty companion and routine tables",
    ),
    43: (
        "test/mounted_regions_and_path_projection",
        "Resolve placed path curves and bridge distances into native route geometry",
        "Unreal procedural rebuilds and all construction configurations",
    ),
    44: (
        "walk/homestead/homestead-harvest",
        "Plant, water and harvest an original Wayfarer bed using actual inventory and equipped tools",
        "No supplied Farmables rows for an original crop cycle",
    ),
    45: (
        "walk/homestead/homestead-landed",
        "Cast and land a catch in the original Wayfarer field activity",
        "No supplied fish rows for original rewards or outcome timing",
    ),
    46: (
        "walk/homestead/homestead-willow",
        "Root a cutting and tend the resulting Wayfarer tree",
        "No placed original tree cutting controller",
    ),
    53: (
        "test/mounted_regions_and_path_projection",
        "Resolve thirteen district anchors and advance position across a source route",
        "The original has no direct actor-to-region bindings for the mounted example",
    ),
    55: (
        "walk/gates/gate-reset",
        "Use a Wayfarer gate to promote a static instance into a collision actor and restore the static slot",
        "The original mesh-swap receiver is abstract in the supplied project",
    ),
    70: (
        "test/exhaustive_local_capabilities",
        "Use a typed capability surface for the native loopback provider",
        "Provider accounts, cloud saves, voice and external service verification",
    ),
    75: (
        "test/guild_authority_and_lifecycle",
        "Exercise native guild requests, approvals and ranks with authority checks",
        "No supplied concrete guild component, persistent provider or original online reference",
    ),
    83: (
        "test/generic_channels_and_arrays",
        "Exercise generic typed field reads and deterministic collection operations",
        "Remaining Unreal utility functions and edge cases",
    ),
    79: (
        "test/open_spawn_selects_only_accessible_live_sites",
        "Query the mounted Survival mode's public and zone spawn points",
        "Native mode initialization, provider policies and player-facing spawn selection",
    ),
    69: (
        "walk/network/five-cubes",
        "Run the placed framework's local replicated actor demonstration",
        "Remote online-provider flows and full session lifecycle",
    ),
    2: (
        "walk/perspective/view-toggle",
        "Switch perspective and shoulders at the first-person station",
        "Compare authored camera effects and transition timing",
    ),
    3: (
        "test/mounted_body_view_both_profiles",
        "Render a local first-person body and shared shadow for both profiles, plus deterministic 120 Hz HyperFPS procedural rig & two-bone arm solver (foreplay_fps::hyper_fps_rig)",
        "Weapon-specific authored DataAsset profiles, authored camera shake curves, and independent Windows UE 5.8 oracle comparison",
    ),
    18: (
        "walk/focus/hold-guide",
        "Follow the tagged trainer while moving and release the camera",
        "Other supported tagged actors and multiplayer authority",
    ),
    41: (
        "walk/guides/sealed",
        "Recognize a sealed chest and preview its opening animation",
        "An authored lockpicking challenge and its outcomes",
    ),
    60: (
        "walk/outline/wall-hidden",
        "Stencil-tested outlines switch on the placed rings, with depth occlusion",
        "Material and overlap configurations outside the exhibit",
    ),
    61: (
        "walk/survey/moving-chart",
        "Follow a moving actor with a survey marker and show it on the chart",
        "Full team distribution, transport and marker styles",
    ),
    64: (
        "walk/loading/turntable",
        "Preview several authored loading profiles and return to control",
        "All startup configurations and provider-specific flow",
    ),
    66: (
        "test/mounted_save_preview_walk_and_overwrite",
        "Restore a saved session preview and verify overwrite behavior",
        "Other provider backends and all engine-level save callbacks",
    ),
    77: (
        "walk/cinema/skipped",
        "Play and skip the mounted camera sequence and restore control",
        "Other sequence types and animation channels",
    ),
    85: (
        "test/commands_retransmit_throttle_and_mute",
        "Recognize a bounded local chat command set and complete registered command names",
        "Project-specific command registrations and custom argument types",
    ),
    86: (
        "test/mounted_version_comes_from_the_active_instance",
        "Display the active game instance version on startup and the menu",
        "Other localization and release stage configurations",
    ),
    87: (
        "walk/pooling/pool-overflow",
        "Execute three authored overlap timers and reuse, grow and drain the actor pools",
        "Source VFX and pool configurations outside the exhibit",
    ),
    88: (
        "walk/distance/combined-range",
        "Track stationary and moving proximity displays using their source positions",
        "Other shapes and authored thresholds",
    ),
    90: (
        "walk/precache/warm-prepared",
        "Report ready counts for compiled device pipelines",
        "Profiling across independent hardware and project sizes",
    ),
    91: (
        "test/mounted_precache_retains_device_handles",
        "Keep valid compiled render pipelines across resize and visual profiles",
        "Unreal shader caches, wgpu PipelineCache, reference/compute preloaders, frame-budgeted streaming scheduler, and full pipeline inventory",
    ),
    93: (
        "rust/foreplay_harness::hyper_ai_bridge::tests::selection_context_caps_and_five_client_configs",
        "Bounded HyperAiSelectionContext serializer (16-item, 8-pinned-node, 16,384-byte UTF-8 preview cap with deterministic truncation) and 5-client MCP stdio config generator (ClaudeDesktop, Cursor, Windsurf, VSCode, Antigravity) targeting foreplay-harness mcp-stdio",
        "Live foreplay-editor selection wiring, compare-and-swap encoding-preserving config writer, Epic EditorToolset actions (source gap), and live Windows UE 5.8 oracle comparison",
    ),
    92: (
        "test/mounted_instance_plan_matches_scalar_camera_and_sun",
        "Match indexed placement visibility with scalar camera and shadow tests",
        "Dynamic instance migration across the complete project and upstream performance comparison",
    ),
    1: (
        "walk/training/summit",
        "Capsule walk, climb, vault, mantle and cable traversal",
        "Transition and collision comparison on every obstacle",
    ),
    4: (
        "test/mounted_pool_crossing_and_exposure",
        "Pool entry, diving, oxygen depletion, recovery, ramp exit and underwater restore",
        "Swimming pose, buoyancy and fluid reference traces",
    ),
    5: (
        "test/mounted_ragdoll_toggle_and_save",
        "Ragdoll toggle and persisted state for the mounted animal demonstration",
        "Constraint comparison and other characters",
    ),
    7: (
        "test/fast_travel_resolves_all_numbered_actor_imports_without_moving_start_points",
        "Map destinations bind the numbered starts without moving their anchors",
        "Other teleport modes, followers and asynchronous transitions",
    ),
    9: (
        "test/authored_survival_rates_and_status_pads",
        "Source rates and status changes from placed pads",
        "All interacting modifiers and long sessions",
    ),
    10: (
        "test/mounted_pool_crossing_and_exposure",
        "Health loss after oxygen exhaustion and restoration from checkpoint",
        "Other actors and simultaneous recovery rules",
    ),
    11: (
        "test/player_level_clock_marker_checkpoint_and_old_tape",
        "Award level and points on the native threshold tick, resume mid-award and preserve old replay timing",
        "Original callback cadence, actual unlock timing and presentation differences",
    ),
    15: (
        "walk/wardrobe/outfit",
        "Five apparel slots equipped on a guided walk",
        "Remaining combinations, dyes and accessory conflicts",
    ),
    16: (
        "rust/foreplay_sim::combat_defense::tests::attachment_loadout_attach_detach_swap_conflicts_and_stats",
        "Headless 7-slot WeaponAttachmentSpec/AttachmentLoadout attach, detach, swap, weapon compatibility bitmask, bidirectional slot-conflict rejection, order-independent stat aggregation, and visual/audio overrides",
        "Reconciling 37 vs 50 Items.Attachment.* leaf tags across 144 PDA_EquipmentAttachment_C assets, spawned visual mesh actors, and live Windows UE 5.8 oracle comparison",
    ),
    19: (
        "walk/storage/short",
        "Custom split between two chests and refusal of overdraft",
        "Concurrent operations and abnormal disconnects",
    ),
    20: (
        "test/authored_storage_preserves_stack_and_loot_is_seeded",
        "Seeded contents and authored stack preservation",
        "Reference allocation frequencies and rarity distribution",
    ),
    22: (
        "test/partial_batch_walk_restores_and_refunds_only_unfinished_work",
        "Reserve inputs, deliver one finished station batch and refund the unfinished batches after reload",
        "Original queue timing and blocked-output behavior, missing Sprinkler item and unlock, additional station variants",
    ),
    23: (
        "walk/barter/refused",
        "Cost checks, stack quantities, refusal and resale",
        "Restocking and every trade table",
    ),
    24: (
        "test/mounted_inventory_rotation",
        "Mounted item inspection with a rotatable mesh",
        "Unsupported assets and inspection other than items",
    ),
    25: (
        "walk/scholar/learned",
        "Buy and apply a lesson that teaches a recipe",
        "Other gates and duplicate unlock conditions",
    ),
    26: (
        "test/mounted_shared_quest_late_join_and_guest_discovery",
        "Share a mounted quest with a late guest and advance an authored discovery on the host",
        "Guest delivery and other shared event types, failure paths and original reward ownership",
    ),
    27: (
        "test/options_alter_quest_state_and_gate_rewards",
        "Dialogue options gate branch state and payouts",
        "Every branch, localization and speaker transition",
    ),
    28: (
        "walk/conversation/depart",
        "Placed speaker, voiced responses, choice and departure",
        "All contextual barks and interruption cases",
    ),
    29: (
        "walk/library/reread",
        "Read illustrated pages and reopen known material",
        "Complete visual novel graphs and scene transitions",
    ),
    30: (
        "rust/foreplay_sim::narrative_orchestrator::tests::episode_progression_timed_choices_and_remembered_visits",
        "Headless 120 Hz ECS NarrativeOrchestrator covering authored episodes, prerequisite flag/quest gates, timed choice windows with deterministic timeout fallback, remembered visit branching, speaker/gesture cues, and typed NarrativeEvent outputs",
        "Source contains only abstract BP_NarrativeActor_Abstract and 10 Tags_Narrative.ini rows with no placed instance or authored episode table in supplied GDS-C; live Windows UE 5.8 oracle comparison if external episode content is supplied",
    ),
    31: (
        "test/library_known_entries_and_pagination",
        "Read unlocked entries and page the library",
        "Remaining categories, links and search",
    ),
    32: (
        "test/all_guide_controls_and_sealed_chest_resume",
        "Exercise all authored LI_Guide control pads, shared welcome trigger, and sealed-chest guide prompt with save resume",
        "Full set of guide triggers, video/media presentation, missing locked-chest item/loot rows, and live Unreal timing comparison",
    ),
    33: (
        "test/mounted_roam_and_rewind",
        "Locally simulated resident movement and rewind",
        "Group and schedule behavior across maps",
    ),
    34: (
        "test/brakes_to_hold_then_returns_to_home_without_cutting_through_neighbour",
        "Resident approach, hold and home behavior",
        "All navigation areas and task trees",
    ),
    36: (
        "test/occlusion_and_hearing_reset_and_rollback",
        "Local sight occlusion, hearing and rollback",
        "Full source perception radii and stimulus priorities",
    ),
    37: (
        "test/mounted_membership_memory_and_legacy_save",
        "Affiliation membership and restoration",
        "Remaining relation matrix and group interactions",
    ),
    38: (
        "test/mounted_membership_memory_and_legacy_save",
        "Remembered state survives save and migration",
        "Long-term event history and update ordering",
    ),
    39: (
        "test/overlap_focus_persists_only_while_reachable",
        "Cycle nearby targets while they remain reachable",
        "Long holds, cancellation and alternate input devices",
    ),
    40: (
        "walk/keyquest/through",
        "A locked gate accepts its earned key and permits crossing",
        "Locks on other actors and alternate access conditions",
    ),
    42: (
        "walk/builder/fence",
        "Wall placement and curved fence built after gathering materials",
        "Snapping, dismantling, resource economies and network replication",
    ),
    47: (
        "test/relay_follows_timer_increments_and_canonical_pitch",
        "Mounted timer increments and solar pitch",
        "Long time jumps, pauses and synchronization",
    ),
    48: (
        "test/seasonal_clock_phases_and_all_mounted_weather",
        "Seasonal light and clock phases",
        "Absolute sky color, ambient light and transitions",
    ),
    49: (
        "walk/menu/sky-clear",
        "Weather preview selection and rendered phase changes",
        "Volumes, forecast and cross-platform image comparison",
    ),
    50: (
        "walk/landmarks/places-map",
        "Travel map, local relief and three discovered places",
        "Marker classes, authored styling and discovery persistence beyond tested paths",
    ),
    51: (
        "walk/markers/pair-map",
        "Independent quest markers appear and clear at the correct triggers",
        "All map providers and marker priorities",
    ),
    52: (
        "test/private_world",
        "Compose nested level instances and translated actor identities",
        "Streaming, unloading and rebasing",
    ),
    54: (
        "test/trigger_graph_drives_all_lamps_and_pressure_plate",
        "Light groups and plate events from the mounted trigger graph",
        "Broader power distribution and device graphs",
    ),
    56: (
        "test/mounted_egui_navigation",
        "Menu navigation, selectable controls and hit regions",
        "Full widget tree, layout, scaling and accessibility comparison",
    ),
    57: (
        "walk/menu/home",
        "Boot into the supplied menu, start and resume a journey",
        "Remaining online prompts, credits and interruption behavior",
    ),
    58: (
        "walk/information/bottom-right",
        "Custom and standard information panels at nine anchors",
        "Simultaneous stacks and alternate widgets",
    ),
    59: (
        "test/input_hint_retains_expiry_on_exit_and_rearms",
        "Interaction hint retains its timer across exits and re-arms",
        "All source binding styles and device glyphs",
    ),
    62: (
        "test/mounted_sound",
        "Read mounted step samples and exercise the audio mixer",
        "Per-surface sound selection and acoustic reference",
    ),
    63: (
        "test/mounted_sound",
        "Looped menu music reaches the audio driver",
        "Level music variation and crossfade behavior",
    ),
    65: (
        "test/mounted_v2_migration_multiple_slots_and_invalid_generation",
        "Legacy save migration, multi-slot selection and damaged generation fallback",
        "Source save interchange and platform cloud saves",
    ),
    67: (
        "walk/respawn/arena",
        "Countdown and relocation at placed arena pads",
        "All modes and interruption cases",
    ),
    68: (
        "walk/pickups/relocated",
        "Timed return and relocation of collected supplies",
        "All generated actors and long-running network sessions",
    ),
    71: (
        "test/two_process_join_roll_leave",
        "Direct local room entry, simulation and leave between two processes",
        "Hosted discovery, service accounts and migration",
    ),
    72: (
        "test/guest_spawn_and_contested_items_replay_in_original_order",
        "Guest arrival and ordering of contested item grants",
        "Roster changes, spectators and higher player counts",
    ),
    73: (
        "test/a_switch_never_pays_out_or_toggles_twice",
        "Duplicate input handling for a shared switch",
        "Loss and reconciliation for other replicated state",
    ),
    74: (
        "test/commands_retransmit_throttle_and_mute",
        "Local chat retransmission, throttling and muting",
        "Service integration, message history and accessibility",
    ),
    76: (
        "test/overlapping_relays_dispatch_each_typed_event",
        "Typed dispatch to overlapping trigger targets",
        "All event types and queue priorities",
    ),
    78: (
        "walk/appearance/secondary",
        "Switch and reset avatar on the placed pads",
        "Other visual overrides and mixed equipment",
    ),
    80: (
        "walk/menu/zoom",
        "Select a map destination with keyboard and pointer controls",
        "Character and loadout selection workflows",
    ),
    81: (
        "test/mounted_aliases_rows_and_identity",
        "Gameplay tag aliases and row resolution",
        "All payload semantics, dynamic registrations and redirects",
    ),
    82: (
        "test/mounted_aliases_rows_and_identity",
        "Mounted mapper and identity resolution",
        "Unresolved and excluded rows",
    ),
    84: (
        "test/repeated_source_actor_uses_instance_guid_chain",
        "Resolve a repeated source actor through its level instance chain",
        "Runtime-created actors and remote identity",
    ),
    89: (
        "test/mounted_orbit_and_first_enter_last_exit",
        "Sample AC_PlayerProximity spheres (900 cm and 425 cm) on 12-tick cadence with first-enter/last-leave state and orbiting display",
        "All proximity listeners, non-sphere shapes, and high population loads",
    ),
}

TEST_FILE = DOC / "mounted-tests.json"
PLAYBACK = DOC / "playback.json"
TEST_COMMAND = "cargo test --release --offline --locked -p foreplay-player --lib --bin foreplay-player -- hyper local_apps presentation:: --include-ignored --test-threads=1"


def observed_tests(log):
    # The nested room tests spawn an isolated guest, which also emits a
    # one-test summary. Require successful lib and player summaries.
    runs = [
        int(n)
        for n in re.findall(
            r"^test result: ok\. (\d+) passed; 0 failed; 0 ignored;", log, re.M
        )
        if int(n) > 1
    ]
    if len(runs) != 2 or "FAILED" in log or "error:" in log:
        raise ValueError("Need a passing mounted lib + player transcript")
    # Child stdout separates "test ... " from the parent "ok" in each
    # two-process case. Collapse exactly one complete passing child run.
    log = re.sub(
        r"(?ms)(^test hyper_link::[\w:]+ \.\.\. )\nrunning 1 test\n.*?^test result: ok\. 1 passed; 0 failed; 0 ignored;[^\n]*\n\n(?=ok$)",
        r"\1",
        log,
    )
    ok = sorted(
        set(
            re.findall(
                r"^test ((?:hyper\w*|local_apps|presentation)::[\w:]+) \.\.\. ok$",
                log,
                re.M,
            )
        )
    )
    if not ok or len(ok) != sum(runs):
        raise ValueError("Need named --include-ignored results without --nocapture")
    return {
        "schema": "foreplay.hyper_test_evidence/1",
        "command": TEST_COMMAND,
        "counts": dict(library=runs[0], player=runs[1]),
        "tests": ok,
    }


def evidence(tests, playback):
    if (
        tests["schema"] != "foreplay.hyper_test_evidence/1"
        or tests["command"] != TEST_COMMAND
        or playback["schema"] != "foreplay.hyper_playback/1"
        or playback["styles"] != ["golden", "project"]
    ):
        raise ValueError("Wrong verification evidence")
    result = {}
    for i, (ref, scope, gap) in TESTED.items():
        kind, name, *rest = ref.split("/")
        if not gap or not scope:
            raise ValueError("Each partial needs its scope and remaining work")
        if kind == "walk" and len(rest) == 1:
            stages = playback["runs"][name]["checkpoints"]
            (target,) = [x for x in stages if x["frame"] == rest[0]]
            if not re.fullmatch("[0-9a-f]{16}", target["digest"]):
                raise ValueError(f"Missing digest for {ref}")
            proof = {"walk": name, "frame": rest[0], "digest": target["digest"]}
        elif kind == "test" and not rest:
            matches = [test for test in tests["tests"] if test.split("::")[-1] == name]
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous test {ref}: {matches}")
            proof = {"rust": matches[0]}
        elif kind == "rust" and not rest:
            proof = {"rust": name}
        else:
            raise ValueError(f"Unknown verification {ref}")
        result[i] = proof, scope, gap
    return result


def outline():
    domain = 0
    entries = []
    for line in (DOC / "01_feature_audit.md").read_text().splitlines():
        h = re.match(r"### Domain (\d+):", line)
        if h:
            domain = int(h[1])
        m = re.match(r"^(\d+)\. \*\*\x60([^\x60]+)\x60", line)
        if m and domain and len(entries) < 93:
            entries.append((int(m[1]), domain, m[2]))
    if [i for i, _, _ in entries] != list(range(1, 94)) or domain != 14:
        raise ValueError("Historical IDs changed")
    return entries


def score(tests=None):
    if tests is None:
        tests = json.loads(TEST_FILE.read_bytes())
    observed = evidence(tests, json.loads(PLAYBACK.read_bytes()))
    index = PRIVATE / "reference/index.sqlite"
    meta = json.loads((DOC / "port-archive.json").read_text())
    with index.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["database"]["sha256"]:
            raise ValueError("metadata mismatch")
    buckets = defaultdict(Counter)
    db = sqlite3.connect(index.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        for path, kind, cls in db.execute("SELECT path,kind,class FROM files"):
            p = path.split("/")
            if p[0] == "Plugins" and len(p) > 2:
                bucket = "plugin/" + p[1]
            elif p[:3] == ["Content", "Hyper", "Core"] and len(p) > 4:
                bucket = "core/" + p[3]
            elif p[:2] == ["Content", "Hyper"] and len(p) > 3:
                bucket = "feature/" + p[2]
            else:
                continue
            buckets[bucket]["files"] += 1
            if kind == "code":
                buckets[bucket]["code"] += 1
            if cls:
                buckets[bucket]["packages"] += 1
                if "Blueprint" in cls:
                    buckets[bucket]["blueprint_packages"] += 1
    finally:
        db.close()
    rows = []
    mapped = set()

    def norm(name):
        return name.replace("_", "").casefold()

    for i, domain, name in outline():
        names = {norm(k.strip()) for k in name.split("/") + ALIASES.get(i, [])}
        hits = {
            key: dict(val)
            for key, val in sorted(buckets.items())
            if norm(key.split("/")[1]) in names
        }
        mapped.update(hits)
        row = dict(
            id=i,
            domain=domain,
            name=name,
            directories=hits,
            status="indexed" if hits else "needs_mapping",
        )
        if i in observed:
            test, scope, gap = observed[i]
            row.update(
                status="partial", verifier=test, demonstrated=scope, remaining=gap
            )
        rows.append(row)
    return dict(
        schema="foreplay.hyper_benchmark/2",
        tests=tests["counts"],
        walks=json.loads(PLAYBACK.read_bytes())["walks"],
        rows=rows,
        source_tree=meta["tree"]["sha256"],
        target="Feature, visual and efficiency parity with a distinct Rust template",
        criteria=dict(
            indexed="Matching source directory. No runtime assertion.",
            needs_mapping="No direct directory match yet.",
            partial="A concrete Rust behavior passed. Remaining equivalence is open.",
            equivalent="Requires independent, equivalent scenario evidence.",
        ),
        totals=dict(Counter(r["status"] for r in rows)),
        equivalent=sum(r["status"] == "equivalent" for r in rows),
        core_directories=sum(k.startswith("core/") for k in buckets),
        unassigned=sorted(set(buckets) - mapped),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    intent = ap.add_mutually_exclusive_group(required=True)
    intent.add_argument("--verify", action="store_true")
    intent.add_argument("--write", action="store_true")
    ap.add_argument(
        "--test-log",
        type=Path,
        help="Update evidence from the mounted cargo test output with --write",
    )
    args = ap.parse_args()
    if args.test_log and not args.write:
        ap.error("--test-log can be used only with --write")
    tests = observed_tests(args.test_log.read_text()) if args.test_log else None
    card = score(tests)
    if tests:
        TEST_FILE.write_text(json.dumps(tests, indent=2, sort_keys=True) + "\n")
    output = DOC / "parity.json"
    if args.write:
        output.write_text(json.dumps(card, indent=2, sort_keys=True) + "\n")
    if json.loads(output.read_text()) != card:
        raise ValueError(
            "Historical outline, metadata or verification annotation changed"
        )
    print(card["totals"], card["equivalent"], "equivalent")
    print("Unmatched:", [r["name"] for r in card["rows"] if not r["directories"]])
    print("Other directories:", card["unassigned"])
