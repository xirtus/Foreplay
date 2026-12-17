//! Right-Click Spatial MCP Agent (`worldcraft/spatial_agent.rs`).
//!
//! SexOS Dark Borderless Glass floating spatial planner that turns natural-language
//! prompts (or 1-click multi-genre recipes) into real, atomic `EditorCommand`
//! transactions on `ForeplayEditorApp::session` with exact 1-click Undo rollback
//! and structured `foreplay-harness` MCP traces.

use super::{
    icon,
    symbolic_widgets::{control_text, named},
};
use std::collections::BTreeMap;

use egui::{
    Align, Color32, CornerRadius, Frame, Key, Layout, Margin, Order, Pos2, Rect, RichText, Stroke,
    TextEdit, Ui, Vec2,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId, SignalConnection};

use crate::ForeplayEditorApp;
use crate::tabs::console::LogLevel;
use crate::theme::{
    CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS, CHROMA_MAGENTA_AI, CHROMA_MINT_UI, SEXOS_GLASS_BG,
    SEXOS_GLASS_CARD, SEXOS_GLASS_HOVER, STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use crate::worldcraft::state::AgentStepChip;

/// Quick-launch spatial recipe presets displayed as 1-click pills in the Spatial Agent bar.
const SPATIAL_RECIPES: [(&str, &str); 5] = [
    (
        "Café Pergola",
        "Build a cozy cafe pergola with warm string lights, benches, and a friendly barista",
    ),
    (
        "Subnautica Trench",
        "Create a subnautica seafloor trench with bioluminescent kelp, thermal vent, moonpool, and leviathan",
    ),
    (
        "GTA Street Crew",
        "Spawn a gta city traffic flow lane, sports car, street crew, and neon cafe",
    ),
    (
        "Spider-Man Rooftop",
        "Build a spider-man rooftop web swing corridor with swing anchors and encounter",
    ),
    (
        "Civ Archipelago",
        "Generate a civ mediterranean hex archipelago with coastal city state, wonder, and trade route",
    ),
];

/// Opens the Right-Click Spatial MCP Agent anchored at `screen_pos` / `world_pos`.
pub fn open_at(app: &mut ForeplayEditorApp, screen_pos: Pos2, world_pos: [f32; 3]) {
    let agent = &mut app.worldcraft.spatial_agent;
    agent.open = true;
    agent.screen_anchor = screen_pos;
    agent.world_anchor = world_pos;
}

/// Allocates a collision-free generational `NodeId` for spatial spawning.
fn alloc_node_id(app: &mut ForeplayEditorApp) -> NodeId {
    let max_existing = app
        .session
        .tree
        .active_scene
        .nodes
        .keys()
        .map(|k| k.index)
        .max()
        .unwrap_or(0);
    let next_idx = max_existing
        .max(app.worldcraft.spawn_counter)
        .saturating_add(1);
    app.worldcraft.spawn_counter = next_idx;
    NodeId::new(next_idx, 1).expect("non-zero generation")
}

/// Dispatches an atomic `EditorCommand` via `app.execute_command` and returns `true`
/// if it was accepted onto the session undo stack.
fn dispatch_atomic(app: &mut ForeplayEditorApp, cmd: EditorCommand) -> bool {
    let before = app.command_history_count;
    app.execute_command(cmd);
    app.command_history_count > before
}

/// Helper to build and insert a node at `world_pos` with properties and groups.
#[allow(clippy::too_many_arguments)]
fn spawn_node(
    app: &mut ForeplayEditorApp,
    name: impl Into<String>,
    class_name: impl Into<String>,
    pos: [f32; 3],
    scale: [f32; 3],
    extra_props: Vec<(&str, IrValue)>,
    groups: Vec<&str>,
    executed: &mut usize,
) -> NodeId {
    let id = alloc_node_id(app);
    let mut properties = BTreeMap::new();
    properties.insert("position".into(), IrValue::Vec3(pos));
    properties.insert("scale".into(), IrValue::Vec3(scale));
    for (k, v) in extra_props {
        properties.insert(k.into(), v);
    }

    let node = IrNode {
        id,
        name: name.into(),
        class_name: class_name.into(),
        parent: None,
        instance_scene: None,
        properties,
        groups: groups.into_iter().map(String::from).collect(),
    };

    if dispatch_atomic(app, EditorCommand::InsertNode { node }) {
        *executed += 1;
    }
    id
}

/// Connects a signal wire via `EditorCommand::ConnectSignal`.
fn wire_signal(
    app: &mut ForeplayEditorApp,
    from_node: NodeId,
    signal_name: &str,
    to_node: NodeId,
    method_name: &str,
    executed: &mut usize,
) {
    let cmd = EditorCommand::ConnectSignal {
        connection: SignalConnection {
            from_node,
            signal_name: signal_name.into(),
            to_node,
            method_name: method_name.into(),
        },
    };
    if dispatch_atomic(app, cmd) {
        *executed += 1;
    }
}

/// Applies a `FeelSpec` override via `EditorCommand::TuneFeelSpec`.
fn tune_feel(app: &mut ForeplayEditorApp, key: &str, new_val: f64, executed: &mut usize) {
    let old_value = app
        .session
        .tree
        .active_scene
        .feel_overrides
        .get(key)
        .copied();
    let cmd = EditorCommand::TuneFeelSpec {
        key: key.into(),
        old_value,
        new_value: Some(new_val),
    };
    if dispatch_atomic(app, cmd) {
        *executed += 1;
    }
}

/// Derives a clean PascalCase identifier from an arbitrary natural-language prompt.
fn derive_node_name(prompt: &str) -> String {
    let mut out = String::new();
    for word in prompt
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .take(3)
    {
        let mut chars = word.chars();
        if let Some(first) = chars.next() {
            out.extend(first.to_uppercase());
            out.push_str(&chars.as_str().to_lowercase());
        }
    }
    if out.is_empty() {
        "SpatialProp".into()
    } else {
        out
    }
}

fn offset_pos(anchor: [f32; 3], delta: [f32; 3]) -> [f32; 3] {
    [
        anchor[0] + delta[0],
        anchor[1] + delta[1],
        anchor[2] + delta[2],
    ]
}

fn push_chip(chips: &mut Vec<AgentStepChip>, label: impl Into<String>) {
    chips.push(AgentStepChip {
        label: label.into(),
        completed: true,
    });
}

/// Deterministic, keyword-aware MCP spatial planner.
///
/// Works offline and in headless tests, dispatches real atomic `EditorCommand`s
/// through `app.session`, logs a structured `foreplay-harness` MCP trace, updates
/// `pending_undo_steps` & `status_chips`, selects the primary created node, and
/// returns the exact number of executed commands.
pub fn execute_spatial_prompt(app: &mut ForeplayEditorApp, prompt: &str) -> usize {
    let trimmed = prompt.trim();
    let lower = trimmed.to_lowercase();
    let anchor = app.worldcraft.spatial_agent.world_anchor;

    let mut executed = 0usize;
    let mut chips: Vec<AgentStepChip> = Vec::new();
    let recipe_name: &str;
    let primary_node: NodeId;

    if lower.contains("pergola")
        || lower.contains("cafe")
        || lower.contains("café")
        || lower.contains("barista")
    {
        recipe_name = "cafe_pergola";
        let pergola = spawn_node(
            app,
            "CafePergola",
            "StaticBody3D",
            anchor,
            [4.5, 3.2, 4.5],
            vec![("material", IrValue::String("Warm Wood".into()))],
            vec!["architecture", "cafe"],
            &mut executed,
        );
        let _lights = spawn_node(
            app,
            "WarmStringLights",
            "OmniLight3D",
            offset_pos(anchor, [0.0, 2.9, 0.0]),
            [1.0, 1.0, 1.0],
            vec![
                ("intensity", IrValue::F64(420.0)),
                ("color", IrValue::Color([1.0, 0.84, 0.55, 1.0])),
            ],
            vec!["lights", "cafe"],
            &mut executed,
        );
        let bench_a = spawn_node(
            app,
            "CafeBench_A",
            "StaticBody3D",
            offset_pos(anchor, [-1.5, 0.4, 1.2]),
            [1.8, 0.8, 0.7],
            vec![
                ("smart_object", IrValue::String("Sit".into())),
                ("capacity", IrValue::I64(2)),
            ],
            vec!["SmartObject: Sit", "cafe"],
            &mut executed,
        );
        let _bench_b = spawn_node(
            app,
            "CafeBench_B",
            "StaticBody3D",
            offset_pos(anchor, [1.5, 0.4, 1.2]),
            [1.8, 0.8, 0.7],
            vec![
                ("smart_object", IrValue::String("Sit".into())),
                ("capacity", IrValue::I64(2)),
            ],
            vec!["SmartObject: Sit", "cafe"],
            &mut executed,
        );
        let barista = spawn_node(
            app,
            "BaristaNPC",
            "CharacterBody3D",
            offset_pos(anchor, [0.0, 0.9, -1.1]),
            [0.8, 1.8, 0.8],
            vec![
                ("dialogue_tree", IrValue::String("barista_greeting".into())),
                ("patrol_radius", IrValue::F64(3.5)),
            ],
            vec!["Dialogue", "FriendlyPatrol"],
            &mut executed,
        );

        wire_signal(
            app,
            barista,
            "serve_patron",
            bench_a,
            "on_order_ready",
            &mut executed,
        );
        tune_feel(app, "npc_walk_speed", 2.4, &mut executed);

        push_chip(
            &mut chips,
            "✓ Placed CafePergola, WarmStringLights, CafeBench_A/B & BaristaNPC",
        );
        push_chip(&mut chips, "✓ Wired BaristaNPC.serve_patron → CafeBench_A");
        push_chip(&mut chips, "✓ Tuned FeelSpec npc_walk_speed = 2.40");
        primary_node = pergola;
    } else if lower.contains("subnautica")
        || lower.contains("kelp")
        || lower.contains("trench")
        || lower.contains("leviathan")
        || lower.contains("underwater")
    {
        recipe_name = "subnautica_trench";
        let trench = spawn_node(
            app,
            "SeafloorTrench",
            "StaticBody3D",
            anchor,
            [16.0, 4.0, 12.0],
            vec![("biome", IrValue::String("KelpTrench".into()))],
            vec!["terrain", "underwater"],
            &mut executed,
        );
        let _kelp = spawn_node(
            app,
            "BioluminescentKelp",
            "Node3D",
            offset_pos(anchor, [-3.0, 2.4, 1.5]),
            [1.4, 4.8, 1.4],
            vec![
                ("emissive_color", IrValue::Color([0.15, 0.95, 0.78, 1.0])),
                ("sway_amplitude", IrValue::F64(0.45)),
            ],
            vec!["flora", "bioluminescent"],
            &mut executed,
        );
        let vent = spawn_node(
            app,
            "ThermalVent",
            "OmniLight3D",
            offset_pos(anchor, [2.8, 0.6, -2.0]),
            [2.0, 1.4, 2.0],
            vec![
                ("temperature_c", IrValue::F64(185.0)),
                ("color", IrValue::Color([1.0, 0.45, 0.15, 1.0])),
            ],
            vec!["hazard", "thermal"],
            &mut executed,
        );
        let _moonpool = spawn_node(
            app,
            "MoonpoolDome",
            "StaticBody3D",
            offset_pos(anchor, [0.0, 3.0, -5.0]),
            [6.5, 4.0, 6.5],
            vec![
                ("hull_integrity", IrValue::F64(100.0)),
                ("dock_ready", IrValue::Bool(true)),
            ],
            vec!["habitat", "SmartObject: Dock"],
            &mut executed,
        );
        let leviathan = spawn_node(
            app,
            "PatrollingLeviathan",
            "CharacterBody3D",
            offset_pos(anchor, [5.5, 5.0, 3.5]),
            [3.2, 2.4, 9.5],
            vec![
                ("patrol_radius", IrValue::F64(24.0)),
                ("aggro_range", IrValue::F64(14.0)),
            ],
            vec!["LeviathanPatrol", "fauna"],
            &mut executed,
        );

        wire_signal(
            app,
            vent,
            "thermal_plume",
            leviathan,
            "on_investigate_plume",
            &mut executed,
        );
        tune_feel(app, "underwater_drag", 0.68, &mut executed);

        push_chip(
            &mut chips,
            "✓ Placed SeafloorTrench, BioluminescentKelp, ThermalVent, MoonpoolDome & PatrollingLeviathan",
        );
        push_chip(
            &mut chips,
            "✓ Wired ThermalVent.thermal_plume → PatrollingLeviathan",
        );
        push_chip(&mut chips, "✓ Tuned FeelSpec underwater_drag = 0.68");
        primary_node = trench;
    } else if lower.contains("gta")
        || lower.contains("city")
        || lower.contains("traffic")
        || lower.contains("street")
        || lower.contains("cop")
    {
        recipe_name = "gta_street_crew";
        let _lane = spawn_node(
            app,
            "TrafficFlowLane",
            "Path3D",
            anchor,
            [14.0, 0.2, 3.8],
            vec![
                ("lane_width", IrValue::F64(3.8)),
                ("speed_limit_kph", IrValue::F64(65.0)),
            ],
            vec!["FlowLane", "traffic"],
            &mut executed,
        );
        let car = spawn_node(
            app,
            "SportsCar",
            "RigidBody3D",
            offset_pos(anchor, [0.0, 0.6, 2.2]),
            [2.0, 1.3, 4.4],
            vec![
                ("top_speed", IrValue::F64(48.0)),
                ("drift_assist", IrValue::Bool(true)),
            ],
            vec!["Vehicle", "Drift"],
            &mut executed,
        );
        let crew = spawn_node(
            app,
            "StreetCrewNPC",
            "CharacterBody3D",
            offset_pos(anchor, [3.2, 0.9, -1.5]),
            [0.8, 1.8, 0.8],
            vec![
                ("smart_object", IrValue::String("Hangout".into())),
                ("wanted_response", IrValue::String("alert".into())),
            ],
            vec!["PursuitAI", "SmartObject: Hangout"],
            &mut executed,
        );
        let _neon = spawn_node(
            app,
            "NeonCafe",
            "StaticBody3D",
            offset_pos(anchor, [5.5, 2.5, -4.0]),
            [6.0, 5.0, 5.0],
            vec![("neon_accent", IrValue::String("#ec4899".into()))],
            vec!["architecture", "neon"],
            &mut executed,
        );

        wire_signal(
            app,
            crew,
            "crew_alert",
            car,
            "on_getaway_dispatch",
            &mut executed,
        );
        tune_feel(app, "drift_grip", 0.78, &mut executed);

        push_chip(
            &mut chips,
            "✓ Placed TrafficFlowLane, SportsCar, StreetCrewNPC & NeonCafe",
        );
        push_chip(&mut chips, "✓ Wired StreetCrewNPC.crew_alert → SportsCar");
        push_chip(&mut chips, "✓ Tuned FeelSpec drift_grip = 0.78");
        primary_node = car;
    } else if lower.contains("spider")
        || lower.contains("swing")
        || lower.contains("rooftop")
        || lower.contains("hero")
    {
        recipe_name = "spiderman_rooftop";
        let _anchor_a = spawn_node(
            app,
            "SwingAnchor_A",
            "Node3D",
            offset_pos(anchor, [-6.0, 12.0, 0.0]),
            [1.0, 1.0, 1.0],
            vec![("attach_radius", IrValue::F64(18.0))],
            vec!["SwingAnchor", "traversal"],
            &mut executed,
        );
        let _anchor_b = spawn_node(
            app,
            "SwingAnchor_B",
            "Node3D",
            offset_pos(anchor, [6.0, 14.0, -4.0]),
            [1.0, 1.0, 1.0],
            vec![("attach_radius", IrValue::F64(18.0))],
            vec!["SwingAnchor", "traversal"],
            &mut executed,
        );
        let spline = spawn_node(
            app,
            "WebSwingSpline",
            "Path3D",
            offset_pos(anchor, [0.0, 10.0, -2.0]),
            [12.0, 4.0, 4.0],
            vec![("arc_tension", IrValue::F64(0.92))],
            vec!["Spline", "traversal"],
            &mut executed,
        );
        let encounter = spawn_node(
            app,
            "RooftopEncounter",
            "Area3D",
            offset_pos(anchor, [0.0, 0.5, 4.0]),
            [6.0, 2.5, 6.0],
            vec![("encounter_tier", IrValue::I64(2))],
            vec!["Encounter", "rooftop"],
            &mut executed,
        );

        wire_signal(
            app,
            encounter,
            "encounter_entered",
            spline,
            "on_highlight_swing_arc",
            &mut executed,
        );
        tune_feel(app, "web_swing_tension", 1.35, &mut executed);
        tune_feel(app, "launch_impulse", 14.2, &mut executed);

        push_chip(
            &mut chips,
            "✓ Placed SwingAnchor_A/B, WebSwingSpline & RooftopEncounter",
        );
        push_chip(
            &mut chips,
            "✓ Wired RooftopEncounter.encounter_entered → WebSwingSpline",
        );
        push_chip(
            &mut chips,
            "✓ Tuned FeelSpec web_swing_tension = 1.35 & launch_impulse = 14.2",
        );
        primary_node = spline;
    } else if lower.contains("civ")
        || lower.contains("hex")
        || lower.contains("island")
        || lower.contains("archipelago")
        || lower.contains("wonder")
    {
        recipe_name = "civ_archipelago";
        let hex_grid = spawn_node(
            app,
            "MediterraneanHexGrid",
            "Node3D",
            anchor,
            [14.0, 0.5, 14.0],
            vec![
                ("hex_radius", IrValue::F64(2.5)),
                ("grid_rings", IrValue::I64(6)),
            ],
            vec!["HexGrid", "strategy"],
            &mut executed,
        );
        let city = spawn_node(
            app,
            "CoastalCityState",
            "StaticBody3D",
            offset_pos(anchor, [-2.5, 0.6, 1.5]),
            [3.0, 1.8, 3.0],
            vec![
                ("population", IrValue::I64(8)),
                ("harbor_bonus", IrValue::I64(2)),
            ],
            vec!["CityState", "coastal"],
            &mut executed,
        );
        let _wonder = spawn_node(
            app,
            "GreatLibraryWonder",
            "StaticBody3D",
            offset_pos(anchor, [2.5, 1.4, -1.0]),
            [3.6, 3.2, 3.6],
            vec![
                ("science_yield", IrValue::I64(6)),
                ("era", IrValue::String("Classical".into())),
            ],
            vec!["Wonder", "architecture"],
            &mut executed,
        );
        let trade = spawn_node(
            app,
            "BronzeTradeRoute",
            "Path3D",
            offset_pos(anchor, [0.0, 0.3, 0.25]),
            [6.0, 0.4, 2.0],
            vec![("gold_per_turn", IrValue::I64(9))],
            vec!["TradeRoute", "Spline"],
            &mut executed,
        );

        wire_signal(
            app,
            trade,
            "trade_completed",
            city,
            "on_add_gold_yield",
            &mut executed,
        );
        tune_feel(app, "turn_yield_multiplier", 1.25, &mut executed);

        push_chip(
            &mut chips,
            "✓ Placed MediterraneanHexGrid, CoastalCityState, GreatLibraryWonder & BronzeTradeRoute",
        );
        push_chip(
            &mut chips,
            "✓ Wired BronzeTradeRoute.trade_completed → CoastalCityState",
        );
        push_chip(&mut chips, "✓ Tuned FeelSpec turn_yield_multiplier = 1.25");
        primary_node = hex_grid;
    } else {
        recipe_name = "generic_spatial_cluster";
        let base_name = derive_node_name(trimmed);
        let smart_name = format!("{base_name}_SmartSpot");
        let prop = spawn_node(
            app,
            base_name.clone(),
            "StaticBody3D",
            anchor,
            [2.0, 2.0, 2.0],
            vec![("prompt_source", IrValue::String(trimmed.to_string()))],
            vec!["spatial_ai", "prop"],
            &mut executed,
        );
        let smart = spawn_node(
            app,
            smart_name.clone(),
            "Node3D",
            offset_pos(anchor, [1.4, 0.2, 1.2]),
            [1.0, 1.0, 1.0],
            vec![("smart_object", IrValue::String("Interact".into()))],
            vec!["SmartObject: Interact"],
            &mut executed,
        );

        wire_signal(app, smart, "interacted", prop, "on_activate", &mut executed);
        tune_feel(app, "spatial_interact_radius", 2.5, &mut executed);

        push_chip(&mut chips, format!("✓ Placed {base_name} & {smart_name}"));
        push_chip(
            &mut chips,
            format!("✓ Wired {smart_name}.interacted → {base_name}"),
        );
        push_chip(
            &mut chips,
            "✓ Tuned FeelSpec spatial_interact_radius = 2.50",
        );
        primary_node = prop;
    }

    app.selected_node = Some(primary_node);
    app.worldcraft.spatial_agent.status_chips = chips;
    app.worldcraft.spatial_agent.pending_undo_steps = executed;
    let summary = format!(
        "MCP spatial plan '{recipe_name}' executed {executed} atomic commands at ({:.1}, {:.1}, {:.1})",
        anchor[0], anchor[1], anchor[2]
    );
    app.worldcraft.spatial_agent.last_summary = Some(summary.clone());

    // Record structured foreplay-harness MCP trace for AI Agent Inspector & Audit parity.
    app.ai_harness_state.json_output_buffer = format!(
        "{{\n  \"protocol\": \"mcp/foreplay-harness/1.0\",\n  \"tool\": \"worldcraft.spatial_agent.execute\",\n  \"recipe\": \"{recipe_name}\",\n  \"prompt\": {:?},\n  \"world_anchor\": [{:.2}, {:.2}, {:.2}],\n  \"executed_commands\": {executed},\n  \"primary_node_index\": {},\n  \"scene_nodes_total\": {}\n}}",
        trimmed,
        anchor[0],
        anchor[1],
        anchor[2],
        primary_node.index,
        app.session.tree.active_scene.nodes.len()
    );
    app.log(LogLevel::Command, summary);

    executed
}

/// The local recipe implementation places individual commands on the shared stack.
/// Once another command or document takes its place the dedicated rollback is no
/// longer safe. Leave the normal editor undo history and the user's prompt intact.
pub(crate) fn expire_rollback(app: &mut ForeplayEditorApp) {
    let agent = &mut app.worldcraft.spatial_agent;
    if agent.pending_undo_steps > 0 {
        agent.pending_undo_steps = 0;
        agent.status_chips = vec![AgentStepChip {
            label: "History changed. Use editor Undo for earlier edits.".into(),
            completed: false,
        }];
    }
}

/// Commits the pending spatial preview, clears transient chips, and closes the Spatial Agent bar.
pub fn accept_pending(app: &mut ForeplayEditorApp) {
    let count = app.worldcraft.spatial_agent.pending_undo_steps;
    app.worldcraft.spatial_agent.pending_undo_steps = 0;
    app.worldcraft.spatial_agent.status_chips.clear();
    app.worldcraft.spatial_agent.open = false;
    app.log(
        LogLevel::Info,
        format!("Committed spatial agent transaction ({count} atomic commands)"),
    );
}

/// Rolls back the exact number of `EditorCommand`s pushed by the latest spatial preview batch.
pub fn undo_pending(app: &mut ForeplayEditorApp) {
    let steps = app.worldcraft.spatial_agent.pending_undo_steps;
    if steps == 0 {
        return;
    }
    let mut reverted = 0usize;
    for _ in 0..steps {
        if matches!(app.session.undo(), Ok(true)) {
            reverted += 1;
        }
    }

    if let Some(sel) = app.selected_node
        && !app.session.tree.active_scene.nodes.contains_key(&sel)
    {
        app.selected_node = None;
    }

    app.worldcraft.spatial_agent.pending_undo_steps = 0;
    app.worldcraft.spatial_agent.status_chips = vec![AgentStepChip {
        label: "↩ Reverted spatial preview".into(),
        completed: true,
    }];
    app.log(
        LogLevel::Command,
        format!("Reverted spatial agent preview ({reverted}/{steps} commands undone)"),
    );
}

/// Renders the floating SexOS Dark Borderless Glass Spatial MCP Agent card near `screen_anchor`.
pub fn render_spatial_agent_bar(app: &mut ForeplayEditorApp, ui: &mut Ui, viewport_rect: Rect) {
    if !app.worldcraft.spatial_agent.open {
        return;
    }

    let symbolic = app.worldcraft.symbolic;
    let canvas = super::canvas_bounds(app, viewport_rect);
    let card_width =
        (if symbolic { 340.0_f32 } else { 396.0_f32 }).min((canvas.width() - 40.0).max(248.0));
    let est_height = 248.0_f32;
    let anchor = app.worldcraft.spatial_agent.screen_anchor;
    let min_x = canvas.left() + 4.0;
    let max_x = (canvas.right() - card_width - 32.0).max(min_x);
    let min_y = canvas.top() + 4.0;
    let max_y = (canvas.bottom() - est_height).max(min_y);
    let desired_x =
        if anchor.x + card_width + 56.0 > canvas.right() && anchor.x - card_width - 42.0 >= min_x {
            anchor.x - card_width - 42.0
        } else {
            anchor.x + 18.0
        };

    let card_pos = Pos2::new(
        desired_x.clamp(min_x, max_x),
        (anchor.y - 24.0).clamp(min_y, max_y),
    );

    let world_anchor = app.worldcraft.spatial_agent.world_anchor;
    let mut prompt_to_run: Option<String> = None;
    let mut should_close = false;
    let mut should_accept = false;
    let mut should_undo = false;

    egui::Area::new(egui::Id::new("worldcraft_spatial_agent_bar"))
        .fixed_pos(card_pos)
        .order(Order::Foreground)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(SEXOS_GLASS_BG)
                .corner_radius(CornerRadius::same(12))
                .stroke(Stroke::NONE)
                .inner_margin(Margin::same(12))
                .show(ui, |ui| {
                    ui.set_width(card_width);

                    // 1. Header row: glowing Ask Agent + world coordinate badge + close button
                    ui.horizontal(|ui| {
                        ui.label(
                            control_text(symbolic, icon("sparkles"), "Local recipes")
                                .strong()
                                .size(14.0)
                                .color(CHROMA_MAGENTA_AI),
                        );

                        Frame::NONE
                            .fill(SEXOS_GLASS_CARD)
                            .corner_radius(CornerRadius::same(8))
                            .stroke(Stroke::NONE)
                            .inner_margin(Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "({:.1}, {:.1}, {:.1})",
                                        world_anchor[0], world_anchor[1], world_anchor[2]
                                    ))
                                    .monospace()
                                    .size(11.0)
                                    .color(CHROMA_CYAN_2D),
                                );
                            });

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let close_btn = egui::Button::new(
                                RichText::new(icon("x"))
                                    .size(12.0)
                                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(8));
                            if ui
                                .add(close_btn)
                                .on_hover_text("Close Spatial Agent")
                                .clicked()
                            {
                                should_close = true;
                            }
                        });
                    });

                    ui.add_space(8.0);

                    // Optional handoff from the local recipe bubble to manual wiring.
                    if let Some(node) = app
                        .selected_node
                        .and_then(|id| app.session.tree.active_scene.nodes.get(&id))
                    {
                        let source = node.name.clone();
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(icon("box")).color(CHROMA_CYAN_2D));
                            ui.add(egui::Label::new(source.clone()).truncate())
                                .on_hover_text(&source);
                            if named(
                                ui.button(control_text(symbolic, icon("cable"), "Pick receiver")),
                                &format!("Pick a signal receiver for {source} in Wiring"),
                            )
                            .clicked()
                            {
                                app.worldcraft.receiver_source = None;
                                super::toggle_receiver_pick(app);
                                should_close = true;
                            }
                        });
                        ui.add_space(3.0);
                    }

                    // 2. Single-line prompt input + Run button
                    ui.horizontal(|ui| {
                        let run_width = if symbolic { 36.0 } else { 66.0 };
                        let edit_width = (card_width - run_width - 12.0).max(120.0);
                        let response = ui.add_sized(
                            Vec2::new(edit_width, 28.0),
                            TextEdit::singleline(&mut app.worldcraft.spatial_agent.prompt)
                                .hint_text(
                                    "Build a café pergola, trench, street crew, or rooftop...",
                                ),
                        );

                        let enter_pressed =
                            response.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));

                        let run_btn = egui::Button::new(
                            control_text(symbolic, icon("send"), "Run")
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(CHROMA_MAGENTA_AI)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(8));

                        if named(
                            ui.add_sized(Vec2::new(run_width, 28.0), run_btn),
                            "Run spatial recipe",
                        )
                        .clicked()
                            || enter_pressed
                        {
                            let p = app.worldcraft.spatial_agent.prompt.clone();
                            if !p.trim().is_empty() {
                                prompt_to_run = Some(p);
                            }
                        }
                    });

                    ui.add_space(8.0);

                    // 3. 5 1-click spatial recipe pills
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                        let recipe_icons = [
                            icon("coffee"),
                            icon("waves"),
                            icon("car"),
                            icon("building-2"),
                            icon("map"),
                        ];
                        for ((label, recipe_prompt), glyph) in
                            SPATIAL_RECIPES.into_iter().zip(recipe_icons)
                        {
                            let pill = egui::Button::new(
                                control_text(symbolic, glyph, label)
                                    .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                            )
                            .fill(SEXOS_GLASS_CARD)
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(10));
                            if named(ui.add(pill), &format!("{label}\n{recipe_prompt}")).clicked() {
                                app.worldcraft.spatial_agent.prompt = recipe_prompt.to_string();
                                prompt_to_run = Some(recipe_prompt.to_string());
                            }
                        }
                    });

                    // 4. Live status chips
                    if !app.worldcraft.spatial_agent.status_chips.is_empty() {
                        ui.add_space(8.0);
                        let available =
                            (canvas.bottom() - ui.cursor().top() - 70.0).clamp(38.0, 150.0);
                        egui::ScrollArea::vertical()
                            .id_salt("agent_status")
                            .max_height(available)
                            .show(ui, |ui| {
                                for chip in &app.worldcraft.spatial_agent.status_chips {
                                    Frame::NONE
                                        .fill(SEXOS_GLASS_CARD)
                                        .corner_radius(CornerRadius::same(8))
                                        .stroke(Stroke::NONE)
                                        .inner_margin(Margin::symmetric(8, 4))
                                        .show(ui, |ui| {
                                            ui.label(RichText::new(&chip.label).size(11.0).color(
                                                if chip.completed {
                                                    CHROMA_MINT_UI
                                                } else {
                                                    STUDIO_OBSIDIAN_TEXT_MUTED
                                                },
                                            ));
                                        });
                                }
                            });
                    }

                    // 5. Accept / Undo transaction bar
                    let pending = app.worldcraft.spatial_agent.pending_undo_steps;
                    if pending > 0 {
                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            let accept_btn = egui::Button::new(
                                control_text(symbolic, icon("check"), "Accept")
                                    .strong()
                                    .size(12.0)
                                    .color(Color32::from_rgb(0x06, 0x16, 0x10)),
                            )
                            .fill(CHROMA_EMERALD_THREEJS)
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(8));
                            if named(ui.add(accept_btn), "Accept changes").clicked() {
                                should_accept = true;
                            }

                            let undo_btn = egui::Button::new(
                                RichText::new(if symbolic {
                                    format!("{} {pending}", icon("undo-2"))
                                } else {
                                    format!("Undo ({pending})")
                                })
                                .size(12.0)
                                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                            )
                            .fill(SEXOS_GLASS_HOVER)
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(8));
                            if named(ui.add(undo_btn), "Undo spatial recipe").clicked() {
                                should_undo = true;
                            }
                        });
                    }
                });
        });

    if should_close {
        app.worldcraft.spatial_agent.open = false;
    }
    if let Some(prompt) = prompt_to_run {
        execute_spatial_prompt(app, &prompt);
    }
    if should_accept {
        accept_pending(app);
    }
    if should_undo {
        undo_pending(app);
    }
}
