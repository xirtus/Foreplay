//! Unified native Foreplay Game Engine runtime (`PlayerRuntime`).
//!
//! Orchestrates the complete standalone runtime pipeline:
//! - Scene tree & Bevy ECS world (`foreplay-core`)
//! - Hardware `wgpu` 30.0.2 3D Forward+ PBR & 2D renderer (`foreplay-render`)
//! - Rapier3D physics space & character controller (`foreplay-physics`)
//! - cpal audio driver & real-time ring buffer (`foreplay-audio`)
//! - Input server & Gilrs gamepad bridge (`foreplay-platform`)
//! - GDScript VM execution, coroutines & breakpoint hooks (`foreplay-gdscript`)
//! - GDExtension host plugin lifecycle (`foreplay-gdext`)
//! - Remote Play-In-Editor (PIE) TCP IPC debug server (`debug_ipc.rs`)

mod flora_scene;
mod road_surface;
mod road_visuals;
mod rock_scene;
pub(crate) mod static_box;
/// Persona skin scattering: the built-in skin widths (red wide, blue tight)
/// over a 6 mm kernel, with Jimenez's per-channel strengths.
const PERSONA_SKIN_SSS_SIGMA_MM: [f32; 3] = [1.2, 0.5, 0.25];
const PERSONA_SKIN_SSS_RADIUS_MM: f32 = 3.0;
const PERSONA_SKIN_SSS_STRENGTH: [f32; 3] = [0.48, 0.41, 0.28];

use static_box::StaticBox;

use crate::debug_ipc::{DebugCommand, DebugEvent, DebugIpcError, DebugIpcServer, DebugNodeSummary};
use crate::polyamour_runtime::{
    LivePolyamourNodeState, LivePolyamourStats, PolyamourRuntimeError, hot_rebuild_node_collider,
    pack_node_id, parse_parametric_modifiers, unpack_node_id,
};
use crate::trim_mip_tail_materials::{
    TrimMipTailMaterialSet, TrimMipTailQuadPlacement, TrimMipTailRuntimeAttachment,
    TrimMipTailRuntimeStats,
};
use bevy_math::{Mat4, Vec3};
use foreplay_audio::{AudioRingBuffer, CpalAudioDriver};
use foreplay_core::SceneTree;
use foreplay_core::classdb::ClassDb;
use foreplay_gdext::GdExtensionHost;
use foreplay_gdscript::GdVm;
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use foreplay_physics::{
    BodyType, CharacterBody3DController, RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D,
};
use foreplay_platform::{GilrsGamepadBridge, InputServer};
use foreplay_polyamour::{
    LiveLinkError, PolyLinkMessage, PolyMesh, PolyamourLiveLinkServer, apply_mesh_delta,
    compile_polyamour_game_bundle, evaluate_modifier_stack,
};
use foreplay_render::unified_pipeline::{
    UnifiedDrawExtras, UnifiedPipelineConfig, UnifiedRayConfig, UnifiedRenderFrameInput,
    UnifiedRenderFrameOutput,
};
use foreplay_render::{
    ClusteredLight3D, HardwareDrawItem3D, HardwareFrameOutput, HardwareLight3D, HardwareLightType,
    HardwareSceneConfig, HardwareVertex3D, PerspectiveCamera3D, RenderHardwareError,
    WgpuRenderDevice, ZeroCopyViewportBridge,
};
use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::num::NonZeroU32;

/// Summary statistics emitted after stepping a player runtime frame.
#[derive(Debug, Clone, PartialEq)]
pub struct PlayerTickSummary {
    pub tick: u64,
    pub dt: f32,
    pub paused: bool,
    pub nodes_processed: usize,
    pub active_physics_bodies: usize,
    pub active_coroutines: usize,
    pub hit_breakpoint: Option<(u64, String, usize)>,
}

/// Maximum debug IPC commands processed per single poll call (prevents main-thread starvation).
const MAX_DEBUG_COMMANDS_PER_POLL: usize = 64;
/// Maximum number of active breakpoints stored simultaneously.
const MAX_ACTIVE_BREAKPOINTS: usize = 1024;
/// Maximum number of feel knobs stored simultaneously.
const MAX_FEEL_KNOBS: usize = 1024;
/// Maximum byte length of a property or feel knob identifier accepted over debug IPC.
const MAX_DEBUG_KEY_BYTES: usize = 256;
/// Maximum byte length of a script path accepted over debug IPC.
const MAX_DEBUG_PATH_BYTES: usize = 4096;
/// Maximum byte length of GDScript source accepted by `HotReloadGdScript`.
const MAX_HOT_RELOAD_SOURCE_BYTES: usize = 512 * 1024;

/// 1-based executable line index for a compiled GDScript source file, partitioned by
/// tick entry points (`_physics_process` and `_process`) including transitively called
/// local helper functions.
#[derive(Debug, Clone, Default)]
struct ScriptLineIndex {
    physics_process_lines: BTreeSet<usize>,
    process_lines: BTreeSet<usize>,
    line_to_func: BTreeMap<usize, String>,
    func_header_line: BTreeMap<String, usize>,
}

impl ScriptLineIndex {
    fn parse(source: &str) -> Self {
        let mut func_lines: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
        let mut func_calls: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut line_to_func: BTreeMap<usize, String> = BTreeMap::new();
        let mut func_header_line: BTreeMap<String, usize> = BTreeMap::new();
        let mut current_func: Option<String> = None;

        for (idx, raw_line) in source.lines().enumerate() {
            let line_no = idx + 1;
            let stripped = strip_gd_comment(raw_line);
            let trimmed = stripped.trim();
            if trimmed.is_empty() {
                continue;
            }
            let indent = raw_line.len() - raw_line.trim_start().len();
            if indent == 0 {
                if let Some(fname) = parse_func_decl_name(trimmed) {
                    func_lines.entry(fname.clone()).or_default().insert(line_no);
                    func_header_line.insert(fname.clone(), line_no);
                    line_to_func.insert(line_no, fname.clone());
                    current_func = Some(fname);
                } else if is_top_level_decl(trimmed) {
                    current_func = None;
                } else if let Some(ref fname) = current_func {
                    // Handles inline Rust `\`-continued GDScript strings whose body indentation
                    // was stripped, while still rejecting top-level declarations & comments.
                    func_lines.entry(fname.clone()).or_default().insert(line_no);
                    line_to_func.insert(line_no, fname.clone());
                    collect_called_idents(trimmed, func_calls.entry(fname.clone()).or_default());
                }
            } else if let Some(ref fname) = current_func {
                func_lines.entry(fname.clone()).or_default().insert(line_no);
                line_to_func.insert(line_no, fname.clone());
                collect_called_idents(trimmed, func_calls.entry(fname.clone()).or_default());
            }
        }

        let physics_process_lines =
            collect_reachable_lines("_physics_process", &func_lines, &func_calls);
        let process_lines = collect_reachable_lines("_process", &func_lines, &func_calls);

        Self {
            physics_process_lines,
            process_lines,
            line_to_func,
            func_header_line,
        }
    }

    fn match_hook_line(&self, hook: &str, active_lines: &BTreeSet<usize>) -> Option<usize> {
        let reachable = match hook {
            "_physics_process" => &self.physics_process_lines,
            "_process" => &self.process_lines,
            _ => return None,
        };
        if reachable.is_empty() || active_lines.is_empty() {
            return None;
        }
        active_lines
            .iter()
            .copied()
            .find(|line| reachable.contains(line))
    }

    fn build_call_stack(&self, script_path: &str, line: usize, entry_hook: &str) -> Vec<String> {
        let func_name = self
            .line_to_func
            .get(&line)
            .map(String::as_str)
            .unwrap_or(entry_hook);
        let mut stack = vec![format!("{script_path}:{line} ({func_name})")];
        if func_name != entry_hook
            && let Some(&hook_line) = self.func_header_line.get(entry_hook)
        {
            stack.push(format!("{script_path}:{hook_line} ({entry_hook})"));
        }
        stack
    }
}

fn strip_gd_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        match b {
            b'\\' if in_single || in_double => escaped = true,
            b'\'' if !in_double => in_single = !in_single,
            b'"' if !in_single => in_double = !in_double,
            b'#' if !in_single && !in_double => return &line[..i],
            _ => {}
        }
    }
    line
}

fn is_top_level_decl(trimmed: &str) -> bool {
    trimmed.starts_with("extends ")
        || trimmed == "extends"
        || trimmed.starts_with("class_name ")
        || trimmed.starts_with("var ")
        || trimmed.starts_with("const ")
        || trimmed.starts_with("signal ")
        || trimmed.starts_with("enum ")
        || trimmed.starts_with("class ")
        || trimmed.starts_with('@')
}

fn parse_func_decl_name(trimmed: &str) -> Option<String> {
    let rest = trimmed
        .strip_prefix("func ")
        .or_else(|| trimmed.strip_prefix("static func "))?;
    let name = rest.split('(').next()?.trim();
    if name.is_empty() {
        None
    } else {
        Some(name.to_owned())
    }
}

fn collect_called_idents(line: &str, out: &mut BTreeSet<String>) {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &line[start..i];
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'(' {
                out.insert(ident.to_owned());
            }
        } else {
            i += 1;
        }
    }
}

fn collect_reachable_lines(
    entry: &str,
    func_lines: &BTreeMap<String, BTreeSet<usize>>,
    func_calls: &BTreeMap<String, BTreeSet<String>>,
) -> BTreeSet<usize> {
    let mut out = BTreeSet::new();
    if !func_lines.contains_key(entry) {
        return out;
    }
    let mut visited = BTreeSet::new();
    let mut stack = vec![entry.to_owned()];
    while let Some(fname) = stack.pop() {
        if !visited.insert(fname.clone()) {
            continue;
        }
        if let Some(lines) = func_lines.get(&fname) {
            out.extend(lines.iter().copied());
        }
        if let Some(callees) = func_calls.get(&fname) {
            for callee in callees {
                if func_lines.contains_key(callee) && !visited.contains(callee) {
                    stack.push(callee.clone());
                }
            }
        }
    }
    out
}

/// Script execution binding for a scene node.
#[derive(Debug)]
struct NodeScriptBinding {
    node_id: u64,
    node_key: NodeId,
    script_path: String,
    script_lines: ScriptLineIndex,
    has_physics_process: bool,
    has_process: bool,
    vm: GdVm,
}

impl NodeScriptBinding {
    fn new(
        node_id: u64,
        node_key: NodeId,
        script_path: String,
        source: &str,
        vm: GdVm,
    ) -> Self {
        let has_physics_process = vm.functions.contains_key("_physics_process");
        let has_process = vm.functions.contains_key("_process");
        let script_lines = ScriptLineIndex::parse(source);
        Self {
            node_id,
            node_key,
            script_path,
            script_lines,
            has_physics_process,
            has_process,
            vm,
        }
    }
}

/// Helper function to create an `IrNode` instance.
#[must_use]
pub fn create_ir_node(
    id: NodeId,
    name: impl Into<String>,
    class_name: impl Into<String>,
) -> IrNode {
    IrNode {
        id,
        name: name.into(),
        class_name: class_name.into(),
        parent: None,
        instance_scene: None,
        properties: BTreeMap::new(),
        groups: Vec::new(),
    }
}

/// Central unified Foreplay runtime player engine.
pub struct PlayerRuntime {
    pub scene_tree: SceneTree,
    pub class_db: ClassDb,
    pub render_device: WgpuRenderDevice,
    pub physics_space: RapierSpace3D,
    pub character_controller: CharacterBody3DController,
    pub audio_driver: CpalAudioDriver,
    pub audio_buffer: AudioRingBuffer,
    pub input_server: InputServer,
    pub gamepad_bridge: GilrsGamepadBridge,
    pub gdext_host: GdExtensionHost,
    pub live_polyamour_meshes: BTreeMap<NodeId, LivePolyamourNodeState>,
    pub ray_config: UnifiedRayConfig,
    /// Persistent owner of the authored Continuum particle effect. When attached and enabled,
    /// `unified_scene_input` sets `UnifiedRenderFrameInput.particles = Some(seed_state)` every
    /// frame; the cached unified runner seeds once and then steps its GPU-resident buffers.
    continuum_particles: Option<crate::continuum_producer::ContinuumParticleProducer>,
    /// Scene-sync provenance for the producer when it came from a persistent
    /// `ContinuumEffect3D` scene node (`None` for an explicit `attach_continuum_particle_effect`).
    continuum_scene_binding: Option<crate::continuum_scene::ContinuumSceneBinding>,
    /// Last failure of `sync_continuum_effect_from_scene` (fail closed: no producer attached).
    continuum_scene_error: Option<String>,
    /// Persistent owner of a loaded MatSynth trim-sheet material set. When attached with a
    /// selected region and enabled, `unified_scene_input` appends one quad bound to the set's
    /// cached `Arc<ImportedPbrTextures>` (no loader call, hash, decode or rebuild per frame).
    trim_mip_tail_materials: Option<TrimMipTailRuntimeAttachment>,
    roads: road_surface::RoadScene,
    rocks: rock_scene::RockScene,
    flora: flora_scene::FloraScene,
    portable_personas: crate::portable_persona::PortablePersonaScene,
    /// Optional live `MPL-2.0` character physiological/facial/spectral actor.
    living_actor: Option<crate::living_runtime::LivingPlayerActor>,
    /// Fallback `(effort, fear, arousal)` drive when stepping `living_actor` without a survival kernel.
    living_drive: (f32, f32, f32),
    /// Optional 6-band speech visemes forwarded to `living_actor`.
    living_speech_visemes: Option<[f32; 6]>,
    /// Most recent frame emitted by `living_actor`.
    latest_living_frame: Option<crate::living_runtime::LivingPlayerFrame>,
    /// Optional heterogeneous 4-species NPC/fauna crowd runtime.
    living_crowd: Option<crate::living_runtime::PlayerLivingRuntime>,
    /// Most recent telemetry emitted by `living_crowd`.
    latest_crowd_stats: Option<foreplay_motion::CrowdStepStats>,
    /// Count of live `18`-dim biped GPU crowd input vectors retained from `living_crowd`.
    latest_crowd_gpu_inputs_count: usize,
    /// Optional authoritative survival kernel feeding `SimLivingSnapshot` into `living_actor`.
    survival_kernel: Option<crate::sim_bridge::LiveSurvivalKernel>,
    /// Optional forced-drain meter name passed to `survival_kernel.step(...)`.
    survival_forced_drain: Option<String>,
    /// External pad pulse delta passed to `survival_kernel.step(...)`.
    survival_pad_delta: f64,
    /// Environmental exposure multiplier passed to `survival_kernel.step(...)`.
    survival_exposure: f64,
    /// Optional live Persona runtime pool receiving `LivingPlayerFrame.face.spectral_skin`.
    persona_pool: Option<crate::persona_runtime::PersonaRuntimePool>,
    /// Optional target resident ID in `persona_pool` to update with live spectral optics each tick.
    living_persona_resident_id: Option<String>,
    /// Most recent GPU frame dispatch emitted for `living_persona_resident_id`.
    latest_persona_dispatch: Option<foreplay_render::persona_gpu::PersonaGpuFrameDispatch>,
    /// Optional unified `MPL-2.0` living-society runtime stepped on each frame.
    society: Option<crate::society_runtime::SocietyRuntime>,
    /// Most recent telemetry receipt emitted by `society`.
    latest_society_receipt: Option<crate::society_runtime::SocietyRuntimeReceipt>,
    /// Reusable per-frame physics body sync scratch buffer (zero steady-state heap allocs).
    body_positions_scratch: Vec<(NodeId, Vec3)>,

    node_scripts: BTreeMap<u64, NodeScriptBinding>,
    feel_knobs: BTreeMap<String, f64>,
    active_breakpoints: BTreeMap<String, BTreeSet<usize>>,
    debug_server: Option<DebugIpcServer>,
    last_debug_ipc_error: Option<DebugIpcError>,
    last_script_error: Option<(u64, String)>,
    polyamour_server: Option<PolyamourLiveLinkServer>,

    tick_count: u64,
    simulation_elapsed: f64,
    paused: bool,
    should_exit: bool,
    fps_estimate: f32,
    last_frame_time: std::time::Instant,
}

impl std::fmt::Debug for PlayerRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlayerRuntime")
            .field("tick_count", &self.tick_count)
            .field("paused", &self.paused)
            .field("scene_name", &self.scene_tree.active_scene.name)
            .field("node_count", &self.scene_tree.active_scene.nodes.len())
            .field("feel_knobs_count", &self.feel_knobs.len())
            .field("breakpoints_count", &self.active_breakpoint_count())
            .field("debug_server_active", &self.debug_server.is_some())
            .field("polyamour_server_active", &self.polyamour_server.is_some())
            .field(
                "live_polyamour_meshes_count",
                &self.live_polyamour_meshes.len(),
            )
            .field("ray_config", &self.ray_config)
            .field("society_active", &self.society.is_some())
            .finish()
    }
}

impl PlayerRuntime {
    /// Creates a new `PlayerRuntime` booting from an `IrScene`, attempting OS default audio output.
    pub fn new(scene: IrScene) -> Self {
        Self::new_with_audio_driver(scene, CpalAudioDriver::try_start_default_output(48000))
    }

    /// Creates a new headless `PlayerRuntime` using a virtual audio driver (never opens OS audio).
    #[must_use]
    pub fn new_headless(scene: IrScene) -> Self {
        Self::new_with_audio_driver(scene, CpalAudioDriver::new_virtual(48000))
    }

    fn new_with_audio_driver(mut scene: IrScene, audio_driver: CpalAudioDriver) -> Self {
        // Ensure root node exists if scene empty
        if scene.nodes.is_empty() {
            let root_id = NodeId {
                generation: NonZeroU32::MIN,
                index: 0,
            };
            let mut root = create_ir_node(root_id, "Root", "Node3D");
            root.properties
                .insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
            scene.nodes.insert(root_id, root);
        }

        let mut scene_tree = SceneTree::from_ir(scene);
        let class_db = ClassDb::global_godot44().clone();
        let render_device = WgpuRenderDevice::new_or_fallback();
        let mut physics_space = RapierSpace3D::with_gravity(Vec3::new(0.0, -9.81, 0.0));
        let default_char_id = scene_tree
            .active_scene
            .nodes
            .values()
            .find(|node| {
                !rock_scene::is_rock(node)
                    && !matches!(
                        node.class_name.as_str(),
                        foreplay_ir::road::ROAD_CLASS
                            | foreplay_ir::road::ROAD_CROSSING_CLASS
                            | foreplay_ir::terrain_recipe::TERRAIN_RECIPE_CLASS
                            | foreplay_ir::CONTINUUM_EFFECT_NODE_CLASS
                            | foreplay_ir::IGUAZU_EFFECT_NODE_CLASS
                    )
            })
            .map(|node| node.id)
            .unwrap_or(NodeId {
                generation: NonZeroU32::MIN,
                index: 0,
            });
        let character_controller = CharacterBody3DController::new(default_char_id, Vec3::ZERO);

        let audio_buffer = AudioRingBuffer::new(48000);
        let input_server = InputServer::new(foreplay_platform::InputMap::with_godot_defaults());
        let gamepad_bridge = GilrsGamepadBridge::try_new_or_virtual();

        let mut gdext_host = GdExtensionHost::new();
        gdext_host.initialize_all();

        let mut node_scripts = BTreeMap::new();
        let mut feel_knobs = BTreeMap::new();
        let mut last_script_error = None;

        // Populate default feel knobs from class_db
        feel_knobs.insert("jump_gravity".into(), 19.62);
        feel_knobs.insert("fall_gravity".into(), 24.52);
        feel_knobs.insert("max_speed".into(), 10.0);
        feel_knobs.insert("acceleration".into(), 50.0);
        feel_knobs.insert("friction".into(), 40.0);

        // Scan live scene nodes to initialize physics colliders and GDScript VMs directly
        // against the real `IrNode` instances (so `_ready()` mutations persist in `scene_tree`).
        for (&node_id, ir_node) in &mut scene_tree.active_scene.nodes {
            let packed_id = pack_node_id(node_id);

            // 1. Physics bodies setup
            if ir_node.class_name == "RigidBody3D" {
                let pos = extract_vec3_prop(ir_node, "position").unwrap_or(Vec3::ZERO);
                let cfg = RigidBodyConfig3D {
                    body_type: BodyType::Dynamic,
                    position: pos,
                    linear_damping: 0.1,
                    angular_damping: 0.1,
                    gravity_scale: 1.0,
                    can_sleep: true,
                    mass: 1.0,
                    ..Default::default()
                };
                physics_space.add_rigid_body(node_id, &cfg);
                physics_space.add_collider(
                    node_id,
                    ShapeConfig3D::Cuboid {
                        half_extents: Vec3::splat(0.5),
                    },
                    0.5,
                    0.5,
                    1,
                    1,
                );
            } else if let Some(shape) = StaticBox::from_node(ir_node) {
                shape.install(&mut physics_space, node_id);
            }

            // 2. Attached GDScript instantiation
            let script_src_owned = ir_node
                .properties
                .get("script_source")
                .and_then(|v| {
                    if let IrValue::String(s) = v {
                        Some(s.clone())
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    if ir_node.class_name == "PlayerCharacter" || ir_node.name.contains("Player") {
                        Some(
                            "\
extends CharacterBody3D
var speed: float = 5.0
func _ready():
    print(\"Player ready!\")
func _process(delta: float):
    pass
func _physics_process(delta: float):
    pass
"
                            .to_owned(),
                        )
                    } else {
                        None
                    }
                });

            if let Some(src) = script_src_owned {
                let script_path = ir_node
                    .properties
                    .get("script_path")
                    .and_then(|v| {
                        if let IrValue::String(s) = v {
                            Some(s.clone())
                        } else {
                            None
                        }
                    })
                    .unwrap_or_else(|| format!("res://scripts/{}.gd", ir_node.name.to_lowercase()));

                match GdVm::from_source(&src) {
                    Ok(mut vm) => {
                        let prev_pos = extract_vec3_prop(ir_node, "position");
                        if let Err(err) = vm.ready(ir_node) {
                            last_script_error = Some((packed_id, err.to_string()));
                        }
                        if let Some(new_pos) = extract_vec3_prop(ir_node, "position")
                            && Some(new_pos) != prev_pos
                            && new_pos.is_finite()
                        {
                            if physics_space.node_to_body.contains_key(&node_id) {
                                physics_space.set_body_position(node_id, new_pos);
                            }
                            if let Some(&entity) = scene_tree.ir_to_entity.get(&node_id)
                                && let Some(mut tf) =
                                    scene_tree.world.get_mut::<foreplay_core::ForeplayTransform3D>(entity)
                            {
                                tf.translation = new_pos;
                            }
                        }
                        node_scripts.insert(
                            packed_id,
                            NodeScriptBinding::new(packed_id, node_id, script_path, &src, vm),
                        );
                    }
                    Err(err) => {
                        last_script_error = Some((packed_id, err.to_string()));
                    }
                }
            }
        }

        let mut roads =
            road_surface::RoadScene::load(&scene_tree.active_scene, &mut physics_space);
        for diagnostic in &roads.diagnostics {
            eprintln!("Foreplay road: {diagnostic}");
        }
        let rocks = rock_scene::RockScene::load(
            &scene_tree.active_scene,
            &mut physics_space,
            &roads.cave_sources,
        );
        rocks.bake_contact(&mut roads.draws);
        for diagnostic in &rocks.diagnostics {
            eprintln!("Foreplay RockForge: {diagnostic}");
        }

        let mut runtime = Self {
            scene_tree,
            class_db,
            render_device,
            physics_space,
            character_controller,
            audio_driver,
            audio_buffer,
            input_server,
            gamepad_bridge,
            gdext_host,
            node_scripts,
            feel_knobs,
            active_breakpoints: BTreeMap::new(),
            debug_server: None,
            last_debug_ipc_error: None,
            last_script_error,
            live_polyamour_meshes: BTreeMap::new(),
            ray_config: UnifiedRayConfig::default(),
            continuum_particles: None,
            continuum_scene_binding: None,
            continuum_scene_error: None,
            trim_mip_tail_materials: None,
            roads,
            rocks,
            flora: flora_scene::FloraScene::default(),
            portable_personas: crate::portable_persona::PortablePersonaScene::default(),
            living_actor: None,
            living_drive: (0.0, 0.0, 0.15),
            living_speech_visemes: None,
            latest_living_frame: None,
            living_crowd: None,
            latest_crowd_stats: None,
            latest_crowd_gpu_inputs_count: 0,
            survival_kernel: None,
            survival_forced_drain: None,
            survival_pad_delta: 0.0,
            survival_exposure: 1.0,
            persona_pool: None,
            living_persona_resident_id: None,
            latest_persona_dispatch: None,
            society: None,
            latest_society_receipt: None,
            body_positions_scratch: Vec::new(),
            polyamour_server: None,
            tick_count: 0,
            simulation_elapsed: 0.0,
            paused: false,
            should_exit: false,
            fps_estimate: 60.0,
            last_frame_time: std::time::Instant::now(),
        };
        // Scene sync: a persistent `ContinuumEffect3D` node in the loaded scene is resolved here
        // (recipe path -> validated producer). This is the only automatic producer source; the
        // explicit `attach_continuum_particle_effect` API is unchanged and can still override.
        runtime.sync_continuum_effect_from_scene();
        runtime
    }

    /// Attaches an inline GDScript source string to a specific node by ID, executing `_ready()`
    /// directly against the live `IrNode` in `self.scene_tree.active_scene`.
    pub fn attach_gdscript(
        &mut self,
        node_id: u64,
        script_path: impl Into<String>,
        source: &str,
    ) -> Result<(), foreplay_gdscript::VmError> {
        let mut vm = GdVm::from_source(source)?;
        let path = script_path.into();

        let node_key = if let Some((key, live_node)) = self.find_node_with_key_mut(node_id) {
            let prev_pos = extract_vec3_prop(live_node, "position");
            vm.ready(live_node)?;
            let new_pos = extract_vec3_prop(live_node, "position");
            if new_pos != prev_pos
                && let Some(pos) = new_pos
                && pos.is_finite()
            {
                self.sync_node_transform_outputs(key, pos);
            }
            key
        } else {
            unpack_node_id(node_id)
        };

        self.node_scripts.insert(
            node_id,
            NodeScriptBinding::new(node_id, node_key, path, source, vm),
        );
        Ok(())
    }

    fn sync_node_transform_outputs(&mut self, node_key: NodeId, pos: Vec3) {
        if self.physics_space.node_to_body.contains_key(&node_key) {
            self.physics_space.set_body_position(node_key, pos);
        }
        if let Some(&entity) = self.scene_tree.ir_to_entity.get(&node_key)
            && let Some(mut tf) = self
                .scene_tree
                .world
                .get_mut::<foreplay_core::ForeplayTransform3D>(entity)
        {
            tf.translation = pos;
        }
    }

    /// Binds and starts the loopback-only TCP Remote PIE Debug server.
    pub fn bind_debug_server(&mut self, bind_addr: &str) -> Result<SocketAddr, DebugIpcError> {
        let server = DebugIpcServer::bind(bind_addr)?;
        let addr = server.local_addr()?;
        self.debug_server = Some(server);
        Ok(addr)
    }

    /// Binds and starts the TCP Remote PIE Debug server with explicit non-loopback opt-in.
    pub fn bind_debug_server_allow_non_loopback(
        &mut self,
        bind_addr: &str,
    ) -> Result<SocketAddr, DebugIpcError> {
        let server = DebugIpcServer::bind_allow_non_loopback(bind_addr)?;
        let addr = server.local_addr()?;
        self.debug_server = Some(server);
        Ok(addr)
    }

    /// Returns the active debug IPC session authentication token, if a debug server is bound.
    #[must_use]
    pub fn debug_session_token(&self) -> Option<&str> {
        self.debug_server.as_ref().map(DebugIpcServer::session_token)
    }

    /// Writes the active debug IPC session token to `path` (mode `0600` on Unix) so
    /// out-of-process debug clients can authenticate.
    pub fn write_debug_session_token_file(
        &mut self,
        path: impl AsRef<std::path::Path>,
    ) -> Result<(), DebugIpcError> {
        let Some(server) = self.debug_server.as_mut() else {
            return Err(DebugIpcError::Protocol(
                "no debug IPC server is bound".into(),
            ));
        };
        server.write_session_token_file(path)
    }

    /// Drops any bound debug IPC server (releasing its listener and token handoff file).
    pub fn clear_debug_server(&mut self) {
        self.debug_server = None;
    }

    /// Returns the most recent debug IPC error observed during polling or replying.
    #[must_use]
    pub fn last_debug_ipc_error(&self) -> Option<&DebugIpcError> {
        self.last_debug_ipc_error.as_ref()
    }

    /// Returns the most recent GDScript execution error `(packed_node_id, message)`.
    #[must_use]
    pub fn last_script_error(&self) -> Option<(u64, &str)> {
        self.last_script_error
            .as_ref()
            .map(|(id, msg)| (*id, msg.as_str()))
    }

    /// Returns the total number of registered breakpoints across all scripts.
    #[must_use]
    pub fn active_breakpoint_count(&self) -> usize {
        self.active_breakpoints.values().map(BTreeSet::len).sum()
    }

    /// Polls incoming debug commands and replies via the debug IPC server.
    pub fn poll_debug_ipc(&mut self) {
        let _ = self.poll_debug_ipc_timeout(std::time::Duration::from_millis(0));
    }

    /// Polls debug IPC until at least one command is handled (or rejected) or timeout expires.
    pub fn poll_debug_ipc_timeout(&mut self, timeout: std::time::Duration) -> usize {
        let start = std::time::Instant::now();
        let mut count = 0;
        let mut saw_error = false;

        loop {
            if let Some(mut server) = self.debug_server.take() {
                for _ in 0..MAX_DEBUG_COMMANDS_PER_POLL {
                    match server.poll_command() {
                        Ok(Some(cmd)) => {
                            let reply = self.handle_debug_command(&cmd);
                            if let Err(err) = server.send_event(&reply) {
                                self.last_debug_ipc_error = Some(err);
                                saw_error = true;
                                break;
                            }
                            count += 1;
                        }
                        Ok(None) => break,
                        Err(err) => {
                            self.last_debug_ipc_error = Some(err.clone());
                            saw_error = true;
                            if server.is_client_connected() {
                                let _ = server.send_event(&DebugEvent::Error {
                                    message: err.to_string(),
                                });
                            }
                            break;
                        }
                    }
                }
                self.debug_server = Some(server);
            }

            if count > 0 || saw_error || start.elapsed() >= timeout {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        count
    }

    fn handle_debug_command(&mut self, cmd: &DebugCommand) -> DebugEvent {
        match cmd {
            DebugCommand::Ping => DebugEvent::Pong,
            DebugCommand::GetSceneTree => {
                let (scene_name, node_count, nodes) = self.scene_tree_snapshot();
                DebugEvent::SceneTreeSnapshot {
                    scene_name,
                    node_count,
                    nodes,
                }
            }
            DebugCommand::SetBreakpoint {
                script_path,
                line,
                enabled,
            } => {
                if script_path.is_empty() || script_path.len() > MAX_DEBUG_PATH_BYTES {
                    return DebugEvent::Error {
                        message: format!(
                            "Invalid breakpoint script_path length ({} bytes)",
                            script_path.len()
                        ),
                    };
                }
                if *line == 0 {
                    return DebugEvent::Error {
                        message: "Breakpoint line numbers are 1-based and must be >= 1".into(),
                    };
                }
                if *enabled {
                    let already_present = self
                        .active_breakpoints
                        .get(script_path)
                        .is_some_and(|lines| lines.contains(line));
                    if !already_present && self.active_breakpoint_count() >= MAX_ACTIVE_BREAKPOINTS
                    {
                        return DebugEvent::Error {
                            message: format!(
                                "Maximum breakpoint limit ({MAX_ACTIVE_BREAKPOINTS}) exceeded"
                            ),
                        };
                    }
                    self.active_breakpoints
                        .entry(script_path.clone())
                        .or_default()
                        .insert(*line);
                    DebugEvent::Ack {
                        message: format!("Breakpoint set at {script_path}:{line}"),
                    }
                } else {
                    if let Some(lines) = self.active_breakpoints.get_mut(script_path) {
                        lines.remove(line);
                        if lines.is_empty() {
                            self.active_breakpoints.remove(script_path);
                        }
                    }
                    DebugEvent::Ack {
                        message: format!("Breakpoint removed at {script_path}:{line}"),
                    }
                }
            }
            DebugCommand::ClearBreakpoints => {
                let count = self.active_breakpoint_count();
                self.active_breakpoints.clear();
                DebugEvent::Ack {
                    message: format!("Cleared {count} breakpoints"),
                }
            }
            DebugCommand::Pause => {
                self.paused = true;
                DebugEvent::Ack {
                    message: "Runtime paused".into(),
                }
            }
            DebugCommand::Resume => {
                self.paused = false;
                DebugEvent::Ack {
                    message: "Runtime resumed".into(),
                }
            }
            DebugCommand::StepFrame => {
                self.step_frame_internal(1.0 / 60.0);
                DebugEvent::Ack {
                    message: format!("Stepped frame to tick {}", self.tick_count),
                }
            }
            DebugCommand::SetNodeProperty {
                node_id,
                key,
                value,
            } => {
                if key.is_empty() || key.len() > MAX_DEBUG_KEY_BYTES {
                    return DebugEvent::Error {
                        message: format!("Invalid property key length ({} bytes)", key.len()),
                    };
                }
                if key == "position"
                    && let IrValue::Vec3([x, y, z]) = value
                    && !(x.is_finite() && y.is_finite() && z.is_finite())
                {
                    return DebugEvent::Error {
                        message: "Non-finite position vector rejected".into(),
                    };
                }
                if let Some((node_key, node)) = self.find_node_with_key_mut(*node_id) {
                    node.properties.insert(key.clone(), value.clone());
                    if key == "position"
                        && let IrValue::Vec3([x, y, z]) = value
                    {
                        let pos = Vec3::new(*x, *y, *z);
                        self.sync_node_transform_outputs(node_key, pos);
                    }
                    DebugEvent::Ack {
                        message: format!("Property '{key}' updated on node {node_id}"),
                    }
                } else {
                    DebugEvent::Error {
                        message: format!("Node {node_id} not found"),
                    }
                }
            }
            DebugCommand::SetFeelKnob { name, value } => {
                if name.is_empty() || name.len() > MAX_DEBUG_KEY_BYTES {
                    return DebugEvent::Error {
                        message: format!("Invalid feel knob name length ({} bytes)", name.len()),
                    };
                }
                if !value.is_finite() {
                    return DebugEvent::Error {
                        message: format!("Feel knob '{name}' requires a finite value"),
                    };
                }
                if !self.feel_knobs.contains_key(name) && self.feel_knobs.len() >= MAX_FEEL_KNOBS {
                    return DebugEvent::Error {
                        message: format!("Maximum feel knob limit ({MAX_FEEL_KNOBS}) exceeded"),
                    };
                }
                self.feel_knobs.insert(name.clone(), *value);
                DebugEvent::Ack {
                    message: format!("Feel knob '{name}' set to {value}"),
                }
            }
            DebugCommand::HotReloadGdScript { node_id, source } => {
                if source.len() > MAX_HOT_RELOAD_SOURCE_BYTES {
                    return DebugEvent::Error {
                        message: format!(
                            "Hot reload source ({} bytes) exceeds maximum {MAX_HOT_RELOAD_SOURCE_BYTES} bytes",
                            source.len()
                        ),
                    };
                }
                match GdVm::from_source(source) {
                    Ok(mut vm) => {
                        let path = self
                            .node_scripts
                            .get(node_id)
                            .map(|b| b.script_path.clone())
                            .or_else(|| {
                                self.find_node_with_key(*node_id).and_then(|(_, n)| {
                                    n.properties.get("script_path").and_then(|v| {
                                        if let IrValue::String(s) = v {
                                            Some(s.clone())
                                        } else {
                                            None
                                        }
                                    })
                                })
                            })
                            .unwrap_or_else(|| "res://scripts/reloaded.gd".into());
                        let key = self
                            .node_scripts
                            .get(node_id)
                            .map(|b| b.node_key)
                            .or_else(|| self.find_node_with_key(*node_id).map(|(k, _)| k))
                            .unwrap_or_else(|| unpack_node_id(*node_id));

                        if let Some(live_node) = self.scene_tree.active_scene.nodes.get_mut(&key) {
                            let prev_pos = extract_vec3_prop(live_node, "position");
                            if let Err(e) = vm.ready(live_node) {
                                return DebugEvent::Error {
                                    message: format!("Hot reload _ready() error: {e}"),
                                };
                            }
                            let new_pos = extract_vec3_prop(live_node, "position");
                            if new_pos != prev_pos
                                && let Some(pos) = new_pos
                                && pos.is_finite()
                            {
                                self.sync_node_transform_outputs(key, pos);
                            }
                        }

                        self.node_scripts.insert(
                            *node_id,
                            NodeScriptBinding::new(*node_id, key, path, source, vm),
                        );
                        DebugEvent::Ack {
                            message: format!("GDScript hot reloaded on node {node_id}"),
                        }
                    }
                    Err(e) => DebugEvent::Error {
                        message: format!("Hot reload parse error: {e}"),
                    },
                }
            }
            DebugCommand::GetTelemetry => self.telemetry(),
            DebugCommand::Shutdown => {
                self.should_exit = true;
                DebugEvent::Ack {
                    message: "Runtime shutting down".into(),
                }
            }
        }
    }

    /// Advances the engine by one frame with delta time `dt` seconds.
    pub fn step_frame(&mut self, dt: f32) -> PlayerTickSummary {
        self.poll_debug_ipc();
        self.poll_polyamour_live_link();

        if self.paused {
            return PlayerTickSummary {
                tick: self.tick_count,
                dt,
                paused: true,
                nodes_processed: 0,
                active_physics_bodies: self.physics_space.bodies.len(),
                active_coroutines: self.count_active_coroutines(),
                hit_breakpoint: None,
            };
        }

        self.step_frame_internal(dt)
    }

    fn step_frame_internal(&mut self, dt: f32) -> PlayerTickSummary {
        let now = std::time::Instant::now();
        let frame_elapsed = now.duration_since(self.last_frame_time).as_secs_f32();
        if frame_elapsed > 0.0 {
            self.fps_estimate = 0.9 * self.fps_estimate + 0.1 * (1.0 / frame_elapsed);
        }
        self.last_frame_time = now;

        self.tick_count += 1;
        if dt.is_finite() && dt > 0.0 {
            self.simulation_elapsed += f64::from(dt);
        }
        self.scene_tree.step_frame();

        // 1. Step 3D physics
        self.physics_space.step(dt);
        let contact = self.character_controller.get_slide_collisions().iter().find_map(|hit| {
            let id = hit.collider_id?;
            self.rocks.draws.contains_key(&id).then_some((id, hit.position, hit.normal))
        });
        self.rocks.record_slide(&mut self.scene_tree.active_scene, contact, dt);

        // Sync physics transforms back into scene nodes using a reusable scratch buffer.
        self.body_positions_scratch.clear();
        for &id in self.physics_space.node_to_body.keys() {
            // Static RockForge colliders contain world-space vertices. The
            // identity body pose is not the saved recipe's placement.
            if self.rocks.draws.contains_key(&id) {
                continue;
            }
            if let Some(pos) = self.physics_space.get_body_position(id) {
                self.body_positions_scratch.push((id, pos));
            }
        }

        for &(id, pos) in &self.body_positions_scratch {
            if let Some(node) = self.scene_tree.active_scene.nodes.get_mut(&id) {
                node.properties
                    .insert("position".into(), IrValue::Vec3([pos.x, pos.y, pos.z]));
            }
        }

        // 2. Step GDScript node scripts & coroutines directly against live `IrNode`s
        let (nodes_processed, hit_bp, hit_call_stack) = self.step_gdscript_nodes(dt);

        // If breakpoint was hit, notify debug client with live locals + exact call stack
        if let Some((node_id, ref script_path, line)) = hit_bp {
            let mut locals = BTreeMap::new();
            if let Some(binding) = self.node_scripts.get(&node_id) {
                if let Some(live_node) = self.scene_tree.active_scene.nodes.get(&binding.node_key) {
                    locals.extend(live_node.properties.clone());
                }
                locals.extend(binding.vm.member_vars.clone());
            }
            if let Some(server) = self.debug_server.as_mut()
                && let Err(err) = server.send_event(&DebugEvent::PausedAtBreakpoint {
                    node_id,
                    script_path: script_path.clone(),
                    line,
                    locals,
                    call_stack: hit_call_stack,
                })
            {
                self.last_debug_ipc_error = Some(err);
            }
        }

        if dt.is_finite() && dt > 0.0 {
            self.portable_personas
                .advance_secondary_motion(&self.scene_tree.active_scene, self.simulation_elapsed);

            // 3. Step optional authoritative survival kernel -> SimLivingSnapshot.
            if let Some(kernel) = self.survival_kernel.as_mut() {
                let _ = kernel.step(
                    self.survival_forced_drain.as_deref(),
                    self.survival_pad_delta,
                    self.survival_exposure,
                    &[],
                );
            }
            let live_snapshot = self
                .survival_kernel
                .as_ref()
                .and_then(|kernel| kernel.latest_living_snapshot());

            // 4. Step optional LivingPlayerActor and propagate 8-band spectral skin
            //    directly into PersonaRuntimePool -> SkinWgslUniforms.
            if let Some(actor) = self.living_actor.as_mut() {
                let frame = if let Some(snapshot) = live_snapshot {
                    actor.step_with_sim_snapshot(dt, snapshot, self.living_speech_visemes.as_ref())
                } else {
                    let (effort, fear, arousal) = self.living_drive;
                    actor.step(
                        dt,
                        effort,
                        fear,
                        arousal,
                        self.living_speech_visemes.as_ref(),
                    )
                };

                if let Some(pool) = self.persona_pool.as_mut() {
                    if let Some(resident_id) = self.living_persona_resident_id.as_deref() {
                        pool.set_live_spectral_skin(resident_id, Some(frame.face.spectral_skin));
                        self.latest_persona_dispatch =
                            pool.update_resident(resident_id, 3.0, None, 0.0, dt);
                    } else {
                        pool.set_live_spectral_skin_all(Some(frame.face.spectral_skin));
                    }
                }
                self.latest_living_frame = Some(frame);
            }

            // 5. Step optional heterogeneous 4-species PlayerLivingRuntime crowd.
            if let Some(crowd) = self.living_crowd.as_mut()
                && let Ok(stats) = crowd.step(dt)
            {
                self.latest_crowd_stats = Some(stats);
                self.latest_crowd_gpu_inputs_count = crowd.crowd_gpu_inputs().len();
            }

            // 6. Step optional unified MPL-2.0 SocietyRuntime hub.
            if let Some(society) = self.society.as_mut() {
                society.step(dt);
                let population =
                    u32::try_from(society.state().traffic.drivers.len()).unwrap_or(u32::MAX);
                self.latest_society_receipt = Some(society.receipt(0, population, 25.0));
            }
        }

        PlayerTickSummary {
            tick: self.tick_count,
            dt,
            paused: self.paused,
            nodes_processed,
            active_physics_bodies: self.physics_space.bodies.len(),
            active_coroutines: self.count_active_coroutines(),
            hit_breakpoint: hit_bp,
        }
    }

    /// Executes attached GDScript VMs directly against live `IrNode`s in
    /// `self.scene_tree.active_scene.nodes` with exact `(script_path, line)` pre-tick
    /// breakpoint suspension and transform sync back to physics/ECS.
    fn step_gdscript_nodes(
        &mut self,
        dt: f32,
    ) -> (usize, Option<(u64, String, usize)>, Vec<String>) {
        let mut hit_bp = None;
        let mut hit_call_stack = Vec::new();
        let mut nodes_processed = 0;

        let dt_f64 = f64::from(dt);
        let has_any_breakpoints = !self.active_breakpoints.is_empty();
        let has_physics_bodies = !self.physics_space.node_to_body.is_empty();
        let scene_nodes = &mut self.scene_tree.active_scene.nodes;
        let ir_to_entity = &self.scene_tree.ir_to_entity;
        let ecs_world = &mut self.scene_tree.world;
        let physics_space = &mut self.physics_space;
        let active_breakpoints = &self.active_breakpoints;
        let last_script_error = &mut self.last_script_error;

        for binding in self.node_scripts.values_mut() {
            // Skip scripts whose scene node has been deleted (never allocate a dummy node or panic).
            let Some(live_node) = scene_nodes.get_mut(&binding.node_key) else {
                continue;
            };
            nodes_processed += 1;

            let bp_lines = if has_any_breakpoints {
                active_breakpoints.get(&binding.script_path)
            } else {
                None
            };

            // Pre-tick breakpoint check before `_physics_process`
            if binding.has_physics_process
                && let Some(lines) = bp_lines
                && let Some(matched_line) =
                    binding.script_lines.match_hook_line("_physics_process", lines)
            {
                hit_call_stack = binding.script_lines.build_call_stack(
                    &binding.script_path,
                    matched_line,
                    "_physics_process",
                );
                hit_bp = Some((binding.node_id, binding.script_path.clone(), matched_line));
                self.paused = true;
                break;
            }

            let prev_pos = extract_vec3_prop(live_node, "position");

            // Tick suspended coroutine timers only when coroutines exist and sync any resumed
            // mutations back into `live_node` before `_physics_process` / `_process` read it.
            if !binding.vm.suspended_coroutines.is_empty()
                && let Err(err) = tick_vm_timers_on_live_node(&mut binding.vm, live_node, dt_f64)
            {
                *last_script_error = Some((binding.node_id, err.to_string()));
            }

            // Execute `_physics_process(delta)` directly on live `IrNode`
            if binding.has_physics_process
                && let Err(err) = binding.vm.step_physics_process(dt_f64, live_node)
            {
                *last_script_error = Some((binding.node_id, err.to_string()));
            }

            // Pre-tick breakpoint check before `_process`
            if binding.has_process
                && let Some(lines) = bp_lines
                && let Some(matched_line) = binding.script_lines.match_hook_line("_process", lines)
            {
                // Persist any transform changes made during `_physics_process` before pausing.
                if let Some(new_pos) = extract_vec3_prop(live_node, "position")
                    && Some(new_pos) != prev_pos
                    && new_pos.is_finite()
                {
                    if has_physics_bodies && physics_space.node_to_body.contains_key(&binding.node_key)
                    {
                        physics_space.set_body_position(binding.node_key, new_pos);
                    }
                    if let Some(&entity) = ir_to_entity.get(&binding.node_key)
                        && let Some(mut tf) =
                            ecs_world.get_mut::<foreplay_core::ForeplayTransform3D>(entity)
                    {
                        tf.translation = new_pos;
                    }
                }
                hit_call_stack = binding.script_lines.build_call_stack(
                    &binding.script_path,
                    matched_line,
                    "_process",
                );
                hit_bp = Some((binding.node_id, binding.script_path.clone(), matched_line));
                self.paused = true;
                break;
            }

            // Execute `_process(delta)` directly on live `IrNode`
            if binding.has_process
                && let Err(err) = binding.vm.step_process(dt_f64, live_node)
            {
                *last_script_error = Some((binding.node_id, err.to_string()));
            }

            // Sync position mutations back to physics body & Bevy ECS transform when changed
            if let Some(new_pos) = extract_vec3_prop(live_node, "position")
                && Some(new_pos) != prev_pos
                && new_pos.is_finite()
            {
                if has_physics_bodies && physics_space.node_to_body.contains_key(&binding.node_key) {
                    physics_space.set_body_position(binding.node_key, new_pos);
                }
                if let Some(&entity) = ir_to_entity.get(&binding.node_key)
                    && let Some(mut tf) =
                        ecs_world.get_mut::<foreplay_core::ForeplayTransform3D>(entity)
                {
                    tf.translation = new_pos;
                }
            }
        }

        (nodes_processed, hit_bp, hit_call_stack)
    }

    /// Executes multiple headless simulation ticks sequentially.
    pub fn run_headless_ticks(&mut self, ticks: u32, dt: f32) -> PlayerTickSummary {
        let mut last_summary = PlayerTickSummary {
            tick: self.tick_count,
            dt,
            paused: self.paused,
            nodes_processed: 0,
            active_physics_bodies: self.physics_space.bodies.len(),
            active_coroutines: self.count_active_coroutines(),
            hit_breakpoint: None,
        };

        for _ in 0..ticks {
            last_summary = self.step_frame(dt);
            if self.should_exit {
                break;
            }
        }

        last_summary
    }

    /// Attach the validated file-backed character snapshots loaded for this scene.
    pub fn set_portable_personas(
        &mut self,
        mut personas: crate::portable_persona::PortablePersonaScene,
    ) {
        personas.advance_secondary_motion(&self.scene_tree.active_scene, self.simulation_elapsed);
        self.portable_personas = personas;
    }

    pub fn portable_personas(&self) -> &crate::portable_persona::PortablePersonaScene {
        &self.portable_personas
    }

    /// Mutable access to the attached published Persona scene (tier/budget
    /// harnesses and diagnostic probes only).
    pub fn portable_personas_mut(
        &mut self,
    ) -> &mut crate::portable_persona::PortablePersonaScene {
        &mut self.portable_personas
    }

    pub fn set_persona_tissue_budget(
        &mut self,
        budget: crate::portable_persona::PersonaTissueBudget,
    ) -> Result<(), String> {
        self.portable_personas.set_tissue_budget(budget)
    }

    /// Submit a custom view or camera cut for a host that advances without the player render path.
    pub fn set_persona_tissue_view(
        &mut self,
        camera: PerspectiveCamera3D,
        viewport_height: u32,
        camera_cut: bool,
    ) {
        self.portable_personas
            .set_tissue_view(camera, viewport_height, camera_cut);
    }

    /// Attaches a live [`crate::living_runtime::LivingPlayerActor`] stepped on each frame.
    pub fn attach_living_actor(&mut self, actor: crate::living_runtime::LivingPlayerActor) {
        self.living_actor = Some(actor);
        self.latest_living_frame = None;
    }

    /// Borrows the attached [`crate::living_runtime::LivingPlayerActor`], if any.
    #[must_use]
    pub fn living_actor(&self) -> Option<&crate::living_runtime::LivingPlayerActor> {
        self.living_actor.as_ref()
    }

    /// Mutably borrows the attached [`crate::living_runtime::LivingPlayerActor`], if any.
    #[must_use]
    pub fn living_actor_mut(&mut self) -> Option<&mut crate::living_runtime::LivingPlayerActor> {
        self.living_actor.as_mut()
    }

    /// Configures the fallback `(effort, fear, arousal)` drive used when stepping
    /// `living_actor` without an attached [`crate::sim_bridge::LiveSurvivalKernel`].
    pub fn set_living_drive(&mut self, effort: f32, fear: f32, arousal: f32) {
        self.living_drive = (effort, fear, arousal);
    }

    /// Configures optional 6-band speech visemes passed to `living_actor` on each tick.
    pub fn set_living_speech_visemes(&mut self, visemes: Option<[f32; 6]>) {
        self.living_speech_visemes = visemes;
    }

    /// Returns the most recent [`crate::living_runtime::LivingPlayerFrame`] emitted during stepping.
    #[must_use]
    pub fn latest_living_frame(&self) -> Option<&crate::living_runtime::LivingPlayerFrame> {
        self.latest_living_frame.as_ref()
    }

    /// Attaches a heterogeneous 4-species [`crate::living_runtime::PlayerLivingRuntime`] crowd.
    pub fn attach_living_crowd(&mut self, crowd: crate::living_runtime::PlayerLivingRuntime) {
        self.latest_crowd_gpu_inputs_count = crowd.crowd_gpu_inputs().len();
        self.living_crowd = Some(crowd);
        self.latest_crowd_stats = None;
    }

    /// Borrows the attached [`crate::living_runtime::PlayerLivingRuntime`], if any.
    #[must_use]
    pub fn living_crowd(&self) -> Option<&crate::living_runtime::PlayerLivingRuntime> {
        self.living_crowd.as_ref()
    }

    /// Mutably borrows the attached [`crate::living_runtime::PlayerLivingRuntime`], if any.
    #[must_use]
    pub fn living_crowd_mut(&mut self) -> Option<&mut crate::living_runtime::PlayerLivingRuntime> {
        self.living_crowd.as_mut()
    }

    /// Returns the most recent [`foreplay_motion::CrowdStepStats`] emitted by the attached crowd.
    #[must_use]
    pub fn latest_crowd_stats(&self) -> Option<&foreplay_motion::CrowdStepStats> {
        self.latest_crowd_stats.as_ref()
    }

    /// Returns the [`foreplay_motion::crowd_instinct::VitalStepSummary`] recorded
    /// by the attached living crowd's most recent vital step, if a crowd is attached.
    #[must_use]
    pub fn last_vital_summary(&self) -> Option<foreplay_motion::crowd_instinct::VitalStepSummary> {
        self.living_crowd
            .as_ref()
            .map(crate::living_runtime::PlayerLivingRuntime::last_vital_summary)
    }

    /// Returns the count of live `18`-dim biped GPU crowd input vectors retained
    /// from the most recent `living_crowd` tick.
    #[must_use]
    pub const fn latest_crowd_gpu_inputs_count(&self) -> usize {
        self.latest_crowd_gpu_inputs_count
    }

    /// Borrows the live `18`-dim biped GPU crowd input vectors encoded by the
    /// attached [`crate::living_runtime::PlayerLivingRuntime`] pose bridge
    /// (`&[]` when no crowd is attached or the bridge is disabled).
    #[must_use]
    pub fn living_crowd_gpu_inputs(&self) -> &[[f32; foreplay_motion::instinct::IN]] {
        self.living_crowd
            .as_ref()
            .map_or(&[], crate::living_runtime::PlayerLivingRuntime::crowd_gpu_inputs)
    }

    /// Attaches an authoritative [`crate::sim_bridge::LiveSurvivalKernel`] stepped each frame
    /// and feeding live [`foreplay_sim::SimLivingSnapshot`] data into `living_actor`.
    pub fn attach_survival_kernel(&mut self, kernel: crate::sim_bridge::LiveSurvivalKernel) {
        self.survival_kernel = Some(kernel);
    }

    /// Borrows the attached [`crate::sim_bridge::LiveSurvivalKernel`], if any.
    #[must_use]
    pub fn survival_kernel(&self) -> Option<&crate::sim_bridge::LiveSurvivalKernel> {
        self.survival_kernel.as_ref()
    }

    /// Mutably borrows the attached [`crate::sim_bridge::LiveSurvivalKernel`], if any.
    #[must_use]
    pub fn survival_kernel_mut(&mut self) -> Option<&mut crate::sim_bridge::LiveSurvivalKernel> {
        self.survival_kernel.as_mut()
    }

    /// Sets per-tick inputs passed to `survival_kernel.step(...)`.
    pub fn set_survival_step_inputs(
        &mut self,
        forced_drain: Option<&str>,
        pad_delta: f64,
        exposure: f64,
    ) {
        self.survival_forced_drain = forced_drain.map(str::to_owned);
        self.survival_pad_delta = pad_delta;
        self.survival_exposure = exposure;
    }

    /// Attaches a [`crate::persona_runtime::PersonaRuntimePool`] receiving live
    /// `LivingPlayerFrame.face.spectral_skin` updates on each frame.
    ///
    /// When `target_resident_id` is `Some(id)`, that resident is updated every tick and
    /// its latest [`foreplay_render::persona_gpu::PersonaGpuFrameDispatch`] is cached on
    /// [`Self::latest_persona_dispatch`].
    pub fn attach_persona_pool(
        &mut self,
        pool: crate::persona_runtime::PersonaRuntimePool,
        target_resident_id: Option<&str>,
    ) {
        self.persona_pool = Some(pool);
        self.living_persona_resident_id = target_resident_id.map(str::to_owned);
        self.latest_persona_dispatch = None;
    }

    /// Borrows the attached [`crate::persona_runtime::PersonaRuntimePool`], if any.
    #[must_use]
    pub fn persona_pool(&self) -> Option<&crate::persona_runtime::PersonaRuntimePool> {
        self.persona_pool.as_ref()
    }

    /// Mutably borrows the attached [`crate::persona_runtime::PersonaRuntimePool`], if any.
    #[must_use]
    pub fn persona_pool_mut(&mut self) -> Option<&mut crate::persona_runtime::PersonaRuntimePool> {
        self.persona_pool.as_mut()
    }

    /// Returns the most recent [`foreplay_render::persona_gpu::PersonaGpuFrameDispatch`]
    /// emitted when `living_actor` updates the attached `persona_pool`.
    #[must_use]
    pub fn latest_persona_dispatch(
        &self,
    ) -> Option<&foreplay_render::persona_gpu::PersonaGpuFrameDispatch> {
        self.latest_persona_dispatch.as_ref()
    }

    /// Attaches a unified `MPL-2.0` [`crate::society_runtime::SocietyRuntime`] stepped on each frame.
    pub fn attach_society_runtime(&mut self, society: crate::society_runtime::SocietyRuntime) {
        self.society = Some(society);
        self.latest_society_receipt = None;
    }

    /// Borrows the attached [`crate::society_runtime::SocietyRuntime`], if any.
    #[must_use]
    pub fn society_runtime(&self) -> Option<&crate::society_runtime::SocietyRuntime> {
        self.society.as_ref()
    }

    /// Mutably borrows the attached [`crate::society_runtime::SocietyRuntime`], if any.
    #[must_use]
    pub fn society_runtime_mut(&mut self) -> Option<&mut crate::society_runtime::SocietyRuntime> {
        self.society.as_mut()
    }

    /// Returns the most recent [`crate::society_runtime::SocietyRuntimeReceipt`] emitted during
    /// stepping.
    #[must_use]
    pub fn latest_society_receipt(
        &self,
    ) -> Option<&crate::society_runtime::SocietyRuntimeReceipt> {
        self.latest_society_receipt.as_ref()
    }

    /// Returns the current allocated capacity of the reusable physics body-position scratch buffer.
    #[must_use]
    pub fn body_positions_scratch_capacity(&self) -> usize {
        self.body_positions_scratch.capacity()
    }

    /// Renders the current 3D/2D scene offscreen onto an RGBA8 buffer.
    pub fn render_rgba(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<HardwareFrameOutput, RenderHardwareError> {
        if !self.portable_personas.instances().is_empty() {
            let frame = self.render_offscreen_unified_hdr(width, height)?;
            return Ok(HardwareFrameOutput {
                width: frame.width,
                height: frame.height,
                rgba8: frame.rgba8,
                telemetry: frame.telemetry,
            });
        }
        let mut cam = PerspectiveCamera3D::new(
            Vec3::new(0.0, 5.0, 10.0),
            60.0,
            (width as f32) / (height as f32).max(1.0),
        );
        cam.look_at(Vec3::new(0.0, 0.0, 0.0), Vec3::Y);

        let mut draw_items = self.roads.draws.clone();
        draw_items.extend(self.rocks.draws_for_view(&cam, height));
        draw_items.extend(self.flora.draws(&self.scene_tree.active_scene));

        // Build 3D mesh items from scene nodes
        for node in self.scene_tree.active_scene.nodes.values() {
            if rock_scene::is_rock(node) || flora_scene::is_flora(node) {
                continue;
            }
            if matches!(
                node.class_name.as_str(),
                foreplay_ir::road::ROAD_CLASS
                    | foreplay_ir::road::ROAD_CROSSING_CLASS
                    | foreplay_ir::terrain_recipe::TERRAIN_RECIPE_CLASS
                    | foreplay_ir::CONTINUUM_EFFECT_NODE_CLASS
                    | foreplay_ir::IGUAZU_EFFECT_NODE_CLASS
            ) {
                continue;
            }
            let pos = extract_vec3_prop(node, "position").unwrap_or(Vec3::ZERO);
            let color = extract_color_prop(node).unwrap_or([0.8, 0.2, 0.2, 1.0]);

            let model = if node.class_name == "StaticBody3D" {
                let Some(shape) = StaticBox::from_node(node) else {
                    continue;
                };
                shape.model()
            } else {
                Mat4::from_translation(pos)
            };
            let item = HardwareDrawItem3D::new_cube(1.0, model, color, 0.4, 0.0);
            draw_items.push(item);
        }

        if draw_items.is_empty() {
            // Default cube if scene has no meshes
            draw_items.push(HardwareDrawItem3D::new_cube(
                1.5,
                Mat4::IDENTITY,
                [0.2, 0.7, 0.9, 1.0],
                0.3,
                0.1,
            ));
        }

        let dir_light = HardwareLight3D {
            light_type: HardwareLightType::Directional,
            direction: [-0.5, -1.0, -0.5],
            position: [5.0, 10.0, 5.0],
            color: [1.0, 0.95, 0.9],
            energy: 2.0,
            range: 100.0,
            cast_shadows: true,
        };

        self.render_device.render_scene_offscreen_rgba(
            width,
            height,
            &cam,
            &draw_items,
            &[dir_light],
            &[],
        )
    }

    /// Updates the active Rays House configuration used by [`Self::render_offscreen_unified_hdr`].
    pub fn set_ray_config(&mut self, cfg: UnifiedRayConfig) {
        self.ray_config = cfg;
    }

    /// Returns the active Rays House configuration.
    #[must_use]
    pub const fn ray_config(&self) -> &UnifiedRayConfig {
        &self.ray_config
    }

    /// Attach the persistent owner of the authored Continuum particle effect.
    ///
    /// This is the production producer behind `unified_scene_input`'s
    /// `UnifiedRenderFrameInput.particles`. Attach it once; the producer stays owned by the
    /// runtime across frames and is toggled with
    /// [`Self::set_continuum_particle_effect_enabled`]. The producer is disabled by default, so
    /// attaching does not change a frame until it is enabled.
    pub fn attach_continuum_particle_effect(
        &mut self,
        producer: crate::continuum_producer::ContinuumParticleProducer,
    ) {
        self.continuum_particles = Some(producer);
        // An explicit attach is now the producer's authority, not the scene node.
        self.continuum_scene_binding = None;
    }

    /// Detach and return the persistent Continuum particle producer (`None` if not attached).
    pub fn detach_continuum_particle_effect(
        &mut self,
    ) -> Option<crate::continuum_producer::ContinuumParticleProducer> {
        self.continuum_scene_binding = None;
        self.continuum_particles.take()
    }

    /// Borrow the attached Continuum particle producer (the runtime's persistent effect owner).
    #[must_use]
    pub fn continuum_particle_effect(
        &self,
    ) -> Option<&crate::continuum_producer::ContinuumParticleProducer> {
        self.continuum_particles.as_ref()
    }

    /// Mutably borrow the attached Continuum particle producer.
    pub fn continuum_particle_effect_mut(
        &mut self,
    ) -> Option<&mut crate::continuum_producer::ContinuumParticleProducer> {
        self.continuum_particles.as_mut()
    }

    /// Enable or disable the attached Continuum particle effect.
    ///
    /// Returns `false` when no producer is attached. Disabling is a pause: the cached runner
    /// keeps its seeded GPU buffers and counters, so re-enabling continues from the same
    /// resident state without re-uploading the particle array.
    pub fn set_continuum_particle_effect_enabled(&mut self, enabled: bool) -> bool {
        match self.continuum_particles.as_mut() {
            Some(producer) => {
                producer.set_enabled(enabled);
                true
            }
            None => false,
        }
    }

    /// Resolve the scene's persistent `ContinuumEffect3D` node into the runtime producer.
    ///
    /// This is the **scene/cook-data** source of the Continuum effect (the explicit
    /// [`Self::attach_continuum_particle_effect`] proof API is preserved and still works). It is
    /// called once at the end of [`Self::new`] using the process current directory as the asset
    /// root; call [`Self::sync_continuum_effect_from_scene_at`] after replacing
    /// `scene_tree.active_scene` (scene reload / editor handoff) to re-read the recipe.
    ///
    /// The node's `continuum_recipe` property is a `ResourcePath`/path string resolved against
    /// the asset root (`res://` and relative paths; absolute paths as-is) to a validated
    /// `foreplay.ir.continuum-recipe/v1` JSON document, or an inline recipe JSON string. Its
    /// optional `continuum_enabled` (default `true`) and `continuum_render_radius_scale`
    /// properties are applied to the producer. A malformed or ambiguous scene binding fails
    /// closed: no producer is attached and the message is available from
    /// [`Self::continuum_scene_error`].
    ///
    /// Returns `true` when a scene-defined producer was installed.
    pub fn sync_continuum_effect_from_scene(&mut self) -> bool {
        let asset_root =
            std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
        self.sync_continuum_effect_from_scene_at(&asset_root)
    }

    /// [`Self::sync_continuum_effect_from_scene`] with an explicit asset root for `res://` and
    /// relative `continuum_recipe` paths.
    ///
    /// Semantics when the scene declares no `ContinuumEffect3D` node: an explicitly attached
    /// producer is left untouched; a producer that came from an earlier scene sync is dropped
    /// (the authored effect node was removed). On a resolution error any producer is dropped.
    pub fn sync_continuum_effect_from_scene_at(&mut self, asset_root: &std::path::Path) -> bool {
        match crate::continuum_scene::resolve_scene_continuum_effect(
            &self.scene_tree.active_scene,
            asset_root,
        ) {
            Ok(Some((producer, binding))) => {
                self.continuum_particles = Some(producer);
                self.continuum_scene_binding = Some(binding);
                self.continuum_scene_error = None;
                true
            }
            Ok(None) => {
                if self.continuum_scene_binding.is_some() {
                    // The scene-defined node was removed: its producer goes with it.
                    self.continuum_particles = None;
                }
                self.continuum_scene_binding = None;
                self.continuum_scene_error = None;
                false
            }
            Err(error) => {
                // Fail closed: a scene that declares a ContinuumEffect3D but cannot resolve it
                // gets no producer (never silently keep a previous producer, never a fallback).
                eprintln!("Foreplay continuum scene effect: {error}");
                self.continuum_particles = None;
                self.continuum_scene_binding = None;
                self.continuum_scene_error = Some(error);
                false
            }
        }
    }

    /// Provenance of the producer when it came from a persistent `ContinuumEffect3D` scene node.
    ///
    /// `None` before scene sync resolved a node, after an explicit
    /// [`Self::attach_continuum_particle_effect`], or after detach.
    #[must_use]
    pub fn continuum_scene_binding(&self) -> Option<&crate::continuum_scene::ContinuumSceneBinding> {
        self.continuum_scene_binding.as_ref()
    }

    /// The last scene-sync error for the persistent `ContinuumEffect3D` node, if any.
    #[must_use]
    pub fn continuum_scene_error(&self) -> Option<&str> {
        self.continuum_scene_error.as_deref()
    }

    /// Attach a validated MatSynth trim-sheet material set to the runtime.
    ///
    /// The set (and its cached `Arc<ImportedPbrTextures>` per region) stays owned by the
    /// runtime across frames. The attachment starts **disabled** with **no region selected**,
    /// so attaching alone does not change a frame. Select a region with
    /// [`Self::select_trim_mip_tail_region`], then enable with
    /// [`Self::set_trim_mip_tail_materials_enabled`]. While enabled,
    /// [`Self::render_offscreen_unified_hdr`] (and the other `unified_scene_input` consumers)
    /// appends one opaque two-triangle quad at `placement`, bound to the selected region's
    /// cached material. Per frame the builder only clones that `Arc` and builds four vertices:
    /// no manifest parse, artifact hash, PNG decode or `ImportedPbrTextures` rebuild.
    pub fn attach_trim_mip_tail_materials(
        &mut self,
        materials: TrimMipTailMaterialSet,
        placement: TrimMipTailQuadPlacement,
    ) {
        self.trim_mip_tail_materials = Some(TrimMipTailRuntimeAttachment::new(materials, placement));
    }

    /// Detach and return the runtime-owned trim attachment (`None` if not attached).
    pub fn detach_trim_mip_tail_materials(&mut self) -> Option<TrimMipTailRuntimeAttachment> {
        self.trim_mip_tail_materials.take()
    }

    /// Borrow the attached trim material attachment (selection, placement, stats, set).
    #[must_use]
    pub fn trim_mip_tail_attachment(&self) -> Option<&TrimMipTailRuntimeAttachment> {
        self.trim_mip_tail_materials.as_ref()
    }

    /// Mutably borrow the attached trim material attachment.
    pub fn trim_mip_tail_attachment_mut(
        &mut self,
    ) -> Option<&mut TrimMipTailRuntimeAttachment> {
        self.trim_mip_tail_materials.as_mut()
    }

    /// Borrow the runtime-owned loaded material set (`None` if not attached).
    #[must_use]
    pub fn trim_mip_tail_materials(&self) -> Option<&TrimMipTailMaterialSet> {
        self.trim_mip_tail_materials
            .as_ref()
            .map(TrimMipTailRuntimeAttachment::materials)
    }

    /// Select the trim region drawn from the attached set.
    ///
    /// Returns `false` when no set is attached or the region is not in the loaded set; a
    /// failed selection leaves any previous selection unchanged.
    pub fn select_trim_mip_tail_region(&mut self, region_id: &str) -> bool {
        match self.trim_mip_tail_materials.as_mut() {
            Some(attachment) => attachment.select_region(region_id),
            None => false,
        }
    }

    /// Clear the selected trim region (if a set is attached). Returns whether a set is attached.
    pub fn clear_trim_mip_tail_region(&mut self) -> bool {
        match self.trim_mip_tail_materials.as_mut() {
            Some(attachment) => {
                attachment.clear_region_selection();
                true
            }
            None => false,
        }
    }

    /// The selected trim region, if a set is attached and a region was selected.
    #[must_use]
    pub fn trim_mip_tail_region(&self) -> Option<&str> {
        self.trim_mip_tail_materials
            .as_ref()
            .and_then(TrimMipTailRuntimeAttachment::selected_region)
    }

    /// Enable or disable the runtime's trim quad.
    ///
    /// Returns `false` when no set is attached, or when enabling without a selected region.
    /// Disabling keeps the set and selection alive: re-enabling reuses the same cached
    /// `Arc`s without reloading, hashing or decoding files. The renderer's imported-material
    /// cache retains only materials referenced by the most recent frame, so a disabled gap
    /// can make it recreate the GPU bind group on re-enable.
    pub fn set_trim_mip_tail_materials_enabled(&mut self, enabled: bool) -> bool {
        match self.trim_mip_tail_materials.as_mut() {
            Some(attachment) => {
                if enabled && attachment.selected_region().is_none() {
                    return false;
                }
                attachment.set_enabled(enabled);
                true
            }
            None => false,
        }
    }

    /// Whether the attached trim quad is currently enabled (`false` when none attached).
    #[must_use]
    pub fn trim_mip_tail_materials_enabled(&self) -> bool {
        self.trim_mip_tail_materials
            .as_ref()
            .is_some_and(TrimMipTailRuntimeAttachment::is_enabled)
    }

    /// Replace the world placement of the runtime-owned trim quad (if attached).
    pub fn set_trim_mip_tail_placement(&mut self, placement: TrimMipTailQuadPlacement) -> bool {
        match self.trim_mip_tail_materials.as_mut() {
            Some(attachment) => {
                attachment.set_placement(placement);
                true
            }
            None => false,
        }
    }

    /// Counters from the runtime's trim frame-input builder (`None` when not attached).
    #[must_use]
    pub fn trim_mip_tail_runtime_stats(&self) -> Option<TrimMipTailRuntimeStats> {
        self.trim_mip_tail_materials
            .as_ref()
            .map(TrimMipTailRuntimeAttachment::stats)
    }

    /// Diagnostics from loading committed terrain, road and cave support.
    #[must_use]
    pub fn authored_terrain_diagnostics(&self) -> &[String] {
        &self.roads.diagnostics
    }

    /// Rendered triangle count for each successfully installed cave support tile.
    pub fn authored_cave_supports(&self) -> impl Iterator<Item = (NodeId, usize)> + '_ {
        self.roads
            .cave_support_triangles
            .iter()
            .map(|(&id, &count)| (id, count))
    }

    /// Stored depth from an explicitly bound Neptune road receiver.
    #[must_use]
    pub fn road_receiver_depth_m(&self, position_xz_m: bevy_math::Vec2) -> Option<f32> {
        self.roads.water_depth_at(position_xz_m)
    }

    /// Renders the loaded scene offscreen through `WgpuRenderDevice::render_scene_unified_hdr`,
    /// returning pre-tonemap linear HDR (`hdr_rgba32f`), tonemapped `rgba8`, depth, and Rays House telemetry.
    pub fn render_offscreen_unified_hdr(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<UnifiedRenderFrameOutput, RenderHardwareError> {
        let input = self.unified_scene_input(width, height)?;
        self.render_device.render_scene_unified_hdr(&input)
    }

    /// Render the loaded scene through the unified GPU pipeline into a GPU-resident
    /// [`ZeroCopyViewportBridge`] target with **no CPU pixel/HDR/depth readback**.
    ///
    /// The returned [`UnifiedRenderFrameOutput`] keeps `rgba8`, `hdr_rgba32f` and `depth_ndc`
    /// empty: the tonemapped result stays in the bridge texture. Verification (golden images,
    /// hashes, pixel diffs) can use [`ZeroCopyViewportBridge::readback_rgba8`] after the timed /
    /// readback-free frame loop, with the same device and queue as the runtime.
    pub fn render_offscreen_unified_zero_copy(
        &mut self,
        width: u32,
        height: u32,
        target: &mut ZeroCopyViewportBridge,
    ) -> Result<UnifiedRenderFrameOutput, RenderHardwareError> {
        let w = width.max(1);
        let h = height.max(1);
        if target.texture().is_none() || target.dimensions() != (w, h) {
            if let Some(device) = self.render_device.device() {
                target.ensure_target(device, w, h);
            }
        }
        let input = self.unified_scene_input(w, h)?;
        self.render_device
            .render_scene_unified_zero_copy(&input, target)
    }

    /// Profile the loaded scene using hardware GPU timestamps, without reading frame pixels.
    pub fn profile_offscreen_unified(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<foreplay_render::unified_pipeline::UnifiedGpuProfileFrame, RenderHardwareError>
    {
        let input = self.unified_scene_input(width, height)?;
        self.render_device.profile_scene_unified(&input)
    }

    /// Present the current scene through the zero-readback raster pipeline.
    /// A supplied SH9 volume owns the diffuse lighting, including the baked sky and emitters.
    pub fn render_windowed_raster(
        &mut self,
        viewport: &mut ZeroCopyViewportBridge,
        scene: &mut HardwareSceneConfig,
    ) -> Result<UnifiedRenderFrameOutput, RenderHardwareError> {
        let (width, height) = viewport.dimensions();
        let mut input = self.unified_scene_input(width, height)?;
        std::mem::swap(&mut input.config.scene, scene);
        input.config.rays = UnifiedRayConfig::default();
        input.config.enable_ssgi = false;
        input.config.enable_ssr = false;
        input.config.enable_volumetric_fog = false;
        if input.config.scene.gi.lightmap_sh.is_some() {
            input.lights.clear();
        }
        let result = self
            .render_device
            .render_scene_unified_zero_copy(&input, viewport);
        std::mem::swap(&mut input.config.scene, scene);
        result
    }

    /// Build the unified render-frame input for one frame of the loaded scene: camera
    /// extraction, scene draws/lights, the owned Continuum producer frame, the default unified
    /// pipeline config (with `self.ray_config`), and the tick clock.
    ///
    /// Public so verification/parity harnesses can submit the **same** input to a chosen
    /// readback mode; e.g. apply
    /// [`UnifiedPipelineConfig::apply_zero_copy_shared_content_policy`] to the returned
    /// `input.config` before a BlockingCapture reference render so it shows the content subset
    /// the zero-copy path implements. The normal entrypoints
    /// ([`Self::render_offscreen_unified_hdr`], [`Self::render_offscreen_unified_zero_copy`])
    /// build this input with `UnifiedPipelineConfig::default()` flags unchanged.
    pub fn unified_scene_input(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<UnifiedRenderFrameInput, RenderHardwareError> {
        let w = width.max(1);
        let h = height.max(1);
        let aspect = (w as f32) / (h as f32);

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 5.0, 10.0), 60.0, aspect);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        for node in self.scene_tree.active_scene.nodes.values() {
            if node.class_name == "Camera3D" {
                let eye = extract_vec3_prop(node, "position").unwrap_or(cam.position);
                let target = extract_vec3_prop(node, "target").unwrap_or(Vec3::ZERO);
                // 0.5 degrees allows telephoto/scope lenses (and zoomed
                // inspection captures); the old 15 degree floor silently
                // widened them.
                let fov = extract_f32_prop(node, "fov")
                    .unwrap_or(60.0)
                    .clamp(0.5, 120.0);
                cam = PerspectiveCamera3D::new(eye, fov, aspect);
                cam.look_at(target, Vec3::Y);
                break;
            }
        }

        self.portable_personas.set_tissue_view(cam, h, false);
        self.portable_personas
            .update_lod_tiers(&self.scene_tree.active_scene, cam.position);

        let mut draw_items = self.roads.draws.clone();
        draw_items.extend(self.rocks.draws_for_view(&cam, height));
        draw_items.extend(self.flora.draws(&self.scene_tree.active_scene));
        let mut draw_extras = vec![UnifiedDrawExtras::default(); draw_items.len()];
        let mut imported_pbr_textures = Vec::new();
        let mut authored_grooms = Vec::new();
        let mut lights = Vec::new();

        for node in self.scene_tree.active_scene.nodes.values() {
            if let Some(draws) = self.portable_personas.draws(node, self.simulation_elapsed) {
                let start = draw_items.len();
                imported_pbr_textures.resize(start, None);
                for draw in draws {
                    draw_items.push(draw.item);
                    draw_extras.push(UnifiedDrawExtras {
                        sss_strength: draw.sss_strength,
                        ..UnifiedDrawExtras::default()
                    });
                    imported_pbr_textures.push(draw.maps);
                }
                if let Some(groom) = self
                    .portable_personas
                    .groom_draw(node, &draw_items[start..])
                    .map_err(RenderHardwareError::Execution)?
                {
                    authored_grooms.push(groom);
                }
                continue;
            }
            if rock_scene::is_rock(node) || flora_scene::is_flora(node) {
                continue;
            }
            match node.class_name.as_str() {
                foreplay_ir::road::ROAD_CLASS
                | foreplay_ir::road::ROAD_CROSSING_CLASS
                | foreplay_ir::terrain_recipe::TERRAIN_RECIPE_CLASS
                | foreplay_ir::CONTINUUM_EFFECT_NODE_CLASS
                | foreplay_ir::IGUAZU_EFFECT_NODE_CLASS => continue,
                "Camera3D" => continue,
                "DirectionalLight3D" => {
                    let dir = extract_vec3_prop(node, "direction")
                        .unwrap_or_else(|| Vec3::new(-0.5, -1.0, -0.5));
                    let col = extract_rgb_prop(node, "light_color").unwrap_or([1.0, 0.95, 0.9]);
                    let energy = extract_f32_prop(node, "light_energy").unwrap_or(2.0);
                    let shadow = extract_bool_prop(node, "shadow_enabled").unwrap_or(true);
                    lights.push(ClusteredLight3D::directional(
                        dir.to_array(),
                        col,
                        energy,
                        shadow,
                    ));
                    continue;
                }
                "OmniLight3D" => {
                    let pos =
                        extract_vec3_prop(node, "position").unwrap_or(Vec3::new(0.0, 3.0, 0.0));
                    let col = extract_rgb_prop(node, "light_color").unwrap_or([1.0, 0.95, 0.9]);
                    let energy = extract_f32_prop(node, "light_energy").unwrap_or(4.0);
                    let range = extract_f32_prop(node, "omni_range").unwrap_or(16.0);
                    let shadow = extract_bool_prop(node, "shadow_enabled").unwrap_or(true);
                    lights.push(ClusteredLight3D::point(
                        pos.to_array(),
                        col,
                        energy,
                        range,
                        shadow,
                    ));
                    continue;
                }
                "SpotLight3D" => {
                    let pos =
                        extract_vec3_prop(node, "position").unwrap_or(Vec3::new(0.0, 4.0, 0.0));
                    let dir = extract_vec3_prop(node, "direction").unwrap_or(Vec3::NEG_Y);
                    let col = extract_rgb_prop(node, "light_color").unwrap_or([1.0, 0.95, 0.9]);
                    let energy = extract_f32_prop(node, "light_energy").unwrap_or(6.0);
                    let range = extract_f32_prop(node, "spot_range").unwrap_or(20.0);
                    let outer = extract_f32_prop(node, "spot_angle")
                        .unwrap_or(35.0)
                        .to_radians();
                    let shadow = extract_bool_prop(node, "shadow_enabled").unwrap_or(true);
                    lights.push(ClusteredLight3D::spot(
                        pos.to_array(),
                        dir.to_array(),
                        col,
                        energy,
                        range,
                        outer * 0.65,
                        outer,
                        shadow,
                    ));
                    continue;
                }
                _ => {}
            }

            let pos = extract_vec3_prop(node, "position").unwrap_or(Vec3::ZERO);
            let scale = extract_vec3_prop(node, "scale")
                .or_else(|| extract_vec3_prop(node, "size"))
                .unwrap_or(Vec3::ONE);
            let color = extract_color_prop(node).unwrap_or([0.8, 0.2, 0.2, 1.0]);
            let roughness = extract_f32_prop(node, "roughness")
                .unwrap_or(0.4)
                .clamp(0.02, 1.0);
            let metallic = extract_f32_prop(node, "metallic")
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            let emission = extract_rgb_prop(node, "emission").unwrap_or([0.0, 0.0, 0.0]);
            let cast_shadows = extract_bool_prop(node, "cast_shadows").unwrap_or(true);

            let model = if node.class_name == "StaticBody3D" {
                let Some(shape) = StaticBox::from_node(node) else {
                    continue;
                };
                shape.model()
            } else {
                Mat4::from_translation(pos) * Mat4::from_scale(scale)
            };

            let mut item = if let Some((vertices, indices)) = extract_mesh_triangles(node, color) {
                HardwareDrawItem3D {
                    vertices,
                    indices,
                    model_matrix: Mat4::from_translation(pos) * Mat4::from_scale(scale),
                    albedo_color: color,
                    roughness,
                    metallic,
                    emission,
                    skin_palette_index: None,
                    cast_shadows,
                }
            } else {
                let mut cube = HardwareDrawItem3D::new_cube(1.0, model, color, roughness, metallic);
                cube.emission = emission;
                cube.cast_shadows = cast_shadows;
                cube
            };
            if emission.iter().any(|&v| v > 0.0) {
                item.emission = emission;
            }
            draw_items.push(item);
            draw_extras.push(UnifiedDrawExtras::default());
        }

        if draw_items.is_empty() {
            draw_items.push(HardwareDrawItem3D::new_cube(
                1.5,
                Mat4::IDENTITY,
                [0.2, 0.7, 0.9, 1.0],
                0.3,
                0.1,
            ));
            draw_extras.push(UnifiedDrawExtras::default());
        }

        if lights.is_empty() {
            lights.push(ClusteredLight3D::directional(
                [-0.5, -1.0, -0.5],
                [1.0, 0.95, 0.9],
                2.0,
                true,
            ));
        }

        let camera_position = cam.position;
        let mut input = UnifiedRenderFrameInput::new(w, h, cam);
        input.draw_items = draw_items;
        input.draw_item_extras = draw_extras;
        input.imported_pbr_textures = imported_pbr_textures;
        input.authored_grooms = authored_grooms;
        input.lights = lights;
        input.config = UnifiedPipelineConfig::default();
        input.config.rays = self.ray_config.clone();
        input.config.frame_index = self.tick_count as u32;
        if input.draw_item_extras.iter().any(|extra| extra.sss_strength > 0.0) {
            // Persona skin is the Player's only scattering surface. The pass
            // spreads taps over `scatter_width_mm`, so it must equal the
            // profile radius, and only part of each channel diffuses.
            let width = std::env::var("FOREPLAY_PERSONA_SKIN_SSS_MM")
                .ok()
                .and_then(|value| value.parse::<f32>().ok())
                .unwrap_or(PERSONA_SKIN_SSS_RADIUS_MM);
            input.config.sss_config.scatter_width_mm = width;
            input.config.sss_profiles = vec![foreplay_render::subsurface_taa::SssProfile::from_variances_with_strength(
                PERSONA_SKIN_SSS_SIGMA_MM,
                PERSONA_SKIN_SSS_RADIUS_MM,
                PERSONA_SKIN_SSS_STRENGTH,
            )];
        }
        input.config.time_seconds = (self.tick_count as f32) / 60.0;

        // Production Continuum producer: the runtime owns the authored effect for its whole
        // lifetime and asks it for this frame's input here. When enabled this sets
        // `particles: Some(seed with resident_state = true)`, so the cached unified renderer
        // seeds the cached `AdvancedParticlesGpuRunner` once and then steps its GPU-resident
        // state in place (only the small uniform block is uploaded per later frame).
        if let Some(producer) = self.continuum_particles.as_mut() {
            input.particles = producer.frame_input(camera_position, self.tick_count as u32);
        }

        // Production MatSynth trim material: the runtime owns the loaded, cached set and asks
        // it for this frame's one trim quad. `frame_draw` only clones the cached
        // `Arc<ImportedPbrTextures>` and builds four vertices -- no manifest parse, PNG hash,
        // decode or material rebuild happens here. The imported texture list is parallel to the
        // draw list: pad any existing slots with `None` (the renderer's "no imported maps"
        // meaning) so the appended quad's material lands at its own draw index.
        if let Some(trim) = self.trim_mip_tail_materials.as_mut() {
            if let Some(draw) = trim.frame_draw() {
                if input.draw_item_extras.len() < input.draw_items.len() {
                    input
                        .draw_item_extras
                        .resize(input.draw_items.len(), UnifiedDrawExtras::default());
                }
                if input.imported_pbr_textures.len() < input.draw_items.len() {
                    input.imported_pbr_textures.resize(input.draw_items.len(), None);
                }
                input.draw_items.push(draw.draw_item);
                input.draw_item_extras.push(UnifiedDrawExtras::default());
                input.imported_pbr_textures.push(Some(draw.material));
            }
        }

        Ok(input)
    }

    /// Returns a structured snapshot of the scene tree for the PIE inspector.
    pub fn scene_tree_snapshot(&self) -> (String, usize, Vec<DebugNodeSummary>) {
        let scene_name = self.scene_tree.active_scene.name.clone();
        let mut nodes = Vec::new();

        for (&id, ir_node) in &self.scene_tree.active_scene.nodes {
            let packed_id = (u64::from(id.generation.get()) << 32) | u64::from(id.index);
            let parent_id = ir_node
                .parent
                .map(|p| (u64::from(p.generation.get()) << 32) | u64::from(p.index));

            let child_count = self
                .scene_tree
                .active_scene
                .nodes
                .values()
                .filter(|n| n.parent == Some(id))
                .count();

            nodes.push(DebugNodeSummary {
                id: packed_id,
                name: ir_node.name.clone(),
                class_name: ir_node.class_name.clone(),
                parent_id,
                child_count,
                properties: ir_node.properties.clone(),
            });
        }

        (scene_name, nodes.len(), nodes)
    }

    /// Builds a live telemetry event payload.
    pub fn telemetry(&self) -> DebugEvent {
        DebugEvent::Telemetry {
            tick: self.tick_count,
            paused: self.paused,
            fps_estimate: self.fps_estimate,
            active_physics_bodies: self.physics_space.bodies.len(),
            active_coroutines: self.count_active_coroutines(),
            gpu_adapter: self.render_device.adapter_summary(),
            audio_backend: format!("{:?}", self.audio_driver.backend()),
            gdext_classes_registered: self.gdext_host.class_db.class_count(),
        }
    }

    pub fn is_paused(&self) -> bool {
        self.paused
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    pub fn feel_knobs(&self) -> &BTreeMap<String, f64> {
        &self.feel_knobs
    }

    pub fn set_feel_knob(&mut self, name: impl Into<String>, value: f64) {
        self.feel_knobs.insert(name.into(), value);
    }

    pub fn should_exit(&self) -> bool {
        self.should_exit
    }

    fn count_active_coroutines(&self) -> usize {
        self.node_scripts
            .values()
            .map(|b| b.vm.suspended_coroutines.len())
            .sum()
    }

    fn find_node_with_key(&self, target_packed_id: u64) -> Option<(NodeId, &IrNode)> {
        for (&id, node) in &self.scene_tree.active_scene.nodes {
            let packed = (u64::from(id.generation.get()) << 32) | u64::from(id.index);
            if packed == target_packed_id {
                return Some((id, node));
            }
        }
        None
    }

    fn find_node_with_key_mut(&mut self, target_packed_id: u64) -> Option<(NodeId, &mut IrNode)> {
        for (&id, node) in &mut self.scene_tree.active_scene.nodes {
            let packed = (u64::from(id.generation.get()) << 32) | u64::from(id.index);
            if packed == target_packed_id {
                return Some((id, node));
            }
        }
        None
    }

    /// Binds the Polyamour Live-Link TCP server to `addr` (e.g. `"127.0.0.1:0"`).
    pub fn bind_polyamour_live_link(&mut self, addr: &str) -> Result<SocketAddr, LiveLinkError> {
        let server = PolyamourLiveLinkServer::bind(addr)?;
        let local_addr = server.local_addr()?;
        self.polyamour_server = Some(server);
        Ok(local_addr)
    }

    /// Read-only reference to live Polyamour mesh states.
    #[must_use]
    pub fn live_polyamour_meshes(&self) -> &BTreeMap<NodeId, LivePolyamourNodeState> {
        &self.live_polyamour_meshes
    }

    /// Mutable reference to live Polyamour mesh states.
    pub fn live_polyamour_meshes_mut(&mut self) -> &mut BTreeMap<NodeId, LivePolyamourNodeState> {
        &mut self.live_polyamour_meshes
    }

    /// Resolves a 64-bit integer into a scene `NodeId`, matching packed ID or raw index.
    #[must_use]
    pub fn resolve_node_id(&self, packed_or_raw: u64) -> NodeId {
        for &id in self.scene_tree.active_scene.nodes.keys() {
            if pack_node_id(id) == packed_or_raw {
                return id;
            }
        }
        for &id in self.scene_tree.active_scene.nodes.keys() {
            if id.index as u64 == packed_or_raw {
                return id;
            }
        }
        unpack_node_id(packed_or_raw)
    }

    /// Polls incoming messages from connected Polyamour Live-Link clients, applying mesh deltas,
    /// hot-rebuilding colliders, and broadcasting acknowledgments.
    pub fn poll_polyamour_live_link(&mut self) -> usize {
        let Some(mut server) = self.polyamour_server.take() else {
            return 0;
        };

        let messages = server.poll_messages();
        let count = messages.len();

        for msg in messages {
            match msg {
                PolyLinkMessage::MeshDeltaSync {
                    node_id,
                    revision,
                    updated_vertices,
                    replaced_faces,
                    edge_tags,
                    face_tags,
                } => {
                    let target_id = self.resolve_node_id(node_id);

                    let state = self
                        .live_polyamour_meshes
                        .entry(target_id)
                        .or_insert_with(|| LivePolyamourNodeState::new(target_id, PolyMesh::new()));

                    let delta_msg = PolyLinkMessage::MeshDeltaSync {
                        node_id,
                        revision,
                        updated_vertices,
                        replaced_faces,
                        edge_tags: edge_tags.clone(),
                        face_tags: face_tags.clone(),
                    };
                    apply_mesh_delta(&mut state.mesh, &delta_msg);

                    for (edge, tag) in edge_tags {
                        state.attributes.tag_edge(edge, tag);
                    }
                    for (face, tag) in face_tags {
                        state.attributes.tag_face(face, tag);
                    }

                    state.compiled_bundle =
                        compile_polyamour_game_bundle(&state.mesh, &state.attributes);
                    state.revision = revision;

                    let tri = state.mesh.triangulate();
                    if let Some(node) = self.scene_tree.active_scene.nodes.get_mut(&target_id) {
                        node.properties.insert(
                            "mesh_vertex_count".into(),
                            IrValue::I64(state.mesh.positions.len() as i64),
                        );
                        node.properties.insert(
                            "mesh_triangle_count".into(),
                            IrValue::I64((tri.indices.len() / 3) as i64),
                        );
                        node.properties.insert(
                            "mesh_positions".into(),
                            IrValue::Array(
                                tri.positions
                                    .iter()
                                    .flat_map(|p| {
                                        [
                                            IrValue::F64(p.x as f64),
                                            IrValue::F64(p.y as f64),
                                            IrValue::F64(p.z as f64),
                                        ]
                                    })
                                    .collect(),
                            ),
                        );
                    }

                    hot_rebuild_node_collider(&mut self.physics_space, target_id, state);

                    let _ = server.broadcast(&PolyLinkMessage::Ack { revision });
                }
                PolyLinkMessage::OpenMeshInPolyamour { node_id, mesh, .. } => {
                    let target_id = self.resolve_node_id(node_id);
                    let poly_mesh = mesh.to_mesh();
                    let mut state = LivePolyamourNodeState::new(target_id, poly_mesh);
                    state.compiled_bundle =
                        compile_polyamour_game_bundle(&state.mesh, &state.attributes);

                    hot_rebuild_node_collider(&mut self.physics_space, target_id, &state);
                    self.live_polyamour_meshes.insert(target_id, state);

                    let _ = server.broadcast(&PolyLinkMessage::Ack { revision: 0 });
                }
                _ => {}
            }
        }

        self.polyamour_server = Some(server);
        count
    }

    /// Polls Polyamour Live-Link server until at least one message is received or `timeout` expires.
    pub fn poll_polyamour_live_link_timeout(&mut self, timeout: std::time::Duration) -> usize {
        let start = std::time::Instant::now();
        let mut total = 0;
        loop {
            let n = self.poll_polyamour_live_link();
            total += n;
            if total > 0 || start.elapsed() >= timeout {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        total
    }

    /// Evaluates runtime parametric modifiers and shape key morph targets on a live Polyamour node,
    /// re-evaluates semantic attributes, and hot-updates physics colliders in-place.
    pub fn update_parametric_polyamour_node(
        &mut self,
        node_id: NodeId,
        ops_v2: Option<&str>,
        morph_weights: &BTreeMap<String, f32>,
    ) -> Result<LivePolyamourStats, PolyamourRuntimeError> {
        let state = self
            .live_polyamour_meshes
            .get_mut(&node_id)
            .ok_or(PolyamourRuntimeError::NodeNotFound(node_id))?;

        let mut evaluated_mesh = state.base_mesh.clone();

        if !morph_weights.is_empty()
            && let Some(ref shape_keys) = state.shape_keys
        {
            let blended_positions = shape_keys.evaluate_blended_positions(morph_weights);
            if blended_positions.len() == evaluated_mesh.positions.len() {
                evaluated_mesh.positions = blended_positions;
            }
        }

        if let Some(script) = ops_v2 {
            let modifiers = parse_parametric_modifiers(script);
            evaluated_mesh = evaluate_modifier_stack(&evaluated_mesh, &modifiers);
        }

        state.mesh = evaluated_mesh;
        state.revision += 1;
        state.compiled_bundle = compile_polyamour_game_bundle(&state.mesh, &state.attributes);

        let tri = state.mesh.triangulate();
        if let Some(node) = self.scene_tree.active_scene.nodes.get_mut(&node_id) {
            node.properties.insert(
                "mesh_vertex_count".into(),
                IrValue::I64(state.mesh.positions.len() as i64),
            );
            node.properties.insert(
                "mesh_triangle_count".into(),
                IrValue::I64((tri.indices.len() / 3) as i64),
            );
            node.properties.insert(
                "mesh_positions".into(),
                IrValue::Array(
                    tri.positions
                        .iter()
                        .flat_map(|p| {
                            [
                                IrValue::F64(p.x as f64),
                                IrValue::F64(p.y as f64),
                                IrValue::F64(p.z as f64),
                            ]
                        })
                        .collect(),
                ),
            );
        }

        hot_rebuild_node_collider(&mut self.physics_space, node_id, state);

        let stats = LivePolyamourStats {
            node_id,
            vertex_count: state.mesh.positions.len(),
            face_count: state.mesh.faces.len(),
            triangle_count: tri.indices.len() / 3,
            grind_spline_count: state.compiled_bundle.grind_rail_splines.len(),
            has_trimesh_collider: !state.compiled_bundle.trimesh_collider.0.is_empty(),
            has_convex_collider: !state.compiled_bundle.convex_hull_points.is_empty(),
            revision: state.revision,
        };

        Ok(stats)
    }
}

/// Advances suspended coroutine timers on `vm`, keeping `live_node` synchronized with any
/// member mutations written when a coroutine resumes (without clobbering unrelated external
/// or physics updates to `live_node`).
fn tick_vm_timers_on_live_node(
    vm: &mut GdVm,
    live_node: &mut IrNode,
    dt: f64,
) -> Result<(), foreplay_gdscript::VmError> {
    let will_resume = vm.suspended_coroutines.values().any(|frame| {
        matches!(
            frame.await_target,
            foreplay_gdscript::AwaitTarget::Timer { remaining_sec } if remaining_sec - dt <= 0.0
        )
    });
    if !will_resume {
        return vm.tick_timers(dt).map(|_| ());
    }

    for (k, v) in &live_node.properties {
        if vm.member_vars.get(k) != Some(v) {
            vm.member_vars.insert(k.clone(), v.clone());
        }
    }
    if let Some(bound) = &mut vm.bound_node {
        for (k, v) in &live_node.properties {
            if bound.properties.get(k) != Some(v) {
                bound.properties.insert(k.clone(), v.clone());
            }
        }
    }

    let before = vm.member_vars.clone();
    let res = vm.tick_timers(dt).map(|_| ());
    for (k, v) in &vm.member_vars {
        if before.get(k) != Some(v) {
            live_node.properties.insert(k.clone(), v.clone());
            if let Some(bound) = &mut vm.bound_node {
                bound.properties.insert(k.clone(), v.clone());
            }
        }
    }
    res
}

fn extract_vec3_prop(node: &IrNode, prop: &str) -> Option<Vec3> {
    match node.properties.get(prop) {
        Some(IrValue::Vec3([x, y, z])) => Some(Vec3::new(*x, *y, *z)),
        _ => None,
    }
}

fn extract_color_prop(node: &IrNode) -> Option<[f32; 4]> {
    match node
        .properties
        .get("albedo_color")
        .or_else(|| node.properties.get("modulate"))
    {
        Some(IrValue::Color([r, g, b, a])) => Some([*r, *g, *b, *a]),
        _ => None,
    }
}

fn extract_rgb_prop(node: &IrNode, prop: &str) -> Option<[f32; 3]> {
    match node.properties.get(prop) {
        Some(IrValue::Color([r, g, b, _])) => Some([*r, *g, *b]),
        Some(IrValue::Vec3([r, g, b])) => Some([*r, *g, *b]),
        _ => None,
    }
}

/// Read additional exposure separately from the saved generation recipe.
pub fn surface_history(node: &IrNode) -> foreplay_render::weather_surface::history::SurfaceHistory {
    let read = |key| extract_f32_prop(node, key).unwrap_or(0.0);
    foreplay_render::weather_surface::history::SurfaceHistory::new(
        read("surface_wetness"),
        read("surface_stain"),
        read("surface_scorch"),
        read("surface_polish"),
    )
}

/// Update only exposure channels of a generated stone or tree. An unrelated
/// property with the same name blocks the entire write.
pub fn write_surface_history(
    node: &mut IrNode,
    history: foreplay_render::weather_surface::history::SurfaceHistory,
) -> bool {
    if !rock_scene::is_rock(node) && !flora_scene::is_flora(node) {
        return false;
    }
    let keys = ["surface_wetness", "surface_stain", "surface_scorch", "surface_polish"];
    if keys.iter().any(|key| node.properties.contains_key(*key) && extract_f32_prop(node, key).is_none()) {
        return false;
    }
    for (key, value) in keys.into_iter().zip(history.channels()) {
        if extract_f32_prop(node, key).unwrap_or(0.0) != value {
            node.properties.insert(key.into(), IrValue::F64(f64::from(value)));
        }
    }
    true
}

fn extract_f32_prop(node: &IrNode, prop: &str) -> Option<f32> {
    match node.properties.get(prop) {
        Some(IrValue::F64(v)) => Some(*v as f32),
        Some(IrValue::I64(v)) => Some(*v as f32),
        _ => None,
    }
}

fn extract_bool_prop(node: &IrNode, prop: &str) -> Option<bool> {
    match node.properties.get(prop) {
        Some(IrValue::Bool(v)) => Some(*v),
        _ => None,
    }
}

fn extract_mesh_triangles(
    node: &IrNode,
    color: [f32; 4],
) -> Option<(Vec<HardwareVertex3D>, Vec<u32>)> {
    let IrValue::Array(vals) = node.properties.get("mesh_positions")? else {
        return None;
    };
    let coords: Vec<f32> = vals
        .iter()
        .filter_map(|v| match v {
            IrValue::F64(x) => Some(*x as f32),
            IrValue::I64(x) => Some(*x as f32),
            _ => None,
        })
        .collect();
    let tri_count = coords.len() / 9;
    if tri_count == 0 {
        return None;
    }
    let mut vertices = Vec::with_capacity(tri_count * 3);
    let mut indices = Vec::with_capacity(tri_count * 3);
    for t in 0..tri_count {
        let base = t * 9;
        let p0 = Vec3::new(coords[base], coords[base + 1], coords[base + 2]);
        let p1 = Vec3::new(coords[base + 3], coords[base + 4], coords[base + 5]);
        let p2 = Vec3::new(coords[base + 6], coords[base + 7], coords[base + 8]);
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        let n_arr = if n.length_squared() > 1e-6 {
            n.to_array()
        } else {
            [0.0, 1.0, 0.0]
        };
        let v_start = vertices.len() as u32;
        for p in [p0, p1, p2] {
            vertices.push(HardwareVertex3D {
                position: p.to_array(),
                normal: n_arr,
                uv: [0.0, 0.0],
                color,
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        indices.extend_from_slice(&[v_start, v_start + 1, v_start + 2]);
    }
    Some((vertices, indices))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn player_runtime_initialization_and_headless_ticks() {
        let mut scene = IrScene::new("TestScene");
        let root_id = NodeId {
            generation: NonZeroU32::new(1).unwrap(),
            index: 0,
        };
        let mut root = create_ir_node(root_id, "Player", "RigidBody3D");
        root.properties
            .insert("position".into(), IrValue::Vec3([0.0, 10.0, 0.0]));
        scene.nodes.insert(root_id, root);

        let mut runtime = PlayerRuntime::new(scene);
        assert_eq!(runtime.tick_count, 0);
        assert_eq!(runtime.physics_space.bodies.len(), 1);

        let summary = runtime.run_headless_ticks(5, 1.0 / 60.0);
        assert_eq!(summary.tick, 5);
        assert!(!summary.paused);

        // Body should have fallen under gravity
        let body_pos = runtime.physics_space.get_body_position(root_id).unwrap();
        assert!(body_pos.y < 10.0, "Body should have fallen: {body_pos:?}");
    }

    #[test]
    fn feel_knobs_tuning_and_telemetry() {
        let scene = IrScene::new("KnobsScene");
        let mut runtime = PlayerRuntime::new(scene);

        assert!(runtime.feel_knobs().contains_key("jump_gravity"));
        runtime.set_feel_knob("jump_gravity", 30.0);
        assert_eq!(*runtime.feel_knobs().get("jump_gravity").unwrap(), 30.0);

        let telem = runtime.telemetry();
        match telem {
            DebugEvent::Telemetry {
                gpu_adapter,
                gdext_classes_registered,
                ..
            } => {
                assert!(!gpu_adapter.is_empty());
                assert!(gdext_classes_registered > 0);
            }
            _ => panic!("expected telemetry event"),
        }
    }

    #[test]
    fn breakpoint_suspension_via_ipc_debug_server() {
        let mut scene = IrScene::new("BpScene");
        let root_id = NodeId {
            generation: NonZeroU32::new(1).unwrap(),
            index: 0,
        };
        let mut root = create_ir_node(root_id, "PlayerNode", "Node3D");
        root.properties.insert(
            "script_source".into(),
            IrValue::String(
                "extends Node3D\n\
                var x = 1\n\
                func _process(delta: float):\n\
                    x += 1\n"
                    .into(),
            ),
        );
        root.properties.insert(
            "script_path".into(),
            IrValue::String("res://scripts/player.gd".into()),
        );
        scene.nodes.insert(root_id, root);

        let mut runtime = PlayerRuntime::new(scene);
        let addr = runtime
            .bind_debug_server("127.0.0.1:0")
            .expect("server binds");

        let mut client = crate::debug_ipc::DebugIpcClient::connect(addr).expect("client connects");

        // Set breakpoint at line 4
        client
            .send_command(&DebugCommand::SetBreakpoint {
                script_path: "res://scripts/player.gd".into(),
                line: 4,
                enabled: true,
            })
            .expect("send succeeds");
        runtime.poll_debug_ipc_timeout(std::time::Duration::from_millis(500));
        let reply = client.read_event().expect("read ack succeeds");
        assert!(matches!(reply, DebugEvent::Ack { .. }));

        // Step frame: should hit breakpoint and pause!
        let summary = runtime.step_frame(0.016);
        assert!(summary.paused);
        assert!(summary.hit_breakpoint.is_some());

        // Client reads PausedAtBreakpoint event
        let bp_event = client.read_event().expect("reads breakpoint event");
        match bp_event {
            DebugEvent::PausedAtBreakpoint {
                script_path, line, ..
            } => {
                assert_eq!(script_path, "res://scripts/player.gd");
                assert_eq!(line, 4);
            }
            other => panic!("expected PausedAtBreakpoint, got {other:?}"),
        }

        // Resume execution
        client
            .send_command(&DebugCommand::Resume)
            .expect("send resume succeeds");
        runtime.poll_debug_ipc_timeout(std::time::Duration::from_millis(500));
        let resume_reply = client.read_event().expect("resume ack succeeds");
        assert!(matches!(resume_reply, DebugEvent::Ack { .. }));
        assert!(!runtime.is_paused());
    }

    #[test]
    fn offscreen_hardware_render_scene_integration() {
        let mut scene = IrScene::new("RenderScene");
        let root_id = NodeId {
            generation: NonZeroU32::new(1).unwrap(),
            index: 0,
        };
        let mut root = create_ir_node(root_id, "Cube", "MeshInstance3D");
        root.properties
            .insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        root.properties
            .insert("albedo_color".into(), IrValue::Color([0.2, 0.8, 0.4, 1.0]));
        scene.nodes.insert(root_id, root);

        let mut runtime = PlayerRuntime::new(scene);
        let frame = runtime.render_rgba(128, 128).expect("render succeeds");

        assert_eq!(frame.width, 128);
        assert_eq!(frame.height, 128);
        assert_eq!(frame.rgba8.len(), 128 * 128 * 4);
        assert!(frame.telemetry.draw_calls > 0);
    }

    #[test]
    fn pause_and_step_single_frame() {
        let mut scene = IrScene::new("PauseTest");
        let root_id = NodeId {
            generation: NonZeroU32::new(1).unwrap(),
            index: 0,
        };
        let mut root = create_ir_node(root_id, "Box", "RigidBody3D");
        root.properties
            .insert("position".into(), IrValue::Vec3([0.0, 10.0, 0.0]));
        scene.nodes.insert(root_id, root);

        let mut runtime = PlayerRuntime::new(scene);
        runtime.set_paused(true);
        assert!(runtime.is_paused());

        let summary = runtime.step_frame(0.016);
        assert_eq!(
            summary.tick, 0,
            "Tick should not advance while paused via step_frame"
        );

        // Manually step one frame
        runtime.step_frame_internal(0.016);
        assert_eq!(runtime.tick_count, 1);
    }

    #[test]
    fn hot_reload_gdscript_via_ipc() {
        let mut scene = IrScene::new("HotReloadScene");
        let root_id = NodeId {
            generation: NonZeroU32::new(1).unwrap(),
            index: 0,
        };
        let packed_id = (u64::from(root_id.generation.get()) << 32) | u64::from(root_id.index);
        let mut root = create_ir_node(root_id, "Actor", "Node3D");
        root.properties.insert(
            "script_source".into(),
            IrValue::String("extends Node3D\nvar v = 1\n".into()),
        );
        root.properties.insert(
            "script_path".into(),
            IrValue::String("res://scripts/actor.gd".into()),
        );
        scene.nodes.insert(root_id, root);

        let mut runtime = PlayerRuntime::new(scene);
        let addr = runtime
            .bind_debug_server("127.0.0.1:0")
            .expect("server binds");
        let mut client = crate::debug_ipc::DebugIpcClient::connect(addr).expect("client connects");

        // Hot reload script with new variable
        client
            .send_command(&DebugCommand::HotReloadGdScript {
                node_id: packed_id,
                source: "extends Node3D\nvar v = 999\n".into(),
            })
            .expect("send hot reload");
        runtime.poll_debug_ipc_timeout(std::time::Duration::from_millis(500));
        let reply = client.read_event().expect("read reply");
        assert!(matches!(reply, DebugEvent::Ack { .. }));
    }

    #[test]
    fn offscreen_unified_hdr_with_rays_house_backends() {
        use foreplay_render::rays_house::RayBackendKind;

        let mut scene = IrScene::new("UnifiedHdrScene");
        let floor_id = NodeId {
            generation: NonZeroU32::new(1).unwrap(),
            index: 0,
        };
        let mut floor = create_ir_node(floor_id, "Floor", "MeshInstance3D");
        floor
            .properties
            .insert("position".into(), IrValue::Vec3([0.0, -0.5, 0.0]));
        floor
            .properties
            .insert("scale".into(), IrValue::Vec3([10.0, 1.0, 10.0]));
        floor
            .properties
            .insert("albedo_color".into(), IrValue::Color([0.8, 0.8, 0.8, 1.0]));
        floor
            .properties
            .insert("cast_shadows".into(), IrValue::Bool(false));
        scene.nodes.insert(floor_id, floor);

        let cube_id = NodeId {
            generation: NonZeroU32::new(1).unwrap(),
            index: 1,
        };
        let mut cube = create_ir_node(cube_id, "BlockerCube", "MeshInstance3D");
        cube.properties
            .insert("position".into(), IrValue::Vec3([0.0, 1.2, 0.0]));
        cube.properties
            .insert("albedo_color".into(), IrValue::Color([0.9, 0.25, 0.2, 1.0]));
        scene.nodes.insert(cube_id, cube);

        let sun_id = NodeId {
            generation: NonZeroU32::new(1).unwrap(),
            index: 2,
        };
        let mut sun = create_ir_node(sun_id, "Sun", "DirectionalLight3D");
        sun.properties
            .insert("direction".into(), IrValue::Vec3([-0.3, -1.0, -0.2]));
        sun.properties
            .insert("light_energy".into(), IrValue::F64(4.0));
        scene.nodes.insert(sun_id, sun);

        let cam_id = NodeId {
            generation: NonZeroU32::new(1).unwrap(),
            index: 3,
        };
        let mut cam = create_ir_node(cam_id, "Camera", "Camera3D");
        cam.properties
            .insert("position".into(), IrValue::Vec3([0.0, 3.0, 6.0]));
        cam.properties
            .insert("target".into(), IrValue::Vec3([0.0, 0.5, 0.0]));
        scene.nodes.insert(cam_id, cam);

        let mut runtime = PlayerRuntime::new(scene);
        assert!(!runtime.ray_config().any_enabled());

        // Legacy RGBA path remains backward compatible
        let legacy = runtime.render_rgba(64, 64).expect("legacy render_rgba");
        assert_eq!(legacy.rgba8.len(), 64 * 64 * 4);

        for backend in [
            RayBackendKind::ComputeCwbvh8,
            RayBackendKind::WgpuRayQuery,
            RayBackendKind::ComputeCwbvh8,
        ] {
            runtime.set_ray_config(UnifiedRayConfig {
                enable_rt_shadows: true,
                enable_restir_di: true,
                enable_rt_gi_bounce: true,
                enable_foreplay_denoiser: true,
                enable_foreplay_sr: false,
                backend,
                trace_resolution_scale: 0.5,
                enable_haar_nrc: false,
                enable_restir_pg: false,
                enable_dgf_clusters: false,
            });
            let out = runtime
                .render_offscreen_unified_hdr(64, 64)
                .expect("unified HDR render succeeds");
            assert_eq!(out.width, 64);
            assert_eq!(out.height, 64);
            assert_eq!(out.rgba8.len(), 64 * 64 * 4);
            assert_eq!(out.hdr_rgba32f.len(), 64 * 64 * 4);
            assert!(out.hdr_rgba32f.iter().all(|v| v.is_finite()));
            if runtime.render_device.is_hardware_accelerated() {
                assert!(out.used_hardware_gpu);
                assert!(out.rt_backend_used.is_some());
                assert!(out.rt_vram_bytes > 0);
            }
        }
    }

    /// Additive runtime trim-material path: the real `unified_scene_input` builder appends
    /// one quad bound to the `TrimMipTailMaterialSet`'s cached `Arc` without re-running the
    /// loader. No GPU draw is required to assert the frame-input wiring (the proof binary
    /// captures the GPU frame).
    #[test]
    fn trim_mip_tail_attachment_appends_cached_material_quad_to_unified_scene_input() {
        use crate::trim_mip_tail_materials::{TrimMipTailMaterialSet, TrimMipTailQuadPlacement};
        use foreplay_ir::trim_sheet::TrimSheetSpec;
        use std::sync::Arc;

        let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let fixture_dir = repo.join("docs/design/matsynth-trim-baseline-fixture");
        let manifest_path =
            repo.join("docs/design/matsynth-trim-mip-tail-contract-v1/mip_tail_manifest.json");
        let spec: TrimSheetSpec = serde_json::from_slice(
            &std::fs::read(fixture_dir.join("trim_sheet_spec.json")).expect("read fixture spec"),
        )
        .expect("parse fixture spec");
        let set = TrimMipTailMaterialSet::load(&manifest_path, Some(&spec))
            .expect("load trim material set");
        let region = "trim_top_red_plaster_weathered";
        let initial_verification = set.verification();
        let initial_ptr = Arc::as_ptr(&set.material(region).expect("region cached")) as usize;
        assert_eq!(set.len(), 12);

        let mut scene = IrScene::new("TrimRuntimeWiringTest");
        let mut cam = create_ir_node(
            NodeId {
                generation: NonZeroU32::new(1).unwrap(),
                index: 0,
            },
            "TrimCamera",
            "Camera3D",
        );
        cam.properties
            .insert("position".into(), IrValue::Vec3([0.0, 0.0, 5.2]));
        cam.properties
            .insert("target".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        cam.properties.insert("fov".into(), IrValue::F64(30.0));
        scene.nodes.insert(cam.id, cam);
        let mut sun = create_ir_node(
            NodeId {
                generation: NonZeroU32::new(1).unwrap(),
                index: 1,
            },
            "TrimKey",
            "DirectionalLight3D",
        );
        sun.properties
            .insert("direction".into(), IrValue::Vec3([0.58, -0.48, -0.66]));
        sun.properties
            .insert("light_energy".into(), IrValue::F64(3.4));
        scene.nodes.insert(sun.id, sun);

        let mut runtime = PlayerRuntime::new(scene);
        let baseline = runtime
            .unified_scene_input(256, 128)
            .expect("baseline input");
        let baseline_draws = baseline.draw_items.len();
        assert!(runtime.trim_mip_tail_materials().is_none());
        assert!(!runtime.select_trim_mip_tail_region(region));
        assert!(!runtime.set_trim_mip_tail_materials_enabled(true));

        let placement = TrimMipTailQuadPlacement {
            center: [0.0, 0.0, 0.0],
            width_m: 4.0,
            height_m: 1.0,
            yaw_radians: 0.0,
        };
        runtime.attach_trim_mip_tail_materials(set, placement);
        assert!(
            !runtime.trim_mip_tail_materials_enabled(),
            "attachment starts disabled"
        );
        assert_eq!(runtime.trim_mip_tail_region(), None);
        assert!(
            !runtime.set_trim_mip_tail_materials_enabled(true),
            "enable without a selected region must fail"
        );
        assert!(!runtime.select_trim_mip_tail_region("unknown_region"));
        assert!(runtime.select_trim_mip_tail_region(region));
        assert!(runtime.set_trim_mip_tail_materials_enabled(true));

        for _ in 0..3 {
            let input = runtime
                .unified_scene_input(256, 128)
                .expect("trim input");
            assert_eq!(input.draw_items.len(), baseline_draws + 1);
            assert_eq!(input.draw_item_extras.len(), input.draw_items.len());
            assert_eq!(input.imported_pbr_textures.len(), input.draw_items.len());
            let material = input
                .imported_pbr_textures
                .last()
                .expect("trim slot")
                .as_ref()
                .expect("trim material");
            assert_eq!(
                Arc::as_ptr(material) as usize,
                initial_ptr,
                "same cached Arc handed to the frame input on every frame"
            );
            let quad = input.draw_items.last().expect("trim quad");
            assert_eq!(quad.vertices.len(), 4);
            assert_eq!(quad.indices, vec![0, 1, 2, 0, 2, 3]);
            let set = runtime.trim_mip_tail_materials().expect("set still owned");
            assert_eq!(
                set.verification(),
                initial_verification,
                "loader counters unchanged: no reload happened"
            );
            assert_eq!(
                set.material(region).map(|m| Arc::as_ptr(&m) as usize),
                Some(initial_ptr)
            );
        }
        let stats = runtime.trim_mip_tail_runtime_stats().expect("stats");
        assert_eq!(stats.frames_considered, 3);
        assert_eq!(stats.frames_emitted, 3);
        assert_eq!(stats.material_arc_binds, 3);

        assert!(runtime.set_trim_mip_tail_materials_enabled(false));
        let off = runtime.unified_scene_input(256, 128).expect("off input");
        assert_eq!(off.draw_items.len(), baseline_draws);
        let stats = runtime.trim_mip_tail_runtime_stats().expect("stats");
        assert_eq!(stats.frames_considered, 4);
        assert_eq!(stats.frames_emitted, 3);
        assert_eq!(runtime.trim_mip_tail_region(), Some(region));
        assert!(runtime.clear_trim_mip_tail_region());
        assert_eq!(runtime.trim_mip_tail_region(), None);
        let detached = runtime
            .detach_trim_mip_tail_materials()
            .expect("detach returns attachment");
        assert!(runtime.trim_mip_tail_materials().is_none());
        assert_eq!(detached.materials().len(), 12);
    }

    // --------------------------------------------------------------------------------------
    // Scene-authored Continuum effect (`ContinuumEffect3D` node -> scene sync -> producer)
    // --------------------------------------------------------------------------------------

    fn continuum_100k_recipe_path() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
            "../../docs/design/continuum-100k-runtime-v1/\
             continuum.ember_shell.runtime_100k.v1.json",
        )
    }

    fn continuum_effect_node(
        index: u32,
        name: &str,
        recipe: foreplay_ir::ContinuumEffectRecipeSource,
    ) -> foreplay_ir::IrNode {
        foreplay_ir::ContinuumEffectNode {
            recipe,
            enabled: true,
            render_radius_scale: None,
        }
        .to_ir_node(NodeId::new(index, 1).unwrap(), name)
    }

    #[test]
    fn scene_continuum_effect_node_drives_the_runtime_producer_without_attach() {
        use foreplay_ir::{CONTINUUM_EFFECT_NODE_CLASS, CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY};

        let mut scene = IrScene::new("SceneContinuumNode");
        let stage = NodeId::new(0, 1).unwrap();
        scene
            .nodes
            .insert(stage, create_ir_node(stage, "EffectStage", "Node3D"));
        let effect_id = NodeId::new(1, 1).unwrap();
        let recipe_path = continuum_100k_recipe_path();
        let mut node = continuum_effect_node(
            effect_id.index,
            "EmberShell",
            foreplay_ir::ContinuumEffectRecipeSource::Path(
                recipe_path.to_string_lossy().into_owned(),
            ),
        );
        assert_eq!(node.class_name, CONTINUUM_EFFECT_NODE_CLASS);
        node.properties.insert(
            CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY.into(),
            IrValue::F64(f64::from(0.16_f32)),
        );
        scene.nodes.insert(effect_id, node);

        // The node (and its `continuum_recipe` ResourcePath property) survives .fscn save/load.
        let saved = scene.to_fscn_string();
        assert!(saved.contains("continuum_recipe = ResourcePath("));
        let scene = IrScene::from_fscn_str(&saved).expect("fscn roundtrip");

        // No attach_continuum_particle_effect / set_enabled call anywhere before this point.
        let mut runtime = PlayerRuntime::new(scene);
        assert_eq!(runtime.continuum_scene_error(), None);
        let binding = runtime
            .continuum_scene_binding()
            .expect("scene node resolved during PlayerRuntime::new")
            .clone();
        assert_eq!(binding.node_id, effect_id);
        assert_eq!(binding.node_name, "EmberShell");
        assert_eq!(
            binding.reference_kind(),
            crate::continuum_scene::ContinuumRecipeReferenceKind::AssetPath
        );
        assert_eq!(
            binding.resolved_recipe_path.as_deref(),
            Some(recipe_path.as_path())
        );
        assert_eq!(binding.recipe_id, "continuum.ember_shell.runtime_100k.v1");
        assert_eq!(
            binding.recipe_sha256,
            "8e8b1c6e27529bc35209f63853657496103b76380c02d7b5fc23117897e5696e"
        );
        let producer = runtime
            .continuum_particle_effect()
            .expect("scene-defined producer is owned by the runtime");
        assert!(producer.enabled(), "a scene effect node is enabled by default");
        assert_eq!(producer.particle_count(), 100_000);
        assert_eq!(producer.render_radius_scale(), 0.16);
        assert_eq!(
            producer.seed_sha256(),
            "7627d070c69b1f6d4c56efbd0747511b96a17eab85efa8088d3396a20f7b9c61"
        );
        assert_eq!(binding.seed_sha256, producer.seed_sha256());

        // unified_scene_input takes the producer from the runtime, as with the explicit attach.
        let input = runtime.unified_scene_input(64, 64).expect("scene input");
        let particles = input
            .particles
            .as_ref()
            .expect("enabled scene-defined producer sets UnifiedRenderFrameInput.particles");
        assert_eq!(particles.particles.len(), 100_000);
        assert!(particles.resident_state);
        assert_eq!(particles.render_radius_scale, 0.16);
        assert_eq!(
            input.draw_items.len(),
            1,
            "ContinuumEffect3D is skipped by the draw-item loop (only the fallback cube remains)"
        );

        // Removing the node and re-syncing drops the producer that came from it.
        runtime.scene_tree.active_scene.nodes.remove(&effect_id);
        assert!(!runtime.sync_continuum_effect_from_scene());
        assert!(runtime.continuum_particle_effect().is_none());
        assert!(runtime.continuum_scene_binding().is_none());
        assert!(runtime
            .unified_scene_input(64, 64)
            .expect("scene input")
            .particles
            .is_none());
    }

    #[test]
    fn scene_continuum_effect_node_resolves_res_paths_enabled_and_radius_properties() {
        use foreplay_ir::{
            CONTINUUM_EFFECT_ENABLED_PROPERTY, CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY,
        };

        let repo_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut scene = IrScene::new("ResPathContinuumNode");
        let effect_id = NodeId::new(0, 1).unwrap();
        let mut node = continuum_effect_node(
            effect_id.index,
            "EmberShellRes",
            foreplay_ir::ContinuumEffectRecipeSource::Path(
                "res://docs/design/continuum-100k-runtime-v1/\
                 continuum.ember_shell.runtime_100k.v1.json"
                    .into(),
            ),
        );
        node.properties
            .insert(CONTINUUM_EFFECT_ENABLED_PROPERTY.into(), IrValue::Bool(false));
        node.properties.insert(
            CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY.into(),
            IrValue::F64(f64::from(0.16_f32)),
        );
        scene.nodes.insert(effect_id, node);

        let mut runtime = PlayerRuntime::new(scene);
        // `PlayerRuntime::new` resolves against the process cwd, which is the crate directory
        // under `cargo test`; the explicit asset root below is the documented scene-sync hook.
        assert!(runtime.sync_continuum_effect_from_scene_at(&repo_root));
        let binding = runtime.continuum_scene_binding().expect("res:// binding");
        assert_eq!(
            binding.resolved_recipe_path.as_deref(),
            Some(
                repo_root
                    .join("docs/design/continuum-100k-runtime-v1/\
                          continuum.ember_shell.runtime_100k.v1.json")
                    .as_path()
            )
        );
        let producer = runtime.continuum_particle_effect().expect("producer");
        assert!(!producer.enabled(), "continuum_enabled = false is honoured");
        assert_eq!(producer.render_radius_scale(), 0.16);
        assert_eq!(producer.particle_count(), 100_000);
        assert!(
            runtime
                .unified_scene_input(32, 32)
                .expect("input")
                .particles
                .is_none(),
            "disabled scene-defined effect emits no particles"
        );

        // The existing enable API still toggles the scene-defined producer.
        assert!(runtime.set_continuum_particle_effect_enabled(true));
        assert!(runtime
            .unified_scene_input(32, 32)
            .expect("input")
            .particles
            .is_some());
    }

    #[test]
    fn scene_continuum_effect_node_supports_inline_recipe_and_fails_closed_on_bad_paths() {
        use foreplay_ir::CONTINUUM_EFFECT_RECIPE_PROPERTY;

        // Inline recipe JSON (the FloraRecipe idiom) resolves without any file I/O.
        let recipe = foreplay_ir::ContinuumRecipe::ember();
        let inline = foreplay_ir::ContinuumEffectNode::from_inline_recipe(&recipe).unwrap();
        let mut scene = IrScene::new("InlineContinuumNode");
        let effect_id = NodeId::new(0, 1).unwrap();
        scene
            .nodes
            .insert(effect_id, inline.to_ir_node(effect_id, "InlineEmber"));
        let mut runtime = PlayerRuntime::new(scene);
        assert_eq!(runtime.continuum_scene_error(), None);
        let binding = runtime.continuum_scene_binding().expect("inline binding");
        assert_eq!(
            binding.reference_kind(),
            crate::continuum_scene::ContinuumRecipeReferenceKind::InlineDocument
        );
        assert_eq!(binding.resolved_recipe_path, None);
        assert_eq!(runtime.continuum_particle_effect().unwrap().particle_count(), 160);
        assert_eq!(
            runtime.continuum_particle_effect().unwrap().recipe_id(),
            recipe.asset_id
        );

        // Bad path: the constructor must fail closed and record the error.
        let mut bad_scene = IrScene::new("BadContinuumNode");
        let bad_id = NodeId::new(0, 1).unwrap();
        let mut bad = continuum_effect_node(
            bad_id.index,
            "MissingRecipe",
            foreplay_ir::ContinuumEffectRecipeSource::Path(
                "res://no/such/continuum-recipe.json".into(),
            ),
        );
        bad.properties.insert(
            CONTINUUM_EFFECT_RECIPE_PROPERTY.into(),
            IrValue::ResourcePath("res://no/such/continuum-recipe.json".into()),
        );
        bad_scene.nodes.insert(bad_id, bad);
        let mut runtime = PlayerRuntime::new(bad_scene);
        assert!(runtime.continuum_particle_effect().is_none());
        assert!(runtime.continuum_scene_binding().is_none());
        let error = runtime
            .continuum_scene_error()
            .expect("bad scene recipe path is reported")
            .to_string();
        assert!(
            error.contains("res://no/such/continuum-recipe.json"),
            "{error}"
        );

        // The pre-existing explicit attach API is preserved: it still attaches and owns a producer
        // for scenes that declare no effect node.
        let embedded = crate::continuum_producer::ContinuumParticleProducer::from_embedded_recipe()
            .unwrap();
        runtime.attach_continuum_particle_effect(embedded);
        assert!(runtime.continuum_particle_effect().is_some());
        assert!(runtime.continuum_scene_binding().is_none());
        runtime.scene_tree.active_scene.nodes.remove(&bad_id);
        assert!(!runtime.sync_continuum_effect_from_scene());
        assert!(
            runtime.continuum_particle_effect().is_some(),
            "an explicit attach survives a no-node scene sync"
        );
    }

    #[test]
    fn player_runtime_headless_ticks_living_survival_spectral_gpu_and_crowd_end_to_end() {
        let mut scene = IrScene::new("LivingEndToEnd");
        let player_id = NodeId::new(1, 1).unwrap();
        let mut player = create_ir_node(player_id, "Hero", "RigidBody3D");
        player
            .properties
            .insert("position".into(), IrValue::Vec3([0.0, 2.0, 0.0]));
        scene.nodes.insert(player_id, player);

        let mut runtime = PlayerRuntime::new(scene);
        // Default runtime keeps all living/survival/persona attachments None (zero overhead).
        assert!(runtime.living_actor().is_none());
        assert!(runtime.living_crowd().is_none());
        assert!(runtime.last_vital_summary().is_none());
        assert!(runtime.survival_kernel().is_none());
        assert!(runtime.persona_pool().is_none());

        let kernel =
            crate::sim_bridge::LiveSurvivalKernel::from_spec(&crate::sim_bridge::HyperSurvivalSpec::canonical_hyper());
        assert!(kernel.latest_living_snapshot().is_none());
        runtime.attach_survival_kernel(kernel);
        runtime.set_survival_step_inputs(Some("Stamina"), -1.2, 1.0);
        runtime.attach_living_actor(crate::living_runtime::LivingPlayerActor::new(0.22));
        runtime.attach_living_crowd(crate::living_runtime::PlayerLivingRuntime::new_crowd(16));
        runtime.attach_persona_pool(
            crate::persona_runtime::PersonaRuntimePool::from_fernbank_or_synthetic(),
            Some("actor_male"),
        );

        // First headless tick warms up scratch buffers and steps the full pipeline.
        let first_summary = runtime.run_headless_ticks(1, 1.0 / 60.0);
        assert_eq!(first_summary.tick, 1);
        let body_cap_after_first = runtime.body_positions_scratch_capacity();
        assert!(body_cap_after_first >= 1);
        let persona_ptr_after_first = runtime
            .persona_pool()
            .unwrap()
            .resident("actor_male")
            .unwrap()
            .skin_optics_scratch_ptr_addr();

        // Run 19 more headless ticks and verify zero churn + full physiological/GPU/crowd coupling.
        let summary = runtime.run_headless_ticks(19, 1.0 / 60.0);
        assert_eq!(summary.tick, 20);
        assert_eq!(runtime.body_positions_scratch_capacity(), body_cap_after_first);
        assert_eq!(
            runtime
                .persona_pool()
                .unwrap()
                .resident("actor_male")
                .unwrap()
                .skin_optics_scratch_ptr_addr(),
            persona_ptr_after_first
        );

        let snap = runtime
            .survival_kernel()
            .unwrap()
            .latest_living_snapshot()
            .expect("survival kernel emitted SimLivingSnapshot");
        assert!(snap.heart_bpm.is_finite() && snap.heart_bpm > 120.0);
        assert!(snap.effort >= 0.8);

        let frame = runtime
            .latest_living_frame()
            .expect("living actor emitted LivingPlayerFrame");
        assert_eq!(frame.sim, snap);
        assert!(frame.face.muscles.jaw_open.is_finite());
        assert!(frame.face.spectral_skin.subsurface_radii_mm[0] > frame.face.spectral_skin.subsurface_radii_mm[1]);
        assert!(frame.face.spectral_skin.subsurface_radii_mm[1] >= frame.face.spectral_skin.subsurface_radii_mm[2]);
        assert!(frame.face.spectral_skin.subsurface_radii_mm[2] > 0.0);

        let dispatch = runtime
            .latest_persona_dispatch()
            .expect("persona pool emitted GPU dispatch");
        assert!(
            dispatch.uniforms.has_spectral_optics(),
            "SkinWgslUniforms must have non-zero .w spectral lanes"
        );
        let mfp = dispatch.uniforms.spectral_burley_mfp_mm();
        assert!(mfp[0] > mfp[1] && mfp[1] >= mfp[2] && mfp[2] > 0.0);
        assert!(dispatch.uniforms.spectral_roughness() > 0.0);

        let crowd_stats = runtime
            .latest_crowd_stats()
            .expect("4-species crowd emitted CrowdStepStats");
        assert_eq!(crowd_stats.total_agents, 16);
        let vital_summary = runtime
            .last_vital_summary()
            .expect("living crowd surfaced VitalStepSummary");
        assert_eq!(vital_summary.lanes_stepped, 16);
        assert_eq!(vital_summary.finite_lanes, 16);
        assert!(vital_summary.dt_valid);
        assert!(vital_summary.effective_dt_s > 0.0);
        assert!(vital_summary.min_sp_o2 > 0.8);
        assert_eq!(
            Some(vital_summary),
            runtime.living_crowd().map(|c| c.last_vital_summary())
        );
        let crowd = runtime.living_crowd().unwrap();
        let vitals = crowd.vitals();
        assert_eq!(vitals.len(), 16);
        for i in 0..16 {
            assert!(vitals.heart_bpm[i].is_finite());
            assert!(vitals.core_temp_c[i].is_finite());
            assert!(vitals.sp_o2[i].is_finite());
            let out = crowd.crowd().agent_body_output(i).expect("agent body output");
            assert!(out.iter().all(|v| v.is_finite()));
        }

        // Trigger hypoxia on the live actor and verify cyanosis propagates straight into GPU uniforms.
        runtime
            .living_actor_mut()
            .unwrap()
            .set_hypoxia_spo2(Some(0.70));
        let _ = runtime.run_headless_ticks(1, 1.0 / 60.0);
        let hypoxic_dispatch = runtime.latest_persona_dispatch().unwrap();
        assert!(
            hypoxic_dispatch.uniforms.spectral_cyanosis() > 0.25,
            "expected hypoxia cyanosis in GPU uniforms > 0.25, got {}",
            hypoxic_dispatch.uniforms.spectral_cyanosis()
        );
    }

    #[test]
    fn player_runtime_society_runtime_steps_deterministically_and_guards_dt() {
        let make_society = || {
            let ledger = foreplay_eris::society::SupplyLedger::new(100_000, 50_000, 50_000, 100);
            let mut soc = crate::society_runtime::SocietyRuntime::new(16, 4, ledger, 0x50C1_E771);
            assert_eq!(soc.seed_commuters(12), 12);
            let incident = foreplay_eris::society::HostIncident::Crash {
                edge: 0,
                driver: 1,
                severity_u8: 5,
            };
            assert!(matches!(soc.report_incident(incident), Some((_, Some(_)))));
            soc
        };

        let mut rt_a = PlayerRuntime::new_headless(IrScene::new("SocietyUnitA"));
        assert!(rt_a.society_runtime().is_none());
        assert!(rt_a.latest_society_receipt().is_none());
        for bad_dt in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0] {
            let _ = rt_a.step_frame(bad_dt);
            assert!(rt_a.latest_society_receipt().is_none());
        }

        rt_a.attach_society_runtime(make_society());
        assert!(rt_a.society_runtime().is_some());
        assert!(rt_a.latest_society_receipt().is_none());

        let mut rt_b = PlayerRuntime::new_headless(IrScene::new("SocietyUnitB"));
        rt_b.attach_society_runtime(make_society());

        let _ = rt_a.run_headless_ticks(4, 15.0);
        let _ = rt_b.run_headless_ticks(4, 15.0);
        let r_a = *rt_a
            .latest_society_receipt()
            .expect("receipt after stepping attached society");
        let r_b = *rt_b
            .latest_society_receipt()
            .expect("deterministic peer receipt");
        assert_eq!(r_a, r_b);
        assert_eq!(r_a.ledger_delta_cents, 0);
        assert!(r_a.active_memes >= 1);
        assert!(r_a.barge_in_count >= 1);
        assert!(r_a.ambient_db_spl.is_finite());
        assert!(r_a.mean_congestion.is_finite() && r_a.mean_congestion >= 0.0);
        assert!(r_a.crowd_murmur_rms.is_finite() && r_a.crowd_murmur_rms >= 0.0);
        assert!(r_a.sim_price_multiplier.is_finite() && r_a.sim_price_multiplier >= 1.0);

        for bad_dt in [0.0, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let _ = rt_a.step_frame(bad_dt);
            assert_eq!(rt_a.latest_society_receipt(), Some(&r_a));
        }

        let _ = rt_a.step_frame(3_600.0);
        let r_next = *rt_a.latest_society_receipt().expect("receipt after hour step");
        assert_ne!(r_next.checksum, r_a.checksum);
        assert_eq!(r_next.hour, (r_a.hour + 1) % 24);
        assert!(r_next.ambient_db_spl.is_finite());
    }

    #[test]
    fn gdscript_mutations_persist_in_live_scene_ready_process_and_physics() {
        let mut scene = IrScene::new("LiveGdScriptScene");
        let node_id = NodeId::new(1, 1).unwrap();
        let mut node = create_ir_node(node_id, "Mover", "Node3D");
        node.properties
            .insert("position".into(), IrValue::Vec3([0.0, 1.0, 0.0]));
        node.properties.insert(
            "script_source".into(),
            IrValue::String(
                "\
extends Node3D
var ready_flag: int = 0
var phys_ticks: int = 0
var score: int = 0
func _ready():
    ready_flag = 1
func _physics_process(delta: float):
    phys_ticks += 1
    position.x += delta * 2.0
func _process(delta: float):
    score += 1
"
                .into(),
            ),
        );
        node.properties.insert(
            "script_path".into(),
            IrValue::String("res://scripts/mover.gd".into()),
        );
        scene.nodes.insert(node_id, node);

        let mut runtime = PlayerRuntime::new_headless(scene);

        // `_ready()` mutation must already be persisted in the live scene node.
        let live_after_boot = runtime
            .scene_tree
            .active_scene
            .nodes
            .get(&node_id)
            .expect("live node exists");
        assert_eq!(
            live_after_boot.properties.get("ready_flag"),
            Some(&IrValue::I64(1)),
            "_ready() mutation must persist on the live IrNode"
        );

        let summary = runtime.run_headless_ticks(10, 0.1);
        assert_eq!(summary.nodes_processed, 1);

        let live_after_ticks = runtime
            .scene_tree
            .active_scene
            .nodes
            .get(&node_id)
            .expect("live node exists");
        assert_eq!(
            live_after_ticks.properties.get("phys_ticks"),
            Some(&IrValue::I64(10))
        );
        assert_eq!(
            live_after_ticks.properties.get("score"),
            Some(&IrValue::I64(10))
        );
        let pos = extract_vec3_prop(live_after_ticks, "position").expect("position vec3");
        assert!(
            (pos.x - 2.0).abs() < 1e-4,
            "expected position.x == 2.0 from real-node GDScript mutation, got {pos:?}"
        );

        // ECS transform must also reflect GDScript position mutation.
        let entity = runtime.scene_tree.ir_to_entity[&node_id];
        let ecs_tf = runtime
            .scene_tree
            .world
            .get::<foreplay_core::ForeplayTransform3D>(entity)
            .expect("ForeplayTransform3D synced");
        assert!((ecs_tf.translation.x - 2.0).abs() < 1e-4);

        // `attach_gdscript` must also run `_ready()` directly on the live scene node.
        let packed = pack_node_id(node_id);
        runtime
            .attach_gdscript(
                packed,
                "res://scripts/attached.gd",
                "extends Node3D\nvar attached_ok: int = 0\nfunc _ready():\n    attached_ok = 99\n",
            )
            .expect("attach succeeds");
        assert_eq!(
            runtime.scene_tree.active_scene.nodes[&node_id]
                .properties
                .get("attached_ok"),
            Some(&IrValue::I64(99))
        );

        // Deleting the node from the live scene must not panic on subsequent ticks.
        runtime.scene_tree.active_scene.nodes.remove(&node_id);
        let after_delete = runtime.step_frame(0.016);
        assert_eq!(after_delete.nodes_processed, 0);
        assert!(after_delete.hit_breakpoint.is_none());
    }

    #[test]
    fn breakpoint_matching_requires_exact_script_path_and_executable_line() {
        let mut scene = IrScene::new("ExactBpScene");
        let node_id = NodeId::new(2, 1).unwrap();
        let mut node = create_ir_node(node_id, "Actor", "Node3D");
        let src = "\
extends Node3D
# comment line
var ticks: int = 0
func _ready():
    ticks = 10
func unused_fn():
    ticks = 999
func helper():
    ticks += 2
func _physics_process(delta: float):
    helper()
func _process(delta: float):
    ticks += 1
";
        node.properties
            .insert("script_source".into(), IrValue::String(src.into()));
        node.properties.insert(
            "script_path".into(),
            IrValue::String("res://scripts/actor.gd".into()),
        );
        scene.nodes.insert(node_id, node);

        let mut runtime = PlayerRuntime::new_headless(scene);
        let addr = runtime
            .bind_debug_server("127.0.0.1:0")
            .expect("server binds");
        let mut client = crate::debug_ipc::DebugIpcClient::connect(addr).expect("client connects");

        let send_and_recv = |client: &mut crate::debug_ipc::DebugIpcClient,
                             rt: &mut PlayerRuntime,
                             cmd: &DebugCommand|
         -> DebugEvent {
            client.send_command(cmd).expect("send");
            rt.poll_debug_ipc_timeout(std::time::Duration::from_millis(500));
            client.read_event().expect("read")
        };

        // Line 0 is invalid (1-based line numbers)
        let err_zero = send_and_recv(
            &mut client,
            &mut runtime,
            &DebugCommand::SetBreakpoint {
                script_path: "res://scripts/actor.gd".into(),
                line: 0,
                enabled: true,
            },
        );
        assert!(matches!(err_zero, DebugEvent::Error { .. }));

        // Non-matching breakpoints: wrong path, comment (2), var decl (3), _ready body (5),
        // unused_fn (7), out-of-range (999) — NONE of these may fire on tick!
        for (path, line) in [
            ("res://scripts/other.gd", 13),
            ("res://scripts/actor.gd", 2),
            ("res://scripts/actor.gd", 3),
            ("res://scripts/actor.gd", 5),
            ("res://scripts/actor.gd", 7),
            ("res://scripts/actor.gd", 999),
        ] {
            let ack = send_and_recv(
                &mut client,
                &mut runtime,
                &DebugCommand::SetBreakpoint {
                    script_path: path.into(),
                    line,
                    enabled: true,
                },
            );
            assert!(matches!(ack, DebugEvent::Ack { .. }));
        }

        let no_hit = runtime.step_frame(0.016);
        assert!(!no_hit.paused, "non-executable / wrong-path breakpoints must not pause");
        assert!(no_hit.hit_breakpoint.is_none());
        // Full tick ran: ready(10) + helper(+2) + process(+1) = 13
        assert_eq!(
            runtime.scene_tree.active_scene.nodes[&node_id]
                .properties
                .get("ticks"),
            Some(&IrValue::I64(13))
        );

        // Now set breakpoint on line 9 (inside helper(), transitively called by _physics_process)
        let ack9 = send_and_recv(
            &mut client,
            &mut runtime,
            &DebugCommand::SetBreakpoint {
                script_path: "res://scripts/actor.gd".into(),
                line: 9,
                enabled: true,
            },
        );
        assert!(matches!(ack9, DebugEvent::Ack { .. }));

        let hit_phys = runtime.step_frame(0.016);
        assert!(hit_phys.paused);
        assert_eq!(
            hit_phys.hit_breakpoint,
            Some((pack_node_id(node_id), "res://scripts/actor.gd".into(), 9))
        );
        // Pre-tick suspension: _physics_process and _process did NOT run yet, so ticks stays 13.
        assert_eq!(
            runtime.scene_tree.active_scene.nodes[&node_id]
                .properties
                .get("ticks"),
            Some(&IrValue::I64(13))
        );
        match client.read_event().expect("read bp event") {
            DebugEvent::PausedAtBreakpoint {
                script_path,
                line,
                locals,
                call_stack,
                ..
            } => {
                assert_eq!(script_path, "res://scripts/actor.gd");
                assert_eq!(line, 9);
                assert_eq!(locals.get("ticks"), Some(&IrValue::I64(13)));
                assert!(call_stack.iter().any(|f| f.contains("helper")));
                assert!(call_stack.iter().any(|f| f.contains("_physics_process")));
            }
            other => panic!("expected PausedAtBreakpoint, got {other:?}"),
        }

        // Disable line 9, enable line 13 (inside _process), resume and step
        let _ = send_and_recv(
            &mut client,
            &mut runtime,
            &DebugCommand::SetBreakpoint {
                script_path: "res://scripts/actor.gd".into(),
                line: 9,
                enabled: false,
            },
        );
        let _ = send_and_recv(
            &mut client,
            &mut runtime,
            &DebugCommand::SetBreakpoint {
                script_path: "res://scripts/actor.gd".into(),
                line: 13,
                enabled: true,
            },
        );
        let _ = send_and_recv(&mut client, &mut runtime, &DebugCommand::Resume);

        let hit_proc = runtime.step_frame(0.016);
        assert!(hit_proc.paused);
        assert_eq!(
            hit_proc.hit_breakpoint,
            Some((pack_node_id(node_id), "res://scripts/actor.gd".into(), 13))
        );
        // _physics_process ran (13 + 2 = 15), then pre-_process breakpoint suspended before +1!
        assert_eq!(
            runtime.scene_tree.active_scene.nodes[&node_id]
                .properties
                .get("ticks"),
            Some(&IrValue::I64(15))
        );
        match client.read_event().expect("read process bp event") {
            DebugEvent::PausedAtBreakpoint {
                line,
                locals,
                call_stack,
                ..
            } => {
                assert_eq!(line, 13);
                assert_eq!(locals.get("ticks"), Some(&IrValue::I64(15)));
                assert!(call_stack.iter().any(|f| f.contains("_process")));
            }
            other => panic!("expected PausedAtBreakpoint, got {other:?}"),
        }
    }

    #[test]
    fn ipc_runtime_rejects_unauthenticated_mutating_commands_and_surfaces_errors() {
        let mut scene = IrScene::new("AuthGuardScene");
        let node_id = NodeId::new(3, 1).unwrap();
        let packed_id = pack_node_id(node_id);
        let mut node = create_ir_node(node_id, "Guarded", "Node3D");
        node.properties.insert(
            "script_source".into(),
            IrValue::String("extends Node3D\nvar guard_val: int = 1\n".into()),
        );
        scene.nodes.insert(node_id, node);

        let mut runtime = PlayerRuntime::new_headless(scene);
        // Non-loopback bind must be rejected by default
        let non_loopback = runtime.bind_debug_server("0.0.0.0:0");
        assert!(matches!(
            non_loopback,
            Err(DebugIpcError::NonLoopbackBindRejected(_))
        ));

        let addr = runtime
            .bind_debug_server("127.0.0.1:0")
            .expect("loopback bind succeeds");
        let token = runtime
            .debug_session_token()
            .expect("session token generated")
            .to_owned();

        // Unauthenticated client cannot HotReloadGdScript or Shutdown
        let mut unauth =
            crate::debug_ipc::DebugIpcClient::connect_unauthenticated(addr).expect("connect");
        unauth
            .send_command(&DebugCommand::HotReloadGdScript {
                node_id: packed_id,
                source: "extends Node3D\nvar guard_val: int = 666\nfunc _ready():\n    guard_val = 666\n".into(),
            })
            .expect("send");
        runtime.poll_debug_ipc_timeout(std::time::Duration::from_millis(500));
        let hot_reply = unauth.read_event().expect("receives Error event");
        assert!(matches!(hot_reply, DebugEvent::Error { .. }));
        assert!(matches!(
            runtime.last_debug_ipc_error(),
            Some(DebugIpcError::Unauthorized(_))
        ));
        assert_ne!(
            runtime.scene_tree.active_scene.nodes[&node_id]
                .properties
                .get("guard_val"),
            Some(&IrValue::I64(666))
        );

        unauth
            .send_command(&DebugCommand::Shutdown)
            .expect("send shutdown");
        runtime.poll_debug_ipc_timeout(std::time::Duration::from_millis(500));
        let shut_reply = unauth.read_event().expect("receives Error event");
        assert!(matches!(shut_reply, DebugEvent::Error { .. }));
        assert!(!runtime.should_exit());
        drop(unauth);

        // Authenticated client succeeds on HotReloadGdScript (persisting _ready() into live node),
        // rejects NaN feel knob, and executes Shutdown.
        let mut authed =
            crate::debug_ipc::DebugIpcClient::connect_with_token(addr, token).expect("connect");
        authed
            .send_command(&DebugCommand::HotReloadGdScript {
                node_id: packed_id,
                source: "extends Node3D\nvar guard_val: int = 0\nfunc _ready():\n    guard_val = 77\n"
                    .into(),
            })
            .expect("send authed hot reload");
        runtime.poll_debug_ipc_timeout(std::time::Duration::from_millis(500));
        assert!(matches!(
            authed.read_event().expect("read"),
            DebugEvent::Ack { .. }
        ));
        assert_eq!(
            runtime.scene_tree.active_scene.nodes[&node_id]
                .properties
                .get("guard_val"),
            Some(&IrValue::I64(77))
        );

        authed
            .send_command(&DebugCommand::SetFeelKnob {
                name: "jump_gravity".into(),
                value: f64::NAN,
            })
            .expect("send nan knob");
        runtime.poll_debug_ipc_timeout(std::time::Duration::from_millis(500));
        assert!(matches!(
            authed.read_event().expect("read"),
            DebugEvent::Error { .. }
        ));

        authed
            .send_command(&DebugCommand::Shutdown)
            .expect("send authed shutdown");
        runtime.poll_debug_ipc_timeout(std::time::Duration::from_millis(500));
        assert!(matches!(
            authed.read_event().expect("read"),
            DebugEvent::Ack { .. }
        ));
        assert!(runtime.should_exit());
    }

    #[test]
    fn resumed_coroutine_mutations_persist_to_live_node_without_clobbering_external_props() {
        let mut scene = IrScene::new("CoroutineSyncScene");
        let node_id = NodeId::new(4, 1).unwrap();
        let mut node = create_ir_node(node_id, "TimerActor", "Node3D");
        let src = "\
extends Node3D
var ready_done: int = 0
var seen_by_process: int = 0
func _ready():
    await create_timer(0.05).timeout
    ready_done = 42
    position.x = 7.0
func _process(delta: float):
    seen_by_process = ready_done
";
        node.properties
            .insert("script_source".into(), IrValue::String(src.into()));
        node.properties.insert(
            "script_path".into(),
            IrValue::String("res://scripts/timer_actor.gd".into()),
        );
        node.properties
            .insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        node.properties
            .insert("external_hp".into(), IrValue::I64(100));
        scene.nodes.insert(node_id, node);

        let mut runtime = PlayerRuntime::new_headless(scene);
        // Simulate external mutation while the coroutine is awaiting its timer.
        runtime
            .scene_tree
            .active_scene
            .nodes
            .get_mut(&node_id)
            .expect("node exists")
            .properties
            .insert("external_hp".into(), IrValue::I64(55));

        // Before timer expires: coroutine is suspended, values stay at initial state.
        let s1 = runtime.step_frame(0.02);
        assert_eq!(s1.active_coroutines, 1);
        assert_eq!(
            runtime.scene_tree.active_scene.nodes[&node_id]
                .properties
                .get("ready_done"),
            Some(&IrValue::I64(0))
        );
        assert_eq!(
            runtime.scene_tree.active_scene.nodes[&node_id]
                .properties
                .get("external_hp"),
            Some(&IrValue::I64(55))
        );

        // Timer expires on this frame: resumed mutations MUST reach `live_node`, `_process`,
        // and ECS transform before `_process` imports live-node properties — and must NOT
        // clobber `external_hp`.
        let s2 = runtime.step_frame(0.05);
        assert_eq!(s2.active_coroutines, 0);
        let props = &runtime.scene_tree.active_scene.nodes[&node_id].properties;
        assert_eq!(props.get("ready_done"), Some(&IrValue::I64(42)));
        assert_eq!(props.get("seen_by_process"), Some(&IrValue::I64(42)));
        assert_eq!(props.get("external_hp"), Some(&IrValue::I64(55)));
        assert_eq!(props.get("position"), Some(&IrValue::Vec3([7.0, 0.0, 0.0])));

        let entity = runtime.scene_tree.ir_to_entity[&node_id];
        let tf = runtime
            .scene_tree
            .world
            .get::<foreplay_core::ForeplayTransform3D>(entity)
            .expect("transform exists");
        assert!((tf.translation.x - 7.0).abs() < 1e-5);

        // Subsequent frames keep the resumed value instead of reverting to stale 0.
        let _ = runtime.step_frame(0.016);
        let props_after = &runtime.scene_tree.active_scene.nodes[&node_id].properties;
        assert_eq!(props_after.get("ready_done"), Some(&IrValue::I64(42)));
        assert_eq!(props_after.get("seen_by_process"), Some(&IrValue::I64(42)));
    }

    #[test]
    #[ignore]
    fn bench_w14a_player() {
        use std::hint::black_box;
        use std::time::Instant;

        // ------------------------------------------------------------------
        // 1. GDScript Node Tick Throughput: BEFORE (node_dummy) vs AFTER (real live IrNode)
        // ------------------------------------------------------------------
        const NODE_COUNT: usize = 16;
        const TICKS: usize = 10_000;
        const TOTAL_NODE_TICKS: usize = NODE_COUNT * TICKS;
        const DT: f32 = 1.0 / 60.0;

        let script_src = "\
extends Node3D
var score: int = 0
func _process(delta: float):
    score += 1
    position.x += delta * 2.0
";

        let make_scene = || {
            let mut scene = IrScene::new("BenchW14A");
            for i in 0..NODE_COUNT {
                let id = NodeId::new(i as u32, 1).expect("valid id");
                let mut node = create_ir_node(id, format!("Agent{i}"), "Node3D");
                node.properties
                    .insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
                node.properties
                    .insert("script_source".into(), IrValue::String(script_src.into()));
                node.properties.insert(
                    "script_path".into(),
                    IrValue::String(format!("res://scripts/agent_{i}.gd")),
                );
                scene.nodes.insert(id, node);
            }
            scene
        };

        // BEFORE baseline: exact pre-fix loop (allocates node_dummy + calls tick_timers +
        // unimplemented step_physics_process + step_process, discarding every mutation).
        let mut before_vms: Vec<(NodeId, GdVm)> = (0..NODE_COUNT)
            .map(|i| {
                let id = NodeId::new(i as u32, 1).expect("valid id");
                let mut vm = GdVm::from_source(script_src).expect("compile");
                let mut init = create_ir_node(id, format!("Agent{i}"), "Node3D");
                let _ = vm.ready(&mut init);
                (id, vm)
            })
            .collect();

        let t0 = Instant::now();
        let mut before_checksum = 0usize;
        for _ in 0..TICKS {
            for (node_key, vm) in &mut before_vms {
                let mut node_dummy = create_ir_node(*node_key, "Node", "Node3D");
                let _ = vm.tick_timers(black_box(f64::from(DT)));
                let _ = vm.step_physics_process(black_box(f64::from(DT)), &mut node_dummy);
                let _ = vm.step_process(black_box(f64::from(DT)), &mut node_dummy);
                before_checksum = before_checksum.wrapping_add(node_dummy.properties.len());
            }
        }
        let before_gd_ns = t0.elapsed().as_nanos() as f64;
        black_box(before_checksum);

        // AFTER path: real PlayerRuntime::step_gdscript_nodes operating on live IrNodes
        let mut runtime = PlayerRuntime::new_headless(make_scene());
        let t1 = Instant::now();
        let mut after_processed = 0usize;
        for _ in 0..TICKS {
            let (n, bp, _) = runtime.step_gdscript_nodes(black_box(DT));
            after_processed += n;
            debug_assert!(bp.is_none());
        }
        let after_gd_ns = t1.elapsed().as_nanos() as f64;
        assert_eq!(after_processed, TOTAL_NODE_TICKS);

        // Verify live mutations persisted in scene
        let sample_id = NodeId::new(0, 1).expect("valid id");
        let sample_node = &runtime.scene_tree.active_scene.nodes[&sample_id];
        assert_eq!(
            sample_node.properties.get("score"),
            Some(&IrValue::I64(TICKS as i64))
        );
        let sample_pos = extract_vec3_prop(sample_node, "position").expect("position");
        assert!(sample_pos.x > 300.0);

        let before_gd_per_op = before_gd_ns / (TOTAL_NODE_TICKS as f64);
        let after_gd_per_op = after_gd_ns / (TOTAL_NODE_TICKS as f64);
        let gd_speedup = before_gd_per_op / after_gd_per_op;

        // ------------------------------------------------------------------
        // 2. IPC Frame Encode + Decode: BEFORE (per-frame allocs + drain().collect())
        //    vs AFTER (reusable buffers + cursor + constant-time auth + 1 MiB cap)
        // ------------------------------------------------------------------
        const IPC_FRAMES: usize = 100_000;
        let commands = [
            DebugCommand::SetFeelKnob {
                name: "jump_gravity".into(),
                value: 24.5,
            },
            DebugCommand::SetNodeProperty {
                node_id: 4294967297,
                key: "position".into(),
                value: IrValue::Vec3([1.25, 2.5, -3.75]),
            },
            DebugCommand::GetTelemetry,
            DebugCommand::HotReloadGdScript {
                node_id: 4294967297,
                source: "extends Node3D\nvar speed: float = 12.0\nfunc _process(d):\n    pass\n"
                    .into(),
            },
        ];
        let events = [
            DebugEvent::Ack {
                message: "Property 'position' updated".into(),
            },
            DebugEvent::Telemetry {
                tick: 1200,
                paused: false,
                fps_estimate: 120.0,
                active_physics_bodies: 64,
                active_coroutines: 2,
                gpu_adapter: "Apple M5".into(),
                audio_backend: "Virtual".into(),
                gdext_classes_registered: 140,
            },
        ];

        // BEFORE baseline: allocating to_string + extend + drain(..=nl).collect::<Vec<u8>>() + String::new()
        let mut before_read_buf: Vec<u8> = Vec::new();
        let t2 = Instant::now();
        let mut before_ipc_sink = 0usize;
        for i in 0..IPC_FRAMES {
            let cmd = black_box(&commands[i & 3]);
            let ev = black_box(&events[i & 1]);

            let json_cmd = serde_json::to_string(cmd).expect("ser cmd");
            before_read_buf.extend_from_slice(json_cmd.as_bytes());
            before_read_buf.push(b'\n');

            if let Some(nl) = before_read_buf.iter().position(|&b| b == b'\n') {
                let line_bytes = before_read_buf.drain(..=nl).collect::<Vec<u8>>();
                let line_str = std::str::from_utf8(&line_bytes).expect("utf8").trim();
                let decoded: DebugCommand = serde_json::from_str(line_str).expect("de cmd");
                black_box(&decoded);
                before_ipc_sink = before_ipc_sink.wrapping_add(line_str.len());
            }

            let json_ev = serde_json::to_string(ev).expect("ser ev");
            let mut ev_line = String::new();
            ev_line.push_str(&json_ev);
            ev_line.push('\n');
            let decoded_ev: DebugEvent = serde_json::from_str(ev_line.trim()).expect("de ev");
            black_box(&decoded_ev);
        }
        let before_ipc_ns = t2.elapsed().as_nanos() as f64;
        black_box(before_ipc_sink);

        // AFTER path: session-authenticated steady-state reusable buffers + cursor + 1 MiB cap
        // (frame 0 authenticates the TCP session via 256-bit constant-time token envelope;
        // subsequent frames on the authenticated session skip the 75-byte auth wrapper).
        let token = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let mut cmd_write_buf = Vec::with_capacity(8192);
        let mut srv_read_buf = Vec::with_capacity(8192);
        let mut ev_write_buf = Vec::with_capacity(8192);
        let mut authed = false;

        // Warm up capacities once
        crate::debug_ipc::encode_command_into(&mut cmd_write_buf, &commands[3], Some(token))
            .expect("warm");
        crate::debug_ipc::encode_event_into(&mut ev_write_buf, &events[1]).expect("warm");
        let cmd_cap_0 = cmd_write_buf.capacity();
        let ev_cap_0 = ev_write_buf.capacity();

        let t3 = Instant::now();
        let mut after_ipc_sink = 0usize;
        for i in 0..IPC_FRAMES {
            let cmd = black_box(&commands[i & 3]);
            let ev = black_box(&events[i & 1]);
            let frame_token = if i == 0 { Some(token) } else { None };

            crate::debug_ipc::encode_command_into(&mut cmd_write_buf, cmd, frame_token)
                .expect("enc cmd");
            srv_read_buf.clear();
            srv_read_buf.extend_from_slice(&cmd_write_buf);
            let nl = srv_read_buf.iter().position(|&b| b == b'\n').expect("nl");
            assert!(nl + 1 <= crate::debug_ipc::MAX_IPC_FRAME_BYTES);
            let decoded =
                crate::debug_ipc::decode_wire_command(&srv_read_buf[..nl], token, &mut authed)
                    .expect("dec cmd");
            black_box(&decoded);
            after_ipc_sink = after_ipc_sink.wrapping_add(nl);

            crate::debug_ipc::encode_event_into(&mut ev_write_buf, ev).expect("enc ev");
            let decoded_ev =
                crate::debug_ipc::decode_wire_event(&ev_write_buf).expect("dec ev");
            black_box(&decoded_ev);
        }
        let after_ipc_ns = t3.elapsed().as_nanos() as f64;
        black_box(after_ipc_sink);
        assert!(authed);
        assert_eq!(cmd_write_buf.capacity(), cmd_cap_0, "zero cmd buf churn");
        assert_eq!(ev_write_buf.capacity(), ev_cap_0, "zero ev buf churn");

        let before_ipc_per_op = before_ipc_ns / (IPC_FRAMES as f64);
        let after_ipc_per_op = after_ipc_ns / (IPC_FRAMES as f64);
        let ipc_speedup = before_ipc_per_op / after_ipc_per_op;

        println!("=== W14A Slice 1 foreplay-player (--release) ===");
        println!(
            "GDScript node-ticks ({TOTAL_NODE_TICKS} ops): BEFORE {:.1} ns/op ({:.2} M/s) -> AFTER {:.1} ns/op ({:.2} M/s) | {:.2}x speedup (live mutations persisted)",
            before_gd_per_op,
            1_000.0 / before_gd_per_op,
            after_gd_per_op,
            1_000.0 / after_gd_per_op,
            gd_speedup,
        );
        println!(
            "Debug IPC frame codec ({IPC_FRAMES} ops, auth+1MiB cap): BEFORE {:.1} ns/op ({:.2} M/s) -> AFTER {:.1} ns/op ({:.2} M/s) | {:.2}x speedup (0 steady-state allocs)",
            before_ipc_per_op,
            1_000.0 / before_ipc_per_op,
            after_ipc_per_op,
            1_000.0 / after_ipc_per_op,
            ipc_speedup,
        );
    }
}
