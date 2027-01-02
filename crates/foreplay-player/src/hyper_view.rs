// SPDX-License-Identifier: MPL-2.0
//! Desktop project mount and interactive source-level inspection. A cold boot
//! starts at the configured menu level. Direct level selection is a developer
//! convenience and never contributes to story completion or quest progress.
use crate::{
    fernbank_world_props::{VoyagerOpticModelKind, VoyagerWeaponModelKind},
    hyper_draw::{self, FernbankVoyagerViewState, Renderer},
    hyper_keys::Keys,
    hyper_preferences::Preferences,
};
use egui::{Align2, Color32, FontFamily, FontId, Rect, pos2, vec2};
use foreplay_core::rea_living_ecosystems::{
    BirdSpecies, DynamicEncounterDirector, OceanAnimalConfig, OceanAnimalSchool, OceanGpuTransform,
    OceanSpecies, SkyFlockConfig, SkyFlockOutput, SkyFlockSystem,
};
use foreplay_fps::voyager_port::{
    VoyagerWeaponArchetype, VoyagerWeaponController, VoyagerWeaponEvent, VoyagerWeaponInput,
};
use foreplay_physics::expedition::Mode;
use foreplay_platform::save_slot::SaveSlot;
use foreplay_player::{
    asset_profile::{AssetProfile, AssetResolver},
    fernbank_locomotion::FernbankLocomotionExt,
    hyper::{
        Project,
        session::{Campaign, Command},
    },
};
use foreplay_rpg::inventory::EquipSlot;
use foreplay_sim::fernbank_encounter::{
    DEFAULT_LOOT_PICKUP_RADIUS_M, EncounterError, EncounterEvent, EncounterInput, EnemyAiBehavior,
    FernbankEncounterDirector, GatherNode, StrikeKind,
};
use foreplay_sim::hyper_demo::{
    ArrowProjectile, CraftingStationKind, DeerBehavior, DemoEvent, DemoInput, DemoPhase,
    GatherResourceKind, HeroKind, HyperDemoWorld, MeleeStrikeKind, MonsterAttackKind, MonsterState,
};
use foreplay_sim::social_economy::AlertnessTier;

const FERNBANK_ENCOUNTER_SEED: u64 = 0xFE4B_A001;
const VOYAGER_DEFAULT_RESERVE_AMMO: u32 = 120;
use std::{
    path::{Path, PathBuf},
    time::Instant,
};
use wgpu::{Device, Queue, Texture, TextureFormat};
use winit::keyboard::KeyCode;

const PLAYTEST_BUG_DUMP_SCHEMA: &str = "foreplay.playtest_bug_dump/1";
const PLAYTEST_BUG_DUMP_DIR: &str = "/tmp/foreplay-bugdumps";

fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x00000100000001b3;
    let mut hash = OFFSET_BASIS;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

fn redact_unix_user_prefix(input: &str, prefix: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(idx) = rest.find(prefix) {
        out.push_str(&rest[..idx]);
        let after_prefix = &rest[idx + prefix.len()..];
        let next_slash = after_prefix.find('/').unwrap_or(after_prefix.len());
        out.push_str("<HOME>");
        rest = &after_prefix[next_slash..];
    }
    out.push_str(rest);
    out
}

fn redact_home_path(path: &Path) -> String {
    let mut text = path.to_string_lossy().into_owned();
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim_end_matches('/');
        if !trimmed.is_empty() {
            text = text.replace(trimmed, "<HOME>");
        }
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let trimmed = profile.trim_end_matches(['\\', '/']);
        if !trimmed.is_empty() {
            text = text.replace(trimmed, "<HOME>");
        }
    }
    text = redact_unix_user_prefix(&text, "/Users/");
    text = redact_unix_user_prefix(&text, "/home/");
    text
}

struct PlaytestBugDumpInput<'a> {
    profile: &'a str,
    scene: &'a str,
    sim_tick: u64,
    game_digest: u64,
    player_pos: [f32; 3],
    first_person: bool,
    golden_style: bool,
    recent_inputs_count: usize,
    mount_path: &'a Path,
}

fn canonical_bug_dump_bytes(input: &PlaytestBugDumpInput<'_>, redacted_mount: &str) -> Vec<u8> {
    let mut buf = Vec::with_capacity(128);
    buf.extend_from_slice(PLAYTEST_BUG_DUMP_SCHEMA.as_bytes());
    buf.push(0);
    buf.extend_from_slice(input.profile.as_bytes());
    buf.push(0);
    buf.extend_from_slice(input.scene.as_bytes());
    buf.push(0);
    buf.extend_from_slice(&input.sim_tick.to_le_bytes());
    buf.extend_from_slice(&input.game_digest.to_le_bytes());
    for coord in input.player_pos {
        let bits = if coord == 0.0 {
            0.0_f32.to_bits()
        } else {
            coord.to_bits()
        };
        buf.extend_from_slice(&bits.to_le_bytes());
    }
    buf.push(u8::from(input.first_person));
    buf.push(u8::from(input.golden_style));
    buf.extend_from_slice(&(input.recent_inputs_count as u64).to_le_bytes());
    buf.extend_from_slice(redacted_mount.as_bytes());
    buf
}

fn build_playtest_bug_dump_json(input: &PlaytestBugDumpInput<'_>) -> (String, serde_json::Value) {
    let redacted_mount = redact_home_path(input.mount_path);
    let canonical = canonical_bug_dump_bytes(input, &redacted_mount);
    let state_digest_hex = format!("{:016x}", fnv1a_64(&canonical));
    let payload = serde_json::json!({
        "schema": PLAYTEST_BUG_DUMP_SCHEMA,
        "profile": input.profile,
        "scene": input.scene,
        "sim_tick": input.sim_tick,
        "state_digest_hex": state_digest_hex,
        "player_pos": input.player_pos,
        "first_person": input.first_person,
        "golden_style": input.golden_style,
        "recent_inputs_count": input.recent_inputs_count,
        "redacted_mount": redacted_mount,
    });
    (state_digest_hex, payload)
}

fn write_playtest_bug_dump(
    dir: &Path,
    input: &PlaytestBugDumpInput<'_>,
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("Bug dump dir error: {e}"))?;
    let (digest_hex, payload) = build_playtest_bug_dump_json(input);
    let filename = format!(
        "bugdump_{}_t{}_{}.json",
        input.profile, input.sim_tick, digest_hex
    );
    let out_path = dir.join(filename);
    let bytes =
        serde_json::to_vec_pretty(&payload).map_err(|e| format!("Bug dump encode error: {e}"))?;
    std::fs::write(&out_path, bytes).map_err(|e| format!("Bug dump write error: {e}"))?;
    Ok(out_path)
}

#[derive(Debug, Clone)]
pub(crate) struct Options {
    pub profile: AssetProfile,
    pub overrides: AssetResolver,
    pub archive: PathBuf,
    pub root: PathBuf,
    level: String,
    arrival: Option<String>,
    walk: Option<Walk>,
    vistas: bool,
    wayfarer: bool,
    time: String,
    weather: Option<String>,
    golden: Option<bool>,
    isolated: bool,
    record_inputs: bool,
    muted: bool,
    pub instinct: Option<foreplay_player::instinct_rig::InstinctLaunchConfig>,
}
/// Auto-discovers `port_mounts/fernbank` relative to CWD or an ancestor repo root
/// when `fernbank_overrides.json` is present. Only used for `AssetProfile::Fernbank`.
fn discover_default_fernbank_overrides() -> Option<PathBuf> {
    let manifest = foreplay_player::asset_profile::OVERRIDE_MANIFEST_FILE;
    let rel = PathBuf::from("port_mounts/fernbank");
    if rel.join(manifest).is_file() {
        return Some(rel);
    }
    let cwd = std::env::current_dir().ok()?;
    for ancestor in cwd.ancestors().skip(1) {
        let candidate = ancestor.join("port_mounts/fernbank");
        if candidate.join(manifest).is_file() {
            return Some(candidate);
        }
    }
    None
}

fn fernbank_extra_floor(x: f32, z: f32, above_y: f32) -> Option<f32> {
    crate::fernbank_raingame::island_floor_hint(x, z)
        .or_else(|| crate::fernbank_zones::zone_floor_height_at([x, above_y, z]))
}

fn attach_profile_extra_floor(profile: AssetProfile, game: &mut Campaign) {
    if profile == AssetProfile::Fernbank {
        game.extra_floor = Some(fernbank_extra_floor);
    }
}

impl Options {
    pub(crate) fn parse(args: &[String]) -> Result<Self, String> {
        let get = |name: &str| {
            args.iter()
                .position(|a| a == name)
                .and_then(|i| args.get(i + 1))
                .filter(|a| !a.starts_with("--"))
                .cloned()
        };
        let has_hyper = args.iter().any(|a| a == "--hyper");
        let has_fernbank = args.iter().any(|a| a == "--fernbank");
        if has_hyper && has_fernbank {
            return Err("Choose either --hyper or --fernbank, not both".into());
        }
        let profile = if has_fernbank {
            AssetProfile::Fernbank
        } else {
            AssetProfile::Hyper
        };
        let overrides = match profile {
            AssetProfile::Hyper => {
                if args.iter().any(|a| a == "--fernbank-overrides") {
                    return Err("--fernbank-overrides is only valid with --fernbank".into());
                }
                AssetResolver::hyper()
            }
            AssetProfile::Fernbank => {
                let flag_present = args.iter().any(|a| a == "--fernbank-overrides");
                let flag_value = get("--fernbank-overrides");
                if flag_present && flag_value.is_none() {
                    return Err("--fernbank-overrides requires a directory path".into());
                }
                let override_root = flag_value
                    .map(PathBuf::from)
                    .or_else(|| std::env::var_os("FOREPLAY_FERNBANK_OVERRIDES").map(PathBuf::from))
                    .or_else(discover_default_fernbank_overrides);
                AssetResolver::fernbank(override_root)?
            }
        };
        let mode_flag = match profile {
            AssetProfile::Fernbank => "--fernbank",
            AssetProfile::Hyper => "--hyper",
        };
        let archive = get("--mount")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("FOREPLAY_HYPER_ARCHIVE").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("port_mounts/port-archives/hyper-gamedev-suite"));
        let native = archive.join("motion/native");
        let root = get("--hyper-source")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("FOREPLAY_HYPER_ROOT").map(PathBuf::from))
            .or_else(|| {
                native
                    .join("manifest.json")
                    .is_file()
                    .then(|| native.clone())
            })
            .or_else(|| {
                let base = PathBuf::from(std::env::var_os("HOME")?)
                    .join("Library/Application Support/com.epicgames.eglv2/FabLibrary");
                let mut candidates = std::fs::read_dir(base)
                    .ok()?
                    .flatten()
                    .map(|p| p.path())
                    .filter(|p| {
                        p.join("GDS_Core.uproject").is_file()
                            || p.join("HyperGameDevSuiteCoreGDSC.uproject").is_file()
                    });
                let candidate = candidates.next()?;
                candidates.next().is_none().then_some(candidate)
            })
            .ok_or(
                "Build the native bank or pass --hyper-source with your local GDS project folder",
            )?;
        if root == native && native.join("manifest.json").is_file() {
            if native.is_symlink() {
                return Err("The native bank must be local to this archive".into());
            }
        } else if !root.join("GDS_Core.uproject").is_file()
            && !root.join("HyperGameDevSuiteCoreGDSC.uproject").is_file()
        {
            return Err(
                "Missing GDS_Core.uproject / HyperGameDevSuiteCoreGDSC.uproject in supplied project"
                    .into(),
            );
        }
        Ok(Self {
            profile,
            overrides,
            archive,
            root,
            level: get(mode_flag).unwrap_or_else(|| "menu".into()),
            arrival: get("--arrival"),
            walk: Walk::parse(args)?,
            wayfarer: args.iter().any(|arg| arg == "--wayfarer"),
            record_inputs: args.iter().any(|arg| arg == "--record-inputs"),
            vistas: args.iter().any(|arg| arg == "--vistas"),
            time: get("--time").unwrap_or_else(|| "showcase".into()),
            weather: get("--weather"),
            golden: match get("--style").as_deref() {
                Some("golden") => Some(true),
                Some("project") => Some(false),
                None if !args.iter().any(|a| a == "--style") => None,
                _ => return Err("Hyper style must be golden or project".into()),
            },
            muted: args.iter().any(|a| a == "--mute"),
            isolated: args
                .iter()
                .any(|a| matches!(a.as_str(), "--gallery" | "--frames" | "--movie")),
            instinct: foreplay_player::instinct_rig::InstinctLaunchConfig::parse_args(args)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Page {
    Intro,
    Walks,
    Vistas,
    Treasure,
    Wayfarer,
    Home,
    Play,
    Settings,
    Credits,
    Game,
    Pause,
    Destinations,
    Chart,
    Load,
    Save,
}
impl Page {
    fn labels(self) -> &'static [&'static str] {
        match self {
            Page::Home => &["Play", "Settings", "Credits", "Quit"],
            Page::Play => &[
                "New Game",
                "Resume",
                "Load Game",
                "Browse Games",
                "Host Game",
            ],
            Page::Load | Page::Save => &["Quick save", "Journey 1", "Journey 2", "Journey 3"],
            Page::Pause => &[
                "Return to game",
                "World map",
                "Save game",
                "Load game",
                "Settings",
                "Character",
                "Main menu",
            ],
            _ => &[],
        }
    }
}
#[path = "hyper_loading.rs"]
pub(crate) mod loading;
#[path = "hyper_movie.rs"]
pub(crate) mod movie;
#[path = "hyper_notices.rs"]
mod notices;
#[path = "hyper_passage.rs"]
mod passage;
#[path = "hyper_slots.rs"]
mod slots;
#[path = "hyper_tour.rs"]
mod tour;
#[path = "hyper_treasure_view.rs"]
mod treasure;
#[path = "hyper_vistas.rs"]
mod vistas;
#[path = "hyper_walk_menu.rs"]
mod walks;
#[path = "hyper_wayfarer.rs"]
mod wayfarer;
use tour::{Tour, Walk};

/// Slow, smooth cave orbit camera for the interactive `--hyper` main menu backdrop (`8872`).
fn cave_menu_lens(sec: f32) -> hyper_draw::Lens {
    let orbit = (sec * 0.14).sin();
    let breathe = (sec * 0.23).cos();
    let eye = foreplay_player::hyper::world_position(bevy_math::Vec3::new(
        -55.0 + orbit * 45.0,
        -1360.0 + breathe * 40.0,
        220.0 + (sec * 0.19).sin() * 14.0,
    ));
    let focus = foreplay_player::hyper::world_position(bevy_math::Vec3::new(
        -95.0 + orbit * 15.0,
        -950.0,
        180.0,
    ));
    hyper_draw::Lens {
        eye,
        focus,
        fov: 50.0,
        hour: 21.5,
        time: f64::from(sec),
    }
}

/// Owning slot allowing `View` to drop its GPU `Renderer` before constructing
/// a replacement map without changing field-split borrows or using `unsafe`.
pub(super) struct ViewSlot<T>(Option<Box<T>>);

impl<T> ViewSlot<T> {
    #[inline]
    pub(super) fn new(value: T) -> Self {
        Self(Some(Box::new(value)))
    }
    #[inline]
    pub(super) fn take(&mut self) -> Option<Box<T>> {
        self.0.take()
    }
    #[inline]
    pub(super) fn replace(&mut self, value: T) {
        self.0 = Some(Box::new(value));
    }
    #[inline]
    pub(super) fn into_inner(mut self) -> T {
        *self.0.take().expect("active ViewSlot")
    }
}

impl<T> std::ops::Deref for ViewSlot<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.0.as_deref().expect("active ViewSlot")
    }
}

impl<T> std::ops::DerefMut for ViewSlot<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.as_deref_mut().expect("active ViewSlot")
    }
}

pub(super) struct SceneParts {
    config: Options,
    menu: bool,
    game: Campaign,
    keys: Keys,
    prefs: Preferences,
    renderer: Renderer,
    tour: Option<Tour>,
    widgets: crate::hyper_widgets::Widgets,
    chart: Option<crate::hyper_chart::Chart>,
    story: crate::hyper_story::Story,
    fernbank_ocean_school: OceanAnimalSchool,
    fernbank_sky_flock: SkyFlockSystem,
    fernbank_waterfall_site: crate::fernbank_waterfall::WaterfallCliffSite,
    fernbank_flood_pulse: crate::fernbank_waterfall::FloodPulseState,
    fernbank_waterfall_mesh: crate::fernbank_waterfall::WaterfallCascadeMesh,
    hyper_demo: Option<Box<HyperDemoWorld>>,
}

pub(crate) struct View {
    passage: passage::Passage,
    preview: Option<loading::Preview>,
    entered_loading: bool,
    cut: Option<hyper_draw::Lens>,
    scene_device: (Device, Queue, TextureFormat),
    slots: slots::Slots,
    inspect: crate::hyper_inspect::Inspect,
    gestures: crate::hyper_actor::actions::Wheel,
    widgets: crate::hyper_widgets::Widgets,
    hit: Option<usize>,
    chart: Option<crate::hyper_chart::Chart>,
    story: crate::hyper_story::Story,
    game: Campaign,
    renderer: ViewSlot<Renderer>,
    keys: Keys,
    config: Options,
    project: Project,
    page: Page,
    return_to: Page,
    selection: usize,
    prefs: Preferences,
    body_request: Option<(u32, bool)>,
    album: vistas::Album,
    chest: treasure::Preview,
    book: wayfarer::Book,
    section: usize,
    remap: bool,
    tab_hit: Option<usize>,
    tour: Option<Tour>,
    sound: Option<Box<crate::hyper_audio::Sound>>,
    zoom: f32,
    started: Instant,
    last: Instant,
    dt: f64,
    notice: Option<(Instant, String)>,
    pub quit: bool,
    cursor: Option<[f32; 2]>,
    right_drag: bool,
    mouse_look_captured: bool,
    recent_inputs_count: usize,
    fernbank_loco: FernbankLocomotionExt,
    fernbank_encounter: FernbankEncounterDirector,
    fernbank_guard_held: bool,
    fernbank_combat_pose: crate::fernbank_enemies::PlayerCombatPoseState,
    fernbank_micro: Box<crate::fernbank_micro_realism::FernbankMicroRealism>,
    fernbank_steps: crate::fernbank_micro_realism::footsteps::Steps,
    fernbank_waterfall_site: crate::fernbank_waterfall::WaterfallCliffSite,
    fernbank_flood_pulse: crate::fernbank_waterfall::FloodPulseState,
    fernbank_waterfall_mesh: crate::fernbank_waterfall::WaterfallCascadeMesh,
    fernbank_waterfall_emit_accum: f32,
    fernbank_zones: crate::fernbank_zones::ZoneFastTravel,
    fernbank_voyager: crate::fernbank_zones::VoyagerLiveArena,
    fernbank_vehicles: Box<crate::fernbank_vehicles::FernbankVehicleMode>,
    fernbank_sports: Box<crate::fernbank_sports::FernbankSportsMode>,
    fernbank_raingame: Box<crate::fernbank_raingame::FernbankRaingameMode>,
    fernbank_held_w: bool,
    fernbank_held_s: bool,
    fernbank_held_a: bool,
    fernbank_held_d: bool,
    fernbank_held_space: bool,
    fernbank_space_released: bool,
    fernbank_held_shift: bool,
    fernbank_held_q: bool,
    fernbank_held_e: bool,
    fernbank_held_r: bool,
    fernbank_held_z: bool,
    fernbank_held_c: bool,
    fernbank_revert_pressed: bool,
    fernbank_vfx_emit_accum: f32,
    voyager_weapon: VoyagerWeaponController,
    voyager_ads: bool,
    voyager_trigger_held: bool,
    fernbank_ocean_school: OceanAnimalSchool,
    fernbank_sky_flock: SkyFlockSystem,
    fernbank_director: DynamicEncounterDirector,
    fernbank_ocean_transforms: Vec<OceanGpuTransform>,
    fernbank_sky_transforms: Vec<SkyFlockOutput>,
    fernbank_show_zone_map: bool,
    fernbank_voyager_equipped: bool,
    fernbank_voyager_recoil: f32,
    hyper_demo: Option<Box<HyperDemoWorld>>,
    hyper_demo_origin: bevy_math::Vec3,
    hyper_demo_rot: f32,
    hyper_demo_static_cache: HyperDemoStaticGroundCache,
    hyper_demo_guard_held: bool,
    hyper_demo_shift_held: bool,
    hyper_demo_pending_melee: Option<MeleeStrikeKind>,
    hyper_demo_pending_bow: bool,
    hyper_demo_pending_dodge: bool,
    hyper_demo_pending_gather: bool,
    hyper_demo_pending_collect_loot: bool,
    hyper_demo_pending_tonic: bool,
    hyper_demo_recipe_cursor: usize,
    pub initialized: bool,
}
#[derive(Default)]
struct HyperDemoStaticGroundCache {
    origin: bevy_math::Vec3,
    rot: f32,
    valid: bool,
    pond_center: Option<bevy_math::Vec3>,
    gather_positions: Vec<bevy_math::Vec3>,
    station_positions: Vec<bevy_math::Vec3>,
}

#[inline(never)]
fn create_boxed_hyper_demo(hero: HeroKind) -> Box<HyperDemoWorld> {
    let mut demo = Box::new(HyperDemoWorld::default());
    let _ = demo.select_menu_hero(hero);
    demo
}

impl View {
    pub(super) fn resolve_level_config(
        project: &Project,
        config: &mut Options,
        already_resolved: bool,
    ) -> Result<(u32, bool, u32), String> {
        if config.wayfarer && config.vistas
            || config.walk.is_some_and(|w| w.wayfarer() != config.wayfarer)
        {
            return Err(
                "Select --wayfarer only with a Wayfarer walk. Vistas require the showcase.".into(),
            );
        }
        if !already_resolved
            && let Some(mode) = config.walk
        {
            if config.arrival.is_some() || !matches!(config.level.as_str(), "showcase" | "menu") {
                return Err("For guided walks, omit other levels and arrivals".into());
            }
            if mode.standalone() {
                config.level = mode.start().into();
            } else {
                config.arrival = Some(project.resolve(mode.start())?.to_string());
                config.level = "showcase".into();
            }
        }
        let id = project.resolve(&config.level)?;
        let menu = id == project.menu;
        let cave_menu =
            !config.isolated && !config.vistas && config.profile == AssetProfile::Hyper && menu;
        let start_map = if cave_menu {
            crate::hyper_survival_world::MAP_ID_CAVE_BLOCKOUT
        } else if menu {
            project.showcase
        } else {
            id
        };
        if config.vistas && (config.walk.is_some() || !menu || config.arrival.is_some()) {
            return Err(
                "Launch --vistas from the showcase menu without another walk or arrival".into(),
            );
        }
        Ok((id, menu, start_map))
    }

    pub(super) fn validate_and_resolve_level(
        project: &Project,
        config: &mut Options,
    ) -> Result<(u32, bool, u32), String> {
        Self::resolve_level_config(project, config, false)
    }

    fn load_scene_parts(
        d: &Device,
        q: &Queue,
        fmt: TextureFormat,
        mut config: Options,
        project: &Project,
        reuse_prefs: Option<(bool, bool)>,
        already_resolved: bool,
    ) -> Result<SceneParts, String> {
        let (id, menu, start_map) =
            Self::resolve_level_config(project, &mut config, already_resolved)?;
        // Log the menu map name from project metadata without instantiating a throwaway scene.
        if menu && let Some((_, name)) = project.maps().find(|&(map_id, _)| map_id == id) {
            println!("Startup {name}");
        }
        let mut game = Campaign::open(
            &config.archive,
            project,
            start_map,
            config.arrival.as_deref(),
        )?;
        attach_profile_extra_floor(config.profile, &mut game);
        if config.wayfarer {
            game.enable_wayfarer(project)?;
        } else if config.walk.is_none() || config.walk == Some(Walk::Progression) {
            game.enable_player_level_clock()?;
        }
        let mut keys = Keys::load(&config.archive)?;
        let mut prefs =
            Preferences::open(config.isolated, game.tuning.min_zoom, game.tuning.max_zoom);
        if let Some((secondary, golden)) = reuse_prefs {
            prefs.live.secondary = secondary;
            prefs.live.options.golden = golden;
        } else if !config.isolated
            && config.profile == AssetProfile::Hyper
            && config.walk.is_none()
            && prefs.is_default_unpersisted()
        {
            prefs.live.secondary = true;
        }
        if let Some(style) = config.golden {
            prefs.live.options.golden = style;
        }
        if let Err(e) = keys.configure(&prefs.live.keys) {
            eprintln!("Restoring default keyboard bindings. {e}");
            prefs.live.keys.clear();
        }
        keys.settings(&prefs.live.options);
        keys.walking = prefs.live.options.walk;
        let mut renderer = Renderer::prepared_with_overrides(
            d,
            q,
            fmt,
            &config.archive,
            &config.root,
            &game,
            prefs.live.options.golden,
            &config.overrides,
        )?;
        if let Some(ref instinct_cfg) = config.instinct {
            let slot = instinct_cfg.load_for_skeleton(
                renderer.actor.joint_names(),
                foreplay_motion::flow_engine::DEFAULT_LEG_LEN,
            )?;
            renderer.actor.set_instinct(Some(slot));
        }
        renderer
            .sky
            .configure(&config.time, config.weather.as_deref())?;
        let tour = if let Some(mode) = config.walk {
            Some(Tour::load(mode, project, || {
                let mut game =
                    Campaign::open(&config.archive, project, id, config.arrival.as_deref())?;
                if config.wayfarer {
                    game.enable_wayfarer(project)?;
                } else if mode == Walk::Progression {
                    game.enable_player_level_clock()?;
                }
                Ok(game)
            })?)
        } else {
            None
        };
        let mut widgets = crate::hyper_widgets::Widgets::load(&config.archive, &renderer.ui)?;
        widgets.set_profile(config.profile);
        println!(
            "Menu {:?}, {:?}, settings {:?}",
            widgets.menu_entries(),
            widgets.play_entries(),
            widgets.settings_entries()
        );
        let chart = game
            .atlas
            .as_ref()
            .map(|a| crate::hyper_chart::Chart::load(&config.archive, &renderer.ui, a))
            .transpose()?;
        let story = crate::hyper_story::Story::load(&config.archive, &renderer.ui)?;
        let fernbank_waterfall_site =
            crate::fernbank_waterfall::WaterfallCliffSite::fernbank_coastal_overlook();
        let fernbank_flood_pulse = crate::fernbank_waterfall::FloodPulseState::default();
        let (fernbank_ocean_school, fernbank_sky_flock) = if config.profile
            == AssetProfile::Fernbank
        {
            let water_y = game.water.map_or(0.0, |(_, h, _)| h);
            let mut school = OceanAnimalSchool::new(OceanAnimalConfig {
                water_surface_y: water_y,
                min_depth_m: 0.6,
                max_depth_m: 18.0,
                domain_center_xz: bevy_math::Vec2::new(0.0, 20.0),
                domain_half_extents_xz: bevy_math::Vec2::new(85.0, 85.0),
                ..OceanAnimalConfig::default()
            });
            for i in 0..6u32 {
                let ang = (i as f32 / 6.0) * std::f32::consts::TAU;
                let (s, c) = ang.sin_cos();
                school.spawn_animal(
                    i + 1,
                    OceanSpecies::CoastalDolphin,
                    bevy_math::Vec3::new(c * 24.0, water_y - 1.4, 20.0 + s * 24.0),
                    bevy_math::Vec3::new(-s * 4.5, 0.0, c * 4.5),
                );
            }
            for i in 0..18u32 {
                let ang = (i as f32 / 18.0) * std::f32::consts::TAU;
                let r = 10.0 + (i % 3) as f32 * 5.0;
                let (s, c) = ang.sin_cos();
                school.spawn_animal(
                    100 + i,
                    OceanSpecies::SchoolingFish,
                    bevy_math::Vec3::new(c * r, water_y - 1.8 - (i % 4) as f32 * 0.6, 16.0 + s * r),
                    bevy_math::Vec3::new(-s * 2.4, 0.0, c * 2.4),
                );
            }
            let mut flock = SkyFlockSystem::new(SkyFlockConfig {
                orbit_center: bevy_math::Vec3::new(12.0, 24.0, -18.0),
                orbit_radius_m: 44.0,
                min_altitude_m: 12.0,
                max_altitude_m: 50.0,
                cliff_avoid_center: bevy_math::Vec3::from_array(
                    crate::fernbank_zones::WATERFALL_CLIFF_LIP_POS,
                ),
                cliff_avoid_radius_m: 12.0,
                ..SkyFlockConfig::default()
            });
            for i in 0..14u32 {
                let ang = (i as f32 / 14.0) * std::f32::consts::TAU;
                let (s, c) = ang.sin_cos();
                flock.spawn_bird(
                    i + 1,
                    BirdSpecies::CoastalSeagull,
                    bevy_math::Vec3::new(
                        12.0 + c * 32.0,
                        20.0 + (i % 4) as f32 * 3.5,
                        -18.0 + s * 32.0,
                    ),
                    bevy_math::Vec3::new(-s * 7.5, 0.0, c * 7.5),
                );
            }
            for i in 0..3u32 {
                let ang = (i as f32 / 3.0) * std::f32::consts::TAU + 0.5;
                let (s, c) = ang.sin_cos();
                flock.spawn_bird(
                    100 + i,
                    BirdSpecies::BrownPelican,
                    bevy_math::Vec3::new(12.0 + c * 40.0, 26.0 + i as f32 * 2.0, -18.0 + s * 40.0),
                    bevy_math::Vec3::new(-s * 6.5, 0.0, c * 6.5),
                );
            }
            (school, flock)
        } else {
            (OceanAnimalSchool::default(), SkyFlockSystem::default())
        };
        let fernbank_waterfall_mesh = crate::fernbank_waterfall::WaterfallCascadeMesh::generate(
            &fernbank_waterfall_site,
            &fernbank_flood_pulse,
            16,
            6,
        );
        let hyper_demo =
            if config.profile == AssetProfile::Hyper && !config.isolated && config.walk.is_none() {
                let hero = if prefs.live.secondary {
                    HeroKind::Quinn
                } else {
                    HeroKind::Manny
                };
                Some(create_boxed_hyper_demo(hero))
            } else {
                None
            };
        Ok(SceneParts {
            config,
            menu,
            game,
            keys,
            prefs,
            renderer,
            tour,
            widgets,
            chart,
            story,
            fernbank_ocean_school,
            fernbank_sky_flock,
            fernbank_waterfall_site,
            fernbank_flood_pulse,
            fernbank_waterfall_mesh,
            hyper_demo,
        })
    }

    pub(super) fn release_world_for_swap(&mut self, d: &Device) {
        if let Some(audio) = self.sound.as_deref_mut() {
            audio.reset();
        }
        self.inspect.close();
        drop(self.renderer.take());
        self.game.release_world_memory();
        self.chart = None;
        self.tour = None;
        self.hyper_demo = None;
        self.preview = None;
        self.passage = Default::default();
        self.fernbank_waterfall_mesh.vertices = Vec::new();
        self.fernbank_waterfall_mesh.indices = Vec::new();
        self.fernbank_waterfall_mesh.ledge_splashes = Vec::new();
        self.fernbank_waterfall_mesh.plunge_emitters = Vec::new();
        self.fernbank_ocean_school = OceanAnimalSchool::default();
        self.fernbank_sky_flock = SkyFlockSystem::default();
        self.fernbank_ocean_transforms.clear();
        self.fernbank_sky_transforms.clear();
        // Drain deferred Metal/Vulkan frees before constructing the next world.
        let _ = d.poll(wgpu::PollType::wait_indefinitely());
    }

    pub(super) fn install_scene_parts(&mut self, parts: SceneParts) -> Result<(), String> {
        let menu = parts.menu;
        self.config = parts.config;
        self.game = parts.game;
        self.keys = parts.keys;
        self.zoom = parts.prefs.live.options.zoom;
        self.prefs = parts.prefs;
        self.renderer.replace(parts.renderer);
        self.tour = parts.tour;
        self.widgets = parts.widgets;
        self.chart = parts.chart;
        self.story = parts.story;
        if !self.config.isolated {
            self.slots.read(&self.game);
        }
        self.fernbank_ocean_school = parts.fernbank_ocean_school;
        self.fernbank_sky_flock = parts.fernbank_sky_flock;
        self.fernbank_waterfall_site = parts.fernbank_waterfall_site;
        self.fernbank_flood_pulse = parts.fernbank_flood_pulse;
        self.fernbank_waterfall_mesh = parts.fernbank_waterfall_mesh;
        self.fernbank_waterfall_emit_accum = 0.0;
        self.fernbank_loco = FernbankLocomotionExt::new();
        self.fernbank_encounter =
            FernbankEncounterDirector::default_fernbank_zone(FERNBANK_ENCOUNTER_SEED);
        self.fernbank_guard_held = false;
        self.fernbank_combat_pose = crate::fernbank_enemies::PlayerCombatPoseState::new();
        self.fernbank_micro = Box::new(crate::fernbank_micro_realism::FernbankMicroRealism::new());
        self.fernbank_steps = Default::default();
        self.fernbank_zones = crate::fernbank_zones::ZoneFastTravel::new();
        self.fernbank_voyager = crate::fernbank_zones::VoyagerLiveArena::new();
        self.fernbank_vehicles = Box::new(crate::fernbank_vehicles::FernbankVehicleMode::new(
            crate::fernbank_vehicles::VehicleArchetype::ApexGT,
        ));
        self.fernbank_sports = Box::new(crate::fernbank_sports::FernbankSportsMode::new());
        self.fernbank_raingame = Box::new(crate::fernbank_raingame::FernbankRaingameMode::new());
        self.fernbank_held_w = false;
        self.fernbank_held_s = false;
        self.fernbank_held_a = false;
        self.fernbank_held_d = false;
        self.fernbank_held_space = false;
        self.fernbank_space_released = false;
        self.fernbank_held_shift = false;
        self.fernbank_held_q = false;
        self.fernbank_held_e = false;
        self.fernbank_held_r = false;
        self.fernbank_held_z = false;
        self.fernbank_held_c = false;
        self.fernbank_revert_pressed = false;
        self.fernbank_vfx_emit_accum = 0.0;
        self.voyager_weapon = VoyagerWeaponController::new(
            VoyagerWeaponArchetype::Carbine,
            VOYAGER_DEFAULT_RESERVE_AMMO,
        );
        self.voyager_ads = false;
        self.voyager_trigger_held = false;
        self.fernbank_director = DynamicEncounterDirector::default();
        self.fernbank_ocean_transforms.clear();
        self.fernbank_sky_transforms.clear();
        self.fernbank_show_zone_map = false;
        self.fernbank_voyager_equipped = false;
        self.fernbank_voyager_recoil = 0.0;
        self.hyper_demo = parts.hyper_demo;
        self.hyper_demo_origin = bevy_math::Vec3::ZERO;
        self.hyper_demo_rot = 0.0;
        self.hyper_demo_static_cache = HyperDemoStaticGroundCache::default();
        self.hyper_demo_guard_held = false;
        self.hyper_demo_shift_held = false;
        self.hyper_demo_pending_melee = None;
        self.hyper_demo_pending_bow = false;
        self.hyper_demo_pending_dodge = false;
        self.hyper_demo_pending_gather = false;
        self.hyper_demo_pending_collect_loot = false;
        self.hyper_demo_pending_tonic = false;
        self.hyper_demo_recipe_cursor = 0;
        self.passage = Default::default();
        self.preview = None;
        self.entered_loading = false;
        self.cut = None;
        self.gestures = Default::default();
        self.hit = None;
        self.page = if menu { Page::Intro } else { Page::Game };
        self.return_to = Page::Home;
        self.selection = 0;
        self.body_request = None;
        self.album = Default::default();
        self.chest = Default::default();
        self.book = Default::default();
        self.section = 0;
        self.remap = false;
        self.tab_hit = None;
        self.started = Instant::now();
        self.last = Instant::now();
        self.dt = 0.;
        self.notice = None;
        self.cursor = None;
        self.right_drag = false;
        self.mouse_look_captured = false;
        self.recent_inputs_count = 0;
        self.finish_live_setup(menu)
    }

    fn finish_live_setup(&mut self, menu: bool) -> Result<(), String> {
        if !menu && self.config.wayfarer && self.tour.is_none() {
            self.open_book(true);
        }
        if self.config.vistas {
            if self.config.walk.is_some() || !menu || self.config.arrival.is_some() {
                return Err(
                    "Launch --vistas from the showcase menu without another walk or arrival".into(),
                );
            }
            self.switch(Page::Vistas);
        }
        self.sync_body(true);
        if !menu && !self.config.vistas && self.game.map == self.project.showcase {
            self.restart_hyper_demo();
        }
        self.anchor_fernbank_starter_camp();
        self.zoom = self
            .zoom
            .clamp(self.game.tuning.min_zoom, self.game.tuning.max_zoom);
        println!(
            "Arrival {}   {:?}   {} player starts",
            self.game.arrival().title,
            self.game.player.position,
            self.game.counts().starts
        );
        Ok(())
    }

    pub(crate) fn new(
        d: &Device,
        q: &Queue,
        fmt: TextureFormat,
        config: Options,
    ) -> Result<Self, String> {
        let project = Project::mount(&config.archive)?;
        let parts = Self::load_scene_parts(d, q, fmt, config, &project, None, false)?;
        let sound = if parts.config.muted {
            None
        } else {
            let mut audio = Box::new(crate::hyper_audio::Sound::load(&parts.config.archive)?);
            if parts.config.wayfarer {
                audio.add_chime();
            }
            if parts.config.profile == AssetProfile::Fernbank {
                audio.enable_fernbank_soundscape();
            }
            Some(audio)
        };
        let mut slots = slots::Slots::new(parts.config.isolated, parts.config.wayfarer);
        if !parts.config.isolated {
            slots.read(&parts.game);
        }
        let inspect = crate::hyper_inspect::Inspect::load(&parts.config.archive)?;
        let menu = parts.menu;
        let mut view = Self {
            passage: Default::default(),
            preview: None,
            entered_loading: false,
            cut: None,
            scene_device: (d.clone(), q.clone(), fmt),
            slots,
            inspect,
            gestures: Default::default(),
            story: parts.story,
            chart: parts.chart,
            sound,
            widgets: parts.widgets,
            hit: None,
            game: parts.game,
            renderer: ViewSlot::new(parts.renderer),
            keys: parts.keys,
            config: parts.config,
            project,
            page: if menu { Page::Intro } else { Page::Game },
            return_to: Page::Home,
            selection: 0,
            zoom: parts.prefs.live.options.zoom,
            prefs: parts.prefs,
            body_request: None,
            album: Default::default(),
            chest: Default::default(),
            book: Default::default(),
            section: 0,
            remap: false,
            tab_hit: None,
            tour: parts.tour,
            started: Instant::now(),
            last: Instant::now(),
            dt: 0.,
            notice: None,
            quit: false,
            cursor: None,
            right_drag: false,
            mouse_look_captured: false,
            recent_inputs_count: 0,
            fernbank_loco: FernbankLocomotionExt::new(),
            fernbank_encounter: FernbankEncounterDirector::default_fernbank_zone(
                FERNBANK_ENCOUNTER_SEED,
            ),
            fernbank_guard_held: false,
            fernbank_combat_pose: crate::fernbank_enemies::PlayerCombatPoseState::new(),
            fernbank_micro: Box::new(crate::fernbank_micro_realism::FernbankMicroRealism::new()),
            fernbank_steps: Default::default(),
            fernbank_waterfall_site: parts.fernbank_waterfall_site,
            fernbank_flood_pulse: parts.fernbank_flood_pulse,
            fernbank_waterfall_mesh: parts.fernbank_waterfall_mesh,
            fernbank_waterfall_emit_accum: 0.0,
            fernbank_zones: crate::fernbank_zones::ZoneFastTravel::new(),
            fernbank_voyager: crate::fernbank_zones::VoyagerLiveArena::new(),
            fernbank_vehicles: Box::new(crate::fernbank_vehicles::FernbankVehicleMode::new(
                crate::fernbank_vehicles::VehicleArchetype::ApexGT,
            )),
            fernbank_sports: Box::new(crate::fernbank_sports::FernbankSportsMode::new()),
            fernbank_raingame: Box::new(crate::fernbank_raingame::FernbankRaingameMode::new()),
            fernbank_held_w: false,
            fernbank_held_s: false,
            fernbank_held_a: false,
            fernbank_held_d: false,
            fernbank_held_space: false,
            fernbank_space_released: false,
            fernbank_held_shift: false,
            fernbank_held_q: false,
            fernbank_held_e: false,
            fernbank_held_r: false,
            fernbank_held_z: false,
            fernbank_held_c: false,
            fernbank_revert_pressed: false,
            fernbank_vfx_emit_accum: 0.0,
            voyager_weapon: VoyagerWeaponController::new(
                VoyagerWeaponArchetype::Carbine,
                VOYAGER_DEFAULT_RESERVE_AMMO,
            ),
            voyager_ads: false,
            voyager_trigger_held: false,
            fernbank_ocean_school: parts.fernbank_ocean_school,
            fernbank_sky_flock: parts.fernbank_sky_flock,
            fernbank_director: DynamicEncounterDirector::default(),
            fernbank_ocean_transforms: Vec::new(),
            fernbank_sky_transforms: Vec::new(),
            fernbank_show_zone_map: false,
            fernbank_voyager_equipped: false,
            fernbank_voyager_recoil: 0.0,
            hyper_demo: parts.hyper_demo,
            hyper_demo_origin: bevy_math::Vec3::ZERO,
            hyper_demo_rot: 0.0,
            hyper_demo_static_cache: HyperDemoStaticGroundCache::default(),
            hyper_demo_guard_held: false,
            hyper_demo_shift_held: false,
            hyper_demo_pending_melee: None,
            hyper_demo_pending_bow: false,
            hyper_demo_pending_dodge: false,
            hyper_demo_pending_gather: false,
            hyper_demo_pending_collect_loot: false,
            hyper_demo_pending_tonic: false,
            hyper_demo_recipe_cursor: 0,
            initialized: false,
        };
        view.finish_live_setup(menu)?;
        Ok(view)
    }
    pub(crate) fn closing(&mut self) {
        self.renderer.link.leave();
        if let Err(e) = self.prefs.persist() {
            eprintln!("{e}");
        }
    }
    fn tell(&mut self, s: impl Into<String>) {
        self.notice = Some((Instant::now(), s.into()))
    }
    fn anchor_fernbank_starter_camp(&mut self) {
        if self.config.profile != AssetProfile::Fernbank {
            return;
        }
        let player_pos = self.game.player.position;
        let fwd = bevy_math::Vec3::from_array(self.fernbank_forward_xz());
        let floor = &self.game.floor;
        crate::fernbank_enemies::anchor_starter_camp_around_player(
            &mut self.fernbank_encounter,
            player_pos,
            fwd,
            |x, z, ref_y| {
                let y = floor.floor(x, z, ref_y + 4.0);
                if y.is_finite() { y } else { ref_y }
            },
        );
    }
    fn spawn_fernbank_enemy_burst(
        &mut self,
        origin: bevy_math::Vec3,
        color: [f32; 3],
        rays: usize,
    ) {
        for i in 0..rays {
            let ang = (i as f32 / rays.max(1) as f32) * std::f32::consts::TAU;
            let (s, c) = ang.sin_cos();
            let dir = bevy_math::Vec3::new(c * 0.85, 0.35 + 0.15 * (i % 2) as f32, s * 0.85)
                .normalize_or_zero();
            self.renderer.spawn_fernbank_tracer(origin, dir, color);
        }
    }
    fn fernbank_analytical_floor_at(&self, x: f32, z: f32, above_y: f32) -> Option<f32> {
        let wf_floor = self
            .fernbank_waterfall_site
            .cliff_floor_height_at(x, z)
            .filter(|&wf| !above_y.is_finite() || wf <= above_y);
        let zone_floor = if self.fernbank_sports.active_sport
            == crate::fernbank_sports::ActiveSport::XTrickySnow
        {
            let (snow_h, _) = self
                .fernbank_sports
                .xtricky
                .slope
                .sample_height_and_normal(x, z);
            (!above_y.is_finite() || snow_h <= above_y).then_some(snow_h)
        } else if let Some(rg_h) = self
            .fernbank_raingame
            .walkable_floor_at([x, above_y, z])
            .filter(|&rf| !above_y.is_finite() || rf <= above_y)
        {
            Some(rg_h)
        } else {
            crate::fernbank_zones::zone_floor_height_at([x, above_y, z])
                .filter(|&zf| !above_y.is_finite() || zf <= above_y)
        };
        match (wf_floor, zone_floor) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }
    fn fernbank_effective_floor_at(&self, x: f32, z: f32, above_y: f32) -> f32 {
        let base_floor = self.game.floor.floor(x, z, above_y);
        self.fernbank_analytical_floor_at(x, z, above_y)
            .map_or(base_floor, |af| {
                if base_floor.is_finite() {
                    base_floor.max(af)
                } else {
                    af
                }
            })
    }
    fn fernbank_vehicle_ground_y(&self, x: f32, z: f32, ref_y: f32) -> f32 {
        let floor = self.fernbank_effective_floor_at(x, z, ref_y + 8.0);
        let ramp = self
            .fernbank_vehicles
            .track
            .stunt_ramp
            .sample_height_and_normal(x, z)
            .map(|(ry, _)| ry);
        match (floor.is_finite() && floor > -25.0, ramp) {
            (true, Some(ry)) => floor.max(ry),
            (true, None) => floor,
            (false, Some(ry)) => ry,
            (false, None) => ref_y,
        }
    }
    fn fernbank_vehicle_obstacle_blocked(&self, wx: f32, wy: f32, wz: f32, radius: f32) -> bool {
        let probe = bevy_math::Vec3::new(wx, wy, wz);
        if self.game.play.building_blocked(probe, radius) {
            return true;
        }
        let on_landscape = self
            .game
            .floor
            .landscape
            .as_ref()
            .is_none_or(|t| t.sample(wx, wz).is_some());
        if on_landscape && self.game.floor.blocked(probe, radius) {
            return true;
        }
        if let Some(pop) = self.renderer.fernbank_world_population() {
            use crate::fernbank_world_population::{CookedPropKind, PopulationCategory};
            for prop in pop.static_props() {
                let prop_radius = match prop.category {
                    PopulationCategory::CoastalFlora
                        if prop.kind == CookedPropKind::CoastalPachiraTree =>
                    {
                        0.65 * prop.scale
                    }
                    PopulationCategory::ParkedVehicle => 1.55 * prop.scale,
                    _ => continue,
                };
                if (wy - prop.position[1]).abs() > 3.2 {
                    continue;
                }
                if (wx - prop.position[0]).hypot(wz - prop.position[2]) < prop_radius + 0.45 {
                    return true;
                }
            }
        }
        false
    }
    fn fernbank_vehicle_compass_yaw(v: &crate::fernbank_vehicles::FernbankVehicleMode) -> f32 {
        let fwd = v.forward_vec();
        fwd[0].atan2(-fwd[2])
    }
    fn step_fernbank_environment(&mut self, dt_s: f32) {
        use crate::fernbank_micro_realism::{
            MicroRealismInput, SoleSite, SurfaceBurstKind, SurfaceMaterial, footsteps,
        };
        use foreplay_render::gaussian_causal_splats::CausalMaterialKind;
        let driving = self.fernbank_vehicles.occupied;
        let pos = self.game.player.position;
        let vel = self.game.player.velocity;
        let horiz_speed = vel.x.hypot(vel.z);
        let grounded = if driving {
            !self.fernbank_vehicles.airborne
        } else {
            self.game.player.mode == Mode::Grounded
        };
        let game_time = self.game.tick as f64 / 120.0;
        let sky_sample = self.renderer.sky.sample(game_time);
        let rain_intensity = sky_sample.wet.clamp(0.0, 1.0);

        let sea_level = self
            .game
            .water_surface_at(pos)
            .or_else(|| self.game.water.map(|(_, h, _)| h));
        let ground_y = {
            let y = self.fernbank_effective_floor_at(pos.x, pos.z, pos.y + 1.5);
            if y.is_finite() { y } else { pos.y }
        };
        let water_depth_m = sea_level
            .filter(|&wy| pos.y <= wy + 0.55)
            .map_or(0.0, |wy| (wy - ground_y).max(0.0));
        let underwater = sea_level.is_some_and(|wy| pos.y + 1.45 < wy);

        // Estimate local terrain normal via finite-difference height samples.
        let eps = if driving { 1.4 } else { 0.45 };
        let hx_p = self.fernbank_effective_floor_at(pos.x + eps, pos.z, pos.y + 2.5);
        let hx_m = self.fernbank_effective_floor_at(pos.x - eps, pos.z, pos.y + 2.5);
        let hz_p = self.fernbank_effective_floor_at(pos.x, pos.z + eps, pos.y + 2.5);
        let hz_m = self.fernbank_effective_floor_at(pos.x, pos.z - eps, pos.y + 2.5);
        let ground_normal =
            if hx_p.is_finite() && hx_m.is_finite() && hz_p.is_finite() && hz_m.is_finite() {
                let dx = (hx_p - hx_m) / (2.0 * eps);
                let dz = (hz_p - hz_m) / (2.0 * eps);
                bevy_math::Vec3::new(-dx, 1.0, -dz)
                    .try_normalize()
                    .unwrap_or(bevy_math::Vec3::Y)
                    .to_array()
            } else {
                [0.0, 1.0, 0.0]
            };

        let classify = |elev_above_sea: f32, depth: f32| {
            let base = if ground_normal[1] < 0.78 || elev_above_sea > 18.0 {
                SurfaceMaterial::Rock
            } else if elev_above_sea < 1.35 {
                SurfaceMaterial::WetSand
            } else if elev_above_sea < 2.6 {
                SurfaceMaterial::DrySand
            } else {
                SurfaceMaterial::Grass
            };
            let puddle = rain_intensity > 0.35 && depth <= 0.03 && ground_normal[1] > 0.92;
            SurfaceMaterial::classify(base, depth, puddle)
        };
        let surface = classify(sea_level.map_or(pos.y, |wy| pos.y - wy), water_depth_m);

        // One fixed-tick phase supplies both the mounted gait and its shoe
        // contacts. Suppress steps during slides, boarding and mounted travel.
        let walking = grounded && !driving && horiz_speed > 0.35
            && !self.game.player.mounted && !self.game.riding()
            && self.fernbank_loco.slide_ticks_remaining == 0
            && !self.fernbank_loco.wingsuit_active
            && self.fernbank_sports.active_sport == crate::fernbank_sports::ActiveSport::None;
        let soles = self.renderer.actor.fernbank_soles(
            &mut self.fernbank_steps, dt_s, vel, self.game.yaw,
        );
        let travel = if walking { horiz_speed * dt_s } else { 0. };
        let airborne = !driving && self.game.player.mode == Mode::Airborne;
        let contact = self.fernbank_steps.touchdown(dt_s, airborne, travel, soles).and_then(|(foot, offset)| {
            let position = footsteps::ground_point(pos.to_array(), self.game.yaw, offset, |x, z, above| {
                self.fernbank_effective_floor_at(x, z, above)
            })?;
            let water = self.game.water_surface_at(bevy_math::Vec3::from_array(position));
            let height = water.map_or(position[1], |wy| position[1] - wy);
            let depth = water.map_or(0., |wy| (wy - position[1]).max(0.));
            Some((foot, SoleSite { position, surface: classify(height, depth), depth }))
        });
        let (foot_plant, sole) = contact.unzip();

        // Advance mountain flood pulse and compute waterfall proximity.
        self.fernbank_flood_pulse.update(dt_s);
        let plunge_pos = bevy_math::Vec3::from_array(self.fernbank_waterfall_site.plunge_pool_pos);
        let lip_pos = bevy_math::Vec3::from_array(self.fernbank_waterfall_site.cliff_lip_pos);
        let wf_dist = pos.distance(plunge_pos).min(pos.distance(lip_pos));
        let waterfall_proximity = (1.0 - (wf_dist / 32.0)).clamp(0.0, 1.0);

        let veh_sliding = driving
            && !self.fernbank_vehicles.airborne
            && (self.fernbank_vehicles.is_drifting
                || self
                    .fernbank_vehicles
                    .wheels
                    .iter()
                    .any(|w| w.tire_smoke_intensity > 0.16)
                || (self.fernbank_vehicles.external_offroad && horiz_speed > 5.5));
        let micro_input = MicroRealismInput {
            dt: dt_s,
            position: pos.to_array(),
            velocity: vel.to_array(),
            yaw_rad: self.game.player.yaw,
            ground_normal,
            water_depth_m,
            surface,
            grounded,
            sprinting: grounded && horiz_speed > 5.2,
            sliding: if driving {
                veh_sliding
            } else {
                self.fernbank_loco.slide_ticks_remaining > 0
            },
            wingsuiting: !driving && self.fernbank_loco.wingsuit_active,
            rain_intensity,
            sun_exposure: (sky_sample.day * (1.0 - rain_intensity * 0.7)).clamp(0.0, 1.0),
            waterfall_proximity,
            foot_plant,
            sole,
            sprint_cut: false,
            camera_submerged: underwater,
        };
        self.fernbank_micro.step(&micro_input);
        if let (Some(site), Some(sound)) = (sole, &mut self.sound) {
            let splash = self.fernbank_micro.splash_events().iter()
                .find(|s| s.foot == foot_plant)
                .map(|s| s.audio_intensity);
            sound.trigger_fernbank_footstep(site, horiz_speed, rain_intensity, splash);
        }

        // Spawn real 3D HDR splash, drip, and surface kick-up bursts into fernbank_vfx_pass + causal splats.
        for splash in self.fernbank_micro.splash_events().to_vec() {
            let origin = bevy_math::Vec3::from_array(splash.position) + bevy_math::Vec3::Y * 0.06;
            let rays = (usize::from(splash.particle_count) / 10).clamp(2, 5);
            for i in 0..rays {
                let ang = (i as f32 / rays as f32) * std::f32::consts::TAU + game_time as f32;
                let (s, c) = ang.sin_cos();
                let dir = bevy_math::Vec3::new(
                    c * splash.radial_speed_mps,
                    splash.upward_speed_mps.max(0.6),
                    s * splash.radial_speed_mps,
                )
                .normalize_or_zero();
                self.renderer.spawn_fernbank_tracer_with_lifetime(
                    origin,
                    dir,
                    [1.35, 1.85, 2.05],
                    0.16,
                );
            }
            if driving {
                self.renderer.spawn_fernbank_causal_splat(
                    origin,
                    bevy_math::Vec3::new(
                        vel.x * 0.25,
                        splash.upward_speed_mps.max(1.8),
                        vel.z * 0.25,
                    ),
                    bevy_math::Vec3::splat(0.75),
                    [0.82, 0.90, 0.98],
                    0.52,
                    CausalMaterialKind::WaterMist,
                    0.15,
                    0.12,
                    0.95,
                );
            }
        }
        for drip in self.fernbank_micro.drip_events().to_vec() {
            let origin = bevy_math::Vec3::from_array(drip.position);
            let dir = bevy_math::Vec3::from_array(drip.velocity)
                .try_normalize()
                .unwrap_or(bevy_math::Vec3::NEG_Y);
            self.renderer.spawn_fernbank_tracer_with_lifetime(
                origin,
                dir,
                [0.95, 1.38, 1.72],
                0.08,
            );
        }
        for burst in self.fernbank_micro.surface_bursts().to_vec() {
            let origin = bevy_math::Vec3::from_array(burst.position) + bevy_math::Vec3::Y * 0.04;
            let base_dir = bevy_math::Vec3::from_array(burst.direction)
                .try_normalize()
                .unwrap_or(bevy_math::Vec3::Y);
            let (tint, splat_rgb) = match burst.kind {
                SurfaceBurstKind::SandSprayPuff | SurfaceBurstKind::DustMoteCloud => {
                    ([1.48, 1.22, 0.80], [0.80, 0.68, 0.46])
                }
                SurfaceBurstKind::WetSandClump => ([0.92, 0.78, 0.56], [0.64, 0.54, 0.38]),
                SurfaceBurstKind::GravelPebbleScatter => ([1.12, 1.08, 1.02], [0.68, 0.66, 0.62]),
                SurfaceBurstKind::GrassBladeFlick => ([0.78, 1.38, 0.64], [0.40, 0.58, 0.32]),
                SurfaceBurstKind::WoodDustThud => ([1.24, 0.96, 0.68], [0.70, 0.58, 0.42]),
            };
            self.renderer
                .spawn_fernbank_tracer_with_lifetime(origin, base_dir, tint, 0.12);
            if driving {
                self.renderer.spawn_fernbank_causal_splat(
                    origin,
                    base_dir * (1.8 + (horiz_speed * 0.18).min(4.5)),
                    bevy_math::Vec3::new(0.62, 0.45, 0.62),
                    splat_rgb,
                    0.44,
                    CausalMaterialKind::Smoke,
                    0.18,
                    0.14,
                    0.85,
                );
            }
        }

        // Continuously emit live waterfall ribbon & plunge-pool mist/spray particles into fernbank_vfx_pass.
        self.fernbank_waterfall_emit_accum += dt_s;
        let emit_interval = if self.fernbank_flood_pulse.active {
            0.055
        } else {
            0.095
        };
        if self.fernbank_waterfall_emit_accum >= emit_interval {
            self.fernbank_waterfall_emit_accum -= emit_interval;
            let budget = if self.fernbank_flood_pulse.active {
                6
            } else {
                3
            };
            let particles = self.fernbank_waterfall_mesh.emit_waterfall_particles(
                &self.fernbank_waterfall_site,
                &self.fernbank_flood_pulse,
                game_time as f32,
                budget,
            );
            for p in particles {
                let origin = bevy_math::Vec3::from_array(p.position);
                let dir = bevy_math::Vec3::from_array(p.velocity)
                    .try_normalize()
                    .unwrap_or(bevy_math::Vec3::NEG_Y);
                let hdr_scale = 1.15 + 0.65 * self.fernbank_flood_pulse.surge_intensity();
                let color = [
                    p.tint_rgba[0] * hdr_scale,
                    p.tint_rgba[1] * hdr_scale,
                    p.tint_rgba[2] * hdr_scale,
                ];
                self.renderer
                    .spawn_fernbank_tracer_with_lifetime(origin, dir, color, 0.24);
            }
        }

        // Update live procedural Fernbank coastal soundscape beds.
        if let Some(sound) = &mut self.sound {
            let shore_prox = sea_level
                .map_or(0.25, |wy| {
                    (1.0 - ((pos.y - wy).abs() / 45.0)).clamp(0.0, 1.0)
                })
                .max(waterfall_proximity);
            let wind_speed_mps = 3.5
                + rain_intensity * 14.0
                + if self.fernbank_loco.wingsuit_active {
                    self.fernbank_loco.wingsuit_airspeed.max(18.0)
                } else {
                    vel.length() * 0.4
                };
            sound.update_fernbank_soundscape(
                shore_prox,
                rain_intensity,
                wind_speed_mps,
                underwater,
                self.fernbank_loco.wingsuit_active,
            );
        }

        // Feed live shallow-water player/vehicle wake and waterfall plunge impulses into FluidFluxGpu.
        let wake = self.fernbank_micro.wake_impulse();
        if wake.strength > 0.01 {
            let wake_radius = if driving { 2.8 } else { 1.8 };
            let wake_strength = (wake.strength * if driving { 1.45 } else { 1.0 }).clamp(0.0, 2.5);
            self.renderer.inject_fernbank_player_wake(
                [wake.position[0], wake.position[2]],
                wake_radius,
                wake.velocity_xz,
                wake_strength,
            );
        }
        let plunge = self.fernbank_waterfall_site.plunge_pool_pos;
        let lip = self.fernbank_waterfall_site.cliff_lip_pos;
        self.renderer.inject_fernbank_waterfall_plunge(
            [plunge[0], plunge[2]],
            [lip[0], lip[2]],
            self.fernbank_flood_pulse.current_discharge_m3_s(),
            self.fernbank_flood_pulse.surge_intensity(),
        );
    }
    fn capture_playtest_bug_dump_to(&self, dir: &Path) -> Result<PathBuf, String> {
        let profile = match self.config.profile {
            AssetProfile::Hyper => "hyper",
            AssetProfile::Fernbank => "fernbank",
        };
        let scene = self
            .game
            .arrivals
            .get(self.game.current)
            .map(|a| a.title.as_str())
            .unwrap_or(self.config.level.as_str());
        let input = PlaytestBugDumpInput {
            profile,
            scene,
            sim_tick: u64::from(self.game.tick),
            game_digest: self.game.digest(),
            player_pos: self.game.player.position.to_array(),
            first_person: self.game.player.first_person,
            golden_style: self.prefs.live.options.golden,
            recent_inputs_count: self.recent_inputs_count,
            mount_path: &self.config.archive,
        };
        write_playtest_bug_dump(dir, &input)
    }
    fn switch(&mut self, p: Page) {
        self.book.pending = None;
        self.renderer.link.ping_cancel();
        self.renderer.link.chat_cancel();
        self.inspect.close();
        self.gestures.cancel();
        if p != Page::Game {
            self.clear_hyper_demo_inputs();
        }
        if p == Page::Home
            && let Some(s) = &mut self.sound
        {
            s.reset();
        }
        if p == Page::Home {
            self.renderer.link.leave();
            self.renderer.follow = None;
        }
        if self.page == Page::Settings
            && p != Page::Settings
            && let Err(e) = self.prefs.persist()
        {
            self.tell(e);
        }
        if let Some(sound) = &mut self.sound {
            sound.click();
        }
        self.hit = None;
        self.tab_hit = None;
        self.remap = false;
        let p = if p == Page::Chart && self.chart.is_none() {
            Page::Destinations
        } else {
            p
        };
        self.page = p;
        self.selection = if p == Page::Destinations {
            self.game
                .current
                .min(self.game.counts().starts.saturating_sub(1))
        } else if p == Page::Chart {
            self.chart.as_mut().unwrap().reset();
            crate::hyper_chart::Chart::nearest(&self.game)
        } else {
            0
        };
        self.keys.clear();
        self.dt = 0.;
        self.started = Instant::now();
        self.last = self.started;
        self.right_drag = false;
        self.mouse_look_captured = false;
        self.voyager_ads = false;
        self.voyager_trigger_held = false;
        self.fernbank_guard_held = false;
        self.clear_fernbank_mode_inputs();
    }
    fn clear_fernbank_mode_inputs(&mut self) {
        self.fernbank_steps.suspend();
        self.fernbank_held_w = false;
        self.fernbank_held_s = false;
        self.fernbank_held_a = false;
        self.fernbank_held_d = false;
        self.fernbank_held_space = false;
        self.fernbank_space_released = false;
        self.fernbank_held_shift = false;
        self.fernbank_held_q = false;
        self.fernbank_held_e = false;
        self.fernbank_held_r = false;
        self.fernbank_held_z = false;
        self.fernbank_held_c = false;
        self.fernbank_revert_pressed = false;
    }
    fn fernbank_in_voyager_arena(&self) -> bool {
        self.fernbank_live_gameplay()
            && self.fernbank_zones.current_zone()
                == crate::fernbank_zones::FernbankZone::VoyagerArena
            && !self.fernbank_vehicles.occupied
            && self.fernbank_sports.active_sport == crate::fernbank_sports::ActiveSport::None
    }
    fn fernbank_zone_badge_label(&self) -> &'static str {
        use crate::fernbank_zones::FernbankZone;
        match self.fernbank_zones.current_zone() {
            FernbankZone::CoastalBay => "COASTAL BAY",
            FernbankZone::WaterfallCliff => "WATERFALL CLIFF",
            FernbankZone::VoyagerArena => "SISKO ARENA",
            FernbankZone::CitySampleHighway => "COASTAL HIGHWAY",
            FernbankZone::XTrickyPeak => "ALPINE PEAK",
            FernbankZone::SkatePlaza => "SKATE PLAZA",
            FernbankZone::AegeanHarbor => "AEGEAN HARBOR (RAINGAME)",
        }
    }
    fn jump_to_fernbank_zone(&mut self, zone: crate::fernbank_zones::FernbankZone) {
        use crate::fernbank_zones::FernbankZone;
        if self.config.profile != AssetProfile::Fernbank {
            return;
        }
        self.take_control();
        self.clear_fernbank_mode_inputs();
        self.fernbank_show_zone_map = false;
        self.fernbank_vehicles.occupied = false;
        self.renderer.set_fernbank_driving_occupied(false);
        self.renderer.clear_fernbank_causal_splats();
        self.fernbank_sports.exit_sport();
        self.fernbank_loco.reset();

        let wp = self.fernbank_zones.jump_to(zone);
        let effective_floor = self.fernbank_effective_floor_at(
            wp.spawn_pos[0],
            wp.spawn_pos[2],
            wp.spawn_pos[1] + 8.0,
        );
        let floor_y = effective_floor;
        let safe_y = if effective_floor.is_finite() {
            wp.spawn_pos[1].max(effective_floor)
        } else {
            wp.spawn_pos[1]
        };

        self.game.player.position = bevy_math::Vec3::new(wp.spawn_pos[0], safe_y, wp.spawn_pos[2]);
        self.game.player.velocity = bevy_math::Vec3::ZERO;
        self.game.player.mode = Mode::Grounded;
        self.game.yaw = wp.spawn_yaw_rad;
        self.game.player.yaw = wp.spawn_yaw_rad;
        self.game.player.pitch = wp.spawn_pitch_rad;

        match zone {
            FernbankZone::CoastalBay => {}
            FernbankZone::WaterfallCliff => {
                // Stand solidly grounded on the basalt overlook facing the cascade & plunge lagoon.
                self.game.player.mode = Mode::Grounded;
                self.game.yaw = wp.spawn_yaw_rad;
                self.game.player.yaw = wp.spawn_yaw_rad;
                self.game.player.pitch = wp.spawn_pitch_rad;
            }
            FernbankZone::VoyagerArena => {
                if floor_y.is_finite() && floor_y > wp.spawn_pos[1] {
                    self.fernbank_voyager = crate::fernbank_zones::VoyagerLiveArena::at_origin([
                        wp.spawn_pos[0],
                        floor_y + 0.5,
                        wp.spawn_pos[2],
                    ]);
                }
                self.game.player.first_person = self.fernbank_voyager.perspective
                    == crate::fernbank_zones::VoyagerPerspective::FirstPerson;
            }
            FernbankZone::CitySampleHighway => {
                if floor_y.is_finite() && floor_y > wp.spawn_pos[1] {
                    self.fernbank_vehicles.track.origin[1] = floor_y + 0.25;
                }
                self.fernbank_vehicles.repair_and_reset();
                self.fernbank_vehicles.enter_vehicle();
                self.renderer.set_fernbank_driving_occupied(true);
                self.game.player.first_person = false;
                self.game.player.position =
                    bevy_math::Vec3::from_array(self.fernbank_vehicles.position);
                let hud_yaw = Self::fernbank_vehicle_compass_yaw(&self.fernbank_vehicles);
                self.game.yaw = hud_yaw;
                self.game.player.yaw = hud_yaw;
            }
            FernbankZone::XTrickyPeak => {
                self.fernbank_sports.enter_xtricky_snow();
                self.game.player.first_person = false;
                let pos = self.fernbank_sports.xtricky.position;
                let snow_floor = self.fernbank_effective_floor_at(pos[0], pos[2], pos[1] + 8.0);
                let y = if snow_floor.is_finite() {
                    pos[1].max(snow_floor)
                } else {
                    pos[1]
                };
                self.game.player.position = bevy_math::Vec3::new(pos[0], y, pos[2]);
                self.game.yaw = self.fernbank_sports.xtricky.yaw_rad;
                self.game.player.yaw = self.fernbank_sports.xtricky.yaw_rad;
            }
            FernbankZone::SkatePlaza => {
                self.fernbank_sports.enter_skate3_plaza();
                self.game.player.first_person = false;
                let pos = self.fernbank_sports.skate3.board.position;
                let skate_floor = self.fernbank_effective_floor_at(pos[0], pos[2], pos[1] + 8.0);
                let y = if skate_floor.is_finite() {
                    pos[1].max(skate_floor)
                } else {
                    pos[1]
                };
                self.game.player.position = bevy_math::Vec3::new(pos[0], y, pos[2]);
                self.game.yaw = self.fernbank_sports.skate3.board.yaw_rad;
                self.game.player.yaw = self.fernbank_sports.skate3.board.yaw_rad;
            }
            FernbankZone::AegeanHarbor => {
                self.fernbank_vehicles.repair_and_reset();
                let car_y = self
                    .fernbank_raingame
                    .walkable_floor_at([426.0, 12.0, -220.0])
                    .unwrap_or(4.5);
                self.fernbank_vehicles.position = [426.0, car_y + 0.35, -220.0];
                self.fernbank_vehicles.yaw_rad = 0.25;
                self.game.player.first_person = false;
            }
        }
        self.tell(format!(
            "Zone    /    {} — {}",
            wp.name, wp.recommended_mode
        ));
    }
    fn jump_to_fernbank_quick_warp(&mut self, warp: crate::fernbank_hud::FernbankQuickWarp) {
        use crate::fernbank_hud::FernbankQuickWarp;
        use crate::fernbank_vehicles::VehicleArchetype;
        use crate::fernbank_zones::{FernbankZone, VoyagerPerspective};

        match warp {
            FernbankQuickWarp::ApexGt => {
                self.fernbank_vehicles
                    .set_archetype(VehicleArchetype::ApexGT);
                self.jump_to_fernbank_zone(FernbankZone::CitySampleHighway);
                self.tell("Vehicle    /    Apex GT — Coastal Highway");
            }
            FernbankQuickWarp::VanguardMuscle => {
                self.fernbank_vehicles
                    .set_archetype(VehicleArchetype::VanguardMuscle);
                self.jump_to_fernbank_zone(FernbankZone::CitySampleHighway);
                self.tell("Vehicle    /    Vanguard V8 — Coastal Highway");
            }
            FernbankQuickWarp::Outlander4x4 => {
                self.fernbank_vehicles
                    .set_archetype(VehicleArchetype::Outlander4x4);
                self.jump_to_fernbank_zone(FernbankZone::CitySampleHighway);
                self.tell("Vehicle    /    Outlander 4x4 — Coastal Highway");
            }
            FernbankQuickWarp::Surfboard => {
                self.jump_to_fernbank_zone(FernbankZone::CoastalBay);
                self.tell("Activity    /    Surfboard — Coastal Bay Surf Break");
            }
            FernbankQuickWarp::Snowboard => {
                self.jump_to_fernbank_zone(FernbankZone::XTrickyPeak);
            }
            FernbankQuickWarp::Skateboard => {
                self.jump_to_fernbank_zone(FernbankZone::SkatePlaza);
            }
            FernbankQuickWarp::Wingsuit => {
                self.jump_to_fernbank_zone(FernbankZone::WaterfallCliff);
                let launch = self.fernbank_waterfall_site.wingsuit_launch_transform();
                self.game.player.position = bevy_math::Vec3::from_array(launch.position);
                self.game.player.yaw = launch.yaw_rad;
                self.game.player.pitch = launch.pitch_rad;
                self.game.player.mode = Mode::Airborne;
                let fwd = bevy_math::Vec3::from_array(launch.forward);
                self.game.player.velocity = fwd * 20.0 + bevy_math::Vec3::new(0.0, 2.5, 0.0);
                if !self.fernbank_loco.wingsuit_active {
                    let _ = self.fernbank_loco.toggle_wingsuit(
                        Mode::Airborne,
                        &mut self.game.player.velocity,
                        self.game.player.yaw,
                    );
                } else {
                    self.fernbank_loco.wingsuit_airspeed = 20.0;
                }
                self.tell("Flight    /    Waterfall Cliff Wingsuit Launch");
            }
            FernbankQuickWarp::VoyagerFps => {
                self.fernbank_voyager.perspective = VoyagerPerspective::FirstPerson;
                self.jump_to_fernbank_zone(FernbankZone::VoyagerArena);
            }
        }
    }
    fn handle_fernbank_zone_map_actions(&mut self) {
        if self.config.profile != AssetProfile::Fernbank {
            return;
        }
        if let Some(zone_idx) = self.renderer.take_fernbank_clicked_zone() {
            self.fernbank_show_zone_map = false;
            self.jump_to_fernbank_zone(crate::fernbank_zones::FernbankZone::from_index(zone_idx));
        }
        if let Some(warp) = self.renderer.take_fernbank_clicked_quick_warp() {
            self.fernbank_show_zone_map = false;
            self.jump_to_fernbank_quick_warp(warp);
        }
    }
    fn fire_fernbank_voyager_shot(&mut self) {
        let origin = self.game.player.position;
        let look = self.fernbank_look_dir();
        let right = look
            .cross(bevy_math::Vec3::Y)
            .try_normalize()
            .unwrap_or(bevy_math::Vec3::X);
        let lean_off = bevy_math::Vec3::from_array(
            self.fernbank_voyager
                .movement
                .camera_offset_world(right.to_array()),
        );
        let muzzle = if self.game.player.first_person {
            origin + bevy_math::Vec3::Y * 1.62 + lean_off + look * 0.55 + right * 0.14
                - bevy_math::Vec3::Y * 0.10
        } else {
            origin + bevy_math::Vec3::Y * 1.38 + lean_off + look * 0.45 + right * 0.22
        };
        let spawned = self
            .fernbank_voyager
            .fire(muzzle.to_array(), look.to_array());
        if spawned > 0 {
            let spec = self.fernbank_voyager.active_weapon().spec();
            let tc = [
                spec.tracer_rgba[0] * 2.8,
                spec.tracer_rgba[1] * 2.4,
                spec.tracer_rgba[2] * 1.8,
            ];
            self.renderer.spawn_fernbank_muzzle_flash(muzzle, look);
            self.renderer
                .spawn_fernbank_tracer(muzzle + look * 0.35, look, tc);
            self.fernbank_combat_pose.trigger_voyager_recoil();
            self.fernbank_voyager_equipped = true;
            self.fernbank_voyager_recoil = 1.0;
            self.fernbank_sky_flock
                .apply_gunshot_impulse(self.game.player.position, 95.0, 14.0);
            self.fernbank_micro.trigger_impact(
                crate::fernbank_micro_realism::ImpactImpulseKind::Gunshot,
                0.42,
            );
            if let Some(sound) = &mut self.sound {
                sound.trigger_fernbank_shot(0);
            }
            self.game.player.pitch = (self.game.player.pitch
                + spec.recoil_vertical_deg.to_radians() * 0.45)
                .clamp(-1.45, 1.45);
        } else if !self.fernbank_voyager.active_weapon().chambered
            && !self.fernbank_voyager.active_weapon().is_reloading()
        {
            self.tell("Sisko    /    Empty — Press R to Reload");
        }
    }
    fn fernbank_mode_pill_text(&self) -> Option<String> {
        use crate::fernbank_sports::ActiveSport;
        use crate::fernbank_vehicles::VehicleArchetype;
        use crate::fernbank_zones::{FernbankZone, VoyagerWeaponKind};
        if self.fernbank_vehicles.occupied {
            let name = match self.fernbank_vehicles.archetype {
                VehicleArchetype::ApexGT => "APEX GT",
                VehicleArchetype::VanguardMuscle => "VANGUARD V8",
                VehicleArchetype::Outlander4x4 => "OUTLANDER 4x4",
            };
            let dt = &self.fernbank_vehicles.drivetrain;
            let gear = if dt.gear < 0 {
                "R".to_string()
            } else {
                format!("{}", dt.gear)
            };
            let avg_crush = self
                .fernbank_vehicles
                .damage
                .crush_zones
                .iter()
                .sum::<f32>()
                / (crate::fernbank_vehicles::CRUSH_ZONE_COUNT as f32);
            let chassis_pct = ((1.0 - avg_crush).clamp(0.0, 1.0) * 100.0).round() as u32;
            let nitro_pct = (dt.nitrous_charge.clamp(0.0, 1.0) * 100.0).round() as u32;
            return Some(format!(
                "{name} · {:.0} km/h · GEAR {gear} · NITRO {nitro_pct}% · CHASSIS {chassis_pct}%",
                dt.speed_kmh
            ));
        }
        if self.fernbank_sports.active_sport != ActiveSport::None {
            let hud = self.fernbank_sports.hud_telemetry();
            let prefix = match hud.active_sport {
                ActiveSport::XTrickySnow => {
                    if hud.is_tricky_uber {
                        "UBER TRICKY"
                    } else {
                        "X-TRICKY SNOW"
                    }
                }
                ActiveSport::Skate3 => {
                    if hud.is_grinding {
                        "SKATE3 GRIND"
                    } else {
                        "SKATE PLAZA"
                    }
                }
                ActiveSport::None => "",
            };
            let pts = hud.total_score + hud.combo_score;
            let callout = if hud.trick_callout.is_empty() {
                format!("{:.0} km/h", hud.speed_kmh)
            } else {
                hud.trick_callout
            };
            return Some(format!("{prefix} · {pts} PTS · {callout}"));
        }
        if self.fernbank_zones.current_zone() == FernbankZone::VoyagerArena {
            let w = self.fernbank_voyager.active_weapon();
            let wname = match w.kind {
                VoyagerWeaponKind::Carbine => "CARBINE",
                VoyagerWeaponKind::MarksmanDmr => "DMR",
                VoyagerWeaponKind::TacticalShotgun => "SHOTGUN",
                VoyagerWeaponKind::SubmachineGun => "SMG",
                VoyagerWeaponKind::Sidearm => "SIDEARM",
            };
            let ammo = if w.chambered {
                format!("{}+1", w.mag_ammo)
            } else {
                format!("{}", w.mag_ammo)
            };
            let optic = self.fernbank_voyager.optic.spec().display_name;
            let lean_tag = if self.fernbank_voyager.movement.lean_amount < -0.15 {
                " · LEAN L"
            } else if self.fernbank_voyager.movement.lean_amount > 0.15 {
                " · LEAN R"
            } else {
                ""
            };
            return Some(format!(
                "{wname} ({ammo}) · {optic}{lean_tag} · HITS {}",
                self.fernbank_voyager.total_hits
            ));
        }
        None
    }
    fn fernbank_camera_override(&self) -> Option<(bevy_math::Vec3, bevy_math::Vec3, f32)> {
        use crate::fernbank_sports::ActiveSport;
        use crate::fernbank_zones::FernbankZone;
        if self.fernbank_vehicles.occupied {
            let pose = self.fernbank_vehicles.chase_camera_eye_and_target();
            let mut eye = bevy_math::Vec3::from_array(pose.eye);
            let target = bevy_math::Vec3::from_array(pose.target);
            let cam_floor = self.fernbank_effective_floor_at(eye.x, eye.z, eye.y + 8.0);
            if cam_floor.is_finite() {
                eye.y = eye.y.max(cam_floor + 0.90);
            }
            return Some((eye, target, pose.fov_deg));
        }
        match self.fernbank_sports.active_sport {
            ActiveSport::XTrickySnow => {
                let s = &self.fernbank_sports.xtricky;
                let pos = bevy_math::Vec3::from_array(s.position);
                let fwd = bevy_math::Vec3::new(s.yaw_rad.sin(), 0.0, -s.yaw_rad.cos())
                    .normalize_or_zero();
                let eye = pos - fwd * 5.8 + bevy_math::Vec3::Y * 2.55;
                let target = pos + fwd * 4.0 + bevy_math::Vec3::Y * 1.1;
                let fov = if s.boost_active { 84.0 } else { 70.0 };
                return Some((eye, target, fov));
            }
            ActiveSport::Skate3 => {
                let s = &self.fernbank_sports.skate3;
                let pos = bevy_math::Vec3::from_array(s.board.position);
                let fwd = bevy_math::Vec3::new(s.board.yaw_rad.sin(), 0.0, -s.board.yaw_rad.cos())
                    .normalize_or_zero();
                let eye = pos - fwd * 4.2 + bevy_math::Vec3::Y * 1.75;
                let target = pos + fwd * 3.0 + bevy_math::Vec3::Y * 0.85;
                return Some((eye, target, 68.0));
            }
            ActiveSport::None => {}
        }
        if self.fernbank_zones.current_zone() == FernbankZone::VoyagerArena {
            let ads = self.fernbank_voyager.optic.ads_blend;
            let lean = self.fernbank_voyager.movement.lean_amount;
            if ads > 0.01 || lean.abs() > 0.01 {
                let look_dir = self.fernbank_look_dir();
                let right = look_dir
                    .cross(bevy_math::Vec3::Y)
                    .try_normalize()
                    .unwrap_or(bevy_math::Vec3::X);
                let lean_off = bevy_math::Vec3::from_array(
                    self.fernbank_voyager
                        .movement
                        .camera_offset_world(right.to_array()),
                );
                let base_eye = if self.game.player.first_person {
                    self.game.player.position + bevy_math::Vec3::Y * 1.62
                } else {
                    let (e, _) = self.game.camera_facing(self.zoom, self.renderer.follow);
                    e
                };
                let eye = base_eye + lean_off;
                let target = eye + look_dir * 30.0;
                return Some((eye, target, self.fernbank_voyager.effective_fov_deg()));
            }
        }
        None
    }
    fn step_fernbank_driving(&mut self, dt_s: f32) {
        use crate::fernbank_vehicles::{DistrictSurface, VehicleControlInput};
        use crate::fernbank_zones::FernbankZone;
        use foreplay_render::gaussian_causal_splats::CausalMaterialKind;

        let veh_input = if self.fernbank_vehicles.occupied {
            let steer = (if self.fernbank_held_d { 1.0 } else { 0.0 })
                - (if self.fernbank_held_a { 1.0 } else { 0.0 });
            VehicleControlInput {
                throttle: if self.fernbank_held_w { 1.0 } else { 0.0 },
                brake_reverse: if self.fernbank_held_s { 1.0 } else { 0.0 },
                steer,
                handbrake: self.fernbank_held_space,
                nitrous: self.fernbank_held_shift,
            }
        } else {
            VehicleControlInput::default()
        };

        let ref_y = self.fernbank_vehicles.position[1];
        let wheel_xz = self.fernbank_vehicles.wheel_ground_probe_xz();
        let wheel_ground_y = [
            self.fernbank_vehicle_ground_y(wheel_xz[0][0], wheel_xz[0][1], ref_y),
            self.fernbank_vehicle_ground_y(wheel_xz[1][0], wheel_xz[1][1], ref_y),
            self.fernbank_vehicle_ground_y(wheel_xz[2][0], wheel_xz[2][1], ref_y),
            self.fernbank_vehicle_ground_y(wheel_xz[3][0], wheel_xz[3][1], ref_y),
        ];
        let center_ground_y = self.fernbank_vehicle_ground_y(
            self.fernbank_vehicles.position[0],
            self.fernbank_vehicles.position[2],
            ref_y,
        );
        let (_, _, track_surf) = self.fernbank_vehicles.track.sample_ground(
            self.fernbank_vehicles.position[0],
            self.fernbank_vehicles.position[2],
        );
        let p = self.fernbank_vehicles.position;
        let on_paved_island_road = ((p[0] - 173.5).abs() <= 6.0 && (-68.0..=15.0).contains(&p[2]))
            || ((-62.0..=30.0).contains(&p[0]) && (p[2] - 174.0).abs() <= 4.8);
        let on_road_or_pad = crate::fernbank_zones::zone_floor_height_at(p).is_some()
            || on_paved_island_road
            || self.fernbank_raingame.walkable_floor_at(p).is_some();
        let (surface, offroad) = if track_surf == DistrictSurface::RampSteel {
            (DistrictSurface::RampSteel, false)
        } else if on_road_or_pad {
            (DistrictSurface::Asphalt, false)
        } else {
            (DistrictSurface::CoastalSand, true)
        };

        let prev_impacts = self.fernbank_vehicles.damage.total_impacts;
        self.fernbank_vehicles.step_fixed_120hz_with_terrain(
            veh_input,
            wheel_ground_y,
            center_ground_y,
            surface,
            offroad,
        );

        // World obstacle collision probes (buildings, rocks, trees, parked vehicles, colliders).
        if self.fernbank_vehicles.occupied {
            let spec = self.fernbank_vehicles.archetype.spec();
            let wheel_bottom_y =
                (self.fernbank_vehicles.position[1] - spec.ride_height_m()).max(center_ground_y);
            let probes = self.fernbank_vehicles.chassis_collision_probes();
            let mut best_hit: Option<([f32; 3], [f32; 3], f32)> = None;
            let mut best_closing = 0.0_f32;
            let veh_vel = bevy_math::Vec3::from_array(self.fernbank_vehicles.velocity);
            for probe in probes {
                let probe_floor = self.fernbank_vehicle_ground_y(probe[0], probe[2], ref_y);
                let test_y = wheel_bottom_y.max(probe_floor);
                if self.fernbank_vehicle_obstacle_blocked(probe[0], test_y, probe[2], 1.35) {
                    let d = 0.65_f32;
                    let nx = (i32::from(self.fernbank_vehicle_obstacle_blocked(
                        probe[0] - d,
                        test_y,
                        probe[2],
                        0.95,
                    )) - i32::from(self.fernbank_vehicle_obstacle_blocked(
                        probe[0] + d,
                        test_y,
                        probe[2],
                        0.95,
                    ))) as f32;
                    let nz = (i32::from(self.fernbank_vehicle_obstacle_blocked(
                        probe[0],
                        test_y,
                        probe[2] - d,
                        0.95,
                    )) - i32::from(self.fernbank_vehicle_obstacle_blocked(
                        probe[0],
                        test_y,
                        probe[2] + d,
                        0.95,
                    ))) as f32;
                    let out_n = bevy_math::Vec3::new(nx, 0.0, nz)
                        .try_normalize()
                        .unwrap_or_else(|| {
                            bevy_math::Vec3::new(
                                self.fernbank_vehicles.position[0] - probe[0],
                                0.0,
                                self.fernbank_vehicles.position[2] - probe[2],
                            )
                            .try_normalize()
                            .unwrap_or(-bevy_math::Vec3::from_array(
                                self.fernbank_vehicles.forward_vec(),
                            ))
                        });
                    let closing = -veh_vel.dot(out_n);
                    if closing > best_closing || best_hit.is_none() {
                        best_closing = closing;
                        best_hit = Some((
                            [probe[0], self.fernbank_vehicles.position[1], probe[2]],
                            out_n.to_array(),
                            0.28,
                        ));
                    }
                }
            }
            if let Some((hit_world, out_normal, pen_m)) = best_hit {
                let _ = self
                    .fernbank_vehicles
                    .resolve_external_obstacle_hit(hit_world, out_normal, pen_m);
            }
        }

        // Gaussian Causal Field wake advection + shockwave + micro-realism camera trauma on crash.
        let pos = bevy_math::Vec3::from_array(self.fernbank_vehicles.position);
        let fwd = bevy_math::Vec3::from_array(self.fernbank_vehicles.forward_vec());
        let veh_speed = bevy_math::Vec3::from_array(self.fernbank_vehicles.velocity)
            .with_y(0.0)
            .length();
        if self.fernbank_vehicles.occupied
            || self.fernbank_zones.current_zone() == FernbankZone::CitySampleHighway
        {
            let vortex_center = pos - fwd * 2.4;
            let vortex_omega = (veh_speed * 0.42).clamp(0.5, 22.0)
                * if self.fernbank_vehicles.is_drifting {
                    1.85
                } else {
                    1.0
                };
            let wind_dir = (-fwd * (veh_speed * 0.35 + 2.0) + bevy_math::Vec3::Y * 1.4)
                .try_normalize()
                .unwrap_or(bevy_math::Vec3::NEG_Z);
            self.renderer
                .update_fernbank_causal_field(vortex_center, vortex_omega, wind_dir);
        }

        if self.fernbank_vehicles.damage.total_impacts > prev_impacts {
            let impact_pos = pos + fwd * 1.1;
            let out_dir = (-fwd).with_y(0.45).normalize_or_zero();
            self.fernbank_micro.trigger_impact(
                crate::fernbank_micro_realism::ImpactImpulseKind::MeleeImpact,
                (0.45 + self.fernbank_vehicles.camera_trauma * 0.55).clamp(0.35, 1.0),
            );
            self.renderer
                .trigger_fernbank_causal_shockwave(impact_pos, 1.25, 18.0, 4.5, 26.0);
            self.renderer
                .spawn_fernbank_parry_sparks(impact_pos, out_dir);
            for i in 0..8 {
                let ang = (i as f32 / 8.0) * std::f32::consts::TAU;
                let radial =
                    bevy_math::Vec3::new(ang.cos(), 0.55 + 0.25 * (i % 2) as f32, ang.sin())
                        .normalize_or_zero();
                let (mat, color, scale) = if i % 2 == 0 {
                    (
                        CausalMaterialKind::Debris,
                        [2.6, 1.75, 0.55],
                        bevy_math::Vec3::splat(0.24),
                    )
                } else {
                    (
                        CausalMaterialKind::Smoke,
                        [0.72, 0.72, 0.76],
                        bevy_math::Vec3::splat(0.68),
                    )
                };
                self.renderer.spawn_fernbank_causal_splat(
                    impact_pos,
                    radial * (6.0 + (i as f32) * 1.2),
                    scale,
                    color,
                    0.78,
                    mat,
                    0.12,
                    0.08,
                    1.15,
                );
            }
        }

        if self.fernbank_vehicles.occupied {
            if self
                .fernbank_raingame
                .walkable_floor_at(self.fernbank_vehicles.position)
                .is_some()
            {
                let grip = self.fernbank_raingame.hydroplane_traction_factor(
                    self.fernbank_vehicles.position[0],
                    self.fernbank_vehicles.position[2],
                    veh_speed,
                );
                if grip < 0.85 && veh_speed > 10.0 {
                    let slip = 1.0 - (1.0 - grip) * dt_s * 0.6;
                    self.fernbank_vehicles.velocity[0] *= slip;
                    self.fernbank_vehicles.velocity[2] *= slip;
                }
            }
            self.game.player.position =
                bevy_math::Vec3::from_array(self.fernbank_vehicles.position);
            self.game.player.velocity =
                bevy_math::Vec3::from_array(self.fernbank_vehicles.velocity);
            self.game.player.mode = if self.fernbank_vehicles.airborne {
                Mode::Airborne
            } else {
                Mode::Grounded
            };
            let hud_yaw = Self::fernbank_vehicle_compass_yaw(&self.fernbank_vehicles);
            self.game.player.yaw = hud_yaw;
            self.game.yaw = hud_yaw;
        }
    }
    fn step_fernbank_open_world_modes(&mut self, dt_s: f32) {
        use crate::fernbank_sports::{ActiveSport, Skate3Input, SportParticleKind, XTrickyInput};
        use crate::fernbank_vehicles::VehicleVfxKind;
        use crate::fernbank_zones::{FernbankZone, VoyagerHitFeedback, VoyagerTargetKind};
        use foreplay_render::gaussian_causal_splats::CausalMaterialKind;

        self.fernbank_zones.tick(dt_s);

        // 1. Live CitySample Driving & Demolition Simulation (120 Hz + 4-wheel terrain + obstacle collision).
        self.step_fernbank_driving(dt_s);
        let rg_veh_pos = self
            .fernbank_vehicles
            .occupied
            .then_some(self.fernbank_vehicles.position);
        let rg_veh_vel = self
            .fernbank_vehicles
            .occupied
            .then_some(self.fernbank_vehicles.velocity);
        let rg_impact = self.fernbank_raingame.step_fixed_120hz(
            dt_s,
            self.game.player.position.to_array(),
            rg_veh_pos,
            rg_veh_vel,
        );
        if rg_impact > 0.0 && self.fernbank_vehicles.occupied {
            self.fernbank_vehicles.velocity[0] *= 0.92;
            self.fernbank_vehicles.velocity[2] *= 0.92;
        }
        for ev in self.fernbank_raingame.vfx_queue.iter().take(6) {
            let origin = bevy_math::Vec3::from_array(ev.position);
            let dir = bevy_math::Vec3::from_array(ev.velocity)
                .try_normalize()
                .unwrap_or(bevy_math::Vec3::Y);
            self.renderer
                .spawn_fernbank_tracer_with_lifetime(origin, dir, ev.color, ev.lifetime_s);
        }

        // 2. Live 1:1 Voyager Tactical Arena (lean, ADS, auto-fire, ballistics, targets, drones).
        self.fernbank_voyager
            .movement
            .set_lean_input(self.fernbank_held_z, self.fernbank_held_c);
        self.fernbank_voyager.optic.ads_held = self.voyager_ads && self.mouse_look_captured;
        if self.fernbank_in_voyager_arena()
            && self.voyager_trigger_held
            && self.mouse_look_captured
            && self.fernbank_voyager.active_weapon().spec().full_auto
        {
            self.fire_fernbank_voyager_shot();
        }
        let feedback = self.fernbank_voyager.tick(dt_s).to_vec();
        for ev in feedback {
            match ev {
                VoyagerHitFeedback::Hit {
                    impact_pos, damage, ..
                } => {
                    let pos = bevy_math::Vec3::from_array(impact_pos);
                    self.spawn_fernbank_enemy_burst(pos, [3.0, 2.35, 0.75], 3);
                    self.tell(format!("Sisko    /    HIT -{damage:.0}"));
                }
                VoyagerHitFeedback::Headshot {
                    impact_pos, damage, ..
                } => {
                    let pos = bevy_math::Vec3::from_array(impact_pos);
                    self.spawn_fernbank_enemy_burst(pos, [3.4, 0.85, 0.45], 5);
                    if let Some(sound) = &mut self.sound {
                        sound.trigger_fernbank_parry(true);
                    }
                    self.tell(format!("Sisko    /    HEADSHOT CRIT -{damage:.0}!"));
                }
                VoyagerHitFeedback::TargetDown {
                    kind,
                    impact_pos,
                    was_headshot,
                    ..
                } => {
                    let pos = bevy_math::Vec3::from_array(impact_pos);
                    let rays = if kind == VoyagerTargetKind::ArmoredDrone {
                        8
                    } else {
                        5
                    };
                    self.spawn_fernbank_enemy_burst(pos, [3.4, 1.45, 0.35], rays);
                    let label = match kind {
                        VoyagerTargetKind::SteelPopup => "STEEL TARGET DOWN",
                        VoyagerTargetKind::ArmoredDrone => "ARMORED DRONE DESTROYED",
                    };
                    if was_headshot {
                        self.tell(format!("Sisko    /    {label} (CRIT)"));
                    } else {
                        self.tell(format!("Sisko    /    {label}"));
                    }
                }
                VoyagerHitFeedback::KillStreak { streak, .. } => {
                    self.tell(format!("Sisko    /    KILL STREAK x{streak}!"));
                }
            }
        }

        // 3. Live Action Sports (Alpine Snowboarding & Skate Plaza).
        match self.fernbank_sports.active_sport {
            ActiveSport::XTrickySnow => {
                let steer = (if self.fernbank_held_d { 1.0 } else { 0.0 })
                    - (if self.fernbank_held_a { 1.0 } else { 0.0 });
                let input = XTrickyInput {
                    steer,
                    tuck: self.fernbank_held_w,
                    brake_carve: self.fernbank_held_s,
                    jump_held: self.fernbank_held_space,
                    jump_released: self.fernbank_space_released,
                    boost_held: self.fernbank_held_shift,
                    grab_indy: self.fernbank_held_q,
                    grab_method: self.fernbank_held_e,
                    uber_trick: self.fernbank_held_r,
                    flip_pitch: if self.fernbank_held_s { -1.0 } else { 0.0 },
                    wingsuit_deploy: false,
                };
                if let Some(handoff) = self.fernbank_sports.step_xtricky(input, dt_s) {
                    self.launch_wingsuit_from_handoff(handoff);
                } else {
                    self.game.player.position =
                        bevy_math::Vec3::from_array(self.fernbank_sports.xtricky.position);
                    self.game.player.velocity =
                        bevy_math::Vec3::from_array(self.fernbank_sports.xtricky.velocity);
                    self.game.player.yaw = self.fernbank_sports.xtricky.yaw_rad;
                }
            }
            ActiveSport::Skate3 => {
                let carve = (if self.fernbank_held_d { 1.0 } else { 0.0 })
                    - (if self.fernbank_held_a { 1.0 } else { 0.0 });
                let input = Skate3Input {
                    push: self.fernbank_held_w,
                    brake: self.fernbank_held_s,
                    carve,
                    ollie_held: self.fernbank_held_space,
                    ollie_released: self.fernbank_space_released,
                    kickflip: self.fernbank_held_q,
                    heelflip: self.fernbank_held_e,
                    shuvit_360: self.fernbank_held_r,
                    manual_tilt: 0.0,
                    revert_pressed: self.fernbank_revert_pressed,
                    pump_held: self.fernbank_held_shift,
                };
                self.fernbank_sports.step_skate3(input, dt_s);
                self.game.player.position =
                    bevy_math::Vec3::from_array(self.fernbank_sports.skate3.board.position);
                self.game.player.velocity =
                    bevy_math::Vec3::from_array(self.fernbank_sports.skate3.velocity);
                self.game.player.yaw = self.fernbank_sports.skate3.board.yaw_rad;
            }
            ActiveSport::None => {}
        }
        self.fernbank_space_released = false;
        self.fernbank_revert_pressed = false;

        // 4. Emit 3D HDR VFX particles into fernbank_vfx_pass for Vehicles, Voyager & Sports.
        self.fernbank_vfx_emit_accum += dt_s;
        if self.fernbank_vfx_emit_accum >= 0.045 {
            self.fernbank_vfx_emit_accum = 0.0;

            // Vehicle VFX (tire smoke, hub sparks, nitrous flames, engine smoke/fire, impact sparks).
            if self.fernbank_vehicles.occupied
                || self.fernbank_zones.current_zone() == FernbankZone::CitySampleHighway
            {
                let vdata = self.fernbank_vehicles.build_live_vehicle_render_data();
                for ev in vdata.vfx_events.iter().take(6) {
                    let origin = bevy_math::Vec3::from_array(ev.position);
                    let dir = bevy_math::Vec3::from_array(ev.velocity)
                        .try_normalize()
                        .unwrap_or(bevy_math::Vec3::Y);
                    let color = match ev.kind {
                        VehicleVfxKind::NitrousFlame => [0.55, 1.85, 3.4],
                        VehicleVfxKind::HubSpark | VehicleVfxKind::ImpactSparks => [3.2, 2.2, 0.65],
                        VehicleVfxKind::EngineFire => [3.4, 1.15, 0.25],
                        VehicleVfxKind::GlassShatter => [1.8, 2.2, 2.6],
                        VehicleVfxKind::TireSmoke | VehicleVfxKind::EngineSmoke => {
                            [1.15, 1.18, 1.25]
                        }
                    };
                    self.renderer.spawn_fernbank_tracer_with_lifetime(
                        origin,
                        dir,
                        color,
                        ev.lifetime_s.clamp(0.08, 0.32),
                    );
                }

                // Per-wheel causal tire smoke, off-road dust/sand, hub sparks, and nitrous trails.
                if self.fernbank_vehicles.occupied {
                    let spec = self.fernbank_vehicles.archetype.spec();
                    let veh_speed = bevy_math::Vec3::from_array(self.fernbank_vehicles.velocity)
                        .with_y(0.0)
                        .length();
                    let veh_fwd = bevy_math::Vec3::from_array(self.fernbank_vehicles.forward_vec());
                    for w in &self.fernbank_vehicles.wheels {
                        if w.hub_spark_intensity > 0.15 {
                            let p = bevy_math::Vec3::from_array(w.world_pos);
                            self.renderer.spawn_fernbank_causal_splat(
                                p,
                                (-veh_fwd * 4.5) + bevy_math::Vec3::Y * 2.2,
                                bevy_math::Vec3::splat(0.22),
                                [3.1, 1.9, 0.45],
                                0.85,
                                CausalMaterialKind::Debris,
                                0.12,
                                0.08,
                                0.45,
                            );
                        } else if w.grounded
                            && (w.tire_smoke_intensity > 0.14
                                || (self.fernbank_vehicles.external_offroad && veh_speed > 4.5))
                        {
                            let contact = bevy_math::Vec3::from_array(w.world_pos)
                                - bevy_math::Vec3::Y * (spec.wheel_radius_m * 0.65);
                            let tint = if self.fernbank_vehicles.external_offroad {
                                [0.78, 0.66, 0.46]
                            } else {
                                [0.72, 0.74, 0.78]
                            };
                            let opacity = w.tire_smoke_intensity.max(
                                if self.fernbank_vehicles.external_offroad {
                                    (veh_speed / 24.0).clamp(0.22, 0.65)
                                } else {
                                    0.0
                                },
                            );
                            self.renderer.spawn_fernbank_causal_splat(
                                contact,
                                (-veh_fwd * (veh_speed * 0.18 + 1.2)) + bevy_math::Vec3::Y * 1.1,
                                bevy_math::Vec3::splat(0.70 + opacity * 0.45),
                                tint,
                                (0.28 + opacity * 0.42).clamp(0.25, 0.72),
                                CausalMaterialKind::Smoke,
                                0.18,
                                0.14,
                                1.1,
                            );
                        }
                    }
                    if self.fernbank_vehicles.drivetrain.nitrous_active {
                        let rear = bevy_math::Vec3::from_array(self.fernbank_vehicles.position)
                            - veh_fwd * spec.half_extents[2];
                        self.renderer.spawn_fernbank_causal_splat(
                            rear,
                            -veh_fwd * 8.0 + bevy_math::Vec3::Y * 0.5,
                            bevy_math::Vec3::splat(0.55),
                            [0.55, 1.45, 2.8],
                            0.72,
                            CausalMaterialKind::Smoke,
                            0.14,
                            0.10,
                            0.42,
                        );
                    }
                }
            }

            // Voyager ballistic tracers & drone explosions.
            for proj in self.fernbank_voyager.projectiles.iter().take(6) {
                let origin = bevy_math::Vec3::from_array(proj.pos);
                let dir = bevy_math::Vec3::from_array(proj.vel)
                    .try_normalize()
                    .unwrap_or(bevy_math::Vec3::Z);
                let color = [
                    proj.tracer_rgba[0] * 2.8,
                    proj.tracer_rgba[1] * 2.4,
                    proj.tracer_rgba[2] * 1.6,
                ];
                self.renderer
                    .spawn_fernbank_tracer_with_lifetime(origin, dir, color, 0.08);
            }

            // X-Tricky snow rooster-tails / UBER trail & Skate3 rail grind sparks.
            for p in self.fernbank_sports.active_particles().iter().take(6) {
                let origin = bevy_math::Vec3::from_array(p.position);
                let dir = bevy_math::Vec3::from_array(p.velocity)
                    .try_normalize()
                    .unwrap_or(bevy_math::Vec3::Y);
                let color = match p.kind {
                    SportParticleKind::SnowRoosterTail | SportParticleKind::LandPowderBurst => {
                        [1.65, 1.85, 2.15]
                    }
                    SportParticleKind::UberSpeedTrail => [0.85, 2.65, 3.25],
                    SportParticleKind::GrindSpark => [3.25, 1.95, 0.45],
                };
                self.renderer
                    .spawn_fernbank_tracer_with_lifetime(origin, dir, color, 0.14);
            }
        }
    }
    fn launch_wingsuit_from_handoff(&mut self, handoff: crate::fernbank_sports::WingsuitHandoff) {
        self.game.player.position = bevy_math::Vec3::from_array(handoff.position);
        self.game.player.velocity = bevy_math::Vec3::from_array(handoff.velocity);
        self.game.player.yaw = handoff.yaw_rad;
        self.game.player.pitch = handoff.pitch_rad;
        self.game.player.mode = Mode::Airborne;
        if !self.fernbank_loco.wingsuit_active {
            let _ = self.fernbank_loco.toggle_wingsuit(
                Mode::Airborne,
                &mut self.game.player.velocity,
                self.game.player.yaw,
            );
        }
        self.tell("Flight    /    Alpine Cliff Wingsuit Launch!");
    }
    fn hyper_demo_live_gameplay(&self) -> bool {
        self.config.profile == AssetProfile::Hyper
            && self.page == Page::Game
            && self.game.play.walking()
            && self.tour.is_none()
            && self
                .hyper_demo
                .as_ref()
                .is_some_and(|d| d.phase() != DemoPhase::CaveMenu)
    }
    fn hyper_demo_campaign_interact_priority(&self) -> bool {
        self.game.transfer_target().is_some()
            || self.game.color_target().is_some()
            || self.game.play.near_treasure()
            || self.game.starwheel_ready()
            || self.game.gate_prompt().is_some()
            || self.game.ride_prompt().is_some()
            || self.game.zip_prompt().is_some()
    }
    fn clear_hyper_demo_inputs(&mut self) {
        self.hyper_demo_guard_held = false;
        self.hyper_demo_shift_held = false;
        self.hyper_demo_pending_melee = None;
        self.hyper_demo_pending_bow = false;
        self.hyper_demo_pending_dodge = false;
        self.hyper_demo_pending_gather = false;
        self.hyper_demo_pending_collect_loot = false;
        self.hyper_demo_pending_tonic = false;
    }
    fn hyper_demo_anchor_from_campaign(&self) -> bevy_math::Vec3 {
        let p = self.game.player.position;
        let fy = self.game.floor.floor(p.x, p.z, p.y + 4.0);
        let y = if fy.is_finite() { fy } else { p.y };
        bevy_math::Vec3::new(p.x, y, p.z)
    }
    fn hyper_demo_rotation_from_campaign(&self) -> f32 {
        let yaw = self.game.player.yaw;
        let world_fwd_angle = (-yaw.cos()).atan2(yaw.sin());
        let demo_axis_angle = 14.0_f32.atan2(18.0);
        world_fwd_angle - demo_axis_angle
    }
    fn hyper_demo_local_to_world_xz(&self, lx: f32, lz: f32) -> [f32; 2] {
        let (s, c) = self.hyper_demo_rot.sin_cos();
        [lx * c - lz * s, lx * s + lz * c]
    }
    fn restart_hyper_demo(&mut self) {
        if self.config.profile != AssetProfile::Hyper
            || self.config.isolated
            || self.config.walk.is_some()
        {
            return;
        }
        let hero = if self.renderer.actor.is_secondary() {
            HeroKind::Quinn
        } else {
            HeroKind::Manny
        };
        let mut demo = create_boxed_hyper_demo(hero);
        if self.game.map == crate::hyper_survival_world::MAP_ID_CAVE_BLOCKOUT {
            self.hyper_demo_origin = bevy_math::Vec3::ZERO;
            self.hyper_demo_rot = 0.0;
        } else {
            let _ = demo.start_demo(hero);
            self.hyper_demo_origin = self.hyper_demo_anchor_from_campaign();
            self.hyper_demo_rot = self.hyper_demo_rotation_from_campaign();
        }
        self.clear_hyper_demo_inputs();
        self.hyper_demo_recipe_cursor = 0;
        self.hyper_demo = Some(demo);
        self.refresh_hyper_demo_static_ground_cache();
    }
    fn refresh_hyper_demo_static_ground_cache(&mut self) {
        let mut gather_positions =
            std::mem::take(&mut self.hyper_demo_static_cache.gather_positions);
        let mut station_positions =
            std::mem::take(&mut self.hyper_demo_static_cache.station_positions);
        gather_positions.clear();
        station_positions.clear();
        self.hyper_demo_static_cache.valid = false;
        self.hyper_demo_static_cache.pond_center = None;
        let Some(demo) = &self.hyper_demo else {
            self.hyper_demo_static_cache.gather_positions = gather_positions;
            self.hyper_demo_static_cache.station_positions = station_positions;
            return;
        };
        if demo.phase() == DemoPhase::CaveMenu {
            self.hyper_demo_static_cache.gather_positions = gather_positions;
            self.hyper_demo_static_cache.station_positions = station_positions;
            return;
        }
        let pond_center = demo.pond().map(|p| self.hyper_demo_ground_point(p.center));
        gather_positions.extend(
            demo.gather_spots()
                .into_iter()
                .map(|s| self.hyper_demo_ground_point(s.position)),
        );
        station_positions.extend(
            demo.crafting_stations()
                .into_iter()
                .map(|st| self.hyper_demo_ground_point(st.position)),
        );
        self.hyper_demo_static_cache = HyperDemoStaticGroundCache {
            origin: self.hyper_demo_origin,
            rot: self.hyper_demo_rot,
            valid: true,
            pond_center,
            gather_positions,
            station_positions,
        };
    }
    fn hyper_demo_ground_point(&self, local: [f32; 3]) -> bevy_math::Vec3 {
        let [dx, dz] = self.hyper_demo_local_to_world_xz(local[0], local[2]);
        let wx = self.hyper_demo_origin.x + dx;
        let wz = self.hyper_demo_origin.z + dz;
        let fy = self
            .game
            .floor
            .floor(wx, wz, self.hyper_demo_origin.y + 8.0);
        let ground_y = if fy.is_finite() {
            fy
        } else {
            self.hyper_demo_origin.y
        };
        bevy_math::Vec3::new(wx, ground_y + local[1], wz)
    }
    fn try_hyper_demo_e(&mut self) -> bool {
        let Some(demo) = &mut self.hyper_demo else {
            return false;
        };
        let Some(p) = demo.player_position() else {
            return false;
        };
        let dist_sq = |target: [f32; 3]| {
            let dx = target[0] - p[0];
            let dz = target[2] - p[2];
            dx * dx + dz * dz
        };
        if demo.loot_drops().iter().any(|l| {
            !l.collected
                && dist_sq(l.position)
                    <= DEFAULT_LOOT_PICKUP_RADIUS_M * DEFAULT_LOOT_PICKUP_RADIUS_M + 1.0
        }) {
            self.hyper_demo_pending_collect_loot = true;
            return true;
        }
        if demo
            .gather_spots()
            .iter()
            .any(|g| g.is_ready() && dist_sq(g.position) <= (g.interact_radius_m + 0.5).powi(2))
        {
            self.hyper_demo_pending_gather = true;
            return true;
        }
        if let Some(bench) = demo.crafting_stations().into_iter().find(|s| {
            s.kind == CraftingStationKind::Workbench
                && dist_sq(s.position) <= s.interact_radius_m.powi(2)
        }) {
            let ids = demo.ids();
            let craft_res = if let Some(inv) = demo.player_inventory() {
                if inv.count(ids.item_iron_blade) == 0
                    && inv.count(ids.item_wood) >= 2
                    && inv.count(ids.item_iron_ore) >= 3
                {
                    demo.craft_at_station(bench.id, ids.recipe_iron_blade, 1)
                        .map(|_| "Crafted Iron Blade at Workbench (+damage!)")
                } else if inv.count(ids.item_herbs) >= 2 {
                    demo.craft_at_station(bench.id, ids.recipe_healing_tonic, 1)
                        .map(|_| "Crafted Healing Tonic at Workbench")
                } else if inv.count(ids.item_wood) >= 1 && inv.count(ids.item_stone) >= 1 {
                    demo.craft_at_station(bench.id, ids.recipe_arrows, 1)
                        .map(|_| "Crafted 6 Arrows at Workbench")
                } else {
                    Err(foreplay_sim::hyper_demo::HyperDemoError::OutOfRange {
                        distance_m: 0.0,
                        max_range_m: 0.0,
                    })
                }
            } else {
                return false;
            };
            match craft_res {
                Ok(msg) => self.tell(msg),
                Err(_) => self.tell("Workbench  ·  Need 2 Wood + 3 Iron Ore (Iron Blade), 2 Herbs (Tonic), or Wood + Stone (Arrows)"),
            }
            return true;
        }
        false
    }
    fn trigger_hyper_demo_craft(&mut self) {
        let Some(demo) = &mut self.hyper_demo else {
            return;
        };
        let ids = demo.ids();
        let Some(player_pos) = demo.player_position() else {
            return;
        };
        let near_workbench = demo.crafting_stations().into_iter().find(|s| {
            s.kind == CraftingStationKind::Workbench
                && ((s.position[0] - player_pos[0]).powi(2)
                    + (s.position[2] - player_pos[2]).powi(2))
                    <= s.interact_radius_m.powi(2)
        });
        let Some(inv) = demo.player_inventory() else {
            return;
        };
        let wood = inv.count(ids.item_wood);
        let stone = inv.count(ids.item_stone);
        let herbs = inv.count(ids.item_herbs);
        let ore = inv.count(ids.item_iron_ore);
        let has_iron_blade = inv.count(ids.item_iron_blade) > 0;
        let has_campfire_kit = inv.count(ids.item_campfire) > 0;

        if let Some(bench) = &near_workbench
            && !has_iron_blade
            && wood >= 2
            && ore >= 3
            && demo
                .craft_at_station(bench.id, ids.recipe_iron_blade, 1)
                .is_ok()
        {
            self.tell("Forged Iron Blade at Workbench!");
            return;
        }
        let choices = [0usize, 1, 2];
        for step in 0..choices.len() {
            let pick = (self.hyper_demo_recipe_cursor + step) % choices.len();
            match pick {
                0 if herbs >= 2 => {
                    if demo.craft_personal(ids.recipe_healing_tonic, 1).is_ok() {
                        self.hyper_demo_recipe_cursor = (pick + 1) % choices.len();
                        self.tell("Crafted Healing Tonic (+HP/Stam)");
                        return;
                    }
                }
                1 if wood >= 1 && stone >= 1 => {
                    if demo.craft_personal(ids.recipe_arrows, 1).is_ok() {
                        self.hyper_demo_recipe_cursor = (pick + 1) % choices.len();
                        self.tell("Fletched 6 Hunting Arrows");
                        return;
                    }
                }
                2 if has_campfire_kit => {
                    if demo.place_campfire().is_ok() {
                        self.hyper_demo_recipe_cursor = (pick + 1) % choices.len();
                        self.tell("Campfire Lit!");
                        return;
                    }
                }
                2 if wood >= 3 && stone >= 2 => {
                    if demo.craft_personal(ids.recipe_campfire, 1).is_ok() {
                        let _ = demo.place_campfire();
                        self.hyper_demo_recipe_cursor = (pick + 1) % choices.len();
                        self.tell("Crafted & Lit Campfire!");
                        return;
                    }
                }
                _ => {}
            }
        }
        if !has_iron_blade && wood >= 2 && ore >= 3 && near_workbench.is_none() {
            self.tell("Materials ready for Iron Blade — return to Workbench!");
        } else {
            self.tell("Craft  ·  Need 2 Herbs (Tonic), Wood+Stone (Arrows), or 2 Wood + 3 Iron Ore (Workbench)");
        }
    }
    fn step_hyper_demo_tick(&mut self, cmd: Command, was_respawning: bool) {
        let origin = self.hyper_demo_origin;
        let (rot_s, rot_c) = self.hyper_demo_rot.sin_cos();
        let world_to_local = |wx: f32, wz: f32| [wx * rot_c + wz * rot_s, -wx * rot_s + wz * rot_c];
        let local_to_world = |lx: f32, lz: f32| [lx * rot_c - lz * rot_s, lx * rot_s + lz * rot_c];
        let Some(demo) = &mut self.hyper_demo else {
            return;
        };
        if demo.phase() == DemoPhase::CaveMenu {
            return;
        }
        if cmd.arrival.is_some() || (was_respawning && self.game.play.respawn_seconds().is_none()) {
            let [rel_x, rel_z] = world_to_local(
                self.game.player.position.x - origin.x,
                self.game.player.position.z - origin.z,
            );
            let _ = demo.set_player_position([rel_x, 0.0, rel_z]);
        } else if demo
            .player_combat()
            .is_none_or(|c| c.dodge_ticks_remaining == 0)
        {
            let [rel_x, rel_z] = world_to_local(
                self.game.player.position.x - origin.x,
                self.game.player.position.z - origin.z,
            );
            let _ = demo.set_player_position([rel_x, 0.0, rel_z]);
        }

        let yaw = self.game.player.yaw;
        let pitch = self.game.player.pitch;
        let fwd_world = [yaw.sin(), -yaw.cos()];
        let right_world = [yaw.cos(), yaw.sin()];
        let move_world = [
            (right_world[0] * cmd.movement[0] + fwd_world[0] * cmd.movement[2]).clamp(-1.0, 1.0),
            (right_world[1] * cmd.movement[0] + fwd_world[1] * cmd.movement[2]).clamp(-1.0, 1.0),
        ];
        let move_xz = world_to_local(move_world[0], move_world[1]);
        let cos_p = pitch.cos();
        let fwd_local = world_to_local(fwd_world[0], fwd_world[1]);
        let aim_dir = [fwd_local[0] * cos_p, pitch.sin(), fwd_local[1] * cos_p];
        let input = DemoInput {
            move_xz,
            sprint: (cmd.buttons & foreplay_player::hyper::session::SPRINT) != 0,
            aim_dir: Some(aim_dir),
            melee_strike: self.hyper_demo_pending_melee.take(),
            bow_shot: std::mem::take(&mut self.hyper_demo_pending_bow),
            guard_held: self.hyper_demo_guard_held,
            dodge_roll: std::mem::take(&mut self.hyper_demo_pending_dodge),
            set_weapon_drawn: None,
            gather_nearest: std::mem::take(&mut self.hyper_demo_pending_gather),
            collect_loot: std::mem::take(&mut self.hyper_demo_pending_collect_loot),
            use_healing_tonic: std::mem::take(&mut self.hyper_demo_pending_tonic),
        };

        let mut feedback: Option<String> = None;
        let mut equipped_iron = false;
        let ids = demo.ids();
        for ev in demo.step_input(input) {
            match ev {
                DemoEvent::PerfectParry {
                    reflected_damage, ..
                } => {
                    feedback = Some(format!(
                        "PERFECT PARRY! Boss Staggered ({reflected_damage:.0} dmg)"
                    ));
                }
                DemoEvent::BossDefeated { .. } => {
                    feedback = Some("Ruin Behemoth Defeated! Press E near relic chest!".to_owned());
                }
                DemoEvent::DemoVictory { .. } => {
                    feedback = Some("VICTORY! Trophy Core Claimed!".to_owned());
                }
                DemoEvent::PlayerMeleeAttack {
                    hit_boss: true,
                    damage,
                    is_crit,
                    ..
                } => {
                    let crit = if *is_crit { " CRIT!" } else { "" };
                    feedback = Some(format!("Hit Ruin Behemoth for {damage:.0} dmg{crit}"));
                }
                DemoEvent::ArrowHitBoss {
                    damage, is_crit, ..
                } => {
                    let crit = if *is_crit { " CRIT!" } else { "" };
                    feedback = Some(format!("Arrow hit Boss for {damage:.0} dmg{crit}"));
                }
                DemoEvent::ResourceGathered { kind, quantity, .. } => {
                    feedback = Some(format!("Gathered +{quantity} {kind:?}"));
                }
                DemoEvent::ConsumableUsed {
                    health_restored, ..
                } => {
                    feedback = Some(format!("Healing Tonic +{health_restored:.0} HP"));
                }
                DemoEvent::BossAttackResolved { damage, .. } if *damage > 0.0 => {
                    feedback = Some(format!("Boss struck you for {damage:.0} dmg!"));
                }
                _ => {}
            }
        }
        if let Some(inv) = demo.player_inventory()
            && inv.count(ids.item_iron_blade) > 0
            && inv.equipped_in(EquipSlot::MainHand) != Some(ids.item_iron_blade)
        {
            equipped_iron = demo
                .equip_item(EquipSlot::MainHand, ids.item_iron_blade)
                .is_ok();
        }
        if demo
            .player_combat()
            .is_some_and(|c| c.dodge_ticks_remaining > 0)
            && let Some(pos) = demo.player_position()
        {
            let [dx, dz] = local_to_world(pos[0], pos[2]);
            let wx = origin.x + dx;
            let wz = origin.z + dz;
            let fy = self
                .game
                .floor
                .floor(wx, wz, self.game.player.position.y + 1.5);
            self.game.player.position.x = wx;
            self.game.player.position.z = wz;
            if fy.is_finite() {
                self.game.player.position.y = fy;
            }
        }
        if equipped_iron {
            self.tell("Equipped Forged Iron Blade!");
        } else if let Some(msg) = feedback {
            self.tell(msg);
        }
    }
    fn build_hyper_demo_visual_frame(
        &self,
    ) -> (
        Vec<crate::hyper_actor::DemoDeerPose>,
        crate::hyper_draw::HyperDemoSceneSnapshot,
    ) {
        let Some(demo) = &self.hyper_demo else {
            return (Vec::new(), Default::default());
        };
        if demo.phase() == DemoPhase::CaveMenu {
            return (Vec::new(), Default::default());
        }
        let deer: Vec<_> = demo
            .deer_herd()
            .into_iter()
            .map(|d| {
                let speed = (d.velocity[0] * d.velocity[0] + d.velocity[2] * d.velocity[2]).sqrt();
                let behavior = match d.behavior {
                    DeerBehavior::Grazing => crate::hyper_actor::DemoDeerBehavior::Grazing,
                    DeerBehavior::WalkingToPond => {
                        crate::hyper_actor::DemoDeerBehavior::WalkingToPond
                    }
                    DeerBehavior::DrinkingAtPond => {
                        crate::hyper_actor::DemoDeerBehavior::DrinkingAtPond
                    }
                    DeerBehavior::Alert => crate::hyper_actor::DemoDeerBehavior::Alert,
                    DeerBehavior::Fleeing => crate::hyper_actor::DemoDeerBehavior::Fleeing,
                };
                crate::hyper_actor::DemoDeerPose {
                    id: d.id.0,
                    position: self.hyper_demo_ground_point(d.position),
                    facing_xz: self.hyper_demo_local_to_world_xz(d.facing[0], d.facing[2]),
                    speed_mps: speed,
                    behavior,
                    seed: (d.id.0 % 97) as f32 * 0.13,
                }
            })
            .collect();

        let static_cache = (self.hyper_demo_static_cache.valid
            && self.hyper_demo_static_cache.origin == self.hyper_demo_origin
            && self.hyper_demo_static_cache.rot == self.hyper_demo_rot)
            .then_some(&self.hyper_demo_static_cache);
        let pond = demo.pond().map(|p| crate::hyper_draw::HyperDemoPondVisual {
            center: static_cache
                .and_then(|c| c.pond_center)
                .unwrap_or_else(|| self.hyper_demo_ground_point(p.center)),
            radius_m: p.radius_m,
        });
        let boss = demo.boss().map(|b| {
            let telegraph_progress = if b.telegraph_total_ticks > 0 {
                1.0 - (b.telegraph_ticks_remaining as f32 / b.telegraph_total_ticks as f32)
            } else {
                0.0
            };
            crate::hyper_draw::HyperDemoBossVisual {
                alive: b.is_alive(),
                state: b.state,
                attack: Some(b.pending_attack),
                position: self.hyper_demo_ground_point(b.position),
                facing_xz: self.hyper_demo_local_to_world_xz(b.facing[0], b.facing[2]),
                hp_ratio: (b.health / b.max_health.max(1.0)) as f32,
                poise_ratio: (b.poise / b.max_poise.max(1.0)) as f32,
                telegraph_progress,
            }
        });
        let gather_spots = demo
            .gather_spots()
            .into_iter()
            .enumerate()
            .map(|(i, s)| crate::hyper_draw::HyperDemoGatherVisual {
                kind: s.kind,
                position: static_cache
                    .and_then(|c| c.gather_positions.get(i).copied())
                    .unwrap_or_else(|| self.hyper_demo_ground_point(s.position)),
                charges_remaining: s.charges,
            })
            .collect();
        let stations = demo
            .crafting_stations()
            .into_iter()
            .enumerate()
            .map(|(i, st)| crate::hyper_draw::HyperDemoStationVisual {
                kind: st.kind,
                position: static_cache
                    .and_then(|c| c.station_positions.get(i).copied())
                    .unwrap_or_else(|| self.hyper_demo_ground_point(st.position)),
            })
            .collect();
        let loot_drops = demo
            .loot_drops()
            .into_iter()
            .filter(|l| !l.collected)
            .map(|l| crate::hyper_draw::HyperDemoLootVisual {
                position: self.hyper_demo_ground_point(l.position),
            })
            .collect();
        let mut arrows = Vec::new();
        {
            let world = demo.world();
            for row in world.iter_entities() {
                if let Some(a) = world.get::<ArrowProjectile>(row.id()) {
                    let [dx, dz] = self.hyper_demo_local_to_world_xz(a.position[0], a.position[2]);
                    let [vx, vz] = self.hyper_demo_local_to_world_xz(a.velocity[0], a.velocity[2]);
                    arrows.push(crate::hyper_draw::HyperDemoArrowVisual {
                        position: bevy_math::Vec3::new(
                            self.hyper_demo_origin.x + dx,
                            self.hyper_demo_origin.y + a.position[1],
                            self.hyper_demo_origin.z + dz,
                        ),
                        velocity: bevy_math::Vec3::new(vx, a.velocity[1], vz),
                    });
                }
            }
        }
        (
            deer,
            crate::hyper_draw::HyperDemoSceneSnapshot {
                pond,
                boss,
                gather_spots,
                stations,
                arrows,
                loot_drops,
            },
        )
    }
    fn build_hyper_demo_hud_state(&self) -> Option<crate::hyper_widgets::DemoHudState> {
        if !self.hyper_demo_live_gameplay() {
            return None;
        }
        let demo = self.hyper_demo.as_ref()?;
        let ids = demo.ids();
        let hero = demo.selected_hero();
        let prof = hero.profile();
        let player_pos = demo.player_position().unwrap_or([0.0; 3]);
        let inv = demo.player_inventory()?;
        let combat = demo.player_combat()?;

        let iron_equipped = inv.equipped_in(EquipSlot::MainHand) == Some(ids.item_iron_blade);
        let wood = inv.count(ids.item_wood);
        let stone = inv.count(ids.item_stone);
        let herbs = inv.count(ids.item_herbs);
        let iron = inv.count(ids.item_iron_ore);
        let arrows = inv.count(ids.item_arrows);
        let tonics = inv.count(ids.item_healing_tonic);

        let dist_sq = |target: [f32; 3]| {
            let dx = target[0] - player_pos[0];
            let dz = target[2] - player_pos[2];
            dx * dx + dz * dz
        };
        let nearby_prompt = if demo.loot_drops().iter().any(|l| {
            !l.collected && dist_sq(l.position) <= (DEFAULT_LOOT_PICKUP_RADIUS_M + 1.0).powi(2)
        }) {
            Some("E   Claim Boss Trophy & Spoils".to_owned())
        } else if let Some(spot) = demo
            .gather_spots()
            .into_iter()
            .filter(|g| g.is_ready() && dist_sq(g.position) <= (g.interact_radius_m + 0.5).powi(2))
            .min_by(|a, b| dist_sq(a.position).total_cmp(&dist_sq(b.position)))
        {
            let what = match spot.kind {
                GatherResourceKind::Wood => "Timber Logs",
                GatherResourceKind::Stone => "Stone Quarry",
                GatherResourceKind::Herbs => "Wild Herbs",
                GatherResourceKind::IronOre => "Iron Ore Vein",
            };
            Some(format!(
                "E   Gather {what} ({}/{})",
                spot.charges, spot.max_charges
            ))
        } else if demo.crafting_stations().iter().any(|s| {
            s.kind == CraftingStationKind::Workbench
                && dist_sq(s.position) <= s.interact_radius_m.powi(2)
        }) {
            if !iron_equipped && wood >= 2 && iron >= 3 {
                Some("E / F   Forge Iron Blade at Workbench!".to_owned())
            } else {
                Some(
                    "E / F   Workbench  (2 Wood + 3 Iron = Iron Blade · 2 Herbs = Tonic)"
                        .to_owned(),
                )
            }
        } else {
            None
        };

        let craft_hint = if !iron_equipped && wood >= 2 && iron >= 3 {
            Some("Iron Blade ready to forge — visit Workbench (E/F)!".to_owned())
        } else if herbs >= 2 {
            Some("Press F to craft Healing Tonic (2 Herbs) · H to drink".to_owned())
        } else {
            None
        };

        let boss = demo.boss().map(|b| {
            let distance_m = ((b.position[0] - player_pos[0]).powi(2)
                + (b.position[2] - player_pos[2]).powi(2))
            .sqrt();
            let (state_label, alert_color) = match b.state {
                MonsterState::Patrol => ("PATROL", egui::Color32::from_rgb(220, 175, 95)),
                MonsterState::Chasing => ("AGGRO", egui::Color32::from_rgb(248, 170, 68)),
                MonsterState::Windup => ("WINDUP!", egui::Color32::from_rgb(255, 84, 72)),
                MonsterState::MeleeSlam => ("SLAM!", egui::Color32::from_rgb(255, 58, 52)),
                MonsterState::Charge => {
                    let _ = MonsterAttackKind::Charge;
                    ("CHARGE!", egui::Color32::from_rgb(255, 110, 52))
                }
                MonsterState::Staggered => ("STAGGERED", egui::Color32::from_rgb(84, 232, 255)),
                MonsterState::Defeated => ("DEFEATED", egui::Color32::from_rgb(175, 185, 195)),
            };
            crate::hyper_widgets::DemoBossHud {
                name: "RUIN BEHEMOTH",
                state_label,
                hp: b.health as f32,
                max_hp: b.max_health as f32,
                poise: b.poise as f32,
                max_poise: b.max_poise as f32,
                alert_color,
                defeated: !b.is_alive(),
                victory: demo.phase() == DemoPhase::Victory,
                distance_m,
            }
        });

        Some(crate::hyper_widgets::DemoHudState {
            hero_name: hero.display_name(),
            hp: demo.player_health() as f32,
            max_hp: prof.base_max_health as f32,
            stamina: demo.player_stamina() as f32,
            max_stamina: prof.base_max_stamina as f32,
            weapon_name: if iron_equipped {
                "Iron Blade"
            } else {
                "Starter Blade"
            },
            guarding: self.hyper_demo_guard_held || combat.defense.blocking,
            arrows,
            tonics,
            wood,
            stone,
            herbs,
            iron,
            nearby_prompt,
            craft_hint,
            boss,
        })
    }
    fn fernbank_live_gameplay(&self) -> bool {
        self.config.profile == AssetProfile::Fernbank
            && self.page == Page::Game
            && self.game.play.walking()
            && self.tour.is_none()
    }
    fn fernbank_forward_xz(&self) -> [f32; 3] {
        let yaw = self.game.player.yaw;
        [yaw.sin(), 0.0, -yaw.cos()]
    }
    fn fernbank_look_dir(&self) -> bevy_math::Vec3 {
        let yaw = self.game.player.yaw;
        let pitch = self.game.player.pitch;
        let cos_p = pitch.cos();
        bevy_math::Vec3::new(yaw.sin() * cos_p, pitch.sin(), -yaw.cos() * cos_p).normalize_or_zero()
    }
    fn handle_voyager_weapon_events(&mut self, events: Vec<VoyagerWeaponEvent>) {
        for event in events {
            match event {
                VoyagerWeaponEvent::Fired {
                    recoil_kick_deg, ..
                } => {
                    let origin = self.game.player.position;
                    let look = self.fernbank_look_dir();
                    let right = look
                        .cross(bevy_math::Vec3::Y)
                        .try_normalize()
                        .unwrap_or(bevy_math::Vec3::X);
                    let muzzle_origin = if self.game.player.first_person {
                        origin + bevy_math::Vec3::Y * 1.62 + look * 0.55 + right * 0.14
                            - bevy_math::Vec3::Y * 0.10
                    } else {
                        origin + bevy_math::Vec3::Y * 1.38 + look * 0.45 + right * 0.22
                    };
                    self.renderer
                        .spawn_fernbank_muzzle_flash(muzzle_origin, look);
                    self.renderer.spawn_fernbank_tracer(
                        muzzle_origin + look * 0.40,
                        look,
                        [2.85, 2.05, 0.85],
                    );
                    self.fernbank_combat_pose.trigger_voyager_recoil();
                    self.fernbank_voyager_equipped = true;
                    self.fernbank_voyager_recoil = 1.0;
                    self.fernbank_sky_flock
                        .apply_gunshot_impulse(origin, 95.0, 14.0);
                    self.fernbank_micro.trigger_impact(
                        crate::fernbank_micro_realism::ImpactImpulseKind::Gunshot,
                        0.45,
                    );
                    if let Some(sound) = &mut self.sound {
                        sound.trigger_fernbank_shot(0);
                    }
                    self.game.player.pitch = (self.game.player.pitch
                        + recoil_kick_deg.y.to_radians())
                    .clamp(-1.45, 1.45);
                    let mut best_hit: Option<(foreplay_sim::ids::StableSimId, f32)> = None;
                    for (&id, enemy) in &self.fernbank_encounter.enemies {
                        if !enemy.is_alive() {
                            continue;
                        }
                        let to_enemy = bevy_math::Vec3::from_array(enemy.position) - origin;
                        let along = to_enemy.dot(look);
                        if along <= 0.0 || along > 65.0 {
                            continue;
                        }
                        let perp = to_enemy - look * along;
                        let horiz_perp = bevy_math::Vec2::new(perp.x, perp.z).length();
                        let vert_delta = (enemy.position[1] - origin.y).abs();
                        if perp.length() <= 1.5 || (horiz_perp <= 1.25 && vert_delta <= 3.0) {
                            match best_hit {
                                None => best_hit = Some((id, along)),
                                Some((_, best_along)) if along < best_along => {
                                    best_hit = Some((id, along))
                                }
                                _ => {}
                            }
                        }
                    }
                    if let Some((enemy_id, _)) = best_hit
                        && let Some(enemy) = self.fernbank_encounter.enemies.get_mut(&enemy_id)
                    {
                        let dmg = f64::from(self.voyager_weapon.spec.base_damage);
                        let hit_pos =
                            bevy_math::Vec3::from_array(enemy.position) + bevy_math::Vec3::Y * 1.15;
                        enemy.health = (enemy.health - dmg).max(0.0);
                        if enemy.health <= 0.0 {
                            enemy.behavior = EnemyAiBehavior::Defeated;
                            enemy.defense.lower_guard();
                            self.spawn_fernbank_enemy_burst(hit_pos, [3.1, 1.35, 0.55], 6);
                            self.tell(format!("Hit    /    Enemy -{dmg:.0} Defeated"));
                        } else {
                            enemy.perception.alertness = AlertnessTier::Combat;
                            enemy.perception.primary_target =
                                Some(self.fernbank_encounter.player.id);
                            self.spawn_fernbank_enemy_burst(hit_pos, [2.95, 2.15, 0.85], 3);
                            self.tell(format!("Hit    /    Enemy -{dmg:.0}"));
                        }
                    } else {
                        self.tell(format!(
                            "Shot    /    Ammo {}/{}",
                            self.voyager_weapon.total_loaded_rounds(),
                            self.voyager_weapon.reserve_ammo
                        ));
                    }
                }
                VoyagerWeaponEvent::DryFire => {
                    self.tell("Weapon    /    Empty (Press R to Reload)");
                }
                VoyagerWeaponEvent::ReloadStarted { tactical, .. } => {
                    self.tell(if tactical {
                        "Weapon    /    Reloading (+1 Tactical)"
                    } else {
                        "Weapon    /    Reloading"
                    });
                }
                VoyagerWeaponEvent::ReloadCompleted {
                    mag_rounds,
                    chambered,
                    reserve_ammo,
                    ..
                } => {
                    let loaded = mag_rounds + u16::from(chambered);
                    self.tell(format!("Weapon    /    Loaded {loaded}/{reserve_ammo}"));
                }
                VoyagerWeaponEvent::FireModeChanged { .. } | VoyagerWeaponEvent::Overheated => {}
            }
        }
    }
    fn fernbank_gather_or_craft(&mut self) {
        let player_pos = self.game.player.position.to_array();
        self.fernbank_encounter.player.position = player_pos;
        let mut nearest_node: Option<(foreplay_sim::ids::StableSimId, f32)> = None;
        for (&id, node) in &self.fernbank_encounter.resource_nodes {
            if !node.is_ready() {
                continue;
            }
            let dist =
                bevy_math::Vec3::from_array(node.position).distance(self.game.player.position);
            if dist <= node.interact_radius_m {
                match nearest_node {
                    None => nearest_node = Some((id, dist)),
                    Some((_, best)) if dist < best => nearest_node = Some((id, dist)),
                    _ => {}
                }
            }
        }
        if let Some((node_id, _)) = nearest_node {
            match self.fernbank_encounter.gather_resource_node(node_id) {
                Ok(EncounterEvent::ResourceGathered { kind, quantity, .. }) => {
                    if let Some(sound) = &mut self.sound {
                        sound.trigger_fernbank_loot();
                    }
                    let material = match kind {
                        GatherNode::TimberTree => "Timber Log",
                        GatherNode::IronVein => "Iron Ore",
                        GatherNode::HealingHerb => "Healing Herb",
                    };
                    self.tell(format!("Gather    /    +{quantity} {material}"));
                }
                Ok(_) => {
                    if let Some(sound) = &mut self.sound {
                        sound.trigger_fernbank_loot();
                    }
                    self.tell("Gather    /    +Material");
                }
                Err(EncounterError::InsufficientStamina { .. }) => {
                    self.tell("Gather    /    Low Stamina");
                }
                Err(_) => self.tell("Gather    /    Unavailable"),
            }
            return;
        }
        let mut nearest_bench: Option<(foreplay_sim::ids::StableSimId, f32)> = None;
        for (&id, wb) in &self.fernbank_encounter.workbenches {
            let dist = bevy_math::Vec3::from_array(wb.position).distance(self.game.player.position);
            if dist <= wb.interact_radius_m {
                match nearest_bench {
                    None => nearest_bench = Some((id, dist)),
                    Some((_, best)) if dist < best => nearest_bench = Some((id, dist)),
                    _ => {}
                }
            }
        }
        if let Some((wb_id, _)) = nearest_bench {
            let ids = self.fernbank_encounter.ids;
            let recipes = [
                ids.recipe_iron_longsword,
                ids.recipe_reinforced_brigandine,
                ids.recipe_coastal_buckler,
                ids.recipe_herbal_tonic,
            ];
            for recipe_id in recipes {
                if self
                    .fernbank_encounter
                    .enqueue_craft_at_workbench(wb_id, recipe_id, 1)
                    .is_ok()
                {
                    if let Some(sound) = &mut self.sound {
                        sound.trigger_fernbank_loot();
                    }
                    self.tell("Craft    /    Forged Upgrade");
                    return;
                }
            }
            self.tell("Craft    /    Need Materials");
            return;
        }
        if !self
            .fernbank_encounter
            .collect_nearby_loot(DEFAULT_LOOT_PICKUP_RADIUS_M)
            .is_empty()
        {
            if let Some(sound) = &mut self.sound {
                sound.trigger_fernbank_loot();
            }
            self.tell("Gather    /    +Loot");
            return;
        }
        self.tell("Gather    /    No Resource Nearby");
    }
    #[allow(dead_code)]
    pub(crate) fn fernbank_hud_snapshot(
        &self,
    ) -> (
        f32,
        f32,
        f32,
        f32,
        f32,
        bool,
        bool,
        u16,
        bool,
        u32,
        usize,
        Option<f32>,
    ) {
        let hp = self
            .fernbank_encounter
            .player
            .health(&self.fernbank_encounter.ids) as f32;
        let max_hp = (100.0 + self.fernbank_encounter.player.max_health_bonus) as f32;
        let stamina = self.fernbank_encounter.player.stamina() as f32;
        let max_stamina = self.fernbank_encounter.player.defense.max_stamina as f32;
        let airspeed = if self.fernbank_loco.wingsuit_active {
            self.fernbank_loco.wingsuit_airspeed
        } else {
            self.game.player.velocity.length()
        };
        let wingsuit_active = self.fernbank_loco.wingsuit_active;
        let first_person = self.game.player.first_person;
        let ammo_in_mag = self.voyager_weapon.mag_rounds;
        let chambered = self.voyager_weapon.chambered;
        let reserve_ammo = self.voyager_weapon.reserve_ammo;
        let player_pos = self.game.player.position;
        let mut enemies_alive = 0usize;
        let mut nearest_enemy: Option<(f32, f32)> = None;
        for enemy in self.fernbank_encounter.enemies.values() {
            if !enemy.is_alive() {
                continue;
            }
            enemies_alive += 1;
            let dist = bevy_math::Vec3::from_array(enemy.position).distance(player_pos);
            match nearest_enemy {
                None => nearest_enemy = Some((dist, enemy.health as f32)),
                Some((best_dist, _)) if dist < best_dist => {
                    nearest_enemy = Some((dist, enemy.health as f32))
                }
                _ => {}
            }
        }
        (
            hp,
            max_hp,
            stamina,
            max_stamina,
            airspeed,
            wingsuit_active,
            first_person,
            ammo_in_mag,
            chambered,
            reserve_ammo,
            enemies_alive,
            nearest_enemy.map(|(_, hp)| hp),
        )
    }
    fn can_capture_mouse_look(&self) -> bool {
        self.page == Page::Game
            && self.preview.is_none()
            && self.passage.confirm.is_none()
            && !self.inspect.active()
            && !self.gestures.active()
            && !self.renderer.link.modal()
            && !self.renderer.link.chat_active()
            && !self.renderer.link.pinging()
            && self.game.play.walking()
            && !self.game.play.narrative_open()
            && self.game.play.narrative_actor().is_none()
            && self.game.play.cinematic().is_none()
            && self.game.starwheel().is_none()
            && !(self.config.profile == AssetProfile::Fernbank && self.fernbank_show_zone_map)
    }
    pub(crate) fn wants_cursor_capture(&self) -> bool {
        self.mouse_look_captured && self.can_capture_mouse_look()
    }
    pub(crate) fn release_cursor_capture(&mut self) {
        self.mouse_look_captured = false;
    }
    pub(crate) fn mouse_motion(&mut self, delta: [f32; 2]) {
        if !self.wants_cursor_capture() {
            return;
        }
        if !delta[0].is_finite() || !delta[1].is_finite() || (delta[0] == 0. && delta[1] == 0.) {
            return;
        }
        self.take_control();
        self.keys.mouse(delta);
    }
    fn take_control(&mut self) {
        if self.tour.take().is_some() {
            self.passage.elapsed = None;
            self.renderer.link.ping_cancel();
            self.renderer.follow = None;
            self.tell("You have control");
        }
    }
    fn section(&mut self, tab: usize) {
        self.selection = 0;
        self.section = tab;
        self.remap = false;
        self.hit = None;
        self.tab_hit = None;
    }
    fn adjust(&mut self, direction: i32) {
        if self.section == 3 && self.selection > 0 {
            self.remap = true;
            return;
        }
        let o = &mut self.prefs.live.options;
        o.adjust(
            self.section,
            self.selection,
            direction,
            self.game.tuning.min_zoom,
            self.game.tuning.max_zoom,
        );
        self.keys.settings(o);
        if self.section == 3 {
            self.keys.walking = o.walk;
        }
        if self.section == 0 && self.selection == 1 {
            self.zoom = o.zoom;
        }
    }
    // Each pad crossing supersedes the previous appearance. Keep F7 as an
    // explicit preference and restore it upon starting an unrelated session.
    fn sync_body(&mut self, reset: bool) {
        let body = self.game.play.body_request();
        if reset || self.body_request != body {
            self.renderer
                .actor
                .set_body(body.map_or(self.prefs.live.secondary, |(_, secondary)| secondary));
            self.body_request = body;
        }
    }
    fn profile(&mut self) {
        let next_secondary = !self.renderer.actor.is_secondary();
        self.renderer.actor.set_body(next_secondary);
        self.prefs.live.secondary = self.renderer.actor.is_secondary();
        if let Some(demo) = &mut self.hyper_demo
            && demo.phase() == DemoPhase::CaveMenu
        {
            let hero = if self.renderer.actor.is_secondary() {
                HeroKind::Quinn
            } else {
                HeroKind::Manny
            };
            let _ = demo.select_menu_hero(hero);
        }
        if let Err(e) = self.prefs.persist() {
            self.tell(e);
            return;
        }
        if matches!(self.page, Page::Game | Page::Home | Page::Play) {
            self.tell(format!(
                "Character     /     {}",
                self.renderer.actor.body_name()
            ));
        }
    }
    fn has_walks(&self) -> bool {
        self.game.map == self.project.showcase
            || (self.config.profile == AssetProfile::Hyper
                && self.game.map == crate::hyper_survival_world::MAP_ID_CAVE_BLOCKOUT)
    }
    pub(super) fn ensure_showcase(&mut self) -> Result<(), String> {
        if self.game.map == crate::hyper_survival_world::MAP_ID_CAVE_BLOCKOUT {
            let page = self.page;
            let selection = self.selection;
            self.swap_scene(None)?;
            self.switch(page);
            self.selection = selection;
            self.restart_hyper_demo();
        }
        Ok(())
    }
    fn select(&mut self) -> Result<(), String> {
        use Page::*;
        if self.game.visiting() && self.page == Page::Pause && matches!(self.selection, 1..=3 | 6) {
            self.tell("Use the return door to bring your pack home first");
            return Ok(());
        }
        match (self.page, self.selection) {
            (Intro, _) => self.switch(Home),
            (Home, 0) => self.switch(Play),
            (Home, 1) | (Pause, 4) => {
                self.return_to = self.page;
                self.switch(Settings)
            }
            (Home, 2) => self.switch(Credits),
            (Home, 3) => self.quit = true,
            (Home, 4) if self.has_walks() => self.switch(Walks),
            (Wayfarer, i) => self.pick_rune(i),
            (Walks, i) => {
                if let Err(e) = self.begin_walk(i) {
                    self.tell(e);
                }
            }
            (Play, 0) => {
                if self.config.profile == AssetProfile::Hyper
                    && !self.config.isolated
                    && self.config.walk.is_none()
                    && self.game.map == crate::hyper_survival_world::MAP_ID_CAVE_BLOCKOUT
                {
                    let page = self.page;
                    let selection = self.selection;
                    self.swap_level("Map_GDS-C")?;
                    self.switch(page);
                    self.selection = selection;
                } else {
                    self.ensure_showcase()?;
                }
                self.tour = None;
                self.fernbank_loco.reset();
                self.fernbank_encounter =
                    FernbankEncounterDirector::default_fernbank_zone(FERNBANK_ENCOUNTER_SEED);
                self.fernbank_guard_held = false;
                self.fernbank_combat_pose.reset();
                self.fernbank_micro =
                    Box::new(crate::fernbank_micro_realism::FernbankMicroRealism::new());
                self.fernbank_steps = Default::default();
                self.fernbank_flood_pulse = crate::fernbank_waterfall::FloodPulseState::default();
                self.fernbank_waterfall_emit_accum = 0.0;
                self.fernbank_zones = crate::fernbank_zones::ZoneFastTravel::new();
                self.fernbank_voyager = crate::fernbank_zones::VoyagerLiveArena::new();
                self.fernbank_vehicles =
                    Box::new(crate::fernbank_vehicles::FernbankVehicleMode::new(
                        crate::fernbank_vehicles::VehicleArchetype::ApexGT,
                    ));
                self.renderer.set_fernbank_driving_occupied(false);
                self.renderer.clear_fernbank_causal_splats();
                self.fernbank_sports = Box::new(crate::fernbank_sports::FernbankSportsMode::new());
                self.clear_fernbank_mode_inputs();
                self.fernbank_vfx_emit_accum = 0.0;
                self.voyager_weapon = VoyagerWeaponController::new(
                    VoyagerWeaponArchetype::Carbine,
                    VOYAGER_DEFAULT_RESERVE_AMMO,
                );
                self.voyager_ads = false;
                self.voyager_trigger_held = false;
                self.passage = Default::default();
                self.renderer.actor.clear_replica();
                self.zoom = self.prefs.live.options.zoom;
                self.keys.walking = self.prefs.live.options.walk;
                self.renderer.reset_residents();
                if self.game.tick != 0 || self.game.current != 0 && self.config.arrival.is_none() {
                    self.game = Campaign::open(
                        &self.config.archive,
                        &self.project,
                        self.game.map,
                        self.config.arrival.as_deref(),
                    )?;
                    attach_profile_extra_floor(self.config.profile, &mut self.game);
                    if self.config.wayfarer {
                        self.game.enable_wayfarer(&self.project)?;
                    }
                }
                if !self.config.wayfarer {
                    self.game.enable_player_level_clock()?;
                }
                self.sync_body(true);
                self.restart_hyper_demo();
                self.anchor_fernbank_starter_camp();
                if self.config.wayfarer {
                    self.open_book(true);
                } else {
                    self.switch(Game);
                }
            }
            (Play, 1) => {
                self.ensure_showcase()?;
                self.resume_latest();
            }
            (Play, 2) => {
                self.ensure_showcase()?;
                self.browse(false);
            }
            (Pause, 3) => self.browse(false),
            (Load | Save, _) => self.choose_slot(),
            (Play, 3 | 4) if !self.config.wayfarer => {
                self.renderer.link.menu(self.selection == 4, &self.game)
            }
            (Settings, _) => self.adjust(1),
            (Credits, _) => self.switch(Home),
            (Pause, 0) => self.switch(Game),
            (Pause, 1) => self.switch(Chart),
            (Pause, 2) => self.browse(true),
            (Pause, 5) => self.profile(),
            (Pause, 6) if self.game.map != self.project.showcase => self.swap_scene(None)?,
            (Pause, 6) => self.switch(Home),
            (Destinations | Chart, i) => {
                let i = if self.page == Chart {
                    self.game.atlas.as_ref().unwrap().items[i].arrival
                } else {
                    i
                };
                self.tour = None;
                self.fernbank_loco.reset();
                self.passage = Default::default();
                self.renderer.follow = None;
                self.game.step(Command {
                    arrival: Some(i as u32),
                    ..Default::default()
                })?;
                self.switch(Game);
                self.notice = None;
            }
            _ => {}
        }
        Ok(())
    }
    fn back(&mut self) {
        use Page::*;
        let next = match self.page {
            Intro => Home,
            Home => {
                self.quit = true;
                return;
            }
            Game if !self.game.play.walking() || self.game.play.narrative_actor().is_some() => {
                self.keys.key(KeyCode::Backspace, true);
                self.keys.key(KeyCode::Backspace, false);
                return;
            }
            Game => Pause,
            Walks | Play | Credits => Home,
            Vistas => self.return_to,
            Save if self.slots.confirm.take().is_some() => return,
            Save | Load | Settings => self.return_to,
            Pause | Destinations | Chart | Wayfarer | Treasure => Game,
        };
        self.switch(next)
    }
    /// Winit provides layout-aware text only on key events. Keep drafts
    /// separate from gameplay taps and let local replication keep ticking.
    pub(crate) fn keyboard(
        &mut self,
        key: KeyCode,
        down: bool,
        repeat: bool,
        text: Option<&str>,
    ) -> Result<(), String> {
        if !down {
            return self.input(key, false);
        }
        let active = self.renderer.link.chat_active();
        if repeat
            && !active
            && matches!(key, KeyCode::ArrowUp | KeyCode::ArrowDown)
            && self.can_capture_mouse_look()
        {
            self.take_control();
            self.keys.key(key, true);
            return Ok(());
        }
        if repeat
            && (!active
                || matches!(
                    key,
                    KeyCode::Enter | KeyCode::NumpadEnter | KeyCode::Tab | KeyCode::Escape
                ))
        {
            return Ok(());
        }
        let can_open = !repeat
            && self.page == Page::Game
            && self.game.play.walking()
            && !self.game.play.narrative_open()
            && !self.gestures.active()
            && !self.inspect.active()
            && !self.renderer.link.modal()
            && self.renderer.link.connected();
        if (active || can_open) && self.renderer.link.chat_key(key, text, can_open) {
            if !active {
                self.renderer.link.ping_cancel();
                self.take_control();
                self.keys.clear();
                self.right_drag = false;
                self.mouse_look_captured = false;
            }
            return Ok(());
        }
        if repeat || active {
            return Ok(());
        }
        self.input(key, true)
    }
    pub(crate) fn input(&mut self, k: KeyCode, down: bool) -> Result<(), String> {
        if self.preview.is_some() {
            return self.preview_input(k, down);
        }
        use KeyCode::*;
        if !down {
            if self.config.profile == AssetProfile::Fernbank {
                match k {
                    KeyW => self.fernbank_held_w = false,
                    KeyS => self.fernbank_held_s = false,
                    KeyA => self.fernbank_held_a = false,
                    KeyD => self.fernbank_held_d = false,
                    Space => {
                        if self.fernbank_held_space {
                            self.fernbank_space_released = true;
                        }
                        self.fernbank_held_space = false;
                    }
                    ShiftLeft | ShiftRight => self.fernbank_held_shift = false,
                    KeyQ => self.fernbank_held_q = false,
                    KeyE => {
                        self.fernbank_held_e = false;
                        self.fernbank_guard_held = false;
                        self.fernbank_combat_pose.trigger_parry_guard(false);
                        self.fernbank_encounter.player_guard_or_parry(false);
                    }
                    KeyR => self.fernbank_held_r = false,
                    KeyZ => self.fernbank_held_z = false,
                    KeyC => self.fernbank_held_c = false,
                    _ => {}
                }
            }
            if self.config.profile == AssetProfile::Hyper {
                match k {
                    ShiftLeft | ShiftRight => self.hyper_demo_shift_held = false,
                    KeyL => self.hyper_demo_guard_held = false,
                    _ => {}
                }
            }
            if k == KeyZ && self.renderer.link.pinging() {
                self.renderer.link.ping_key(&self.game, false);
            }
            self.keys.key(k, false);
            if k == KeyT && self.gestures.active() {
                if let Some(code) = self.gestures.release() {
                    self.renderer.actor.trigger(code);
                }
                self.keys.clear();
            }
            return Ok(());
        }
        if self.inspect.active() {
            match k {
                Escape | KeyR | Backspace => {
                    self.inspect.close();
                    self.right_drag = false;
                    self.hit = None;
                }
                Home => self.inspect.reset(),
                ArrowUp => self.inspect.turn(0., -0.25, 0.),
                ArrowDown => self.inspect.turn(0., 0.25, 0.),
                ArrowLeft => self.inspect.turn(-0.35, 0., 0.),
                ArrowRight => self.inspect.turn(0.35, 0., 0.),
                Equal | NumpadAdd => self.inspect.turn(0., 0., 1.),
                Minus | NumpadSubtract => self.inspect.turn(0., 0., -1.),
                _ => {}
            }
            return Ok(());
        }
        if self.gate_input(k) {
            if self.passage.confirm.is_some() {
                self.mouse_look_captured = false;
            }
            return Ok(());
        }
        if self.page == Page::Treasure {
            if self.chest.input(k) {
                self.back();
            }
            return Ok(());
        }
        if self.renderer.link.key(k) {
            return Ok(());
        }
        if self.config.wayfarer && self.book_input(k) {
            return Ok(());
        }
        if self.page == Page::Vistas {
            match k {
                Escape | Backspace | F8 | Tab => self.back(),
                ArrowLeft | KeyA | ArrowUp => self.album.advance(-1),
                ArrowRight | KeyD | ArrowDown | Space => self.album.advance(1),
                Home => self.album.advance(0),
                Minus | NumpadSubtract => self.album.zoom(-1.),
                Equal | NumpadAdd => self.album.zoom(1.),
                F1 => self.album.clean = !self.album.clean,
                F3 => self.album.light(),
                F6 => self.prefs.live.options.golden = !self.prefs.live.options.golden,
                _ => {}
            }
            return Ok(());
        }
        if k == F8
            && self.config.profile != AssetProfile::Fernbank
            && self.game.map == self.project.showcase
            && !self.gestures.active()
            && !self.renderer.link.connected()
            && (self.page == Page::Home
                || self.page == Page::Game
                    && self.game.play.walking()
                    && !self.game.play.narrative_open())
        {
            self.return_to = self.page;
            self.notice = None;
            self.album = Default::default();
            self.switch(Page::Vistas);
            return Ok(());
        }
        if k == F2 && self.page == Page::Home && self.has_walks() {
            self.switch(Page::Walks);
            return Ok(());
        }
        if self.gestures.active() {
            self.gestures.key(k);
            return Ok(());
        }
        if k == KeyR
            && self.page == Page::Game
            && self.game.play.walking()
            && self.game.play.near_treasure()
            && self.game.play.cinematic().is_none()
            && self.renderer.residents.treasure_transform().is_some()
            && !self.renderer.link.connected()
        {
            self.chest = Default::default();
            self.notice = None;
            self.switch(Page::Treasure);
            return Ok(());
        }
        if k == KeyR
            && self.page == Page::Game
            && let Some((id, label)) = self.game.play.inspection()
        {
            self.keys.clear();
            self.right_drag = false;
            self.mouse_look_captured = false;
            self.hit = None;
            self.notice = None;
            match self.inspect.open(&id, &label) {
                Ok(false) => self.tell("No local model for this item"),
                Err(e) => self.tell(e),
                Ok(true) => {}
            }
            return Ok(());
        }
        if k == KeyT
            && self.page == Page::Game
            && self.game.play.walking()
            && self.game.player.mode == Mode::Grounded
        {
            self.take_control();
            self.keys.clear();
            self.gestures.open();
            self.right_drag = false;
            self.mouse_look_captured = false;
            return Ok(());
        }
        if self.page == Page::Settings && self.remap {
            if k != Escape {
                match self.keys.bind(self.selection - 1, k) {
                    Ok(keys) => {
                        self.prefs.live.keys = keys;
                        self.notice = None;
                    }
                    Err(e) => {
                        self.tell(e);
                        return Ok(());
                    }
                }
            }
            self.remap = false;
            return Ok(());
        }
        if self.renderer.link.pinging()
            && matches!(k, Escape | KeyT | KeyM | Tab | KeyR | KeyI | KeyJ | KeyF)
        {
            self.renderer.link.ping_cancel();
            if k == Escape {
                return Ok(());
            }
        }
        if k == KeyZ
            && !self.fernbank_in_voyager_arena()
            && self.page == Page::Game
            && self.game.player.mode != Mode::Swimming
            && self.game.play.walking()
            && self.game.play.cinematic().is_none()
            && !self.game.play.narrative_open()
            && self.game.ping_labels().is_some()
            && !self.renderer.link.modal()
            && !self.renderer.link.chat_active()
        {
            self.take_control();
            self.mouse_look_captured = false;
            self.renderer.link.ping_key(&self.game, true);
            return Ok(());
        }
        if k == Escape {
            self.mouse_look_captured = false;
            self.back();
            return Ok(());
        }
        if self.page != Page::Game
            && matches!(
                k,
                ArrowUp | ArrowDown | ArrowLeft | ArrowRight | KeyW | KeyS | KeyA | KeyD | Tab
            )
        {
            self.slots.confirm = None;
            if let Some(sound) = &mut self.sound {
                sound.hover();
            }
        }
        if self.page == Page::Settings {
            let n = self.widgets.settings_count(self.section).max(1);
            match k {
                Tab => self.section((self.section + 1) % 5),
                ArrowUp | KeyW => self.selection = (self.selection + n - 1) % n,
                ArrowDown | KeyS => self.selection = (self.selection + 1) % n,
                ArrowLeft | KeyA => self.adjust(-1),
                ArrowRight | KeyD | Enter | NumpadEnter | Space => self.adjust(1),
                Backspace if self.section == 3 => {
                    self.prefs.live.keys.clear();
                    self.keys.configure(&self.prefs.live.keys)?;
                    self.tell("Default keys restored");
                }
                Backspace => self.back(),
                _ => {}
            }
            return Ok(());
        }
        if self.page != Page::Game {
            let n = if self.page == Page::Walks {
                walks::count(self.config.wayfarer)
            } else if self.page == Page::Play && self.config.wayfarer {
                3
            } else if self.page == Page::Home && self.has_walks() {
                self.page.labels().len() + 1
            } else if self.page == Page::Destinations {
                self.game.counts().starts
            } else if self.page == Page::Chart {
                self.game.atlas.as_ref().unwrap().items.len()
            } else {
                self.page.labels().len()
            }
            .max(1);
            match k {
                ArrowRight | KeyD | ArrowLeft | KeyA
                    if self.page == Page::Walks && !self.config.wayfarer =>
                {
                    self.selection = walks::shift(
                        self.selection,
                        if matches!(k, KeyA | ArrowLeft) { -1 } else { 1 },
                        false,
                    );
                }
                ArrowUp | ArrowLeft | KeyW | KeyA => self.selection = (self.selection + n - 1) % n,
                ArrowDown | ArrowRight | KeyS | KeyD => self.selection = (self.selection + 1) % n,
                Tab | PageDown | PageUp if self.page == Page::Walks => {
                    let delta = if k == PageUp { -1 } else { 1 };
                    self.selection = if self.config.wayfarer {
                        walks::extra_shift(self.selection, delta)
                    } else {
                        walks::shift(self.selection, delta, true)
                    };
                }
                KeyR if self.page == Page::Chart => {
                    let chart = self.chart.as_mut().unwrap();
                    chart.routes = !chart.routes;
                }
                KeyL if self.page == Page::Chart => self.chart.as_mut().unwrap().nearby(&self.game),
                PageDown => self.selection = (self.selection + 10).min(n - 1),
                PageUp => self.selection = self.selection.saturating_sub(10),
                Enter | NumpadEnter | Space => self.select()?,
                Tab if self.page == Page::Chart => self.switch(Page::Destinations),
                Tab if self.page == Page::Destinations && self.chart.is_some() => {
                    self.switch(Page::Chart)
                }
                Backspace | Tab => self.back(),
                KeyM if matches!(self.page, Page::Chart | Page::Destinations) => self.back(),
                F7 if matches!(self.page, Page::Home | Page::Play) => self.profile(),
                Minus | Equal if self.page == Page::Chart => {
                    self.scroll(if k == Minus { -1. } else { 1. })
                }
                _ => {}
            }
            if self.page == Page::Chart
                && matches!(
                    k,
                    ArrowDown
                        | ArrowUp
                        | ArrowLeft
                        | ArrowRight
                        | PageDown
                        | PageUp
                        | KeyW
                        | KeyA
                        | KeyS
                        | KeyD
                )
            {
                self.chart
                    .as_mut()
                    .unwrap()
                    .reveal(&self.game, self.selection);
            }
        } else {
            if k != F11 {
                self.recent_inputs_count = self.recent_inputs_count.saturating_add(1);
            }
            if self.fernbank_live_gameplay() {
                match k {
                    KeyW => self.fernbank_held_w = true,
                    KeyS => self.fernbank_held_s = true,
                    KeyA => self.fernbank_held_a = true,
                    KeyD => self.fernbank_held_d = true,
                    Space => self.fernbank_held_space = true,
                    ShiftLeft | ShiftRight => self.fernbank_held_shift = true,
                    KeyQ => self.fernbank_held_q = true,
                    KeyE => self.fernbank_held_e = true,
                    KeyR => self.fernbank_held_r = true,
                    KeyZ => self.fernbank_held_z = true,
                    KeyC => self.fernbank_held_c = true,
                    _ => {}
                }
            }
            if self.hyper_demo_live_gameplay() && matches!(k, ShiftLeft | ShiftRight) {
                self.hyper_demo_shift_held = true;
            }
            match k {
                F5 if self.fernbank_live_gameplay() => {
                    let next = self.fernbank_zones.current_zone().next();
                    self.jump_to_fernbank_zone(next);
                }
                F6 if self.fernbank_live_gameplay() => {
                    self.jump_to_fernbank_zone(crate::fernbank_zones::FernbankZone::WaterfallCliff);
                }
                F7 if self.fernbank_live_gameplay() => {
                    self.jump_to_fernbank_zone(crate::fernbank_zones::FernbankZone::VoyagerArena);
                }
                F8 if self.fernbank_live_gameplay() => {
                    self.jump_to_fernbank_zone(
                        crate::fernbank_zones::FernbankZone::CitySampleHighway,
                    );
                }
                F9 if self.fernbank_live_gameplay() => {
                    self.jump_to_fernbank_zone(crate::fernbank_zones::FernbankZone::XTrickyPeak);
                }
                F10 if self.fernbank_live_gameplay() => {
                    self.jump_to_fernbank_zone(crate::fernbank_zones::FernbankZone::SkatePlaza);
                }
                KeyF if self.fernbank_live_gameplay() && self.fernbank_vehicles.occupied => {
                    let car_pos = self.fernbank_vehicles.position;
                    let right = self.fernbank_vehicles.right_vec();
                    let exit_pos = self.fernbank_vehicles.exit_vehicle();
                    self.renderer.set_fernbank_driving_occupied(false);
                    let mut chosen = exit_pos;
                    let floor_l = self.fernbank_effective_floor_at(
                        exit_pos[0],
                        exit_pos[2],
                        exit_pos[1] + 4.0,
                    );
                    let safe_l = if floor_l.is_finite() {
                        exit_pos[1].max(floor_l)
                    } else {
                        exit_pos[1]
                    };
                    if self.fernbank_vehicle_obstacle_blocked(
                        exit_pos[0],
                        safe_l,
                        exit_pos[2],
                        0.45,
                    ) {
                        let alt = [
                            car_pos[0] + right[0] * 2.6,
                            exit_pos[1],
                            car_pos[2] + right[2] * 2.6,
                        ];
                        let floor_r =
                            self.fernbank_effective_floor_at(alt[0], alt[2], alt[1] + 4.0);
                        if !self.fernbank_vehicle_obstacle_blocked(
                            alt[0],
                            if floor_r.is_finite() {
                                alt[1].max(floor_r)
                            } else {
                                alt[1]
                            },
                            alt[2],
                            0.45,
                        ) {
                            chosen = alt;
                        }
                    }
                    let floor_y =
                        self.fernbank_effective_floor_at(chosen[0], chosen[2], chosen[1] + 4.0);
                    let safe_y = if floor_y.is_finite() {
                        chosen[1].max(floor_y)
                    } else {
                        chosen[1]
                    };
                    let hud_yaw = Self::fernbank_vehicle_compass_yaw(&self.fernbank_vehicles);
                    self.game.player.position = bevy_math::Vec3::new(chosen[0], safe_y, chosen[2]);
                    self.game.player.velocity = bevy_math::Vec3::ZERO;
                    self.game.player.mode = Mode::Grounded;
                    self.game.player.yaw = hud_yaw;
                    self.game.yaw = hud_yaw;
                    self.tell("Vehicle    /    Exited");
                }
                KeyF if self.fernbank_live_gameplay()
                    && !self.fernbank_vehicles.occupied
                    && self.fernbank_sports.active_sport
                        == crate::fernbank_sports::ActiveSport::None
                    && (self.fernbank_zones.current_zone()
                        == crate::fernbank_zones::FernbankZone::CitySampleHighway
                        || self
                            .game
                            .player
                            .position
                            .distance(bevy_math::Vec3::from_array(
                                self.fernbank_vehicles.position,
                            ))
                            < 10.0
                        || self
                            .fernbank_raingame
                            .take_flagged_traffic_car(self.game.player.position.to_array())
                            .map(|(p, yaw)| {
                                self.fernbank_vehicles.repair_and_reset();
                                self.fernbank_vehicles.position = [p[0], p[1] + 0.35, p[2]];
                                self.fernbank_vehicles.yaw_rad = yaw;
                                true
                            })
                            .unwrap_or(false)) =>
                {
                    self.fernbank_vehicles.enter_vehicle();
                    self.renderer.set_fernbank_driving_occupied(true);
                    self.game.player.first_person = false;
                    let hud_yaw = Self::fernbank_vehicle_compass_yaw(&self.fernbank_vehicles);
                    self.game.player.yaw = hud_yaw;
                    self.game.yaw = hud_yaw;
                    self.tell(format!(
                        "Vehicle    /    Driving {}",
                        self.fernbank_vehicles.archetype.display_name()
                    ));
                }
                KeyF if self.fernbank_live_gameplay()
                    && self.fernbank_sports.active_sport
                        == crate::fernbank_sports::ActiveSport::Skate3 =>
                {
                    self.fernbank_revert_pressed = true;
                }
                KeyC if self.fernbank_live_gameplay() && self.fernbank_vehicles.occupied => {
                    let arch = self.fernbank_vehicles.cycle_archetype();
                    self.tell(format!("Vehicle    /    {}", arch.display_name()));
                }
                KeyR if self.fernbank_live_gameplay() && self.fernbank_vehicles.occupied => {
                    self.fernbank_vehicles.repair_and_reset();
                    self.tell("Vehicle    /    Repaired & Reset");
                }
                Tab if self.fernbank_in_voyager_arena() => {
                    let kind = self.fernbank_voyager.cycle_weapon();
                    self.tell(format!("Sisko    /    {}", kind.spec().display_name));
                }
                KeyO if self.fernbank_in_voyager_arena() => {
                    let optic = self.fernbank_voyager.cycle_optic();
                    self.tell(format!("Optic    /    {}", optic.spec().display_name));
                }
                KeyR if self.fernbank_in_voyager_arena() => {
                    if self.fernbank_voyager.start_reload() {
                        let tac = self.fernbank_voyager.active_weapon().is_tactical_reload;
                        self.tell(if tac {
                            "Sisko    /    +1 Tactical Reload"
                        } else {
                            "Sisko    /    Dry Reload"
                        });
                    } else {
                        self.tell("Sisko    /    Magazine Full");
                    }
                }
                KeyX if self.fernbank_live_gameplay()
                    && self.fernbank_sports.active_sport
                        == crate::fernbank_sports::ActiveSport::XTrickySnow =>
                {
                    let handoff = self.fernbank_sports.step_xtricky(
                        crate::fernbank_sports::XTrickyInput {
                            wingsuit_deploy: true,
                            ..Default::default()
                        },
                        1.0 / 120.0,
                    );
                    if let Some(h) = handoff {
                        self.launch_wingsuit_from_handoff(h);
                    } else {
                        // Allow immediate cliff launch even from anywhere on the peak!
                        let s = &self.fernbank_sports.xtricky;
                        let h = crate::fernbank_sports::WingsuitHandoff {
                            position: [s.position[0], s.position[1] + 2.5, s.position[2]],
                            velocity: [s.velocity[0], s.velocity[1].max(3.5), s.velocity[2]],
                            yaw_rad: s.yaw_rad,
                            pitch_rad: -0.15,
                        };
                        self.fernbank_sports.exit_sport();
                        self.launch_wingsuit_from_handoff(h);
                    }
                }
                KeyZ | KeyC if self.fernbank_in_voyager_arena() => {}
                KeyW | KeyS | KeyA | KeyD | Space | ShiftLeft | ShiftRight | KeyQ | KeyE | KeyR
                    if self.fernbank_live_gameplay()
                        && (self.fernbank_vehicles.occupied
                            || self.fernbank_sports.active_sport
                                != crate::fernbank_sports::ActiveSport::None) => {}
                ArrowUp | ArrowDown
                    if self.game.play.narrative_actor().is_some() || !self.game.play.walking() =>
                {
                    self.take_control();
                    let code = if k == ArrowUp {
                        BracketLeft
                    } else {
                        BracketRight
                    };
                    self.keys.key(code, true);
                    self.keys.key(code, false);
                }
                ArrowUp | ArrowDown => {
                    self.take_control();
                    self.keys.key(k, true);
                }
                KeyV => {
                    if self.game.play.walking() {
                        self.take_control();
                        self.game.player.first_person = !self.game.player.first_person;
                        if self.config.profile == AssetProfile::Fernbank {
                            self.fernbank_voyager.perspective = if self.game.player.first_person {
                                crate::fernbank_zones::VoyagerPerspective::FirstPerson
                            } else {
                                crate::fernbank_zones::VoyagerPerspective::ThirdPerson
                            };
                        }
                        self.tell(if self.game.player.first_person {
                            "Camera    /    First-Person (Wide-Angle)"
                        } else {
                            "Camera    /    Third-Person"
                        });
                    }
                }
                KeyB if self.config.profile == AssetProfile::Fernbank => {
                    if self.game.play.walking() {
                        self.take_control();
                        self.game.side = if self.game.side < 0. { 1. } else { -1. };
                        self.tell(if self.game.side < 0. {
                            "Shoulder    /    Left"
                        } else {
                            "Shoulder    /    Right"
                        });
                    }
                }
                KeyQ if self.fernbank_live_gameplay() => {
                    self.fernbank_encounter.player.position = self.game.player.position.to_array();
                    self.fernbank_encounter.player.facing = self.fernbank_forward_xz();
                    match self
                        .fernbank_encounter
                        .player_melee_combo_strike(StrikeKind::Light)
                    {
                        Ok(events) => {
                            let combo_step = self.fernbank_encounter.player.combo_step;
                            self.fernbank_combat_pose.trigger_melee_slash(combo_step);
                            if let Some(sound) = &mut self.sound {
                                sound.trigger_fernbank_slash(combo_step);
                            }
                            if events.iter().any(|e| {
                                matches!(
                                    e,
                                    EncounterEvent::PlayerMeleeHit { .. }
                                        | EncounterEvent::EnemyDefeated { .. }
                                )
                            }) {
                                self.fernbank_micro.trigger_impact(
                                    crate::fernbank_micro_realism::ImpactImpulseKind::MeleeImpact,
                                    0.65,
                                );
                            }
                            let fwd = bevy_math::Vec3::from_array(self.fernbank_forward_xz());
                            let right = fwd
                                .cross(bevy_math::Vec3::Y)
                                .try_normalize()
                                .unwrap_or(bevy_math::Vec3::X);
                            let up = bevy_math::Vec3::Y;
                            let base = self.game.player.position + up * 1.25 + fwd * 0.85;
                            let dir_sign = if self.fernbank_encounter.player.combo_step % 2 == 0 {
                                -1.0_f32
                            } else {
                                1.0_f32
                            };
                            for i in 0..5 {
                                let t = (i as f32 - 2.0) * 0.42;
                                let arc_pos =
                                    base + right * (t * dir_sign * 0.55) + up * (t * 0.22);
                                let arc_dir = (fwd * 0.55
                                    + right * (dir_sign * 0.78)
                                    + up * (0.28 - t * 0.14))
                                    .normalize_or_zero();
                                let color = if i % 2 == 0 {
                                    [2.85, 2.05, 0.72]
                                } else {
                                    [3.15, 2.48, 1.15]
                                };
                                self.renderer.spawn_fernbank_tracer(arc_pos, arc_dir, color);
                            }
                            for ev in &events {
                                match ev {
                                    EncounterEvent::EnemyDefeated { enemy_id, .. } => {
                                        if let Some(enemy) =
                                            self.fernbank_encounter.enemies.get(enemy_id)
                                        {
                                            let pos = bevy_math::Vec3::from_array(enemy.position)
                                                + bevy_math::Vec3::Y * 1.15;
                                            self.spawn_fernbank_enemy_burst(
                                                pos,
                                                [3.1, 1.35, 0.55],
                                                6,
                                            );
                                        }
                                    }
                                    EncounterEvent::PlayerMeleeHit { enemy_id, .. } => {
                                        if let Some(enemy) =
                                            self.fernbank_encounter.enemies.get(enemy_id)
                                        {
                                            let pos = bevy_math::Vec3::from_array(enemy.position)
                                                + bevy_math::Vec3::Y * 1.15;
                                            self.spawn_fernbank_enemy_burst(
                                                pos,
                                                [3.0, 2.2, 0.9],
                                                3,
                                            );
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            if events
                                .iter()
                                .any(|e| matches!(e, EncounterEvent::EnemyDefeated { .. }))
                            {
                                self.tell("Combat    /    Enemy Defeated +Loot");
                            } else if let Some(EncounterEvent::PlayerMeleeHit {
                                combo_step,
                                damage,
                                ..
                            }) = events
                                .iter()
                                .find(|e| matches!(e, EncounterEvent::PlayerMeleeHit { .. }))
                            {
                                self.tell(format!(
                                    "Combat    /    Combo Hit {combo_step} ({damage:.0} dmg)"
                                ));
                            } else {
                                self.tell(format!(
                                    "Combat    /    Combo Hit {} (0 dmg)",
                                    self.fernbank_encounter.player.combo_step
                                ));
                            }
                        }
                        Err(EncounterError::InsufficientStamina { .. }) => {
                            self.tell("Combat    /    Low Stamina");
                        }
                        Err(EncounterError::PlayerStaggered) => {
                            self.tell("Combat    /    Staggered");
                        }
                        Err(EncounterError::Combat(_)) => {}
                        Err(_) => {}
                    }
                }
                KeyE if self.fernbank_live_gameplay() && self.game.transfer_target().is_none() => {
                    self.fernbank_guard_held = true;
                    self.fernbank_combat_pose.trigger_parry_guard(true);
                    self.fernbank_encounter.player_guard_or_parry(true);
                    self.fernbank_micro.trigger_impact(
                        crate::fernbank_micro_realism::ImpactImpulseKind::MeleeImpact,
                        0.32,
                    );
                    if let Some(sound) = &mut self.sound {
                        sound.trigger_fernbank_parry(false);
                    }
                    let fwd = bevy_math::Vec3::from_array(self.fernbank_forward_xz());
                    let right = fwd
                        .cross(bevy_math::Vec3::Y)
                        .try_normalize()
                        .unwrap_or(bevy_math::Vec3::X);
                    let guard_origin =
                        self.game.player.position + bevy_math::Vec3::Y * 1.28 + fwd * 0.65;
                    self.renderer.spawn_fernbank_parry_sparks(guard_origin, fwd);
                    for angle in [-0.75_f32, 0.0, 0.75] {
                        let (s, c) = angle.sin_cos();
                        let fan_dir =
                            (fwd * (0.45 * c) + right * (0.85 * s) + bevy_math::Vec3::Y * 0.35)
                                .normalize_or_zero();
                        self.renderer.spawn_fernbank_tracer(
                            guard_origin,
                            fan_dir,
                            [0.65, 2.45, 2.85],
                        );
                    }
                    self.tell("Combat    /    Guard / Parry Window");
                }
                KeyG if self.fernbank_live_gameplay() => {
                    self.fernbank_gather_or_craft();
                }
                KeyR if self.fernbank_live_gameplay() => {
                    let reload_events = self.voyager_weapon.tick_120hz(VoyagerWeaponInput {
                        reload_pressed: true,
                        ads_held: self.voyager_ads,
                        ..Default::default()
                    });
                    if reload_events.is_empty() {
                        if self.voyager_weapon.is_reloading() {
                            self.tell("Weapon    /    Reloading");
                        } else {
                            self.tell(format!(
                                "Weapon    /    Full ({}/{})",
                                self.voyager_weapon.total_loaded_rounds(),
                                self.voyager_weapon.reserve_ammo
                            ));
                        }
                    } else {
                        self.handle_voyager_weapon_events(reload_events);
                    }
                }
                Space if self.config.profile == AssetProfile::Fernbank => {
                    self.take_control();
                    if self.game.play.walking()
                        && matches!(self.game.player.mode, Mode::Airborne | Mode::Vaulting)
                    {
                        let pos = self.game.player.position;
                        let floor_y = self.fernbank_effective_floor_at(pos.x, pos.z, pos.y + 0.4);
                        let height_above_ground = (pos.y - floor_y).max(0.0);
                        if let Some(cue) = self.fernbank_loco.try_double_jump(
                            self.game.player.mode,
                            &mut self.game.player.velocity,
                            self.game.player.yaw,
                            height_above_ground,
                        ) {
                            self.tell(cue.hud_text());
                        } else {
                            self.keys.key(k, true);
                        }
                    } else {
                        self.keys.key(k, true);
                    }
                }
                KeyY if self.config.profile == AssetProfile::Fernbank => {
                    if self.game.play.walking() {
                        self.fernbank_flood_pulse.trigger();
                        self.fernbank_waterfall_mesh =
                            crate::fernbank_waterfall::WaterfallCascadeMesh::generate(
                                &self.fernbank_waterfall_site,
                                &self.fernbank_flood_pulse,
                                16,
                                6,
                            );
                        self.fernbank_micro.trigger_impact(
                            crate::fernbank_micro_realism::ImpactImpulseKind::WaterfallPlunge,
                            0.65,
                        );
                        self.tell("Mountain Flood Surge!");
                    }
                }
                KeyM | KeyN if self.config.profile == AssetProfile::Fernbank => {
                    self.fernbank_show_zone_map = !self.fernbank_show_zone_map;
                    if self.fernbank_show_zone_map {
                        self.mouse_look_captured = false;
                        self.voyager_ads = false;
                        self.voyager_trigger_held = false;
                        self.right_drag = false;
                    }
                }
                KeyE if self.fernbank_live_gameplay()
                    && self.fernbank_zones.current_zone()
                        == crate::fernbank_zones::FernbankZone::AegeanHarbor =>
                {
                    if let Some(name) = self
                        .fernbank_raingame
                        .interact_near(self.game.player.position.to_array())
                    {
                        self.tell(format!("Aegean Harbor    /    {name}"));
                    }
                }
                KeyU if self.config.profile == AssetProfile::Fernbank
                    && self.fernbank_zones.current_zone()
                        == crate::fernbank_zones::FernbankZone::AegeanHarbor =>
                {
                    let count = self
                        .fernbank_raingame
                        .capture_evidence_photo(self.game.player.position.to_array());
                    self.tell(format!("Casebook    /    Evidence Photo ({count}/5)"));
                }
                KeyU if self.config.profile == AssetProfile::Fernbank => {
                    if self.game.play.walking() {
                        self.take_control();
                        let launch = self.fernbank_waterfall_site.wingsuit_launch_transform();
                        self.game.player.position = bevy_math::Vec3::from_array(launch.position);
                        self.game.player.yaw = launch.yaw_rad;
                        self.game.player.pitch = launch.pitch_rad;
                        self.game.player.mode = Mode::Airborne;
                        let fwd = bevy_math::Vec3::from_array(launch.forward);
                        self.game.player.velocity =
                            fwd * 20.0 + bevy_math::Vec3::new(0.0, 2.5, 0.0);
                        if !self.fernbank_loco.wingsuit_active {
                            let _ = self.fernbank_loco.toggle_wingsuit(
                                Mode::Airborne,
                                &mut self.game.player.velocity,
                                self.game.player.yaw,
                            );
                        } else {
                            self.fernbank_loco.wingsuit_airspeed = 20.0;
                        }
                        self.tell("Flight    /    Waterfall Cliff Wingsuit Launch");
                    }
                }
                KeyX if self.config.profile == AssetProfile::Fernbank => {
                    if self.game.play.walking()
                        && let Some(cue) = self.fernbank_loco.toggle_wingsuit(
                            self.game.player.mode,
                            &mut self.game.player.velocity,
                            self.game.player.yaw,
                        )
                    {
                        self.take_control();
                        self.tell(cue.hud_text());
                    }
                }
                KeyG if self.fernbank_live_gameplay() => {
                    let preset = self.fernbank_raingame.cycle_weather();
                    self.tell(format!("Aegean Weather    /    {}", preset.label()));
                }
                KeyH if self.fernbank_live_gameplay() => {
                    if self
                        .fernbank_raingame
                        .flag_down_nearest_traffic(self.game.player.position.to_array())
                        .is_some()
                    {
                        self.tell("Raingame    /    Flagged down island car — press [F] to drive!");
                    }
                }
                ControlLeft | KeyC if self.config.profile == AssetProfile::Fernbank => {
                    self.take_control();
                    if self.game.play.walking()
                        && let Some(cue) = self.fernbank_loco.try_sprint_slide(
                            self.game.player.mode,
                            &mut self.game.player.velocity,
                            self.game.player.yaw,
                        )
                    {
                        self.tell(cue.hud_text());
                    } else {
                        self.keys.key(k, true);
                    }
                }
                KeyJ if self.hyper_demo_live_gameplay() => {
                    self.take_control();
                    self.hyper_demo_pending_melee = Some(MeleeStrikeKind::Light);
                }
                KeyK if self.hyper_demo_live_gameplay() => {
                    self.take_control();
                    self.hyper_demo_pending_melee = Some(MeleeStrikeKind::Heavy);
                }
                KeyL if self.hyper_demo_live_gameplay() => {
                    self.take_control();
                    self.hyper_demo_guard_held = true;
                }
                KeyB if self.hyper_demo_live_gameplay() => {
                    self.take_control();
                    self.hyper_demo_pending_bow = true;
                }
                KeyC | AltLeft | AltRight if self.hyper_demo_live_gameplay() => {
                    self.take_control();
                    self.hyper_demo_pending_dodge = true;
                }
                KeyE if self.hyper_demo_live_gameplay()
                    && !self.hyper_demo_campaign_interact_priority() =>
                {
                    self.take_control();
                    if !self.try_hyper_demo_e() {
                        self.keys.key(k, true);
                    }
                }
                KeyH if self.hyper_demo_live_gameplay() => {
                    self.take_control();
                    self.hyper_demo_pending_tonic = true;
                }
                KeyF if self.hyper_demo_live_gameplay()
                    && !self.hyper_demo_campaign_interact_priority() =>
                {
                    self.take_control();
                    self.trigger_hyper_demo_craft();
                }
                KeyM => self.switch(Page::Chart),
                Tab => self.switch(Page::Pause),
                F1 => self.prefs.live.options.show_hud = !self.prefs.live.options.show_hud,
                F3 => {
                    let note = self.renderer.sky.next_time();
                    self.tell(note);
                }
                F4 => {
                    let note = self.renderer.sky.next_weather(self.game.tick as f64 / 120.);
                    self.tell(note);
                }
                F5 => self.quick_save(),
                F6 => {
                    let golden = !self.prefs.live.options.golden;
                    self.prefs.live.options.golden = golden;
                    self.tell(if golden {
                        "World style    /    Golden"
                    } else {
                        "World style    /    Project"
                    });
                }
                F7 => self.profile(),
                F9 => {
                    if let Err(e) = self.restore_slot(0) {
                        self.tell(e)
                    }
                }
                F11 => match self.capture_playtest_bug_dump_to(Path::new(PLAYTEST_BUG_DUMP_DIR)) {
                    Ok(_) => self.tell("Bug dump saved    /    F11"),
                    Err(e) => self.tell(e),
                },
                Minus => self.scroll(-1.),
                Equal => self.scroll(1.),
                _ => {
                    self.take_control();
                    self.keys.key(k, true)
                }
            }
        }
        Ok(())
    }
    pub(crate) fn cursor(&mut self, xy: [f32; 2], size: [u32; 2]) {
        if let Some(p) = &mut self.preview {
            p.cursor(xy, size);
            return;
        }
        if self.inspect.active() {
            if self.right_drag
                && let Some(old) = self.cursor
            {
                let t = 0.008 / hyper_draw::scale(size);
                self.inspect
                    .turn((xy[0] - old[0]) * t, (xy[1] - old[1]) * t, 0.);
            }
            self.cursor = Some(xy);
            return;
        }
        if self.renderer.link.modal() {
            self.renderer.link.cursor(xy, size);
            return;
        }
        if self.gestures.active() {
            self.gestures.cursor(xy, size);
            self.cursor = Some(xy);
            return;
        }
        if self.page == Page::Treasure {
            if self.right_drag
                && let Some(old) = self.cursor
            {
                let scale = hyper_draw::scale(size);
                self.chest
                    .turn((xy[0] - old[0]) / scale, (xy[1] - old[1]) / scale);
            }
            self.cursor = Some(xy);
            return;
        }
        if self.page == Page::Vistas {
            if self.right_drag
                && let Some(old) = self.cursor
            {
                let scale = hyper_draw::scale(size);
                self.album
                    .turn((xy[0] - old[0]) / scale, (xy[1] - old[1]) / scale);
            }
            self.cursor = Some(xy);
            return;
        }
        if self.renderer.link.pinging() {
            if let Some(old) = self.cursor {
                self.renderer
                    .link
                    .ping_mouse([xy[0] - old[0], xy[1] - old[1]]);
            }
            self.cursor = Some(xy);
            return;
        }
        if self.right_drag
            && !self.wants_cursor_capture()
            && self.page == Page::Game
            && let Some(old) = self.cursor
        {
            self.take_control();
            self.keys.mouse([xy[0] - old[0], xy[1] - old[1]])
        }
        self.cursor = Some(xy);
        if self.config.profile == AssetProfile::Fernbank
            && self.fernbank_show_zone_map
            && self.page == Page::Game
        {
            self.renderer.push_fernbank_cursor(xy, size);
        }
        let scale = hyper_draw::scale(size);
        let pos = pos2(xy[0] / scale, xy[1] / scale);
        let before = self.selection;
        self.tab_hit = None;
        let row = |r: std::ops::Range<f32>, top: f32, step: f32, n: usize| {
            let idx = (pos.y - top) / step;
            (r.contains(&pos.x) && idx >= 0. && (idx as usize) < n).then_some(idx as usize)
        };
        self.hit = match self.page {
            Page::Chart => self.chart.as_mut().unwrap().hover(pos),
            Page::Settings if !self.remap => {
                self.tab_hit = self.widgets.settings_tab_hit(pos);
                self.widgets
                    .hit(pos)
                    .filter(|i| *i < self.widgets.settings_count(self.section))
            }
            Page::Walks => {
                let rect = Rect::from_min_size(
                    egui::Pos2::ZERO,
                    vec2(size[0] as f32, size[1] as f32) / scale,
                );
                if self.config.wayfarer {
                    self.tab_hit = walks::extra_page_at(rect, pos);
                    walks::extra_hit(rect, pos, self.selection)
                } else {
                    self.tab_hit = walks::page_at(rect, pos);
                    walks::hit(rect, pos, false, self.selection)
                }
            }
            Page::Wayfarer => self.book.hit(
                Rect::from_min_size(
                    egui::Pos2::ZERO,
                    vec2(size[0] as f32, size[1] as f32) / scale,
                ),
                pos,
            ),
            Page::Home if self.has_walks() => walks::hit(
                Rect::from_min_size(
                    egui::Pos2::ZERO,
                    vec2(size[0] as f32, size[1] as f32) / scale,
                ),
                pos,
                true,
                self.selection,
            )
            .or_else(|| self.widgets.hit(pos).filter(|i| *i < 4)),
            Page::Home | Page::Play => self
                .widgets
                .hit(pos)
                .filter(|i| *i < self.page.labels().len()),
            Page::Save | Page::Load => {
                row(104.0..908., 195., 96., 4).filter(|&i| pos.y < 283. + i as f32 * 96.)
            }
            Page::Pause => row(72.0..520., 256., 52., self.page.labels().len()),
            Page::Destinations => {
                let first = self.selection / 10 * 10;
                row(
                    60.0..672.,
                    142.,
                    44.,
                    (self.game.counts().starts.max(1) - first).min(10),
                )
                .map(|i| i + first)
            }
            Page::Game if self.game.play.narrative_open() => self.story.hit(pos),
            Page::Game if self.prefs.live.options.show_hud && !self.game.play.walking() => {
                self.widgets.hit(pos).or_else(|| self.widgets.pack_hit(pos))
            }
            _ => None,
        };
        if self.page != Page::Game
            && let Some(i) = self.hit
        {
            self.selection = i;
            if before != i {
                self.slots.confirm = None;
            }
            if before != i
                && let Some(sound) = &mut self.sound
            {
                sound.hover();
            }
        }
    }
    pub(crate) fn click(&mut self, right: bool, down: bool) -> Result<(), String> {
        if self.preview.is_some() {
            return self.preview_click(right, down);
        }
        if self.passage.confirm.is_some() || self.renderer.link.chat_active() {
            return Ok(());
        }
        if self.inspect.active() || matches!(self.page, Page::Vistas | Page::Treasure) {
            self.right_drag = down;
            return Ok(());
        }
        if self.renderer.link.modal() {
            self.renderer.link.click(right, down);
            return Ok(());
        }
        if self.gestures.active() {
            return Ok(());
        }
        if self.config.profile == AssetProfile::Fernbank
            && self.fernbank_show_zone_map
            && self.page == Page::Game
        {
            self.renderer.push_fernbank_click(right, down);
            return Ok(());
        }
        if self.page == Page::Chart && (!down || right || self.hit.is_none()) {
            self.chart.as_mut().unwrap().drag(down);
            return Ok(());
        }
        if self.page == Page::Walks
            && down
            && !right
            && let Some(tab) = self.tab_hit
        {
            self.selection = tab;
            self.hit = None;
            return Ok(());
        }
        if self.page == Page::Settings
            && down
            && let Some(tab) = self.tab_hit
        {
            self.section(tab);
        } else if right {
            self.right_drag = down;
            if self.fernbank_live_gameplay() && self.mouse_look_captured {
                self.voyager_ads = down;
            } else if !down {
                self.voyager_ads = false;
            }
            if self.hyper_demo_live_gameplay() && self.mouse_look_captured {
                self.hyper_demo_guard_held = down;
            } else if !down {
                self.hyper_demo_guard_held = false;
            }
        } else if !down && !right {
            self.voyager_trigger_held = false;
            self.voyager_weapon.prev_trigger_held = false;
        } else if down
            && self.page == Page::Game
            && let Some(i) = self.hit.filter(|i| *i < 9)
        {
            self.take_control();
            use KeyCode::*;
            let k = if self
                .game
                .play
                .narrative_panel()
                .is_some_and(|panel| panel.options.is_empty())
            {
                Enter
            } else {
                [
                    Digit1, Digit2, Digit3, Digit4, Digit5, Digit6, Digit7, Digit8, Digit9,
                ][i]
            };
            self.keys.key(k, true);
            self.keys.key(k, false);
            self.hit = None;
        } else if down
            && (matches!(self.page, Page::Credits | Page::Intro)
                || (self.hit.is_some() && self.page != Page::Game))
        {
            if let Some(i) = self.hit {
                self.selection = i;
            }
            self.select()?
        } else if down && !right && self.can_capture_mouse_look() {
            if self.mouse_look_captured && self.fernbank_live_gameplay() {
                self.voyager_trigger_held = true;
                if self.fernbank_in_voyager_arena() {
                    self.fire_fernbank_voyager_shot();
                } else {
                    let events = self.voyager_weapon.tick_120hz(VoyagerWeaponInput {
                        trigger_held: true,
                        ads_held: self.voyager_ads,
                        ..Default::default()
                    });
                    self.handle_voyager_weapon_events(events);
                }
            } else if self.mouse_look_captured && self.hyper_demo_live_gameplay() {
                self.hyper_demo_pending_melee = Some(if self.hyper_demo_shift_held {
                    MeleeStrikeKind::Heavy
                } else {
                    MeleeStrikeKind::Light
                });
            } else {
                self.mouse_look_captured = true;
                self.right_drag = false;
            }
        }
        Ok(())
    }
    pub(crate) fn scroll(&mut self, delta: f32) {
        if let Some(p) = &mut self.preview {
            p.scroll(delta);
            return;
        }
        if self.renderer.link.chat_active() {
            return;
        }
        if self.inspect.active() {
            self.inspect.turn(0., 0., delta);
            return;
        }
        if !delta.is_finite() || delta == 0. {
            return;
        }
        if self.page == Page::Treasure {
            self.chest.zoom(delta);
            return;
        }
        if self.page == Page::Vistas {
            self.album.zoom(delta);
            return;
        }
        if self.page == Page::Chart {
            self.chart.as_mut().unwrap().zoom(delta);
            self.hit = None;
            return;
        }
        if self.page != Page::Game {
            let _ = self.input(
                if delta > 0. {
                    KeyCode::ArrowUp
                } else {
                    KeyCode::ArrowDown
                },
                true,
            );
            return;
        }
        if !self.game.play.walking() || self.game.play.narrative_actor().is_some() {
            self.take_control();
            let k = if delta > 0. {
                KeyCode::BracketLeft
            } else {
                KeyCode::BracketRight
            };
            self.keys.key(k, true);
            self.keys.key(k, false);
            return;
        }
        if self.game.play.focus_cycle().is_some() {
            let key = if delta > 0. {
                KeyCode::BracketRight
            } else {
                KeyCode::BracketLeft
            };
            self.take_control();
            self.keys.key(key, true);
            self.keys.key(key, false);
            return;
        }
        let t = &self.game.tuning;
        self.zoom = (self.zoom - delta * t.zoom_step).clamp(t.min_zoom, t.max_zoom);
    }
    pub(crate) fn focus_lost(&mut self) {
        if let Some(p) = &mut self.preview {
            p.clear();
            return;
        }
        self.renderer.link.ping_cancel();
        self.renderer.link.chat_cancel();
        self.gestures.cancel();
        self.keys.clear();
        self.right_drag = false;
        self.mouse_look_captured = false;
        self.voyager_ads = false;
        self.voyager_trigger_held = false;
        self.fernbank_guard_held = false;
        self.clear_fernbank_mode_inputs();
        self.clear_hyper_demo_inputs();
        if self.initialized && self.page == Page::Game && self.passage.confirm.is_none() {
            self.switch(Page::Pause)
        }
    }
    fn simulate(&mut self, dt: f64) -> Result<(), String> {
        self.handle_fernbank_zone_map_actions();
        if self.passage.confirm.is_some() && self.tour.is_none() {
            self.fernbank_steps.suspend();
            return Ok(());
        }
        if let Some(p) = &mut self.preview {
            return p.step(dt);
        }
        if self.page == Page::Treasure {
            self.chest.step(dt);
        }
        if self.page == Page::Game && !self.inspect.active() {
            self.dt += (dt * 120.).clamp(0., 12.);
            while self.dt >= 1. {
                let mut cmd = if let Some(slot) = self.book.pending.take() {
                    Command {
                        slot,
                        ..Default::default()
                    }
                } else if self.renderer.link.chat_active() {
                    Command::default()
                } else if let Some(t) = &self.tour {
                    *t.tape
                        .get(self.walk_tick() as usize)
                        .ok_or("Guided input exhausted")?
                } else {
                    self.keys.step_for(
                        self.game.player.mode == Mode::Swimming,
                        self.config.wayfarer,
                    )?
                };
                self.renderer.link.filter(&self.game, &mut cmd);
                if self.config.profile == AssetProfile::Fernbank
                    && self.tour.is_none()
                    && self.game.play.walking()
                    && self.fernbank_vehicles.occupied
                    && cmd.arrival.is_none()
                {
                    cmd.movement = [0.0, 0.0, 0.0];
                    cmd.buttons &= !(foreplay_player::hyper::session::JUMP
                        | foreplay_player::hyper::session::SPRINT
                        | foreplay_player::hyper::session::CROUCH);
                }
                let pending = self.game.play.respawn_seconds().is_some();
                let prev_player_y = self.game.player.position.y;
                let was_grounded_on_analytical = if self.config.profile == AssetProfile::Fernbank
                    && self.tour.is_none()
                    && self.game.play.walking()
                    && !self.fernbank_vehicles.occupied
                    && self.fernbank_sports.active_sport
                        == crate::fernbank_sports::ActiveSport::None
                {
                    let p = self.game.player.position;
                    self.fernbank_analytical_floor_at(p.x, p.z, p.y + 1.5)
                        .is_some_and(|af| {
                            (p.y - af).abs() <= 0.08 && self.game.player.velocity.y <= 0.05
                        })
                } else {
                    false
                };
                if !self.step_gate(cmd)? {
                    self.game.step(cmd)?;
                }
                if self.config.profile == AssetProfile::Fernbank
                    && self.tour.is_none()
                    && self.game.play.walking()
                {
                    if cmd.arrival.is_some()
                        || pending && self.game.play.respawn_seconds().is_none()
                    {
                        self.fernbank_loco.reset();
                        self.fernbank_guard_held = false;
                        self.fernbank_combat_pose.reset();
                        self.fernbank_micro =
                            Box::new(crate::fernbank_micro_realism::FernbankMicroRealism::new());
                        self.fernbank_steps = Default::default();
                        self.fernbank_flood_pulse =
                            crate::fernbank_waterfall::FloodPulseState::default();
                        self.fernbank_waterfall_emit_accum = 0.0;
                        self.voyager_ads = false;
                        self.voyager_trigger_held = false;
                        self.anchor_fernbank_starter_camp();
                    } else {
                        if !self.fernbank_vehicles.occupied
                            && self.fernbank_sports.active_sport
                                == crate::fernbank_sports::ActiveSport::None
                        {
                            let pos = self.game.player.position;
                            let probe_y = prev_player_y.max(pos.y) + 1.5;
                            let analytical_floor =
                                self.fernbank_analytical_floor_at(pos.x, pos.z, probe_y);
                            let effective_floor =
                                self.fernbank_effective_floor_at(pos.x, pos.z, probe_y);
                            if was_grounded_on_analytical
                                && (cmd.buttons & foreplay_player::hyper::session::JUMP != 0)
                                && self.game.player.velocity.y <= 0.1
                                && !self.fernbank_loco.wingsuit_active
                            {
                                self.game.player.velocity.y = 6.35;
                                self.game.player.mode = Mode::Airborne;
                            } else if analytical_floor.is_some()
                                && effective_floor.is_finite()
                                && self.game.player.position.y <= effective_floor + 0.04
                                && self.game.player.velocity.y <= 0.0
                            {
                                self.game.player.position.y = effective_floor;
                                self.game.player.velocity.y = 0.0;
                                self.game.player.mode = Mode::Grounded;
                            }
                        }
                        self.fernbank_combat_pose.step(1.0 / 120.0);
                        self.fernbank_voyager_recoil =
                            (self.fernbank_voyager_recoil - (1.0 / 120.0) * 7.5).max(0.0);
                        self.step_fernbank_open_world_modes(1.0 / 120.0);
                        self.step_fernbank_environment(1.0 / 120.0);
                        self.fernbank_ocean_transforms =
                            self.fernbank_ocean_school.step(1.0 / 120.0);
                        self.fernbank_sky_transforms = self.fernbank_sky_flock.step(1.0 / 120.0);
                        let active_threat = (self
                            .fernbank_encounter
                            .enemies
                            .values()
                            .filter(|e| {
                                e.is_alive()
                                    && matches!(
                                        e.behavior,
                                        EnemyAiBehavior::Chasing
                                            | EnemyAiBehavior::Telegraphing { .. }
                                    )
                            })
                            .count() as f32
                            * 0.28)
                            .clamp(0.0, 1.0);
                        let sprinting = self.game.player.velocity.with_y(0.0).length() > 5.2;
                        let _ = self
                            .fernbank_director
                            .step(1.0 / 120.0, active_threat, sprinting);
                        if !self.fernbank_vehicles.occupied
                            && self.fernbank_sports.active_sport
                                == crate::fernbank_sports::ActiveSport::None
                            && let Some(cue) = self.fernbank_loco.step_120hz(
                                self.game.player.mode,
                                &mut self.game.player.velocity,
                                self.game.player.yaw,
                                self.game.player.pitch,
                            )
                        {
                            self.tell(cue.hud_text());
                        }
                        let encounter_frame = self.fernbank_encounter.step_120hz(
                            self.game.player.position.to_array(),
                            self.game.player.velocity.to_array(),
                            EncounterInput {
                                guard_held: self.fernbank_guard_held,
                                aim_dir: Some(self.fernbank_forward_xz()),
                                ..Default::default()
                            },
                        );
                        let pos_list: Vec<_> = self
                            .fernbank_encounter
                            .enemies
                            .iter()
                            .filter(|(_, e)| e.is_alive())
                            .map(|(&id, e)| (id, e.position))
                            .collect();
                        for (id, ep) in pos_list {
                            let y = self.fernbank_effective_floor_at(ep[0], ep[2], ep[1] + 2.5);
                            if y.is_finite()
                                && let Some(enemy) = self.fernbank_encounter.enemies.get_mut(&id)
                            {
                                enemy.position[1] = y;
                            }
                        }
                        for ev in encounter_frame.events {
                            match ev {
                                EncounterEvent::PerfectParryTriggered {
                                    enemy_id,
                                    reflected_damage,
                                    ..
                                } => {
                                    self.fernbank_combat_pose.trigger_perfect_parry();
                                    self.fernbank_micro.trigger_impact(
                                        crate::fernbank_micro_realism::ImpactImpulseKind::MeleeImpact,
                                        0.95,
                                    );
                                    if let Some(sound) = &mut self.sound {
                                        sound.trigger_fernbank_parry(true);
                                    }
                                    if let Some(enemy) =
                                        self.fernbank_encounter.enemies.get(&enemy_id)
                                    {
                                        let pos = bevy_math::Vec3::from_array(enemy.position)
                                            + bevy_math::Vec3::Y * 1.2;
                                        self.spawn_fernbank_enemy_burst(pos, [0.65, 2.75, 2.95], 6);
                                    }
                                    self.tell(format!(
                                        "Combat    /    Perfect Parry ({reflected_damage:.0} dmg)"
                                    ));
                                }
                                EncounterEvent::EnemyTelegraphStarted { enemy_id, .. } => {
                                    if let Some(enemy) =
                                        self.fernbank_encounter.enemies.get(&enemy_id)
                                    {
                                        let pos = bevy_math::Vec3::from_array(enemy.position)
                                            + bevy_math::Vec3::Y * 1.45;
                                        self.spawn_fernbank_enemy_burst(pos, [3.1, 0.55, 0.62], 4);
                                    }
                                }
                                EncounterEvent::EnemyDefeated { enemy_id, .. } => {
                                    if let Some(enemy) =
                                        self.fernbank_encounter.enemies.get(&enemy_id)
                                    {
                                        let pos = bevy_math::Vec3::from_array(enemy.position)
                                            + bevy_math::Vec3::Y * 1.15;
                                        self.spawn_fernbank_enemy_burst(pos, [3.1, 1.35, 0.55], 6);
                                    }
                                }
                                EncounterEvent::CraftBatchCompleted { .. } => {
                                    self.tell("Craft    /    Forged Upgrade Ready");
                                }
                                _ => {}
                            }
                        }
                        if !self.fernbank_in_voyager_arena() {
                            let weapon_events =
                                self.voyager_weapon.tick_120hz(VoyagerWeaponInput {
                                    trigger_held: self.voyager_trigger_held
                                        && self.mouse_look_captured,
                                    ads_held: self.voyager_ads && self.mouse_look_captured,
                                    ..Default::default()
                                });
                            if !weapon_events.is_empty() {
                                self.handle_voyager_weapon_events(weapon_events);
                            }
                        }
                    }
                }
                if self.hyper_demo_live_gameplay() {
                    self.step_hyper_demo_tick(cmd, pending);
                }
                if self.mouse_look_captured && !self.can_capture_mouse_look() {
                    self.mouse_look_captured = false;
                }
                if cmd.arrival.is_some() || pending && self.game.play.respawn_seconds().is_none() {
                    self.renderer.link.ping_clear();
                } else if self.renderer.link.pinging()
                    && (self.game.player.mode == Mode::Swimming
                        || !self.game.play.walking()
                        || self.game.play.cinematic().is_some())
                {
                    self.renderer.link.ping_cancel();
                }
                self.sync_body(false);
                self.renderer.sky.update(
                    self.game.tick as f64 / 120.,
                    self.game.play.environment_request(),
                );
                if let Some(sound) = &mut self.sound {
                    sound.step(&self.game, &self.renderer.sky)?;
                }
                if let Some(t) = &self.tour {
                    let now = self.walk_tick();
                    let h = self.renderer.follow.unwrap_or(self.game.yaw);
                    let focus = if self.game.player.velocity.with_y(0.).length_squared() < 0.0025 {
                        self.game.player.yaw
                    } else {
                        self.game.yaw
                    };
                    let d = focus - h;
                    let angle = d.sin().atan2(d.cos());
                    // At the exhibits the player deliberately turns toward
                    // the readout between stops. Complete the pan during
                    // the pause so the camera sees the effect of each pad.
                    self.renderer.follow = match t.mode {
                        Walk::Perspective
                        | Walk::Survey
                        | Walk::Focus
                        | Walk::Chime
                        | Walk::Guard
                        | Walk::Palette
                        | Walk::Trail
                        | Walk::Escort => None,
                        Walk::Clock | Walk::Network | Walk::Portals
                            if self.game.player.velocity.with_y(0.).length_squared() < 0.0025 =>
                        {
                            Some(h + (angle * 0.22).clamp(-0.14, 0.14))
                        }
                        _ => Some(h + (angle * 0.060).clamp(-0.021, 0.021)),
                    };
                    if let Some((_, name, expected)) = t.stages.iter().find(|v| v.0 == now) {
                        if self.game.digest() != *expected {
                            return Err(format!("State changed during {name}"));
                        }
                        if t.mode == Walk::Survey {
                            self.renderer
                                .link
                                .survey_step(&self.game, self.zoom, name)?;
                        }
                    }
                    if now as usize == t.tape.len() {
                        self.tour = None;
                        self.renderer.follow = None;
                        self.tell("Walk complete    /    You have control");
                        self.dt = 1.;
                    }
                }
                self.dt -= 1.;
                self.check_loading();
                if self.preview.is_some() {
                    break;
                }
            }
        }
        Ok(())
    }
    pub(crate) fn draw(
        &mut self,
        d: &Device,
        q: &Queue,
        t: &Texture,
        driver: &foreplay_audio::CpalAudioDriver,
    ) -> Result<(), String> {
        if self.renderer.link.poll(&mut self.game) {
            self.renderer.link.ping_clear();
            self.sync_body(true);
            self.passage = Default::default();
            self.renderer.actor.clear_replica();
            self.tour = None;
            self.renderer.follow = None;
            self.switch(Page::Game);
        }
        let now = Instant::now();
        self.simulate(now.duration_since(self.last).as_secs_f64())?;
        self.last = now;
        self.initialized = true;
        if let Some(sound) = &mut self.sound {
            let menu = matches!(
                self.page,
                Page::Walks | Page::Intro | Page::Home | Page::Play | Page::Credits
            ) || (self.page == Page::Settings && self.return_to == Page::Home);
            sound.push(driver, menu, &self.prefs.live.options);
        }
        self.paint(d, q, t)?;
        self.handle_fernbank_zone_map_actions();
        Ok(())
    }

    fn paint(&mut self, d: &Device, q: &Queue, t: &Texture) -> Result<(), String> {
        let settings = self.prefs.live.options.clone();
        let profile = self.renderer.actor.body_name().to_owned();
        let in_room = self.renderer.link.connected();
        let has_walks = self.has_walks();
        self.renderer.optics.shadows = settings.shadows;
        self.renderer.optics.post = settings.post;
        self.renderer.golden = settings.golden;
        if let Some(p) = &mut self.preview {
            return p.draw(&mut self.renderer, &self.game, d, q, t);
        }
        self.renderer.optics.brightness = settings.brightness;
        let walk_tick = self.walk_tick();
        let fernbank_hud_ctx = if self.config.profile == AssetProfile::Fernbank {
            Some((
                self.fernbank_zone_badge_label(),
                self.fernbank_mode_pill_text(),
                self.fernbank_camera_override(),
            ))
        } else {
            None
        };
        let world = !(matches!(
            self.page,
            Page::Walks | Page::Intro | Page::Home | Page::Play | Page::Credits
        ) || self.page == Page::Settings && self.return_to == Page::Home);
        let hyper_demo_hud = self.build_hyper_demo_hud_state();
        let hyper_demo_frame = if world && self.hyper_demo_live_gameplay() {
            Some(self.build_hyper_demo_visual_frame())
        } else {
            None
        };
        let fernbank_voyager_view_state = if self.config.profile == AssetProfile::Fernbank {
            use crate::fernbank_zones::{VoyagerOpticKind, VoyagerWeaponKind};
            let weapon = match self.fernbank_voyager.active_weapon().kind {
                VoyagerWeaponKind::Carbine => VoyagerWeaponModelKind::Carbine,
                VoyagerWeaponKind::MarksmanDmr => VoyagerWeaponModelKind::MarksmanDmr,
                VoyagerWeaponKind::TacticalShotgun => VoyagerWeaponModelKind::TacticalShotgun,
                VoyagerWeaponKind::SubmachineGun => VoyagerWeaponModelKind::SubmachineGun,
                VoyagerWeaponKind::Sidearm => VoyagerWeaponModelKind::Sidearm,
            };
            let (optic, optic_idx) = match self.fernbank_voyager.optic.kind {
                VoyagerOpticKind::IronSights => (VoyagerOpticModelKind::IronSights, 0),
                VoyagerOpticKind::RedDot => (VoyagerOpticModelKind::RedDot, 1),
                VoyagerOpticKind::Holographic => (VoyagerOpticModelKind::Holographic, 2),
                VoyagerOpticKind::Acog4x => (VoyagerOpticModelKind::Acog4x, 3),
                VoyagerOpticKind::Sniper8x => (VoyagerOpticModelKind::Sniper8x, 4),
            };
            let show_viewmodel = self.game.player.first_person
                && (self.fernbank_in_voyager_arena()
                    || self.fernbank_voyager_equipped
                    || self.voyager_weapon.shot_sequence > 0);
            Some(FernbankVoyagerViewState {
                show_viewmodel,
                weapon,
                optic,
                optic_idx,
                ads_blend: self.fernbank_voyager.optic.ads_blend,
                recoil: self.fernbank_voyager_recoil,
            })
        } else {
            None
        };
        let widgets = &mut self.widgets;
        if self.page == Page::Settings || self.page == Page::Game {
            widgets.keyboard(self.keys.keyboard(), self.remap);
        }
        let game = &self.game;
        let notice = self
            .notice
            .as_ref()
            .filter(|(when, _)| when.elapsed().as_secs_f32() < 3.4);
        let sec = if self.config.isolated {
            0.
        } else {
            self.started.elapsed().as_secs_f32()
        };
        let scenic = settings.golden
            && (game.map == self.project.showcase
                || game.map == crate::hyper_survival_world::MAP_ID_CAVE_BLOCKOUT)
            && matches!(self.page, Page::Intro | Page::Home | Page::Play);
        let title_album = vistas::Album::default();
        let treasure_model = self.renderer.residents.treasure_transform();
        let local = !self.renderer.link.connected();
        self.renderer
            .residents
            .treasure_preview((self.page == Page::Treasure).then(|| self.chest.seconds()));
        self.renderer.lens = if self.cut.is_some() {
            self.cut
        } else if self.page == Page::Treasure {
            Some(
                self.chest
                    .lens(treasure_model.ok_or("Missing animation model")?),
            )
        } else if self.page == Page::Vistas {
            Some(self.album.shot(sec, false))
        } else if scenic && game.map == crate::hyper_survival_world::MAP_ID_CAVE_BLOCKOUT {
            Some(cave_menu_lens(sec))
        } else if scenic {
            Some(title_album.shot(sec, true))
        } else {
            None
        };
        let pins = if self.page == Page::Chart {
            self.renderer.link.chart_pings(game)
        } else {
            Vec::new()
        };
        let show_pings = self.page == Page::Game
            && game.play.walking()
            && game.play.cinematic().is_none()
            && settings.show_hud
            && !self.inspect.active();
        self.renderer.save_preview = if world {
            self.slots.capture_target(d, t, game.map)
        } else {
            None
        };
        let preparation = (game.arrival().level == 5642).then(|| self.renderer.preparation());
        if self.config.profile == AssetProfile::Fernbank
            && world
            && self.tour.is_none()
            && game.play.walking()
        {
            self.renderer.set_fernbank_enemies(&self.fernbank_encounter);
            self.renderer.set_fernbank_ecosystem(
                &self.fernbank_ocean_transforms,
                &self.fernbank_sky_transforms,
            );
            if let Some(voyager_view) = fernbank_voyager_view_state {
                self.renderer
                    .set_fernbank_voyager_view(voyager_view, self.fernbank_show_zone_map);
            }
            self.renderer
                .actor
                .set_fernbank_combat_pose(self.fernbank_combat_pose.sample_impulse());
            let shake = self.fernbank_micro.rage.camera_shake_offset;
            let cam_offset = bevy_math::Vec3::new(
                shake[0],
                self.fernbank_micro.rage.landing_dip_m + shake[1],
                shake[2],
            );
            self.renderer.set_fernbank_micro_camera(
                self.fernbank_micro.lens_wetness_for_grade(),
                cam_offset,
            );
            let vehicle_data = self.fernbank_vehicles.build_live_vehicle_render_data();
            let voyager_boxes = self.fernbank_voyager.arena_prop_boxes();
            let mut sports_meshes = self.fernbank_sports.export_all_world_prop_meshes();
            if self.fernbank_zones.current_zone()
                == crate::fernbank_zones::FernbankZone::AegeanHarbor
                || (self.game.player.position.x
                    - crate::fernbank_raingame::RAINGAME_ISLAND_ORIGIN[0])
                    .abs()
                    < 260.0
            {
                sports_meshes.extend_from_slice(self.fernbank_raingame.static_prop_meshes());
                sports_meshes.extend(self.fernbank_raingame.build_dynamic_meshes());
            }
            self.renderer.set_fernbank_cooked_poses(
                crate::hyper_draw::FernbankCookedPoseSnapshot {
                    vehicle_archetype: self.fernbank_vehicles.archetype,
                    vehicle_pos: self.fernbank_vehicles.position,
                    vehicle_yaw_rad: self.fernbank_vehicles.yaw_rad,
                    vehicle_pitch_rad: self.fernbank_vehicles.pitch_rad,
                    vehicle_roll_rad: self.fernbank_vehicles.roll_rad,
                    vehicle_ride_height_m: self.fernbank_vehicles.archetype.spec().ride_height_m(),
                    snowboard_pos: self.fernbank_sports.xtricky.position,
                    snowboard_yaw_rad: self.fernbank_sports.xtricky.yaw_rad,
                    snowboard_pitch_rad: self.fernbank_sports.xtricky.pitch_rad,
                    snowboard_roll_rad: self.fernbank_sports.xtricky.edge_angle_rad,
                    skateboard_pos: self.fernbank_sports.skate3.board.position,
                    skateboard_yaw_rad: self.fernbank_sports.skate3.board.yaw_rad
                        + self.fernbank_sports.skate3.board.deck_spin_yaw_rad,
                    skateboard_pitch_rad: self.fernbank_sports.skate3.board.pitch_rad,
                    skateboard_roll_rad: self.fernbank_sports.skate3.board.roll_rad
                        + self.fernbank_sports.skate3.board.deck_flip_roll_rad,
                    water_surface_y: self.game.water.map_or(0.0, |(_, h, _)| h),
                },
            );
            self.renderer
                .set_fernbank_driving_occupied(self.fernbank_vehicles.occupied);
            self.renderer.update_fernbank_world_props(
                &self.fernbank_waterfall_mesh,
                self.fernbank_flood_pulse.surge_intensity(),
                &vehicle_data,
                &voyager_boxes,
                &sports_meshes,
                sec,
            );
            if let Some((zone_label, mode_pill, cam_override)) = fernbank_hud_ctx {
                self.renderer
                    .set_fernbank_hud_context(zone_label, mode_pill, cam_override);
            }
        } else {
            self.renderer.set_fernbank_driving_occupied(false);
            self.renderer.clear_fernbank_enemies();
            self.renderer.clear_fernbank_world_props();
            self.renderer.actor.set_fernbank_combat_pose(None);
            self.renderer
                .set_fernbank_micro_camera(0.0, bevy_math::Vec3::ZERO);
        }
        if let Some((deer, snap)) = hyper_demo_frame {
            self.renderer.set_hyper_demo_scene(d, &deer, Some(snap))?;
        } else {
            self.renderer.set_hyper_demo_scene(d, &[], None)?;
        }
        self.renderer.draw(d,q,t,game,self.zoom,world||scenic,show_pings,|ui|{
            let rect=ui.max_rect();
            let x=rect.min.x;
            let y=rect.min.y;
            let paint=ui.painter().clone();
            let font=|n|FontId::new(n,FontFamily::Name("Coast".into()));
            let cream=Color32::from_rgb(255,249,227);
            let muted=Color32::from_rgb(182,201,207);
            let amber=Color32::from_rgb(247,195,109);
            let dark=Color32::from_rgba_unmultiplied(8,16,25,232);
            let outline=|a:f32,b:f32,w:f32,h:f32|paint.rect_filled(Rect::from_min_size(pos2(x+a,y+b),vec2(w,h)),6.,dark);
            let label=|a:f32,b:f32,s:&str,n:f32,c:Color32|paint.text(pos2(x+a,y+b),Align2::LEFT_CENTER,s,font(n),c);
            match self.page{
                Page::Wayfarer=>if let Some(info)=game.play.wayfarer(){self.book.paint(ui,&info,self.selection)},
                Page::Vistas=>self.album.paint(ui),
                Page::Treasure=>self.chest.paint(ui),
                Page::Intro=>{
                    if scenic {widgets.title_screen(ui,sec);} else {widgets.startup(ui,sec);}
                    if let Some(version)=self.project.game_version(){
                        widgets.version(ui,version,false,scenic);
                    }
                }
                Page::Home=>{let place=if game.map==crate::hyper_survival_world::MAP_ID_CAVE_BLOCKOUT{"CAVE BLOCKOUT"}else{title_album.title()};
                    if scenic{widgets.title_menu(ui,self.selection,place);}else{widgets.menu(ui,self.selection);}
                    if let Some(version)=self.project.game_version(){widgets.version(ui,version,true,scenic);}
                    if self.config.wayfarer {wayfarer::badge(ui);} if has_walks {walks::badge(ui,self.selection==4);}
                    if self.config.profile==AssetProfile::Hyper{widgets.hero_badge(ui,&profile);}
                }
                Page::Walks=>{walks::paint(ui,&self.project,game,self.chart.as_ref(),self.selection,self.config.wayfarer);}
                Page::Play if scenic||self.config.wayfarer=>{widgets.choices(ui,self.selection,scenic,self.config.wayfarer);if self.config.wayfarer {wayfarer::solo(ui);}if self.config.profile==AssetProfile::Hyper{widgets.hero_badge(ui,&profile);}}
                Page::Play=>{widgets.switcher(ui,self.selection);if self.config.profile==AssetProfile::Hyper{widgets.hero_badge(ui,&profile);}}
                Page::Credits=>{widgets.credits(ui,sec);}
                Page::Game if let Some(s)=game.play.cinematic()=>{
                    if settings.show_hud {
                        let anchor=rect.right_bottom()-vec2(34.,38.);
                        let start=anchor-vec2(188.,0.);
                        let t=s.elapsed as f32 / s.duration as f32;
                        let hint=if s.skippable{"Enter    ·    Skip scene"}else{"Island flight"};
                        paint.text(anchor-vec2(0.,11.)+vec2(0.,1.),Align2::RIGHT_BOTTOM,hint,font(16.),Color32::from_black_alpha(190));
                        paint.text(anchor-vec2(0.,11.),Align2::RIGHT_BOTTOM,hint,font(16.),cream);
                        paint.line_segment([start,anchor],egui::Stroke::new(3.,Color32::from_black_alpha(154)));
                        paint.line_segment([start,start.lerp(anchor,t)],egui::Stroke::new(2.,amber));
                    }
                }
                Page::Game if game.play.narrative_open()=>{
                    if let Some(panel)=game.play.narrative_panel(){
                        let body=notices::instructions(panel.body,&self.keys.keyboard());
                        self.story.paint(ui,&panel.title,&body,&panel.options,panel.cursor,panel.remaining,panel.background);
                    }
                }
                Page::Game if let Some(wheel)=game.starwheel()=>{
                    crate::hyper_starwheel::draw(ui,wheel);
                }
                Page::Game if settings.show_hud=>{
                    widgets.play(ui,game,self.tour.is_some());
                    let bindings=self.keys.keyboard();
                    for prompt in game.play.information_prompts(){ notices::paint(ui,prompt,&bindings[13].1); }
                    if game.play.walking(){
                        if let Some(note)=game.play.guide_prompt(){notices::guide(ui,note,&bindings);}
                        if let Some(info)=game.play.wayfarer(){wayfarer::hud(ui,&info);}
                        let name=if game.jet{format!("Jetpack    {:.1} s",game.player.jetpack_seconds())}
                            else if let Some(t)=&self.tour{format!("{}     ·     {:.0}%", t.goal(walk_tick),100.*walk_tick as f32/t.tape.len() as f32)}
                            else if let Some(label)=self.passage.return_hint(game){label}
                            else{area_title(game,game.current)};
                        let title=name.chars().take(56).collect::<String>();
                        let font_size=if title.len()>39 {15.} else {18.};
                        outline(24.,24.,464.,74.);
                        label(42.,48.,&title,font_size,cream);
                        if let Some(gate)=game.transfer_target(){
                            label(42.,76.,&format!("E   Travel    /    {}",gate.label),15.,amber);
                        }else if game.color_target().is_some(){
                            label(42.,76.,&format!("{}   Change block color",bindings[13].1),15.,amber);
                        }else if game.play.near_treasure(){
                            let hint=if treasure_model.is_some() && local{"     R  Inspect animation"}else{""};
                            label(42.,76.,&format!("{}   Check chest{hint}",bindings[13].1),15.,amber);
                        }
                        else if game.starwheel_ready(){label(42.,76.,&format!("Shift+{}   Practice starwheel",bindings[13].1),15.,amber);}
                        else if let Some(prompt)=game.gate_prompt(){
                            let text=if prompt=="Raise tide gate"{format!("{}   {prompt}",bindings[13].1)}else{prompt.to_owned()};
                            label(42.,76.,&text,15.,amber);
                        }
                        else if let Some(prompt)=game.ride_prompt(){label(42.,76.,prompt,15.,amber);}
                        else if let Some(prompt)=game.zip_prompt(){
                            let action=if game.riding(){prompt.to_owned()}else{format!("{}   {prompt}",bindings[13].1)};
                            label(42.,76.,&action,15.,amber);
                        }
                        else if let Some((i,count))=game.play.focus_cycle(){label(42.,76.,&format!("Target {i}/{count}    Wheel or [ ]    Change       {}    Use",bindings[13].1),14.,amber);}
                        else if game.player.mode==Mode::Swimming {
                            let head=if self.tour.is_some(){"Take control    ·    "}else{""};
                            label(42.,76.,&format!("{head}Z  Rise     {}  Dive     {}  Sprint",bindings[4].1,bindings[8].1),14.,muted);
                        }
                        else if let Some(ground)=game.play.footing(game.player.position){
                            let layer=if ground.shallow {"Shallows"} else if ground.splash {"Wet"} else {"Dry"};
                            let material=match ground.surface{foreplay_player::hyper_play::StepSurface::Default=>"Path".to_owned(), v=>format!("{v:?}")};
                            label(42.,76.,&format!("{material}    /    {layer}       ·       Listen as you walk"),15.,amber);
                        }
                        else if game.ping_focus().is_some() && game.arrival().level==5650 {
                            label(42.,76.,"Z   Mark location       Hold Z   Choose a signal",14.,muted);
                        }
                        else if self.tour.is_some(){ label(42.,76.,"Guided walk     ·     Move to take control",14.,muted); }
                        else if in_room {label(42.,76.,"Enter   Chat       /   Commands       Tab   Menu",14.,muted);}
                        else { label(42.,76.,&format!("{}  Interact    {}  Pack    K  Craft    P  Stats    L  Quests    M  Map",bindings[13].1,bindings[14].1),13.,muted); }
                        if game.player.stamina<99.99 {
                            let extent=game.player.stamina.clamp(0.,100.)/100.;
                            let from=pos2(x+34.,y+94.);
                            let ink=if extent<0.22{amber}else{Color32::from_rgb(137,222,205)};
                            paint.line_segment([from,from+vec2(444.,0.)],egui::Stroke::new(2.5,dark));
                            paint.line_segment([from,from+vec2(444.*extent,0.)],egui::Stroke::new(2.5,ink));
                        }
                        if self.chart.as_ref().is_some_and(|chart|chart.routes)
                            && let Some(region)=game.region(){
                            let route=region.route.map(|route|format!(
                                "{}   ·   {:.0} m along route",
                                route.name,route.distance
                            ));
                            outline(rect.width()-339.,24.,315.,if route.is_some(){69.}else{42.});
                            label(rect.width()-322.,45.,region.name,16.,cream);
                            if let Some(route)=route {label(rect.width()-322.,72.,&route,13.,amber);}
                        }
                        if let Some(prep)=preparation {
                            let total=prep.ready+prep.queued+prep.failed;
                            outline(24.,112.,350.,131.);
                            label(42.,137.,"DEVICE PREPARATION",14.,amber);
                            label(42.,167.,&format!("{} / {} pipelines ready",prep.ready,total),20.,cream);
                            label(42.,197.,&format!("Foliage  {}     Outlines  {}     Scenes  {}",prep.flora,prep.outlines,prep.rooms),15.,muted);
                            let extra=if self.config.isolated {String::new()} else {format!("   ·   {:.1} ms",prep.millis)};
                            label(42.,221.,&format!("{} queued    {} failed{extra}",prep.queued,prep.failed),14.,muted);
                        }
                        paint.circle_stroke(rect.center(),3.4,egui::Stroke::new(1.2,cream));
                    }
                    if let Some(hud) = &hyper_demo_hud {
                        widgets.demo_hud(ui, hud);
                    }
                }
                Page::Chart=>{self.chart.as_mut().unwrap().paint(ui,game,self.selection,&pins);}
                Page::Destinations=>{
                    let first=(self.selection/10)*10;
                    let n=game.counts().starts.max(1);
                    outline(42.,38.,650.,636.);
                    label(74.,82.,"Arrival points",31.,cream);
                    label(74.,119.,"Developer travel   /   Authored PlayerStart positions",15.,amber);
                    for (idx,a) in game.arrivals.iter().take(n).enumerate().skip(first).take(10){
                        let fy=164.+(idx-first)as f32*44.;
                        let tint=if idx==self.selection {amber}else{cream};
                        if idx==self.selection {paint.rect_filled(Rect::from_min_size(pos2(60.,fy-19.),vec2(612.,38.)),4.,Color32::from_white_alpha(18));}
                        label(75.,fy,&format!("{:02}",idx+1),14.,muted);
                        label(115.,fy,&area_title(game,idx).chars().take(45).collect::<String>(),16.,tint);
                        label(574.,fy,&format!("{:.0} m",game.player.position.distance(a.position)),15.,muted);
                    }
                    label(74.,630.,&format!("{} / {}    Arrows   Select      Enter   Travel      Esc   Back",self.selection+1,n),15.,cream);
                }
                Page::Settings=>{widgets.settings(ui,self.section,self.selection,&settings);}
                Page::Load|Page::Save=>self.slots.paint(ui,self.selection,self.page==Page::Save),
                Page::Pause=>{
                    outline(42.,62.,565.,600.);
                    label(72.,130.,"Paused",39.,cream);
                    label(72.,191.,"Enter   Select      Esc   Return",16.,muted);
                    for (idx,item) in self.page.labels().iter().enumerate(){
                        let pos=282.+52.*idx as f32;
                        let tint=if idx==self.selection {amber}else{cream};
                        if idx==self.selection {label(72.,pos,"›",24.,amber);}
                        label(102.,pos,item,20.,tint);
                        if *item=="Character"{label(345.,pos,&format!("{profile}     F7"),17.,amber);}
                    }
                }
                _=>{}
            }
            if self.gestures.active(){self.gestures.paint(ui);}
            self.inspect.draw(ui,Some(widgets),settings.golden);
            if let Some((_,label))=notice{
                let at=rect.center_top()+vec2(0.,132.);
                let msg=label.chars().take(75).collect::<String>();
                paint.rect_filled(Rect::from_center_size(at,vec2(640.,40.)),6.,dark);
                paint.text(at,Align2::CENTER_CENTER,msg,font(16.),amber);
            }
            self.passage.panel(ui);
        })?;
        if let Some(preview) = self.renderer.save_preview.take()
            && let Err(error) = self.slots.finish_capture(d, q, preview)
        {
            self.tell(format!("Game saved without a preview     /     {error}"));
        }
        Ok(())
    }
}

fn area_title(game: &Campaign, i: usize) -> String {
    let a = &game.arrivals[i];
    if !a.title.starts_with("PlayerStart") {
        return a.title.clone();
    }
    let name = game
        .world
        .scene
        .nodes
        .get(&a.node)
        .and_then(|n| n.parent)
        .and_then(|id| game.world.scene.nodes.get(&id))
        .map_or("Station", |n| n.name.as_str());
    let mut out = String::new();
    let mut lower = false;
    for ch in name.trim_start_matches("LI_").chars() {
        if ch == '_' || (lower && ch.is_uppercase()) {
            out.push(' ');
        }
        if ch != '_' {
            out.push(ch);
        }
        lower = ch.is_lowercase();
    }
    out
}
fn write_gallery(
    view: &View,
    folder: &Path,
    startup: std::time::Duration,
    frames: Vec<serde_json::Value>,
    walked: Option<f32>,
) -> Result<(), String> {
    let mut stats = serde_json::json!({"schema":"foreplay.hyper_gallery/1","startup_ms":startup.as_secs_f64()*1e3,
        "counts":view.game.counts(),"frames":frames});
    if let Some(walked) = walked {
        stats["walked_m"] = serde_json::json!(walked);
    }
    std::fs::write(
        folder.join("results.json"),
        serde_json::to_vec_pretty(&stats).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}

pub(crate) fn gallery(options: Options, folder: &Path) -> Result<(), String> {
    if options.record_inputs && options.walk.is_none() {
        return Err("Choose a guided walk to record its inputs".into());
    }
    if folder.exists() {
        return Err(format!(
            "Choose a fresh local gallery folder   {}",
            folder.display()
        ));
    }
    std::fs::create_dir_all(folder).map_err(|e| e.to_string())?;
    let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
    crate::showcase_draw::report_adapter(&gpu);
    let d = gpu
        .device()
        .ok_or("A GPU is required for level presentation")?;
    let q = gpu.queue().ok_or("Missing graphics queue")?;
    let target = hyper_draw::target(d, 1280, 720);
    let init = Instant::now();
    let mut view = View::new(d, q, TextureFormat::Rgba8Unorm, options)?;
    view.slots.local = Some(folder.join("journeys"));
    if view.config.record_inputs {
        let tour = view.tour.as_ref().ok_or("Missing guided inputs")?;
        let arrival = view.game.arrival();
        let input = serde_json::json!({
            "schema":"foreplay.fernbank_reference_inputs/1",
            "profile":if view.config.wayfarer {"wayfarer"}else{"project"},
            "walk":format!("{:?}",tour.mode),
            "map":view.game.map,
            "arrival":arrival.level,
            "arrival_title":arrival.title,
            "ticks_per_second":120,
            "stops":tour.stages.iter().map(|(tick,name,_)|serde_json::json!({"tick":tick,"name":name})).collect::<Vec<_>>(),
            "commands":tour.tape,
        });
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(folder.join("reference-inputs.json"))
            .map_err(|e| e.to_string())?;
        serde_json::to_writer(file, &input).map_err(|e| e.to_string())?;
    }
    let startup = init.elapsed();
    let mut frames = vec![];
    let mut snap = |v: &mut View, title: &str| -> Result<(), String> {
        let start = Instant::now();
        v.paint(d, q, &target)?;
        // Gallery only. Measure through completion before readback and PNG encoding.
        d.poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())?;
        let paint_ms = start.elapsed().as_secs_f64() * 1e3;
        let digest = hyper_draw::capture(d, q, &target, &folder.join(format!("{title}.png")))?;
        let (visible, loaded, missing) = v.renderer.stats();
        let (people, residents) = v.renderer.people();
        let record = serde_json::json!({"frame":title,"pixel_hash":format!("{digest:016x}"),
            "visible":visible,"loaded":loaded,"missing":missing,"cover":v.renderer.vegetation(),"resident_draws":people,"residents":residents,"secondary":v.renderer.actor.is_secondary(),"golden":v.renderer.golden,"status":v.game.play.status(),"paint_through_gpu_ms":paint_ms,
            "time_including_png_ms":start.elapsed().as_secs_f64()*1e3,
            "position":v.game.player.position.to_array(),"tick":v.walk_tick(),"map":v.game.map,"scene_tick":v.game.tick,"instances":v.game.counts().instances,"digest":format!("{:016x}",v.game.digest())});
        println!("{record}");
        frames.push(record);
        Ok(())
    };
    use KeyCode::*;
    if view.config.wayfarer && view.tour.is_none() {
        wayfarer::gallery(&mut view, &mut snap)?;
        write_gallery(&view, folder, startup, frames, None)?;
        println!("Wayfarer sequence and isolation verified");
        return Ok(());
    }
    if view.page == Page::Vistas {
        let initial = view.game.digest();
        snap(&mut view, "island-views")?;
        view.input(F1, true)?;
        for n in 0..vistas::COUNT {
            if view.album.index != n {
                return Err("Scenic view did not change".into());
            }
            snap(&mut view, &format!("view-{n:02}"))?;
            view.input(ArrowRight, true)?;
        }
        view.input(F3, true)?;
        view.scroll(3.);
        view.cursor([600., 300.], [1280, 720]);
        view.click(true, true)?;
        view.cursor([655., 318.], [1280, 720]);
        view.click(true, false)?;
        snap(&mut view, "reframed")?;
        view.input(Home, true)?;
        snap(&mut view, "returned")?;
        view.input(Escape, true)?;
        if view.page != Page::Home || view.game.digest() != initial || view.album.index != 0 {
            return Err("Scenic view affected play".into());
        }
        return write_gallery(&view, folder, startup, frames, None);
    }
    if let Some(tour) = &view.tour {
        let stages = tour.stages.clone();
        for (tick, name, digest) in stages {
            while view.walk_tick() < tick {
                let old = view.walk_tick();
                view.simulate(1. / 120.)?;
                if view.walk_tick() != old + 1 {
                    return Err(format!("No progress while approaching {name}"));
                }
            }
            if view.game.digest() != digest {
                return Err(format!("Changed game state at {name}"));
            }
            if view.config.walk == Some(Walk::Appearance)
                && matches!(name.as_str(), "primary" | "secondary" | "reset")
            {
                if view.renderer.actor.is_secondary() != (name == "secondary")
                    || view.prefs.live.secondary
                {
                    return Err(format!("Appearance pad failed at {name}"));
                }
            }
            if view.config.walk == Some(Walk::Shortcuts) && name == "redberry" {
                view.input(KeyR, true)?;
                if !view.inspect.active() {
                    return Err("No mounted item to inspect".into());
                }
                snap(&mut view, "object-card")?;
                view.input(ArrowRight, true)?;
                view.input(Equal, true)?;
                snap(&mut view, "berry-turned")?;
                view.input(Home, true)?;
                snap(&mut view, "berry-reset")?;
                view.input(Escape, true)?;
                if view.inspect.active() || view.tour.is_none() || view.game.digest() != digest {
                    return Err("Inspection changed the held item".into());
                }
            }
            if view.config.walk == Some(Walk::Loading) && name == "end" {
                loading::gallery(&mut view, &mut snap)?;
            }
            snap(&mut view, &name)?;
            if view.config.walk == Some(Walk::Precache) {
                let p = view.renderer.preparation();
                if p.queued != 0
                    || p.failed != 0
                    || p.ready != p.flora + p.outlines + p.rooms
                    || p.rooms == 0
                    || p.outlines == 0
                    || view.prefs.live.options.golden && p.flora == 0
                {
                    return Err(format!("Incomplete device preparation at {name} {p:?}"));
                }
            }
            if view.config.walk == Some(Walk::Pack) && name == "pack-take" {
                view.widgets.verify_pack_hits()?;
            }
            if matches!(
                (view.config.walk, name.as_str()),
                (Some(Walk::Workshop), "smelt")
                    | (Some(Walk::Foundry), "pour")
                    | (Some(Walk::Pantry), "cooking")
            ) {
                if view.game.hearths().count() != 1 || view.game.focused_hearth().is_none() {
                    return Err("Missing lit station".into());
                }
                view.input(F1, true)?;
                snap(&mut view, "fuel-flame")?;
                view.input(F1, true)?;
            }
            if view.config.walk == Some(Walk::Replication) {
                let hold = match name.as_str() {
                    "replica-montage" => Some(("gesture-one", 87)),
                    "replica-animation" => Some(("gesture-two", 94)),
                    "cube-on" => Some(("carried-cube", 61)),
                    _ => None,
                };
                if let Some((label, ticks)) = hold {
                    for _ in 0..ticks {
                        view.simulate(1. / 120.)?;
                    }
                    snap(&mut view, label)?;
                    if view.game.replica().spawned() != (label == "carried-cube") {
                        return Err("Actor socket state did not follow trigger".into());
                    }
                }
            }
            if view.config.walk == Some(Walk::Outline) {
                use bevy_math::Vec3;
                let (label, focus, offset, fov) = match name.as_str() {
                    "through-wall" | "screened" => {
                        let focus = view
                            .game
                            .outline_controls()
                            .nth(1)
                            .ok_or("Missing outline target")?
                            .1;
                        (
                            if name == "through-wall" {
                                "wall-lit"
                            } else {
                                "wall-hidden"
                            },
                            focus,
                            Vec3::new(6., 1.4, -1.74),
                            78.,
                        )
                    }
                    "symbols" => {
                        let a = view
                            .game
                            .outline_sprites()
                            .next()
                            .ok_or("Missing gallery")?
                            .0;
                        (
                            "gallery-sprites",
                            a.w_axis.truncate(),
                            a.y_axis.truncate().normalize() * 4.,
                            74.,
                        )
                    }
                    _ => ("", Vec3::ZERO, Vec3::ZERO, 0.),
                };
                if !label.is_empty() {
                    view.cut = Some(hyper_draw::Lens {
                        eye: focus + offset,
                        focus,
                        fov,
                        hour: 14.,
                        time: 4.,
                    });
                    snap(&mut view, label)?;
                    view.cut = None;
                }
            }
            if view.config.walk == Some(Walk::Survey) && name == "moving-pack" {
                view.input(KeyM, true)?;
                if view.page != Page::Chart {
                    return Err("Missing survey chart".into());
                }
                view.input(KeyL, true)?;
                snap(&mut view, "moving-chart")?;
                view.input(Escape, true)?;
                if view.game.digest() != digest || view.tour.is_none() {
                    return Err("Survey chart changed a walk".into());
                }
            }
            if view.config.walk == Some(Walk::Markers)
                && matches!(name.as_str(), "mark" | "pair" | "clear" | "done")
            {
                let count = match name.as_str() {
                    "pair" => 2,
                    "done" => 0,
                    _ => 1,
                };
                if view.game.play.quest_markers().count() != count {
                    return Err("Incorrect live markers".into());
                }
                view.input(KeyM, true)?;
                if view.page != Page::Chart {
                    return Err("Missing waypoint map".into());
                }
                view.input(KeyL, true)?;
                snap(&mut view, &format!("{name}-map"))?;
                view.input(Escape, true)?;
                if view.game.digest() != digest || view.tour.is_none() {
                    return Err("Marker map changed a walk".into());
                }
            }
            if view.config.walk == Some(Walk::Landmarks)
                && matches!(name.as_str(), "unknown" | "point-three")
            {
                let named = view
                    .game
                    .play
                    .discovered_places()
                    .filter(|x| x.label.is_some())
                    .count();
                if named != if name == "unknown" { 0 } else { 3 } {
                    return Err("Invalid map discovery".into());
                }
                view.input(KeyM, true)?;
                if view.page != Page::Chart {
                    return Err("Landmarks have no map".into());
                }
                view.input(KeyL, true)?;
                snap(
                    &mut view,
                    if named == 0 {
                        "mystery-map"
                    } else {
                        "places-map"
                    },
                )?;
                view.input(Escape, true)?;
                if view.game.digest() != digest || view.tour.is_none() {
                    return Err("Viewing map changed a walk".into());
                }
            }
            if view.config.walk == Some(Walk::Guides) && name == "sealed" {
                view.input(KeyR, true)?;
                if view.page != Page::Treasure {
                    return Err("No chest animation preview".into());
                }
                snap(&mut view, "preview-closed")?;
                view.input(F1, true)?;
                snap(&mut view, "pose-first")?;
                view.input(F1, true)?;
                view.input(Space, true)?;
                for _ in 0..54 {
                    view.simulate(1. / 30.)?;
                }
                view.input(Space, true)?;
                if (view.chest.seconds() - 1.8).abs() > 0.001 {
                    return Err("Chest preview clock".into());
                }
                snap(&mut view, "preview-motion")?;
                view.input(End, true)?;
                snap(&mut view, "preview-open")?;
                view.input(F1, true)?;
                snap(&mut view, "pose-last")?;
                view.input(Home, true)?;
                snap(&mut view, "pose-rewind")?;
                view.input(Home, true)?;
                view.input(Escape, true)?;
                if view.page != Page::Game
                    || view.game.digest() != digest
                    || view.game.tick != tick
                    || view.tour.is_none()
                    || !view.game.play.near_treasure()
                {
                    return Err("Preview changed chest state or campaign".into());
                }
                snap(&mut view, "preview-return")?;
            }
            if name == "planks" {
                view.input(KeyR, true)?;
                if !view.inspect.active() {
                    return Err("Could not inspect earned planks".into());
                }
                snap(&mut view, "inspect")?;
                view.input(ArrowRight, true)?;
                view.scroll(1.);
                view.simulate(0.1)?;
                snap(&mut view, "inspect-rotated")?;
                view.input(Home, true)?;
                snap(&mut view, "inspect-reset")?;
                view.input(Escape, true)?;
                if view.inspect.active() || view.game.tick != tick || view.game.digest() != digest {
                    return Err("Inspection changed the inventory or quest timer".into());
                }
            }
        }
        if view.tour.is_some() {
            return Err("Walk did not hand back control".into());
        }
        write_gallery(&view, folder, startup, frames, None)?;
        if view.config.walk == Some(Walk::Portals) {
            view.verify_live_gates()?;
        }
        println!("Walked and replayed all checkpoints");
        return Ok(());
    }
    if view.page == Page::Intro {
        snap(&mut view, "intro")?;
        view.input(Enter, true)?;
        view.input(ArrowDown, true)?;
        view.input(Enter, true)?;
        for name in ["gameplay", "video", "audio", "keyboard", "controls"] {
            if view.page != Page::Settings {
                return Err("Settings menu missing".into());
            }
            snap(&mut view, name)?;
            view.input(Tab, true)?;
        }
        view.input(Escape, true)?;
        view.input(F2, true)?;
        if view.page != Page::Walks {
            return Err("Guided walks missing".into());
        }
        snap(&mut view, "walks")?;
        view.input(Tab, true)?;
        if view.selection == 0 {
            return Err("Walk pages did not advance".into());
        }
        view.input(PageUp, true)?;
        if view.selection != 0 {
            return Err("Walk pages did not return".into());
        }
        view.input(ArrowUp, true)?;
        if view.selection + 1 != walks::COUNT {
            return Err("Walk selection did not wrap".into());
        }
        snap(&mut view, "walks-last")?;
        view.test_standalone_walk()?;
        view.input(ArrowDown, true)?;
        view.input(Enter, true)?;
        if view.page != Page::Game || view.tour.is_none() {
            return Err("Menu walk did not start".into());
        }
        for _ in 0..60 {
            view.simulate(1. / 120.)?;
        }
        snap(&mut view, "walk-start")?;
        view.input(KeyW, true)?;
        view.simulate(1. / 120.)?;
        view.input(KeyW, false)?;
        if view.tour.is_some() {
            return Err("Menu walk ignored movement".into());
        }
        view.input(Tab, true)?;
        view.input(ArrowUp, true)?;
        view.input(Enter, true)?;
        if view.page != Page::Home {
            return Err("Walk failed to return to Home".into());
        }
        view.notice = None;
        for title in ["home", "play"] {
            snap(&mut view, title)?;
            view.input(Enter, true)?;
            view.input(Enter, false)?;
        }
    }
    if view.page != Page::Game {
        return Err("Menu did not launch a new game".into());
    }
    snap(&mut view, "arrival")?;
    if view.config.level == "menu"
        && view.config.time == "showcase"
        && view.config.weather.is_none()
    {
        let state = view.game.digest();
        let initial = view.prefs.live.options.golden;
        for label in ["style-switched", "style-restored"] {
            view.input(F6, true)?;
            view.input(F6, false)?;
            view.notice = None;
            snap(&mut view, label)?;
            if view.renderer.golden != (initial == (label == "style-restored"))
                || view.game.digest() != state
            {
                return Err(format!(
                    "World style switch did not preserve state at {label}"
                ));
            }
        }
        view.input(F1, true)?;
        for name in view.renderer.sky.names() {
            view.renderer.sky.configure("showcase", Some(&name))?;
            snap(&mut view, &format!("sky-{}", name.to_ascii_lowercase()))?;
        }
        view.renderer.sky.configure("showcase", None)?;
        for name in ["sunset", "moon", "dawn", "noon", "clock", "showcase"] {
            view.input(F3, true)?;
            view.notice = None;
            snap(&mut view, name)?;
        }
        view.input(F4, true)?;
        view.renderer.sky.configure("showcase", None)?;
        view.input(F1, true)?;
        view.notice = None;
        if view.game.digest() != state {
            return Err("Weather modified the player".into());
        }
    }
    let at = view.game.player.position;
    view.input(KeyW, true)?;
    for _ in 0..100 {
        view.simulate(1. / 120.)?;
    }
    view.input(KeyW, false)?;
    snap(&mut view, "walk")?;
    view.input(F7, true)?;
    if !view.renderer.actor.is_secondary() {
        return Err("Character switch failed".into());
    }
    snap(&mut view, "secondary")?;
    view.input(F7, true)?;
    view.notice = None;
    let saved = view.game.digest();
    let tap = |v: &mut View, k: KeyCode| -> Result<(), String> {
        v.input(k, true)?;
        v.input(k, false)
    };
    view.input(KeyT, true)?;
    tap(&mut view, KeyD)?;
    if !view.gestures.active() {
        return Err("Gesture wheel unavailable".into());
    }
    snap(&mut view, "gestures")?;
    tap(&mut view, Escape)?;
    view.input(KeyT, false)?;
    tap(&mut view, Tab)?;
    tap(&mut view, ArrowDown)?;
    tap(&mut view, ArrowDown)?;
    tap(&mut view, Enter)?;
    if view.page != Page::Save || view.selection != 1 {
        return Err("Missing manual save slots".into());
    }
    tap(&mut view, Enter)?;
    if view.page != Page::Pause {
        return Err("Manual save failed".into());
    }
    view.paint(d, q, &target)?;
    tap(&mut view, Escape)?;
    view.simulate(2. / 120.)?;
    let quick = view.game.digest();
    tap(&mut view, F5)?;
    view.paint(d, q, &target)?;
    view.notice = None;
    tap(&mut view, Tab)?;
    for _ in 0..3 {
        tap(&mut view, ArrowDown)?;
    }
    tap(&mut view, Enter)?;
    if view.page != Page::Load {
        return Err("Load selection unavailable".into());
    }
    if !(view.slots.has_preview(0) && view.slots.has_preview(1)) {
        return Err("Save previews did not survive reopening the load screen".into());
    }
    snap(&mut view, "load")?;
    view.selection = 1;
    tap(&mut view, Enter)?;
    if view.page != Page::Game || view.game.digest() != saved {
        return Err("Manual save diverged".into());
    }
    tap(&mut view, F9)?;
    if view.game.digest() != quick {
        return Err("Quick save diverged".into());
    }
    view.notice = None;
    let walked = at.distance(view.game.player.position);
    for (code, name) in [
        (KeyI, "inventory"),
        (KeyK, "craft"),
        (KeyL, "quests"),
        (KeyG, "build"),
        (KeyP, "attributes"),
    ] {
        view.input(code, true)?;
        view.input(code, false)?;
        view.simulate(1. / 120.)?;
        if view.game.play.rows().is_empty() {
            return Err(format!("No {name} panel"));
        }
        snap(&mut view, name)?;
        view.input(Backspace, true)?;
        view.input(Backspace, false)?;
        view.simulate(1. / 120.)?;
    }
    if view.game.map == view.project.showcase {
        if view.config.arrival.is_none() {
            view.input(KeyW, true)?;
            for _ in 0..106 {
                view.simulate(1. / 120.)?;
            }
            view.input(KeyW, false)?;
            view.input(KeyF, true)?;
            view.input(KeyF, false)?;
            view.simulate(1. / 120.)?;
            for i in 1..=3 {
                if view
                    .game
                    .play
                    .narrative_panel()
                    .is_none_or(|q| q.background.is_none())
                {
                    return Err(format!(
                        "Introduction page {i} missing at {:?}",
                        view.game.player.position
                    ));
                }
                snap(&mut view, &format!("passage-{i}"))?;
                view.input(Enter, true)?;
                view.input(Enter, false)?;
                view.simulate(1. / 120.)?;
            }
            if view.game.play.narrative_actor().is_some() {
                return Err("Intro has not finished".into());
            }
        }
        view.input(KeyM, true)?;
        snap(&mut view, "map")?;
        view.scroll(3.);
        view.input(ArrowDown, true)?;
        snap(&mut view, "zoom")?;
        let point = view.game.atlas.as_ref().unwrap().items[view.selection].arrival;
        view.input(Enter, true)?;
        if view.page != Page::Game || view.game.current != point {
            return Err("World map destination mismatch".into());
        }
        snap(&mut view, "destination")?;
        view.notice = None;
        for (id, title) in [
            (1866, "items"),
            (1867, "workshop"),
            (5699, "treaty"),
            (1873, "vendor"),
            (5434, "locomotion"),
        ] {
            if let Some(i) = view.game.go_to(&id.to_string()) {
                view.game.step(Command {
                    arrival: Some(i),
                    ..Default::default()
                })?;
                snap(&mut view, title)?;
            }
        }
    }
    write_gallery(&view, folder, startup, frames, Some(walked))?;
    if walked < 0.05 {
        return Err("Arrival movement was blocked".into());
    }
    println!("Verified level, movement and menus in {}", folder.display());
    Ok(())
}

#[cfg(test)]
mod asset_profile_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn make_stub_mount(label: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "foreplay_cli_parse_{label}_{}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let native = dir.join("motion/native");
        std::fs::create_dir_all(&native).unwrap();
        std::fs::write(native.join("manifest.json"), b"{}").unwrap();
        dir
    }

    #[test]
    fn cli_parse_distinguishes_fernbank_and_hyper() {
        let mount = make_stub_mount("profiles");
        let overrides = mount.join("fernbank_overrides");
        std::fs::create_dir_all(&overrides).unwrap();
        std::fs::write(
            overrides.join("fernbank_overrides.json"),
            serde_json::to_vec(&serde_json::json!({
                "bodies": {
                    "2855": {
                        "fpa": "2855.fpa",
                        "json": "2855.json"
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(overrides.join("2855.fpa"), b"FPSKIN01").unwrap();
        std::fs::write(overrides.join("2855.json"), b"{}").unwrap();

        let mount_str = mount.to_string_lossy().into_owned();
        let overrides_str = overrides.to_string_lossy().into_owned();

        // --hyper parses as AssetProfile::Hyper with level and empty overrides.
        let hyper_opts = Options::parse(&[
            "foreplay-player".into(),
            "--hyper".into(),
            "showcase".into(),
            "--mount".into(),
            mount_str.clone(),
        ])
        .expect("parse --hyper");
        assert_eq!(hyper_opts.profile, AssetProfile::Hyper);
        assert_eq!(hyper_opts.level, "showcase");
        assert_eq!(hyper_opts.overrides, AssetResolver::hyper());
        assert_eq!(hyper_opts.instinct, None);
        assert_eq!(hyper_opts.profile.window_title(), "Hyper  •  Foreplay");

        // --fernbank parses as AssetProfile::Fernbank with level and overrides.
        let fernbank_opts = Options::parse(&[
            "foreplay-player".into(),
            "--fernbank".into(),
            "showcase".into(),
            "--mount".into(),
            mount_str.clone(),
            "--fernbank-overrides".into(),
            overrides_str.clone(),
        ])
        .expect("parse --fernbank");
        assert_eq!(fernbank_opts.profile, AssetProfile::Fernbank);
        assert_eq!(fernbank_opts.level, "showcase");
        assert_eq!(
            fernbank_opts.profile.window_title(),
            "Fernbank  •  Foreplay"
        );
        assert!(
            fernbank_opts
                .overrides
                .manifest()
                .bodies
                .contains_key("2855")
        );

        // --instinct flags wire through Options::parse; bad blend fails early.
        let instinct_opts = Options::parse(&[
            "foreplay-player".into(),
            "--hyper".into(),
            "--mount".into(),
            mount_str.clone(),
            "--instinct".into(),
            "model.fpinst10_f16".into(),
            "--instinct-blend".into(),
            "0.5".into(),
        ])
        .expect("parse --hyper --instinct");
        assert_eq!(
            instinct_opts.instinct.as_ref().map(|c| c.blend),
            Some(0.5)
        );
        assert!(
            Options::parse(&[
                "foreplay-player".into(),
                "--hyper".into(),
                "--mount".into(),
                mount_str.clone(),
                "--instinct".into(),
                "model.fpinst10_f16".into(),
                "--instinct-blend".into(),
                "NaN".into(),
            ])
            .is_err()
        );

        // Passing both --hyper and --fernbank is rejected.
        assert!(
            Options::parse(&[
                "foreplay-player".into(),
                "--hyper".into(),
                "--fernbank".into(),
                "--mount".into(),
                mount_str.clone(),
            ])
            .is_err()
        );

        // Passing --fernbank-overrides with --hyper is rejected.
        assert!(
            Options::parse(&[
                "foreplay-player".into(),
                "--hyper".into(),
                "--mount".into(),
                mount_str,
                "--fernbank-overrides".into(),
                overrides_str,
            ])
            .is_err()
        );

        let _ = std::fs::remove_dir_all(&mount);
    }

    #[test]
    fn fernbank_auto_discovers_default_port_mount_while_hyper_ignores_it() {
        let mount = make_stub_mount("autodiscover");
        let mount_str = mount.to_string_lossy().into_owned();
        let expected_mount =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/fernbank");

        // --hyper must NEVER pick up port_mounts/fernbank even when it exists on disk.
        let hyper_opts = Options::parse(&[
            "foreplay-player".into(),
            "--hyper".into(),
            "--mount".into(),
            mount_str.clone(),
        ])
        .expect("parse --hyper");
        assert_eq!(hyper_opts.profile, AssetProfile::Hyper);
        assert_eq!(hyper_opts.overrides, AssetResolver::hyper());
        assert!(hyper_opts.overrides.override_root().is_none());

        // --fernbank without --fernbank-overrides auto-discovers port_mounts/fernbank when present.
        if expected_mount
            .join(foreplay_player::asset_profile::OVERRIDE_MANIFEST_FILE)
            .is_file()
        {
            let fernbank_opts = Options::parse(&[
                "foreplay-player".into(),
                "--fernbank".into(),
                "--mount".into(),
                mount_str,
            ])
            .expect("parse --fernbank with auto-discovered overrides");
            assert_eq!(fernbank_opts.profile, AssetProfile::Fernbank);
            assert_eq!(
                fernbank_opts.overrides.override_root(),
                Some(expected_mount.canonicalize().unwrap().as_path())
            );
            for body_id in ["2855", "2856", "2857", "2858"] {
                assert!(
                    fernbank_opts
                        .overrides
                        .manifest()
                        .bodies
                        .contains_key(body_id),
                    "auto-discovered manifest missing body {body_id}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&mount);
    }
}

#[cfg(test)]
mod camera_control_tests {
    use super::*;

    fn open_showcase_view_with_flag(mode_flag: &str) -> Option<Box<View>> {
        let archive = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        if !archive.join("motion/native/manifest.json").is_file() {
            return None;
        }
        let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
        let d = gpu.device()?;
        let q = gpu.queue()?;
        let mut opts = Options::parse(&[
            "foreplay-player".into(),
            mode_flag.into(),
            "showcase".into(),
            "--mount".into(),
            archive.to_string_lossy().into_owned(),
            "--mute".into(),
        ])
        .expect("parse showcase options");
        opts.isolated = true;
        let view = Box::new(
            View::new(d, q, TextureFormat::Rgba8Unorm, opts).expect("create showcase View"),
        );
        Some(view)
    }

    fn open_showcase_view() -> Option<Box<View>> {
        open_showcase_view_with_flag("--hyper")
    }

    #[test]
    fn arrow_up_and_down_pitch_camera_in_gameplay_and_release_cleanly() {
        let Some(mut view) = open_showcase_view() else {
            return;
        };
        assert_eq!(view.page, Page::Game);
        assert!(view.game.play.walking());

        let p0 = view.game.player.pitch;

        // Hold ArrowUp -> pitch increases smoothly.
        view.keyboard(KeyCode::ArrowUp, true, false, None)
            .expect("ArrowUp down");
        for _ in 0..10 {
            view.simulate(1. / 120.).expect("step ArrowUp");
        }
        let p_up = view.game.player.pitch;
        assert!(
            p_up > p0 + 0.05,
            "ArrowUp should pitch camera up: before={p0}, after={p_up}"
        );

        // Release ArrowUp -> pitch holds steady (no stuck key).
        view.keyboard(KeyCode::ArrowUp, false, false, None)
            .expect("ArrowUp up");
        for _ in 0..5 {
            view.simulate(1. / 120.)
                .expect("step after ArrowUp release");
        }
        let p_after_up = view.game.player.pitch;
        assert!(
            (p_after_up - p_up).abs() < 1e-5,
            "ArrowUp should release cleanly: held={p_up}, after_release={p_after_up}"
        );

        // Hold ArrowDown -> pitch decreases smoothly.
        view.keyboard(KeyCode::ArrowDown, true, false, None)
            .expect("ArrowDown down");
        for _ in 0..20 {
            view.simulate(1. / 120.).expect("step ArrowDown");
        }
        let p_down = view.game.player.pitch;
        assert!(
            p_down < p_up - 0.1,
            "ArrowDown should pitch camera down: before={p_up}, after={p_down}"
        );

        // Release ArrowDown -> pitch holds steady (no stuck key).
        view.keyboard(KeyCode::ArrowDown, false, false, None)
            .expect("ArrowDown up");
        for _ in 0..5 {
            view.simulate(1. / 120.)
                .expect("step after ArrowDown release");
        }
        let p_after_down = view.game.player.pitch;
        assert!(
            (p_after_down - p_down).abs() < 1e-5,
            "ArrowDown should release cleanly: held={p_down}, after_release={p_after_down}"
        );

        // Key-repeat recovery after keys.clear() re-engages pitch cleanly and releases.
        view.keys.clear();
        view.keyboard(KeyCode::ArrowUp, true, true, None)
            .expect("ArrowUp repeat");
        for _ in 0..5 {
            view.simulate(1. / 120.).expect("step ArrowUp repeat");
        }
        assert!(
            view.game.player.pitch > p_after_down + 0.02,
            "ArrowUp repeat should recover after keys.clear()"
        );
        let p_repeat = view.game.player.pitch;
        view.keyboard(KeyCode::ArrowUp, false, false, None)
            .expect("ArrowUp release after repeat");
        for _ in 0..5 {
            view.simulate(1. / 120.).expect("step after repeat release");
        }
        assert!((view.game.player.pitch - p_repeat).abs() < 1e-5);
    }

    #[test]
    fn free_mouse_look_captures_in_gameplay_and_releases_on_menu_or_focus_loss() {
        let Some(mut view) = open_showcase_view() else {
            return;
        };
        assert_eq!(view.page, Page::Game);
        assert!(view.game.play.walking());
        assert!(!view.wants_cursor_capture());

        // Motion before capture is ignored.
        let yaw_idle = view.game.player.yaw;
        let pitch_idle = view.game.player.pitch;
        view.mouse_motion([40.0, -30.0]);
        view.simulate(1. / 120.).expect("step uncaptured");
        assert!((view.game.player.yaw - yaw_idle).abs() < 1e-5);
        assert!((view.game.player.pitch - pitch_idle).abs() < 1e-5);

        // Left-click into 3D viewport engages free mouse-look.
        view.click(false, true).expect("left click down");
        view.click(false, false).expect("left click up");
        assert!(view.wants_cursor_capture());

        // Raw mouse motion drives yaw and pitch directly.
        let yaw0 = view.game.player.yaw;
        let pitch0 = view.game.player.pitch;
        view.mouse_motion([45.0, -35.0]);
        view.simulate(1. / 120.).expect("step captured look");
        assert!(
            view.game.player.yaw > yaw0,
            "positive dx should yaw right: before={yaw0}, after={}",
            view.game.player.yaw
        );
        assert!(
            view.game.player.pitch > pitch0,
            "negative dy should pitch up: before={pitch0}, after={}",
            view.game.player.pitch
        );

        // Tab opens Pause menu and releases cursor capture.
        view.keyboard(KeyCode::Tab, true, false, None)
            .expect("Tab pause");
        view.keyboard(KeyCode::Tab, false, false, None)
            .expect("Tab release");
        assert_eq!(view.page, Page::Pause);
        assert!(!view.wants_cursor_capture());

        // Escape returns to Game without silently re-capturing.
        view.keyboard(KeyCode::Escape, true, false, None)
            .expect("Escape resume");
        view.keyboard(KeyCode::Escape, false, false, None)
            .expect("Escape release");
        assert_eq!(view.page, Page::Game);
        assert!(!view.wants_cursor_capture());

        // Re-capture, then open Inventory (KeyI) -> auto-releases capture.
        view.click(false, true).expect("re-capture down");
        view.click(false, false).expect("re-capture up");
        assert!(view.wants_cursor_capture());
        view.keyboard(KeyCode::KeyI, true, false, None)
            .expect("Inventory open");
        view.keyboard(KeyCode::KeyI, false, false, None)
            .expect("Inventory key up");
        view.simulate(1. / 120.).expect("step inventory open");
        assert!(!view.game.play.walking());
        assert!(!view.wants_cursor_capture());

        // Close Inventory (Backspace) and re-capture, then test focus_lost().
        view.keyboard(KeyCode::Backspace, true, false, None)
            .expect("Inventory close");
        view.keyboard(KeyCode::Backspace, false, false, None)
            .expect("Backspace up");
        view.simulate(1. / 120.).expect("step inventory close");
        assert!(view.game.play.walking());
        view.click(false, true)
            .expect("re-capture before focus_lost");
        view.click(false, false).expect("re-capture up");
        assert!(view.wants_cursor_capture());

        view.focus_lost();
        assert!(!view.wants_cursor_capture());

        // Right-drag fallback still works when mouse-look is not captured.
        if view.page != Page::Game {
            view.switch(Page::Game);
        }
        assert!(!view.wants_cursor_capture());
        let yaw_drag = view.game.player.yaw;
        let pitch_drag = view.game.player.pitch;
        view.cursor([400.0, 300.0], [1280, 720]);
        view.click(true, true).expect("right drag start");
        view.cursor([450.0, 270.0], [1280, 720]);
        view.click(true, false).expect("right drag end");
        view.simulate(1. / 120.).expect("step right drag");
        assert!(view.game.player.yaw > yaw_drag);
        assert!(view.game.player.pitch > pitch_drag);
    }

    #[test]
    fn key_v_toggles_first_person_perspective_anywhere_in_gameplay() {
        let Some(mut view) = open_showcase_view() else {
            return;
        };
        assert_eq!(view.page, Page::Game);
        assert!(view.game.play.walking());
        assert!(!view.game.player.first_person);

        // KeyV toggles directly into first-person with HUD toast and does not double-toggle on step.
        view.keyboard(KeyCode::KeyV, true, false, None)
            .expect("KeyV down");
        view.keyboard(KeyCode::KeyV, false, false, None)
            .expect("KeyV up");
        assert!(view.game.player.first_person);
        assert_eq!(
            view.notice.as_ref().map(|(_, msg)| msg.as_str()),
            Some("Camera    /    First-Person (Wide-Angle)")
        );
        for _ in 0..5 {
            view.simulate(1. / 120.).expect("step in first-person");
        }
        assert!(
            view.game.player.first_person,
            "KeyV must not double-toggle back to third-person on subsequent ticks"
        );

        // Second KeyV press toggles back to third-person cleanly.
        view.keyboard(KeyCode::KeyV, true, false, None)
            .expect("KeyV second down");
        view.keyboard(KeyCode::KeyV, false, false, None)
            .expect("KeyV second up");
        assert!(!view.game.player.first_person);
        assert_eq!(
            view.notice.as_ref().map(|(_, msg)| msg.as_str()),
            Some("Camera    /    Third-Person")
        );
        for _ in 0..5 {
            view.simulate(1. / 120.).expect("step in third-person");
        }
        assert!(!view.game.player.first_person);

        // Under Track H (--hyper), KeyB must NOT hijack shoulder side (keeps Hyper rear camera).
        let hyper_side = view.game.side;
        view.keyboard(KeyCode::KeyB, true, false, None)
            .expect("KeyB down in Hyper");
        view.keyboard(KeyCode::KeyB, false, false, None)
            .expect("KeyB up in Hyper");
        assert_eq!(view.game.side, hyper_side);

        // Under Fernbank, KeyB toggles shoulder side with a clean HUD toast.
        let Some(mut fernbank) = open_showcase_view_with_flag("--fernbank") else {
            return;
        };
        assert_eq!(fernbank.config.profile, AssetProfile::Fernbank);
        assert!(fernbank.game.side > 0.0);
        fernbank
            .keyboard(KeyCode::KeyB, true, false, None)
            .expect("KeyB down in Fernbank");
        fernbank
            .keyboard(KeyCode::KeyB, false, false, None)
            .expect("KeyB up in Fernbank");
        assert!(fernbank.game.side < 0.0);
        assert_eq!(
            fernbank.notice.as_ref().map(|(_, msg)| msg.as_str()),
            Some("Shoulder    /    Left")
        );
        fernbank
            .keyboard(KeyCode::KeyB, true, false, None)
            .expect("KeyB second down in Fernbank");
        fernbank
            .keyboard(KeyCode::KeyB, false, false, None)
            .expect("KeyB second up in Fernbank");
        assert!(fernbank.game.side > 0.0);
        assert_eq!(
            fernbank.notice.as_ref().map(|(_, msg)| msg.as_str()),
            Some("Shoulder    /    Right")
        );
    }

    #[test]
    fn f11_writes_redacted_playtest_bug_dump_json() {
        // 1. Direct deterministic helper verification (redaction + exact FNV-1a digest).
        let temp_dir =
            std::env::temp_dir().join(format!("foreplay-bugdump-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_dir);
        let synthetic_mount = PathBuf::from(
            "/Users/playtester/Projects/fp-engine/port_mounts/port-archives/hyper-gamedev-suite",
        );
        let input = PlaytestBugDumpInput {
            profile: "fernbank",
            scene: "showcase",
            sim_tick: 420,
            game_digest: 0x0123_4567_89ab_cdef,
            player_pos: [12.5, 1.75, -8.25],
            first_person: true,
            golden_style: false,
            recent_inputs_count: 7,
            mount_path: &synthetic_mount,
        };
        let out_path =
            write_playtest_bug_dump(&temp_dir, &input).expect("write deterministic bug dump");
        let raw = std::fs::read_to_string(&out_path).expect("read bug dump json");
        assert!(
            !raw.contains("/Users/"),
            "bug dump leaked raw /Users/ path: {raw}"
        );
        assert!(
            !raw.contains("/home/"),
            "bug dump leaked raw /home/ path: {raw}"
        );

        let parsed: serde_json::Value =
            serde_json::from_str(&raw).expect("bug dump must be valid JSON");
        let expected_redacted =
            "<HOME>/Projects/fp-engine/port_mounts/port-archives/hyper-gamedev-suite";
        let expected_digest = format!(
            "{:016x}",
            fnv1a_64(&canonical_bug_dump_bytes(&input, expected_redacted))
        );
        assert_eq!(
            out_path.file_name().and_then(|n| n.to_str()),
            Some(format!("bugdump_fernbank_t420_{expected_digest}.json").as_str())
        );
        assert_eq!(parsed["schema"], PLAYTEST_BUG_DUMP_SCHEMA);
        assert_eq!(parsed["profile"], "fernbank");
        assert_eq!(parsed["scene"], "showcase");
        assert_eq!(parsed["sim_tick"], 420);
        assert_eq!(parsed["state_digest_hex"], expected_digest);
        assert_eq!(parsed["player_pos"], serde_json::json!([12.5, 1.75, -8.25]));
        assert_eq!(parsed["first_person"], true);
        assert_eq!(parsed["golden_style"], false);
        assert_eq!(parsed["recent_inputs_count"], 7);
        assert_eq!(parsed["redacted_mount"], expected_redacted);
        let _ = std::fs::remove_dir_all(&temp_dir);

        // 2. Live F11 hotkey verification in Page::Game when showcase mount is present.
        let Some(mut view) = open_showcase_view() else {
            return;
        };
        assert_eq!(view.page, Page::Game);
        view.keyboard(KeyCode::KeyV, true, false, None)
            .expect("KeyV down before F11");
        view.keyboard(KeyCode::KeyV, false, false, None)
            .expect("KeyV up before F11");
        assert!(view.recent_inputs_count >= 1);

        let expected_scene = view
            .game
            .arrivals
            .get(view.game.current)
            .map(|a| a.title.clone())
            .unwrap_or_else(|| view.config.level.clone());
        let live_input = PlaytestBugDumpInput {
            profile: "hyper",
            scene: &expected_scene,
            sim_tick: u64::from(view.game.tick),
            game_digest: view.game.digest(),
            player_pos: view.game.player.position.to_array(),
            first_person: view.game.player.first_person,
            golden_style: view.prefs.live.options.golden,
            recent_inputs_count: view.recent_inputs_count,
            mount_path: &view.config.archive,
        };
        let (expected_live_digest, _) = build_playtest_bug_dump_json(&live_input);
        let expected_live_path = Path::new(PLAYTEST_BUG_DUMP_DIR).join(format!(
            "bugdump_hyper_t{}_{}.json",
            view.game.tick, expected_live_digest
        ));
        let _ = std::fs::remove_file(&expected_live_path);

        view.keyboard(KeyCode::F11, true, false, None)
            .expect("F11 down");
        view.keyboard(KeyCode::F11, false, false, None)
            .expect("F11 up");
        assert_eq!(
            view.notice.as_ref().map(|(_, msg)| msg.as_str()),
            Some("Bug dump saved    /    F11")
        );
        let live_raw = std::fs::read_to_string(&expected_live_path)
            .expect("F11 must write bug dump JSON to /tmp/foreplay-bugdumps");
        assert!(
            !live_raw.contains("/Users/"),
            "live F11 bug dump leaked raw /Users/ path: {live_raw}"
        );
        let live_parsed: serde_json::Value =
            serde_json::from_str(&live_raw).expect("live F11 bug dump must be valid JSON");
        assert_eq!(live_parsed["schema"], PLAYTEST_BUG_DUMP_SCHEMA);
        assert_eq!(live_parsed["profile"], "hyper");
        assert_eq!(live_parsed["state_digest_hex"], expected_live_digest);
        assert_eq!(live_parsed["first_person"], true);
        let _ = std::fs::remove_file(&expected_live_path);
    }

    #[test]
    fn fernbank_locomotion_double_jump_and_wingsuit_gated_from_hyper() {
        // 1. Track H (--hyper) must remain 100% untouched by Fernbank locomotion & wingsuit.
        let Some(mut hyper) = open_showcase_view() else {
            return;
        };
        assert_eq!(hyper.config.profile, AssetProfile::Hyper);
        assert_eq!(hyper.page, Page::Game);
        assert!(hyper.game.play.walking());

        hyper.game.player.mode = Mode::Airborne;
        hyper.game.player.velocity = bevy_math::Vec3::new(0.0, 1.0, -3.0);
        hyper
            .keyboard(KeyCode::Space, true, false, None)
            .expect("Space down in Hyper");
        hyper
            .keyboard(KeyCode::Space, false, false, None)
            .expect("Space up in Hyper");
        assert_eq!(hyper.fernbank_loco.air_jumps_remaining, 1);
        assert!(
            hyper.game.player.velocity.y < 5.0,
            "Hyper airborne Space must not trigger Fernbank double jump: vy={}",
            hyper.game.player.velocity.y
        );

        hyper
            .keyboard(KeyCode::KeyX, true, false, None)
            .expect("KeyX down in Hyper");
        hyper
            .keyboard(KeyCode::KeyX, false, false, None)
            .expect("KeyX up in Hyper");
        assert!(!hyper.fernbank_loco.wingsuit_active);

        hyper.simulate(1. / 120.).expect("step Hyper");
        assert_eq!(
            hyper.fernbank_loco.tick, 0,
            "Fernbank locomotion stepper must never run in --hyper"
        );

        // 2. Track F (--fernbank) enables Sprint-Slide, Double Jump, and Wingsuit live.
        let Some(mut fernbank) = open_showcase_view_with_flag("--fernbank") else {
            return;
        };
        assert_eq!(fernbank.config.profile, AssetProfile::Fernbank);
        assert_eq!(fernbank.page, Page::Game);
        assert!(fernbank.game.play.walking());

        // Sprint-Slide via ControlLeft while moving fast on ground.
        fernbank.game.player.mode = Mode::Grounded;
        fernbank.game.player.velocity = bevy_math::Vec3::new(0.0, 0.0, -6.0);
        fernbank
            .keyboard(KeyCode::ControlLeft, true, false, None)
            .expect("ControlLeft down in Fernbank");
        fernbank
            .keyboard(KeyCode::ControlLeft, false, false, None)
            .expect("ControlLeft up in Fernbank");
        assert!(fernbank.fernbank_loco.is_sliding());
        assert_eq!(
            fernbank.notice.as_ref().map(|(_, msg)| msg.as_str()),
            Some("Locomotion    /    Slide")
        );

        // Double Jump via Space in mid-air.
        fernbank.game.player.mode = Mode::Airborne;
        fernbank.game.player.position.y += 12.0;
        fernbank.game.player.velocity = bevy_math::Vec3::new(0.0, 1.0, -3.0);
        fernbank
            .keyboard(KeyCode::Space, true, false, None)
            .expect("Space airborne down in Fernbank");
        fernbank
            .keyboard(KeyCode::Space, false, false, None)
            .expect("Space airborne up in Fernbank");
        assert_eq!(fernbank.fernbank_loco.air_jumps_remaining, 0);
        assert!((fernbank.game.player.velocity.y - 7.4).abs() < 1e-4);
        assert_eq!(
            fernbank.notice.as_ref().map(|(_, msg)| msg.as_str()),
            Some("Locomotion    /    Double Jump")
        );

        // Wingsuit engage via KeyX in mid-air, glide step at 120 Hz, and clean disengage.
        fernbank
            .keyboard(KeyCode::KeyX, true, false, None)
            .expect("KeyX engage down in Fernbank");
        fernbank
            .keyboard(KeyCode::KeyX, false, false, None)
            .expect("KeyX engage up in Fernbank");
        assert!(fernbank.fernbank_loco.wingsuit_active);
        assert_eq!(
            fernbank.notice.as_ref().map(|(_, msg)| msg.as_str()),
            Some("Flight    /    Wingsuit Engaged")
        );

        fernbank.game.player.pitch = -0.45;
        for _ in 0..10 {
            fernbank
                .simulate(1. / 120.)
                .expect("step Fernbank wingsuit");
        }
        assert!(fernbank.fernbank_loco.tick >= 10);
        assert!(fernbank.fernbank_loco.wingsuit_active);

        fernbank
            .keyboard(KeyCode::KeyX, true, false, None)
            .expect("KeyX disengage down in Fernbank");
        fernbank
            .keyboard(KeyCode::KeyX, false, false, None)
            .expect("KeyX disengage up in Fernbank");
        assert!(!fernbank.fernbank_loco.wingsuit_active);
        assert_eq!(
            fernbank.notice.as_ref().map(|(_, msg)| msg.as_str()),
            Some("Flight    /    Wingsuit Disengaged")
        );
    }

    #[test]
    fn fernbank_live_combat_parry_gather_and_voyager_fire_gated_from_hyper() {
        // 1. Track H (--hyper) must stay 100% untouched by Fernbank encounter & Voyager FPS.
        let Some(mut hyper) = open_showcase_view() else {
            return;
        };
        assert_eq!(hyper.config.profile, AssetProfile::Hyper);
        assert_eq!(hyper.page, Page::Game);
        assert!(hyper.game.play.walking());

        // Capture mouse look in Hyper, then left-click again: must NOT fire Voyager weapon.
        hyper.click(false, true).expect("Hyper capture click down");
        hyper.click(false, false).expect("Hyper capture click up");
        assert!(hyper.mouse_look_captured);
        hyper.click(false, true).expect("Hyper second click down");
        hyper.click(false, false).expect("Hyper second click up");
        assert_eq!(hyper.voyager_weapon.shot_sequence, 0);
        assert_eq!(hyper.voyager_weapon.total_loaded_rounds(), 30);

        for key in [KeyCode::KeyQ, KeyCode::KeyE, KeyCode::KeyR] {
            hyper
                .keyboard(key, true, false, None)
                .expect("Hyper key down");
            hyper
                .keyboard(key, false, false, None)
                .expect("Hyper key up");
        }
        assert_eq!(hyper.fernbank_encounter.player.combo_step, 0);
        assert!(!hyper.fernbank_encounter.player.defense.blocking);
        assert!(!hyper.voyager_weapon.is_reloading());

        hyper.simulate(1. / 120.).expect("step Hyper");
        assert_eq!(
            hyper.fernbank_encounter.clock.tick, 0,
            "Fernbank encounter director must never tick in --hyper"
        );

        // 2. Track F (--fernbank) wires live melee, parry, gather/craft, and Voyager shooting/reload.
        let Some(mut fb) = open_showcase_view_with_flag("--fernbank") else {
            return;
        };
        assert_eq!(fb.config.profile, AssetProfile::Fernbank);
        assert_eq!(fb.page, Page::Game);
        assert!(fb.game.play.walking());

        let snap0 = fb.fernbank_hud_snapshot();
        assert!((snap0.0 - 100.0).abs() < 1e-3); // hp
        assert!((snap0.1 - 100.0).abs() < 1e-3); // max_hp
        assert!((snap0.2 - 100.0).abs() < 1e-3); // stamina
        assert_eq!(snap0.7, 29); // ammo_in_mag
        assert!(snap0.8); // chambered
        assert_eq!(snap0.9, 120); // reserve_ammo
        assert_eq!(snap0.10, 4); // enemies_alive
        assert!(snap0.11.is_some()); // nearest_enemy_hp

        // Position first enemy directly in front of the player for melee & gunfire verification.
        let player_pos = fb.game.player.position;
        let fwd = bevy_math::Vec3::from_array(fb.fernbank_forward_xz());
        let first_enemy_id = *fb
            .fernbank_encounter
            .enemies
            .keys()
            .next()
            .expect("default fernbank zone has enemies");
        let enemy_hp_before = fb.fernbank_encounter.enemies[&first_enemy_id].health;
        fb.fernbank_encounter
            .enemies
            .get_mut(&first_enemy_id)
            .unwrap()
            .position = (player_pos + fwd * 1.6).to_array();

        // KeyQ: melee combo strike hits nearby enemy.
        fb.keyboard(KeyCode::KeyQ, true, false, None)
            .expect("KeyQ down");
        fb.keyboard(KeyCode::KeyQ, false, false, None)
            .expect("KeyQ up");
        assert_eq!(fb.fernbank_encounter.player.combo_step, 1);
        let enemy_hp_after_melee = fb.fernbank_encounter.enemies[&first_enemy_id].health;
        assert!(
            enemy_hp_after_melee < enemy_hp_before,
            "KeyQ melee must damage nearby enemy: before={enemy_hp_before}, after={enemy_hp_after_melee}"
        );
        assert!(
            fb.notice
                .as_ref()
                .is_some_and(|(_, msg)| msg.starts_with("Combat    /    Combo Hit 1")),
            "unexpected melee toast: {:?}",
            fb.notice
        );

        // KeyE: timed guard / parry window raises guard and releases cleanly.
        fb.keyboard(KeyCode::KeyE, true, false, None)
            .expect("KeyE down");
        assert!(fb.fernbank_encounter.player.defense.blocking);
        assert_eq!(
            fb.notice.as_ref().map(|(_, msg)| msg.as_str()),
            Some("Combat    /    Guard / Parry Window")
        );
        fb.keyboard(KeyCode::KeyE, false, false, None)
            .expect("KeyE up");
        assert!(!fb.fernbank_encounter.player.defense.blocking);

        // KeyG: gather nearest resource node when in range.
        let timber_id = *fb
            .fernbank_encounter
            .resource_nodes
            .keys()
            .next()
            .expect("default fernbank zone has resource nodes");
        fb.fernbank_encounter
            .resource_nodes
            .get_mut(&timber_id)
            .unwrap()
            .position = (player_pos + bevy_math::Vec3::new(1.0, 0.0, 0.0)).to_array();
        let charges_before = fb.fernbank_encounter.resource_nodes[&timber_id].charges;
        fb.keyboard(KeyCode::KeyG, true, false, None)
            .expect("KeyG gather down");
        fb.keyboard(KeyCode::KeyG, false, false, None)
            .expect("KeyG gather up");
        assert_eq!(
            fb.fernbank_encounter.resource_nodes[&timber_id].charges,
            charges_before - 1
        );
        assert!(
            fb.notice
                .as_ref()
                .is_some_and(|(_, msg)| msg.starts_with("Gather    /    +")),
            "unexpected gather toast: {:?}",
            fb.notice
        );

        // KeyG near workbench (with no ready resource node in range): crafts upgrade.
        fb.fernbank_encounter
            .resource_nodes
            .get_mut(&timber_id)
            .unwrap()
            .position = [500.0, 0.0, 500.0];
        let wb_id = *fb
            .fernbank_encounter
            .workbenches
            .keys()
            .next()
            .expect("default fernbank zone has workbench");
        fb.fernbank_encounter
            .workbenches
            .get_mut(&wb_id)
            .unwrap()
            .position = (player_pos + bevy_math::Vec3::new(1.0, 0.0, 0.0)).to_array();
        let ids = fb.fernbank_encounter.ids;
        let _ = fb.fernbank_encounter.player.inventory.add(
            ids.item_timber_log,
            4,
            &fb.fernbank_encounter.item_catalog,
        );
        let _ = fb.fernbank_encounter.player.inventory.add(
            ids.item_iron_ore,
            4,
            &fb.fernbank_encounter.item_catalog,
        );
        fb.keyboard(KeyCode::KeyG, true, false, None)
            .expect("KeyG craft down");
        fb.keyboard(KeyCode::KeyG, false, false, None)
            .expect("KeyG craft up");
        assert_eq!(
            fb.notice.as_ref().map(|(_, msg)| msg.as_str()),
            Some("Craft    /    Forged Upgrade")
        );
        assert!(
            fb.fernbank_encounter.workbenches[&wb_id]
                .queue
                .active
                .is_some()
        );

        // Left-Click: first click captures mouse-look; second click fires Voyager Carbine!
        fb.game.player.pitch = 0.0;
        fb.fernbank_encounter
            .enemies
            .get_mut(&first_enemy_id)
            .unwrap()
            .position = (player_pos + fwd * 8.0).to_array();
        fb.click(false, true).expect("Fernbank capture click down");
        fb.click(false, false).expect("Fernbank capture click up");
        assert!(fb.mouse_look_captured);
        assert_eq!(fb.voyager_weapon.shot_sequence, 0);

        let pitch_before = fb.game.player.pitch;
        let hp_before_shot = fb.fernbank_encounter.enemies[&first_enemy_id].health;
        fb.click(false, true).expect("Fernbank fire click down");
        fb.click(false, false).expect("Fernbank fire click up");
        assert_eq!(fb.voyager_weapon.shot_sequence, 1);
        assert_eq!(fb.voyager_weapon.total_loaded_rounds(), 29);
        assert!(
            fb.game.player.pitch > pitch_before,
            "Voyager fire must apply upward recoil kick: before={pitch_before}, after={}",
            fb.game.player.pitch
        );
        assert!(
            fb.fernbank_encounter.enemies[&first_enemy_id].health < hp_before_shot,
            "Voyager fire aimed at enemy in front must deal damage"
        );
        assert!(
            fb.notice
                .as_ref()
                .is_some_and(|(_, msg)| msg.starts_with("Hit    /    Enemy -")),
            "unexpected hit toast: {:?}",
            fb.notice
        );

        // KeyR: triggers +1 tactical reload, and simulate() advances encounter & completes reload.
        fb.keyboard(KeyCode::KeyR, true, false, None)
            .expect("KeyR reload down");
        fb.keyboard(KeyCode::KeyR, false, false, None)
            .expect("KeyR reload up");
        assert!(fb.voyager_weapon.is_reloading());
        assert!(
            fb.notice
                .as_ref()
                .is_some_and(|(_, msg)| msg.starts_with("Weapon    /    Reloading")),
            "unexpected reload toast: {:?}",
            fb.notice
        );

        for _ in 0..240 {
            fb.simulate(1. / 120.).expect("step Fernbank 120 Hz");
        }
        assert!(fb.fernbank_encounter.clock.tick >= 240);
        assert!(!fb.voyager_weapon.is_reloading());
        assert_eq!(
            fb.voyager_weapon.total_loaded_rounds(),
            31,
            "tactical +1 reload should top Carbine up to 30 mag + 1 chambered"
        );
        let snap1 = fb.fernbank_hud_snapshot();
        assert_eq!(snap1.7, 30);
        assert!(snap1.8);
    }

    #[test]
    fn fernbank_key_u_sky_launches_wingsuit_and_combat_spawns_3d_vfx() {
        // 1. Track H (--hyper): KeyU is ignored and combat keys spawn zero Fernbank VFX.
        let Some(mut hyper) = open_showcase_view() else {
            return;
        };
        assert_eq!(hyper.config.profile, AssetProfile::Hyper);
        let hyper_y_before = hyper.game.player.position.y;
        hyper
            .keyboard(KeyCode::KeyU, true, false, None)
            .expect("Hyper KeyU down");
        hyper
            .keyboard(KeyCode::KeyU, false, false, None)
            .expect("Hyper KeyU up");
        assert!(
            (hyper.game.player.position.y - hyper_y_before).abs() < 1e-4,
            "KeyU must not alter altitude under --hyper"
        );
        assert!(!hyper.fernbank_loco.wingsuit_active);
        assert_eq!(hyper.renderer.active_fernbank_tracers(), 0);

        // 2. Track F (--fernbank): KeyU launches from the waterfall cliff overlook into wingsuit flight.
        let Some(mut fb) = open_showcase_view_with_flag("--fernbank") else {
            return;
        };
        assert_eq!(fb.config.profile, AssetProfile::Fernbank);
        assert!(!fb.fernbank_loco.wingsuit_active);
        let expected_launch = fb.fernbank_waterfall_site.wingsuit_launch_transform();

        fb.keyboard(KeyCode::KeyU, true, false, None)
            .expect("Fernbank KeyU down");
        fb.keyboard(KeyCode::KeyU, false, false, None)
            .expect("Fernbank KeyU up");
        assert!(
            (fb.game.player.position - bevy_math::Vec3::from_array(expected_launch.position))
                .length()
                < 1e-3,
            "KeyU must launch player from waterfall cliff overlook: expected {:?}, got {:?}",
            expected_launch.position,
            fb.game.player.position
        );
        assert_eq!(fb.game.player.mode, Mode::Airborne);
        assert!(
            fb.fernbank_loco.wingsuit_active,
            "KeyU must engage wingsuit immediately"
        );
        let horiz_speed =
            bevy_math::Vec2::new(fb.game.player.velocity.x, fb.game.player.velocity.z).length();
        assert!(
            horiz_speed >= 10.0,
            "KeyU launch must impart forward glide velocity: {horiz_speed}"
        );
        assert_eq!(
            fb.notice.as_ref().map(|(_, msg)| msg.as_str()),
            Some("Flight    /    Waterfall Cliff Wingsuit Launch")
        );
        for _ in 0..10 {
            fb.simulate(1. / 120.)
                .expect("step wingsuit glide after KeyU");
        }
        assert!(
            fb.fernbank_loco.wingsuit_active,
            "wingsuit must remain active while gliding after KeyU cliff-launch"
        );
        assert!(
            fb.fernbank_micro.tick_count() >= 10,
            "fernbank_micro must step live under --fernbank"
        );

        // KeyY: triggers live Mountain Flood Surge.
        fb.keyboard(KeyCode::KeyY, true, false, None)
            .expect("Fernbank KeyY down");
        fb.keyboard(KeyCode::KeyY, false, false, None)
            .expect("Fernbank KeyY up");
        assert!(fb.fernbank_flood_pulse.active);
        assert_eq!(
            fb.notice.as_ref().map(|(_, msg)| msg.as_str()),
            Some("Mountain Flood Surge!")
        );

        // 3. Live 3D combat VFX: Q (slash arc), E (parry shield fan), LMB (Voyager muzzle + tracer).
        fb.renderer.clear_fernbank_tracers();
        assert_eq!(fb.renderer.active_fernbank_tracers(), 0);

        fb.keyboard(KeyCode::KeyQ, true, false, None)
            .expect("Fernbank KeyQ down");
        fb.keyboard(KeyCode::KeyQ, false, false, None)
            .expect("Fernbank KeyQ up");
        assert!(
            fb.renderer.active_fernbank_tracers() >= 5,
            "KeyQ melee strike must spawn 3D golden slash arc tracers (got {})",
            fb.renderer.active_fernbank_tracers()
        );

        fb.renderer.clear_fernbank_tracers();
        fb.keyboard(KeyCode::KeyE, true, false, None)
            .expect("Fernbank KeyE down");
        fb.keyboard(KeyCode::KeyE, false, false, None)
            .expect("Fernbank KeyE up");
        assert!(
            fb.renderer.active_fernbank_tracers() >= 8,
            "KeyE parry must spawn 3D cyan/gold shield spark fan (got {})",
            fb.renderer.active_fernbank_tracers()
        );

        fb.renderer.clear_fernbank_tracers();
        fb.click(false, true).expect("capture mouse look down");
        fb.click(false, false).expect("capture mouse look up");
        assert!(fb.mouse_look_captured);
        fb.click(false, true).expect("Voyager fire down");
        fb.click(false, false).expect("Voyager fire up");
        assert!(
            fb.renderer.active_fernbank_tracers() >= 3,
            "LMB Voyager fire must spawn 3D muzzle flash + golden tracer streak (got {})",
            fb.renderer.active_fernbank_tracers()
        );
    }

    #[test]
    fn fernbank_f6_waterfall_cliff_stands_solidly_and_hyper_ignores_f6() {
        // 1. Track H (--hyper): F6 does not warp to Fernbank WaterfallCliff.
        let Some(mut hyper) = open_showcase_view() else {
            return;
        };
        assert_eq!(hyper.config.profile, AssetProfile::Hyper);
        let hyper_pos0 = hyper.game.player.position;
        hyper
            .keyboard(KeyCode::F6, true, false, None)
            .expect("Hyper F6 down");
        hyper
            .keyboard(KeyCode::F6, false, false, None)
            .expect("Hyper F6 up");
        assert!(
            (hyper.game.player.position - hyper_pos0).length() < 1e-4,
            "F6 must not warp player under --hyper"
        );

        // 2. Track F (--fernbank): F6 lands solidly on the [143.0, 36.0, -98.0] basalt overlook.
        let Some(mut fb) = open_showcase_view_with_flag("--fernbank") else {
            return;
        };
        assert_eq!(fb.config.profile, AssetProfile::Fernbank);
        fb.keyboard(KeyCode::F6, true, false, None)
            .expect("Fernbank F6 down");
        fb.keyboard(KeyCode::F6, false, false, None)
            .expect("Fernbank F6 up");

        let expected = fb.fernbank_waterfall_site.overlook_stand_pos();
        assert!(
            (fb.game.player.position - bevy_math::Vec3::from_array(expected)).length() < 1e-3,
            "F6 must place player on basalt overlook {expected:?}, got {:?}",
            fb.game.player.position
        );
        assert_eq!(fb.game.player.mode, Mode::Grounded);

        // Step 120 ticks (1 full second @ 120 Hz): player must NEVER fall into thin air!
        for _ in 0..120 {
            fb.simulate(1. / 120.)
                .expect("step 120 Hz on WaterfallCliff overlook");
        }
        assert!(
            (fb.game.player.position.y - expected[1]).abs() < 1e-3,
            "player must stay solidly on basalt cliff overlook at y={}, got y={}",
            expected[1],
            fb.game.player.position.y
        );
        assert_eq!(fb.game.player.mode, Mode::Grounded);

        // Pressing Space on the overlook jumps upward cleanly and lands back on y=36.0.
        fb.keyboard(KeyCode::Space, true, false, None)
            .expect("Fernbank F6 Space jump down");
        fb.simulate(1. / 120.).expect("step jump launch tick");
        fb.keyboard(KeyCode::Space, false, false, None)
            .expect("Fernbank F6 Space jump up");
        assert!(
            fb.game.player.velocity.y > 4.0,
            "Space on WaterfallCliff overlook must launch upward jump: vy={}",
            fb.game.player.velocity.y
        );
        for _ in 0..240 {
            fb.simulate(1. / 120.).expect("step jump arc & landing");
        }
        assert!(
            (fb.game.player.position.y - expected[1]).abs() < 1e-3,
            "player must land solidly back onto WaterfallCliff overlook y={}, got y={}",
            expected[1],
            fb.game.player.position.y
        );
        assert_eq!(fb.game.player.mode, Mode::Grounded);
    }

    #[test]
    fn fernbank_gta_vi_and_hyper_full_world_interactivity_qa() {
        use crate::fernbank_sports::ActiveSport;
        use crate::fernbank_zones::{
            FernbankZone, VoyagerOpticKind, VoyagerPerspective, VoyagerWeaponKind,
            WATERFALL_CLIFF_LIP_POS, WATERFALL_PLUNGE_LAGOON_POS,
        };
        use std::collections::HashSet;

        // 0. Track H (--hyper) must remain 100% isolated from ALL Fernbank zone hotkeys & map.
        let Some(mut hyper) = open_showcase_view() else {
            return;
        };
        assert_eq!(hyper.config.profile, AssetProfile::Hyper);
        let hyper_pos0 = hyper.game.player.position;
        for key in [
            KeyCode::F6,
            KeyCode::F8,
            KeyCode::F10,
            KeyCode::KeyN,
            KeyCode::KeyY,
            KeyCode::KeyU,
            KeyCode::KeyO,
        ] {
            hyper
                .keyboard(key, true, false, None)
                .expect("Hyper key down");
            hyper
                .keyboard(key, false, false, None)
                .expect("Hyper key up");
        }
        assert_eq!(hyper.fernbank_zones.teleport_count(), 0);
        assert!(!hyper.fernbank_show_zone_map);
        assert!(!hyper.fernbank_vehicles.occupied);
        assert_eq!(hyper.fernbank_sports.active_sport, ActiveSport::None);
        assert!(!hyper.fernbank_flood_pulse.active);
        assert!(!hyper.fernbank_loco.wingsuit_active);
        assert!(
            (hyper.game.player.position - hyper_pos0).length() < 1e-4,
            "Hyper player position must not warp on Fernbank hotkeys"
        );
        drop(hyper);

        // 1. Track F (--fernbank): verify all 6 zones have finite solid floor support (`player.y >= floor`).
        let Some(mut fb) = open_showcase_view_with_flag("--fernbank") else {
            return;
        };
        assert_eq!(fb.config.profile, AssetProfile::Fernbank);
        for &zone in &FernbankZone::ALL {
            fb.jump_to_fernbank_zone(zone);
            assert_eq!(fb.fernbank_zones.current_zone(), zone);
            let pos = fb.game.player.position;
            let floor_y = fb.fernbank_effective_floor_at(pos.x, pos.z, pos.y + 4.0);
            assert!(
                floor_y.is_finite(),
                "zone {zone:?} must have finite effective floor at spawn {pos:?}"
            );
            assert!(
                pos.y >= floor_y - 1e-3,
                "zone {zone:?} spawned below floor: player.y={}, floor={floor_y}",
                pos.y
            );
            // Step 30 ticks with no input: zero mid-air drops below floor.
            for _ in 0..30 {
                fb.simulate(1. / 120.).expect("step stationary zone spawn");
            }
            let pos_after = fb.game.player.position;
            let floor_after =
                fb.fernbank_effective_floor_at(pos_after.x, pos_after.z, pos_after.y + 4.0);
            assert!(
                floor_after.is_finite() && pos_after.y >= floor_after - 0.15,
                "zone {zone:?} dropped below floor after 30 ticks: y={}, floor={floor_after}",
                pos_after.y
            );
        }

        // 2. WaterfallCliff (F6): overlook [143.0, 36.0, -98.0], look at lip/plunge, KeyY flood, KeyU wingsuit.
        fb.keyboard(KeyCode::F6, true, false, None)
            .expect("F6 down");
        fb.keyboard(KeyCode::F6, false, false, None).expect("F6 up");
        assert_eq!(
            fb.fernbank_zones.current_zone(),
            FernbankZone::WaterfallCliff
        );
        assert!(
            (fb.game.player.position - bevy_math::Vec3::new(143.0, 36.0, -98.0)).length() < 1e-3,
            "F6 must spawn at [143.0, 36.0, -98.0], got {:?}",
            fb.game.player.position
        );
        let look = fb.fernbank_look_dir();
        let to_lip = (bevy_math::Vec3::from_array(WATERFALL_CLIFF_LIP_POS)
            - fb.game.player.position)
            .normalize();
        let to_plunge = (bevy_math::Vec3::from_array(WATERFALL_PLUNGE_LAGOON_POS)
            - fb.game.player.position)
            .normalize();
        let look_xz = look.with_y(0.0).normalize_or_zero();
        let plunge_xz = to_plunge.with_y(0.0).normalize_or_zero();
        assert!(
            look.dot(to_lip) > 0.85 && look.dot(to_plunge) > 0.65 && look_xz.dot(plunge_xz) > 0.90,
            "F6 camera must look toward waterfall lip & plunge pool (lip={}, plunge={}, plunge_xz={})",
            look.dot(to_lip),
            look.dot(to_plunge),
            look_xz.dot(plunge_xz)
        );
        let base_q = fb.fernbank_flood_pulse.current_discharge_m3_s();
        fb.keyboard(KeyCode::KeyY, true, false, None)
            .expect("KeyY down");
        fb.keyboard(KeyCode::KeyY, false, false, None)
            .expect("KeyY up");
        assert!(fb.fernbank_flood_pulse.active);
        for _ in 0..120 {
            fb.simulate(1. / 120.).expect("step flood surge");
        }
        assert!(
            fb.fernbank_flood_pulse.surge_intensity() > 0.05
                && fb.fernbank_flood_pulse.current_discharge_m3_s() > base_q,
            "KeyY must amplify waterfall flood surge discharge"
        );
        fb.keyboard(KeyCode::KeyU, true, false, None)
            .expect("KeyU down");
        fb.keyboard(KeyCode::KeyU, false, false, None)
            .expect("KeyU up");
        assert!(fb.fernbank_loco.wingsuit_active);
        assert_eq!(fb.game.player.mode, Mode::Airborne);
        for _ in 0..30 {
            fb.simulate(1. / 120.).expect("step wingsuit flight");
        }
        assert!(
            fb.fernbank_loco.wingsuit_active && fb.game.player.velocity.with_y(0.0).length() > 10.0,
            "KeyU must sustain forward wingsuit flight"
        );

        // 3. CitySampleHighway (F8): enter vehicle, accelerate, crash into barrier, KeyF exit grounded.
        fb.keyboard(KeyCode::F8, true, false, None)
            .expect("F8 down");
        fb.keyboard(KeyCode::F8, false, false, None).expect("F8 up");
        assert_eq!(
            fb.fernbank_zones.current_zone(),
            FernbankZone::CitySampleHighway
        );
        assert!(
            fb.fernbank_vehicles.occupied,
            "F8 must enter vehicle cleanly"
        );

        fb.keyboard(KeyCode::KeyW, true, false, None)
            .expect("W drive down");
        fb.keyboard(KeyCode::ShiftLeft, true, false, None)
            .expect("Shift nitro down");
        let mut peak_speed_kmh = 0.0_f32;
        for _ in 0..600 {
            fb.simulate(1. / 120.).expect("step vehicle drive & crash");
            peak_speed_kmh = peak_speed_kmh.max(fb.fernbank_vehicles.drivetrain.speed_kmh);
            if fb.fernbank_vehicles.damage.total_impacts > 0 {
                break;
            }
        }
        fb.keyboard(KeyCode::KeyW, false, false, None)
            .expect("W drive up");
        fb.keyboard(KeyCode::ShiftLeft, false, false, None)
            .expect("Shift nitro up");
        assert!(
            peak_speed_kmh > 60.0,
            "vehicle must accelerate briskly with W+Shift (peak={peak_speed_kmh} km/h)"
        );
        assert!(
            fb.fernbank_vehicles.damage.total_impacts > 0
                && fb.fernbank_vehicles.damage.front_crush_peak > 0.0,
            "driving along highway straight must impact Concrete Crash Barrier 1"
        );

        fb.keyboard(KeyCode::KeyF, true, false, None)
            .expect("KeyF exit down");
        fb.keyboard(KeyCode::KeyF, false, false, None)
            .expect("KeyF exit up");
        assert!(!fb.fernbank_vehicles.occupied);
        let exit_pos = fb.game.player.position;
        let exit_floor = fb.fernbank_effective_floor_at(exit_pos.x, exit_pos.z, exit_pos.y + 4.0);
        assert!(
            exit_floor.is_finite() && exit_pos.y >= exit_floor - 1e-3,
            "KeyF vehicle exit must land on solid floor: y={}, floor={exit_floor}",
            exit_pos.y
        );
        for _ in 0..90 {
            fb.simulate(1. / 120.).expect("step after vehicle exit");
        }
        let settled_pos = fb.game.player.position;
        let settled_floor =
            fb.fernbank_effective_floor_at(settled_pos.x, settled_pos.z, settled_pos.y + 4.0);
        assert!(
            settled_pos.y >= settled_floor - 1e-3,
            "exited player must remain grounded on highway deck: y={}, floor={settled_floor}",
            settled_pos.y
        );

        // 4. VoyagerArena (F7): cycle all 5 weapons & 5 optics, fire ballistic shots, toggle 1P/3P.
        fb.keyboard(KeyCode::F7, true, false, None)
            .expect("F7 down");
        fb.keyboard(KeyCode::F7, false, false, None).expect("F7 up");
        assert_eq!(fb.fernbank_zones.current_zone(), FernbankZone::VoyagerArena);
        assert_eq!(
            fb.fernbank_voyager.perspective,
            VoyagerPerspective::FirstPerson
        );

        let mut seen_weapons = HashSet::new();
        seen_weapons.insert(fb.fernbank_voyager.active_weapon().kind);
        for _ in 0..VoyagerWeaponKind::ALL.len() {
            fb.keyboard(KeyCode::Tab, true, false, None)
                .expect("Tab weapon cycle down");
            fb.keyboard(KeyCode::Tab, false, false, None)
                .expect("Tab weapon cycle up");
            seen_weapons.insert(fb.fernbank_voyager.active_weapon().kind);
        }
        assert_eq!(
            seen_weapons.len(),
            5,
            "Tab must cycle through all 5 Voyager weapons"
        );

        let mut seen_optics = HashSet::new();
        seen_optics.insert(fb.fernbank_voyager.optic.kind);
        for _ in 0..VoyagerOpticKind::ALL.len() {
            fb.keyboard(KeyCode::KeyO, true, false, None)
                .expect("KeyO optic cycle down");
            fb.keyboard(KeyCode::KeyO, false, false, None)
                .expect("KeyO optic cycle up");
            seen_optics.insert(fb.fernbank_voyager.optic.kind);
        }
        assert_eq!(
            seen_optics.len(),
            5,
            "KeyO must cycle through all 5 Voyager optics"
        );

        fb.click(false, true).expect("capture cursor in Voyager");
        fb.click(false, false).expect("capture cursor up");
        assert!(fb.wants_cursor_capture());
        let ammo_before = fb.fernbank_voyager.active_weapon().mag_ammo;
        fb.click(false, true).expect("Voyager LMB fire down");
        fb.click(false, false).expect("Voyager LMB fire up");
        assert_eq!(
            fb.fernbank_voyager.active_weapon().mag_ammo,
            ammo_before - 1
        );
        assert!(
            !fb.fernbank_voyager.projectiles.is_empty(),
            "Voyager fire must spawn live ballistic projectile(s)"
        );
        let p0 = fb.fernbank_voyager.projectiles[0].pos;
        for _ in 0..10 {
            fb.simulate(1. / 120.).expect("step Voyager ballistics");
        }
        if let Some(p1) = fb.fernbank_voyager.projectiles.first() {
            let disp =
                bevy_math::Vec3::from_array(p1.pos).distance(bevy_math::Vec3::from_array(p0));
            assert!(
                disp > 0.5,
                "ballistic projectile must advance in flight: {disp}"
            );
        }

        fb.keyboard(KeyCode::KeyV, true, false, None)
            .expect("KeyV 3P down");
        fb.keyboard(KeyCode::KeyV, false, false, None)
            .expect("KeyV 3P up");
        assert!(!fb.game.player.first_person);
        assert_eq!(
            fb.fernbank_voyager.perspective,
            VoyagerPerspective::ThirdPerson
        );
        fb.keyboard(KeyCode::KeyV, true, false, None)
            .expect("KeyV 1P down");
        fb.keyboard(KeyCode::KeyV, false, false, None)
            .expect("KeyV 1P up");
        assert!(fb.game.player.first_person);
        assert_eq!(
            fb.fernbank_voyager.perspective,
            VoyagerPerspective::FirstPerson
        );

        // 5. XTrickyPeak (F9) & SkatePlaza (F10): stay grounded on decks & accept trick/grind inputs.
        fb.keyboard(KeyCode::F9, true, false, None)
            .expect("F9 down");
        fb.keyboard(KeyCode::F9, false, false, None).expect("F9 up");
        assert_eq!(fb.fernbank_zones.current_zone(), FernbankZone::XTrickyPeak);
        assert_eq!(fb.fernbank_sports.active_sport, ActiveSport::XTrickySnow);
        let snow_floor = fb.fernbank_effective_floor_at(
            fb.game.player.position.x,
            fb.game.player.position.z,
            fb.game.player.position.y + 4.0,
        );
        assert!(fb.game.player.position.y >= snow_floor - 1e-3);

        fb.keyboard(KeyCode::KeyW, true, false, None)
            .expect("XTricky W down");
        fb.keyboard(KeyCode::KeyD, true, false, None)
            .expect("XTricky D carve down");
        for _ in 0..90 {
            fb.simulate(1. / 120.).expect("step XTricky carve");
        }
        fb.keyboard(KeyCode::KeyD, false, false, None)
            .expect("XTricky D up");
        fb.keyboard(KeyCode::Space, true, false, None)
            .expect("XTricky jump charge");
        for _ in 0..15 {
            fb.simulate(1. / 120.).expect("step XTricky crouch");
        }
        fb.keyboard(KeyCode::Space, false, false, None)
            .expect("XTricky jump pop");
        fb.keyboard(KeyCode::KeyQ, true, false, None)
            .expect("XTricky grab down");
        for _ in 0..20 {
            fb.simulate(1. / 120.).expect("step XTricky air grab");
        }
        fb.keyboard(KeyCode::KeyQ, false, false, None)
            .expect("XTricky grab up");
        fb.keyboard(KeyCode::KeyW, false, false, None)
            .expect("XTricky W up");
        assert!(
            !fb.fernbank_sports.xtricky.carve_marks.is_empty(),
            "XTricky carving must leave snowpack carve marks"
        );
        assert!(
            fb.fernbank_sports
                .xtricky
                .position
                .iter()
                .all(|v| v.is_finite()),
            "XTricky rider position must remain finite"
        );

        fb.keyboard(KeyCode::F10, true, false, None)
            .expect("F10 down");
        fb.keyboard(KeyCode::F10, false, false, None)
            .expect("F10 up");
        assert_eq!(fb.fernbank_zones.current_zone(), FernbankZone::SkatePlaza);
        assert_eq!(fb.fernbank_sports.active_sport, ActiveSport::Skate3);
        let skate_floor = fb.fernbank_effective_floor_at(
            fb.game.player.position.x,
            fb.game.player.position.z,
            fb.game.player.position.y + 4.0,
        );
        assert!(
            (skate_floor - 6.0).abs() < 1e-3 && fb.game.player.position.y >= skate_floor - 1e-3,
            "SkatePlaza must spawn grounded on y=6.0 concrete deck (y={}, floor={skate_floor})",
            fb.game.player.position.y
        );
        fb.keyboard(KeyCode::KeyW, true, false, None)
            .expect("Skate W push down");
        for _ in 0..35 {
            fb.simulate(1. / 120.).expect("step Skate3 push");
        }
        fb.keyboard(KeyCode::Space, true, false, None)
            .expect("Skate Ollie hold");
        for _ in 0..10 {
            fb.simulate(1. / 120.).expect("step Skate3 crouch");
        }
        fb.keyboard(KeyCode::Space, false, false, None)
            .expect("Skate Ollie pop");
        fb.keyboard(KeyCode::KeyQ, true, false, None)
            .expect("Skate Kickflip down");
        for _ in 0..15 {
            fb.simulate(1. / 120.).expect("step Skate3 kickflip");
        }
        fb.keyboard(KeyCode::KeyQ, false, false, None)
            .expect("Skate Kickflip up");
        fb.keyboard(KeyCode::KeyW, false, false, None)
            .expect("Skate W push up");
        assert!(
            !fb.fernbank_sports.skate3.current_line_tricks.is_empty()
                || fb.fernbank_sports.skate3.total_score > 0
                || fb.fernbank_sports.skate3.combo_score > 0,
            "SkatePlaza must accept Ollie + Kickflip trick inputs"
        );

        // 6. KeyN opens Zone Map, releases cursor capture, and fast-travels cleanly via from_index(i).
        fb.click(false, true).expect("capture cursor before KeyN");
        fb.click(false, false).expect("capture cursor up");
        assert!(fb.wants_cursor_capture());

        fb.keyboard(KeyCode::KeyN, true, false, None)
            .expect("KeyN open map down");
        fb.keyboard(KeyCode::KeyN, false, false, None)
            .expect("KeyN open map up");
        assert!(fb.fernbank_show_zone_map);
        assert!(
            !fb.wants_cursor_capture(),
            "opening KeyN Zone Map must release cursor capture so player can click cards/pins"
        );

        for i in 0..FernbankZone::ALL.len() {
            fb.fernbank_show_zone_map = true;
            let target_zone = FernbankZone::from_index(i);
            fb.jump_to_fernbank_zone(target_zone);
            assert_eq!(fb.fernbank_zones.current_zone(), target_zone);
            assert!(
                !fb.fernbank_show_zone_map,
                "fast-traveling to {target_zone:?} must close Zone Map cleanly"
            );
        }

        // Verify live Zone Map click flow through Renderer::overlay -> take_fernbank_clicked_zone().
        fb.keyboard(KeyCode::KeyN, true, false, None)
            .expect("KeyN reopen map");
        fb.keyboard(KeyCode::KeyN, false, false, None)
            .expect("KeyN up");
        assert!(fb.fernbank_show_zone_map);
        let (ref d, ref q, _fmt) = fb.scene_device.clone();
        let target_tex = crate::hyper_draw::target(d, 1280, 720);
        let audio_driver = foreplay_audio::CpalAudioDriver::new_virtual(48_000);
        fb.draw(d, q, &target_tex, &audio_driver)
            .expect("render frame 1 registering Zone Map card rects");

        let panel_w = (1280.0_f32 - 48.0).clamp(520.0, 920.0);
        let panel_h = (720.0_f32 - 120.0).clamp(320.0, 440.0);
        let panel_left = (1280.0 - panel_w) * 0.5;
        let panel_top = (720.0 - panel_h) * 0.5;
        let top_y = panel_top + 46.0;
        let body_h = (panel_h - 64.0).max(200.0);
        let radar_w = (panel_w * 0.34).clamp(170.0, 265.0);
        let cards_left = panel_left + 18.0 + radar_w + 14.0;
        let cards_w = (panel_left + panel_w - 18.0 - cards_left).max(260.0);
        let card_w = (cards_w - 10.0) / 2.0;
        let card_h = (body_h - 20.0) / 3.0;
        // Click Zone 1 (WaterfallCliff: idx=1 -> col=1, row=0).
        let click_xy = [
            cards_left + card_w + 10.0 + card_w * 0.5,
            top_y + card_h * 0.5,
        ];
        fb.cursor(click_xy, [1280, 720]);
        fb.click(false, true).expect("Zone Map card press");
        fb.draw(d, q, &target_tex, &audio_driver)
            .expect("render frame 2 processing press");
        fb.click(false, false).expect("Zone Map card release");
        fb.draw(d, q, &target_tex, &audio_driver)
            .expect("render frame 3 triggering fast-travel on card release");

        assert_eq!(
            fb.fernbank_zones.current_zone(),
            FernbankZone::WaterfallCliff,
            "clicking WaterfallCliff card in Zone Map must fast-travel to WaterfallCliff"
        );
        assert!(
            !fb.fernbank_show_zone_map,
            "clicking a Zone Map card must close the Zone Map"
        );
    }

    #[test]
    fn fernbank_gta_vi_driving_controls_terrain_collision_and_causal_field() {
        use crate::fernbank_zones::FernbankZone;
        let Some(mut fb) = open_showcase_view_with_flag("--fernbank") else {
            return;
        };

        // 1. F8 enters vehicle & sets fernbank_driving_occupied on Renderer so 3P skating actor is skipped.
        fb.keyboard(KeyCode::F8, true, false, None)
            .expect("F8 down");
        fb.keyboard(KeyCode::F8, false, false, None).expect("F8 up");
        assert!(fb.fernbank_vehicles.occupied);
        let (ref d, ref q, _fmt) = fb.scene_device.clone();
        let target_tex = crate::hyper_draw::target(d, 1280, 720);
        let audio_driver = foreplay_audio::CpalAudioDriver::new_virtual(48_000);
        fb.draw(d, q, &target_tex, &audio_driver)
            .expect("render while driving on F8");
        assert!(
            fb.renderer.is_fernbank_driving_occupied(),
            "Renderer must hide standing 3P actor while driving"
        );

        // 2. W moves forward along chase camera forward vector.
        let pos0 = fb.game.player.position;
        let (eye0, target0, _) = fb
            .fernbank_camera_override()
            .expect("driving chase camera override");
        let cam_fwd_xz = (target0 - eye0).with_y(0.0).normalize();
        fb.keyboard(KeyCode::KeyW, true, false, None)
            .expect("W down");
        for _ in 0..45 {
            fb.simulate(1. / 120.).expect("step W forward");
        }
        let disp_w = (fb.game.player.position - pos0).with_y(0.0).normalize();
        assert!(
            disp_w.dot(cam_fwd_xz) > 0.92,
            "W must accelerate along chase-camera forward (disp={disp_w:?}, cam={cam_fwd_xz:?})"
        );

        // 3. A turns LEFT (+X) and D turns RIGHT (-X) without steering lock.
        fb.keyboard(KeyCode::KeyA, true, false, None)
            .expect("A left down");
        for _ in 0..55 {
            fb.simulate(1. / 120.).expect("step A left");
        }
        fb.keyboard(KeyCode::KeyA, false, false, None)
            .expect("A left up");
        let fwd_left = fb.fernbank_vehicles.forward_vec();
        assert!(
            fwd_left[0] > 0.18,
            "A must turn vehicle LEFT toward +X (fwd={fwd_left:?})"
        );

        fb.keyboard(KeyCode::F8, true, false, None)
            .expect("F8 reset down");
        fb.keyboard(KeyCode::F8, false, false, None)
            .expect("F8 reset up");
        fb.keyboard(KeyCode::KeyW, true, false, None)
            .expect("W down");
        fb.keyboard(KeyCode::KeyD, true, false, None)
            .expect("D right down");
        for _ in 0..65 {
            fb.simulate(1. / 120.).expect("step D right");
        }
        fb.keyboard(KeyCode::KeyD, false, false, None)
            .expect("D right up");
        fb.keyboard(KeyCode::KeyW, false, false, None)
            .expect("W up");
        let fwd_right = fb.fernbank_vehicles.forward_vec();
        assert!(
            fwd_right[0] < -0.18,
            "D must turn vehicle RIGHT toward -X (fwd={fwd_right:?})"
        );

        // 4. Driving off-road on terrain + obstacle collision triggers crush, rebound, causal field, and trauma.
        fb.jump_to_fernbank_zone(FernbankZone::CoastalBay);
        let bay_pos = fb.game.player.position;
        fb.fernbank_vehicles.repair_and_reset();
        fb.fernbank_vehicles.position = [bay_pos.x, bay_pos.y + 0.55, bay_pos.z];
        fb.fernbank_vehicles.enter_vehicle();
        fb.keyboard(KeyCode::KeyW, true, false, None)
            .expect("W coastal down");
        let mut saw_terrain_tilt = false;
        for _ in 0..55 {
            fb.simulate(1. / 120.)
                .expect("step coastal offroad driving");
            if fb.fernbank_vehicles.pitch_rad.abs() > 1e-3
                || fb.fernbank_vehicles.roll_rad.abs() > 1e-3
            {
                saw_terrain_tilt = true;
            }
        }
        fb.keyboard(KeyCode::KeyW, false, false, None)
            .expect("W coastal up");
        assert!(
            fb.fernbank_vehicles.external_offroad,
            "CoastalBay terrain driving must mark offroad surface"
        );
        assert!(
            saw_terrain_tilt || fb.fernbank_vehicles.external_wheel_ground_y.is_some(),
            "offroad driving must consume 4-wheel terrain heights and respond to ground profile"
        );
        assert!(
            fb.renderer.active_fernbank_causal_splats() > 0,
            "offroad/drift driving must emit GPU causal field splats"
        );

        // Reset to F8 and slam Barrier 1 with W+Shift to verify impact shockwave + micro-realism trauma.
        fb.keyboard(KeyCode::F8, true, false, None)
            .expect("F8 down");
        fb.keyboard(KeyCode::F8, false, false, None).expect("F8 up");
        fb.keyboard(KeyCode::KeyW, true, false, None)
            .expect("W slam down");
        fb.keyboard(KeyCode::ShiftLeft, true, false, None)
            .expect("Shift slam down");
        for _ in 0..600 {
            fb.simulate(1. / 120.).expect("step F8 crash");
            if fb.fernbank_vehicles.damage.total_impacts > 0 {
                break;
            }
        }
        fb.keyboard(KeyCode::KeyW, false, false, None)
            .expect("W slam up");
        fb.keyboard(KeyCode::ShiftLeft, false, false, None)
            .expect("Shift slam up");
        assert!(fb.fernbank_vehicles.damage.total_impacts > 0);
        assert!(fb.fernbank_vehicles.damage.front_crush_peak > 0.0);
        assert!(
            fb.renderer.active_fernbank_causal_splats() > 0
                && fb.fernbank_micro.rage.camera_trauma > 0.0,
            "vehicle crash must spawn causal shockwave splats and micro-realism camera trauma (splats={}, trauma={})",
            fb.renderer.active_fernbank_causal_splats(),
            fb.fernbank_micro.rage.camera_trauma
        );

        // 5. KeyF dismounts and restores standing 3P actor visibility on next draw.
        fb.keyboard(KeyCode::KeyF, true, false, None)
            .expect("KeyF exit down");
        fb.keyboard(KeyCode::KeyF, false, false, None)
            .expect("KeyF exit up");
        fb.draw(d, q, &target_tex, &audio_driver)
            .expect("render after dismount");
        assert!(
            !fb.renderer.is_fernbank_driving_occupied(),
            "Renderer must restore standing 3P actor after KeyF dismount"
        );
    }

    #[test]
    fn hyper_demo_live_loop_ticks_and_renders_cleanly() {
        let handle = std::thread::Builder::new()
            .name("hyper-demo-live-test".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let archive = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../port_mounts/port-archives/hyper-gamedev-suite");
                if !archive.join("motion/native/manifest.json").is_file() {
                    return;
                }
                let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
                let Some(d) = gpu.device() else {
                    return;
                };
                let Some(q) = gpu.queue() else {
                    return;
                };

                // Direct interactive `--hyper showcase` (`isolated = false`, `walk = None`).
                let mut opts = Options::parse(&[
                    "foreplay-player".into(),
                    "--hyper".into(),
                    "showcase".into(),
                    "--mount".into(),
                    archive.to_string_lossy().into_owned(),
                    "--mute".into(),
                ])
                .expect("parse interactive showcase options");
                opts.isolated = false;
                let mut view = Box::new(
                    View::new(d, q, TextureFormat::Rgba8Unorm, opts)
                        .expect("create interactive View"),
                );
                assert_eq!(view.page, Page::Game);
                assert!(
                    view.hyper_demo.is_some(),
                    "interactive --hyper must initialize HyperDemoWorld"
                );
                let spawn_fwd = [view.game.player.yaw.sin(), -view.game.player.yaw.cos()];
                let (init_deer, init_snap) = view.build_hyper_demo_visual_frame();
                assert_eq!(init_deer.len(), 4);
                let pond_pos = init_snap.pond.as_ref().expect("pond").center;
                let boss_pos = init_snap.boss.as_ref().expect("boss").position;
                let bench_pos = init_snap.stations.first().expect("workbench").position;
                for (label, target) in [
                    ("pond", pond_pos),
                    ("boss", boss_pos),
                    ("workbench", bench_pos),
                ] {
                    let dx = target.x - view.hyper_demo_origin.x;
                    let dz = target.z - view.hyper_demo_origin.z;
                    let dot = dx * spawn_fwd[0] + dz * spawn_fwd[1];
                    assert!(
                        dot > 0.0,
                        "{label} must spawn ahead of Quinn's arrival sightline (dot={dot})"
                    );
                }
                assert_eq!(
                    view.hyper_demo.as_ref().unwrap().phase(),
                    DemoPhase::Playing
                );
                assert_eq!(
                    view.hyper_demo.as_ref().unwrap().deer_herd().len(),
                    4,
                    "HyperDemoWorld must spawn 4 deer around the pond"
                );
                assert!(view.hyper_demo.as_ref().unwrap().boss().is_some());
                assert_eq!(view.hyper_demo.as_ref().unwrap().gather_spots().len(), 8);

                let before_arrows = {
                    let demo = view.hyper_demo.as_ref().unwrap();
                    let ids = demo.ids();
                    demo.player_inventory().unwrap().count(ids.item_arrows)
                };

                // Exercise movement, sprint, melee, parry, bow, dodge, gather, craft, tonic controls.
                view.keyboard(KeyCode::KeyW, true, false, None)
                    .expect("W down");
                for _ in 0..4 {
                    view.simulate(1. / 60.).expect("step movement");
                }
                view.keyboard(KeyCode::KeyJ, true, false, None)
                    .expect("J light strike");
                view.keyboard(KeyCode::KeyJ, false, false, None)
                    .expect("J release");
                view.simulate(1. / 60.).expect("step light strike");
                view.keyboard(KeyCode::ShiftLeft, true, false, None)
                    .expect("Shift down");
                view.keyboard(KeyCode::KeyK, true, false, None)
                    .expect("K heavy strike");
                view.keyboard(KeyCode::KeyK, false, false, None)
                    .expect("K release");
                view.keyboard(KeyCode::ShiftLeft, false, false, None)
                    .expect("Shift release");
                view.simulate(1. / 60.).expect("step heavy strike");
                view.keyboard(KeyCode::KeyL, true, false, None)
                    .expect("L guard down");
                view.simulate(1. / 60.).expect("step guard");
                assert!(
                    view.hyper_demo
                        .as_ref()
                        .unwrap()
                        .player_combat()
                        .unwrap()
                        .defense
                        .blocking
                );
                view.keyboard(KeyCode::KeyL, false, false, None)
                    .expect("L guard up");
                view.simulate(1. / 60.).expect("release guard");
                view.keyboard(KeyCode::KeyB, true, false, None)
                    .expect("B bow down");
                view.keyboard(KeyCode::KeyB, false, false, None)
                    .expect("B bow up");
                view.simulate(1. / 60.).expect("step bow");
                view.keyboard(KeyCode::KeyC, true, false, None)
                    .expect("C dodge down");
                view.keyboard(KeyCode::KeyC, false, false, None)
                    .expect("C dodge up");
                view.simulate(1. / 60.).expect("step dodge");
                view.keyboard(KeyCode::KeyE, true, false, None)
                    .expect("E gather/use down");
                view.keyboard(KeyCode::KeyE, false, false, None)
                    .expect("E gather/use up");
                view.simulate(1. / 60.).expect("step gather");
                view.keyboard(KeyCode::KeyF, true, false, None)
                    .expect("F craft down");
                view.keyboard(KeyCode::KeyF, false, false, None)
                    .expect("F craft up");
                view.keyboard(KeyCode::KeyH, true, false, None)
                    .expect("H tonic down");
                view.keyboard(KeyCode::KeyH, false, false, None)
                    .expect("H tonic up");
                view.keyboard(KeyCode::KeyW, false, false, None)
                    .expect("W up");

                for _ in 0..12 {
                    view.simulate(1. / 60.).expect("step combat & ecosystem");
                }
                let after_arrows = {
                    let demo = view.hyper_demo.as_ref().unwrap();
                    let ids = demo.ids();
                    demo.player_inventory().unwrap().count(ids.item_arrows)
                };
                assert_eq!(
                    after_arrows + 1,
                    before_arrows,
                    "pressing B must fire a bow arrow from HyperDemoWorld inventory"
                );
                assert!(
                    view.build_hyper_demo_hud_state().is_some(),
                    "HUD state must be built for live HyperDemoWorld"
                );
                let (deer_poses, scene_snap) = view.build_hyper_demo_visual_frame();
                assert_eq!(deer_poses.len(), 4);
                assert!(scene_snap.pond.is_some());
                assert!(scene_snap.boss.is_some());
                assert_eq!(scene_snap.gather_spots.len(), 8);

                let target_tex = d.create_texture(&wgpu::TextureDescriptor {
                    label: Some("hyper_demo test target"),
                    size: wgpu::Extent3d {
                        width: 640,
                        height: 360,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let audio_driver = foreplay_audio::CpalAudioDriver::new_virtual(48_000);
                view.draw(d, q, &target_tex, &audio_driver)
                    .expect("HyperDemoWorld frame must render cleanly without wgpu/Metal errors");
                let px = crate::hyper_draw::pixels(d, q, &target_tex)
                    .expect("HyperDemoWorld render target must have non-uniform pixels");
                assert_eq!(px.len(), 640 * 360 * 4);
            })
            .expect("spawn hyper demo test thread");
        handle.join().expect("hyper_demo_live_loop thread panicked");
    }

    #[test]
    fn hyper_demo_stays_disabled_in_fernbank_isolated_and_walk_modes() {
        let handle = std::thread::Builder::new()
            .name("hyper-demo-isolation-test".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let archive = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../port_mounts/port-archives/hyper-gamedev-suite");
                if !archive.join("motion/native/manifest.json").is_file() {
                    return;
                }
                let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
                let Some(d) = gpu.device() else {
                    return;
                };
                let Some(q) = gpu.queue() else {
                    return;
                };

                let Some(fb) = open_showcase_view_with_flag("--fernbank") else {
                    return;
                };
                assert!(fb.hyper_demo.is_none());
                drop(fb);

                let mut isolated_opts = Options::parse(&[
                    "foreplay-player".into(),
                    "--hyper".into(),
                    "showcase".into(),
                    "--mount".into(),
                    archive.to_string_lossy().into_owned(),
                    "--mute".into(),
                ])
                .unwrap();
                isolated_opts.isolated = true;
                let isolated_view = Box::new(
                    View::new(d, q, TextureFormat::Rgba8Unorm, isolated_opts)
                        .expect("isolated View"),
                );
                assert!(isolated_view.hyper_demo.is_none());
            })
            .expect("spawn hyper demo isolation test thread");
        handle
            .join()
            .expect("hyper_demo_stays_disabled thread panicked");
    }
}
