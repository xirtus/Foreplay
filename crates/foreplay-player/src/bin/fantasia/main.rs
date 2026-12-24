// SPDX-License-Identifier: MPL-2.0
//! Native Fantasia Boughward game and route-verification entry point.

mod audio;
mod environment;
mod gameflow;
mod material;
mod mesh;
mod native;
mod replay;
mod route_recipe;
mod scene;
mod traveler;
mod traversal;

use bevy_math::{Quat, Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_ir::{
    IrScene, IrValue,
    project::{InputBinding, ProjectSettingsIr},
};
use foreplay_platform::save_slot::SaveSlot;
use gameflow::{GameFlow, MenuInput, RouteSignals};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};
use traversal::{Course, Input, Mode, Player, TICK_SECONDS};
use winit::keyboard::KeyCode::{self, *};

const TITLE: &str = "Fantasia · The Boughward";
const PROJECT: &str = include_str!("../../../../../templates/fantasia-boughward/project.foreplay");
const FSCN: &str = include_str!("../../../../../templates/fantasia-boughward/boughward.fscn");

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub material: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    Forward,
    Back,
    Left,
    Right,
    Jump,
    Flight,
    Boost,
    Glide,
    Descend,
    Brake,
    Grab,
    Recover,
}

const ACTIONS: [(Action, &str); 12] = [
    (Action::Forward, "move_forward"),
    (Action::Back, "move_back"),
    (Action::Left, "move_left"),
    (Action::Right, "move_right"),
    (Action::Jump, "jump"),
    (Action::Flight, "flight"),
    (Action::Boost, "boost"),
    (Action::Glide, "glide"),
    (Action::Descend, "descend"),
    (Action::Brake, "brake"),
    (Action::Grab, "grab"),
    (Action::Recover, "recover"),
];

fn physical_keys(name: &str) -> &[KeyCode] {
    match name {
        "A" => &[KeyA],
        "B" => &[KeyB],
        "C" => &[KeyC],
        "D" => &[KeyD],
        "E" => &[KeyE],
        "F" => &[KeyF],
        "G" => &[KeyG],
        "H" => &[KeyH],
        "I" => &[KeyI],
        "J" => &[KeyJ],
        "K" => &[KeyK],
        "L" => &[KeyL],
        "M" => &[KeyM],
        "N" => &[KeyN],
        "O" => &[KeyO],
        "Q" => &[KeyQ],
        "R" => &[KeyR],
        "S" => &[KeyS],
        "T" => &[KeyT],
        "U" => &[KeyU],
        "W" => &[KeyW],
        "X" => &[KeyX],
        "Y" => &[KeyY],
        "Z" => &[KeyZ],
        "Space" => &[Space],
        "Shift" => &[ShiftLeft, ShiftRight],
        "Alt" => &[AltLeft, AltRight],
        "Control" => &[ControlLeft, ControlRight],
        _ => &[],
    }
}

struct Settings {
    width: u32,
    height: u32,
    fov: f32,
    fog: f32,
    solar_hour: f32,
    bindings: HashMap<KeyCode, Action>,
    course: Course,
}

impl Settings {
    fn load(path: Option<&Path>) -> Result<Self, String> {
        let (project, scene) = if let Some(path) = path {
            let source =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let project = ProjectSettingsIr::from_toml_str(&source)?;
            let scene_path = project.main_scene_path(path)?;
            let scene = std::fs::read_to_string(&scene_path)
                .map_err(|e| format!("{}: {e}", scene_path.display()))?;
            (project, scene)
        } else {
            (ProjectSettingsIr::from_toml_str(PROJECT)?, FSCN.to_owned())
        };
        if project.physics_ticks_per_second != 120 {
            return Err("Fantasia requires a 120 Hz simulation".into());
        }
        let scene = IrScene::from_fscn_str(&scene).map_err(|e| e.to_string())?;
        let number = |class: &str, property: &str, min: f32, max: f32| {
            let value = scene
                .nodes
                .values()
                .find(|node| node.class_name == class)
                .and_then(|node| node.properties.get(property));
            let result = match value {
                Some(IrValue::F64(n)) => *n as f32,
                Some(IrValue::I64(n)) => *n as f32,
                _ => return Err(format!("Missing {class}.{property}")),
            };
            (min..=max)
                .contains(&result)
                .then_some(result)
                .ok_or_else(|| format!("{class}.{property} must be between {min} and {max}"))
        };
        let mut bindings = HashMap::new();
        for (action, name) in ACTIONS {
            let keys: Vec<_> = project
                .input_map
                .bindings_for(name)
                .iter()
                .flat_map(|binding| match binding {
                    InputBinding::Key { keycode } => physical_keys(keycode),
                    _ => &[],
                })
                .copied()
                .collect();
            if keys.is_empty() {
                return Err(format!(
                    "Fantasia input action {name} needs a supported keyboard binding"
                ));
            }
            for key in keys {
                if let Some(previous) = bindings.insert(key, action)
                    && previous != action
                {
                    return Err(format!("Duplicate Fantasia input key {key:?}"));
                }
            }
        }
        Ok(Self {
            width: project.window_width.clamp(640, 3840),
            height: project.window_height.clamp(400, 2160),
            fov: number("Camera3D", "fov", 45.0, 100.0)?.to_radians(),
            fog: number("WorldEnvironment", "fog_density", 0.0, 0.08)?,
            solar_hour: number("WorldEnvironment", "solar_time_hours", 0.0, 24.0)?,
            bindings,
            course: route_recipe::from_scene(&scene)?,
        })
    }
}

#[derive(Default)]
struct Keys {
    down: std::collections::HashSet<KeyCode>,
    edges: u16,
}

impl Keys {
    fn update(&mut self, bindings: &HashMap<KeyCode, Action>, key: KeyCode, pressed: bool) {
        if pressed
            && self.down.insert(key)
            && let Some(action) = bindings.get(&key)
        {
            self.edges |= 1 << (*action as u32);
        }
        if !pressed {
            self.down.remove(&key);
        }
    }

    fn action(&self, bindings: &HashMap<KeyCode, Action>, action: Action) -> bool {
        self.down
            .iter()
            .any(|key| bindings.get(key) == Some(&action))
    }
}

struct Game {
    settings: Settings,
    course: Course,
    player: Player,
    geometry: mesh::CookedMesh,
    asset_root: Option<PathBuf>,
    bark: Option<material::Bark>,
    traveler: Option<traveler::Traveler>,
    flow: GameFlow,
    keys: Keys,
    look: Vec2,
    camera_up: Vec3,
    third_person: bool,
    clean_capture: bool,
    elapsed: f32,
    save_notice: Option<String>,
}

impl Game {
    fn new(settings: Settings, save: bool) -> Self {
        let mut course = settings.course.clone();
        let geometry = mesh::CookedMesh::cook(&environment::build(&mut course));
        let player = Player::new(&course);
        let (mut flow, save_notice) = if save {
            SaveSlot::user("Fantasia", "boughward")
                .and_then(|slot| GameFlow::new(Some(slot)))
                .map_or_else(
                    |e| (GameFlow::session(), Some(format!("Save unavailable · {e}"))),
                    |flow| (flow, None),
                )
        } else {
            (GameFlow::session(), None)
        };
        flow.seed_solar_hour(settings.solar_hour);
        Self {
            settings,
            course,
            player,
            geometry,
            asset_root: None,
            bark: None,
            traveler: None,
            flow,
            keys: Keys::default(),
            look: Vec2::ZERO,
            camera_up: Vec3::Y,
            third_person: false,
            clean_capture: false,
            elapsed: 0.0,
            save_notice,
        }
    }

    fn interrupt(&mut self) {
        self.keys = Keys::default();
    }

    fn input(&mut self, key: KeyCode, pressed: bool) {
        if !pressed {
            self.keys.update(&self.settings.bindings, key, false);
            return;
        }
        let menu = match (key, self.flow.is_open()) {
            (Tab, _) => Some(MenuInput::Toggle),
            (Escape, true) => Some(MenuInput::Close),
            (ArrowLeft, true) => Some(MenuInput::Previous),
            (ArrowRight, true) => Some(MenuInput::Next),
            (ArrowDown, true) => Some(MenuInput::AdjustDown),
            (ArrowUp, true) => Some(MenuInput::AdjustUp),
            _ => None,
        };
        if let Some(menu) = menu {
            let result = self.flow.key(menu);
            self.note_save(result);
            self.interrupt();
        } else if !self.flow.is_open() {
            if key == KeyV {
                self.third_person = self.traveler.is_some() && !self.third_person;
            } else {
                self.keys.update(&self.settings.bindings, key, true);
            }
        }
    }

    fn mouse(&mut self, dx: f32, dy: f32) {
        if !self.flow.is_open() {
            self.look.x = (self.look.x + dx * 0.0023).rem_euclid(std::f32::consts::TAU);
            self.look.y = (self.look.y - dy * 0.0023).clamp(-1.35, 1.35);
        }
    }

    fn tick(&mut self) {
        if self.flow.is_open() {
            return;
        }
        let a = |action| self.keys.action(&self.settings.bindings, action);
        let raw = |key| self.keys.down.contains(&key) as u8 as f32;
        self.look.x += (raw(ArrowRight) - raw(ArrowLeft)) * TICK_SECONDS * 1.8;
        self.look.y =
            (self.look.y + (raw(ArrowUp) - raw(ArrowDown)) * TICK_SECONDS * 1.4).clamp(-1.35, 1.35);
        let edge = |action: Action| self.keys.edges & (1 << action as u32) != 0;
        let input = Input {
            move_axis: Vec2::new(
                a(Action::Right) as u8 as f32 - a(Action::Left) as u8 as f32,
                a(Action::Forward) as u8 as f32 - a(Action::Back) as u8 as f32,
            ),
            look_yaw: self.look.x,
            look_pitch: self.look.y,
            flight: edge(Action::Flight),
            jump: edge(Action::Jump),
            ascend: a(Action::Jump),
            descend: a(Action::Descend),
            glide: a(Action::Glide),
            boost: a(Action::Boost),
            brake: a(Action::Brake),
            grab: a(Action::Grab),
            reset: edge(Action::Recover),
        };
        self.keys.edges = 0;
        self.step(input);
    }

    fn step(&mut self, input: Input) {
        let previous_resets = self.player.progress.resets;
        self.player.tick(&self.course, input);
        if input.reset || self.player.progress.resets != previous_resets {
            self.look = Vec2::ZERO;
            self.camera_up = Vec3::Y;
            self.flow.restart();
        } else {
            self.look = Vec2::new(input.look_yaw, input.look_pitch);
        }
        let progress = &self.player.progress;
        let signals = RouteSignals {
            reached_branch: progress.branch_walked,
            passed_windway: progress.windway_crossed,
            caught_vine: progress.route_rail_caught,
            reached_house: progress.reached_house,
        };
        let result = self.flow.observe(signals);
        self.note_save(result);
        let waypoint = match self.flow.stage() {
            gameflow::RouteStage::Branch => self.course.branch_center(0.55),
            gameflow::RouteStage::Windway => self.course.windway.center,
            gameflow::RouteStage::Vine => self.course.rail.points()[0],
            gameflow::RouteStage::Landing | gameflow::RouteStage::Complete => {
                self.course.houses[1].center
            }
        };
        self.flow.point_to(self.player.feet, self.look.x, waypoint);
        self.elapsed += TICK_SECONDS;
        self.update_camera_up();
    }

    fn note_save(&mut self, result: std::io::Result<()>) {
        if let Err(error) = result {
            self.save_notice = Some(format!("Could not write the route record · {error}"));
        }
    }

    fn forward(&self) -> Vec3 {
        let (s, c) = self.look.x.sin_cos();
        let (pitch, level) = self.look.y.sin_cos();
        Vec3::new(s * level, pitch, c * level)
    }

    fn update_camera_up(&mut self) {
        let forward = self.forward();
        let up = if self.flow.reduced_roll() {
            Vec3::Y
        } else {
            self.player.up
        };
        let planar = |v: Vec3| (v - forward * v.dot(forward)).normalize_or_zero();
        let current = planar(self.camera_up);
        let desired = planar(up);
        if desired != Vec3::ZERO && current != Vec3::ZERO {
            let angle = forward
                .dot(current.cross(desired))
                .atan2(current.dot(desired));
            self.camera_up = Quat::from_axis_angle(forward, angle * 0.05) * current;
        } else {
            self.camera_up = planar(Vec3::Y);
        }
    }

    fn camera(&self) -> (Vec3, Vec3, Vec3) {
        let forward = self.forward();
        let head = self.player.feet + self.player.up * (traversal::PLAYER_HEIGHT - 0.08);
        if self.third_person {
            let third = head + self.camera_up * 1.15 - forward * 4.0;
            let arm = third - head;
            let clear = self.course.solids.iter().fold(1.0f32, |best, solid| {
                best.min(camera_collision(
                    head,
                    arm,
                    solid.min - Vec3::splat(0.12),
                    solid.max + Vec3::splat(0.12),
                ))
            });
            let eye = head + arm * (clear - (1.0 - clear).min(0.16)).max(0.04);
            (
                eye,
                (head + forward * 5.0 - eye).normalize(),
                self.camera_up,
            )
        } else {
            (head, forward, self.camera_up)
        }
    }
}

fn camera_collision(p: Vec3, ray: Vec3, min: Vec3, max: Vec3) -> f32 {
    let mut enter = 0.0f32;
    let mut exit = 1.0f32;
    for i in 0..3 {
        if ray[i].abs() < 1.0e-5 {
            if p[i] < min[i] || p[i] > max[i] {
                return 1.0;
            }
        } else {
            let a = (min[i] - p[i]) / ray[i];
            let b = (max[i] - p[i]) / ray[i];
            enter = enter.max(a.min(b));
            exit = exit.min(a.max(b));
            if enter > exit {
                return 1.0;
            }
        }
    }
    enter
}

fn main() -> Result<(), String> {
    let mut command = native::Command::Play;
    let mut project = None;
    let mut assets = None;
    let mut use_scan = false;
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--project") if project.is_none() => {
                project = Some(PathBuf::from(
                    args.next().ok_or("--project needs a file path")?,
                ));
            }
            Some("--assets") if assets.is_none() => {
                assets = Some(PathBuf::from(
                    args.next().ok_or("--assets needs a directory path")?,
                ));
            }
            Some("--bark-scan") if !use_scan => use_scan = true,
            Some("--compare-bark") if matches!(command, native::Command::Play) => {
                command = native::Command::CompareBark(PathBuf::from(
                    args.next()
                        .ok_or("--compare-bark needs an output directory")?,
                ));
            }
            Some("--verify") if matches!(command, native::Command::Play) => {
                command = native::Command::Verify
            }
            Some("--smoke") if matches!(command, native::Command::Play) => {
                command = native::Command::Smoke
            }
            Some("--capture") if matches!(command, native::Command::Play) => {
                command = native::Command::Capture(PathBuf::from(
                    args.next().ok_or("--capture needs a directory")?,
                ));
            }
            Some("--help" | "-h") => {
                println!(
                    "fantasia [--project project.foreplay] [--assets DIR] [--bark-scan] [--verify | --smoke | --capture DIR | --compare-bark DIR]\nWASD move · mouse/arrows look · Space jump/climb · F wings · Shift boost · Alt glide\nC descend · Ctrl brake · T grab vine · Tab astrolabe · V camera · R recover · Esc release mouse"
                );
                return Ok(());
            }
            _ => return Err(format!("Unknown or repeated option {arg:?}. See --help.")),
        }
    }
    let asset_root = resolve_assets(assets)?;
    if let native::Command::CompareBark(directory) = command {
        let root = asset_root
            .as_deref()
            .ok_or("Bark comparison needs the browser's reference maps. Use --assets DIR.")?;
        return material::compare(root, &directory);
    }
    let settings = Settings::load(project.as_deref())?;
    let mut game = Game::new(settings, matches!(command, native::Command::Play));
    game.asset_root = asset_root;
    native::run(game, command, use_scan)
}

fn resolve_assets(explicit: Option<PathBuf>) -> Result<Option<PathBuf>, String> {
    if let Some(path) =
        explicit.or_else(|| std::env::var_os("FANTASIA_ASSETS_DIR").map(PathBuf::from))
    {
        return path
            .canonicalize()
            .map_err(|error| format!("Fantasia assets {}: {error}", path.display()))
            .and_then(|real| {
                real.is_dir()
                    .then_some(Some(real))
                    .ok_or_else(|| "Fantasia --assets must name a directory".into())
            });
    }
    let development_assets =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../j3games/fantasia/public/assets");
    Ok(development_assets
        .canonicalize()
        .ok()
        .filter(|path| path.is_dir()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn editable_profile_binds_route_controls() {
        let settings = Settings::load(None).unwrap();
        assert!(settings.bindings.get(&KeyW) == Some(&Action::Forward));
        assert!(settings.bindings.get(&KeyT) == Some(&Action::Grab));
        assert!(settings.fog > 0.0);
    }

    #[test]
    fn keyboard_inspect_and_focus_interrupt_clear_motion() {
        let mut game = Game::new(Settings::load(None).unwrap(), false);
        let start = game.player.feet;
        game.input(KeyW, true);
        for _ in 0..36 {
            game.tick();
        }
        let walking = game.player.feet;
        assert!(walking.z > start.z + 0.2);

        game.input(Tab, true);
        game.input(KeyF, true);
        game.input(KeyR, true);
        for _ in 0..36 {
            game.tick();
        }
        assert_eq!(game.player.feet, walking);
        assert!(game.flow.is_open());

        game.input(Escape, true);
        game.interrupt();
        for _ in 0..60 {
            game.tick();
        }
        assert!(!game.flow.is_open());
        assert!(game.player.feet.z - walking.z < 0.55);
        assert_eq!(game.player.progress.resets, 0);
        assert_eq!(game.player.mode, Mode::Walking);
    }
}
