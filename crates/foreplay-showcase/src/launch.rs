//! One entry point for games made from the Foreplay sandbox template.
//!
//! A game crate made with `fpkit new` calls [`run_project`] with its
//! `Game.fpproject` file. The same code backs the `suprasurfer_island`
//! binary, so the template and the showcase never drift apart.
//!
//! Modes, picked by [`LaunchOptions`]:
//! - play in a window (default),
//! - scripted run that saves PNG shots (`--play-script FILE --capture DIR`),
//! - still captures of the level's camera views (`--capture DIR` without `--play`).

use crate::play::app::{bench, run_script, PlayScript};
#[cfg(not(target_os = "hermit"))]
use crate::play::app::{run_window, WindowConfig};
use crate::play::game::IslandGame;
use crate::play::{Game, OverlayPass, PlayFrame, PlayInput};
use crate::{render::Renderer, scene::{Scene, SceneSystems}, views};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// What to run. Every field has a sensible default.
#[derive(Clone, Debug)]
pub struct LaunchOptions {
    pub play: bool,
    pub title: Option<String>,
    pub script: Option<PathBuf>,
    pub capture: Option<PathBuf>,
    pub export_map: Option<PathBuf>,
    pub views: Vec<String>,
    pub spawn: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub supersample: f32,
    pub render_scale: f32,
    /// Frame budget for dynamic resolution; `None` = fixed resolution.
    pub budget_ms: Option<f32>,
    pub bench_frames: u32,
    /// Gameplay plugins switched on (`None` = all of them).
    pub plugins: Option<Vec<String>>,
    /// Stock vehicle configured for the project.
    pub vehicle: String,
    /// Write evidence of the providers and assets loaded at startup.
    pub asset_receipt: Option<PathBuf>,
    /// Identity of the manifest read through the project entry point.
    #[doc(hidden)]
    pub project_manifest_sha256: Option<String>,
}

impl Default for LaunchOptions {
    fn default() -> Self {
        Self {
            play: false,
            title: None,
            script: None,
            capture: None,
            export_map: None,
            views: Vec::new(),
            spawn: "plaza".into(),
            width: None,
            height: None,
            supersample: 1.5,
            render_scale: 1.0,
            budget_ms: Some(1000.0 / 60.0),
            bench_frames: 0,
            plugins: None,
            vehicle: "k10".into(),
            asset_receipt: None,
            project_manifest_sha256: None,
        }
    }
}

impl LaunchOptions {
    pub(crate) fn selected(&self, id: &str) -> bool {
        self.plugins.as_ref().map_or(matches!(id, "flora" | "causeway" | "kotor-drive" | "rockforge"), |ids| ids.iter().any(|p| p == id))
    }

    fn scene_systems(&self) -> SceneSystems {
        SceneSystems {
            flora: self.selected("flora"),
            causeway: self.selected("causeway"),
            rockforge: self.selected("rockforge"),
        }
    }

    /// Apply command-line flags on top of `self` (unknown flags are reported and skipped).
    #[must_use]
    pub fn with_args(mut self, args: &[String]) -> Self {
        let mut i = 0;
        let val = |i: usize| -> String { args.get(i + 1).cloned().unwrap_or_else(|| panic!("{} needs a value", args[i])) };
        while i < args.len() {
            match args[i].as_str() {
                "--capture" => { self.capture = Some(PathBuf::from(val(i))); i += 1; }
                "--export-map" => { self.export_map = Some(PathBuf::from(val(i))); i += 1; }
                "--views" => { self.views = val(i).split(',').map(str::to_string).collect(); i += 1; }
                "--width" => { self.width = Some(val(i).parse().expect("--width")); i += 1; }
                "--height" => { self.height = Some(val(i).parse().expect("--height")); i += 1; }
                "--ss" => { self.supersample = val(i).parse().expect("--ss"); i += 1; }
                "--play" => self.play = true,
                "--still" => self.play = false,
                "--play-script" => { self.script = Some(PathBuf::from(val(i))); i += 1; }
                "--asset-receipt" => { self.asset_receipt = Some(PathBuf::from(val(i))); i += 1; }
                "--spawn" => { self.spawn = val(i); i += 1; }
                "--scale" => { self.render_scale = val(i).parse().expect("--scale"); i += 1; }
                "--budget-ms" => { self.budget_ms = Some(val(i).parse().expect("--budget-ms")); i += 1; }
                "--fixed-res" => self.budget_ms = None,
                "--bench" => { self.bench_frames = val(i).parse().expect("--bench"); i += 1; }
                // read by play::weather::WeatherSystem::from_args
                "--time" | "--time-scale" | "--weather" => i += 1,
                "--weather-cycle" => {}
                // read by render::visbuf::requested (visibility-buffer static geometry)
                "--visbuf" | "--no-visbuf" => {}
                other => eprintln!("[launch] ignoring argument {other}"),
            }
            i += 1;
        }
        self
    }
}

/// The `launch` block of a `Game.fpproject` file (see `templates/sandbox`).
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct ProjectLaunch {
    pub level: Option<String>,
    pub spawn: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub render_scale: Option<f32>,
    pub frame_budget_ms: Option<f32>,
    pub fixed_resolution: Option<bool>,
    pub vehicle: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct ProjectFile {
    name: String,
    launch: ProjectLaunch,
    /// Plugin ids resolved by `fpkit new` (see `plugins/*.fplugin`).
    plugins: Option<Vec<String>>,
}

/// Levels this runtime can host today. New levels register here.
pub const LEVELS: &[&str] = &["fernbank-island"];

/// Read `Game.fpproject`, apply command-line flags, and run. Plays in a window
/// unless the flags ask for a scripted run or still captures.
pub fn run_project(project: &Path, args: &[String]) -> Result<(), String> {
    let (name, level, o) = project_options(project, args)?;
    if o.capture.is_some() && o.script.is_none() && !args.iter().any(|a| a == "--play") {
        return run(&LaunchOptions { play: false, ..o });
    }
    eprintln!("[launch] {} on {}", if name.is_empty() { "game" } else { &name }, level);
    run(&o)
}

/// Read `Game.fpproject` and apply command-line flags on top: (game name,
/// level, options). Shared by [`run_project`] and embedded hosts.
pub fn project_options(project: &Path, args: &[String]) -> Result<(String, String, LaunchOptions), String> {
    let text = std::fs::read_to_string(project).map_err(|e| format!("{}: {e}", project.display()))?;
    let file: ProjectFile = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", project.display()))?;
    let l = file.launch;
    if let Some(level) = &l.level {
        if !LEVELS.contains(&level.as_str()) {
            return Err(format!("{}: level \"{level}\" is not one of {LEVELS:?}", project.display()));
        }
    }
    let mut o = LaunchOptions {
        play: true,
        title: (!file.name.is_empty()).then(|| file.name.clone()),
        ..Default::default()
    };
    if let Some(s) = l.spawn { o.spawn = s; }
    o.width = l.width;
    o.height = l.height;
    if let Some(s) = l.render_scale { o.render_scale = s; }
    if let Some(b) = l.frame_budget_ms { o.budget_ms = Some(b); }
    if l.fixed_resolution == Some(true) { o.budget_ms = None; }
    if let Some(vehicle) = l.vehicle {
        if vehicle != "k10" {
            return Err(format!("{}: unknown default vehicle {vehicle}", project.display()));
        }
        o.vehicle = vehicle;
    }
    o.plugins = file.plugins;

    let mut o = o.with_args(args);
    if o.asset_receipt.is_some() {
        o.project_manifest_sha256 = Some(foreplay_assets::fernbank_cook::sha256_hex(text.as_bytes()));
    }
    Ok((file.name, l.level.unwrap_or_else(|| LEVELS[0].to_string()), o))
}

/// The island scene for playing: plants pulled out as interactive flora.
pub(crate) fn play_scene(options: &LaunchOptions) -> Scene {
    let mut scene = Scene::build_with(options.scene_systems());
    crate::play::flora::extract(&mut scene);
    scene
}

/// Run with explicit options.
pub fn run(o: &LaunchOptions) -> Result<(), String> {
    let script = o.script.as_ref().map(|path| PlayScript::load(path)).transpose()?;
    let diagnostics_only = (o.asset_receipt.is_some() || o.export_map.is_some())
        && o.capture.is_none() && script.is_none();
    #[cfg(target_os = "hermit")]
    if o.play && !diagnostics_only && script.is_none() {
        return Err("live play on SexOS runs inside the host program (foreplay_showcase::play::host::HostSession)".into());
    }

    let playable = script.is_some() || o.play || (diagnostics_only && o.asset_receipt.is_some());
    let scene = Arc::new(if playable {
        play_scene(o)
    } else {
        Scene::build_with(o.scene_systems())
    });
    let game = if playable {
        Some(try_island_game(scene.clone(), o)?)
    } else {
        crate::asset_receipt::verify_scene(&scene, o)?;
        None
    };
    if let Some(path) = &o.export_map {
        crate::mapview::export_project_map(&scene, path, game.as_ref().map(|g| g.inner.avatar.pos))?;
    }
    if let Some(path) = &o.asset_receipt {
        crate::asset_receipt::write(path, &scene, o, game.as_ref())?;
    }
    if diagnostics_only {
        return Ok(());
    }

    if let Some(script) = script {
        let dir = o.capture.clone().unwrap_or_else(|| PathBuf::from("captures/play"));
        let (w, h) = (o.width.unwrap_or(960), o.height.unwrap_or(540));
        let mut r = Renderer::new(&scene).map_err(|e| format!("renderer: {e:?}"))?;
        let mut game = game.expect("scripted launch assembled a game");
        let t = std::time::Instant::now();
        let shots = run_script(&mut r, &mut game, &script, &dir, w, h, o.render_scale)?;
        let n = shots.len().max(1) as f32;
        eprintln!("[launch] {} shots in {:?}, mean frame {:.0} ms", shots.len(), t.elapsed(), shots.iter().map(|s| s.frame_ms).sum::<f32>() / n);
        if o.bench_frames > 0 {
            let t_end = script.ticks() as f32 / 120.0;
            let ms = bench(&mut r, &mut game, t_end, o.bench_frames, w, h, o.render_scale);
            let med = |mut v: Vec<f32>| {
                v.sort_by(f32::total_cmp);
                v[v.len() / 2]
            };
            eprintln!(
                "[launch] live bench {} frames @ {w}x{h} scale {}: first {:.0} ms, median {:.0} ms (CPU encode median {:.1} ms)",
                ms.len(), o.render_scale, ms[0].0, med(ms.iter().map(|m| m.0).collect()), med(ms.iter().map(|m| m.1).collect())
            );
        }
        return Ok(());
    }

    #[cfg(not(target_os = "hermit"))]
    if o.play {
        let game = game.expect("windowed launch assembled a game");
        let mut cfg = WindowConfig { width: o.width.unwrap_or(1600), height: o.height.unwrap_or(900), render_scale: o.render_scale, budget_ms: o.budget_ms, ..Default::default() };
        if let Some(title) = &o.title {
            cfg.title.clone_from(title);
        }
        return run_window(scene, game, cfg);
    }

    let (w, h) = (o.width.unwrap_or(1920), o.height.unwrap_or(1080));
    let dir = o.capture.clone().unwrap_or_else(|| PathBuf::from("captures"));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let t = std::time::Instant::now();
    let mut r = Renderer::new(&scene).map_err(|e| format!("renderer: {e:?}"))?;
    eprintln!("[launch] renderer ready {:?}", t.elapsed());
    for view in views::all(&scene.layout) {
        if !o.views.is_empty() && !o.views.iter().any(|f| view.name.contains(f.as_str())) {
            continue;
        }
        let t = std::time::Instant::now();
        let img = r.render(&view, w, h, o.supersample);
        let path = dir.join(format!("{}.png", view.name));
        img.save(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        eprintln!("[launch] {} in {:?}", path.display(), t.elapsed());
    }
    Ok(())
}

/// The island game with the project's plugin choices applied.
pub fn island_game(scene: Arc<Scene>, o: &LaunchOptions) -> PluginGate<IslandGame> {
    try_island_game(scene, o).unwrap_or_else(|error| panic!("{error}"))
}

pub(crate) fn try_island_game(scene: Arc<Scene>, o: &LaunchOptions) -> Result<PluginGate<IslandGame>, String> {
    crate::asset_receipt::verify_scene(&scene, o)?;
    let gate = PluginGate::new((), o.plugins.as_deref());
    let truck = gate.enabled("vehicles").then(|| {
        crate::play::drive::fit::load_k10().map_err(|error| format!("default {} vehicle: {error}", o.vehicle))
    }).transpose()?;
    let mut g = IslandGame::new_with_truck(scene, &o.spawn, truck);
    if gate.enabled("vehicles")
        && g.garage.default_k10().and_then(|i| g.garage.model(i)).is_none_or(|model| model.def.id != "k10")
    {
        return Err("Fernbank's required vehicle slot did not load the authored K10 and suspension".into());
    }
    if g.hero.body_model.is_none() {
        eprintln!("[assets] player body: andreas-sdf (legacy procedural stand-in)");
    }
    g.combat_enabled = gate.enabled("combat");
    if o.selected("kotor-drive") && gate.enabled("vehicles") {
        g.garage.enable_kotor_drive();
        if g.garage.cars.iter().any(|car| car.kotor_range().is_none()) {
            return Err("Fernbank requires Kotor Drive in the active garage".into());
        }
    }
    // Oxide survival vitals: on unless the project's plugin list leaves Oxide out
    if o.plugins.as_deref().is_none_or(|l| l.iter().any(|p| p == "oxide-mst" || p == "hyper-survival")) {
        g.enable_survival();
    }
    Ok(PluginGate { inner: g, on: gate.on })
}

/// Gameplay plugins whose player actions can be switched off per project.
/// Each maps to the buttons that start that activity.
pub const GATED_PLUGINS: &[&str] = &["wingsuit", "jetpack", "surf", "skate", "vehicles", "combat", "rpg-town", "first-person"];

/// Wraps a game and drops the buttons of plugins the project left out, so a
/// project with `"plugins": [...]` only offers the activities it lists.
/// `combat` is not gated here (its mouse buttons and R/Q also steer the board
/// and right cars): [`island_game`] switches it off inside the game instead.
pub struct PluginGate<G> {
    pub inner: G,
    on: [bool; 8],
}

impl<G> PluginGate<G> {
    /// `plugins = None` keeps everything on.
    pub fn new(inner: G, plugins: Option<&[String]>) -> Self {
        let mut on = [true; 8];
        if let Some(list) = plugins {
            for (i, id) in GATED_PLUGINS.iter().enumerate() {
                on[i] = list.iter().any(|p| p == id);
            }
        }
        Self { inner, on }
    }

    /// True if the plugin is on (ids outside [`GATED_PLUGINS`] are always on).
    #[must_use]
    pub fn enabled(&self, id: &str) -> bool {
        GATED_PLUGINS.iter().position(|g| *g == id).is_none_or(|i| self.on[i])
    }

}

impl<G: Game> PluginGate<G> {
    fn filter(&self, i: &PlayInput) -> PlayInput {
        let mut i = *i;
        let [wing, jet, surf, skate, cars, _combat, rpg, fp] = self.on;
        i.wingsuit &= wing;
        i.jetpack &= jet;
        i.surf &= surf;
        i.skate &= skate;
        i.vehicle &= cars;
        // number keys stay: they pick weapons as well as dialogue lines
        i.interact &= rpg;
        i.inventory &= rpg;
        i.toggle_view &= fp;
        i
    }
}

impl<G: Game> Game for PluginGate<G> {
    fn step_120hz(&mut self, input: &PlayInput, t: f32) {
        let i = self.filter(input);
        self.inner.step_120hz(&i, t);
    }
    fn frame(&mut self, alpha: f32, t: f32) -> PlayFrame {
        self.inner.frame(alpha, t)
    }
    fn overlays(&mut self) -> Vec<&mut dyn OverlayPass> {
        self.inner.overlays()
    }
    fn frame_stats(&mut self, fps: f32, frame_ms: f32, render_scale: f32) {
        self.inner.frame_stats(fps, frame_ms, render_scale);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rec(Vec<PlayInput>);
    impl Game for Rec {
        fn step_120hz(&mut self, input: &PlayInput, _t: f32) {
            self.0.push(*input);
        }
        fn frame(&mut self, _alpha: f32, _t: f32) -> PlayFrame {
            unreachable!()
        }
        fn overlays(&mut self) -> Vec<&mut dyn OverlayPass> {
            Vec::new()
        }
    }

    #[test]
    fn left_out_plugins_lose_their_buttons() {
        let list = vec!["skate".to_string(), "rpg-town".to_string()];
        let mut g = PluginGate::new(Rec(Vec::new()), Some(&list));
        let all = PlayInput { skate: true, jetpack: true, wingsuit: true, vehicle: true, fire: true, aim: true, melee: true, reload: true, interact: true, choice: 2, jump: true, ..Default::default() };
        g.step_120hz(&all, 0.0);
        let i = g.inner.0[0];
        assert!(i.skate && i.jump && i.interact);
        assert!(!i.jetpack && !i.wingsuit && !i.vehicle);
        // combat is switched off inside the game, so the shared buttons survive
        assert!(i.fire && i.aim && i.melee && i.reload && i.choice == 2);
        assert!(g.enabled("skate") && !g.enabled("jetpack") && !g.enabled("combat") && g.enabled("neptune-water"));
        let list = vec!["skate".to_string()];
        let mut g = PluginGate::new(Rec(Vec::new()), Some(&list));
        g.step_120hz(&all, 0.0);
        assert!(!g.inner.0[0].interact && !g.inner.0[0].inventory && g.inner.0[0].choice == 2);
    }

    #[test]
    fn every_gated_id_is_a_catalog_plugin() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins");
        for id in GATED_PLUGINS {
            assert!(dir.join(format!("{id}.fplugin")).is_file(), "plugins/{id}.fplugin missing: the gate would switch it off for every project");
        }
    }

    #[test]
    fn no_list_keeps_everything() {
        let mut g = PluginGate::new(Rec(Vec::new()), None);
        g.step_120hz(&PlayInput { jetpack: true, vehicle: true, ..Default::default() }, 0.0);
        assert!(g.inner.0[0].jetpack && g.inner.0[0].vehicle);
    }

    #[test]
    fn project_file_parses() {
        let f: ProjectFile = serde_json::from_str(r#"{"name":"x","launch":{"spawn":"harbor","fixed_resolution":true},"plugins":["skate"]}"#).unwrap();
        assert_eq!(f.launch.spawn.as_deref(), Some("harbor"));
        assert_eq!(f.plugins.unwrap(), vec!["skate".to_string()]);
    }
}
