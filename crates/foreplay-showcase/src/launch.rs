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

mod startup;
pub(crate) use startup::IslandStart;

use crate::play::app::{bench, run_prepared_script, PlayScript};
#[cfg(not(target_os = "hermit"))]
use crate::play::app::{run_window_with, WindowConfig};
use crate::play::game::IslandGame;
use crate::play::{Game, OverlayPass, PlayFrame, PlayInput};
use crate::{render::{Renderer, View}, scene::Scene, views};
use bevy_math::Vec3;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// What to run. Every field has a sensible default.
#[derive(Clone, Debug)]
pub struct LaunchOptions {
    pub play: bool,
    pub verify_kotor: bool,
    pub verify_kotor_bay: bool,
    pub kotor_film: bool,
    pub script: Option<PathBuf>,
    pub capture: Option<PathBuf>,
    pub views: Vec<String>,
    /// One of [`LEVELS`].
    pub level: String,
    pub spawn: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub supersample: f32,
    pub render_scale: f32,
    /// Frame budget for dynamic resolution; `None` = fixed resolution.
    pub budget_ms: Option<f32>,
    pub bench_frames: u32,
    /// Still captures: this many frames of each view at 24 a second, instead of one picture.
    pub film_frames: u32,
    /// The game's starting graphics (see [`crate::settings`]).
    pub graphics: crate::settings::GraphicsSettings,
    /// Changes to them from `--set`, such as `falls=clumps,floor=full`.
    pub graphics_set: String,
    /// Gameplay plugins switched on (`None` = all of them).
    pub plugins: Option<Vec<String>>,
}

impl Default for LaunchOptions {
    fn default() -> Self {
        Self {
            play: true,
            verify_kotor: false,
            verify_kotor_bay: false,
            kotor_film: false,
            script: None,
            capture: None,
            views: Vec::new(),
            level: DEFAULT_LEVEL.into(),
            spawn: DEFAULT_SPAWN.into(),
            width: None,
            height: None,
            supersample: 1.5,
            render_scale: 1.0,
            budget_ms: Some(1000.0 / 60.0),
            bench_frames: 0,
            film_frames: 0,
            graphics: Default::default(),
            graphics_set: String::new(),
            plugins: None,
        }
    }
}

impl LaunchOptions {
    /// Graphics for captures and scripts: the player's saved choices are left out, so pictures
    /// come out the same everywhere.
    pub fn fixed_graphics(&self) -> Result<crate::settings::GraphicsSettings, String> {
        self.changed(self.graphics)
    }

    /// The settings panel for live play, with the player's saved choices.
    pub fn live_panel(&self) -> Result<crate::settings::SettingsPanel, String> {
        use crate::settings::{GraphicsSettings, SettingsPanel, settings_file};
        let file = settings_file();
        let kept = file.as_deref().and_then(GraphicsSettings::load).unwrap_or(self.graphics);
        Ok(SettingsPanel::new(self.changed(kept)?, file))
    }

    fn changed(&self, g: crate::settings::GraphicsSettings) -> Result<crate::settings::GraphicsSettings, String> {
        let mut g = g.with_env();
        g.set(&self.graphics_set)?;
        Ok(g)
    }

    /// Apply command-line flags on top of `self` (unknown flags are reported and skipped).
    #[must_use]
    pub fn with_args(mut self, args: &[String]) -> Self {
        let mut i = 0;
        let mut mode = None;
        let mut spawn = None;
        let val = |i: usize| -> String { args.get(i + 1).cloned().unwrap_or_else(|| panic!("{} needs a value", args[i])) };
        while i < args.len() {
            match args[i].as_str() {
                "--capture" => { self.capture = Some(PathBuf::from(val(i))); i += 1; }
                "--views" => { self.views = val(i).split(',').map(str::to_string).collect(); i += 1; }
                "--width" => { self.width = Some(val(i).parse().expect("--width")); i += 1; }
                "--height" => { self.height = Some(val(i).parse().expect("--height")); i += 1; }
                "--ss" => { self.supersample = val(i).parse().expect("--ss"); i += 1; }
                "--verify-kotor" => self.verify_kotor = true,
                "--verify-kotor-bay" => self.verify_kotor_bay = true,
                "--kotor-film" => self.kotor_film = true,
                "--play" => mode = Some(true),
                "--still" => mode = Some(false),
                "--play-script" => { self.script = Some(PathBuf::from(val(i))); i += 1; }
                "--level" => {
                    let level = val(i);
                    if level != self.level {
                        self.spawn = default_spawn(&level).into();
                        self.level = level;
                    }
                    i += 1;
                }
                "--spawn" => { spawn = Some(val(i)); i += 1; }
                "--scale" => { self.render_scale = val(i).parse().expect("--scale"); i += 1; }
                "--budget-ms" => { self.budget_ms = Some(val(i).parse().expect("--budget-ms")); i += 1; }
                "--set" => { self.graphics_set = [self.graphics_set, val(i)].join(","); i += 1; }
                "--film" => { self.film_frames = val(i).parse().expect("--film"); i += 1; }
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
        if let Some(s) = spawn {
            self.spawn = s;
        }
        // An explicit mode wins regardless of the order of the flags.
        self.play = mode.unwrap_or(self.play && self.capture.is_none() && self.views.is_empty() && self.film_frames == 0);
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
    /// The game's own starting graphics; what the player changes wins.
    pub graphics: crate::settings::GraphicsSettings,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct ProjectFile {
    name: String,
    launch: ProjectLaunch,
    /// Plugin ids resolved by `fpkit new` (see `plugins/*.fplugin`).
    plugins: Option<Vec<String>>,
}

/// The sandbox template and a project without a launch block start together.
pub const DEFAULT_LEVEL: &str = "trail-island";
pub const DEFAULT_SPAWN: &str = "trail";

fn default_spawn(level: &str) -> &'static str {
    match level {
        DEFAULT_LEVEL => DEFAULT_SPAWN,
        "kotor-vrmac" => "driver",
        "kotor-bay" => "old-town",
        _ => "plaza",
    }
}

/// Levels this runtime can host today. New levels register here.
/// `trail-island` is where new games start: TerrainForge land with dirt roads, bike trails and
/// climbing ledges around the town and the harbour (`wild.rs`).
pub const LEVELS: &[&str] = &[DEFAULT_LEVEL, "fernbank-island", "kotor-vrmac", "kotor-bay"];

/// The ground, roads and landmarks of a level. Unknown names give Fernbank Island.
pub fn level_layout(level: &str) -> crate::layout::Layout {
    level_layout_while(level, &|| true).expect("unconditional level layout")
}

pub(crate) fn level_layout_while(level: &str, wanted: &(dyn Fn() -> bool + Sync)) -> Option<crate::layout::Layout> {
    if level == DEFAULT_LEVEL { crate::wild::layout_while(1, wanted) } else { crate::layout::Layout::new_while(wanted) }
}

/// Read `Game.fpproject`, apply command-line flags, and run. Plays in a window
/// unless the flags ask for a scripted run or still captures.
pub fn run_project(project: &Path, args: &[String]) -> Result<(), String> {
    let (name, level, o) = project_options(project, args)?;
    eprintln!("[launch] {} on {}", if name.is_empty() { "game" } else { &name }, level);
    run(&o)
}

/// Read `Game.fpproject` and apply command-line flags on top: (game name,
/// level, options). Shared by [`run_project`] and embedded hosts.
pub fn project_options(project: &Path, args: &[String]) -> Result<(String, String, LaunchOptions), String> {
    let text = std::fs::read_to_string(project).map_err(|e| format!("{}: {e}", project.display()))?;
    let file: ProjectFile = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", project.display()))?;
    resolve_project(file, args).map_err(|e| format!("{}: {e}", project.display()))
}

fn resolve_project(file: ProjectFile, args: &[String]) -> Result<(String, String, LaunchOptions), String> {
    let l = file.launch;
    if let Some(level) = &l.level {
        if !LEVELS.contains(&level.as_str()) {
            return Err(format!("level \"{level}\" is not one of {LEVELS:?}"));
        }
    }
    let mut o = LaunchOptions::default();
    if let Some(level) = l.level {
        o.spawn = default_spawn(&level).into();
        o.level = level;
    }
    if let Some(s) = l.spawn { o.spawn = s; }
    o.graphics = l.graphics;
    o.width = l.width;
    o.height = l.height;
    if let Some(s) = l.render_scale { o.render_scale = s; }
    if let Some(b) = l.frame_budget_ms { o.budget_ms = Some(b); }
    if l.fixed_resolution == Some(true) { o.budget_ms = None; }
    o.plugins = file.plugins;
    let o = o.with_args(args);
    Ok((file.name, o.level.clone(), o))
}

/// Run with explicit options.
pub fn run(o: &LaunchOptions) -> Result<(), String> {
    if !LEVELS.contains(&o.level.as_str()) {
        return Err(format!("level \"{}\" is not one of {LEVELS:?}", o.level));
    }
    match o.level.as_str() {
        "kotor-vrmac" => return crate::kotor::run(o),
        "kotor-bay" => return crate::kotor_bay::run(o),
        _ if o.verify_kotor || o.kotor_film || o.verify_kotor_bay => return Err("Kotor replay and film flags require a Kotor project".into()),
        _ => {}
    }
    if let Some(path) = &o.script {
        let script = PlayScript::load(path)?;
        let dir = o.capture.clone().unwrap_or_else(|| PathBuf::from("captures/play"));
        let (w, h) = (o.width.unwrap_or(960), o.height.unwrap_or(540));
        crate::gpu_skin::enable_from_env();
        let mut start = IslandStart::begin(o, o.fixed_graphics()?);
        // FP_NEAR=80: only what is within so many metres of the start, for little memory
        if let Some(r) = std::env::var("FP_NEAR").ok().and_then(|r| r.parse().ok()) {
            let lay = &start.layout;
            let field = match o.spawn.as_str() {
                "hockey" => lay.rink,
                "roller" => lay.court,
                "soccer" => lay.pitch,
                _ => None,
            };
            let at = field.map(|f| f.at).or_else(|| Some(crate::play::game::spawn_point(lay, &o.spawn)?.0)).unwrap_or(match o.spawn.as_str() {
                "bar" | "fountain" | "smoke" | "band" => lay.town.plaza,
                _ => lay.harbor.plaza,
            });
            start.near = Some((at, r));
        }
        let (mut r, mut game) = start.finish(o, None)?;
        let t = std::time::Instant::now();
        let shots = run_prepared_script(&mut r, &mut game, &script, &dir, w, h, o.render_scale)?;
        let n = shots.len().max(1) as f32;
        eprintln!("[launch] {} shots in {:?}, mean frame {:.0} ms", shots.len(), t.elapsed(), shots.iter().map(|s| s.frame_ms).sum::<f32>() / n);
        if o.bench_frames > 0 {
            let t_end = script.ticks() as f32 / 120.0;
            r.pipelined_readback = std::env::var("FP_READBACK_PIPELINE").is_ok_and(|v| v != "0");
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

    #[cfg(target_os = "hermit")]
    if o.play {
        return Err("live play on SexOS runs inside the host program (foreplay_showcase::play::host::HostSession)".into());
    }
    #[cfg(not(target_os = "hermit"))]
    if o.play {
        let panel = o.live_panel()?;
        let settings = panel.settings;
        let title = if o.level == DEFAULT_LEVEL { "Trail Island" } else { "Fernbank Island" };
        let cfg = WindowConfig { title: title.into(), graphics: panel.settings, graphics_file: crate::settings::settings_file(), width: o.width.unwrap_or(1600), height: o.height.unwrap_or(900), render_scale: o.render_scale, budget_ms: o.budget_ms, ..Default::default() };
        let options = o.clone();
        return run_window_with(cfg, move |device, progress| {
            progress.stage("Preparing the landscape");
            let start = IslandStart::begin_while(&options, settings, &|| !progress.cancelled())
                .ok_or("window closed during startup")?;
            let (device, queue, view) = device.recv().map_err(|_| "window closed during setup")?;
            start.finish(&options, Some(startup::SurfaceStart { device, queue, view, progress }))
        });
    }

    let (w, h) = (o.width.unwrap_or(1920), o.height.unwrap_or(1080));
    let dir = o.capture.clone().unwrap_or_else(|| PathBuf::from("captures"));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let scene = Scene::build_level(&o.level);
    let t = std::time::Instant::now();
    let mut r = Renderer::new_with_graphics(&scene, o.fixed_graphics()?)?;
    eprintln!("[launch] renderer ready {:?}", t.elapsed());
    // FP_LOOK="x,y,z,x,y,z,degrees" is one more view, from the first place to the second; a y with
    // a + in front is over the land there, and an eighth number is the time (s)
    let look = std::env::var("FP_LOOK").unwrap_or_default();
    let looks = look.split(';').filter(|l| !l.is_empty()).enumerate().filter_map(|(k, l)| {
        let n: Vec<f32> = l.split(',').filter_map(|n| n.trim().parse().ok()).collect();
        let [a, mut b, c, x, mut y, z, fov, ref time @ ..] = n[..] else { return None };
        let over = |k: usize| l.split(',').nth(k).is_some_and(|n| n.trim().starts_with('+'));
        b += if over(1) { scene.layout.h(a, c) } else { 0.0 };
        y += if over(4) { scene.layout.h(x, z) } else { 0.0 };
        let to = Vec3::new(x, y, z);
        Some(View { name: format!("look_{k}"), eye: Vec3::new(a, b, c), target: to, fov_deg: fov, time: time.first().copied().unwrap_or(12.0), shadow_center: to, shadow_radius: 60.0, exposure: 0.78 })
    });
    for view in views::all(&scene.layout).into_iter().chain(looks) {
        if !o.views.is_empty() && !o.views.iter().any(|f| view.name.contains(f.as_str())) {
            continue;
        }
        let t = std::time::Instant::now();
        if o.film_frames > 0 {
            let start = view.time;
            let mut view = view;
            // FP_FILM_FROM=1.2 begins so many seconds later
            let start = start + std::env::var("FP_FILM_FROM").ok().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0);
            for k in 0..o.film_frames {
                view.time = start + k as f32 / 24.0;
                let path = dir.join(format!("{}-{k:04}.png", view.name));
                r.render(&view, w, h, o.supersample).save(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            }
            eprintln!("[launch] {} frames of {} in {:?}", o.film_frames, view.name, t.elapsed());
            continue;
        }
        let img = r.render(&view, w, h, o.supersample);
        let path = dir.join(format!("{}.png", view.name));
        img.save(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        eprintln!("[launch] {} in {:?}", path.display(), t.elapsed());
    }
    Ok(())
}

/// The island game with the project's plugin choices applied.
pub fn island_game(scene: Arc<Scene>, o: &LaunchOptions) -> PluginGate<IslandGame> {
    island_game_with_hero(scene, o, None)
}

fn island_game_with_hero(scene: Arc<Scene>, o: &LaunchOptions, hero: Option<crate::play::hero::Hero>) -> PluginGate<IslandGame> {
    let trails = scene.layout.trails.len();
    let player_prepared = hero.is_some();
    let mut g = IslandGame::with_startup_hero(scene, &o.spawn, hero);
    let gate = PluginGate::new((), o.plugins.as_deref());
    g.combat_enabled = gate.enabled("combat");
    // Oxide survival vitals: on unless the project's plugin list leaves Oxide out
    if o.plugins.as_deref().is_none_or(|l| l.iter().any(|p| p == "oxide-mst" || p == "hyper-survival")) {
        g.enable_survival();
    }
    // Persona people (foreplay-people): the player and the passers-by are real
    // scan-based people on Genny's skeleton. The skater's body needs one.
    if startup::wants_person(o) {
        if player_prepared {
            // Startup already delivered the requested player or the fallback.
            // A second, blocking fitting here would ignore a window close.
            g.use_persona_npcs();
        } else {
            g.use_persona_people();
        }
    }
    // Direct callers and the fallback actor still need the motion worker.
    if startup::wants_motion(o) && g.hero.anim.learned.is_none() {
        g.use_learned_motion();
    }
    let person = g.hero.person.is_some();
    let clothed = g.hero.person.as_ref().is_some_and(|p| p.body.is_clothed());
    // Establish the same grounded idle and equipped hands for time-zero
    // captures as the first simulation update of an interactive game.
    if person && o.spawn == "trail" {
        g.step_120hz(&PlayInput::default(), 0.0);
    }
    eprintln!("{}", serde_json::json!({
        "schema": "foreplay.island.start/1",
        "level": o.level, "spawn": o.spawn, "genny": person, "clothed": clothed,
        "trails": trails,
    }));
    PluginGate { inner: g, on: gate.on }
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
    fn goes_on_to(&mut self, hour: f32) {
        self.inner.goes_on_to(hour);
    }
    fn tells(&self) -> Option<String> {
        self.inner.tells()
    }
    fn watches(&mut self, whom: &str) {
        self.inner.watches(whom);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_and_project_defaults_match_sandbox() {
        let template: ProjectLaunch = serde_json::from_str(include_str!("../../../templates/sandbox/template.fptemplate")).unwrap();
        let project = resolve_project(serde_json::from_str("{}").unwrap(), &[]).unwrap().2;
        for o in [LaunchOptions::default().with_args(&[]), project] {
            assert!(o.play);
            assert_eq!(Some(o.level.as_str()), template.level.as_deref());
            assert_eq!(Some(o.spawn.as_str()), template.spawn.as_deref());
            assert_eq!(o.graphics, template.graphics);
            assert_eq!(o.graphics.floor, crate::settings::Floor::Full);
            assert_eq!(o.graphics.falls, crate::settings::Falls::Gemini);
            assert!(o.graphics.corner_shade && o.graphics.bright_woods && o.graphics.fine_shadows);
        }
    }

    #[test]
    fn authored_choices_and_explicit_overrides_win() {
        let file = serde_json::from_str(r#"{"launch":{"level":"fernbank-island","spawn":"harbor",
            "graphics":{"floor":"simple","bright_woods":false,"fine_shadows":false}}}"#).unwrap();
        let o = resolve_project(file, &["--level".into(), "fernbank-island".into()]).unwrap().2;
        assert_eq!(o.spawn, "harbor");
        assert_eq!(o.graphics.floor, crate::settings::Floor::Simple);
        assert!(!o.graphics.bright_woods && !o.graphics.fine_shadows);
        let options = |args: &[&str]| LaunchOptions::default().with_args(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(options(&["--level", "fernbank-island"]).spawn, "plaza");
        assert_eq!(options(&["--level", "kotor-bay"]).spawn, "old-town");
        assert_eq!(options(&["--spawn", "lake", "--level", "fernbank-island"]).spawn, "lake");
        assert!(!options(&["--capture", "stills"]).play);
        assert!(options(&["--play", "--capture", "live"]).play);
    }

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
