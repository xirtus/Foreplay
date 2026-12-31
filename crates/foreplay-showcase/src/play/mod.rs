//! Playable island (`suprasurfer_island --play`).
//!
//! Ownership (parallel work, keep to your files):
//! - `world.rs`   IslandWorld: `foreplay_gameplay::WorldQuery` over `Layout`.
//! - `app.rs`     winit loop, input, 120 Hz accumulator, scripted headless runs.
//! - `game.rs`    PlayState machine that owns every activity below.
//! - `hero.rs`    Andreas Xirtus procedural hero + skinning + gait.
//! - `rpg.rs`     town NPCs, dialogue, inventory, crafting, quests.
//! - `combat.rs`  FPS weapons + third-person melee + targets.
//! - `causal.rs`  Gaussian causal field pass (mist, wind, impacts).
//! - `skate.rs`   skateboarding (skate_v2 rig over the island, trick lines).
//! - `hud.rs`     text overlay.
//!
//! Everything a frame needs is a [`PlayFrame`]: the renderer draws the
//! static island plus `draws`, then `overlays`, then the HUD.

pub mod app;
pub mod game;
pub mod hud;
pub mod screen;
pub mod parked;
pub mod drive;
pub mod hero;
pub mod models;
pub mod rpg;
pub mod skate;
pub mod causal;
pub mod cloth;
pub mod combat;
pub mod world;
pub mod smash;
// [alive] time of day + weather, procedural audio, traffic, crowds
pub mod weather;
pub mod weather_fx;
pub mod audio;
pub mod society_live;
pub mod traffic;
pub mod crowd;
pub mod footpaths;
pub mod brawl;
pub mod lives;
pub mod stands;
pub mod dancers;
pub mod band;
pub mod jointed;
pub mod court;
pub mod pitch;
pub mod instruments;
pub mod things;
pub mod skis;
pub mod crutches;
pub mod slings;
pub mod sports;
pub mod hockey_kit;
pub mod bailout;
pub mod beasts;
pub mod birds;
pub mod riders;
pub mod people;
pub mod wardrobe;
pub mod gloves;
#[cfg(feature = "snowfield")]
pub mod snow_cast;
/// Open wounds.
pub mod gash;
/// What injuries leave on the skin.
pub mod marks;
pub mod skin;
pub mod flesh;
pub mod flora;
pub mod ragdoll;
pub mod train;
pub mod traverse;
pub mod survival;
pub mod host;
pub mod voices;

use crate::mesh::Mesh;
use crate::render::View;
use bevy_math::{Mat4, Vec2, Vec3};
use std::sync::Arc;

/// One frame of player input (already mapped from keys / mouse / pad).
#[derive(Clone, Copy, Debug, Default)]
pub struct PlayInput {
    /// Move stick: x = strafe right, y = forward. Length <= 1.
    pub mv: Vec2,
    /// Look delta in radians this frame: x = yaw right, y = pitch up.
    pub look: Vec2,
    pub jump: bool,
    pub sprint: bool,
    pub crouch: bool,
    /// E: talk / pick up / use.
    pub interact: bool,
    /// F: enter or leave a vehicle.
    pub vehicle: bool,
    /// O: open or shut the car door, hood or lid at hand.
    pub open: bool,
    /// T: show what the enemies are thinking.
    pub thoughts: bool,
    /// G: open the wingsuit in the air.
    pub wingsuit: bool,
    /// B: paddle out / pop up on a surfboard in the sea.
    pub surf: bool,
    /// K: drop the skateboard and ride / pick it up.
    pub skate: bool,
    /// J: light / cut the jetpack.
    pub jetpack: bool,
    /// X: dodge roll (vaults a low ledge ahead instead).
    pub dodge: bool,
    /// V: first person / third person.
    pub toggle_view: bool,
    /// Left mouse.
    pub fire: bool,
    /// Right mouse.
    pub aim: bool,
    /// Q: melee / heavy attack.
    pub melee: bool,
    /// R
    pub reload: bool,
    /// Tab: inventory / crafting.
    pub inventory: bool,
    /// 1..9 dialogue choice or weapon slot (0 = none).
    pub choice: u8,
}

/// A mesh drawn this frame with a model matrix (characters, cars, debris).
/// Vertices use the island's [`crate::mesh::Vertex`] and material ids, so
/// they light and shadow exactly like the static scene.
#[derive(Clone)]
pub struct DynDraw {
    pub mesh: Arc<Mesh>,
    pub model: Mat4,
    /// Skin `mesh` (a bind-pose mesh) on the GPU with these joints this frame.
    pub skin: Option<crate::gpu_skin::SkinRef>,
}

/// Screen-space text (HUD, prompts, dialogue). Positions in 0..1 of the screen.
#[derive(Clone, Debug)]
pub struct HudText {
    pub pos: Vec2,
    pub size_px: f32,
    pub rgba: [f32; 4],
    pub text: String,
}

/// Screen-space filled rectangle (bars, crosshair, dialogue panels), drawn
/// under the HUD text. `pos` is the top-left corner and `size` the extent, both
/// in 0..1 of the screen; `rgba` is a display (sRGB) colour with alpha.
#[derive(Clone, Copy, Debug)]
pub struct HudRect {
    pub pos: Vec2,
    pub size: Vec2,
    pub rgba: [f32; 4],
}

/// Extra GPU work recorded after the opaque scene and before post (Gaussian
/// causal fields, muzzle flashes). Implemented by `causal.rs` etc.
pub trait OverlayPass {
    /// Called once with the renderer's device when play mode starts.
    fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, hdr_format: wgpu::TextureFormat);
    /// Record into `encoder`. `hdr` is the lit scene colour (load, blend
    /// additively or alpha), `depth` the reverse-Z depth (read-only, near = 1).
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        view_proj: Mat4,
        cam_pos: Vec3,
        time: f32,
    );
}

/// Everything the renderer needs for one play frame.
pub struct PlayFrame {
    pub view: View,
    pub draws: Vec<DynDraw>,
    pub hud: Vec<HudText>,
    /// Filled HUD rectangles, drawn before `hud` text (added by the live worker).
    pub rects: Vec<HudRect>,
    /// The player's display (`screen.rs`), drawn last.
    pub marks: Vec<screen::Mark>,
    /// Numbers for testing (place, frame times, tyres). Shown when the settings panel says so.
    pub numbers: (Vec<HudText>, Vec<HudRect>),
    /// Imported, texture-mapped models (Andreas Xirtus, townsfolk, cars, guns).
    pub textured: Vec<TexturedDraw>,
    /// Grass trample spheres `(centre, radius)`: the hero's feet and the car
    /// wheels touching the ground (`grassfield::trample_spheres`).
    pub trample: Vec<(Vec3, f32)>,
    /// Time of day and weather lighting (`weather.rs`; default = 09:00 clear).
    pub env: crate::render::Env,
    /// Footprints, tyre ruts and skid marks pressed in this frame.
    pub ground_stamps: Vec<crate::render::GroundStamp>,
    /// The veins under the player's living skin (the last ones stay on).
    pub veins: Option<skin::VeinTable>,
    /// The wrinkles of the people in this frame who have some.
    pub wrinkles: Vec<skin::Wrinkled>,
}

/// An imported RGBA8 texture. The renderer keeps one GPU copy per `Arc`.
pub type Texture = Arc<image::RgbaImage>;

/// A mesh from an imported model drawn with its own textures (glTF PBR
/// metallic-roughness). Vertices use [`crate::mesh::Vertex`]: `uv` samples the
/// textures, `color` multiplies the albedo (glTF base colour factor), `mat`
/// should be [`crate::mesh::mat::FABRIC`] / `GLOSS_PAINT` / `GLASS`-like ids for
/// the lighting model fallback, `aux` = metallic factor, `wind` = roughness factor.
#[derive(Clone)]
pub struct TexturedDraw {
    pub mesh: Arc<crate::mesh::Mesh>,
    pub model: Mat4,
    /// sRGB base colour (+ alpha).
    pub albedo: Texture,
    /// Tangent-space normal map (linear), if any.
    pub normal: Option<Texture>,
    /// glTF metallic-roughness map (G = roughness, B = metallic), if any.
    pub metal_rough: Option<Texture>,
    /// Alpha-blended (glass, hair cards); otherwise alpha-tested at 0.5.
    pub blend: bool,
    /// Surface wetness 0..1 (out of the sea, a ford, rain): darker porous
    /// albedo and a glossy water film. Fades as the thing dries.
    pub wet: f32,
    /// Skin `mesh` (a bind-pose part) on the GPU with these joints this frame.
    pub skin: Option<crate::gpu_skin::SkinRef>,
}

/// Root of the local SupraSurfer / j3games model folder (not in git: the
/// models are large and some carry third-party licences, see
/// `crates/foreplay-showcase/assets-manifest.md`). `FP_SUPRASURFER_ASSETS`
/// overrides; otherwise `<repo>/assets-local/suprasurfer`. `None` when absent:
/// the game then falls back to its procedural stand-ins.
pub fn asset_root() -> Option<std::path::PathBuf> {
    let p = std::env::var_os("FP_SUPRASURFER_ASSETS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets-local/suprasurfer"));
    p.is_dir().then_some(p)
}

/// A playable game driven by [`app`]: the window loop and the headless
/// scripted runner both call `step_120hz` on a fixed 1/120 s clock and
/// `frame` once per presented image.
///
/// Input booleans in [`PlayInput`] are *held* state for that tick; a game
/// derives press edges by comparing with the previous tick's input. `look` is
/// the mouse delta accumulated since the previous tick (zero on the extra
/// ticks of a frame).
pub trait Game {
    /// Advance the simulation one 1/120 s tick; `t` is the game time at the
    /// end of the tick (s).
    fn step_120hz(&mut self, input: &PlayInput, t: f32);
    /// Build the frame to draw. `alpha` in 0..1 is how far the wall clock is
    /// past the last tick (interpolate transforms with it); `t` is game time.
    fn frame(&mut self, alpha: f32, t: f32) -> PlayFrame;
    /// The game's overlay passes. The app calls `OverlayPass::prepare` on them
    /// once at start and `record` every frame, so return the same passes each time.
    fn overlays(&mut self) -> Vec<&mut dyn OverlayPass>;
    /// Measured presentation stats from the window loop (never called by the
    /// deterministic scripted runner). Default: ignored.
    fn frame_stats(&mut self, _fps: f32, _frame_ms: f32, _render_scale: f32) {}
    /// The clock goes on to `hour` at once.
    fn goes_on_to(&mut self, _hour: f32) {}
    /// Who is in the middle of the picture, and what they are about.
    fn tells(&self) -> Option<String> {
        None
    }
    /// The camera watches `whom` from now on.
    fn watches(&mut self, _whom: &str) {}
}
pub mod spatial;
