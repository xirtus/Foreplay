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
//! - `hud.rs`     text overlay.
//!
//! Everything a frame needs is a [`PlayFrame`]: the renderer draws the
//! static island plus `draws`, then `overlays`, then the HUD.

pub mod causal;
pub mod combat;
pub mod world;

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
    /// G: open the wingsuit in the air.
    pub wingsuit: bool,
    /// B: paddle out / pop up on a surfboard in the sea.
    pub surf: bool,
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
}

/// Screen-space text (HUD, prompts, dialogue). Positions in 0..1 of the screen.
#[derive(Clone, Debug)]
pub struct HudText {
    pub pos: Vec2,
    pub size_px: f32,
    pub rgba: [f32; 4],
    pub text: String,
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
}
