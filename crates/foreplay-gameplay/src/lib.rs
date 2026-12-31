//! Renderer-free gameplay rigs that run on any terrain through [`WorldQuery`].
//!
//! Every rig steps at a fixed 120 Hz and reads the world only through the
//! trait below, so a level adapts it once (the showcase island does this in
//! `foreplay-showcase/src/play/world.rs`).

use bevy_math::{Quat, Vec2, Vec3};

pub mod avatar;
pub mod camp_road;
pub mod drift;
pub mod math;
#[cfg(feature = "neptune")]
pub mod neptune_water;
#[cfg(feature = "oxide")]
pub mod oxide_body;
pub mod pilot;
pub mod surf;
pub mod spatial;
pub mod surface;
pub mod testworld;
pub mod vehicle;
pub mod waves;

pub use avatar::{Avatar, AvatarEvent, AvatarInput, AvatarTuning, Jetpack, JetpackTuning};
pub use pilot::{Pilot, Route, Want};
pub use surf::{SurfBoard, SurfInput, SurfState};
pub use surface::{
    CausalAcousticParams, CausalParticleRates, CausalSurfaceEvaluation, CausalWorldOverlay,
    ContactFeedback, ContactKind, ContactPatch, FieldState, Material, MaterialMix, SurfaceResponse,
    SurfaceSound, apply_contact_to_world_field, apply_contact_to_world_field_with_palette,
    default_response_palette, field_state_to_world_cell, surface_cell_coord,
    world_cell_to_field_state,
};
pub use vehicle::{Vehicle, VehicleArchetype, VehicleEvent, VehicleInput};
pub use waves::{SeaState, SurfSet, SurfWaveParams};

/// Fixed simulation rate shared by every rig (Hz).
pub const SIM_HZ: f32 = 120.0;
/// Fixed simulation step (s).
pub const SIM_DT: f32 = 1.0 / SIM_HZ;

/// What a surface underfoot / under a tyre is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    Asphalt,
    Cobble,
    Dirt,
    Grass,
    Sand,
    Rock,
    Shallows,
}

/// One sample of a water body at a point.
#[derive(Clone, Copy, Debug)]
pub struct WaterSample {
    /// Surface height (m).
    pub height: f32,
    /// Upward unit normal.
    pub normal: Vec3,
    /// Horizontal surface velocity (m/s): orbital wave velocity, river flow.
    pub flow: Vec2,
    /// 0..1 breaking-crest amount (surfable whitewater, wipeouts).
    pub breaking: f32,
}

/// Read-only world interface every rig uses.
pub trait WorldQuery {
    /// Ground height at x, z (m).
    fn height(&self, x: f32, z: f32) -> f32;
    /// Upward unit ground normal.
    fn normal(&self, x: f32, z: f32) -> Vec3 {
        let e = 0.5;
        let dx = self.height(x + e, z) - self.height(x - e, z);
        let dz = self.height(x, z + e) - self.height(x, z - e);
        Vec3::new(-dx, 2.0 * e, -dz).normalize()
    }
    /// True if a vertical capsule of radius `r` at `p` (feet) hits a solid
    /// prop (building, wall, sea stack, tunnel shell, tree trunk).
    fn blocked(&self, p: Vec3, r: f32) -> bool;
    /// Push-out of a circle at `p` from the nearest solid it overlaps
    /// (horizontal, zero if free). Used by vehicles for impacts.
    fn push_out(&self, p: Vec3, r: f32) -> Vec2;
    /// [`WorldQuery::blocked`] for a body only `h` metres tall above `p`
    /// (crouching, sliding, rolling under a low ceiling). Worlds that don't
    /// know prop heights keep the default: the full standing capsule.
    fn blocked_span(&self, p: Vec3, r: f32, h: f32) -> bool {
        let _ = h;
        self.blocked(p, r)
    }
    /// [`WorldQuery::push_out`] for a body `h` metres tall (see `blocked_span`).
    fn push_out_span(&self, p: Vec3, r: f32, h: f32) -> Vec2 {
        let _ = h;
        self.push_out(p, r)
    }
    /// Surface type at x, z.
    fn surface(&self, x: f32, z: f32) -> Surface;
    /// Water at x, z and time t, if any water body covers this point.
    fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample>;

    /// Highest walkable surface at or below `p.y + 0.05` under `p` (multi-level
    /// worlds: bridge decks over rivers, tunnel floors under the sea, roofs).
    /// Added for the rigs; defaults to [`WorldQuery::height`].
    fn ground_below(&self, p: Vec3) -> f32 {
        self.height(p.x, p.z)
    }

    /// Water touching the point `p` (3D). Lets a world keep enclosed dry
    /// spaces under a water surface (the glass tunnel). Defaults to
    /// [`WorldQuery::water`].
    fn water_at(&self, p: Vec3, t: f32) -> Option<WaterSample> {
        self.water(p.x, p.z, t)
    }

    /// Height of the water touching `p` without its waves, for whoever plans a way
    /// ahead and asks thousands of times. Defaults to the height of
    /// [`WorldQuery::water_at`]; a world with a costly sea answers with its level.
    fn calm_water(&self, p: Vec3, t: f32) -> Option<f32> {
        self.water_at(p, t).map(|w| w.height)
    }

    /// The ground's full response under a contact patch at time `t` (grip,
    /// sinking, water, FX). Defaults to [`SurfaceResponse::from_legacy`] of
    /// [`WorldQuery::surface`], which keeps every world driving as before.
    fn surface_response(&self, patch: &ContactPatch, t: f32) -> SurfaceResponse {
        if let Some(causal) = self.causal_surface_response(patch, t) {
            return causal.surface;
        }
        SurfaceResponse::from_legacy(
            self.surface(patch.center.x, patch.center.z),
            self.water_at(patch.center, t),
            patch,
        )
    }

    /// Optional [`CausalSurfaceEvaluation`] from a backing
    /// [`foreplay_core::causal_field::WorldField`]. Worlds without a causal field
    /// return `None` and fall back to [`WorldQuery::surface_response`].
    fn causal_surface_response(
        &self,
        _patch: &ContactPatch,
        _t: f32,
    ) -> Option<CausalSurfaceEvaluation> {
        None
    }

    /// Optional copy from a resident causal page validated against the current solver snapshot.
    /// A cache must return `None` once its snapshot changes. Misses read the authoritative field.
    fn cached_causal_cell(
        &self,
        _coord: foreplay_core::causal_field::FieldCellCoord,
    ) -> Option<foreplay_core::causal_field::WorldFieldCell32> {
        None
    }

    /// Is the point inside solid matter (a prop, a building, or under the
    /// top-most walkable surface of its column)? Worlds with interiors under
    /// the terrain (tunnels) override this so their rooms read as open air.
    fn solid(&self, p: Vec3) -> bool {
        self.blocked(p, 0.05) || self.ground_below(Vec3::new(p.x, p.y + 60.0, p.z)) > p.y + 0.02
    }
}

/// What the player's body is doing (drives animation, camera and HUD).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AvatarMode {
    #[default]
    Walk,
    Sprint,
    Crouch,
    Slide,
    Air,
    Climb,
    Wingsuit,
    Parachute,
    Swim,
    Dive,
    /// Lying on the board paddling.
    Paddle,
    /// Standing on the board riding a wave.
    Surf,
    Wipeout,
    Driving,
    /// Riding a skateboard on the ground (rolling, pushing, manual,
    /// powerslide, in the air off a pop). The board pose is in [`AnimState::board`].
    Skate,
    /// Skateboard locked onto a rail or ledge.
    Grind,
    /// Flying on the backpack thruster (hover, climb, strafe, boost).
    Jetpack,
    /// Dodge roll (Hyper) or landing roll (Voyager); `AnimState::action` is its progress.
    Roll,
    /// Running along a wall beside you (Voyager); jump kicks off it.
    WallRun,
}

/// Skateboard pose for the renderer (`AvatarMode::Skate` / `Grind`, and the
/// board left lying after a bail).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoardAnim {
    /// Deck centre (m, world).
    pub pos: Vec3,
    /// Deck orientation (nose along local +Z, grip tape up along +Y).
    pub rot: Quat,
    /// Knee crouch depth (m): 0 standing, ~0.3 deep load.
    pub crouch: f32,
    /// Push cycle phase 0..1 while the back foot pushes, negative when riding.
    pub push: f32,
    /// Trick in progress (0 none, see `play::skate::trick_id`).
    pub trick_id: u8,
    /// Feet on the deck (false while the board flips under them).
    pub caught: bool,
    /// Grind / manual balance -1..1.
    pub balance: f32,
    /// Board pitch (rad, nose up +): manuals.
    pub pitch: f32,
    /// 0..1 powerslide amount.
    pub slide: f32,
    /// Seconds since the rider bailed (tumble, lie, get up); negative when riding.
    pub bail: f32,
}

impl Default for BoardAnim {
    fn default() -> Self {
        Self {
            pos: Vec3::ZERO,
            rot: Quat::IDENTITY,
            crouch: 0.0,
            push: -1.0,
            trick_id: 0,
            caught: true,
            balance: 0.0,
            pitch: 0.0,
            slide: 0.0,
            bail: -1.0,
        }
    }
}

/// Everything the character renderer needs from the simulation each frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct AnimState {
    pub mode: AvatarMode,
    /// Feet position (m) and facing yaw (rad, 0 = +Z, positive turns towards +X).
    pub pos: Vec3,
    pub yaw: f32,
    pub velocity: Vec3,
    /// Horizontal speed (m/s).
    pub speed: f32,
    pub grounded: bool,
    /// Body lean: x = roll (carve / bank), y = pitch (rad).
    pub lean: Vec2,
    /// Seconds in the current mode.
    pub mode_time: f32,
    /// Gait phase 0..1 (left foot down at 0).
    pub gait_phase: f32,
    /// Aim pitch (rad) for upper body / weapon.
    pub aim_pitch: f32,
    /// 0..1 progress of the current attack / action clip, negative = none.
    pub action: f32,
    /// Which action is playing (combat sets it: 1 light, 2 heavy, 3 dodge, 4 fire, 5 reload; the avatar sets 6 = forward roll).
    pub action_id: u8,
    /// The skateboard, when one is out.
    pub board: Option<BoardAnim>,
}
