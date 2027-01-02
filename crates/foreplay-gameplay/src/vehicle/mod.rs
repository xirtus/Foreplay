//! Drivable demolition car over any [`WorldQuery`].
//!
//! A real rigid body (6 DOF, box inertia) on four ray-cast spring/damper
//! wheels with anti-roll bars; tyres pull against their combined slip with
//! per-surface grip, and heat, wear, smoke and burst ([`tyre`]); an engine torque curve drives a 6-speed automatic
//! gearbox; ABS brakes, a rear handbrake for drifts, boost. The chassis box
//! collides with the terrain (rollovers, bottoming out), with props through
//! `push_out` (houses, walls, trees) and with other cars ([`collide_cars`]);
//! every impulse above 1.2 kN·s crushes the body ([`damage`]).
//!
//! Mirrors `FernbankVehicleMode::{step_fixed_120hz, step_fixed_120hz_with_terrain,
//! update_drivetrain, resolve_barrier_collisions, apply_surface_collision_response,
//! apply_impact_impulse, spawn_debris_piece, chase_camera_eye_and_target}`
//! (foreplay-player/src/fernbank_vehicles.rs) for the damage, debris, gearbox
//! bands, steering authority, nitrous and chase camera; the
//! arcade pose blending of the original is replaced by the rigid body.
//!
//! Car-local frame: +Z forward, +Y up, +X left. Steering +1 turns right.

pub mod bay;
pub mod corner;
pub mod crawl;
pub mod cycle;
pub mod damage;
mod lateral_response;
pub mod level;
pub mod mesh;
pub mod seat;
pub mod shell;
pub mod spec;
pub mod tyre;
pub mod wreck;

pub use bay::{Bay, Fault};
pub use corner::Corner;
pub use crawl::{Crawl, Grime, Winch};
pub use cycle::{Ride, Saddle};
pub use level::LevelRide;
pub use damage::{Attach, Damage, Debris, GlassState, Pane, PartKind, Penalties};
pub use mesh::{PartId, PartMesh, RenderMaterial, RenderPart};
pub use spec::{VehicleArchetype, VehicleSpec, surface_grip};
pub use tyre::{Compound, Tyre};
pub use wreck::{HINGED, Hinge};

use crate::math::{Digest, G, approach_exp, lerp, smoothstep};
use crate::surface::{
    CausalFootprintFeedback, CausalFootprintSampling, apply_contact_to_world_field_with_slip,
};
use crate::{
    CausalSurfaceEvaluation, CausalWorldOverlay, ContactFeedback, ContactKind, ContactPatch,
    SIM_DT, Surface, SurfaceResponse, WorldQuery, surface_cell_coord,
};
use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3};
use foreplay_core::causal_field::{ResponsePalette, WorldField};
use std::sync::Arc;

/// Driver controls for one tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VehicleInput {
    /// 0..1 accelerator.
    pub throttle: f32,
    /// 0..1 brake (reverses once stopped).
    pub brake: f32,
    /// -1 full left .. +1 full right.
    pub steer: f32,
    pub handbrake: bool,
    pub boost: bool,
}

/// Things that happened this tick (audio, VFX, HUD, camera).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VehicleEvent {
    Impact {
        point: Vec3,
        normal: Vec3,
        impulse: f32,
    },
    PartDetached {
        part: PartKind,
        pos: Vec3,
    },
    /// The rider came off a two-wheeler and flies on at this velocity.
    Thrown {
        velocity: Vec3,
    },
    GlassCracked {
        pane: Pane,
    },
    GlassShattered {
        pane: Pane,
        pos: Vec3,
    },
    /// Something under the hood, or along the car, gave up.
    Failed {
        fault: Fault,
    },
    EngineSmoke,
    EngineFire,
    Landed {
        speed: f32,
    },
    GearShift {
        gear: i8,
    },
    /// Sparks from a bare hub or the body scraping the ground.
    Scrape {
        pos: Vec3,
        intensity: f32,
    },
    /// A tyre wore through or lost its air.
    TyreBurst {
        wheel: u8,
        pos: Vec3,
    },
    /// A wheel ran into a sharp edge hard enough to hurt the metal.
    RimStrike {
        wheel: u8,
        pos: Vec3,
        joules: f32,
    },
    /// What was left of a flat tyre has come off the rim.
    TyreShed {
        wheel: u8,
        pos: Vec3,
    },
    /// The engine fire reached the tank: fireball + blast at `pos`.
    Exploded {
        pos: Vec3,
    },
}

/// One wheel's live state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wheel {
    /// Hub at rest (car-local).
    pub hub_rest: Vec3,
    /// Hub now (world).
    pub hub: Vec3,
    pub omega: f32,
    /// Spin angle for rendering (rad).
    pub spin: f32,
    /// Steering angle (rad, + = right).
    pub steer: f32,
    /// Spring compression (m, + = compressed).
    pub compression: f32,
    pub contact: bool,
    pub contact_point: Vec3,
    pub normal: Vec3,
    pub surface: Surface,
    pub load: f32,
    pub slip_ratio: f32,
    pub slip_angle: f32,
    /// 0..1 tyre smoke / skid mark intensity.
    pub skid: f32,
    pub attached: bool,
    /// The ground's response under this tyre (last tick).
    pub response: SurfaceResponse,
    /// Causal multi-physics evaluation when the world exposes a [`WorldField`].
    pub causal_response: Option<CausalSurfaceEvaluation>,
    /// How far the tyre has sunk into soft ground (m).
    pub sink: f32,
    /// Probe points in the contact support set (multi-point patch).
    pub contacts: u8,
    /// Sidewall penetration into a solid (m, 0 = free).
    pub sidewall: f32,
    /// Friction-ellipse usage (1 = at the limit).
    pub traction: f32,
    /// Water over the contact (m).
    pub water: f32,
    /// The tyre rides an edge (kerb, rock step) rather than a surface.
    pub edge: bool,
}

/// A loaded tire contact from the most recent 120 Hz solve, before body integration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelContactTelemetry {
    pub contact_point: Vec3,
    pub normal: Vec3,
    pub load_n: f32,
    /// Velocity of the wheel's contact point on the rigid body.
    pub contact_velocity_mps: Vec3,
    /// Tangential velocity of the tread relative to the ground that the tire force answers to.
    pub tread_slip_velocity_mps: Vec3,
    /// Combined-slip tire force on the vehicle, excluding suspension, water drag, and buoyancy.
    pub tire_force_n: Vec3,
    /// Nonnegative friction work over this tick, estimated from the force and tread slip.
    pub slip_work_j: f32,
}

/// Chase camera pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChaseCamera {
    pub eye: Vec3,
    pub target: Vec3,
    pub fov_deg: f32,
    pub trauma: f32,
}

/// A detached piece and the meshes it carries.
#[derive(Clone, Debug)]
pub struct VehicleDebris {
    pub body: Debris,
    /// Part centre in the car-local mesh space (mesh origin offset).
    pub center_local: Vec3,
    pub meshes: Vec<(PartId, RenderMaterial, [f32; 4], Arc<PartMesh>)>,
}

const MAX_DEBRIS: usize = 16;

/// Sums the contact impulses of one collision pass into a single structural
/// hit (a crash spreads over several hull probes in the same tick). The
/// contact point is the penetration-weighted centroid: the sequential solver
/// hands most of the impulse to whichever probe it visits first, so an
/// impulse-weighted point would drift towards the probe ordering.
#[derive(Default)]
struct HitSum {
    j: f32,
    w: f32,
    p: Vec3,
    n: Vec3,
    local: Vec3,
    local_in: Vec3,
}

impl HitSum {
    /// Record a penetrating probe (before any of this pass's corrections).
    fn touch(&mut self, depth: f32, p: Vec3, n: Vec3, local: Vec3, local_in: Vec3) {
        let w = depth.max(1e-3);
        self.w += w;
        self.p += p * w;
        self.n += n * w;
        self.local += local * w;
        self.local_in += local_in * w;
    }
    fn apply(self, car: &mut Vehicle, scale: f32) {
        if self.j <= 0.0 {
            return;
        }
        let k = 1.0 / self.w;
        car.structural_hit(
            self.p * k,
            (self.n * k).normalize_or(Vec3::Y),
            self.local * k,
            self.local_in * k,
            self.j * scale,
        );
    }
}
const ROLL_CENTER: f32 = 0.6;
/// Push along the axle that tears the arms of one wheel off (N s).
const ARMS_HOLD: f32 = 7000.0;

#[derive(Clone, Debug)]
pub struct Vehicle {
    pub archetype: VehicleArchetype,
    pub spec: VehicleSpec,
    /// Centre of mass (world).
    pub pos: Vec3,
    pub rot: Quat,
    pub vel: Vec3,
    /// Angular velocity (world, rad/s).
    pub ang: Vec3,
    pub wheels: [Wheel; 4],
    /// Rubber on each wheel: heat, pressure, tread.
    pub tyres: [Tyre; 4],
    /// Wear and damage at each wheel: leaks, rims, alignment, springs.
    pub corners: [Corner; 4],
    /// What is under the hood of a car made of parts.
    pub bay: Option<Bay>,
    /// Seconds for which metal still strikes sparks.
    striking: f32,
    /// Air and road temperature (°C), from the weather.
    pub air_c: f32,
    /// How its weight lies.
    pub heft: Heft,
    /// The brakes let go before a wheel locks.
    pub abs: bool,
    wheel_contact_telemetry: [Option<WheelContactTelemetry>; 4],
    causal_footprint_sampling: CausalFootprintSampling,
    lateral_relaxation_length_m: f32,
    lateral_force_n: [f32; 4],
    /// Side force of each tyre in the last tick.
    lateral_n: [f32; 4],
    /// Where the steering stands: the angle of a front wheel that is in line.
    steering: f32,
    /// -1 reverse, 0 neutral (shifting), 1..6.
    pub gear: i8,
    pub rpm: f32,
    pub boost_charge: f32,
    pub boosting: bool,
    pub occupied: bool,
    pub damage: Damage,
    pub debris: Vec<VehicleDebris>,
    pub airborne_time: f32,
    pub trauma: f32,
    /// How cars leave a hard crash with each other: 0 as the metal alone has it, 1 like in a film,
    /// the corner that was hit thrown into the air.
    pub drama: f32,
    /// Nobody looks at it closely: its metal is followed in coarser steps when it crashes.
    pub far: bool,
    pub time: f32,
    shift_timer: f32,
    target_gear: i8,
    events: Vec<VehicleEvent>,
    parts: Vec<(PartId, RenderMaterial, [f32; 4], Arc<PartMesh>)>,
    parts_rev: u32,
    tyre: Arc<PartMesh>,
    rim: Arc<PartMesh>,
    cam_eye: Vec3,
    /// Where a head on a belted body is thrown, against the seat (m, world), how fast, and the
    /// speed of the car a tick ago.
    lurch: Vec3,
    lurch_speed: Vec3,
    bags: Option<f32>,
    was_going: Vec3,
    tick: u32,
    smoke_sent: bool,
    fire_sent: bool,
    part_boxes: Option<Arc<[(Vec3, Vec3); 10]>>,
    panel_pivots: Option<[Vec3; 6]>,
    /// Fraction of the body height under water (0..1).
    pub submerged: f32,
    /// Water that has flooded the cabin (0..0.9): reduces buoyancy.
    pub flood: f32,
    /// Engine health, 1000 = new; smoke below 650, fire below 150, boom at 0.
    pub engine_health: f32,
    pub burning: bool,
    /// Blown up: a burnt shell that no longer drives.
    pub wrecked: bool,
    /// Seconds since the explosion.
    pub burn_t: f32,
    /// Hood, trunk, doors, bumpers on their hinges (see [`HINGED`]).
    pub hinges: [Hinge; 6],
    prev_vel: Vec3,
    /// Transfer case, lockers, sway bars, tyre pressure (off-road family).
    pub crawl: Crawl,
    /// Active suspension that keeps the body level, for cars that have it.
    pub level: Option<LevelRide>,
    /// Winch line to an anchor, when rigged.
    pub winch: Option<Winch>,
    /// Mud coat on the body and wet tyres.
    pub grime: Grime,
    /// Its real parts, when it is made of them.
    shell: Option<Box<shell::Shell>>,
    /// How it is ridden, when it has two wheels.
    ride: Option<Box<cycle::Ride>>,
}

/// How the weight of a car lies: worked out from its parts when it has them, a plain box when not.
#[derive(Clone, Copy, Debug)]
pub struct Heft {
    /// Centre of gravity, from [`Vehicle::pos`], in the frame of the car.
    pub center: Vec3,
    /// Inverse of the inertia about it.
    turns: Mat3,
    /// Share of the weight on the front wheels at rest.
    pub front: f32,
    /// What goes up and down with each wheel (kg).
    pub unsprung: [f32; 4],
}

impl Heft {
    fn of_box(spec: &VehicleSpec) -> Self {
        let i = Vec3::from_array(spec.inertia());
        Self { center: Vec3::ZERO, turns: Mat3::from_diagonal(i.recip()), front: 0.5, unsprung: [0.028 * spec.mass_kg; 4] }
    }
}

const MATERIAL_PLANE_TOLERANCE_M: f32 = 0.03;

/// A lateral material probe can follow a local slope but cannot cross a ledge
/// or move from a raised deck to the terrain underneath. Geometry is already solved.
fn material_shoulder_probe(
    world: &dyn WorldQuery,
    support: Vec3,
    lateral_offset: Vec3,
    normal: Vec3,
    ray_y: f32,
    sink: f32,
) -> Option<Vec3> {
    let ground_y = support.y + sink;
    let on_terrain =
        (ground_y - world.height(support.x, support.z)).abs() <= MATERIAL_PLANE_TOLERANCE_M;
    let sample = |offset: Vec3| {
        let probe = support + offset;
        let expected_y = ground_y - normal.dot(offset) / normal.y;
        let y = world.ground_below(Vec3::new(probe.x, ray_y, probe.z));
        let probe_on_terrain =
            (y - world.height(probe.x, probe.z)).abs() <= MATERIAL_PLANE_TOLERANCE_M;
        ((y - expected_y).abs() <= MATERIAL_PLANE_TOLERANCE_M && probe_on_terrain == on_terrain)
            .then_some(Vec3::new(probe.x, y - sink, probe.z))
    };
    sample(lateral_offset * 0.5)?;
    sample(lateral_offset)
}

impl Vehicle {
    /// A parked car with its wheels on the ground below `ground` (x, z used),
    /// facing `yaw` (0 = +Z, + towards +X).
    #[must_use]
    pub fn new(archetype: VehicleArchetype, at: Vec3, yaw: f32, world: &dyn WorldQuery) -> Self {
        Self::with_spec(archetype, archetype.spec(), at, yaw, world)
    }

    /// A parked car with a custom spec (an imported model fitted to the rig:
    /// its own extents, wheel positions, mass and tune). `archetype` only
    /// names the handling family.
    #[must_use]
    pub fn with_spec(
        archetype: VehicleArchetype,
        spec: VehicleSpec,
        at: Vec3,
        yaw: f32,
        world: &dyn WorldQuery,
    ) -> Self {
        let hubs = mesh::wheel_hubs(&spec);
        let rot = Quat::from_rotation_y(yaw);
        let g = world.ground_below(at + Vec3::Y * 1.5);
        let ride = spec.wheel_radius_m - hubs[0].y + spec.ride_offset
            - (spec.mass_kg * G * 0.25 / spec.suspension_stiffness) * 0.2;
        let pos = Vec3::new(at.x, g + ride, at.z);
        let wheels = hubs.map(|h| Wheel {
            hub_rest: h,
            hub: pos + rot * h,
            omega: 0.0,
            spin: 0.0,
            steer: 0.0,
            compression: 0.0,
            contact: false,
            contact_point: pos,
            normal: Vec3::Y,
            surface: Surface::Asphalt,
            load: 0.0,
            slip_ratio: 0.0,
            slip_angle: 0.0,
            skid: 0.0,
            attached: true,
            response: SurfaceResponse::default(),
            causal_response: None,
            sink: 0.0,
            contacts: 0,
            sidewall: 0.0,
            traction: 0.0,
            water: 0.0,
            edge: false,
        });
        let (tyre, rim) = mesh::wheel_meshes(&spec);
        let damage = Damage::default();
        let parts = mesh::build_parts(&spec, &damage);
        let fwd = rot * Vec3::Z;
        Self {
            archetype,
            spec,
            pos,
            rot,
            vel: Vec3::ZERO,
            ang: Vec3::ZERO,
            wheels,
            tyres: [Tyre::new(archetype.compound(), crawl::PRESSURE_ROAD, 20.0); 4],
            corners: [Corner::new(0.62 * spec.wheel_radius_m); 4],
            bay: None,
            striking: 0.0,
            air_c: 20.0,
            heft: Heft::of_box(&spec),
            abs: true,
            wheel_contact_telemetry: [None; 4],
            causal_footprint_sampling: CausalFootprintSampling::default(),
            lateral_relaxation_length_m: 0.0,
            lateral_force_n: [0.0; 4],
            lateral_n: [0.0; 4],
            steering: 0.0,
            gear: 1,
            rpm: spec::IDLE_RPM,
            boost_charge: 1.0,
            boosting: false,
            occupied: false,
            damage,
            debris: Vec::new(),
            airborne_time: 0.0,
            trauma: 0.0,
            drama: 0.6,
            far: false,
            time: 0.0,
            shift_timer: 0.0,
            target_gear: 1,
            events: Vec::new(),
            parts,
            parts_rev: 0,
            tyre,
            rim,
            cam_eye: pos - fwd * 7.0 + Vec3::Y * 2.5,
            lurch: Vec3::ZERO,
            lurch_speed: Vec3::ZERO,
            bags: None,
            was_going: Vec3::ZERO,
            tick: 0,
            smoke_sent: false,
            fire_sent: false,
            part_boxes: None,
            panel_pivots: None,
            submerged: 0.0,
            flood: 0.0,
            engine_health: wreck::ENGINE_MAX,
            burning: false,
            wrecked: false,
            burn_t: 0.0,
            hinges: [Hinge::default(); 6],
            prev_vel: Vec3::ZERO,
            crawl: Crawl::new(archetype == VehicleArchetype::Outlander4x4),
            level: None,
            winch: None,
            grime: Grime::default(),
            shell: None,
            ride: None,
        }
    }

    /// Override the debris boxes (car-local centre, half extents) of the
    /// detachable parts, indexed by [`PartKind::index`] — for imported bodies
    /// whose hood / doors / bumpers are cut from the model rather than the
    /// procedural profile.
    pub fn set_part_boxes(&mut self, boxes: [(Vec3, Vec3); 10]) {
        self.part_boxes = Some(Arc::new(boxes));
    }

    /// Authored body-space hinges in [`HINGED`] order.
    pub fn set_panel_pivots(&mut self, pivots: [Vec3; 6]) {
        self.panel_pivots = Some(pivots);
    }

    /// Release a loaded wheel after its axle or suspension mount fails.
    pub fn break_wheel_mount(&mut self, corner: usize, normal: Vec3, impulse: f32) {
        if corner >= self.wheels.len() {
            return;
        }
        let part = PartKind::wheel(corner);
        if self.damage.detached(part) {
            return;
        }
        self.damage.parts[part.index()] = damage::Attach::Detached;
        self.damage.revision = self.damage.revision.wrapping_add(1);
        self.spawn_debris(part, normal, impulse);
    }

    /// Debris box (car-local centre, half extents) of a detachable part.
    #[must_use]
    pub fn part_box(&self, part: PartKind) -> (Vec3, Vec3) {
        match &self.part_boxes {
            Some(b) => b[part.index()],
            None => mesh::part_box(part, &self.spec),
        }
    }

    #[must_use]
    pub fn forward(&self) -> Vec3 {
        self.rot * Vec3::Z
    }
    #[must_use]
    pub fn up(&self) -> Vec3 {
        self.rot * Vec3::Y
    }
    /// Heading (yaw) of the car.
    #[must_use]
    pub fn yaw(&self) -> f32 {
        let f = self.forward();
        f.x.atan2(f.z)
    }
    /// Signed forward speed (m/s).
    #[must_use]
    pub fn forward_speed(&self) -> f32 {
        self.vel.dot(self.forward())
    }
    #[must_use]
    pub fn speed_kmh(&self) -> f32 {
        self.vel.length() * 3.6
    }
    #[must_use]
    pub fn events(&self) -> &[VehicleEvent] {
        &self.events
    }
    /// The car skips a tick: what it told of the last one is not told twice.
    pub fn hush(&mut self) {
        self.events.clear();
    }
    /// Where the driver steps out (left of the car, on the ground side).
    #[must_use]
    pub fn exit_point(&self) -> Vec3 {
        self.pos + self.rot * Vec3::new(self.spec.half_extents[0] + 0.7, 0.0, 0.2)
    }
    /// Is the car upside down / on its side?
    #[must_use]
    pub fn is_flipped(&self) -> bool {
        self.up().y < 0.3
    }
    /// How the driver sits, for cars made of real parts.
    #[must_use]
    pub fn cockpit(&self) -> Option<&seat::Cockpit> {
        self.shell().and_then(shell::Shell::cockpit)
    }
    /// How far the steering wheel is turned to the right (rad).
    #[must_use]
    pub fn helm(&self) -> f32 {
        self.steering / self.spec.max_steer_rad.max(0.01) * seat::LOCK
    }
    /// Seconds since the airbags went off.
    #[must_use]
    pub fn airbags(&self) -> Option<f32> {
        self.bags
    }
    /// Driver eye point for a first-person camera.
    #[must_use]
    pub fn seat_eye(&self) -> Vec3 {
        if let Some(c) = self.cockpit() {
            return self.pos + self.rot * c.eye();
        }
        self.pos
            + self.rot
                * Vec3::new(
                    self.spec.half_extents[0] * 0.4,
                    self.spec.half_extents[1] * 0.9 + 0.35,
                    -0.15,
                )
    }

    /// Put the car back on its wheels at its current spot (keeps the damage).
    /// Winch hook on the front bumper (world).
    #[must_use]
    pub fn winch_hook(&self) -> Vec3 {
        self.pos
            + self.rot
                * Vec3::new(
                    0.0,
                    -self.spec.half_extents[1] * 0.3,
                    self.spec.half_extents[2] + 0.1,
                )
    }

    /// Rig the winch to the first solid thing (trunk, boulder, post) within
    /// 30 m ahead, or unrig it. Returns whether a line is now attached.
    pub fn toggle_winch(&mut self, world: &dyn WorldQuery) -> bool {
        if self.winch.take().is_some() || !self.crawl.capable {
            return false;
        }
        let hook = self.winch_hook();
        let f = self.forward();
        let f = Vec3::new(f.x, 0.0, f.z).normalize_or(Vec3::Z);
        for k in 0..60 {
            let d = 2.0 + k as f32 * 0.5;
            let p = hook + f * d;
            let p = Vec3::new(p.x, world.height(p.x, p.z) + 0.6, p.z);
            if world.blocked(p, 0.12) {
                self.winch = Some(Winch::new(p, hook));
                return true;
            }
        }
        false
    }

    pub fn recover_upright(&mut self, world: &dyn WorldQuery) {
        let yaw = self.yaw();
        let fresh = Self::with_spec(self.archetype, self.spec, self.pos, yaw, world);
        self.pos = fresh.pos + Vec3::Y * 0.3;
        self.rot = fresh.rot;
        self.vel = Vec3::ZERO;
        self.ang = Vec3::ZERO;
        self.lateral_force_n = [0.0; 4];
        self.wheel_contact_telemetry = [None; 4];
        self.pick_up(world);
    }

    /// Put four new tyres on.
    pub fn fit_tyres(&mut self, compound: Compound) {
        self.tyres = [Tyre::new(compound, self.crawl.pressure_bar, self.air_c); 4];
    }

    fn tyre_size(&self) -> tyre::Size {
        tyre::Size::of(self.spec.wheel_radius_m, self.spec.wheel_width_m, crawl::PRESSURE_ROAD)
    }

    /// Solved tire contacts in FL, FR, RL, RR order. An unloaded or missing tire is `None`.
    #[must_use]
    pub fn wheel_contact_telemetry(&self) -> &[Option<WheelContactTelemetry>; 4] {
        &self.wheel_contact_telemetry
    }

    /// Optional lateral force response over rolling distance. Zero uses the
    /// stock instant response. Changing the tune clears the old force history.
    pub fn set_lateral_relaxation_length_m(&mut self, length_m: f32) {
        self.lateral_relaxation_length_m = if length_m.is_finite() {
            length_m.max(0.0)
        } else {
            0.0
        };
        self.lateral_force_n = [0.0; 4];
    }

    /// Select material integration in [`Self::step_120hz_causal`].
    pub fn set_causal_footprint_sampling(&mut self, sampling: CausalFootprintSampling) {
        self.causal_footprint_sampling = sampling;
    }

    /// Material integration selected for the next causal tick.
    #[must_use]
    pub fn causal_footprint_sampling(&self) -> CausalFootprintSampling {
        self.causal_footprint_sampling
    }

    /// Advance one 1/120 s tick.
    pub fn step_120hz(&mut self, input: &VehicleInput, world: &dyn WorldQuery) {
        self.step_120hz_with_field(input, world, None);
    }

    fn step_120hz_with_field(
        &mut self,
        input: &VehicleInput,
        world: &dyn WorldQuery,
        field: Option<&CausalWorldOverlay<'_>>,
    ) -> [Option<CausalFootprintFeedback>; 4] {
        let dt = SIM_DT;
        let mut footprint_feedback = [None; 4];
        if self.events.iter().any(|e| matches!(e, VehicleEvent::Scrape { intensity, .. } if *intensity > 0.1)) {
            self.striking = 0.3;
        }
        self.events.clear();
        self.wheel_contact_telemetry = [None; 4];
        let previous_lateral_force_n = std::mem::take(&mut self.lateral_force_n);
        self.tick = self.tick.wrapping_add(1);
        self.time += dt;
        self.trauma = (self.trauma - dt * 1.15).max(0.0);
        self.step_scraps(world, dt);
        self.step_dangling(world, dt);
        if self.crashing() {
            // the parts are the car until the metal has stopped folding
            self.step_crash(world);
            self.update_camera(world, dt);
            return footprint_feedback;
        }
        // Sanitize driver inputs before either two-wheeler or four-wheeler paths consume them.
        let clean = |v: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { 0.0 };
        let sanitized = VehicleInput {
            throttle: clean(input.throttle, 0.0, 1.0),
            brake: clean(input.brake, 0.0, 1.0),
            steer: clean(input.steer, -1.0, 1.0),
            handbrake: input.handbrake,
            boost: input.boost,
        };
        // on two wheels, until they are no longer under it
        if self.step_ride(&sanitized, world) {
            self.update_camera(world, dt);
            return footprint_feedback;
        }
        let spec = self.spec;
        let inp = if self.occupied && !self.wrecked {
            sanitized
        } else {
            VehicleInput {
                throttle: 0.0,
                brake: 1.0,
                steer: 0.0,
                handbrake: true,
                boost: false,
            }
        };
        for i in 0..4 {
            self.wheels[i].attached = !self.damage.detached(PartKind::wheel(i));
        }
        let fwd = self.forward();
        let up = self.up();
        let v_fwd = self.vel.dot(fwd);
        let mass = spec.mass_kg;
        let sag = mass * G * 0.25 / spec.suspension_stiffness;

        // ---- drivetrain intent: forward / brake / reverse
        let (mut drive, mut brake) = (inp.throttle, inp.brake);
        if self.gear < 0 {
            if inp.throttle > 0.05 && v_fwd > -1.0 {
                self.gear = 1;
                self.target_gear = 1;
            } else {
                drive = inp.brake;
                brake = if v_fwd < -1.0 { inp.throttle } else { 0.0 };
            }
        } else if inp.brake > 0.05 && inp.throttle < 0.05 && v_fwd < 0.8 && self.occupied {
            self.gear = -1;
            self.target_gear = -1;
            drive = inp.brake;
            brake = 0.0;
        }
        if self.occupied && !self.wrecked {
            let slip = self
                .wheels
                .iter()
                .filter(|w| w.contact)
                .map(|w| w.slip_ratio.abs())
                .sum::<f32>()
                / 4.0;
            (drive, brake) = self.crawl.govern(drive, brake, v_fwd.abs(), slip);
        }
        self.update_gearbox(v_fwd, drive);

        // ---- steering (speed-sensitive authority, smoothed)
        let speed = self.vel.length();
        let auth = 0.42 + 0.58 / (1.0 + (speed / 42.0).powi(2));
        // a bent front end pulls and wanders (damage penalties)
        let dp = self.damage.penalties();
        let wander = dp.steer_slop
            * (self.time * 2.3).sin()
            * (0.6 + 0.4 * (self.time * 5.1).sin())
            * smoothstep(2.0, 12.0, speed);
        let steer_target = inp.steer * spec.max_steer_rad * auth
            + if self.occupied {
                dp.steer_bias + wander
            } else {
                0.0
            };
        let cur = self.steering;
        let steer = cur + (steer_target - cur).clamp(-3.2 * dt, 3.2 * dt);
        self.steering = steer;

        // ---- engine torque
        let fd = spec.final_drive();
        let ratio = match self.gear {
            -1 => -spec::REVERSE_RATIO,
            g if g >= 1 => spec.gear_ratios[(g - 1) as usize],
            _ => 0.0,
        } * self.crawl.range();
        let health = (1.0 - self.damage.front_peak * 0.58).clamp(0.32, 1.0)
            * if self.submerged > 0.6 { 0.0 } else { 1.0 }
            * self.bay.as_ref().map_or(1.0, Bay::power);
        self.boosting = inp.boost && drive > 0.1 && self.boost_charge > 0.02;
        if self.boosting {
            self.boost_charge = (self.boost_charge - dt * 0.28).max(0.0);
        } else {
            self.boost_charge = (self.boost_charge + dt * 0.05).min(1.0);
        }
        let (mut driven_omega_sum, mut driven_count) = (0.0f32, 0u32);
        for i in 0..4 {
            if self.wheels[i].attached && (spec.front_drive_bias > 0.0 || i >= 2) {
                driven_omega_sum += self.wheels[i].omega;
                driven_count += 1;
            }
        }
        let wheel_rpm = if driven_count == 0 {
            0.0
        } else {
            driven_omega_sum / driven_count as f32 * 60.0 / std::f32::consts::TAU
        };
        let engine_from_wheels = (wheel_rpm * ratio * fd).abs();
        let launch = spec::IDLE_RPM + 2600.0 * drive;
        let rpm_t = if self.shift_timer > 0.0 {
            self.rpm * 0.8
        } else {
            engine_from_wheels
                .max(launch.min(spec.redline_rpm * 0.55))
                .max(spec::IDLE_RPM)
        };
        let dead = self.bay.as_ref().is_some_and(|b| !b.runs());
        self.rpm = approach_exp(self.rpm, if dead { 0.0 } else { rpm_t.min(spec.redline_rpm * 1.02) }, if dead { 3.0 } else { 18.0 }, dt);
        let t_engine = if self.shift_timer > 0.0 || ratio == 0.0 {
            0.0
        } else {
            spec.peak_torque()
                * spec.torque_curve(self.rpm)
                * drive
                * health
                * if self.boosting { 1.42 } else { 1.0 }
        };
        let caught_fire = self.step_bay(t_engine, spec.peak_torque(), brake, dt);
        if caught_fire && !self.burning && !self.wrecked {
            self.engine_health = self.engine_health.min(wreck::FIRE - 1.0);
        }
        // a shaft that lies on the road turns nothing
        let t_axle = if self.bay.as_ref().is_none_or(Bay::drives) { t_engine * ratio * fd } else { 0.0 };
        let pedal = brake * self.bay.as_ref().map_or(1.0, Bay::brakes);
        let wheel_inertia = spec.wheel_inertia();

        // ---- wheels: multi-point contact patches, springs, tyres
        let mut force = Vec3::new(0.0, -G * mass, 0.0);
        let mut torque = (self.rot * self.heft.center).cross(force);
        let mut comp = [0.0f32; 4];
        let mut contacts = 0;
        let mut ray_hit = [false; 4];
        let mut edges: [Option<(f32, Vec3)>; 4] = [None; 4];
        let r = spec.wheel_radius_m;
        let d_max = spec.suspension_rest_m + 0.06;
        let static_n = mass * G * 0.25;
        let tyre_area = spec.wheel_width_m * r * 0.65 * self.crawl.area_scale();
        // adaptive patch LOD (xtricky tire-contact.js): 5x3 when crawling, 3x1 at speed
        let (nu, nv) = if speed > 12.0 {
            (3usize, 1usize)
        } else if speed > 5.0 || !self.occupied {
            (3, 3)
        } else {
            (5, 3)
        };
        let pen = self.damage.penalties();
        let size = self.tyre_size();
        for i in 0..4 {
            if self.crawl.capable {
                // the pump on board only keeps up with a tyre that holds air
                let full = self.crawl.pressure_bar;
                let t = &mut self.tyres[i];
                t.cold_bar = if self.corners[i].leak > 0.0 { t.cold_bar.min(full) } else { full };
            }
            let bar = self.tyres[i].pressure_bar();
            let mut worn = self.corners[i].drop(&size, bar, self.wheels[i].spin);
            if !self.corners[i].bare() {
                worn += self.tyres[i].sag(self.wheels[i].spin, self.wheels[i].omega * dt);
            }
            // bent arms, and joints that give to whoever pushes
            let gives = (self.lateral_n[i] / static_n).clamp(-1.0, 1.0);
            let crooked = self.corners[i].toe + self.corners[i].play * gives;
            let w = &mut self.wheels[i];
            w.steer = crooked + if i < 2 { steer } else { 0.0 };
            w.sidewall = 0.0;
            w.causal_response = None;
            if !w.attached {
                w.contact = false;
                w.contacts = 0;
                continue;
            }
            let m_local = w.hub_rest + Vec3::Y * (spec.suspension_rest_m - sag);
            let m = self.pos + self.rot * m_local;
            let dir = -up;
            if dir.y > -0.3 {
                w.contact = false;
                w.contacts = 0;
                w.hub = m + dir * d_max;
                continue;
            }
            let (ss, cs) = w.steer.sin_cos();
            let wf = self.rot * Vec3::new(-ss, 0.0, cs);
            let wfh = Vec3::new(wf.x, 0.0, wf.z).normalize_or(Vec3::Z);
            let wsh = Vec3::new(-wfh.z, 0.0, wfh.x);
            let d_prev = (spec.suspension_rest_m - w.compression).clamp(0.0, d_max);
            let centre = m + dir * (d_prev + r);
            let hub_y = m.y + dir.y * d_prev;
            // sample the ground under a curved footprint; each sample needs the
            // hub at `g + r*sqrt(1-u^2)`; the highest demand carries the wheel
            // (+ one refined corner per row and step: up to 5x3 + 3x4)
            let mut samples = [(Vec3::ZERO, 0.0f32, 0.0f32); 27];
            let mut ns = 0;
            let mut best = f32::MAX;
            // the highest sharp step under the wheel: demand, height, place
            let mut step = (f32::MAX, 0.0f32, Vec3::ZERO);
            let ground_at = |u: f32, sx: f32| {
                let q = centre + wfh * (u * r) + wsh * sx;
                (
                    q,
                    world.ground_below(Vec3::new(q.x, m.y + 0.05, q.z)) - w.sink,
                )
            };
            let push = |q: Vec3,
                        g: f32,
                        u: f32,
                        samples: &mut [(Vec3, f32, f32); 27],
                        ns: &mut usize,
                        best: &mut f32| {
                // ground above the hub is a wall for the tyre, not a floor
                if g > hub_y || *ns >= samples.len() {
                    return;
                }
                let d = (m.y - g) / -dir.y - r * (1.0 - u * u).max(0.0).sqrt();
                samples[*ns] = (Vec3::new(q.x, g, q.z), d, u);
                *ns += 1;
                *best = best.min(d);
            };
            for b in 0..nv {
                let sx = if nv == 1 {
                    0.0
                } else {
                    (b as f32 / (nv - 1) as f32 - 0.5) * spec.wheel_width_m * 0.8
                };
                // the row is probed out to the whole tyre circle (u = +-1) so
                // a kerb or rock step is found before it reaches the patch
                let n_row = nu + 2;
                let mut row = [(0.0f32, Vec3::ZERO, 0.0f32); 7];
                let mut any_jump = false;
                for a in 0..n_row {
                    // probes at the circle's ends (u = +-1) only look for edges
                    let probe = a == 0 || a == nu + 1;
                    let u = if probe {
                        if a == 0 { -1.0 } else { 1.0 }
                    } else if nu == 1 {
                        0.0
                    } else {
                        -0.8 + 1.6 * (a - 1) as f32 / (nu - 1) as f32
                    };
                    let (q, g) = ground_at(u, sx);
                    if !probe {
                        push(q, g, u, &mut samples, &mut ns, &mut best);
                    }
                    if a > 0 && (g - row[a - 1].2).abs() > 0.015 {
                        any_jump = true;
                    }
                    row[a] = (u, q, g);
                }
                if !any_jump {
                    continue;
                }
                // On a smooth planar ramp all row samples are collinear with a bounded
                // physical slope; verify linearity with one asymmetric interior probe
                // (u = 0.37 across the first interior segment) so symmetric 2-step stairs
                // cannot alias onto the chord.
                const MAX_SMOOTH_SLOPE: f32 = 0.75;
                let (u_first, _, g_first) = row[0];
                let (u_last, _, g_last) = row[n_row - 1];
                let span = u_last - u_first;
                let slope = (g_last - g_first) / span;
                let phys_slope = (slope / r.max(1e-3)).abs();
                let max_du = (1..n_row)
                    .map(|a| (row[a].0 - row[a - 1].0).abs())
                    .fold(0.0f32, f32::max);
                let collinear = span.abs() > 1e-4
                    && phys_slope <= MAX_SMOOTH_SLOPE
                    && slope.abs() * max_du < 0.64
                    && (1..n_row - 1).all(|a| {
                        let pred = g_first + slope * (row[a].0 - u_first);
                        (row[a].2 - pred).abs() <= 0.002
                    });
                let row_smooth = collinear && {
                    let u_chk = row[1].0 + 0.37 * (row[2].0 - row[1].0);
                    let (_, gc) = ground_at(u_chk, sx);
                    let pred = g_first + slope * (u_chk - u_first);
                    (gc - pred).abs() <= 0.004
                };
                if row_smooth {
                    continue;
                }
                for a in 1..n_row {
                    let (u0, q0, g0) = row[a - 1];
                    let (u, q, g) = row[a];
                    // a step between two samples: bisect to the edge so the
                    // tyre meets the corner continuously (r*sqrt(1-u^2) above
                    // it) instead of jumping onto it when a sample crosses it
                    if (g - g0).abs() > 0.015 {
                        let du = (u - u0).abs();
                        let seg_slope = (g - g0).abs() / (du * r).max(1e-4);
                        let um = 0.5 * (u0 + u);
                        let (qm, gm) = ground_at(um, sx);
                        let linear_mid = (gm - 0.5 * (g0 + g)).abs() <= 0.004
                            && seg_slope <= MAX_SMOOTH_SLOPE
                            && (g - g0).abs() < 0.64;
                        let smooth_seg = linear_mid
                            && ((g - g0).abs() <= 0.02 || {
                                // Asymmetric probe catches 2-step stairs whose middle tread hits 0.5.
                                let u_chk = u0 + 0.37 * (u - u0);
                                let (_, gc) = ground_at(u_chk, sx);
                                (gc - (g0 + 0.37 * (g - g0))).abs() <= 0.004
                            });
                        if smooth_seg {
                            continue;
                        }
                        let (mut lo, mut hi, mut g_hi, mut q_hi) = if g > g0 {
                            (u0, u, g, q)
                        } else {
                            (u, u0, g0, q0)
                        };
                        let mut g_lo = g.min(g0);
                        let g_lo_ref = g_lo;
                        if (gm - g_hi).abs() < (gm - g_lo_ref).abs() {
                            hi = um;
                            g_hi = gm;
                            q_hi = qm;
                        } else {
                            lo = um;
                            g_lo = gm;
                        }
                        for _ in 0..5 {
                            let um = 0.5 * (lo + hi);
                            let (qm, gm) = ground_at(um, sx);
                            if (gm - g_hi).abs() < (gm - g_lo_ref).abs() {
                                hi = um;
                                g_hi = gm;
                                q_hi = qm;
                            } else {
                                lo = um;
                                g_lo = gm;
                            }
                        }
                        // a real edge stays a jump at 1/64 the spacing; a
                        // slope or a ramp shrinks to nothing (samples cover it)
                        if g_hi - g_lo > 0.01 {
                            push(q_hi, g_hi, hi, &mut samples, &mut ns, &mut best);
                            let d = (m.y - g_hi) / -dir.y - r * (1.0 - hi * hi).max(0.0).sqrt();
                            if g_hi <= hub_y && d < step.0 {
                                step = (d, g_hi - g_lo, Vec3::new(q_hi.x, g_hi, q_hi.z));
                            }
                        }
                    }
                }
            }
            if best > d_max || ns == 0 {
                w.contact = false;
                w.contacts = 0;
                w.compression = 0.0;
                w.hub = m + dir * d_max;
                w.load = 0.0;
                continue;
            }
            if step.0 <= best + 0.01 {
                edges[i] = Some((step.1, step.2));
            }
            // support set: every sample within 5.5 cm of the highest contact
            let support_limit = best + 0.055;
            let (mut cp, mut ua, mut nk, mut mid) = (Vec3::ZERO, 0.0f32, 0u8, false);
            for &(p, d, u) in &samples[..ns] {
                if d <= support_limit {
                    cp += p;
                    ua += u;
                    nk += 1;
                    mid |= u.abs() < 0.05;
                }
            }
            cp /= f32::from(nk);
            ua /= f32::from(nk);
            ray_hit[i] = true;
            // a worn or flat tyre lets the hub down
            let best = best + worn;
            let x = spec.suspension_rest_m - best; // compression from free length
            comp[i] = x;
            w.contact = true;
            w.contacts = nk;
            w.contact_point = cp;
            let travel = spec.suspension_travel_m * pen.travel_scale[i];
            w.hub = m + dir * best.clamp(spec.suspension_rest_m - travel - sag, d_max);
            let terrain_gap = (cp.y + w.sink - world.height(cp.x, cp.z)).abs();
            let on_terrain = terrain_gap < 0.05;
            // keep contact normals within ~45 deg of vertical: steeper means a
            // wall the hull and sidewall handle, not a surface to drive on
            let tame = |n: Vec3| if n.y < 0.7 { Vec3::Y } else { n };
            // an edge: the support sits off-centre and the patch centre hangs free
            w.edge = ua.abs() > 0.3 && !mid;
            w.normal = if w.edge {
                // the tyre rides an edge (rock step, kerb): push from the edge to the hub
                let n = (w.hub - cp).normalize_or(Vec3::Y);
                if n.y < 0.7 {
                    (n + Vec3::Y * (0.7 - n.y) * 2.0).normalize_or(Vec3::Y)
                } else {
                    n
                }
            } else if on_terrain {
                world.normal(cp.x, cp.z)
            } else {
                // decks, domed rocks: slope of the walkable surface
                let e = 0.15;
                let gb = |dx: f32, dz: f32| {
                    world.ground_below(Vec3::new(cp.x + dx, m.y + 0.05, cp.z + dz))
                };
                tame(
                    Vec3::new(gb(-e, 0.0) - gb(e, 0.0), 2.0 * e, gb(0.0, -e) - gb(0.0, e))
                        .normalize_or(Vec3::Y),
                )
            };
            let patch = ContactPatch {
                center: cp,
                normal: w.normal,
                area_m2: tyre_area,
                load_n: w.load,
                velocity: self.vel,
                kind: ContactKind::Tire,
            };
            let footprint = if let Some(field) = field
                && self.causal_footprint_sampling != CausalFootprintSampling::Center
            {
                let sigma_long = (0.4 * r).max(1e-3);
                let sigma_lat = (0.2 * spec.wheel_width_m).max(1e-3);
                let probes = samples[..ns]
                    .iter()
                    .filter(|&&(_, d, _)| d <= support_limit)
                    .flat_map(|&(p, _, _)| {
                        if nv != 1 || w.edge || !w.normal.is_finite() || w.normal.y < 0.6 {
                            return [Some(p), None, None];
                        }
                        // At speed, restore only the material footprint's lateral coverage.
                        // The 3×1 geometric support continues to set the load and contact point.
                        let shoulder = wsh * (spec.wheel_width_m * 0.4);
                        let probe = |offset| {
                            material_shoulder_probe(world, p, offset, w.normal, m.y + 0.05, w.sink)
                        };
                        [Some(p), probe(-shoulder), probe(shoulder)]
                    })
                    .flatten()
                    .map(|p| {
                        let weight = if self.causal_footprint_sampling
                            == CausalFootprintSampling::Gaussian
                        {
                            let offset = p - cp;
                            let u = offset.dot(wfh) / sigma_long;
                            let v = offset.dot(wsh) / sigma_lat;
                            (-0.5 * (u * u + v * v)).exp()
                        } else {
                            1.0
                        };
                        let covered_owner = if !w.edge
                            && w.normal.is_finite()
                            && w.normal.y >= 0.6
                            && (p - cp).dot(w.normal).abs()
                                <= MATERIAL_PLANE_TOLERANCE_M * w.normal.y
                        {
                            let ground = p + Vec3::Y * w.sink;
                            let terrain = (ground.y - world.height(ground.x, ground.z)).abs()
                                <= MATERIAL_PLANE_TOLERANCE_M;
                            (terrain == (terrain_gap <= MATERIAL_PLANE_TOLERANCE_M))
                                .then_some(ground)
                        } else {
                            None
                        };
                        (p, weight, covered_owner)
                    });
                field.footprint_response(&patch, self.time, probes)
            } else {
                None
            };
            w.causal_response = if let Some((response, coverage)) = footprint {
                footprint_feedback[i] = coverage;
                Some(response)
            } else {
                world.causal_surface_response(&patch, self.time)
            };
            w.response = w
                .causal_response
                .map_or_else(|| world.surface_response(&patch, self.time), |c| c.surface);
            w.surface = w.response.legacy;
            w.water = w.response.water_depth_m;
            // sinking lowers the contact (smoothed: soft ground yields over time)
            w.sink += (w.response.sink_m - w.sink) * (4.0 * dt).min(1.0);
            contacts += 1;
        }
        // sharp edges: what the air in the tyre cannot take goes into the rim and the arms
        for i in 0..4 {
            if let Some((high, at)) = edges[i] {
                self.meet_edge(i, high, at, &size, world);
            }
        }
        // sidewalls: at crawl speed the tyre's side rubs rock faces and walls
        if speed < 8.0 {
            for i in 0..4 {
                let w = self.wheels[i];
                if !w.attached {
                    continue;
                }
                let h = w.hub;
                let push = world.push_out(Vec3::new(h.x, h.y - r * 0.3, h.z), r * 0.85);
                let p = push.length();
                if p <= 1e-4 {
                    continue;
                }
                let n = Vec3::new(push.x, 0.0, push.y) / p;
                let v_n = (self.vel + self.ang.cross(h - self.pos)).dot(n);
                let f = (p * 75_000.0 - v_n * 1800.0).clamp(0.0, 2.0 * static_n);
                force += n * f;
                torque += (h - self.pos).cross(n * f);
                self.wheels[i].sidewall = p;
            }
        }
        // springs + dampers + anti-roll bars
        let k = spec.suspension_stiffness;
        let c = spec.suspension_damping;
        let mut loads = [0.0f32; 4];
        let mut lifts = [Vec3::ZERO; 4];
        // active suspension: soft air springs and pumps in place of the
        // springs, dampers and anti-roll bars; the rubber stops stay
        let active = self.level.as_mut().map(|level| {
            let i = spec.inertia();
            level.loads(&level::Ride {
                dt,
                mass,
                inertia: [i[0], i[2]],
                pos: self.pos,
                rot: self.rot,
                vel: self.vel,
                ang: self.ang,
                hubs: std::array::from_fn(|i| self.wheels[i].hub_rest),
                ground: std::array::from_fn(|i| {
                    let w = &self.wheels[i];
                    let mount = self.pos
                        + self.rot * (w.hub_rest + Vec3::Y * (spec.suspension_rest_m - sag));
                    let drop = if ray_hit[i] { spec.suspension_rest_m - comp[i] } else { d_max };
                    mount.y - up.y * drop - r
                }),
                touching: ray_hit,
                squeeze: &comp,
                speed: std::array::from_fn(|i| {
                    if ray_hit[i] { (comp[i] - self.wheels[i].compression) / dt } else { 0.0 }
                }),
                sag,
                travel: std::array::from_fn(|i| spec.suspension_travel_m * pen.travel_scale[i]),
                wheel_radius: r,
                parked: !self.occupied && speed < 0.5,
            })
        });
        for i in 0..4 {
            if !ray_hit[i] {
                self.wheels[i].compression = 0.0;
                continue;
            }
            let x = comp[i];
            let xdot = (x - self.wheels[i].compression) / dt;
            // digressive damper: past the knee the shim stack blows off, so
            // a kerb or rock step hit at speed does not slam the body
            let knee = 0.3;
            let v_d = if xdot.abs() <= knee {
                xdot
            } else {
                xdot.signum() * (knee + 0.3 * (xdot.abs() - knee))
            };
            // springs are made for the weight they carry, so an empty car sits level
            let own = 2.0 * if i < 2 { self.heft.front } else { 1.0 - self.heft.front };
            let tired = self.corners[i];
            let whole = if tired.spring_broken { 0.6 } else { 1.0 };
            let (k, c) = (k * own, c * own);
            let mut f = active.map_or_else(
                || k * whole * (x - tired.sag_m) + c * tired.damper * self.crawl.damping(xdot) * v_d.clamp(-2.0, 2.0),
                |a| a[i],
            );
            self.corners[i].stroke(c, v_d, dt);
            // crushed corners lose travel: the bump stop comes early. A
            // progressive rubber stop (quadratic over its first 4 cm) rather
            // than a steel wall, with its own light damping
            let bump = x - spec.suspension_travel_m * pen.travel_scale[i] - sag;
            if bump > 0.0 {
                let ramp = 0.04;
                let e = if bump < ramp {
                    bump * bump / (2.0 * ramp)
                } else {
                    bump - ramp * 0.5
                };
                let stop = k * 12.0 * e + c * smoothstep(0.0, ramp, bump) * v_d.max(0.0);
                f += stop;
                self.corners[i].bottom_out(bump, stop, xdot, dt);
            }
            let pair = i ^ 1;
            if ray_hit[pair] && active.is_none() {
                f += self.crawl.anti_roll() * k * (x - comp[pair]);
            }
            loads[i] = f.max(0.0);
            self.wheels[i].compression = x;
        }
        let was_air = self.airborne_time > 0.25;
        let mut landing_speed = 0.0f32;
        // static traction torque per wheel (open-differential split)
        let caps: [f32; 4] = std::array::from_fn(|i| {
            if ray_hit[i] {
                self.wheels[i].response.mu_static_long * spec.tire_grip * loads[i] * r
            } else {
                0.0
            }
        });
        let dry_axle = [0usize, 2].map(|a| {
            self.wheels[a].response.water_depth_m < 0.05
                && self.wheels[a + 1].response.water_depth_m < 0.05
        });
        // foot on both pedals of a standing car: the brakes hold the wheels
        // the engine does not turn, and the others spin
        let burnout = inp.throttle > 0.5
            && inp.brake > 0.2
            && self.gear >= 0
            && speed < 4.0
            && !self.crawl.low_range
            && (spec.front_drive_bias == 0.0 || spec.front_drive_bias == 1.0);
        let hard = |resp: &SurfaceResponse| {
            resp.mix.get(crate::Material::Asphalt) + resp.mix.get(crate::Material::Cobble)
        };
        for i in 0..4 {
            if !ray_hit[i] {
                self.wheels[i].load = 0.0;
                let work = tyre::Work {
                    roll_mps: self.wheels[i].omega * r,
                    ground_mps: speed,
                    air_c: self.air_c,
                    ..Default::default()
                };
                self.tyres[i].step(&size, &work, dt);
                continue;
            }
            let n_load = loads[i];
            let w = self.wheels[i];
            let resp = w.response;
            let cp = w.contact_point;
            let rcp = cp - self.pos;
            // the ground pushes square to itself, however the body leans: the
            // arms carry the rest. On an edge (kerb, rock step) that is along
            // the edge normal: part lifts the wheel, part stops it
            let fs = w.normal * (n_load / w.normal.dot(up).max(0.6));
            lifts[i] = fs;
            force += fs;
            torque += (self.rot * w.hub_rest).cross(fs);
            // tyre frame on the contact plane
            let (ss, cs) = w.steer.sin_cos();
            let wf = self.rot * Vec3::new(-ss, 0.0, cs);
            let n = w.normal;
            let f = (wf - n * wf.dot(n)).normalize_or(fwd);
            let side = n.cross(f);
            let v_c = self.vel + self.ang.cross(rcp);
            let v_long = v_c.dot(f);
            let v_lat = v_c.dot(side);
            if was_air {
                landing_speed = landing_speed.max(-v_c.dot(n));
            }
            // load sensitivity: (N / N_static)^-0.10
            let ls = if n_load > 1.0 {
                (n_load / static_n).powf(-0.10).clamp(0.65, 1.2)
            } else {
                1.0
            };
            // wet tyres stay slick on rock and ice after a ford; aired-down tyres conform
            let slick = 1.0
                - 0.3
                    * self.grime.tyre_wet[i]
                    * (resp.mix.get(crate::Material::Rock) + resp.mix.get(crate::Material::Ice))
                        .min(1.0);
            let road = (hard(&resp) + resp.mix.get(crate::Material::Rock)).min(1.0);
            let rubber = self.tyres[i];
            let worn = self.corners[i];
            let flat = rubber.burst || rubber.pressure_bar() < 0.4;
            let hub_speed = (v_c - n * v_c.dot(n)).length();
            let grip = spec.tire_grip
                * ls
                * slick
                * self.crawl.grip_scale(hard(&resp))
                * rubber.grip(&size, road, hub_speed, resp.water_depth_m)
                * worn.grip(road);
            // shear-limited traction: soft ground tears before the rubber slips
            let shear_lim =
                |mu: f32| resp.shear_strength_pa * tyre_area + 0.45 * mu * grip * n_load;
            let lx_static =
                (resp.mu_static_long * grip * n_load).min(shear_lim(resp.mu_static_long));
            // drive + brake on the wheel spin
            let ww = &mut self.wheels[i];
            let front = i < 2;
            let share = if front {
                spec.front_drive_bias
            } else {
                1.0 - spec.front_drive_bias
            };
            let n_axle = if front {
                usize::from(self.damage.detached(PartKind::WheelFL))
                    + usize::from(self.damage.detached(PartKind::WheelFR))
            } else {
                usize::from(self.damage.detached(PartKind::WheelRL))
                    + usize::from(self.damage.detached(PartKind::WheelRR))
            };
            let mut t_drive = t_axle * share / (2 - n_axle).max(1) as f32;
            if self.crawl.capable
                && n_axle == 0
                && !self.crawl.lockers[usize::from(!front)]
                && dry_axle[usize::from(!front)]
            {
                t_drive = crawl::open_split(
                    t_drive,
                    caps[i],
                    caps[i ^ 1],
                    if self.crawl.low_range { 30.0 } else { 1500.0 },
                );
            }
            let lock = inp.handbrake && !front;
            let mut t_brake = spec.brake_force_n * r * 0.25 * pedal * if front { 1.2 } else { 0.8 };
            if burnout {
                let driven = share > 0.0;
                t_brake = if driven { 0.0 } else { t_brake.max(spec.brake_force_n * r * 0.4) };
            }
            let peak = rubber.compound.peak;
            if lock {
                t_brake = t_brake.max(spec.brake_force_n * r * 0.4);
            } else if self.abs && !burnout {
                t_brake = t_brake.min(lx_static * r * 1.05);
                if ww.slip_ratio < -1.1 * peak[0] && v_long > 2.0 {
                    t_brake *= 0.6;
                }
            }
            // rolling resistance (sinking adds bulldozing, a soft tyre works harder)
            let drags = if worn.bare() {
                0.03
            } else if flat {
                0.08
            } else {
                0.0
            };
            let roll = (resp.rolling * rubber.softness(&size).powf(0.4) + drags) * n_load * r;
            // loose ground gives way instead of letting go: little is lost past the peak
            let slide = lerp(0.96, rubber.compound.slide, road);
            // Broadside and fast, a tyre no longer slides on its tread. Its sidewall folds under and
            // the rim digs into the road, at once if it is flat; soft ground piles up in front of it.
            // That grip is more than a car needs to stand up over its wheels.
            let across = v_lat.abs();
            let broad = smoothstep(0.8, 1.25, across.atan2(v_long.abs()));
            let under = if flat { 1.0 } else { smoothstep(1.25, 2.0, n_load / static_n) };
            let digs = broad
                * lerp(1.7 * smoothstep(4.0, 10.0, across), 1.9 * under * smoothstep(3.0, 7.0, across), road);
            if broad > 0.9 && road > 0.5 && across > 15.0 && under > 0.5 && !flat {
                self.tyres[i].burst = true;
                self.events.push(VehicleEvent::TyreBurst { wheel: i as u8, pos: cp });
            }
            // static -> dynamic friction by slip speed, combined slip
            let limits = |slip_v: f32| {
                let (mu_l, mu_y) = resp.mu_at(slip_v, v_lat);
                (
                    (mu_l * grip * n_load).min(shear_lim(mu_l)).max(1.0),
                    (mu_y * grip * n_load).max(digs * n_load).max(1.0),
                )
            };
            let pull = |omega: f32| {
                let (lx, ly) = limits(omega * r - v_long);
                tyre::force(omega * r, [v_long, v_lat], [lx, ly], peak, slide)
            };
            ww.omega = if lock {
                0.0
            } else {
                tyre::solve_spin(ww.omega, t_drive, t_brake + roll, wheel_inertia, r, dt, |w| {
                    pull(w).0[0]
                })
            };
            let slip_v = ww.omega * r - v_long;
            let (lx, ly) = limits(slip_v);
            let ([mut fx, mut fy], rho) = pull(ww.omega);
            let m_q = mass * 0.25;
            if t_brake > t_drive.abs() && ww.omega == 0.0 && v_long.abs() < 0.6 {
                // a braked, stopped wheel holds against gravity up to static friction
                // (xtricky crawler brake hold; wet rock lets go)
                fx = (m_q * (-v_long / dt + G * f.y) - n_load * up.dot(f))
                    .clamp(-lx_static, lx_static);
            }
            // lateral: never more than stops the slide within the tick
            // (gravity-aware when crawling)
            let alpha = v_lat.atan2(v_long.abs().max(1.0));
            let slow = v_c.length() < 2.0 && (ww.omega * r).abs() < 3.0;
            let stops = m_q * (-v_lat / dt + if slow { G * side.y } else { 0.0 });
            let lateral_limit_n = if slow { ly } else { fy.abs() };
            fy = stops.clamp(-lateral_limit_n, lateral_limit_n);
            if self.lateral_relaxation_length_m > 0.0 && !slow && n_load > 0.0 {
                fy = lateral_response::relax_force(
                    previous_lateral_force_n[i],
                    fy,
                    lateral_limit_n,
                    v_long.abs().max(1.0) * dt,
                    self.lateral_relaxation_length_m,
                );
            }
            // a leaning tyre pushes the way it leans, as far as it has grip left
            fy = (fy - n_load * worn.camber * (1.0 - rho.min(1.0))).clamp(-ly, ly);
            self.lateral_n[i] = fy;
            let e = (fx / lx).powi(2) + (fy / ly).powi(2);
            if e > 1.0 {
                let k = 1.0 / e.sqrt();
                fx *= k;
                fy *= k;
            }
            if self.lateral_relaxation_length_m > 0.0 && n_load > 0.0 {
                self.lateral_force_n[i] = fy;
            }
            ww.traction = rho.max(e.sqrt()).min(1.5);
            ww.slip_ratio = (slip_v / v_long.abs().max(1.0)).clamp(-1.0, 1.0);
            ww.slip_angle = alpha;
            ww.load = n_load;
            let sliding = (rho > 0.9) as u8 as f32;
            let slipping =
                (ww.slip_ratio.abs() - 0.15).max(0.0) * 2.0 + (alpha.abs() - 0.12).max(0.0) * 3.0;
            ww.skid = approach_exp(
                ww.skid,
                (slipping * sliding.max(0.3)).clamp(0.0, 1.0) * smoothstep(1.0, 4.0, v_c.length()),
                10.0,
                dt,
            );
            let mudness = (resp.mix.get(crate::Material::Mud)
                + 0.4 * resp.mix.get(crate::Material::Soil)
                + 0.2 * resp.mix.get(crate::Material::Gravel))
            .min(1.0);
            let roll = ww.omega * r;
            self.grime.wheel(
                i,
                dt,
                mudness,
                resp.moisture,
                resp.water_depth_m,
                slip_v,
                v_c.length(),
                roll,
            );
            let mut ft = f * fx + side * fy;
            let tread_slip = side * v_lat - f * slip_v;
            let work = tyre::Work {
                slip_w: (-ft.dot(tread_slip)).max(0.0),
                rolling_w: roll / r * (ww.omega * r).abs(),
                patch_m2: spec.wheel_width_m * r * 0.24 * rubber.softness(&size).powf(0.7),
                roll_mps: ww.omega * r,
                ground_mps: hub_speed,
                spin: ww.spin,
                hard: road,
                water_m: resp.water_depth_m,
                air_c: self.air_c,
                lean: worn.camber,
            };
            // a bare rim throws sparks and grinds away; a flat tyre goes to shreds
            let metal = self.corners[i].sparks(hub_speed, tread_slip.length(), road);
            if metal > 0.15 {
                self.events.push(VehicleEvent::Scrape { pos: cp, intensity: metal });
            }
            if self.corners[i].roll(flat, roll.abs().max(hub_speed), work.slip_w, n_load, road, dt) {
                self.tyres[i].burst = true;
                self.events.push(VehicleEvent::TyreShed { wheel: i as u8, pos: cp });
            }
            self.tyres[i].cold_bar = (self.tyres[i].cold_bar - self.corners[i].leak * dt).max(0.0);
            if worn.bare() {
                (self.tyres[i].smoke, self.tyres[i].mark) = (0.0, 0.0);
            } else if self.tyres[i].step(&size, &work, dt) {
                self.events.push(VehicleEvent::TyreBurst { wheel: i as u8, pos: cp });
            }
            if n_load > 0.0 {
                self.wheel_contact_telemetry[i] = Some(WheelContactTelemetry {
                    contact_point: cp,
                    normal: n,
                    load_n: n_load,
                    contact_velocity_mps: v_c,
                    tread_slip_velocity_mps: tread_slip,
                    tire_force_n: ft,
                    slip_work_j: (-ft.dot(tread_slip) * dt).max(0.0),
                });
            }
            // water / wet mud: viscous drag relative to the flow (the current pushes)
            if resp.viscous_drag > 0.0 {
                let flow = Vec3::new(resp.water_flow.x, 0.0, resp.water_flow.y);
                let rel = v_c - flow;
                let rel = rel - n * rel.dot(n);
                let fd = -rel * resp.viscous_drag;
                let cap = m_q * rel.length() / dt;
                ft += fd.clamp_length_max(cap);
            }
            // tyre forces act at a raised roll centre (keeps the car planted)
            // while it drives; one that slides broadside leans on the road itself
            let app = rcp + (self.pos - cp) * (ROLL_CENTER * (1.0 - broad * smoothstep(2.0, 6.0, across)));
            force += ft;
            torque += app.cross(ft);
            // tyre buoyancy
            if resp.water_depth_m > 0.0 {
                let imm = (resp.water_depth_m / (2.0 * r)).min(1.0);
                let rho = 1000.0 + 250.0 * resp.mix.get(crate::Material::Mud);
                let fb =
                    Vec3::Y * rho * G * std::f32::consts::PI * r * r * spec.wheel_width_m * imm;
                force += fb;
                torque += rcp.cross(fb);
            }
        }
        // ---- crawler hardware: lockers tie an axle's wheels together; low
        // range locks the transfer case (front and rear turn together)
        for (axle, (a, b)) in [(0usize, 1usize), (2, 3)].into_iter().enumerate() {
            if self.crawl.lockers[axle] && self.wheels[a].attached && self.wheels[b].attached {
                let m = 0.5 * (self.wheels[a].omega + self.wheels[b].omega);
                self.wheels[a].omega = m;
                self.wheels[b].omega = m;
            }
        }
        if self.crawl.low_range && self.wheels.iter().all(|w| w.attached) {
            let f = 0.5 * (self.wheels[0].omega + self.wheels[1].omega);
            let rr = 0.5 * (self.wheels[2].omega + self.wheels[3].omega);
            let d = 0.5 * (rr - f);
            for i in 0..4 {
                self.wheels[i].omega += if i < 2 { d } else { -d };
            }
        }
        {
            let rough = self
                .wheels
                .iter()
                .filter(|w| w.contact)
                .map(|w| {
                    let m = w.response.mix.get(crate::Material::Rock)
                        + w.response.mix.get(crate::Material::Mud)
                        + w.response.mix.get(crate::Material::Sand) * 0.6;
                    let steep = smoothstep(0.93, 0.8, w.normal.y);
                    (m + steep + if w.edge { 1.0 } else { 0.0 }).min(1.0)
                })
                .fold(0.0f32, f32::max);
            // fording: keep the momentum (no automatic range change in water)
            let rough = if self
                .wheels
                .iter()
                .any(|w| w.contact && w.response.water_depth_m > 0.1)
            {
                0.0
            } else {
                rough
            };
            let front_unloaded = (0..2).any(|i| {
                self.wheels[i].attached
                    && (!self.wheels[i].contact || self.wheels[i].load < static_n * 0.15)
            });
            let spin = self
                .wheels
                .iter()
                .filter(|w| w.contact)
                .map(|w| w.slip_ratio.abs())
                .fold(0.0f32, f32::max);
            let stuck = inp.throttle > 0.3 && speed < 0.8 && spin > 0.5;
            self.crawl
                .update(dt, speed, rough, front_unloaded, self.occupied, stuck);
        }
        if let Some(w) = self.winch.as_mut() {
            let hook = self.pos
                + self.rot
                    * Vec3::new(0.0, -spec.half_extents[1] * 0.3, spec.half_extents[2] + 0.1);
            w.reeling = self.occupied && inp.throttle < 0.05;
            let f = w.force(hook, dt);
            force += f;
            torque += (hook - self.pos).cross(f);
        }
        self.grime.dry(dt);
        // body in water: buoyancy (until it floods), drag relative to the current
        self.submerged = 0.0;
        if let Some(ws) = world.water_at(self.pos, self.time) {
            let [hx, hy, hz] = spec.half_extents;
            let body_h = 2.0 * hy + spec.cabin_height_m;
            let bottom = self.pos.y - hy;
            let frac = ((ws.height - bottom) / body_h).clamp(0.0, 1.0);
            if frac > 0.0 {
                self.submerged = frac;
                let vol = 4.0 * hx * hz * (2.0 * hy + 0.6 * spec.cabin_height_m) * 0.7;
                // a wading-rated body-on-frame truck: below the sills only the
                // frame, axles and tank displace water (open wheel wells, drained
                // floor), so it keeps its weight on the tyres through a ford
                let lift = if self.crawl.capable {
                    0.25 * frac.min(0.3) + (frac - 0.3).max(0.0)
                } else {
                    frac
                };
                let fb = 1000.0 * G * vol * lift * (1.0 - self.flood);
                force += Vec3::Y * fb;
                // floats level-ish: righting moment from the wide hull
                torque += up.cross(Vec3::Y) * fb * hx * 0.5;
                let flow = Vec3::new(ws.flow.x, 0.0, ws.flow.y);
                let rel = self.vel - flow;
                force -= rel * (2500.0 + 600.0 * rel.length()) * frac;
                self.ang *= 1.0 - (1.5 * frac * dt).min(0.5);
                if frac > 0.35 {
                    self.flood = (self.flood + dt / 30.0).min(0.9);
                }
            }
        }
        // free wheels spin down / keep visual spin
        for w in &mut self.wheels {
            if !w.contact && w.attached {
                w.omega *= 1.0 - 0.5 * dt;
            }
            w.spin = (w.spin + w.omega * dt).rem_euclid(std::f32::consts::TAU);
        }
        // aero drag + downforce
        let aero = 0.5 * 1.225 * spec.drag_area;
        force -= self.vel * self.vel.length() * aero;
        force -= up * (0.15 * self.vel.dot(fwd).powi(2));

        if let Some(level) = self.level.as_mut() {
            let (mut f, mut t) = (force + Vec3::Y * (G * mass), torque);
            for i in 0..4 {
                let lift = lifts[i];
                f -= lift;
                t -= (self.rot * self.wheels[i].hub_rest).cross(lift);
            }
            level.note(f, t);
        }

        // ---- integrate
        self.push(force * dt, torque * dt);
        self.ang *= 1.0 - 0.15 * dt;
        if contacts == 0 {
            self.airborne_time += dt;
        } else {
            if was_air && landing_speed > 4.0 {
                self.events.push(VehicleEvent::Landed {
                    speed: landing_speed,
                });
                self.trauma = (self.trauma + landing_speed / 20.0).min(1.0);
            }
            self.airborne_time = 0.0;
        }
        self.pos += self.vel * dt;
        let w = self.ang;
        self.rot = (Quat::from_scaled_axis(w * dt) * self.rot).normalize();

        // ---- collisions
        if !self.crashing() {
            self.collide_terrain(world);
        }
        if !self.crashing() {
            self.collide_props(world);
        }
        if self.crashing() {
            self.update_camera(world, dt);
            return footprint_feedback;
        }
        for i in 0..4 {
            if std::mem::take(&mut self.corners[i].lost) && self.wheels[i].attached {
                let out = self.rot * Vec3::X * if i % 2 == 0 { 1.0 } else { -1.0 };
                self.spawn_debris(PartKind::wheel(i), out, 2500.0);
            }
        }
        self.scrape_hubs(world);

        // ---- engine, fire, hinged panels
        self.step_engine(dt);
        if self.shell.is_none() {
            self.step_hinges(dt);
        }
        self.step_doors(dt);

        // ---- debris
        for d in &mut self.debris {
            d.body.step(world, dt);
            if !d.body.part.is_wheel() {
                d.body.contact_chassis(
                    self.pos,
                    self.rot,
                    Vec3::from_array(spec.half_extents),
                    self.vel,
                );
            }
        }
        if self.damage.engine_smoke && !self.smoke_sent {
            self.smoke_sent = true;
            self.events.push(VehicleEvent::EngineSmoke);
        }
        if self.damage.engine_fire && !self.fire_sent {
            self.fire_sent = true;
            self.events.push(VehicleEvent::EngineFire);
        }
        if self.damage.revision != self.parts_rev {
            self.parts = mesh::build_parts(&spec, &self.damage);
            self.parts_rev = self.damage.revision;
        }
        self.update_camera(world, dt);
        if !self.pos.is_finite()
            || !self.vel.is_finite()
            || !self.ang.is_finite()
            || !self.rot.is_finite()
        {
            let yaw = 0.0;
            let boxes = self.part_boxes.take();
            let pivots = self.panel_pivots;
            let relaxation = self.lateral_relaxation_length_m;
            let sampling = self.causal_footprint_sampling;
            let shell = self.shell.take().map(|s| Box::new(shell::Shell::new(s.pattern().clone())));
            let bay = self.bay.take().and(shell.as_ref()).map(|s| Bay::of(s.pattern()));
            let (tyres, corners, air_c, abs) = (self.tyres, self.corners, self.air_c, self.abs);
            let level = self.level.map(LevelRide::reset);
            *self = Self::with_spec(self.archetype, self.spec, Vec3::ZERO, yaw, world);
            (self.tyres, self.corners, self.air_c, self.abs, self.level) = (tyres, corners, air_c, abs, level);
            self.part_boxes = boxes;
            self.panel_pivots = pivots;
            self.shell = shell;
            self.bay = bay;
            if self.ride.is_none() {
                self.take_weight();
            }
            self.set_lateral_relaxation_length_m(relaxation);
            self.set_causal_footprint_sampling(sampling);
        }
        footprint_feedback
    }

    fn wheel_patch(&self, w: &Wheel) -> ContactPatch {
        ContactPatch {
            center: w.contact_point,
            normal: w.normal,
            area_m2: self.spec.wheel_width_m * self.spec.wheel_radius_m * 0.65,
            load_n: w.load,
            velocity: self.vel + self.ang.cross(w.contact_point - self.pos),
            kind: ContactKind::Tire,
        }
    }

    fn tread_slip_velocity(&self, w: &Wheel, patch: &ContactPatch) -> Vec3 {
        let (ss, cs) = w.steer.sin_cos();
        let wf = self.rot * Vec3::new(-ss, 0.0, cs);
        let n = patch.normal.normalize_or(Vec3::Y);
        let f = (wf - n * wf.dot(n)).normalize_or(self.forward());
        patch.velocity - f * (w.omega * self.spec.wheel_radius_m)
    }

    /// Queries a [`WorldField`] directly for wheel `wheel_idx`'s [`CausalSurfaceEvaluation`].
    #[must_use]
    pub fn evaluate_wheel_causal(
        &self,
        wheel_idx: usize,
        field: &WorldField,
        palette: &ResponsePalette,
    ) -> Option<CausalSurfaceEvaluation> {
        let w = self.wheels.get(wheel_idx)?;
        if !w.attached || !w.contact {
            return None;
        }
        let coord = surface_cell_coord(field, w.contact_point);
        let cell = field.get_cell(coord)?;
        let patch = self.wheel_patch(w);
        Some(SurfaceResponse::evaluate_from_causal_cell(
            cell, palette, &patch,
        ))
    }

    /// Feeds each contacting wheel's load, slip velocity, and contact patch back into `field`
    /// (compacting snow/mud, carving ruts, generating friction heat, and stirring loose dust).
    /// For out-of-step callers, estimates work from the provided wheel state and `dt`.
    pub fn apply_wheels_to_world_field(
        &self,
        field: &mut WorldField,
        palette: &ResponsePalette,
        dt: f32,
    ) -> [ContactFeedback; 4] {
        let mut out = [ContactFeedback::default(); 4];
        for (i, w) in self.wheels.iter().enumerate() {
            if !w.attached || !w.contact || w.load <= 0.0 {
                continue;
            }
            let coord = surface_cell_coord(field, w.contact_point);
            let patch = self.wheel_patch(w);
            let slip = self.tread_slip_velocity(w, &patch);
            out[i] = apply_contact_to_world_field_with_slip(
                field, coord, &patch, slip, None, palette, dt,
            );
        }
        out
    }

    /// Advances one 1/120 s tick using `field` & `palette` directly for off-road
    /// [`CausalSurfaceEvaluation`] traction and feeds wheel contact ruts/compaction/heat
    /// back into `field`. Opt-in footprint modes distribute solved work over
    /// owner-checked cells. Missing or ambiguous ownership keeps center feedback.
    pub fn step_120hz_causal(
        &mut self,
        input: &VehicleInput,
        world: &dyn WorldQuery,
        field: &mut WorldField,
        palette: &ResponsePalette,
    ) -> [ContactFeedback; 4] {
        let bridge = CausalWorldOverlay {
            inner: world,
            field,
            palette,
        };
        let coverage = self.step_120hz_with_field(input, &bridge, Some(&bridge));
        std::array::from_fn(|i| {
            let Some(sample) = self.wheel_contact_telemetry[i] else {
                return ContactFeedback::default();
            };
            let patch = ContactPatch {
                center: sample.contact_point,
                normal: sample.normal,
                area_m2: self.spec.wheel_width_m * self.spec.wheel_radius_m * 0.65,
                load_n: sample.load_n,
                velocity: sample.contact_velocity_mps,
                kind: ContactKind::Tire,
            };
            if let Some(coverage) = coverage[i] {
                return coverage.apply(
                    field,
                    &patch,
                    sample.tread_slip_velocity_mps,
                    sample.slip_work_j,
                    palette,
                    SIM_DT,
                );
            }
            let coord = surface_cell_coord(field, patch.center);
            apply_contact_to_world_field_with_slip(
                field,
                coord,
                &patch,
                sample.tread_slip_velocity_mps,
                Some(sample.slip_work_j),
                palette,
                SIM_DT,
            )
        })
    }

    /// Mirrors `update_drivetrain` shift bands, driven by real engine rpm.
    fn update_gearbox(&mut self, v_fwd: f32, drive: f32) {
        let dt = SIM_DT;
        if self.shift_timer > 0.0 {
            self.shift_timer -= dt;
            if self.shift_timer <= 0.0 {
                self.gear = self.target_gear;
                self.events
                    .push(VehicleEvent::GearShift { gear: self.gear });
            }
            return;
        }
        if self.gear < 1 {
            return;
        }
        // what is left of the box keeps third
        if self.bay.as_ref().is_some_and(|b| b.has(Fault::Gearbox)) {
            (self.gear, self.target_gear) = (3, 3);
            return;
        }
        let red = self.spec.redline_rpm;
        let fd = self.spec.final_drive();
        let range = self.crawl.range();
        let rpm_in = |g: i8| {
            v_fwd.max(0.0) / self.spec.wheel_radius_m
                * self.spec.gear_ratios[(g - 1) as usize]
                * range
                * fd
                * 60.0
                / std::f32::consts::TAU
        };
        let g = self.gear;
        if g < 6 && rpm_in(g) > red * 0.92 && drive > 0.1 {
            self.target_gear = g + 1;
            self.shift_timer = 0.16;
            self.gear = 0;
        } else if g > 1
            && rpm_in(g - 1) < red * 0.72
            && (rpm_in(g) < red * 0.42 || drive > 0.8 && rpm_in(g - 1) < red * 0.62)
        {
            self.target_gear = g - 1;
            self.shift_timer = 0.12;
            self.gear = 0;
        }
    }

    /// Chassis hull points (car-local) used against terrain and props, stack-allocated
    /// (14 points for road vehicles, 18 points for crawl-capable off-roaders).
    fn hull_points(&self) -> ([Vec3; 18], usize) {
        let [_, hy, hz] = self.spec.half_extents;
        let (lo, hi) = self.hull_box();
        let (hx, zs) = (
            |s: f32| if s < 0.0 { -lo.x } else { hi.x },
            |s: f32| if s < 0.0 { -lo.z } else { hi.z },
        );
        let yb = -hy * 0.78;
        let roof = hy * 0.9 + self.spec.cabin_height_m;
        // off-roaders have approach / departure angles: the bumpers sit high
        // behind sloped skid plates, so the hull's end points rise
        let yb_end = if self.crawl.capable {
            let overhang = (hz * 0.95 - self.spec.wheelbase_half_z).max(0.0);
            yb + (overhang * 0.75).min(hy * 0.9)
        } else {
            yb
        };
        let mut pts = [Vec3::ZERO; 18];
        let mut len = 0usize;
        for sx in [-1.0f32, 1.0] {
            for sz in [-1.0f32, 1.0] {
                pts[len] = Vec3::new(sx * hx(sx) * 0.9, yb_end, sz * zs(sz) * 0.95);
                len += 1;
                if self.crawl.capable {
                    // the belly between the axles stays low (skid plates)
                    pts[len] = Vec3::new(sx * hx(sx) * 0.9, yb, sz * self.spec.wheelbase_half_z);
                    len += 1;
                }
                pts[len] = Vec3::new(sx * hx(sx) * 0.68, roof, sz * zs(sz) * 0.25);
                len += 1;
                pts[len] = Vec3::new(sx * hx(sx), hy * 0.6, sz * zs(sz) * 0.9);
                len += 1;
            }
        }
        pts[len] = Vec3::new(0.0, yb_end, hi.z);
        len += 1;
        pts[len] = Vec3::new(0.0, yb_end, lo.z);
        len += 1;
        (pts, len)
    }

    /// Wheel `i` runs into a sharp edge at `at`, `high` metres above its road.
    fn meet_edge(&mut self, i: usize, high: f32, at: Vec3, size: &tyre::Size, world: &dyn WorldQuery) {
        let hub = self.wheels[i].hub;
        let v = (self.vel + self.ang.cross(hub - self.pos)).with_y(0.0);
        // which way it rises: a kerb rubbed along its length is no blow
        let g = |x: f32, z: f32| world.ground_below(Vec3::new(at.x + x, hub.y, at.z + z)).min(hub.y);
        let e = 0.03;
        let rise = Vec3::new(g(e, 0.0) - g(-e, 0.0), 0.0, g(0.0, e) - g(0.0, -e)).normalize_or_zero();
        let along = v.dot(rise);
        if along < 1.0 {
            return; // dropping off it, or along it
        }
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        let mass = self.heft.unsprung[i];
        // Broadside a wheel cannot roll over it: the edge holds the bottom of the car, the top goes
        // on. As much as the arms bear, and they do not come out of it straight.
        let broad = smoothstep(0.75, 0.95, rise.dot(self.rot * Vec3::X).abs()) * smoothstep(0.05, 0.11, high);
        if broad > 0.0 && self.corners[i].ready() {
            let holds = (along / self.lever(at, rise)).min(ARMS_HOLD) * broad;
            self.knock(at, -rise * holds);
            self.corners[i].bend(holds, side);
        }
        let hit = self.corners[i].strike(size, self.tyres[i].pressure_bar(), high, along, mass, side);
        if hit.metal <= 0.0 {
            return;
        }
        self.events.push(VehicleEvent::RimStrike { wheel: i as u8, pos: at, joules: hit.metal });
        if hit.metal > 150.0 {
            self.events.push(VehicleEvent::Scrape { pos: at, intensity: (hit.metal / 2500.0).clamp(0.2, 1.0) });
        }
        self.trauma = (self.trauma + (hit.metal / 6000.0).clamp(0.05, 0.6)).min(1.0);
        // the wheel comes up against its stop and takes that corner of the car with it
        self.knock(hub, Vec3::Y * (0.8 * mass * hit.up) - rise * (hit.metal / along));
        if hit.burst && !self.tyres[i].burst {
            self.tyres[i].burst = true;
            self.corners[i].carcass = self.corners[i].carcass.min(0.7);
            self.events.push(VehicleEvent::TyreBurst { wheel: i as u8, pos: at });
        }
    }

    /// Centre of gravity in the world.
    #[must_use]
    pub fn center_of_gravity(&self) -> Vec3 {
        self.pos + self.rot * self.heft.center
    }

    /// Spin that a push of angular momentum gives.
    fn spun(&self, whirl: Vec3) -> Vec3 {
        self.rot * (self.heft.turns * (self.rot.inverse() * whirl))
    }

    /// Speed that a push of one newton second along `n` at `p` gives that point.
    fn lever(&self, p: Vec3, n: Vec3) -> f32 {
        let r = p - self.center_of_gravity();
        1.0 / self.spec.mass_kg + n.dot(self.spun(r.cross(n)).cross(r))
    }

    /// A push (N·s) at a point.
    fn knock(&mut self, p: Vec3, push: Vec3) {
        self.push(push, (p - self.pos).cross(push));
    }

    /// A push and its moment about [`Vehicle::pos`]. The car turns about its centre of gravity.
    fn push(&mut self, push: Vec3, whirl: Vec3) {
        let arm = self.rot * self.heft.center;
        let spin = self.spun(whirl - arm.cross(push));
        self.ang += spin;
        self.vel += push / self.spec.mass_kg - spin.cross(arm);
    }

    fn apply_contact(&mut self, p: Vec3, n: Vec3, depth: f32, e: f32, mu: f32) -> f32 {
        let r = p - self.pos;
        self.pos += n * depth * 0.8;
        let vc = self.vel + self.ang.cross(r);
        let vn = vc.dot(n);
        if vn >= 0.0 {
            return 0.0;
        }
        let j = -(1.0 + e) * vn / self.lever(p, n);
        let mut imp = n * j;
        let vt = vc - n * vn;
        let vtl = vt.length();
        if vtl > 1e-4 {
            let t = vt / vtl;
            imp -= t * (vtl / self.lever(p, t)).min(mu * j);
        }
        self.knock(p, imp);
        j
    }

    /// A car made of parts that runs into something fast enough to bend is handed to its parts.
    fn crash_starts(&mut self, sum: &HitSum, fast: f32, world: &dyn WorldQuery) -> bool {
        if self.shell.is_none() || sum.w <= 0.0 {
            return false;
        }
        let (p, n) = (sum.p / sum.w, (sum.n / sum.w).normalize_or(Vec3::Y));
        let closing = -(self.vel + self.ang.cross(p - self.pos)).dot(n);
        if closing < fast {
            return false;
        }
        let ground = world.ground_below(self.pos + Vec3::Y * 0.6);
        self.begin_crash(p, n, closing, ground);
        self.crash_into_wall(p, n);
        true
    }

    fn collide_terrain(&mut self, world: &dyn WorldQuery) {
        let (pts, pts_len) = self.hull_points();
        let mut sum = HitSum::default();
        let mut hits: Option<[(Vec3, Vec3, f32); 18]> = None;
        let mut hit_count = 0usize;
        let inv = self.rot.inverse();
        let probe_ground = |p: Vec3| -> Option<(Vec3, f32)> {
            let g = world.ground_below(Vec3::new(p.x, p.y + 0.6, p.z));
            if p.y >= g {
                return None;
            }
            let n = if (g - world.height(p.x, p.z)).abs() < 0.05 {
                world.normal(p.x, p.z).normalize_or(Vec3::Y)
            } else {
                Vec3::Y
            };
            Some((n, g - p.y))
        };
        for &lp in &pts[..pts_len] {
            let p = self.pos + self.rot * lp;
            if let Some((n, d)) = probe_ground(p) {
                sum.touch(d, p, n, lp, inv * n);
                let buf = hits.get_or_insert([(Vec3::ZERO, Vec3::ZERO, 0.0); 18]);
                buf[hit_count] = (p, n, d);
                hit_count += 1;
            }
        }
        if hit_count == 0 || self.crash_starts(&sum, shell::SLAM_SPEED, world) {
            return;
        }
        let Some(hits) = hits else {
            return;
        };
        let pos0 = self.pos;
        for &(p, n, d) in &hits[..hit_count] {
            let delta = self.pos - pos0;
            let p_cur = p + delta;
            let horiz_sq = delta.x * delta.x + delta.z * delta.z;
            let (n, d_rem) = if !(delta.y >= -1e-6 && horiz_sq <= 1e-10) {
                let Some((n_cur, d_cur)) = probe_ground(p_cur) else {
                    continue;
                };
                (n_cur, d_cur)
            } else {
                let d_rem = d - delta.dot(n) / n.y.max(0.1);
                if d_rem <= 0.0 {
                    continue;
                }
                (n, d_rem)
            };
            let j = self.apply_contact(p_cur, n, d_rem, 0.12, 0.55);
            if j > 0.0 {
                sum.j += j;
                if j > 400.0 {
                    self.events.push(VehicleEvent::Scrape {
                        pos: p_cur,
                        intensity: (j / 6000.0).min(1.0),
                    });
                }
            }
        }
        sum.apply(self, 0.7);
    }

    fn collide_props(&mut self, world: &dyn WorldQuery) {
        let hy = self.spec.half_extents[1];
        let (lo, hi) = self.hull_box();
        let (hx, hz) = (
            |s: f32| if s < 0.0 { -lo.x } else { hi.x },
            |s: f32| if s < 0.0 { -lo.z } else { hi.z },
        );
        // off-roaders: bumpers sit high above the approach / departure angles
        let end_low = if self.crawl.capable {
            (-hy * 0.35).max(hy * 0.1)
        } else {
            -hy * 0.35
        };
        let mut sum = HitSum::default();
        let mut hits: Option<[(Vec3, Vec3, f32); 32]> = None;
        let mut hit_count = 0usize;
        let rot = self.rot;
        let inv = rot.inverse();
        let pos = self.pos;
        let probe_push = |p: Vec3| -> Option<(Vec3, f32)> {
            let push = world.push_out_span(Vec3::new(p.x, p.y - 0.02, p.z), 0.12, 0.04);
            if push == Vec2::ZERO {
                return None;
            }
            let push3 = Vec3::new(push.x, 0.0, push.y);
            let n = push3.try_normalize()?;
            let depth = push3.length();
            (depth.is_finite() && depth > 0.0).then_some((n, depth))
        };
        let mut probe_local = |lp: Vec3| {
            let p = pos + rot * lp;
            if let Some((n, depth)) = probe_push(p) {
                sum.touch(depth, p, n, lp, inv * n);
                let buf = hits.get_or_insert([(Vec3::ZERO, Vec3::ZERO, 0.0); 32]);
                buf[hit_count] = (p, n, depth);
                hit_count += 1;
            }
        };
        for y in [-hy * 0.35, hy * 0.4] {
            let ye = if y < 0.0 { end_low } else { y };
            for k in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
                probe_local(Vec3::new(k * hx(k), ye, hi.z + 0.08));
                probe_local(Vec3::new(k * hx(k), ye, lo.z - 0.08));
            }
            for k in [-0.6f32, 0.0, 0.6] {
                probe_local(Vec3::new(hi.x, y, k * hz(k)));
                probe_local(Vec3::new(lo.x, y, k * hz(k)));
            }
        }
        if hit_count == 0 || self.crash_starts(&sum, shell::CRASH_SPEED, world) {
            return;
        }
        let Some(hits) = hits else {
            return;
        };
        if sum.w > 0.0 {
            let (p, n) = (sum.p / sum.w, (sum.n / sum.w).normalize_or(Vec3::Y));
            self.soft_bump(p, n, -(self.vel + self.ang.cross(p - self.pos)).dot(n), 1.0);
        }
        let pos0 = self.pos;
        for &(p, n, depth) in &hits[..hit_count] {
            let delta = self.pos - pos0;
            let p_cur = p + delta;
            let along = delta.dot(n);
            let tan_sq = (delta - n * along).length_squared();
            let (n, d_rem) = if !(along >= -1e-6 && tan_sq <= 1e-10) {
                let Some((n_cur, d_cur)) = probe_push(p_cur) else {
                    continue;
                };
                (n_cur, d_cur)
            } else {
                let d_rem = depth - along;
                if d_rem <= 0.0 {
                    continue;
                }
                (n, d_rem)
            };
            let j = self.apply_contact(p_cur, n, d_rem, 0.2, 0.35);
            if j > 0.0 {
                sum.j += j;
            }
        }
        sum.apply(self, 1.0);
    }

    fn scrape_hubs(&mut self, world: &dyn WorldQuery) {
        for i in 0..4 {
            if self.wheels[i].attached {
                continue;
            }
            let h = self.pos + self.rot * self.wheels[i].hub_rest;
            let g = world.ground_below(h + Vec3::Y * 0.5);
            let sp = self.vel.length();
            if h.y - g < 0.15 && sp > 1.5 {
                // bare hub drags on the road: sparks + drag
                self.vel -= self.vel.normalize_or_zero() * (3.0 * SIM_DT).min(sp);
                self.events.push(VehicleEvent::Scrape {
                    pos: Vec3::new(h.x, g, h.z),
                    intensity: (sp / 18.0).min(1.0),
                });
            }
        }
    }

    /// Feed an impulse into the damage model and spawn debris / glass events.
    fn structural_hit(&mut self, p: Vec3, n: Vec3, local: Vec3, local_in: Vec3, impulse: f32) {
        // cars made of parts bend in `shell`, not here
        if impulse <= damage::IMPACT_THRESHOLD || self.shell.is_some() {
            return;
        }
        let spec = self.spec;
        let out = self.damage.apply_impact(local, local_in, impulse, &spec);
        self.engine_hit(local, impulse);
        self.events.push(VehicleEvent::Impact {
            point: p,
            normal: n,
            impulse,
        });
        self.trauma = (self.trauma + (out.crush * 1.35).clamp(0.18, 1.0)).min(1.0);
        for pane in out.cracked {
            self.events.push(VehicleEvent::GlassCracked { pane });
        }
        for pane in out.shattered {
            let pos = self.pos
                + self.rot * Vec3::new(0.0, spec.half_extents[1] + spec.cabin_height_m * 0.5, 0.0);
            self.events.push(VehicleEvent::GlassShattered { pane, pos });
        }
        for part in out.detached {
            self.spawn_debris(part, n, impulse);
        }
    }

    /// Mirrors `spawn_debris_piece`: eject outward + up with spin.
    fn spawn_debris(&mut self, part: PartKind, n: Vec3, impulse: f32) {
        if self.tear_off(part, n) {
            return;
        }
        let spec = self.spec;
        let (c, half) = self.part_box(part);
        let (wp, rot, inherited_spin, hinge_velocity, center_local, meshes) = if part.is_wheel() {
            let i = part.index() - PartKind::WheelFL.index();
            let w = &mut self.wheels[i];
            let steering = self.rot * Quat::from_rotation_y(-w.steer);
            w.attached = false;
            w.contact = false;
            w.load = 0.0;
            w.contacts = 0;
            w.skid = 0.0;
            self.wheel_contact_telemetry[i] = None;
            (
                w.hub,
                steering * Quat::from_rotation_x(w.spin),
                steering * Vec3::X * w.omega,
                Vec3::ZERO,
                Vec3::ZERO,
                vec![
                    (
                        PartId::Tyre(i as u8),
                        RenderMaterial::Rubber,
                        [0.06, 0.06, 0.065, 1.0],
                        self.tyre.clone(),
                    ),
                    (
                        PartId::Rim(i as u8),
                        RenderMaterial::Chrome,
                        spec.rim,
                        self.rim.clone(),
                    ),
                ],
            )
        } else {
            let center = self.damage.deform(c, &spec);
            let (pivot, panel_rotation, spin) = self.panel_hinge_pose(part);
            let local = pivot + panel_rotation * (center - pivot);
            let bend = part.load(&self.damage.zones) >= part.detach_threshold() * 0.55;
            // The impact changes the panel before it releases. The attached
            // mesh cache is rebuilt later and still contains the old shape.
            let panel = mesh::panel_mesh(part, &spec, &self.damage, bend);
            (
                self.pos + self.rot * local,
                self.rot * panel_rotation,
                self.rot * spin,
                self.rot * spin.cross(local - pivot),
                center,
                vec![panel],
            )
        };
        let seed = self
            .tick
            .wrapping_mul(31)
            .wrapping_add(part.index() as u32 * 997);
        let eject = (3.5 + impulse / 14_000.0).clamp(3.5, 12.0);
        let out = (self.rot * c).normalize_or(Vec3::Y) + n * 0.8;
        let out = Vec3::new(out.x, 0.0, out.z).normalize_or_zero();
        let v_point = self.vel + self.ang.cross(wp - self.pos) + hinge_velocity;
        let vel = v_point
            + out * eject * 0.5
            + Vec3::new(
                crate::math::hash11(seed) * 1.5,
                2.5 + crate::math::hash01(seed + 1) * 3.0,
                crate::math::hash11(seed + 2) * 1.5,
            );
        let mut body = Debris::new(part, wp, rot, vel, half, seed);
        body.ang = (body.ang + self.ang + inherited_spin).clamp_length_max(90.0);
        if self.debris.len() >= MAX_DEBRIS {
            self.debris.remove(0);
        }
        self.debris.push(VehicleDebris {
            body,
            center_local,
            meshes,
        });
        self.events
            .push(VehicleEvent::PartDetached { part, pos: wp });
    }

    /// Hinge pose for the procedural panel. Authored meshes can use their
    /// own pivot and the same opening angle from `hinge`.
    fn panel_hinge_pose(&self, part: PartKind) -> (Vec3, Quat, Vec3) {
        let (center, half) = self.part_box(part);
        let (offset, axis) = match part {
            PartKind::Hood => (Vec3::NEG_Z * half.z, Vec3::NEG_X),
            PartKind::Trunk => (Vec3::Z * half.z, Vec3::X),
            PartKind::DoorLeft => (Vec3::Z * half.z, Vec3::NEG_Y),
            PartKind::DoorRight => (Vec3::Z * half.z, Vec3::Y),
            PartKind::BumperFront => (Vec3::Y * half.y, Vec3::NEG_X),
            PartKind::BumperRear => (Vec3::Y * half.y, Vec3::X),
            _ => return (center, Quat::IDENTITY, Vec3::ZERO),
        };
        let hinge = self.hinge(part).unwrap_or_default();
        if hinge.angle == 0.0 && hinge.omega == 0.0 {
            return (center, Quat::IDENTITY, Vec3::ZERO);
        }
        let authored = self
            .panel_pivots
            .map_or(center + offset, |pivots| pivots[part.index()]);
        let pivot = self.damage.deform(authored, &self.spec);
        (
            pivot,
            Quat::from_axis_angle(axis, hinge.angle),
            axis * hinge.omega,
        )
    }

    /// Mirrors `chase_camera_eye_and_target`: speed-reactive distance & FOV,
    /// terrain clearance, crash trauma shake; plus eye smoothing.
    fn update_camera(&mut self, world: &dyn WorldQuery, dt: f32) {
        self.step_lurch(dt);
        let ff = Vec3::new(self.forward().x, 0.0, self.forward().z).normalize_or(Vec3::Z);
        let sp = (self.vel.length() / self.spec.top_speed_mps).clamp(0.0, 1.0);
        let want = self.pos - ff * lerp(6.6, 8.4, sp) + Vec3::Y * lerp(2.35, 2.8, sp);
        let k = 1.0 - (-6.0 * dt).exp();
        // (it goes along with the car, or at speed it falls metres behind)
        self.cam_eye += self.vel * (dt * 0.7);
        self.cam_eye += (want - self.cam_eye) * k;
        let g = world.ground_below(self.cam_eye + Vec3::Y * 2.0);
        if self.cam_eye.y < g + 0.85 {
            self.cam_eye.y = g + 0.85;
        }
    }

    /// The body goes on when the car does not: the belt gives a little, then catches it hard.
    fn step_lurch(&mut self, dt: f32) {
        /// Natural frequency of a body on its belt (rad/s), how far it goes before the belt is
        /// taut (m), and its damping.
        const LOOSE: f32 = 14.0;
        const TAUT: f32 = 0.15;
        const DAMPED: f32 = 0.55;
        const BANG: f32 = 5.6;
        let lost = self.was_going - self.vel;
        self.was_going = self.vel;
        // set down elsewhere, or set going by somebody: nobody feels that
        if lost.length() > 25.0 {
            return;
        }
        self.lurch_speed += lost;
        // airbags: somebody is about to go forward at more than 20 km/h
        if let Some(t) = &mut self.bags {
            *t += dt;
        } else if self.lurch_speed.dot(self.rot * Vec3::Z) > BANG && self.shell().is_some_and(|s| s.has_airbags()) {
            self.bags = Some(0.0);
        }
        let tight = 1.0 + self.lurch.length_squared() / (TAUT * TAUT);
        self.lurch_speed -= self.lurch * (LOOSE * LOOSE * tight * dt);
        self.lurch_speed *= 1.0 / (1.0 + 2.0 * DAMPED * LOOSE * tight.sqrt() * dt);
        self.lurch = (self.lurch + self.lurch_speed * dt).clamp_length_max(0.6);
    }

    /// How far the head of a belted driver is thrown out of its place right now (m, world):
    /// a few centimetres under braking, half a metre when the car hits a wall at 40 mph.
    #[must_use]
    pub fn lurch(&self) -> Vec3 {
        self.lurch
    }

    /// Chase camera pose for `ChaseCamera` style follow.
    #[must_use]
    pub fn chase_camera(&self) -> ChaseCamera {
        let ff = Vec3::new(self.forward().x, 0.0, self.forward().z).normalize_or(Vec3::Z);
        let mut eye = self.cam_eye;
        let mut target = self.pos + ff * 3.8 + Vec3::Y * 0.85;
        if self.trauma > 0.001 {
            let s = self.trauma * self.trauma * 0.42;
            let t = self.time;
            let o = Vec3::new(
                (t * 47.0).sin(),
                (t * 53.0 + 1.3).cos(),
                (t * 41.0 + 2.7).sin() * 0.6,
            ) * s;
            eye += o;
            target += o * 0.4;
        }
        let sp = (self.vel.length() / self.spec.top_speed_mps).clamp(0.0, 1.0);
        let fov = (62.0 + 22.0 * sp + if self.boosting { 6.0 } else { 0.0 }).clamp(60.0, 92.0);
        ChaseCamera {
            eye,
            target,
            fov_deg: fov,
            trauma: self.trauma,
        }
    }

    /// Everything to draw: body parts (car transform), wheels, debris.
    #[must_use]
    pub fn render_parts(&self) -> Vec<RenderPart> {
        let car = Mat4::from_rotation_translation(self.rot, self.pos);
        let mut out: Vec<RenderPart> = self
            .parts
            .iter()
            .filter(|(id, ..)| match id {
                PartId::Panel(part) => !self.damage.detached(*part),
                PartId::Glass(pane) => {
                    self.damage.glass[*pane as usize] != damage::GlassState::Shattered
                }
                _ => true,
            })
            .map(|(id, mat, col, m)| {
                let model = if let PartId::Panel(part) = *id {
                    let (pivot, rotation, _) = self.panel_hinge_pose(part);
                    car * Mat4::from_rotation_translation(rotation, pivot - rotation * pivot)
                } else {
                    car
                };
                RenderPart {
                    id: *id,
                    material: *mat,
                    color: *col,
                    mesh: m.clone(),
                    model,
                    debris: false,
                }
            })
            .collect();
        for (i, w) in self.wheels.iter().enumerate() {
            if !w.attached {
                continue;
            }
            let hub_local = self.rot.inverse() * (w.hub - self.pos);
            let m = car
                * Mat4::from_translation(hub_local)
                * Mat4::from_rotation_y(-w.steer)
                * Mat4::from_rotation_z(self.corners[i].camber)
                * Mat4::from_rotation_x(w.spin);
            if !self.corners[i].bare() {
                out.push(RenderPart {
                    id: PartId::Tyre(i as u8),
                    material: RenderMaterial::Rubber,
                    color: [0.06, 0.06, 0.065, 1.0],
                    mesh: self.tyre.clone(),
                    model: m,
                    debris: false,
                });
            }
            out.push(RenderPart {
                id: PartId::Rim(i as u8),
                material: RenderMaterial::Chrome,
                color: self.spec.rim,
                mesh: self.rim.clone(),
                model: m,
                debris: false,
            });
        }
        for d in &self.debris {
            let m = Mat4::from_rotation_translation(d.body.rot, d.body.pos)
                * Mat4::from_translation(-d.center_local);
            for (id, mat, col, mesh) in &d.meshes {
                out.push(RenderPart {
                    id: *id,
                    material: *mat,
                    color: *col,
                    mesh: mesh.clone(),
                    model: m,
                    debris: true,
                });
            }
        }
        out
    }

    /// Bumps whenever a part mesh changes (renderer cache key).
    #[must_use]
    pub fn mesh_revision(&self) -> u32 {
        self.parts_rev
    }

    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut d = Digest::default();
        d.v3(self.pos);
        d.v3(self.vel);
        d.v3(self.ang);
        d.f(self.rot.x);
        d.f(self.rot.y);
        d.f(self.rot.z);
        d.f(self.rot.w);
        for w in &self.wheels {
            d.f(w.omega);
            d.f(w.compression);
        }
        for t in &self.tyres {
            d.f(t.tread_c);
            d.f(t.lost_kg);
        }
        self.damage.digest(&mut d);
        for x in self.bay.iter().flat_map(Bay::numbers) {
            d.f(x);
        }
        self.digest_wreck(&mut d);
        if let Some(s) = &self.shell {
            d.f(s.wreck().eaten);
            for x in &s.wreck().at {
                d.v3(*x);
            }
        }
        if self.lateral_relaxation_length_m > 0.0 {
            d.f(self.lateral_relaxation_length_m);
            for force in self.lateral_force_n {
                d.f(force);
            }
        }
        d.0
    }
}

/// Resolve contacts between two cars: hull points of each inside the other's
/// box, rigid-body impulse on both, crush damage on both.
pub fn collide_cars(a: &mut Vehicle, b: &mut Vehicle) {
    let ra = a.spec.half_extents[0].hypot(a.spec.half_extents[2]);
    let rb = b.spec.half_extents[0].hypot(b.spec.half_extents[2]);
    if a.pos.distance(b.pos) > ra + rb + 0.5 {
        return;
    }
    if shell::collide(a, b) {
        return;
    }
    contact_pass(a, b);
    contact_pass(b, a);
}

fn contact_pass(a: &mut Vehicle, b: &mut Vehicle) {
    let hy = b.spec.half_extents[1];
    let ay = a.spec.half_extents[1];
    let ((blo, bhi), (alo, ahi)) = (b.hull_box(), a.hull_box());
    let mut pts = [Vec3::ZERO; 24];
    let mut pts_len = 0usize;
    for y in [-ay * 0.3, ay * 0.5] {
        for kx in [-1.0f32, 0.0, 1.0] {
            for kz in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
                if kx == 0.0 && kz.abs() < 0.9 {
                    continue;
                }
                let ax = if kx < 0.0 { -alo.x } else { ahi.x };
                let az = if kz < 0.0 { -alo.z } else { ahi.z };
                pts[pts_len] = Vec3::new(kx * ax, y, kz * az);
                pts_len += 1;
            }
        }
    }
    let cab = b.spec.cabin_height_m;
    let binv = b.rot.inverse();
    let brot = b.rot;
    let ainv = a.rot.inverse();
    let probe_box = |p: Vec3, b_pos: Vec3| -> Option<(Vec3, Vec3, f32)> {
        let q = binv * (p - b_pos);
        let hx = if q.x < 0.0 { -blo.x } else { bhi.x };
        let hz = if q.z < 0.0 { -blo.z } else { bhi.z };
        if q.x.abs() > hx || q.z.abs() > hz || q.y.abs() > hy + cab {
            return None;
        }
        // shallowest exit axis of b's box
        let dx = hx - q.x.abs();
        let dz = hz - q.z.abs();
        let (ln, depth) = if dx < dz {
            (Vec3::X * q.x.signum(), dx)
        } else {
            (Vec3::Z * q.z.signum(), dz)
        };
        Some((q, brot * ln, depth))
    };
    let mut sa = HitSum::default();
    let mut sb = HitSum::default();
    let mut hits: Option<[Vec3; 24]> = None;
    let mut hit_count = 0usize;
    for &lp in &pts[..pts_len] {
        let p = a.pos + a.rot * lp;
        let Some((q, n, depth)) = probe_box(p, b.pos) else {
            continue;
        };
        sa.touch(depth, p, n, lp, ainv * n);
        sb.touch(depth, p, -n, q, binv * -n);
        let buf = hits.get_or_insert([Vec3::ZERO; 24]);
        buf[hit_count] = p;
        hit_count += 1;
    }
    if hit_count == 0 {
        return;
    }
    let Some(hits) = hits else {
        return;
    };
    if sa.w > 0.0 && (a.shell.is_some() || b.shell.is_some()) {
        let (p, n) = (sa.p / sa.w, (sa.n / sa.w).normalize_or(Vec3::Y));
        let closing = -(a.vel + a.ang.cross(p - a.pos) - b.vel - b.ang.cross(p - b.pos)).dot(n);
        if closing > shell::CRASH_SPEED {
            // the wheels stand on the ground right now
            let ground = |c: &Vehicle| {
                c.wheels
                    .iter()
                    .filter(|w| w.contact)
                    .map(|w| w.contact_point.y)
                    .fold(f32::MIN, f32::max)
            };
            let (ga, gb) = (ground(a), ground(b));
            a.begin_crash(p, n, closing, ga);
            b.begin_crash(p, -n, closing, gb);
            return;
        }
        let all = a.spec.mass_kg + b.spec.mass_kg;
        let (of_a, of_b) = (0.5 * b.spec.mass_kg / all, 0.5 * a.spec.mass_kg / all);
        a.soft_bump(p, n, closing, of_a);
        b.soft_bump(p, -n, closing, of_b);
    }
    let a_pos0 = a.pos;
    let ma = a.spec.mass_kg;
    let mb = b.spec.mass_kg;
    let tot = ma + mb;
    for &p in &hits[..hit_count] {
        let p_cur = p + (a.pos - a_pos0);
        let Some((_q, n, d_rem)) = probe_box(p_cur, b.pos) else {
            continue;
        };
        if d_rem <= 0.0 {
            continue;
        }
        let r_a = p_cur - a.pos;
        let r_b = p_cur - b.pos;
        let va = a.vel + a.ang.cross(r_a);
        let vb = b.vel + b.ang.cross(r_b);
        let vn = (va - vb).dot(n);
        a.pos += n * d_rem * 0.5 * (mb / tot);
        b.pos -= n * d_rem * 0.5 * (ma / tot);
        if vn >= 0.0 {
            continue;
        }
        let k = a.lever(p_cur, n) + b.lever(p_cur, n);
        let j = -(1.0 + 0.15) * vn / k;
        let imp = n * j;
        a.knock(p_cur, imp);
        b.knock(p_cur, -imp);
        sa.j += j;
        sb.j += j;
    }
    sa.apply(a, 1.0);
    sb.apply(b, 1.0);
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod level_tests;

#[cfg(test)]
mod w14b_tests {
    use super::*;
    use crate::testworld::{SolidBox, TestWorld};
    use crate::WaterSample;
    use std::cell::Cell;

    struct CountingWorld<'a> {
        inner: &'a TestWorld,
        ground_below_calls: Cell<usize>,
        height_calls: Cell<usize>,
        normal_calls: Cell<usize>,
        push_out_span_calls: Cell<usize>,
    }

    impl<'a> CountingWorld<'a> {
        fn new(inner: &'a TestWorld) -> Self {
            Self {
                inner,
                ground_below_calls: Cell::new(0),
                height_calls: Cell::new(0),
                normal_calls: Cell::new(0),
                push_out_span_calls: Cell::new(0),
            }
        }

        fn reset(&self) {
            self.ground_below_calls.set(0);
            self.height_calls.set(0);
            self.normal_calls.set(0);
            self.push_out_span_calls.set(0);
        }

        fn total_calls(&self) -> usize {
            self.ground_below_calls.get()
                + self.height_calls.get()
                + self.normal_calls.get()
                + self.push_out_span_calls.get()
        }
    }

    impl WorldQuery for CountingWorld<'_> {
        fn height(&self, x: f32, z: f32) -> f32 {
            self.height_calls.set(self.height_calls.get() + 1);
            self.inner.height(x, z)
        }

        fn normal(&self, x: f32, z: f32) -> Vec3 {
            self.normal_calls.set(self.normal_calls.get() + 1);
            self.inner.normal(x, z)
        }

        fn blocked(&self, p: Vec3, r: f32) -> bool {
            self.inner.blocked(p, r)
        }

        fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
            self.inner.push_out(p, r)
        }

        fn push_out_span(&self, p: Vec3, r: f32, h: f32) -> Vec2 {
            self.push_out_span_calls.set(self.push_out_span_calls.get() + 1);
            self.inner.push_out_span(p, r, h)
        }

        fn surface(&self, x: f32, z: f32) -> Surface {
            self.inner.surface(x, z)
        }

        fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample> {
            self.inner.water(x, z, t)
        }

        fn ground_below(&self, p: Vec3) -> f32 {
            self.ground_below_calls.set(self.ground_below_calls.get() + 1);
            self.inner.ground_below(p)
        }
    }

    struct SubnormalPushWorld {
        push: Vec2,
    }

    impl WorldQuery for SubnormalPushWorld {
        fn height(&self, _x: f32, _z: f32) -> f32 {
            0.0
        }

        fn blocked(&self, _p: Vec3, _r: f32) -> bool {
            false
        }

        fn push_out(&self, _p: Vec3, _r: f32) -> Vec2 {
            self.push
        }

        fn surface(&self, _x: f32, _z: f32) -> Surface {
            Surface::Asphalt
        }

        fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<WaterSample> {
            None
        }
    }

    #[test]
    fn collide_terrain_and_props_use_single_pass_world_queries() {
        let mut world = TestWorld::flat();
        world.boxes.push(SolidBox {
            min: Vec3::new(-4.0, 0.0, 1.8),
            max: Vec3::new(4.0, 3.0, 4.0),
        });
        let cw = CountingWorld::new(&world);

        // Road car (14 hull points): push into terrain and into wall simultaneously.
        let mut road = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, 0.0, &world);
        road.pos = Vec3::new(0.0, 0.15, 0.0);
        road.vel = Vec3::new(0.0, -4.0, 0.0);
        cw.reset();
        road.collide_terrain(&cw);
        assert_eq!(
            cw.ground_below_calls.get(),
            14,
            "collide_terrain must query ground_below once per hull point (14, not 28)"
        );
        assert!(road.pos.y > 0.15, "terrain contact must lift bottomed-out car");

        // Off-roader (18 hull points).
        let mut crawler = Vehicle::new(VehicleArchetype::Outlander4x4, Vec3::ZERO, 0.0, &world);
        crawler.pos = Vec3::new(0.0, 0.15, 0.0);
        crawler.vel = Vec3::new(0.0, -4.0, 0.0);
        cw.reset();
        crawler.collide_terrain(&cw);
        assert_eq!(
            cw.ground_below_calls.get(),
            18,
            "crawl-capable collide_terrain must query ground_below once per hull point (18, not 36)"
        );

        // Wall contact: nose overlaps box at z=1.8 -> collide_props must make 32 push_out_span calls (not 64).
        road.pos = Vec3::new(0.0, 0.65, 0.0);
        road.vel = Vec3::new(0.0, 0.0, 10.0);
        cw.reset();
        road.collide_props(&cw);
        assert_eq!(
            cw.push_out_span_calls.get(),
            32,
            "collide_props must query push_out_span once per probe point (32, not 64)"
        );
        assert!(road.vel.z < 10.0, "wall contact must decelerate car");
    }

    #[test]
    fn collide_props_subnormal_push_out_produces_zero_nans() {
        let flat = TestWorld::flat();
        for subnormal in [
            Vec2::new(1e-30, 0.0),
            Vec2::new(0.0, f32::MIN_POSITIVE * 1e-4),
            Vec2::new(-1e-38, 1e-38),
            Vec2::new(f32::NAN, 0.0),
        ] {
            let mut car = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, 0.0, &flat);
            car.vel = Vec3::new(0.0, 0.0, 12.0);
            let w = SubnormalPushWorld { push: subnormal };
            car.collide_props(&w);
            assert!(car.pos.is_finite(), "pos NaN on subnormal push {subnormal:?}");
            assert!(car.vel.is_finite(), "vel NaN on subnormal push {subnormal:?}");
            assert!(car.ang.is_finite(), "ang NaN on subnormal push {subnormal:?}");
            assert!(car.rot.is_finite() && car.rot.is_normalized());
        }
    }

    #[test]
    fn collision_parity_terrain_wall_and_car_to_car() {
        let mut world = TestWorld::flat();
        world.boxes.push(SolidBox {
            min: Vec3::new(-5.0, 0.0, 2.0),
            max: Vec3::new(5.0, 3.0, 5.0),
        });

        // 1. Flat-ground slam: car should resolve to ground level without over-ejecting upward.
        let mut slam = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, 0.0, &world);
        slam.pos = Vec3::new(0.0, 0.25, -10.0);
        slam.vel = Vec3::new(0.0, -5.0, 0.0);
        slam.collide_terrain(&world);
        assert!(slam.pos.is_finite() && slam.vel.is_finite());
        assert!(slam.pos.y > 0.25 && slam.pos.y < 0.85, "no multi-point over-ejection: y={}", slam.pos.y);
        assert!(slam.vel.y > -1.0, "downward velocity arrested: vy={}", slam.vel.y);

        // 2. Wall impact: car moving +Z into wall at z=2.0 rebounds cleanly with finite state.
        let mut wall_car = Vehicle::new(VehicleArchetype::VanguardMuscle, Vec3::ZERO, 0.0, &world);
        wall_car.pos = Vec3::new(0.0, 0.65, 0.2);
        wall_car.vel = Vec3::new(0.0, 0.0, 14.0);
        wall_car.collide_props(&world);
        assert!(wall_car.pos.is_finite() && wall_car.vel.is_finite());
        assert!(wall_car.pos.z < 0.2, "wall must push car back along -Z");
        assert!(wall_car.vel.z < 0.0, "head-on wall hit must reverse forward speed: vz={}", wall_car.vel.z);

        // 3. Car-to-car head-on collision: symmetric separation & momentum conservation.
        let mut a = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, 0.0, &world);
        let mut b = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, std::f32::consts::PI, &world);
        a.pos = Vec3::new(0.0, 0.65, -1.9);
        b.pos = Vec3::new(0.0, 0.65, 1.9);
        a.vel = Vec3::new(0.0, 0.0, 8.0);
        b.vel = Vec3::new(0.0, 0.0, -8.0);
        let p_before = a.vel * a.spec.mass_kg + b.vel * b.spec.mass_kg;
        collide_cars(&mut a, &mut b);
        let p_after = a.vel * a.spec.mass_kg + b.vel * b.spec.mass_kg;
        assert!(a.pos.is_finite() && b.pos.is_finite());
        assert!(a.pos.z < -1.9 && b.pos.z > 1.9, "cars must separate");
        assert!(a.vel.z < 0.0 && b.vel.z > 0.0, "head-on impact must reverse both cars");
        assert!(
            (p_after - p_before).length() < 1e-1,
            "linear momentum must be conserved: before={p_before:?} after={p_after:?}"
        );
    }

    #[test]
    fn collide_props_revalidates_corner_contacts_after_lateral_push() {
        let mut world = TestWorld::flat();
        world.boxes.push(SolidBox {
            min: Vec3::new(0.0, 0.0, 0.0),
            max: Vec3::new(4.0, 3.0, 4.0),
        });

        // 1. Stationary unrotated ApexGT at (-0.9, 0.65, 0) beside box (0,0,0)..(4,3,4).
        let mut car = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, 0.0, &world);
        car.pos = Vec3::new(-0.9, 0.65, 0.0);
        car.vel = Vec3::ZERO;
        car.events.clear();
        car.collide_props(&world);
        assert!(car.pos.x < -0.9, "must push clear along -X, got x={}", car.pos.x);
        assert!(
            car.pos.z.abs() < 1e-5,
            "stale cached -Z contact must not push car backwards: z={}",
            car.pos.z
        );

        // 2. Same corner geometry with incoming +Z velocity: no spurious -Z impulse or damage.
        let mut moving = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, 0.0, &world);
        moving.pos = Vec3::new(-0.9, 0.65, 0.0);
        moving.vel = Vec3::new(0.0, 0.0, 6.0);
        moving.events.clear();
        moving.collide_props(&world);
        assert!(moving.pos.x < -0.9, "must push clear along -X, got x={}", moving.pos.x);
        assert!(
            moving.pos.z.abs() < 1e-5,
            "stale cached -Z contact must not push moving car backwards: z={}",
            moving.pos.z
        );
        assert!(
            (moving.vel.z - 6.0).abs() < 1e-4,
            "stale cached -Z contact must not apply Z impulse: vz={}",
            moving.vel.z
        );
        assert!(
            !moving
                .events
                .iter()
                .any(|e| matches!(e, VehicleEvent::Impact { .. })),
            "stale cached -Z contact must not emit impact damage: {:?}",
            moving.events
        );

        // 3. Exact parity against legacy re-querying pass on this corner scenario.
        let mut legacy = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, 0.0, &world);
        legacy.pos = Vec3::new(-0.9, 0.65, 0.0);
        legacy.vel = Vec3::new(0.0, 0.0, 6.0);
        legacy.events.clear();
        legacy_collide_props(&mut legacy, &world);
        assert!(
            (moving.pos - legacy.pos).length() < 1e-5,
            "pos mismatch vs legacy re-querying pass: got {:?} expected {:?}",
            moving.pos,
            legacy.pos
        );
        assert!(
            (moving.vel - legacy.vel).length() < 1e-4,
            "vel mismatch vs legacy re-querying pass: got {:?} expected {:?}",
            moving.vel,
            legacy.vel
        );
    }

    #[test]
    fn contact_pass_revalidates_finite_box_bounds_at_corner() {
        let world = TestWorld::flat();
        let mut a = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, 0.0, &world);
        let mut b = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, 0.0, &world);
        let (blo, bhi) = b.hull_box();
        a.spec.half_extents[2] = 1.6;
        let (_alo, ahi) = a.hull_box();
        // Tilt `a` so its earlier side probes (kx=1, kz=0.0) penetrate deeper into `b`'s -X face
        // (dx ~ 0.40 m) while its later front-right corner probe (kx=1, kz=1.0) sits barely inside
        // both -X and +Z (dx ~ 0.07 m, dz ~ 0.02 m -> +Z). After the -X separation moves rel_x by
        // ~ -0.20 m, the corner probe is completely outside `b`'s finite box.
        a.rot = Quat::from_rotation_y(-0.15);
        a.spec.mass_kg = 1000.0;
        b.spec.mass_kg = 1000.0;
        let corner_local = Vec3::new(ahi.x, 0.0, ahi.z);
        let corner_rot = a.rot * corner_local;
        a.pos = Vec3::new(blo.x - ahi.x + 0.40, 0.65, bhi.z - corner_rot.z - 0.02);
        b.pos = Vec3::new(0.0, 0.65, 0.0);
        a.vel = Vec3::new(0.0, 0.0, -6.0);
        b.vel = Vec3::ZERO;
        // Sanity-check initial overlap geometry: front-right corner starts inside `b` with +Z exit,
        // and rear-right corner is far from `blo.z` (exits along -X, not -Z).
        let q0 = b.rot.inverse() * (a.pos + corner_rot - b.pos);
        assert!(
            q0.x > blo.x && q0.x < bhi.x && q0.z > blo.z && q0.z < bhi.z,
            "corner must initially be inside b: q0={q0:?} blo={blo:?} bhi={bhi:?}"
        );
        assert!(
            (bhi.z - q0.z) < (q0.x - blo.x),
            "corner's initial shallowest exit must be +Z: dx={} dz={}",
            q0.x - blo.x,
            bhi.z - q0.z
        );
        let rear_corner = b.rot.inverse() * (a.pos + a.rot * Vec3::new(ahi.x, 0.0, -ahi.z) - b.pos);
        assert!(
            (rear_corner.z - blo.z) > (rear_corner.x - blo.x),
            "rear corner must exit along -X, not -Z: {rear_corner:?} blo={blo:?}"
        );
        let z0 = a.pos.z;
        let vz0 = a.vel.z;
        contact_pass(&mut a, &mut b);
        assert!(a.pos.is_finite() && b.pos.is_finite());
        assert_eq!(
            a.pos.z, z0,
            "stale +Z corner probe must not shift a.pos.z: {z0} -> {}",
            a.pos.z
        );
        assert_eq!(
            a.vel.z, vz0,
            "stale +Z corner probe must not alter a.vel.z: {vz0} -> {}",
            a.vel.z
        );
    }

    #[test]
    fn collide_terrain_revalidates_after_horizontal_shift_off_deck() {
        struct SlopedDeckWorld {
            base: TestWorld,
        }
        impl WorldQuery for SlopedDeckWorld {
            fn height(&self, x: f32, z: f32) -> f32 {
                if x >= 0.0 && z >= 0.0 {
                    // Steep slope facing -X so first hit shifts car along -X off the x=0 deck edge.
                    0.5 + x * 0.5
                } else {
                    0.0
                }
            }
            fn normal(&self, x: f32, z: f32) -> Vec3 {
                if x >= 0.0 && z >= 0.0 {
                    Vec3::new(-0.5, 1.0, 0.0).normalize()
                } else {
                    Vec3::Y
                }
            }
            fn blocked(&self, p: Vec3, r: f32) -> bool {
                self.base.blocked(p, r)
            }
            fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
                self.base.push_out(p, r)
            }
            fn surface(&self, x: f32, z: f32) -> Surface {
                self.base.surface(x, z)
            }
            fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample> {
                self.base.water(x, z, t)
            }
            fn ground_below(&self, p: Vec3) -> f32 {
                self.height(p.x, p.z)
            }
        }
        let world = SlopedDeckWorld {
            base: TestWorld::flat(),
        };
        let mut car = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, 0.0, &world);
        car.pos = Vec3::new(0.02, 0.4, 1.0);
        car.vel = Vec3::new(0.0, -3.0, 0.0);
        let mut legacy = car.clone();
        car.collide_terrain(&world);
        legacy_collide_terrain(&mut legacy, &world);
        assert!(
            (car.pos - legacy.pos).length() < 1e-4,
            "collide_terrain must match re-querying pass after horizontal shift across cliff edge: got {:?} expected {:?}",
            car.pos,
            legacy.pos
        );
    }

    // Legacy 2-pass Vec-allocating collision helpers used strictly by bench_w14b_vehicle_collision_120hz
    // to measure exact BEFORE vs AFTER release timings and WorldQuery call reduction.
    fn legacy_hull_points(car: &Vehicle) -> Vec<Vec3> {
        let [_, hy, hz] = car.spec.half_extents;
        let (lo, hi) = car.hull_box();
        let (hx, zs) = (
            |s: f32| if s < 0.0 { -lo.x } else { hi.x },
            |s: f32| if s < 0.0 { -lo.z } else { hi.z },
        );
        let yb = -hy * 0.78;
        let roof = hy * 0.9 + car.spec.cabin_height_m;
        let yb_end = if car.crawl.capable {
            let overhang = (hz * 0.95 - car.spec.wheelbase_half_z).max(0.0);
            yb + (overhang * 0.75).min(hy * 0.9)
        } else {
            yb
        };
        let mut v = Vec::with_capacity(30);
        for sx in [-1.0f32, 1.0] {
            for sz in [-1.0f32, 1.0] {
                v.push(Vec3::new(sx * hx(sx) * 0.9, yb_end, sz * zs(sz) * 0.95));
                if car.crawl.capable {
                    v.push(Vec3::new(sx * hx(sx) * 0.9, yb, sz * car.spec.wheelbase_half_z));
                }
                v.push(Vec3::new(sx * hx(sx) * 0.68, roof, sz * zs(sz) * 0.25));
                v.push(Vec3::new(sx * hx(sx), hy * 0.6, sz * zs(sz) * 0.9));
            }
        }
        v.push(Vec3::new(0.0, yb_end, hi.z));
        v.push(Vec3::new(0.0, yb_end, lo.z));
        v
    }

    fn legacy_collide_terrain(car: &mut Vehicle, world: &dyn WorldQuery) {
        let pts = legacy_hull_points(car);
        let mut sum = HitSum::default();
        let probe = |car: &Vehicle, lp: Vec3| {
            let p = car.pos + car.rot * lp;
            let g = world.ground_below(Vec3::new(p.x, p.y + 0.6, p.z));
            (p.y < g).then(|| {
                let n = if (g - world.height(p.x, p.z)).abs() < 0.05 {
                    world.normal(p.x, p.z)
                } else {
                    Vec3::Y
                };
                (p, n, g - p.y)
            })
        };
        let inv = car.rot.inverse();
        for &lp in &pts {
            if let Some((p, n, d)) = probe(car, lp) {
                sum.touch(d, p, n, lp, inv * n);
            }
        }
        if sum.w == 0.0 || car.crash_starts(&sum, shell::SLAM_SPEED, world) {
            return;
        }
        for lp in pts {
            let Some((p, n, d)) = probe(car, lp) else {
                continue;
            };
            let j = car.apply_contact(p, n, d, 0.12, 0.55);
            if j > 0.0 {
                sum.j += j;
            }
        }
        sum.apply(car, 0.7);
    }

    fn legacy_collide_props(car: &mut Vehicle, world: &dyn WorldQuery) {
        let hy = car.spec.half_extents[1];
        let (lo, hi) = car.hull_box();
        let (hx, hz) = (
            |s: f32| if s < 0.0 { -lo.x } else { hi.x },
            |s: f32| if s < 0.0 { -lo.z } else { hi.z },
        );
        let mut pts = Vec::with_capacity(20);
        let end_low = if car.crawl.capable {
            (-hy * 0.35).max(hy * 0.1)
        } else {
            -hy * 0.35
        };
        for y in [-hy * 0.35, hy * 0.4] {
            let ye = if y < 0.0 { end_low } else { y };
            for k in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
                pts.push(Vec3::new(k * hx(k), ye, hi.z + 0.08));
                pts.push(Vec3::new(k * hx(k), ye, lo.z - 0.08));
            }
            for k in [-0.6f32, 0.0, 0.6] {
                pts.push(Vec3::new(hi.x, y, k * hz(k)));
                pts.push(Vec3::new(lo.x, y, k * hz(k)));
            }
        }
        let mut sum = HitSum::default();
        let probe = |car: &Vehicle, lp: Vec3| {
            let p = car.pos + car.rot * lp;
            let push = world.push_out_span(Vec3::new(p.x, p.y - 0.02, p.z), 0.12, 0.04);
            (push != Vec2::ZERO).then(|| {
                let depth = push.length();
                (p, Vec3::new(push.x, 0.0, push.y) / depth, depth)
            })
        };
        let inv = car.rot.inverse();
        for &lp in &pts {
            if let Some((p, n, d)) = probe(car, lp) {
                sum.touch(d, p, n, lp, inv * n);
            }
        }
        if sum.w == 0.0 || car.crash_starts(&sum, shell::CRASH_SPEED, world) {
            return;
        }
        for lp in pts {
            let Some((p, n, depth)) = probe(car, lp) else {
                continue;
            };
            let j = car.apply_contact(p, n, depth, 0.2, 0.35);
            if j > 0.0 {
                sum.j += j;
            }
        }
        sum.apply(car, 1.0);
    }

    #[test]
    #[ignore]
    fn bench_w14b_vehicle_collision_120hz() {
        use std::hint::black_box;
        use std::time::Instant;

        const VEHICLES: usize = 50;
        const TICKS: usize = 480;

        let mut world = TestWorld::flat();
        for i in 0..VEHICLES {
            let x = (i as f32) * 8.0;
            world.boxes.push(SolidBox {
                min: Vec3::new(x - 2.0, 0.0, 1.8),
                max: Vec3::new(x + 2.0, 3.0, 4.0),
            });
        }
        let archetypes = [
            VehicleArchetype::ApexGT,
            VehicleArchetype::VanguardMuscle,
            VehicleArchetype::Outlander4x4,
        ];
        let seed_fleet = || -> Vec<Vehicle> {
            (0..VEHICLES)
                .map(|i| {
                    let x = (i as f32) * 8.0;
                    Vehicle::new(archetypes[i % archetypes.len()], Vec3::new(x, 0.0, 0.0), 0.0, &world)
                })
                .collect()
        };

        // BEFORE: legacy Vec allocations + 2-pass WorldQuery sweeps.
        let cw_before = CountingWorld::new(&world);
        let mut fleet_before = seed_fleet();
        let t_before = Instant::now();
        for tick in 0..TICKS {
            for (i, car) in fleet_before.iter_mut().enumerate() {
                // Alternate active terrain+wall contact and free-driving frames.
                if (tick + i) % 2 == 0 {
                    car.pos = Vec3::new((i as f32) * 8.0, 0.20, 0.15);
                    car.vel = Vec3::new(0.0, -2.5, 4.0);
                } else {
                    car.pos = Vec3::new((i as f32) * 8.0, 0.65, -2.0);
                    car.vel = Vec3::new(0.0, 0.0, 8.0);
                }
                car.events.clear();
                legacy_collide_terrain(car, black_box(&cw_before));
                legacy_collide_props(car, black_box(&cw_before));
                black_box((car.pos, car.vel));
            }
        }
        let d_before = t_before.elapsed();
        let queries_before = cw_before.total_calls();

        // AFTER: zero-alloc stack arrays + cached single-pass WorldQuery sweeps.
        let cw_after = CountingWorld::new(&world);
        let mut fleet_after = seed_fleet();
        let t_after = Instant::now();
        for tick in 0..TICKS {
            for (i, car) in fleet_after.iter_mut().enumerate() {
                if (tick + i) % 2 == 0 {
                    car.pos = Vec3::new((i as f32) * 8.0, 0.20, 0.15);
                    car.vel = Vec3::new(0.0, -2.5, 4.0);
                } else {
                    car.pos = Vec3::new((i as f32) * 8.0, 0.65, -2.0);
                    car.vel = Vec3::new(0.0, 0.0, 8.0);
                }
                car.events.clear();
                car.collide_terrain(black_box(&cw_after));
                car.collide_props(black_box(&cw_after));
                black_box((car.pos, car.vel));
            }
        }
        let d_after = t_after.elapsed();
        let queries_after = cw_after.total_calls();

        let total_steps = (VEHICLES * TICKS) as f64;
        let before_ns = d_before.as_secs_f64() * 1e9 / total_steps;
        let after_ns = d_after.as_secs_f64() * 1e9 / total_steps;
        let query_reduction_pct = (1.0 - (queries_after as f64) / (queries_before as f64)) * 100.0;
        assert!(queries_after < queries_before, "AFTER must issue strictly fewer WorldQuery calls");
        println!(
            "BENCH_W14B_VEHICLE_50V_120HZ: BEFORE={before_ns:.1} ns/veh ({:.2} us/50v) queries={queries_before} -> AFTER={after_ns:.1} ns/veh ({:.2} us/50v) queries={queries_after} (-{query_reduction_pct:.1}%) speedup={:.2}x",
            before_ns * (VEHICLES as f64) / 1e3,
            after_ns * (VEHICLES as f64) / 1e3,
            before_ns / after_ns.max(1e-9),
        );
    }
}
