// SPDX-License-Identifier: MPL-2.0
//! Persistent contact-trail proof on the native Rainline timber terrace.

use super::drainage::{DrainageCheckpoint, DrainageReceipt, TrailDrainage};
use crate::rainline::{
    View, foot_surface, ground, mud_trail,
    player_save::VehicleState,
    road,
    seasonal_play::{self, RainlineSeason, Season},
};
use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_gameplay::{
    ContactPatch, FieldState, Material, MaterialMix, SIM_DT, Surface, SurfaceResponse, Vehicle,
    VehicleArchetype, VehicleInput, WaterSample, WorldQuery,
};
use foreplay_physics::xtricky_snow::seasonal::{
    SeasonalContact, SeasonalContactKind, SeasonalContactResponse, SeasonalSample, SeasonalSurface,
};
use foreplay_terrain::contact_trail::{
    ContactKind, ContactStamp, ContactTrail, ContactTrailCheckpoint, ContactTrailConfig,
    StampReceipt, TrailError, TrailMaterial, TrailRain, TrailSample, TrailWaterReceipt,
    window::TrailWindow,
};
use serde::Serialize;
use std::{fmt::Write, fs, path::Path};

pub const SUPPORT_ID: u64 = 601;
const CELL_M: f32 = 0.035;
// Both contact field checkpoints must fit the existing 8 MiB player journal.
pub(crate) const MAX_FOOT_CELLS: usize = 96_000;
const FOCUS_HALF_M: f32 = 10.0;
const TEST_SPEED_MPS: f32 = 3.8;
const MARK_START_M: f32 = 7.0;
const MARK_END_M: f32 = 11.96;
const END_M: f32 = 12.10;
const RETURN_M: f32 = 9.5;
const FIRM_LINE_OFFSET_M: f32 = 0.82;
const AXLE_TRACK_HALF_M: f32 = 0.632;
const AXLE_SPACING_HALF_M: f32 = 1.010;
const WHEEL_WIDTH_M: f32 = 0.145;
const WHEEL_RADIUS_M: f32 = 0.282;
const RAIN_M_PER_SECOND: f64 = 0.000043;
const SOFT_TERRACE_Z_M: f32 = 32.0;
// Covers the full granular rim, interpolation margin and either end of a sweep.
const TIRE_ROAD_MARGIN_M: f32 = 0.37;

pub struct Run {
    pub pristine: ContactTrail,
    pub marked: ContactTrail,
    pub pooled: ContactTrail,
    pub restored: ContactTrail,
    pub focus: Vec2,
    pub forward: Vec2,
    pub hero_model: Mat4,
    pub receipt: DriveReceipt,
    pub telemetry_csv: String,
}

#[derive(Debug, Serialize)]
pub struct DriveReceipt {
    pub fixed_hz: u32,
    pub support_id: u64,
    pub cell_size_m: f32,
    pub loaded_contacts: usize,
    pub stamped_wheels: [bool; 4],
    pub tire_stamps: usize,
    pub total_stamped_slip_j: f32,
    pub maximum_stamp_slip_j: f32,
    pub peak_speed_mps: f32,
    pub mark_at_xz_m: [f32; 2],
    pub trail_depth_m: f32,
    pub skid_shear: f32,
    pub skid_pigment: f32,
    pub puddle_depth_m: f32,
    pub nearby_unworn_water_m: f32,
    pub water_ledger: TrailWaterReceipt,
    pub departed_xz_m: [f32; 2],
    pub returned_xz_m: [f32; 2],
    pub maximum_focus_edge_m: f32,
    pub checkpoint_bytes: usize,
    pub checkpoint_samples: usize,
    pub returned_matching_window_texels: usize,
    pub newly_sampled_texels_after_departure: usize,
    pub repeat_native_contacts_on_restored_ruts: usize,
    pub base_dyn_grip_at_contact: f32,
    pub revised_dyn_grip_at_contact: f32,
    pub dry_pass: PassReceipt,
    pub wet_pass: PassReceipt,
    pub held_geometry_brake_control: BrakeReceipt,
}

#[derive(Debug, Serialize)]
pub struct PassReceipt {
    pub loaded_samples: usize,
    pub mean_tire_force_over_load: f64,
    pub slip_work_j: f64,
    pub distance_m: f32,
    pub wet_contacts: usize,
}

#[derive(Debug, Serialize)]
pub struct BrakeReceipt {
    pub matched_wheel_contacts: usize,
    pub baseline_mean_force_over_load: f64,
    pub wet_mean_force_over_load: f64,
}

pub fn base_height(xz: Vec2) -> f32 {
    let native =
        mud_trail::support_height(xz).unwrap_or_else(|| ground::terrain_height(xz.x, xz.y));
    // Feather the firm entrance through the crest-width transition. A mild
    // crossfall carries water toward the low shoulder and the worn soil above
    // retains its authored terrace profile.
    let center_x = 25.50 + 0.22 * (xz.y - 25.50) + 0.11 * (xz.y - 31.0).max(0.0);
    let offset = xz.x - center_x;
    let entrance = smooth(22.5, 24.4, xz.y)
        * (1.0 - smooth(34.75, 37.1, xz.y))
        * (1.0 - smooth(1.75, 3.2, offset.abs()));
    let grade = 3.950 + 0.106 * (xz.y - 25.50) - 0.027 * (xz.y - 32.0).max(0.0) + 0.024 * offset;
    native + entrance * (grade - native)
}

#[derive(Clone, Copy)]
struct MudWorld<'a>(&'a ContactTrail);

struct PlayWorld<'a> {
    mud: MudWorld<'a>,
    snow_marks: &'a ContactTrail,
    drainage: &'a TrailDrainage,
    season: Option<&'a RainlineSeason>,
}

fn snow_mark_height(depth: f32, mark: TrailSample) -> f32 {
    (depth - mark.depth_m + mark.rim_m * smooth(0.002, 0.024, depth)).max(0.0)
}

impl MudWorld<'_> {
    fn response(&self, patch: &ContactPatch, sample: TrailSample) -> SurfaceResponse {
        // The test strip owns its own new rain ledger. Existing Rainline water
        // bodies are excluded from this fixture's tire and body water queries.
        let base_wetness = 0.25 + 0.32 * smooth(25.0, 29.5, patch.center.z);
        let fields = FieldState {
            mix: MaterialMix::from_pairs(&[(Material::Soil, 0.88), (Material::Mud, 0.12)]),
            moisture: base_wetness + (sample.water_depth_m * 8.0).min(0.35),
            water_depth: sample.water_depth_m,
            compaction: 0.32_f32.max(sample.compaction),
            soft_depth: 0.012,
            rut_depth: sample.depth_m,
            ..FieldState::of(Material::Mud)
        };
        let mut response = SurfaceResponse::evaluate(&fields, patch);
        let grip = sample.grip_multiplier(TrailMaterial::Mud, base_wetness);
        response.mu_static_long *= grip;
        response.mu_dyn_long *= grip;
        response.mu_static_lat *= grip;
        response.mu_dyn_lat *= grip;
        response.shear_strength_pa *= grip;
        // The timber approach has a thin soft layer over a firmer bed. The
        // worn support already includes the depth of the actual rut.
        response.sink_m = response.sink_m.min(0.016);
        response.viscous_drag = (response.viscous_drag - 24.0).max(0.0);
        response
    }

    fn sample(&self, xz: Vec2) -> TrailSample {
        self.0.sample(SUPPORT_ID, xz.to_array())
    }
}

impl WorldQuery for MudWorld<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        let p = Vec2::new(x, z);
        base_height(p) + self.sample(p).height_delta_m()
    }

    fn normal(&self, x: f32, z: f32) -> Vec3 {
        let radius = 0.055;
        let east = self.height(x + radius, z) - self.height(x - radius, z);
        let north = self.height(x, z + radius) - self.height(x, z - radius);
        Vec3::new(-east, 2.0 * radius, -north).normalize()
    }

    fn blocked(&self, _p: Vec3, _r: f32) -> bool {
        false
    }

    fn push_out(&self, _p: Vec3, _r: f32) -> Vec2 {
        Vec2::ZERO
    }

    fn surface(&self, _x: f32, _z: f32) -> Surface {
        Surface::Dirt
    }

    fn water(&self, x: f32, z: f32, _time: f32) -> Option<WaterSample> {
        let sample = self.sample(Vec2::new(x, z));
        (sample.water_depth_m > 0.0005).then(|| WaterSample {
            height: self.height(x, z) + sample.water_depth_m,
            normal: Vec3::Y,
            flow: Vec2::ZERO,
            breaking: 0.0,
        })
    }

    fn surface_response(&self, patch: &ContactPatch, _time: f32) -> SurfaceResponse {
        self.response(patch, self.sample(patch.center.xz()))
    }
}

impl PlayWorld<'_> {
    fn ground_height(&self, point: Vec2) -> f32 {
        let Vec2 { x, y: z } = point;
        if self.season.is_some()
            && !road::clears_causeway(point, 0.0)
            && let Some(height) = road::support_height(x, z)
        {
            return height;
        }
        let bed = self.mud.height(x, z);
        let snow = self
            .season
            .and_then(|season| season.sample(point))
            .map_or(0.0, |sample| {
                let depth = sample.snow_depth_m + sample.crust_depth_m;
                let mark = self
                    .snow_marks
                    .sample(seasonal_play::SUPPORT_ID, point.to_array());
                snow_mark_height(depth, mark)
            });
        self.drainage
            .ice_support_at(point, 3_500.0, 0.055)
            .filter(|ice| ice.carries_load)
            .map_or(bed + snow, |ice| ice.height_m.max(bed + snow))
    }
}

impl WorldQuery for PlayWorld<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        let point = Vec2::new(x, z);
        let ground = self.ground_height(point);
        self.season
            .and_then(RainlineSeason::snow_ledge)
            .and_then(|ledge| ledge.height_at(point))
            .map_or(ground, |slab| ground.max(slab))
    }

    fn ground_below(&self, query: Vec3) -> f32 {
        let point = query.xz();
        let ground = self.ground_height(point);
        self.season
            .and_then(RainlineSeason::snow_ledge)
            .and_then(|ledge| ledge.height_at(point))
            .filter(|slab| *slab <= query.y + 0.05)
            .map_or(ground, |slab| ground.max(slab))
    }

    fn normal(&self, x: f32, z: f32) -> Vec3 {
        // Tire load is distributed across a wider patch than an individual
        // tread lug. Use its contact scale for the normal across cut walls.
        let radius = if self
            .season
            .is_some_and(|season| season.season() == Season::Winter)
        {
            0.13
        } else {
            0.055
        };
        let east = self.height(x + radius, z) - self.height(x - radius, z);
        let north = self.height(x, z + radius) - self.height(x, z - radius);
        Vec3::new(-east, 2.0 * radius, -north).normalize()
    }

    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.mud.blocked(p, r)
    }

    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        self.mud.push_out(p, r)
    }

    fn surface(&self, x: f32, z: f32) -> Surface {
        self.mud.surface(x, z)
    }

    fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample> {
        let point = Vec2::new(x, z);
        self.mud
            .water(x, z, t)
            .into_iter()
            .chain(
                self.drainage
                    .water_at(point)
                    .into_iter()
                    .chain(self.drainage.bog_water_at(point))
                    .filter(|water| water.height_m > self.height(x, z) + 0.001)
                    .map(|water| WaterSample {
                        height: water.height_m,
                        normal: Vec3::Y,
                        flow: water.velocity,
                        breaking: 0.0,
                    }),
            )
            .max_by(|a, b| a.height.total_cmp(&b.height))
    }

    fn surface_response(&self, patch: &ContactPatch, t: f32) -> SurfaceResponse {
        let point = patch.center.xz();
        if self
            .drainage
            .ice_support_at(point, patch.load_n, patch.area_m2)
            .is_some_and(|ice| ice.carries_load && ice.height_m >= patch.center.y - 0.055)
        {
            return SurfaceResponse::evaluate(&FieldState::of(Material::Ice), patch);
        }
        if let Some(season) = self.season
            && let Some(snow) = season.sample(point)
            && snow.snow_depth_m + snow.crust_depth_m > 0.009
        {
            let worn = self
                .snow_marks
                .sample(seasonal_play::SUPPORT_ID, point.to_array());
            let full_depth = snow.snow_depth_m + snow.crust_depth_m;
            let remaining = (full_depth - worn.depth_m + worn.rim_m).max(0.0);
            let fields = FieldState {
                moisture: snow.liquid_fraction,
                compaction: snow.compaction.max(worn.compaction),
                soft_depth: remaining,
                rut_depth: worn.depth_m,
                ..FieldState::of(Material::Snow)
            };
            let mut response = SurfaceResponse::evaluate(&fields, patch);
            if let Some(contact) = season.contact(
                point,
                SeasonalContact {
                    kind: SeasonalContactKind::Wheel,
                    load_n: patch.load_n,
                    area_m2: patch.area_m2,
                    speed_mps: patch.velocity.length(),
                    slip_work_j: 0.0,
                },
            ) {
                // The contact field already lowers support by the permanent
                // rut. This term is only additional elastic wheel compliance.
                response.sink_m =
                    (0.42 * contact.penetration_m * (remaining / full_depth).min(1.0)).min(0.028);
                let grip =
                    contact.grip * worn.grip_multiplier(TrailMaterial::Snow, snow.liquid_fraction);
                response.mu_dyn_long = grip;
                response.mu_dyn_lat = grip * 0.9;
                response.rolling = response.rolling.min(0.09 + 0.12 * snow.liquid_fraction);
            }
            return response;
        }
        let mut sample = self.mud.sample(patch.center.xz());
        let water_depth = self
            .water(patch.center.x, patch.center.z, t)
            .map_or(0.0, |water| {
                water.height - self.height(patch.center.x, patch.center.z)
            });
        sample.water_depth_m = sample.water_depth_m.max(water_depth);
        self.mud.response(patch, sample)
    }
}

/// Both tires see the same exact terrain and water. Replace only the grip and
/// shear limits for a one-tick counterfactual brake control.
struct BaseGrip<'a>(MudWorld<'a>);

impl WorldQuery for BaseGrip<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.0.height(x, z)
    }

    fn normal(&self, x: f32, z: f32) -> Vec3 {
        self.0.normal(x, z)
    }

    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.0.blocked(p, r)
    }

    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        self.0.push_out(p, r)
    }

    fn surface(&self, x: f32, z: f32) -> Surface {
        self.0.surface(x, z)
    }

    fn water(&self, x: f32, z: f32, time: f32) -> Option<WaterSample> {
        self.0.water(x, z, time)
    }

    fn surface_response(&self, patch: &ContactPatch, time: f32) -> SurfaceResponse {
        let mut wet = self.0.surface_response(patch, time);
        let base = self.0.response(patch, TrailSample::default());
        wet.mu_static_long = base.mu_static_long;
        wet.mu_dyn_long = base.mu_dyn_long;
        wet.mu_static_lat = base.mu_static_lat;
        wet.mu_dyn_lat = base.mu_dyn_lat;
        wet.shear_strength_pa = base.shear_strength_pa;
        wet
    }
}

pub(crate) struct Route(Vec<(f32, Vec3)>);

impl Route {
    pub(crate) fn new() -> Result<Self, String> {
        let start = mud_trail::position_at(0.0, 0.0).ok_or("Rainline terrace has no entrance")?;
        let ahead = mud_trail::position_at(1.0, 0.0).ok_or("Rainline terrace has no approach")?;
        let forward = (ahead - start).xz().normalize();
        let points = (-20..=56)
            .map(|i| {
                let station = i as f32 * 0.25;
                let point = if i < 0 {
                    let xz = start.xz() + forward * station;
                    Vec3::new(xz.x, base_height(xz), xz.y)
                } else {
                    // A lane change over the wet strip feeds lateral slip as
                    // well as normal work into the tread's swept footprint.
                    let offset = FIRM_LINE_OFFSET_M * smooth(2.5, 6.3, station);
                    mud_trail::position_at(station, offset)
                        .ok_or("Rainline terrace ended before the authored test strip")?
                };
                Ok((station, point))
            })
            .collect::<Result<_, String>>()?;
        Ok(Self(points))
    }

    pub(crate) fn at(&self, station: f32) -> Vec3 {
        let i = self
            .0
            .partition_point(|entry| entry.0 < station)
            .clamp(1, self.0.len() - 1);
        let (a, p) = self.0[i - 1];
        let (b, q) = self.0[i];
        p.lerp(q, ((station - a) / (b - a)).clamp(0.0, 1.0))
    }

    pub(crate) fn nearest(&self, point: Vec2) -> (f32, f32) {
        self.0
            .windows(2)
            .map(|pair| {
                let dx = pair[1].1.xz() - pair[0].1.xz();
                let local = point - pair[0].1.xz();
                let t = (local.dot(dx) / dx.length_squared()).clamp(0.0, 1.0);
                let distance = (local - dx * t).length_squared();
                (pair[0].0 + (pair[1].0 - pair[0].0) * t, distance)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or((0.0, f32::INFINITY), |(station, distance)| {
                (station, distance.sqrt())
            })
    }
}

fn smooth(low: f32, high: f32, x: f32) -> f32 {
    let t = ((x - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn spawn(route: &Route, station: f32, trail: &ContactTrail) -> Vehicle {
    spawn_on(route, station, &MudWorld(trail))
}

fn spawn_on(route: &Route, station: f32, world: &dyn WorldQuery) -> Vehicle {
    let at = route.at(station);
    let heading = (route.at(station + 1.3) - at).xz().normalize();
    let archetype = VehicleArchetype::ApexGT;
    // Hub positions and radius are read from the RainGame 601 GLB's axle and
    // wheel nodes. The remaining parameters tune its Rainline proof driver.
    let mut spec = archetype.spec();
    spec.mass_kg = 650.0;
    spec.half_extents = [0.73, 0.44, 1.78];
    spec.track_half_x = AXLE_TRACK_HALF_M;
    spec.wheelbase_half_z = AXLE_SPACING_HALF_M;
    spec.wheel_width_m = WHEEL_WIDTH_M;
    spec.wheel_radius_m = WHEEL_RADIUS_M;
    spec.suspension_rest_m = 0.20;
    spec.suspension_travel_m = 0.18;
    spec.suspension_stiffness = 20_000.0;
    spec.suspension_damping = 2_700.0;
    spec.front_drive_bias = 1.0;
    spec.peak_drive_force_n = 4_600.0;
    spec.brake_force_n = 6_800.0;
    spec.top_speed_mps = 27.0;
    spec.tire_grip = 1.08;
    let mut car = Vehicle::with_spec(archetype, spec, at, heading.x.atan2(heading.y), world);
    for _ in 0..100 {
        car.step_120hz(&VehicleInput::default(), world);
    }
    car.occupied = true;
    car
}

pub(crate) fn controls(
    car: &Vehicle,
    route: &Route,
    station: f32,
    reverse: bool,
    skid: bool,
) -> VehicleInput {
    let sign = if reverse { -1.0 } else { 1.0 };
    let ahead = route.at(station + sign * 1.75).xz() - car.pos.xz();
    let desired = ahead.normalize_or(car.forward().xz()) * sign;
    let heading = car.forward().xz().normalize();
    let angle = Vec3::new(heading.x, 0.0, heading.y)
        .cross(Vec3::new(desired.x, 0.0, desired.y))
        .y
        .atan2(heading.dot(desired));
    let speed = car.vel.xz().dot(heading);
    // Gameplay's positive steering points the front wheels toward local -X.
    let direction = if speed.abs() < 0.12 {
        if reverse { 0.0 } else { 1.0 }
    } else {
        speed.signum()
    };
    let steer = (-angle * 2.25 * direction).clamp(-0.80, 0.80);
    if reverse {
        return VehicleInput {
            throttle: ((-speed - 2.6) * 0.3).clamp(0.0, 0.6),
            brake: ((2.7 + speed) * 0.30).clamp(0.0, 0.65),
            steer,
            ..Default::default()
        };
    }
    if skid {
        return VehicleInput {
            throttle: 0.32,
            brake: 0.48,
            steer,
            handbrake: true,
            ..Default::default()
        };
    }
    VehicleInput {
        throttle: ((TEST_SPEED_MPS - speed) * 0.52).clamp(0.0, 1.0),
        brake: ((speed - TEST_SPEED_MPS - 0.3) * 0.30).clamp(0.0, 0.55),
        steer,
        ..Default::default()
    }
}

fn model_at(car: &Vehicle, trail: &ContactTrail) -> Mat4 {
    let p = car.pos;
    let bottoms = car
        .wheels
        .iter()
        .filter(|wheel| wheel.attached)
        .map(|wheel| wheel.hub.y - WHEEL_RADIUS_M);
    let (sum, count) = bottoms.fold((0.0, 0), |(sum, count), y| (sum + y, count + 1));
    let render_y = if count > 0 {
        sum / count as f32
    } else {
        MudWorld(trail).height(p.x, p.z)
    };
    let rotation = car.rot * Quat::from_rotation_y(std::f32::consts::PI);
    Mat4::from_rotation_translation(rotation, p.with_y(render_y))
}

fn trace(phase: &str, tick: usize, car: &Vehicle, world: MudWorld<'_>, trace: &mut String) {
    for (wheel, telemetry) in car.wheel_contact_telemetry().iter().enumerate() {
        let Some(contact) = telemetry else { continue };
        let p = contact.contact_point;
        let sample = world.sample(p.xz());
        writeln!(
            trace,
            "{phase},{tick},{wheel},{:.5},{:.5},{:.5},{:.3},{:.3},{:.5},{:.5},{:.5},{:.5},{:.5}",
            p.x,
            p.y,
            p.z,
            contact.load_n,
            contact.tire_force_n.length(),
            contact.slip_work_j,
            sample.depth_m,
            sample.shear,
            sample.water_depth_m,
            car.wheels[wheel].response.mu_dyn_long,
        )
        .unwrap();
    }
}

#[derive(Clone, Copy)]
struct Sweep {
    beginning: Vec2,
    slip_j: f32,
    load_seconds: f32,
    time: f32,
    class: TireSurface,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TireSurface {
    Powder,
    Crust,
    Slush,
    Packed,
    Wet,
    Mud,
}

impl TireSurface {
    const fn snow_index(self) -> Option<usize> {
        match self {
            Self::Powder => Some(0),
            Self::Crust => Some(1),
            Self::Slush => Some(2),
            Self::Packed | Self::Wet | Self::Mud => None,
        }
    }

    fn from_snow(surface: SeasonalSurface) -> Self {
        match surface {
            SeasonalSurface::Crust => Self::Crust,
            SeasonalSurface::Slush => Self::Slush,
            SeasonalSurface::WetSnow => Self::Wet,
            SeasonalSurface::PackedSnow => Self::Packed,
            SeasonalSurface::BareGround | SeasonalSurface::Powder => Self::Powder,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(crate) struct SnowTireStats {
    pub stamps: usize,
    pub stationary_stamps: usize,
    pub changed_cells: usize,
    pub excavated_m3: f64,
    pub rim_m3: f64,
    pub position: [f32; 2],
}

fn tire_stamp(
    sweep: &mut Option<Sweep>,
    point: Vec2,
    wetness: f32,
    load_n: f32,
    slip_j: f32,
    direction: Vec2,
    class: TireSurface,
) -> Option<(ContactStamp, f32, bool)> {
    if sweep.is_some_and(|previous| previous.class != class) {
        *sweep = None;
    }
    let accumulated = sweep.get_or_insert(Sweep {
        beginning: point,
        slip_j: 0.0,
        load_seconds: 0.0,
        time: 0.0,
        class,
    });
    accumulated.time += SIM_DT;
    accumulated.slip_j += slip_j;
    accumulated.load_seconds += load_n * SIM_DT;
    let delta = point - accumulated.beginning;
    let snow = class != TireSurface::Mud;
    let stationary = snow
        && accumulated.time >= 0.085
        && accumulated.slip_j >= 9.0
        && delta.length_squared() < 0.03_f32.powi(2);
    if !stationary && delta.length_squared() < 0.12_f32.powi(2) {
        return None;
    }
    let stamp = ContactStamp {
        support_id: if snow {
            seasonal_play::SUPPORT_ID
        } else {
            SUPPORT_ID
        },
        start_xz_m: accumulated.beginning.to_array(),
        end_xz_m: point.to_array(),
        direction_xz: if stationary {
            direction
        } else {
            delta.normalize()
        }
        .to_array(),
        half_length_m: 0.102,
        half_width_m: WHEEL_WIDTH_M * 0.53,
        load_n: accumulated.load_seconds / accumulated.time,
        slip_work_j: accumulated.slip_j,
        kind: ContactKind::Tire,
        material: if snow {
            TrailMaterial::Snow
        } else {
            TrailMaterial::Mud
        },
        wetness,
    };
    let duration = accumulated.time;
    *sweep = None;
    Some((stamp, duration, stationary))
}

#[cfg(test)]
mod snow_tire_tests {
    use super::*;

    #[test]
    fn snow_tire_emits_stationary_spin_but_mud_still_needs_travel() {
        let point = Vec2::new(27.0, 32.0);
        let collect = |class| {
            let mut sweep = None;
            (0..12).find_map(|_| tire_stamp(&mut sweep, point, 0.06, 850.0, 2.0, Vec2::Y, class))
        };
        let (stamp, elapsed, stationary) = collect(TireSurface::Powder).unwrap();
        assert!(stationary && elapsed >= 0.085);
        assert_eq!(stamp.material, TrailMaterial::Snow);
        assert_eq!(stamp.support_id, seasonal_play::SUPPORT_ID);
        assert_eq!(stamp.start_xz_m, stamp.end_xz_m);
        assert_eq!(stamp.direction_xz, [0.0, 1.0]);
        assert!(stamp.slip_work_j >= 9.0);
        assert!(collect(TireSurface::Mud).is_none());
    }
}

fn write_snow_tire(
    trail: &mut ContactTrail,
    season: &mut RainlineSeason,
    stamp: ContactStamp,
    duration: f32,
    stationary: bool,
    speed: f32,
    snow: SeasonalSample,
    slip_velocity: Vec3,
) -> Result<Option<StampReceipt>, String> {
    let center = Vec2::from_array(stamp.start_xz_m).lerp(Vec2::from_array(stamp.end_xz_m), 0.5);
    let load = SeasonalContact {
        kind: SeasonalContactKind::Wheel,
        load_n: stamp.load_n,
        area_m2: WHEEL_WIDTH_M * WHEEL_RADIUS_M * 0.65,
        speed_mps: speed,
        slip_work_j: stamp.slip_work_j,
    };
    let Some(mut profile) =
        season.granular_contact(center, load, if stationary { 0.45 } else { 0.34 })
    else {
        return Ok(None);
    };
    let existing = trail.sample(seasonal_play::SUPPORT_ID, center.to_array());
    let available =
        (snow.snow_depth_m + snow.crust_depth_m - existing.depth_m + existing.rim_m).max(0.0);
    profile.cut_depth_m = profile.cut_depth_m.min(available);
    if profile.cut_depth_m <= 0.001 {
        return Ok(None);
    }
    match trail.apply_granular_snow_stamp(stamp, profile) {
        Ok(receipt) if receipt.changed_cells > 0 => {
            season.compact_wheel_sweep(center, load, duration);
            season.eject_tire_clumps(stamp, &receipt, &snow, slip_velocity);
            Ok(Some(receipt))
        }
        Ok(_) | Err(TrailError::Budget) => Ok(None),
        Err(error) => Err(format!("Rainline 601 snow tire contact: {error}")),
    }
}

/// Owns the real player-driven 601, its ground and the same water state used by
/// the live renderer. Presentation and save code read the committed state.
pub(crate) struct DriveSession {
    car: Vehicle,
    trail: ContactTrail,
    foot_trail: ContactTrail,
    drainage: TrailDrainage,
    sweeps: [Option<Sweep>; 4],
    surface_revision: u64,
    water_revision: u64,
    snow_contact_revision: u64,
    snow_tires: [SnowTireStats; 3],
    stamps: usize,
    raining: bool,
    weather_tick: u16,
    rain_m_per_second: f64,
    last_drainage: Option<DrainageReceipt>,
    pub(crate) season: Option<RainlineSeason>,
}

impl DriveSession {
    pub(crate) fn fresh_trail() -> Result<ContactTrail, String> {
        ContactTrail::new(ContactTrailConfig {
            cell_size_m: CELL_M,
            max_cells: 25_000,
            ..Default::default()
        })
        .map_err(|error| error.to_string())
    }

    pub(crate) fn new(
        trail: ContactTrail,
        drainage_checkpoint: Option<DrainageCheckpoint>,
        vehicle: Option<&VehicleState>,
    ) -> Result<Self, String> {
        let mut drainage = match drainage_checkpoint {
            Some(checkpoint) => TrailDrainage::restore(checkpoint)?,
            None => TrailDrainage::new()?,
        };
        drainage.rebuild_bed(&trail);
        let mut car = spawn(&Route::new()?, 2.2, &trail);
        if let Some(vehicle) = vehicle {
            vehicle
                .restore(&mut car)
                .map_err(|error| error.to_string())?;
        }
        Ok(Self {
            car,
            trail,
            foot_trail: ContactTrail::new(ContactTrailConfig {
                cell_size_m: foot_surface::FOOT_CELL_M,
                max_cells: MAX_FOOT_CELLS,
            })
            .map_err(|error| error.to_string())?,
            drainage,
            sweeps: [None; 4],
            surface_revision: 0,
            water_revision: 0,
            snow_contact_revision: 0,
            snow_tires: [SnowTireStats::default(); 3],
            stamps: 0,
            raining: false,
            weather_tick: 0,
            rain_m_per_second: RAIN_M_PER_SECOND,
            last_drainage: None,
            season: None,
        })
    }

    pub(crate) fn vehicle(&self) -> &Vehicle {
        &self.car
    }

    pub(crate) fn prepare_snow_tire_route(&mut self) -> Result<(), String> {
        let route = Route::new()?;
        if self
            .season
            .as_ref()
            .is_some_and(|season| season.season() != Season::Winter)
        {
            self.select_season(Season::Winter);
        }
        let season = self
            .season
            .as_mut()
            .ok_or("the snow tire take needs a seasonal pack")?;
        season.author_tire_fixture(&route);
        self.car = spawn_on(
            &route,
            2.2,
            &PlayWorld {
                mud: MudWorld(&self.trail),
                snow_marks: &self.foot_trail,
                drainage: &self.drainage,
                season: Some(season),
            },
        );
        // Enter the take at walking speed, with matching tire rotation. All
        // later movement comes from the ordinary fixed-tick wheel solver.
        self.car.vel = self.car.forward() * 1.8;
        for wheel in &mut self.car.wheels {
            wheel.omega = 1.8 / WHEEL_RADIUS_M;
        }
        self.sweeps = [None; 4];
        self.snow_tires = [SnowTireStats::default(); 3];
        Ok(())
    }

    pub(crate) fn snow_tire_stats(&self) -> &[SnowTireStats; 3] {
        &self.snow_tires
    }

    pub(crate) fn prepare_snow_ledge_route(&mut self) -> Result<Vec2, String> {
        self.prepare_snow_tire_route()?;
        let route = Route::new()?;
        let station = 6.7;
        let along = (route.at(station + 0.5) - route.at(station - 0.5))
            .xz()
            .normalize_or(Vec2::Y);
        let center = route.at(station).xz() + along.perp() * AXLE_TRACK_HALF_M;
        let ground = PlayWorld {
            mud: MudWorld(&self.trail),
            snow_marks: &self.foot_trail,
            drainage: &self.drainage,
            season: self.season.as_ref(),
        }
        .ground_height(center);
        let ledge = crate::rainline::snow_ledge::SnowLedge::new(Vec3::new(center.x, ground, center.y), along);
        if !ledge.clears_road(road::clears_causeway) {
            return Err("the snow ledge fixture overlaps the protected Causeway".into());
        }
        self.season
            .as_mut()
            .ok_or("the snow ledge take needs a seasonal pack")?
            .set_snow_ledge(ledge);
        Ok(center)
    }

    pub(crate) fn snow_ledge(&self) -> Option<&crate::rainline::snow_ledge::SnowLedge> {
        self.season.as_ref().and_then(RainlineSeason::snow_ledge)
    }

    pub(crate) fn shed_snow_cap(
        &mut self,
        id: u32,
        position: Vec3,
        velocity: Vec3,
        kg: f64,
    ) -> f64 {
        self.season.as_mut().map_or(0.0, |season| {
            season.shed_snow_cap(id, position, velocity, kg)
        })
    }

    pub(crate) fn shed_snow_cap_ids(&self) -> &[u32] {
        self.season
            .as_ref()
            .map_or(&[], RainlineSeason::shed_snow_cap_ids)
    }

    pub(crate) fn shed_snow_cap_mass_kg(&self) -> f64 {
        self.season
            .as_ref()
            .map_or(0.0, RainlineSeason::shed_snow_cap_mass_kg)
    }

    pub(crate) fn snow_tire_support(&self, point: Vec2) -> f32 {
        PlayWorld {
            mud: MudWorld(&self.trail),
            snow_marks: &self.foot_trail,
            drainage: &self.drainage,
            season: self.season.as_ref(),
        }
        .height(point.x, point.y)
    }

    pub(crate) fn trail(&self) -> &ContactTrail {
        &self.trail
    }

    pub(crate) fn foot_trail(&self) -> &ContactTrail {
        &self.foot_trail
    }

    pub(crate) fn restore_foot_trail(
        &mut self,
        saved: Option<ContactTrailCheckpoint>,
    ) -> Result<(), String> {
        if let Some(saved) = saved {
            let mut trail = ContactTrail::restore(saved).map_err(|error| error.to_string())?;
            if trail.config().cell_size_m != foot_surface::FOOT_CELL_M {
                return Err("invalid Rainline on-foot terrain checkpoint configuration".into());
            }
            trail
                .set_cell_budget(MAX_FOOT_CELLS)
                .map_err(|error| error.to_string())?;
            self.foot_trail = trail;
            self.surface_revision += 1;
        }
        Ok(())
    }

    pub(crate) fn write_walk_contact(
        &mut self,
        support_id: u64,
        point: Vec2,
        emit: impl FnOnce(&mut ContactTrail) -> Result<StampReceipt, TrailError>,
    ) -> Result<(), String> {
        let zone = if support_id == seasonal_play::SUPPORT_ID && self.season.is_some() {
            None
        } else {
            Some(
                foot_surface::zones()?
                    .iter()
                    .find(|zone| zone.support_id == support_id && zone.owns(point))
                    .ok_or("Unknown Rainline foot contact support")?,
            )
        };
        match emit(&mut self.foot_trail) {
            Ok(receipt) if receipt.changed_cells > 0 => {
                if let Some(zone) = zone {
                    self.drainage.record_surface_displacement(
                        &self.foot_trail,
                        support_id,
                        point,
                        receipt.displaced_water_m3,
                        |p| {
                            if zone.owns(p) {
                                zone.height(p)
                            } else {
                                base_height(p)
                            }
                        },
                    );
                    self.surface_revision += 1;
                } else {
                    self.snow_contact_revision += 1;
                }
            }
            Ok(_) | Err(TrailError::Budget) => {}
            Err(error) => return Err(format!("Rainline player contact: {error}")),
        }
        Ok(())
    }

    pub(crate) fn walk_wetness(
        &self,
        support_id: u64,
        point: Vec2,
        material: TrailMaterial,
    ) -> f32 {
        if support_id == seasonal_play::SUPPORT_ID {
            return self
                .season
                .as_ref()
                .and_then(|s| s.sample(point))
                .map_or(0.0, |s| s.liquid_fraction);
        }
        let sample = self.foot_trail.sample(support_id, point.to_array());
        let baseline = match material {
            TrailMaterial::Snow => 0.22,
            TrailMaterial::Sand => 0.05,
            TrailMaterial::Mud => 0.55,
        };
        let pond = foot_surface::zones()
            .ok()
            .and_then(|zones| zones.iter().find(|zone| zone.support_id == support_id))
            .and_then(|zone| {
                self.drainage
                    .water_at(point)
                    .map(|water| water.height_m - zone.height(point) - sample.height_delta_m())
            })
            .unwrap_or(0.0);
        (baseline + 14.0 * sample.water_depth_m.max(pond)).clamp(0.0, 1.0)
    }

    pub(crate) fn drainage(&self) -> &TrailDrainage {
        &self.drainage
    }

    pub(crate) fn select_season(&mut self, season: Season) {
        if let Some(pack) = &mut self.season {
            pack.preview(season, &mut self.drainage);
            self.foot_trail.clear_support(seasonal_play::SUPPORT_ID);
            self.surface_revision += 1;
            self.snow_contact_revision += 1;
            self.water_revision += 1;
        }
    }

    pub(crate) fn seasonal_contact(
        &self,
        point: Vec2,
        kind: SeasonalContactKind,
        speed_mps: f32,
    ) -> Option<SeasonalContactResponse> {
        self.season.as_ref()?.contact(
            point,
            SeasonalContact {
                kind,
                load_n: 755.0,
                area_m2: 0.034,
                speed_mps,
                slip_work_j: 0.0,
            },
        )
    }

    pub(crate) fn apply_seasonal_contact(&mut self, point: Vec2, load: SeasonalContact) {
        if let Some(pack) = &mut self.season {
            pack.apply_contact(point, load);
        }
    }

    pub(crate) fn revisions(&self) -> (u64, u64) {
        (self.surface_revision, self.water_revision)
    }

    pub(crate) fn snow_contact_revision(&self) -> u64 {
        self.snow_contact_revision
    }

    pub(crate) fn stamps(&self) -> usize {
        self.stamps
    }

    pub(crate) fn occupied(&self) -> bool {
        self.car.occupied
    }

    pub(crate) fn set_occupied(&mut self, occupied: bool) {
        self.car.occupied = occupied;
        self.sweeps = [None; 4];
    }

    pub(crate) fn is_raining(&self) -> bool {
        self.raining
    }

    pub(crate) fn set_raining(&mut self, raining: bool) {
        self.raining = raining;
    }

    pub(crate) fn weather_tick(&self) -> u16 {
        self.weather_tick
    }

    pub(crate) fn restore_weather(&mut self, raining: bool, ticks: u16) {
        self.raining = raining;
        self.weather_tick = ticks.min(119);
    }

    pub(crate) fn use_review_rain_intensity(&mut self) {
        self.rain_m_per_second = 0.004;
    }

    pub(crate) fn last_drainage(&self) -> Option<&DrainageReceipt> {
        self.last_drainage.as_ref()
    }

    fn advance_snow_debris(&mut self) {
        if let Some(season) = &mut self.season {
            season.step_snow_debris(|point, depth| {
                let bed = MudWorld(&self.trail).height(point.x, point.y);
                let mark = self
                    .foot_trail
                    .sample(seasonal_play::SUPPORT_ID, point.to_array());
                let snow_support = bed + snow_mark_height(depth, mark);
                self.drainage
                    .ice_support_at(point, 3_500.0, 0.055)
                    .filter(|ice| ice.carries_load)
                    .map_or(snow_support, |ice| ice.height_m.max(snow_support))
            });
        }
    }

    pub(crate) fn advance_weather(&mut self) -> Result<(), String> {
        self.advance_snow_debris();
        self.weather_tick += 1;
        if self.weather_tick < 120 {
            return Ok(());
        }
        self.weather_tick = 0;
        if let Some(pack) = &mut self.season {
            if pack.step_second(&mut self.drainage) {
                self.foot_trail.clear_support(seasonal_play::SUPPORT_ID);
                self.surface_revision += 1;
                self.snow_contact_revision += 1;
            }
            self.water_revision += 1;
        }
        if self.raining
            || self.last_drainage.is_some()
            || self.trail.cell_count() > 0
            || self.foot_trail.cell_count() > 0
            || self.drainage.queued_m3() > 1.0e-8
        {
            self.last_drainage = Some(self.rain(TrailRain {
                rainfall_m: if self.raining {
                    self.rain_m_per_second
                } else {
                    0.0
                },
                infiltration_m: 0.000012,
                evaporation_m: if self.raining { 0.0 } else { 0.000008 },
            })?);
        }
        Ok(())
    }

    pub(crate) fn step_120hz(&mut self, input: &VehicleInput) -> Result<(), String> {
        self.advance_weather()?;
        if !self.occupied() {
            return Ok(());
        }
        self.car.step_120hz(
            input,
            &PlayWorld {
                mud: MudWorld(&self.trail),
                snow_marks: &self.foot_trail,
                drainage: &self.drainage,
                season: self.season.as_ref(),
            },
        );
        let speed = self.car.vel.xz().length();
        let moving = speed >= 0.15;
        let forward = self.car.forward().xz().normalize_or(Vec2::Y);
        let contacts = *self.car.wheel_contact_telemetry();
        for (sweep, contact) in self.sweeps.iter_mut().zip(contacts) {
            let Some(contact) = contact.filter(|c| c.load_n > 100.0) else {
                *sweep = None;
                continue;
            };
            let point = contact.contact_point.xz();
            if let Some(ledge) = self
                .season
                .as_mut()
                .and_then(RainlineSeason::snow_ledge_mut)
                && ledge.height_at(point).is_some()
                && road::clears_causeway(point, TIRE_ROAD_MARGIN_M)
            {
                let direction = if contact.slip_work_j > 3.0 {
                    contact.tread_slip_velocity_mps.xz().normalize_or(forward)
                } else {
                    contact.contact_velocity_mps.xz().normalize_or(forward)
                };
                ledge.contact(
                    contact.contact_point,
                    direction,
                    contact.load_n,
                    contact.slip_work_j,
                );
            }
            if let Some(season) = &mut self.season
                && let Some(snow) = season.sample(point)
                && snow.snow_depth_m + snow.crust_depth_m > 0.018
            {
                if !(moving || contact.tread_slip_velocity_mps.length() > 0.5)
                    || !mud_trail::clears_flora(point)
                    || !road::clears_causeway(point, TIRE_ROAD_MARGIN_M)
                    || !sweep.is_none_or(|previous| {
                        road::clears_causeway(previous.beginning, TIRE_ROAD_MARGIN_M)
                    })
                {
                    *sweep = None;
                    continue;
                }
                let class = TireSurface::from_snow(snow.surface);
                let Some((stamp, duration, stationary)) = tire_stamp(
                    sweep,
                    point,
                    snow.liquid_fraction,
                    contact.load_n,
                    contact.slip_work_j,
                    forward,
                    class,
                ) else {
                    continue;
                };
                let Some(receipt) = write_snow_tire(
                    &mut self.foot_trail,
                    season,
                    stamp,
                    duration,
                    stationary,
                    speed,
                    snow,
                    contact.tread_slip_velocity_mps,
                )?
                else {
                    continue;
                };
                self.snow_contact_revision += 1;
                self.stamps += 1;
                if let Some(index) = class.snow_index() {
                    let stats = &mut self.snow_tires[index];
                    stats.stamps += 1;
                    stats.stationary_stamps += usize::from(stationary);
                    stats.changed_cells += receipt.changed_cells;
                    stats.excavated_m3 += receipt.excavated_m3;
                    stats.rim_m3 += receipt.rim_added_m3;
                    stats.position = point
                        .lerp(Vec2::from_array(stamp.start_xz_m), 0.5)
                        .to_array();
                }
                continue;
            }
            // The firm vehicle access grade ends below the soft terrace. A
            // creeping 601 should not dig out its own entrance to the mud.
            if !moving || !mud_trail::clears_flora(point) || point.y < SOFT_TERRACE_Z_M {
                *sweep = None;
                continue;
            }
            let surface = self.trail.sample(SUPPORT_ID, point.to_array());
            let wetness = (0.57 + surface.water_depth_m * 8.0).min(1.0);
            let Some((stamp, _, _)) = tire_stamp(
                sweep,
                point,
                wetness,
                contact.load_n,
                contact.slip_work_j,
                forward,
                TireSurface::Mud,
            ) else {
                continue;
            };
            match self.trail.apply_stamp(stamp) {
                Ok(receipt) if receipt.changed_cells > 0 => {
                    self.drainage.record_displacement(
                        &self.trail,
                        point,
                        receipt.displaced_water_m3,
                    );
                    self.surface_revision += 1;
                    self.stamps += 1;
                }
                Ok(_) | Err(TrailError::Budget) => {}
                Err(error) => return Err(format!("Rainline 601 tire contact: {error}")),
            }
        }
        Ok(())
    }

    pub(crate) fn rain(&mut self, rain: TrailRain) -> Result<DrainageReceipt, String> {
        let receipt = if self.foot_trail.cell_count() == 0 {
            self.drainage.step(&mut self.trail, rain)?
        } else {
            let zones = foot_surface::zones()?;
            let sites: Vec<_> = zones
                .iter()
                .filter(|zone| self.season.is_none() || zone.material != TrailMaterial::Snow)
                .map(|zone| (zone.support_id, zone.material))
                .collect();
            self.drainage.step_with_feet(
                &mut self.trail,
                &mut self.foot_trail,
                rain,
                &sites,
                |id, p| {
                    zones
                        .iter()
                        .find(|zone| zone.support_id == id && zone.owns(p))
                        .map(|zone| zone.height(p))
                },
            )?
        };
        self.surface_revision += 1;
        self.water_revision += 1;
        Ok(receipt)
    }

    pub(crate) fn model(&self) -> Mat4 {
        model_at(&self.car, &self.trail)
    }

    pub(crate) fn camera(&self) -> View {
        let p = self.car.pos;
        let forward = self.car.forward().with_y(0.0).normalize_or(Vec3::Z);
        let eye = p - forward * 4.4 + forward.cross(Vec3::Y) * 1.1;
        let y = base_height(eye.xz()).max(p.y);
        View {
            eye: eye.with_y(y + 2.0),
            target: p + forward * 2.0,
            fov: 49.0,
        }
    }

    pub(crate) fn trace(&self, phase: &str, tick: usize, csv: &mut String) {
        trace(phase, tick, &self.car, MudWorld(&self.trail), csv);
    }
}

pub fn run(checkpoint_path: &Path) -> Result<Run, String> {
    let route = Route::new()?;
    let pristine = ContactTrail::new(ContactTrailConfig {
        cell_size_m: CELL_M,
        max_cells: 25_000,
        ..Default::default()
    })
    .map_err(|e| e.to_string())?;
    let mut marked = pristine.clone();
    let mut car = spawn(&route, 2.2, &marked);
    // Start as the already moving 601 enters the proof. The rest of the run
    // uses only the solver's steering, service brake and powertrain.
    car.vel = car.forward() * 1.8;
    let mut trace_csv = String::from(
        "phase,tick,wheel,x_m,y_m,z_m,load_n,tire_force_n,slip_work_j,depth_m,shear,water_m,mu_dynamic\n",
    );
    let mut sweeps: [Option<Sweep>; 4] = [None; 4];
    let mut stamp_wheels = [false; 4];
    let mut stamp_count = 0;
    let mut stamped_slip = 0.0;
    let mut max_slip = 0.0_f32;
    let mut hero = None;
    let mut peak_speed = 0.0_f32;
    let mut loaded_contacts = 0;
    let mut reached_end = false;
    let mut did_skid = false;
    let mut peak_skid_station = 0.0;
    let mut skid_ticks = 0_u32;
    for tick in 0..3600 {
        let (station, error) = route.nearest(car.pos.xz());
        if station >= END_M {
            reached_end = true;
            break;
        }
        if error > 2.2 || !car.pos.is_finite() {
            return Err(format!(
                "601 mark pass left the Rainline route at station {station:.2} m, {error:.2} m off"
            ));
        }
        if !did_skid && station > 9.5 {
            did_skid = true;
            skid_ticks = 40;
        }
        let input = controls(&car, &route, station, false, skid_ticks > 0);
        skid_ticks = skid_ticks.saturating_sub(1);
        car.step_120hz(&input, &MudWorld(&marked));
        peak_speed = peak_speed.max(car.vel.xz().length());
        trace("mark", tick, &car, MudWorld(&marked), &mut trace_csv);
        let contacts = *car.wheel_contact_telemetry();
        for (wheel, contact) in contacts.into_iter().enumerate() {
            let Some(contact) = contact.filter(|c| c.load_n > 100.0) else {
                sweeps[wheel] = None;
                continue;
            };
            loaded_contacts += 1;
            if !(MARK_START_M..=MARK_END_M).contains(&station) {
                sweeps[wheel] = None;
                continue;
            }
            if car.vel.xz().length_squared() < 0.15_f32.powi(2) {
                // A stationary tire may churn mud, but it cannot extend a
                // swept skid mark. Do not bank that energy for a later move.
                sweeps[wheel] = None;
                continue;
            }
            let now = contact.contact_point.xz();
            let sweep = sweeps[wheel].get_or_insert(Sweep {
                beginning: now,
                slip_j: 0.0,
                load_seconds: 0.0,
                time: 0.0,
                class: TireSurface::Mud,
            });
            sweep.time += SIM_DT;
            sweep.slip_j += contact.slip_work_j;
            sweep.load_seconds += contact.load_n * SIM_DT;
            let delta = now - sweep.beginning;
            if delta.length_squared() < 0.12_f32.powi(2) {
                continue;
            }
            let heading = delta.normalize();
            let receipt = marked
                .apply_stamp(ContactStamp {
                    support_id: SUPPORT_ID,
                    start_xz_m: sweep.beginning.to_array(),
                    end_xz_m: now.to_array(),
                    direction_xz: heading.to_array(),
                    half_length_m: 0.102,
                    half_width_m: WHEEL_WIDTH_M * 0.53,
                    load_n: sweep.load_seconds / sweep.time,
                    slip_work_j: sweep.slip_j,
                    kind: ContactKind::Tire,
                    material: TrailMaterial::Mud,
                    wetness: 0.57,
                })
                .map_err(|e| format!("601 contact stamp: {e}"))?;
            if receipt.changed_cells > 0 {
                stamp_wheels[wheel] = true;
                stamp_count += 1;
                stamped_slip += sweep.slip_j;
                if sweep.slip_j > max_slip {
                    max_slip = sweep.slip_j;
                    peak_skid_station = station;
                    hero = Some(model_at(&car, &marked));
                }
            }
            sweeps[wheel] = None;
        }
    }
    if !reached_end || !stamp_wheels.into_iter().all(|wheel| wheel) || max_slip < 0.1 {
        let (s, e) = route.nearest(car.pos.xz());
        return Err(format!(
            "601 mark pass incomplete at {s:.2} m ({e:.2} m off), {} wheel contacts, {stamp_count} tire stamps, max {max_slip:.2} J, position {:?}, forward {:.2} m/s, gear {}",
            loaded_contacts,
            car.pos,
            car.forward_speed(),
            car.gear
        ));
    }

    // Park below the old bog crest before selecting reverse. The native
    // arcade input blends brake and reverse, so a tiny positive pedal holds
    // forward gear while stopping instead of requesting reverse mid-roll.
    let park = VehicleInput {
        throttle: 0.06,
        brake: 1.0,
        handbrake: true,
        ..Default::default()
    };
    for tick in 0..180 {
        car.step_120hz(&park, &MudWorld(&marked));
        trace("park", tick, &car, MudWorld(&marked), &mut trace_csv);
        if car.vel.xz().length_squared() <= 0.12_f32.powi(2) {
            break;
        }
    }

    let mut pooled = marked.clone();
    let rain = pooled
        .step_water(
            SUPPORT_ID,
            TrailRain {
                rainfall_m: 0.024,
                infiltration_m: 0.0014,
                evaporation_m: 0.0001,
            },
        )
        .map_err(|e| format!("Rainline trail rain: {e}"))?;
    let balance = rain.previous_storage_m3 + rain.rainfall_m3
        - rain.infiltrated_m3
        - rain.evaporated_m3
        - rain.runoff_m3
        - rain.stored_m3;
    if balance.abs() > 1.0e-8 || rain.stored_m3 <= 0.0001 {
        return Err(format!(
            "trace puddle water ledger: {balance:.9} m³ residual, {:.9} m³ stored",
            rain.stored_m3
        ));
    }
    let (mark_xz, sample) = pooled
        .cells(SUPPORT_ID)
        .filter(|(p, s)| {
            let distance = Vec2::from_array(*p).distance(route.at(peak_skid_station).xz());
            s.water_depth_m >= 0.003 && distance < 2.5
        })
        .max_by(|a, b| {
            let rank = |(_, s): &(_, TrailSample)| s.depth_m + 0.045 * s.shear + 0.01 * s.pigment;
            rank(a).total_cmp(&rank(b))
        })
        .ok_or("no finite wetted tire rut within the Rainline braking patch")?;
    let focus = Vec2::from_array(mark_xz);
    let heading = (route.at(peak_skid_station + 1.0) - route.at(peak_skid_station))
        .xz()
        .normalize();
    let outer = Vec2::new(-heading.y, heading.x);
    let clear_water = [-1.75, 1.75]
        .into_iter()
        .map(|m| {
            pooled
                .sample(SUPPORT_ID, (focus + outer * m).to_array())
                .water_depth_m
        })
        .fold(f32::INFINITY, f32::min);
    if clear_water > 0.0005 {
        return Err("Rainline mud proof has no unworn nearby water control".into());
    }

    let mut departure = None;
    for tick in 0..3600 {
        let (station, error) = route.nearest(car.pos.xz());
        let distance = (car.pos.xz() - focus).abs().max_element();
        if distance > FOCUS_HALF_M + 1.0 {
            departure = Some((car.pos.xz(), distance));
            break;
        }
        if error > 2.2 || station <= -4.95 {
            break;
        }
        let mut input = controls(&car, &route, station, true, false);
        if distance > FOCUS_HALF_M - 1.75 {
            let speed = -car.forward_speed();
            // Ease toward the focus boundary so the next gear change can
            // happen on the graded approach with the vehicle settled.
            input.brake = ((1.05 - speed) * 0.5).clamp(0.0, 0.40);
            input.throttle = ((speed - 1.25) * 0.50).clamp(0.0, 0.50);
        }
        car.step_120hz(&input, &MudWorld(&pooled));
        trace("leave", tick, &car, MudWorld(&pooled), &mut trace_csv);
    }
    let (departed, focus_edge) = departure.ok_or_else(|| {
        let (s, e) = route.nearest(car.pos.xz());
        format!("601 did not leave its 20 m focus window: station {s:.2}, off {e:.2}, position {:?}, speed {:.2}, gear {}",car.pos,car.forward_speed(),car.gear)
    })?;

    // Reconstruct from the serializable canonical state while the original
    // patch is outside the moving presentation window.
    let checkpoint_bytes = serde_json::to_vec(&pooled.checkpoint()).map_err(|e| e.to_string())?;
    let staging = checkpoint_path.with_extension("tmp");
    fs::write(&staging, &checkpoint_bytes)
        .and_then(|()| fs::rename(&staging, checkpoint_path))
        .map_err(|e| format!("write {}: {e}", checkpoint_path.display()))?;
    let checkpoint_bytes = fs::read(checkpoint_path)
        .map_err(|e| format!("read {}: {e}", checkpoint_path.display()))?;
    let checkpoint = serde_json::from_slice(&checkpoint_bytes).map_err(|e| e.to_string())?;
    let restored = ContactTrail::restore(checkpoint).map_err(|e| e.to_string())?;
    if restored.checkpoint() != pooled.checkpoint() {
        return Err("Rainline trace state changed on checkpoint reload".into());
    }

    // Test the same snapped presentation window used for near-field review.
    // Canonical state is immutable and a newly loaded renderer has no cache.
    let mut window = TrailWindow::new(&pooled, SUPPORT_ID, FOCUS_HALF_M * 2.0, 256)?;
    window.recenter(mark_xz)?;
    let first_pixels = window.pixels().to_vec();
    let evicted = window.recenter(departed.to_array())?;
    let mut fresh_window = TrailWindow::new(&restored, SUPPORT_ID, FOCUS_HALF_M * 2.0, 256)?;
    fresh_window.recenter(departed.to_array())?;
    fresh_window.recenter(mark_xz)?;
    if evicted.sampled_texels == 0 || fresh_window.pixels() != first_pixels {
        return Err("Rainline focus window failed to recover the exact saved trail pixels".into());
    }
    drop((window, fresh_window));

    let mut repeat_contacts = 0;
    let mut representative = None::<(ContactPatch, TrailSample)>;
    let mut return_position = None;
    for tick in 0..3600 {
        let (station, error) = route.nearest(car.pos.xz());
        if error > 2.2 {
            break;
        }
        let input = controls(&car, &route, station, false, false);
        car.step_120hz(&input, &MudWorld(&restored));
        trace("return", tick, &car, MudWorld(&restored), &mut trace_csv);
        for contact in car.wheel_contact_telemetry().iter().flatten() {
            let sample = restored.sample(SUPPORT_ID, contact.contact_point.xz().to_array());
            if contact.load_n > 100.0 && sample.depth_m > 0.002 && sample.water_depth_m > 0.002 {
                repeat_contacts += 1;
                if representative
                    .as_ref()
                    .is_none_or(|(_, old)| sample.water_depth_m > old.water_depth_m)
                {
                    representative = Some((
                        ContactPatch {
                            center: contact.contact_point,
                            normal: contact.normal,
                            area_m2: WHEEL_RADIUS_M * WHEEL_WIDTH_M * 0.65,
                            load_n: contact.load_n,
                            velocity: contact.contact_velocity_mps,
                            kind: foreplay_gameplay::ContactKind::Tire,
                        },
                        sample,
                    ));
                }
            }
        }
        if station >= RETURN_M && repeat_contacts >= 24 {
            return_position = Some(car.pos.xz());
            break;
        }
    }
    let returned = return_position.ok_or_else(|| {
        let (s, e) = route.nearest(car.pos.xz());
        format!("601 did not roll back onto restored tracks: station {s:.2}, off {e:.2}, position {:?}, speed {:.2}, gear {}, {repeat_contacts} wet loaded contacts", car.pos, car.forward_speed(), car.gear)
    })?;
    let (patch, contact_sample) =
        representative.ok_or("return pass is missing a wet tire response")?;
    let base_grip = MudWorld(&pristine)
        .surface_response(&patch, 0.0)
        .mu_dyn_long;
    let revised_grip = MudWorld(&restored)
        .response(&patch, contact_sample)
        .mu_dyn_long;
    if revised_grip >= base_grip * 0.98 {
        return Err(format!(
            "return pass had no tire-response change: {base_grip:.4} → {revised_grip:.4}"
        ));
    }
    let dry_pass = matched_pass(&route, &pristine, &restored, &mut trace_csv, "control-dry")?;
    let wet_pass = matched_pass(&route, &restored, &restored, &mut trace_csv, "control-wet")?;
    let held_geometry_brake_control = held_geometry_brake_control(&route, &restored)?;

    Ok(Run {
        pristine,
        marked,
        pooled,
        restored,
        hero_model: hero.ok_or("601 marking phase produced no camera pose")?,
        focus,
        forward: heading,
        receipt: DriveReceipt {
            fixed_hz: 120,
            support_id: SUPPORT_ID,
            cell_size_m: CELL_M,
            loaded_contacts,
            stamped_wheels: stamp_wheels,
            tire_stamps: stamp_count,
            total_stamped_slip_j: stamped_slip,
            maximum_stamp_slip_j: max_slip,
            peak_speed_mps: peak_speed,
            mark_at_xz_m: mark_xz,
            trail_depth_m: sample.depth_m,
            skid_shear: sample.shear,
            skid_pigment: sample.pigment,
            puddle_depth_m: sample.water_depth_m,
            nearby_unworn_water_m: clear_water,
            water_ledger: rain,
            departed_xz_m: departed.to_array(),
            returned_xz_m: returned.to_array(),
            maximum_focus_edge_m: focus_edge,
            checkpoint_bytes: checkpoint_bytes.len(),
            checkpoint_samples: rain.active_cells,
            returned_matching_window_texels: first_pixels.len(),
            newly_sampled_texels_after_departure: evicted.sampled_texels,
            repeat_native_contacts_on_restored_ruts: repeat_contacts,
            base_dyn_grip_at_contact: base_grip,
            revised_dyn_grip_at_contact: revised_grip,
            dry_pass,
            wet_pass,
            held_geometry_brake_control,
        },
        telemetry_csv: trace_csv,
    })
}

fn held_geometry_brake_control(
    route: &Route,
    restored: &ContactTrail,
) -> Result<BrakeReceipt, String> {
    let actual = MudWorld(restored);
    let baseline = BaseGrip(actual);
    let mut matched = 0;
    let mut base_sum = 0.0;
    let mut wet_sum = 0.0;
    for stage in 0..15 {
        let station = 7.5 + stage as f32 * 0.30;
        let run = |world: &dyn WorldQuery| {
            let mut car = spawn(route, station, restored);
            car.vel = car.forward() * 3.0;
            car.step_120hz(
                &VehicleInput {
                    throttle: 0.08,
                    brake: 0.8,
                    handbrake: true,
                    ..Default::default()
                },
                world,
            );
            *car.wheel_contact_telemetry()
        };
        for (reference, sample) in run(&baseline).into_iter().zip(run(&actual)) {
            let (Some(reference), Some(sample)) = (reference, sample) else {
                continue;
            };
            let water = actual.sample(sample.contact_point.xz()).water_depth_m;
            if sample.load_n < 100.0 || water < 0.003 {
                continue;
            }
            if reference.contact_point.distance(sample.contact_point) > 1e-6
                || (reference.load_n - sample.load_n).abs() > 0.01
            {
                return Err(
                    "Rainline brake control did not hold support and wheel load constant".into(),
                );
            }
            matched += 1;
            base_sum += f64::from(reference.tire_force_n.length() / reference.load_n);
            wet_sum += f64::from(sample.tire_force_n.length() / sample.load_n);
        }
    }
    if matched < 3 || wet_sum >= base_sum * 0.98 {
        return Err(format!(
            "same-geometry brake control: {matched} wet wheel pairs, force/load sums {base_sum:.4} → {wet_sum:.4}"
        ));
    }
    Ok(BrakeReceipt {
        matched_wheel_contacts: matched,
        baseline_mean_force_over_load: base_sum / matched as f64,
        wet_mean_force_over_load: wet_sum / matched as f64,
    })
}

fn matched_pass(
    route: &Route,
    state: &ContactTrail,
    stamp_footprint: &ContactTrail,
    csv: &mut String,
    phase: &str,
) -> Result<PassReceipt, String> {
    let mut car = spawn(route, 7.1, state);
    let start = car.pos.xz();
    car.vel = car.forward() * 3.3;
    let world = MudWorld(state);
    let input = VehicleInput {
        brake: 0.45,
        steer: 0.09,
        handbrake: true,
        throttle: 0.1,
        ..Default::default()
    };
    let (mut loaded, mut wet, mut friction_sum, mut slip_work) = (0, 0, 0.0, 0.0);
    for tick in 0..110 {
        car.step_120hz(&input, &world);
        trace(phase, tick, &car, world, csv);
        for contact in car.wheel_contact_telemetry().iter().flatten() {
            let p = contact.contact_point.xz();
            if contact.load_n > 100.0
                && stamp_footprint.sample(SUPPORT_ID, p.to_array()).depth_m > 0.001
            {
                loaded += 1;
                wet += usize::from(world.sample(p).water_depth_m > 0.001);
                friction_sum += f64::from(contact.tire_force_n.length() / contact.load_n);
                slip_work += f64::from(contact.slip_work_j);
            }
        }
    }
    if loaded < 30 {
        return Err(format!(
            "{phase}: insufficient loaded tire contacts over the marked control strip ({loaded})"
        ));
    }
    Ok(PassReceipt {
        loaded_samples: loaded,
        wet_contacts: wet,
        mean_tire_force_over_load: friction_sum / loaded as f64,
        slip_work_j: slip_work,
        distance_m: car.pos.xz().distance(start),
    })
}
