// SPDX-License-Identifier: MPL-2.0

//! Fixed-step tire ejection for Rainline's shallow brown water and saturated loam.

use bevy_math::{Mat4, Vec2, Vec3, Vec3Swizzles};
use foreplay_core::seed_tree_pcg::SeedTreeRng;
use serde::Serialize;

use super::{Mesh, View, ground, mud_k10::K10Contact, mud_trail};

#[path = "mud_spray/body.rs"]
mod body;
#[path = "mud_spray/breakup.rs"]
mod breakup;
pub(super) use breakup::FragmentCounts;

pub const SURFACE: u32 = 66;
const MAX_PARTICLES: usize = 2880;
const TREAD_WIDTH_M: f32 = 0.275;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);
const AIR: Vec3 = Vec3::new(0.18, 0.014, 0.23);

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct SprayStats {
    pub live: usize,
    pub peak_live: usize,
    pub born: u64,
    pub landed: u64,
    pub sheets: u64,
    pub droplets: u64,
    pub clods: u64,
    pub body_hits: u64,
    pub body_sheet_hits: u64,
    pub body_droplet_hits: u64,
    pub body_clod_hits: u64,
    pub body_glass_hits: u64,
    pub body_upper_hits: u64,
    pub body_peak_y_m: f32,
    pub body_deposited_m3: f64,
    pub peak_reach_m: f32,
    pub peak_lift_m: f32,
    pub peak_bilateral_fan_m: f32,
    pub peak_bilateral_fan_count: usize,
    pub ground_splats: u64,
    pub tread_clods: u64,
    /// Estimated entrained volume over tire sweep. This is a rendering budget,
    /// independent of the road/pool state and its mass reconciliation.
    pub estimated_ejected_m3: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MudHit {
    pub local: Vec3,
    pub radius_m: f32,
    pub amount: f32,
    pub normal: Vec3,
    pub tangent: Vec3,
    pub glance: f32,
}

pub(super) struct GroundSplat {
    pub point: Vec2,
    pub direction: Vec2,
    pub radius_m: f32,
    pub density: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Sheet,
    Drop,
    Clod,
}

impl Kind {
    const ALL: [Self; 3] = [Self::Sheet, Self::Drop, Self::Clod];

    fn drag(self) -> f32 {
        match self {
            Self::Sheet => 2.65,
            Self::Drop => 2.20,
            Self::Clod => 0.68,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Feed {
    births: [f32; 3],
    volume_m3: [f32; 3],
}

#[derive(Clone, Copy)]
struct Particle {
    kind: Kind,
    origin: Vec3,
    point: Vec3,
    velocity: Vec3,
    drag_per_s: f32,
    sideways: Vec3,
    sigma: Vec3,
    color: Vec3,
    volume_m3: f32,
    sediment: f32,
    life: f32,
    age: f32,
    fan_side: Option<usize>,
    ejection_axis: Vec3,
    render_seed: u32,
}

pub struct MudSpray {
    particles: Vec<Particle>,
    feeds: [Feed; 4],
    rng: SeedTreeRng,
    stats: SprayStats,
    current_fan_m: f32,
    current_fan_count: usize,
    hits: Vec<MudHit>,
    ground_splats: Vec<GroundSplat>,
    first_wheel: usize,
    previous_body_inverse: Option<Mat4>,
}

impl MudSpray {
    pub fn new(seed: u64) -> Self {
        Self {
            particles: Vec::with_capacity(MAX_PARTICLES),
            feeds: [Feed::default(); 4],
            rng: SeedTreeRng::from_seed(seed),
            stats: SprayStats::default(),
            current_fan_m: 0.0,
            current_fan_count: 0,
            hits: Vec::new(),
            ground_splats: Vec::with_capacity(64),
            first_wheel: 0,
            previous_body_inverse: None,
        }
    }

    pub(super) fn throw_tread_clod(&mut self, point: Vec3, velocity: Vec3, shed: f32) {
        if self.particles.len() >= MAX_PARTICLES {
            return;
        }
        // The detached fraction is measured against a full layer on one tire.
        let volume_m3 = 0.004 * shed;
        let radius = (volume_m3 * 0.239).cbrt().clamp(0.014, 0.070);
        self.particles.push(Particle {
            kind: Kind::Clod,
            origin: point,
            point,
            velocity,
            drag_per_s: Kind::Clod.drag(),
            sideways: Vec3::Y,
            sigma: Vec3::new(radius * 1.18, radius * 0.84, radius),
            color: Vec3::new(0.100, 0.052, 0.025),
            volume_m3,
            sediment: 0.93,
            life: 1.35,
            age: 0.0,
            fan_side: None,
            ejection_axis: velocity.normalize_or(Vec3::Y),
            render_seed: 0.89_f32.to_bits() ^ self.stats.born as u32,
        });
        self.stats.born += 1;
        self.stats.clods += 1;
        self.stats.tread_clods += 1;
        self.stats.estimated_ejected_m3 += f64::from(volume_m3);
    }

    pub fn step(&mut self, dt: f32, contacts: [Option<K10Contact>; 4], forward: Vec3, body: Mat4) {
        self.step_with_support(dt, contacts, forward, body, |p| {
            let bed =
                mud_trail::support_height(p).unwrap_or_else(|| ground::terrain_height(p.x, p.y));
            mud_trail::water_surface(p).map_or(bed, |water| water.height_m.max(bed))
        });
    }

    fn step_with_support(
        &mut self,
        dt: f32,
        contacts: [Option<K10Contact>; 4],
        forward: Vec3,
        body: Mat4,
        support: impl Fn(Vec2) -> f32,
    ) {
        if !dt.is_finite() || !(0.0..=1.0 / 30.0).contains(&dt) || dt == 0.0 {
            return;
        }

        let inverse =
            (body.is_finite() && body.determinant().abs() > 1.0e-6).then(|| body.inverse());
        let previous_inverse = self.previous_body_inverse.or(inverse);
        self.previous_body_inverse = inverse;
        let moving_shell = previous_inverse.zip(inverse);
        let stats = &mut self.stats;
        let hits = &mut self.hits;
        let splats = &mut self.ground_splats;
        let mut fan_height = [0.0_f32; 2];
        let mut fan_count = [0_usize; 2];
        self.particles.retain_mut(|particle| {
            particle.age += dt;
            let drag = (-particle.drag_per_s * dt).exp();
            particle.velocity = AIR + (particle.velocity + GRAVITY * dt - AIR) * drag;
            let from = particle.point;
            let to = from + particle.velocity * dt;
            let ground_time = if particle.velocity.y < 0.0 {
                let stage = support(to.xz()) + 0.014;
                (to.y <= stage)
                    .then(|| ((from.y - stage) / (from.y - to.y).max(1.0e-6)).clamp(0.0, 1.0))
            } else {
                None
            };
            let impact = moving_shell.and_then(|(previous, current)| {
                let start = previous.transform_point3(from);
                let end = current.transform_point3(to);
                body::trace(start, end)
                    .filter(|impact| ground_time.is_none_or(|time| impact.time < time))
                    .map(|impact| (impact, (end - start) / dt))
            });
            let stop_time =
                impact.map_or_else(|| ground_time.unwrap_or(1.0), |(impact, _)| impact.time);
            particle.point = from.lerp(to, stop_time);
            let offset = particle.point - particle.origin;
            stats.peak_lift_m = stats.peak_lift_m.max(offset.y);
            stats.peak_reach_m = stats.peak_reach_m.max(offset.xz().length());
            if let Some((impact, relative_velocity)) = impact {
                let (hit, deposited_m3) = particle.deposit(impact, relative_velocity);
                stats.body_hits += 1;
                stats.body_glass_hits += u64::from(impact.glazing);
                stats.body_upper_hits += u64::from(hit.local.y > 1.52);
                match particle.kind {
                    Kind::Sheet => stats.body_sheet_hits += 1,
                    Kind::Drop => stats.body_droplet_hits += 1,
                    Kind::Clod => stats.body_clod_hits += 1,
                }
                stats.body_peak_y_m = stats.body_peak_y_m.max(hit.local.y);
                stats.body_deposited_m3 += f64::from(deposited_m3);
                if hits.len() < MAX_PARTICLES {
                    hits.push(hit);
                }
                return false;
            }
            if ground_time.is_some() {
                stats.landed += 1;
                if splats.len() < 64
                    && particle.kind == Kind::Clod
                    && particle.volume_m3 >= 0.000006
                {
                    splats.push(GroundSplat {
                        point: particle.point.xz(),
                        direction: particle.velocity.xz().normalize_or(Vec2::X),
                        radius_m: (particle.sigma.x * 1.6).clamp(0.035, 0.18),
                        density: particle.sediment,
                    });
                    stats.ground_splats += 1;
                }
                return false;
            }
            if let Some(side) = particle.fan_side.filter(|_| particle.age < particle.life) {
                fan_height[side] = fan_height[side].max(offset.y);
                fan_count[side] += usize::from(offset.y > 2.1);
            }
            particle.age < particle.life
        });
        self.current_fan_m = fan_height[0].min(fan_height[1]);
        self.current_fan_count = fan_count[0].min(fan_count[1]);
        stats.peak_bilateral_fan_m = stats.peak_bilateral_fan_m.max(self.current_fan_m);
        stats.peak_bilateral_fan_count = stats.peak_bilateral_fan_count.max(self.current_fan_count);

        self.first_wheel = (self.first_wheel + 1) % contacts.len();
        for wheel_number in 0..contacts.len() {
            let index = (self.first_wheel + wheel_number) % contacts.len();
            let contact = contacts[index];
            let Some(wheel) = contact.and_then(|sample| Wheel::new(dt, index, sample, forward))
            else {
                // Carry no reservoir across wheel lift or a climb out of the rut.
                self.feeds[index] = Feed::default();
                continue;
            };
            let feed = &mut self.feeds[index];
            for (kind_index, kind) in Kind::ALL.into_iter().enumerate() {
                let rate = wheel.rates[kind_index];
                if rate == 0.0 {
                    feed.births[kind_index] = 0.0;
                    feed.volume_m3[kind_index] = 0.0;
                    continue;
                }
                feed.births[kind_index] += rate * dt;
                feed.volume_m3[kind_index] += wheel.volumes[kind_index];
                let count = (feed.births[kind_index].floor() as usize).min(5);
                if count == 0 {
                    continue;
                }
                feed.births[kind_index] -= count as f32;
                let volume = std::mem::take(&mut feed.volume_m3[kind_index]) / count as f32;
                for _ in 0..count.min(MAX_PARTICLES - self.particles.len()) {
                    let mut particle = wheel.spawn(kind, volume, body, &mut self.rng);
                    particle.render_seed ^= self.stats.born as u32;
                    self.particles.push(particle);
                    self.stats.born += 1;
                    self.stats.estimated_ejected_m3 += f64::from(volume);
                    match kind {
                        Kind::Sheet => self.stats.sheets += 1,
                        Kind::Drop => self.stats.droplets += 1,
                        Kind::Clod => self.stats.clods += 1,
                    }
                }
            }
        }
        self.stats.live = self.particles.len();
        self.stats.peak_live = self.stats.peak_live.max(self.stats.live);
    }

    pub fn stats(&self) -> SprayStats {
        self.stats
    }

    pub(super) fn bilateral_fan(&self) -> (f32, usize) {
        (self.current_fan_m, self.current_fan_count)
    }

    pub fn take_hits(&mut self) -> Vec<MudHit> {
        std::mem::take(&mut self.hits)
    }

    pub(super) fn drain_ground_splats(&mut self) -> impl Iterator<Item = GroundSplat> + '_ {
        self.ground_splats.drain(..)
    }

    pub(super) fn mesh(&self, view: View) -> (Mesh, FragmentCounts) {
        breakup::mesh(&self.particles, view)
    }
}

struct Wheel {
    front: bool,
    side: usize,
    fan: f32,
    flat_outward: Vec3,
    position: Vec3,
    normal: Vec3,
    forward: Vec3,
    lateral: Vec3,
    motion: Vec3,
    travel: f32,
    tread_speed_mps: f32,
    slip_energy: f32,
    depth: f32,
    sediment: f32,
    intensity: f32,
    bow: f32,
    rates: [f32; 3],
    volumes: [f32; 3],
}

impl Wheel {
    fn new(dt: f32, index: usize, wheel: K10Contact, forward: Vec3) -> Option<Self> {
        if !wheel.position.is_finite()
            || !wheel.normal.is_finite()
            || !forward.is_finite()
            || !wheel.velocity.is_finite()
            || !wheel.water_depth_m.is_finite()
            || !wheel.wetness.is_finite()
            || !wheel.mud.is_finite()
            || !wheel.sink_m.is_finite()
            || !wheel.slip_mps.is_finite()
            || !wheel.slip_work_j.is_finite()
            || !wheel.load_n.is_finite()
            || wheel.load_n < 180.0
        {
            return None;
        }
        let depth = wheel.water_depth_m.clamp(0.0, 1.05);
        let wetness = wheel.wetness.clamp(0.0, 1.0);
        if depth < 0.006 && wetness < 0.51 {
            return None;
        }
        let side = index % 2;
        let flat_outward = forward.with_y(0.0).normalize_or(Vec3::NEG_Z).cross(Vec3::Y)
            * if side == 0 { -1.0 } else { 1.0 };
        let normal = wheel.normal.normalize_or(Vec3::Y);
        let on_plane = |v: Vec3| v - normal * normal.dot(v);
        let forward = on_plane(forward).normalize_or(Vec3::Z);
        let motion = on_plane(wheel.velocity);
        let speed = motion.length().min(13.0);
        let tread_speed_mps = (motion.dot(forward) + wheel.slip_mps).abs().min(13.0);
        let slip = wheel.slip_mps.abs().min(15.0);
        let work_w = wheel.slip_work_j.max(0.0) / dt;
        let drive = speed + slip * 0.68;
        if drive < 0.22 {
            return None;
        }
        let load = (wheel.load_n / 3150.0).clamp(0.12, 1.34);
        let intensity = (1.0 - (-drive * 0.25).exp()).clamp(0.0, 1.0);
        let slip_energy = (1.0 - (-work_w / 1800.0).exp()).clamp(0.0, 1.0);
        let wet_depth = (depth * 12.5).min(1.0);
        let sediment = (0.22 + 0.53 * wheel.mud + 1.1 * wheel.sink_m).clamp(0.09, 0.94);
        let lateral = forward.cross(normal).normalize_or(Vec3::X)
            * if index.is_multiple_of(2) { -1.0 } else { 1.0 };
        // Tread-displaced volume per fixed tick. Slow rolling produces a
        // short bow wash; actual slip work mobilizes the cohesive clods.
        let submerged_tread = depth.min(0.52);
        let water_m3 = TREAD_WIDTH_M
            * submerged_tread
            * (speed * 0.72 + slip * 0.36)
            * dt
            * load
            * (0.10 + 0.33 * intensity);
        let mud_m3 = TREAD_WIDTH_M
            * wheel.sink_m.clamp(0.0, 0.16)
            * slip
            * dt
            * (0.06 + 0.13 * sediment)
            * slip_energy
            * wetness;
        let bow = (depth / 0.56).min(1.0) * ((speed + 0.63 * slip - 5.8) / 4.5).clamp(0.0, 1.0);
        // A lug moving fast relative to the slurry lifts the exposed shoulder
        // of the bow wave. Keep each tire's own load and immersion in the budget.
        let fan = ((depth - 0.12) / 0.32).clamp(0.0, 1.0)
            * ((tread_speed_mps - 7.4) / 3.1).clamp(0.0, 1.0)
            * slip_energy;
        let sheets = if depth > 0.012 {
            (8.0 + 16.0 * wet_depth + 19.0 * bow + 154.0 * fan) * intensity * load
        } else {
            0.0
        };
        let droplets = if depth > 0.006 {
            (26.0 + 108.0 * wet_depth + 290.0 * fan) * intensity * load
        } else {
            0.0
        };
        let clods = if mud_m3 > 0.0 {
            (5.0 + 24.0 * sediment + 117.0 * fan) * slip_energy * intensity * load
        } else {
            0.0
        };
        Some(Self {
            front: index < 2,
            side,
            fan,
            flat_outward,
            position: wheel.position,
            normal,
            forward,
            lateral,
            motion,
            travel: (motion.dot(forward) + wheel.slip_mps * 0.30).signum(),
            tread_speed_mps,
            slip_energy,
            depth,
            sediment,
            intensity,
            bow,
            rates: [sheets, droplets, clods],
            volumes: [
                (0.76 + 0.68 * fan) * water_m3,
                (0.24 + 0.60 * fan) * water_m3,
                (1.0 + 1.30 * fan) * mud_m3,
            ],
        })
    }

    fn spawn(&self, kind: Kind, volume_m3: f32, body: Mat4, rng: &mut SeedTreeRng) -> Particle {
        let bow = self.bow;
        let (throw, up, radius, lifetime, opacity) = match kind {
            Kind::Sheet => (
                (2.08, 4.65),
                (1.20, 2.42),
                (0.13, 0.29),
                (0.20, 0.47),
                (0.40, 0.74),
            ),
            Kind::Drop => (
                (2.45, 6.73),
                (1.14, 3.32),
                (0.008, 0.021),
                (0.31, 0.81),
                (0.19, 0.62),
            ),
            Kind::Clod => (
                (1.10, 3.11),
                (0.63, 1.94),
                (0.014, 0.054),
                (0.23, 0.57),
                (1.04, 1.47),
            ),
        };
        let size = (volume_m3
            / match kind {
                Kind::Sheet => 0.00023,
                Kind::Drop => 0.000009,
                Kind::Clod => 0.000029,
            })
        .cbrt()
        .clamp(0.58, 1.45);
        let mut origin = self.position
            + self.lateral * rng.range_f32(0.070, 0.138)
            + self.normal * 0.035
            + Vec3::Y * self.depth
            + self.forward * rng.range_f32(-0.092, 0.115);
        let lateral = rng.range_f32(throw.0, throw.1) * (0.38 + 0.86 * self.intensity);
        let rise = rng.range_f32(up.0, up.1) * (0.55 + 0.78 * self.intensity);
        // A fast, submerged shoulder pushes a broad folded sheet out through
        // the free surface. Lower head makes spent tread wash hug the rut.
        let bow_rise = match kind {
            Kind::Sheet => 3.0 * bow,
            Kind::Drop => 2.3 * bow,
            Kind::Clod => 0.70 * bow,
        };
        let sweep = match kind {
            Kind::Sheet => rng.range_f32(-0.72, 1.13),
            Kind::Drop => rng.range_f32(-1.52, 1.80),
            Kind::Clod => rng.range_f32(-1.41, 1.12),
        } * (0.38 + self.intensity);
        let mut velocity = self.motion
            * match kind {
                Kind::Sheet => 0.48,
                Kind::Drop => 0.55,
                Kind::Clod => 0.32,
            }
            + self.lateral * lateral
            + self.forward * sweep
            + self.normal * rise
            + Vec3::Y * bow_rise;
        let tread_fraction = match kind {
            Kind::Sheet => 0.16,
            Kind::Drop => 0.25,
            Kind::Clod => 0.38,
        };
        let upper_fraction = match kind {
            Kind::Sheet => 0.0,
            Kind::Drop => 0.17,
            Kind::Clod => 0.28,
        } * self.slip_energy
            * ((self.tread_speed_mps - 3.95) / 2.2).clamp(0.0, 1.0);
        let release = rng.range_f32(0.0, 1.0);
        let mut drag_per_s = kind.drag();
        let mut lifetime = lifetime;
        let trailing = -self.forward * self.travel;
        let glass_fraction = if self.front && matches!(kind, Kind::Drop) {
            0.19 * self.slip_energy
                * (self.depth / 0.40).min(1.0)
                * ((self.tread_speed_mps - 4.2) / 4.7).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let fan_cutoff = 0.78 * self.fan.sqrt();
        let fan = release >= glass_fraction + upper_fraction
            && release < glass_fraction + upper_fraction + fan_cutoff;
        if fan {
            let open = rng.range_f32(0.12, 0.97);
            let speed = self.tread_speed_mps;
            origin = self.position
                + self.flat_outward * rng.range_f32(0.16, 0.32)
                + self.forward * rng.range_f32(-0.22, 0.23)
                + Vec3::Y * (self.depth + 0.09);
            velocity = self.motion * 0.50
                + self.flat_outward * speed * (0.16 + 0.36 * open)
                + Vec3::Y * speed * (0.99 - 0.38 * open)
                + self.forward * speed * rng.range_f32(-0.21, 0.27);
            drag_per_s = match kind {
                Kind::Sheet => 0.83,
                Kind::Drop => 1.10,
                Kind::Clod => 0.45,
            };
            lifetime = (0.90, 1.55);
        } else if release < glass_fraction {
            // The radially trailing tread arc folds a small part of the
            // shoulder plume back across the bonnet. Impact is still traced
            // against the moving shell, including the slanted windshield.
            let spin = self.tread_speed_mps;
            origin = self.position
                + self.lateral * 0.20
                + trailing * 0.10
                + Vec3::Y * self.depth.max(0.79);
            let inward = rng.range_f32(0.22, 0.40);
            let aft = rng.range_f32(0.28, 0.42);
            let lift = rng.range_f32(0.40, 0.59);
            velocity = self.motion * 0.62 - self.lateral * spin * inward
                + trailing * spin * aft
                + Vec3::Y * spin * lift;
            if spin > 8.9 {
                // Fold the high-spin shoulder cone across the windscreen.
                // The aiming point sets a launch direction only. Gravity,
                // drag and the moving glass determine whether it connects.
                let x = if self.side == 0 { -0.32 } else { 0.37 } + (inward - 0.31) * 2.6;
                let y = 1.83 + (lift - 0.49) * 0.56;
                let z = 0.614 + 0.66 * (y - 1.525);
                let target = body.transform_point3(Vec3::new(x, y, z));
                let flight = 0.20 + (aft - 0.28) * 0.55;
                let arc = (target - origin) / flight - GRAVITY * (0.5 * flight);
                velocity = self.motion + arc.clamp_length_max(spin * 0.98);
            }
            drag_per_s *= 0.7;
        } else if release < glass_fraction + upper_fraction {
            // On a spinning wet tire, droplets and small clods can stay on the
            // shoulder until it is climbing. They leave with wheel tangent
            // speed, loosely directed over the fender by tread squeeze.
            let shoulder_z = rng.range_f32(0.18, 0.31);
            let shoulder_lift = 0.445 + (0.445_f32.powi(2) - shoulder_z * shoulder_z).sqrt();
            origin = self.position
                + self.lateral * rng.range_f32(0.184, 0.237)
                + trailing * shoulder_z
                + Vec3::Y * self.depth.max(shoulder_lift);
            let tangent = (self.normal + trailing * rng.range_f32(-0.19, 0.23)
                - self.lateral * rng.range_f32(0.027, 0.108))
            .normalize_or(self.normal);
            velocity = self.motion + tangent * self.tread_speed_mps * rng.range_f32(0.83, 0.99);
            drag_per_s *= if kind == Kind::Drop { 0.60 } else { 0.89 };
            lifetime = (0.76, 1.03);
        } else if release < tread_fraction {
            // Carry some material around the aft/outside shoulder instead of
            // throwing it with the lateral bow wash. It leaves beside the arch
            // with the tread's rise and some momentum back toward the sidewall.
            origin = self.position
                + self.lateral * rng.range_f32(0.174, 0.248)
                + trailing * rng.range_f32(0.18, 0.31)
                + Vec3::Y * self.depth.max(rng.range_f32(0.27, 0.39));
            velocity = self.motion + trailing * rng.range_f32(0.62, 1.56) * (0.51 + self.intensity)
                - self.lateral * rng.range_f32(0.26, 0.72)
                + self.normal * rng.range_f32(2.17, 3.82) * (0.61 + self.intensity * 0.62);
        }
        let width = if fan {
            match kind {
                Kind::Sheet => 1.32,
                Kind::Drop => 1.22,
                Kind::Clod => 1.2,
            }
        } else {
            1.0
        };
        let r = rng.range_f32(radius.0, radius.1) * size * width;
        let sigma = match kind {
            Kind::Sheet => Vec3::new(
                r * rng.range_f32(1.20, 1.82) * (1.0 + 0.32 * bow),
                r * rng.range_f32(0.16, 0.34) * (1.0 + 1.10 * bow),
                r * 0.09,
            ),
            Kind::Drop => Vec3::new(r * 1.48, r, r * 0.82),
            Kind::Clod => Vec3::new(r * 1.13, r * rng.range_f32(0.73, 1.05), r * 0.81),
        };
        let tint =
            match kind {
                Kind::Sheet => Vec3::new(0.269, 0.146, 0.071)
                    .lerp(Vec3::new(0.099, 0.049, 0.024), self.sediment),
                Kind::Drop => Vec3::new(0.294, 0.181, 0.108)
                    .lerp(Vec3::new(0.086, 0.044, 0.022), self.sediment),
                Kind::Clod => Vec3::new(0.104, 0.059, 0.029)
                    .lerp(Vec3::new(0.028, 0.013, 0.006), self.sediment),
            };
        Particle {
            kind,
            origin,
            point: origin,
            velocity,
            drag_per_s,
            sideways: self.forward + self.normal * rng.range_f32(-0.43, 0.51),
            sigma,
            color: tint * rng.range_f32(0.62, 1.38),
            render_seed: rng.range_f32(opacity.0, opacity.1).to_bits(),
            ejection_axis: velocity.normalize_or(Vec3::Y),
            volume_m3,
            sediment: self.sediment,
            life: rng.range_f32(lifetime.0, lifetime.1),
            age: 0.0,
            fan_side: fan.then_some(self.side),
        }
    }
}

impl Particle {
    fn deposit(&self, impact: body::Impact, relative_velocity: Vec3) -> (MudHit, f32) {
        let normal_speed = (-relative_velocity.dot(impact.normal)).max(0.0);
        let tangent_velocity =
            relative_velocity - relative_velocity.dot(impact.normal) * impact.normal;
        let glance =
            (tangent_velocity.length() / relative_velocity.length().max(0.01)).clamp(0.0, 1.0);
        let impact_energy =
            (normal_speed * 0.55 + relative_velocity.length() * 0.19).clamp(0.0, 3.0);
        let radius_m = match self.kind {
            Kind::Sheet => (self.sigma.x * 0.48).clamp(0.043, 0.14),
            Kind::Drop => (self.sigma.y * (1.19 + 0.25 * impact_energy)).clamp(0.012, 0.052),
            Kind::Clod => (self.sigma.x * (1.35 + 0.20 * impact_energy)).clamp(0.021, 0.091),
        };
        let smear = if impact.glazing { 1.72 } else { 1.55 };
        let radius_m = radius_m * smear;
        let retention = match self.kind {
            Kind::Sheet => 0.37,
            Kind::Drop => 0.67,
            Kind::Clod => 0.91,
        };
        let deposited_m3 = self.volume_m3 * self.sediment * retention;
        let film_depth = if impact.glazing { 0.00064 } else { 0.00175 };
        let amount = (deposited_m3 / (std::f32::consts::PI * radius_m * radius_m * film_depth))
            .clamp(0.002, 0.92);
        (
            MudHit {
                local: impact.point,
                radius_m,
                amount,
                normal: impact.normal,
                tangent: tangent_velocity.normalize_or(impact.normal.any_orthonormal_vector()),
                glance,
            },
            deposited_m3,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rainline::Vertex;
    use bevy_math::Quat;

    fn contact(depth: f32, wetness: f32, speed: f32, slip: f32) -> K10Contact {
        K10Contact {
            position: Vec3::ZERO,
            normal: Vec3::Y,
            velocity: Vec3::Z * speed,
            load_n: 3400.0,
            water_depth_m: depth,
            wetness,
            mud: 0.81,
            mu: 0.17,
            sink_m: 0.07,
            slip_mps: slip,
            slip_ratio: 0.52,
            slip_work_j: 26.0,
        }
    }

    #[test]
    fn airborne_splats_are_bounded_repeatable_and_stop_on_static_or_dry_contacts() {
        let deep = Wheel::new(1.0 / 120.0, 0, contact(0.72, 1.0, 1.3, 2.4), Vec3::Z).unwrap();
        let deep_sheet = deep.spawn(
            Kind::Sheet,
            0.00023,
            Mat4::IDENTITY,
            &mut SeedTreeRng::from_seed(22),
        );
        assert!(deep_sheet.origin.y >= 0.72);
        let mut a = MudSpray::new(882);
        let mut b = MudSpray::new(882);
        let dry = [Some(contact(0.0, 0.18, 2.5, 1.9)); 4];
        let seated = [Some(contact(0.23, 0.91, 0.0, 0.0)); 4];
        let loaded = [Some(contact(0.21, 0.82, 2.6, 1.8)); 4];
        let distant_body = Mat4::from_translation(Vec3::splat(100.0));
        for spray in [&mut a, &mut b] {
            for _ in 0..32 {
                spray.step_with_support(1.0 / 120.0, dry, Vec3::Z, distant_body, |_| 0.0);
                spray.step_with_support(1.0 / 120.0, seated, Vec3::Z, distant_body, |_| 0.0);
            }
            assert_eq!(spray.stats().born, 0);
            for _ in 0..140 {
                spray.step_with_support(1.0 / 120.0, loaded, Vec3::Z, distant_body, |_| 0.0);
            }
        }
        assert_eq!(a.stats(), b.stats());
        let stats = a.stats();
        assert!(stats.live > 12 && stats.peak_live <= MAX_PARTICLES);
        assert!(stats.sheets > 0 && stats.droplets > stats.sheets && stats.clods > 0);
        assert!(stats.estimated_ejected_m3 > 0.0 && stats.estimated_ejected_m3 < 1.0);
        assert!(stats.peak_lift_m > 0.08 && stats.peak_lift_m < 1.8);
        let view = View {
            eye: Vec3::new(2.7, 1.85, -3.2),
            target: Vec3::Y * 0.44,
            fov: 55.0,
        };
        let (mesh, counts) = a.mesh(view);
        let (same, same_counts) = b.mesh(view);
        assert_eq!(counts, same_counts);
        assert_eq!(counts.total() * 4, mesh.vertices.len());
        assert!(counts.clods > 0 && counts.droplets > 0 && counts.mist > 0 && counts.ligaments > 0);
        assert!(mesh.indices.len() > 36 && mesh.indices.len().is_multiple_of(6));
        assert_eq!(mesh.indices, same.indices);
        assert_eq!(
            bytemuck::cast_slice::<Vertex, u8>(&mesh.vertices),
            bytemuck::cast_slice::<Vertex, u8>(&same.vertices),
        );
        assert!(mesh.vertices.iter().all(|vertex| {
            vertex.surface == SURFACE
                && Vec3::from_array(vertex.position).is_finite()
                && (0.0..=3.41).contains(&vertex.hinge[0])
        }));
        for _ in 0..130 {
            a.step_with_support(1.0 / 120.0, [None; 4], Vec3::Z, distant_body, |_| 0.0);
        }
        assert_eq!(a.stats().live, 0);
        assert_eq!(a.stats().born, stats.born);
        assert!(a.stats().landed > 0);
    }

    #[test]
    fn sweeps_panels_and_roof_without_painting_the_wheel_opening_or_inside_starts() {
        let from = Vec3::new(1.45, 1.17, 0.0);
        let across = Vec3::new(0.65, 1.17, 0.0);
        let hit = body::trace(from, across).unwrap();
        assert!(hit.point.abs_diff_eq(Vec3::new(0.997, 1.17, 0.0), 1.0e-5));
        assert_eq!(hit.normal, Vec3::X);
        assert!(body::trace(from - Vec3::Y * 0.3, across - Vec3::Y * 0.3).is_none());
        assert!(body::trace(hit.point - Vec3::X * 0.02, from).is_none());
        let rim = body::trace(
            Vec3::new(-0.975, 0.90, 2.9845),
            Vec3::new(-0.975, 1.30, 2.9845),
        )
        .unwrap();
        assert!((rim.point.y - 1.125).abs() < 0.001);
        assert!(rim.normal.y < -0.99);
        let hood = body::trace(Vec3::new(0.0, 1.9, 0.0), Vec3::new(0.0, 1.2, 0.0)).unwrap();
        let roof = body::trace(Vec3::new(0.0, 2.5, 1.2), Vec3::new(0.0, 1.9, 1.2)).unwrap();
        assert!(hood.point.abs_diff_eq(Vec3::new(0.0, 1.562, 0.0), 1.0e-5));
        assert!(roof.point.abs_diff_eq(Vec3::new(0.0, 2.093, 1.2), 1.0e-5));
        assert_eq!(hood.normal, Vec3::Y);
        assert_eq!(roof.normal, Vec3::Y);
        let glass_from = Vec3::new(0.0, 1.80, 0.2);
        let glass_to = Vec3::new(0.0, 1.80, 1.0);
        let windshield = body::trace(glass_from, glass_to).unwrap();
        assert!(windshield.glazing && windshield.normal.z < -0.8);
        assert!((windshield.point.z - 0.797).abs() < 0.005);
        assert!(body::trace(glass_to, glass_from).is_none());
        let side = body::trace(Vec3::new(-1.5, 1.80, 1.2), Vec3::new(-0.65, 1.8, 1.2)).unwrap();
        assert!(side.glazing && side.normal.x < -0.9);
    }

    #[test]
    fn tread_ejection_deposits_repeatable_mud_on_a_moving_body() {
        fn drive() -> (SprayStats, Vec<MudHit>) {
            let mut spray = MudSpray::new(451);
            let mut all_hits = Vec::new();
            let dt = 1.0 / 120.0;
            let speed = 2.20;
            let rotation = Quat::from_rotation_y(0.54);
            let forward = rotation * Vec3::NEG_Z;
            for tick in 0..240 {
                let body =
                    Mat4::from_rotation_translation(rotation, forward * (tick as f32 * dt * speed));
                let loaded = std::array::from_fn(|index| {
                    let mut wheel = contact(0.61, 0.97, speed, 2.60);
                    wheel.position =
                        body.transform_point3(super::super::mud_k10::hub(index).with_y(0.0));
                    wheel.velocity = forward * speed;
                    Some(wheel)
                });
                spray.step_with_support(dt, loaded, forward, body, |_| 0.0);
                all_hits.extend(spray.take_hits());
            }
            assert!(spray.take_hits().is_empty());
            (spray.stats(), all_hits)
        }

        let (stats, hits) = drive();
        assert_eq!((stats, hits.clone()), drive());
        assert_eq!(stats.body_hits, hits.len() as u64);
        assert_eq!(
            stats.body_hits,
            stats.body_sheet_hits + stats.body_droplet_hits + stats.body_clod_hits
        );
        assert!(
            stats.body_hits > 15 && stats.body_hits < stats.born / 2,
            "{stats:?}"
        );
        assert!(
            stats.body_deposited_m3 > 0.0 && stats.body_deposited_m3 < stats.estimated_ejected_m3
        );
        assert!(hits.iter().any(|hit| hit.local.z < 1.7));
        assert!(hits.iter().any(|hit| hit.local.z > 2.9));
        assert!(hits.iter().any(|hit| hit.local.x < -0.88));
        assert!(hits.iter().any(|hit| hit.local.x > 0.88));
        assert!(
            hits.iter()
                .all(|hit| hit.local.is_finite() && hit.amount > 0.0 && hit.radius_m > 0.0)
        );
    }

    #[test]
    fn energetic_tread_reaches_glazing_without_spending_the_outward_spray() {
        fn cycle(slip: f32, work_j: f32) -> SprayStats {
            let mut spray = MudSpray::new(973);
            let dt = 1.0 / 120.0;
            let speed = 1.82;
            let forward = Vec3::NEG_Z;
            for tick in 0..280 {
                let body = Mat4::from_translation(forward * (tick as f32 * dt * speed));
                let loaded = std::array::from_fn(|index| {
                    let mut wheel = contact(0.64, 0.97, speed, slip);
                    wheel.position =
                        body.transform_point3(super::super::mud_k10::hub(index).with_y(0.0));
                    wheel.velocity = forward * speed;
                    wheel.slip_work_j = work_j;
                    Some(wheel)
                });
                spray.step_with_support(dt, loaded, forward, body, |_| 0.64);
            }
            spray.stats()
        }

        let spinning = cycle(6.2, 48.0);
        let rolling = cycle(0.2, 1.0);
        assert_eq!(spinning, cycle(6.2, 48.0));
        assert!(
            spinning.body_glass_hits > rolling.body_glass_hits,
            "{spinning:?}"
        );
        assert!(
            spinning.body_peak_y_m > 1.82 && spinning.body_upper_hits > 0,
            "{spinning:?}"
        );
        assert!(spinning.landed > spinning.body_hits * 3 && spinning.peak_reach_m > 1.25);
        assert!(spinning.peak_live <= MAX_PARTICLES);
    }
}
