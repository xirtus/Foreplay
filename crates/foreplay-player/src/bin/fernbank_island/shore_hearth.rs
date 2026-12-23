// SPDX-License-Identifier: MPL-2.0
//! Tick-driven hearth presentation with wood-grain sources and lingering coals.
//! The volume follows SideFX's documented separation of flame lifetime, heat,
//! shaping and soot. Source notes live beside the independently authored WGSL.

use bevy_math::{Vec2, Vec3};

use super::types::{CameraFrame, IslandVertex, TranslucentVertex};

const STEP_S: f32 = 1.0 / 60.0;
const PARTICLE_CAPACITY: usize = 80;
const EMBER: u32 = 8;
const SMOKE: u32 = 9;
const STEAM: u32 = 12;
const FIRE_VOLUME: u32 = 15;
const HEARTH_WOOD: u32 = 22;
// Must enclose the local ray bounds in shore_hearth.wgsl.
const FIRE_CENTER: Vec3 = Vec3::new(0.04, 0.99, 0.0);
const FIRE_HALF_EXTENT: Vec3 = Vec3::new(1.06, 0.89, 0.82);
const FIRE_PROXY_RADIUS: f32 = 1.63;
const BARK_SIDES: usize = 32;
const BARK_SPANS: usize = 16;
const END_RINGS: [f32; 6] = [0.16, 0.34, 0.54, 0.73, 0.89, 1.0];

// The same local measurements place the logs and the flame roots.
const LOGS: [(Vec3, Vec3, f32); 3] = [
    (
        Vec3::new(-0.46, 0.12, -0.16),
        Vec3::new(0.47, 0.12, -0.09),
        0.105,
    ),
    (
        Vec3::new(-0.35, 0.12, 0.20),
        Vec3::new(0.45, 0.13, 0.14),
        0.10,
    ),
    (
        Vec3::new(-0.23, 0.16, -0.42),
        Vec3::new(0.16, 0.24, 0.39),
        0.09,
    ),
];
const ROOTS: [(usize, f32); 7] = [
    (0, 0.28),
    (0, 0.52),
    (0, 0.75),
    (1, 0.38),
    (1, 0.70),
    (2, 0.46),
    (2, 0.68),
];

#[derive(Debug, PartialEq)]
struct Particle {
    kind: u32,
    position: Vec3,
    velocity: Vec3,
    age: f32,
    life: f32,
    size: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct GrainState {
    heat: f32,
    film: f32,
    vapor: f32,
}

#[derive(Clone, Copy, Default)]
struct Billboard {
    center: Vec3,
    half_width: f32,
    half_height: f32,
    strength: f32,
    kind: u32,
}

pub(super) struct ShoreHearth {
    center: Vec3,
    last_tick: Option<u32>,
    flame: f32,
    coals: f32,
    wind: f32,
    grain: [GrainState; ROOTS.len()],
    particles: Vec<Particle>,
}

impl ShoreHearth {
    pub(super) fn new(center: Vec3) -> Self {
        Self {
            center,
            last_tick: None,
            flame: 0.94,
            coals: 1.0,
            wind: 0.0,
            grain: [GrainState {
                heat: 0.94,
                film: 0.0,
                vapor: 0.0,
            }; ROOTS.len()],
            particles: Vec::with_capacity(PARTICLE_CAPACITY),
        }
    }

    pub(super) fn light(&self, time_s: f32) -> (Vec3, f32) {
        let flicker = 0.90 + (13.0 * time_s).sin() * 0.05 + (24.7 * time_s).sin() * 0.05;
        (
            self.center + Vec3::Y * 0.44,
            self.coals * 0.47 + self.flame * flicker * 2.10,
        )
    }

    /// Advances the visible hearth by one fixed 60 Hz tick.
    #[cfg(test)]
    pub(super) fn step(&mut self, tick: u32, fuel: bool, wind: f32) {
        self.step_with_wetting(tick, fuel, wind, 0.0);
    }

    /// Water contact is a normalized local wetting rate. Existing film evaporates
    /// over subsequent ticks, so a brief contact can outlast the splash.
    pub(super) fn step_with_wetting(
        &mut self,
        tick: u32,
        fuel: bool,
        wind: f32,
        water_contact: f32,
    ) {
        if self.last_tick.is_some_and(|previous| tick <= previous) {
            return;
        }
        self.last_tick = Some(tick);
        let fuel = f32::from(u8::from(fuel));
        let water = water_contact.clamp(0.0, 1.0);
        let dry_drive = self.step_grain(fuel, water);
        let burning = fuel * (0.20 + 0.80 * dry_drive);
        self.flame = burning + (self.flame - burning) * (-STEP_S * 5.7).exp();
        self.coals = fuel + (self.coals - fuel) * (-STEP_S * (0.54 + 2.3 * water)).exp();
        self.coals *= (-STEP_S * (1.0 - dry_drive) * 1.45).exp();
        self.wind += (wind.clamp(-3.0, 3.0) - self.wind) * (1.0 - (-STEP_S * 5.0).exp());

        for particle in &mut self.particles {
            particle.age += STEP_S;
            particle.velocity.x += (self.wind * 0.59 - particle.velocity.x) * STEP_S * 1.7;
            match particle.kind {
                SMOKE | STEAM => {
                    particle.velocity.z += (particle.age * 3.7).sin() * STEP_S * 0.22;
                }
                _ => {
                    particle.velocity.y -= STEP_S * 0.78;
                    particle.age += STEP_S * water * 1.7;
                }
            }
            particle.position += particle.velocity * STEP_S;
        }
        self.particles
            .retain(|particle| particle.age < particle.life && particle.position.y > self.center.y);

        // Emitters share the visible wood cracks, while smoke and sparks draw from
        // residual heat and can keep moving and spawning after active fuel is cut.
        let random = sample(tick);
        if tick % 5 == 0 && random < (self.coals * 0.66 + self.flame * 0.34) {
            self.spawn(tick, SMOKE, tick as usize % ROOTS.len());
        }
        let ember_seed = tick ^ 0x8ea5_0735;
        if tick % 3 == 0 && sample(tick ^ 0xf33d_733d) < self.coals * 0.72 * dry_drive {
            self.spawn(ember_seed, EMBER, ember_seed as usize % ROOTS.len());
        }
        if tick % 4 == 0 {
            let index = (tick / 4) as usize % ROOTS.len();
            if self.grain[index].vapor >= 0.018 {
                self.grain[index].vapor -= 0.018;
                self.spawn(tick ^ 0x27a0_8149, STEAM, index);
            }
        }
    }

    fn step_grain(&mut self, fuel: f32, water: f32) -> f32 {
        let previous = self.grain;
        let mut dryness = 0.0;
        for (index, root) in self.grain.iter_mut().enumerate() {
            // Small differences in exposure let a wet log extinguish roots
            // unevenly. Adjacent roots on the same log still share some heat.
            let exposure = 0.60 + 0.40 * sample(index as u32 ^ 0x7223_4f1b);
            root.film += (1.0 - root.film) * water * exposure * (1.0 - (-STEP_S * 11.0).exp());
            let dry = 1.0 - root.film;
            let mut neighbor_heat = 0.0;
            let mut neighbor_count = 0.0;
            for neighbor in [index.saturating_sub(1), (index + 1).min(ROOTS.len() - 1)] {
                if neighbor != index && ROOTS[neighbor].0 == ROOTS[index].0 {
                    neighbor_heat += previous[neighbor].heat;
                    neighbor_count += 1.0;
                }
            }
            root.heat += (fuel * dry - root.heat) * (1.0 - (-STEP_S * (0.82 + water * 3.0)).exp());
            root.heat += (neighbor_heat - root.heat * neighbor_count) * (STEP_S * 0.3);
            let evaporation = root.film * (1.0 - (-STEP_S * (0.56 + 2.6 * root.heat)).exp());
            root.film -= evaporation;
            root.vapor = (root.vapor * (-STEP_S * 4.0).exp()
                + evaporation * (root.heat - 0.08).max(0.0))
            .min(0.11);
            dryness += dry * dry;
        }
        dryness / ROOTS.len() as f32
    }

    fn spawn(&mut self, seed: u32, kind: u32, grain: usize) {
        if self.particles.len() >= PARTICLE_CAPACITY {
            return;
        }
        let root = self.center + grain_root(grain);
        let offset = sample(seed ^ 0x1b57_12ad) - 0.5;
        let motion = sample(seed ^ 0x9e37_79b9);
        let life = sample(seed ^ 0xb529_7a4d);
        let size = sample(seed ^ 0x68e3_1da4);
        let (velocity, life, size) = if kind == SMOKE {
            (
                Vec3::new(
                    0.16 * offset + self.wind * 0.25,
                    0.54 + motion * 0.35,
                    offset * 0.38,
                ),
                1.85 + life * 1.25,
                0.15 + size * 0.11,
            )
        } else if kind == STEAM {
            (
                Vec3::new(
                    offset * 0.34 + self.wind * 0.32,
                    0.70 + motion * 0.26,
                    (life - 0.5) * 0.43,
                ),
                0.76 + life * 0.84,
                0.10 + size * 0.10,
            )
        } else {
            (
                Vec3::new(
                    offset * 0.83 + self.wind * 0.32,
                    0.73 + motion * 1.15,
                    (life - 0.5) * 0.62,
                ),
                0.38 + life * 1.36,
                0.008 + size * 0.013,
            )
        };
        self.particles.push(Particle {
            kind,
            position: root,
            velocity,
            age: 0.0,
            life,
            size,
        });
    }

    pub(super) fn append(
        &self,
        camera: &CameraFrame,
        verts: &mut Vec<TranslucentVertex>,
        indices: &mut Vec<u32>,
    ) {
        let normal = (camera.eye - camera.target).normalize_or(Vec3::Z);
        let right = camera.up.cross(normal).normalize_or(Vec3::X);
        let up = normal.cross(right).normalize_or(Vec3::Y);
        let time = self.last_tick.unwrap_or_default() as f32 * STEP_S;
        let mut billboards = [Billboard::default(); PARTICLE_CAPACITY + ROOTS.len()];
        let mut count = 0;
        for index in 0..ROOTS.len() {
            let root = self.center + grain_root(index);
            let state = self.grain[index];
            let phase = index as f32 * 1.61;
            let billow =
                0.7 + 0.22 * (time * 8.1 + phase).sin() + 0.13 * (time * 17.3 - phase * 1.7).sin();
            if self.coals > 0.025 {
                billboards[count] = Billboard {
                    center: root - Vec3::Y * 0.012,
                    half_width: 0.036,
                    half_height: 0.011,
                    strength: self.coals * (0.45 + 0.24 * billow) * (1.0 - 0.82 * state.film),
                    kind: EMBER,
                };
                count += 1;
            }
        }
        for particle in &self.particles {
            let progress = particle.age / particle.life;
            let remaining = 1.0 - progress;
            let (size, stretch, strength) = if particle.kind == SMOKE {
                (
                    particle.size * (1.0 + 2.1 * progress),
                    1.24,
                    (progress * 6.0).min(1.0) * remaining * remaining * 0.34,
                )
            } else if particle.kind == STEAM {
                (
                    particle.size * (1.0 + 2.6 * progress),
                    1.18,
                    (progress * 8.0).min(1.0) * remaining * remaining * 0.72,
                )
            } else {
                (particle.size, 1.9, remaining.sqrt() * 0.91)
            };
            billboards[count] = Billboard {
                center: particle.position,
                half_width: size,
                half_height: size * stretch,
                strength,
                kind: particle.kind,
            };
            count += 1;
        }

        let visible = &mut billboards[..count];
        visible.sort_unstable_by(|a, b| a.center.dot(normal).total_cmp(&b.center.dot(normal)));
        let volume_center = self.center + FIRE_CENTER;
        let volume_depth = volume_center.dot(normal);
        let mut pending_volume = self.flame > 0.010 || self.coals > 0.09;
        for &billboard in visible.iter() {
            if pending_volume && billboard.center.dot(normal) >= volume_depth {
                self.append_flame_proxy(camera, volume_center, verts, indices);
                pending_volume = false;
            }
            append_billboard(billboard, right, up, normal, verts, indices);
        }
        if pending_volume {
            self.append_flame_proxy(camera, volume_center, verts, indices);
        }
    }

    fn append_flame_proxy(
        &self,
        camera: &CameraFrame,
        volume_center: Vec3,
        verts: &mut Vec<TranslucentVertex>,
        indices: &mut Vec<u32>,
    ) {
        let toward_eye = camera.eye - volume_center;
        let normal = toward_eye.normalize_or(Vec3::Z);
        let right = camera.up.cross(normal).normalize_or(Vec3::X);
        let up = normal.cross(right).normalize_or(Vec3::Y);
        let offset = FIRE_PROXY_RADIUS.min((toward_eye.length() - 2.0 * camera.near).max(0.0));
        // The card is only a ray-launch surface. Its front placement lets the
        // sampled opaque depth clip each ray at the actual logs or foreground.
        let start = verts.len();
        append_billboard(
            Billboard {
                center: volume_center + normal * offset,
                half_width: FIRE_HALF_EXTENT.dot(right.abs()),
                half_height: FIRE_HALF_EXTENT.dot(up.abs()),
                strength: self.flame,
                kind: FIRE_VOLUME,
            },
            right,
            up,
            normal,
            verts,
            indices,
        );
        // Kind 15 reconstructs its view from world position. UV.x is constant
        // over the proxy and carries the signed, fixed-tick wind to all rays.
        for vertex in &mut verts[start..] {
            vertex.uv[0] = self.wind;
        }
    }

    /// Appends the burnt fuel logs to the opaque shore mesh.
    pub(super) fn append_wood(&self, verts: &mut Vec<IslandVertex>, indices: &mut Vec<u32>) {
        for index in 0..LOGS.len() {
            let wood = Firewood::new(index);
            wood.append_bark(self.center, verts, indices);
            wood.append_end(self.center, false, verts, indices);
            wood.append_end(self.center, true, verts, indices);
        }
    }
}

struct Firewood {
    start: Vec3,
    end: Vec3,
    axis: Vec3,
    across: Vec3,
    rise: Vec3,
    radius: f32,
    length: f32,
    phase: f32,
    split: Vec2,
    split_plane: f32,
}

struct BarkPoint {
    position: Vec3,
    radial: Vec3,
    furrow: f32,
    exposed: f32,
}

impl Firewood {
    fn new(index: usize) -> Self {
        let (start, end, radius) = LOGS[index];
        let axis = (end - start).normalize();
        let across = axis.cross(Vec3::Y).normalize();
        let (angle, split_plane) = [(3.60_f32, 0.81), (1.12, 0.67), (-0.78, 0.74)][index];
        Self {
            start,
            end,
            axis,
            across,
            rise: across.cross(axis),
            radius,
            length: start.distance(end),
            phase: index as f32 * 2.19 + 0.57,
            split: Vec2::new(angle.cos(), angle.sin()),
            split_plane,
        }
    }

    // Indexed swept sections and a longitudinal chart follow the trunk
    // construction in foreplay-flora/src/grow.rs (tube) and hornbeam_wood.rs.
    // Taper, broken ends and split planes specialize that approach for a log.
    fn bark(&self, station: f32, angle: f32) -> BarkPoint {
        let phase = self.phase;
        let (sin, cos) = angle.sin_cos();
        let radial = self.across * cos + self.rise * sin;
        let curl = angle
            + 0.047 * (station * 6.6 + phase).sin()
            + 0.036 * (station * 12.8 + angle * 3.0 - phase).sin();
        let furrow = (curl * 11.0 + phase + 0.37 * (station * 7.6 - phase).sin()).sin();
        let fissures = furrow.max(0.0).powi(4);
        let rough_bark = (curl * 16.0 - station * 3.6 + phase * 1.8).sin() * 0.039
            + (curl * 7.0 + station * 9.1 - phase).cos() * 0.035
            - fissures * (0.072 + 0.031 * (station * 9.7 + angle).sin());
        let taper = 1.04 - 0.17 * station + 0.060 * (station * 7.6 + phase).sin();
        let bulk = taper
            * (1.0
                + 0.115 * (angle * 2.0 + phase * 0.75).cos()
                + 0.055 * (angle * 3.0 - phase + station * 1.3).sin()
                + rough_bark);
        let face = Vec2::new(cos, sin).dot(self.split);
        let plane = self.split_plane + 0.049 * (station * 5.1 - phase).sin() + 0.055 * station;
        let profile = bulk.min(plane / face.max(0.05));
        let exposed = ((bulk - profile) * 5.0).clamp(0.0, 1.0);

        let broken = |side: f32| {
            let tooth = (angle * 7.0 + phase + side).sin() * 0.084
                + (angle * 13.0 - phase * 1.6 - side).cos() * 0.051;
            let split = (3.0 * angle - phase + side).sin().max(0.0).powi(3) * 0.28;
            (angle - phase + side).cos() * 0.34 + tooth - split
        };
        let torn_offset = self.radius
            * ((-17.0 * station).exp() * broken(0.4)
                - (-17.0 * (1.0 - station)).exp() * broken(2.38));
        let bow = (std::f32::consts::PI * station).sin() * self.radius;
        let spine = self.start.lerp(self.end, station)
            + bow * (self.across * 0.21 * phase.cos() + self.rise * 0.14 * phase.sin());
        BarkPoint {
            position: spine + self.axis * torn_offset + radial * self.radius * profile,
            radial,
            furrow: fissures,
            exposed,
        }
    }

    fn append_bark(&self, origin: Vec3, verts: &mut Vec<IslandVertex>, indices: &mut Vec<u32>) {
        let start = verts.len() as u32;
        for i in 0..=BARK_SPANS {
            let s = i as f32 / BARK_SPANS as f32;
            for side in 0..=BARK_SIDES {
                let turn = side as f32 / BARK_SIDES as f32;
                let theta = (side % BARK_SIDES) as f32 / BARK_SIDES as f32 * std::f32::consts::TAU;
                let bark = self.bark(s, theta);
                let along = self.bark((s + 0.003).min(1.0), theta).position
                    - self.bark((s - 0.003).max(0.0), theta).position;
                let around =
                    self.bark(s, theta + 0.016).position - self.bark(s, theta - 0.016).position;
                let normal = along.cross(around).normalize_or(bark.radial);
                let grain = 0.83 + 0.18 * (theta * 6.0 - s * 11.0 + self.phase).sin();
                let bark_rgb = Vec3::new(101.0, 73.0, 51.0) * grain * (1.0 - bark.furrow * 0.36);
                let split_rgb = Vec3::new(173.0, 141.0, 94.0) * grain;
                let tint = bark_rgb.lerp(split_rgb, bark.exposed).to_array();
                verts.push(IslandVertex::new(
                    origin + bark.position,
                    normal,
                    HEARTH_WOOD,
                    Vec2::new(s * self.length, turn + self.phase * 0.14),
                    0.0,
                    0.96 - bark.furrow * 0.23,
                    [tint[0] as u8, tint[1] as u8, tint[2] as u8, 255],
                ));
            }
        }
        let stride = (BARK_SIDES + 1) as u32;
        for row in 0..BARK_SPANS as u32 {
            for side in 0..BARK_SIDES as u32 {
                let a = start + row * stride + side;
                let b = a + stride;
                indices.extend([a, b, b + 1, a, b + 1, a + 1]);
            }
        }
    }

    fn cap_point(&self, top: bool, radius: f32, angle: f32) -> (Vec3, f32) {
        let end = if top { self.end } else { self.start };
        let out = if top { self.axis } else { -self.axis };
        let cut = self.bark(if top { 1.0 } else { 0.0 }, angle).position;
        let pith = end + self.radius * (self.across * (0.12 * self.phase.sin()) - self.rise * 0.09);
        let check_dir = (angle * 1.5 + self.phase * 0.43).sin().abs();
        let check = (1.0 - (check_dir * 4.8).min(1.0)).powi(2) * radius * (1.0 - radius);
        let lifted_fibres = (angle * 11.0 - 0.5 * self.phase + 2.2 * radius).sin() * 0.037;
        let lip = (1.0 - radius) * (0.057 + lifted_fibres * radius);
        let point = pith.lerp(cut, radius) - out * self.radius * (lip + 0.82 * check);
        (point, (5.0 * check).clamp(0.0, 1.0))
    }

    fn append_end(
        &self,
        origin: Vec3,
        top: bool,
        verts: &mut Vec<IslandVertex>,
        indices: &mut Vec<u32>,
    ) {
        let base = verts.len() as u32;
        let axis = if top { self.axis } else { -self.axis };
        let (pith, _) = self.cap_point(top, 0.0, 0.0);
        let encode_uv = |point: Vec3| {
            let offset = (point - pith) / self.radius;
            Vec2::new(-3.0 + offset.dot(self.across), offset.dot(self.rise))
        };
        verts.push(IslandVertex::new(
            origin + pith,
            axis,
            HEARTH_WOOD,
            encode_uv(pith),
            0.0,
            0.78,
            [131, 100, 67, 255],
        ));
        for r in END_RINGS {
            for side in 0..BARK_SIDES {
                let angle = side as f32 / BARK_SIDES as f32 * std::f32::consts::TAU;
                let (point, check) = self.cap_point(top, r, angle);
                let radial = self.cap_point(top, (r + 0.016).min(1.0), angle).0
                    - self.cap_point(top, r - 0.016, angle).0;
                let around = self.cap_point(top, r, angle + 0.025).0
                    - self.cap_point(top, r, angle - 0.025).0;
                let normal = if top {
                    around.cross(radial)
                } else {
                    radial.cross(around)
                };
                let end_shade =
                    (0.95 - 0.28 * check) * (0.82 + 0.18 * (r * 38.0 + self.phase).sin());
                let tint = [181.0 * end_shade, 147.0 * end_shade, 98.0 * end_shade];
                verts.push(IslandVertex::new(
                    origin + point,
                    normal.normalize_or(axis),
                    HEARTH_WOOD,
                    encode_uv(point),
                    0.0,
                    0.92 - check * 0.39,
                    [tint[0] as u8, tint[1] as u8, tint[2] as u8, 255],
                ));
            }
        }
        let sides = BARK_SIDES as u32;
        let mut triangle = |a, b, c| {
            if top {
                indices.extend([a, c, b]);
            } else {
                indices.extend([a, b, c]);
            }
        };
        for side in 0..sides {
            triangle(base, base + 1 + side, base + 1 + (side + 1) % sides);
        }
        for row in 0..(END_RINGS.len() - 1) as u32 {
            for side in 0..sides {
                let ring = base + 1 + row * sides;
                let a = ring + side;
                let b = a + sides;
                let c = ring + sides + (side + 1) % sides;
                let d = c - sides;
                triangle(a, b, c);
                triangle(a, c, d);
            }
        }
    }
}

fn grain_root(index: usize) -> Vec3 {
    let (log, fraction) = ROOTS[index];
    let (a, b, radius) = LOGS[log];
    a.lerp(b, fraction) + Vec3::Y * (radius - 0.012)
}

fn append_billboard(
    sprite: Billboard,
    right: Vec3,
    up: Vec3,
    normal: Vec3,
    verts: &mut Vec<TranslucentVertex>,
    indices: &mut Vec<u32>,
) {
    let base = verts.len() as u32;
    for (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
        let x = (2.0 * u - 1.0) * sprite.half_width;
        let y = (2.0 * v - 1.0) * sprite.half_height;
        verts.push(TranslucentVertex {
            position: (sprite.center + right * x + up * y).to_array(),
            kind: sprite.kind,
            normal: normal.to_array(),
            foam: sprite.strength,
            uv: [u, v],
        });
    }
    indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn sample(seed: u32) -> f32 {
    let mut value = seed ^ 0x6a09_e667;
    value = (value ^ (value >> 16)).wrapping_mul(0x7feb_352d);
    value = (value ^ (value >> 15)).wrapping_mul(0x846c_a68b);
    ((value ^ (value >> 16)) >> 8) as f32 / 16_777_216.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cutting_fuel_leaves_wind_driven_smoke_and_coals() {
        let mut hearth = ShoreHearth::new(Vec3::ZERO);
        for tick in 0..90 {
            hearth.step(tick, true, 0.0);
        }
        for tick in 90..150 {
            hearth.step(tick, false, 2.0);
        }
        assert!(hearth.flame < 0.01 && hearth.coals > 0.50);
        assert!(
            hearth
                .particles
                .iter()
                .any(|particle| { particle.kind == SMOKE && particle.position.x > 0.45 })
        );
        let before = (hearth.coals, hearth.particles.len());
        hearth.step(149, false, -2.0);
        assert_eq!(before, (hearth.coals, hearth.particles.len()));
    }

    #[test]
    fn wet_grain_suppresses_flame_emits_steam_and_replays() {
        let mut dry = ShoreHearth::new(Vec3::ZERO);
        let mut wet = ShoreHearth::new(Vec3::ZERO);
        let mut replay = ShoreHearth::new(Vec3::ZERO);
        for tick in 0..100 {
            let water = f32::from(u8::from((20..40).contains(&tick)));
            dry.step(tick, true, 0.7);
            wet.step_with_wetting(tick, true, 0.7, water);
            replay.step_with_wetting(tick, true, 0.7, water);
            if tick == 36 {
                assert!(wet.flame < dry.flame * 0.70);
                assert!(wet.grain.iter().all(|root| root.film > 0.4));
            }
        }
        assert!(wet.particles.iter().any(|particle| particle.kind == STEAM));
        assert!(dry.particles.iter().all(|particle| particle.kind != STEAM));
        assert!(wet.grain.iter().any(|root| (0.0..0.4).contains(&root.film)));
        assert_eq!(wet.grain, replay.grain);
        assert_eq!(wet.particles, replay.particles);
        assert_eq!(wet.light(1.0), replay.light(1.0));
    }

    #[test]
    fn the_fire_emits_one_proxy_in_front_of_its_ray_box() {
        let center = Vec3::new(1.0, 0.0, -2.0);
        let mut hearth = ShoreHearth::new(center);
        let mut reversed = ShoreHearth::new(center);
        let mut replay = ShoreHearth::new(center);
        for tick in 0..36 {
            hearth.step_with_wetting(tick, true, -1.8, 0.0);
            reversed.step_with_wetting(tick, true, 1.8, 0.0);
            replay.step_with_wetting(tick, true, -1.8, 0.0);
        }
        let camera = CameraFrame {
            eye: Vec3::new(3.8, 2.0, 3.4),
            target: center,
            up: Vec3::Y,
            fov_deg: 50.0,
            near: 0.08,
            far: 100.0,
            underwater: false,
            inside_tunnel: false,
            inside_bunker: false,
        };
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        hearth.append(&camera, &mut vertices, &mut indices);
        let proxy: Vec<_> = vertices.iter().filter(|v| v.kind == FIRE_VOLUME).collect();
        assert_eq!(proxy.len(), 4);
        let face = Vec3::from_array(proxy[0].normal);
        let front_support = FIRE_HALF_EXTENT.dot(face.abs());
        assert!(proxy.iter().all(|v| {
            (Vec3::from_array(v.position) - center - FIRE_CENTER).dot(face) > front_support
        }));
        assert!(!vertices.iter().any(|v| v.kind == 7));
        assert!(
            proxy
                .iter()
                .all(|v| v.uv[0] == hearth.wind && v.uv[0] < 0.0)
        );
        let mut reverse_geometry = Vec::new();
        reversed.append(&camera, &mut reverse_geometry, &mut Vec::new());
        let forward_wind = reverse_geometry
            .iter()
            .find(|v| v.kind == FIRE_VOLUME)
            .unwrap()
            .uv[0];
        assert_eq!(proxy[0].uv[0], -forward_wind);
        assert_eq!(replay.wind, hearth.wind);
    }

    #[test]
    fn split_fuel_logs_have_closed_indexed_hulls_and_disjoint_uv_charts() {
        let origin = Vec3::new(12.8, 0.9, -7.5);
        let hearth = ShoreHearth::new(origin);
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        hearth.append_wood(&mut vertices, &mut indices);
        let bark_len = (BARK_SPANS + 1) * (BARK_SIDES + 1);
        let cap_len = 1 + END_RINGS.len() * BARK_SIDES;
        assert_eq!(vertices.len(), LOGS.len() * (bark_len + cap_len * 2));
        assert!(indices.iter().all(|&i| i < vertices.len() as u32));
        for log in vertices.chunks_exact(bark_len + cap_len * 2) {
            assert!(log[..bark_len].iter().all(|v| v.uv[0] >= 0.0));
            assert!(log[bark_len..].iter().all(|v| v.uv[0] < -1.5));
            for end in 0..2 {
                let bark_start = end * BARK_SPANS * (BARK_SIDES + 1);
                let rim_start = bark_len + end * cap_len + cap_len - BARK_SIDES;
                for side in 0..BARK_SIDES {
                    let bark = Vec3::from_array(log[bark_start + side].position);
                    let cap = Vec3::from_array(log[rim_start + side].position);
                    assert!(bark.distance(cap) < 0.00001);
                }
            }
            assert!(log.iter().all(|v| {
                let normal = Vec3::from_array(v.normal);
                normal.is_finite() && (normal.length() - 1.0).abs() < 0.0001
            }));
        }
        assert!(indices.chunks_exact(3).all(|triangle| {
            let a = Vec3::from_array(vertices[triangle[0] as usize].position);
            let b = Vec3::from_array(vertices[triangle[1] as usize].position);
            let c = Vec3::from_array(vertices[triangle[2] as usize].position);
            (b - a).cross(c - a).length() > 1e-7
        }));
    }
}
