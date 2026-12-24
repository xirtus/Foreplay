// SPDX-License-Identifier: MPL-2.0
//! Procedural flight vignette for the isolated Surf Cove study.

use std::f32::consts::{PI, TAU};

use bevy_math::{Mat4, Quat, Vec2, Vec3};

use super::renderer::IslandRenderer;
use super::shore_landscape::terrain_height;
use super::types::{CameraFrame, DynamicInstance, IslandVertex, SURF_COVE_POS};

type Color = [u8; 4];

const COVE_DRAGON: u32 = 23;
const DRAGON_MEMBRANE: u32 = 26;

const SCALES: Color = [85, 132, 145, 255];
const RIDGE: Color = [47, 84, 100, 255];
const BELLY: Color = [168, 144, 103, 255];
const CREST: Color = [186, 145, 84, 255];
const KERATIN: Color = [136, 108, 66, 255];
const INK: Color = [14, 21, 27, 255];
const WING_BONE: Color = [67, 111, 126, 255];
const MEMBRANE: Color = [164, 105, 66, 255];
const MEMBRANE_EDGE: Color = [109, 64, 53, 255];
const TAIL_LINK_LENGTH: f32 = 0.84;
const TAIL_LINK_COUNT: usize = 7;
#[cfg(test)]
const FLIGHT_PERIOD: f32 = 13.0;

fn color_mix(a: Color, b: Color, t: f32) -> Color {
    std::array::from_fn(|i| (f32::from(a[i]) * (1.0 - t) + f32::from(b[i]) * t) as u8)
}

#[derive(Default)]
struct Mesh {
    vertices: Vec<IslandVertex>,
    indices: Vec<u32>,
}

impl Mesh {
    fn vertex(&mut self, at: Vec3, normal: Vec3, material: u32, color: Color) {
        self.vertices.push(IslandVertex::new(
            at,
            normal,
            material,
            Vec2::new(at.x, at.z),
            0.0,
            1.0,
            color,
        ));
    }

    fn ellipsoid(
        &mut self,
        center: Vec3,
        radii: Vec3,
        rotation: Quat,
        material: u32,
        upper: Color,
        lower: Color,
    ) {
        const SIDES: u32 = 18;
        const ROWS: u32 = 10;
        let base = self.vertices.len() as u32;
        for row in 0..=ROWS {
            let latitude = (row as f32 / ROWS as f32 - 0.5) * PI;
            let (y, radial) = latitude.sin_cos();
            let color = color_mix(lower, upper, (y * 0.8 + 0.57).clamp(0.0, 1.0));
            for col in 0..SIDES {
                let (s, c) = (col as f32 / SIDES as f32 * TAU).sin_cos();
                let unit = Vec3::new(radial * c, y, radial * s);
                self.vertex(
                    center + rotation * (unit * radii),
                    rotation * (unit / radii),
                    material,
                    color,
                );
            }
        }
        for row in 0..ROWS {
            for col in 0..SIDES {
                let a = base + row * SIDES + col;
                let d = base + row * SIDES + (col + 1) % SIDES;
                let b = a + SIDES;
                let c = d + SIDES;
                if row > 0 {
                    self.indices.extend_from_slice(&[a, b, d]);
                }
                if row + 1 < ROWS {
                    self.indices.extend_from_slice(&[b, c, d]);
                }
            }
        }
    }

    fn taper(&mut self, start: Vec3, end: Vec3, start_radius: f32, end_radius: f32, color: Color) {
        const SIDES: u32 = 8;
        let base = self.vertices.len() as u32;
        let axis = end - start;
        let rotation = Quat::from_rotation_arc(Vec3::Y, axis.normalize());
        let slope = (start_radius - end_radius) / axis.length();
        for (origin, radius) in [(start, start_radius), (end, end_radius)] {
            for col in 0..SIDES {
                let (s, c) = (col as f32 / SIDES as f32 * TAU).sin_cos();
                let radial = rotation * Vec3::new(c, 0.0, s);
                self.vertex(
                    origin + radius * radial,
                    rotation * Vec3::new(c, slope, s),
                    COVE_DRAGON,
                    color,
                );
            }
        }
        for col in 0..SIDES {
            let a = base + col;
            let d = base + (col + 1) % SIDES;
            let b = a + SIDES;
            let c = d + SIDES;
            self.indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }

    fn panel(&mut self, positions: [Vec3; 3], colors: [Color; 3]) {
        let base = self.vertices.len() as u32;
        let geometric = (positions[1] - positions[0]).cross(positions[2] - positions[0]);
        let normal = if geometric.y < 0.0 {
            -geometric
        } else {
            geometric
        };
        for (at, color) in positions.into_iter().zip(colors) {
            self.vertex(at, normal, DRAGON_MEMBRANE, color);
        }
        let order = if geometric.y < 0.0 {
            [0, 2, 1]
        } else {
            [0, 1, 2]
        };
        self.indices.extend(order.map(|i| base + i));
    }

    fn snout(&mut self) {
        // Cross-sections build a flat nasal bridge and a narrowing lip rather
        // than the blunt end of a stretched sphere.
        let sections = [
            (0.25, 0.075, 0.35, 0.245),
            (0.57, 0.065, 0.31, 0.198),
            (0.93, 0.016, 0.221, 0.134),
            (1.15, -0.030, 0.172, 0.100),
            (1.226, -0.054, 0.101, 0.073),
        ];
        let corners = [
            Vec2::new(1.0, 0.02),
            Vec2::new(0.72, 0.82),
            Vec2::new(0.0, 1.0),
            Vec2::new(-0.72, 0.82),
            Vec2::new(-1.0, 0.02),
            Vec2::new(-0.75, -0.64),
            Vec2::new(0.0, -0.73),
            Vec2::new(0.75, -0.64),
        ];
        let base = self.vertices.len() as u32;
        let count = corners.len() as u32;
        for (z, y, width, height) in sections {
            for corner in corners {
                let up = (0.5 - 0.5 * corner.y).clamp(0.0, 1.0);
                self.vertex(
                    Vec3::new(corner.x * width, y + corner.y * height, z),
                    Vec3::new(corner.x, corner.y, 0.21),
                    COVE_DRAGON,
                    color_mix(RIDGE, SCALES, up),
                );
            }
        }
        for row in 0..sections.len() as u32 - 1 {
            for col in 0..count {
                let a = base + row * count + col;
                let b = base + row * count + (col + 1) % count;
                self.indices
                    .extend_from_slice(&[a, b, a + count, b, b + count, a + count]);
            }
        }
        let tip = self.vertices.len() as u32;
        self.vertex(Vec3::new(0.0, -0.054, 1.245), Vec3::Z, COVE_DRAGON, RIDGE);
        for col in 0..count {
            self.indices.extend_from_slice(&[
                tip - count + col,
                tip - count + (col + 1) % count,
                tip,
            ]);
        }
    }
}

fn body_mesh() -> Mesh {
    let mut mesh = Mesh::default();
    mesh.ellipsoid(
        Vec3::ZERO,
        Vec3::new(0.55, 0.50, 1.57),
        Quat::IDENTITY,
        COVE_DRAGON,
        SCALES,
        BELLY,
    );
    mesh.ellipsoid(
        Vec3::new(0.0, 0.22, 0.99),
        Vec3::new(0.36, 0.355, 0.96),
        Quat::from_rotation_x(-0.39),
        COVE_DRAGON,
        RIDGE,
        BELLY,
    );
    mesh.ellipsoid(
        Vec3::new(0.0, 0.433, 1.512),
        Vec3::new(0.272, 0.293, 0.65),
        Quat::from_rotation_x(-0.36),
        COVE_DRAGON,
        RIDGE,
        BELLY,
    );
    for side in [-1.0, 1.0] {
        for z in [-0.79, 0.65] {
            let elbow = Vec3::new(side * 0.43, -0.57, z + 0.05);
            let foot = Vec3::new(side * 0.38, -0.61, z - 0.33);
            mesh.taper(
                Vec3::new(side * 0.33, -0.17, z),
                elbow,
                0.171,
                0.087,
                SCALES,
            );
            mesh.taper(elbow, foot, 0.09, 0.061, RIDGE);
            for offset in [-0.067, 0.0, 0.067] {
                let claw = foot + Vec3::new(offset, -0.022, -0.026);
                mesh.taper(
                    claw,
                    claw + Vec3::new(offset * 0.12, -0.073, -0.16),
                    0.044,
                    0.004,
                    BELLY,
                );
            }
        }
    }
    for (z, y, height) in [
        (-1.22, 0.28, 0.19),
        (-0.79, 0.42, 0.28),
        (-0.36, 0.49, 0.33),
        (0.13, 0.49, 0.27),
        (0.81, 0.53, 0.21),
        (1.26, 0.66, 0.17),
    ] {
        mesh.taper(
            Vec3::new(0.0, y, z),
            Vec3::new(0.0, y + height, z - height * 0.65),
            0.105,
            0.008,
            CREST,
        );
    }
    mesh
}

fn head_mesh() -> Mesh {
    let mut mesh = Mesh::default();
    mesh.ellipsoid(
        Vec3::new(0.0, 0.08, 0.205),
        Vec3::new(0.407, 0.335, 0.49),
        Quat::from_rotation_x(-0.13),
        COVE_DRAGON,
        RIDGE,
        SCALES,
    );
    mesh.snout();
    mesh.ellipsoid(
        Vec3::new(0.0, -0.145, 0.679),
        Vec3::new(0.248, 0.091, 0.503),
        Quat::from_rotation_x(0.04),
        COVE_DRAGON,
        KERATIN,
        BELLY,
    );
    for side in [-1.0, 1.0] {
        let cheek = Vec3::new(side * 0.345, 0.026, 0.18);
        let socket = Vec3::new(side * 0.363, 0.177, 0.345);
        let brow_front = Vec3::new(side * 0.335, 0.225, 0.518);
        let brow_back = Vec3::new(side * 0.367, 0.288, 0.134);
        mesh.ellipsoid(
            socket,
            Vec3::new(0.055, 0.065, 0.125),
            Quat::from_rotation_x(-0.30),
            COVE_DRAGON,
            INK,
            INK,
        );
        mesh.ellipsoid(
            socket + Vec3::new(side * 0.042, -0.004, 0.023),
            Vec3::new(0.019, 0.046, 0.055),
            Quat::IDENTITY,
            COVE_DRAGON,
            [235, 167, 54, 255],
            CREST,
        );
        mesh.ellipsoid(
            socket + Vec3::new(side * 0.058, -0.003, 0.034),
            Vec3::new(0.009, 0.043, 0.015),
            Quat::from_rotation_x(-0.17),
            COVE_DRAGON,
            INK,
            INK,
        );
        mesh.ellipsoid(
            socket + Vec3::new(side * 0.061, 0.024, 0.014),
            Vec3::splat(0.011),
            Quat::IDENTITY,
            COVE_DRAGON,
            BELLY,
            BELLY,
        );
        mesh.taper(brow_back, brow_front, 0.082, 0.046, SCALES);
        mesh.taper(
            brow_front,
            Vec3::new(side * 0.26, 0.189, 0.69),
            0.046,
            0.022,
            RIDGE,
        );
        mesh.taper(
            cheek,
            Vec3::new(side * 0.286, -0.074, 0.55),
            0.102,
            0.043,
            RIDGE,
        );
        mesh.taper(
            Vec3::new(side * 0.254, -0.093, 0.61),
            Vec3::new(side * 0.136, -0.121, 1.15),
            0.032,
            0.009,
            INK,
        );
        let nostril = Vec3::new(side * 0.179, 0.030, 1.06);
        mesh.ellipsoid(
            nostril,
            Vec3::new(0.025, 0.016, 0.038),
            Quat::from_rotation_x(-0.27),
            COVE_DRAGON,
            INK,
            INK,
        );
        let horn = Vec3::new(side * 0.267, 0.258, 0.017);
        let bend = horn + Vec3::new(side * 0.115, 0.26, -0.154);
        let hook = bend + Vec3::new(side * 0.112, 0.155, -0.355);
        mesh.taper(horn, bend, 0.144, 0.110, KERATIN);
        mesh.taper(bend, hook, 0.111, 0.059, BELLY);
        mesh.taper(
            hook,
            hook + Vec3::new(side * 0.098, 0.145, -0.232),
            0.06,
            0.004,
            CREST,
        );
        mesh.taper(
            cheek,
            Vec3::new(side * 0.568, 0.095, -0.31),
            0.091,
            0.005,
            SCALES,
        );
        mesh.taper(
            cheek + Vec3::new(0.0, -0.07, 0.03),
            Vec3::new(side * 0.489, -0.066, -0.248),
            0.067,
            0.005,
            RIDGE,
        );
    }
    mesh
}

fn wing_mesh(side: f32) -> Mesh {
    let mut mesh = Mesh::default();
    let point = |x, y, z| Vec3::new(side * x, y, z);
    let root = Vec3::ZERO;
    let elbow = point(1.11, 0.15, 0.26);
    let wrist = point(2.14, 0.38, 0.72);
    let edge = [
        point(4.77, 0.06, -0.57),
        point(3.76, -0.10, -1.97),
        point(2.75, -0.14, -2.55),
        point(1.46, -0.15, -2.48),
        point(0.11, -0.06, -1.43),
    ];
    mesh.panel([root, elbow, wrist], [MEMBRANE_EDGE, MEMBRANE, CREST]);
    mesh.panel(
        [root, wrist, edge[4]],
        [MEMBRANE_EDGE, MEMBRANE, MEMBRANE_EDGE],
    );
    for (a, b) in edge.iter().copied().zip(edge.iter().copied().skip(1)) {
        let scallop = a.lerp(b, 0.49).lerp(wrist, 0.19);
        let bowed = (a + b + wrist) / 3.0 + Vec3::Y * 0.24;
        mesh.panel([wrist, a, bowed], [KERATIN, MEMBRANE_EDGE, MEMBRANE]);
        mesh.panel(
            [a, scallop, bowed],
            [MEMBRANE_EDGE, MEMBRANE_EDGE, MEMBRANE],
        );
        mesh.panel(
            [scallop, b, bowed],
            [MEMBRANE_EDGE, MEMBRANE_EDGE, MEMBRANE],
        );
        mesh.panel([b, wrist, bowed], [MEMBRANE_EDGE, KERATIN, MEMBRANE]);
    }
    mesh.ellipsoid(
        point(0.17, 0.012, -0.072),
        Vec3::new(0.354, 0.263, 0.268),
        Quat::IDENTITY,
        COVE_DRAGON,
        RIDGE,
        WING_BONE,
    );
    mesh.taper(root, elbow, 0.205, 0.13, WING_BONE);
    mesh.taper(elbow, wrist, 0.13, 0.087, WING_BONE);
    for end in edge.iter().take(4) {
        let knuckle = wrist.lerp(*end, 0.72) + Vec3::Y * 0.043;
        mesh.taper(wrist, knuckle, 0.057, 0.035, WING_BONE);
        mesh.taper(knuckle, *end, 0.035, 0.006, CREST);
    }
    mesh
}

fn tail_mesh() -> Mesh {
    let mut mesh = Mesh::default();
    let end = -Vec3::Z * (TAIL_LINK_LENGTH + 0.10);
    mesh.taper(Vec3::Z * 0.06, end, 0.305, 0.217, SCALES);
    mesh.taper(
        Vec3::new(0.0, 0.26, -0.18),
        Vec3::new(0.0, 0.45, -0.49),
        0.07,
        0.006,
        CREST,
    );
    mesh
}

fn tail_vane_mesh() -> Mesh {
    let mut mesh = Mesh::default();
    let center = Vec3::new(0.0, 0.04, -0.51);
    let tip = Vec3::new(0.0, -0.03, -1.04);
    mesh.taper(Vec3::Z * 0.11, tip, 0.20, 0.022, SCALES);
    for side in [-1.0, 1.0] {
        let outer = Vec3::new(side * 0.48, 0.17, -0.76);
        mesh.panel([Vec3::ZERO, outer, center], [MEMBRANE, CREST, MEMBRANE]);
        mesh.panel([outer, tip, center], [CREST, MEMBRANE_EDGE, MEMBRANE]);
    }
    mesh
}

fn append_instance(
    out: &mut Vec<(usize, DynamicInstance)>,
    slot: usize,
    model: Mat4,
    color: [f32; 4],
) {
    let [model_col0, model_col1, model_col2, model_col3] = model.to_cols_array_2d();
    out.push((
        slot,
        DynamicInstance {
            model_col0,
            model_col1,
            model_col2,
            model_col3,
            color,
            material_id: u32::MAX,
            _pad: [0; 3],
        },
    ));
}

#[cfg(test)]
fn flight_phase(time_s: f32) -> f32 {
    time_s.rem_euclid(FLIGHT_PERIOD) * TAU / FLIGHT_PERIOD
}

#[cfg(test)]
fn flight_route(phase: f32) -> (Vec3, Vec3) {
    let (wind, wind_rate) = (phase * 2.0 - 0.44).sin_cos();
    let pos = SURF_COVE_POS
        + Vec3::new(
            16.0 * phase.sin(),
            7.5 + 1.35 * (phase + 0.25).cos() + 0.22 * wind,
            -11.8 + 5.0 * phase.cos() + 0.30 * wind,
        );
    let tangent = Vec3::new(
        16.0 * phase.cos(),
        -1.35 * (phase + 0.25).sin() + 0.44 * wind_rate,
        -5.0 * phase.sin() + 0.60 * wind_rate,
    );
    (pos, tangent.normalize())
}

const FLIGHT_STEP: f32 = 1.0 / 60.0;
const DEPART: Vec3 = Vec3::new(-9.0, 5.4, -6.0);
const SOAR_TARGETS: [Vec3; 6] = [
    Vec3::new(-0.4, 7.5, -14.0),
    Vec3::new(10.9, 8.1, -15.7),
    Vec3::new(17.0, 7.2, -9.7),
    Vec3::new(8.6, 6.2, -4.7),
    Vec3::new(-3.1, 5.0, -2.5),
    Vec3::new(-10.3, 3.76, 0.9),
];

#[derive(Clone, Copy)]
struct DragonProfile {
    perch: Vec2,
    route_scale: Vec2,
    route_offset: Vec2,
    climb_offset: f32,
    perch_ticks: u16,
    wing_rate: f32,
    starting_wing_phase: f32,
    size: f32,
    body_tint: Vec3,
    wing_tint: Vec3,
}

impl DragonProfile {
    fn waypoint(self, point: Vec3) -> Vec3 {
        let planar = Vec2::new(point.x, point.z) * self.route_scale + self.route_offset;
        Vec3::new(planar.x, point.y + self.climb_offset, planar.y)
    }
}

// Scale and tints are instance attributes. Every flight uses the same six
// opaque mesh slots, so the renderer batches by prop without copying geometry.
const DRAGONS: [DragonProfile; 3] = [
    DragonProfile {
        perch: Vec2::new(-15.4, 4.86),
        route_scale: Vec2::ONE,
        route_offset: Vec2::ZERO,
        climb_offset: 0.0,
        perch_ticks: 67,
        wing_rate: 1.0,
        starting_wing_phase: 0.0,
        size: 1.0,
        body_tint: Vec3::ONE,
        wing_tint: Vec3::ONE,
    },
    DragonProfile {
        perch: Vec2::new(-4.87, 3.95),
        route_scale: Vec2::new(0.73, 0.70),
        route_offset: Vec2::new(3.8, -2.7),
        climb_offset: 2.3,
        perch_ticks: 102,
        wing_rate: 1.31,
        starting_wing_phase: 1.18,
        size: 0.70,
        body_tint: Vec3::new(0.67, 1.25, 0.51),
        wing_tint: Vec3::new(0.86, 1.45, 0.54),
    },
    DragonProfile {
        perch: Vec2::new(-21.5, 3.8),
        route_scale: Vec2::new(0.93, 0.78),
        route_offset: Vec2::new(-1.4, -15.4),
        climb_offset: 6.4,
        perch_ticks: 163,
        wing_rate: 0.89,
        starting_wing_phase: 3.10,
        size: 0.87,
        body_tint: Vec3::new(2.17, 0.76, 0.64),
        wing_tint: Vec3::new(0.72, 0.57, 2.75),
    },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FlightPhase {
    Perched,
    Takeoff,
    Soaring,
    Landing,
}

impl FlightPhase {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Perched => "Perched",
            Self::Takeoff => "Taking off",
            Self::Soaring => "Soaring",
            Self::Landing => "Landing",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Flight {
    profile: usize,
    perch: Vec3,
    local: Vec3,
    velocity: Vec3,
    yaw: f32,
    pitch: f32,
    bank: f32,
    effort: f32,
    wing_spread: f32,
    wing_phase: f32,
    air: f32,
    tick: u32,
    phase_ticks: u16,
    phase: FlightPhase,
    next_goal: usize,
}

#[derive(Clone, Copy)]
struct FlightPose {
    world: Vec3,
    yaw: f32,
    pitch: f32,
    bank: f32,
    effort: f32,
    wing_spread: f32,
    wing_phase: f32,
    tail_phase: f32,
    air: f32,
}

impl Flight {
    fn new(profile: usize) -> Self {
        let settings = DRAGONS[profile];
        let ground = terrain_height(settings.perch.x, settings.perch.y);
        let perch = Vec3::new(
            settings.perch.x,
            ground + (0.756 * settings.size) + 0.075,
            settings.perch.y,
        );
        let departure = settings.waypoint(DEPART) - perch;
        let yaw = departure.x.atan2(departure.z);
        let (pitch, bank) = perch_attitude(perch, yaw);
        Self {
            profile,
            perch,
            local: perch,
            velocity: Vec3::ZERO,
            yaw,
            pitch,
            bank,
            effort: 0.0,
            wing_spread: 0.0,
            wing_phase: settings.starting_wing_phase,
            air: 0.0,
            tick: 0,
            phase_ticks: 0,
            phase: FlightPhase::Perched,
            next_goal: 0,
        }
    }

    fn transition(&mut self, phase: FlightPhase) {
        self.phase = phase;
        self.phase_ticks = 0;
    }

    fn step(&mut self, wind_mps: Vec3) {
        let settings = DRAGONS[self.profile];
        let perch = self.perch;
        let departure = settings.waypoint(DEPART);
        self.tick = self.tick.wrapping_add(1);
        self.phase_ticks = self.phase_ticks.saturating_add(1);
        let t = self.tick as f32 * FLIGHT_STEP;
        let ambient = if wind_mps.is_finite() {
            wind_mps.clamp(Vec3::splat(-10.0), Vec3::splat(10.0))
        } else {
            Vec3::ZERO
        };
        let gust = (t * 1.43 + self.local.x * 0.04 + settings.starting_wing_phase).sin();
        let ridge = Vec2::new(self.local.x + 5.8, self.local.z + 12.7);
        let thermal = (1.0 - ridge.length_squared() / 143.0).clamp(0.0, 1.0);
        let wind = Vec3::new(
            (ambient.x + gust * 1.1).clamp(-12.0, 12.0),
            (0.25 * ambient.y + 1.6 * thermal + gust * 0.29).clamp(-2.1, 3.8),
            (ambient.z + (t * 0.74).cos() * 0.53).clamp(-12.0, 12.0),
        );
        self.air = (gust * 0.48 + wind.y * 0.20).clamp(-1.0, 1.0);

        if self.phase == FlightPhase::Perched {
            let wanted = (departure.x - perch.x).atan2(departure.z - perch.z);
            self.update_heading(wanted);
            let (pitch, bank) = perch_attitude(perch, self.yaw);
            self.pitch += (pitch - self.pitch) * 0.23;
            self.bank += (bank - self.bank) * 0.34;
            self.animate_wings(0.0, 0.0);
            if self.phase_ticks >= settings.perch_ticks {
                self.next_goal = 0;
                self.transition(FlightPhase::Takeoff);
            }
            return;
        }

        let target = match self.phase {
            FlightPhase::Perched | FlightPhase::Landing => perch,
            FlightPhase::Takeoff => departure,
            FlightPhase::Soaring => settings.waypoint(SOAR_TARGETS[self.next_goal]),
        };
        let offset = target - self.local;
        let ground_offset = Vec2::new(offset.x, offset.z);
        let range = ground_offset.length();
        let landing = self.phase == FlightPhase::Landing;
        let takeoff = self.phase == FlightPhase::Takeoff;
        let speed = if landing {
            (range * 1.38).min(6.3)
        } else if takeoff {
            (range * 1.58 + 1.4).min(8.4)
        } else {
            (range * 1.52 + 2.2).min(10.9)
        };
        let target_ground = ground_offset.normalize_or_zero() * speed;
        let air_velocity = self.velocity - wind;
        let air_horizontal = Vec2::new(air_velocity.x, air_velocity.z);
        let ground_velocity = Vec2::new(self.velocity.x, self.velocity.z);
        let airspeed_sq = air_horizontal.length_squared();
        let horizontal_drag = air_horizontal * (0.021 * airspeed_sq.sqrt());
        let planar_control =
            ((target_ground - ground_velocity) * 2.68 - horizontal_drag).clamp_length_max(15.0);
        self.velocity.x += planar_control.x * FLIGHT_STEP;
        self.velocity.z += planar_control.y * FLIGHT_STEP;

        let heading = target_ground - Vec2::new(wind.x, wind.z) * 0.14;
        if heading.length_squared() > 0.20 {
            self.update_heading(heading.x.atan2(heading.y));
        }
        // Match the qualitative lift/drag curve in Foreplay's wingsuit. An
        // original controller commands bank and climb from the current air
        // velocity, following the observations in Reddy et al. (Nature 2018).
        let arrival_y = if landing {
            perch.y
                + (range * (0.29 + settings.climb_offset * 0.027))
                    .min(2.0 + 0.74 * settings.climb_offset)
        } else {
            target.y
        };
        let climb = ((arrival_y - self.local.y) * 1.80).clamp(-2.3, 3.1);
        let angle_of_attack = (0.15 + 0.07 * (climb - self.velocity.y)).clamp(-0.10, 0.36);
        let lift_coefficient = (3.4 * angle_of_attack).clamp(0.0, 1.18);
        let lift =
            (0.5 * 1.225 * airspeed_sq * 0.18 * lift_coefficient * self.bank.cos()).min(15.0);
        let flap = ((9.81 - lift + 5.6 * (climb - self.velocity.y)) / 20.0).clamp(0.0, 1.0);
        let pulse = 0.94 + 0.06 * self.wing_phase.sin();
        let vertical_drag = (wind.y - self.velocity.y) * 1.52;
        self.velocity.y += (lift + 20.0 * flap * pulse + vertical_drag - 9.81) * FLIGHT_STEP;
        self.local += self.velocity * FLIGHT_STEP;

        let mut flight_pitch = (-self.velocity.y)
            .atan2(ground_velocity.length().max(2.8))
            .clamp(-0.38, 0.38);
        if landing {
            let (ground_pitch, ground_bank) = perch_attitude(perch, self.yaw);
            let touchdown = (1.0 - (self.local.y - perch.y) / 0.88).clamp(0.0, 1.0);
            flight_pitch += (ground_pitch - flight_pitch) * touchdown;
            self.bank += (ground_bank - self.bank) * touchdown * 0.18;
        }
        self.pitch += (flight_pitch - self.pitch) * (5.8 * FLIGHT_STEP);
        let spread = if landing {
            (0.48 + 0.10 * range).min(1.0)
        } else {
            1.0
        };
        self.animate_wings(flap, spread);

        if landing && range < 0.23 && self.local.y < perch.y + 0.16 && self.velocity.length() < 1.55
        {
            self.local = perch;
            self.velocity = Vec3::ZERO;
            self.transition(FlightPhase::Perched);
        } else if takeoff && range < 2.55 && self.local.y > departure.y - 0.8 {
            self.transition(FlightPhase::Soaring);
        } else if self.phase == FlightPhase::Soaring && range < 2.80 {
            if self.next_goal + 1 == SOAR_TARGETS.len() {
                self.transition(FlightPhase::Landing);
            } else {
                self.next_goal += 1;
            }
        }
    }

    fn update_heading(&mut self, wanted_yaw: f32) {
        let turn = (wanted_yaw - self.yaw + PI).rem_euclid(TAU) - PI;
        self.yaw += (turn * 4.3).clamp(-3.2, 3.2) * FLIGHT_STEP;
        self.yaw = (self.yaw + PI).rem_euclid(TAU) - PI;
        let banking = (0.56 * turn).clamp(-0.48, 0.48);
        self.bank += (banking - self.bank) * (7.0 * FLIGHT_STEP);
    }

    fn animate_wings(&mut self, flap: f32, spread: f32) {
        self.effort += (flap - self.effort) * (8.0 * FLIGHT_STEP);
        self.wing_spread += (spread - self.wing_spread) * (9.0 * FLIGHT_STEP);
        self.wing_phase = (self.wing_phase
            + TAU * (0.38 + 0.85 * self.effort) * DRAGONS[self.profile].wing_rate * FLIGHT_STEP)
            .rem_euclid(TAU);
    }

    fn pose(&self) -> FlightPose {
        FlightPose {
            world: SURF_COVE_POS + self.local,
            yaw: self.yaw,
            pitch: self.pitch,
            bank: self.bank,
            effort: self.effort,
            wing_spread: self.wing_spread,
            wing_phase: self.wing_phase,
            tail_phase: self.tick as f32 * FLIGHT_STEP * 2.8
                + DRAGONS[self.profile].starting_wing_phase,
            air: self.air,
        }
    }
}

fn perch_attitude(perch: Vec3, yaw: f32) -> (f32, f32) {
    let (s, c) = yaw.sin_cos();
    let forward = Vec2::new(s, c);
    let right = Vec2::new(c, -s);
    let average_slope = |direction: Vec2| {
        let d = direction * 0.55;
        let ahead = terrain_height(perch.x + d.x, perch.z + d.y);
        let behind = terrain_height(perch.x - d.x, perch.z - d.y);
        ((ahead - behind) / 1.10).atan().clamp(-0.32, 0.32)
    };
    (-average_slope(forward), average_slope(right))
}

pub(super) struct ShoreDragon {
    meshes: [Mesh; 6],
    flights: [Flight; DRAGONS.len()],
}

impl ShoreDragon {
    pub(super) fn new() -> Self {
        Self {
            meshes: [
                body_mesh(),
                head_mesh(),
                tail_mesh(),
                wing_mesh(1.0),
                wing_mesh(-1.0),
                tail_vane_mesh(),
            ],
            flights: std::array::from_fn(Flight::new),
        }
    }

    pub(super) fn step(&mut self, wind_mps: Vec3) {
        for flight in &mut self.flights {
            flight.step(wind_mps);
        }
    }

    pub(super) fn phase(&self) -> FlightPhase {
        self.flights[0].phase
    }

    pub(super) fn live_instances(&self) -> Vec<(usize, DynamicInstance)> {
        let mut instances = Vec::with_capacity(DRAGONS.len() * (5 + TAIL_LINK_COUNT));
        for flight in &self.flights {
            self.append_pose(&mut instances, flight.pose(), DRAGONS[flight.profile]);
        }
        instances
    }

    /// Lead position and normalized downstroke strength for coastal effects.
    pub(super) fn downwash(&self) -> Option<(Vec3, f32)> {
        let lead = &self.flights[0];
        if lead.phase == FlightPhase::Perched
            || !lead.local.is_finite()
            || lead.local.z >= -0.9
            || !(0.0..10.0).contains(&lead.local.y)
        {
            return None;
        }
        let height_falloff = 1.0 - (lead.local.y / 10.0).powi(2);
        let shore_falloff = ((-0.9 - lead.local.z) / 1.6).min(1.0);
        let downstroke = (0.5 - 0.5 * lead.wing_phase.cos()).powi(2);
        let strength = (lead.effort * height_falloff * shore_falloff * downstroke).clamp(0.0, 1.0);
        (strength > 0.012).then_some((SURF_COVE_POS + lead.local, strength))
    }

    pub(super) fn live_camera(&self) -> CameraFrame {
        let lead = self.flights[0].local;
        let eye = Vec3::new(0.50 * lead.x + 4.1, 5.15, 10.5);
        let mut left = f32::INFINITY;
        let mut right = f32::NEG_INFINITY;
        for flight in &self.flights {
            let to_body = Vec2::new(flight.local.x - eye.x, eye.z - flight.local.z);
            let profile = DRAGONS[flight.profile];
            let projected_span = (2.75 + flight.wing_spread * 2.55) * profile.size;
            let margin = (projected_span / to_body.length()).min(0.78).asin();
            let angle = to_body.x.atan2(to_body.y);
            left = left.min(angle - margin);
            right = right.max(angle + margin);
        }
        let spread = ((right - left) * 0.5 + 0.08).min(1.20);
        let fov = (2.0 * (spread.tan() / (16.0 / 9.0)).atan().to_degrees()).clamp(56.0, 72.0);
        let half_width = ((fov.to_radians() * 0.5).tan() * (16.0 / 9.0)).atan() - 0.056;
        let focus = (lead.x - eye.x).atan2(eye.z - lead.z);
        let yaw = if right - left > 2.0 * half_width {
            0.5 * (left + right)
        } else {
            focus.clamp(right - half_width, left + half_width)
        };
        let distance = Vec2::new(lead.x - eye.x, lead.z - eye.z).length();
        let (sin, cos) = yaw.sin_cos();
        let target = Vec3::new(
            eye.x + distance * sin,
            lead.y - 1.00,
            eye.z - distance * cos,
        );
        CameraFrame {
            eye: SURF_COVE_POS + eye,
            target: SURF_COVE_POS + target,
            fov_deg: fov,
            ..Self::camera_at(SURF_COVE_POS + lead)
        }
    }

    pub(super) fn upload(&self, renderer: &mut IslandRenderer) {
        for (slot, mesh) in self.meshes.iter().enumerate() {
            renderer.upload_prop_mesh(slot, &mesh.vertices, &mesh.indices);
        }
    }

    #[cfg(test)]
    pub(super) fn instances(&self, time_s: f32) -> Vec<(usize, DynamicInstance)> {
        let phase = flight_phase(time_s);
        let air = (2.0 * phase - 0.44).sin();
        let (pos, direction) = flight_route(phase);
        let yaw = direction.x.atan2(direction.z);
        let mut instances = Vec::with_capacity(5 + TAIL_LINK_COUNT);
        self.append_pose(
            &mut instances,
            FlightPose {
                world: pos,
                yaw,
                pitch: -direction.y.asin(),
                bank: 0.29 * phase.sin().abs() + 0.075 * air - 0.12,
                effort: 0.5 + 0.5 * (phase + 0.38).sin(),
                wing_spread: 1.0,
                wing_phase: phase * 11.0,
                tail_phase: phase,
                air,
            },
            DRAGONS[0],
        );
        instances
    }

    fn append_pose(
        &self,
        out: &mut Vec<(usize, DynamicInstance)>,
        pose: FlightPose,
        settings: DragonProfile,
    ) {
        let attitude = Quat::from_rotation_y(pose.yaw)
            * Quat::from_rotation_x(pose.pitch)
            * Quat::from_rotation_z(pose.bank);
        let body =
            Mat4::from_scale_rotation_translation(Vec3::splat(settings.size), attitude, pose.world);
        let body_color = (Vec3::new(0.96, 1.08 + 0.04 * pose.air, 1.13) * settings.body_tint)
            .extend(1.0)
            .to_array();
        let wing_color = (Vec3::new(1.09, 1.07, 0.98) * settings.wing_tint)
            .extend(1.0)
            .to_array();
        let wing_flap = (0.10 + 0.54 * pose.effort) * pose.wing_phase.sin();

        append_instance(out, 0, body, body_color);
        append_instance(
            out,
            1,
            body * Mat4::from_rotation_translation(
                Quat::from_rotation_y(0.13 * (pose.tail_phase + 0.7).cos())
                    * Quat::from_rotation_x(0.08 * pose.air),
                Vec3::new(0.0, 0.585, 1.827),
            ),
            body_color,
        );

        for (slot, side) in [(3, 1.0), (4, -1.0)] {
            let pulse = 0.11 * (pose.wing_phase - 0.46 * side).cos();
            let folded = 1.0 - pose.wing_spread;
            let roll = (0.18 + wing_flap + pulse) * pose.wing_spread + 0.42 * folded;
            let near_ground = ((3.8 - (pose.world.y - SURF_COVE_POS.y)) / 1.85).clamp(0.0, 1.0);
            let roll = roll + near_ground * (0.24 + pose.bank.abs() - roll).max(0.0);
            let sweep = (0.11 * pose.air - 0.04) * pose.wing_spread + 1.28 * folded;
            let hinge = Quat::from_rotation_x(0.54 * folded)
                * Quat::from_rotation_z(side * roll)
                * Quat::from_rotation_y(side * sweep);
            let model =
                body * Mat4::from_rotation_translation(hinge, Vec3::new(side * 0.48, 0.20, 0.56));
            append_instance(out, slot, model, wing_color);
        }

        let mut joint = Vec3::new(0.0, -0.036, -1.41);
        let mut last = Quat::IDENTITY;
        let near_ground = ((3.2 - (pose.world.y - SURF_COVE_POS.y)) / 1.9).clamp(0.0, 1.0);
        for link in 0..TAIL_LINK_COUNT {
            let lag = link as f32 * 0.47;
            let scale = 0.81_f32.powi(link as i32);
            let swing = 0.12 + 0.33 * pose.wing_spread;
            let tail_lift = 0.11
                + 0.72 * (-pose.pitch).max(0.0)
                + 0.17 * (1.0 - pose.wing_spread)
                + 0.18 * near_ground;
            last = Quat::from_rotation_y(swing * (2.0 * pose.tail_phase - lag).sin())
                * Quat::from_rotation_x(
                    tail_lift
                        + (0.05 + 0.16 * pose.wing_spread) * (pose.tail_phase * 5.0 - lag).sin(),
                );
            let model =
                body * Mat4::from_scale_rotation_translation(Vec3::splat(scale), last, joint);
            append_instance(out, 2, model, body_color);
            joint += last * (-Vec3::Z * (scale * TAIL_LINK_LENGTH));
        }
        let model = body * Mat4::from_scale_rotation_translation(Vec3::splat(0.5), last, joint);
        append_instance(out, 5, model, body_color);
    }

    #[cfg(test)]
    pub(super) fn camera(&self, time_s: f32) -> CameraFrame {
        let (pos, _) = flight_route(flight_phase(time_s));
        Self::camera_at(pos)
    }

    fn camera_at(pos: Vec3) -> CameraFrame {
        let local_x = pos.x - SURF_COVE_POS.x;
        CameraFrame {
            eye: SURF_COVE_POS + Vec3::new(0.55 * local_x + 4.9, 4.5, 7.1),
            target: pos - Vec3::Y * 1.9,
            up: Vec3::Y,
            fov_deg: 48.0,
            near: 0.08,
            far: 1180.0,
            underwater: false,
            inside_tunnel: false,
            inside_bunker: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flank_camera_frames_the_flock_without_occupying_a_camp() {
        use super::super::shore_camps::CAMP_ANCHORS;

        let mut group = ShoreDragon::new();
        assert!(group.flights.iter().all(|flight| {
            let berth = Vec2::new(flight.perch.x, flight.perch.z);
            CAMP_ANCHORS
                .iter()
                .all(|camp| berth.distance(camp.local) > 3.75)
        }));
        // The dedicated three-dragon capture uses this tick in the clear
        // coastal portion, before the weather reaches the cove.
        for _ in 0..434 {
            group.step(Vec3::new(0.70, 0.0, 0.0));
        }
        let camera = group.live_camera();
        let forward = (camera.target - camera.eye).normalize();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let ty = (camera.fov_deg.to_radians() * 0.5).tan();
        let tx = ty * 16.0 / 9.0;
        for (slot, part) in group.live_instances() {
            let transform = Mat4::from_cols_array_2d(&[
                part.model_col0,
                part.model_col1,
                part.model_col2,
                part.model_col3,
            ]);
            for vertex in &group.meshes[slot].vertices {
                let relative =
                    transform.transform_point3(Vec3::from_array(vertex.position)) - camera.eye;
                let depth = relative.dot(forward);
                assert!(depth > 0.0);
                let x = relative.dot(right).abs() / (tx * depth);
                let y = relative.dot(up).abs() / (ty * depth);
                assert!(x <= 0.98 && y <= 0.98, "slot {slot}, x={x}, y={y}");
            }
        }
    }

    #[test]
    fn downwash_only_tracks_the_leads_low_offshore_downstroke() {
        let mut group = ShoreDragon::new();
        assert_eq!(group.downwash(), None);
        let lead = &mut group.flights[0];
        lead.phase = FlightPhase::Soaring;
        lead.local = Vec3::new(2.0, 4.0, -5.0);
        lead.wing_phase = PI;
        lead.effort = 0.8;
        let (world, strength) = group.downwash().expect("strong offshore downstroke");
        assert_eq!(world, SURF_COVE_POS + Vec3::new(2.0, 4.0, -5.0));
        assert!((0.65..0.70).contains(&strength));
        group.flights[0].wing_phase = 0.0;
        assert_eq!(group.downwash(), None);
        group.flights[0].wing_phase = PI;
        group.flights[0].local.z = 3.1;
        assert_eq!(group.downwash(), None);
        group.flights[0].local = Vec3::new(2.0, 11.0, -5.0);
        assert_eq!(group.downwash(), None);
    }

    #[test]
    fn weather_moves_the_dragon_and_the_same_wind_replays_exactly() {
        let mut calm = Flight::new(0);
        let mut coast = Flight::new(0);
        let mut replay = Flight::new(0);
        let mut phases = Vec::new();
        let mut biggest_shift = 0.0_f32;
        let dragon = ShoreDragon::new();
        for tick in 0..2400 {
            let crosswind = Vec3::new(4.0 + (tick as f32 * 0.012).sin() * 1.4, 0.3, -1.1);
            calm.step(Vec3::ZERO);
            coast.step(crosswind);
            replay.step(crosswind);
            assert_eq!(coast, replay);
            assert!(coast.local.is_finite());
            assert!(coast.local.x.abs() < 24.0 && coast.local.z > -24.0);
            biggest_shift = biggest_shift.max(coast.local.distance(calm.local));
            if phases.last() != Some(&coast.phase) {
                phases.push(coast.phase);
            }

            if tick % 5 == 0 {
                let mut instances = Vec::new();
                dragon.append_pose(&mut instances, coast.pose(), DRAGONS[0]);
                for (slot, part) in instances {
                    let transform = Mat4::from_cols_array_2d(&[
                        part.model_col0,
                        part.model_col1,
                        part.model_col2,
                        part.model_col3,
                    ]);
                    for vertex in &dragon.meshes[slot].vertices {
                        let p = transform.transform_point3(Vec3::from_array(vertex.position))
                            - SURF_COVE_POS;
                        let shore_height = terrain_height(p.x, p.z).max(0.0);
                        assert!(
                            p.y > shore_height - 0.12,
                            "{:?} tick {tick}, part {slot}, p={p:?}",
                            coast.phase
                        );
                    }
                }
                assert!(dragon.live_camera().eye.is_finite());
            }
        }
        assert!(biggest_shift > 0.12, "coastal wind must affect the path");
        assert_eq!(
            phases.get(..5),
            Some(
                &[
                    FlightPhase::Perched,
                    FlightPhase::Takeoff,
                    FlightPhase::Soaring,
                    FlightPhase::Landing,
                    FlightPhase::Perched,
                ][..]
            ),
            "actual phases {phases:?}, final {coast:?}"
        );
    }

    #[test]
    fn three_dragons_share_meshes_but_use_separate_flight_lanes_and_finishes() {
        let mut group = ShoreDragon::new();
        let mut replay = ShoreDragon::new();
        let mut complete_circuit = [false; DRAGONS.len()];
        for tick in 0..2700 {
            let wind = Vec3::new(3.5 + (tick as f32 * 0.018).sin(), 0.2, -1.0);
            let before = group.flights;
            group.step(wind);
            replay.step(wind);
            assert_eq!(group.flights, replay.flights);
            for (i, flight) in group.flights.iter().enumerate() {
                complete_circuit[i] |=
                    before[i].phase == FlightPhase::Landing && flight.phase == FlightPhase::Perched;
                for other in &group.flights[i + 1..] {
                    let gap = flight.local.distance(other.local);
                    let opposing = flight.velocity.dot(other.velocity) < -3.0;
                    assert!(
                        gap > if opposing { 4.2 } else { 2.4 },
                        "tick {tick}, lane {} {:?} at {:?} and lane {} {:?} at {:?}, gap={gap}, opposing={opposing}",
                        flight.profile,
                        flight.phase,
                        flight.local,
                        other.profile,
                        other.phase,
                        other.local,
                    );
                }
            }
            if tick == 84 {
                assert_eq!(group.flights[0].phase, FlightPhase::Takeoff);
                assert_eq!(group.flights[1].phase, FlightPhase::Perched);
                assert_eq!(group.flights[2].phase, FlightPhase::Perched);
            }
            if tick % 15 != 0 {
                continue;
            }
            let instances = group.live_instances();
            assert_eq!(instances.len(), DRAGONS.len() * (5 + TAIL_LINK_COUNT));
            let bodies: Vec<_> = instances.iter().filter(|(slot, _)| *slot == 0).collect();
            assert_eq!(bodies.len(), DRAGONS.len());
            for (i, (_, body)) in bodies.iter().enumerate() {
                let scale = Vec3::from_slice(&body.model_col0[..3]).length();
                assert!((scale - DRAGONS[i].size).abs() < 1e-4);
                assert!(
                    bodies[i + 1..]
                        .iter()
                        .all(|(_, other)| other.color != body.color)
                );
            }
            for (slot, part) in instances {
                let transform = Mat4::from_cols_array_2d(&[
                    part.model_col0,
                    part.model_col1,
                    part.model_col2,
                    part.model_col3,
                ]);
                assert!(transform.is_finite());
                for vertex in &group.meshes[slot].vertices {
                    let p = transform.transform_point3(Vec3::from_array(vertex.position))
                        - SURF_COVE_POS;
                    assert!(
                        p.y > terrain_height(p.x, p.z).max(0.0) - 0.13,
                        "tick {tick}, slot {slot}, p={p:?}"
                    );
                }
            }
        }
        assert_eq!(complete_circuit, [true; DRAGONS.len()]);
    }

    #[test]
    fn meshes_and_instances_remain_valid_through_one_flight() {
        let dragon = ShoreDragon::new();
        for mesh in &dragon.meshes {
            assert!(!mesh.vertices.is_empty() && !mesh.indices.is_empty());
            assert!(mesh.indices.len().is_multiple_of(3));
            assert!(
                mesh.indices
                    .iter()
                    .all(|&index| index < mesh.vertices.len() as u32)
            );
            assert!(mesh.vertices.iter().all(|v| {
                Vec3::from_array(v.position).is_finite()
                    && Vec3::from_array(v.normal).is_normalized()
            }));
        }
        for step in 0..260 {
            let time = step as f32 * FLIGHT_PERIOD / 260.0;
            let instances = dragon.instances(time);
            assert_eq!(instances.len(), 5 + TAIL_LINK_COUNT);
            for (slot, part) in instances {
                let transform = Mat4::from_cols_array_2d(&[
                    part.model_col0,
                    part.model_col1,
                    part.model_col2,
                    part.model_col3,
                ]);
                assert!(transform.is_finite());
                assert!(
                    dragon.meshes[slot].vertices.iter().all(|v| {
                        transform.transform_point3(Vec3::from_array(v.position)).y > 1.5
                    })
                );
            }
            let camera = dragon.camera(time);
            assert!(camera.eye.is_finite() && camera.target.is_finite());
        }
        let first = dragon.instances(0.0);
        let wrapped = dragon.instances(FLIGHT_PERIOD);
        for ((slot_a, a), (slot_b, b)) in first.into_iter().zip(wrapped) {
            assert_eq!(slot_a, slot_b);
            assert_eq!(
                [a.model_col0, a.model_col1, a.model_col2, a.model_col3],
                [b.model_col0, b.model_col1, b.model_col2, b.model_col3]
            );
        }
    }
}
