// SPDX-License-Identifier: MPL-2.0

use super::super::traversal::{House, Solid};
use super::geometry::{Color, Mesh, rgb};
use bevy_math::Vec3;
use foreplay_flora::rng::Rng;
use std::f32::consts::{PI, TAU};

const WOOD: Color = rgb(0.32, 0.153, 0.067);
const CUT_WOOD: Color = rgb(0.48, 0.247, 0.110);
const FRAME: Color = rgb(0.166, 0.069, 0.029);
const IRON: Color = rgb(0.073, 0.088, 0.072);
const GOLD: Color = rgb(1.73, 0.79, 0.22);

struct Room<'a> {
    mesh: &'a mut Mesh,
    solids: &'a mut Vec<Solid>,
    center: Vec3,
}

impl Room<'_> {
    fn block(&mut self, local: Vec3, half: Vec3, color: Color) {
        self.mesh.cuboid(self.center + local, half, color);
    }

    fn obstruct(&mut self, local: Vec3, half: Vec3) {
        let center = self.center + local;
        self.solids.push(Solid {
            min: center - half,
            max: center + half,
        });
    }

    fn solid(&mut self, local: Vec3, half: Vec3, color: Color) {
        self.block(local, half, color);
        self.obstruct(local, half);
    }

    fn beam(&mut self, from: Vec3, to: Vec3, width: f32, color: Color) {
        self.mesh
            .beam(self.center + from, self.center + to, width, color);
    }

    fn bark(&mut self, a: Vec3, b: Vec3, radius: f32, material: u32) {
        let start = self.mesh.0.len();
        self.mesh.tube(
            &[
                self.center + a,
                self.center + a.lerp(b, 0.48) + Vec3::X * (radius * 0.20),
                self.center + b,
            ],
            7,
            |row, angle| {
                let r = radius * (1.04 - row as f32 * 0.046) * (1.0 + 0.035 * (angle * 4.0).sin());
                (r, WOOD * (0.78 + 0.10 * (angle * 3.0).cos()))
            },
        );
        self.mesh.set_material(start, material);
    }

    fn lantern(&mut self, local: Vec3) {
        let at = self.center + local;
        let corners: [Vec3; 6] = std::array::from_fn(|i| {
            let angle = i as f32 / 6.0 * TAU;
            Vec3::new(angle.cos(), 0.0, angle.sin())
        });
        let bands = [(0.00, 0.07), (0.09, 0.16), (0.32, 0.16), (0.41, 0.085)];
        let points: Vec<Vec3> = bands.iter().map(|row| at + Vec3::Y * row.0).collect();
        self.mesh.tube(&points, 6, |row, _| (bands[row].1, GOLD));
        for axis in corners {
            let low = at + axis * 0.163 + Vec3::Y * 0.08;
            let high = low + Vec3::Y * 0.25;
            self.mesh.link(low, high, 0.017, IRON, 4);
            self.mesh.link(low, at + Vec3::Y * 0.025, 0.017, IRON, 4);
            self.mesh.link(high, at + Vec3::Y * 0.40, 0.017, IRON, 4);
        }
        self.mesh
            .link(at + Vec3::Y * 0.39, at + Vec3::Y * 0.57, 0.024, IRON, 5);
    }
}

/// One support deck, common house envelope, two distinct room programs. Visible
/// blocking solids use the same span dimensions as collision.
pub(super) fn build(mesh: &mut Mesh, solids: &mut Vec<Solid>, house: &House, id: usize) {
    let mut room = Room {
        mesh,
        solids,
        center: house.center,
    };
    let (w, d, h) = (house.half_width, house.half_depth, house.wall_height);
    let front = house.door_side;
    let door = house.door_half_width;
    let mut rng = Rng::new(0x454c_4445_5257_4f4f + id as u64);
    let wall = if id == 0 {
        rgb(0.33, 0.224, 0.145)
    } else {
        rgb(0.36, 0.261, 0.171)
    };
    let roof_color = if id == 0 {
        rgb(0.156, 0.192, 0.081)
    } else {
        rgb(0.192, 0.229, 0.098)
    };
    floor(&mut room, w, d, &mut rng);
    bowed_walls(&mut room, w, d, h, front, door, wall, &mut rng);
    let stove = Vec3::new(2.64 * front, 0.0, -2.70);
    roof(&mut room, w, d, h, roof_color, stove);
    porch(&mut room, d, h, front, id);
    furnish(&mut room, front, id, &mut rng);
    joinery(&mut room, w, d, h, front, id, &mut rng);
    hearth(&mut room, stove, h, front, &mut rng);
}

fn joinery(room: &mut Room<'_>, w: f32, d: f32, h: f32, front: f32, id: usize, rng: &mut Rng) {
    for side in [-1.0_f32, 1.0] {
        let x = side * 1.89;
        let z = front * (d * (1.0 - (x / w).powi(2)).sqrt() - 0.17);
        let tangent = Vec3::new(0.89, 0.0, -0.46 * side * front).normalize();
        let normal = tangent.cross(Vec3::Y) * front;
        let at = room.center + Vec3::new(x, 1.98, z);
        room.mesh
            .oriented_box(at, [tangent * 0.34, Vec3::Y * 0.47, normal * 0.032], FRAME);
        let paper = at - normal * 0.038;
        room.mesh.oriented_box(
            paper,
            [tangent * 0.284, Vec3::Y * 0.396, normal * 0.017],
            rgb(0.61, 0.53, 0.35),
        );
        for tier in 0..5 {
            let width = 0.211 - tier as f32 * 0.037;
            let p = paper - normal * 0.019 + Vec3::Y * (-0.17 + tier as f32 * 0.088);
            let peak = p + Vec3::Y * 0.143;
            room.mesh.tri(
                p + tangent * width * front,
                p - tangent * width * front,
                peak,
                rgb(0.08, 0.125, 0.045) * rng.range(0.78, 1.24),
            );
        }
    }
    for z in [-d * 0.52, 0.0, d * 0.51] {
        let y = h - 0.22;
        let across = (w - 0.08) * (1.0 - (z / d).powi(2)).sqrt();
        room.block(
            Vec3::new(0.0, y, z),
            Vec3::new(across, 0.085, 0.105),
            FRAME * (0.88 + id as f32 * 0.12),
        );
        for side in [-1.0, 1.0] {
            room.beam(
                Vec3::new(side * (across - 0.13), y - 0.51, z),
                Vec3::new(side * (across - 0.78), y, z),
                0.064,
                FRAME,
            );
        }
    }
}

fn hearth(room: &mut Room<'_>, stove: Vec3, top: f32, door_side: f32, rng: &mut Rng) {
    let stone = rgb(0.22, 0.20, 0.158);
    room.block(stove + Vec3::Y * 0.043, Vec3::new(0.72, 0.043, 0.70), stone);
    room.solid(stove + Vec3::Y * 0.50, Vec3::new(0.51, 0.40, 0.43), IRON);
    room.block(
        stove + Vec3::Y * 0.93,
        Vec3::new(0.57, 0.064, 0.47),
        IRON * 1.2,
    );
    for side in [-1.0, 1.0] {
        for z in [-0.31, 0.31] {
            room.block(
                stove + Vec3::new(side * 0.39, 0.14, z),
                Vec3::new(0.043, 0.10, 0.046),
                IRON * 0.6,
            );
        }
    }
    let door = stove + Vec3::new(-0.516 * door_side, 0.51, 0.0);
    room.block(door, Vec3::new(0.024, 0.257, 0.29), IRON * 0.54);
    for slot in -2..=2 {
        room.block(
            door + Vec3::new(-0.028 * door_side, 0.014 + slot as f32 * 0.067, 0.0),
            Vec3::new(0.010, 0.020, 0.192),
            GOLD * rng.range(0.55, 1.03),
        );
    }
    room.block(
        door + Vec3::new(-0.049 * door_side, 0.19, 0.06),
        Vec3::new(0.042, 0.032, 0.088),
        CUT_WOOD,
    );
    let center = room.center + stove;
    room.mesh.link(
        center + Vec3::Y * 0.96,
        center + Vec3::Y * (top + 0.50),
        0.127,
        IRON * 0.77,
        9,
    );
    for seam in [1.17, 2.14, 3.21] {
        room.mesh.link(
            center + Vec3::Y * seam,
            center + Vec3::Y * (seam + 0.042),
            0.145,
            IRON,
            9,
        );
    }
}

fn floor(room: &mut Room<'_>, w: f32, d: f32, rng: &mut Rng) {
    let center = room.center;
    let p = |u: f32, y: f32, v: f32| center + Vec3::new(u, y, v);
    let deck: [Vec3; 81] = std::array::from_fn(|i| {
        let angle = i as f32 * TAU / 80.0;
        p((w + 0.16) * angle.sin(), -0.16, (d + 0.17) * angle.cos())
    });
    room.mesh.tube(&deck, 5, |i, _| {
        (0.145, FRAME * (0.81 + 0.13 * (i as f32 * 0.86).cos()))
    });
    let material = room.mesh.0.len();
    for panel in 0..56 {
        let a = (panel as f32 / 28.0 - 1.0) * w;
        let b = ((panel + 1) as f32 / 28.0 - 1.0) * w;
        let ext = |x: f32| d * (1.0 - (x / w).powi(2)).max(0.0).sqrt();
        let near = ext(a);
        let far = ext(b);
        let tint = CUT_WOOD * rng.range(0.61, 1.02);
        room.mesh.quad(
            p(a, 0.0, -near),
            p(a, 0.0, near),
            p(b, 0.0, far),
            p(b, 0.0, -far),
            tint,
        );
        room.mesh.quad(
            p(a, -0.30, -near),
            p(b, -0.30, -far),
            p(b, -0.30, far),
            p(a, -0.30, near),
            FRAME,
        );
    }
    room.mesh.set_material(material, 2);
    for x in [-w * 0.64, 0.0, w * 0.64] {
        let half = d * (1.0 - (x / w).powi(2)).sqrt();
        room.block(
            Vec3::new(x, -0.30, 0.0),
            Vec3::new(0.18, 0.17, half + 0.16),
            FRAME,
        );
    }
}

fn bowed_walls(
    room: &mut Room<'_>,
    w: f32,
    d: f32,
    h: f32,
    front: f32,
    door: f32,
    wall: Color,
    rng: &mut Rng,
) {
    let shape = |a: f32, y: f32, outset: f32| {
        Vec3::new((w + outset) * a.sin(), y, front * (d + outset) * a.cos())
    };
    let slices = 144;
    let step = TAU / slices as f32;
    let door_angle = ((door + 0.05) / w).asin();
    let window_angles = [-1.45, -0.72, 0.72, 1.45, 2.38, 3.90];
    let h0 = 1.19;
    let h1 = 2.74;
    let aperture = 0.166;
    let mut wall_collision = Vec::<(u32, u32, usize, Solid)>::new();
    for plank in 0..slices {
        let a0 = plank as f32 * step;
        let a1 = a0 + step;
        let mid = (a0 + a1) * 0.5;
        let angle = mid.min(TAU - mid);
        let portal = angle < door_angle;
        let window = window_angles
            .iter()
            .copied()
            .find(|center| ((mid - *center + PI).rem_euclid(TAU) - PI).abs() < aperture);
        let from = shape(a0, 0.0, 0.0);
        let to = shape(a1, 0.0, 0.0);
        let axis = to - from;
        let normal = Vec3::new(mid.sin(), 0.0, front * mid.cos());
        let base = (from + to) * 0.5;
        let tint = wall * rng.range(0.68, 1.23);
        let mut block =
            |bottom: f32, top: f32, color: Color, physical: bool, thickness: f32, offset: f32| {
                let middle = (bottom + top) * 0.5;
                let half_y = (top - bottom) * 0.5;
                let center = room.center + base + Vec3::Y * middle + normal * offset;
                let half_t = axis * 0.501;
                let out = normal * thickness;
                let (a, b) = if half_t.cross(Vec3::Y).dot(out) > 0.0 {
                    (half_t, out)
                } else {
                    (-half_t, out)
                };
                let material = room.mesh.0.len();
                room.mesh
                    .oriented_box(center, [a, Vec3::Y * half_y, b], color);
                if color.x < 0.6 {
                    room.mesh.set_material(material, 2);
                }
                if physical {
                    let ext = half_t.abs() + out.abs() + Vec3::Y * half_y;
                    wall_collision.push((
                        bottom.to_bits(),
                        top.to_bits(),
                        plank,
                        Solid {
                            min: center - ext,
                            max: center + ext,
                        },
                    ));
                }
            };
        if portal {
            block(2.79, h, tint, true, 0.108, 0.0);
        } else if let Some(center) = window {
            block(0.0, h0, tint, true, 0.108, 0.0);
            block(h1, h, tint * 0.90, true, 0.108, 0.0);
            let edge = ((mid - center + PI).rem_euclid(TAU) - PI).abs();
            if edge < step * 0.48 || edge > aperture - step * 0.62 {
                block(h0, h1, FRAME, true, 0.139, 0.025);
            } else {
                let pane = rgb(1.02, 0.69, 0.279) * rng.range(0.89, 1.04);
                block(h0, h1, pane, true, 0.024, 0.014);
            }
            for y in [h0, (h0 + h1) * 0.5, h1] {
                block(y - 0.043, y + 0.043, FRAME, false, 0.181, 0.005);
            }
        } else {
            block(0.0, h, tint, true, 0.108, 0.0);
        }
        if !portal {
            block(0.075, 0.148, FRAME, false, 0.151, -0.016);
            block(0.96, 1.037, tint * 0.55, false, 0.148, -0.016);
        }
    }
    wall_collision.sort_unstable_by_key(|&(bottom, top, plank, _)| (bottom, top, plank));
    let mut spans = wall_collision.into_iter().peekable();
    while let Some((bottom, top, mut plank, mut span)) = spans.next() {
        for _ in 0..2 {
            let next_plank = plank + 1;
            let Some((_, _, next, bounds)) =
                spans.next_if(|&(lo, hi, i, _)| lo == bottom && hi == top && i == next_plank)
            else {
                break;
            };
            span.min = span.min.min(bounds.min);
            span.max = span.max.max(bounds.max);
            plank = next;
        }
        room.solids.push(span);
    }
    // Bark uprights trace the major panel joins, window jambs and pointed lintel.
    for col in 0..12 {
        let a = (col as f32 + 0.5) * TAU / 12.0;
        let at = |y, out| room.center + shape(a, y, out);
        room.mesh.tube(
            &[at(0.0, 0.14), at(h * 0.58, 0.17), at(h, 0.10)],
            7,
            |i, _| ([0.114, 0.102, 0.086][i], FRAME),
        );
    }
    let arch: [Vec3; 23] = std::array::from_fn(|i| {
        let t = i as f32 / 22.0;
        let x = (2.0 * t - 1.0) * (door + 0.09);
        let angle = (x / w).asin();
        room.center
            + shape(
                angle,
                2.12 + 0.74 * (PI * t).sin().max(0.0).powf(0.81),
                0.17,
            )
    });
    room.mesh.tube(&arch, 9, |_, _| (0.090, FRAME));
    for side in [-1.0, 1.0] {
        let x = side * (door + 0.09);
        let angle = (x / w).asin();
        room.mesh.link(
            room.center + shape(angle, 0.0, 0.17),
            room.center + shape(angle, 2.13, 0.17),
            0.096,
            FRAME,
            8,
        );
    }
}

fn roof(room: &mut Room<'_>, w: f32, d: f32, h: f32, color: Color, stove: Vec3) {
    let center = room.center;
    let crown = w * 0.66;
    let surface = |angle: f32, t: f32, lip: f32| {
        let skirt = (1.0 - t).max(0.0).powf(0.82);
        let scallop = 0.022 * (angle * 17.0 + t * 28.0).sin() * skirt;
        let width = (1.2 * skirt + scallop).max(0.019);
        center
            + Vec3::new(
                angle.sin() * w * width + t * 0.11,
                h + crown * t + lip + scallop * 2.0,
                angle.cos() * d * width - t * 0.10,
            )
    };
    let sides = 80;
    let rings = 8;
    for course in 0..rings {
        let t = course as f32 / rings as f32;
        let next = ((course as f32 + 1.26) / rings as f32).min(1.0);
        let lip = 0.085 * (1.0 - t);
        for panel in 0..sides {
            let a0 = panel as f32 * TAU / sides as f32;
            let a1 = (panel + 1) as f32 * TAU / sides as f32;
            let c = color * (0.91 + 0.14 * (panel as f32 * 1.92 + course as f32).sin());
            let at = |angle, v| surface(angle, v, lip);
            room.mesh
                .quad(at(a0, t), at(a1, t), at(a1, next), at(a0, next), c);
            room.mesh.quad(
                at(a0, t),
                surface(a0, t, -0.03),
                surface(a1, t, -0.03),
                at(a1, t),
                c * 0.51,
            );
        }
        // Broad-phase strips match each physical course without allocating a
        // collider per visible shingle. Overlap gives a continuous protective shell.
        for i in 0..14 {
            let a0 = i as f32 * TAU / 14.0;
            let a1 = (i + 1) as f32 * TAU / 14.0;
            let mut low = Vec3::splat(f32::INFINITY);
            let mut high = Vec3::splat(f32::NEG_INFINITY);
            for angle in [a0, (a0 + a1) * 0.5, a1] {
                for height in [t, next] {
                    let p = surface(angle, height, 0.0);
                    low = low.min(p);
                    high = high.max(p);
                }
            }
            room.solids.push(Solid {
                min: low - Vec3::splat(0.045),
                max: high + Vec3::splat(0.075),
            });
        }
    }
    for i in 0..12 {
        let a = i as f32 * TAU / 12.0;
        let rafter: [Vec3; 9] = std::array::from_fn(|j| surface(a, j as f32 / 8.0, -0.091));
        room.mesh
            .tube(&rafter, 7, |j, _| (0.117 - j as f32 * 0.010, FRAME));
    }
    let edge: [Vec3; 81] = std::array::from_fn(|i| surface(TAU * i as f32 / 80.0, 0.0, -0.088));
    room.mesh.tube(&edge, 7, |_, _| (0.083, FRAME));
    let tip = center + Vec3::new(0.11, h + crown + 0.015, -0.10);
    for i in 0..20 {
        let a = i as f32 * TAU / 20.0;
        let b = (i + 1) as f32 * TAU / 20.0;
        room.mesh
            .tri(surface(a, 1.0, 0.0), surface(b, 1.0, 0.0), tip, color);
    }
    let relative = Vec3::new(stove.x / w, 0.0, stove.z / d).length();
    let roof_y = h + crown * (1.0 - (relative / 1.2).powf(1.0 / 0.82));
    let chimney = stove + Vec3::Y * (roof_y + 0.34);
    room.obstruct(chimney, Vec3::new(0.31, 0.48, 0.32));
    for row in 0..5 {
        room.block(
            chimney + Vec3::Y * (row as f32 * 0.144 - 0.36),
            Vec3::new(0.30, 0.067, 0.31),
            rgb(0.22, 0.199, 0.145) * (0.83 + row as f32 * 0.042),
        );
    }
    room.block(
        chimney + Vec3::Y * 0.38,
        Vec3::new(0.39, 0.055, 0.39),
        FRAME,
    );
}

fn porch(room: &mut Room<'_>, d: f32, h: f32, front: f32, id: usize) {
    let (width, len) = if id == 0 { (2.0, 4.0) } else { (3.0, 9.0) };
    let extension = (d + len * 0.5) * front;
    let bark = rgb(0.28, 0.148, 0.081);
    // The shoulders turn down from the same flat route support. One skin
    // follows the approach under the door instead of repeating cut boards.
    room.mesh.hewn_deck(
        room.center + Vec3::Z * d * front,
        room.center + Vec3::Z * (d + len) * front,
        width,
        0.30,
        bark,
    );
    for side in [-1.0, 1.0] {
        let edge = width * side;
        let p = Vec3::new(edge * 0.70, -0.23, extension);
        room.bark(
            p - Vec3::Z * (len * 0.5 + 0.27),
            p + Vec3::Z * (len * 0.5 + 0.27),
            0.174,
            3,
        );
        room.bark(
            Vec3::new(edge, -0.12, front * (d + len * 0.79)),
            Vec3::new(edge * 0.52, -3.5, front * (d - 0.47)),
            0.16,
            3,
        );
        for i in 0..=(len / 1.1) as usize {
            let u = i as f32 / (len / 1.1).floor();
            let z = front * (d + 0.24 + (len - 0.49) * u);
            if id == 1 && side > 0.0 && (-8.03..-5.50).contains(&z) {
                continue;
            }
            room.obstruct(Vec3::new(edge, 0.57, z), Vec3::new(0.075, 0.57, 0.085));
            room.bark(
                Vec3::new(edge, -0.03, z),
                Vec3::new(edge, 1.14, z + 0.016),
                0.079,
                1,
            );
        }
        let normal_rail = [(extension - len * 0.5 + 0.18, extension + len * 0.5 - 0.18)];
        let balcony_rail = [(-13.82, -8.03), (-5.50, -5.18)];
        let intervals = if id == 1 && side > 0.0 {
            balcony_rail.as_slice()
        } else {
            normal_rail.as_slice()
        };
        for &(start, end) in intervals {
            let z = (start + end) * 0.5;
            let half = (end - start) * 0.5;
            room.obstruct(Vec3::new(edge, 0.99, z), Vec3::new(0.062, 0.095, half));
            for (y, radius) in [(0.99, 0.066), (0.58, 0.042)] {
                room.bark(
                    Vec3::new(edge, y, start),
                    Vec3::new(edge, y, end),
                    radius,
                    3,
                );
            }
        }
    }
    // The porch shelter follows the bowed house and has a curved drip edge.
    // The wall and platform keep their shared threshold dimensions.
    let height = (h - 0.38).max(3.20);
    let width = width.min(2.04);
    let reach = d + 1.38;
    let measure = |across: f32, t: f32, lower: bool| {
        let drop = 0.42 * t.powf(1.12) + 0.09 * across.powi(2);
        let z = d + 1.38 * t - (0.10 + 0.10 * t) * across.powi(2);
        Vec3::new(
            width * across,
            height - drop - if lower { 0.074 } else { 0.0 },
            z * front,
        )
    };
    for step in 0..7 {
        let a = step as f32 / 7.0;
        let b = (step + 1) as f32 / 7.0;
        for section in 0..12 {
            let x0 = section as f32 / 6.0 - 1.0;
            let x1 = (section + 1) as f32 / 6.0 - 1.0;
            for lower in [false, true] {
                let mut points = [
                    measure(x0, a, lower),
                    measure(x0, b, lower),
                    measure(x1, b, lower),
                    measure(x1, a, lower),
                ];
                if lower == (front > 0.0) {
                    points.reverse();
                }
                let start = room.mesh.0.len();
                let c = if lower {
                    bark * 0.75
                } else {
                    rgb(0.128, 0.190, 0.077)
                };
                room.mesh.quad(
                    room.center + points[0],
                    room.center + points[1],
                    room.center + points[2],
                    room.center + points[3],
                    c,
                );
                if lower {
                    room.mesh.set_material(start, 3);
                }
            }
        }
    }
    for row in 0..5 {
        let t = (row as f32 + 0.5) / 5.0;
        let at = measure(0.0, t, false);
        room.obstruct(at - Vec3::Y * 0.09, Vec3::new(width, 0.13, 0.15));
    }
    let edge: [Vec3; 19] =
        std::array::from_fn(|i| room.center + measure(i as f32 / 9.0 - 1.0, 1.0, true));
    let start = room.mesh.0.len();
    room.mesh.tube(&edge, 7, |_, _| (0.052, FRAME));
    room.mesh.set_material(start, 3);
    for side in [-1.0, 1.0] {
        let x = side * (width - 0.10);
        room.bark(
            Vec3::new(x, 0.0, front * (reach - 0.15)),
            Vec3::new(x, height - 0.48, front * (reach - 0.15)),
            0.083,
            1,
        );
    }
    room.lantern(Vec3::new(front * 1.33, 2.45, front * (d + 0.32)) - Vec3::Y * 0.20);
}

pub(super) fn balcony(
    mesh: &mut Mesh,
    solids: &mut Vec<Solid>,
    platforms: &mut Vec<Solid>,
    house: &House,
) {
    let mut room = Room {
        mesh,
        solids,
        center: house.center,
    };
    let z = -6.77;
    for step in 0..4 {
        let x = 3.21 + step as f32 * 0.45;
        let top = (step + 1) as f32 * 0.168;
        let at = Vec3::new(x, top - 0.084, z);
        let half = Vec3::new(0.229, 0.084, 1.14);
        let edge = house.center + at + Vec3::Y * half.y;
        room.mesh.hewn_deck(
            edge - Vec3::X * half.x,
            edge + Vec3::X * half.x,
            half.z,
            half.y * 2.0,
            WOOD * (0.84 + step as f32 * 0.04),
        );
        platforms.push(Solid {
            min: house.center + at - half,
            max: house.center + at + half,
        });
    }
    let at = Vec3::new(6.04, 0.552, z);
    let half = Vec3::new(1.30, 0.12, 1.43);
    let edge = house.center + at + Vec3::Y * half.y;
    room.mesh.hewn_deck(
        edge - Vec3::X * half.x,
        edge + Vec3::X * half.x,
        half.z,
        half.y * 2.0,
        WOOD * 0.88,
    );
    platforms.push(Solid {
        min: house.center + at - half,
        max: house.center + at + half,
    });
    for side in [-1.0, 1.0] {
        for x in [4.77, 6.02, 7.28] {
            let edge = Vec3::new(x, 1.16, z + side * 1.38);
            room.obstruct(edge, Vec3::new(0.065, 0.49, 0.065));
            room.bark(edge - Vec3::Y * 0.49, edge + Vec3::Y * 0.49, 0.065, 1);
        }
        let edge = Vec3::new(6.03, 1.52, z + side * 1.38);
        room.obstruct(edge, Vec3::new(1.28, 0.059, 0.060));
        room.bark(edge - Vec3::X * 1.28, edge + Vec3::X * 1.28, 0.061, 3);
        room.bark(
            Vec3::new(7.16, 0.43, z + side * 1.22),
            Vec3::new(2.47, -2.25, z + side * 1.04),
            0.135,
            3,
        );
        room.bark(
            Vec3::new(3.02, 0.89, z + side * 1.16),
            Vec3::new(4.85, 1.52, z + side * 1.16),
            0.053,
            3,
        );
    }
    let edge = Vec3::new(7.28, 1.52, z);
    room.obstruct(edge, Vec3::new(0.063, 0.063, 1.39));
    room.bark(edge - Vec3::Z * 1.39, edge + Vec3::Z * 1.39, 0.063, 3);
    // A long planter doubles as a physical low barrier at the viewpoint.
    room.solid(
        Vec3::new(6.86, 0.85, z),
        Vec3::new(0.34, 0.18, 1.18),
        CUT_WOOD,
    );
    for i in 0..16 {
        let stem = house.center + Vec3::new(6.86, 1.01, z + (i as f32 - 7.5) * 0.137);
        let angle = i as f32 * 2.399_963;
        let needle = Vec3::new(
            angle.cos() * 0.33,
            0.37 + angle.cos() * 0.13,
            angle.sin() * 0.29,
        );
        room.mesh
            .leaf(stem, stem + needle, 0.10, rgb(0.16, 0.34, 0.115));
        room.mesh.leaf(
            stem + needle * 0.67,
            stem + needle + Vec3::Y * 0.07,
            0.10,
            rgb(0.60, 0.15, 0.09),
        );
    }
}

fn furnish(room: &mut Room<'_>, front: f32, id: usize, rng: &mut Rng) {
    let accent = if id == 0 {
        rgb(0.31, 0.099, 0.069)
    } else {
        rgb(0.09, 0.23, 0.195)
    };
    let cream = rgb(0.72, 0.59, 0.38);
    let back_z = -1.97 * front;
    room.lantern(Vec3::new(0.85 * front, 2.60, -2.45 * front));

    // Area rug leaves an unobstructed center aisle down the full room length.
    room.block(
        Vec3::new(0.0, 0.007, -0.42 * front),
        Vec3::new(1.39, 0.007, 2.46),
        accent * 0.7,
    );
    for x in [-1.27, 1.27] {
        room.block(
            Vec3::new(x, 0.015, -0.42 * front),
            Vec3::new(0.024, 0.004, 2.43),
            cream * 0.75,
        );
    }
    for i in 0..11 {
        let center = room.center + Vec3::new(0.0, 0.020, (i as f32 - 5.0) * 0.40 - 0.42 * front);
        let e = Vec3::X * 0.31;
        let n = Vec3::Z * 0.11;
        room.mesh
            .quad(center - e, center + n, center + e, center - n, cream * 0.55);
    }

    // A window-side bed and quilt in A, a workbench and shelves in B. Either
    // program keeps the authored clear route away from furniture footprints.
    let left = -2.30 * front;
    if id == 0 {
        room.solid(
            Vec3::new(left, 0.27, back_z),
            Vec3::new(0.80, 0.27, 1.27),
            FRAME,
        );
        room.block(
            Vec3::new(left, 0.58, back_z),
            Vec3::new(0.76, 0.12, 1.21),
            cream,
        );
        room.block(
            Vec3::new(left, 0.78, back_z - front * 1.12),
            Vec3::new(0.82, 0.50, 0.105),
            CUT_WOOD,
        );
        room.block(
            Vec3::new(left, 0.71, back_z - front * 0.74),
            Vec3::new(0.54, 0.11, 0.26),
            cream * 1.19,
        );
        for row in 0..5 {
            for col in 0..4 {
                let x = left + (col as f32 - 1.5) * 0.35;
                let z = back_z + (row as f32 * 0.30 - 0.44) * front;
                room.block(
                    Vec3::new(x, 0.702, z),
                    Vec3::new(0.177, 0.025, 0.151),
                    accent * rng.range(0.77, 1.48),
                );
            }
        }
    } else {
        room.solid(
            Vec3::new(left, 0.52, back_z - front * 0.15),
            Vec3::new(0.52, 0.52, 1.17),
            FRAME,
        );
        room.block(
            Vec3::new(left, 1.03, back_z - front * 0.15),
            Vec3::new(0.59, 0.075, 1.21),
            CUT_WOOD,
        );
        for j in 0..8 {
            let y = 1.13 + rng.range(0.10, 0.26);
            let z = back_z + (j as f32 - 3.5) * 0.26;
            vessel(
                room,
                Vec3::new(left + rng.range(-0.10, 0.29), y - 0.18, z),
                0.12,
                0.25,
                accent * rng.range(0.65, 1.3),
            );
        }
    }

    let right = 2.19 * front;
    let table = Vec3::new(right, 0.90, 1.33 * front);
    room.obstruct(table - Vec3::Y * 0.39, Vec3::new(0.67, 0.51, 0.66));
    for side in [-1.0, 1.0] {
        for end in [-1.0, 1.0] {
            room.beam(
                table + Vec3::new(side * 0.57, -0.88, end * 0.53),
                table + Vec3::new(side * 0.49, 0.0, end * 0.46),
                0.068,
                FRAME,
            );
        }
        room.block(
            table + Vec3::new(0.0, -0.15, side * 0.55),
            Vec3::new(0.59, 0.092, 0.05),
            FRAME,
        );
    }
    room.block(table, Vec3::new(0.73, 0.09, 0.72), CUT_WOOD);
    for row in 0..5 {
        room.block(
            table + Vec3::new(-0.70 + row as f32 * 0.35, 0.094, 0.0),
            Vec3::new(0.009, 0.006, 0.70),
            WOOD * 0.58,
        );
    }
    vessel(
        room,
        table + Vec3::new(0.13 * front, 0.11, 0.20),
        0.19,
        0.38,
        accent * 1.45,
    );
    vessel(
        room,
        table + Vec3::new(-0.21 * front, 0.11, -0.25),
        0.16,
        0.14,
        cream,
    );
    room.block(
        table + Vec3::new(0.06, 0.106, -0.27),
        Vec3::new(0.36, 0.014, 0.19),
        accent,
    );

    // Bench by the inner entry wall and a stocked shelf against the rear wall.
    room.solid(
        Vec3::new(left, 0.29, 3.28 * front),
        Vec3::new(0.46, 0.29, 0.60),
        FRAME,
    );
    room.block(
        Vec3::new(left, 0.55, 3.28 * front),
        Vec3::new(0.51, 0.062, 0.67),
        CUT_WOOD,
    );
    room.solid(
        Vec3::new(right, 1.12, -3.77 * front),
        Vec3::new(0.77, 1.12, 0.26),
        FRAME,
    );
    for y in [0.32, 0.88, 1.43, 1.98] {
        room.block(
            Vec3::new(right, y, -3.48 * front),
            Vec3::new(0.75, 0.043, 0.28),
            CUT_WOOD,
        );
        for i in 0..8 {
            let x = right + (i as f32 - 3.5) * 0.168;
            let t = rng.range(0.12, 0.25);
            room.block(
                Vec3::new(x, y + t, -3.35 * front),
                Vec3::new(0.07, t, 0.12),
                [accent, cream * 0.62, WOOD, rgb(0.11, 0.21, 0.08)][rng.below(4)],
            );
        }
    }
    for side in [-1.0, 1.0] {
        let at = Vec3::new(side * 3.00, 0.10, -2.92 * front);
        vessel(room, at, 0.33, 0.60, rgb(0.33, 0.134, 0.078));
        for i in 0..12 {
            let stem = room.center + at + Vec3::Y * 0.53;
            let angle = i as f32 * 2.399_963;
            let tip = stem
                + Vec3::new(
                    angle.cos() * 0.53,
                    rng.range(0.23, 0.82),
                    angle.sin() * 0.53,
                );
            room.mesh.leaf(
                stem,
                tip,
                0.15,
                rgb(0.14, 0.34, 0.105) * rng.range(0.61, 1.19),
            );
        }
    }
}

fn vessel(room: &mut Room<'_>, at: Vec3, radius: f32, height: f32, color: Color) {
    let shape = [0.50, 0.75, 1.0, 0.94, 0.81, 0.89];
    let points: [Vec3; 6] =
        std::array::from_fn(|row| room.center + at + Vec3::Y * height * row as f32 / 5.0);
    room.mesh.tube(&points, 10, |row, _| {
        (
            shape[row] * radius,
            color * if row == 5 { 1.36 } else { 1.0 },
        )
    });
    let mouth = points[5] - Vec3::Y * 0.025;
    for side in 0..10 {
        let a = side as f32 / 10.0 * TAU;
        let b = (side + 1) as f32 / 10.0 * TAU;
        room.mesh.tri(
            mouth,
            mouth + Vec3::new(b.cos(), 0.0, b.sin()) * radius * 0.82,
            mouth + Vec3::new(a.cos(), 0.0, a.sin()) * radius * 0.82,
            color * 0.19,
        );
    }
}
