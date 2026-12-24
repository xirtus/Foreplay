// SPDX-License-Identifier: MPL-2.0
//! Wave A trees, intertidal prop roots, and tiled running bamboo.

use std::f32::consts::{PI, TAU};

use bevy_math::{Vec3, ivec2};

use crate::{
    grow::{WoodKnot, carry_normal},
    hornbeam::{gust_load, wood::WoodSkin},
    plant_lod::PlantSurfaceVertex,
    rng::{Rng, hash2},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveWoodySpecies {
    CoastRedwood,
    RedMangrove,
    MosoBamboo,
}

impl WaveWoodySpecies {
    pub const ALL: [Self; 3] = [Self::CoastRedwood, Self::RedMangrove, Self::MosoBamboo];

    pub const fn slug(self) -> &'static str {
        match self {
            Self::CoastRedwood => "coast-redwood",
            Self::RedMangrove => "red-mangrove",
            Self::MosoBamboo => "moso-bamboo",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum WaveWoodyLod {
    Near,
    Middle,
    Far,
}

impl WaveWoodyLod {
    fn quality(self) -> (usize, usize, usize) {
        match self {
            Self::Near => (13, 18, 1),
            Self::Middle => (8, 12, 2),
            Self::Far => (5, 6, 4),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WaveWoodyPose {
    pub origin_m: Vec3,
    pub wind_mps: Vec3,
    pub seconds: f32,
}

#[derive(Clone, Debug, Default)]
pub struct WaveWoodyMesh {
    pub vertices: Vec<PlantSurfaceVertex>,
    pub indices: Vec<u32>,
    pub organ_ids: Vec<u32>,
    /// World-space grounded endpoints for the trunk or prop-root network.
    pub ground_contacts: Vec<Vec3>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BambooCulm {
    pub id: u32,
    pub root_m: Vec3,
    pub height_m: f32,
    pub radius_m: f32,
    phase: f32,
}

/// Global culm sites are sampled before clipping to the tile. A positive halo
/// exposes the exact same records from either side of a seam.
#[must_use]
pub fn bamboo_tile(seed: u64, tile: [i32; 2], halo_m: f32) -> Vec<BambooCulm> {
    const TILE: f32 = 8.0;
    const CELL: f32 = 1.6;
    let halo_m = halo_m.clamp(0.0, 4.0);
    let start = ivec2(tile[0], tile[1]).as_vec2() * TILE - halo_m;
    let end = start + TILE + halo_m * 2.0;
    let first = (start / CELL).floor().as_ivec2();
    let last = (end / CELL).ceil().as_ivec2();
    let field_seed = (seed ^ (seed >> 32)) as u32;
    let mut result = Vec::new();
    for z in first.y..last.y {
        for x in first.x..last.x {
            let chance = hash2(x, z, field_seed);
            if chance < 0.34 {
                continue;
            }
            let mut rng = Rng::new(seed.wrapping_add((x as u32 as u64) << 32 | z as u32 as u64));
            let root = Vec3::new(
                (x as f32 + rng.range(0.10, 0.90)) * CELL,
                0.0,
                (z as f32 + rng.range(0.10, 0.90)) * CELL,
            );
            if root.x < start.x || root.x >= end.x || root.z < start.y || root.z >= end.y {
                continue;
            }
            let id = rng.next_u64() as u32;
            result.push(BambooCulm {
                id,
                root_m: root,
                height_m: rng.range(7.3, 14.8),
                radius_m: rng.range(0.035, 0.073),
                phase: rng.range(0.0, TAU),
            });
        }
    }
    result
}

/// One clump of bamboo around the origin: `culms` stems within `spread_m`, `height` and
/// `thickness` times the usual. One more culm leaves the others where they are.
#[must_use]
pub fn bamboo_clump(
    seed: u64,
    lod: WaveWoodyLod,
    culms: usize,
    spread_m: f32,
    [height, thickness]: [f32; 2],
) -> WaveWoodyMesh {
    let mut mesh = WaveWoodyMesh::default();
    let turn = Rng::new(seed).range(0.0, TAU);
    for i in 0..culms {
        let mut rng = Rng::new(seed.wrapping_add((i as u64 + 1) << 32));
        let out = (i as f32 * 0.618_034 + 0.2 * rng.f()).fract().sqrt();
        let root_m = radial(turn + i as f32 * 2.399_963 + rng.range(-0.4, 0.4))
            * (if i == 0 { 0.1 } else { out } * spread_m);
        let culm = BambooCulm {
            id: i as u32,
            root_m,
            height_m: rng.range(7.3, 14.8) * height,
            radius_m: rng.range(0.035, 0.073) * thickness,
            phase: rng.range(0.0, TAU),
        };
        bamboo(&mut mesh, culm, lod, WaveWoodyPose::default());
    }
    mesh
}

#[must_use]
pub fn grow_woody(
    species: WaveWoodySpecies,
    seed: u64,
    lod: WaveWoodyLod,
    pose: WaveWoodyPose,
) -> WaveWoodyMesh {
    let mut mesh = WaveWoodyMesh::default();
    let mut rng = Rng::new(seed);
    match species {
        WaveWoodySpecies::CoastRedwood => redwood(&mut mesh, &mut rng, lod, pose),
        WaveWoodySpecies::RedMangrove => mangrove(&mut mesh, &mut rng, lod, pose),
        WaveWoodySpecies::MosoBamboo => {
            let offset = pose.origin_m - Vec3::new(4.0, 0.0, 4.0);
            for culm in bamboo_tile(seed, [0, 0], 0.0) {
                bamboo(
                    &mut mesh,
                    BambooCulm {
                        root_m: offset + culm.root_m,
                        ..culm
                    },
                    lod,
                    pose,
                );
            }
        }
    }
    mesh
}

fn wind(pose: WaveWoodyPose, point: Vec3, height: f32, compliance: f32) -> Vec3 {
    let direction = pose.wind_mps.normalize_or_zero();
    let speed = pose.wind_mps.length().min(13.0);
    let phase = point.dot(Vec3::new(0.42, 0.09, 0.26));
    direction
        * (speed
            * height
            * 0.040
            * compliance
            * gust_load(pose.seconds, phase, compliance.min(1.0)))
}

fn radial(angle: f32) -> Vec3 {
    Vec3::new(angle.cos(), 0.0, angle.sin())
}

fn redwood(mesh: &mut WaveWoodyMesh, rng: &mut Rng, lod: WaveWoodyLod, pose: WaveWoodyPose) {
    let (sides, rows, skip) = lod.quality();
    let root = pose.origin_m;
    mesh.ground_contacts.push(root);
    let h = rng.range(47.0, 60.0);
    let r = h * rng.range(0.019, 0.024);
    let lean = radial(rng.range(0.0, TAU)) * rng.range(0.36, 1.48);
    let bend = wind(pose, root + Vec3::Y * h, h, 0.09);
    let axis = |t: f32| root + Vec3::Y * (h * t) + lean * t * t + bend * t.powi(3);
    let bark = Vec3::new(0.23, 0.104, 0.059);
    tube(
        mesh,
        1,
        rows * 3,
        sides * 2,
        axis,
        |t, angle| {
            r * ((1.0 - t).powf(1.05) + 0.23 * (-t * 36.0).exp() + 0.014)
                * (1.0
                    + 0.061 * (angle * 11.0 + t * 12.0).cos()
                    + 0.035 * (angle * 21.0 - t * 20.0).sin())
        },
        |t, a| {
            bark * (0.83 + 0.15 * (a * 19.0 + t * 14.0).sin() + 0.13 * (a * 29.0 + t * 40.0).sin())
        },
    );
    for i in 0..51 {
        let t = 0.32 + i as f32 / 51.0 * 0.665;
        let dir = radial(i as f32 * 2.399_963 + rng.range(-0.30, 0.30));
        let length = (h * 0.215 * (1.0 - t).powf(0.58)) * rng.range(0.66, 1.24);
        let sag = rng.range(0.03, 0.14);
        let branch = |u: f32| {
            axis(t)
                + dir * (length * u)
                + Vec3::Y * length * (0.21 * u - sag * u * u)
                + bend * (0.31 * u * u * t)
        };
        tube(
            mesh,
            2 + i,
            rows / 2,
            sides,
            branch,
            |u, _| r * (1.0 - t) * (0.26 * (1.0 - u).powf(1.38) + 0.015),
            |_, _| bark * 0.82,
        );
        let side = Vec3::Y.cross(dir);
        for j in (0..17).step_by(skip) {
            let u = 0.12 + 0.84 * j as f32 / 17.0;
            for (side_index, flip) in [(0, -1.0), (1, 1.0)] {
                let stem = branch(u);
                let d = (dir * (0.34 + 0.22 * u) + side * flip - Vec3::Y * (0.14 + 0.14 * u))
                    .normalize();
                let l = length * (0.52 - 0.30 * u) * (0.90 + 0.10 * (j as f32).sin());
                let spray = |v: f32| stem + d * (l * v) + Vec3::Y * l * (0.30 * v - 0.34 * v * v);
                let green = Vec3::new(0.087, 0.183, 0.049) * (0.76 + 0.36 * t);
                let id = 100 + i * 256 + j as u32 * 8 + side_index * 4;
                if matches!(lod, WaveWoodyLod::Far) {
                    blade(mesh, id, stem, d, l, l * 0.15, green, 4, 0.15);
                } else {
                    tube(
                        mesh,
                        id,
                        rows / 3,
                        4,
                        spray,
                        |v, _| l * (0.024 - 0.020 * v),
                        |_, _| bark * 0.66,
                    );
                    let cross = Vec3::Y.cross(d).normalize_or(Vec3::X);
                    for (layer, fraction) in [0.26, 0.60, 0.88].into_iter().enumerate() {
                        let p = spray(fraction);
                        let layer_dir = (d * 0.53
                            + cross * (if (layer + j) % 2 == 0 { -0.76 } else { 0.76 })
                            + Vec3::Y * (layer as f32 * 0.16 - 0.03))
                            .normalize();
                        let twig_len = l * (0.71 - fraction * 0.31);
                        let leaflet = |v: f32| {
                            p + layer_dir * twig_len * v
                                + Vec3::Y * twig_len * (0.28 * v - 0.34 * v * v)
                        };
                        let twig_id = id + layer as u32 + 1;
                        tube(
                            mesh,
                            twig_id,
                            4,
                            4,
                            leaflet,
                            |v, _| twig_len * (0.014 - 0.011 * v),
                            |_, _| bark * 0.59,
                        );
                        for k in (0..13).step_by(skip) {
                            let v = (k as f32 + 0.33) / 13.0;
                            let cross = Vec3::Y.cross(layer_dir).normalize_or(Vec3::X);
                            for flank in [-1.0, 1.0] {
                                let pair =
                                    (layer_dir * 0.41 + cross * flank + Vec3::Y * (v * 0.13))
                                        .normalize();
                                let needle = twig_len * (0.31 - 0.16 * v);
                                blade(
                                    mesh,
                                    twig_id,
                                    leaflet(v),
                                    pair,
                                    needle,
                                    0.088 * needle,
                                    green * (0.89 + 0.12 * v + layer as f32 * 0.042),
                                    3,
                                    0.25,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Root scaffold based on the adult growth sequences documented by Gill and
/// Tomlinson (1977), and the stem attachment band in Méndez-Alonzo et al. (2015).
/// Anchored arches own any subsequent daughter roots. The same indexed wood
/// junction mesher as hornbeam closes the collars in the rest scaffold.
#[allow(clippy::too_many_arguments)]
fn mangrove_root_wood(
    mesh: &mut WaveWoodyMesh,
    rng: &mut Rng,
    lod: WaveWoodyLod,
    root: Vec3,
    height: f32,
    lean: Vec3,
    bend: Vec3,
    bark: Vec3,
) -> f32 {
    let (sides, _, _) = lod.quality();
    let segments = match lod {
        WaveWoodyLod::Near => 12,
        WaveWoodyLod::Middle => 8,
        WaveWoodyLod::Far => 5,
    };
    let mut knots = Vec::new();
    let mut displacement = Vec::new();
    let trunk_axis = |f: f32| root + Vec3::Y * (height * f) + lean * f;
    let trunk_radius = |f: f32| 0.155 * (1.0 - f).powf(1.22) + 0.018 + 0.065 * (-f * 15.0).exp();
    let mut trunk_heights = vec![-0.065 / height];
    // One attachment per sampled stem station. The topmost emergence is
    // within the documented buttressing band, rather than half way up the trunk.
    for i in 0..8 {
        trunk_heights.push(0.098 + i as f32 * 0.030 + rng.range(-0.006, 0.006));
    }
    trunk_heights.extend([0.345, 0.397, 0.50, 0.64, 0.79, 0.91, 1.0]);
    for (i, f) in trunk_heights.into_iter().enumerate() {
        knots.push(WoodKnot {
            point: trunk_axis(f),
            radius: trunk_radius(f),
            parent: i.checked_sub(1),
        });
        displacement.push(bend * f.powi(3));
    }
    let direction_offset = rng.range(0.0, TAU);
    let mut main_arches = Vec::new();
    for i in 0..8 {
        let socket = i + 1;
        let height_at_socket = knots[socket].point.y - root.y;
        let heading = radial(direction_offset + i as f32 * 2.399_963 + rng.range(-0.30, 0.30));
        let outward = (height_at_socket * rng.range(0.84, 1.31) + 0.18).clamp(0.58, height * 0.43);
        let contact = root + heading * outward;
        let radius = (0.039 + height_at_socket * 0.026) * rng.range(0.79, 1.14);
        let side = Vec3::Y.cross(heading);
        let start = knots[socket].point;
        let p1 = start
            + heading * (outward * 0.44)
            + Vec3::Y * (0.035 * height_at_socket)
            + side * rng.range(-0.20, 0.20);
        let p2 = contact - heading * (outward * 0.07) + Vec3::Y * (height_at_socket * 0.67);
        let curve = [start, p1, p2, contact - Vec3::Y * 0.055];
        mesh.ground_contacts.push(contact);
        let mut parent = socket;
        let inherited = displacement[socket];
        let mut branch_site = socket;
        for step in 1..=segments {
            let t = step as f32 / segments as f32;
            let taper = 0.43 + 0.57 * (1.0 - t).powf(0.72);
            knots.push(WoodKnot {
                point: root_curve(curve, t),
                radius: radius * taper,
                parent: Some(parent),
            });
            displacement.push(inherited * (1.0 - t).powi(2));
            parent = knots.len() - 1;
            if step == (segments / 2).max(2) {
                branch_site = parent;
            }
        }
        main_arches.push((branch_site, heading, outward, radius));
    }

    // A fine, more columnar drop on each low woody branch broadens the stand
    // without forcing every root to start on the trunk or form a large arch.
    for (slot, side) in [(9, -1.0_f32), (10, 1.0)] {
        let heading = radial(direction_offset + 1.12 + side * 1.04);
        let start = knots[slot].point;
        let arm = start + heading * (height * 0.16) + Vec3::Y * (height * 0.033);
        let arm_wind = displacement[slot] + bend * 0.025;
        let join = knots.len();
        knots.push(WoodKnot {
            point: arm,
            radius: 0.057,
            parent: Some(slot),
        });
        displacement.push(arm_wind);
        knots.push(WoodKnot {
            point: arm + heading * 0.33 + Vec3::Y * 0.08,
            radius: 0.025,
            parent: Some(join),
        });
        displacement.push(arm_wind + bend * 0.015);
        let contact = root + heading * (height * 0.19) + Vec3::Y.cross(heading) * 0.13;
        mesh.ground_contacts.push(contact);
        let root_end = contact - Vec3::Y * 0.048;
        let curve = [
            arm,
            arm + heading * 0.08 - Vec3::Y * 0.29,
            root_end + Vec3::Y * 0.72,
            root_end,
        ];
        let mut parent = join;
        for step in 1..=segments {
            let t = step as f32 / segments as f32;
            knots.push(WoodKnot {
                point: root_curve(curve, t),
                radius: 0.039 * (1.0 - 0.61 * t),
                parent: Some(parent),
            });
            displacement.push(arm_wind * (1.0 - t).powi(2));
            parent = knots.len() - 1;
        }
    }

    // Daughters arise on the upper/outward side of older grounded parents.
    for (i, (socket, axis, reach, radius)) in main_arches.into_iter().enumerate() {
        if !matches!(i, 1 | 2 | 5 | 7) {
            continue;
        }
        let sign = if i % 2 == 0 { -1.0 } else { 1.0 };
        let side = Vec3::Y.cross(axis) * sign;
        let origin = knots[socket].point;
        let contact = root + axis * (reach * 1.06 + 0.24) + side * rng.range(0.32, 0.62);
        let finish = contact - Vec3::Y * 0.045;
        let arc = [
            origin,
            origin + side * 0.28 + axis * 0.25 + Vec3::Y * 0.11,
            finish + Vec3::Y * ((origin.y - root.y) * 0.62) - axis * 0.11,
            finish,
        ];
        mesh.ground_contacts.push(contact);
        let mut parent = socket;
        let inherited = displacement[socket];
        for step in 1..=segments {
            let t = step as f32 / segments as f32;
            knots.push(WoodKnot {
                point: root_curve(arc, t),
                radius: radius * (0.54 - 0.31 * t),
                parent: Some(parent),
            });
            displacement.push(inherited * (1.0 - t).powi(2));
            parent = knots.len() - 1;
        }
    }

    if let Some(mut skin) = WoodSkin::build(&knots) {
        let base = mesh.vertices.len() as u32;
        for v in &mut skin.vertices {
            let [a, b] = v.wind.joints.map(|index| displacement[index as usize]);
            v.point += a.lerp(b, v.wind.weight);
        }
        skin.normals();
        for v in skin.vertices {
            let grain = (v.uv[0] * 48.0 + v.uv[1] * 5.1).sin();
            let striation = (v.uv[0] * 112.0 - v.point.y * 1.5).sin();
            let mottling = crate::rng::fbm(
                v.point.x.mul_add(23.0, v.point.y * 5.2),
                v.point.z.mul_add(23.0, -v.point.y * 3.9),
                3,
                991,
            );
            let freckles = crate::rng::vnoise(v.uv[0] * 86.0, v.uv[1] * 14.0, 19).powi(5);
            let elevation = (v.point.y - root.y).max(0.0);
            let wet = (1.0 - elevation * 2.8).clamp(0.0, 1.0);
            let shade = bark.lerp(Vec3::new(0.119, 0.069, 0.046), wet).lerp(
                Vec3::new(0.212, 0.168, 0.130),
                (mottling * 1.42 - 0.40).clamp(0.0, 0.63),
            ) * (0.89 + 0.065 * grain + 0.050 * striation - 0.048 * v.collar)
                + Vec3::new(0.11, 0.086, 0.05) * freckles * (0.48 + 0.52 * wet);
            vertex(mesh, 1, v.point, v.normal, shade, 0.04);
        }
        mesh.indices
            .extend(skin.indices.into_iter().map(|i| i + base));
    } else {
        // Extremely crowded variant collars can exceed the junction fitter's
        // budget. Keep all supports and their contacts in the simplified mesh.
        for (i, knot) in knots.iter().enumerate() {
            if let Some(parent) = knot.parent {
                let from = knots[parent];
                let a = from.point + displacement[parent];
                let b = knot.point + displacement[i];
                tube(
                    mesh,
                    2,
                    3,
                    sides,
                    |t| a.lerp(b, t),
                    |t, _| from.radius + (knot.radius - from.radius) * t,
                    |_, _| bark,
                );
            }
        }
    }
    direction_offset
}

fn root_curve([a, b, c, d]: [Vec3; 4], t: f32) -> Vec3 {
    a.lerp(b, t)
        .lerp(b.lerp(c, t), t)
        .lerp(b.lerp(c, t).lerp(c.lerp(d, t), t), t)
}

fn mangrove(mesh: &mut WaveWoodyMesh, rng: &mut Rng, lod: WaveWoodyLod, pose: WaveWoodyPose) {
    let (sides, rows, skip) = lod.quality();
    let root = pose.origin_m;
    mesh.ground_contacts.push(root);
    let h = rng.range(4.2, 6.2);
    let lean = radial(rng.range(0.0, TAU)) * 0.27;
    let bend = wind(pose, root + Vec3::Y * h, h, 0.39);
    let axis = |s: f32| root + Vec3::Y * h * s + lean * s + bend * s.powi(3);
    let bark = Vec3::new(0.205, 0.101, 0.065);
    let mut root_rng = rng.clone();
    // Keep the established canopy variation while replacing its old root layout.
    for i in 0..17 {
        for _ in 0..(5 + usize::from(i % 2 == 0)) {
            let _ = rng.next_u64();
        }
    }
    let root_heading = mangrove_root_wood(mesh, &mut root_rng, lod, root, h, lean, bend, bark);
    for i in 0..29_u32 {
        let t = rng.range(0.48, 0.99);
        let d = radial(i as f32 * 2.399_963);
        let length = rng.range(0.55, 1.76) * (1.15 - 0.23 * t);
        let branch = |u: f32| {
            if i >= 27 {
                let side = if i == 27 { -1.0_f32 } else { 1.0 };
                let s = if i == 27 { 0.345 } else { 0.397 };
                // The welded wood rig extends this bough beyond the drop-root collar.
                let heading = radial(root_heading + 1.12 + side * 1.04);
                return axis(s)
                    + heading * ((h * 0.16 + 0.30) * u)
                    + Vec3::Y * (h * 0.033 + 0.08) * u
                    + bend * 0.04 * u;
            }

            axis(t)
                + d * length * u
                + Vec3::Y * length * (0.42 * u - 0.25 * u * u)
                + bend * 0.11 * u * u
        };
        if i < 27 {
            tube(
                mesh,
                70 + i,
                rows / 2,
                sides,
                branch,
                |u, _| 0.066 * (1.0 - u).powf(1.26) + 0.005,
                |_, _| bark * 0.78,
            );
        }
        let n = Vec3::Y.cross(d);
        for j in (0..14).step_by(skip) {
            let u = if i < 27 {
                0.27 + j as f32 * 0.048
            } else {
                0.52 + j as f32 * 0.035
            };
            for side in [-1.0, 1.0] {
                let anchor = branch(u);
                let tilt = 0.49 * (j as f32 * 2.399_963 + i as f32).sin();
                let tip_dir = (d * 0.63 + n * side + Vec3::Y * tilt).normalize();
                let stem_len = 0.16 + u * 0.18;
                let socket = anchor + tip_dir * stem_len + Vec3::Y * 0.05;
                let id = 120 + i * 32 + j as u32 * 2 + u32::from(side < 0.0);
                tube(
                    mesh,
                    id,
                    3,
                    4,
                    |s| anchor.lerp(socket, s) + Vec3::Y * (0.018 * (PI * s).sin()),
                    |s, _| 0.009 - 0.006 * s,
                    |_, _| bark * 0.61,
                );
                let green = Vec3::new(0.086, 0.255, 0.059) * (0.85 + 0.18 * (j as f32).sin());
                blade(
                    mesh,
                    id,
                    socket,
                    tip_dir,
                    0.30 - 0.06 * u,
                    0.085 - 0.025 * u,
                    green,
                    8 / skip + 2,
                    0.28,
                );
                if !matches!(lod, WaveWoodyLod::Far) {
                    let fan = Vec3::Y.cross(tip_dir).normalize_or(n);
                    for sign in [-1.0, 1.0] {
                        let branchlet = (tip_dir * 0.78
                            + fan * sign * 0.62
                            + Vec3::Y * (0.18 * (j as f32 + sign).sin()))
                        .normalize();
                        let base = socket + branchlet * 0.067;
                        tube(
                            mesh,
                            id,
                            3,
                            4,
                            |s| socket.lerp(base, s),
                            |s, _| 0.0045 - 0.002 * s,
                            |_, _| bark * 0.55,
                        );
                        blade(
                            mesh,
                            id,
                            base,
                            branchlet,
                            0.19 + 0.04 * u,
                            0.064,
                            green * 0.96,
                            7 / skip + 2,
                            0.31,
                        );
                    }
                }
            }
        }
    }
}

fn bamboo(mesh: &mut WaveWoodyMesh, culm: BambooCulm, lod: WaveWoodyLod, pose: WaveWoodyPose) {
    let (sides, _, skip) = lod.quality();
    let BambooCulm {
        id,
        root_m,
        height_m: h,
        radius_m: r,
        phase,
    } = culm;
    mesh.ground_contacts.push(root_m);
    let lean = radial(phase) * 0.43;
    let sway = wind(pose, root_m + Vec3::Y * h, h, 0.32);
    let center = |t: f32| root_m + Vec3::Y * h * t + lean * t * t + sway * t.powi(3);
    let stem = Vec3::new(0.143, 0.224, 0.063);
    let mut start = 0.0_f32;
    for k in 0..35 {
        let q = k as f32 / 34.0;
        let end = if k == 34 {
            1.0
        } else {
            (start + (0.016 + 0.020 * (PI * q).sin())).min(0.997)
        };
        let tube_radius = r * (1.0 - 0.71 * q);
        let node = (0.026 / (h * (end - start).max(0.001))).clamp(0.06, 0.28);
        tube(
            mesh,
            id,
            6,
            sides,
            |u| center(start + u * (end - start)),
            |u, a| {
                tube_radius
                    * (1.0 - u * 0.018
                        + 0.14 * (-u / node).exp()
                        + 0.10 * (-(1.0 - u) / node).exp()
                        + 0.024 * (a * 3.0).sin())
            },
            |u, a| {
                stem * (0.93 + 0.15 * a.cos() + 0.10 * (u * 16.0).cos())
                    + Vec3::new(0.088, 0.056, 0.014) * (-u / node).exp()
            },
        );
        if k > 11 && k < 31 && k % (2 * skip) == 0 {
            let base = center(end);
            let heading = radial(phase + k as f32 * 2.399_963);
            let twig_l = 0.58 + (PI * q).sin() * 0.73;
            for pair in [-1.0, 1.0] {
                let d =
                    (heading + Vec3::Y * 0.28 + Vec3::Y.cross(heading) * pair * 0.30).normalize();
                let twig = |s: f32| {
                    base + d * s * twig_l
                        + Vec3::Y * (0.22 * s - 0.31 * s * s)
                        + sway * (0.17 * s * s)
                };
                tube(
                    mesh,
                    id,
                    5,
                    4,
                    twig,
                    |s, _| 0.012 * (1.0 - s * 0.87),
                    |_, _| stem * 0.69,
                );
                for l in (0..15).step_by(skip) {
                    let x = (l as f32 + 0.65) / 15.0;
                    let dir = (d * 0.52 + Vec3::Y.cross(d) * if l % 2 == 0 { -1.0 } else { 1.0 }
                        - Vec3::Y * 0.22)
                        .normalize();
                    blade(
                        mesh,
                        id,
                        twig(x),
                        dir,
                        0.29 - 0.065 * x,
                        0.031,
                        Vec3::new(0.096, 0.261, 0.052),
                        5,
                        0.35,
                    );
                }
            }
        }
        start = end;
    }
    // The visible mouth has separate inner and outer walls and an annular rim.
    let end = center(1.0);
    let bore = r * 0.29;
    let ring = |t: f32| end - Vec3::Y * (0.08 * t);
    tube(
        mesh,
        id,
        3,
        sides,
        ring,
        |_, _| bore * 0.70,
        |_, _| stem * 0.31,
    );
    tube(
        mesh,
        id,
        2,
        sides,
        |t| end + Vec3::Y * (0.006 * t),
        |t, _| bore * (1.0 - 0.30 * t),
        |_, _| stem * 0.73,
    );
}

fn vertex(mesh: &mut WaveWoodyMesh, id: u32, p: Vec3, n: Vec3, color: Vec3, transmission: f32) {
    mesh.vertices.push(PlantSurfaceVertex {
        position: p.to_array(),
        normal: n.to_array(),
        color: color.to_array(),
        transmission,
    });
    mesh.organ_ids.push(id);
}

#[allow(clippy::too_many_arguments)]
fn tube(
    mesh: &mut WaveWoodyMesh,
    id: u32,
    rows: usize,
    sides: usize,
    path: impl Fn(f32) -> Vec3,
    radius: impl Fn(f32, f32) -> f32,
    shade: impl Fn(f32, f32) -> Vec3,
) {
    let rows = rows.max(2);
    let base = mesh.vertices.len() as u32;
    let slope =
        |t: f32| (path((t + 0.002).min(1.0)) - path((t - 0.002).max(0.0))).normalize_or(Vec3::Y);
    let mut dir = slope(0.0);
    let mut frame = dir.any_orthonormal_vector();
    for i in 0..=rows {
        let t = i as f32 / rows as f32;
        let next = slope(t);
        frame = carry_normal(dir, next, frame);
        dir = next;
        let across = dir.cross(frame).normalize();
        for j in 0..sides {
            let angle = j as f32 * TAU / sides as f32;
            let n = frame * angle.cos() + across * angle.sin();
            vertex(
                mesh,
                id,
                path(t) + n * radius(t, angle),
                n,
                shade(t, angle),
                0.04,
            );
        }
    }
    let sides = sides as u32;
    for i in 0..rows as u32 {
        for j in 0..sides {
            let a = base + i * sides + j;
            let b = base + i * sides + (j + 1) % sides;
            mesh.indices
                .extend([a, b, a + sides, b, b + sides, a + sides]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn blade(
    mesh: &mut WaveWoodyMesh,
    id: u32,
    start: Vec3,
    dir: Vec3,
    len: f32,
    width: f32,
    color: Vec3,
    rows: usize,
    transmission: f32,
) {
    let side = Vec3::Y.cross(dir).normalize_or(Vec3::X);
    let normal = dir.cross(side).normalize_or(Vec3::Y);
    let base = mesh.vertices.len() as u32;
    for i in 0..=rows {
        let t = i as f32 / rows as f32;
        let profile = (PI * t).sin().max(0.0).powf(0.68);
        for across in [-1.0_f32, 0.0, 1.0] {
            let position = start
                + dir * len * t
                + side * across * width * (0.025 + 0.975 * profile)
                + normal * len * (0.14 * t - 0.23 * t * t - 0.085 * across * across * profile);
            let n = (normal + 0.24 * side * across + dir * (0.25 * t - 0.14)).normalize_or(normal);
            vertex(
                mesh,
                id,
                position,
                n,
                color * (0.86 + 0.23 * t + 0.08 * (1.0 - across.abs())),
                transmission,
            );
        }
    }
    for i in 0..rows as u32 {
        for j in 0..2 {
            let a = base + i * 3 + j;
            mesh.indices.extend([a, a + 3, a + 1, a + 1, a + 3, a + 4]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bamboo_tile_overlap_reuses_every_culm() {
        let left = bamboo_tile(12, [0, 0], 2.0);
        let right = bamboo_tile(12, [1, 0], 2.0);
        let overlap = |culm: &&BambooCulm| (6.0..10.0).contains(&culm.root_m.x);
        let l: Vec<_> = left.iter().filter(overlap).collect();
        let r: Vec<_> = right.iter().filter(overlap).collect();
        assert!(!l.is_empty());
        assert_eq!(l, r);
    }

    #[test]
    fn mangrove_structural_mesh_is_closed_and_contacts_the_sediment() {
        use std::collections::{BTreeMap, BTreeSet};
        for seed in [7, 73, 23_718] {
            let fixture = grow_woody(
                WaveWoodySpecies::RedMangrove,
                seed,
                WaveWoodyLod::Near,
                WaveWoodyPose::default(),
            );
            let mut edges = BTreeMap::<(u32, u32), u32>::new();
            let mut vertices = BTreeSet::new();
            for tri in fixture
                .indices
                .chunks_exact(3)
                .filter(|tri| tri.iter().all(|&i| fixture.organ_ids[i as usize] == 1))
            {
                vertices.extend(tri.iter().copied());
                for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                    *edges.entry((a.min(b), a.max(b))).or_default() += 1;
                }
            }
            assert!(edges.len() > 200, "missing welded scaffold for seed {seed}");
            assert!(
                edges.values().all(|&count| count == 2),
                "open collar for seed {seed}"
            );
            for (index, p) in fixture.ground_contacts.iter().enumerate() {
                assert!(
                    vertices.iter().any(|&v| {
                        let q = Vec3::from(fixture.vertices[v as usize].position);
                        let reach = if index == 0 { 0.31_f32 } else { 0.105_f32 };
                        q.distance_squared(*p) < reach.powi(2) && q.y <= 0.006
                    }),
                    "a root cap is floating for seed {seed}: {p:?}"
                );
            }
        }
    }

    #[test]
    fn all_woody_recipes_have_nested_cost_and_persistent_ground_contacts() {
        for species in WaveWoodySpecies::ALL {
            let rest = grow_woody(species, 7, WaveWoodyLod::Near, WaveWoodyPose::default());
            let moving = grow_woody(
                species,
                7,
                WaveWoodyLod::Near,
                WaveWoodyPose {
                    wind_mps: Vec3::new(7.0, 1.0, 2.0),
                    seconds: 1.45,
                    ..Default::default()
                },
            );
            let middle = grow_woody(species, 7, WaveWoodyLod::Middle, WaveWoodyPose::default());
            let far = grow_woody(species, 7, WaveWoodyLod::Far, WaveWoodyPose::default());
            assert!(
                rest.indices.len() > middle.indices.len()
                    && middle.indices.len() > far.indices.len()
            );
            assert_eq!(rest.ground_contacts, moving.ground_contacts);
            assert_eq!(rest.indices, moving.indices);
            assert_eq!(rest.organ_ids, moving.organ_ids);
            assert_ne!(rest.vertices, moving.vertices);
            assert!(rest.vertices.iter().all(
                |v| Vec3::from(v.position).is_finite() && Vec3::from(v.normal).length() > 0.98
            ));
            assert!(
                rest.indices
                    .iter()
                    .all(|&i| (i as usize) < rest.vertices.len())
            );
        }
    }
}
