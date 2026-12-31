// SPDX-License-Identifier: MPL-2.0

use bevy_math::{Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_flora::{
    grow::grow,
    rng::Rng,
    species::{Crown, HAZEL, Species},
};

use super::{
    BARK, Mesh, Plant, SEED, TAU, add_blade, add_sedges, add_tree, put, scans, terrain_height,
};
use crate::rainline::mud_trail;

// Station and signed offset along the terrace, followed by canopy height.
// Close trunks frame the bends, leaving gaps between the larger groves.
const CANOPY: [(f32, f32, f32); 24] = [
    (5.4, -5.5, 9.7),
    (8.9, 5.0, 8.7),
    (10.0, -8.0, 9.0),
    (12.5, -4.6, 7.9),
    (12.1, 8.4, 10.3),
    (14.4, 12.8, 11.8),
    (15.9, -7.0, 10.5),
    (17.0, 4.7, 8.5),
    (18.4, 8.6, 12.0),
    (19.2, -11.6, 11.2),
    (20.9, -4.6, 9.3),
    (20.9, 13.6, 10.4),
    (22.5, 5.8, 10.9),
    (23.8, -8.1, 11.8),
    (25.3, 9.3, 9.1),
    (26.0, -12.9, 9.4),
    (26.8, -5.5, 8.9),
    (28.5, 5.8, 11.7),
    (29.3, 11.8, 12.3),
    (31.2, -9.1, 10.4),
    (32.8, 7.8, 10.9),
    (33.5, -5.9, 11.0),
    (34.1, 13.1, 11.9),
    (36.6, -11.5, 11.7),
];

// Damp pockets favor ferns and sorrel. Short sedge skirts connect neighboring
// pockets, with bare cuts and seeps exposed between the groups.
const POCKETS: [(f32, f32); 22] = [
    (3.1, -3.3),
    (4.6, 3.6),
    (6.7, -3.6),
    (7.9, 4.0),
    (9.3, -4.3),
    (10.8, 3.5),
    (12.2, -3.7),
    (13.5, 4.7),
    (15.6, -3.3),
    (16.4, 3.6),
    (17.6, 5.9),
    (18.9, -6.2),
    (20.0, 3.5),
    (21.5, -3.7),
    (22.6, 4.4),
    (24.9, -3.3),
    (25.3, 3.9),
    (27.1, 5.8),
    (28.1, -4.4),
    (30.5, 3.6),
    (32.3, -4.0),
    (34.0, 4.7),
];

const SAPLINGS: [(f32, f32); 10] = [
    (6.8, 4.5),
    (9.3, -4.8),
    (12.8, 4.6),
    (15.6, -5.2),
    (18.1, 6.2),
    (20.2, -5.6),
    (24.4, 4.7),
    (25.9, -6.1),
    (28.7, 8.0),
    (31.8, -4.7),
];

// Clumps on the steeper east cut, with exposed interspaces between them.
const CUT_BANK: [(f32, f32, f32); 5] = [
    (8.05, -4.25, 1.26),
    (11.45, -4.55, 1.50),
    (14.40, -4.15, 1.34),
    (18.15, -4.70, 1.49),
    (23.20, -4.20, 1.23),
];

struct Terrace {
    length: f32,
}

impl Terrace {
    fn at(&self, station: f32, lateral: f32) -> Option<Vec3> {
        let station = station.clamp(0.35, self.length - 0.35);
        let before = mud_trail::position_at(station - 0.35, 0.0)?;
        let after = mud_trail::position_at(station + 0.35, 0.0)?;
        let tangent = (after.xz() - before.xz()).normalize_or(Vec2::Y);
        let point =
            mud_trail::position_at(station, 0.0)?.xz() + Vec2::new(-tangent.y, tangent.x) * lateral;
        (!mud_trail::clears_flora(point)).then(|| support(point))
    }
}

fn support(point: Vec2) -> Vec3 {
    let y = mud_trail::support_height(point).unwrap_or_else(|| terrain_height(point.x, point.y));
    Vec3::new(point.x, y, point.y)
}

fn grade(xz: Vec2) -> Vec3 {
    let a = support(xz - Vec2::X * 0.16);
    let b = support(xz + Vec2::X * 0.16);
    let c = support(xz - Vec2::Y * 0.16);
    let d = support(xz + Vec2::Y * 0.16);
    (d - c).cross(b - a).normalize_or(Vec3::Y)
}

pub(super) fn dress(mesh: &mut Mesh, woodland: &scans::Woodland) -> Result<(), String> {
    let terrace = Terrace {
        length: mud_trail::route_length().ok_or("missing timber terrace for Flora")?,
    };
    let first = mesh.indices.len();
    canopy(mesh, woodland, &terrace, &mut Rng::new(SEED ^ 0x940c_732b));
    understory(mesh, &terrace, &mut Rng::new(SEED ^ 0xa246_8e13));
    ground_cover(mesh, woodland, &terrace, &mut Rng::new(SEED ^ 0x4f52_869b));
    let before_drifts = mesh.indices.len();
    cut_bank(mesh, woodland, &terrace, &mut Rng::new(SEED ^ 0x3788_457a));
    println!(
        "Rainline mud terrace Flora · {} triangles, {} on cut-bank drifts",
        (mesh.indices.len() - first) / 3,
        (mesh.indices.len() - before_drifts) / 3
    );
    Ok(())
}

fn canopy(mesh: &mut Mesh, woodland: &scans::Woodland, terrace: &Terrace, random: &mut Rng) {
    for (i, (station, lateral, height)) in CANOPY.into_iter().enumerate() {
        let station = station + random.range(-0.88, 0.88);
        if station > terrace.length + 1.4 {
            continue;
        }
        let Some(root) = terrace.at(station, lateral + random.range(-0.52, 0.52)) else {
            continue;
        };
        let tree = match i {
            0 | 1 | 5 => &woodland.beeches[1],
            _ => &woodland.beeches[2],
        };
        let size = height * random.range(0.91, 1.07) / scans::height(tree).max(1.0);
        let angle = random.range(0.0, TAU);
        let lean = random.range(-0.14, 0.13);
        let rotation = Quat::from_rotation_y(angle) * Quat::from_rotation_z(lean);
        let scale = Vec3::new(random.range(0.76, 1.12), 1.0, random.range(0.84, 1.15)) * size;
        let tint = Vec3::new(0.80, 0.89, 0.75) * random.range(0.67, 0.97);
        scans::place(mesh, tree, root - Vec3::Y * 0.14, rotation, scale, tint);
        if lateral.abs() < 6.0 {
            exposed_roots(mesh, root, size, random);
        }
    }
}

fn understory(mesh: &mut Mesh, terrace: &Terrace, random: &mut Rng) {
    let recipe = Species {
        height: (1.85, 2.72),
        crown: Crown::Ellipsoid,
        crown_base: 0.32,
        crown_radius: 0.44,
        points: 140,
        step: 0.14,
        leaf_len: 0.11,
        leaf_density: 32.0,
        leaf_summer: [0.050, 0.129, 0.029],
        ..HAZEL
    };
    let models = [0x2e4, 0x8cc, 0xacf].map(|key| grow(&recipe, SEED ^ key));
    for (i, (station, lateral)) in SAPLINGS.into_iter().enumerate() {
        let station = station + random.range(-0.58, 0.58);
        let lateral = lateral + random.range(-0.44, 0.52);
        let Some(root) = terrace.at(station, lateral) else {
            continue;
        };
        let scale = random.range(0.58, 1.17);
        let lean = random.range(-0.21, 0.21);
        let mut plant = Plant::place(root.x, root.z, scale, lean, random);
        plant.root = root - Vec3::Y * 0.06;
        add_tree(mesh, &models[i % models.len()], &recipe, plant, 2, 105);
    }
}

fn ground_cover(mesh: &mut Mesh, woodland: &scans::Woodland, terrace: &Terrace, random: &mut Rng) {
    for (i, (station, lateral)) in POCKETS.into_iter().enumerate() {
        let station = station + random.range(-0.31, 0.40);
        let outward = lateral.signum();
        let Some(root) = terrace.at(station, lateral) else {
            continue;
        };
        let green = Vec3::new(0.78, 0.86, 0.69) * random.range(0.67, 0.90);
        let fern = &woodland.ferns[random.below(woodland.ferns.len())];
        let size = random.range(0.65, 1.20);
        plant_scan(mesh, fern, root, size, green, random);

        if i % 3 == 0 {
            if let Some(point) = terrace.at(station + 0.58, lateral + 0.62 * outward) {
                plant_scan(mesh, fern, point, size * 0.67, green * 0.93, random);
            }
        }
        if matches!(i, 1 | 6 | 9 | 13 | 17)
            && let Some(point) = terrace.at(station - 0.25, lateral + 0.33 * outward)
        {
            let rock = &woodland.rocks[random.below(woodland.rocks.len())];
            let size = random.range(0.24, 0.44);
            scans::place(
                mesh,
                rock,
                point - Vec3::Y * (0.46 * size),
                Quat::from_rotation_y(random.range(0.0, TAU)),
                Vec3::new(1.24, 0.8, 0.94) * size,
                Vec3::new(0.64, 0.71, 0.54),
            );
        }

        for _ in 0..4 {
            let offset = lateral + outward * random.range(-0.48, 1.08);
            let Some(point) = terrace.at(station + random.range(-0.78, 0.98), offset) else {
                continue;
            };
            let herb = &woodland.herbs[random.below(woodland.herbs.len())];
            let size = random.range(1.20, 1.85);
            plant_scan(mesh, herb, point, size, green * 0.92, random);
        }
        for _ in 0..11 {
            let offset = lateral + outward * random.range(-0.78, 1.24);
            let Some(point) = terrace.at(station + random.range(-1.44, 1.38), offset) else {
                continue;
            };
            let height = random.range(0.12, 0.39);
            let blades = random.range(5.0, 10.0) as usize;
            add_sedges(mesh, point - Vec3::Y * 0.018, height, blades, random);
        }
        leaf_litter(mesh, terrace, station, lateral, random);
    }
}

fn cut_bank(mesh: &mut Mesh, woodland: &scans::Woodland, terrace: &Terrace, random: &mut Rng) {
    for (station, lateral, scale) in CUT_BANK {
        let green = Vec3::new(0.73, 0.85, 0.67) * random.range(0.82, 1.0);
        for (along, out, size, variant) in [
            (0.0, 0.0, 1.0, 1),
            (-0.55, -0.42, 0.69, 0),
            (0.53, 0.12, 0.72, 3),
        ] {
            let along = station + along + random.range(-0.11, 0.12);
            let out = lateral + out + random.range(-0.08, 0.07);
            let Some(root) = terrace.at(along, out) else {
                continue;
            };
            let fern = &woodland.ferns[variant % woodland.ferns.len()];
            plant_scan(mesh, fern, root, size * scale, green, random);
        }
        for _ in 0..5 {
            let along = station + random.range(-0.84, 0.91);
            let out = lateral + random.range(-0.68, 0.35);
            if let Some(root) = terrace.at(along, out) {
                add_sedges(mesh, root, random.range(0.22, 0.47), 8, random);
            }
        }
    }
}

fn plant_scan(
    mesh: &mut Mesh,
    source: &Mesh,
    root: Vec3,
    size: f32,
    color: Vec3,
    random: &mut Rng,
) {
    let normal = Vec3::Y.lerp(grade(root.xz()), 0.26).normalize();
    let rotation =
        Quat::from_rotation_arc(Vec3::Y, normal) * Quat::from_rotation_y(random.range(0.0, TAU));
    let sink = (scans::height(source) * size * 0.13).clamp(0.004, 0.046);
    scans::place(
        mesh,
        source,
        root - Vec3::Y * sink,
        rotation,
        Vec3::new(size, size * random.range(0.68, 1.03), size),
        color,
    );
}

fn leaf_litter(mesh: &mut Mesh, terrace: &Terrace, station: f32, lateral: f32, random: &mut Rng) {
    for _ in 0..23 {
        let along = station + random.range(-1.23, 1.14);
        let offset = lateral + lateral.signum() * random.range(-1.12, 0.74);
        let Some(root) = terrace.at(along, offset) else {
            continue;
        };
        let normal = grade(root.xz());
        let angle = random.range(0.0, TAU);
        let direction = Vec3::new(angle.cos(), 0.0, angle.sin());
        let axis = (direction - normal * direction.dot(normal)).normalize_or(Vec3::X);
        let length = random.range(0.045, 0.117);
        let color = Vec3::new(0.092, 0.051, 0.024).lerp(Vec3::new(0.193, 0.116, 0.046), random.f());
        add_blade(
            mesh,
            root + Vec3::Y * 0.019,
            axis,
            normal,
            length,
            length * random.range(0.15, 0.25),
            random.range(-0.20, 0.04),
            color,
        );
    }
}

fn exposed_roots(mesh: &mut Mesh, trunk: Vec3, size: f32, random: &mut Rng) {
    for branch in 0..4 {
        let angle = TAU * branch as f32 / 4.0 + random.range(-0.50, 0.50);
        let along = Vec2::new(angle.cos(), angle.sin());
        let across = Vec2::new(-along.y, along.x);
        let length = random.range(0.64, 1.58) + 0.32 * size;
        let width = random.range(0.095, 0.16);
        let sweep = random.range(-0.34, 0.36);
        let origin = trunk.xz();
        let point_at = |t: f32| origin + along * (0.055 + length * t) + across * (sweep * t * t);
        let safe_steps = (1..=7)
            .take_while(|i| !mud_trail::clears_flora(point_at(*i as f32 / 7.0)))
            .count();
        if safe_steps < 3 {
            continue;
        }
        let base = mesh.vertices.len() as u32;
        for row in 0..=safe_steps {
            let p = point_at(row as f32 / 7.0);
            let t = row as f32 / safe_steps as f32;
            for side in [-1.0, -0.44, 0.0, 0.49, 1.0_f32] {
                let xz = p + across * (side * width * (1.0 - t * 0.91));
                let rise = ((1.0 - t).powf(1.8) * (0.2 + width) + 0.040 * (t * 13.0).sin().abs())
                    * (1.0 - side * side)
                    * (1.0 - t);
                let normal = (grade(xz) + Vec3::new(across.x, 0.0, across.y) * side * 0.76)
                    .normalize_or(Vec3::Y);
                let tint = Vec3::new(0.091, 0.064, 0.035).lerp(Vec3::new(0.065, 0.085, 0.033), t);
                put(
                    mesh,
                    support(xz) + Vec3::Y * (rise - 0.018),
                    normal,
                    tint,
                    BARK,
                );
            }
            if row == 0 {
                continue;
            }
            for i in 0..4 {
                let a = base + (row as u32 - 1) * 5 + i;
                mesh.indices.extend([a, a + 1, a + 5, a + 1, a + 6, a + 5]);
            }
        }
    }
}
