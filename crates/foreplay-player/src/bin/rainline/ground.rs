// SPDX-License-Identifier: MPL-2.0

use super::{Mesh, Vertex};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_core::rock_forge::{WeatheredRock, cook_rock_recipe};
use foreplay_core::seed_tree_pcg::{SeedTreeRng, splitmix64};
use foreplay_ir::rock_recipe::{RockFormation, RockRecipe};
use std::sync::LazyLock;

mod cliff;
mod river_boulder;
mod timber_hill;

pub use river_boulder::RiverBoulder;
pub(super) use timber_hill::timber_hill_masks;

pub fn river_x(z: f32) -> f32 {
    (z * 0.056).sin() * 3.5
}

pub fn river_surface(z: f32) -> f32 {
    let upstream = 1.0 - smooth(-22.8, -21.7, z);
    0.91 - z * 0.0125 + upstream * 3.48
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn noise(x: f32, z: f32) -> f32 {
    let i = x.floor() as i32;
    let j = z.floor() as i32;
    let tx = smooth(0., 1., x - x.floor());
    let tz = smooth(0., 1., z - z.floor());
    let h = |a: i32, b: i32| {
        (splitmix64(((a as u32 as u64) << 32) | b as u32 as u64) >> 40) as f32 / 16777216.
    };
    let low = h(i, j) * (1. - tx) + h(i + 1, j) * tx;
    let high = h(i, j + 1) * (1. - tx) + h(i + 1, j + 1) * tx;
    low * (1. - tz) + high * tz
}

/// Meter-scale beds, downhill rills and smaller weathered knobs on the timber
/// hillside. The trail cook samples this same field for its exposed cut.
pub(super) fn timber_bank_relief(x: f32, z: f32) -> f32 {
    let deformation = noise(x * 0.20 + 13.0, z * 0.27 - 4.0) - 0.5;
    let bed = (x * 1.62 + z * 0.49 + 2.7 * deformation).sin();
    let seams = 0.32 * bed * bed.abs() * (0.55 + 0.45 * noise(x * 0.51, z * 0.62));
    let channel = (z * 1.26 + x * 0.42 + 3.7 * deformation).sin().abs();
    let rill = (1.0 - smooth(0.08, 0.47, channel)) * (0.18 + 0.20 * noise(x * 0.43, z * 0.19));
    let blocks = 0.62 * (noise(x * 0.42, z * 0.64) - 0.48);
    let smaller = 0.21 * (noise(x * 1.09, z * 1.24) - 0.5);
    blocks + seams + smaller - rill
}

/// Expose dipping beds and carve runoff gullies between the ditch and the first
/// outcrops. The grader and material use the same road-relative cross section.
pub(super) fn timber_cut_weathering(p: Vec2, uphill_m: f32) -> (f32, f32) {
    let bank = smooth(2.55, 3.5, uphill_m) * (1.0 - smooth(5.9, 8.4, uphill_m));
    let cut = bank * smooth(26.0, 33.0, p.y) * (1.0 - smooth(58.0, 63.0, p.y));
    let warp = noise(p.x * 0.34 + 9.4, p.y * 0.27 - 12.5);
    let runout = noise(uphill_m * 0.41 + 5.7, p.y * 0.37 + (warp - 0.5) * 0.34);
    let gully = 1.0 - smooth(0.03, 0.27, (runout - 0.38).abs());
    let bed = (0.53 * uphill_m + 0.17 * p.y + 0.51 * (warp - 0.5)).rem_euclid(1.0);
    let joint = noise(p.x * 0.84 - p.y * 0.12, p.y * 0.66 + 17.1);
    let hard = smooth(0.21, 0.72, 0.47 * warp + 0.53 * joint);
    let riser = smooth(0.33, 0.68, bed) - bed;
    let relief = (0.46 + 0.82 * hard) * riser + 0.40 * (warp - 0.5) - 0.45 * gully;
    let exposure = (0.24 + hard * 0.57 + 0.23 * gully).min(1.0);
    (cut * relief, cut * exposure)
}

fn unweathered_height(x: f32, z: f32) -> f32 {
    let center = river_x(z);
    let distance = (x - center).abs();
    let channel_edge = 3.65 + (z * 0.155).sin() * 0.56 + noise(z * 0.17, 61.) * 0.76;
    let edge = smooth(channel_edge - 1.35, channel_edge + 1.6, distance);
    let side = if x < center { 1.0 } else { 0.60 };
    let shelf = smooth(5.3, 15.0, distance);
    let rise = smooth(15., 31., distance) * side * (4.3 + 4.3 * noise(x * 0.064, z * 0.052));
    let upland = smooth(23., 45., distance) * side * (7.7 + 6.4 * noise(x * 0.04, z * 0.051));
    let folds = (noise(x * 0.121, z * 0.138) - 0.35) * (0.25 + 1.95 * shelf);
    let banks = edge * (1.56 + 0.74 * shelf + rise + upland + folds);
    let channel_detail = (noise(x * 0.48, z * 0.37) - 0.37) * 0.34;
    let upstream_wall = smooth(-46., -59., z) * smooth(5., 23., distance) * 5.;
    // Preserve the sharp bed drop inside the gorge. Outside it the land rises
    // over a longer distance, with a diagonal bedding transition across each bank.
    let plateau = 1.0 - smooth(-38.0 + x * 0.20, -17.0 + x * 0.20, z);
    let outside = smooth(4.4, 11.2, distance);
    let regional_waterline = 0.91 - z * 0.0125 + 3.48 * plateau;
    let datum = river_surface(z) * (1.0 - outside) + regional_waterline * outside;
    let erosion = outside * (noise(x * 0.37, z * 0.28) - 0.44) * 0.54;
    let timber = smooth(36.0, 42.0, x) * smooth(25.0, 33.0, z);
    datum - 1.08
        + banks
        + upstream_wall
        + channel_detail
        + erosion
        + timber * timber_bank_relief(x, z)
}

pub fn terrain_height(x: f32, z: f32) -> f32 {
    unweathered_height(x, z) + timber_hill::weathered_relief(Vec2::new(x, z))
}

fn terrain_normal(x: f32, z: f32) -> Vec3 {
    let s = 0.14;
    Vec3::new(
        super::road::ground_height(x - s, z) - super::road::ground_height(x + s, z),
        s * 2.0,
        super::road::ground_height(x, z - s) - super::road::ground_height(x, z + s),
    )
    .normalize_or(Vec3::Y)
}

fn road_skin_clearance(x: f32, z: f32) -> f32 {
    static ROUTE: LazyLock<Vec<Vec3>> = LazyLock::new(|| super::road::route().unwrap_or_default());
    if !(-26.0..=28.0).contains(&x)
        || !(-13.0..=45.0).contains(&z)
        || ((z - 20.0).abs() < 3.0 && (x - river_x(20.0)).abs() < 4.8)
    {
        return 0.;
    }
    let p = Vec2::new(x, z);
    let mut min_dist_sq = f32::INFINITY;
    for pair in ROUTE.windows(2) {
        let a = Vec2::new(pair[0].x, pair[0].z);
        let b = Vec2::new(pair[1].x, pair[1].z);
        let segment = b - a;
        let t = (p - a).dot(segment) / segment.length_squared().max(0.001);
        if (0.0..=1.0).contains(&t) {
            min_dist_sq = min_dist_sq.min(p.distance_squared(a + segment * t));
        }
    }
    // Inset only the coarse background renderer beneath the cooked road mesh.
    // The detailed strip and native support keep the authored elevation.
    0.42 * (1.0 - smooth(1.35, 2.02, min_dist_sq.sqrt()))
}

pub fn surface_vertex(x: f32, z: f32) -> Vertex {
    let n = terrain_normal(x, z);
    let y = super::road::ground_height(x, z) - road_skin_clearance(x, z);
    let wet = (1.0 - smooth(-0.15, 1.7, y - river_surface(z)))
        * (1.0 - smooth(4.0, 8.0, (x - river_x(z)).abs()));
    let coarse = noise(x * 0.46, z * 0.42);
    let grass = (smooth(0.40, 0.90, n.y) * (0.12 + 0.78 * coarse)) * (1.0 - wet * 0.58);
    let sediment = Vec3::new(0.154, 0.113, 0.073).lerp(Vec3::new(0.082, 0.079, 0.064), wet);
    let green = Vec3::new(0.073, 0.117, 0.044);
    let rgb = sediment.lerp(green, grass) * (0.82 + 0.33 * coarse);
    let mut vertex = Vertex::new(Vec3::new(x, y, z), n, rgb.to_array(), 0);
    vertex.hinge = timber_hill_masks(Vec2::new(x, z));
    vertex
}

fn sheet(cutouts: &[[Vec2; 2]]) -> Mesh {
    const NX: usize = 205;
    const NZ: usize = 269;
    let mut mesh = Mesh::default();
    mesh.vertices.reserve(NX * NZ);
    for j in 0..NZ {
        let z = j as f32 * 0.5 - 68.;
        for i in 0..NX {
            let x = i as f32 * 0.5 - 49.;
            mesh.vertices.push(surface_vertex(x, z));
        }
    }
    for z in 0..NZ - 1 {
        for x in 0..NX - 1 {
            let cell = Vec2::new(x as f32 * 0.5 - 49.0, z as f32 * 0.5 - 68.0);
            if cutouts.iter().any(|[min, max]| {
                cell.cmpge(*min).all() && (cell + Vec2::splat(0.5)).cmple(*max).all()
            }) {
                continue;
            }
            let a = (z * NX + x) as u32;
            let b = a + NX as u32;
            mesh.indices
                .extend_from_slice(&[a, b, a + 1, b, b + 1, a + 1]);
        }
    }
    mesh
}

fn rock(
    mesh: &mut Mesh,
    seed: u64,
    base: Vec3,
    extent: Vec3,
    angle: f32,
    wet: f32,
    detail: u8,
) -> Result<(), String> {
    let geo = WeatheredRock {
        seed,
        radius: 1.,
        height: 1.,
        subdivisions: detail,
        pin_front: false,
    }
    .build()
    .map_err(|err| format!("rock generation: {err:?}"))?;
    let orientation = Quat::from_rotation_y(angle);
    let base_index = mesh.vertices.len() as u32;
    for v in geo.vertices {
        let point = base + orientation * (v.position * extent);
        let normal = (orientation * (v.normal / extent)).normalize_or(Vec3::Y);
        let seam = 0.92 + 0.08 * (point.y * 9.5 + point.x * 1.2).sin().abs();
        let top = (v.deposition * normal.y.max(0.) * 0.70).clamp(0., 0.55);
        let stone = Vec3::new(0.224, 0.208, 0.182).lerp(Vec3::new(0.086, 0.113, 0.102), wet * 0.67);
        let moss = Vec3::new(0.066, 0.132, 0.049);
        let tint = stone.lerp(moss, top) * ((0.86 + v.mineral * 0.26) * seam);
        mesh.vertices
            .push(Vertex::new(point, normal, tint.to_array(), 1));
    }
    mesh.indices
        .extend(geo.indices.into_iter().map(|index| index + base_index));
    Ok(())
}

/// Where the granite boulder stands.
pub const GRANITE_AT: Vec2 = Vec2::new(3.9, -3.0);

/// RockForge's granite boulder on the bank below the hornbeam, whole and close to the path:
/// the rock to look at rain on. Surface 76; the look is `rock_look` in environment.wgsl.
/// `uv` = bed and freshness, `hinge` = openness, height above the ground, 0.
pub fn granite_boulder() -> Result<Mesh, String> {
    use foreplay_quarry::{Lithology, StoneSpec, quarry};
    let spec = StoneSpec {
        cells: 144,
        wear: 0.6,
        buried: 0.3,
        chips: 4,
        cracks: 1,
        steps: 1,
        ..StoneSpec::new(Lithology::Granite, Vec3::new(1.15, 0.85, 0.95), 11)
    };
    let mut rock = quarry(&spec)?;
    let lod = rock.lods.swap_remove(0);
    let foot = GRANITE_AT.extend(terrain_height(GRANITE_AT.x, GRANITE_AT.y));
    let base = Vec3::new(foot.x, foot.z, foot.y);
    let vertices = lod
        .vertices
        .iter()
        .map(|v| {
            let p = Vec3::from(v.pos);
            let mut out = Vertex::new(base + p, Vec3::from(v.normal).normalize_or(Vec3::Y), [0.2; 3], 76).with_uv(v.uv[0], v.uv[1]);
            out.hinge = [v.aux, p.y, 0.0];
            out
        })
        .collect();
    let mesh = Mesh { vertices, indices: lod.indices };
    mesh.validate()?;
    Ok(mesh)
}

/// Cook the exact meshes shared by the visible reach and Neptune's crest raster.
pub fn river_obstacles() -> Result<[Mesh; 2], String> {
    let cook =
        |z: f32, lateral: f32, diameter: f32, emergence: f32, seed: u64| -> Result<Mesh, String> {
            let x = river_x(z) + lateral;
            let bed = terrain_height(x, z);
            let crest = river_surface(z) + emergence;
            let height = (crest - bed + 0.20).max(0.25);
            let mut recipe = RockRecipe::preset(RockFormation::RiverCobble, diameter, height, seed);
            recipe.subdivisions = 8;
            let mut parts =
                cook_rock_recipe(&recipe).map_err(|error| format!("river rock: {error:?}"))?;
            let rock = parts
                .pop()
                .ok_or("river rock cook returned an empty mesh")?
                .mesh;
            let low = rock
                .vertices
                .iter()
                .map(|vertex| vertex.position.y)
                .fold(f32::INFINITY, f32::min);
            let high = rock
                .vertices
                .iter()
                .map(|vertex| vertex.position.y)
                .fold(f32::NEG_INFINITY, f32::max);
            if !(high - low > 1e-4) {
                return Err("river rock cook returned a flat obstacle".into());
            }
            let y_scale = height / (high - low);
            let stage = river_surface(z);
            let rock_mesh = Mesh {
                vertices: rock
                    .vertices
                    .iter()
                    .map(|vertex| {
                        let mut point = vertex.position;
                        point.x += x;
                        point.z += z;
                        point.y = crest + (point.y - high) * y_scale;
                        let normal =
                            (vertex.normal / Vec3::new(1.0, y_scale, 1.0)).normalize_or(Vec3::Y);
                        let moisture = (1.0 - (point.y - stage).max(0.0) * 3.5).clamp(0.0, 1.0);
                        let color = Vec3::new(0.23, 0.21, 0.19)
                            .lerp(Vec3::new(0.086, 0.105, 0.097), moisture * 0.74)
                            * (0.86 + vertex.mineral * 0.25);
                        Vertex::new(point, normal, color.to_array(), 1)
                    })
                    .collect(),
                indices: rock.indices,
            };
            rock_mesh.validate()?;
            Ok(rock_mesh)
        };
    Ok([
        cook(
            river_boulder::STATION_M,
            river_boulder::CHANNEL_OFFSET_M,
            1.9,
            0.46,
            1283,
        )?,
        cook(-10.0, -1.65, 1.65, -0.16, 1284)?,
    ])
}

pub fn build(cutouts: &[[Vec2; 2]]) -> Result<Mesh, String> {
    let mut mesh = sheet(cutouts);
    let overlaps_cutout = |center: Vec2, radius: f32| {
        cutouts.iter().any(|[low, high]| {
            (center + Vec2::splat(radius)).cmpge(*low).all()
                && (center - Vec2::splat(radius)).cmple(*high).all()
        })
    };
    cliff::build(&mut mesh)?;
    let mut rng = SeedTreeRng::from_seed(0xa11e_be72_059a_4435);
    let mut talus = SeedTreeRng::from_seed(851203);
    for center in [-47.5, -39.4, -30.2, -24.7, -19.7] {
        for _ in 0..7 {
            let z = center + talus.range_f32(-1.9, 1.9);
            let x = river_x(z) - talus.range_f32(4.4, 6.9);
            let width = talus.range_f32(0.32, 1.18);
            let center = Vec3::new(x, terrain_height(x, z) - 0.20 * width, z);
            let form = Vec3::new(width, width * talus.range_f32(0.40, 0.91), width * 1.20);
            rock(
                &mut mesh,
                talus.next_u64(),
                center,
                form,
                talus.range_f32(-3.14, 3.14),
                0.61,
                8,
            )?;
        }
    }
    // The spillway's layered rock shelves run to both shoulders and leave the plunge pool open.
    for i in 0..13 {
        let lateral = i as f32 * 0.78 - 4.68;
        let z = -22.9 + rng.range_f32(-0.46, 0.35);
        let x = river_x(z) + lateral;
        let bottom = terrain_height(x, z) - 0.55;
        let height = if lateral.abs() < 3.0 { 0.90 } else { 2.55 };
        rock(
            &mut mesh,
            rng.next_u64(),
            Vec3::new(x, bottom, z),
            Vec3::new(0.95, height, 1.20),
            rng.range_f32(-0.37, 0.40),
            0.84,
            8,
        )?;
    }
    for i in 0..258 {
        let z = rng.range_f32(-59., 61.);
        if (15. ..30.).contains(&z) {
            continue;
        }
        let side = if i % 2 == 0 { -1. } else { 1. };
        let bank = rng.range_f32(2.6, 9.8);
        let x = river_x(z) + side * bank;
        let blend = rng.next_f32().powf(2.4);
        let radius = 0.10 + blend * 1.63;
        let y = terrain_height(x, z) - radius * 0.25;
        let h = radius * rng.range_f32(0.39, 1.28);
        let length = radius * rng.range_f32(0.67, 1.67);
        let seed = rng.next_u64();
        let yaw = rng.range_f32(-3.14, 3.14);
        if overlaps_cutout(Vec2::new(x, z), radius.max(length)) {
            continue;
        }
        rock(
            &mut mesh,
            seed,
            Vec3::new(x, y, z),
            Vec3::new(radius, h, length),
            yaw,
            1. - smooth(3.0, 8.0, bank),
            if radius > 0.7 { 6 } else { 4 },
        )?;
    }
    // Graded, partly embedded creek gravel provides a distinct near-shore scale
    // between the weathered banks and hero boulders.
    for i in 0..920 {
        let z = rng.range_f32(-57., 56.);
        if (14.5..29.5).contains(&z) {
            continue;
        }
        let bank = rng.range_f32(3.20, 6.65);
        let side = if i % 2 == 0 { -1. } else { 1. };
        let x = river_x(z) + side * bank;
        if rng.next_f32() > 0.30 + 0.64 * noise(x * 0.74, z * 0.45) {
            continue;
        }
        let radius = 0.028 + rng.next_f32().powf(3.3) * 0.238;
        let y = terrain_height(x, z) - radius * 0.16;
        let h = radius * rng.range_f32(0.38, 0.72);
        let length = radius * rng.range_f32(0.70, 1.43);
        let seed = rng.next_u64();
        let yaw = rng.range_f32(-3.1, 3.1);
        if overlaps_cutout(Vec2::new(x, z), radius.max(length)) {
            continue;
        }
        rock(
            &mut mesh,
            seed,
            Vec3::new(x, y, z),
            Vec3::new(radius, h, length),
            yaw,
            0.83,
            2,
        )?;
    }
    Ok(mesh)
}

fn fallen_branch(mesh: &mut Mesh, xz: Vec2, yaw: f32, length: f32, radius: f32) {
    let direction = Vec2::new(yaw.cos(), yaw.sin());
    let mut last = [0u32; 12];
    for ring in 0..=24 {
        let t = ring as f32 / 24.0;
        let point = xz
            + direction * (length * t)
            + Vec2::new(-direction.y, direction.x) * (t * 3.1).sin() * 0.21;
        let diameter = radius * (1.0 - 0.56 * t);
        let y = terrain_height(point.x, point.y) + diameter * 0.64 + 0.16 * (t * 3.14).sin();
        let center = Vec3::new(point.x, y, point.y);
        let side = Vec3::new(direction.y, 0., -direction.x);
        let mut here = [0u32; 12];
        for column in 0..12 {
            let angle = column as f32 * (std::f32::consts::TAU / 12.);
            let (sn, cs) = angle.sin_cos();
            let n = side * sn + Vec3::Y * cs;
            let seam =
                1.0 + 0.13 * (angle * 5.0 + t * 11.1).sin() + 0.07 * (angle * 7.0 - t * 29.0).sin();
            let spread = if ring == 24 {
                diameter * seam * (0.50 + 0.45 * (angle * 7.7).sin().abs())
            } else {
                diameter * seam
            };
            let bark = Vec3::new(0.105, 0.074, 0.046).lerp(
                Vec3::new(0.070, 0.103, 0.049),
                (cs * 0.42 + noise(point.x, point.y) * 0.56).clamp(0.0, 1.0),
            );
            here[column] = mesh.vertices.len() as u32;
            mesh.vertices
                .push(Vertex::new(center + spread * n, n, bark.to_array(), 3));
        }
        if ring > 0 {
            for i in 0..12 {
                let j = (i + 1) % 12;
                mesh.indices
                    .extend([last[i], here[i], last[j], last[j], here[i], here[j]]);
            }
        }
        if ring == 24 {
            let center_i = mesh.vertices.len() as u32;
            mesh.vertices.push(Vertex::new(
                center,
                Vec3::new(direction.x, 0.0, direction.y),
                [0.125, 0.091, 0.061],
                3,
            ));
            for i in 0..12 {
                mesh.indices.extend([here[i], center_i, here[(i + 1) % 12]]);
            }
        }
        last = here;
    }
}

// Photogrammetry is an accent along the walk. The cliffs and live water
// collider continue to be authored by RockForge and the local strata fields.
pub(super) fn rock_cut(mesh: &mut Mesh, ferns: &[Mesh]) -> Result<(), String> {
    cliff::build(mesh)?;
    cliff::dress(mesh, ferns);
    Ok(())
}

pub fn dress(mesh: &mut Mesh, rocks: &[Mesh], ferns: &[Mesh]) {
    cliff::dress(mesh, ferns);
    fallen_branch(mesh, Vec2::new(7.8, -10.1), -0.98, 5.35, 0.37);
    fallen_branch(mesh, Vec2::new(-10.2, -1.4), -1.28, 5.15, 0.29);
    fallen_branch(mesh, Vec2::new(10.4, -30.9), 0.56, 4.25, 0.24);
    let groups = [
        (6.9, 3.3, 1.02),
        (5.9, 1.2, 1.0),
        (7.7, -6.7, 1.22),
        (6.8, -9.8, 1.12),
        (7.9, -15.0, 1.32),
        (4.25, -18.2, 1.09),
        (-7.7, -15.4, 1.08),
        (-6.9, -12.5, 1.07),
        (-7.55, -6.7, 0.96),
        (-8.9, 14.1, 1.14),
        (-10.5, 29.0, 1.16),
        (8.9, 15.5, 1.03),
    ];
    let mut rng = SeedTreeRng::from_seed(440216914);
    for (i, (x, z, hero_size)) in groups.into_iter().enumerate() {
        for j in 0..5 {
            let x = x + if j == 0 {
                0.
            } else {
                rng.range_f32(-1.30, 1.30)
            };
            let z = z + if j == 0 {
                0.
            } else {
                rng.range_f32(-1.08, 1.08)
            };
            let size = if j == 0 {
                hero_size
            } else {
                rng.range_f32(0.32, 0.65)
            };
            let rock = &rocks[(i + j * 2) % rocks.len()];
            let rotation = Quat::from_rotation_y(rng.range_f32(-3.1, 3.1))
                * Quat::from_rotation_x(rng.range_f32(-0.13, 0.13));
            let scale = Vec3::new(size * 1.12, size * 0.90, size);
            let reach = rock
                .vertices
                .iter()
                .map(|v| {
                    let extent = rotation * (Vec3::from_array(v.position) * scale);
                    Vec2::new(extent.x, extent.z).length_squared()
                })
                .fold(0.0_f32, f32::max)
                .sqrt();
            // Nobody leaves a boulder in the road: it lies beside it.
            let Vec2 { x, y: z } = super::road::beside_road(Vec2::new(x, z), reach);
            if !super::road::scan_clears_paved_road(Vec2::new(x, z), || reach) {
                continue;
            }
            let y = super::road::ground_height(x, z);
            super::scans::place(
                mesh,
                rock,
                Vec3::new(x, y - 0.09 * size, z),
                rotation,
                scale,
                Vec3::new(0.79, 0.87, 0.82),
            );
        }
    }
}
