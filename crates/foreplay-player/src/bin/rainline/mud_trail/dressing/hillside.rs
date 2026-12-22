// SPDX-License-Identifier: MPL-2.0

use foreplay_core::rock_forge::cook_rock_recipe;
use foreplay_ir::rock_recipe::{RockFormation, RockRecipe, RockWeathering, RockWeatheringKind};

use super::super::{HALF_WIDTH, ground, xz_at};
use super::{
    Mesh, ROCK, SEED, SeedTreeRng, TAU, Vec2, Vec3, Vertex, at_height, chip, fern, triangle,
};

// Separated masses leave room for runoff gullies and the vegetation that roots
// in their sheltered shoulders. Each entry spans the cut at a different elevation.
const OUTCROPS: &[(Vec2, f32, f32)] = &[
    (Vec2::new(37.0, 25.9), 3.7, 1.5),
    (Vec2::new(41.1, 24.8), 4.4, 1.9),
    (Vec2::new(46.2, 27.6), 4.9, 2.3),
    (Vec2::new(38.2, 32.8), 4.0, 1.8),
    (Vec2::new(42.3, 35.3), 5.5, 2.5),
    (Vec2::new(47.7, 33.1), 5.0, 2.3),
    (Vec2::new(37.4, 40.4), 3.6, 1.6),
    (Vec2::new(43.5, 42.8), 5.4, 2.1),
    (Vec2::new(48.6, 42.0), 4.8, 2.1),
    (Vec2::new(38.2, 47.0), 3.3, 1.7),
    (Vec2::new(44.7, 49.3), 4.3, 2.1),
    (Vec2::new(49.2, 51.7), 5.0, 2.4),
    (Vec2::new(39.0, 54.8), 4.1, 1.9),
    (Vec2::new(44.3, 57.3), 4.6, 2.1),
    (Vec2::new(48.0, 60.0), 4.2, 1.9),
    (Vec2::new(40.3, 61.8), 3.7, 1.8),
];

fn support(site: &super::Site, p: Vec2) -> f32 {
    site.road
        .sample_height(p)
        .unwrap_or_else(|| ground::terrain_height(p.x, p.y))
}

fn clear_of_trail(site: &super::Site, p: Vec2, radius: f32) -> bool {
    site.road.centerlines[0]
        .closest_sample(p)
        .is_some_and(|sample| sample.signed_dist < -(HALF_WIDTH + 0.44 + radius))
}

fn outcrop(
    site: &super::Site,
    mesh: &mut Mesh,
    center: Vec2,
    diameter: f32,
    height: f32,
    seed: u64,
) {
    let origin = at_height(center, support(site, center));
    let [_, runoff, talus] = ground::timber_hill_masks(center);
    let mut recipe = RockRecipe::preset(RockFormation::LayeredSandstone, diameter, height, seed);
    recipe.subdivisions = if diameter > 2.4 { 12 } else { 4 };
    recipe.geology_origin_m = origin.to_array();
    // Match the dominant plane in the terrain relief's bed coordinate.
    recipe.bedding_strike_deg = -69.0;
    recipe.bedding_dip_deg = 51.3;
    recipe.strata_spacing_m = Some(0.58);
    recipe.roundness = Some(0.13);
    recipe.weathering.push(RockWeathering {
        kind: RockWeatheringKind::Hydraulic,
        intensity: 0.42 + 0.48 * runoff,
        feature_scale_m: 0.29,
        azimuth_deg: 180.0,
        elevation_deg: -27.0,
        height_range_m: None,
    });
    let Ok(pieces) = cook_rock_recipe(&recipe) else {
        return;
    };
    for piece in pieces {
        let mut local = Mesh::default();
        local.vertices.reserve(piece.mesh.vertices.len());
        for rock in piece.mesh.vertices {
            let mut point = origin + piece.world_offset + rock.position;
            let p = Vec2::new(point.x, point.z);
            if !clear_of_trail(site, p, 0.0) {
                return;
            }
            // Continue the downhill skirt into the sampled terrain. Restrict
            // deformation to the base so a rut or rill cannot bury the crest.
            let footing = ((0.19 - rock.position.y / height) * 2.4).clamp(0.0, 1.0);
            if footing > 0.0 {
                point.y -= (point.y - support(site, p) + 0.085).max(0.0) * footing;
            }
            let [exposure, local_runoff, _] = ground::timber_hill_masks(p);
            let crust = (0.32 + talus * 0.57 + local_runoff * 0.46)
                * rock.normal.y.max(0.0)
                * (0.16 + rock.deposition * 0.84)
                * (1.0 - exposure * 0.45);
            let tint = Vec3::new(0.169, 0.148, 0.117)
                .lerp(Vec3::new(0.052, 0.083, 0.029), crust.clamp(0.0, 0.82))
                * (0.79 + 0.26 * rock.mineral + 0.24 * rock.strata)
                * (0.62 + 0.38 * rock.crevice_ao);
            local
                .vertices
                .push(Vertex::new(point, rock.normal, tint.to_array(), ROCK));
        }
        local.indices = piece.mesh.indices;
        mesh.append(local);
    }
}

fn tussock(mesh: &mut Mesh, root: Vec3, size: f32, rng: &mut SeedTreeRng) {
    let phase = rng.range_f32(0.0, TAU);
    for blade in 0..7 {
        let yaw = phase + blade as f32 * 2.399_96 + rng.range_f32(-0.22, 0.22);
        let axis = Vec3::new(yaw.cos(), 0.0, yaw.sin());
        let across = Vec3::new(-axis.z, 0.0, axis.x);
        let height = size * rng.range_f32(0.43, 1.12);
        let spread = size * rng.range_f32(0.22, 0.84);
        let base = root + axis * (0.028 * size);
        let bend = base + axis * (spread * 0.34) + Vec3::Y * (height * 0.63);
        let tip = base + axis * spread + Vec3::Y * height * rng.range_f32(0.71, 1.0);
        let half_width = across * size * rng.range_f32(0.027, 0.059);
        let tint = Vec3::new(0.064, 0.127, 0.032) * rng.range_f32(0.62, 1.44);
        triangle(
            mesh,
            [base, bend - half_width, bend + half_width],
            tint * 0.77,
            4,
        );
        triangle(mesh, [bend - half_width, tip, bend + half_width], tint, 4);
    }
}

pub(super) fn dress(site: &super::Site, mesh: &mut Mesh) {
    let mut rng = SeedTreeRng::from_seed(SEED ^ 0xe431_587c);
    let mut ditch_rng = SeedTreeRng::from_seed(SEED ^ 0x527c_631e);
    let line = &site.road.centerlines[0];
    for station in [10.9, 13.6, 16.2, 19.4, 22.6, 25.1, 28.2, 31.8] {
        let shoulder = ditch_rng.range_f32(3.30, 3.96);
        if let Some((p, _)) = xz_at(line, station, -shoulder) {
            let width = ditch_rng.range_f32(1.3, 2.2);
            let height = ditch_rng.range_f32(0.47, 0.93);
            outcrop(site, mesh, p, width, height, ditch_rng.next_u64());
        }
    }
    for &(center, diameter, height) in OUTCROPS {
        outcrop(site, mesh, center, diameter, height, rng.next_u64());
        // Joint fragments are concentrated downhill of their source bed.
        for _ in 0..4 {
            let p = center + Vec2::new(rng.range_f32(-2.6, 0.16), rng.range_f32(-2.7, 2.7));
            let size = rng.range_f32(0.38, 1.04);
            if clear_of_trail(site, p, size * 0.57) {
                outcrop(
                    site,
                    mesh,
                    p,
                    size,
                    size * rng.range_f32(0.29, 0.62),
                    rng.next_u64(),
                );
            }
        }
    }

    for _ in 0..780 {
        let p = Vec2::new(rng.range_f32(34.9, 51.4), rng.range_f32(23.0, 64.0));
        if !clear_of_trail(site, p, 0.46) {
            continue;
        }
        let [exposure, runoff, talus] = ground::timber_hill_masks(p);
        let inside_rock = OUTCROPS
            .iter()
            .any(|&(center, diameter, _)| p.distance_squared(center) < (diameter * 0.43).powi(2));
        if inside_rock {
            continue;
        }
        let root = at_height(p, support(site, p) - 0.026);
        if rng.chance(0.08 + 0.37 * talus + 0.24 * exposure) {
            let size = 0.042 + rng.next_f32().powf(1.6) * (0.11 + 0.20 * talus);
            // Small flakes are buried at the full footprint to avoid isolated
            // points suspended above the downhill side of the cut.
            let floor = [Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y]
                .into_iter()
                .map(|axis| support(site, p + axis * size * 0.68))
                .fold(root.y + 0.026, f32::min);
            chip(mesh, root.with_y(floor), size, runoff, &mut rng);
        }
        let pocket = (1.0 - exposure).powi(2) * site.normal(p).y.clamp(0.0, 1.0);
        if rng.chance(pocket * (0.18 + 0.29 * runoff)) {
            if p.x < 43.4 && rng.chance(0.52) {
                fern(mesh, root, rng.range_f32(0.31, 0.82), &mut rng);
            } else {
                let size = rng.range_f32(0.26, 0.60);
                tussock(mesh, root, size, &mut rng);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timber_hillside_dressing_reaches_crest_and_keeps_track_open() {
        let site = super::super::super::SITE
            .as_ref()
            .expect("cooked trail support");
        let mut mesh = Mesh::default();
        dress(site, &mut mesh);
        mesh.validate().expect("valid hillside dressing geometry");
        let mut exposed = [0; 3];
        let mut embedded = [0; 3];
        for v in &mesh.vertices {
            let [x, y, z] = v.position;
            let p = Vec2::new(x, z);
            assert!(clear_of_trail(site, p, -0.40), "dressing in track at {p}");
            if v.surface == ROCK {
                let tier = usize::from(x > 41.5) + usize::from(x > 46.0);
                let clearance = y - support(site, p);
                exposed[tier] += usize::from(clearance > 0.24);
                embedded[tier] += usize::from(clearance < -0.04);
            }
        }
        assert!(
            exposed.iter().all(|&count| count > 40),
            "exposed rock {exposed:?}"
        );
        assert!(
            embedded.iter().all(|&count| count > 40),
            "grounded rock {embedded:?}"
        );
        assert!(mesh.indices.len() / 3 < 61_000, "hillside triangle budget");
    }
}
