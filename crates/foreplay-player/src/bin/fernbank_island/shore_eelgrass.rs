// SPDX-License-Identifier: MPL-2.0

//! Surf Cove eelgrass meadow for the clear-shallows foreground.
//!
//! Presentation only: these instances ride the existing instanced grass
//! pipeline and never enter `ShoreSim`, checkpoints or any gameplay state.
//! A negative `tint_seed` tags the species while `abs(tint_seed)` stays the
//! colour seed, so the 32-byte `GrassInstance` layout, upload and renderer are
//! unchanged. `vs_grass` swaps the land breeze for a slow alongshore current
//! bend and `fs_grass` adds the submerged blade palette and lighting.

use std::f32::consts::TAU;
use std::sync::OnceLock;

use bevy_math::{Vec2, Vec3};

use crate::fernbank_island::pcg_flora::GrassInstance;
use crate::fernbank_island::rocky_shore_sim::bed_height;
use crate::fernbank_island::types::SURF_COVE_POS;

use super::{camp_clearance, cell_hash, smoothstep, uniform, value_noise};

/// Local Surf Cove domain in metres before `SURF_COVE_POS` is added. This is
/// the clear-shallows camera-4 neighbourhood, not the whole cove.
const X_MIN: f32 = -14.0;
const X_MAX: f32 = 14.0;
const Z_MIN: f32 = -14.0;
const Z_MAX: f32 = 1.0;

/// Mean-sea-level substrate window. Roots outside this band are either too
/// near-dry or deeper than the clear-shallows bed we are dressing.
const DRY_DEPTH: f32 = 0.12;
const DEEP_DEPTH: f32 = 1.5;

/// Shoot height above the root after scaling (0.42–0.95 m), the tallest blade
/// in the shared 6-blade `grass_tuft` mesh (0.72 mesh units), and the headroom
/// kept between that blade tip and the mean sea surface.
const HEIGHT_MIN: f32 = 0.42;
const HEIGHT_MAX: f32 = 0.95;
const TALLEST_BLADE_UNITS: f32 = 0.72;
const SURFACE_MARGIN: f32 = 0.05;
/// Root seating in the sand, 1–2 cm (0.02 m), matching the land meadow.
const ROOT_SINK: f32 = 0.02;

/// Species-tag encoding: tint_seed = -(TINT_FLOOR + TINT_SPAN * seed).
const TINT_FLOOR: f32 = 0.25;
const TINT_SPAN: f32 = 0.75;

/// Jittered candidate lattice (metres). 0.24 m with the two-scale cluster
/// field, a near-camera density boost and the look-dev density scale yields
/// roughly 340 instances, about three quarters inside the camera-4 band.
const SPAWN_CELL: f32 = 0.24;
const SPAWN_SALT: u32 = 0xe3e1_6a5c;

/// Look-dev pass: fewer shoots overall (~45% fewer than the first pass) so the
/// shallow bed and water read through the meadow instead of being covered.
const DENSITY_SCALE: f32 = 0.55;
/// Foreground shoots are shorter (×0.72 at the camera-4 focus, fading to ×1.0
/// further out) so ribbons do not fill the foreground frame like lawn grass.
const FOREGROUND_HEIGHT_SCALE: f32 = 0.72;

/// Lush patches vs. sparse further beds. The density never goes to zero in
/// the band so the meadow thins out instead of ending at a hard boundary.
const CLUSTER_LOW: f32 = 0.40;
const CLUSTER_HIGH: f32 = 0.64;
const FAR_DENSITY_FLOOR: f32 = 0.20;

/// Keep-out halo around the cooked intertidal rock silhouettes (metres).
const ROCK_MARGIN: f32 = 0.10;

/// One cooked rock's projected (XZ) footprint. The triangles are the rendered
/// RockForge mesh's own triangles after removing edge-on slivers, so this is a
/// read of the existing scene authority, not a second rock layout.
struct RockFootprint {
    min: Vec2,
    max: Vec2,
    triangles: Vec<[Vec2; 3]>,
}

fn rock_footprints() -> &'static [RockFootprint] {
    static FOOTPRINTS: OnceLock<Vec<RockFootprint>> = OnceLock::new();
    FOOTPRINTS.get_or_init(|| {
        let Ok(rocks) = crate::fernbank_island::shore_rockforge::cook_rocks() else {
            return Vec::new();
        };
        rocks
            .iter()
            .map(|rock| {
                let local = |index: u32| {
                    let p = rock.vertices[index as usize].position;
                    Vec2::new(p[0] - SURF_COVE_POS.x, p[2] - SURF_COVE_POS.z)
                };
                let mut triangles = Vec::with_capacity(rock.indices.len() / 3);
                let mut min = Vec2::splat(f32::INFINITY);
                let mut max = Vec2::splat(f32::NEG_INFINITY);
                for tri in rock.indices.chunks_exact(3) {
                    let a = local(tri[0]);
                    let b = local(tri[1]);
                    let c = local(tri[2]);
                    let double_area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                    if double_area.abs() < 1e-7 {
                        continue; // edge-on sliver: no XZ footprint
                    }
                    triangles.push([a, b, c]);
                    min = min.min(a.min(b).min(c));
                    max = max.max(a.max(b).max(c));
                }
                RockFootprint {
                    min,
                    max,
                    triangles,
                }
            })
            .collect()
    })
}

fn point_in_triangle_xz(p: Vec2, [a, b, c]: [Vec2; 3]) -> bool {
    let d1 = (p.x - b.x) * (a.y - b.y) - (a.x - b.x) * (p.y - b.y);
    let d2 = (p.x - c.x) * (b.y - c.y) - (b.x - c.x) * (p.y - c.y);
    let d3 = (p.x - a.x) * (c.y - a.y) - (c.x - a.x) * (p.y - a.y);
    let has_negative = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
    let has_positive = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
    !(has_negative && has_positive)
}

/// True when `p` (local Surf Cove metres) is outside every cooked rock
/// silhouette with a `ROCK_MARGIN` diamond of slack on the cardinal axes.
fn clear_of_rocks(p: Vec2) -> bool {
    for rock in rock_footprints() {
        if rock.triangles.is_empty() {
            continue;
        }
        for offset in [
            Vec2::ZERO,
            Vec2::new(ROCK_MARGIN, 0.0),
            Vec2::new(-ROCK_MARGIN, 0.0),
            Vec2::new(0.0, ROCK_MARGIN),
            Vec2::new(0.0, -ROCK_MARGIN),
        ] {
            let q = p + offset;
            if q.x < rock.min.x || q.x > rock.max.x || q.y < rock.min.y || q.y > rock.max.y {
                continue;
            }
            if rock
                .triangles
                .iter()
                .any(|&triangle| point_in_triangle_xz(q, triangle))
            {
                return false;
            }
        }
    }
    true
}

/// Deterministic eelgrass instances ready for `Study::grass` upload.
///
/// Every root is keyed to the live `bed_height` field, sits 2 cm in the bed,
/// and is only emitted when the full scaled blade plus `SURFACE_MARGIN` fits
/// below mean sea level. No plant solver, GPU readback or save state involved.
pub(super) fn eelgrass_instances() -> Vec<GrassInstance> {
    let columns = ((X_MAX - X_MIN) / SPAWN_CELL).ceil() as i32;
    let rows = ((Z_MAX - Z_MIN) / SPAWN_CELL).ceil() as i32;
    let mut instances = Vec::with_capacity(768);

    for row in 0..rows {
        for column in 0..columns {
            let seed = cell_hash(column, row, SPAWN_SALT);
            let p = Vec2::new(
                X_MIN + (column as f32 + 0.08 + 0.84 * uniform(seed)) * SPAWN_CELL,
                Z_MIN + (row as f32 + 0.08 + 0.84 * uniform(seed.rotate_left(11))) * SPAWN_CELL,
            );
            if p.x < X_MIN || p.x > X_MAX || p.y < Z_MIN || p.y > Z_MAX {
                continue;
            }
            // Camps sit above the waterline; keep the exclusion true if this
            // domain is ever widened toward them.
            if camp_clearance(p) < 2.10 {
                continue;
            }
            // No shoot inside or hugging a cooked intertidal crag silhouette.
            if !clear_of_rocks(p) {
                continue;
            }
            let floor = bed_height(p.x, p.y);
            let depth = -floor;
            // Submerged mean-sea-level window: bed in (-1.5, -0.12) m.
            if depth <= DRY_DEPTH || depth >= DEEP_DEPTH {
                continue;
            }
            // A full-height shoot must fit between the sunk root and the mean
            // sea surface with SURFACE_MARGIN to spare. Shallower beds simply
            // carry no eelgrass rather than poking through the drawn water.
            let max_height = depth - ROOT_SINK - SURFACE_MARGIN;
            if max_height < HEIGHT_MIN * FOREGROUND_HEIGHT_SCALE {
                continue;
            }

            // Two-scale patch field: broad meadows + finer breaks. The density
            // boost is centred on the camera-4 target (x 1.1, z -6.4).
            let broad = value_noise(Vec2::new(p.x * 0.31, p.y * 0.31), 0x51a7_2b93);
            let fine = value_noise(Vec2::new(p.x * 0.93, p.y * 0.93), 0xb3c4_0d17);
            let cluster = broad * 0.72 + fine * 0.28;
            let near_x = (1.0 - smoothstep(6.5, 11.0, p.x.abs()))
                * (1.0 - smoothstep(1.5, 3.5, (p.y + 6.4).abs()));
            let near_round = 1.0 - smoothstep(5.0, 9.5, (p.x * 0.8).hypot(p.y + 6.0));
            let near = near_x.max(near_round * 0.85);
            let depth_gate = smoothstep(0.58, 0.90, depth);
            let density = smoothstep(CLUSTER_LOW, CLUSTER_HIGH, cluster)
                * (FAR_DENSITY_FLOOR + (1.0 - FAR_DENSITY_FLOOR) * near)
                * depth_gate
                * DENSITY_SCALE;
            if uniform(seed.rotate_left(19)) > density {
                continue;
            }

            let base_height =
                HEIGHT_MIN + (HEIGHT_MAX - HEIGHT_MIN) * uniform(seed.rotate_left(23));
            let target_height = base_height * (1.0 - (1.0 - FOREGROUND_HEIGHT_SCALE) * near);
            let height = target_height.min(max_height);
            if height < HEIGHT_MIN * FOREGROUND_HEIGHT_SCALE {
                continue;
            }
            let scale = height / TALLEST_BLADE_UNITS;

            let h = 0.12;
            let slope_x = (bed_height(p.x + h, p.y) - bed_height(p.x - h, p.y)) / (2.0 * h);
            let slope_z = (bed_height(p.x, p.y + h) - bed_height(p.x, p.y - h)) / (2.0 * h);
            let colour_seed =
                (cluster * 0.45 + uniform(seed.rotate_left(5)) * 0.55).clamp(0.0, 1.0);
            instances.push(GrassInstance {
                root_pos: (Vec3::new(p.x, floor - ROOT_SINK, p.y) + SURF_COVE_POS).to_array(),
                scale,
                yaw_rad: TAU * uniform(seed.rotate_left(15)),
                tint_seed: -(TINT_FLOOR + TINT_SPAN * colour_seed),
                slope_x,
                slope_z,
            });
        }
    }
    instances
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `GrassInstance` is `Pod` but not `PartialEq`; compare every field at
    /// the bit level so determinism checks cannot hide rounding changes.
    fn identical(a: &GrassInstance, b: &GrassInstance) -> bool {
        a.root_pos == b.root_pos
            && a.scale.to_bits() == b.scale.to_bits()
            && a.yaw_rad.to_bits() == b.yaw_rad.to_bits()
            && a.tint_seed.to_bits() == b.tint_seed.to_bits()
            && a.slope_x.to_bits() == b.slope_x.to_bits()
            && a.slope_z.to_bits() == b.slope_z.to_bits()
    }

    #[test]
    fn eelgrass_roots_stay_on_the_submerged_bed_with_tips_under_the_surface() {
        let meadow = eelgrass_instances();
        assert!(
            (200..=800).contains(&meadow.len()),
            "eelgrass instance count {}",
            meadow.len()
        );
        let mut near = 0usize;
        for tuft in &meadow {
            assert!(tuft.root_pos.iter().all(|v| v.is_finite()));
            assert!(tuft.scale.is_finite() && tuft.yaw_rad.is_finite());
            assert!(tuft.tint_seed.is_finite());
            assert!(tuft.slope_x.is_finite() && tuft.slope_z.is_finite());

            let local = Vec3::from_array(tuft.root_pos) - SURF_COVE_POS;
            assert!((X_MIN..=X_MAX).contains(&local.x), "x {}", local.x);
            assert!((Z_MIN..=Z_MAX).contains(&local.z), "z {}", local.z);

            let bed = bed_height(local.x, local.z);
            assert!(bed < -DRY_DEPTH, "root bed {bed} above the -0.12 m limit");
            assert!(bed > -DEEP_DEPTH, "root bed {bed} below the -1.5 m limit");
            assert!((local.y - (bed - ROOT_SINK)).abs() < 1e-4);
            assert!(
                local.y < -0.10,
                "root y {} is not safely submerged",
                local.y
            );

            let height = TALLEST_BLADE_UNITS * tuft.scale;
            let height_floor = HEIGHT_MIN * FOREGROUND_HEIGHT_SCALE;
            assert!(
                (height_floor..=HEIGHT_MAX + 1e-4).contains(&height),
                "shoot height {height} outside {height_floor}–{HEIGHT_MAX} m"
            );
            // With the distance fade at 1 (all of this meadow is near-field)
            // the tallest blade must stay under mean sea level with headroom.
            let tip_y = local.y + height;
            assert!(
                tip_y <= -SURFACE_MARGIN + 1e-4,
                "blade tip {tip_y} reaches the mean surface"
            );

            assert!(tuft.tint_seed < 0.0, "eelgrass must carry the species flag");
            let colour_seed = tuft.tint_seed.abs();
            assert!((TINT_FLOOR..=1.0).contains(&colour_seed));
            assert!(tuft.yaw_rad >= 0.0 && tuft.yaw_rad < TAU);
            assert!(tuft.slope_x.abs() < 0.5 && tuft.slope_z.abs() < 0.5);
            assert!(
                camp_clearance(Vec2::new(local.x, local.z)) >= 2.10,
                "eelgrass root intrudes on a camp"
            );

            if (-6.0..=6.0).contains(&local.x) && (-10.0..=-3.0).contains(&local.z) {
                near += 1;
            }
        }
        assert!(
            near >= 100,
            "only {near} eelgrass tufts in the camera-4 band"
        );
        assert!(near < meadow.len(), "outer bed should keep sparse coverage");
    }

    #[test]
    fn eelgrass_roots_stay_outside_the_cooked_rock_footprints() {
        let footprints = rock_footprints();
        assert!(!footprints.is_empty(), "RockForge cook returned no rocks");
        assert!(
            footprints.iter().any(|rock| !rock.triangles.is_empty()),
            "RockForge rock silhouettes have no XZ footprint"
        );
        for tuft in eelgrass_instances() {
            let local = Vec3::from_array(tuft.root_pos) - SURF_COVE_POS;
            let p = Vec2::new(local.x, local.z);
            assert!(clear_of_rocks(p), "eelgrass root inside a rock at {p:?}");
        }
    }

    #[test]
    fn eelgrass_placement_is_deterministic_and_only_appends_to_the_meadow() {
        let first = eelgrass_instances();
        let second = eelgrass_instances();
        assert_eq!(first.len(), second.len());
        for (a, b) in first.iter().zip(&second) {
            assert!(identical(a, b), "eelgrass placement is not deterministic");
        }

        // `grass()` is the one existing upload entry point: land meadow keeps
        // its positive tint seeds, eelgrass contributes only negative ones.
        let land = super::super::meadow_grass();
        let combined = super::super::grass();
        assert_eq!(combined.len(), land.len() + first.len());
        assert_eq!(
            combined.iter().filter(|tuft| tuft.tint_seed > 0.0).count(),
            land.len()
        );
        assert_eq!(
            combined.iter().filter(|tuft| tuft.tint_seed < 0.0).count(),
            first.len()
        );
        // Appended entries come after the untouched land meadow.
        for (a, b) in combined[..land.len()].iter().zip(&land) {
            assert!(identical(a, b), "land meadow entry was disturbed");
        }
        for (a, b) in combined[land.len()..].iter().zip(&first) {
            assert!(identical(a, b), "eelgrass append was reordered or changed");
        }
        // Land roots stay dry and away from the submerged band.
        for tuft in &land {
            let z = Vec3::from_array(tuft.root_pos).z - SURF_COVE_POS.z;
            assert!(z > 5.5, "land grass root wandered into the beach: z={z}");
        }
    }
}
