// SPDX-License-Identifier: MPL-2.0
//! Dryad-inspired procedural allometric trees, Electric Dreams PCG mossy volcanic
//! boulders, underwater kelp forest, and wind-sway meadow grass instancing for
//! Fernbank Island.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::f32::consts::{PI, TAU};

use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::rock_forge::{RockArchetype, RockForgeConfig, RockForgeGenerator};

use super::arch_mesh::IslandGeometry;
use super::types::{
    ALPINE_LAKE_POS, BUNKER_DOOR_POS, HARBOR_VILLAGE_POS, ISLAND_RADIUS_M, IslandVertex,
    LOOKOUT_SPIRE_POS, MAT_BASALT_CLIFF, MAT_FOLIAGE_PALM, MAT_FOLIAGE_PINE, MAT_TIMBER_DOCK,
    MAT_WEATHERED_ROCK, OLD_TOWN_POS, PLUNGE_POOL_POS, SURF_COVE_POS, TUNNEL_RING_RADIUS_M,
};
use super::world_gen::IslandWorld;

#[path = "coastal_flora.rs"]
mod coastal_flora;
#[path = "understory.rs"]
mod understory;

#[path = "live_terrain_flora.rs"]
mod live_terrain_flora;

use live_terrain_flora::{FloraAnchors, GrassGrid};
pub(super) use live_terrain_flora::{FloraCache, FloraUpdate};

/// Per-instance data for Fernbank wind-sway grass tufts (32 bytes, GPU instance layout).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GrassInstance {
    pub root_pos: [f32; 3],
    pub scale: f32,
    pub yaw_rad: f32,
    pub tint_seed: f32,
    pub slope_x: f32,
    pub slope_z: f32,
}

const GOLDEN_ANGLE: f32 = 2.399_963_2; // PI * (3 - sqrt(5))
const PIPE_EXPONENT: f32 = 2.2;

/// Summary counts returned internally or inspected during tests.
#[derive(Clone, Copy, Debug, Default)]
struct FloraCounts {
    pines: usize,
    palms: usize,
    olives: usize,
    cypresses: usize,
    boulders: usize,
    kelp_clusters: usize,
}

/// Build all Dryad allometric trees, Electric Dreams PCG volcanic boulders,
/// and underwater kelp clusters directly into `g`.
pub fn build_dryad_flora_and_rocks(world: &IslandWorld, g: &mut IslandGeometry) {
    build_anchored_flora(world, g, &mut FloraAnchors::default());
}

fn build_anchored_flora(world: &IslandWorld, g: &mut IslandGeometry, anchors: &mut FloraAnchors) {
    let mut rng = Rng::new(world.seed ^ 0xD24A_D5E3_91B7_4F01);
    let mut counts = FloraCounts::default();
    let mut occupied: Vec<(Vec2, f32)> = Vec::with_capacity(380);

    // 1. Highland & Cliffside Conifers / Coastal Pines (~65 trees)
    place_conifers(world, g, &mut rng, &mut occupied, &mut counts, anchors);

    // 2. Coastal Coconut Palms (~55 trees)
    place_coconut_palms(world, g, &mut rng, &mut occupied, &mut counts, anchors);

    // 3. Mediterranean Cypress & Olive Trees (~24 trees around NW Walled Old Town)
    place_mediterranean_trees(world, g, &mut rng, &mut occupied, &mut counts, anchors);

    // 4. Electric Dreams PCG Mossy Volcanic Boulders & Cliff Outcrops (~160 boulders)
    place_pcg_boulders(world, g, &mut rng, &mut occupied, &mut counts, anchors);

    // 5. Underwater Kelp Forest (~90 clusters flanking the submerged glass tunnel ring)
    place_kelp_forest(world, g, &mut rng, &mut counts, anchors);

    coastal_flora::build_anchored_coastal_planting(world, g, anchors);
    if world.habitat_trail.is_some() {
        understory::plant_understory(world, g, anchors);
    }
}

/// Generate Fernbank's wind-sway grass across coastal meadows, riverbanks and the highlands.
pub fn build_grass_instances(world: &IslandWorld) -> Vec<GrassInstance> {
    GrassGrid::new(world).instances
}

const GRASS_STEP_M: f32 = 1.36;
const GRASS_EXTENT_M: f32 = ISLAND_RADIUS_M + 2.0;
const MEADOW_SUBDIVISIONS: i32 = 3;
const GRASS_SLOTS_PER_CELL: i32 = MEADOW_SUBDIVISIONS * MEADOW_SUBDIVISIONS;

fn grass_grid_side() -> i32 {
    ((GRASS_EXTENT_M * 2.0) / GRASS_STEP_M).ceil() as i32
}

fn grass_candidates(
    world: &IslandWorld,
    seed_salt: u64,
    gx: i32,
    gz: i32,
) -> impl Iterator<Item = (u16, Vec2, u64)> {
    let base = Vec2::new(gx as f32, gz as f32) * GRASS_STEP_M - GRASS_EXTENT_M;
    let subdivisions = if world.habitat_trail.is_some()
        && understory::habitat(base + Vec2::splat(GRASS_STEP_M * 0.5)).is_some()
    {
        MEADOW_SUBDIVISIONS
    } else {
        1
    };
    let count = if base.length_squared() <= (ISLAND_RADIUS_M + 6.0).powi(2) {
        subdivisions * subdivisions
    } else {
        0
    };
    (0..count).map(move |slot| {
        let x = slot % subdivisions;
        let z = slot / subdivisions;
        let h = hash_2d(gx * subdivisions + x, gz * subdivisions + z, seed_salt);
        let jitter = Vec2::new(hash_to_unit(h), hash_to_unit(h.rotate_right(17))) - 0.5;
        let point = base
            + (Vec2::new(x as f32, z as f32) + 0.5 + jitter * 0.84)
                * (GRASS_STEP_M / subdivisions as f32);
        ((gx * GRASS_SLOTS_PER_CELL + slot) as u16, point, h)
    })
}

fn sample_grass(world: &IslandWorld, p2: Vec2, h: u64) -> Option<GrassInstance> {
    let Vec2 { x, y: z } = p2;
    let old_town_xz = Vec2::new(OLD_TOWN_POS.x, OLD_TOWN_POS.z);
    let harbor_xz = Vec2::new(HARBOR_VILLAGE_POS.x, HARBOR_VILLAGE_POS.z);
    let lake_xz = Vec2::new(ALPINE_LAKE_POS.x, ALPINE_LAKE_POS.z);
    let pool_xz = Vec2::new(PLUNGE_POOL_POS.x, PLUNGE_POOL_POS.z);
    let bunker_xz = Vec2::new(BUNKER_DOOR_POS.x, BUNKER_DOOR_POS.z);
    let bunker_front_xz = Vec2::new(BUNKER_DOOR_POS.x, BUNKER_DOOR_POS.z - 5.0);
    let lookout_xz = Vec2::new(LOOKOUT_SPIRE_POS.x, LOOKOUT_SPIRE_POS.z);

    // Fast landmark exclusions
    if p2.distance_squared(old_town_xz) < 40.5 * 40.5
        || p2.distance_squared(harbor_xz) < 33.0 * 33.0
        || p2.distance_squared(pool_xz) < 23.0 * 23.0
        || p2.distance_squared(bunker_xz) < 16.5 * 16.5
        || p2.distance_squared(bunker_front_xz) < 14.0 * 14.0
        || p2.distance_squared(lookout_xz) < 13.5 * 13.5
    {
        return None;
    }

    // Alpine lake & waterfall spill channel exclusion
    if z > 4.0 && z < 46.0 && x.abs() < 16.0 {
        return None;
    }
    if p2.distance_squared(lake_xz) < 35.5 * 35.5 {
        return None;
    }

    let keep_roll = hash_to_unit(h.rotate_right(33));
    let meadow = understory::habitat(p2).filter(|_| world.habitat_trail.is_some());
    if let Some(patch) = meadow {
        // Most exposed soil is a coherent opening. Inside the sward, adjacent tufts overlap.
        let fringe = value_noise2(p2 * 0.71 + Vec2::new(-3.7, 5.1));
        let cover = ((patch + fringe * 0.065 - 0.47) * 25.0).clamp(0.0, 0.98);
        if keep_roll > cover {
            return None;
        }
    }

    // Height & beach/underwater exclusion
    let y = world.terrain_height(x, z);
    if y < 2.25 {
        return None;
    }

    // Steep cliff exclusion
    let n = world.terrain_normal(x, z);
    if n.y < 0.72 {
        return None;
    }

    // Strict road exclusion (road half-width is 4.5m; is_on_road already includes 0.3m curb margin)
    if world.is_on_road(x, z) || world.on_habitat_trail(p2, 0.18) {
        return None;
    }
    let coastal = coastal_flora::in_corridor(world, p2);
    if coastal && coastal_flora::inside_mown_verge(world, p2) {
        return None;
    }

    // Coherent meadow density noise: richer along riverbanks, plateau & road shoulders
    let macro_n = fbm2(p2 * 0.032 + Vec2::new(11.4, -7.2), 3);
    let micro_n = value_noise2(p2 * 0.19 + Vec2::new(-3.7, 5.1));
    let highland_boost = if y > 33.0 { 0.07 } else { 0.0 };
    let river_boost = if z < -24.0 && z > -195.0 {
        let d_riv = distance_to_polyline_xz(world.river_spline(), p2);
        if d_riv < 19.0 && d_riv > 8.0 {
            0.14
        } else {
            0.0
        }
    } else {
        0.0
    };

    let density = if coastal {
        // Let short grass give way to the fern colonies in shelter.
        (0.08 + 0.93 * macro_n * macro_n + 0.20 * micro_n + river_boost).min(1.0)
    } else {
        (0.52 + 0.36 * macro_n + 0.14 * micro_n + highland_boost + river_boost).clamp(0.0, 1.0)
    };
    if meadow.is_none() && keep_roll > density {
        return None;
    }

    let scale_u = hash_to_unit(h.rotate_right(45));
    let lush_scale = if coastal {
        0.49 + (scale_u * 0.72 + macro_n * 0.28) * 0.68
    } else {
        0.65 + (scale_u * 0.65 + macro_n * 0.35) * 0.80
    };
    let yaw_rad = hash_to_unit(h.rotate_right(51)) * TAU;
    let tint_seed = (0.65 * macro_n + 0.35 * hash_to_unit(h.rotate_right(11))).clamp(0.0, 1.0);

    Some(GrassInstance {
        root_pos: [x, y - 0.03, z],
        scale: if meadow.is_some() {
            (lush_scale * 1.16).clamp(0.85, 1.65)
        } else if coastal {
            lush_scale
        } else {
            lush_scale.clamp(0.65, 1.45)
        },
        yaw_rad,
        tint_seed,
        slope_x: n.x,
        slope_z: n.z,
    })
}

// =============================================================================
// 1. Highland & Cliffside Conifers / Coastal Pines (~65 trees)
// =============================================================================

fn place_conifers(
    world: &IslandWorld,
    g: &mut IslandGeometry,
    rng: &mut Rng,
    occupied: &mut Vec<(Vec2, f32)>,
    counts: &mut FloraCounts,
    anchors: &mut FloraAnchors,
) {
    let target = 65_usize;
    let old_town_xz = Vec2::new(OLD_TOWN_POS.x, OLD_TOWN_POS.z);
    let lake_xz = Vec2::new(ALPINE_LAKE_POS.x, ALPINE_LAKE_POS.z);
    let lookout_xz = Vec2::new(LOOKOUT_SPIRE_POS.x, LOOKOUT_SPIRE_POS.z);
    let bunker_xz = Vec2::new(BUNKER_DOOR_POS.x, BUNKER_DOOR_POS.z);

    for attempt in 0..900 {
        if counts.pines >= target {
            break;
        }
        // 82% on the North Highland Plateau, 18% on dramatic upper cliffside ridges/shoulders
        let cliffside = attempt % 5 == 0;
        let (x, z) = if cliffside {
            let x = (rng.next_f32() * 2.0 - 1.0) * 168.0;
            let cz = world.cliff_line_z(x);
            let z = cz + rng.range(-18.0, 26.0);
            (x, z)
        } else {
            let x = (rng.next_f32() * 2.0 - 1.0) * 162.0;
            let z = rng.range(10.0, 162.0);
            (x, z)
        };

        let p2 = Vec2::new(x, z);
        if p2.distance(old_town_xz) < 46.0
            || p2.distance(lake_xz) < 37.5
            || p2.distance(lookout_xz) < 22.0
            || p2.distance(bunker_xz) < 20.0
        {
            continue;
        }
        if z > 4.0 && z < 46.0 && x.abs() < 20.0 {
            continue;
        }
        if is_near_road(world, x, z, 2.8) {
            continue;
        }

        let (placement_y, placement_normal) = world.flora_placement_support(x, z);
        let min_y = if cliffside { 12.0 } else { 33.5 };
        if placement_y < min_y || placement_normal.y < 0.78 {
            continue;
        }
        if !has_clearance(occupied, p2, 6.2) {
            continue;
        }

        let height = rng.range(11.0, 17.5);
        let seed = rng.next_u64();
        // Reserve the original sites even where new dry relief leaves a root too steep.
        // This keeps downstream coastal scatter stable when highland terrain is refined.
        let support_y = world.terrain_height(x, z);
        if support_y >= min_y && world.terrain_normal(x, z).y >= 0.70 {
            let start = g.solid_vertices.len();
            build_dryad_conifer(g, Vec3::new(x, support_y - 0.35, z), height, seed);
            anchors.record(g, start, p2, support_y);
        }
        occupied.push((p2, 5.4));
        counts.pines += 1;
    }
}

/// Dryad allometric coastal pine / conifer:
/// - Gnarled curved trunk with root flare
/// - 4–5 staggered tiers of downward-drooping primary branches (da Vinci pipe model)
/// - Multi-angled organic needle-cluster foliage volumes with 70% sphere-normal blend & AO
fn build_dryad_conifer(g: &mut IslandGeometry, base: Vec3, height: f32, seed: u64) {
    let mut rng = Rng::new(seed);
    let bark_tint = vary_tint([128, 92, 68, 255], rng.range(-12.0, 14.0));

    // Gently wind-swept trunk spine (7 control points)
    let wind_dir = Vec3::new(rng.range(0.35, 0.95), 0.0, rng.range(0.2, 0.8)).normalize_or_zero();
    let sway_amp = rng.range(0.45, 1.15);
    let base_r = (height * 0.032).clamp(0.32, 0.56);
    let trunk_segs = 6_usize;
    let mut spine_pts = Vec::with_capacity(trunk_segs + 1);
    let mut spine_r = Vec::with_capacity(trunk_segs + 1);

    for i in 0..=trunk_segs {
        let t = i as f32 / trunk_segs as f32;
        let curve =
            (t * PI * 0.85).sin() * sway_amp * t + (t * TAU + rng.range(0.0, 0.3)).sin() * 0.14 * t;
        let lateral =
            Vec3::new(-wind_dir.z, 0.0, wind_dir.x) * ((t * PI).sin() * rng.range(-0.22, 0.22));
        let pt = base + Vec3::Y * (height * 0.92 * t) + wind_dir * curve + lateral;
        // Root flare at bottom, smooth allometric taper upward
        let flare = if t < 0.2 {
            let f = 1.0 - t / 0.2;
            1.0 + 0.58 * f * f
        } else {
            1.0
        };
        let r = base_r * (1.0 - 0.82 * t.powf(0.85)).max(0.07) * flare;
        spine_pts.push(pt);
        spine_r.push(r);
    }

    push_tapered_tube(
        g,
        &spine_pts,
        &spine_r,
        6,
        MAT_TIMBER_DOCK,
        0.08,
        bark_tint,
        true,
    );

    // Crown bounding center for 70% sphere-normal wrap + self-occlusion AO
    let crown_center = base + Vec3::Y * (height * 0.64) + wind_dir * (sway_amp * 0.45);
    let crown_radius = height * 0.36;

    // 4–5 staggered tiers of downward-drooping branches using da Vinci pipe model
    let tier_count = if height > 14.0 { 5_usize } else { 4_usize };
    let mut az_cursor = rng.range(0.0, TAU);

    for tier in 0..tier_count {
        let tier_t = tier as f32 / (tier_count - 1).max(1) as f32; // 0 = lowest, 1 = highest
        let trunk_t = lerp(0.32, 0.86, tier_t);
        let parent_r = sample_scalar(&spine_r, trunk_t);

        let branch_count = if tier == 0 {
            4
        } else if tier == tier_count - 1 {
            3
        } else {
            3 + (rng.next_u64() as usize % 2)
        };

        let mut weights = [0.0_f32; 5];
        for w in weights.iter_mut().take(branch_count) {
            *w = rng.range(0.75, 1.25);
        }
        let child_radii = pipe_child_radii(parent_r * 0.82, &weights[..branch_count]);

        let tier_reach = height * lerp(0.28, 0.12, tier_t) * rng.range(0.88, 1.15);
        for b in 0..branch_count {
            az_cursor += TAU / branch_count as f32 + rng.range(-0.34, 0.34);
            let dir_xz = Vec3::new(az_cursor.cos(), 0.0, az_cursor.sin());
            let side = Vec3::new(-dir_xz.z, 0.0, dir_xz.x);
            let attach = sample_polyline(&spine_pts, trunk_t + rng.range(-0.055, 0.055));
            let droop = lerp(-0.28, 0.14, tier_t) + rng.range(-0.17, 0.19);
            let reach_bias = 1.0 + dir_xz.dot(wind_dir) * 0.14;
            let b_len = tier_reach * rng.range(0.70, 1.17) * reach_bias;
            let r0 = child_radii[b].clamp(0.06, 0.22);

            let mid = attach
                + dir_xz * (b_len * 0.54)
                + Vec3::Y * (b_len * (droop - 0.06) + rng.range(-0.15, 0.15));
            let tip = attach + dir_xz * b_len + Vec3::Y * (b_len * droop + 0.18); // slight upward tip hook like real coastal pines

            push_tapered_tube(
                g,
                &[attach, mid, tip],
                &[r0, r0 * 0.62, r0 * 0.26],
                4,
                MAT_TIMBER_DOCK,
                0.08,
                bark_tint,
                false,
            );

            // Multi-angled organic needle-cluster foliage pads along the branch (ZERO cones!)
            let pad_r_tip = (b_len * 0.47).clamp(0.77, 2.18);
            let tip_tint = conifer_needle_tint(tier_t, 0.85, &mut rng);
            push_foliage_cluster(
                g,
                tip + Vec3::Y * 0.18 + side * rng.range(-0.38, 0.38),
                pad_r_tip * Vec3::new(1.27, rng.range(0.54, 0.83), rng.range(0.59, 0.89)),
                az_cursor + rng.range(-0.3, 0.3),
                rng.range(-0.37, 0.32),
                crown_center,
                crown_radius,
                MAT_FOLIAGE_PINE,
                tip_tint,
                rng.next_u64(),
            );

            // Overlapping secondary sprays keep the branch and crown silhouette asymmetrical.
            if tier < tier_count - 1 {
                let pad_r_mid = (b_len * 0.41).clamp(0.70, 1.80);
                let mid_tint = conifer_needle_tint(tier_t, 0.45, &mut rng);
                let side_off = side * rng.range(-0.58, 0.58);
                push_foliage_cluster(
                    g,
                    mid.lerp(tip, 0.26) + side_off + Vec3::Y * 0.24,
                    pad_r_mid * Vec3::new(1.12, 0.64, 0.80),
                    az_cursor + 0.7,
                    rng.range(-0.12, 0.18),
                    crown_center,
                    crown_radius,
                    MAT_FOLIAGE_PINE,
                    mid_tint,
                    rng.next_u64(),
                );
            }
        }
        az_cursor += GOLDEN_ANGLE;
    }

    // Sunlit crown leader tufts (2 staggered organic clusters at top)
    let apex = *spine_pts.last().unwrap_or(&base);
    let top_tint = conifer_needle_tint(1.0, 1.0, &mut rng);
    push_foliage_cluster(
        g,
        apex + Vec3::Y * 0.45,
        Vec3::new(height * 0.12, height * 0.105, height * 0.09),
        rng.range(0.0, TAU),
        0.05,
        crown_center,
        crown_radius,
        MAT_FOLIAGE_PINE,
        top_tint,
        rng.next_u64(),
    );
    push_foliage_cluster(
        g,
        apex + Vec3::Y * (height * 0.075) + wind_dir * 0.38,
        Vec3::new(height * 0.060, height * 0.086, height * 0.060),
        rng.range(0.0, TAU),
        -0.06,
        crown_center,
        crown_radius,
        MAT_FOLIAGE_PINE,
        vary_tint(top_tint, 12.0),
        rng.next_u64(),
    );
}

fn conifer_needle_tint(height_t: f32, outer_t: f32, rng: &mut Rng) -> [u8; 4] {
    // Rich pine/emerald in shade, sunlit warm-green tips on upper exterior
    let sun = (height_t * 0.55 + outer_t * 0.45).clamp(0.0, 1.0);
    let jitter = rng.range(-10.0, 10.0);
    let r = (lerp(54.0, 102.0, sun) + jitter).clamp(35.0, 145.0) as u8;
    let g = (lerp(108.0, 168.0, sun) + jitter * 1.1).clamp(78.0, 210.0) as u8;
    let b = (lerp(66.0, 92.0, sun) + jitter * 0.6).clamp(42.0, 128.0) as u8;
    [r, g, b, 255]
}

// =============================================================================
// 2. Coastal Coconut Palms (~55 trees)
// =============================================================================

fn place_coconut_palms(
    world: &IslandWorld,
    g: &mut IslandGeometry,
    rng: &mut Rng,
    occupied: &mut Vec<(Vec2, f32)>,
    counts: &mut FloraCounts,
    anchors: &mut FloraAnchors,
) {
    let target = 55_usize;
    let harbor_xz = Vec2::new(HARBOR_VILLAGE_POS.x, HARBOR_VILLAGE_POS.z);
    let pool_xz = Vec2::new(PLUNGE_POOL_POS.x, PLUNGE_POOL_POS.z);
    let bunker_xz = Vec2::new(BUNKER_DOOR_POS.x, BUNKER_DOOR_POS.z);

    for attempt in 0..750 {
        if counts.palms >= target {
            break;
        }
        let a = rng.range(0.0, TAU);
        let coast_r = world.coast_radius_at(a);
        let r = coast_r - rng.range(6.5, 56.0);
        let x = r * a.cos();
        let z = r * a.sin();

        // Favor south beaches, SW surf cove & SE harbor coastline
        if z > 12.0 && attempt % 4 != 0 {
            continue;
        }
        if is_near_road(world, x, z, 2.5) {
            continue;
        }

        let y = world.terrain_height(x, z);
        if !(1.15..=11.5).contains(&y) {
            continue;
        }
        let n = world.terrain_normal(x, z);
        if n.y < 0.83 {
            continue;
        }

        let p2 = Vec2::new(x, z);
        if p2.distance(harbor_xz) < 25.0
            || p2.distance(pool_xz) < 25.0
            || p2.distance(bunker_xz) < 18.0
        {
            continue;
        }
        if !has_clearance(occupied, p2, 5.2) {
            continue;
        }

        let height = rng.range(7.5, 12.2);
        // Lean slightly oceanward on beaches for iconic coastal silhouette
        let ocean_ang = z.atan2(x);
        let lean_ang = ocean_ang + rng.range(-0.75, 0.75);
        let lean_amt = rng.range(1.4, 2.8);
        let seed = rng.next_u64();

        // Keep the island's legacy scatter sequence stable while the coastal
        // corridor opts into the Flora understory and authored broadleaf.
        if !coastal_flora::replace_legacy_palm(world, p2) {
            let start = g.solid_vertices.len();
            build_dryad_coconut_palm(
                g,
                Vec3::new(x, y - 0.28, z),
                height,
                lean_ang,
                lean_amt,
                seed,
            );
            anchors.record(g, start, p2, y);
        }
        occupied.push((p2, 4.6));
        counts.palms += 1;
    }
}

/// Photorealistic coastal coconut palm:
/// - Organically curved, leaning, segmented ringed trunk with swollen root base
/// - Cluster of 4–5 coconuts under the crown
/// - 14–16 arched, tapered, drooping pinnate fronds (curved central rib + V-angled leaflet blades)
fn build_dryad_coconut_palm(
    g: &mut IslandGeometry,
    base: Vec3,
    height: f32,
    lean_ang: f32,
    lean_amt: f32,
    seed: u64,
) {
    let mut rng = Rng::new(seed);
    let lean_dir = Vec3::new(lean_ang.cos(), 0.0, lean_ang.sin());
    let side_dir = Vec3::new(-lean_dir.z, 0.0, lean_dir.x);

    // 1. Segmented ringed trunk (10 rings = 9 vertical segments, 6 radial sides)
    let rings = 10_usize;
    let sides = 6_usize;
    let mut centers = Vec::with_capacity(rings + 1);
    let mut radii = Vec::with_capacity(rings + 1);

    for i in 0..=rings {
        let t = i as f32 / rings as f32;
        // Graceful S-lean: leans out, then lifts slightly near crown
        let arch = lean_amt * (t * t * 0.85 + t * 0.15);
        let s_sway = (t * PI).sin() * rng.range(-0.12, 0.12);
        let p = base + Vec3::Y * (height * t) + lean_dir * arch + side_dir * s_sway;

        // Swollen root bole at base + alternating leaf-scar ring ridges
        let root_swell = if t < 0.18 {
            let f = 1.0 - t / 0.18;
            1.0 + 0.65 * f * f
        } else {
            1.0
        };
        let ring_bulge = if i % 2 == 1 && i > 0 && i < rings {
            1.07
        } else {
            0.96
        };
        let r = lerp(0.28, 0.145, t.powf(0.8)) * root_swell * ring_bulge;
        centers.push(p);
        radii.push(r);
    }

    let trunk_base_tint = vary_tint([166, 134, 102, 255], rng.range(-10.0, 10.0));
    push_ringed_palm_trunk(g, &centers, &radii, sides, trunk_base_tint);

    let crown = *centers.last().unwrap_or(&base);
    let crown_center = crown + Vec3::Y * 0.55;

    // 2. Coconut cluster tucked beneath the fronds (4–5 coconuts)
    let nut_count = 4 + (rng.next_u64() as usize % 2);
    for c in 0..nut_count {
        let a = lean_ang + (c as f32 / nut_count as f32) * TAU + rng.range(-0.2, 0.2);
        let nut_pos =
            crown + Vec3::new(a.cos() * 0.26, -0.22 - rng.range(0.0, 0.14), a.sin() * 0.26);
        let nut_tint = vary_tint([118, 84, 48, 255], rng.range(-10.0, 10.0));
        push_octahedron_cluster(
            g,
            nut_pos,
            Vec3::new(0.15, 0.19, 0.15),
            a,
            crown_center,
            MAT_TIMBER_DOCK,
            0.14,
            0.72,
            nut_tint,
        );
    }

    // 3. 14–16 arched, tapered, drooping pinnate fronds in 2 phyllotactic whorls
    let frond_count = 14 + (rng.next_u64() as usize % 3); // 14, 15, or 16
    for f in 0..frond_count {
        let whorl_t = f as f32 / frond_count as f32;
        let is_upper = f >= frond_count / 2;
        let az = lean_ang + f as f32 * GOLDEN_ANGLE + rng.range(-0.14, 0.14);
        let frond_len = rng.range(3.3, 4.6) * if is_upper { 0.90 } else { 1.06 };
        let start_lift = if is_upper {
            rng.range(0.55, 0.92)
        } else {
            rng.range(0.18, 0.48)
        };
        let tip_droop = if is_upper {
            rng.range(-0.55, -0.10)
        } else {
            rng.range(-1.75, -1.05)
        };
        let frond_tint = if is_upper {
            vary_tint([134, 206, 98, 255], rng.range(-12.0, 14.0))
        } else {
            vary_tint([104, 178, 84, 255], rng.range(-12.0, 12.0))
        };

        push_pinnate_palm_frond(
            g,
            crown + Vec3::Y * (0.05 + whorl_t * 0.24),
            az,
            frond_len,
            start_lift,
            tip_droop,
            crown_center,
            frond_tint,
        );
    }
}

/// Ringed palm trunk with subtle bark-scar AO & tint banding.
fn push_ringed_palm_trunk(
    g: &mut IslandGeometry,
    centers: &[Vec3],
    radii: &[f32],
    sides: usize,
    base_tint: [u8; 4],
) {
    if centers.len() < 2 {
        return;
    }
    let mut ring_starts = Vec::with_capacity(centers.len());
    let mut prev_right = Vec3::X;

    for (idx, (&c, &r)) in centers.iter().zip(radii.iter()).enumerate() {
        let tang = if idx == 0 {
            (centers[1] - centers[0]).normalize_or_zero()
        } else if idx + 1 == centers.len() {
            (centers[idx] - centers[idx - 1]).normalize_or_zero()
        } else {
            (centers[idx + 1] - centers[idx - 1]).normalize_or_zero()
        };
        let tang = if tang.length_squared() < 1e-5 {
            Vec3::Y
        } else {
            tang
        };
        let (right, fwd) = parallel_frame(tang, prev_right);
        prev_right = right;

        let t = idx as f32 / (centers.len() - 1) as f32;
        let ring_ao = if idx % 2 == 1 { 0.90 } else { 0.74 } * lerp(0.76, 0.95, t);
        let ring_tint = if idx % 2 == 1 {
            base_tint
        } else {
            scale_tint(base_tint, 0.86)
        };

        let start = g.solid_vertices.len() as u32;
        ring_starts.push(start);
        for s in 0..=sides {
            let a = (s as f32 / sides as f32) * TAU;
            let n = (right * a.cos() + fwd * a.sin()).normalize_or_zero();
            let pos = c + n * r;
            g.solid_vertices.push(IslandVertex::new(
                pos,
                n,
                MAT_TIMBER_DOCK,
                Vec2::new(s as f32 / sides as f32, t * 4.0),
                0.10,
                ring_ao,
                ring_tint,
            ));
        }
    }

    let stride = (sides + 1) as u32;
    for seg in 0..centers.len() - 1 {
        let r0 = ring_starts[seg];
        let r1 = ring_starts[seg + 1];
        for s in 0..sides as u32 {
            let a0 = r0 + s;
            let a1 = r0 + s + 1;
            let b0 = r1 + s;
            let b1 = r1 + s + 1;
            g.solid_indices.extend_from_slice(&[a0, a1, b1, a0, b1, b0]);
        }
    }
    let _ = stride;
}

/// Multi-segment arched pinnate palm frond with V-folded leaflet blades catching sunlight.
#[allow(clippy::too_many_arguments)]
fn push_pinnate_palm_frond(
    g: &mut IslandGeometry,
    origin: Vec3,
    az: f32,
    length: f32,
    start_lift: f32,
    tip_droop: f32,
    crown_center: Vec3,
    tint: [u8; 4],
) {
    let dir = Vec3::new(az.cos(), 0.0, az.sin());
    let perp = Vec3::new(-dir.z, 0.0, dir.x);
    let segs = 5_usize;

    let mut spine = [Vec3::ZERO; 6];
    let mut half_w = [0.0_f32; 6];
    let mut v_droop = [0.0_f32; 6];

    for i in 0..=segs {
        let t = i as f32 / segs as f32;
        // Parabolic arch: rises cleanly near stem, gracefully droops toward tip
        let y_off = start_lift * t * (1.0 - 0.55 * t) + tip_droop * t * t;
        let reach = length * (t * 0.92 + 0.08 * t.sqrt());
        spine[i] = origin + dir * reach + Vec3::Y * y_off;

        // Tapered pinnate silhouette: narrow petiole, broad mid-blade, sharp tip
        let envelope = (t * PI).sin().max(0.0).powf(0.65);
        half_w[i] = (0.06 + 0.62 * envelope) * (length / 4.0);
        // V-fold droop of left/right leaflets below the central rachis
        v_droop[i] = 0.05 + 0.24 * envelope;
    }

    for i in 0..segs {
        let t0 = i as f32 / segs as f32;
        let t1 = (i + 1) as f32 / segs as f32;

        let c0 = spine[i];
        let c1 = spine[i + 1];
        let l0 = c0 - perp * half_w[i] - Vec3::Y * v_droop[i];
        let l1 = c1 - perp * half_w[i + 1] - Vec3::Y * v_droop[i + 1];
        let r0 = c0 + perp * half_w[i] - Vec3::Y * v_droop[i];
        let r1 = c1 + perp * half_w[i + 1] - Vec3::Y * v_droop[i + 1];

        let ao0 = lerp(0.68, 0.98, t0);
        let ao1 = lerp(0.68, 0.98, t1);
        let tip_tint = if i >= segs - 2 {
            vary_tint(tint, 10.0)
        } else {
            tint
        };

        // Left leaflet blade (angled V-fold normal blended 70% with crown sphere-normal)
        let n_left_geom = (c1 - c0).cross(l0 - c0).normalize_or_zero();
        let n_left_geom = if n_left_geom.y < 0.0 {
            -n_left_geom
        } else {
            n_left_geom
        };
        let n_left = blend_sphere_normal((l0 + l1) * 0.5, n_left_geom, crown_center, 0.65);

        push_lit_quad(
            g,
            c0,
            c1,
            l1,
            l0,
            n_left,
            MAT_FOLIAGE_PALM,
            Vec2::new(0.5, t0),
            Vec2::new(0.0, t1),
            0.05,
            ao0,
            ao1,
            tip_tint,
        );

        // Right leaflet blade
        let n_right_geom = (r0 - c0).cross(c1 - c0).normalize_or_zero();
        let n_right_geom = if n_right_geom.y < 0.0 {
            -n_right_geom
        } else {
            n_right_geom
        };
        let n_right = blend_sphere_normal((r0 + r1) * 0.5, n_right_geom, crown_center, 0.65);

        push_lit_quad(
            g,
            c0,
            r0,
            r1,
            c1,
            n_right,
            MAT_FOLIAGE_PALM,
            Vec2::new(0.5, t0),
            Vec2::new(1.0, t1),
            0.05,
            ao0,
            ao1,
            tip_tint,
        );
    }
}

// =============================================================================
// 3. Mediterranean Cypress & Olive Trees (~24 trees around NW Walled Old Town)
// =============================================================================

fn place_mediterranean_trees(
    world: &IslandWorld,
    g: &mut IslandGeometry,
    rng: &mut Rng,
    occupied: &mut Vec<(Vec2, f32)>,
    counts: &mut FloraCounts,
    anchors: &mut FloraAnchors,
) {
    let old_town_xz = Vec2::new(OLD_TOWN_POS.x, OLD_TOWN_POS.z);
    let lake_xz = Vec2::new(ALPINE_LAKE_POS.x, ALPINE_LAKE_POS.z);
    let target_total = 24_usize;

    for attempt in 0..420 {
        if counts.olives + counts.cypresses >= target_total {
            break;
        }
        let a = rng.range(0.0, TAU);
        let dist = rng.range(37.5, 58.0);
        let x = old_town_xz.x + a.cos() * dist;
        let z = old_town_xz.y + a.sin() * dist;
        let p2 = Vec2::new(x, z);

        if p2.distance(lake_xz) < 38.0 || is_near_road(world, x, z, 2.4) {
            continue;
        }
        let y = world.terrain_height(x, z);
        if y < 32.0 {
            continue;
        }
        let n = world.terrain_normal(x, z);
        if n.y < 0.78 {
            continue;
        }
        if !has_clearance(occupied, p2, 4.4) {
            continue;
        }

        let seed = rng.next_u64();
        let make_cypress = if counts.cypresses < 12 && counts.olives < 12 {
            attempt % 2 == 0
        } else {
            counts.cypresses < 12
        };

        if make_cypress {
            let h = rng.range(8.5, 13.5);
            let start = g.solid_vertices.len();
            build_mediterranean_cypress(g, Vec3::new(x, y - 0.25, z), h, seed);
            anchors.record(g, start, p2, y);
            occupied.push((p2, 3.2));
            counts.cypresses += 1;
        } else {
            let h = rng.range(5.2, 7.6);
            let start = g.solid_vertices.len();
            build_mediterranean_olive(g, Vec3::new(x, y - 0.25, z), h, seed);
            anchors.record(g, start, p2, y);
            occupied.push((p2, 4.5));
            counts.olives += 1;
        }
    }
}

/// Twisted multi-branch Mediterranean olive tree with silvery-green crown.
fn build_mediterranean_olive(g: &mut IslandGeometry, base: Vec3, height: f32, seed: u64) {
    let mut rng = Rng::new(seed);
    let bark_tint = vary_tint([138, 124, 108, 255], rng.range(-10.0, 10.0)); // weathered silvery-brown bark

    // Gnarled short trunk splitting low
    let trunk_h = height * 0.38;
    let twist_dir = Vec3::new(rng.range(-1.0, 1.0), 0.0, rng.range(-1.0, 1.0)).normalize_or_zero();
    let p0 = base;
    let p1 = base + Vec3::Y * (trunk_h * 0.5) + twist_dir * 0.28;
    let p2 = base + Vec3::Y * trunk_h - twist_dir * 0.14;
    let base_r = (height * 0.068).clamp(0.30, 0.48);

    push_tapered_tube(
        g,
        &[p0, p1, p2],
        &[base_r * 1.45, base_r * 0.92, base_r * 0.78],
        6,
        MAT_TIMBER_DOCK,
        0.06,
        bark_tint,
        true,
    );

    let crown_center = base + Vec3::Y * (height * 0.68);
    let crown_radius = height * 0.48;

    // 4 primary gnarled limbs via da Vinci pipe model
    let limb_count = 4_usize;
    let weights = [
        rng.range(0.85, 1.15),
        rng.range(0.85, 1.15),
        rng.range(0.85, 1.15),
        rng.range(0.85, 1.15),
    ];
    let radii = pipe_child_radii(base_r * 0.78, &weights);

    for i in 0..limb_count {
        let az = (i as f32 / limb_count as f32) * TAU + rng.range(-0.35, 0.35);
        let dir = Vec3::new(az.cos(), 0.0, az.sin());
        let spread = height * rng.range(0.32, 0.46);
        let lift = height * rng.range(0.36, 0.52);

        let mid = p2 + dir * (spread * 0.55) + Vec3::Y * (lift * 0.52);
        let tip = p2 + dir * spread + Vec3::Y * lift;

        push_tapered_tube(
            g,
            &[p2, mid, tip],
            &[radii[i], radii[i] * 0.65, radii[i] * 0.32],
            5,
            MAT_TIMBER_DOCK,
            0.06,
            bark_tint,
            false,
        );

        // 3 silvery-sage foliage clusters per limb
        for c in 0..3 {
            let off_a = az + (c as f32 - 1.0) * 0.85 + rng.range(-0.2, 0.2);
            let off = Vec3::new(off_a.cos(), 0.0, off_a.sin()) * rng.range(0.55, 1.25)
                + Vec3::Y * rng.range(-0.25, 0.65);
            let rad = height * rng.range(0.17, 0.24);
            // Silvery-green olive leaf tint
            let silver_tint = vary_tint([178, 206, 162, 255], rng.range(-14.0, 16.0));
            push_foliage_cluster(
                g,
                tip + off,
                Vec3::new(rad * 1.18, rad * 0.74, rad * 1.08),
                off_a,
                rng.range(-0.15, 0.15),
                crown_center,
                crown_radius,
                MAT_FOLIAGE_PALM,
                silver_tint,
                rng.next_u64(),
            );
        }
    }

    // Central sunlit crown cluster
    push_foliage_cluster(
        g,
        crown_center + Vec3::Y * (height * 0.16),
        Vec3::new(height * 0.26, height * 0.17, height * 0.24),
        rng.range(0.0, TAU),
        0.0,
        crown_center,
        crown_radius,
        MAT_FOLIAGE_PALM,
        vary_tint([192, 218, 174, 255], rng.range(-10.0, 12.0)),
        rng.next_u64(),
    );
}

/// Slender layered Mediterranean cypress framing the terracotta Old Town.
fn build_mediterranean_cypress(g: &mut IslandGeometry, base: Vec3, height: f32, seed: u64) {
    let mut rng = Rng::new(seed);
    let bark_tint = vary_tint([118, 88, 66, 255], rng.range(-10.0, 10.0));
    let lean = Vec3::new(rng.range(-0.25, 0.25), 0.0, rng.range(-0.25, 0.25));

    // Slender lower stem
    push_tapered_tube(
        g,
        &[base, base + Vec3::Y * (height * 0.24) + lean * 0.3],
        &[0.24, 0.15],
        5,
        MAT_TIMBER_DOCK,
        0.06,
        bark_tint,
        true,
    );

    let crown_center = base + Vec3::Y * (height * 0.56) + lean * 0.5;
    let crown_radius = height * 0.38;

    // 9 layered vertically-elongated organic foliage tufts tapering into a flame tip
    let layers = 9_usize;
    for i in 0..layers {
        let t = i as f32 / (layers - 1) as f32;
        let y = lerp(height * 0.20, height * 0.94, t);
        // Classic cypress spindle profile: widest around t = 0.25, tapering cleanly to tip
        let profile = ((1.0 - t).max(0.0).powf(0.72) * (0.55 + 0.75 * (t * PI).sin())).max(0.18);
        let rx = height * 0.095 * profile * rng.range(0.88, 1.12);
        let ry = height * lerp(0.12, 0.09, t);
        let az = i as f32 * GOLDEN_ANGLE;
        let wobble = Vec3::new(az.cos(), 0.0, az.sin()) * (rx * 0.18);

        let sun = t;
        let tint = [
            lerp(56.0, 92.0, sun) as u8,
            lerp(106.0, 148.0, sun) as u8,
            lerp(62.0, 84.0, sun) as u8,
            255,
        ];

        push_foliage_cluster(
            g,
            base + Vec3::Y * y + lean * t + wobble,
            Vec3::new(rx, ry, rx * rng.range(0.90, 1.10)),
            az,
            rng.range(-0.08, 0.08),
            crown_center,
            crown_radius,
            MAT_FOLIAGE_PINE,
            vary_tint(tint, rng.range(-8.0, 8.0)),
            rng.next_u64(),
        );
    }
}

// =============================================================================
// 4. Electric Dreams PCG Mossy Volcanic Boulders & Cliff Outcrops (~160 boulders)
// =============================================================================

fn place_pcg_boulders(
    world: &IslandWorld,
    g: &mut IslandGeometry,
    rng: &mut Rng,
    occupied: &mut Vec<(Vec2, f32)>,
    counts: &mut FloraCounts,
    anchors: &mut FloraAnchors,
) {
    let pool_xz = Vec2::new(PLUNGE_POOL_POS.x, PLUNGE_POOL_POS.z);
    let lake_xz = Vec2::new(ALPINE_LAKE_POS.x, ALPINE_LAKE_POS.z);
    let surf_xz = Vec2::new(SURF_COVE_POS.x, SURF_COVE_POS.z);
    let harbor_xz = Vec2::new(HARBOR_VILLAGE_POS.x, HARBOR_VILLAGE_POS.z);
    let old_town_xz = Vec2::new(OLD_TOWN_POS.x, OLD_TOWN_POS.z);
    let bunker_xz = Vec2::new(BUNKER_DOOR_POS.x, BUNKER_DOOR_POS.z);

    // A. Waterfall Plunge Pool Ring (~34 wet mossy boulders)
    for i in 0..34 {
        let a = (i as f32 / 34.0) * TAU + rng.range(-0.12, 0.12);
        // Leave south river outlet channel open around angle = -PI/2
        if angle_diff(a, -PI * 0.5).abs() < 0.34 {
            continue;
        }
        let r = rng.range(18.5, 31.0);
        let x = pool_xz.x + a.cos() * r;
        let z = pool_xz.y + a.sin() * r;
        if is_near_road(world, x, z, 2.5) || Vec2::new(x, z).distance(bunker_xz) < 16.0 {
            continue;
        }
        let y = world.terrain_height(x, z);
        let is_hero = i % 3 == 0;
        let scale = if is_hero {
            Vec3::new(
                rng.range(2.8, 4.1),
                rng.range(1.3, 2.25),
                rng.range(1.8, 2.8),
            )
        } else {
            Vec3::new(
                rng.range(0.95, 2.0),
                rng.range(0.75, 1.5),
                rng.range(0.95, 1.9),
            )
        };
        let wetness = lerp(0.95, 0.55, ((r - 18.0) / 14.0).clamp(0.0, 1.0));
        let start = g.solid_vertices.len();
        push_volcanic_boulder(
            g,
            Vec3::new(x, y - scale.y * 0.40, z),
            scale,
            rng.range(0.0, TAU),
            wetness,
            0.66,
            if is_hero { 2 } else { 1 },
            rng.next_u64(),
        );
        anchors.record(g, start, Vec2::new(x, z), y);
        counts.boulders += 1;
    }

    // B. South Riverbanks (~38 wet mossy boulders lining both banks)
    let river = world.river_spline();
    if river.len() >= 2 {
        let mut placed_river = 0_usize;
        for attempt in 0..140 {
            if placed_river >= 38 {
                break;
            }
            let t = rng.range(0.06, 0.94);
            let idx_f = t * (river.len() - 1) as f32;
            let i0 = (idx_f.floor() as usize).min(river.len() - 2);
            let frac = idx_f - i0 as f32;
            let p_riv = river[i0].lerp(river[i0 + 1], frac);
            let tang = (river[i0 + 1] - river[i0]).normalize_or_zero();
            let perp = Vec2::new(-tang.z, tang.x).normalize_or_zero();
            let side = if attempt % 2 == 0 { 1.0 } else { -1.0 };
            let bank_off = rng.range(7.8, 15.8);
            let x = p_riv.x + perp.x * side * bank_off;
            let z = p_riv.z + perp.y * side * bank_off;
            let p2 = Vec2::new(x, z);

            if is_near_road(world, x, z, 3.2) || p2.distance(pool_xz) < 22.0 {
                continue;
            }
            let y = world.terrain_height(x, z);
            if y < -0.8 || y > 10.0 {
                continue;
            }
            if !has_clearance(occupied, p2, 2.2) {
                continue;
            }

            let is_hero = placed_river % 6 == 0;
            let scale = if is_hero {
                Vec3::new(
                    rng.range(1.9, 3.1),
                    rng.range(1.2, 2.2),
                    rng.range(1.7, 2.8),
                )
            } else {
                Vec3::new(
                    rng.range(0.85, 1.75),
                    rng.range(0.65, 1.35),
                    rng.range(0.85, 1.65),
                )
            };
            let wetness = lerp(0.92, 0.42, ((bank_off - 7.5) / 9.0).clamp(0.0, 1.0));
            let start = g.solid_vertices.len();
            push_volcanic_boulder(
                g,
                Vec3::new(x, y - scale.y * 0.30, z),
                scale,
                rng.range(0.0, TAU),
                wetness,
                0.78,
                if is_hero { 2 } else { 1 },
                rng.next_u64(),
            );
            anchors.record(g, start, Vec2::new(x, z), y);
            occupied.push((p2, scale.x.max(scale.z) * 0.7));
            placed_river += 1;
            counts.boulders += 1;
        }
    }

    // C. Great Basalt Cliff Base Talus & Outcrops (~44 boulders)
    let mut placed_cliff = 0_usize;
    for _ in 0..220 {
        if placed_cliff >= 44 {
            break;
        }
        let x = rng.range(-155.0, 155.0);
        let cz = world.cliff_line_z(x);
        let z = cz - rng.range(9.0, 26.0);
        let p2 = Vec2::new(x, z);

        if is_near_road(world, x, z, 3.2)
            || p2.distance(pool_xz) < 26.0
            || p2.distance(bunker_xz) < 18.0
        {
            continue;
        }
        let y = world.terrain_height(x, z);
        if !(1.5..=26.0).contains(&y) {
            continue;
        }
        // Coherent clustering via noise
        if fbm2(p2 * 0.06, 2) < 0.34 {
            continue;
        }
        if !has_clearance(occupied, p2, 2.8) {
            continue;
        }

        let is_hero = placed_cliff % 5 == 0;
        let scale = if is_hero {
            Vec3::new(
                rng.range(2.6, 4.4),
                rng.range(2.0, 3.4),
                rng.range(2.2, 3.8),
            )
        } else {
            Vec3::new(
                rng.range(1.1, 2.4),
                rng.range(0.85, 1.9),
                rng.range(1.0, 2.2),
            )
        };
        let mist_wet = if x.abs() < 32.0 { 0.80 } else { 0.22 };
        let start = g.solid_vertices.len();
        push_volcanic_boulder(
            g,
            Vec3::new(x, y - scale.y * 0.34, z),
            scale,
            rng.range(0.0, TAU),
            mist_wet,
            0.72,
            if is_hero { 2 } else { 1 },
            rng.next_u64(),
        );
        anchors.record(g, start, Vec2::new(x, z), y);
        occupied.push((p2, scale.x.max(scale.z) * 0.72));
        placed_cliff += 1;
        counts.boulders += 1;
    }

    // D. SW Surf Cove Headlands & Coastal Volcanic Outcrops (~30 boulders)
    let surf_angle = surf_xz.y.atan2(surf_xz.x);
    let mut placed_cove = 0_usize;
    for attempt in 0..160 {
        if placed_cove >= 30 {
            break;
        }
        // Frame both headlands flanking SW Surf Cove (±0.28..0.52 rad from cove center)
        let side = if attempt % 2 == 0 { 1.0 } else { -1.0 };
        let a = surf_angle + side * rng.range(0.24, 0.56);
        let coast_r = world.coast_radius_at(a);
        let r = coast_r + rng.range(-16.0, 8.0);
        let x = r * a.cos();
        let z = r * a.sin();
        let p2 = Vec2::new(x, z);

        if is_near_road(world, x, z, 3.0) || p2.distance(harbor_xz) < 30.0 {
            continue;
        }
        let y = world.terrain_height(x, z);
        if !(-1.5..=8.5).contains(&y) {
            continue;
        }
        if !has_clearance(occupied, p2, 2.6) {
            continue;
        }

        let is_hero = placed_cove % 5 == 0;
        let scale = if is_hero {
            Vec3::new(
                rng.range(2.4, 4.0),
                rng.range(1.5, 2.6),
                rng.range(2.2, 3.6),
            )
        } else {
            Vec3::new(
                rng.range(1.0, 2.1),
                rng.range(0.75, 1.5),
                rng.range(1.0, 2.0),
            )
        };
        let wetness = smoothstep(3.5, 0.0, y).max(0.25);
        let start = g.solid_vertices.len();
        push_volcanic_boulder(
            g,
            Vec3::new(x, y - scale.y * 0.30, z),
            scale,
            rng.range(0.0, TAU),
            wetness,
            0.48,
            if is_hero { 2 } else { 1 },
            rng.next_u64(),
        );
        anchors.record(g, start, Vec2::new(x, z), y);
        occupied.push((p2, scale.x.max(scale.z) * 0.72));
        placed_cove += 1;
        counts.boulders += 1;
    }

    // E. Alpine Lake Shore & Highland Plateau Outcrops (~18 boulders)
    let mut placed_highland = 0_usize;
    for attempt in 0..120 {
        if placed_highland >= 18 {
            break;
        }
        let (x, z) = if attempt < 70 {
            // Ringing the alpine source lake shore
            let a = rng.range(0.0, TAU);
            let r = rng.range(31.0, 41.0);
            (lake_xz.x + a.cos() * r, lake_xz.y + a.sin() * r)
        } else {
            (rng.range(-130.0, 130.0), rng.range(24.0, 145.0))
        };
        let p2 = Vec2::new(x, z);
        if p2.distance(old_town_xz) < 44.0 || is_near_road(world, x, z, 3.0) {
            continue;
        }
        let y = world.terrain_height(x, z);
        if y < 35.0 {
            continue;
        }
        if !has_clearance(occupied, p2, 3.0) {
            continue;
        }

        let scale = Vec3::new(
            rng.range(1.3, 2.6),
            rng.range(0.9, 1.8),
            rng.range(1.2, 2.5),
        );
        let near_lake = p2.distance(lake_xz) < 38.0;
        let start = g.solid_vertices.len();
        push_volcanic_boulder(
            g,
            Vec3::new(x, y - scale.y * 0.32, z),
            scale,
            rng.range(0.0, TAU),
            if near_lake { 0.65 } else { 0.18 },
            0.88,
            1,
            rng.next_u64(),
        );
        anchors.record(g, start, Vec2::new(x, z), y);
        occupied.push((p2, scale.x.max(scale.z) * 0.72));
        placed_highland += 1;
        counts.boulders += 1;
    }
}

/// Shape and weather an outcrop with the same seeded geological primitives as Oxide.
#[allow(clippy::too_many_arguments)]
fn push_volcanic_boulder(
    g: &mut IslandGeometry,
    center: Vec3,
    scale: Vec3,
    yaw: f32,
    wetness: f32,
    moss_strength: f32,
    subdiv: u32,
    seed: u64,
) {
    let archetype = if wetness >= 0.60 && subdiv <= 1 {
        RockArchetype::RiverCobble
    } else if seed % 4 == 0 || (wetness >= 0.60 && scale.x >= scale.y * 1.35) {
        RockArchetype::SlateSlabs
    } else {
        RockArchetype::ColumnarBasalt
    };
    // Cook shape in a canonical volume, then fit it inside the authored placement envelope.
    let mut config = RockForgeConfig::preset(archetype, 1.0, 1.6, seed);
    config.subdivisions = if subdiv > 1 || scale.max_element() >= 2.75 {
        4
    } else {
        2
    };
    let rock = RockForgeGenerator::build(&config).expect("valid Fernbank RockForge preset");
    let (min, max) = rock.vertices.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(min, max), vertex| (min.min(vertex.position), max.max(vertex.position)),
    );
    let local_mid = (min + max) * 0.5;
    let fit = scale * Vec3::new(0.94, 0.93, 0.94) / ((max - min) * 0.5);
    let (sin, cos) = yaw.sin_cos();
    let rotate = |v: Vec3| Vec3::new(v.x * cos - v.z * sin, v.y, v.x * sin + v.z * cos);
    let base = g.solid_vertices.len() as u32;
    let colored_mineral = ((seed >> 25) & 0xff) as f32 / 255.0;
    let moss_variation = 0.45 + 0.45 * ((seed >> 16) & 0xff) as f32 / 255.0;

    for vertex in rock.vertices {
        let local = (vertex.position - local_mid) * fit;
        let p = center + rotate(local);
        let n = rotate(vertex.normal / fit).normalize_or(Vec3::Y);
        let mineral = vertex.mineral * 0.75 + colored_mineral * 0.25;
        let dust = vertex.deposition * (1.0 - wetness) * 0.38;
        let moss = smoothstep(0.50, 0.92, n.y)
            * smoothstep(0.22, 0.80, vertex.moisture + wetness * 0.44)
            * moss_strength
            * moss_variation;
        let stone =
            Vec3::new(165.0, 165.0, 163.0).lerp(Vec3::new(210.0, 196.0, 172.0), mineral + dust);
        let rgb = stone.lerp(Vec3::new(135.0, 156.0, 111.0), moss);
        let tint = [rgb.x as u8, rgb.y as u8, rgb.z as u8, 255];
        let ao = (0.72 + 0.28 * vertex.crevice_ao)
            * lerp(0.68, 1.0, smoothstep(-0.4, 0.7, local.y / scale.y));
        let surface_wetness = (wetness * (0.76 + vertex.moisture * 0.24)).clamp(0.0, 1.0);
        g.solid_vertices.push(IslandVertex::new(
            p,
            n,
            MAT_WEATHERED_ROCK,
            Vec2::new(p.x, p.z) * 0.08,
            surface_wetness,
            ao,
            tint,
        ));
    }
    g.solid_indices
        .extend(rock.indices.into_iter().map(|index| base + index));
}

// =============================================================================
// 5. Underwater Kelp Forest (~90 clusters flanking the submerged glass tunnel)
// =============================================================================

fn place_kelp_forest(
    world: &IslandWorld,
    g: &mut IslandGeometry,
    rng: &mut Rng,
    counts: &mut FloraCounts,
    anchors: &mut FloraAnchors,
) {
    let cluster_count = 90_usize;
    for i in 0..cluster_count {
        let a = (i as f32 / cluster_count as f32) * TAU + rng.range(-0.025, 0.025);
        let side = if i % 2 == 0 { -1.0_f32 } else { 1.0 };
        let r = TUNNEL_RING_RADIUS_M + side * rng.range(7.5, 17.5);
        let x = r * a.cos();
        let z = r * a.sin();
        let y = world.terrain_height(x, z);
        let h = rng.range(4.4, 9.6);
        let start = g.solid_vertices.len();
        build_kelp_cluster(g, Vec3::new(x, y - 0.18, z), h, a, rng.next_u64());
        anchors.record(g, start, Vec2::new(x, z), y);
        counts.kelp_clusters += 1;
    }
}

fn build_kelp_cluster(g: &mut IslandGeometry, base: Vec3, height: f32, yaw: f32, seed: u64) {
    let mut rng = Rng::new(seed);
    // Small seabed holdfast stone
    push_octahedron_cluster(
        g,
        base + Vec3::Y * 0.18,
        Vec3::new(0.45, 0.28, 0.42),
        yaw,
        base + Vec3::Y * 0.25,
        MAT_BASALT_CLIFF,
        1.0,
        0.65,
        [88, 108, 98, 255],
    );

    // 4 sinuous organic kelp ribbons per cluster
    for strand in 0..4 {
        let a = yaw + strand as f32 * 1.57 + rng.range(-0.25, 0.25);
        let dir = Vec3::new(a.cos(), 0.0, a.sin());
        let perp = Vec3::new(-dir.z, 0.0, dir.x);
        let offset = dir * rng.range(0.18, 0.55);
        let sh = height * rng.range(0.68, 1.08);
        let segs = 5_usize;
        let tint = vary_tint([44, 152, 114, 255], rng.range(-12.0, 14.0));

        let mut p0 = base + offset;
        let mut w0 = 0.28;
        for s in 1..=segs {
            let t = s as f32 / segs as f32;
            let sway = (t * PI * 1.7 + a).sin() * 0.52 * t;
            let drift = (t * PI * 0.9 + a * 0.5).cos() * 0.24 * t;
            let p1 = base + offset + Vec3::Y * (sh * t) + dir * sway + perp * drift;
            let w1 = (0.34 * (1.0 - 0.42 * t) * (0.75 + 0.25 * (t * TAU).sin())).max(0.06);
            let n = (dir + Vec3::Y * 0.25).normalize_or_zero();

            push_lit_quad(
                g,
                p0 - perp * w0,
                p1 - perp * w1,
                p1 + perp * w1,
                p0 + perp * w0,
                n,
                MAT_FOLIAGE_PALM,
                Vec2::new(0.0, (s - 1) as f32 / segs as f32),
                Vec2::new(1.0, t),
                1.0,
                lerp(0.68, 0.94, (s - 1) as f32 / segs as f32),
                lerp(0.68, 0.94, t),
                tint,
            );
            p0 = p1;
            w0 = w1;
        }
    }
}

// =============================================================================
// Shared Dryad Geometry & Allometry Helpers
// =============================================================================

/// da Vinci pipe-model child radii: `sum(r_child^2.2) == r_parent^2.2`.
fn pipe_child_radii(r_parent: f32, weights: &[f32]) -> [f32; 5] {
    let mut out = [0.05_f32; 5];
    let sum_w: f32 = weights.iter().copied().sum::<f32>().max(1e-4);
    let inv_p = 1.0 / PIPE_EXPONENT;
    for (i, &w) in weights.iter().take(5).enumerate() {
        out[i] = r_parent * (w.max(1e-4) / sum_w).powf(inv_p);
    }
    out
}

/// Smooth tapered bark tube along a 3D polyline using parallel-transport frames.
#[allow(clippy::too_many_arguments)]
fn push_tapered_tube(
    g: &mut IslandGeometry,
    pts: &[Vec3],
    radii: &[f32],
    sides: usize,
    mat: u32,
    wetness: f32,
    tint: [u8; 4],
    cap_top: bool,
) {
    if pts.len() < 2 || pts.len() != radii.len() {
        return;
    }
    let mut ring_starts = Vec::with_capacity(pts.len());
    let mut prev_right = Vec3::X;

    for (idx, (&c, &r)) in pts.iter().zip(radii.iter()).enumerate() {
        let tang = if idx == 0 {
            (pts[1] - pts[0]).normalize_or_zero()
        } else if idx + 1 == pts.len() {
            (pts[idx] - pts[idx - 1]).normalize_or_zero()
        } else {
            (pts[idx + 1] - pts[idx - 1]).normalize_or_zero()
        };
        let tang = if tang.length_squared() < 1e-5 {
            Vec3::Y
        } else {
            tang
        };
        let (right, fwd) = parallel_frame(tang, prev_right);
        prev_right = right;

        let t = idx as f32 / (pts.len() - 1) as f32;
        let ao = lerp(0.72, 0.92, t);
        let start = g.solid_vertices.len() as u32;
        ring_starts.push(start);

        for s in 0..=sides {
            let a = (s as f32 / sides as f32) * TAU;
            let n = (right * a.cos() + fwd * a.sin()).normalize_or_zero();
            let pos = c + n * r;
            g.solid_vertices.push(IslandVertex::new(
                pos,
                n,
                mat,
                Vec2::new(s as f32 / sides as f32, t * 3.0),
                wetness,
                ao,
                tint,
            ));
        }
    }

    for seg in 0..pts.len() - 1 {
        let r0 = ring_starts[seg];
        let r1 = ring_starts[seg + 1];
        for s in 0..sides as u32 {
            let a0 = r0 + s;
            let a1 = r0 + s + 1;
            let b0 = r1 + s;
            let b1 = r1 + s + 1;
            g.solid_indices.extend_from_slice(&[a0, a1, b1, a0, b1, b0]);
        }
    }

    if cap_top {
        let top_c = *pts.last().unwrap_or(&Vec3::ZERO);
        let top_r_start = *ring_starts.last().unwrap_or(&0);
        let c_idx = g.solid_vertices.len() as u32;
        g.solid_vertices.push(IslandVertex::new(
            top_c,
            Vec3::Y,
            mat,
            Vec2::splat(0.5),
            wetness,
            0.90,
            tint,
        ));
        for s in 0..sides as u32 {
            g.solid_indices
                .extend_from_slice(&[c_idx, top_r_start + s, top_r_start + s + 1]);
        }
    }
}

/// Organic deformed icosahedron foliage volume (20 triangles) with 70% outward
/// canopy sphere-normals for soft AAA sunlit wrap and interior self-occlusion AO.
#[allow(clippy::too_many_arguments)]
fn push_foliage_cluster(
    g: &mut IslandGeometry,
    center: Vec3,
    radii: Vec3,
    yaw: f32,
    pitch: f32,
    crown_center: Vec3,
    crown_radius: f32,
    mat: u32,
    tint: [u8; 4],
    seed: u64,
) {
    let (verts_unit, tris) = base_icosahedron();
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let phase = ((seed & 0xFFFF) as f32 / 65535.0) * TAU;

    let mut world_pos = [Vec3::ZERO; 12];
    for (i, &u) in verts_unit.iter().enumerate() {
        // Organic lobe perturbation so every cluster has irregular tufted silhouettes
        let lobe = 1.0
            + 0.20 * (u.x * 3.1 + u.z * 2.7 + phase).sin()
            + 0.14 * (u.y * 4.2 - u.x * 2.3 + phase * 1.7).cos();
        let v = Vec3::new(u.x * radii.x, u.y * radii.y, u.z * radii.z) * lobe;
        // Pitch then yaw
        let vp = Vec3::new(v.x, v.y * cp - v.z * sp, v.y * sp + v.z * cp);
        let vy = Vec3::new(vp.x * cy - vp.z * sy, vp.y, vp.x * sy + vp.z * cy);
        world_pos[i] = center + vy;
    }

    let base = g.solid_vertices.len() as u32;
    for (i, &p) in world_pos.iter().enumerate() {
        let n_geom = (p - center).normalize_or_zero();
        // 70% canopy sphere-normal outward from crown center + 30% local cluster normal
        let n = blend_sphere_normal(p, n_geom, crown_center, 0.70);

        // Interior self-occlusion AO: darker deep inside crown & underneath, bright on sunlit outer shell
        let rel = p - crown_center;
        let radial_t = (rel.length() / crown_radius.max(0.5)).clamp(0.0, 1.2);
        let up_t = ((n.y + 1.0) * 0.5).clamp(0.0, 1.0);
        let ao = (0.46 + 0.34 * radial_t.min(1.0) + 0.22 * up_t).clamp(0.45, 1.0);

        // Subtle sunlit tip warmth on outer upper vertices
        let v_tint = if up_t > 0.62 && radial_t > 0.65 {
            vary_tint(tint, 10.0)
        } else if radial_t < 0.45 {
            scale_tint(tint, 0.84)
        } else {
            tint
        };

        let u = verts_unit[i];
        let uv = Vec2::new(u.x * 0.5 + 0.5, u.z * 0.5 + 0.5);
        g.solid_vertices
            .push(IslandVertex::new(p, n, mat, uv, 0.06, ao, v_tint));
    }

    for &[i0, i1, i2] in &tris {
        g.solid_indices
            .extend_from_slice(&[base + i0 as u32, base + i1 as u32, base + i2 as u32]);
    }
}

/// Compact 8-triangle octahedron cluster (used for coconuts and seabed kelp holdfasts).
#[allow(clippy::too_many_arguments)]
fn push_octahedron_cluster(
    g: &mut IslandGeometry,
    center: Vec3,
    radii: Vec3,
    yaw: f32,
    crown_center: Vec3,
    mat: u32,
    wetness: f32,
    ao: f32,
    tint: [u8; 4],
) {
    let (sy, cy) = yaw.sin_cos();
    let unit: [Vec3; 6] = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    let tris: [[u32; 3]; 8] = [
        [2, 4, 0],
        [2, 0, 5],
        [2, 5, 1],
        [2, 1, 4],
        [3, 0, 4],
        [3, 5, 0],
        [3, 1, 5],
        [3, 4, 1],
    ];
    let base = g.solid_vertices.len() as u32;
    for u in unit {
        let local = Vec3::new(u.x * radii.x, u.y * radii.y, u.z * radii.z);
        let rot = Vec3::new(
            local.x * cy - local.z * sy,
            local.y,
            local.x * sy + local.z * cy,
        );
        let p = center + rot;
        let n = blend_sphere_normal(p, rot.normalize_or_zero(), crown_center, 0.35);
        g.solid_vertices.push(IslandVertex::new(
            p,
            n,
            mat,
            Vec2::new(u.x * 0.5 + 0.5, u.z * 0.5 + 0.5),
            wetness,
            ao,
            tint,
        ));
    }
    for [a, b, c] in tris {
        g.solid_indices
            .extend_from_slice(&[base + a, base + b, base + c]);
    }
}

#[allow(clippy::too_many_arguments)]
fn push_lit_quad(
    g: &mut IslandGeometry,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    normal: Vec3,
    mat: u32,
    uv0: Vec2,
    uv1: Vec2,
    wetness: f32,
    ao0: f32,
    ao1: f32,
    tint: [u8; 4],
) {
    let n = normal.normalize_or_zero();
    let n = if n.length_squared() < 1e-4 {
        Vec3::Y
    } else {
        n
    };
    let base = g.solid_vertices.len() as u32;
    g.solid_vertices.push(IslandVertex::new(
        p0,
        n,
        mat,
        Vec2::new(uv0.x, uv0.y),
        wetness,
        ao0,
        tint,
    ));
    g.solid_vertices.push(IslandVertex::new(
        p1,
        n,
        mat,
        Vec2::new(uv0.x, uv1.y),
        wetness,
        ao1,
        tint,
    ));
    g.solid_vertices.push(IslandVertex::new(
        p2,
        n,
        mat,
        Vec2::new(uv1.x, uv1.y),
        wetness,
        ao1,
        tint,
    ));
    g.solid_vertices.push(IslandVertex::new(
        p3,
        n,
        mat,
        Vec2::new(uv1.x, uv0.y),
        wetness,
        ao0,
        tint,
    ));
    g.solid_indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

// =============================================================================
// Icosphere Subdivision (for Rocks & Foliage)
// =============================================================================

fn base_icosahedron() -> ([Vec3; 12], [[usize; 3]; 20]) {
    let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let raw = [
        Vec3::new(-1.0, phi, 0.0),
        Vec3::new(1.0, phi, 0.0),
        Vec3::new(-1.0, -phi, 0.0),
        Vec3::new(1.0, -phi, 0.0),
        Vec3::new(0.0, -1.0, phi),
        Vec3::new(0.0, 1.0, phi),
        Vec3::new(0.0, -1.0, -phi),
        Vec3::new(0.0, 1.0, -phi),
        Vec3::new(phi, 0.0, -1.0),
        Vec3::new(phi, 0.0, 1.0),
        Vec3::new(-phi, 0.0, -1.0),
        Vec3::new(-phi, 0.0, 1.0),
    ];
    let mut verts = [Vec3::ZERO; 12];
    for (i, v) in raw.iter().enumerate() {
        verts[i] = v.normalize();
    }
    let tris = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    (verts, tris)
}

// =============================================================================
// Spatial Queries, Math & Deterministic Noise / PRNG
// =============================================================================

fn is_near_road(world: &IslandWorld, x: f32, z: f32, margin: f32) -> bool {
    if world.is_on_road(x, z) {
        return true;
    }
    if margin <= 0.0 {
        return false;
    }
    world.is_on_road(x + margin, z)
        || world.is_on_road(x - margin, z)
        || world.is_on_road(x, z + margin)
        || world.is_on_road(x, z - margin)
}

fn has_clearance(occupied: &[(Vec2, f32)], pos: Vec2, radius: f32) -> bool {
    for &(other, other_r) in occupied {
        let min_d = radius + other_r;
        if pos.distance_squared(other) < min_d * min_d {
            return false;
        }
    }
    true
}

fn distance_to_polyline_xz(pts: &[Vec3], p: Vec2) -> f32 {
    if pts.len() < 2 {
        return f32::MAX;
    }
    let mut best_sq = f32::MAX;
    for seg in pts.windows(2) {
        let a = Vec2::new(seg[0].x, seg[0].z);
        let b = Vec2::new(seg[1].x, seg[1].z);
        let ab = b - a;
        let len_sq = ab.length_squared().max(1e-6);
        let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
        let proj = a + ab * t;
        best_sq = best_sq.min(p.distance_squared(proj));
    }
    best_sq.sqrt()
}

fn parallel_frame(tang: Vec3, prev_right: Vec3) -> (Vec3, Vec3) {
    let mut right = prev_right - tang * prev_right.dot(tang);
    if right.length_squared() < 1e-4 {
        let fallback = if tang.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
        right = tang.cross(fallback);
    }
    right = right.normalize_or_zero();
    let fwd = tang.cross(right).normalize_or_zero();
    (right, fwd)
}

fn blend_sphere_normal(pos: Vec3, n_geom: Vec3, crown_center: Vec3, sphere_weight: f32) -> Vec3 {
    let n_sphere = (pos - crown_center).normalize_or_zero();
    let blended = n_geom * (1.0 - sphere_weight) + n_sphere * sphere_weight;
    let out = blended.normalize_or_zero();
    if out.length_squared() < 1e-4 {
        Vec3::Y
    } else {
        out
    }
}

fn sample_polyline(pts: &[Vec3], t: f32) -> Vec3 {
    if pts.is_empty() {
        return Vec3::ZERO;
    }
    if pts.len() == 1 {
        return pts[0];
    }
    let f = t.clamp(0.0, 1.0) * (pts.len() - 1) as f32;
    let i0 = (f.floor() as usize).min(pts.len() - 2);
    pts[i0].lerp(pts[i0 + 1], f - i0 as f32)
}

fn sample_scalar(vals: &[f32], t: f32) -> f32 {
    if vals.is_empty() {
        return 0.1;
    }
    if vals.len() == 1 {
        return vals[0];
    }
    let f = t.clamp(0.0, 1.0) * (vals.len() - 1) as f32;
    let i0 = (f.floor() as usize).min(vals.len() - 2);
    lerp(vals[i0], vals[i0 + 1], f - i0 as f32)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let d = edge1 - edge0;
    if d.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / d).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn angle_diff(a: f32, b: f32) -> f32 {
    let mut d = (a - b) % TAU;
    if d > PI {
        d -= TAU;
    } else if d < -PI {
        d += TAU;
    }
    d
}

fn vary_tint(base: [u8; 4], delta: f32) -> [u8; 4] {
    [
        (base[0] as f32 + delta).clamp(0.0, 255.0) as u8,
        (base[1] as f32 + delta).clamp(0.0, 255.0) as u8,
        (base[2] as f32 + delta * 0.7).clamp(0.0, 255.0) as u8,
        base[3],
    ]
}

fn scale_tint(base: [u8; 4], s: f32) -> [u8; 4] {
    [
        (base[0] as f32 * s).clamp(0.0, 255.0) as u8,
        (base[1] as f32 * s).clamp(0.0, 255.0) as u8,
        (base[2] as f32 * s).clamp(0.0, 255.0) as u8,
        base[3],
    ]
}

/// Deterministic SplitMix64 PRNG.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as u32) as f32 / 16_777_216.0
    }

    #[inline]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

#[inline]
fn hash_2d(x: i32, z: i32, salt: u64) -> u64 {
    let mut k = ((x as u32 as u64) << 32) | (z as u32 as u64);
    k ^= salt;
    k = (k ^ (k >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    k = (k ^ (k >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    k ^ (k >> 31)
}

#[inline]
fn hash_to_unit(h: u64) -> f32 {
    ((h >> 40) as u32) as f32 / 16_777_216.0
}

fn value_noise2(p: Vec2) -> f32 {
    let ix = p.x.floor() as i32;
    let iz = p.y.floor() as i32;
    let fx = p.x - ix as f32;
    let fz = p.y - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let a = hash_to_unit(hash_2d(ix, iz, 0x517C_C1B7));
    let b = hash_to_unit(hash_2d(ix + 1, iz, 0x517C_C1B7));
    let c = hash_to_unit(hash_2d(ix, iz + 1, 0x517C_C1B7));
    let d = hash_to_unit(hash_2d(ix + 1, iz + 1, 0x517C_C1B7));

    lerp(lerp(a, b, ux), lerp(c, d, ux), uz)
}

fn fbm2(mut p: Vec2, octaves: usize) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    for _ in 0..octaves {
        sum += value_noise2(p) * amp;
        norm += amp;
        p = p * 2.03 + Vec2::new(13.7, -9.2);
        amp *= 0.5;
    }
    if norm > 0.0 { sum / norm } else { 0.5 }
}

// =============================================================================
// Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::super::types::ISLAND_SEED;
    use super::*;

    #[test]
    fn grass_instance_layout_is_32_bytes() {
        assert_eq!(std::mem::size_of::<GrassInstance>(), 32);
    }

    #[test]
    fn rocky_outcrop_is_repeatable_rooted_and_inside_its_placement_envelope() {
        let world = IslandWorld::new(ISLAND_SEED);
        let ground = world.terrain_height(-43.0, -29.0);
        let scale = Vec3::new(3.9, 1.8, 2.4);
        let center = Vec3::new(-43.0, ground - scale.y * 0.4, -29.0);
        let mut outcrop = IslandGeometry::default();
        let mut repeated = IslandGeometry::default();
        for geometry in [&mut outcrop, &mut repeated] {
            push_volcanic_boulder(geometry, center, scale, 0.0, 0.72, 0.64, 2, 19);
        }
        assert_eq!(outcrop.solid_indices, repeated.solid_indices);
        assert_eq!(outcrop.solid_indices.len() / 3, 192);
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for (first, second) in outcrop.solid_vertices.iter().zip(&repeated.solid_vertices) {
            assert_eq!(first.position, second.position);
            assert_eq!(first.tint_pack, second.tint_pack);
            assert_eq!(first.material_id, MAT_WEATHERED_ROCK);
            let [x, y, z] = first.position;
            assert!((x - center.x).abs() <= scale.x && (z - center.z).abs() <= scale.z);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        assert!(min_y < ground - 1.0 && max_y > ground + 0.8);
    }

    #[test]
    fn dryad_flora_and_rocks_produce_valid_finite_geometry() {
        let world = IslandWorld::new(ISLAND_SEED);
        let mut geo = IslandGeometry::default();
        build_dryad_flora_and_rocks(&world, &mut geo);

        assert!(
            !geo.solid_vertices.is_empty(),
            "Expected procedural flora & rock vertices"
        );
        assert!(
            !geo.solid_indices.is_empty(),
            "Expected procedural flora & rock indices"
        );
        assert_eq!(
            geo.solid_indices.len() % 3,
            0,
            "Indices must form complete triangles"
        );

        let tri_count = geo.solid_indices.len() / 3;
        assert!(
            (60_000..=180_000).contains(&tri_count),
            "Expected smart triangle budget (60K..180K), got {tri_count}"
        );

        let vlen = geo.solid_vertices.len() as u32;
        for (idx, v) in geo.solid_vertices.iter().enumerate() {
            assert!(
                v.position.iter().all(|c| c.is_finite()),
                "Non-finite vertex position at {idx}: {:?}",
                v.position
            );
            assert!(
                v.normal.iter().all(|c| c.is_finite()),
                "Non-finite vertex normal at {idx}: {:?}",
                v.normal
            );
            assert!(v.wetness.is_finite() && v.ao.is_finite());
        }
        for &i in &geo.solid_indices {
            assert!(i < vlen, "Index {i} out of bounds ({vlen})");
        }
    }

    #[test]
    fn grass_instances_meet_density_and_exclusion_contracts() {
        let world = IslandWorld::new(ISLAND_SEED);
        let grass = build_grass_instances(&world);

        assert!(
            grass.len() >= 30_000,
            "Expected >= 30,000 grass tufts, got {}",
            grass.len()
        );

        for (idx, inst) in grass.iter().enumerate() {
            let [x, y, z] = inst.root_pos;
            assert!(
                x.is_finite() && y.is_finite() && z.is_finite(),
                "Non-finite grass root at {idx}"
            );
            assert!(
                inst.scale.is_finite() && (0.60..=1.50).contains(&inst.scale),
                "Out-of-range grass scale at {idx}: {}",
                inst.scale
            );
            assert!(
                y >= 2.0,
                "Grass tuft {idx} placed underwater/beach at y={y} ({x}, {z})"
            );
            assert!(
                !world.is_on_road(x, z),
                "Grass tuft {idx} placed on road at ({x}, {z})"
            );
        }
    }
}
