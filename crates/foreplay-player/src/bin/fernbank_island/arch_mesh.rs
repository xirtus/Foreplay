// SPDX-License-Identifier: MPL-2.0
//! Pure-math procedural mesh builder for Fernbank Island.
//!
//! Generates unified solid (`IslandVertex`) and translucent (`TranslucentVertex`)
//! indexed triangle meshes for terrain, roads/switchbacks/bridges, NW Walled Old Town,
//! SE Timber Harbor Village, SW Surf Shack, NE Lookout & Weather Spire, triple
//! waterfalls & hydrology, subterranean Voyager Dark-Ops Facility & Tartarus SDF Cavern,
//! full-ring submerged underwater glass tunnel + observation domes + south spur,
//! and procedural coastal palms, highland pines, and underwater kelp.

#![allow(dead_code)]

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use bevy_math::{Vec2, Vec3, Vec3Swizzles};

use super::ford::alpine_sample;
use super::paved_causeway::{APRON, EDGE, FIRST_KNOT, LAST_KNOT, PavedCauseway, SupportId};
use super::types::{
    ALPINE_LAKE_POS, BUNKER_DOOR_POS, DARK_OPS_CORE_POS, HARBOR_VILLAGE_POS, IslandVertex,
    LOOKOUT_SPIRE_POS, MAT_ASPHALT_ROAD, MAT_BASALT_CLIFF, MAT_CAUSEWAY_PAVEMENT, MAT_COBBLESTONE,
    MAT_DARK_GUNMETAL, MAT_EMISSIVE_AMBER, MAT_EMISSIVE_CRIMSON, MAT_EMISSIVE_CYAN, MAT_GRASS_MOSS,
    MAT_LIMESTONE_WALL, MAT_SAND, MAT_TERRACOTTA_ROOF, MAT_TIMBER_DOCK, MAT_VEHICLE_PAINT,
    OBS_DOME_SE_POS, OBS_DOME_SW_POS, OLD_TOWN_POS, PLUNGE_POOL_POS, SDF_CAVE_POS, SEA_LEVEL_M,
    SURF_COVE_POS, TUNNEL_RADIUS_M, TranslucentVertex,
};
use super::world_gen::{COASTAL_ROAD_HALF_WIDTH_M, IslandWorld, ROAD_RIBBON_LIFT_M};

/// Combined static solid + translucent island geometry ready for GPU buffer upload.
#[derive(Clone, Debug, Default)]
pub struct IslandGeometry {
    pub solid_vertices: Vec<IslandVertex>,
    pub solid_indices: Vec<u32>,
    pub translucent_vertices: Vec<TranslucentVertex>,
    pub translucent_indices: Vec<u32>,
}

const WHITE: [u8; 4] = [255, 255, 255, 255];

/// Build the complete Fernbank Island procedural geometry from `world`.
pub fn build_island_geometry(world: &IslandWorld) -> IslandGeometry {
    build_island_geometry_inner(world, None)
}

pub(super) fn build_island_geometry_with_flora(
    world: &IslandWorld,
    flora: &mut super::pcg_flora::FloraCache,
) -> IslandGeometry {
    build_island_geometry_inner(world, Some(flora))
}

fn build_island_geometry_inner(
    world: &IslandWorld,
    flora: Option<&mut super::pcg_flora::FloraCache>,
) -> IslandGeometry {
    let mut g = IslandGeometry {
        solid_vertices: Vec::with_capacity(180_000),
        solid_indices: Vec::with_capacity(560_000),
        translucent_vertices: Vec::with_capacity(34_000),
        translucent_indices: Vec::with_capacity(115_000),
    };

    // 1. High-resolution Island Terrain Mesh (220 x 220 grid across [-360, 360])
    build_terrain_mesh(world, &mut g);

    // 2. Roads: 2-lane Coastal Highway, River Bridge, East Cliff Switchbacks, NW Cobbled Ramp
    build_roads_and_bridges(world, &mut g);
    if let Some(trail) = &world.habitat_trail {
        trail.draw(world, &mut g);
    }

    // 3. NW Croatian/Greek Cliffside Walled Old Town (curtain wall, gate, ~32 houses, domed church)
    build_old_town(world, &mut g);

    // 4. SE Timber Harbor Village, SW Surf Shack (+ surfboard rack), NE Lookout & Weather Spire
    build_harbor_village(world, &mut g);
    build_surf_shack(world, &mut g);
    build_lookout_and_weather_spire(world, &mut g);

    // 5. Triple Cascading Waterfalls, Alpine Lake, Plunge Pool, South River, Ocean/Lagoon
    build_hydrology_meshes(world, &mut g);

    // 6. Subterranean Voyager Dark-Ops Facility, Cliff Blast Door & Tartarus 3D SDF Cavern
    build_dark_ops_and_sdf_cave(&mut g);

    // 7. Full-Ring Submerged Underwater Glass Tunnel, SW/SE Observation Domes & South Spur
    build_underwater_tunnel_network(world, &mut g);

    // 8. PCG Dryad Flora & Volcanic Rock Scatter
    if let Some(cache) = flora {
        cache.append_solid_geometry(&mut g);
    } else {
        super::pcg_flora::build_dryad_flora_and_rocks(world, &mut g);
    }

    g
}

// -----------------------------------------------------------------------------
// 1. Terrain Mesh (220 x 220 base grid across [-360, 360])
// -----------------------------------------------------------------------------

fn terrain_mesh_axes(world: &IslandWorld) -> (Vec<f32>, Vec<f32>) {
    const RES: usize = 220;
    const EXTENT: f32 = 360.0;
    let step = (EXTENT * 2.0) / RES as f32;

    // Refine full rows and columns over the accepted terrain tile. Faces
    // on either side use the same knots, including through the bunker portal.
    let bounds = world.terrain_delta_bounds();
    let coordinates = |axis| {
        let mut grid = Vec::with_capacity(RES + 78);
        for i in 0..=RES {
            let point = -EXTENT + i as f32 * step;
            grid.push(point);
            if i < RES {
                let mid = point + step * 0.5;
                let in_delta = bounds.is_some_and(|(lo, hi)| (lo[axis]..=hi[axis]).contains(&mid));
                let on_escarpment = axis == 1 && (-22.0..=24.0).contains(&mid);
                if in_delta || on_escarpment {
                    grid.push(mid);
                }
            }
        }
        grid
    };
    (coordinates(0), coordinates(1))
}

fn terrain_vertex(world: &IslandWorld, x: f32, z: f32) -> IslandVertex {
    let terrain_y = world.terrain_height(x, z);
    let mut y = world
        .paved
        .as_ref()
        .and_then(|road| road.support_at(Vec2::new(x, z)))
        .filter(|hit| hit.id != SupportId::BridgeDeck)
        .map_or(terrain_y, |hit| {
            // Leave clearance beneath the refined mesh, fading to its ground tie.
            let depth = ((APRON - hit.offset.abs()) / 2.5).clamp(0.0, 1.0) * 0.62;
            terrain_y.min(hit.point.y - depth)
        });
    let n = world.terrain_normal(x, z);
    let mat = world.surface_material_at(x, z, || (terrain_y, n));

    // Wetness elevated near shoreline, plunge pool, river, and alpine lake
    let p2 = Vec2::new(x, z);
    if world.on_habitat_trail(p2, 0.0) {
        // The strip has its own finer support samples. Leave clearance for the tread.
        y -= 0.12;
    }
    let shore_wet = smoothstep(2.2, -0.3, y);
    let pool_wet = smoothstep(
        38.0,
        14.0,
        p2.distance(Vec2::new(PLUNGE_POOL_POS.x, PLUNGE_POOL_POS.z)),
    );
    let lake_wet = if y > 32.0 {
        smoothstep(
            38.0,
            24.0,
            p2.distance(Vec2::new(ALPINE_LAKE_POS.x, ALPINE_LAKE_POS.z)),
        ) * 0.85
    } else {
        0.0
    };
    let cliff_mist = if z > -36.0 && z < 12.0 && x.abs() < 26.0 {
        smoothstep(26.0, 8.0, x.abs()) * 0.75
    } else {
        0.0
    };
    let wetness = shore_wet
        .max(pool_wet)
        .max(lake_wet)
        .max(cliff_mist)
        .clamp(0.0, 1.0);

    // Subtle ambient occlusion from slope & underwater depth
    let slope_ao = (0.55 + 0.45 * n.y).clamp(0.45, 1.0);
    let depth_ao = if y < -1.0 {
        (1.0 + y * 0.025).clamp(0.6, 1.0)
    } else {
        1.0
    };
    let ao = slope_ao * depth_ao;

    // Subtle natural material tint variation
    let mut tint = match mat {
        MAT_SAND => {
            if y < -2.0 {
                [190, 215, 220, 255]
            } else {
                [248, 236, 206, 255]
            }
        }
        MAT_GRASS_MOSS => {
            if y > 34.0 {
                [195, 209, 169, 255] // highland alpine meadow
            } else {
                [183, 200, 152, 255] // coastal meadow and exposed soil
            }
        }
        MAT_BASALT_CLIFF => [150, 148, 146, 255],
        MAT_ASPHALT_ROAD => [110, 114, 120, 255],
        MAT_COBBLESTONE => [212, 204, 190, 255],
        _ => WHITE,
    };
    if matches!(mat, MAT_GRASS_MOSS | MAT_BASALT_CLIFF) {
        let change = world.terrain_weathering_offset(x, z);
        if change != 0.0 {
            let exposed = [153.0, 142.0, 130.0];
            let spoil = [202.0, 178.0, 134.0];
            let shade = if change < 0.0 { exposed } else { spoil };
            let weight = smoothstep(0.018, 0.50, change.abs()) * 0.62;
            for (channel, target) in tint[..3].iter_mut().zip(shade) {
                *channel = (f32::from(*channel) * (1.0 - weight) + target * weight).round() as u8;
            }
        }
    }

    let uv = Vec2::new(x * 0.08, z * 0.08);
    IslandVertex::new(Vec3::new(x, y, z), n, mat, uv, wetness, ao, tint)
}

/// Update only the rows/columns whose heights or sampled normals can have changed.
pub(super) fn prepare_terrain_vertex_patches(
    world: &IslandWorld,
    [low, high]: [[f32; 2]; 2],
    pitch_m: f32,
) -> Vec<(usize, Vec<IslandVertex>)> {
    let (cols, rows) = terrain_mesh_axes(world);
    // The live world retains its surveyed tile grid. Terrain is the first solid mesh.
    let halo = pitch_m + super::world_gen::TERRAIN_NORMAL_RADIUS_M;
    let x0 = cols.partition_point(|x| *x < low[0] - halo);
    let x1 = cols.partition_point(|x| *x <= high[0] + halo);
    let z0 = rows.partition_point(|z| *z < low[1] - halo);
    let z1 = rows.partition_point(|z| *z <= high[1] + halo);
    let mut writes = Vec::with_capacity(z1 - z0);
    for (z, &wz) in rows.iter().enumerate().take(z1).skip(z0) {
        let start = z * cols.len() + x0;
        if x0 < x1 {
            let vertices = cols[x0..x1]
                .iter()
                .map(|&wx| terrain_vertex(world, wx, wz))
                .collect();
            writes.push((start, vertices));
        }
    }
    writes
}

fn build_terrain_mesh(world: &IslandWorld, g: &mut IslandGeometry) {
    let base_v = g.solid_vertices.len() as u32;
    let (cols, rows) = terrain_mesh_axes(world);
    for &z in &rows {
        for &x in &cols {
            g.solid_vertices.push(terrain_vertex(world, x, z));
        }
    }

    let stride = cols.len() as u32;
    for (iz, row) in rows.windows(2).enumerate() {
        let cz = (row[0] + row[1]) * 0.5;
        for (ix, col) in cols.windows(2).enumerate() {
            let cx = (col[0] + col[1]) * 0.5;
            // Punch a clean cliffside portal opening at the Voyager Dark-Ops blast door
            // so the terrain slope never slices through the recessed bunker entryway.
            if (cx - BUNKER_DOOR_POS.x).abs() < 6.5
                && cz > BUNKER_DOOR_POS.z - 2.0
                && cz < BUNKER_DOOR_POS.z + 18.0
            {
                continue;
            }
            let i00 = base_v + iz as u32 * stride + ix as u32;
            let i10 = i00 + 1;
            let i01 = i00 + stride;
            let i11 = i01 + 1;
            // Counter-clockwise upward-facing (+Y) winding
            g.solid_indices
                .extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Coastal Perimeter Highway, Switchbacks, River Bridge & NW Cobbled Ramp
// -----------------------------------------------------------------------------

fn build_roads_and_bridges(world: &IslandWorld, g: &mut IslandGeometry) {
    // A. Coastal Perimeter 2-lane Highway (closed loop, 9.0 m wide, raised 0.14 m above carved bed)
    let road = world.road_spline();
    extrude_road_ribbon(
        g,
        road,
        true,
        COASTAL_ROAD_HALF_WIDTH_M,
        0.24,
        MAT_ASPHALT_ROAD,
        MAT_LIMESTONE_WALL,
        [235, 235, 238, 255],
        true,
        world.paved.as_ref().map(|_| FIRST_KNOT..LAST_KNOT),
    );
    if let Some(paved) = &world.paved {
        append_paved_causeway(g, paved);
    }

    // Guardrail posts & rails on the outer coastal side of the perimeter highway
    let n = road.len();
    for i in (0..n).step_by(2) {
        let post = |index: usize| {
            let p = road[index];
            let prev = road[(index + n - 1) % n];
            let next = road[(index + 1) % n];
            let dir = (next - prev).with_y(0.0).normalize_or_zero();
            let right = Vec3::new(dir.z, 0.0, -dir.x);
            let outward = if p.xz().dot(right.xz()) >= 0.0 {
                right
            } else {
                -right
            };
            let post = p + outward * 4.75;
            let seat = world
                .paved
                .as_ref()
                .and_then(|cook| cook.support_at((p + outward * 4.42).xz()));
            seat.map_or(post, |hit| post.with_y(hit.point.y))
        };
        let p_a = post(i);
        let p_b = post((i + 2) % n);

        // Post at p_a
        push_box(
            g,
            p_a + Vec3::Y * 0.45,
            Vec3::new(0.14, 0.9, 0.14),
            0.0,
            MAT_DARK_GUNMETAL,
            0.1,
            0.85,
            [185, 192, 198, 255],
        );
        // Horizontal rail beam between p_a and p_b
        push_beam(
            g,
            p_a + Vec3::Y * 0.72,
            p_b + Vec3::Y * 0.72,
            0.10,
            0.18,
            MAT_DARK_GUNMETAL,
            0.1,
            0.9,
            [210, 215, 220, 255],
        );
    }

    // South River Mouth Bridge piers & side parapets around (-18, 4.9, -195)
    for pt in road.iter() {
        if pt.z < -172.0 && (pt.x + 18.0).abs() < 16.0 {
            // Pier columns down to seabed
            for side in [-3.8_f32, 3.8] {
                let pier_top = Vec3::new(pt.x + side * 0.25, pt.y - 0.15, pt.z + side);
                let pier_h = (pier_top.y + 3.2).max(2.0);
                push_cylinder(
                    g,
                    Vec3::new(pier_top.x, pier_top.y - pier_h * 0.5, pier_top.z),
                    0.55,
                    pier_h,
                    8,
                    MAT_LIMESTONE_WALL,
                    0.55,
                    0.8,
                    [188, 184, 178, 255],
                );
            }
        }
    }

    // B. East Cliffside S-Curve Switchbacks (open spline, 8.4 m wide, with retaining walls & guardrails)
    let sw = world.switchback_spline();
    extrude_road_ribbon(
        g,
        sw,
        false,
        4.2,
        0.35,
        MAT_ASPHALT_ROAD,
        MAT_BASALT_CLIFF,
        [225, 226, 230, 255],
        false,
        None,
    );
    // Downhill retaining buttresses & safety posts along switchbacks
    for i in (0..sw.len().saturating_sub(2)).step_by(3) {
        let a = sw[i];
        let b = sw[i + 2];
        let dir = (b - a).normalize_or_zero();
        let side = Vec3::new(-dir.z, 0.0, dir.x).normalize_or_zero();
        let outer = if side.x >= 0.0 { side } else { -side };
        let post_p = a + outer * 4.45;
        push_box(
            g,
            post_p + Vec3::Y * 0.5,
            Vec3::new(0.18, 1.0, 0.18),
            0.0,
            MAT_DARK_GUNMETAL,
            0.15,
            0.85,
            [220, 175, 70, 255],
        );
        push_beam(
            g,
            post_p + Vec3::Y * 0.78,
            b + outer * 4.45 + Vec3::Y * 0.78,
            0.10,
            0.16,
            MAT_DARK_GUNMETAL,
            0.15,
            0.9,
            [215, 218, 222, 255],
        );
        // Stone retaining wall drop below downhill shoulder
        let ground_y = world.terrain_height(post_p.x, post_p.z);
        let drop = (post_p.y - ground_y).clamp(1.2, 10.0);
        push_box(
            g,
            Vec3::new(post_p.x, post_p.y - drop * 0.5, post_p.z),
            Vec3::new(1.4, drop, 2.8),
            dir.z.atan2(dir.x),
            MAT_LIMESTONE_WALL,
            0.2,
            0.75,
            [170, 166, 160, 255],
        );
    }

    // C. NW Cobbled Ramp from Old Town Gate (-64, 38, 24) to SW Highway (-78, 5, -68)
    let ramp = world.nw_ramp_spline();
    extrude_road_ribbon(
        g,
        ramp,
        false,
        3.4,
        0.32,
        MAT_COBBLESTONE,
        MAT_LIMESTONE_WALL,
        [226, 218, 204, 255],
        false,
        None,
    );
    // Low Mediterranean limestone parapet walls along both edges of NW cobbled ramp
    for i in (0..ramp.len().saturating_sub(2)).step_by(2) {
        let a = ramp[i];
        let b = ramp[i + 2];
        let dir = (b - a).normalize_or_zero();
        let right = Vec3::new(dir.z, 0.0, -dir.x).normalize_or_zero();
        for s in [-3.55_f32, 3.55] {
            push_beam(
                g,
                a + right * s + Vec3::Y * 0.45,
                b + right * s + Vec3::Y * 0.45,
                0.38,
                0.85,
                MAT_LIMESTONE_WALL,
                0.1,
                0.85,
                [235, 228, 214, 255],
            );
        }
    }
}

fn append_paved_causeway(g: &mut IslandGeometry, road: &PavedCauseway) {
    let cols = road.columns();
    let rows = road.sections.len();
    let col_at = |offset| {
        (0..cols)
            .find(|&col| PavedCauseway::offset(col) == offset)
            .unwrap()
    };
    let pavement = col_at(-EDGE)..=col_at(EDGE);
    let bands = [
        (0, col_at(-5.5), MAT_GRASS_MOSS, [183, 200, 152, 255]),
        (
            col_at(-5.5),
            *pavement.start(),
            MAT_BASALT_CLIFF,
            [163, 151, 131, 255],
        ),
        (
            *pavement.start(),
            *pavement.end(),
            MAT_CAUSEWAY_PAVEMENT,
            WHITE,
        ),
        (
            *pavement.end(),
            col_at(5.5),
            MAT_BASALT_CLIFF,
            [163, 151, 131, 255],
        ),
        (col_at(5.5), cols - 1, MAT_GRASS_MOSS, [183, 200, 152, 255]),
    ];
    // Duplicate material seams without changing any of the support positions.
    for (first, last, material, tint) in bands {
        let base = g.solid_vertices.len() as u32;
        let band_cols = last - first + 1;
        for row in 0..rows {
            for col in first..=last {
                let point = road.vertices[row * cols + col];
                let cross = road.vertices[row * cols + (col + 1).min(cols - 1)]
                    - road.vertices[row * cols + col.saturating_sub(1)];
                let along = road.vertices[(row + 1).min(rows - 1) * cols + col]
                    - road.vertices[row.saturating_sub(1) * cols + col];
                g.solid_vertices.push(IslandVertex::new(
                    point,
                    along.cross(cross).normalize_or_zero(),
                    material,
                    Vec2::new(PavedCauseway::offset(col), road.sections[row].arc),
                    road.water_depth(point.xz()).mul_add(75.0, 0.03).min(0.95),
                    0.92,
                    tint,
                ));
            }
        }
        for row in 0..rows - 1 {
            if road.strip_id(row) == SupportId::BridgeDeck && material != MAT_CAUSEWAY_PAVEMENT {
                continue;
            }
            for col in first..last {
                for triangle in PavedCauseway::triangles(row, col) {
                    g.solid_indices.extend(triangle.map(|index| {
                        base + (index / cols * band_cols + index % cols - first) as u32
                    }));
                }
            }
        }
    }
    for row in road.deck.clone() {
        for side in [-1.0_f32, 1.0] {
            let col = col_at(side * EDGE);
            let a = road.vertices[row * cols + col];
            let b = road.vertices[(row + 1) * cols + col];
            let right = road.sections[row].tangent;
            let outward = Vec3::new(right.y, 0.0, -right.x) * side;
            let underside = Vec3::Y * 0.42;
            push_quad(
                g,
                a,
                b,
                b - underside,
                a - underside,
                outward,
                MAT_LIMESTONE_WALL,
                Vec2::ZERO,
                Vec2::ONE,
                0.1,
                0.87,
                [217, 211, 193, 255],
            );
        }
    }
    let (outlet, _, _) = road.outlet_survey();
    let inlet = Vec2::from_array(outlet.inlet_xz_m);
    if let Some(hit) = road.support_at(inlet) {
        for bar in -2..=2 {
            let center = hit.point + Vec3::new(bar as f32 * 0.065, 0.006, 0.0);
            push_box(
                g,
                center,
                Vec3::new(0.028, 0.008, 0.26),
                0.0,
                MAT_DARK_GUNMETAL,
                0.8,
                0.8,
                [79, 80, 78, 255],
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn extrude_road_ribbon(
    g: &mut IslandGeometry,
    pts: &[Vec3],
    closed: bool,
    half_width: f32,
    thickness: f32,
    deck_mat: u32,
    curb_mat: u32,
    tint: [u8; 4],
    add_curbs: bool,
    replacement: Option<std::ops::Range<usize>>,
) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    let seg_count = if closed { n } else { n - 1 };
    let mut dist_accum = 0.0_f32;
    let open_section_right = |station: usize| {
        let previous = pts[station.saturating_sub(1)];
        let next = pts[(station + 1).min(n - 1)];
        let tangent = next - previous;
        Vec3::new(tangent.z, 0.0, -tangent.x).normalize_or_zero()
    };

    for i in 0..seg_count {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let seg_len = a.distance(b).max(0.01);
        let dir = (b - a) / seg_len;
        let right = Vec3::new(dir.z, 0.0, -dir.x).normalize_or_zero();
        let up = right.cross(dir).normalize_or_zero();
        let up = if up.y < 0.0 { -up } else { up };

        let v0 = dist_accum * 0.12;
        let v1 = (dist_accum + seg_len) * 0.12;
        dist_accum += seg_len;
        if replacement.as_ref().is_some_and(|skip| skip.contains(&i)) {
            continue;
        }

        let lift = Vec3::Y * ROAD_RIBBON_LIFT_M;
        // Adjacent open-road quads reuse their shared station edge. The closed
        // coastal ribbon uses its segment frame to agree with the bridge deck.
        let (a_right, b_right) = if closed {
            (right, right)
        } else {
            (open_section_right(i), open_section_right(i + 1))
        };
        let al = a - a_right * half_width + lift;
        let ar = a + a_right * half_width + lift;
        let bl = b - b_right * half_width + lift;
        let br = b + b_right * half_width + lift;

        // Top deck quad
        push_quad(
            g,
            al,
            bl,
            br,
            ar,
            up,
            deck_mat,
            Vec2::new(0.0, v0),
            Vec2::new(1.0, v1),
            0.12,
            0.95,
            tint,
        );

        // Side skirt faces so road never appears paper-thin
        let drop = Vec3::Y * thickness;
        push_quad(
            g,
            al - drop,
            bl - drop,
            bl,
            al,
            -right,
            curb_mat,
            Vec2::new(0.0, v0),
            Vec2::new(0.2, v1),
            0.15,
            0.78,
            [205, 200, 192, 255],
        );
        push_quad(
            g,
            ar,
            br,
            br - drop,
            ar - drop,
            right,
            curb_mat,
            Vec2::new(0.0, v0),
            Vec2::new(0.2, v1),
            0.15,
            0.78,
            [205, 200, 192, 255],
        );

        if add_curbs {
            let curb_w = 0.35;
            let curb_h = Vec3::Y * 0.14;
            push_quad(
                g,
                al - right * curb_w + curb_h,
                bl - right * curb_w + curb_h,
                bl + curb_h,
                al + curb_h,
                up,
                curb_mat,
                Vec2::new(0.0, v0),
                Vec2::new(0.15, v1),
                0.1,
                0.9,
                [230, 224, 214, 255],
            );
            push_quad(
                g,
                ar + curb_h,
                br + curb_h,
                br + right * curb_w + curb_h,
                ar + right * curb_w + curb_h,
                up,
                curb_mat,
                Vec2::new(0.0, v0),
                Vec2::new(0.15, v1),
                0.1,
                0.9,
                [230, 224, 214, 255],
            );
        }
    }
}

// -----------------------------------------------------------------------------
// 3. NW Croatian/Greek Cliffside Walled Old Town
// -----------------------------------------------------------------------------

fn build_old_town(world: &IslandWorld, g: &mut IslandGeometry) {
    let center = Vec2::new(OLD_TOWN_POS.x, OLD_TOWN_POS.z);
    let base_y = world.terrain_height(center.x, center.y);
    let wall_r = 35.0;
    let wall_sides = 14;
    let gate_angle = -0.92_f32; // SE gate opening toward the NW cobbled ramp (-64, 24)

    // 1. Fortified Limestone Perimeter Curtain Wall with Battlements & Corner Watchtowers
    for i in 0..wall_sides {
        let a0 = (i as f32 / wall_sides as f32) * TAU;
        let a1 = ((i + 1) as f32 / wall_sides as f32) * TAU;
        let mid_a = (a0 + a1) * 0.5;
        let p0 = center + Vec2::new(a0.cos(), a0.sin()) * wall_r;
        let p1 = center + Vec2::new(a1.cos(), a1.sin()) * wall_r;

        let y0 = world.terrain_height(p0.x, p0.y).max(base_y - 2.0);
        let y1 = world.terrain_height(p1.x, p1.y).max(base_y - 2.0);
        let wy = y0.min(y1);

        // Leave SE gatehouse opening
        if angle_diff(mid_a, gate_angle).abs() < 0.24 {
            // Arched gatehouse flanking twin towers + overhead lintel
            let gate_mid = (p0 + p1) * 0.5;
            let yaw = (p1.y - p0.y).atan2(p1.x - p0.x);
            for tp in [p0, p1] {
                push_cylinder(
                    g,
                    Vec3::new(tp.x, wy + 5.0, tp.y),
                    2.6,
                    10.5,
                    10,
                    MAT_LIMESTONE_WALL,
                    0.08,
                    0.88,
                    [242, 235, 222, 255],
                );
                push_cone(
                    g,
                    Vec3::new(tp.x, wy + 11.4, tp.y),
                    2.9,
                    2.4,
                    10,
                    MAT_TERRACOTTA_ROOF,
                    0.05,
                    0.92,
                    [218, 118, 76, 255],
                );
            }
            // Gatehouse upper bridge lintel
            push_box(
                g,
                Vec3::new(gate_mid.x, wy + 6.8, gate_mid.y),
                Vec3::new(p0.distance(p1), 2.8, 3.2),
                yaw,
                MAT_LIMESTONE_WALL,
                0.08,
                0.9,
                [245, 238, 224, 255],
            );
            continue;
        }

        // Curtain wall segment
        let seg_len = p0.distance(p1);
        let mid = (p0 + p1) * 0.5;
        let yaw = (p1.y - p0.y).atan2(p1.x - p0.x);
        push_box(
            g,
            Vec3::new(mid.x, wy + 2.8, mid.y),
            Vec3::new(seg_len + 0.4, 6.2, 1.9),
            yaw,
            MAT_LIMESTONE_WALL,
            0.08,
            0.88,
            [238, 231, 218, 255],
        );

        // Battlement merlons along the curtain wall top
        let merlons = 4;
        for m in 0..merlons {
            let t = (m as f32 + 0.5) / merlons as f32;
            let mp = p0.lerp(p1, t);
            push_box(
                g,
                Vec3::new(mp.x, wy + 6.35, mp.y),
                Vec3::new(1.3, 1.0, 1.6),
                yaw,
                MAT_LIMESTONE_WALL,
                0.06,
                0.92,
                [246, 240, 228, 255],
            );
        }

        // Corner watchtowers on every third vertex
        if i % 3 == 0 {
            push_cylinder(
                g,
                Vec3::new(p0.x, wy + 4.4, p0.y),
                2.5,
                9.2,
                10,
                MAT_LIMESTONE_WALL,
                0.08,
                0.86,
                [235, 227, 214, 255],
            );
            push_cone(
                g,
                Vec3::new(p0.x, wy + 10.2, p0.y),
                2.8,
                2.4,
                10,
                MAT_TERRACOTTA_ROOF,
                0.05,
                0.92,
                [214, 112, 72, 255],
            );
        }
    }

    // 2. Central Cobblestone Plaza Fountain
    push_cylinder(
        g,
        Vec3::new(center.x, base_y + 0.45, center.y),
        3.2,
        0.9,
        12,
        MAT_LIMESTONE_WALL,
        0.35,
        0.9,
        [240, 236, 228, 255],
    );
    push_cylinder(
        g,
        Vec3::new(center.x, base_y + 1.4, center.y),
        0.65,
        1.8,
        8,
        MAT_LIMESTONE_WALL,
        0.5,
        0.92,
        [245, 242, 235, 255],
    );

    // 3. Hero Domed Stone Church with Tall Bell Tower (North edge of central plaza)
    let church_pos = Vec3::new(center.x - 2.0, base_y, center.y + 11.5);
    // Nave
    push_box(
        g,
        church_pos + Vec3::new(0.0, 4.2, 0.0),
        Vec3::new(11.0, 8.4, 14.5),
        0.0,
        MAT_LIMESTONE_WALL,
        0.06,
        0.92,
        [248, 244, 234, 255],
    );
    // Cylindrical drum + hemispherical terracotta dome
    push_cylinder(
        g,
        church_pos + Vec3::new(0.0, 9.6, 0.0),
        4.1,
        2.6,
        16,
        MAT_LIMESTONE_WALL,
        0.05,
        0.94,
        [250, 246, 238, 255],
    );
    push_hemisphere(
        g,
        church_pos + Vec3::new(0.0, 10.9, 0.0),
        4.3,
        16,
        8,
        MAT_TERRACOTTA_ROOF,
        0.05,
        0.95,
        [212, 108, 68, 255],
    );
    // Tall square bell tower flanking the church
    let tower_pos = church_pos + Vec3::new(7.2, 0.0, -3.0);
    push_box(
        g,
        tower_pos + Vec3::new(0.0, 8.5, 0.0),
        Vec3::new(3.8, 17.0, 3.8),
        0.0,
        MAT_LIMESTONE_WALL,
        0.06,
        0.92,
        [246, 241, 230, 255],
    );
    // Belfry corner pillars + golden bell lantern glow
    for dx in [-1.4_f32, 1.4] {
        for dz in [-1.4_f32, 1.4] {
            push_box(
                g,
                tower_pos + Vec3::new(dx, 18.6, dz),
                Vec3::new(0.65, 3.2, 0.65),
                0.0,
                MAT_LIMESTONE_WALL,
                0.05,
                0.94,
                [250, 246, 238, 255],
            );
        }
    }
    push_cylinder(
        g,
        tower_pos + Vec3::new(0.0, 18.4, 0.0),
        0.55,
        1.1,
        8,
        MAT_EMISSIVE_AMBER,
        0.0,
        1.0,
        [255, 215, 130, 255],
    );
    // Pyramidal terracotta spire atop bell tower
    push_cone(
        g,
        tower_pos + Vec3::new(0.0, 22.0, 0.0),
        2.7,
        3.8,
        4,
        MAT_TERRACOTTA_ROOF,
        0.05,
        0.95,
        [218, 114, 72, 255],
    );

    // 4. ~32 Staggered Terracotta-Roofed Limestone Houses along Cobblestone Alleys
    let mut house_idx = 0_u32;
    let rings: [(f32, usize); 2] = [(16.5, 12), (26.5, 20)];
    for (ring_r, count) in rings {
        for k in 0..count {
            let a = (k as f32 / count as f32) * TAU + (ring_r * 0.03);
            // Keep clear of the church (north) and SE gatehouse alley
            if angle_diff(a, FRAC_PI_2).abs() < 0.42 && ring_r < 22.0 {
                continue;
            }
            if angle_diff(a, gate_angle).abs() < 0.22 {
                continue;
            }

            let jitter_r = ((house_idx.wrapping_mul(37) % 11) as f32 - 5.0) * 0.35;
            let pos2 = center + Vec2::new(a.cos(), a.sin()) * (ring_r + jitter_r);
            let hy = world.terrain_height(pos2.x, pos2.y);

            let w = 4.6 + ((house_idx * 17) % 5) as f32 * 0.55;
            let d = 5.0 + ((house_idx * 23) % 4) as f32 * 0.65;
            let h = 4.2 + ((house_idx * 13) % 5) as f32 * 1.15;
            let yaw = a + FRAC_PI_2 + (((house_idx % 3) as f32) - 1.0) * 0.08;

            // Warm Mediterranean limestone palette variation
            let wall_tint = match house_idx % 4 {
                0 => [246, 239, 224, 255],
                1 => [238, 228, 210, 255],
                2 => [248, 245, 236, 255],
                _ => [232, 220, 202, 255],
            };
            let roof_tint = match house_idx % 3 {
                0 => [216, 114, 72, 255],
                1 => [198, 96, 62, 255],
                _ => [226, 128, 82, 255],
            };

            // House body
            push_box(
                g,
                Vec3::new(pos2.x, hy + h * 0.5, pos2.y),
                Vec3::new(w, h, d),
                yaw,
                MAT_LIMESTONE_WALL,
                0.06,
                0.9,
                wall_tint,
            );
            // Pitched terracotta gable roof
            push_gable_roof(
                g,
                Vec3::new(pos2.x, hy + h, pos2.y),
                w + 0.55,
                d + 0.55,
                1.8 + (house_idx % 2) as f32 * 0.45,
                yaw,
                MAT_TERRACOTTA_ROOF,
                roof_tint,
            );

            // Warm lantern window accent on alternating houses
            if house_idx % 3 == 0 {
                let fwd = Vec3::new(yaw.cos(), 0.0, yaw.sin());
                push_box(
                    g,
                    Vec3::new(pos2.x, hy + h * 0.58, pos2.y) + fwd * (w * 0.5 + 0.06),
                    Vec3::new(0.12, 0.9, 0.75),
                    yaw,
                    MAT_EMISSIVE_AMBER,
                    0.0,
                    1.0,
                    [255, 210, 140, 255],
                );
            }

            house_idx += 1;
        }
    }
}

// -----------------------------------------------------------------------------
// 4. SE Timber Harbor Village, SW Surf Shack & NE Lookout + Weather Spire
// -----------------------------------------------------------------------------

fn build_harbor_village(world: &IslandWorld, g: &mut IslandGeometry) {
    let base = Vec2::new(HARBOR_VILLAGE_POS.x, HARBOR_VILLAGE_POS.z);
    let y = world.terrain_height(base.x, base.y).max(2.4);

    // Curved waterfront timber boardwalk along the SE harbor bay
    let mut bw_pts = Vec::with_capacity(14);
    for i in 0..14 {
        let t = i as f32 / 13.0;
        let angle = -1.25 + t * 0.82;
        let r = 152.0;
        bw_pts.push(Vec3::new(r * angle.cos(), 2.35, r * angle.sin()));
    }
    extrude_road_ribbon(
        g,
        &bw_pts,
        false,
        2.2,
        0.35,
        MAT_TIMBER_DOCK,
        MAT_TIMBER_DOCK,
        [204, 166, 126, 255],
        false,
        None,
    );

    // 3 Timber Piers / Docks extending SE into the harbor water
    for (idx, angle) in [-1.06_f32, -0.86, -0.66].iter().enumerate() {
        let dir = Vec2::new(angle.cos(), angle.sin());
        let start = dir * 151.0;
        let pier_len = if idx == 1 { 34.0 } else { 25.0 };
        let mid = start + dir * (pier_len * 0.5);
        let yaw = dir.y.atan2(dir.x);

        // Pier deck
        push_box(
            g,
            Vec3::new(mid.x, 1.55, mid.y),
            Vec3::new(pier_len, 0.35, 3.6),
            yaw,
            MAT_TIMBER_DOCK,
            0.35,
            0.88,
            [196, 158, 118, 255],
        );
        // Timber pilings extending into harbor seabed
        let pairs = (pier_len / 5.5) as usize;
        let perp = Vec2::new(-dir.y, dir.x);
        for p in 0..=pairs {
            let dist = p as f32 * 5.5;
            let p2 = start + dir * dist;
            for s in [-1.55_f32, 1.55] {
                let pile = p2 + perp * s;
                push_cylinder(
                    g,
                    Vec3::new(pile.x, -1.2, pile.y),
                    0.22,
                    6.8,
                    8,
                    MAT_TIMBER_DOCK,
                    0.65,
                    0.75,
                    [145, 115, 86, 255],
                );
            }
        }
        // Dock-end beacon lantern
        let tip = start + dir * (pier_len - 0.8);
        push_cylinder(
            g,
            Vec3::new(tip.x, 2.7, tip.y),
            0.22,
            0.45,
            8,
            MAT_EMISSIVE_AMBER,
            0.0,
            1.0,
            [255, 210, 120, 255],
        );
    }

    // Coastal Garage (Mina's Garage) at (88, y, -104)
    let garage_p = Vec3::new(base.x - 10.0, y, base.y + 8.0);
    push_box(
        g,
        garage_p + Vec3::new(0.0, 2.6, 0.0),
        Vec3::new(10.5, 5.2, 8.2),
        -0.45,
        MAT_TIMBER_DOCK,
        0.1,
        0.88,
        [218, 198, 174, 255],
    );
    push_gable_roof(
        g,
        garage_p + Vec3::new(0.0, 5.2, 0.0),
        11.4,
        9.0,
        2.1,
        -0.45,
        MAT_TERRACOTTA_ROOF,
        [196, 104, 68, 255],
    );

    // Crafting Workshop (Bram & Talia) at (104, y, -106)
    let shop_p = Vec3::new(base.x + 8.0, y, base.y + 4.0);
    push_box(
        g,
        shop_p + Vec3::new(0.0, 2.2, 0.0),
        Vec3::new(7.8, 4.4, 6.4),
        -0.85,
        MAT_TIMBER_DOCK,
        0.12,
        0.88,
        [195, 158, 120, 255],
    );
    push_gable_roof(
        g,
        shop_p + Vec3::new(0.0, 4.4, 0.0),
        8.6,
        7.2,
        1.8,
        -0.85,
        MAT_TERRACOTTA_ROOF,
        [208, 118, 76, 255],
    );

    // Village Stone-Ringed Campfire with Glowing Amber Embers
    let fire_p = Vec3::new(base.x, y, base.y - 3.0);
    for k in 0..10 {
        let a = (k as f32 / 10.0) * TAU;
        push_box(
            g,
            fire_p + Vec3::new(a.cos() * 1.15, 0.25, a.sin() * 1.15),
            Vec3::new(0.45, 0.4, 0.45),
            a,
            MAT_BASALT_CLIFF,
            0.15,
            0.8,
            [135, 138, 142, 255],
        );
    }
    push_cone(
        g,
        fire_p + Vec3::new(0.0, 0.45, 0.0),
        0.65,
        0.85,
        8,
        MAT_EMISSIVE_AMBER,
        0.0,
        1.0,
        [255, 165, 55, 255],
    );
}

fn build_surf_shack(world: &IslandWorld, g: &mut IslandGeometry) {
    // Positioned on the sandy beach bluff overlooking SURF_COVE_POS (-118, 0, -148)
    let shack_xz = Vec2::new(SURF_COVE_POS.x + 12.0, SURF_COVE_POS.z + 18.0);
    let y = world.terrain_height(shack_xz.x, shack_xz.y).max(1.8);
    let shack_p = Vec3::new(shack_xz.x, y, shack_xz.y);
    let yaw = 0.65_f32;

    // Raised timber deck + corner posts
    push_box(
        g,
        shack_p + Vec3::new(0.0, 0.45, 0.0),
        Vec3::new(7.4, 0.35, 5.8),
        yaw,
        MAT_TIMBER_DOCK,
        0.2,
        0.9,
        [210, 174, 134, 255],
    );
    // Shack walls
    push_box(
        g,
        shack_p + Vec3::new(0.0, 2.2, 0.0),
        Vec3::new(5.6, 3.2, 4.2),
        yaw,
        MAT_TIMBER_DOCK,
        0.1,
        0.9,
        [234, 224, 206, 255],
    );
    // Tropical pitched roof overhang
    push_gable_roof(
        g,
        shack_p + Vec3::new(0.0, 3.8, 0.0),
        7.8,
        6.2,
        1.7,
        yaw,
        MAT_TERRACOTTA_ROOF,
        [214, 138, 86, 255],
    );

    // Surfboard Rack beside Koa's Surf Shack holding 4 colorful tilted surfboards
    let rack_p = shack_p + Vec3::new(5.4, 0.0, -1.2);
    push_box(
        g,
        rack_p + Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(3.2, 0.16, 0.18),
        yaw,
        MAT_TIMBER_DOCK,
        0.15,
        0.88,
        [185, 148, 110, 255],
    );
    let board_colors: [[u8; 4]; 4] = [
        [45, 215, 228, 255],  // turquoise
        [248, 108, 82, 255],  // coral
        [250, 214, 72, 255],  // sun yellow
        [244, 246, 250, 255], // pearl white
    ];
    for (i, col) in board_colors.iter().enumerate() {
        let offset = (i as f32 - 1.5) * 0.72;
        push_box(
            g,
            rack_p + Vec3::new(offset, 1.25, 0.25),
            Vec3::new(0.46, 2.35, 0.09),
            yaw + 0.12,
            MAT_VEHICLE_PAINT,
            0.25,
            0.95,
            *col,
        );
    }
}

fn build_lookout_and_weather_spire(world: &IslandWorld, g: &mut IslandGeometry) {
    let base_y = world.terrain_height(LOOKOUT_SPIRE_POS.x, LOOKOUT_SPIRE_POS.z);
    let base = Vec3::new(LOOKOUT_SPIRE_POS.x, base_y, LOOKOUT_SPIRE_POS.z);

    // 1. Multi-tier Timber Lookout Tower
    let leg_h = 12.5;
    for dx in [-2.4_f32, 2.4] {
        for dz in [-2.4_f32, 2.4] {
            push_box(
                g,
                base + Vec3::new(dx, leg_h * 0.5, dz),
                Vec3::new(0.42, leg_h, 0.42),
                0.0,
                MAT_TIMBER_DOCK,
                0.1,
                0.85,
                [178, 140, 102, 255],
            );
        }
    }
    // Mid platform & top observation deck
    push_box(
        g,
        base + Vec3::new(0.0, 6.2, 0.0),
        Vec3::new(5.6, 0.35, 5.6),
        0.0,
        MAT_TIMBER_DOCK,
        0.1,
        0.88,
        [198, 162, 122, 255],
    );
    push_box(
        g,
        base + Vec3::new(0.0, leg_h, 0.0),
        Vec3::new(7.2, 0.45, 7.2),
        0.0,
        MAT_TIMBER_DOCK,
        0.1,
        0.92,
        [208, 172, 132, 255],
    );
    // Observation cabin roof
    push_cone(
        g,
        base + Vec3::new(0.0, leg_h + 4.4, 0.0),
        5.2,
        2.6,
        4,
        MAT_TERRACOTTA_ROOF,
        0.08,
        0.94,
        [205, 112, 74, 255],
    );

    // Wingsuit launch ramp extending south-west toward the triple waterfalls
    let ramp_start = base + Vec3::new(-3.2, leg_h - 0.2, -3.2);
    let ramp_end = ramp_start + Vec3::new(-7.5, -1.2, -7.5);
    push_beam(
        g,
        ramp_start,
        ramp_end,
        3.2,
        0.35,
        MAT_TIMBER_DOCK,
        0.15,
        0.92,
        [214, 182, 140, 255],
    );

    // 2. Weather Spire Mast + Glowing Power Conduit Nodes (east of lookout tower)
    let spire_p = base + Vec3::new(11.0, 0.0, 4.0);
    // Concrete/gunmetal pedestal
    push_cylinder(
        g,
        spire_p + Vec3::new(0.0, 1.5, 0.0),
        3.2,
        3.0,
        12,
        MAT_DARK_GUNMETAL,
        0.15,
        0.88,
        [150, 158, 168, 255],
    );
    // Central Weather Spire mast
    push_cylinder(
        g,
        spire_p + Vec3::new(0.0, 14.0, 0.0),
        0.75,
        24.0,
        12,
        MAT_DARK_GUNMETAL,
        0.1,
        0.92,
        [170, 178, 190, 255],
    );
    // 3 Concentric weather array dish rings + glowing cyan power conduits
    for (ring_y, ring_r) in [(11.0_f32, 3.6), (17.0, 2.8), (22.5, 1.9)] {
        push_cylinder(
            g,
            spire_p + Vec3::new(0.0, ring_y, 0.0),
            ring_r,
            0.35,
            16,
            MAT_DARK_GUNMETAL,
            0.1,
            0.94,
            [185, 194, 206, 255],
        );
        push_cylinder(
            g,
            spire_p + Vec3::new(0.0, ring_y + 0.25, 0.0),
            ring_r * 0.92,
            0.22,
            16,
            MAT_EMISSIVE_CYAN,
            0.0,
            1.0,
            [90, 240, 255, 255],
        );
    }
    // Top beacon crystal
    push_cone(
        g,
        spire_p + Vec3::new(0.0, 27.2, 0.0),
        0.65,
        2.6,
        8,
        MAT_EMISSIVE_AMBER,
        0.0,
        1.0,
        [255, 215, 110, 255],
    );
}

// -----------------------------------------------------------------------------
// 5. Triple Cascading Waterfalls & Hydrology Meshes
// -----------------------------------------------------------------------------

fn build_hydrology_meshes(world: &IslandWorld, g: &mut IslandGeometry) {
    // A. Outer Ocean / Lagoon Plane extending seamlessly to the horizon (128 x 128 grid across [-1450, 1450], kind = 0)
    const OCEAN_RES: usize = 128;
    const OCEAN_EXTENT: f32 = 1450.0;
    let step = (OCEAN_EXTENT * 2.0) / OCEAN_RES as f32;
    let base_v = g.translucent_vertices.len() as u32;

    for iz in 0..=OCEAN_RES {
        let z = -OCEAN_EXTENT + iz as f32 * step;
        for ix in 0..=OCEAN_RES {
            let x = -OCEAN_EXTENT + ix as f32 * step;
            let ground_y = world.terrain_height(x, z);
            let depth = (SEA_LEVEL_M - ground_y).max(0.0);
            let shore_foam = if ground_y > -1.8 && ground_y < 0.8 {
                smoothstep(1.8, 0.0, depth) * 0.85
            } else {
                0.0
            };
            let surf_dist = Vec2::new(x, z).distance(Vec2::new(SURF_COVE_POS.x, SURF_COVE_POS.z));
            let surf_foam = smoothstep(52.0, 12.0, surf_dist) * 0.65;

            g.translucent_vertices.push(TranslucentVertex {
                position: [x, SEA_LEVEL_M, z],
                kind: 0,
                normal: [0.0, 1.0, 0.0],
                foam: shore_foam.max(surf_foam).clamp(0.0, 1.0),
                uv: [x * 0.025, z * 0.025],
            });
        }
    }
    let stride = (OCEAN_RES + 1) as u32;
    for iz in 0..OCEAN_RES as u32 {
        for ix in 0..OCEAN_RES as u32 {
            let i00 = base_v + iz * stride + ix;
            let i10 = i00 + 1;
            let i01 = i00 + stride;
            let i11 = i01 + 1;
            g.translucent_indices
                .extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }

    // B. The highland lake uses the same wet mesh surface as the ford's Neptune query.
    let grid = world.alpine_neptune();
    let lake_base = g.translucent_vertices.len() as u32;
    let mut wet = Vec::with_capacity(grid.width * grid.height);
    for z in 0..grid.height {
        for x in 0..grid.width {
            let p = grid.origin_xz + Vec2::new(x as f32, z as f32) * grid.cell_size;
            let ground_y = grid.bed_height[z * grid.width + x];
            let sample = alpine_sample(grid, p, ground_y);
            wet.push(sample.is_some_and(|water| water.depth > 0.008));
            let (y, normal, foam) = sample.map_or((ground_y, Vec3::Y, 0.0), |water| {
                (water.height, water.normal, water.foam_density)
            });
            g.translucent_vertices.push(TranslucentVertex {
                position: [p.x, y, p.y],
                kind: 1,
                normal: normal.to_array(),
                foam,
                uv: (p * 0.025).to_array(),
            });
        }
    }
    for z in 0..grid.height - 1 {
        for x in 0..grid.width - 1 {
            let i = z * grid.width + x;
            for triangle in [
                [i, i + 1, i + grid.width],
                [i + 1, i + grid.width + 1, i + grid.width],
            ] {
                if triangle.iter().all(|&vertex| wet[vertex]) {
                    g.translucent_indices
                        .extend(triangle.map(|vertex| lake_base + vertex as u32));
                }
            }
        }
    }

    // Outlet stream from Alpine Lake (0, 34) to Waterfall Lip (0, 8)
    push_translucent_quad(
        g,
        Vec3::new(-14.0, 38.95, 34.0),
        Vec3::new(-15.0, 38.9, 8.0),
        Vec3::new(15.0, 38.9, 8.0),
        Vec3::new(14.0, 38.95, 34.0),
        Vec3::Y,
        1,
        0.35,
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 2.0),
    );

    // C. Separate water ribbons. Impact collars carry the low mist between them.
    for cascade in super::waterfall::CASCADES {
        cascade.append_ribbon(
            &mut g.translucent_vertices,
            &mut g.translucent_indices,
            |vertex| TranslucentVertex {
                position: vertex.position.to_array(),
                kind: 2,
                normal: vertex.normal.to_array(),
                foam: vertex.foam,
                uv: vertex.uv.to_array(),
            },
        );
        let impact_center = cascade.impact() + Vec3::new(0.0, 0.08, -1.2);
        push_whitewater_foam_collar(
            g,
            impact_center,
            cascade.half_width * 0.65,
            cascade.half_width * 1.95,
            1.65,
            20,
        );
    }

    // Unified wide elliptical whitewater foam collar & billowing mist apron across the triple waterfall base
    push_whitewater_foam_collar(
        g,
        Vec3::new(0.0, PLUNGE_POOL_POS.y + 0.06, -23.5),
        10.0,
        21.5,
        1.15,
        28,
    );

    // D. Misty Plunge Pool (kind = 1) & Winding South River (kind = 1)
    push_translucent_disc(g, PLUNGE_POOL_POS, 21.0, 36, 1, 0.32);

    let river = world.river_spline();
    let v_riv = g.translucent_vertices.len() as u32;
    let r_len = river.len();
    for i in 0..r_len {
        let p = river[i];
        let prev = river[i.saturating_sub(1)];
        let next = river[(i + 1).min(r_len - 1)];
        let dir = Vec2::new(next.x - prev.x, next.z - prev.z).normalize_or_zero();
        let perp = Vec2::new(-dir.y, dir.x);
        let t = i as f32 / (r_len.saturating_sub(1).max(1)) as f32;
        let half_w = 7.2 + 3.2 * t; // widens toward river mouth
        let foam = (0.55 - 0.3 * t).clamp(0.18, 0.75);

        let left = Vec3::new(p.x - perp.x * half_w, p.y, p.z - perp.y * half_w);
        let right = Vec3::new(p.x + perp.x * half_w, p.y, p.z + perp.y * half_w);

        g.translucent_vertices.push(TranslucentVertex {
            position: left.to_array(),
            kind: 1,
            normal: [0.0, 1.0, 0.0],
            foam,
            uv: [0.0, t * 14.0],
        });
        g.translucent_vertices.push(TranslucentVertex {
            position: right.to_array(),
            kind: 1,
            normal: [0.0, 1.0, 0.0],
            foam,
            uv: [1.0, t * 14.0],
        });
    }
    for i in 0..(r_len.saturating_sub(1)) as u32 {
        let i0 = v_riv + i * 2;
        g.translucent_indices
            .extend_from_slice(&[i0, i0 + 2, i0 + 1, i0 + 1, i0 + 2, i0 + 3]);
    }
}

// -----------------------------------------------------------------------------
// 6. Subterranean Voyager Dark-Ops Facility, Cliff Blast Door & Tartarus SDF Cavern
// -----------------------------------------------------------------------------

fn build_dark_ops_and_sdf_cave(g: &mut IslandGeometry) {
    // A. Recessed Armored Gunmetal Blast Door at BUNKER_DOOR_POS (38, 3.5, -14)
    let door = BUNKER_DOOR_POS;
    // Heavy outer armored frame embedded into cliff face
    push_box(
        g,
        door + Vec3::new(-3.8, 2.8, 0.0),
        Vec3::new(1.6, 6.2, 3.4),
        0.0,
        MAT_DARK_GUNMETAL,
        0.2,
        0.78,
        [115, 122, 132, 255],
    );
    push_box(
        g,
        door + Vec3::new(3.8, 2.8, 0.0),
        Vec3::new(1.6, 6.2, 3.4),
        0.0,
        MAT_DARK_GUNMETAL,
        0.2,
        0.78,
        [115, 122, 132, 255],
    );
    push_box(
        g,
        door + Vec3::new(0.0, 6.1, 0.0),
        Vec3::new(9.4, 1.6, 3.6),
        0.0,
        MAT_DARK_GUNMETAL,
        0.2,
        0.8,
        [105, 112, 122, 255],
    );
    // Split blast door leaves (partially recessed open gap in center)
    push_box(
        g,
        door + Vec3::new(-2.1, 2.6, 0.6),
        Vec3::new(2.2, 5.2, 0.65),
        0.0,
        MAT_DARK_GUNMETAL,
        0.15,
        0.82,
        [95, 102, 112, 255],
    );
    push_box(
        g,
        door + Vec3::new(2.1, 2.6, 0.6),
        Vec3::new(2.2, 5.2, 0.65),
        0.0,
        MAT_DARK_GUNMETAL,
        0.15,
        0.82,
        [95, 102, 112, 255],
    );
    // Warning amber & crimson indicator bars + overhead cyan floodlight
    push_box(
        g,
        door + Vec3::new(0.0, 5.4, -1.85),
        Vec3::new(5.2, 0.28, 0.16),
        0.0,
        MAT_EMISSIVE_AMBER,
        0.0,
        1.0,
        [255, 185, 65, 255],
    );
    push_box(
        g,
        door + Vec3::new(-3.8, 3.2, -1.75),
        Vec3::new(0.26, 2.6, 0.16),
        0.0,
        MAT_EMISSIVE_CRIMSON,
        0.0,
        1.0,
        [255, 65, 75, 255],
    );
    push_box(
        g,
        door + Vec3::new(3.8, 3.2, -1.75),
        Vec3::new(0.26, 2.6, 0.16),
        0.0,
        MAT_EMISSIVE_CRIMSON,
        0.0,
        1.0,
        [255, 65, 75, 255],
    );

    // B. Subterranean Voyager Dark-Ops Corridor (from z = -12 to z = 28 at x = 38)
    let corr_len = 40.0;
    let corr_mid = Vec3::new(38.0, 2.5, 8.0);
    // Corridor floor & ceiling
    push_box(
        g,
        corr_mid + Vec3::new(0.0, -0.3, 0.0),
        Vec3::new(8.2, 0.6, corr_len),
        0.0,
        MAT_DARK_GUNMETAL,
        0.18,
        0.8,
        [100, 106, 116, 255],
    );
    push_box(
        g,
        corr_mid + Vec3::new(0.0, 6.2, 0.0),
        Vec3::new(8.6, 0.6, corr_len),
        0.0,
        MAT_DARK_GUNMETAL,
        0.15,
        0.72,
        [85, 90, 100, 255],
    );
    // Glowing cyan floor guide strips running down both sides of corridor
    for sx in [-2.8_f32, 2.8] {
        push_box(
            g,
            corr_mid + Vec3::new(sx, 0.04, 0.0),
            Vec3::new(0.22, 0.08, corr_len - 2.0),
            0.0,
            MAT_EMISSIVE_CYAN,
            0.0,
            1.0,
            [95, 240, 255, 255],
        );
    }
    // Raw dark basalt ribs framing the gunmetal corridor every 5 m
    for step in 0..8 {
        let rz = -10.0 + step as f32 * 5.2;
        for sx in [-4.0_f32, 4.0] {
            push_box(
                g,
                Vec3::new(38.0 + sx, 5.4, rz),
                Vec3::new(1.3, 6.2, 1.4),
                0.0,
                MAT_BASALT_CLIFF,
                0.28,
                0.7,
                [88, 92, 98, 255],
            );
        }
        // Overhead basalt/gunmetal arch rib
        push_box(
            g,
            Vec3::new(38.0, 8.3, rz),
            Vec3::new(8.8, 0.9, 1.1),
            0.0,
            MAT_DARK_GUNMETAL,
            0.15,
            0.75,
            [96, 102, 112, 255],
        );
    }

    // C. Dark-Ops Core Chamber around DARK_OPS_CORE_POS (18, 4.0, 26)
    let core = DARK_OPS_CORE_POS;
    // Floor & ceiling deck
    push_box(
        g,
        Vec3::new(core.x, 2.2, core.z),
        Vec3::new(26.0, 0.6, 20.0),
        0.0,
        MAT_DARK_GUNMETAL,
        0.15,
        0.82,
        [102, 108, 118, 255],
    );
    push_box(
        g,
        Vec3::new(core.x, 9.6, core.z),
        Vec3::new(26.0, 0.6, 20.0),
        0.0,
        MAT_DARK_GUNMETAL,
        0.15,
        0.72,
        [82, 88, 98, 255],
    );
    // Crimson Rear Bulkhead Door (North wall of Dark-Ops Core)
    push_box(
        g,
        Vec3::new(core.x, 5.4, core.z + 9.6),
        Vec3::new(6.2, 5.6, 0.6),
        0.0,
        MAT_DARK_GUNMETAL,
        0.15,
        0.8,
        [92, 98, 108, 255],
    );
    push_box(
        g,
        Vec3::new(core.x, 5.4, core.z + 9.25),
        Vec3::new(4.8, 4.4, 0.18),
        0.0,
        MAT_EMISSIVE_CRIMSON,
        0.0,
        1.0,
        [255, 58, 70, 255],
    );
    // Elevated Security Window Bay overlooking the Core
    push_box(
        g,
        Vec3::new(core.x + 8.5, 4.0, core.z - 7.8),
        Vec3::new(8.0, 3.0, 1.2),
        0.0,
        MAT_DARK_GUNMETAL,
        0.1,
        0.85,
        [110, 118, 128, 255],
    );
    push_translucent_quad(
        g,
        Vec3::new(core.x + 4.8, 5.5, core.z - 7.2),
        Vec3::new(core.x + 12.2, 5.5, core.z - 7.2),
        Vec3::new(core.x + 12.2, 8.2, core.z - 7.2),
        Vec3::new(core.x + 4.8, 8.2, core.z - 7.2),
        Vec3::Z,
        3,
        0.08,
        Vec2::ZERO,
        Vec2::ONE,
    );
    // Weapons Range Pedestals & Holographic Targets
    for i in 0..4 {
        let px = core.x - 8.0 + i as f32 * 3.6;
        push_box(
            g,
            Vec3::new(px, 3.1, core.z - 4.0),
            Vec3::new(1.1, 1.3, 1.1),
            0.0,
            MAT_DARK_GUNMETAL,
            0.1,
            0.88,
            [125, 132, 142, 255],
        );
        push_box(
            g,
            Vec3::new(px, 3.82, core.z - 4.0),
            Vec3::new(0.85, 0.14, 0.85),
            0.0,
            MAT_EMISSIVE_CYAN,
            0.0,
            1.0,
            [90, 240, 255, 255],
        );
    }

    // D. Tartarus 3D SDF Cavern Chamber around SDF_CAVE_POS (-32, 3.0, 28)
    let cave = SDF_CAVE_POS;
    // Rough cavern floor slab
    push_cylinder(
        g,
        Vec3::new(cave.x, cave.y - 0.5, cave.z),
        19.0,
        1.0,
        16,
        MAT_BASALT_CLIFF,
        0.4,
        0.72,
        [82, 86, 94, 255],
    );
    // 10 Arched Basalt Rock Ribs + Stalactites + Glowing Crystal Clusters
    for k in 0..10 {
        let a = (k as f32 / 10.0) * TAU;
        let dir = Vec2::new(a.cos(), a.sin());
        let wall_p = Vec3::new(cave.x + dir.x * 16.5, cave.y + 4.5, cave.z + dir.y * 15.0);
        push_box(
            g,
            wall_p,
            Vec3::new(3.2, 10.5, 3.6),
            a,
            MAT_BASALT_CLIFF,
            0.45,
            0.65,
            [78, 82, 92, 255],
        );
        // Ceiling rock rib bridging toward cavern apex
        let ceil_p = Vec3::new(cave.x + dir.x * 8.5, cave.y + 9.8, cave.z + dir.y * 8.0);
        push_beam(
            g,
            wall_p + Vec3::Y * 4.2,
            ceil_p,
            2.4,
            2.2,
            MAT_BASALT_CLIFF,
            0.4,
            0.62,
            [72, 76, 84, 255],
        );
        // Glowing Tartarus crystal spire alternating cyan & crimson
        let crys_p = Vec3::new(cave.x + dir.x * 12.2, cave.y + 1.4, cave.z + dir.y * 11.2);
        let (c_mat, c_col) = if k % 2 == 0 {
            (MAT_EMISSIVE_CYAN, [85, 240, 255, 255])
        } else {
            (MAT_EMISSIVE_CRIMSON, [255, 70, 95, 255])
        };
        push_cone(
            g,
            crys_p,
            0.65,
            2.6 + (k % 3) as f32 * 0.6,
            6,
            c_mat,
            0.0,
            1.0,
            c_col,
        );
    }
}

// -----------------------------------------------------------------------------
// 7. Full-Ring Submerged Underwater Glass Tunnel, Observation Domes & Spur
// -----------------------------------------------------------------------------

fn build_underwater_tunnel_network(world: &IslandWorld, g: &mut IslandGeometry) {
    // A. Continuous Circular Ring (R = 272 m, y = -7.5 m, TUNNEL_RADIUS_M = 4.2)
    let ring = world.tunnel_ring_spline();
    extrude_underwater_tunnel(g, ring, true, TUNNEL_RADIUS_M, 12, true);

    // B. SW & SE Glass Observation Domes (OBS_DOME_SW_POS, OBS_DOME_SE_POS)
    for dome_c in [OBS_DOME_SW_POS, OBS_DOME_SE_POS] {
        let floor_y = dome_c.y - 3.3;
        // Circular gunmetal observation deck + seabed foundation pier
        push_cylinder(
            g,
            Vec3::new(dome_c.x, floor_y - 0.35, dome_c.z),
            11.4,
            0.7,
            24,
            MAT_DARK_GUNMETAL,
            0.15,
            0.88,
            [118, 126, 138, 255],
        );
        push_cylinder(
            g,
            Vec3::new(dome_c.x, floor_y - 2.6, dome_c.z),
            7.5,
            4.2,
            16,
            MAT_DARK_GUNMETAL,
            0.5,
            0.75,
            [86, 92, 102, 255],
        );
        // Glowing cyan perimeter floor ring + central holographic console plinth
        push_cylinder(
            g,
            Vec3::new(dome_c.x, floor_y + 0.06, dome_c.z),
            10.4,
            0.1,
            24,
            MAT_EMISSIVE_CYAN,
            0.0,
            1.0,
            [80, 240, 255, 255],
        );
        push_cylinder(
            g,
            Vec3::new(dome_c.x, floor_y + 0.75, dome_c.z),
            1.6,
            1.5,
            12,
            MAT_DARK_GUNMETAL,
            0.1,
            0.9,
            [122, 130, 142, 255],
        );
        push_cylinder(
            g,
            Vec3::new(dome_c.x, floor_y + 1.6, dome_c.z),
            1.2,
            0.2,
            12,
            MAT_EMISSIVE_CYAN,
            0.0,
            1.0,
            [110, 245, 255, 255],
        );

        // 8 Structural dark gunmetal meridian ribs arching over the dome
        for k in 0..8 {
            let a = (k as f32 / 8.0) * TAU;
            let mut prev = Vec3::new(
                dome_c.x + a.cos() * 11.2,
                floor_y,
                dome_c.z + a.sin() * 11.2,
            );
            for s in 1..=6 {
                let phi = (s as f32 / 6.0) * FRAC_PI_2;
                let r_p = 11.2 * phi.cos();
                let y_p = floor_y + 11.2 * phi.sin();
                let curr = Vec3::new(dome_c.x + a.cos() * r_p, y_p, dome_c.z + a.sin() * r_p);
                push_beam(
                    g,
                    prev,
                    curr,
                    0.32,
                    0.38,
                    MAT_DARK_GUNMETAL,
                    0.2,
                    0.85,
                    [102, 110, 122, 255],
                );
                prev = curr;
            }
        }

        // Translucent acrylic glass dome hemisphere (kind = 3)
        push_translucent_hemisphere(g, Vec3::new(dome_c.x, floor_y, dome_c.z), 11.0, 24, 10, 3);
    }

    // C. South Tunnel Spur connecting the south underwater ring into the cliff base
    let spur = world.tunnel_spur_spline();
    extrude_underwater_tunnel(g, spur, false, TUNNEL_RADIUS_M - 0.35, 10, false);
}

fn extrude_underwater_tunnel(
    g: &mut IslandGeometry,
    pts: &[Vec3],
    closed: bool,
    radius: f32,
    arc_segs: usize,
    with_seabed_piers: bool,
) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    let seg_count = if closed { n } else { n - 1 };
    let floor_drop = radius * 0.72;
    let deck_half_w = (radius * radius - floor_drop * floor_drop).max(1.0).sqrt();

    let mut dist_accum = 0.0_f32;
    for i in 0..seg_count {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let seg_len = a.distance(b).max(0.01);
        let dir = (b - a) / seg_len;
        let right = Vec3::new(dir.z, 0.0, -dir.x).normalize_or_zero();
        let up = right.cross(dir).normalize_or_zero();
        let up = if up.y < 0.0 { -up } else { up };

        let v0 = dist_accum * 0.15;
        let v1 = (dist_accum + seg_len) * 0.15;
        dist_accum += seg_len;

        // 1. Flat gunmetal walkway deck
        let al = a - right * deck_half_w - up * floor_drop;
        let ar = a + right * deck_half_w - up * floor_drop;
        let bl = b - right * deck_half_w - up * floor_drop;
        let br = b + right * deck_half_w - up * floor_drop;

        push_quad(
            g,
            al,
            bl,
            br,
            ar,
            up,
            MAT_DARK_GUNMETAL,
            Vec2::new(0.0, v0),
            Vec2::new(1.0, v1),
            0.12,
            0.9,
            [115, 124, 136, 255],
        );

        // Lower hull shell underneath walkway
        let hull_bot_a = a - up * radius;
        let hull_bot_b = b - up * radius;
        push_quad(
            g,
            al,
            hull_bot_a,
            hull_bot_b,
            bl,
            (-right - up).normalize(),
            MAT_DARK_GUNMETAL,
            Vec2::new(0.0, v0),
            Vec2::new(0.5, v1),
            0.55,
            0.78,
            [86, 94, 106, 255],
        );
        push_quad(
            g,
            hull_bot_a,
            ar,
            br,
            hull_bot_b,
            (right - up).normalize(),
            MAT_DARK_GUNMETAL,
            Vec2::new(0.0, v0),
            Vec2::new(0.5, v1),
            0.55,
            0.78,
            [86, 94, 106, 255],
        );

        // 2. Glowing Cyan & Amber walkway edge strips
        let strip_w = 0.22;
        let lift = up * 0.05;
        push_quad(
            g,
            al + lift,
            bl + lift,
            bl + right * strip_w + lift,
            al + right * strip_w + lift,
            up,
            MAT_EMISSIVE_CYAN,
            Vec2::new(0.0, v0),
            Vec2::new(0.1, v1),
            0.0,
            1.0,
            [80, 240, 255, 255],
        );
        push_quad(
            g,
            ar - right * strip_w + lift,
            br - right * strip_w + lift,
            br + lift,
            ar + lift,
            up,
            MAT_EMISSIVE_AMBER,
            Vec2::new(0.0, v0),
            Vec2::new(0.1, v1),
            0.0,
            1.0,
            [255, 196, 85, 255],
        );

        // 3. Translucent Curved Acrylic Glass Arch Shell (kind = 3)
        let start_ang = (-floor_drop).atan2(deck_half_w); // negative angle at right deck edge
        let end_ang = PI - start_ang; // symmetric angle at left deck edge
        for s in 0..arc_segs {
            let t0 = s as f32 / arc_segs as f32;
            let t1 = (s + 1) as f32 / arc_segs as f32;
            let ang0 = start_ang + (end_ang - start_ang) * t0;
            let ang1 = start_ang + (end_ang - start_ang) * t1;

            let n0 = (right * ang0.cos() + up * ang0.sin()).normalize();
            let n1 = (right * ang1.cos() + up * ang1.sin()).normalize();
            let avg_n = (n0 + n1).normalize_or_zero();

            let p00 = a + n0 * radius;
            let p01 = a + n1 * radius;
            let p10 = b + n0 * radius;
            let p11 = b + n1 * radius;

            push_translucent_quad(
                g,
                p00,
                p10,
                p11,
                p01,
                avg_n,
                3,
                0.04,
                Vec2::new(t0, v0),
                Vec2::new(t1, v1),
            );
        }

        // 4. Dark Gunmetal Structural Arch Ribs (every 2 segments) & Seabed Support Piers (every 6)
        if i % 2 == 0 {
            let rib_segs = 8;
            let mut prev = a + (right * start_ang.cos() + up * start_ang.sin()) * (radius + 0.14);
            for s in 1..=rib_segs {
                let t = s as f32 / rib_segs as f32;
                let ang = start_ang + (end_ang - start_ang) * t;
                let curr = a + (right * ang.cos() + up * ang.sin()) * (radius + 0.14);
                push_beam(
                    g,
                    prev,
                    curr,
                    0.26,
                    0.34,
                    MAT_DARK_GUNMETAL,
                    0.35,
                    0.82,
                    [96, 104, 116, 255],
                );
                prev = curr;
            }
        }
        if with_seabed_piers && i % 6 == 0 {
            push_cylinder(
                g,
                Vec3::new(a.x, a.y - radius - 1.8, a.z),
                1.05,
                4.2,
                8,
                MAT_DARK_GUNMETAL,
                0.7,
                0.7,
                [80, 88, 98, 255],
            );
        }
    }
}

// -----------------------------------------------------------------------------
// Low-Level Procedural Mesh Primitives
// -----------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn push_quad(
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
    ao: f32,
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
        ao,
        tint,
    ));
    g.solid_vertices.push(IslandVertex::new(
        p1,
        n,
        mat,
        Vec2::new(uv0.x, uv1.y),
        wetness,
        ao,
        tint,
    ));
    g.solid_vertices.push(IslandVertex::new(
        p2,
        n,
        mat,
        Vec2::new(uv1.x, uv1.y),
        wetness,
        ao,
        tint,
    ));
    g.solid_vertices.push(IslandVertex::new(
        p3,
        n,
        mat,
        Vec2::new(uv1.x, uv0.y),
        wetness,
        ao,
        tint,
    ));
    g.solid_indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

#[allow(clippy::too_many_arguments)]
fn push_translucent_quad(
    g: &mut IslandGeometry,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    normal: Vec3,
    kind: u32,
    foam: f32,
    uv0: Vec2,
    uv1: Vec2,
) {
    let n = normal.normalize_or_zero();
    let n = if n.length_squared() < 1e-4 {
        Vec3::Y
    } else {
        n
    };
    let base = g.translucent_vertices.len() as u32;
    g.translucent_vertices.push(TranslucentVertex {
        position: p0.to_array(),
        kind,
        normal: n.to_array(),
        foam,
        uv: [uv0.x, uv0.y],
    });
    g.translucent_vertices.push(TranslucentVertex {
        position: p1.to_array(),
        kind,
        normal: n.to_array(),
        foam,
        uv: [uv0.x, uv1.y],
    });
    g.translucent_vertices.push(TranslucentVertex {
        position: p2.to_array(),
        kind,
        normal: n.to_array(),
        foam,
        uv: [uv1.x, uv1.y],
    });
    g.translucent_vertices.push(TranslucentVertex {
        position: p3.to_array(),
        kind,
        normal: n.to_array(),
        foam,
        uv: [uv1.x, uv0.y],
    });
    g.translucent_indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

#[allow(clippy::too_many_arguments)]
fn push_box(
    g: &mut IslandGeometry,
    center: Vec3,
    size: Vec3,
    yaw: f32,
    mat: u32,
    wetness: f32,
    ao: f32,
    tint: [u8; 4],
) {
    let hx = size.x * 0.5;
    let hy = size.y * 0.5;
    let hz = size.z * 0.5;
    let (s, c) = yaw.sin_cos();
    let rot = |v: Vec3| Vec3::new(v.x * c - v.z * s, v.y, v.x * s + v.z * c);

    let x_axis = rot(Vec3::X);
    let y_axis = Vec3::Y;
    let z_axis = rot(Vec3::Z);

    let faces: [(Vec3, Vec3, Vec3, Vec3); 6] = [
        (x_axis, z_axis, y_axis, Vec3::new(hx, hz, hy)), // +X
        (-x_axis, -z_axis, y_axis, Vec3::new(hx, hz, hy)), // -X
        (y_axis, x_axis, -z_axis, Vec3::new(hy, hx, hz)), // +Y
        (-y_axis, x_axis, z_axis, Vec3::new(hy, hx, hz)), // -Y
        (z_axis, -x_axis, y_axis, Vec3::new(hz, hx, hy)), // +Z
        (-z_axis, x_axis, y_axis, Vec3::new(hz, hx, hy)), // -Z
    ];

    for (n, u, v, ext) in faces {
        let fc = center + n * ext.x;
        let du = u * ext.y;
        let dv = v * ext.z;
        push_quad(
            g,
            fc - du - dv,
            fc + du - dv,
            fc + du + dv,
            fc - du + dv,
            n,
            mat,
            Vec2::ZERO,
            Vec2::ONE,
            wetness,
            ao,
            tint,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn push_beam(
    g: &mut IslandGeometry,
    a: Vec3,
    b: Vec3,
    width: f32,
    height: f32,
    mat: u32,
    wetness: f32,
    ao: f32,
    tint: [u8; 4],
) {
    let diff = b - a;
    let len = diff.length();
    if len < 1e-4 {
        return;
    }
    let dir = diff / len;
    let ref_up = if dir.y.abs() > 0.95 { Vec3::X } else { Vec3::Y };
    let right = dir.cross(ref_up).normalize_or_zero();
    let up = right.cross(dir).normalize_or_zero();
    let hw = width * 0.5;
    let hh = height * 0.5;

    let a0 = a - right * hw - up * hh;
    let a1 = a + right * hw - up * hh;
    let a2 = a + right * hw + up * hh;
    let a3 = a - right * hw + up * hh;

    let b0 = b - right * hw - up * hh;
    let b1 = b + right * hw - up * hh;
    let b2 = b + right * hw + up * hh;
    let b3 = b - right * hw + up * hh;

    push_quad(
        g,
        a3,
        b3,
        b2,
        a2,
        up,
        mat,
        Vec2::ZERO,
        Vec2::ONE,
        wetness,
        ao,
        tint,
    );
    push_quad(
        g,
        a0,
        a1,
        b1,
        b0,
        -up,
        mat,
        Vec2::ZERO,
        Vec2::ONE,
        wetness,
        ao,
        tint,
    );
    push_quad(
        g,
        a1,
        a2,
        b2,
        b1,
        right,
        mat,
        Vec2::ZERO,
        Vec2::ONE,
        wetness,
        ao,
        tint,
    );
    push_quad(
        g,
        a0,
        b0,
        b3,
        a3,
        -right,
        mat,
        Vec2::ZERO,
        Vec2::ONE,
        wetness,
        ao,
        tint,
    );
}

#[allow(clippy::too_many_arguments)]
fn push_cylinder(
    g: &mut IslandGeometry,
    center: Vec3,
    radius: f32,
    height: f32,
    segs: usize,
    mat: u32,
    wetness: f32,
    ao: f32,
    tint: [u8; 4],
) {
    let hy = height * 0.5;
    let top_y = center.y + hy;
    let bot_y = center.y - hy;

    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * TAU;
        let n0 = Vec3::new(a0.cos(), 0.0, a0.sin());
        let n1 = Vec3::new(a1.cos(), 0.0, a1.sin());
        let avg_n = (n0 + n1).normalize_or_zero();

        let b0 = Vec3::new(center.x + n0.x * radius, bot_y, center.z + n0.z * radius);
        let b1 = Vec3::new(center.x + n1.x * radius, bot_y, center.z + n1.z * radius);
        let t0 = Vec3::new(center.x + n0.x * radius, top_y, center.z + n0.z * radius);
        let t1 = Vec3::new(center.x + n1.x * radius, top_y, center.z + n1.z * radius);

        push_quad(
            g,
            b0,
            b1,
            t1,
            t0,
            avg_n,
            mat,
            Vec2::new(i as f32 / segs as f32, 0.0),
            Vec2::new((i + 1) as f32 / segs as f32, 1.0),
            wetness,
            ao,
            tint,
        );

        // Top cap triangle
        let base = g.solid_vertices.len() as u32;
        g.solid_vertices.push(IslandVertex::new(
            Vec3::new(center.x, top_y, center.z),
            Vec3::Y,
            mat,
            Vec2::splat(0.5),
            wetness,
            ao,
            tint,
        ));
        g.solid_vertices.push(IslandVertex::new(
            t1,
            Vec3::Y,
            mat,
            Vec2::new(0.5 + 0.5 * a1.cos(), 0.5 + 0.5 * a1.sin()),
            wetness,
            ao,
            tint,
        ));
        g.solid_vertices.push(IslandVertex::new(
            t0,
            Vec3::Y,
            mat,
            Vec2::new(0.5 + 0.5 * a0.cos(), 0.5 + 0.5 * a0.sin()),
            wetness,
            ao,
            tint,
        ));
        g.solid_indices
            .extend_from_slice(&[base, base + 1, base + 2]);
    }
}

#[allow(clippy::too_many_arguments)]
fn push_cone(
    g: &mut IslandGeometry,
    center: Vec3,
    radius: f32,
    height: f32,
    segs: usize,
    mat: u32,
    wetness: f32,
    ao: f32,
    tint: [u8; 4],
) {
    let apex = Vec3::new(center.x, center.y + height * 0.5, center.z);
    let bot_y = center.y - height * 0.5;
    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * TAU;
        let p0 = Vec3::new(
            center.x + a0.cos() * radius,
            bot_y,
            center.z + a0.sin() * radius,
        );
        let p1 = Vec3::new(
            center.x + a1.cos() * radius,
            bot_y,
            center.z + a1.sin() * radius,
        );
        let n = (p1 - p0).cross(apex - p0).normalize_or_zero();
        let n = if n.y < 0.0 { -n } else { n };

        let base = g.solid_vertices.len() as u32;
        g.solid_vertices.push(IslandVertex::new(
            p0,
            n,
            mat,
            Vec2::new(0.0, 0.0),
            wetness,
            ao,
            tint,
        ));
        g.solid_vertices.push(IslandVertex::new(
            p1,
            n,
            mat,
            Vec2::new(1.0, 0.0),
            wetness,
            ao,
            tint,
        ));
        g.solid_vertices.push(IslandVertex::new(
            apex,
            n,
            mat,
            Vec2::new(0.5, 1.0),
            wetness,
            ao,
            tint,
        ));
        g.solid_indices
            .extend_from_slice(&[base, base + 1, base + 2]);
    }
}

#[allow(clippy::too_many_arguments)]
fn push_hemisphere(
    g: &mut IslandGeometry,
    base_center: Vec3,
    radius: f32,
    lon_segs: usize,
    lat_segs: usize,
    mat: u32,
    wetness: f32,
    ao: f32,
    tint: [u8; 4],
) {
    for lat in 0..lat_segs {
        let phi0 = (lat as f32 / lat_segs as f32) * FRAC_PI_2;
        let phi1 = ((lat + 1) as f32 / lat_segs as f32) * FRAC_PI_2;
        for lon in 0..lon_segs {
            let th0 = (lon as f32 / lon_segs as f32) * TAU;
            let th1 = ((lon + 1) as f32 / lon_segs as f32) * TAU;

            let pt = |phi: f32, th: f32| {
                let n = Vec3::new(phi.cos() * th.cos(), phi.sin(), phi.cos() * th.sin());
                (base_center + n * radius, n)
            };
            let (p00, n00) = pt(phi0, th0);
            let (p10, _) = pt(phi0, th1);
            let (p11, n11) = pt(phi1, th1);
            let (p01, _) = pt(phi1, th0);
            let avg_n = (n00 + n11).normalize_or_zero();

            push_quad(
                g,
                p00,
                p10,
                p11,
                p01,
                avg_n,
                mat,
                Vec2::new(lon as f32 / lon_segs as f32, lat as f32 / lat_segs as f32),
                Vec2::new(
                    (lon + 1) as f32 / lon_segs as f32,
                    (lat + 1) as f32 / lat_segs as f32,
                ),
                wetness,
                ao,
                tint,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_gable_roof(
    g: &mut IslandGeometry,
    base_center: Vec3,
    width: f32,
    depth: f32,
    ridge_h: f32,
    yaw: f32,
    mat: u32,
    tint: [u8; 4],
) {
    let hw = width * 0.5;
    let hd = depth * 0.5;
    let (s, c) = yaw.sin_cos();
    let xform = |v: Vec3| base_center + Vec3::new(v.x * c - v.z * s, v.y, v.x * s + v.z * c);

    let fl = xform(Vec3::new(-hw, 0.0, -hd));
    let fr = xform(Vec3::new(hw, 0.0, -hd));
    let bl = xform(Vec3::new(-hw, 0.0, hd));
    let br = xform(Vec3::new(hw, 0.0, hd));
    let rf = xform(Vec3::new(0.0, ridge_h, -hd));
    let rb = xform(Vec3::new(0.0, ridge_h, hd));

    let nl = (bl - fl).cross(rf - fl).normalize_or_zero();
    let nl = if nl.y < 0.0 { -nl } else { nl };
    let nr = (fr - br).cross(rb - br).normalize_or_zero();
    let nr = if nr.y < 0.0 { -nr } else { nr };

    // Left & right roof slopes
    push_quad(
        g,
        fl,
        bl,
        rb,
        rf,
        nl,
        mat,
        Vec2::ZERO,
        Vec2::ONE,
        0.05,
        0.94,
        tint,
    );
    push_quad(
        g,
        br,
        fr,
        rf,
        rb,
        nr,
        mat,
        Vec2::ZERO,
        Vec2::ONE,
        0.05,
        0.94,
        tint,
    );

    // Front & back triangular gables
    for (a, b, apex) in [(fl, fr, rf), (br, bl, rb)] {
        let gn = (b - a).cross(apex - a).normalize_or_zero();
        let base = g.solid_vertices.len() as u32;
        g.solid_vertices.push(IslandVertex::new(
            a,
            gn,
            MAT_LIMESTONE_WALL,
            Vec2::ZERO,
            0.05,
            0.9,
            [242, 236, 224, 255],
        ));
        g.solid_vertices.push(IslandVertex::new(
            b,
            gn,
            MAT_LIMESTONE_WALL,
            Vec2::new(1.0, 0.0),
            0.05,
            0.9,
            [242, 236, 224, 255],
        ));
        g.solid_vertices.push(IslandVertex::new(
            apex,
            gn,
            MAT_LIMESTONE_WALL,
            Vec2::new(0.5, 1.0),
            0.05,
            0.9,
            [242, 236, 224, 255],
        ));
        g.solid_indices
            .extend_from_slice(&[base, base + 1, base + 2]);
    }
}

/// Churning whitewater plunge-pool foam collar (outer foaming water ring + inner billowing spray crest).
fn push_whitewater_foam_collar(
    g: &mut IslandGeometry,
    center: Vec3,
    inner_r: f32,
    outer_r: f32,
    crest_h: f32,
    segs: usize,
) {
    let mid_r = (inner_r + outer_r) * 0.5;

    // 1. Inner billowing spray mist ring (uniform kind = 2)
    let spray_base = g.translucent_vertices.len() as u32;
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let a = u * TAU;
        let (sa, ca) = a.sin_cos();
        let ripple = 0.18 * (a * 5.0).sin() + 0.12 * (a * 3.0).cos();

        let p_in = Vec3::new(
            center.x + ca * inner_r,
            center.y + crest_h * (0.45 + 0.2 * ripple),
            center.z + sa * inner_r * 0.72,
        );
        let p_mid = Vec3::new(
            center.x + ca * mid_r,
            center.y + crest_h * (0.85 + 0.15 * ripple),
            center.z + sa * mid_r * 0.72,
        );

        g.translucent_vertices.push(TranslucentVertex {
            position: p_in.to_array(),
            kind: 2,
            normal: Vec3::new(-ca * 0.25, 0.96, -sa * 0.25)
                .normalize()
                .to_array(),
            foam: 0.46,
            uv: [0.35, 0.16],
        });
        g.translucent_vertices.push(TranslucentVertex {
            position: p_mid.to_array(),
            kind: 2,
            normal: Vec3::Y.to_array(),
            foam: 0.03,
            uv: [0.65, 0.52],
        });
    }
    for i in 0..segs as u32 {
        let a = spray_base + i * 2;
        let b = a + 2;
        g.translucent_indices
            .extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
    }

    // 2. Outer churning whitewater rapids collar (uniform kind = 1)
    let foam_base = g.translucent_vertices.len() as u32;
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let a = u * TAU;
        let (sa, ca) = a.sin_cos();
        let ripple = 0.14 * (a * 6.0).cos();

        let p_inner = Vec3::new(
            center.x + ca * (inner_r * 0.85),
            center.y + 0.24 + 0.08 * ripple,
            center.z + sa * (inner_r * 0.85) * 0.72,
        );
        let p_outer = Vec3::new(
            center.x + ca * outer_r,
            center.y + 0.04,
            center.z + sa * outer_r * 0.72,
        );
        let n_out = Vec3::new(ca * 0.3, 0.95, sa * 0.3).normalize();

        g.translucent_vertices.push(TranslucentVertex {
            position: p_inner.to_array(),
            kind: 1,
            normal: Vec3::Y.to_array(),
            foam: 0.91,
            uv: [u * 4.0, 0.0],
        });
        g.translucent_vertices.push(TranslucentVertex {
            position: p_outer.to_array(),
            kind: 1,
            normal: n_out.to_array(),
            foam: 0.12,
            uv: [u * 4.0, 1.0],
        });
    }
    for i in 0..segs as u32 {
        let a = foam_base + i * 2;
        let b = a + 2;
        g.translucent_indices
            .extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
    }
}

fn push_translucent_disc(
    g: &mut IslandGeometry,
    center: Vec3,
    radius: f32,
    segs: usize,
    kind: u32,
    foam: f32,
) {
    let c_idx = g.translucent_vertices.len() as u32;
    g.translucent_vertices.push(TranslucentVertex {
        position: center.to_array(),
        kind,
        normal: [0.0, 1.0, 0.0],
        foam: foam * 0.5,
        uv: [0.5, 0.5],
    });
    for i in 0..segs {
        let a = (i as f32 / segs as f32) * TAU;
        g.translucent_vertices.push(TranslucentVertex {
            position: [
                center.x + a.cos() * radius,
                center.y,
                center.z + a.sin() * radius,
            ],
            kind,
            normal: [0.0, 1.0, 0.0],
            foam,
            uv: [0.5 + 0.5 * a.cos(), 0.5 + 0.5 * a.sin()],
        });
    }
    for i in 0..segs as u32 {
        let next = (i + 1) % segs as u32;
        g.translucent_indices
            .extend_from_slice(&[c_idx, c_idx + 1 + next, c_idx + 1 + i]);
    }
}

fn push_translucent_hemisphere(
    g: &mut IslandGeometry,
    base_center: Vec3,
    radius: f32,
    lon_segs: usize,
    lat_segs: usize,
    kind: u32,
) {
    for lat in 0..lat_segs {
        let phi0 = (lat as f32 / lat_segs as f32) * FRAC_PI_2;
        let phi1 = ((lat + 1) as f32 / lat_segs as f32) * FRAC_PI_2;
        for lon in 0..lon_segs {
            let th0 = (lon as f32 / lon_segs as f32) * TAU;
            let th1 = ((lon + 1) as f32 / lon_segs as f32) * TAU;

            let pt = |phi: f32, th: f32| {
                let n = Vec3::new(phi.cos() * th.cos(), phi.sin(), phi.cos() * th.sin());
                (base_center + n * radius, n)
            };
            let (p00, n00) = pt(phi0, th0);
            let (p10, _) = pt(phi0, th1);
            let (p11, n11) = pt(phi1, th1);
            let (p01, _) = pt(phi1, th0);
            let avg_n = (n00 + n11).normalize_or_zero();

            push_translucent_quad(
                g,
                p00,
                p10,
                p11,
                p01,
                avg_n,
                kind,
                0.05,
                Vec2::new(lon as f32 / lon_segs as f32, lat as f32 / lat_segs as f32),
                Vec2::new(
                    (lon + 1) as f32 / lon_segs as f32,
                    (lat + 1) as f32 / lat_segs as f32,
                ),
            );
        }
    }
}

// -----------------------------------------------------------------------------
// Math Utilities
// -----------------------------------------------------------------------------

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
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

// -----------------------------------------------------------------------------
// Unit Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::super::types::ISLAND_SEED;
    use super::*;

    #[test]
    fn open_road_segments_share_the_cross_section_through_a_bend() {
        let mut g = IslandGeometry {
            solid_vertices: Vec::new(),
            solid_indices: Vec::new(),
            translucent_vertices: Vec::new(),
            translucent_indices: Vec::new(),
        };
        extrude_road_ribbon(
            &mut g,
            &[
                Vec3::ZERO,
                Vec3::new(0.0, 0.2, 4.0),
                Vec3::new(4.0, 0.6, 8.0),
            ],
            false,
            1.5,
            0.25,
            MAT_ASPHALT_ROAD,
            MAT_BASALT_CLIFF,
            WHITE,
            false,
            None,
        );
        assert_eq!(g.solid_vertices[1].position, g.solid_vertices[12].position);
        assert_eq!(g.solid_vertices[2].position, g.solid_vertices[15].position);
    }

    #[test]
    fn escarpment_mesh_matches_surface_queries_and_preserves_terrain_winding() {
        let world = IslandWorld::new(ISLAND_SEED);
        let mut geo = IslandGeometry::default();
        build_terrain_mesh(&world, &mut geo);
        let mut sampled = 0;
        for vertex in &geo.solid_vertices {
            let [x, y, z] = vertex.position;
            if x.abs() > 32.0 && x.abs() < 130.0 && (z - world.cliff_line_z(x)).abs() < 14.0 {
                assert_eq!(y.to_bits(), world.terrain_height(x, z).to_bits());
                sampled += 1;
            }
        }
        assert!(sampled > 900, "only {sampled} escarpment vertices");
        for indices in geo.solid_indices.chunks_exact(3) {
            let at = |index: u32| Vec3::from_array(geo.solid_vertices[index as usize].position);
            let (a, b, c) = (at(indices[0]), at(indices[1]), at(indices[2]));
            assert!((b - a).cross(c - a).y > 0.0);
        }
    }

    #[test]
    fn island_geometry_is_valid_indexed_and_finite() {
        let world = IslandWorld::new(ISLAND_SEED);
        let geo = build_island_geometry(&world);

        // Non-empty solid & translucent meshes
        assert!(
            geo.solid_vertices.len() > 40_000,
            "Expected rich solid mesh"
        );
        assert!(geo.solid_indices.len() > 100_000);
        assert_eq!(geo.solid_indices.len() % 3, 0);

        assert!(
            geo.translucent_vertices.len() > 8_000,
            "Expected ocean + waterfalls + glass tunnel"
        );
        assert!(geo.translucent_indices.len() > 20_000);
        assert_eq!(geo.translucent_indices.len() % 3, 0);

        // Validate all solid vertices are finite and indices are in bounds
        let solid_len = geo.solid_vertices.len() as u32;
        for (idx, v) in geo.solid_vertices.iter().enumerate() {
            assert!(
                v.position.iter().all(|c| c.is_finite()),
                "Non-finite solid position at {idx}: {:?}",
                v.position
            );
            assert!(
                v.normal.iter().all(|c| c.is_finite()),
                "Non-finite solid normal at {idx}: {:?}",
                v.normal
            );
            assert!(v.wetness.is_finite() && v.ao.is_finite());
        }
        for &i in &geo.solid_indices {
            assert!(i < solid_len, "Solid index {i} out of bounds ({solid_len})");
        }

        // Validate all translucent vertices & kinds (0=ocean, 1=river/lake, 2=waterfall, 3=glass tunnel)
        let trans_len = geo.translucent_vertices.len() as u32;
        let mut seen_kinds = [false; 4];
        for (idx, v) in geo.translucent_vertices.iter().enumerate() {
            assert!(
                v.position.iter().all(|c| c.is_finite()),
                "Non-finite translucent position at {idx}"
            );
            assert!(
                v.normal.iter().all(|c| c.is_finite()),
                "Non-finite translucent normal at {idx}"
            );
            assert!(v.foam.is_finite());
            if (v.kind as usize) < seen_kinds.len() {
                seen_kinds[v.kind as usize] = true;
            }
        }
        for &i in &geo.translucent_indices {
            assert!(
                i < trans_len,
                "Translucent index {i} out of bounds ({trans_len})"
            );
        }
        assert!(
            seen_kinds.iter().all(|&k| k),
            "Expected translucent kinds 0,1,2,3 present: {seen_kinds:?}"
        );
    }
}
