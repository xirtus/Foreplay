// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Civil-engineering road synthesis: Galin et al. (2010) anisotropic A* routing,
//! $C^2$ cubic spline planform + superelevation banking, lazy upstream vertical
//! refitting, asymmetric angle-of-repose cut-and-fill grading with drainage
//! ditches, and `ROADSIDE_GRADE_WGSL` compute shader.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use bevy_math::Vec2;

use crate::field::{HeightField, MaskField, RoadsideCell, RoadsideField};
use crate::noise::{NoiseBasis, NoiseConfig, NoiseMode, domain_warp_2d};

pub mod authored;
pub mod corridor;
pub mod crossing;
pub mod scene;
pub mod support;
pub mod surface_state;

pub use causeway::roads::{
    C2SplineSample, ClosestRoadSample, GpuRoadGradeUniforms, GpuRoadSegment, GradedRoadPolyline,
    ROADSIDE_GRADE_WGSL, RoadRouteConfig, RoadSpline, RoadStation, RoadStructureTag,
    RoadWidthProfile, RoutedRoadPath, road_to_gpu_segments,
};
pub use causeway::{interchange, road_family};

/// Galin et al. (2010) anisotropic A* road router returning 2D world XZ waypoints.
///
/// Naturally produces contour-hugging hairpin switchbacks when direct ascent
/// exceeds `config.max_slope`, while penalizing water, forest, and hard rock.
#[must_use]
pub fn route_road_anisotropic(
    height: &HeightField,
    water_mask: Option<&MaskField>,
    rock_hardness: Option<&HeightField>,
    start: Vec2,
    goal: Vec2,
    config: &RoadRouteConfig,
) -> Vec<Vec2> {
    route_road_anisotropic_with_tags(height, water_mask, None, rock_hardness, start, goal, config)
        .waypoints
}

/// Full Galin et al. (2010) anisotropic A* road router emitting waypoints, elevations,
/// and [`RoadStructureTag`] (`Normal`, `BridgeSpan`, `TunnelPortal`).
#[must_use]
pub fn route_road_anisotropic_with_tags(
    height: &HeightField,
    water_mask: Option<&MaskField>,
    forest_mask: Option<&MaskField>,
    rock_hardness: Option<&HeightField>,
    start: Vec2,
    goal: Vec2,
    config: &RoadRouteConfig,
) -> RoutedRoadPath {
    let min_b = height.bounds_min;
    let max_b = height.bounds_max();
    let clamped_start = start.clamp(min_b, max_b);
    let clamped_goal = goal.clamp(min_b, max_b);

    if (clamped_goal - clamped_start).length() <= height.cell_size.max(0.5) {
        let h0 = height.sample_bilinear(clamped_start);
        let h1 = height.sample_bilinear(clamped_goal);
        return if (clamped_goal - clamped_start).length() <= 1e-4 {
            RoutedRoadPath {
                waypoints: vec![clamped_start],
                elevations: vec![h0],
                structure_tags: vec![RoadStructureTag::Normal],
            }
        } else {
            RoutedRoadPath {
                waypoints: vec![clamped_start, clamped_goal],
                elevations: vec![h0, h1],
                structure_tags: vec![RoadStructureTag::Normal, RoadStructureTag::Normal],
            }
        };
    }

    // Build a bounded planning grid (up to 72x72 cells) so anisotropic heading-state A* runs fast.
    let pw = height.width.clamp(2, 72) as usize;
    let ph = height.height.clamp(2, 72) as usize;
    let extent = height.world_extent().max(Vec2::splat(height.cell_size));
    let dx_m = extent.x / (pw - 1) as f32;
    let dz_m = extent.y / (ph - 1) as f32;
    let step_m = 0.5 * (dx_m + dz_m);

    let cell_to_world = |cx: usize, cz: usize| -> Vec2 {
        Vec2::new(
            min_b.x + (cx as f32 / (pw - 1) as f32) * extent.x,
            min_b.y + (cz as f32 / (ph - 1) as f32) * extent.y,
        )
    };
    let world_to_cell = |p: Vec2| -> (usize, usize) {
        let ux = ((p.x - min_b.x) / extent.x).clamp(0.0, 1.0);
        let uz = ((p.y - min_b.y) / extent.y).clamp(0.0, 1.0);
        let cx = (ux * (pw - 1) as f32).round() as usize;
        let cz = (uz * (ph - 1) as f32).round() as usize;
        (cx.min(pw - 1), cz.min(ph - 1))
    };

    let (sx, sz) = world_to_cell(clamped_start);
    let (gx, gz) = world_to_cell(clamped_goal);
    if sx == gx && sz == gz {
        let h0 = height.sample_bilinear(clamped_start);
        let h1 = height.sample_bilinear(clamped_goal);
        return RoutedRoadPath {
            waypoints: vec![clamped_start, clamped_goal],
            elevations: vec![h0, h1],
            structure_tags: vec![RoadStructureTag::Normal, RoadStructureTag::Normal],
        };
    }

    // Precompute cell attributes on the planning grid.
    let grid_n = pw * ph;
    let mut g_elev = vec![0.0_f32; grid_n];
    let mut g_water = vec![0.0_f32; grid_n];
    let mut g_forest = vec![0.0_f32; grid_n];
    let mut g_rock = vec![0.0_f32; grid_n];
    for cz in 0..ph {
        let v = cz as f32 / (ph - 1) as f32;
        for cx in 0..pw {
            let u = cx as f32 / (pw - 1) as f32;
            let wp = cell_to_world(cx, cz);
            let idx = cz * pw + cx;
            g_elev[idx] = height.sample_bilinear(wp);
            if let Some(wm) = water_mask {
                g_water[idx] = wm.sample_bilinear_uv(u, v).clamp(0.0, 1.0);
            }
            if let Some(fm) = forest_mask {
                g_forest[idx] = fm.sample_bilinear_uv(u, v).clamp(0.0, 1.0);
            }
            if let Some(rh) = rock_hardness {
                g_rock[idx] = rh.sample_bilinear(wp).clamp(0.0, 1.0);
            }
        }
    }

    let dirs = build_anisotropic_directions();
    const HEADING_BINS: usize = 16;
    let num_states = grid_n * HEADING_BINS;
    let mut g_cost = vec![f32::INFINITY; num_states];
    let mut parent = vec![u32::MAX; num_states];
    let mut closed = vec![false; num_states];

    let ideal_s = config.ideal_slope.max(0.0);
    let max_s = config.max_slope.max(ideal_s + 0.01);
    let denom_s = (max_s - ideal_s).max(0.005);
    let w_s = config.slope_weight.max(0.0);
    let w_w = config.water_weight.max(0.0);
    let w_f = config.forest_weight.max(0.0);
    let w_r = config.rock_weight.max(0.0);
    // Turning penalty balanced to encourage 30-100m switchback sweeps instead of micro-zigzags.
    let turn_penalty_base = step_m * (10.0 + 0.5 * w_s);

    let goal_world = cell_to_world(gx, gz);
    let mut heap = BinaryHeap::new();

    // Seed start cell transitions across all feasible initial headings.
    let s_cell = sz * pw + sx;
    for dir_info in &dirs {
        let nx = sx as i32 + dir_info.dx;
        let nz = sz as i32 + dir_info.dz;
        if nx < 0 || nz < 0 || nx >= pw as i32 || nz >= ph as i32 {
            continue;
        }
        let n_cell = nz as usize * pw + nx as usize;
        let step_cost = edge_traversal_cost(
            sx,
            sz,
            nx as usize,
            nz as usize,
            pw,
            dx_m,
            dz_m,
            &g_elev,
            &g_water,
            &g_forest,
            &g_rock,
            ideal_s,
            max_s,
            denom_s,
            w_s,
            w_w,
            w_f,
            w_r,
        );
        let state = n_cell * HEADING_BINS + dir_info.bin;
        if step_cost < g_cost[state] {
            g_cost[state] = step_cost;
            // Sentinel encoding: origin state in `parent` is `u32::MAX - 1` so we know it came from start.
            parent[state] = u32::MAX - 1;
            let h_est = (cell_to_world(nx as usize, nz as usize) - goal_world).length();
            heap.push(AStarNode {
                f_cost: step_cost + h_est,
                g_cost: step_cost,
                state: state as u32,
            });
        }
    }

    let mut best_goal_state: Option<usize> = None;
    let max_expansions = (num_states * 2).min(450_000);
    let mut expansions = 0_usize;

    while let Some(cur) = heap.pop() {
        let state = cur.state as usize;
        if closed[state] {
            continue;
        }
        closed[state] = true;
        expansions += 1;

        let cell = state / HEADING_BINS;
        let bin = state % HEADING_BINS;
        let cx = cell % pw;
        let cz = cell / pw;

        if cx == gx && cz == gz {
            best_goal_state = Some(state);
            break;
        }
        if expansions >= max_expansions {
            break;
        }

        let cur_angle = bin_center_angle(bin);
        let cur_dir = Vec2::new(libm::cosf(cur_angle), libm::sinf(cur_angle));

        for dir_info in &dirs {
            // Forbid instantaneous sharp reversals (> 108 deg) on a single edge so hairpins round cleanly.
            let cos_turn = cur_dir.dot(dir_info.unit);
            if cos_turn < -0.31 {
                continue;
            }
            let nx = cx as i32 + dir_info.dx;
            let nz = cz as i32 + dir_info.dz;
            if nx < 0 || nz < 0 || nx >= pw as i32 || nz >= ph as i32 {
                continue;
            }
            let n_cell = nz as usize * pw + nx as usize;
            let n_state = n_cell * HEADING_BINS + dir_info.bin;
            if closed[n_state] {
                continue;
            }

            let seg_cost = edge_traversal_cost(
                cx,
                cz,
                nx as usize,
                nz as usize,
                pw,
                dx_m,
                dz_m,
                &g_elev,
                &g_water,
                &g_forest,
                &g_rock,
                ideal_s,
                max_s,
                denom_s,
                w_s,
                w_w,
                w_f,
                w_r,
            );
            let turn_frac = (1.0 - cos_turn).clamp(0.0, 2.0);
            let turn_cost = turn_penalty_base * turn_frac * turn_frac;
            let next_g = cur.g_cost + seg_cost + turn_cost;
            if next_g < g_cost[n_state] {
                g_cost[n_state] = next_g;
                parent[n_state] = state as u32;
                let h_est = (cell_to_world(nx as usize, nz as usize) - goal_world).length();
                heap.push(AStarNode {
                    f_cost: next_g + h_est,
                    g_cost: next_g,
                    state: n_state as u32,
                });
            }
        }
    }

    // Reconstruct planning path (or straight fallback if budget exhausted without reaching goal).
    let mut raw_cells = Vec::new();
    if let Some(mut cur_state) = best_goal_state {
        loop {
            let cell = cur_state / HEADING_BINS;
            raw_cells.push(cell);
            let p = parent[cur_state];
            if p >= u32::MAX - 1 {
                break;
            }
            cur_state = p as usize;
        }
        raw_cells.push(s_cell);
        raw_cells.reverse();
    } else {
        raw_cells.push(s_cell);
        raw_cells.push(gz * pw + gx);
    }

    let mut waypoints: Vec<Vec2> = raw_cells
        .iter()
        .map(|&c| cell_to_world(c % pw, c / pw))
        .collect();
    if let Some(first) = waypoints.first_mut() {
        *first = clamped_start;
    }
    if let Some(last) = waypoints.last_mut() {
        *last = clamped_goal;
    }

    // Lightly simplify strictly collinear points in 3D while preserving turns, ridges, and valleys.
    let waypoints = simplify_collinear_waypoints(height, &waypoints, step_m * 0.05, 0.75);

    // Refit elevation over the routed planform to detect bridge/tunnel structural spans cleanly.
    let spline = RoadSpline::new(waypoints.clone(), RoadWidthProfile::default());
    let max_v_curv = (max_s / step_m.max(2.0)).clamp(0.002, 0.05);
    let graded = refit_road_elevation_with_thresholds(
        &spline,
        height,
        max_s,
        max_v_curv,
        config.bridge_fill_threshold,
        config.tunnel_cut_threshold,
    );

    let mut elevations = Vec::with_capacity(waypoints.len());
    let mut structure_tags = Vec::with_capacity(waypoints.len());
    for (idx, &wp) in waypoints.iter().enumerate() {
        let mut tag = RoadStructureTag::Normal;
        let mut elev = height.sample_bilinear(wp);
        if let Some(sample) = graded.closest_sample(wp) {
            elev = sample.road_elevation;
            tag = sample.structure;
        }
        // Also propagate structural tag if an adjacent graded station along this waypoint span triggers bridge/tunnel.
        let prev_s = idx
            .checked_sub(1)
            .and_then(|pi| graded.closest_sample(waypoints[pi]))
            .map_or(0.0, |s| s.arc_length);
        let next_s = waypoints
            .get(idx + 1)
            .and_then(|&np| graded.closest_sample(np))
            .map_or(graded.total_length, |s| s.arc_length);
        let cur_s = graded.closest_sample(wp).map_or(0.0, |s| s.arc_length);
        let lo_s = 0.5 * (prev_s + cur_s);
        let hi_s = if idx + 1 == waypoints.len() {
            graded.total_length
        } else {
            0.5 * (cur_s + next_s)
        };
        if tag == RoadStructureTag::Normal {
            for st in &graded.stations {
                if st.arc_length >= lo_s
                    && st.arc_length <= hi_s
                    && st.structure != RoadStructureTag::Normal
                {
                    tag = st.structure;
                    break;
                }
            }
        }
        if let Some(wm) = water_mask {
            let ux = ((wp.x - min_b.x) / extent.x).clamp(0.0, 1.0);
            let uz = ((wp.y - min_b.y) / extent.y).clamp(0.0, 1.0);
            if wm.sample_bilinear_uv(ux, uz) > 0.5 {
                tag = RoadStructureTag::BridgeSpan;
            }
        }
        elevations.push(elev);
        structure_tags.push(tag);
    }

    RoutedRoadPath {
        waypoints,
        elevations,
        structure_tags,
    }
}

/// Lazily refit a 2D [`RoadSpline`] onto an upstream [`HeightField`], enforcing
/// `|grade| <= max_grade` and vertical curvature `|y''| <= max_v_curvature`, while
/// computing horizontal curvature `kappa(s)` and superelevation `theta(s)`.
#[must_use]
pub fn refit_road_elevation(
    spline: &RoadSpline,
    upstream: &HeightField,
    max_grade: f32,
    max_v_curvature: f32,
) -> GradedRoadPolyline {
    let defaults = RoadRouteConfig::default();
    refit_road_elevation_with_thresholds(
        spline,
        upstream,
        max_grade,
        max_v_curvature,
        defaults.bridge_fill_threshold,
        defaults.tunnel_cut_threshold,
    )
}

/// Upstream road elevation refitting with explicit bridge/tunnel structure thresholds.
#[must_use]
pub fn refit_road_elevation_with_thresholds(
    spline: &RoadSpline,
    upstream: &HeightField,
    max_grade: f32,
    max_v_curvature: f32,
    bridge_fill_threshold: f32,
    tunnel_cut_threshold: f32,
) -> GradedRoadPolyline {
    let g_max = max_grade.max(1e-4);
    let kv_max = max_v_curvature.max(1e-5);
    let sample_step = (upstream.cell_size * 0.75).clamp(0.5, 2.5);
    let mut c2_samples = spline.sample_c2(sample_step);
    if c2_samples.is_empty() {
        return GradedRoadPolyline {
            stations: Vec::new(),
            profile: spline.profile,
            total_length: 0.0,
            max_grade: g_max,
            max_v_curvature: kv_max,
        };
    }

    // Cap station count for ultra-long corridors while keeping arc length exact.
    if c2_samples.len() > 4096 {
        let total_l = c2_samples.last().map_or(1.0, |s| s.arc_length);
        c2_samples = spline.sample_c2((total_l / 4095.0).max(sample_step));
    }

    let n = c2_samples.len();
    let ground_elevs: Vec<f32> = c2_samples
        .iter()
        .map(|s| upstream.sample_bilinear(s.position))
        .collect();
    let mut road_elevs = ground_elevs.clone();

    if n >= 2 {
        // Phase 1: Soft terrain-hugging relaxation alternating with curvature & grade projection.
        let total_iters = (n * 2).clamp(48, 256);
        let soft_iters = total_iters / 2;
        for it in 0..total_iters {
            if it < soft_iters {
                let pull = 0.20 * (1.0 - it as f32 / soft_iters as f32);
                for i in 0..n {
                    road_elevs[i] += (ground_elevs[i] - road_elevs[i]) * pull;
                }
            }

            // Enforce grade limits first so curvature clamping onto secant preserves grade.
            enforce_grade_bounds(&c2_samples, &mut road_elevs, g_max);

            if n >= 3 {
                let max_viol = enforce_vertical_curvature(&c2_samples, &mut road_elevs, kv_max);
                if it >= soft_iters && max_viol <= 1e-6 {
                    break;
                }
            }
        }
        // Final strict projection pass: guarantee both invariants simultaneously.
        if n >= 3 {
            for _ in 0..256 {
                enforce_grade_bounds(&c2_samples, &mut road_elevs, g_max);
                let max_viol = enforce_vertical_curvature(&c2_samples, &mut road_elevs, kv_max);
                if max_viol <= 1e-6 {
                    break;
                }
            }
        }
        enforce_grade_bounds(&c2_samples, &mut road_elevs, g_max);
    }

    const BANK_GAIN_M: f32 = 3.0;
    let max_bank_rad = 8.0_f32.to_radians();
    let bridge_thresh = bridge_fill_threshold.max(0.5);
    let tunnel_thresh = tunnel_cut_threshold.max(0.5);

    let mut stations = Vec::with_capacity(n);
    for i in 0..n {
        let s = c2_samples[i];
        let grade = if n < 2 {
            0.0
        } else if i == 0 {
            let ds = (s_arc_diff(&c2_samples, 0, 1)).max(1e-4);
            (road_elevs[1] - road_elevs[0]) / ds
        } else if i + 1 == n {
            let ds = (s_arc_diff(&c2_samples, n - 2, n - 1)).max(1e-4);
            (road_elevs[n - 1] - road_elevs[n - 2]) / ds
        } else {
            let ds = (s_arc_diff(&c2_samples, i - 1, i + 1)).max(1e-4);
            (road_elevs[i + 1] - road_elevs[i - 1]) / ds
        };
        let banking = (BANK_GAIN_M * s.curvature).clamp(-max_bank_rad, max_bank_rad);
        let fill_depth = road_elevs[i] - ground_elevs[i];
        let cut_depth = ground_elevs[i] - road_elevs[i];
        let structure = if fill_depth > bridge_thresh {
            RoadStructureTag::BridgeSpan
        } else if cut_depth > tunnel_thresh {
            RoadStructureTag::TunnelPortal
        } else {
            RoadStructureTag::Normal
        };
        stations.push(RoadStation {
            position: s.position,
            tangent: s.tangent,
            arc_length: s.arc_length,
            elevation: road_elevs[i],
            ground_elevation: ground_elevs[i],
            grade,
            curvature: s.curvature,
            superelevation_rad: banking,
            structure,
        });
    }

    let total_length = stations.last().map_or(0.0, |s| s.arc_length);
    GradedRoadPolyline {
        stations,
        profile: spline.profile,
        total_length,
        max_grade: g_max,
        max_v_curvature: kv_max,
    }
}

/// Non-destructively grade an upstream [`HeightField`] with one or more [`GradedRoadPolyline`]s,
/// producing the graded heightfield and `RGBA16F`-compatible [`RoadsideField`].
#[must_use]
pub fn grade_terrain_with_roads(
    upstream: &HeightField,
    roads: &[GradedRoadPolyline],
    rock_hardness: Option<&HeightField>,
) -> (HeightField, RoadsideField) {
    grade_terrain_with_roads_and_structures(upstream, roads, rock_hardness, false)
}

/// Grade an upstream [`HeightField`] with roads, optionally leaving `BridgeSpan` valleys
/// and `TunnelPortal` roofs ungraded so bridges span rivers and tunnels bore underground.
#[must_use]
pub fn grade_terrain_with_roads_and_structures(
    upstream: &HeightField,
    roads: &[GradedRoadPolyline],
    rock_hardness: Option<&HeightField>,
    preserve_bridge_and_tunnel_terrain: bool,
) -> (HeightField, RoadsideField) {
    grade_terrain(
        upstream,
        roads,
        rock_hardness,
        preserve_bridge_and_tunnel_terrain,
        None,
    )
}

/// Grade a placed spline using the same material and cross-section presets as Oxide.
/// The returned polyline supplies metre-space coordinates to the material and
/// scatter passes via `closest_sample`; the height field is the collision surface.
#[must_use]
pub fn cook_road_corridor(
    upstream: &HeightField,
    spline: &RoadSpline,
    style: corridor::RoadCorridorStyle,
    limits: RoadRouteConfig,
) -> (GradedRoadPolyline, HeightField, RoadsideField) {
    let mut road = refit_road_elevation_with_thresholds(
        spline,
        upstream,
        limits.max_slope,
        0.018,
        limits.bridge_fill_threshold,
        limits.tunnel_cut_threshold,
    );
    road.profile.shoulder_width = style.shoulder_m;
    road.profile.ditch_width = 2.3;
    let (height, roadside) = grade_terrain(
        upstream,
        std::slice::from_ref(&road),
        None,
        true,
        Some(style),
    );
    (road, height, roadside)
}

fn grade_terrain(
    upstream: &HeightField,
    roads: &[GradedRoadPolyline],
    rock_hardness: Option<&HeightField>,
    preserve_bridge_and_tunnel_terrain: bool,
    style: Option<corridor::RoadCorridorStyle>,
) -> (HeightField, RoadsideField) {
    let w = upstream.width as usize;
    let h = upstream.height as usize;
    let mut out_height = upstream.clone();
    let mut out_roadside =
        RoadsideField::new(upstream.width, upstream.height).unwrap_or(RoadsideField {
            width: upstream.width,
            height: upstream.height,
            cells: vec![RoadsideCell::default(); w * h],
        });

    if roads.is_empty() || w == 0 || h == 0 {
        return (out_height, out_roadside);
    }

    let fray_cfg = NoiseConfig {
        seed: 0x524F_4144_4652_4159,
        basis: NoiseBasis::Gradient,
        mode: NoiseMode::DomainWarp,
        frequency: 0.08,
        octaves: 3,
        lacunarity: 2.0,
        gain: 0.5,
        amplitude: 1.0,
        warp_strength: 6.5,
        warp_frequency: 0.035,
        offset: Vec2::ZERO,
    };
    const ECOTONE_WIDTH_M: f32 = 15.0;

    let mut row_results: Vec<(f32, RoadsideCell)> = vec![(0.0, RoadsideCell::default()); w * h];
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, h);

    let process_rows = |row_start: usize, dst: &mut [(f32, RoadsideCell)]| {
        for (local_z, row) in dst.chunks_exact_mut(w).enumerate() {
            let gz = row_start + local_z;
            let wz = upstream.bounds_min.y + gz as f32 * upstream.cell_size;
            for (gx, slot) in row.iter_mut().enumerate() {
                let wx = upstream.bounds_min.x + gx as f32 * upstream.cell_size;
                let p = Vec2::new(wx, wz);
                let h0 = upstream.data[gz * w + gx];

                // Find closest road by normalized corridor distance.
                let mut best: Option<(usize, ClosestRoadSample, f32)> = None;
                for (r_idx, road) in roads.iter().enumerate() {
                    if let Some(sample) = road.closest_sample(p) {
                        let norm = sample.signed_dist.abs() / road.profile.ditch_outer();
                        if best.as_ref().is_none_or(|b| norm < b.2) {
                            best = Some((r_idx, sample, norm));
                        }
                    }
                }

                let Some((r_idx, sample, _)) = best else {
                    *slot = (h0, RoadsideCell::default());
                    continue;
                };

                let profile = roads[r_idx].profile;
                let signed_d = sample.signed_dist;
                let abs_d = signed_d.abs();
                let road_y = sample.road_elevation;
                let bank_tan = libm::tanf(sample.superelevation_rad);

                let w_r = profile.roadway_edge();
                let w_s = profile.shoulder_outer();
                let w_d = profile.ditch_outer();
                let crown_h = profile.crown_height.max(0.0);
                let ditch_depth = profile.ditch_depth();

                if let Some(style) = style {
                    if sample.structure != RoadStructureTag::Normal {
                        *slot = (h0, RoadsideCell::default());
                        continue;
                    }
                    let section = style.cross_section(sample.arc_length, signed_d, w_r);
                    let crown_u = (abs_d / w_r).min(1.0);
                    let roadbed = road_y + crown_h * (1.0 - crown_u * crown_u)
                        - signed_d.clamp(-w_r, w_r) * bank_tan
                        - 0.05 * (abs_d - w_r).max(0.0).min(profile.shoulder_width);
                    let final_h = h0 + (roadbed + section.relief_m - h0) * section.cut_fill_weight;
                    let zone_blend = if abs_d <= w_r {
                        0.10 * crown_u
                    } else if abs_d <= w_s {
                        0.23
                    } else if section.drainage > 0.06 {
                        0.42 + 0.14 * section.drainage
                    } else {
                        0.65 + 0.35 * (1.0 - section.cut_fill_weight)
                    };
                    *slot = (
                        final_h,
                        RoadsideCell {
                            signed_dist: signed_d,
                            cut_fill_delta: h0 - final_h,
                            moisture: (0.16 + 0.6 * section.drainage) * section.cut_fill_weight,
                            zone_blend,
                        },
                    );
                    continue;
                }

                let bank_at_r = -signed_d.signum() * w_r * bank_tan;
                let shoulder_drop_max = -0.05 * (w_s - w_r);
                let y_shoulder_outer = road_y + bank_at_r + shoulder_drop_max;
                let dh_at_shoulder = h0 - y_shoulder_outer;

                // Ditch carved on cut/flat sides (`dh >= -0.15`), smoothly omitted on steep fill (`dh <= -0.80`).
                let ditch_enable = if ditch_depth <= 1e-4 {
                    0.0
                } else {
                    let fill_t = ((-dh_at_shoulder - 0.15) / 0.65).clamp(0.0, 1.0);
                    1.0 - smoothstep_cubic(fill_t)
                };

                // Rock hardness modulates cut (45..68 deg) vs fill (28..35 deg) repose angles.
                let (cut_deg, fill_deg) = if let Some(rh) = rock_hardness {
                    let hard = rh.sample_bilinear(p).clamp(0.0, 1.0);
                    (
                        (45.0 + 23.0 * hard).clamp(45.0, 68.0),
                        (28.0 + 7.0 * hard).clamp(28.0, 35.0),
                    )
                } else {
                    (
                        profile.cut_angle_deg.clamp(45.0, 68.0),
                        profile.fill_angle_deg.clamp(28.0, 35.0),
                    )
                };
                let cut_tan = libm::tanf(cut_deg.to_radians()).max(0.1);
                let fill_tan = libm::tanf(fill_deg.to_radians()).max(0.1);

                // Hinge elevation at `|d| = w_d` (continuous between ditch and fill-without-ditch).
                let fill_shoulder_cont = -0.04 * (w_d - w_s) * (1.0 - ditch_enable);
                let y_ditch_outer = y_shoulder_outer + fill_shoulder_cont;
                let dh_edge = h0 - y_ditch_outer;
                let slope_w = if dh_edge >= 0.0 {
                    (dh_edge / cut_tan).max(2.0)
                } else {
                    ((-dh_edge) / fill_tan).max(2.0)
                };

                let skip_terrain_edit = preserve_bridge_and_tunnel_terrain
                    && sample.structure != RoadStructureTag::Normal;

                let (graded_h, zone_blend, moisture) = if abs_d <= w_r {
                    let u = abs_d / w_r;
                    let crown = crown_h * (1.0 - u * u);
                    let banking = -signed_d * bank_tan;
                    let zb = 0.10 * u;
                    let moist = 0.04 + 0.08 * u * u;
                    (road_y + crown + banking, zb, moist)
                } else if abs_d <= w_s {
                    let span = (w_s - w_r).max(1e-4);
                    let t = ((abs_d - w_r) / span).clamp(0.0, 1.0);
                    let drop = -0.05 * (abs_d - w_r);
                    let zb = 0.18 + 0.14 * t;
                    let moist = 0.14 + 0.10 * t;
                    (road_y + bank_at_r + drop, zb, moist)
                } else if abs_d <= w_d {
                    let span = (w_d - w_s).max(1e-4);
                    let t = ((abs_d - w_s) / span).clamp(0.0, 1.0);
                    let sin_t = libm::sinf(t * std::f32::consts::PI);
                    let ditch_trough = -ditch_depth * sin_t * ditch_enable;
                    let fill_cont = -0.04 * (abs_d - w_s) * (1.0 - ditch_enable);
                    let gh = y_shoulder_outer + ditch_trough + fill_cont;
                    // On steep fill where ditch is omitted, classify smoothly toward CutOrFillSlope.
                    let zb = if ditch_enable >= 0.25 {
                        0.42 + 0.14 * sin_t
                    } else {
                        0.62 + 0.04 * t
                    };
                    let moist = (0.35 + 0.55 * sin_t) * ditch_enable + 0.12 * (1.0 - ditch_enable);
                    (gh, zb, moist)
                } else {
                    let d_edge = (abs_d - w_d).max(0.0);
                    if d_edge < slope_w {
                        let raw_u = (d_edge / slope_w).clamp(0.0, 1.0);
                        let fray = domain_warp_2d(p, &fray_cfg) * profile.noise_fray;
                        let warped_d = (d_edge + fray * raw_u).max(0.0);
                        let u = (warped_d / slope_w).clamp(0.0, 1.0);
                        let blend = quintic_smoothstep(u);
                        let gh = y_ditch_outer + (h0 - y_ditch_outer) * blend;
                        let zb = 0.62 + 0.22 * blend;
                        let moist = (1.0 - blend) * 0.22 * ditch_enable.max(0.3);
                        (gh, zb, moist)
                    } else if d_edge < slope_w + ECOTONE_WIDTH_M {
                        let eco_t = ((d_edge - slope_w) / ECOTONE_WIDTH_M).clamp(0.0, 1.0);
                        let zb = 0.85 + 0.13 * eco_t;
                        (h0, zb, 0.05 * (1.0 - eco_t))
                    } else {
                        (h0, 1.0, 0.0)
                    }
                };

                let final_h = if skip_terrain_edit { h0 } else { graded_h };
                let cell = RoadsideCell {
                    signed_dist: signed_d,
                    cut_fill_delta: h0 - final_h,
                    moisture,
                    zone_blend,
                };
                *slot = (final_h, cell);
            }
        }
    };

    if workers <= 1 || w * h < 256 {
        process_rows(0, &mut row_results);
    } else {
        let rows_per_worker = h.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut rem = row_results.as_mut_slice();
            let mut row_cursor = 0_usize;
            while !rem.is_empty() {
                let take = rows_per_worker.min(h - row_cursor);
                let (chunk, rest) = rem.split_at_mut(take * w);
                let start = row_cursor;
                scope.spawn(move || process_rows(start, chunk));
                rem = rest;
                row_cursor += take;
            }
        });
    }

    for (i, (gh, rc)) in row_results.into_iter().enumerate() {
        out_height.data[i] = gh;
        out_roadside.cells[i] = rc;
    }

    (out_height, out_roadside)
}

// ---------------------------------------------------------------------------
// Internal Math & A* Helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct AStarNode {
    f_cost: f32,
    g_cost: f32,
    state: u32,
}

impl PartialEq for AStarNode {
    fn eq(&self, other: &Self) -> bool {
        self.f_cost.to_bits() == other.f_cost.to_bits() && self.state == other.state
    }
}

impl Eq for AStarNode {}

impl PartialOrd for AStarNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for AStarNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_cost
            .total_cmp(&self.f_cost)
            .then_with(|| other.state.cmp(&self.state))
    }
}

#[derive(Clone, Copy, Debug)]
struct DirOffset {
    dx: i32,
    dz: i32,
    bin: usize,
    unit: Vec2,
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn angle_to_bin(dx: f32, dz: f32) -> usize {
    let mut a = libm::atan2f(dz, dx);
    if a < 0.0 {
        a += std::f32::consts::TAU;
    }
    let idx = ((a / std::f32::consts::TAU) * 16.0).round() as usize;
    idx % 16
}

fn bin_center_angle(bin: usize) -> f32 {
    (bin as f32 / 16.0) * std::f32::consts::TAU
}

fn build_anisotropic_directions() -> Vec<DirOffset> {
    let mut out = Vec::new();
    for dz in -6_i32..=6 {
        for dx in -6_i32..=6 {
            if dx == 0 && dz == 0 {
                continue;
            }
            let ax = dx.unsigned_abs();
            let az = dz.unsigned_abs();
            // Keep dense coprime neighborhood up to radius 5 plus shallow 6:1 contour moves.
            let allowed = (ax <= 5 && az <= 5 && gcd_u32(ax, az) == 1)
                || ((ax == 6 && az == 1) || (ax == 1 && az == 6));
            if !allowed {
                continue;
            }
            let v = Vec2::new(dx as f32, dz as f32);
            let unit = v.normalize();
            out.push(DirOffset {
                dx,
                dz,
                bin: angle_to_bin(unit.x, unit.y),
                unit,
            });
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn edge_traversal_cost(
    ax: usize,
    az: usize,
    bx: usize,
    bz: usize,
    pw: usize,
    dx_m: f32,
    dz_m: f32,
    g_elev: &[f32],
    g_water: &[f32],
    g_forest: &[f32],
    g_rock: &[f32],
    ideal_s: f32,
    max_s: f32,
    denom_s: f32,
    w_s: f32,
    w_w: f32,
    w_f: f32,
    w_r: f32,
) -> f32 {
    let wx = (bx as f32 - ax as f32) * dx_m;
    let wz = (bz as f32 - az as f32) * dz_m;
    let dist = libm::hypotf(wx, wz).max(1e-4);

    let ia = az * pw + ax;
    let ib = bz * pw + bx;
    let dh = g_elev[ib] - g_elev[ia];
    let slope_end = (dh / dist).abs();

    // Sample midpoint for multi-cell jumps to catch local ridges/creeks along the edge.
    let mx = (ax + bx) / 2;
    let mz = (az + bz) / 2;
    let im = mz * pw + mx;
    let slope_half1 = ((g_elev[im] - g_elev[ia]) / (0.5 * dist)).abs();
    let slope_half2 = ((g_elev[ib] - g_elev[im]) / (0.5 * dist)).abs();
    let abs_slope = slope_end.max(0.5 * (slope_half1 + slope_half2));

    let ideal_excess = ((abs_slope - ideal_s) / denom_s).max(0.0);
    let mut slope_pen = w_s * ideal_excess * ideal_excess;
    if abs_slope > max_s {
        let over = (abs_slope - max_s) / max_s.max(0.01);
        slope_pen += w_s * (18.0 * over + 160.0 * over * over);
    }

    let water = g_water[ib].max(g_water[im]);
    let forest = 0.5 * (g_forest[ib] + g_forest[im]);
    let rock = 0.5 * (g_rock[ib] + g_rock[im]);
    let mult = 1.0 + slope_pen + w_w * water + w_f * forest + w_r * rock;
    dist * mult
}

fn simplify_collinear_waypoints(
    height: &HeightField,
    pts: &[Vec2],
    tol_m: f32,
    elev_tol_m: f32,
) -> Vec<Vec2> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len());
    out.push(pts[0]);
    for i in 1..pts.len() - 1 {
        let a = *out.last().unwrap();
        let b = pts[i];
        let c = pts[i + 1];
        let ac = c - a;
        let ac_len = ac.length();
        let (perp, t_ab) = if ac_len > 1e-5 {
            let ab = b - a;
            let perp = (ab.x * ac.y - ab.y * ac.x).abs() / ac_len;
            let t = (ab.dot(ac) / (ac_len * ac_len)).clamp(0.0, 1.0);
            (perp, t)
        } else {
            (0.0, 0.5)
        };
        let ha = height.sample_bilinear(a);
        let hb = height.sample_bilinear(b);
        let hc = height.sample_bilinear(c);
        let elev_dev = (hb - (ha + (hc - ha) * t_ab)).abs();
        if perp > tol_m || elev_dev > elev_tol_m || (b - a).length() > 16.0 {
            out.push(b);
        }
    }
    out.push(*pts.last().unwrap());
    out
}

#[inline]
fn s_arc_diff(samples: &[C2SplineSample], a: usize, b: usize) -> f32 {
    (samples[b].arc_length - samples[a].arc_length).max(1e-4)
}

fn enforce_grade_bounds(samples: &[C2SplineSample], elevs: &mut [f32], max_grade: f32) {
    let n = samples.len();
    for i in 1..n {
        let ds = s_arc_diff(samples, i - 1, i);
        let max_d = max_grade * ds;
        elevs[i] = elevs[i].clamp(elevs[i - 1] - max_d, elevs[i - 1] + max_d);
    }
    for i in (0..n - 1).rev() {
        let ds = s_arc_diff(samples, i, i + 1);
        let max_d = max_grade * ds;
        elevs[i] = elevs[i].clamp(elevs[i + 1] - max_d, elevs[i + 1] + max_d);
    }
}

fn enforce_vertical_curvature(
    samples: &[C2SplineSample],
    elevs: &mut [f32],
    max_v_curv: f32,
) -> f32 {
    let n = samples.len();
    let mut max_viol = 0.0_f32;
    for i in 1..n - 1 {
        let ds_l = s_arc_diff(samples, i - 1, i);
        let ds_r = s_arc_diff(samples, i, i + 1);
        let chord = (ds_r * elevs[i - 1] + ds_l * elevs[i + 1]) / (ds_l + ds_r);
        let half_band = 0.5 * max_v_curv * ds_l * ds_r;
        let clamped = elevs[i].clamp(chord - half_band, chord + half_band);
        let curv_viol = ((elevs[i] - clamped).abs() * 2.0 / (ds_l * ds_r)).max(0.0);
        if curv_viol > max_viol {
            max_viol = curv_viol;
        }
        elevs[i] = clamped;
    }
    max_viol
}

#[inline]
fn smoothstep_cubic(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

#[inline]
fn quintic_smoothstep(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * c * (c * (c * 6.0 - 15.0) + 10.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_pool::validate_wgsl_naga;

    #[test]
    fn anisotropic_router_generates_switchbacks_on_steep_hill() {
        // 64x64 hill rising sharply in +Z: h(x, z) = 0.40 * z (40% grade >> 12% max_slope).
        let w = 64_u32;
        let h = 64_u32;
        let cell = 4.0_f32;
        let mut hf = HeightField::new(w, h, Vec2::ZERO, cell).unwrap();
        for gz in 0..h {
            for gx in 0..w {
                let p = hf.cell_world_pos(gx, gz);
                hf.set(gx, gz, 0.40 * p.y);
            }
        }

        let start = Vec2::new(128.0, 20.0);
        let goal = Vec2::new(128.0, 228.0);
        let direct_dist = (goal - start).length();
        let cfg = RoadRouteConfig::default();
        let path = route_road_anisotropic(&hf, None, None, start, goal, &cfg);
        assert!(path.len() >= 4, "expected multi-segment switchback path");
        assert!((path[0] - start).length() < 1e-3);
        assert!((path[path.len() - 1] - goal).length() < 1e-3);

        let mut arc_len = 0.0_f32;
        let mut max_lateral_excursion = 0.0_f32;
        for win in path.windows(2) {
            arc_len += (win[1] - win[0]).length();
        }
        for &p in &path {
            max_lateral_excursion = max_lateral_excursion.max((p.x - 128.0).abs());
        }

        // To climb 0.40 * 208 = 83.2m at <= 12%, path length must greatly exceed straight distance.
        assert!(
            arc_len > direct_dist * 2.2,
            "expected switchback elongation > 2.2x ({arc_len} vs {direct_dist})"
        );
        assert!(
            max_lateral_excursion > 24.0,
            "expected lateral contour sweeps, got max excursion {max_lateral_excursion}"
        );

        // Flat terrain should take the direct path.
        let flat = HeightField::new(w, h, Vec2::ZERO, cell).unwrap();
        let flat_path = route_road_anisotropic(&flat, None, None, start, goal, &cfg);
        let flat_len: f32 = flat_path.windows(2).map(|w| (w[1] - w[0]).length()).sum();
        assert!(
            (flat_len - direct_dist).abs() < 4.0,
            "flat terrain should route straight ({flat_len} vs {direct_dist})"
        );
    }

    #[test]
    fn route_emits_bridge_and_tunnel_structure_tags() {
        let mut hf = HeightField::new(64, 64, Vec2::ZERO, 4.0).unwrap();
        let mut water = MaskField::new_f32("water", 64, 64, 0.0).unwrap();
        for gz in 0..64 {
            for gx in 0..64 {
                let p = hf.cell_world_pos(gx, gz);
                // Deep ravine at Z=90..110 and tall narrow ridge at Z=170..186.
                let elev = if (90.0..=110.0).contains(&p.y) {
                    -14.0
                } else if (170.0..=186.0).contains(&p.y) {
                    26.0
                } else {
                    0.0
                };
                hf.set(gx, gz, elev);
                if (96.0..=104.0).contains(&p.y) {
                    water.set_f32(gx, gz, 1.0);
                }
            }
        }
        let cfg = RoadRouteConfig {
            bridge_fill_threshold: 5.0,
            tunnel_cut_threshold: 10.0,
            ..Default::default()
        };
        let routed = route_road_anisotropic_with_tags(
            &hf,
            Some(&water),
            None,
            None,
            Vec2::new(128.0, 20.0),
            Vec2::new(128.0, 232.0),
            &cfg,
        );
        assert!(
            routed
                .structure_tags
                .contains(&RoadStructureTag::BridgeSpan),
            "expected BridgeSpan over water/ravine, got {:?}",
            routed.structure_tags
        );
        assert!(
            routed
                .structure_tags
                .contains(&RoadStructureTag::TunnelPortal),
            "expected TunnelPortal through tall ridge, got {:?}",
            routed.structure_tags
        );
    }

    #[test]
    fn c2_spline_continuity_superelevation_and_upstream_refit_invariance() {
        let pts = vec![
            Vec2::new(32.0, 128.0),
            Vec2::new(96.0, 80.0),
            Vec2::new(160.0, 176.0),
            Vec2::new(224.0, 128.0),
        ];
        let spline = RoadSpline::new(pts.clone(), RoadWidthProfile::default());
        let samples = spline.sample_c2(2.0);
        assert!(samples.len() > 40);

        // Verify C2 smoothness: curvature changes continuously without sharp spikes across knots.
        for win in samples.windows(2) {
            let dk = (win[1].curvature - win[0].curvature).abs();
            assert!(
                dk < 0.015,
                "curvature jump {dk} exceeded C2 smoothness bound"
            );
        }

        // Verify upstream refit invariance under distant edits & constraint enforcement under spike.
        let mut hf_a = HeightField::new(128, 128, Vec2::ZERO, 2.0).unwrap();
        for gz in 0..128 {
            for gx in 0..128 {
                let p = hf_a.cell_world_pos(gx, gz);
                let spike =
                    24.0 * libm::expf(-((p - Vec2::new(128.0, 128.0)).length_squared()) / 200.0);
                hf_a.set(gx, gz, 0.06 * p.x + spike);
            }
        }
        let mut hf_distant = hf_a.clone();
        // Modify terrain far outside the road (> 40m away from every spline control/sample point).
        for gz in 0..12 {
            for gx in 0..12 {
                hf_distant.set(gx, gz, 99.0);
            }
        }

        let max_g = 0.08_f32;
        let max_kv = 0.01_f32;
        let graded_a = refit_road_elevation(&spline, &hf_a, max_g, max_kv);
        let graded_b = refit_road_elevation(&spline, &hf_distant, max_g, max_kv);
        assert_eq!(
            graded_a, graded_b,
            "distant upstream edit must leave refit bit-exact"
        );

        // Verify grade & vertical curvature constraints hold everywhere.
        for win in graded_a.stations.windows(2) {
            let ds = (win[1].arc_length - win[0].arc_length).max(1e-4);
            let seg_grade = (win[1].elevation - win[0].elevation).abs() / ds;
            assert!(
                seg_grade <= max_g + 1e-3,
                "grade {seg_grade} exceeded limit {max_g}"
            );
        }
        for win in graded_a.stations.windows(3) {
            let ds_l = (win[1].arc_length - win[0].arc_length).max(1e-4);
            let ds_r = (win[2].arc_length - win[1].arc_length).max(1e-4);
            let s_l = (win[1].elevation - win[0].elevation) / ds_l;
            let s_r = (win[2].elevation - win[1].elevation) / ds_r;
            let v_curv = ((s_r - s_l) / (0.5 * (ds_l + ds_r))).abs();
            assert!(
                v_curv <= max_kv + 2e-3,
                "vertical curvature {v_curv} exceeded limit {max_kv}"
            );
        }

        // Verify non-zero superelevation on curved segments.
        let max_bank = graded_a
            .stations
            .iter()
            .map(|s| s.superelevation_rad.abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_bank > 0.005,
            "expected non-zero superelevation on curved S-bend"
        );

        // Local upstream edit directly under road MUST update road elevation.
        let mut hf_local = hf_a;
        for gz in 48..80 {
            for gx in 48..80 {
                let cur = hf_local.get(gx, gz).unwrap();
                hf_local.set(gx, gz, cur + 15.0);
            }
        }
        let graded_local = refit_road_elevation(&spline, &hf_local, max_g, max_kv);
        assert_ne!(graded_a.elevations(), graded_local.elevations());
    }

    #[test]
    fn cut_vs_fill_asymmetry_and_ditch_omission_on_steep_fill() {
        // Road runs along X at Z=64 at elevation 10.0m.
        // North side (Z > 64) is a high hillside (elevation 20.0m -> +10m CUT).
        // South side (Z < 64) is a deep valley (elevation 0.0m -> -10m FILL).
        let w = 128_u32;
        let h = 128_u32;
        let mut hf = HeightField::new(w, h, Vec2::ZERO, 1.0).unwrap();
        for gz in 0..h {
            let elev = if gz >= 64 { 20.0 } else { 0.0 };
            for gx in 0..w {
                hf.set(gx, gz, elev);
            }
        }
        let profile = RoadWidthProfile {
            roadway_half_width: 4.0,
            shoulder_width: 2.0,
            ditch_width: 2.0,
            crown_height: 0.08,
            cut_angle_deg: 60.0,
            fill_angle_deg: 30.0,
            noise_fray: 0.0, // zero fray to verify exact geometric repose widths
        };
        let road = GradedRoadPolyline {
            stations: vec![
                RoadStation {
                    position: Vec2::new(8.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 0.0,
                    elevation: 10.0,
                    ground_elevation: 10.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::Normal,
                },
                RoadStation {
                    position: Vec2::new(120.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 112.0,
                    elevation: 10.0,
                    ground_elevation: 10.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::Normal,
                },
            ],
            profile,
            total_length: 112.0,
            max_grade: 0.12,
            max_v_curvature: 0.01,
        };

        let (graded, rf) = grade_terrain_with_roads(&hf, &[road], None);

        // 1. Parabolic crown: center higher than roadway edge.
        let h_center = graded.get(64, 64).unwrap();
        let h_edge = graded.get(64, 68).unwrap();
        assert!(
            h_center > h_edge,
            "crown center {h_center} should exceed edge {h_edge}"
        );

        // 2. Cut-side ditch (`z = 64 + 7 = 71` in `w_s..w_d` = 6..8): recessed below shoulder outer!
        let h_cut_shoulder = graded.get(64, 70).unwrap();
        let h_cut_ditch = graded.get(64, 71).unwrap();
        assert!(
            h_cut_ditch < h_cut_shoulder - 0.15,
            "cut side should carve ditch trough ({h_cut_ditch} vs {h_cut_shoulder})"
        );

        // 3. Fill-side steep embankment (`z = 64 - 7 = 57` in `w_s..w_d`): ditch MUST be omitted!
        let h_fill_shoulder = graded.get(64, 58).unwrap();
        let h_fill_ditch_band = graded.get(64, 57).unwrap();
        let h_fill_outer = graded.get(64, 56).unwrap();
        assert!(
            h_fill_ditch_band >= h_fill_outer - 0.05 && h_fill_ditch_band <= h_fill_shoulder + 0.01,
            "steep fill should omit U-trough ditch (shoulder={h_fill_shoulder}, mid={h_fill_ditch_band}, outer={h_fill_outer})"
        );

        // 4. Cut vs Fill horizontal footprint asymmetry: fill bank (30 deg) much wider than cut face (60 deg).
        let cut_extent = (72_u32..120)
            .filter(|&z| rf.cells[z as usize * w as usize + 64].cut_fill_delta.abs() > 0.05)
            .count();
        let fill_extent = (16_u32..56)
            .filter(|&z| rf.cells[z as usize * w as usize + 64].cut_fill_delta.abs() > 0.05)
            .count();
        assert!(
            fill_extent > cut_extent + 6,
            "fill embankment width ({fill_extent}m) must exceed cut face width ({cut_extent}m)"
        );

        // 5. Cut side has positive cut_fill_delta; fill side has negative cut_fill_delta.
        assert!(rf.cells[74 * w as usize + 64].cut_fill_delta > 1.0);
        assert!(rf.cells[50 * w as usize + 64].cut_fill_delta < -1.0);

        // 6. Rock hardness steepens cut slope (narrower cut footprint when hardness=1 vs hardness=0).
        let soft_rock =
            HeightField::from_data(w, h, Vec2::ZERO, 1.0, vec![0.0; w as usize * h as usize])
                .unwrap();
        let hard_rock =
            HeightField::from_data(w, h, Vec2::ZERO, 1.0, vec![1.0; w as usize * h as usize])
                .unwrap();
        let road_copy = GradedRoadPolyline {
            stations: vec![
                RoadStation {
                    position: Vec2::new(8.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 0.0,
                    elevation: 10.0,
                    ground_elevation: 10.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::Normal,
                },
                RoadStation {
                    position: Vec2::new(120.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 112.0,
                    elevation: 10.0,
                    ground_elevation: 10.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::Normal,
                },
            ],
            profile,
            total_length: 112.0,
            max_grade: 0.12,
            max_v_curvature: 0.01,
        };
        let (_, rf_soft) =
            grade_terrain_with_roads(&hf, std::slice::from_ref(&road_copy), Some(&soft_rock));
        let (_, rf_hard) = grade_terrain_with_roads(&hf, &[road_copy], Some(&hard_rock));
        let soft_cut_w = (72_u32..120)
            .filter(|&z| rf_soft.cells[z as usize * w as usize + 64].cut_fill_delta > 0.05)
            .count();
        let hard_cut_w = (72_u32..120)
            .filter(|&z| rf_hard.cells[z as usize * w as usize + 64].cut_fill_delta > 0.05)
            .count();
        assert!(
            hard_cut_w < soft_cut_w,
            "hard rock ({hard_cut_w}m) should permit steeper/narrower cut than soft soil ({soft_cut_w}m)"
        );
    }

    #[test]
    fn roadside_grade_wgsl_passes_naga_validation() {
        let summary = validate_wgsl_naga("roadside_grade", ROADSIDE_GRADE_WGSL).unwrap();
        assert_eq!(summary.entry_points, vec!["cs_roadside_grade"]);
    }

    #[test]
    fn water_and_rock_obstacles_route_around_barrier_and_fraying_is_deterministic() {
        // Flat terrain with a central water + hard-rock lake blocking direct path (x=80..176, z=108..148).
        let w = 64_u32;
        let h = 64_u32;
        let hf = HeightField::new(w, h, Vec2::ZERO, 4.0).unwrap();
        let mut water = MaskField::new_f32("water", w, h, 0.0).unwrap();
        let mut rock = HeightField::new(w, h, Vec2::ZERO, 4.0).unwrap();
        for gz in 27..=37 {
            for gx in 20..=44 {
                water.set_f32(gx, gz, 1.0);
                rock.set(gx, gz, 1.0);
            }
        }
        let cfg = RoadRouteConfig {
            water_weight: 40.0,
            rock_weight: 20.0,
            ..Default::default()
        };
        let path = route_road_anisotropic(
            &hf,
            Some(&water),
            Some(&rock),
            Vec2::new(128.0, 32.0),
            Vec2::new(128.0, 224.0),
            &cfg,
        );
        assert!(path.len() >= 3);
        let max_x_detour = path
            .iter()
            .map(|p| (p.x - 128.0).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_x_detour > 32.0,
            "expected router to detour around central water/rock lake, max_x_detour={max_x_detour}"
        );

        // Domain-warped fBm edge fraying determinism + banking outside > inside.
        let spline = RoadSpline::new(
            vec![
                Vec2::new(24.0, 64.0),
                Vec2::new(128.0, 144.0),
                Vec2::new(232.0, 64.0),
            ],
            RoadWidthProfile::default(),
        );
        let graded_road = refit_road_elevation(&spline, &hf, 0.12, 0.01);
        let (h1, rf1) = grade_terrain_with_roads(&hf, std::slice::from_ref(&graded_road), None);
        let (h2, rf2) = grade_terrain_with_roads(&hf, std::slice::from_ref(&graded_road), None);
        assert_eq!(h1.data, h2.data);
        assert_eq!(rf1, rf2);

        // At apex of bend (`s ~ 0.5`), curvature is negative (turns toward -Z), so outer side is +Z (`d > 0`).
        let apex = graded_road
            .stations
            .iter()
            .max_by(|a, b| a.curvature.abs().total_cmp(&b.curvature.abs()))
            .unwrap();
        assert!(apex.superelevation_rad.abs() > 0.005);
        let n_side = Vec2::new(-apex.tangent.y, apex.tangent.x);
        let outer_sign = -apex.curvature.signum();
        let p_outer = apex.position + n_side * (outer_sign * 3.5);
        let p_inner = apex.position - n_side * (outer_sign * 3.5);
        assert!(
            h1.sample_bilinear(p_outer) > h1.sample_bilinear(p_inner),
            "outer bank {} must exceed inner bank {}",
            h1.sample_bilinear(p_outer),
            h1.sample_bilinear(p_inner)
        );
    }

    #[test]
    fn degenerate_splines_and_structure_preservation_are_safe() {
        let hf = HeightField::new(32, 32, Vec2::ZERO, 2.0).unwrap();
        let empty = RoadSpline::new(Vec::new(), RoadWidthProfile::default());
        assert!(empty.sample_c2(1.0).is_empty());
        assert!(empty.eval_normalized(0.5).is_none());
        let empty_graded = refit_road_elevation(&empty, &hf, 0.1, 0.01);
        assert!(empty_graded.stations.is_empty());

        let one = RoadSpline::new(vec![Vec2::splat(32.0)], RoadWidthProfile::default());
        assert_eq!(one.sample_c2(1.0).len(), 1);
        assert!(one.eval_normalized(0.5).is_some());
        let one_graded = refit_road_elevation(&one, &hf, 0.1, 0.01);
        assert_eq!(one_graded.stations.len(), 1);

        // Verify preserve_bridge_and_tunnel_terrain leaves BridgeSpan valley floor intact.
        let mut valley = HeightField::new(64, 64, Vec2::ZERO, 2.0).unwrap();
        for gz in 0..64 {
            for gx in 0..64 {
                valley.set(gx, gz, if (24..=40).contains(&gx) { -12.0 } else { 0.0 });
            }
        }
        let bridge_road = GradedRoadPolyline {
            stations: vec![
                RoadStation {
                    position: Vec2::new(10.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 0.0,
                    elevation: 0.0,
                    ground_elevation: 0.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::Normal,
                },
                RoadStation {
                    position: Vec2::new(64.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 54.0,
                    elevation: 0.0,
                    ground_elevation: -12.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::BridgeSpan,
                },
                RoadStation {
                    position: Vec2::new(118.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 108.0,
                    elevation: 0.0,
                    ground_elevation: 0.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::Normal,
                },
            ],
            profile: RoadWidthProfile::default(),
            total_length: 108.0,
            max_grade: 0.12,
            max_v_curvature: 0.01,
        };
        let (preserved, _) =
            grade_terrain_with_roads_and_structures(&valley, &[bridge_road], None, true);
        assert!(
            (preserved.get(32, 32).unwrap() - (-12.0)).abs() < 1e-4,
            "bridge span must preserve valley floor underneath"
        );
        let gpu_segs = road_to_gpu_segments(&empty_graded);
        assert!(gpu_segs.is_empty());
    }
}
