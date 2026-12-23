// SPDX-License-Identifier: MPL-2.0
//! Pictures of TerrainForge landscapes without a graphics card.
//!
//! `cargo run --release -p foreplay-terrain --example terrainshot -- <scene> <old|new|roads|worn> <out.png> [grid] [width] [view]`
//!
//! Scenes: `canyon`, `alpine`, `badlands`, `highland`, and `trail`, a small tile
//! with a BMX trail and a gravel road. `roads` adds the routes of the scene to
//! `new`, and `worn` lets the layered erosion solver run over that. `old` runs the nodes
//! that existed before the landform module on the same starting ground, so both
//! pictures share input, camera, light and renderer.

use std::time::Instant;

use bevy_math::{Vec2, Vec3};
use foreplay_ir::road::{BmxTrailProfile, RoadMaterial, RoadSpec};
use foreplay_terrain::{
    Cliff27DConfig, ColorizeConfig, CpuParallelBackend, GraphCache, HeightField,
    HydraulicErosionConfig, MaskField, MountainConfig, MountainMode, NoiseBasis, NoiseConfig,
    NoiseFbmConfig, NoiseMode, ResolutionTier, TerrainGraph, TerrainNodeKind, ThermalErosionConfig,
    colorize::{apply_colorize, compute_analytical_masks},
    graph::ColorizePreset,
    landform::{
        BedrockConfig, CarveConfig, GroundConfig, GroundLook, JumpLine, LandRoute, MapConfig,
        MapPlace, PathNetwork, RouteCarveConfig, carve_bedrock, carve_with_routes, openness_mask,
        paint_ground,
    },
    layered_erosion::{ErosionMasks, ErosionPreset, LayeredErosionConfig, erode_layered},
    noise::{fbm_2d, hash2_unit},
};

struct Scene {
    extent: f32,
    carve: CarveConfig,
    ground: GroundConfig,
    old: ColorizePreset,
    /// Camera and target as map fractions, then height above ground and target offset.
    views: [([f32; 2], [f32; 2], f32, f32); 3],
    fov: f32,
    sun: Vec3,
    haze: f32,
    tree: [f32; 2],
    routes: Vec<LandRoute>,
    /// Spacing of the paths.
    paths: f32,
}

fn road(extent: f32, half_width_m: f32, max_grade: f32, pins: &[[f32; 2]]) -> LandRoute {
    LandRoute {
        spec: RoadSpec {
            points_m: pins
                .iter()
                .map(|p| [p[0] * extent, 0.0, p[1] * extent])
                .collect(),
            half_width_m,
            ..Default::default()
        },
        max_grade,
        ..Default::default()
    }
}

fn trail(extent: f32, pins: &[[f32; 2]]) -> LandRoute {
    let mut route = road(extent, 0.9, 0.18, pins);
    route.spec.material = RoadMaterial::Dirt;
    route.spec.bmx = Some(BmxTrailProfile::default());
    route.jumps = Some(JumpLine::default());
    route
}

fn scene(name: &str) -> Scene {
    let base = CarveConfig::default();
    match name {
        "canyon" => Scene {
            extent: 2600.0,
            carve: CarveConfig {
                bedrock: BedrockConfig {
                    seed: 41,
                    formation_m: 34.0,
                    ..Default::default()
                },
                channel_area_m2: 45_000.0,
                headward_reach_m: 3_000.0,
                outlet_drop_m: 260.0,
                ..base
            },
            ground: GroundConfig {
                plants: 0.8,
                ..Default::default()
            },
            old: ColorizePreset::AridDesert,
            views: [
                ([0.16, 0.30], [0.55, 0.62], 60.0, -60.0),
                ([0.10, 0.10], [0.55, 0.55], 420.0, -60.0),
                ([0.45, 0.50], [0.70, 0.60], 12.0, 0.0),
            ],
            fov: 52.0,
            sun: Vec3::new(-0.62, 0.50, 0.50),
            haze: 1.0 / 9000.0,
            tree: [1.5, 3.2],
            paths: 150.0,
            routes: vec![road(
                2600.0,
                4.0,
                0.10,
                &[[0.98, 0.30], [0.84, 0.47], [0.68, 0.53], [0.80, 0.98]],
            )],
        },
        "alpine" => Scene {
            extent: 3200.0,
            carve: CarveConfig {
                bedrock: BedrockConfig {
                    seed: 7,
                    formation_m: 60.0,
                    dip_deg: 24.0,
                    dip_azimuth_deg: 40.0,
                    fold_amplitude_m: 40.0,
                    hard_angle_deg: 74.0,
                    soft_angle_deg: 45.0,
                    ..Default::default()
                },
                channel_area_m2: 16_000.0,
                headward_reach_m: 1_700.0,
                outlet_drop_m: 330.0,
                scree: 0.12,
                ..base
            },
            ground: GroundConfig {
                look: GroundLook::Alpine,
                snow_line_m: Some(560.0),
                ..Default::default()
            },
            old: ColorizePreset::RealisticAlpine,
            views: [
                ([0.12, 0.14], [0.54, 0.54], 330.0, -330.0),
                ([0.02, 0.02], [0.52, 0.52], 700.0, -500.0),
                ([0.30, 0.34], [0.55, 0.55], 30.0, 60.0),
            ],
            fov: 46.0,
            sun: Vec3::new(-0.70, 0.52, 0.30),
            haze: 1.0 / 11000.0,
            tree: [2.3, 11.0],
            paths: 170.0,
            routes: Vec::new(),
        },
        "badlands" => Scene {
            extent: 900.0,
            carve: CarveConfig {
                bedrock: BedrockConfig {
                    seed: 19,
                    formation_m: 8.0,
                    dip_deg: 1.0,
                    fold_amplitude_m: 1.5,
                    fold_wavelength_m: 400.0,
                    hard_angle_deg: 60.0,
                    soft_angle_deg: 35.0,
                    ..Default::default()
                },
                channel_area_m2: 260.0,
                headward_reach_m: 14_000.0,
                outlet_drop_m: 75.0,
                channel_half_width_m: 30.0,
                scree: 0.12,
                ..base
            },
            ground: GroundConfig {
                look: GroundLook::Badlands,
                plants: 0.6,
                ..Default::default()
            },
            old: ColorizePreset::AridDesert,
            views: [
                ([0.12, 0.20], [0.55, 0.55], 26.0, -14.0),
                ([0.05, 0.05], [0.5, 0.5], 170.0, -30.0),
                ([0.4, 0.4], [0.6, 0.55], 6.0, 0.0),
            ],
            fov: 50.0,
            sun: Vec3::new(-0.70, 0.42, 0.45),
            haze: 1.0 / 5000.0,
            tree: [0.7, 1.1],
            paths: 75.0,
            routes: Vec::new(),
        },
        "highland" => Scene {
            extent: 2600.0,
            carve: CarveConfig {
                bedrock: BedrockConfig {
                    seed: 77,
                    formation_m: 26.0,
                    dip_deg: 6.0,
                    hard_angle_deg: 70.0,
                    soft_angle_deg: 31.0,
                    ..Default::default()
                },
                channel_area_m2: 45_000.0,
                headward_reach_m: 3_000.0,
                outlet_drop_m: 170.0,
                soil_m: 2.5,
                ..base
            },
            ground: GroundConfig {
                look: GroundLook::Highland,
                ..Default::default()
            },
            old: ColorizePreset::FernbankTemperate,
            views: [
                ([0.14, 0.22], [0.55, 0.55], 50.0, -30.0),
                ([0.05, 0.05], [0.5, 0.5], 420.0, -40.0),
                ([0.4, 0.4], [0.6, 0.55], 12.0, 0.0),
            ],
            fov: 50.0,
            sun: Vec3::new(-0.60, 0.45, 0.55),
            haze: 1.0 / 6000.0,
            tree: [1.8, 4.0],
            paths: 150.0,
            routes: vec![road(
                2600.0,
                3.5,
                0.10,
                &[[0.98, 0.40], [0.66, 0.60], [0.70, 0.98]],
            )],
        },
        "trail" => Scene {
            extent: 360.0,
            carve: CarveConfig {
                bedrock: BedrockConfig {
                    seed: 77,
                    formation_m: 9.0,
                    dip_deg: 6.0,
                    hard_angle_deg: 70.0,
                    soft_angle_deg: 31.0,
                    ..Default::default()
                },
                channel_area_m2: 7_000.0,
                headward_reach_m: 1_500.0,
                outlet_drop_m: 26.0,
                soil_m: 2.2,
                ..base
            },
            ground: GroundConfig {
                look: GroundLook::Highland,
                plants: 0.8,
                ..Default::default()
            },
            old: ColorizePreset::FernbankTemperate,
            views: [
                ([0.36, 0.30], [0.52, 0.50], 14.0, -10.0),
                ([0.06, 0.06], [0.5, 0.5], 90.0, -10.0),
                ([0.42, 0.42], [0.56, 0.56], 4.0, 0.0),
            ],
            fov: 50.0,
            sun: Vec3::new(-0.60, 0.45, 0.55),
            haze: 1.0 / 6000.0,
            tree: [0.7, 1.2],
            paths: 55.0,
            routes: vec![
                LandRoute {
                    rough: 0.45,
                    ..road(360.0, 2.4, 0.11, &[[0.02, 0.62], [0.98, 0.42]])
                },
                LandRoute {
                    rough: 1.0,
                    ..road(360.0, 1.7, 0.20, &[[0.62, 0.02], [0.72, 0.52]])
                },
                trail(360.0, &[[0.10, 0.15], [0.45, 0.45], [0.90, 0.85]]),
            ],
        },
        "crag" => Scene {
            extent: 260.0,
            carve: CarveConfig {
                bedrock: BedrockConfig {
                    seed: 77,
                    formation_m: 13.0,
                    dip_deg: 6.0,
                    hard_angle_deg: 70.0,
                    soft_angle_deg: 31.0,
                    ..Default::default()
                },
                channel_area_m2: 4_500.0,
                headward_reach_m: 1_500.0,
                outlet_drop_m: 75.0,
                soil_m: 1.2,
                ..base
            },
            ground: GroundConfig {
                look: GroundLook::RedCanyon,
                plants: 0.8,
                ..Default::default()
            },
            old: ColorizePreset::AridDesert,
            views: [
                ([0.36, 0.30], [0.52, 0.50], 14.0, -10.0),
                ([0.06, 0.06], [0.5, 0.5], 90.0, -10.0),
                ([0.42, 0.42], [0.56, 0.56], 4.0, 0.0),
            ],
            fov: 50.0,
            sun: Vec3::new(-0.60, 0.45, 0.55),
            haze: 1.0 / 6000.0,
            tree: [0.7, 1.2],
            paths: 45.0,
            routes: Vec::new(),
        },
        // The starting point of every map: `map-` and a place, such as `map-highland`.
        _ => {
            let map = map_config(name);
            Scene {
                extent: map.size_m,
                carve: map.carve(),
                ground: map.look(),
                views: [
                    ([0.12, 0.14], [0.54, 0.54], 120.0, -120.0),
                    ([0.06, 0.06], [0.5, 0.5], 260.0, -60.0),
                    ([0.42, 0.42], [0.56, 0.56], 4.0, 0.0),
                ],
                tree: match map.place {
                    MapPlace::Alpine => [2.3, 11.0],
                    _ => [0.9, 1.8],
                },
                ..scene("highland")
            }
        }
    }
}

/// `map-canyon`, or `map-canyon-7` for seed 7.
fn map_config(name: &str) -> MapConfig {
    let mut parts = name.split('-').skip(1);
    let place = match parts.next() {
        Some("highland") => MapPlace::Highland,
        Some("canyon") => MapPlace::Canyon,
        Some("badlands") => MapPlace::Badlands,
        Some("alpine") => MapPlace::Alpine,
        _ => panic!("unknown scene {name}"),
    };
    MapConfig {
        seed: parts.next().map_or(1, |s| s.parse().expect("seed")),
        ..MapConfig::new(place)
    }
}

fn starting_ground(
    name: &str,
    tier: ResolutionTier,
    extent: f32,
) -> (TerrainGraph, foreplay_terrain::NodeId) {
    let mut graph = TerrainGraph::new(Vec2::ZERO, extent, tier);
    if name.starts_with("map-") {
        let (noise, mountain) = map_config(name).starting_ground();
        let noise = graph.add_node(TerrainNodeKind::NoiseFbm(noise));
        let Some(mountain) = mountain else {
            return (graph, noise);
        };
        let peak = graph.add_node(TerrainNodeKind::Mountain(mountain));
        graph.connect(noise, peak, 0).unwrap();
        return (graph, peak);
    }
    let (seed, period, amplitude, base_height_m, octaves) = match name {
        "canyon" => (12, 1900.0, 150.0, 420.0, 6),
        "alpine" => (21, 900.0, 170.0, 260.0, 7),
        "badlands" => (33, 420.0, 26.0, 120.0, 6),
        "crag" => (52, 210.0, 24.0, 160.0, 6),
        "trail" => (64, 260.0, 34.0, 120.0, 6),
        _ => (58, 1500.0, 230.0, 330.0, 6),
    };
    let noise = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig {
        noise: NoiseConfig {
            seed,
            basis: NoiseBasis::Gradient,
            mode: NoiseMode::Fbm,
            frequency: 1.0 / period,
            octaves,
            amplitude,
            ..Default::default()
        },
        base_height_m,
    }));
    if name != "alpine" {
        return (graph, noise);
    }
    let mountain = graph.add_node(TerrainNodeKind::Mountain(MountainConfig {
        mode: MountainMode::Imposing,
        seed: 404,
        center: Vec2::splat(extent * 0.54),
        radius_m: extent * 0.46,
        peak_height_m: 820.0,
        ..Default::default()
    }));
    graph.connect(noise, mountain, 0).unwrap();
    (graph, mountain)
}

struct Land {
    height: HeightField,
    albedo: Vec<Vec3>,
    rock: MaskField,
    trees: MaskField,
    openness: MaskField,
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Land {
    fn colour(&self, g: Vec2) -> Vec3 {
        let (w, h) = (self.height.width as usize, self.height.height as usize);
        let x = g.x.clamp(0.0, (w - 1) as f32);
        let z = g.y.clamp(0.0, (h - 1) as f32);
        let (ix, iz) = ((x as usize).min(w - 2), (z as usize).min(h - 2));
        let (tx, tz) = (x - ix as f32, z - iz as f32);
        let at = |x: usize, z: usize| self.albedo[z * w + x];
        at(ix, iz)
            .lerp(at(ix + 1, iz), tx)
            .lerp(at(ix, iz + 1).lerp(at(ix + 1, iz + 1), tx), tz)
    }

    fn mask(&self, mask: &MaskField, g: Vec2) -> f32 {
        mask.sample_bilinear_uv(
            g.x / (self.height.width - 1) as f32,
            g.y / (self.height.height - 1) as f32,
        )
    }

    /// Grid position. Past its edges the map is mirrored, so the horizon has
    /// land on it instead of the end of the tile.
    fn grid(&self, x: f32, z: f32) -> Vec2 {
        let e = self.height.world_extent();
        let fold = |v: f32, e: f32| e - (v.rem_euclid(2.0 * e) - e).abs();
        self.height
            .world_to_grid(Vec2::new(fold(x, e.x), fold(z, e.y)))
    }

    fn ground(&self, p: Vec3) -> f32 {
        let g = self.grid(p.x, p.z);
        self.height.sample_bilinear_grid(g.x, g.y)
    }

    /// Sunlight reaching a point, `0..=1`, with a soft edge.
    fn sunlight(&self, from: Vec3, sun: Vec3, top: f32) -> f32 {
        let mut light = 1.0_f32;
        let mut t = self.height.cell_size * 1.5;
        while light > 0.01 {
            let p = from + sun * t;
            if p.y > top {
                break;
            }
            let gap = p.y - self.ground(p);
            light = light.min(0.5 + gap / (t * 0.02 + 0.3) * 0.5);
            t += (gap * 0.5).max(self.height.cell_size * 0.8);
        }
        smooth(0.0, 1.0, light.clamp(0.0, 1.0))
    }
}

const TREE_CELL: f32 = 7.0;

struct Tree {
    foot: Vec3,
    radius: f32,
    height: f32,
    tint: f32,
}

fn tree_in(land: &Land, cell: (i32, i32), size: [f32; 2], conifer: bool) -> Option<Tree> {
    let r = |k: i32| hash2_unit(cell.0 * 5 + k, cell.1, 991);
    let radius = size[0] * (0.6 + 0.8 * r(2));
    let room = (TREE_CELL * 0.5 - radius).max(0.0);
    let at = Vec2::new(
        (cell.0 as f32 + 0.5) * TREE_CELL + (r(0) * 2.0 - 1.0) * room,
        (cell.1 as f32 + 0.5) * TREE_CELL + (r(1) * 2.0 - 1.0) * room,
    );
    let g = land.grid(at.x, at.y);
    let cover = land.mask(&land.trees, g);
    if r(3) >= cover * if conifer { 1.25 } else { 0.75 } {
        return None;
    }
    let foot = land.height.sample_bilinear_grid(g.x, g.y);
    Some(Tree {
        foot: Vec3::new(at.x, foot - 0.3, at.y),
        radius,
        height: size[1] * (0.6 + 0.8 * r(2)),
        tint: r(4),
    })
}

/// Nearest hit with a cone (conifer) or a low dome (shrub).
fn hit_tree(tree: &Tree, origin: Vec3, ray: Vec3, conifer: bool) -> Option<(f32, Vec3)> {
    let o = origin - tree.foot;
    if conifer {
        let k = tree.radius / tree.height;
        let y = tree.height - o.y;
        let a = ray.x * ray.x + ray.z * ray.z - k * k * ray.y * ray.y;
        let b = o.x * ray.x + o.z * ray.z + k * k * y * ray.y;
        let c = o.x * o.x + o.z * o.z - k * k * y * y;
        let d = b * b - a * c;
        if d < 0.0 || a.abs() < 1e-9 {
            return None;
        }
        let t = [(-b - d.sqrt()) / a, (-b + d.sqrt()) / a]
            .into_iter()
            .filter(|&t| t > 0.0 && (0.0..tree.height).contains(&(o.y + ray.y * t)))
            .fold(f32::INFINITY, f32::min);
        let p = o + ray * t;
        t.is_finite()
            .then(|| (t, Vec3::new(p.x, k * (tree.height - p.y), p.z).normalize()))
    } else {
        let s = Vec3::new(1.0 / tree.radius, 1.0 / tree.height, 1.0 / tree.radius);
        let (o, r) = (o * s, ray * s);
        let (a, b, c) = (r.dot(r), o.dot(r), o.dot(o) - 1.0);
        let d = b * b - a * c;
        let t = (-b - d.max(0.0).sqrt()) / a;
        (d > 0.0 && t > 0.0).then(|| (t, ((o + r * t) * s).normalize()))
    }
}

fn sky(ray: Vec3, sun: Vec3) -> Vec3 {
    let up = ray.y.max(0.0);
    let base = Vec3::new(0.62, 0.72, 0.84).lerp(Vec3::new(0.13, 0.28, 0.60), up.powf(0.55));
    let glow = ray.dot(sun).max(0.0);
    // Thin high cloud, only where the ray looks up.
    let p = Vec2::new(ray.x, ray.z) / (up + 0.12);
    let cloud = fbm_2d(
        p * Vec2::new(1.0, 2.2),
        &NoiseConfig {
            seed: 8,
            frequency: 0.9,
            octaves: 6,
            amplitude: 1.0,
            ..Default::default()
        },
    );
    let cloud = smooth(0.02, 0.55, cloud) * smooth(0.02, 0.2, up) * 0.55;
    base.lerp(Vec3::new(0.95, 0.94, 0.93), cloud)
        + Vec3::new(1.0, 0.75, 0.45) * (0.35 * glow.powi(8) + 0.25 * glow.powi(64))
}

/// Smooth 3D value noise, zero centred.
fn solid(p: Vec3, seed: u32) -> f32 {
    let f = p.floor();
    let t = p - f;
    let t = t * t * (3.0 - 2.0 * t);
    let (x, y, z) = (f.x as i32, f.y as i32, f.z as i32);
    let at = |dx, dy, dz| {
        hash2_unit(
            x + dx,
            z + dz,
            seed ^ ((y + dy) as u32).wrapping_mul(0x9E37_79B1),
        )
    };
    let edge = |dy, dz| at(0, dy, dz) + (at(1, dy, dz) - at(0, dy, dz)) * t.x;
    let face = |dz| edge(0, dz) + (edge(1, dz) - edge(0, dz)) * t.y;
    (face(0) + (face(1) - face(0)) * t.z) * 2.0 - 1.0
}

fn bumps(p: Vec3, scale: f32, seed: u32) -> Vec3 {
    // Turned off the axes so the lattice never shows on level ground.
    let q = Vec3::new(
        0.61 * p.x + 0.35 * p.y - 0.71 * p.z,
        0.21 * p.x + 0.80 * p.y + 0.57 * p.z,
        0.76 * p.x - 0.49 * p.y + 0.42 * p.z,
    ) / scale;
    Vec3::new(
        solid(q, seed),
        solid(q + 31.4, seed + 1),
        solid(q - 17.9, seed + 2),
    )
}

struct Shot<'a> {
    land: &'a Land,
    scene: &'a Scene,
    sun: Vec3,
    top: f32,
    conifer: bool,
    pixel: f32,
}

impl Shot<'_> {
    fn trace(&self, origin: Vec3, ray: Vec3) -> Vec3 {
        let land = self.land;
        let canopy = self.scene.tree[1] * 1.5;
        let mut t = 0.5_f32;
        let mut last = t;
        let mut hit = None;
        let far = self.scene.extent * 6.0;
        let mut tested = (i32::MIN, i32::MIN);
        while t < far {
            let p = origin + ray * t;
            if p.y > self.top + canopy && ray.y >= 0.0 {
                break;
            }
            let gap = p.y - land.ground(p);
            if gap <= 0.0 {
                let (mut a, mut b) = (last, t);
                for _ in 0..12 {
                    let m = 0.5 * (a + b);
                    let q = origin + ray * m;
                    if q.y > land.ground(q) { a = m } else { b = m }
                }
                hit = Some((b, None));
                break;
            }
            let fine = (t * self.pixel).max(land.height.cell_size * 0.35);
            let mut step = (gap * 0.4).max(fine);
            if gap < canopy {
                let cell = (
                    libm::floorf(p.x / TREE_CELL) as i32,
                    libm::floorf(p.z / TREE_CELL) as i32,
                );
                if cell != tested {
                    tested = cell;
                    if let Some(tree) = tree_in(land, cell, self.scene.tree, self.conifer)
                        && let Some((d, n)) = hit_tree(&tree, origin, ray, self.conifer)
                    {
                        // Ground may still be in front of the tree.
                        let q = origin + ray * d;
                        if q.y > land.ground(q) - 0.3 {
                            hit = Some((d, Some((n, tree.tint))));
                            break;
                        }
                    }
                }
                step = step.min((TREE_CELL * 0.45).max(t * self.pixel * 1.5));
            }
            last = t;
            t += step;
        }
        let Some((t, tree)) = hit else {
            return sky(ray, self.sun);
        };
        let p = origin + ray * t;
        let g = land.grid(p.x, p.z);
        let open = land.mask(&land.openness, g);
        let (albedo, normal, open) = if let Some((n, tint)) = tree {
            let base = if self.conifer {
                Vec3::new(0.020, 0.040, 0.018).lerp(Vec3::new(0.040, 0.058, 0.022), tint)
            } else {
                Vec3::new(0.026, 0.044, 0.014).lerp(Vec3::new(0.052, 0.070, 0.024), tint)
            };
            let rough = (n + bumps(p, 0.45, 5) * 0.8).normalize();
            (base * (0.8 + 0.5 * n.y), rough, open * (0.55 + 0.45 * n.y))
        } else {
            let e = 0.75;
            let cell = land.height.cell_size;
            let at = |x: f32, z: f32| {
                let g = land.grid(p.x + x * cell, p.z + z * cell);
                land.height.sample_bicubic_grid(g.x, g.y)
            };
            let run = 2.0 * e * cell;
            let n = Vec3::new(at(-e, 0.0) - at(e, 0.0), run, at(0.0, -e) - at(0.0, e)).normalize();
            let rock = land.mask(&land.rock, g);
            let mut colour = land.colour(g);
            // Relief below the grid, faded out where a pixel cannot hold it.
            let mut bump = Vec3::ZERO;
            // Bare rock breaks along its beds, so its grain is wider than tall.
            let grain = |size, seed| {
                let broken = bumps(p, size, seed);
                broken.lerp(bumps(p * Vec3::new(1.0, 3.5, 1.0), size, seed), rock)
            };
            for (k, size) in [3.2_f32, 1.1, 0.35, 0.12, 0.04].into_iter().enumerate() {
                let fade = 1.0 - smooth(0.25, 0.7, t * self.pixel / size);
                if fade > 0.0 {
                    let b = grain(size, 40 + k as u32 * 7);
                    bump += b * fade * (0.20 + 0.16 * rock);
                    // Tufts and stones close up are darker between than on top.
                    let depth = if size < 0.2 { 0.38 } else { 0.16 };
                    colour *= 1.0 + depth * fade * b.y;
                }
            }
            (colour, (n + bump).normalize(), open)
        };
        let facing = normal.dot(self.sun).max(0.0);
        let light = if facing > 0.0 {
            land.sunlight(p + Vec3::Y * 0.3, self.sun, self.top) * facing
        } else {
            0.0
        };
        let dome = Vec3::new(0.24, 0.33, 0.50) * (0.55 + 0.45 * normal.y) * open * open.sqrt();
        // Sunlit ground lights the shaded wall across from it.
        let bounce = Vec3::new(0.26, 0.19, 0.13) * (1.0 - 0.6 * normal.y) * open;
        let lit = albedo * (Vec3::new(3.3, 2.85, 2.25) * light + dome * 1.5 + bounce);
        let clear = (-t * self.scene.haze).exp();
        let mist = Vec3::new(0.52, 0.62, 0.75)
            + Vec3::new(0.45, 0.30, 0.15) * ray.dot(self.sun).max(0.0).powi(6);
        lit * clear + mist * (1.0 - clear)
    }
}

fn film(c: Vec3) -> [u8; 3] {
    let c = c * 0.62;
    let c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);
    [c.x, c.y, c.z].map(|v| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let name = args.first().map_or("canyon", String::as_str);
    let mode = args.get(1).map_or("new", String::as_str);
    let out = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "terrainshot.png".into());
    let grid: u32 = args.get(3).map_or(1024, |v| v.parse().expect("grid"));
    let width: u32 = args.get(4).map_or(960, |v| v.parse().expect("width"));
    let scene = scene(name);
    let tier = match grid {
        256 => ResolutionTier::Res256,
        512 => ResolutionTier::Res512,
        1024 => ResolutionTier::Res1K,
        // The starting ground is smooth, so a finer grid can be read from it.
        2048 | 4096 => ResolutionTier::Res2K,
        _ => panic!("grid is 256, 512, 1024, 2048 or 4096"),
    };
    let (mut graph, start) = starting_ground(name, tier, scene.extent);
    let backend = CpuParallelBackend::default();
    let mut cache = GraphCache::new();
    let ground = graph
        .evaluate_node(start, &mut cache, &backend)
        .unwrap()
        .output
        .resample_to(grid)
        .unwrap();
    let clock = Instant::now();
    let land = if mode == "roads" || mode == "worn" {
        let config = RouteCarveConfig {
            carve: scene.carve,
            routes: scene.routes.clone(),
            paths: Some(PathNetwork {
                spacing_m: scene.paths,
                width: if scene.extent > 2000.0 { 1.8 } else { 1.2 },
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut formed = if name.starts_with("map-") {
            let map = map_config(name);
            map.grow_on(&ground.heightfield).unwrap().land
        } else {
            carve_with_routes(&ground.heightfield, &config).unwrap()
        };
        println!("carve with routes {:?}", clock.elapsed());
        for route in &formed.routes {
            let most = |f: fn(&foreplay_terrain::landform::RouteStation) -> f32| {
                route.stations.iter().map(f).fold(f32::MIN, f32::max)
            };
            println!(
                "route {:.0} m, grade {:.2}, cut {:.1} m, fill {:.1} m, ditch {:.0} m2, crossings {} of which streams {}, bridge {} m",
                route.length_m,
                most(|s| s.grade.abs()),
                most(|s| s.cut_m),
                most(|s| -s.cut_m),
                most(|s| s.ditch_m2[0].max(s.ditch_m2[1])),
                route.crossings.len(),
                route.crossings.iter().filter(|c| c.stream).count(),
                route.stations.iter().filter(|s| s.bridge).count(),
            );
            let every = (route.stations.len() / 10).max(1);
            let along: Vec<String> = route
                .stations
                .iter()
                .step_by(every)
                .map(|s| s.center / scene.extent)
                .map(|p| format!("{:.3},{:.3}", p.x, p.z))
                .collect();
            println!("route passes {}", along.join(" "));
            for jump in &route.jumps {
                let middle = route.stations[jump.lip_m as usize].center / scene.extent;
                println!("route jump at {:.3},{:.3}: {jump:?}", middle.x, middle.z);
            }
        }
        for path in &formed.paths {
            if path.length_m > 25.0 {
                let at = |share: f32| {
                    let n = (path.stations.len() - 1) as f32 * share;
                    let p = path.stations[n as usize].center / scene.extent;
                    format!("{:.3},{:.3}", p.x, p.z)
                };
                println!(
                    "path {:?} {:.0} m, {} jumps, {} ledges: {} {} {}",
                    path.kind,
                    path.length_m,
                    path.jumps.len(),
                    path.ledges.len(),
                    at(0.0),
                    at(0.5),
                    at(1.0)
                );
            }
        }
        if mode == "worn" {
            let mut soft = formed.land.hardness.clone();
            for z in 0..grid {
                for x in 0..grid {
                    soft.set_f32(x, z, 1.0 - soft.get_f32(x, z));
                }
            }
            let change = formed.erosion_change().unwrap();
            let worn = erode_layered(
                &formed.land.height,
                &LayeredErosionConfig {
                    strata_hardness: 0.0,
                    ..LayeredErosionConfig::preset(ErosionPreset::Alpine)
                },
                &ErosionMasks {
                    erodability: Some(&soft),
                    change: Some(&change),
                    ..Default::default()
                },
            )
            .unwrap();
            formed.land.height = worn.height;
            println!("worn {:?}", clock.elapsed());
        }
        let paint = paint_ground(&formed.land.height, (&formed).into(), &scene.ground).unwrap();
        Land {
            albedo: paint.albedo,
            rock: paint.rock,
            trees: paint.trees,
            openness: paint.openness,
            height: formed.land.height,
        }
    } else if mode == "new" {
        let carved = carve_bedrock(&ground.heightfield, &scene.carve).unwrap();
        println!("carve {:?}", clock.elapsed());
        let paint = paint_ground(&carved.height, (&carved).into(), &scene.ground).unwrap();
        println!("paint {:?}", clock.elapsed());
        Land {
            albedo: paint.albedo,
            rock: paint.rock,
            trees: paint.trees,
            openness: paint.openness,
            height: carved.height,
        }
    } else {
        let mut last = start;
        for kind in [
            TerrainNodeKind::HydraulicErosion(HydraulicErosionConfig::default()),
            TerrainNodeKind::ThermalErosion(ThermalErosionConfig::default()),
            TerrainNodeKind::Cliff27D(Cliff27DConfig::default()),
        ] {
            let node = graph.add_node(kind);
            graph.connect(last, node, 0).unwrap();
            last = node;
        }
        let output = graph
            .evaluate_node(last, &mut cache, &backend)
            .unwrap()
            .output;
        let height = output.heightfield.clone();
        let masks = compute_analytical_masks(&height, scene.sun.normalize());
        let paint = apply_colorize(&height, &masks, None, scene.old);
        let _ = ColorizeConfig::default();
        println!("old nodes {:?}", clock.elapsed());
        let linear = |v: u8| (f32::from(v) / 255.0).powf(2.2);
        let is = |id: u8| {
            let data = paint
                .material_id
                .iter()
                .map(|&m| f32::from(u8::from(m == id)))
                .collect();
            MaskField::from_f32("m", grid, grid, data).unwrap()
        };
        let mut trees = is(foreplay_terrain::colorize::MAT_VEGETATION);
        for z in 0..grid {
            for x in 0..grid {
                trees.set_f32(x, z, trees.get_f32(x, z) * 0.35);
            }
        }
        Land {
            albedo: paint
                .albedo_rgba8
                .iter()
                .map(|c| Vec3::new(linear(c[0]), linear(c[1]), linear(c[2])))
                .collect(),
            rock: is(foreplay_terrain::colorize::MAT_ROCK_CLIFF),
            trees,
            openness: openness_mask(&height, 160.0).unwrap(),
            height,
        }
    };
    let (low, top) = land.height.min_max();
    println!(
        "height {low:.0}..{top:.0} m, cell {:.2} m",
        land.height.cell_size
    );

    // A view is a number, or `x,z,to_x,to_z,height,target_offset`.
    let view = args.get(5).map_or("0", String::as_str);
    let own: Vec<f32> = view.split(',').map(|v| v.parse().expect("view")).collect();
    let (from, to, above, offset) = match own[..] {
        [x, z, to_x, to_z, above, offset] => ([x, z], [to_x, to_z], above, offset),
        _ => scene.views[own[0] as usize],
    };
    // Both pictures use the camera placed over the starting ground.
    let place = |at: [f32; 2]| {
        let p = Vec2::from_array(at) * scene.extent;
        Vec3::new(p.x, ground.heightfield.sample_bilinear(p), p.y)
    };
    let eye = place(from) + Vec3::Y * above;
    let forward = (place(to) + Vec3::Y * offset - eye).normalize();
    let right = forward.cross(Vec3::Y).normalize();
    let up = right.cross(forward);
    let height = width * 9 / 16;
    let lens = libm::tanf(scene.fov.to_radians() * 0.5);
    let shot = Shot {
        land: &land,
        scene: &scene,
        sun: scene.sun.normalize(),
        top,
        conifer: name.contains("alpine"),
        pixel: 2.0 * lens / width as f32,
    };
    let mut pixels = vec![[0_u8; 3]; (width * height) as usize];
    let next = std::sync::atomic::AtomicUsize::new(0);
    let rows: Vec<_> = pixels
        .chunks_mut(width as usize)
        .map(std::sync::Mutex::new)
        .collect();
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
            scope.spawn(|| {
                loop {
                    let y = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(row) = rows.get(y) else { break };
                    let mut row = row.lock().unwrap();
                    for (x, pixel) in row.iter_mut().enumerate() {
                        let mut sum = Vec3::ZERO;
                        for (dx, dy) in [
                            (0.125, 0.375),
                            (0.625, 0.125),
                            (0.375, 0.875),
                            (0.875, 0.625),
                        ] {
                            let u = ((x as f32 + dx) / width as f32 * 2.0 - 1.0) * lens;
                            let v =
                                (1.0 - (y as f32 + dy) / height as f32 * 2.0) * lens * 9.0 / 16.0;
                            let ray = (forward + right * u + up * v).normalize();
                            // Clamp so one bright sample cannot leave a hard edge.
                            sum += shot.trace(eye, ray).min(Vec3::splat(3.0));
                        }
                        *pixel = film(sum * 0.25);
                    }
                }
            });
        }
    });
    drop(rows);
    image::RgbImage::from_raw(width, height, pixels.concat())
        .unwrap()
        .save(&out)
        .unwrap();
    println!("{out} {:?}", clock.elapsed());
}
