// SPDX-License-Identifier: MPL-2.0
//! Terrain-conforming salt-tolerant plants for the native courses. The layer
//! fills the gap between the short grass cards and the existing tall groves.
//! Mirrors the settings roles of UPCGSurfaceSamplerSettings, UPCGDensityFilterSettings
//! and UPCGMeshSelectorWeighted in Electric Dreams. See docs/ports/electric-dreams-env/biome.md.
//! Own geometry, on the same two-sided foliage and litter materials as grove.
use bevy_math::{Vec2, Vec3, vec3};
use foreplay_core::biome_patch::{PatchConfig, PatchPlant, PatchSite, PatchSpecies};
use foreplay_player::showcase::{Game, terrain};
use std::f32::consts::TAU;

const LEAF: u32 = 1 << 24;
const BARK: u32 = 2 << 24;
const PETAL: u32 = 4 << 24;
const GOLDEN: f32 = 2.3999631;
type Face<'a> = dyn FnMut([Vec3; 3], u32) + 'a;

fn edge(game: Game, x: f32, z: f32) -> f32 {
    let strip = |min: f32, max: f32| (x.abs() - min).min(max - x.abs());
    match game {
        Game::Hyper => {
            let open = foreplay_player::showcase::terrain::village_clearance(x, z) - 0.74;
            if foreplay_player::showcase::village::blocked(bevy_math::Vec3::new(x, 0., z), 1.1) {
                -1.
            } else {
                open
            }
        }
        Game::Adventure => strip(3.2, 8.35),
        Game::Skating => strip(6.15, 7.42).min(((x - 9.4).hypot(z + 31.)) - 2.65),
        Game::Driving => strip(12.9, 16.2),
        Game::Flying => {
            // Open approaches, including the corners of both runway margins.
            let depart = (x.abs() - 11.).max(-77. - z);
            let arrive = ((x - 12.).abs() - 15.).max(z + 375.);
            let lane = (x - 5.).abs() - 8.;
            depart.min(arrive).min(lane)
        }
    }
}

/// Curvature is estimated on two scales, relative to local relief. A planar
/// hillside has zero basin score even when it is well below the island crest.
/// Treat a sharp edge down to sea level as an outlet, not a catchment.
fn basin(center: f32, ring: [f32; 4], radius: f32) -> f32 {
    let offsets = ring.map(|h| (h - center).clamp(-radius * 0.36, radius * 0.36));
    let mean = offsets.iter().sum::<f32>() * 0.25;
    (mean / (radius * 0.052)).clamp(-1., 1.)
}

fn humidity(game: Game, p: Vec3, normal: Vec3, spacing: f32) -> f32 {
    let sample = |r: f32| {
        basin(
            p.y,
            [
                terrain::offset(game, p.x - r, p.z),
                terrain::offset(game, p.x + r, p.z),
                terrain::offset(game, p.x, p.z - r),
                terrain::offset(game, p.x, p.z + r),
            ],
            r,
        )
    };
    let r = spacing.clamp(0.8, 2.5);
    let relief = 0.62 * sample(r) + 0.38 * sample(r * 2.4);
    let downhill = vec3(normal.x, 0., normal.z);
    let grade = downhill.length();
    let aspect = downhill.dot(vec3(0.8, 0., 0.6));
    (0.56 + 0.46 * relief + 0.44 * aspect - 0.56 * grade).clamp(0., 1.)
}

fn scatter(game: Game) -> Vec<PatchPlant> {
    let (x0, x1, z0, z1, size, spacing, limit) = match game {
        Game::Hyper => (-31., 31., -50., 22., 0.54, 1.8, 465),
        Game::Adventure => (-8.4, 8.4, -17.3, 12., 0.30, 0.78, 235),
        Game::Driving => (-16.2, 16.2, -151., 17., 0.54, 1.13, 350),
        Game::Skating => (-7.5, 7.5, -54., 4., 0.22, 0.62, 135),
        Game::Flying => (-41., 51., -514., 15., 1.34, 5.35, 360),
    };
    let settings = PatchConfig {
        min: Vec2::new(x0, z0),
        max: Vec2::new(x1, z1),
        spacing,
        wavelength: spacing * 5.2,
        min_normal_y: 0.76,
        seed: 0x51a7_8643,
        root_limit: limit,
        children_per_root: 3,
    };
    let species = |assembly, radius: f32, weight, preferred_density| PatchSpecies {
        assembly,
        radius: radius * size,
        weight,
        preferred_density,
    };
    let canopy = [
        species("bay", 1., 1., 0.72),
        species("yucca", 0.79, 1.35, 0.32),
        species(
            "juniper",
            1.05,
            if game == Game::Flying { 1.6 } else { 0.42 },
            0.92,
        ),
    ];
    let small = [
        species("sea-thrift", 0.4, 0.9, 0.68),
        species("sedge", 0.5, 1.3, 0.35),
    ];
    let mut plants = settings
        .scatter(&canopy, &small, |x, z| {
            let clearance = edge(game, x, z);
            if clearance <= 0. {
                return None;
            }
            let height = terrain::offset(game, x, z);
            if height < -1.03 {
                return None;
            }
            let n = terrain::normal(game, x, z);
            let wet = humidity(game, vec3(x, height, z), n, spacing);
            let slope_mask = ((n.y - settings.min_normal_y) * 9.).clamp(0., 1.);
            Some(PatchSite {
                height,
                normal: n,
                clearance,
                suitability: (0.68 + 0.46 * wet).min(1.) * slope_mask,
            })
        })
        .expect("valid bounded showcase terrain");
    // A second selector changes the growth habit within already pruned
    // footprints. Never grow a child beyond its reserved radius.
    for plant in &mut plants {
        let placement = &mut plant.placement;
        let p = &mut placement.point;
        let wet = humidity(game, p.position, placement.surface_normal, spacing);
        let draw = ((p.seed >> 20) & 0xffff) as f32 / 65536.;
        let form = if plant.parent.is_some() && wet > 0.48 && draw < ((wet - 0.48) * 2.4).min(0.86)
        {
            Some("fern")
        } else if plant.parent.is_none() && wet < 0.32 && draw < 0.76 {
            Some("yucca")
        } else if plant.parent.is_none() && wet > 0.68 && draw < 0.66 {
            Some("bay")
        } else {
            None
        };
        if let Some(id) = form {
            placement.assembly_id = id.into();
            p.biome_tag = id.into();
        }
    }
    plants
}

fn radial(a: f32) -> Vec3 {
    let (s, c) = a.sin_cos();
    vec3(c, 0., s)
}
fn card(f: &mut Face, p: Vec3, axis: Vec3, side: Vec3, tint: u32, tag: u32) {
    let color = tint | (tag << 24);
    f([p - side, p + side, p + axis + side], color);
    f(
        [p - side, p + axis + side, p + axis - side],
        color + (1 << 24),
    );
}

fn paint(plant: &PatchPlant, f: &mut Face) {
    let point = &plant.placement.point;
    let r = point.bounds_radius;
    let p = point.position - Vec3::Y * (r * 0.09);
    let up = Vec3::Y
        .lerp(plant.placement.surface_normal, 0.26)
        .normalize()
        * r;
    let a = point.rotation_yaw;
    let lush = point.density > 0.67;
    let phase = ((point.seed >> 48) as f32) / 65536.;
    let leaf = if lush { 0x577346 } else { 0x869846 };
    let wind = vec3(0.8, 0., 0.6) * r * (0.045 + 0.085 * phase + 0.15 * point.steepness);
    let up = up + wind;
    match plant.placement.assembly_id.as_str() {
        "juniper" | "bay" => {
            let needle = plant.placement.assembly_id == "juniper";
            let h = if needle {
                2.6 + phase * 0.74
            } else {
                1.08 + phase * 0.43
            };
            let tip = p + up * h;
            for i in 0..5 {
                let pos = |k: usize| p + radial(a + TAU * k as f32 / 5.) * (r * 0.104);
                f([pos(i), pos(i + 1), tip], BARK | 0x725240);
            }
            for i in 0..20 {
                let t = i as f32 / 20.;
                let d = radial(a + GOLDEN * i as f32);
                let root = p.lerp(tip, 0.1 + 0.7 * t);
                let length = if needle {
                    0.8 - 0.58 * t
                } else {
                    0.73 - 0.21 * t
                };
                let axis = d * (r * length) + up * (h * (0.14 + 0.12 * t));
                let color = match (needle, i) {
                    (true, 0..=8) => 0x36574b,
                    (true, _) => 0x628260,
                    (_, 0..=6) => 0x456544,
                    (_, 7..=15) => leaf,
                    _ => 0xa5ae59,
                };
                card(
                    f,
                    root,
                    axis,
                    d.cross(up) * (0.32 - 0.13 * t),
                    color,
                    if needle { 18 } else { 16 },
                );
            }
        }
        "yucca" => {
            for i in 0..11 {
                let t = i as f32 / 11.;
                let d = radial(a + i as f32 * GOLDEN);
                let side = d.cross(up) * 0.123;
                let knee = p + d * (r * (0.46 - 0.35 * t)) + up * (0.53 + 0.31 * t);
                let tip = p + d * (r * (0.94 - 0.84 * t)) + up * (0.33 + 1.12 * t);
                let vein = knee + up * 0.072;
                for (l, c) in [
                    (knee + side, 0x658771),
                    (knee - side, if lush { 0x81a067 } else { 0xa9b96e }),
                ] {
                    f([p, l, vein], LEAF | c);
                    f([vein, l, tip], LEAF | c);
                }
            }
        }
        "fern" => {
            // Six folded fronds with a shaded underside and alternating
            // leaflets. Root and leaf tip heights follow the local tangent.
            let n = plant.placement.surface_normal;
            for j in 0..6 {
                let d = radial(a + j as f32 * GOLDEN);
                let tangent = (d - n * d.dot(n)).normalize();
                let side = tangent.cross(n);
                let t = j as f32 / 5.;
                let reach = r * (0.87 - 0.36 * t);
                let h = up * (0.7 + 0.71 * t + 0.14 * phase);
                let arch = p + tangent * (reach * 0.56) + h;
                let tip = p + tangent * reach + h * (0.38 + 0.38 * t);
                for sign in [-1., 1.] {
                    let edge = arch + side * (r * sign * 0.108) - n * r * 0.042;
                    f([p, edge, arch], LEAF | 0x638c48);
                    f([arch, edge, tip], LEAF | 0x9bb84c);
                }
                for k in 0..4 {
                    let u = k as f32 * 0.23;
                    let spine = |a: f32| {
                        if a < 0.4 {
                            p.lerp(arch, 0.4 + 1.5 * a)
                        } else {
                            arch.lerp(tip, (a - 0.4) * 1.45)
                        }
                    };
                    let root = spine(u);
                    let wing = side * (if k % 2 == 0 { -1. } else { 1. });
                    let end = root
                        + tangent * (reach * 0.26)
                        + wing * r * (0.31 - u * 0.17)
                        + n * r * 0.08;
                    f(
                        [root, end, spine(u + 0.17)],
                        LEAF | if k % 2 == 0 { 0x50825a } else { 0x83a750 },
                    );
                }
            }
        }
        "sea-thrift" => {
            card(f, p, up * 0.94, radial(a) * (0.8 * r), leaf, 22);
            for i in 0..3 {
                let d = radial(a + GOLDEN * i as f32);
                let centre = p + d * (r * 0.58) + up * (1.47 + phase * 0.9 - i as f32 * 0.26);
                let side = d.cross(up) * 0.043;
                f([p - side, p + side, centre], LEAF | 0x71874a);
                let petal = if phase < 0.22 {
                    0xffe8a8
                } else if phase < 0.75 {
                    0xf28b96
                } else {
                    0xce89bb
                };
                for j in 0..5 {
                    let blade = radial(a + j as f32 * TAU / 5.);
                    let mid = centre + blade * (r * 0.23) + up * 0.13;
                    let width = blade.cross(up) * 0.17;
                    f([centre, mid - width, mid + width], PETAL | petal);
                }
            }
        }
        _ => {
            for i in 0..3 {
                let d = radial(a + i as f32 * GOLDEN);
                card(
                    f,
                    p,
                    up * (1.24 + phase * 0.41) + d * (r * 0.27),
                    d.cross(up) * 0.8,
                    if lush { 0x8a9e52 } else { 0xc4b265 },
                    22,
                );
            }
        }
    }
}

pub(crate) fn emit(game: Game, mut face: impl FnMut([Vec3; 3], u32)) {
    for plant in scatter(game) {
        paint(&plant, &mut face);
    }
}

#[test]
fn coastal_patches_are_grounded_and_clear_traffic() {
    for game in Game::ALL {
        let plants = scatter(game);
        let roots = plants.iter().filter(|p| p.parent.is_none()).count();
        assert!(roots > 8 && plants.len() > roots, "{game:?}: {roots}");
        for instance in &plants {
            let p = &instance.placement.point;
            let pos = p.position;
            assert_eq!(terrain::offset(game, pos.x, pos.z), pos.y);
            assert!(edge(game, pos.x, pos.z) >= p.bounds_radius);
        }
        let mut tris = 0;
        emit(game, |[a, b, c], color| {
            assert!((b - a).cross(c - a).length_squared() > 1e-17);
            assert!(matches!(color >> 24, 1 | 2 | 4 | 16..=19 | 22 | 23));
            tris += 1;
        });
        println!(
            "{game:?}: {roots} roots, {} plants, {tris} triangles",
            plants.len()
        );
        assert!(tris < 38_000);
    }
}

#[test]
fn concavity_not_altitude_drives_the_local_water_mask() {
    assert_eq!(basin(-0.7, [-0.7; 4], 1.), 0.);
    assert!(basin(0., [-0.13, 0.13, -0.12, 0.12], 1.).abs() < 1e-5);
    assert!(basin(0., [0.1; 4], 1.) > 0.99);
    assert!(basin(0., [-0.1; 4], 1.) < -0.99);
    let mut ferns = 0;
    for game in Game::ALL {
        let plants = scatter(game);
        assert_eq!(plants, scatter(game));
        for plant in plants {
            if plant.placement.assembly_id == "fern" {
                assert!(plant.parent.is_some());
                ferns += 1;
            }
        }
    }
    eprintln!("ferns {ferns}");
    assert!(ferns > 30);
}
