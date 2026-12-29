// SPDX-License-Identifier: MPL-2.0
//! Coastal trial ground, in metres. A single triangulation is shared by
//! drawing, contact heights and support normals. Design references in
//! RainGame: wetnessAt (lluvia-negra/src/engine.js) couples visible surface
//! and driving conditions; workshop (joinery.js) varies individual beveled
//! pieces deterministically. These height fields and meshes are original.

use super::Game;
use bevy_math::Vec3;
use foreplay_render::det_math::{det_cbrt, det_hypot, det_sin};
use std::sync::OnceLock;

const GRASS: u32 = 11;
const ROAD: u32 = 12;
const STONE: u32 = 13;
const PIER: u32 = 14;
const ROCK: u32 = 3;
const SEABED: f32 = -2.8;

struct Face {
    p: [Vec3; 3],
    color: u32,
    normal: Vec3,
}

struct Grid {
    x: Vec<f32>,
    z: Vec<f32>,
    // The top of each flagstone and its sloping edges share one cell.
    first: Vec<usize>,
    faces: Vec<Face>,
}

fn grid(game: Game) -> &'static Grid {
    static HARBOR: OnceLock<Grid> = OnceLock::new();
    static GARDEN: OnceLock<Grid> = OnceLock::new();
    static CAUSEWAY: OnceLock<Grid> = OnceLock::new();
    static DOCK: OnceLock<Grid> = OnceLock::new();
    static AIRFIELD: OnceLock<Grid> = OnceLock::new();
    match game {
        Game::Hyper => &HARBOR,
        Game::Adventure => &GARDEN,
        Game::Driving => &CAUSEWAY,
        Game::Skating => &DOCK,
        Game::Flying => &AIRFIELD,
    }
    .get_or_init(|| Grid::new(game))
}

/// Absolute world Y, including the road shoulder drop. Outside an island
/// the seabed is submerged below mean sea level (-1.45 m).
pub fn offset(game: Game, x: f32, z: f32) -> f32 {
    grid(game).sample(x, z).0
}

/// Upward unit face normal. Shared edges use one deterministic incident face.
pub fn normal(game: Game, x: f32, z: f32) -> Vec3 {
    grid(game).sample(x, z).1
}

/// CCW viewed from above. High byte selects the surface, low three are sRGB.
pub fn emit(game: Game, mut face: impl FnMut([Vec3; 3], u32)) {
    for f in &grid(game).faces {
        face(f.p, f.color);
    }
}

fn random(i: i32, j: i32, salt: u32) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x9e37_79b9) ^ (j as u32).wrapping_mul(0x85eb_ca6b) ^ salt;
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
    ((h ^ (h >> 16)) >> 8) as f32 * (1. / 8388608.) - 1.
}

fn ease(t: f32) -> f32 {
    let u = t.clamp(0., 1.);
    u * u * (3. - 2. * u)
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn noise(x: f32, z: f32, salt: u32) -> f32 {
    let i = x.floor() as i32;
    let j = z.floor() as i32;
    let u = ease(x - i as f32);
    let row = |k| mix(random(i, k, salt), random(i + 1, k, salt), u);
    mix(row(j), row(j + 1), ease(z - j as f32))
}

/// A single equilibrium runoff field for the road, culverts and shoulders.
/// The bake reads the very same triangle intersections as the moving wheels.
fn road_drainage() -> &'static foreplay_core::surface_water::SurfaceWater {
    use foreplay_core::surface_water::SurfaceWater;
    static WATER: OnceLock<SurfaceWater> = OnceLock::new();
    WATER.get_or_init(|| {
        SurfaceWater::bake(149, 369, bevy_math::Vec2::new(-37., -158.), 0.5, |x, z| {
            offset(Game::Driving, x, z)
        })
        .expect("finite driving surface and open drains")
    })
}

/// Point on the road in an authored drainage zone. Cabinet-like
/// boundaries are avoided by feathering the margins around pockets and
/// rivulets. The exact same function drives tire friction and the renderer.
pub fn wetness(x: f32, z: f32, center: Vec3, size: Vec3) -> f32 {
    if !x.is_finite()
        || !z.is_finite()
        || !center.is_finite()
        || !size.is_finite()
        || size.x <= 0.
        || size.z <= 0.
    {
        return 0.;
    }
    let u = 2. * (x - center.x).abs() / size.x;
    let v = 2. * (z - center.z).abs() / size.z;
    if u >= 1. || v >= 1. {
        return 0.;
    }
    let outline = det_cbrt(u.powi(3) + v.powi(3));
    let runoff = noise(x * 0.89, z * 0.44, 481);
    let ripple = noise(x * 2.47, z * 1.66, 34);
    // The centre of a spray source stays saturated. In the fringe, measured
    // drainage channels and depressions spread the film towards lower ground.
    let catchment = road_drainage().tire_wetness(x, z, 1.);
    let t = 0.70 - outline + 0.18 * runoff + 0.085 * ripple + 0.32 * (catchment - 0.215);
    let margin = ease((t + 0.19) / 0.35);
    margin.max(1. - ease((outline - 0.35) / 0.30)) * ease((1. - u.max(v)) * 5.)
}

/// X and Z bounds of all terrain faces, including the submerged fringe.
pub fn region(game: Game) -> [f32; 4] {
    let (x0, x1, z0, z1, r) = bounds(game);
    [x0 - r, z0 - r, x1 - x0 + 2. * r, z1 - z0 + 2. * r]
}

fn bounds(game: Game) -> (f32, f32, f32, f32, f32) {
    // xmin, xmax, zmin, zmax and additional shore width
    match game {
        Game::Hyper => (-32., 32., -52., 24., 9.),
        Game::Adventure => (-8.5, 8.5, -19., 13., 5.),
        Game::Driving => (-37., 37., -158., 26., 10.),
        Game::Skating => (-6., 6., -55., 5., 5.),
        Game::Flying => (-45., 55., -520., 20., 10.),
    }
}

// Signed distance in plan view, positive outside. Round the offshore corners.
fn rectangle(x: f32, z: f32, cx: f32, cz: f32, w: f32, d: f32) -> f32 {
    let a = (x - cx).abs() - w;
    let b = (z - cz).abs() - d;
    det_hypot(a.max(0.), b.max(0.)) + a.max(b).min(0.)
}

/// Signed clearance to the network of town paths. Used by vegetation exclusion,
/// ground material and player contacts. The northern climb bends around the ridge.
pub fn village_clearance(x: f32, z: f32) -> f32 {
    let trunk = rectangle(x + 1.05 * det_sin(z * 0.14), z, 0., -10., 2.25, 29.);
    let trade = rectangle(x, z + 0.49 * det_sin(x * 0.25), 4., 4., 26., 1.7);
    let farm = rectangle(x, z, 8., -17., 10., 1.5);
    let grove = rectangle(x, z, -20., 0., 1.6, 5.);
    let square = det_hypot(x + 0.7, z - 10.) - 5.3;
    let lookout = det_hypot(x + 0.2, z + 36.) - 4.3;
    trunk
        .min(trade)
        .min(farm)
        .min(grove)
        .min(square)
        .min(lookout)
}

fn paved_distance(game: Game, x: f32, z: f32) -> f32 {
    match game {
        Game::Hyper => village_clearance(x, z),
        Game::Adventure => rectangle(x, z, 0., -3., 2.5, 16.),
        Game::Driving => rectangle(x, z, 0., -66., 12., 77.),
        Game::Flying => {
            rectangle(x, z, 0., -30., 9., 42.).min(rectangle(x, z, 12., -445., 13., 65.))
        }
        Game::Skating => rectangle(x, z, 0., -25., 6., 30.),
    }
}

fn shore(game: Game, x: f32, z: f32) -> f32 {
    let (x0, x1, z0, z1, width) = bounds(game);
    let distance = rectangle(
        x,
        z,
        (x0 + x1) * 0.5,
        (z0 + z1) * 0.5,
        (x1 - x0) * 0.5,
        (z1 - z0) * 0.5,
    );
    let width = if game == Game::Skating { 3. } else { width };
    let inlet = noise(x * 0.059 + 17., z * 0.052, 245);
    let shelves = noise(x * 0.33, z * 0.33, 39);
    // Expose narrow reefs and inlets along the coast while protecting paths.
    let carve = match game {
        Game::Flying => {
            let channel = (x - 6. - 9. * det_sin(z * 0.031)).abs();
            ease(channel / 41.) * (0.50 + 0.55 * inlet + 0.21 * shelves) * 1.36
        }
        Game::Driving => ease((x.abs() - 21.) / 16.) * (0.28 + 0.47 * inlet + 0.31 * shelves),
        Game::Hyper => ease((x.abs() - 26.) / 9.) * (0.21 + 0.36 * inlet + 0.21 * shelves),
        Game::Adventure => ease((x.abs() - 7.75) / 2.) * (0.12 + 0.32 * inlet + 0.16 * shelves),
        Game::Skating => ease((x.abs() - 6.) / 1.5) * (0.13 + 0.27 * inlet + 0.27 * shelves),
    };
    let exterior = distance / (width * (0.71 + 0.12 * inlet + 0.13 * shelves));
    exterior + carve.max(0.) * ease(paved_distance(game, x, z) / 3.)
}

fn height(game: Game, x: f32, z: f32, grit: f32) -> f32 {
    let d = paved_distance(game, x, z);
    let lawn = noise(x * 0.24, z * 0.24, 94);
    let ridge = noise(x * 0.082, z * 0.082, 689);
    let h = match game {
        Game::Hyper => {
            let elevation = 3.55 * ease((-z - 6.) / 32.);
            let headland = ease((-z - 8.) / 15.) * ease((x.abs() - 6.) / 18.);
            let cliffs = (1.8 + 1.1 * ridge + 0.72 * noise(x * 0.105, z * 0.1, 692)) * headland;
            let wharf = -0.48 * ease((x - 15.) / 13.);
            let spine =
                0.163 * det_sin((z - 17.) * 0.32 + x * 0.11) + 0.065 * det_sin(x * 0.67 + z * 0.08);
            let knolls = 0.42 * lawn + 0.55 * ridge + 0.14 * grit + cliffs;
            elevation + spine + wharf + ease(d / 4.8) * knolls + 0.017 * grit
        }
        Game::Adventure => {
            let t = z - 8.;
            let path =
                0.17 * det_sin(t * 0.22) + 0.065 * det_sin(x * 0.8 + t * 0.38) + 0.007 * grit;
            path + ease(d / 2.) * (0.35 * lawn + 0.17 * ridge + 0.045 * grit - 0.045)
        }
        Game::Driving => {
            // Long grades, crossfall to the gutters and shallow wheel ruts.
            let r = x.abs().min(12.);
            let road = 0.21 * det_sin(z * 0.083) + 0.055 * det_sin(z * 0.25)
                - 0.14 * (r / 12.).powi(2)
                - 0.012 * (1. - (r - 1.).abs()).max(0.)
                + 0.006 * grit;
            road - 0.20 * ease(d / 1.9) + ease(d / 7.) * (1.1 * ridge + 0.37 * lawn + 0.075 * grit)
        }
        Game::Skating => {
            0.028 * det_sin(z * 0.27) + 0.013 * det_sin(x * 0.78 + z * 0.33)
                - 0.016 * (x / 6.).powi(2)
                + 0.0025 * grit
        }
        Game::Flying => {
            let runway =
                0.15 * det_sin(z * 0.044) + 0.035 * det_sin(z * 0.15 + x * 0.2) + 0.006 * grit;
            let valley = (x - 1. - 12. * det_sin(0.019 * z + 0.4)).abs();
            let mass = noise(x * 0.032, z * 0.026, 537);
            let rise = ease((valley - 11.) / 22.) * (1.1 + mass) * 2.7;
            // Runways retain gentle grade. Outside the flight path the
            // foothills vary in scale from rough turf up to whole ridges.
            runway + ease(d / 13.) * (0.86 + rise + 1.65 * ridge + 0.48 * lawn + 0.095 * grit)
        }
    };
    let rim = shore(game, x, z);
    let rough = h + ease(rim * 3.) * (0.35 * lawn + 0.4 * grit);
    // Ease deep inland hollows toward -1 m, retaining their gradients and
    // keeping the sea below the turf. The coastal drop follows separately.
    let depth = (-0.6 - rough).max(0.);
    let shelf = if depth > 0. {
        -0.6 - depth / (1. + depth / 0.4)
    } else {
        rough
    };
    // Submerged outer vertices remain slightly irregular too.
    mix(shelf, SEABED + 0.12 * grit, ease((rim - 0.24) / 0.76))
}

// Subdivide each interval independently so all material borders (including
// both offset runway rectangles) and the player spawn are actual grid lines.
fn axes(game: Game) -> (Vec<f32>, Vec<f32>) {
    fn axis(start: f32, spans: &[(f32, usize)]) -> Vec<f32> {
        let mut a = vec![start];
        for &(end, n) in spans {
            let begin = *a.last().unwrap();
            for i in 1..n {
                a.push(mix(begin, end, i as f32 / n as f32));
            }
            a.push(end);
        }
        a
    }
    match game {
        Game::Hyper => (
            axis(
                -41.,
                &[
                    (-32., 9),
                    (-20., 15),
                    (-8., 15),
                    (0., 10),
                    (8., 10),
                    (16., 10),
                    (27., 14),
                    (32., 6),
                    (41., 9),
                ],
            ),
            axis(
                -61.,
                &[
                    (-52., 9),
                    (-36., 20),
                    (-21., 19),
                    (-17., 5),
                    (-9., 10),
                    (-2., 9),
                    (4., 8),
                    (12., 10),
                    (17., 6),
                    (24., 9),
                    (33., 9),
                ],
            ),
        ),
        Game::Adventure => (
            axis(
                -13.5,
                &[
                    (-8.5, 9),
                    (-2.5, 10),
                    (0., 4),
                    (2.5, 4),
                    (8.5, 10),
                    (13.5, 9),
                ],
            ),
            axis(-24., &[(-19., 8), (8., 54), (13., 10), (18., 8)]),
        ),
        Game::Driving => (
            axis(
                -47.,
                &[
                    (-37., 9),
                    (-12., 15),
                    (0., 12),
                    (12., 12),
                    (37., 15),
                    (47., 9),
                ],
            ),
            axis(
                -168.,
                &[
                    (-158., 9),
                    (-143., 10),
                    (0., 120),
                    (11., 10),
                    (26., 10),
                    (36., 9),
                ],
            ),
        ),
        Game::Skating => (
            axis(-11., &[(-6., 9), (0., 8), (6., 8), (11., 9)]),
            axis(-60., &[(-55., 9), (0., 70), (5., 7), (10., 9)]),
        ),
        Game::Flying => (
            axis(
                -55.,
                &[
                    (-45., 5),
                    (-9., 15),
                    (-1., 4),
                    (0., 1),
                    (9., 5),
                    (25., 8),
                    (55., 13),
                    (65., 5),
                ],
            ),
            axis(
                -530.,
                &[
                    (-520., 5),
                    (-510., 5),
                    (-380., 65),
                    (-72., 112),
                    (0., 36),
                    (12., 6),
                    (20., 4),
                    (30., 5),
                ],
            ),
        ),
    }
}

// Jitter stays inside a fifth of each neighboring interval. Material seams
// and outer bounds have locked positions along their respective axes.
fn shifted(a: &[f32], i: usize, locked: &[f32], r: f32) -> f32 {
    let v = a[i];
    if i == 0 || i + 1 == a.len() || locked.contains(&v) {
        return v;
    }
    v + 0.16 * r * (v - a[i - 1]).min(a[i + 1] - v)
}

fn vertex(game: Game, x: &[f32], z: &[f32], i: usize, j: usize) -> Vec3 {
    let (fixed_x, fixed_z): (&[f32], &[f32]) = match game {
        Game::Hyper => (
            &[-20., -8., 0., 8., 16., 27.],
            &[-36., -21., -17., -9., -2., 4., 12., 17.],
        ),
        Game::Adventure => (&[-2.5, 0., 2.5], &[-19., 8., 13.]),
        Game::Driving => (&[-12., 0., 12.], &[-143., 0., 11.]),
        Game::Skating => (&[-6., 0., 6.], &[-55., 0., 5.]),
        Game::Flying => (&[-9., -1., 0., 9., 25.], &[-510., -380., -72., 0., 12.]),
    };
    let rand = |salt| random(i as i32, j as i32, salt);
    let x = shifted(x, i, fixed_x, rand(16));
    let z = shifted(z, j, fixed_z, rand(81));
    let spawn_z = match game {
        Game::Hyper => 17.,
        Game::Adventure => 8.,
        _ => 0.,
    };
    let y = if x == 0. && z == spawn_z {
        0.
    } else {
        height(game, x, z, rand(71))
    };
    Vec3::new(x, y, z)
}

fn material(game: Game, x: f32, z: f32) -> u32 {
    if paved_distance(game, x, z) < 0. {
        match game {
            Game::Adventure | Game::Hyper => STONE,
            Game::Driving | Game::Flying => ROAD,
            Game::Skating => PIER,
        }
    } else if shore(game, x, z) > 0.21 {
        ROCK
    } else {
        GRASS
    }
}

fn tint(id: u32, base: [f32; 3], luma: f32) -> u32 {
    base.into_iter().fold(id, |c, v| {
        (c << 8) | (v * luma).round().clamp(0., 255.) as u32
    })
}

fn pigment(id: u32, x: f32, z: f32, r: f32) -> u32 {
    let broad = noise(x * 0.15, z * 0.15, 221);
    let dapple = noise(x * 0.58, z * 0.58, 171);
    match id {
        GRASS => tint(
            id,
            [91. + 23. * broad, 138. + 11. * broad, 76. - 19. * broad],
            1. + 0.09 * dapple + 0.045 * r,
        ),
        ROCK => tint(
            id,
            [101. + 11. * broad, 102., 105. - 9. * broad],
            1. + 0.15 * dapple + 0.16 * r,
        ),
        ROAD => tint(id, [70., 77., 86.], 1. + 0.055 * broad + 0.027 * r),
        PIER => tint(id, [170., 167., 151.], 1. + 0.07 * broad + 0.025 * r),
        STONE => tint(
            id,
            [153. + 12. * r, 156., 137. - 13. * r],
            1. + 0.10 * broad + 0.075 * r,
        ),
        _ => unreachable!(),
    }
}

impl Grid {
    fn new(game: Game) -> Self {
        let (x, z) = axes(game);
        let stride = x.len();
        let cells = (stride - 1) * (z.len() - 1);
        let mut points = Vec::with_capacity(stride * z.len());
        for j in 0..z.len() {
            for i in 0..stride {
                points.push(vertex(game, &x, &z, i, j));
            }
        }
        let mut grid = Self {
            x,
            z,
            first: Vec::with_capacity(cells + 1),
            faces: Vec::with_capacity(2 * cells),
        };
        for j in 0..grid.z.len() - 1 {
            for i in 0..stride - 1 {
                let k = j * stride + i;
                let corners = [
                    points[k],
                    points[k + stride],
                    points[k + stride + 1],
                    points[k + 1],
                ];
                let c = corners.into_iter().sum::<Vec3>() * 0.25;
                let id = material(game, c.x, c.z);
                let r = random(i as i32, j as i32, 123);
                grid.first.push(grid.faces.len());
                let color = pigment(id, c.x, c.z, r);
                let flip = random(i as i32, j as i32, 47) > 0.;
                if id == STONE {
                    // Continuous chamfers rather than floating overlays.
                    // All four original edges are shared with adjacent cells.
                    let cap = corners
                        .map(|p| p.lerp(c, 0.11 + 0.025 * r) + Vec3::Y * (0.009 + 0.003 * r));
                    for a in 0..4 {
                        let b = (a + 1) % 4;
                        grid.quad(
                            [corners[a], corners[b], cap[b], cap[a]],
                            tint(STONE, [101., 109., 93.], 1. + 0.06 * r),
                            flip,
                        );
                    }
                    grid.quad(cap, color, flip);
                } else {
                    grid.quad(corners, color, flip);
                }
            }
        }
        grid.first.push(grid.faces.len());
        grid
    }

    fn quad(&mut self, mut p: [Vec3; 4], color: u32, flip: bool) {
        if flip {
            p.rotate_left(1);
        }
        for [a, b, c] in [[0, 1, 2], [0, 2, 3]] {
            let normal = (p[b] - p[a]).cross(p[c] - p[a]).normalize();
            debug_assert!(normal.y > 0.);
            self.faces.push(Face {
                p: [p[a], p[b], p[c]],
                normal,
                color,
            });
        }
    }

    fn sample(&self, x: f32, z: f32) -> (f32, Vec3) {
        let outside = (SEABED, Vec3::Y);
        let locate = |v: f32, a: &[f32]| {
            if !(a[0]..=a[a.len() - 1]).contains(&v) {
                return None;
            }
            Some((a.partition_point(|&t| t <= v) - 1).min(a.len() - 2))
        };
        let (Some(i), Some(j)) = (locate(x, &self.x), locate(z, &self.z)) else {
            return outside;
        };
        // A displaced corner can move at most into the next logical cell.
        // Test the nominal cell first, then its eight neighbors if needed.
        let cell = |i: usize, j: usize| {
            let k = j * (self.x.len() - 1) + i;
            self.faces[self.first[k]..self.first[k + 1]]
                .iter()
                .find_map(|f| f.sample(x, z))
        };
        if let Some(hit) = cell(i, j) {
            return hit;
        }
        for row in j.saturating_sub(1)..=(j + 1).min(self.z.len() - 2) {
            for col in i.saturating_sub(1)..=(i + 1).min(self.x.len() - 2) {
                if (col, row) != (i, j)
                    && let Some(hit) = cell(col, row)
                {
                    return hit;
                }
            }
        }
        debug_assert!(false, "uncovered terrain at {x} {z}");
        outside
    }
}

impl Face {
    fn sample(&self, x: f32, z: f32) -> Option<(f32, Vec3)> {
        let [a, b, c] = self.p;
        // Double precision predicates keep skinny beveled triangles stable
        // even at the far runway. The plane is shared with the emitted face.
        let side = |u: Vec3, v: Vec3| {
            (f64::from(v.z) - f64::from(u.z)) * (f64::from(x) - f64::from(u.x))
                - (f64::from(v.x) - f64::from(u.x)) * (f64::from(z) - f64::from(u.z))
        };
        if side(a, b) < 0. || side(b, c) < 0. || side(c, a) < 0. {
            return None;
        }
        let n = self.normal;
        Some((a.y - ((x - a.x) * n.x + (z - a.z) * n.z) / n.y, n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn every_face_has_matching_collision_plane_winding_and_area() {
        for game in [Game::Adventure, Game::Driving, Game::Skating, Game::Flying] {
            let g = grid(game);
            let mut count = 0;
            let mut area = [0_f64; 15];
            let mut edges = HashMap::new();
            emit(game, |[a, b, c], rgba| {
                count += 1;
                let cross = (b - a).cross(c - a);
                assert!(
                    cross.y > 0.00001 && cross.is_finite(),
                    "{game:?} {a:?} {b:?} {c:?}"
                );
                let id = (rgba >> 24) as usize;
                assert!(a.y != b.y || a.y != c.y, "level face on {game:?}");
                for p in [a, b, c] {
                    if shore(game, p.x, p.z) <= 0. {
                        assert!(p.y > -1., "submerged inland vertex {p:?}");
                    }
                }
                area[id] += 0.5 * f64::from(cross.y);
                for p in [(a + b + c) / 3., a * 0.125 + b * 0.25 + c * 0.625] {
                    let h = offset(game, p.x, p.z);
                    assert!((h - p.y).abs() < 0.0002, "{game:?} {p:?} sampled {h}");
                    assert!(normal(game, p.x, p.z).distance(cross.normalize()) < 0.00001);
                }
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let key = |v: Vec3| v.to_array().map(f32::to_bits);
                    let mut edge = [key(u), key(v)];
                    edge.sort();
                    *edges.entry(edge).or_insert(0) += 1;
                }
            });
            assert!(count < 50000);
            assert!(edges.values().all(|&n| n == 1 || n == 2));
            assert_eq!(
                edges.values().filter(|&&n| n == 1).count(),
                2 * (g.x.len() + g.z.len() - 2)
            );
            let (x0, x1, z0, z1, r) = bounds(game);
            let expected = (x1 - x0 + 2. * r) * (z1 - z0 + 2. * r);
            assert!((area.iter().sum::<f64>() - f64::from(expected)).abs() < 0.01);
            let (tag, paved) = match game {
                Game::Hyper => (STONE, 64. * 2.),
                Game::Adventure => (STONE, 5. * 32.),
                Game::Driving => (ROAD, 24. * 154.),
                Game::Skating => (PIER, 12. * 60.),
                Game::Flying => (ROAD, 18. * 84. + 26. * 130.),
            };
            assert!((area[tag as usize] - paved).abs() < 0.01);
            assert!(area[GRASS as usize] > 0. && area[ROCK as usize] > 0.);
            println!("{game:?}: {count} faces; paved area {paved} m²");
        }
    }

    #[test]
    fn wet_footprint_is_contained_broken_up_and_continuous() {
        let c = Vec3::new(8.8, 0., -49.);
        let s = Vec3::new(4.4, 0.02, 11.);
        let mut shoreline = Vec::new();
        for i in 0..71 {
            let z = c.z + (i as f32 - 35.) * 0.1;
            let mut last = 0.;
            let mut width = 0;
            for j in 0..501 {
                let x = c.x - 2.5 + j as f32 * 0.01;
                let a = wetness(x, z, c, s);
                assert!((0.0..=1.).contains(&a) && (a - last).abs() < 0.13);
                if (x - c.x).abs() > s.x * 0.5 {
                    assert_eq!(a, 0.);
                }
                width += i32::from(a >= 0.5);
                last = a;
            }
            shoreline.push(width);
        }
        assert!(*shoreline.iter().max().unwrap() - *shoreline.iter().min().unwrap() > 35);
        assert!(wetness(c.x, c.z, c, s) > 0.99);
    }

    #[test]
    fn playable_relief_is_bounded_and_spawn_is_at_grade() {
        for (game, start, end, low, high) in [
            (Game::Adventure, 8., -18., 0.14, 0.32),
            (Game::Driving, 0., -142., 0.14, 0.38),
            (Game::Skating, 0., -54., 0.015, 0.06),
            (Game::Flying, 0., -71., 0.08, 0.26),
        ] {
            assert_eq!(offset(game, 0., start), 0., "{game:?}");
            let mut peak = 0_f32;
            for i in 0..1000 {
                let z = mix(start, end, i as f32 * 0.001);
                peak = peak.max(offset(game, 0., z).abs());
            }
            assert!((low..high).contains(&peak), "{game:?} peak {peak}");
            let (x0, x1, z0, z1, w) = bounds(game);
            for (x, z) in [(x0 - w, z0), (x1 + w, z1), (x0, z1 + w), (x1, z0 - w)] {
                assert!(offset(game, x, z) < -2.);
            }
        }
    }
}
