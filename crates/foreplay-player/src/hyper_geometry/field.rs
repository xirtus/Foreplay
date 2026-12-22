// SPDX-License-Identifier: MPL-2.0
//! The Wayfarer garden uses the same static upload, material, shadows and
//! visibility as mounted props. These meshes are built once, only for the
//! opt-in game. Changes of season or age move instances, never vertices.
#[path = "gates.rs"]
pub(crate) mod gates;
use bevy_math::{Mat4, Quat, Vec3, vec3};
use foreplay_player::hyper::{
    Draw, basis,
    session::{Campaign, FieldKind},
};
use std::{collections::BTreeMap, f32::consts::TAU};
const BED: u32 = 1_040_001;
const LEAF: u32 = BED + 1;
const FLOWER: u32 = BED + 2;
const WILLOW: u32 = BED + 3;
const BASKET: u32 = BED + 4;
const FLOAT: u32 = BED + 5;
const RIPPLE: u32 = BED + 6;
const LINE: u32 = BED + 7;
const SOIL: u32 = 1696;
const OAK: u32 = 7103;
const GREEN: u32 = 6569;
const SAGE: u32 = 7322;
const SUN: u32 = 7180;
const TURQUOISE: u32 = 7129;
const MILK: u32 = 1695;
const CINNABAR: u32 = 7071;
const DARK: u32 = 7409;

#[derive(Default)]
struct Mesh(BTreeMap<u32, Vec<[f32; 8]>>);
fn unit(a: f32) -> Vec3 {
    vec3(a.cos(), 0., a.sin())
}
impl Mesh {
    fn tri(&mut self, points: [Vec3; 3], color: u32) {
        let [a, b, c] = points;
        let n = (b - a).cross(c - a).normalize();
        let v = self.0.entry(color).or_default();
        for p in points {
            v.push([
                -100. * p.z,
                100. * p.x,
                100. * p.y,
                -n.z,
                n.x,
                n.y,
                p.x + p.z,
                p.y + p.z,
            ]);
        }
    }
    fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: u32) {
        self.tri([a, b, c], color);
        self.tri([a, c, d], color)
    }
    fn stem(&mut self, a: Vec3, b: Vec3, width: f32, end: f32, color: u32) {
        let rot = Quat::from_rotation_arc(Vec3::Y, (b - a).normalize());
        for n in 0..7 {
            let (x, y) = (
                rot * unit(TAU * n as f32 / 7.),
                rot * unit(TAU * (n + 1) as f32 / 7.),
            );
            self.quad(
                a + x * width,
                b + x * end,
                b + y * end,
                a + y * width,
                color,
            );
            self.tri([b, b + y * end, b + x * end], color);
        }
    }
    fn blade(&mut self, a: Vec3, d: Vec3, w: f32, c: u32) {
        let m = a + d * 0.49;
        let z = d.cross(Vec3::Y).normalize() * w;
        let c1 = m + Vec3::Y * (w * 0.52);
        for (x, y) in [(a, m + z), (m + z, a + d), (a + d, m - z), (m - z, a)] {
            self.tri([x, y, c1], c);
            self.tri([y, x, c1], c);
        }
    }
    fn plant(&mut self, p: Vec3, i: usize, flower: bool) {
        let y = Vec3::Y;
        let tilt = unit(1.73 * i as f32);
        let top = p + y * (0.58 + tilt.x * 0.094) + tilt * 0.09;
        if flower {
            for j in 0..5 {
                let center = top + unit(j as f32 * 2.4) * 0.078;
                self.stem(top, center + y * 0.045, 0.006, 0.005, GREEN);
                let b = center + y * 0.045;
                for k in 0..5 {
                    self.blade(
                        b,
                        unit(k as f32 * TAU / 5.) * 0.048 + y * 0.023,
                        0.019,
                        MILK,
                    )
                }
                self.stem(b, b + y * 0.03, 0.017, 0.009, SUN);
            }
        } else {
            self.stem(p, top, 0.019, 0.011, SAGE);
            for n in 0..9 {
                let t = n as f32 / 10.;
                let branch = p.lerp(top, 0.3 + t * 0.7);
                let u = unit(i as f32 * 1.47 + n as f32 * 2.39);
                let size = 0.31 - 0.12 * t;
                let mid = branch + u * size * 0.47 + y * 0.069;
                self.stem(branch, mid, 0.008, 0.005, SAGE);
                for side in [-1., 0., 1.] {
                    let dir = u * 0.75 + side * u.cross(y) * 0.78;
                    self.blade(
                        mid,
                        dir * size * 0.66 - y * 0.045,
                        size * 0.21,
                        if (i + n) % 3 == 0 { SAGE } else { GREEN },
                    );
                }
            }
        }
    }
    fn willow(&mut self) {
        for i in 0..8 {
            let dir = unit(i as f32 * 2.4);
            let foot = dir * 0.09 - Vec3::Y * 0.08;
            let elbow = foot + dir * 0.23 + Vec3::Y * 0.74;
            let high = foot + dir * 0.49 + Vec3::Y * (1.7 + dir.z * 0.45);
            self.stem(foot, elbow, 0.08, 0.048, SOIL);
            self.stem(elbow, high, 0.051, 0.019, OAK);
            for j in 0..5 {
                let side = unit(j as f32 * 2.66 + i as f32 * 2.4);
                let start = elbow.lerp(high, j as f32 * 0.24);
                let arch = start + side * 0.25 + Vec3::Y * 0.29;
                let tip = arch + side * 0.185 - Vec3::Y * 0.68;
                self.stem(start, arch, 0.017, 0.011, OAK);
                self.stem(arch, tip, 0.011, 0.003, SAGE);
                for k in 0..10 {
                    let a = arch.lerp(tip, k as f32 * 0.1);
                    let v = unit(k as f32 * 2.4 + i as f32);
                    self.blade(
                        a,
                        v * 0.17 - Vec3::Y * 0.23,
                        0.046,
                        if k % 3 == 0 { SAGE } else { GREEN },
                    );
                }
            }
        }
    }
    fn bytes(self) -> Vec<u8> {
        let mut out = b"FPUE5MSH".to_vec();
        let n = self.0.values().map(Vec::len).sum::<usize>() as u32;
        for v in [n, n, self.0.len() as u32] {
            out.extend(v.to_le_bytes())
        }
        for (i, (&mat, points)) in self.0.iter().enumerate() {
            for n in [i as u32, mat, points.len() as u32] {
                out.extend(n.to_le_bytes())
            }
        }
        for points in self.0.values() {
            for x in points.iter().flatten() {
                out.extend(x.to_le_bytes())
            }
        }
        for i in 0..n {
            out.extend(i.to_le_bytes())
        }
        out
    }
}

pub(super) fn shape(id: u32) -> Option<Vec<u8>> {
    let mut m = Mesh::default();
    let y = Vec3::Y;
    match id {
        BED => {
            for i in 0..6 {
                let p = vec3(
                    (i % 3) as f32 * 0.6 - 0.6,
                    -0.13,
                    (i / 3) as f32 * 0.6 - 0.3,
                );
                m.stem(p, p + 0.31 * y, 0.48, 0.31, SOIL);
            }
            for side in [-1., 1.] {
                m.stem(
                    vec3(-1.08, 0.115, side * 0.7),
                    vec3(1.08, 0.115, side * 0.7),
                    0.093,
                    0.093,
                    OAK,
                );
                m.stem(
                    vec3(side, 0.12, -0.76),
                    vec3(side, 0.12, 0.76),
                    0.092,
                    0.092,
                    OAK,
                );
            }
            let p = vec3(-0.86, -0.18, -0.6);
            m.stem(p, p + y, 0.035, 0.035, OAK);
            m.stem(p + y * 0.90, p + y * 1.05, 0.046, 0.042, TURQUOISE);
        }
        LEAF | FLOWER => {
            for i in 0..6 {
                m.plant(
                    vec3(
                        (i % 3) as f32 * 0.61 - 0.61,
                        0.,
                        (i / 3) as f32 * 0.61 - 0.305,
                    ),
                    i,
                    id == FLOWER,
                )
            }
        }
        WILLOW => m.willow(),
        BASKET => {
            m.stem(-y * 0.14, y * 0.31, 0.24, 0.32, SOIL);
            for i in 0..16 {
                let d = unit(i as f32 * TAU / 16.);
                m.stem(d * 0.24 - y * 0.09, d * 0.32 + y * 0.32, 0.025, 0.023, OAK);
                let edge = unit((i + 1) as f32 * TAU / 16.);
                for h in [0.19, 0.32] {
                    let r = 0.275 + h * 0.16;
                    m.stem(
                        d * r + y * h,
                        edge * r + y * h,
                        0.026,
                        0.026,
                        if h > 0.25 { TURQUOISE } else { SUN },
                    );
                }
            }
            for i in 0..8 {
                let a = unit(i as f32 * 2.4) * 0.17;
                m.stem(
                    a + y * 0.27,
                    a + y * (0.56 + i as f32 * 0.045),
                    0.037,
                    0.029,
                    OAK,
                );
            }
        }
        FLOAT => {
            m.stem(-0.08 * y, 0.13 * y, 0.059, 0.11, MILK);
            m.stem(0.13 * y, 0.24 * y, 0.11, 0.044, CINNABAR);
            m.stem(y * 0.23, y * 0.43, 0.02, 0.018, DARK);
            m.stem(y * 0.38, y * 0.47, 0.023, 0.022, CINNABAR);
        }
        LINE => m.stem(Vec3::ZERO, y, 0.005, 0.005, MILK),
        RIPPLE => {
            for i in 0..36 {
                let x = unit(i as f32 * TAU / 36.);
                let z = unit((i as f32 + 0.87) * TAU / 36.);
                m.quad(x, z, z * 1.04, x * 1.04, MILK);
                m.quad(x * 1.04, z * 1.04, z, x, MILK);
            }
        }
        _ => return gates::shape(id),
    }
    Some(m.bytes())
}

pub(crate) fn mount(game: &Campaign, assets: &mut Vec<(u32, Vec<u32>)>) {
    if game.field_sites().next().is_some() {
        for i in BED..=LINE {
            assets.push((i, vec![]));
        }
        assets.push((LEAF, vec![OAK, SOIL]));
    }
}
pub(crate) fn draw(game: &Campaign, props: &mut Vec<Draw>) {
    let t = game.tick as f32 / 120.;
    let tip = props
        .iter()
        .find(|(id, _, _)| *id == 7547)
        .map(|(_, m, _)| m.transform_point3(Vec3::Z * 149.11));
    for s in game.field_sites() {
        let p = s.position;
        if p.distance_squared(game.player.position) > 95. * 95. {
            continue;
        }
        let terrain = |dx, dz| {
            game.floor
                .landscape
                .as_ref()
                .and_then(|f| f.sample(p.x + dx, p.z + dz))
                .unwrap_or(p.y)
        };
        let along = vec3(1., terrain(0.5, 0.) - terrain(-0.5, 0.), 0.).normalize();
        let across = vec3(0., terrain(0., 0.5) - terrain(0., -0.5), 1.).normalize();
        let tilt = Quat::from_rotation_arc(Vec3::Y, across.cross(along).normalize());
        let mut put = |id, at, rot, scale, materials| {
            props.push((
                id,
                Mat4::from_scale_rotation_translation(scale, rot, at) * basis(),
                materials,
            ))
        };
        match s.kind {
            FieldKind::Garden => {
                put(BED, p, tilt, Vec3::ONE, vec![]);
                if s.planted {
                    let loc = p + tilt * Vec3::Y * 0.17;
                    let size = vec3(1., 0.13 + s.growth * 0.87, 1.);
                    put(
                        LEAF,
                        loc,
                        tilt,
                        size,
                        if s.distressed {
                            vec![OAK, SOIL]
                        } else {
                            vec![]
                        },
                    );
                    if s.ready {
                        put(FLOWER, loc, tilt, size, vec![]);
                    }
                }
            }
            FieldKind::Willow => {
                put(
                    BASKET,
                    p + tilt * Vec3::X * 0.88,
                    tilt,
                    Vec3::splat(0.88),
                    vec![],
                );
                if s.planted {
                    put(WILLOW, p, tilt, Vec3::splat(0.2 + s.growth * 0.8), vec![]);
                }
            }
            FieldKind::Shore => {
                put(BASKET, p, tilt, Vec3::splat(0.91), vec![]);
                if let Some(h) = game.water_surface_at(p) {
                    let float = p.with_y(h + 0.12) - Vec3::Z * 5.5;
                    if s.planted {
                        let bob = if s.ready {
                            (t * 21.).sin() * 0.16
                        } else {
                            (t * 4.).sin() * 0.057
                        };
                        let loc = float + Vec3::Y * bob;
                        if let Some(start) = tip {
                            let end = loc + Vec3::Y * 0.3;
                            let sag = if s.ready { 0.025 } else { 0.18 };
                            let point =
                                |x: f32| start.lerp(end, x) - Vec3::Y * (sag * 4. * x * (1. - x));
                            for i in 0..4 {
                                let a = point(i as f32 * 0.25);
                                let delta = point((i + 1) as f32 * 0.25) - a;
                                if let Some(dir) = delta.try_normalize() {
                                    put(
                                        LINE,
                                        a,
                                        Quat::from_rotation_arc(Vec3::Y, dir),
                                        vec3(1., delta.length(), 1.),
                                        vec![],
                                    );
                                }
                            }
                        }
                        put(FLOAT, loc, Quat::IDENTITY, Vec3::ONE, vec![]);
                    }
                    for j in [0., 0.5] {
                        let size = 0.16 + (j + t * if s.ready { 1.6 } else { 0.48 }).fract() * 0.95;
                        put(RIPPLE, float, Quat::IDENTITY, Vec3::splat(size), vec![]);
                    }
                }
            }
        }
    }
}

#[test]
fn homestead_mesh_budget() {
    let mut n = 0;
    for i in BED..=LINE {
        let data = shape(i).unwrap();
        let src = super::decode(&data).unwrap();
        n += src.indices.len() / 12;
        assert!(
            src.faces()
                .all(|[a, b, c]| (b - a).cross(c - a).length_squared() > 0.)
        );
    }
    assert!(n < 15000, "{n}");
}
