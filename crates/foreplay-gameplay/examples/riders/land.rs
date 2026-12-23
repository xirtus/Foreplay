//! The land the riders are drawn on: a Causeway road over hilly country, with grass beside it.

use bevy_math::{Mat4, Vec3};
use foreplay_causeway::lie::Lie;
use foreplay_causeway::road::{Build, Class, Road};
use foreplay_crumple::trace::{Look, Scene};
use std::collections::HashMap;
use std::sync::OnceLock;

/// The road and how far its middle is to the left of where the bike starts, m.
static ROAD: OnceLock<(Road, f32)> = OnceLock::new();
const LIE: Lie = Lie { hills: 0.8, bends: 0.0, from: 9.0, verge: 3.9 };

/// Lay it: asphalt, or two tracks of earth.
pub fn lay(dirt: bool) {
    ROAD.get_or_init(|| if dirt { (Road::new(Build::dirt(5)), 0.78) } else { (Road::new(Build { tired: 0.45, ..Build::country(5) }), 1.7) });
}

fn hash(n: u32) -> f32 {
    let mut h = n.wrapping_mul(0x9E37_79B1);
    h = (h ^ (h >> 15)).wrapping_mul(0x85EB_CA77);
    h = (h ^ (h >> 13)).wrapping_mul(0xC2B2_AE3D);
    (h ^ (h >> 16)) as f32 / u32::MAX as f32
}

fn waves(x: f32, z: f32, size: f32) -> f32 {
    let (x, z) = (x / size, z / size);
    ((x + 1.7 * (z * 0.7).sin()).sin() * (z + 1.3 * (x * 0.9).cos()).sin() + (2.3 * x - 1.1 * z).sin() * (1.9 * z + 0.6 * x).cos() * 0.5) / 1.5
}

/// Height of the ground the wheels roll on.
pub fn height(x: f32, z: f32) -> f32 {
    let (road, off) = ROAD.get().expect("laid");
    let u = x - off;
    let beside = smooth(4.2, 6.0, u.abs());
    LIE.height(u, z) + road.height(u, z) * (1.0 - beside) + beside * (0.05 * waves(x, z, 0.35) + 0.12 * waves(z, x, 1.3))
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Colour and roughness there.
fn skin(x: f32, z: f32) -> (Vec3, f32) {
    let (road, off) = ROAD.get().expect("laid");
    let u = x - off;
    let c = road.at(u, z);
    let speck = hash((x * 97.0).floor() as i32 as u32 ^ ((z * 97.0).floor() as i32 as u32).wrapping_mul(7919));
    let earth = Vec3::new(0.20, 0.135, 0.080).lerp(Vec3::new(0.27, 0.23, 0.18), c.gravel * speck) * (0.75 + 0.5 * speck);
    let green = Vec3::new(0.075, 0.095, 0.028) * (0.7 + 0.6 * speck);
    let wild = smooth(3.9, 5.2, u.abs() + 0.5 * waves(x, z, 0.8));
    let (own, rough) = if road.build.class == Class::Dirt {
        (earth.lerp(earth * 1.25, c.load), 0.95)
    } else {
        let stone = Vec3::splat(0.115) * (0.62 + 0.76 * speck);
        let top = stone.lerp(Vec3::splat(0.03), c.stain * 0.6).lerp(Vec3::new(0.24, 0.20, 0.15), c.dust * 0.35);
        (earth.lerp(top, smooth(-0.012, 0.004, c.inside)), 0.88)
    };
    (own.lerp(green, (c.green * 0.7).max(wild)), rough)
}

/// From the middle outwards: fine to `near`, then wider and wider.
fn steps(near: [f32; 2], fine: f32, far: f32) -> Vec<f32> {
    let n = ((near[1] - near[0]) / fine) as usize;
    let mut v: Vec<f32> = (0..=n).map(|k| near[0] + k as f32 * fine).collect();
    for side in [-1.0f32, 1.0] {
        let (mut at, mut step) = (if side < 0.0 { near[0] } else { v[n] }, fine);
        while (at - 0.5 * (near[0] + near[1])).abs() < far {
            step *= 1.05;
            at += side * step;
            v.push(at);
        }
    }
    v.sort_by(f32::total_cmp);
    v
}

/// Ground and grass round the bike at `at`; `frame` takes the world into the picture.
pub fn show(scene: &mut Scene, at: Vec3, frame: Mat4) {
    let xs = steps([at.x - 4.0, at.x + 4.0], 0.014, 500.0);
    let zs = steps([at.z - 4.0, at.z + 5.0], 0.014, 500.0);
    let points: Vec<Vec3> = zs.iter().flat_map(|z| xs.iter().map(move |x| Vec3::new(*x, height(*x, *z), *z))).collect();
    let mut known: HashMap<[u8; 4], u16> = HashMap::new();
    let mut put = |scene: &mut Scene, t: [Vec3; 3], n: [Vec3; 3], base: Vec3, rough: f32, clear: bool| {
        let key = base.to_array().map(|c| (c.clamp(0.0, 1.0).sqrt() * 90.0).round() as u8);
        let k = *known.entry([key[0], key[1], key[2], u8::from(clear)]).or_insert_with(|| {
            let bump = if clear { 0.0 } else { 0.35 };
            scene.looks.push(Look { base: Vec3::from(key.map(|c| (f32::from(c) / 90.0).powi(2))), rough, bump, bump_size: 0.004, ..Look::default() });
            scene.looks.len() as u16 - 1
        });
        scene.tris.push(t.map(|p| frame.transform_point3(p)));
        scene.normals.push(n.map(|v| frame.transform_vector3(v).normalize_or(Vec3::Y)));
        scene.look.push(k);
    };
    let nx = xs.len();
    let normal = |i: usize, j: usize| {
        let p = |i: usize, j: usize| points[j.min(zs.len() - 1) * nx + i.min(nx - 1)];
        (p(i, j + 1) - p(i, j.saturating_sub(1))).cross(p(i + 1, j) - p(i.saturating_sub(1), j)).normalize_or(Vec3::Y)
    };
    for j in 0..zs.len() - 1 {
        for i in 0..nx - 1 {
            let q = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)];
            let p = q.map(|(i, j)| points[j * nx + i]);
            let n = q.map(|(i, j)| normal(i, j));
            let mid = (p[0] + p[2]) * 0.5;
            let (base, rough) = skin(mid.x, mid.z);
            put(scene, [p[0], p[1], p[2]], [n[0], n[1], n[2]], base, rough, false);
            put(scene, [p[0], p[2], p[3]], [n[0], n[2], n[3]], base, rough, false);
        }
    }
    // grass: tufts, thinner on the shoulder, coarser far away
    let (road, off) = ROAD.get().expect("laid");
    for k in 0..170_000u32 {
        let r = |s: u32| hash(k.wrapping_mul(13).wrapping_add(s * 7_368_787));
        let far = 1.0 + 45.0 * r(1) * r(1);
        let turn = r(2) * std::f32::consts::TAU;
        let (x, z) = (at.x + far * turn.sin(), at.z + far * turn.cos());
        let u = x - off;
        let own = road.at(u, z);
        let want = smooth(3.7, 5.0, u.abs() + 0.6 * waves(x, z, 0.7)).max(if u.abs() < 4.0 { own.green * 0.35 } else { 0.0 });
        if r(3) > want {
            continue;
        }
        let tall = (0.04 + 0.17 * want * r(4)) * (1.0 + 0.5 * waves(z, x, 2.1));
        let wide = 0.0022 * (1.0 + far * 0.16);
        let hue = Vec3::new(0.17, 0.26, 0.05).lerp(Vec3::new(0.52, 0.43, 0.20), r(5) * r(5));
        for b in 0..7u32 {
            let q = |s: u32| hash(k.wrapping_mul(91).wrapping_add(b * 17 + s * 104_729));
            let (a, lean) = (q(1) * std::f32::consts::TAU, 0.25 + 0.55 * q(2));
            let out = Vec3::new(a.sin(), 0.0, a.cos());
            let side = Vec3::new(a.cos(), 0.0, -a.sin()) * wide;
            let foot = Vec3::new(x + 0.03 * (q(3) - 0.5) * far.sqrt(), 0.0, z + 0.03 * (q(4) - 0.5) * far.sqrt());
            let foot = foot.with_y(height(foot.x, foot.z) - 0.004);
            let h = tall * (0.6 + 0.6 * q(5));
            let knee = foot + Vec3::Y * h * 0.6 + out * h * lean * 0.3;
            let tip = foot + Vec3::Y * h * (1.0 - 0.3 * lean) + out * h * lean;
            let up = (out * 0.4 + Vec3::Y).normalize();
            let c = hue * (0.7 + 0.6 * q(6));
            put(scene, [foot - side, foot + side, knee + side * 0.7], [up; 3], c * 0.7, 0.6, true);
            put(scene, [foot - side, knee + side * 0.7, knee - side * 0.7], [up; 3], c * 0.8, 0.6, true);
            put(scene, [knee - side * 0.7, knee + side * 0.7, tip], [up; 3], c, 0.6, true);
        }
    }
}
