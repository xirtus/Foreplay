//! Instruments to play: an upright piano, a classical guitar and a drum kit,
//! where [`foreplay_motion::music`] has the players' hands. Keys, pedals,
//! strings, sticks and cymbals move with the music.
//!
//! All of them are built round the player, who sits at the origin and looks
//! to +Z; +X is their left.
use super::things::{BRASS, Build, STEEL, Stuff, WALNUT, noise, rough};
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_motion::music::{Drum, Guitar, Kit, Piano, Piece, Stick};
use std::f32::consts::{PI, TAU};

const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

const LACQUER: Stuff = Stuff::Solid { rough: 0.16, coat: 1.0 };
const CHROME: Stuff = Stuff::Metal { rough: 0.10 };
const IRON: Stuff = Stuff::Solid { rough: 0.45, coat: 0.6 };
const FELT: Stuff = Stuff::Solid { rough: 0.95, coat: 0.1 };
const IVORY: Vec3 = v(0.74, 0.71, 0.63);
const EBONY: Vec3 = v(0.016, 0.013, 0.012);
const SPRUCE: Vec3 = v(0.56, 0.32, 0.125);
const ROSEWOOD: Vec3 = v(0.085, 0.032, 0.018);
const MAHOGANY: Vec3 = v(0.17, 0.062, 0.028);
const CREAM: Vec3 = v(0.60, 0.52, 0.36);

/// Builds in axes of its own: turned, then moved.
struct Moved<'a, B: Build> {
    to: &'a mut B,
    at: Vec3,
    turn: Quat,
}

impl<B: Build> Build for Moved<'_, B> {
    fn add(&mut self, at: &[Vec3], normals: &[Vec3], colours: &[Vec3], tris: &[[u32; 3]], stuff: Stuff) {
        let at: Vec<Vec3> = at.iter().map(|p| self.at + self.turn * *p).collect();
        let n: Vec<Vec3> = normals.iter().map(|n| self.turn * *n).collect();
        self.to.add(&at, &n, colours, tris, stuff);
    }
}

fn moved<B: Build>(to: &mut B, at: Vec3, turn: Quat) -> Moved<'_, B> {
    Moved { to, at, turn }
}

/// A closed skin over rings of points, shut at both ends.
fn loft(s: &mut impl Build, rings: &[Vec<Vec3>], c: impl Fn(Vec3) -> Vec3, stuff: Stuff) {
    let cols = rings[0].len();
    let middle = |r: &Vec<Vec3>| r.iter().sum::<Vec3>() / cols as f32;
    let mut all = vec![];
    let mut row = |r: &dyn Fn(usize) -> Vec3| all.extend((0..cols).map(|i| (r(i), c(r(i)))));
    let ends = [rings.first().unwrap(), rings.last().unwrap()];
    let m = ends.map(middle);
    row(&|_| m[0]);
    // Twice, a hair apart, so that the edge stays an edge.
    row(&|i| ends[0][i].lerp(m[0], 0.02));
    rings.iter().for_each(|r| row(&|i| r[i]));
    row(&|i| ends[1][i].lerp(m[1], 0.02));
    row(&|_| m[1]);
    s.painted(rings.len() + 4, cols, true, &all, stuff);
}

/// A flat plate with holes: `at(row, col)` gives a point, or none.
fn plate(s: &mut impl Build, rows: usize, cols: usize, normal: Vec3, at: impl Fn(usize, usize) -> Option<(Vec3, Vec3)>, stuff: Stuff) {
    let all: Vec<Option<(Vec3, Vec3)>> = (0..rows * cols).map(|i| at(i / cols, i % cols)).collect();
    let p: Vec<Vec3> = all.iter().map(|a| a.map_or(Vec3::ZERO, |a| a.0)).collect();
    let c: Vec<Vec3> = all.iter().map(|a| a.map_or(Vec3::ZERO, |a| a.1)).collect();
    let mut n = vec![Vec3::ZERO; p.len()];
    let mut tris = vec![];
    for r in 0..rows - 1 {
        for k in 0..cols - 1 {
            let i = r * cols + k;
            for mut t in [[i, i + cols, i + 1], [i + 1, i + cols, i + cols + 1]] {
                if t.iter().any(|i| all[*i].is_none()) {
                    continue;
                }
                let mut f = (p[t[1]] - p[t[0]]).cross(p[t[2]] - p[t[0]]);
                if f.dot(normal) < 0.0 {
                    t.swap(1, 2);
                    f = -f;
                }
                t.iter().for_each(|i| n[*i] += f);
                tris.push(t.map(|i| i as u32));
            }
        }
    }
    let n: Vec<Vec3> = n.into_iter().map(|n| n.normalize_or(normal)).collect();
    s.add(&p, &n, &c, &tris, stuff);
}

/// Wood whose grain runs along `along`, for things that lie any which way.
fn grain(p: Vec3, along: Vec3, c: Vec3) -> Vec3 {
    let a = p.dot(along);
    let q = (p - along * a) * 95.0 + along * a * 2.2;
    let line = noise(q * 3.1 + Vec3::splat(2.0) * noise(q * 0.3));
    c * (0.66 + 0.42 * noise(q * 0.35 + v(3.0, 1.0, 2.0)) + 0.22 * line)
}

/// A round seat on a post, `high` metres up: a drummer's or a guitarist's.
pub fn stool(s: &mut impl Build, high: f32) {
    let seat = v(0.0, high, -0.02);
    let hide = |r: f32, a: f32| {
        let p = v(r * a.sin(), 0.0, r * a.cos());
        v(0.034, 0.028, 0.026) * (0.8 + 0.5 * noise(p * 30.0))
    };
    let line = super::things::rounded(&[(0.0, -0.075), (0.150, -0.075), (0.172, -0.045), (0.168, -0.004), (0.0, 0.004)], 0.022);
    let all: Vec<(Vec3, Vec3)> = line
        .iter()
        .flat_map(|(r, y)| {
            (0..72).map(move |i| {
                let a = i as f32 / 72.0 * TAU;
                let own = 0.0025 * rough(v(a.sin(), *y * 9.0, a.cos()) * 2.4);
                // Sat in.
                let deep = -0.010 * (1.0 - r / 0.15).max(0.0) * f32::from(*y > -0.03);
                (seat + v((r + own) * a.sin(), y + deep + own, (r + own) * a.cos()), hide(*r, a))
            })
        })
        .collect();
    s.painted(line.len(), 72, true, &all, Stuff::Solid { rough: 0.42, coat: 0.7 });
    s.pipe(&[seat - Vec3::Y * 0.07, v(0.002, 0.24, -0.019), v(0.0, 0.10, -0.02)], 0.016, STEEL, CHROME);
    s.pipe(&[v(0.0, 0.34, -0.02), v(0.0, 0.20, -0.02)], 0.022, EBONY * 2.0, IRON);
    for i in 0..3 {
        let a = i as f32 / 3.0 * TAU + 0.5;
        let d = v(a.sin(), 0.0, a.cos());
        let m = v(0.0, 0.0, -0.02);
        s.pipe(&[m + d * 0.02 + Vec3::Y * 0.30, m + d * 0.15 + Vec3::Y * 0.135, m + d * 0.255 + Vec3::Y * 0.016], 0.0095, STEEL, CHROME);
        s.pipe(&[m + d * 0.02 + Vec3::Y * 0.13, m + d * 0.15 + Vec3::Y * 0.125], 0.006, STEEL, CHROME);
        s.turned(m + d * 0.255, Quat::IDENTITY, [1.0; 2], &[(0.0, 0.0), (0.017, 0.0), (0.015, 0.028), (0.0, 0.03)], 0.004, EBONY * 1.5, FELT);
    }
}

/// A piano bench with a buttoned leather top, `high` metres up.
pub fn bench(s: &mut impl Build, high: f32) {
    let (w, d, z) = (0.36, 0.165, -0.03);
    let (rows, cols) = (56, 110);
    let all: Vec<(Vec3, Vec3)> = (0..rows * cols)
        .map(|i| {
            let (a, b) = ((i / cols) as f32 / (rows - 1) as f32 * 2.0 - 1.0, (i % cols) as f32 / (cols - 1) as f32 * 2.0 - 1.0);
            let p = v(b * w, 0.0, a * d);
            // Buttons pull it down, and folds run between them.
            let near = |x: f32, step: f32| (x / step - (x / step).round()).abs() * step;
            let button = v(near(p.x, 0.12), 0.0, near(p.z + 0.055, 0.11)).length();
            let edge = (w - p.x.abs()).min(d - p.z.abs());
            let y = -0.007 * (-(button / 0.022).powi(2)).exp() - 0.045 * (1.0 - (edge / 0.03).min(1.0)).powi(3) + 0.002 * rough(p * 14.0);
            (v(p.x, high + 0.004 + y, z + p.z), v(0.040, 0.016, 0.012) * (0.75 + 0.5 * noise(p * 40.0)))
        })
        .collect();
    plate(s, rows, cols, Vec3::Y, |r, c| Some(all[r * cols + c]), Stuff::Solid { rough: 0.38, coat: 0.8 });
    s.block(v(-w, high - 0.10, z - d), v(w, high - 0.035, z + d), 0.012, WALNUT * 0.5, LACQUER);
    for (x, k) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let at = v(x * (w - 0.035), 0.0, z + k * (d - 0.035));
        let leg = [(0.0, 0.0), (0.014, 0.0), (0.012, 0.03), (0.020, 0.10), (0.017, 0.24), (0.025, high - 0.14), (0.025, high - 0.09), (0.0, high - 0.09)];
        s.turned(at, Quat::IDENTITY, [1.0; 2], &leg, 0.02, WALNUT * 0.5, LACQUER);
    }
}

/// An upright piano. `keys` are how far each of the 88 is down, metres,
/// `pedals` how far the soft one and the sustaining one are, 0 to 1.
pub fn piano(s: &mut impl Build, it: &Piano, keys: &[f32], pedals: [f32; 2]) {
    let (top, front) = (it.top, it.front);
    let wood = WALNUT * 0.62;
    let left = Piano::across(21) + 0.5 * Piano::WHITE;
    let right = Piano::across(108) - 0.5 * Piano::WHITE;
    let down = |k: u8| keys.get(usize::from(k - 21)).copied().unwrap_or(0.0);
    // Every key turns about a pin far behind.
    let tilt = |k: u8| Quat::from_rotation_x(-down(k) / 0.22);
    let pin = |k: u8| v(Piano::across(k), top, front + 0.22);
    for k in Piano::KEYS {
        let own = noise(v(f32::from(k) * 3.7, 0.5, 0.2)) - 0.5;
        let mut s = moved(s, pin(k) + v(0.0, 0.0004 * own, 0.0), tilt(k));
        if Piano::is_black(k) {
            let ring = |z: f32, y: f32, half: f32| {
                let foot = 0.0052;
                let mut r = vec![v(-foot, -0.004, z), v(-foot, 0.002, z), v(-half - 0.0004, y - 0.0016, z)];
                r.extend([v(-half + 0.0010, y - 0.0002, z), v(0.0, y, z), v(half - 0.0010, y - 0.0002, z)]);
                r.extend([v(half + 0.0004, y - 0.0016, z), v(foot, 0.002, z), v(foot, -0.004, z)]);
                r
            };
            let (a, up) = (Piano::BLACK - 0.22, Piano::RAISED);
            let rings: Vec<Vec<Vec3>> = [(0.0, 0.003), (0.0010, 0.0065), (0.0035, 0.0096), (0.0065, 0.0110), (0.011, 0.0115), (0.03, 0.0115), (0.099, 0.0113)]
                .iter()
                .map(|(z, y)| ring(a + z, y / 0.0115 * up, 0.0046))
                .collect();
            loft(&mut s, &rings, |p| EBONY * (0.8 + 0.5 * noise(p * 240.0)), Stuff::Solid { rough: 0.28, coat: 0.9 });
        } else {
            let c = IVORY * (0.95 + 0.09 * own);
            let look = Stuff::Solid { rough: 0.17, coat: 1.0 };
            let half = 0.5 * Piano::WHITE - 0.0005;
            s.block(v(-half, -0.019, -0.22), v(half, 0.0, Piano::BLACK - 0.22), 0.0013, c, look);
            // Behind, it is as narrow as the black ones leave it.
            let side = |o: Option<u8>| match o.filter(|o| Piano::KEYS.contains(o) && Piano::is_black(*o)) {
                Some(o) => (Piano::across(o) - Piano::across(k)).abs() - 0.0062,
                None => half,
            };
            let (lo, hi) = (side(k.checked_add(1)), side(k.checked_sub(1)));
            s.block(v(-lo, -0.019, Piano::BLACK - 0.2235), v(hi, 0.0, -0.068), 0.0008, c, look);
        }
    }
    // Red felt shows between keys and fallboard.
    s.block(v(right, top - 0.002, front + Piano::LONG - 0.002), v(left, top + 0.006, front + Piano::LONG + 0.004), 0.002, v(0.20, 0.012, 0.014), FELT);
    let (l, r) = (left + 0.002, right - 0.002);
    let deep = front + Piano::LONG;
    // Cheeks, key slip, key bed.
    for (a, b) in [(l, l + 0.055), (r - 0.055, r)] {
        s.block(v(a, top - 0.025, front - 0.012), v(b, top + 0.030, deep + 0.02), 0.008, wood, LACQUER);
    }
    s.block(v(r - 0.055, top - 0.052, front - 0.034), v(l + 0.055, top - 0.008, front - 0.006), 0.006, wood, LACQUER);
    s.block(v(r - 0.055, top - 0.095, front - 0.030), v(l + 0.055, top - 0.045, deep + 0.25), 0.010, wood, LACQUER);
    // The fallboard, folded back, leans a little.
    let fall = Quat::from_rotation_x(0.20);
    moved(s, v(0.0, top + 0.003, deep + 0.004), fall).block(v(r, 0.0, 0.0), v(l, 0.135, 0.018), 0.006, wood, LACQUER);
    moved(s, v(0.0, top + 0.003, deep + 0.004), fall).block(v(-0.05, 0.062, -0.0008), v(0.05, 0.068, 0.002), 0.0008, BRASS, Stuff::Metal { rough: 0.25 });
    let face = deep + 0.050;
    // Sides from the floor to the lid.
    for (a, b) in [(l + 0.020, l + 0.055), (r - 0.055, r - 0.020)] {
        s.block(v(a, 0.02, face - 0.03), v(b, 1.235, face + 0.36), 0.010, wood, LACQUER);
        // And a turned leg in front under each cheek.
        let m = 0.5 * (a + b);
        let leg = [(0.0, 0.0), (0.030, 0.0), (0.030, 0.05), (0.020, 0.07), (0.028, 0.16), (0.021, 0.40), (0.032, 0.54), (0.034, top - 0.09), (0.0, top - 0.09)];
        s.turned(v(m, 0.02, front + 0.03), Quat::IDENTITY, [1.0; 2], &leg, 0.02, wood, LACQUER);
        s.block(v(a - 0.015, 0.0, front - 0.03), v(b + 0.015, 0.06, face + 0.38), 0.012, wood, LACQUER);
    }
    // The panels: a frame, and a field set back in it.
    for (y0, y1) in [(top + 0.12, 1.240), (0.10, top - 0.10)] {
        s.block(v(r - 0.03, y0, face + 0.014), v(l + 0.03, y1, face + 0.030), 0.004, wood * 0.9, LACQUER);
        let wide = 0.075;
        s.block(v(r - 0.03, y0, face), v(l + 0.03, y0 + wide, face + 0.02), 0.006, wood, LACQUER);
        s.block(v(r - 0.03, y1 - wide, face), v(l + 0.03, y1, face + 0.02), 0.006, wood, LACQUER);
        for x in [r - 0.02, -0.245, 0.17, l - 0.05] {
            s.block(v(x, y0 + 0.01, face - 0.001), v(x + wide, y1 - 0.01, face + 0.02), 0.006, wood, LACQUER);
        }
    }
    s.block(v(r - 0.04, 0.02, face - 0.01), v(l + 0.04, 0.11, face + 0.05), 0.010, wood, LACQUER);
    // The back, under the lid.
    s.block(v(r - 0.03, 0.10, face + 0.335), v(l + 0.03, 1.240, face + 0.355), 0.004, wood * 0.8, LACQUER);
    s.block(v(r - 0.075, 1.235, face - 0.045), v(l + 0.075, 1.262, face + 0.38), 0.011, wood, LACQUER);
    // The desk with an open book on it.
    let desk = moved(s, v(0.0, top + 0.150, deep - 0.012), Quat::from_rotation_x(0.26));
    let mut desk = desk;
    desk.block(v(-0.36, 0.0, 0.0), v(0.36, 0.23, 0.012), 0.006, wood, LACQUER);
    desk.block(v(-0.36, -0.010, -0.030), v(0.36, 0.004, 0.012), 0.005, wood, LACQUER);
    for side in [1.0f32, -1.0] {
        sheet_music(&mut desk, side);
    }
    // Three pedals.
    for (i, x) in [0.075, 0.0, -0.075].into_iter().enumerate() {
        let push = [pedals[0], 0.0, pedals[1]][i];
        let mut s = moved(s, v(x, 0.075, face + 0.02), Quat::from_rotation_x(-0.16 * push));
        let half = |z: f32| 0.0095 + 0.013 * ((-z - 0.06) / 0.05).clamp(0.0, 1.0);
        let rings: Vec<Vec<Vec3>> = (0..=16)
            .map(|k| {
                let u = k as f32 / 16.0;
                let z = -0.15 * u;
                let h = half(z) * if u > 0.9 { (1.0 - ((u - 0.9) / 0.1).powi(2) * 0.6).sqrt() } else { 1.0 };
                let y = -0.010 * u * u;
                (0..16).map(|a| a as f32 / 16.0 * TAU).map(|a| v(h * a.cos(), y + 0.0065 * a.sin(), z)).collect()
            })
            .collect();
        loft(&mut s, &rings, |p| BRASS * (0.85 + 0.25 * noise(p * 60.0)), Stuff::Metal { rough: 0.17 });
    }
}

/// One page of a book on the desk: five lines at a time, and heads of notes.
fn sheet_music(s: &mut impl Build, side: f32) {
    let (w, h) = (0.225, 0.300);
    let (rows, cols) = (300, 170);
    let at = |r: usize, c: usize| {
        let (y, x) = (r as f32 / (rows - 1) as f32 * h, c as f32 / (cols - 1) as f32 * w);
        // It arches up from the fold.
        let z = -0.004 - 0.012 * (x / w * PI).sin() * (0.8 + 0.3 * y / h) - 0.004 * (1.0 - (x / 0.02).min(1.0));
        let row = (h - 0.02 - y) / 0.034;
        let (n, in_row) = (row.floor(), row.fract() * 0.034);
        let line = in_row < 0.0125 && ((in_row / 0.003).fract() < 0.22);
        let own = noise(v((x / 0.0085).floor() * 7.0, n * 13.0, side));
        let head = v((x / 0.0085).fract() * 0.0085 - 0.004, 0.0, in_row - 0.001 - 0.012 * own).length() < 0.0017;
        let stem = ((x / 0.0085).fract() * 0.0085 - 0.0056).abs() < 0.0004 && (in_row - 0.001 - 0.012 * own + 0.004).abs() < 0.0045;
        let ink = x > 0.018 && x < w - 0.014 && (0.0..8.0).contains(&row) && (line || (own > 0.25 && (head || stem)));
        let paper = v(0.68, 0.64, 0.54) * (0.94 + 0.08 * noise(v(x, y, 0.0) * 20.0));
        Some((v(x * side, y + 0.003, z), if ink { v(0.03, 0.03, 0.03) } else { paper }))
    };
    plate(s, rows, cols, Vec3::NEG_Z, at, FELT);
    plate(s, 2, 2, Vec3::Z, |r, c| Some((v(c as f32 * w * side, r as f32 * h + 0.003, -0.0015), v(0.10, 0.03, 0.03))), FELT);
}

/// A classical guitar with the middle of its bridge at `at`, turned `turn`.
/// `strings` tells for each, the highest first, how long ago it was plucked,
/// how hard, and at which fret it is held.
pub fn guitar(s: &mut impl Build, at: Vec3, turn: Quat, strings: &[Option<(f32, f32, u8)>; 6]) {
    let s = &mut moved(s, at, turn);
    let polish = Stuff::Solid { rough: 0.20, coat: 1.0 };
    const ENDS: [f32; 2] = [-0.165, 0.325];
    const HOLE: Vec3 = v(0.172, 0.0, 0.0);
    // Closer together at both ends, where it curves most.
    let along = |u: f32| ENDS[0] + (ENDS[1] - ENDS[0]) * (0.5 - 0.5 * (u * PI).cos());
    let (rows, cols) = (240, 181);
    let spot = |r: usize, c: usize| {
        let x = along(r as f32 / (rows - 1) as f32);
        let f = (c as f32 / (cols - 1) as f32 * 2.0 - 1.0).clamp(-1.0, 1.0);
        v(x, Guitar::body(x) * f, 0.0)
    };
    let dome = |p: Vec3| {
        let f = p.y / Guitar::body(p.x).max(1e-3);
        1.0 - f * f
    };
    // The top: two halves of spruce, their year rings along it.
    let top = |r: usize, c: usize| {
        let p = spot(r, c);
        if (p - HOLE).length() < 0.0425 {
            return None;
        }
        let year = (p.y.abs() * 620.0 + 3.0 * noise(v(p.x * 3.0, p.y * 20.0, 1.0))).sin();
        let worn = noise(p * 11.0);
        let c = SPRUCE * (0.90 + 0.09 * year + 0.14 * worn + 0.06 * noise(v(p.x * 30.0, p.y * 900.0, 0.0)));
        Some((p + Vec3::Z * (Guitar::FRONT - 0.0012 * (1.0 - dome(p))), c))
    };
    plate(s, rows, cols, Vec3::Z, top, polish);
    let back = |r: usize, c: usize| {
        let p = spot(r, c);
        let join = if p.y.abs() < 0.0022 { CREAM } else { grain(p, Vec3::X, ROSEWOOD) };
        Some((p + Vec3::Z * (Guitar::BACK - 0.004 * dome(p)), join))
    };
    plate(s, rows, cols, Vec3::NEG_Z, back, polish);
    // Seen through the hole.
    plate(s, 40, 41, Vec3::Z, |r, c| {
        let p = HOLE + v((r as f32 / 39.0 - 0.5) * 0.22, (c as f32 / 40.0 - 0.5) * 0.20, 0.0);
        Some((p + Vec3::Z * (Guitar::BACK + 0.003), grain(p, Vec3::X, MAHOGANY)))
    }, FELT);
    // The sides, all the way round.
    let n = 200;
    let edge: Vec<Vec3> = (0..=n)
        .map(|i| along(i as f32 / n as f32))
        .map(|x| v(x, Guitar::body(x), 0.0))
        .chain((0..=n).rev().map(|i| along(i as f32 / n as f32)).map(|x| v(x, -Guitar::body(x), 0.0)))
        .collect();
    let (hi, lo) = (Guitar::FRONT - 0.0012, Guitar::BACK);
    let rim: Vec<(Vec3, Vec3)> = (0..12)
        .flat_map(|r| edge.iter().map(move |p| *p + Vec3::Z * (lo + (hi - lo) * r as f32 / 11.0)))
        .map(|p| (p, grain(p, Vec3::X, ROSEWOOD)))
        .collect();
    s.painted(12, edge.len(), true, &rim, polish);
    for (z, r, c) in [(hi, 0.0016, CREAM), (hi - 0.0030, 0.0008, EBONY), (lo, 0.0016, CREAM)] {
        let way: Vec<Vec3> = edge.iter().map(|p| *p + Vec3::Z * z).collect();
        s.pipe(&way, r, c, polish);
    }
    // The rosette: rings of tiny tiles round the hole, and the edge of it.
    let ring: Vec<(Vec3, Vec3)> = (0..44)
        .flat_map(|r| (0..360).map(move |a| (r, a)))
        .map(|(r, a)| {
            let rad = 0.0415 + 0.0205 * (r.max(3) - 3) as f32 / 40.0;
            let (sin, cos) = (a as f32 / 360.0 * TAU).sin_cos();
            let band = (rad - 0.0415) / 0.0205;
            let tile = ((a / 3) + (r as i32 / 4)) % 4;
            let c = match band {
                b if b < 0.10 => SPRUCE * 0.85,
                b if !(0.16..0.94).contains(&b) => EBONY,
                b if !(0.26..0.84).contains(&b) => CREAM * 0.8,
                _ => [v(0.20, 0.035, 0.02), CREAM * 0.75, v(0.035, 0.07, 0.03), v(0.10, 0.045, 0.02)][tile as usize],
            };
            let z = if r < 3 { -0.0026 * (3 - r) as f32 / 3.0 } else { 0.0004 };
            (HOLE + v(rad * cos, rad * sin, Guitar::FRONT + z), c)
        })
        .collect();
    let (rad, turns) = (44, 361);
    plate(s, rad, turns, Vec3::Z, |r, c| Some(ring[r * 360 + c % 360]), polish);
    // Bridge: wings, a block for the saddle, one for the knots.
    let dark = |p: Vec3| grain(p, Vec3::Y, ROSEWOOD * 0.9);
    let wing: Vec<Vec<Vec3>> = (0..=24)
        .map(|i| {
            let y = (i as f32 / 24.0 - 0.5) * 0.186;
            let high = if y.abs() < 0.042 { 0.0085 } else { 0.0034 };
            let (a, b) = (-0.017, 0.011);
            [(a, 0.0), (a, high * 0.8), (a + 0.002, high), (b - 0.003, high), (b, high * 0.7), (b, 0.0)].map(|(x, z)| v(x, y, Guitar::FRONT - 0.001 + z)).to_vec()
        })
        .collect();
    loft(s, &wing, dark, polish);
    let bone = Stuff::Solid { rough: 0.3, coat: 0.9 };
    s.block(v(-0.0013, -0.040, Guitar::FRONT + 0.004), v(0.0013, 0.040, -0.0005), 0.0009, IVORY, bone);
    // The neck: round behind, the fingerboard on it, a heel to the body.
    let half = |x: f32| 0.0262 + (0.0315 - 0.0262) * ((Guitar::SCALE - x) / 0.325).clamp(0.0, 1.5);
    let neck: Vec<Vec<Vec3>> = (0..=60)
        .map(|i| {
            let x = 0.318 + (0.672 - 0.318) * i as f32 / 60.0;
            let heel = (1.0 - (x - 0.318) / 0.055).clamp(0.0, 1.0);
            let deep = 0.0155 + 0.0025 * (0.65 - x) / 0.33 + 0.074 * heel * heel;
            let wide = half(x) * (1.0 - 0.28 * heel * heel);
            (0..=20)
                .map(|k| k as f32 / 20.0 * PI)
                .map(|a| v(x, if a.sin() < 0.35 { half(x) } else { wide } * a.cos(), Guitar::BOARD - 0.0058 - deep * a.sin().max(0.0).powf(0.72)))
                .collect()
        })
        .collect();
    loft(s, &neck, |p| grain(p, Vec3::X, MAHOGANY), polish);
    let board: Vec<Vec<Vec3>> = (0..=80)
        .map(|i| {
            let x = 0.2165 + (Guitar::SCALE - 0.2165) * i as f32 / 80.0;
            let (h, t, b) = (half(x), Guitar::BOARD, Guitar::BOARD - 0.0075);
            vec![v(x, -h, b), v(x, -h, t - 0.0008), v(x, -h + 0.0008, t), v(x, 0.0, t), v(x, h - 0.0008, t), v(x, h, t - 0.0008), v(x, h, b)]
        })
        .collect();
    loft(s, &board, |p| grain(p, Vec3::X, EBONY * 1.5), Stuff::Solid { rough: 0.35, coat: 0.7 });
    for f in 1..=Guitar::FRETS {
        let x = Guitar::fret(f);
        if x > 0.217 {
            s.pipe(&[v(x, -half(x) + 0.0006, Guitar::BOARD), v(x, 0.0, Guitar::BOARD + 0.0001), v(x, half(x) - 0.0006, Guitar::BOARD)], 0.0011, v(0.72, 0.70, 0.62), CHROME);
        }
    }
    s.block(v(Guitar::SCALE, -0.0262, Guitar::BOARD - 0.006), v(Guitar::SCALE + 0.005, 0.0262, -0.0012), 0.001, IVORY, bone);
    let ends = head(s, polish);
    // Strings: gut-like above, wound below; what has been plucked swings.
    for (i, pluck) in strings.iter().enumerate() {
        let r = [0.00036, 0.00041, 0.00051, 0.00037, 0.00044, 0.00054][i];
        let (c, look) = if i < 3 { (v(0.62, 0.60, 0.55), Stuff::Solid { rough: 0.2, coat: 1.2 }) } else { (v(0.70, 0.62, 0.48), Stuff::Metal { rough: 0.3 }) };
        let y = |x: f32| Guitar::string(i, x);
        let held = pluck.map_or(0, |p| p.2);
        let stop = if held > 0 { Guitar::fret(held) } else { Guitar::SCALE };
        let swing = pluck.map_or(0.0, |(since, force, _)| 0.0016 * force * (-since * 1.6).exp() * (since * 830.0 * (1.0 + i as f32 * 0.13)).cos());
        let mut way = vec![v(-0.013, y(0.0), Guitar::FRONT + 0.004), v(-0.0115, y(0.0), Guitar::FRONT + 0.0085)];
        way.extend((0..=28).map(|k| k as f32 / 28.0).map(|u| {
            let x = stop * u;
            let low = if held > 0 { (Guitar::BOARD + 0.0016) * u } else { -0.0014 * u };
            v(x, y(x) + swing * (u * PI).sin(), low + 0.4 * swing * (u * PI).sin())
        }));
        if held > 0 {
            // Down to the wood under the finger, then on to the nut.
            let x = stop + (0.42 * (Guitar::fret(held - 1) - stop)).min(0.010);
            way.push(v(x, y(x), Guitar::BOARD + 0.0007));
            way.push(v(Guitar::SCALE, y(Guitar::SCALE), -0.0014));
        }
        way.push(v(Guitar::SCALE + 0.005, y(Guitar::SCALE), -0.0016));
        way.push(ends[i]);
        s.pipe(&way, r, c, look);
        // The knot at the bridge.
        let k = y(0.0);
        s.pipe(&[v(-0.0125, k - 0.003, Guitar::FRONT + 0.0090), v(-0.0085, k + 0.002, Guitar::FRONT + 0.0094), v(-0.013, k + 0.003, Guitar::FRONT + 0.0086)], r, c, look);
    }
}

/// The slotted head with its six machines; where each string goes.
fn head<B: Build>(s: &mut Moved<'_, B>, polish: Stuff) -> [Vec3; 6] {
    let (base, tilt) = (v(Guitar::SCALE + 0.004, 0.0, Guitar::BOARD - 0.002), Quat::from_rotation_y(0.24));
    let mut s = moved(s, base, tilt);
    let wood = MAHOGANY;
    let (t, long) = (-0.019, 0.196);
    // Rails left and right, one between, and what joins them.
    for (a, b) in [(-0.036, -0.0235), (-0.0085, 0.0085), (0.0235, 0.036)] {
        s.block(v(0.022, a, t), v(long - 0.028, b, 0.0), 0.0022, wood, Stuff::Wood);
    }
    s.block(v(0.0, -0.030, t), v(0.030, 0.030, 0.0), 0.003, wood, Stuff::Wood);
    s.block(v(long - 0.034, -0.036, t), v(long - 0.008, 0.036, 0.0), 0.004, wood, Stuff::Wood);
    s.block(v(long - 0.016, -0.024, t), v(long + 0.004, 0.024, 0.0), 0.007, wood, Stuff::Wood);
    let mut ends = [Vec3::ZERO; 6];
    for (i, end) in ends.iter_mut().enumerate() {
        // The highest three on one side, first the ones next to the nut.
        let side = if i < 3 { -1.0 } else { 1.0 };
        let k = if i < 3 { 2 - i } else { i - 3 };
        let x = 0.052 + 0.038 * (2 - k) as f32;
        let z = -0.0095;
        s.pipe(&[v(x, side * 0.0088, z), v(x, side * 0.0232, z)], 0.0046, IVORY * 0.95, polish);
        s.pipe(&[v(x, side * 0.0235, z), v(x, side * 0.041, z)], 0.0022, BRASS, Stuff::Metal { rough: 0.2 });
        // Worm and wheel on a plate, a pearl button behind.
        s.turned(v(x, side * 0.0372, z), Quat::from_rotation_z(-side * PI / 2.0), [1.0; 2], &[(0.0, 0.0), (0.0062, 0.0), (0.0062, 0.0030), (0.0, 0.0035)], 0.0006, BRASS, Stuff::Metal { rough: 0.25 });
        s.pipe(&[v(x + 0.008, side * 0.0400, 0.004), v(x + 0.008, side * 0.0405, -0.010), v(x + 0.008, side * 0.0405, -0.026)], 0.0019, BRASS, Stuff::Metal { rough: 0.2 });
        let button = [(0.0, 0.0), (0.0045, 0.001), (0.0085, 0.006), (0.0095, 0.012), (0.0070, 0.018), (0.0, 0.0195)];
        s.turned(v(x + 0.008, side * 0.0405, -0.024), Quat::from_rotation_x(PI), [1.0, 0.5], &button, 0.003, v(0.68, 0.66, 0.60), Stuff::Solid { rough: 0.15, coat: 1.6 });
        *end = v(x, side * (0.0125 + 0.0035 * k as f32), z + 0.0044);
        // Wound round it a few times.
        let coil: Vec<Vec3> = (0..60).map(|n| n as f32 / 60.0 * 4.0 * TAU).map(|a| v(x + 0.0050 * a.sin(), end.y + side * 0.0007 * a / TAU, z + 0.0050 * a.cos())).collect();
        s.pipe(&coil, 0.0004, if i < 3 { v(0.62, 0.60, 0.55) } else { v(0.70, 0.62, 0.48) }, polish);
    }
    for side in [-1.0f32, 1.0] {
        let (a, b) = (side * 0.0355, side * 0.0372);
        s.block(v(0.040, a.min(b), -0.0145), v(0.150, a.max(b), -0.0045), 0.0008, BRASS, Stuff::Metal { rough: 0.22 });
    }
    ends.map(|e| base + tilt * e)
}

/// A low step for the guitarist's foot, its top at `at`.
pub fn footstool(s: &mut impl Build, at: Vec3) {
    let turn = Quat::from_rotation_x(-0.16);
    let mut top = moved(s, at, turn);
    top.block(v(-0.065, -0.016, -0.14), v(0.065, -0.002, 0.14), 0.006, OAK_DARK, Stuff::Wood);
    top.block(v(-0.058, -0.004, -0.13), v(0.058, 0.0, 0.13), 0.002, EBONY * 1.6, FELT);
    for x in [-0.055, 0.055] {
        for (from, to) in [(-0.11, 0.10), (0.11, -0.10)] {
            let a = at + turn * v(x, -0.014, from);
            s.pipe(&[a, a.lerp((at + v(x, 0.0, to)).with_y(0.006), 0.5), (at + v(x, 0.0, to)).with_y(0.006)], 0.0055, STEEL, CHROME);
        }
    }
}

const OAK_DARK: Vec3 = v(0.20, 0.095, 0.042);

/// How a drum kit is at a moment, from [`foreplay_motion::music::Played`].
#[derive(Clone, Copy, Debug)]
pub struct Struck {
    /// How far each piece has tipped, radians.
    pub sway: [f32; 9],
    /// Hat and kick, 0 up to 1 down.
    pub pedals: [f32; 2],
}

/// A turn that takes +Y to `up`.
fn upright(up: Vec3) -> Quat {
    Quat::from_rotation_arc(Vec3::Y, up.normalize())
}

/// A drum with its struck head at the origin, facing +Y, `deep` metres long.
fn drum(s: &mut impl Build, r: f32, deep: f32, lugs: usize, shell: impl Fn(Vec3) -> Vec3, hoop: Option<Vec3>, face: impl Fn(Vec3) -> Vec3, other: impl Fn(Vec3) -> Vec3) {
    let wall: Vec<(Vec3, Vec3)> = (0..14)
        .flat_map(|i| (0..144).map(move |k| (i, k)))
        .map(|(i, k)| {
            let a = k as f32 / 144.0 * TAU;
            let p = v(a.sin() * (r - 0.004), -0.006 - (deep - 0.012) * i as f32 / 13.0, a.cos() * (r - 0.004));
            (p, shell(p))
        })
        .collect();
    s.painted(14, 144, true, &wall, LACQUER);
    // Both skins, thin and never quite flat, over a round edge.
    for (y, up) in [(0.0, 1.0), (-deep, -1.0)] {
        let skin: Vec<(Vec3, Vec3)> = (0..60)
            .flat_map(|i| (0..144).map(move |k| (i, k)))
            .map(|(i, k)| {
                let (q, a) = (i as f32 / 59.0, k as f32 / 144.0 * TAU);
                let p = v(a.sin() * r * q, 0.0, a.cos() * r * q);
                let y = y + up * (0.0006 * rough(p * 9.0) - 0.006 * ((q - 0.96) / 0.04).max(0.0).powi(2));
                (p.with_y(y), if up > 0.0 { face(p) } else { other(p) })
            })
            .collect();
        plate(s, 60, 145, Vec3::Y * up, |i, k| Some(skin[i * 144 + k % 144]), Stuff::Solid { rough: 0.5, coat: 0.6 });
    }
    // Hoops: pressed steel, or wood on a kick.
    for (y, up) in [(0.0, 1.0), (-deep, -1.0)] {
        let line = match hoop {
            Some(_) => [(r - 0.003, -0.030), (r + 0.011, -0.030), (r + 0.011, 0.012), (r - 0.003, 0.012), (r - 0.003, -0.030)],
            None => [(r + 0.001, -0.014), (r + 0.0075, -0.014), (r + 0.0045, 0.009), (r + 0.0005, 0.0095), (r + 0.001, -0.014)],
        };
        let (c, look) = hoop.map_or((STEEL, CHROME), |c| (c, LACQUER));
        let line: Vec<(f32, f32)> = line.iter().map(|(a, b)| (*a, y + up * b)).collect();
        s.turned(Vec3::ZERO, Quat::IDENTITY, [1.0; 2], &line, 0.003, c, look);
    }
    for k in 0..lugs {
        let a = (k as f32 + 0.5) / lugs as f32 * TAU;
        let turn = Quat::from_rotation_y(a);
        let mut s = moved(s, Vec3::ZERO, turn);
        let z = r + if hoop.is_some() { 0.013 } else { 0.010 };
        for (y, up) in [(-0.004, -1.0), (0.004 - deep, 1.0)] {
            let long = (0.42 * deep).min(0.055);
            s.pipe(&[v(0.0, y - up * 0.010, z), v(0.0, y + up * long, z)], 0.0028, STEEL, CHROME);
            s.pipe(&[v(0.0, y - up * 0.013, z), v(0.0, y - up * 0.005, z)], 0.0046, STEEL, CHROME);
            s.block(v(-0.008, (y + up * (long - 0.004)).min(y + up * (long + 0.026)), r - 0.004), v(0.008, (y + up * (long - 0.004)).max(y + up * (long + 0.026)), z + 0.006), 0.006, STEEL, CHROME);
        }
    }
}

/// A cymbal round the origin, its edge at height 0: hammered and turned.
fn cymbal(s: &mut impl Build, r: f32, c: Vec3, side: f32) {
    let (rows, cols) = (150, 180);
    let high = |q: f32| {
        // A bow, and the bell in the middle.
        let bell = (0.155 / r * 0.33).clamp(0.16, 0.28);
        0.075 * r * (1.0 - q * q) + 0.020 * (1.0 - (q / bell).powi(2)).max(0.0).sqrt().min(1.0) * side.max(0.6)
    };
    for up in [1.0f32, -1.0] {
        let at = |i: usize, k: usize| {
            let (q, a) = (0.03 + 0.97 * i as f32 / (rows - 1) as f32, (k % (cols - 1)) as f32 / (cols - 1) as f32 * TAU);
            let p = v(a.sin() * q * r, 0.0, a.cos() * q * r);
            let dent = 0.0007 * (noise(p * 42.0) - 0.5) + 0.00016 * (q * r * 5200.0).sin();
            let tone = 0.80 + 0.16 * (q * r * 1900.0 + 1.5 * noise(v(q * 40.0, 0.0, 0.0))).sin() + 0.30 * (noise(p * 14.0) - 0.4);
            Some((p.with_y(high(q) + dent + up * 0.0006), c * tone))
        };
        plate(s, rows, cols, Vec3::Y * up, at, Stuff::Metal { rough: 0.27 });
    }
    let edge: Vec<Vec3> = (0..=120).map(|i| i as f32 / 120.0 * TAU).map(|a| v(a.sin() * r, 0.0, a.cos() * r)).collect();
    s.pipe(&edge, 0.0007, c, Stuff::Metal { rough: 0.3 });
}

const BRONZE: Vec3 = v(0.80, 0.56, 0.25);

/// Three legs under a post at `foot`, and the post up to `to`.
fn stand(s: &mut impl Build, foot: Vec3, to: Vec3, way: f32) {
    let knee = v(foot.x, (to.y - 0.16).min(1.02), foot.z);
    s.pipe(&[foot + Vec3::Y * 0.05, foot + Vec3::Y * 0.5 * knee.y, knee], 0.0125, STEEL, CHROME);
    s.pipe(&[knee - Vec3::Y * 0.03, knee.lerp(to, 0.5) + v(0.001, 0.001, 0.0), to], 0.0062, STEEL, CHROME);
    for y in [0.36, 0.72] {
        let p = foot + Vec3::Y * knee.y * y;
        s.pipe(&[p - Vec3::Y * 0.018, p + Vec3::Y * 0.018], 0.0185, STEEL * 0.9, Stuff::Metal { rough: 0.2 });
        s.block(p + v(0.012, -0.007, -0.004), p + v(0.045, 0.007, 0.004), 0.004, STEEL, CHROME);
    }
    s.pipe(&[knee - Vec3::Y * 0.022, knee + Vec3::Y * 0.022], 0.018, STEEL * 0.9, Stuff::Metal { rough: 0.2 });
    for i in 0..3 {
        let a = way + i as f32 / 3.0 * TAU;
        let d = v(a.sin(), 0.0, a.cos());
        for w in [-0.006, 0.006] {
            let o = Vec3::Y.cross(d) * w;
            s.pipe(&[foot + o + d * 0.014 + Vec3::Y * 0.33, foot + o + d * 0.14 + Vec3::Y * 0.155, foot + o + d * 0.25 + Vec3::Y * 0.014], 0.0042, STEEL, CHROME);
        }
        s.pipe(&[foot + d * 0.012 + Vec3::Y * 0.11, foot + d * 0.15 + Vec3::Y * 0.135], 0.0045, STEEL, CHROME);
        s.turned(foot + d * 0.255, Quat::IDENTITY, [1.0; 2], &[(0.0, 0.0), (0.015, 0.0), (0.013, 0.026), (0.0, 0.028)], 0.005, EBONY * 1.4, FELT);
    }
}

/// A kit as `kit` puts it up, sticks not included ([`stick`]).
pub fn drums(s: &mut impl Build, kit: &Kit, now: &Struck) {
    let piece = |d: Drum| *kit.piece(d);
    let sway = |d: Drum| now.sway[Drum::ALL.iter().position(|x| *x == d).unwrap_or(0)];
    // Stained maple under lacquer, coated heads that have been played.
    let shell = |p: Vec3| grain(p, Vec3::Y.cross(p.with_y(0.0)).normalize_or(Vec3::X), v(0.30, 0.030, 0.018));
    let coated = |r: f32| {
        move |p: Vec3| {
            let q = p.length() / r;
            let used = (1.0 - q * 1.5).max(0.0) * (0.35 + 0.9 * noise(p * 70.0));
            let marks = f32::from(noise(v(p.x * 160.0, 0.0, p.z * 60.0)) > 0.80) * (1.0 - q).max(0.0);
            v(0.70, 0.69, 0.65) * (1.0 - 0.30 * used - 0.35 * marks)
        }
    };
    let clear = |p: Vec3| v(0.42, 0.42, 0.41) * (0.95 + 0.1 * noise(p * 12.0));
    for (d, deep, lugs) in [(Drum::Snare, 0.145, 10), (Drum::HighTom, 0.185, 6), (Drum::MidTom, 0.205, 6), (Drum::FloorTom, 0.40, 8)] {
        let p = piece(d);
        // A blow makes the whole drum nod a hair.
        let turn = upright(p.up) * Quat::from_rotation_x(sway(d));
        let mut own = moved(s, p.at, turn);
        if d == Drum::Snare {
            drum(&mut own, p.radius, deep, lugs, |p| v(0.62, 0.60, 0.57) * (0.9 + 0.2 * noise(p * 50.0)), None, coated(p.radius), clear);
            // Wires across the bottom.
            for k in -10..=10 {
                let x = k as f32 * 0.0021;
                own.pipe(&[v(x, -deep - 0.0015, -0.8 * p.radius), v(x, -deep - 0.003, 0.0), v(x, -deep - 0.0015, 0.8 * p.radius)], 0.0006, STEEL, CHROME);
            }
        } else {
            drum(&mut own, p.radius, deep, lugs, shell, None, coated(p.radius), clear);
        }
    }
    kick(s, kit, &piece(Drum::Kick), shell, now.pedals[1]);
    // The snare sits in a basket.
    let p = piece(Drum::Snare);
    let under = p.at - p.up * 0.165;
    stand(s, v(under.x, 0.0, under.z), under - Vec3::Y * 0.02, 0.4);
    for i in 0..3 {
        let a = i as f32 / 3.0 * TAU + 0.9;
        let d = upright(p.up) * v(a.sin(), 0.0, a.cos());
        s.pipe(&[under - Vec3::Y * 0.03, under + d * 0.10 - p.up * 0.002, under + d * (p.radius + 0.004) + p.up * 0.004, under + d * (p.radius + 0.013) + p.up * 0.035], 0.0050, STEEL, CHROME);
    }
    // The floor tom on three legs.
    let p = piece(Drum::FloorTom);
    for i in 0..3 {
        let a = i as f32 / 3.0 * TAU + 0.2;
        let d = v(a.sin(), 0.0, a.cos());
        let top = p.at + d * (p.radius + 0.020) - Vec3::Y * 0.12;
        s.pipe(&[top, top.with_y(0.10), (top + d * 0.03).with_y(0.012)], 0.0052, STEEL, CHROME);
        s.block(top + d * -0.012 - v(0.013, 0.11, 0.013), top + d * -0.012 - v(-0.013, 0.05, -0.013), 0.006, STEEL, CHROME);
        s.turned((top + d * 0.03).with_y(0.0), Quat::IDENTITY, [1.0; 2], &[(0.0, 0.0), (0.017, 0.0), (0.014, 0.03), (0.0, 0.032)], 0.005, EBONY * 1.4, FELT);
    }
    // Two toms on arms from the kick.
    let kick = piece(Drum::Kick);
    let post = v(kick.at.x, kick.at.y + kick.radius, kick.at.z + 0.17);
    s.pipe(&[post - Vec3::Y * 0.01, post + Vec3::Y * 0.12], 0.0135, STEEL, CHROME);
    s.block(post + v(-0.05, -0.004, -0.035), post + v(0.05, 0.010, 0.035), 0.005, STEEL, CHROME);
    for d in [Drum::HighTom, Drum::MidTom] {
        let p = piece(d);
        let m = p.at - p.up * 0.10;
        let side = (post - m).reject_from_normalized(p.up).normalize();
        let on = m + side * (p.radius - 0.002);
        s.pipe(&[post + Vec3::Y * 0.11, post + Vec3::Y * 0.13 + (on - post).with_y(0.0) * 0.3, on + side * 0.025, on], 0.0085, STEEL, CHROME);
        s.block(on - v(0.020, 0.026, 0.014), on + v(0.020, 0.026, 0.014), 0.008, STEEL, CHROME);
    }
    for d in [Drum::Crash, Drum::Ride, Drum::SecondCrash] {
        let p = piece(d);
        // It rocks on its felt, away from who struck it.
        let away = p.at.with_y(0.0).normalize();
        let turn = Quat::from_axis_angle(Vec3::Y.cross(away), sway(d)) * upright(p.up);
        cymbal(&mut moved(s, p.at, turn), p.radius, BRONZE * if d == Drum::Ride { 0.88 } else { 1.0 }, 1.0);
        let m = p.at + p.up * (0.075 * p.radius + 0.018);
        let mut own = moved(s, m, upright(p.up));
        own.turned(Vec3::ZERO, Quat::IDENTITY, [1.0; 2], &[(0.0, 0.0), (0.015, 0.0), (0.014, 0.010), (0.0, 0.012)], 0.004, v(0.05, 0.05, 0.05), FELT);
        own.turned(Vec3::ZERO, Quat::IDENTITY, [1.0; 2], &[(0.0, -0.034), (0.013, -0.034), (0.016, -0.024), (0.0, -0.024)], 0.004, v(0.05, 0.05, 0.05), FELT);
        own.pipe(&[v(0.0, -0.05, 0.0), v(0.0, 0.040, 0.0)], 0.0030, STEEL, CHROME);
        own.block(v(-0.016, 0.014, -0.003), v(0.016, 0.026, 0.003), 0.003, STEEL, CHROME);
        let foot = p.at + away * 0.16;
        stand(s, v(foot.x, 0.0, foot.z), m - p.up * 0.045, 0.3 + p.at.x);
    }
    hat(s, kit, &piece(Drum::Hat), sway(Drum::Hat), now.pedals[0]);
}

/// The big one lies on its side, its beater swings from the pedal.
fn kick(s: &mut impl Build, kit: &Kit, p: &Piece, shell: impl Fn(Vec3) -> Vec3, down: f32) {
    let deep = 0.42;
    let turn = Quat::from_mat3(&Mat3::from_cols(Vec3::X, Vec3::NEG_Z, Vec3::Y));
    let (r, at) = (p.radius, p.at.with_y(p.radius + 0.013));
    let hoop = v(0.22, 0.020, 0.012);
    let patch = |p: Vec3| {
        let q = p.length();
        v(0.70, 0.69, 0.65) * if q < 0.045 { 0.12 } else { 1.0 - 0.10 * noise(p * 20.0) }
    };
    let front = move |p: Vec3| {
        let ring = ((p.length() / r - 0.80) / 0.012).abs();
        if ring < 1.0 { v(0.30, 0.03, 0.02) } else { v(0.62, 0.58, 0.48) * (0.95 + 0.08 * noise(p * 9.0)) }
    };
    drum(&mut moved(s, at, turn), r, deep, 10, shell, Some(hoop), patch, front);
    for x in [-1.0f32, 1.0] {
        let on = at + v(x * r * 0.80, -r * 0.55, 0.32);
        s.pipe(&[on, on.lerp(v(at.x + x * (r + 0.10), 0.01, at.z + 0.44), 0.6), v(at.x + x * (r + 0.10), 0.010, at.z + 0.44)], 0.0055, STEEL, CHROME);
    }
    // The pedal: plate, board, posts, and the beater on its axle.
    let (heel, toe) = (kit.pedals[1] - Vec3::Z * 0.16, kit.pedals[1] + Vec3::Z * 0.09);
    board(s, heel, toe, down);
    let axle = v(toe.x, 0.245, at.z - 0.085);
    for x in [-0.055, 0.055] {
        s.pipe(&[v(axle.x + x, 0.012, axle.z), axle + Vec3::X * x + Vec3::Y * 0.01], 0.0075, STEEL * 0.9, Stuff::Metal { rough: 0.2 });
    }
    s.pipe(&[axle - Vec3::X * 0.062, axle + Vec3::X * 0.062], 0.0052, STEEL, CHROME);
    // At rest it hangs back; down it meets the skin.
    let rod = 0.200f32;
    let there = ((0.085 - 0.021) / rod).asin();
    let a = there - (1.0 - down) * 0.85;
    let way = v(0.0, a.cos(), a.sin());
    s.pipe(&[axle - way * 0.03, axle + way * rod], 0.0030, STEEL, CHROME);
    let felt = Quat::from_rotation_arc(Vec3::Y, v(0.0, -a.sin(), a.cos()));
    s.turned(axle + way * rod, felt, [1.0; 2], &[(0.0, -0.020), (0.021, -0.018), (0.024, 0.0), (0.021, 0.018), (0.0, 0.021)], 0.008, v(0.52, 0.48, 0.40), FELT);
    s.pipe(&[axle + v(0.0, 0.016, -0.004), board_end(toe, down)], 0.0036, STEEL * 0.8, Stuff::Metal { rough: 0.35 });
}

fn board_end(toe: Vec3, down: f32) -> Vec3 {
    toe.with_y(0.038 + 0.075 * (1.0 - down))
}

/// A foot board that turns about its heel.
fn board(s: &mut impl Build, heel: Vec3, toe: Vec3, down: f32) {
    let end = board_end(toe, down);
    let from = heel.with_y(0.022);
    let long = from.distance(end);
    let z = (end - from).normalize();
    let x = Vec3::Y.cross(z).normalize();
    let turn = Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z));
    let mut own = moved(s, from, turn);
    own.block(v(-0.040, -0.004, -0.02), v(0.040, 0.0035, long), 0.0030, STEEL * 0.75, Stuff::Metal { rough: 0.30 });
    for k in 0..9 {
        let at = 0.05 + 0.021 * k as f32;
        own.pipe(&[v(-0.026, 0.0036, at), v(0.026, 0.0036, at)], 0.0016, STEEL * 0.6, Stuff::Metal { rough: 0.4 });
    }
    s.block(v(heel.x - 0.047, 0.0, heel.z - 0.03), v(heel.x + 0.047, 0.010, toe.z + 0.05), 0.004, STEEL * 0.6, Stuff::Metal { rough: 0.35 });
}

fn hat(s: &mut impl Build, kit: &Kit, p: &Piece, sway: f32, shut: f32) {
    let foot = v(p.at.x, 0.0, p.at.z + 0.02);
    stand(s, foot, p.at - Vec3::Y * 0.05, 0.9);
    let gap = 0.004 + 0.022 * (1.0 - shut);
    let low = p.at - Vec3::Y * 0.004;
    cymbal(&mut moved(s, p.at, Quat::from_rotation_x(sway + 0.02 * (1.0 - shut))), p.radius, BRONZE, 1.0);
    cymbal(&mut moved(s, low - Vec3::Y * gap, Quat::from_rotation_x(PI)), p.radius, BRONZE * 0.92, 1.0);
    let up = p.at + Vec3::Y * (0.075 * p.radius);
    s.pipe(&[p.at - Vec3::Y * 0.08, up + Vec3::Y * 0.16], 0.0030, STEEL, CHROME);
    s.turned(up + Vec3::Y * 0.018, Quat::IDENTITY, [1.0; 2], &[(0.0, 0.0), (0.012, 0.0), (0.012, 0.022), (0.007, 0.034), (0.0, 0.034)], 0.003, STEEL, CHROME);
    let (heel, toe) = (kit.pedals[0] - Vec3::Z * 0.16, kit.pedals[0] + Vec3::Z * 0.09);
    board(s, heel, toe, shut);
    s.pipe(&[board_end(toe, shut), v(foot.x, 0.16, foot.z)], 0.0034, STEEL * 0.8, Stuff::Metal { rough: 0.35 });
}

/// A drumstick: hickory with a shoulder and an acorn tip, a little worn.
pub fn stick(s: &mut impl Build, it: &Stick) {
    let way = (it.tip - it.grip).normalize();
    let side = way.any_orthonormal_vector();
    let over = way.cross(side);
    let r = Stick::RADIUS;
    // From the butt to the tip.
    let line = [
        (-0.1312, 0.35), (-0.130, 0.75), (-0.127, 0.95), (-0.122, 1.0), (-0.05, 1.0), (0.05, 1.0), (0.13, 1.0), (0.18, 0.93), (0.225, 0.68), (0.250, 0.48), (0.2585, 0.44),
        (0.2615, 0.60), (0.2655, 0.74), (0.2695, 0.72), (0.2730, 0.50), (0.2748, 0.22),
    ];
    let rings: Vec<Vec<Vec3>> = line
        .iter()
        .map(|(a, k)| (0..18).map(|i| i as f32 / 18.0 * TAU).map(|t| it.grip + way * *a + (side * t.cos() + over * t.sin()) * (r * k)).collect())
        .collect();
    let c = |p: Vec3| {
        let a = (p - it.grip).dot(way);
        let used = f32::from((0.10..0.21).contains(&a)) * noise((p - it.grip) * 300.0);
        let q = (p - it.grip - way * a) * 400.0 + way * a * 14.0;
        v(0.56, 0.35, 0.16) * (0.86 + 0.24 * noise(q) - 0.35 * used)
    };
    loft(s, &rings, c, Stuff::Solid { rough: 0.38, coat: 0.7 });
}

#[cfg(test)]
mod tests {
    use super::super::things::Build;
    use super::*;

    #[derive(Default)]
    struct Points(Vec<Vec3>, bool);
    impl Build for Points {
        fn add(&mut self, at: &[Vec3], normals: &[Vec3], colours: &[Vec3], tris: &[[u32; 3]], _: Stuff) {
            assert!(at.len() == normals.len() && at.len() == colours.len());
            assert!(tris.iter().flatten().all(|i| (*i as usize) < at.len()));
            for (what, all) in [("points", at), ("normals", normals), ("colours", colours)] {
                if let Some(i) = all.iter().position(|p| !p.is_finite()) {
                    panic!("{what} {i} of {}: {}, near {:?}", all.len(), all[i], at[i.saturating_sub(1)]);
                }
            }
            self.0.extend(at);
            self.1 = true;
        }
    }

    /// What is struck, pressed and plucked is where the players reach for it.
    #[test]
    fn everything_is_where_it_is_played() {
        let it = Piano { top: 0.725, front: 0.385 };
        let mut keys = vec![0.0; 88];
        keys[60 - 21] = Piano::DIP;
        let mut s = Points::default();
        piano(&mut s, &it, &keys, [0.0, 1.0]);
        let high = |s: &Points, k: u8| {
            let near = |p: &&Vec3| (p.x - Piano::across(k)).abs() < 0.008 && p.z > it.front - 0.002 && p.z < it.front + 0.03;
            s.0.iter().filter(near).map(|p| p.y).fold(0.0, f32::max)
        };
        assert!((high(&s, 62) - it.top).abs() < 0.001, "{}", high(&s, 62));
        assert!((high(&s, 60) - it.top + Piano::DIP).abs() < 0.002, "{}", high(&s, 60));

        let kit = Kit::new(1.0);
        let mut s = Points::default();
        drums(&mut s, &kit, &Struck { sway: [0.0; 9], pedals: [1.0, 1.0] });
        for p in kit.pieces.iter().filter(|p| !matches!(p.drum, Drum::Kick)) {
            let up = p.up.normalize();
            // Cymbals rise to their middle.
            let dome = |far: f32| if p.drum.is_cymbal() { 0.075 * p.radius * (1.0 - (far / p.radius).powi(2)) } else { 0.0 };
            let off = |q: Vec3| (q.reject_from_normalized(up).length(), q.dot(up));
            let on = s.0.iter().map(|q| off(*q - p.at)).filter(|o| o.0 > 0.55 * p.radius && o.0 < 0.8 * p.radius).map(|o| (o.1 - dome(o.0)).abs()).fold(1.0, f32::min);
            assert!(on < 0.002, "{:?} {on}", p.drum);
        }
        let mut s = Points::default();
        guitar(&mut s, Vec3::ZERO, Quat::IDENTITY, &[Some((0.1, 0.8, 5)), None, None, None, None, Some((0.4, 0.5, 0))]);
        assert!(s.0.iter().all(|p| p.x > -0.19 && p.x < 0.88 && p.y.abs() < 0.20));
        stool(&mut s, 0.5);
        bench(&mut s, 0.5);
        footstool(&mut s, v(0.1, 0.13, 0.4));
        stick(&mut s, &Stick { grip: Vec3::ZERO, tip: Vec3::X * Stick::AHEAD });
    }
}
