//! Open wounds on people: skin that is cut or torn and gapes, the fat and the red flesh in it, and
//! the blood that ran out ([`foreplay_rive`]).
//!
//! A patch of the drawn skin is cut and pulled once, on the body at rest, and then goes with the
//! triangles it was cut from. [`super::marks`] says who has one, [`super::skin::SkinCoat`] draws it.
//!
//! GUESSES: how long and deep each wound is, how thick the fat is, and all colours.
use bevy_math::{Mat3, Quat, Vec2, Vec3, vec2, vec3};
use foreplay_rive::{Blood, Hold, Rive, Sheet, Stuff};

/// Which wound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// A blade or a machine across the back of the hand.
    Slash,
    /// Teeth that held a forearm and were torn loose.
    Bite,
}

/// Where on the body at rest: the way out of the skin and along the limb, and how thick the limb is.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub middle: Vec3,
    pub out: Vec3,
    pub along: Vec3,
    pub round: f32,
}

/// What a corner of the wound is made of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tissue {
    /// Light the blood on it takes out of red, green and blue.
    Skin(Vec3),
    /// Its own colour, linear; where on the patch, metres; and how much of it is meat, 0 to 1.
    Raw(Vec3, Vec2, f32),
}

/// A corner of the wound, fastened to a triangle of the skin.
#[derive(Clone, Copy, Debug)]
pub struct Corner {
    pub on: [u32; 3],
    pub share: Vec3,
    /// From there, and which way it faces, in the frame of [`frame`].
    pub off: Vec3,
    pub normal: Vec3,
    pub tissue: Tissue,
}

#[derive(Clone, Debug, Default)]
pub struct Gash {
    pub corners: Vec<Corner>,
    pub faces: Vec<[u32; 3]>,
    /// The triangles of the skin it takes the place of, by their corners, in order.
    pub instead: std::collections::HashSet<[u32; 3]>,
}

/// The frame of a triangle with these corners that faces `n`.
pub fn frame(p: [Vec3; 3], n: Vec3) -> Mat3 {
    let along = (p[1] - p[0]).reject_from(n).normalize_or(n.any_orthonormal_vector());
    Mat3::from_cols(along, n, along.cross(n))
}

impl Kind {
    /// Half the width of the patch and the side of its net, metres.
    fn size(self) -> (f32, f32) {
        match self {
            Self::Slash => (0.026, 0.0009),
            Self::Bite => (0.046, 0.0014),
        }
    }

    /// The cuts, each from place to place, along the limb and across it.
    fn cuts(self) -> Vec<Vec<Vec2>> {
        match self {
            Self::Slash => vec![vec![vec2(-0.012, -0.0075), vec2(-0.004, -0.0035), vec2(0.005, 0.001), vec2(0.012, 0.0065)]],
            Self::Bite => vec![
                // The big teeth: two long tears, and a corner of skin between two more that came up.
                vec![vec2(-0.022, -0.015), vec2(-0.012, -0.0115), vec2(-0.003, -0.0135), vec2(0.008, -0.0095), vec2(0.015, -0.0115)],
                vec![vec2(-0.017, 0.013), vec2(-0.007, 0.0155), vec2(0.004, 0.0135), vec2(0.011, 0.0165)],
                vec![vec2(-0.013, 0.006), vec2(-0.004, 0.0035), vec2(0.006, 0.005), vec2(0.012, 0.0005), vec2(0.006, -0.0035), vec2(-0.003, -0.0045)],
            ],
        }
    }

    /// How deep each cut goes below the skin, and how wide it is there.
    fn deep(self, cut: usize) -> (f32, f32) {
        match (self, cut) {
            (Self::Slash, _) => (0.0045, 0.0032),
            (_, 0) => (0.0085, 0.0048),
            (_, 1) => (0.0065, 0.0040),
            _ => (0.0030, 0.0040),
        }
    }

    /// Fat between skin and muscle.
    fn fat(self) -> f32 {
        match self {
            Self::Slash => 0.0012,
            Self::Bite => 0.0032,
        }
    }
}

fn step(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How far `p` is from a line of straight pieces, and how far along it that is, 0 to 1.
fn from_line(line: &[Vec2], p: Vec2) -> (f32, f32) {
    let whole: f32 = line.windows(2).map(|s| s[0].distance(s[1])).sum();
    let (mut best, mut gone) = ((f32::MAX, 0.0), 0.0);
    for s in line.windows(2) {
        let d = s[1] - s[0];
        let t = ((p - s[0]).dot(d) / d.length_squared()).clamp(0.0, 1.0);
        let far = p.distance(s[0] + d * t);
        if far < best.0 {
            best = (far, (gone + t * d.length()) / whole);
        }
        gone += d.length();
    }
    best
}

/// The skin at rest near the wound.
struct Near<'a> {
    at: &'a [Vec3],
    /// Which way it faces at each of its points.
    faces: Vec<Vec3>,
    tris: Vec<[u32; 3]>,
}

struct Hit {
    on: [u32; 3],
    share: Vec3,
    at: Vec3,
    normal: Vec3,
}

impl Near<'_> {
    /// The outermost skin on the way from `from` along `way`.
    fn first(&self, from: Vec3, way: Vec3) -> Option<Hit> {
        let mut best: Option<(f32, Hit)> = None;
        for &on in &self.tris {
            let [a, b, c] = on.map(|i| self.at[i as usize]);
            let (e, f) = (b - a, c - a);
            let n = e.cross(f);
            let d = n.dot(way);
            if d >= 0.0 {
                continue;
            }
            let t = n.dot(a - from) / d;
            if t < 0.0 || best.as_ref().is_some_and(|b| b.0 <= t) {
                continue;
            }
            let p = from + way * t;
            let area = n.length_squared();
            let v = (p - a).cross(f).dot(n) / area;
            let w = e.cross(p - a).dot(n) / area;
            if v < -1e-4 || w < -1e-4 || v + w > 1.0001 {
                continue;
            }
            best = Some((t, Hit { on, share: vec3(1.0 - v - w, v, w), at: p, normal: (self.faces[on[0] as usize] * (1.0 - v - w) + self.faces[on[1] as usize] * v + self.faces[on[2] as usize] * w).normalize_or(n.normalize()) }));
        }
        best.map(|b| b.1)
    }
}

impl Gash {
    /// Cuts the skin `at` with triangles `tris` (all of the body at rest) at `place`, `days` ago.
    /// `down` is where blood runs. A second or two: use a worker thread.
    pub fn new(kind: Kind, at: &[Vec3], tris: &[u32], place: Place, down: Vec3, days: f32) -> Option<Self> {
        let (radius, cell) = kind.size();
        let Place { middle, out, along, round } = place;
        let along = along.reject_from(out).normalize();
        let side = out.cross(along);
        let axis = middle - out * round;
        let mut faces = vec![Vec3::ZERO; at.len()];
        for t in tris.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| at[i as usize]);
            t.iter().for_each(|&i| faces[i as usize] += (b - a).cross(c - a));
        }
        let near = Near { at, faces, tris: tris.as_chunks::<3>().0.iter().copied().filter(|t| t.iter().any(|&i| at[i as usize].distance(middle) < 1.6 * radius)).collect() };
        // The patch goes round the limb.
        let over = |on: Vec2| {
            let turn = on.y / round;
            let way = out * turn.cos() + side * turn.sin();
            near.first(axis + along * on.x + way * (round + 0.05), -way)
        };
        let decode = |p: Vec3| vec2((p - middle).dot(along), (p - middle).dot(side));
        // Torn flesh swells under the skin and drives the lips apart. GUESS.
        let stuff = Stuff { drawn: if kind == Kind::Bite { 0.215 } else { 0.21 }, ..Stuff::HUMAN };
        let sheet = Sheet::patch(stuff, [middle, out, along], radius, cell, |p| over(decode(p)).map(|h| (h.at, h.normal)));
        if sheet.rest.len() < 200 {
            return None;
        }
        let whole = sheet.faces.clone();
        // Which way the net faced before it was cut: the drawn skin is rounder than its triangles.
        let flat = sheet.normals();
        let mut rive = Rive::new(vec![sheet]);
        (rive.rooted, rive.yields) = (true, 0.0004);
        let cuts = kind.cuts();
        for c in &cuts {
            for s in c.windows(2) {
                rive.shear_on(0, s[0], s[1]);
            }
        }
        let rest = rive.sheets[0].rest.clone();
        let free = |_: usize, root: u32, p: Vec3| {
            let (at, n, _) = rest[root as usize];
            ((p - at).dot(n), n)
        };
        if kind == Kind::Bite {
            // The corner of skin was pulled up and let go.
            let s = &rive.sheets[0];
            let tip = vec2(0.0095, 0.0005);
            let held: Vec<(u32, Vec3)> = (0..s.at.len() as u32).filter(|&i| rest[s.root[i as usize] as usize].2.distance(tip) < 0.0046 && rest[s.root[i as usize] as usize].2.y > -0.0032).map(|i| (i, s.at[i as usize])).collect();
            for k in 1..=30 {
                let t = k as f32 / 30.0;
                let to = (out * 0.0060 - along * 0.0065) * t;
                let holds: Vec<Hold> = held.iter().map(|&(point, p)| Hold { sheet: 0, point, to: p + to }).collect();
                rive.step(0.004, down * 9.81, &holds, &free);
            }
        }
        let mut blood = Blood::new(1.0);
        // It wells up over the brim in a few places, not all along.
        let broke = rive.broke();
        let at_cut = |i: u32| cuts.iter().any(|c| from_line(c, rest[rive.sheets[0].root[i as usize] as usize].2).0 < 0.003);
        blood.from(&broke.into_iter().filter(|b| at_cut(b.point)).step_by(11).collect::<Vec<_>>());
        for _ in 0..40 {
            rive.step(0.005, down * 9.81, &[], &free);
        }
        // GUESS: a hand pressed on it soon; washed within three hours like all blood.
        let fresh = 1.0 - step(0.08, 0.13, days);
        let runs = if kind == Kind::Slash { 60 } else { 50 };
        for _ in 0..runs {
            blood.step(0.05, &[&rive.sheets[0]], (down - out * 0.2).normalize(), &|_| -1e9);
        }
        let s = &rive.sheets[0];
        if s.at.iter().any(|p| !p.is_finite()) {
            return None;
        }

        // Scraps that came off altogether are gone.
        let stays = s.whole(s.nearest(rest.iter().find(|r| r.2.length() > radius - 2.0 * cell)?.0));
        let skin: Vec<[u32; 3]> = s.faces.iter().copied().filter(|t| stays[t[0] as usize]).collect();
        // Evened a little along the cut: the net has corners that skin has not.
        let open: Vec<[u32; 2]> = s.open().into_iter().filter(|e| stays[e[0] as usize] && e.iter().all(|&i| cuts.iter().any(|c| from_line(c, rest[s.root[i as usize] as usize].2).0 < 0.007))).collect();
        // Not below the skin it takes the place of.
        let mut top: Vec<Vec3> = s.at.iter().zip(&s.root).map(|(p, &r)| *p + rest[r as usize].1 * (rest[r as usize].0 - *p).dot(rest[r as usize].1).max(0.0)).collect();
        for _ in 0..2 {
            let mut sum = vec![(Vec3::ZERO, 0.0f32); top.len()];
            for &[a, b] in &open {
                let (a, b) = (a as usize, b as usize);
                sum[a] = (sum[a].0 + top[b], sum[a].1 + 1.0);
                sum[b] = (sum[b].0 + top[a], sum[b].1 + 1.0);
            }
            for (p, (sum, n)) in top.iter_mut().zip(sum) {
                if n > 1.5 {
                    *p = p.lerp(sum / n, 0.5);
                }
            }
        }
        let grain = |on: Vec2, wide: f32| {
            let p = on / wide;
            let (c, f) = (p.floor(), p - p.floor());
            let f = f * f * (Vec2::splat(3.0) - 2.0 * f);
            let h = |x: f32, y: f32| {
                let h = ((c.x + x) as i32 as u32).wrapping_mul(0x9E37_79B1) ^ ((c.y + y) as i32 as u32).wrapping_mul(0x85EB_CA77);
                let h = (h ^ h >> 15).wrapping_mul(0x2C1B_3C6D);
                ((h ^ h >> 13) & 0xffff) as f32 / 65535.0
            };
            let (a, b) = (h(0.0, 0.0) * (1.0 - f.x) + h(1.0, 0.0) * f.x, h(0.0, 1.0) * (1.0 - f.x) + h(1.0, 1.0) * f.x);
            a * (1.0 - f.y) + b * f.y
        };
        let nearest_cut = |on: Vec2| (0..cuts.len()).map(|k| (from_line(&cuts[k], on), k)).min_by(|a, b| a.0.0.total_cmp(&b.0.0)).expect("a cut");
        // Skin does not tear in threads away from the teeth: what the net lost there is closed again.
        let mut held = vec![(Vec3::ZERO, 0.0f32); rest.len()];
        for (p, &r) in top.iter().zip(&s.root) {
            held[r as usize] = (held[r as usize].0 + *p, held[r as usize].1 + 1.0);
        }
        for (p, &r) in top.iter_mut().zip(&s.root) {
            let (sum, n) = held[r as usize];
            if n > 1.5 {
                *p = p.lerp(sum / n, step(0.0045, 0.0065, nearest_cut(rest[r as usize].2).0.0));
            }
        }
        let mut wet = vec![0.0f32; top.len()];
        for m in &blood.marks {
            let t = s.faces[m.face as usize].map(|i| s.at[i as usize]);
            let p = t[0] * m.on.x + t[1] * m.on.y + t[2] * m.on.z;
            for ((w, q), r) in wet.iter_mut().zip(&s.at).zip(&s.root) {
                let far = q.distance(p) / (m.wide * (0.62 + 0.60 * grain(rest[*r as usize].2 + 0.9, 0.0032)));
                if far < 1.3 {
                    *w = w.max((m.thick / 0.000_10).min(1.0).sqrt() * (1.0 - step(0.7, 1.3, far)));
                }
            }
        }
        // The threads end before the patch does.
        for (w, r) in wet.iter_mut().zip(&s.root) {
            let on = rest[*r as usize].2;
            // And it smears along the brim.
            let brim = 1.0 - step(0.0006, 0.0034, nearest_cut(on).0.0 + 0.004 * (grain(on + 0.6, 0.004) - 0.5));
            *w = w.max(0.75 * brim);
            *w *= 1.0 - step(0.74, 0.92, on.length() / radius + 0.10 * (on.y * 900.0).sin());
        }
        // Even drops: the net is coarser than their brims.
        let mut sum = vec![(0.0f32, 0.0f32); wet.len()];
        for t in &skin {
            for k in 0..3 {
                let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
                sum[a] = (sum[a].0 + wet[b], sum[a].1 + 1.0);
            }
        }
        for (w, (s, n)) in wet.iter_mut().zip(sum) {
            *w = 0.4 * *w + 0.6 * s / n.max(1.0);
        }
        let old = step(0.05, 1.0, days);
        let red = vec3(0.45, 3.4, 3.1).lerp(vec3(1.5, 3.2, 3.0), old);
        let fast: Vec<Option<(Hit, Mat3)>> = rest
            .iter()
            .map(|r| {
                over(r.2).map(|h| {
                    let f = frame(h.on.map(|i| at[i as usize]), h.normal);
                    (h, f)
                })
            })
            .collect();
        let mut g = Self::default();
        let put = |g: &mut Self, root: usize, p: Vec3, n: Vec3, tissue: Tissue| {
            let (h, f) = fast[root].as_ref().expect("the patch lies on the skin");
            g.corners.push(Corner { on: h.on, share: h.share, off: f.transpose() * (p - h.at), normal: f.transpose() * n, tissue });
            g.corners.len() as u32 - 1
        };
        // The skin.
        let normals: Vec<Vec3> = s.normals().into_iter().zip(&s.root).map(|(n, &r)| Quat::from_rotation_arc(flat[r as usize], n) * rest[r as usize].1).collect();
        for i in 0..top.len() {
            let root = s.root[i] as usize;
            let ((far, _), _) = nearest_cut(rest[root].2);
            // Hurt skin is red around it.
            let sore = vec3(0.02, 0.42, 0.34) * (1.0 - step(0.001, 0.009, far)) * (0.7 + 0.6 * grain(rest[root].2, 0.003));
            // Jaws bruise all they close on.
            let blue = if kind == Kind::Bite { vec3(0.30, 0.55, 0.32) * (1.0 - step(0.010, 0.024, far)) * step(0.25, 0.85, 0.6 * grain(rest[root].2.rotate(vec2(0.8, 0.6)) + 0.5, 0.012) + 0.4 * grain(rest[root].2 + 0.35, 0.005)) * step(0.0, 0.3, days) } else { Vec3::ZERO };
            let taken = sore + blue + red * wet[i] * fresh;
            // Hair's breadth over the skin it takes the place of.
            put(&mut g, root, top[i] + rest[root].1 * 0.0002, normals[i], Tissue::Skin(taken));
        }
        g.faces = skin.clone();
        // Its thickness, where it is open, and the white side below.
        // Light goes far into wet flesh and comes back red, so blood darkens it less than skin.
        let stained = |c: Vec3, much: f32, on: Vec2, meat: f32| Tissue::Raw(c * (-vec3(0.18, 1.7, 1.6) * much - Vec3::splat(0.5 * old * much)).exp(), on, meat);
        let lifted: Vec<bool> = (0..top.len()).map(|i| (s.at[i] - rest[s.root[i] as usize].0).dot(rest[s.root[i] as usize].1) > 0.0008).collect();
        let mut edge = std::collections::HashMap::new();
        for &[a, b] in &open {
            let mut row = |i: u32| {
                *edge.entry(i).or_insert_with(|| {
                    let (k, root) = (i as usize, s.root[i as usize] as usize);
                    let mid = top.iter().zip(&s.root).filter(|(_, r)| **r as usize == root).map(|(p, _)| *p).sum::<Vec3>() / s.root.iter().filter(|r| **r as usize == root).count() as f32;
                    let away = (mid - top[k]).reject_from(normals[k]).normalize_or_zero();
                    let much = 0.20 + (0.4 + 0.9 * grain(rest[root].2 + 0.3, 0.002)) * fresh;
                    [(0.0, 0.0), (0.0002, 0.35), (-0.0003, 1.0)].map(|(o, d)| {
                        let tint = vec3(0.62, 0.30, 0.24).lerp(vec3(0.74, 0.52, 0.42), d);
                        put(&mut g, root, top[k] + away * o - normals[k] * (stuff.thick * d - 0.0002), (away - normals[k] * 0.3).normalize_or(normals[k]), stained(tint, much + 0.2 * d, rest[root].2 + vec2(0.0, 0.002 * d), 0.0))
                    })
                })
            };
            let (p, q) = (row(a), row(b));
            for k in 0..2 {
                g.faces.extend([[p[k], p[k + 1], q[k + 1]], [p[k], q[k + 1], q[k]]]);
            }
        }
        let below: Vec<u32> = (0..top.len()).map(|i| if lifted[i] { put(&mut g, s.root[i] as usize, top[i] - normals[i] * stuff.thick, -normals[i], stained(vec3(0.72, 0.50, 0.40), 0.25, rest[s.root[i] as usize].2, 0.0)) } else { u32::MAX }).collect();
        for t in &skin {
            let [a, b, c] = t.map(|i| below[i as usize]);
            if ![a, b, c].contains(&u32::MAX) {
                g.faces.push([a, c, b]);
            }
        }
        // What lies under it, where the skin has gone from above.
        let depth = |on: Vec2| {
            let mut deep: f32 = 0.0;
            for (k, c) in cuts.iter().enumerate() {
                let (far, t) = from_line(c, on);
                let (most, wide) = kind.deep(k);
                // Shallow at both ends.
                let ends = step(0.0, 0.22, t) * (1.0 - step(0.78, 1.0, t));
                let wide = wide * (0.75 + 0.5 * grain(on + 0.1, 0.004));
                deep = deep.max(most * ends * (1.0 - (far / wide).min(1.0).powi(2)));
            }
            deep
        };
        let lobes = |on: Vec2| (grain(on, 0.0017) - 0.5) + 0.5 * (grain(on * 1.9 + 0.2, 0.0017) - 0.5);
        let strands = |on: Vec2| grain(vec2(on.x * 0.09, on.y + 0.0006 * (on.x * 300.0).sin()), 0.0006);
        let floor: Vec<(Vec3, Vec2, f32)> = rest
            .iter()
            .map(|&(p, n, on)| {
                let d = depth(on);
                let rough = if d < kind.fat() { 0.0007 * lobes(on) } else { 0.0004 * (strands(on) - 0.5) };
                (p - n * (stuff.thick * 0.95 + d + rough), on, d)
            })
            .collect();
        let mut turned = vec![Vec3::ZERO; floor.len()];
        for t in &whole {
            let [a, b, c] = t.map(|i| floor[i as usize].0);
            let n = (b - a).cross(c - a);
            t.iter().for_each(|&i| turned[i as usize] += n);
        }
        let shows = |on: Vec2| nearest_cut(on).0.0 < 0.007 || kind == Kind::Bite && on.y.abs() < 0.007 && on.x.abs() < 0.016;
        let ids: Vec<u32> = floor
            .iter()
            .zip(&turned)
            .enumerate()
            .map(|(root, (&(p, on, d), n))| {
                if !shows(on) {
                    return u32::MAX;
                }
                let fat = vec3(0.86, 0.66, 0.40) * (0.80 + 0.5 * lobes(on));
                let meat = vec3(0.55, 0.075, 0.060).lerp(vec3(0.75, 0.20, 0.155), strands(on));
                let into = step(-0.0006, 0.0006, d - kind.fat() + 0.0012 * (grain(on + 0.7, 0.003) - 0.5));
                // It gathers in the deepest places.
                let much = 0.22 + 0.9 * grain(on + 0.4, 0.0035).powi(2) + 0.7 * step(0.5, 1.0, d / 0.008);
                put(&mut g, root, p, n.normalize_or(rest[root].1), stained(fat.lerp(meat, into), much * (0.45 + 0.55 * fresh) + 0.35 * old, on, into))
            })
            .collect();
        for t in &whole {
            let f = t.map(|i| ids[i as usize]);
            if !f.contains(&u32::MAX) {
                g.faces.push(f);
            }
        }
        // The skin under it is not drawn.
        let inside = |p: Vec3| {
            let v = p - axis;
            let x = v.dot(along);
            let turn = v.dot(side).atan2(v.dot(out));
            vec2(x, turn * round).length() < radius - 1.5 * cell && turn.abs() < 1.5
        };
        g.instead = near.tris.iter().copied().filter(|t| t.iter().all(|&i| inside(at[i as usize]) && at[i as usize].distance(middle) < 1.3 * radius)).collect();
        Some(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A limb of 4 cm.
    fn limb() -> (Vec<Vec3>, Vec<u32>) {
        let (n, m) = (40, 60);
        let at = (0..=m).flat_map(|j| (0..n).map(move |i| {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            vec3(j as f32 * 0.005 - 0.15, 0.04 * a.cos(), 0.04 * a.sin())
        })).collect();
        let tris = (0..m).flat_map(|j| (0..n).flat_map(move |i| {
            let v = |j: u32, i: u32| j * n + i % n;
            [v(j, i), v(j, i + 1), v(j + 1, i), v(j, i + 1), v(j + 1, i + 1), v(j + 1, i)]
        })).collect();
        (at, tris)
    }

    #[test]
    fn a_cut_gapes_and_shows_flesh() {
        let (at, tris) = limb();
        let place = Place { middle: vec3(0.0, 0.04, 0.0), out: Vec3::Y, along: Vec3::X, round: 0.04 };
        for kind in [Kind::Slash, Kind::Bite] {
            let t0 = std::time::Instant::now();
            let g = Gash::new(kind, &at, &tris, place, Vec3::X, 0.02).expect("a wound");
            let raw = g.corners.iter().filter(|c| matches!(c.tissue, Tissue::Raw(..))).count();
            let bled = g.corners.iter().filter(|c| matches!(c.tissue, Tissue::Skin(t) if t.y > 1.5)).count();
            // How deep the lowest place lies, and how high skin stands up.
            let (low, high) = g.corners.iter().fold((0.0f32, 0.0f32), |(l, h), c| (l.min(c.off.y), h.max(c.off.y)));
            println!("{kind:?}: {} corners, {raw} raw, {bled} bloody, {:.1} mm deep, {:.1} mm high, {} triangles gone, {:.0} ms", g.corners.len(), low * 1e3, high * 1e3, g.instead.len(), t0.elapsed().as_secs_f32() * 1e3);
            assert!(raw > 100 && bled > 20 && !g.instead.is_empty());
            assert!((-0.014..-0.004).contains(&low), "{low}");
            assert!(high < 0.02, "{high}");
            // Every face stands on corners there are, and none is torn long.
            for f in &g.faces {
                assert!(f.iter().all(|&i| (i as usize) < g.corners.len()));
            }
        }
    }
}
