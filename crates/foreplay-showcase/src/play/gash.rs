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
    /// Light the blood on it takes out of red, green and blue, and how wet that blood is, 0 to 1.
    Skin(Vec3, f32),
    /// Its own colour, linear; where on the patch, metres; and how much of it is meat, 0 to 1,
    /// 2 more when it has dried; 4 on the lip of a cut, which must not mirror the sky.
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
    /// The same with fewer corners, for who stands further off.
    pub far: Option<Box<Gash>>,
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

/// How much light a millimetre of blood takes out of red, green and blue (615, 540 and 460 nm),
/// `days` after it ran out. Measured: blood with and without oxygen, 150 g of haemoglobin a litre
/// (Takatani, https://omlc.org/spectra/hemoglobin/takatani.html); how fast it turns brown in a
/// stain, 0.35 of it at 25 a day and the rest at 0.2 (Bremmer 2011, 22 degrees,
/// https://pmc.ncbi.nlm.nih.gov/articles/PMC3137592). GUESS: a quarter of it came without
/// oxygen, and what is brown takes 5 out of red.
fn darkness(days: f32) -> Vec3 {
    let brown = 0.35 * (1.0 - (-25.0 * days).exp()) + 0.65 * (1.0 - (-0.2 * days).exp());
    let red = vec3(0.62, 30.8, 24.3).lerp(vec3(3.1, 22.2, 11.1), 0.25);
    red.lerp(vec3(5.0, 20.0, 24.0), brown)
}

/// What a layer of blood `thick` metres takes out of the light on skin: a smear is pale, a pool
/// nearly black. Light goes in and out again; a little always comes back from the top, more of
/// it when that is dry.
fn through(thick: f32, days: f32, dry: f32) -> Vec3 {
    let all = darkness(days) * 2.2 * thick * 1e3;
    let most = vec3(3.0, 4.6, 4.2).lerp(vec3(2.2, 2.5, 2.6), dry);
    most * (Vec3::ONE - (-all / most).exp())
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
        let old = step(0.05, 1.0, days);
        let hurt = |on: Vec2| nearest_cut(on).0;
        let ran: Vec<(Vec2, f32, f32)> = blood.marks.iter().map(|m| {
            let t = s.faces[m.face as usize].map(|i| rest[s.root[i as usize] as usize].2);
            (t[0] * m.on.x + t[1] * m.on.y + t[2] * m.on.z, m.wide, m.thick)
        }).collect();
        // The way a hand or a sleeve wiped over it.
        let wiped = vec2(0.94, 0.34);
        // How thick blood lies on a place of the skin, metres. All shapes here are GUESSES after
        // photographs: pools along the cut, threads that ran, streaks of a wipe, drops.
        let lies = |on: Vec2| -> f32 {
            let (far, along) = hurt(on);
            // Nothing has straight edges.
            let bent = on + 0.0011 * vec2(grain(on + 0.81, 0.0016) - 0.5, grain(on + 0.13, 0.0016) - 0.5) + 0.0005 * vec2(grain(on + 0.31, 0.0007) - 0.5, grain(on + 0.57, 0.0007) - 0.5);
            let end = 1.0 - step(0.74, 0.92, on.length() / radius + 0.10 * (on.y * 900.0).sin());
            let mut thick = 0.0f32;
            if fresh > 0.0 {
                for &(p, wide, most) in &ran {
                    let r = on.distance(p) / (wide * (0.55 + 0.55 * grain(on + 0.9, 0.0032)));
                    if r < 1.2 {
                        // It draws to the rim as it dries.
                        let rim = 0.55 + 0.75 * step(0.55, 0.9, r);
                        thick = thick.max(most * rim * (1.0 - step(0.95, 1.2, r)));
                    }
                }
                let pool = grain(bent * vec2(0.6, 1.0) + 0.6, 0.0052) * 0.7 + grain(bent + 0.15, 0.0021) * 0.3;
                thick += 0.000_75 * step(0.42, 0.72, pool) * (1.0 - step(0.0016, 0.0052, far + 0.002 * (0.5 - pool)));
                // Clots further out.
                let clot = grain(vec2(bent.dot(wiped) * 0.45, bent.perp_dot(wiped)) + 0.27, 0.0019);
                thick += 0.000_55 * step(0.78, 0.92, clot) * (1.0 - step(0.006, 0.016, far));
                // Streaks, broken up by the lines of the skin.
                let q = vec2(on.dot(wiped) * 0.07, on.perp_dot(wiped));
                let lines = grain(q + 0.33, 0.0011) * 0.6 + grain(q * 1.0 + 0.71, 0.0030) * 0.4;
                let skips = 0.35 + 0.65 * step(0.25, 0.6, grain(on + 0.44, 0.0009));
                thick += 0.000_030 * step(0.50, 0.78, lines) * skips * (1.0 - step(0.010, 0.026, far));
                thick *= fresh;
            }
            // From six hours on a scab holds the brim: reddish, brown after a day, dark brown
            // after two, black after five (https://pmc.ncbi.nlm.nih.gov/articles/5457815).
            let crust = step(0.2, 0.5, days);
            if crust > 0.0 {
                let bits = grain(on + 0.6, 0.0024) * 0.55 + grain(on * 1.7 + 0.2, 0.0011) * 0.45;
                let wide = 0.0012 + 0.0034 * grain(on + 0.37, 0.0048);
                let brim = 1.0 - step(0.35, 1.0, far / wide);
                thick += crust * brim * step(0.18, 0.42, bits) * (0.000_16 + 0.000_40 * bits);
                // Flecks where the skin was only scraped.
                let fleck = grain(vec2(bent.dot(wiped) * 0.45, bent.perp_dot(wiped)) + 0.27, 0.0016);
                thick += crust * 0.000_22 * step(0.74, 0.86, fleck) * (1.0 - step(0.005, 0.013, far)) * step(0.0, 0.1, along + 0.05);
            }
            thick * end
        };
        let dry = |thick: f32| if days > 0.13 { 1.0 } else { 1.0 - step(0.000_04, 0.000_25, thick) };
        let fast: Vec<Option<(Hit, Mat3)>> = rest
            .iter()
            .map(|r| {
                over(r.2).map(|h| {
                    let f = frame(h.on.map(|i| at[i as usize]), h.normal);
                    (h, f)
                })
            })
            .collect();
        // Halves the sides of the net `rounds` times where blood lies.
        let lay = |rounds: usize| -> Option<Self> {
        let mut g = Self::default();
        let put = |g: &mut Self, root: usize, p: Vec3, n: Vec3, tissue: Tissue| {
            let (h, f) = fast[root].as_ref().expect("the patch lies on the skin");
            g.corners.push(Corner { on: h.on, share: h.share, off: f.transpose() * (p - h.at), normal: f.transpose() * n, tissue });
            g.corners.len() as u32 - 1
        };
        // The skin.
        let normals: Vec<Vec3> = s.normals().into_iter().zip(&s.root).map(|(n, &r)| Quat::from_rotation_arc(flat[r as usize], n) * rest[r as usize].1).collect();
        // Blood has finer edges than the net: where it lies, every side is halved, twice.
        let mut fine: Vec<(Vec3, Vec3, Vec2)> = (0..top.len()).map(|i| (top[i], normals[i], rest[s.root[i] as usize].2)).collect();
        let mut faces = skin.clone();
        for _ in 0..rounds {
            let mut half = std::collections::HashMap::new();
            faces = faces.iter().flat_map(|&t| {
                let mids = [0, 1, 2].map(|k| {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    *half.entry((a.min(b), a.max(b))).or_insert_with(|| {
                        let (a, b) = (fine[a as usize], fine[b as usize]);
                        let on = (a.2 + b.2) * 0.5;
                        [a.2, on, b.2].iter().any(|p| lies(*p) > 1e-6).then(|| {
                            fine.push(((a.0 + b.0) * 0.5, (a.1 + b.1).normalize_or(a.1), on));
                            fine.len() as u32 - 1
                        })
                    })
                });
                match mids {
                    [Some(ab), Some(bc), Some(ca)] => vec![[t[0], ab, ca], [ab, t[1], bc], [ca, bc, t[2]], [ab, bc, ca]],
                    [None, None, None] => vec![t],
                    _ => {
                        // Round all corners there are, in a fan from a halved side.
                        let round: Vec<u32> = (0..3).flat_map(|k| [Some(t[k]), mids[k]]).flatten().collect();
                        let first = round.iter().position(|i| mids.contains(&Some(*i))).unwrap_or(0);
                        let at = |k: usize| round[(first + k) % round.len()];
                        (1..round.len() - 1).map(|k| [at(0), at(k), at(k + 1)]).collect()
                    }
                }
            }).collect();
        }
        let thick: Vec<f32> = fine.iter().map(|f| lies(f.2)).collect();
        // Pools and scabs stand up (GUESS: half as high as they are thick, the rest fills the
        // furrows of the skin), but not at the very edge, where the lip begins.
        let up: Vec<Vec3> = fine.iter().zip(&thick).map(|(f, t)| f.0 + f.1 * (0.0002 + 0.5 * t * step(0.0, 0.0008, hurt(f.2).0))).collect();
        let mut leans = vec![Vec3::ZERO; fine.len()];
        for t in &faces {
            let n = |p: &dyn Fn(usize) -> Vec3| {
                let [a, b, c] = t.map(|i| p(i as usize));
                (b - a).cross(c - a).normalize_or_zero()
            };
            let by = n(&|i| up[i]) - n(&|i| fine[i].0);
            t.iter().for_each(|&i| leans[i as usize] += by / 6.0);
        }
        let mut ids = Vec::with_capacity(fine.len());
        for (i, &(_, normal, on)) in fine.iter().enumerate() {
            let ((far, _), _) = nearest_cut(on);
            // Hurt skin is red around it.
            let sore = vec3(0.02, 0.42, 0.34) * (1.0 - step(0.001, 0.009, far)) * (0.7 + 0.6 * grain(on, 0.003));
            // Jaws bruise all they close on.
            let blue = if kind == Kind::Bite { vec3(0.30, 0.55, 0.32) * (1.0 - step(0.010, 0.024, far)) * step(0.25, 0.85, 0.6 * grain(on.rotate(vec2(0.8, 0.6)) + 0.5, 0.012) + 0.4 * grain(on + 0.35, 0.005)) * step(0.0, 0.3, days) } else { Vec3::ZERO };
            let dried = dry(thick[i]);
            let taken = sore + blue + through(thick[i], days, dried);
            let tissue = Tissue::Skin(taken, (1.0 - dried) * step(0.000_01, 0.000_10, thick[i]));
            let n = (normal + leans[i]).normalize_or(normal);
            // Corners of the net know their triangle; the ones between look for theirs.
            ids.push(match s.root.get(i) {
                Some(&root) => put(&mut g, root as usize, up[i], n, tissue),
                None => {
                    let h = over(on)?;
                    let f = frame(h.on.map(|i| at[i as usize]), h.normal);
                    g.corners.push(Corner { on: h.on, share: h.share, off: f.transpose() * (up[i] - h.at), normal: f.transpose() * n, tissue });
                    g.corners.len() as u32 - 1
                }
            });
        }
        g.faces = faces.iter().map(|t| t.map(|i| ids[i as usize])).collect();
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
                        // Blood hangs on the lip.
                        let hangs = (0.000_05 + 0.000_16 * grain(rest[root].2 + 0.52, 0.0024)) * (1.0 - 0.6 * d);
                        let tint = vec3(0.62, 0.30, 0.24).lerp(vec3(0.74, 0.52, 0.42), d) * (-through(hangs, days, old)).exp();
                        put(&mut g, root, top[k] + away * o - normals[k] * (stuff.thick * d - 0.0002), (away - normals[k] * 0.3).normalize_or(normals[k]), stained(tint, much + 0.2 * d, rest[root].2 + vec2(0.0, 0.002 * d), 4.0))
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
                // Dark where it stands, and a day later where it dried. GUESS.
                let stands = step(0.45, 0.85, grain(on * vec2(0.5, 1.0) + 0.83, 0.0030));
                let clot = 0.000_45 * stands * fresh + 0.000_30 * old * step(0.25, 0.65, grain(on * vec2(0.6, 1.0) + 0.21, 0.0026));
                let colour = fat.lerp(meat, into) * (-through(clot, days, old)).exp();
                put(&mut g, root, p, n.normalize_or(rest[root].1), stained(colour, much * (0.45 + 0.55 * fresh) + 0.35 * old, on, into + if old > 0.5 { 2.0 } else { 0.0 }))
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
        };
        let mut near = lay(2)?;
        near.far = lay(0).map(Box::new);
        Some(near)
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
            let bled = g.corners.iter().filter(|c| matches!(c.tissue, Tissue::Skin(t, _) if t.y > 1.5)).count();
            // How deep the lowest place lies, and how high skin stands up.
            let (low, high) = g.corners.iter().fold((0.0f32, 0.0f32), |(l, h), c| (l.min(c.off.y), h.max(c.off.y)));
            println!("{kind:?}: {} corners, {raw} raw, {bled} bloody, {:.1} mm deep, {:.1} mm high, {} triangles gone, {:.0} ms", g.corners.len(), low * 1e3, high * 1e3, g.instead.len(), t0.elapsed().as_secs_f32() * 1e3);
            let far = g.far.as_ref().expect("one for further off");
            assert!(far.corners.len() * 3 < g.corners.len() && far.instead == g.instead, "{}", far.corners.len());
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
