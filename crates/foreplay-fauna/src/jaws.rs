//! Jaws that open. The skin of a face is grown with its mouth shut; here it is
//! cut along the lips, and behind them lie gums, teeth, palate and tongue.
//!
//! Only for the cats whose heads were solved from photographs, because their
//! lips and their skull are known to the millimetre: see [`Plan::with_jaws`].

use crate::cat_coat::Cat;
use crate::coat::{Skin, smooth};
use crate::flesh::{Body, Vertex, field};
use crate::plan::{Bone, Flesh, Plan, bone};
use crate::skeleton::cast;
use bevy_math::{Vec3, vec3};
use std::collections::HashMap;

/// The line between the lips, in the lion's millimetres: out, ahead, up, from the
/// middle to the corner. [`crate::lion_coat::droop`] is taken off its height.
const LIPS: [[f32; 3]; 5] = [[0.0, 12.0, -5.0], [26.0, 9.0, -8.5], [46.0, -6.0, -15.0], [62.0, -40.0, -21.5], [60.0, -70.0, -26.3]];

/// Gums, palate and the inside of the cheeks.
const PINK: Vec3 = vec3(0.40, 0.150, 0.150);

/// How the lips turn inwards, in the lion's millimetres: in, up. The upper one only
/// rolls over its edge. The lower one stands up behind it, black and bare: that is the
/// band one sees round the open mouth of every cat, and nothing of it with the mouth shut.
const UPPER: [[f32; 2]; 7] = [[0.0, 0.0], [1.2, -1.6], [3.4, -2.0], [6.0, 0.0], [8.5, 4.0], [11.0, 9.0], [14.0, 14.0]];
const LOWER: [[f32; 2]; 7] = [[0.0, 0.0], [0.8, 3.6], [2.4, 6.8], [5.0, 7.8], [8.0, 5.6], [11.0, -1.0], [15.0, -12.0]];

/// Steps from the lips to the back of the mouth.
const DEEP: usize = 11;

/// The corner of an open mouth is round: the lips hang together over this much of them.
const APART: f32 = 16.0;

/// The face of one cat, between its millimetres and the lion's and its own metres.
struct Map<'a> {
    plan: &'a Plan,
    who: Cat,
    hinge: Vec3,
    /// How long one of its millimetres is.
    mm: f32,
}

impl<'a> Map<'a> {
    fn new(plan: &'a Plan) -> Option<Self> {
        let who = plan.masked()?;
        let f = who.face();
        let b = plan.bones[bone::HEAD];
        let mm = (b.head - b.tail).length() / (Vec3::from_array(Plan::poll(f)) - Vec3::from_array(f.tip)).length();
        let mut it = Self { plan, who, hinge: Vec3::ZERO, mm };
        it.hinge = it.lion(it.metres(Vec3::from_array(f.skull([0.0, -129.0, 16.0]))));
        Some(it)
    }

    fn own(&self, p: Vec3) -> Vec3 {
        Skin::face_mm(p, &self.plan.bones, 1.0, self.who.face())
    }

    fn lion(&self, p: Vec3) -> Vec3 {
        let own = self.own(p);
        crate::mask::as_lion(crate::mask::of(self.who), vec3(own.x.abs(), own.y, own.z))
    }

    /// From its own millimetres.
    fn metres(&self, p: Vec3) -> Vec3 {
        let f = self.who.face();
        self.plan.bones[bone::HEAD].tail + Skin::face_way(p - Vec3::from_array(f.tip), &self.plan.bones, f) * self.mm
    }

    /// How far above the line between the lips, and how far ahead of the corner of
    /// the mouth. Behind it the line goes on to the hinge.
    fn over(&self, m: Vec3) -> (f32, f32) {
        let corner = LIPS[LIPS.len() - 1];
        let ahead = m.y - corner[1];
        let line = if ahead < 0.0 {
            let end = corner[2] - crate::lion_coat::droop(self.who, corner[0]);
            end + (self.hinge.z - end) * (ahead / (self.hinge.y - corner[1])).min(1.0)
        } else {
            let mut best = (f32::MAX, 0.0);
            for w in LIPS.windows(2) {
                let [a, b] = [w[0], w[1]].map(Vec3::from_array);
                let (d, p) = ((b - a).truncate(), (m - a).truncate());
                let t = (p.dot(d) / d.length_squared()).clamp(0.0, 1.0);
                let far = (p - d * t).length();
                if far < best.0 {
                    best = (far, a.z + (b.z - a.z) * t);
                }
            }
            best.1 - crate::lion_coat::droop(self.who, m.x)
        };
        (m.z - line, ahead)
    }

    /// How far the lips have come apart so far ahead of the corner of the mouth, where
    /// they hang together: 0 to 1.
    fn apart(ahead: f32) -> f32 {
        smooth(0.0, APART, ahead)
    }

    /// How much of the lower jaw there is in a place on the face.
    fn jaw(&self, m: Vec3) -> f32 {
        let (over, ahead) = self.over(m);
        // Behind the corner the cheek stretches, further back over a wider place.
        let half = 9.0 - 0.45 * ahead.min(0.0);
        let cheek = smooth(half, -half, over) * smooth(self.hinge.y - 5.0, self.hinge.y + 75.0, m.y);
        let lip = if over < 0.0 { 1.0 } else { 0.0 };
        cheek + (lip - cheek) * Self::apart(ahead)
    }
}

/// So much of what hangs on the skull goes with the jaw instead.
fn give(v: &mut Vertex, jaw: u8, part: f32) {
    let Some(at) = v.bones.iter().zip(v.weights).position(|(&b, w)| b as usize == bone::HEAD && w > 0.0) else { return };
    let much = v.weights[at] * part;
    if much <= 0.0 {
        return;
    }
    let free = (0..4).filter(|&i| i != at).min_by(|&a, &b| v.weights[a].total_cmp(&v.weights[b])).unwrap_or(3);
    v.weights[at] += v.weights[free] - much;
    (v.bones[free], v.weights[free]) = (jaw, much);
}

fn between(a: &Vertex, b: &Vertex, t: f32) -> Vertex {
    let near = if t < 0.5 { a } else { b };
    Vertex {
        pos: a.pos.lerp(b.pos, t),
        normal: a.normal.lerp(b.normal, t).normalize_or(a.normal),
        colour: a.colour.lerp(b.colour, t),
        rough: a.rough + (b.rough - a.rough) * t,
        hair: a.hair + (b.hair - a.hair) * t,
        ..*near
    }
}

impl Plan {
    /// The same animal with a lower jaw that opens, for one that bites: see
    /// [`crate::Walker::gape`]. Only the cats have one yet; others stay as they are.
    #[must_use]
    pub fn with_jaws(&self) -> Self {
        let mut out = self.clone();
        if self.jaw().is_none()
            && let Some(map) = Map::new(self)
        {
            let f = map.who.face();
            let at = |p: [f32; 3]| map.metres(Vec3::from_array(f.skull(p)));
            out.bones.push(Bone { parent: Some(bone::HEAD), head: at([0.0, -129.0, 16.0]), tail: at([0.0, -5.0, -20.0]) });
        }
        out
    }

    /// The bone of its lower jaw, if it opens: always the last one.
    #[must_use]
    pub fn jaw(&self) -> Option<usize> {
        let last = self.bones.len() - 1;
        (last >= bone::LEGS && self.bones[last].parent == Some(bone::HEAD)).then_some(last)
    }

    /// Cuts the lips open and fills the mouth.
    pub(crate) fn mouthed(&self, body: &mut Body, cell: f32) {
        let (Some(jaw), Some(map)) = (self.jaw(), Map::new(self)) else { return };
        let on = jaw as u8;
        let count = body.vertices.len();
        let on_head = |v: &Vertex| v.bones.iter().zip(v.weights).any(|(&b, w)| b as usize == bone::HEAD && w > 0.0);
        // Where each corner of the skin is to the lips.
        let mut lies: Vec<Option<(f32, f32)>> = vec![None; count];
        for (v, lie) in body.vertices.iter_mut().zip(&mut lies) {
            if on_head(v) {
                let m = map.lion(v.pos);
                if m.y > map.hinge.y - 10.0 {
                    *lie = Some(map.over(m));
                    give(v, on, map.jaw(m));
                }
            }
        }
        // Faces across the lips are cut in two along them, and each edge there has a
        // corner on either lip.
        let mut cuts: HashMap<(u32, u32), [u32; 2]> = HashMap::new();
        let mut rims: Vec<([u32; 2], bool)> = Vec::new();
        let mut faces = Vec::with_capacity(body.indices.len());
        let mut whole = Vec::new();
        for t in body.indices.chunks_exact(3) {
            let t = [t[0], t[1], t[2]];
            let l = t.map(|i| lies[i as usize]);
            let [Some(a), Some(b), Some(c)] = l else {
                faces.extend(t);
                continue;
            };
            let up = [a, b, c].map(|l| l.0 >= 0.0);
            // (What is on the skin's inside, as an eye, never lies across them.)
            if up == [up[0]; 3] {
                faces.extend(t);
                continue;
            }
            if [a, b, c].iter().any(|l| l.1 < 0.0) {
                whole.push(t);
                continue;
            }
            // The one that is alone on its side comes first.
            let k = (0..3).find(|&k| up[(k + 1) % 3] == up[(k + 2) % 3]).unwrap_or(0);
            let [p, q, r] = [t[k], t[(k + 1) % 3], t[(k + 2) % 3]];
            let mut cut = |a: u32, b: u32| {
                *cuts.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    let (a, b) = (a.min(b), a.max(b));
                    let [da, db] = [a, b].map(|i| lies[i as usize].map_or(0.0, |l| l.0));
                    let t = (da / (da - db)).clamp(0.02, 0.98);
                    let v = between(&body.vertices[a as usize], &body.vertices[b as usize], t);
                    let ahead = [a, b].map(|i| lies[i as usize].map_or(0.0, |l| l.1));
                    let apart = 0.5 * Map::apart(ahead[0] + (ahead[1] - ahead[0]) * t);
                    let first = body.vertices.len() as u32;
                    for low in [0.5 - apart, 0.5 + apart] {
                        body.vertices.push(Vertex { bones: [bone::HEAD as u8, on, 0, 0], weights: [1.0 - low, low, 0.0, 0.0], ..v });
                    }
                    [first, first + 1]
                })
            };
            let (x, y) = (cut(p, q), cut(p, r));
            let (own, other) = if up[k] { (0, 1) } else { (1, 0) };
            faces.extend([p, x[own], y[own]]);
            faces.extend([x[other], q, r, x[other], r, y[other]]);
            rims.push(([y[own], x[own]], own == 0));
            rims.push(([x[other], y[other]], other == 0));
        }
        // Behind the corner the skin is whole; where it meets the cut it closes the mouth.
        let mut ends = Vec::new();
        for t in whole {
            let mut round = Vec::with_capacity(6);
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                round.push(a);
                if let Some(&[high, low]) = cuts.get(&(a.min(b), a.max(b))) {
                    let up = lies[a as usize].is_some_and(|l| l.0 >= 0.0);
                    let two = if up { [high, low] } else { [low, high] };
                    round.extend(two);
                    ends.push([two[1], two[0]]);
                }
            }
            for k in 1..round.len() - 1 {
                faces.extend([round[0], round[k], round[k + 1]]);
            }
        }
        // From the lips inwards: over the palate, or over the floor of the mouth.
        let f = map.who.face();
        let k = f.iris[0] / crate::cats::PUMA.iris[0];
        let throat = Vec3::from_array(f.skull([0.0, -96.0, 0.0]));
        let size = map.mm * k;
        // Skull and skin were measured apart: what would stand out of the lips is
        // moved in behind them.
        let hidden = |mut p: Vec3, r: f32| {
            for _ in 0..12 {
                let out = field(&self.flesh, p) + r + 1.5 * size;
                if out <= 0.0 {
                    break;
                }
                let e = 0.5 * size;
                let way = Vec3::from_array([Vec3::X, Vec3::Y, Vec3::Z].map(|d| field(&self.flesh, p + d * e) - field(&self.flesh, p - d * e)));
                p -= way.normalize_or_zero() * out.min(4.0 * size);
            }
            p
        };
        // What lies far back in the mouth hangs between the jaws.
        // Like the skin round it, or it would come out of the throat.
        let goes = |at: Vec3| smooth(map.hinge.y + 20.0, map.hinge.y + 85.0, map.lion(map.metres(at)).y);
        let mid = 0.5 * goes(throat);
        let back = |at: Vec3, part: f32| {
            let own = part * goes(at);
            own + (mid - own) * smooth(0.72, 1.0, at.y / throat.y)
        };
        let mut ways: HashMap<u32, u32> = HashMap::new();
        let mut strips = Vec::new();
        for (rim, upper) in rims {
            let first = rim.map(|i| {
                *ways.entry(i).or_insert_with(|| {
                    let from = body.vertices[i as usize];
                    let own = map.own(from.pos);
                    // At its corner the mouth is no pocket.
                    let open = (2.0 * from.weights[1] - 1.0).abs();
                    let first = body.vertices.len() as u32;
                    let way = (throat - own).with_z(0.0).normalize_or(Vec3::NEG_Y);
                    let turn = if upper { UPPER } else { LOWER };
                    let lip = |j: usize| own + (way * turn[j][0] + Vec3::Z * turn[j][1] * (0.25 + 0.75 * open)) * k;
                    let place = |j: usize| {
                        if j < turn.len() {
                            (lip(j), 0.0)
                        } else {
                            let s = (j + 1 - turn.len()) as f32 / (DEEP + 1 - turn.len()) as f32;
                            let bow = (std::f32::consts::PI * s).sin() * if upper { 7.0 } else { -9.0 };
                            (lip(turn.len() - 1).lerp(throat, s) + Vec3::Z * bow * k * open, s)
                        }
                    };
                    for j in 0..=DEEP {
                        let (at, s) = place(j);
                        // Across the way inwards: each strip by itself, so that they shine as one.
                        let on_way = place((j + 1).min(DEEP)).0 - place(j.saturating_sub(1)).0;
                        let (inn, up) = (on_way.dot(way), on_way.z);
                        let out = if upper { way * up - Vec3::Z * inn } else { Vec3::Z * inn - way * up };
                        let share = back(at, from.weights[1]);
                        // Black along the lips, then pink.
                        let edge = if upper { 3.0 } else { 4.4 };
                        let pink = smooth(edge - 0.8, edge + 0.8, j as f32);
                        let wet = PINK.lerp(vec3(0.020, 0.005, 0.005), smooth(0.10, 0.85, s).sqrt());
                        body.vertices.push(Vertex {
                            pos: if upper || j < 5 { map.metres(at) } else { hidden(map.metres(at), 1.5 * size) },
                            normal: Skin::face_way(out, &self.bones, f).normalize_or(Vec3::Z),
                            colour: vec3(0.013, 0.010, 0.010).lerp(wet, pink),
                            rough: 0.42,
                            hair: 0.0,
                            grain: Vec3::Z,
                            loose: 0.0,
                            bones: [bone::HEAD as u8, on, 0, 0],
                            weights: [1.0 - share, share, 0.0, 0.0],
                        });
                    }
                    first
                })
            });
            strips.push(first);
        }
        // Palate and floor meet at the corners.
        strips.extend(ends.iter().filter_map(|e| Some([*ways.get(&e[0])?, *ways.get(&e[1])?])));
        for first in strips {
            for s in 0..DEEP as u32 {
                let [a, b, c, d] = [first[0] + s, first[1] + s, first[0] + s + 1, first[1] + s + 1];
                faces.extend([a, b, c, b, d, c]);
            }
        }
        body.indices = faces;

        // Gums, teeth and tongue.
        let set = |p: [f32; 3], side: f32| {
            let q = f.skull(p);
            map.metres(vec3(q[0] * side, q[1], q[2]))
        };
        let piece = |id: usize, (a, b, ra, rb, wide): ([f32; 3], [f32; 3], f32, f32, f32), side: f32| {
            let [ra, rb] = [ra, rb].map(|r| r * size);
            Flesh { bone: id, a: hidden(set(a, side), ra), b: hidden(set(b, side), rb), ra, rb, wide, soft: 3.0 * size }
        };
        let mut add = |parts: Vec<Flesh>, cell: f32, colour: &dyn Fn(Vec3) -> Vec3, rough: f32| {
            let first = body.vertices.len();
            // What touches as the mouth is shut must not grow together.
            for id in [bone::HEAD, jaw] {
                let parts: Vec<Flesh> = parts.iter().filter(|f| f.bone == id).copied().collect();
                if parts.is_empty() {
                    continue;
                }
                let part = cast(&parts, cell, self.hip, self.seed, Vec::new());
                let base = body.vertices.len() as u32;
                body.vertices.extend(part.vertices.iter().map(|v| Vertex { colour: colour(v.pos), rough, ..*v }));
                body.indices.extend(part.indices.iter().map(|i| i + base));
            }
            first
        };
        let both = |list: &[([f32; 3], [f32; 3], f32, f32, f32)], id: usize| -> Vec<Flesh> { list.iter().flat_map(|&p| [piece(id, p, 1.0), piece(id, p, -1.0)]).collect() };
        let mut last: Option<([f32; 3], Vec3)> = None;
        let mut teeth = Vec::new();
        for &(a, b, ra, rb, wide, _) in crate::cat_skull::TEETH {
            // Those of the lower jaw point up. One that goes on from the last keeps its place.
            let id = if b[2] > a[2] { jaw } else { bone::HEAD };
            let root = last.filter(|l| l.0 == a).map_or_else(|| hidden(set(a, 1.0), ra * size), |l| l.1);
            let tip = root + set(b, 1.0) - set(a, 1.0);
            last = Some((b, tip));
            // The small ones in front stand close together.
            let wide = if ra < 3.0 { 1.08 } else { wide };
            teeth.extend([1.0, -1.0].map(|s| Flesh { bone: id, a: root * vec3(s, 1.0, 1.0), b: tip * vec3(s, 1.0, 1.0), ra: ra * size, rb: rb * size, wide, soft: 0.5 * size }));
        }
        let fine = (0.0009f32.max(0.22 * cell)).min(1.6 * size);
        let ivory = |p: Vec3| {
            // Yellower towards the gum.
            let up = map.own(p).z / k;
            vec3(0.70, 0.56, 0.35).lerp(vec3(0.52, 0.33, 0.14), smooth(2.0, 12.0, (up + 4.0).abs() - 4.0))
        };
        add(teeth, fine, &ivory, 0.22);
        let mut gums = both(&[([2.0, -3.5, 8.8], [12.0, -6.0, 9.5], 5.0, 5.5, 1.0), ([12.0, -6.0, 9.5], [19.0, -12.0, 10.0], 5.5, 8.0, 1.0), ([19.0, -12.0, 10.0], [25.0, -32.0, 10.5], 8.0, 5.8, 1.0), ([25.0, -32.0, 10.5], [29.5, -58.0, 11.5], 5.8, 5.8, 1.0)], bone::HEAD);
        gums.extend(both(&[([2.0, -5.0, -14.5], [12.0, -5.5, -15.0], 4.6, 6.5, 1.0), ([12.0, -5.5, -15.0], [20.0, -36.0, -15.5], 6.5, 5.0, 1.0), ([20.0, -36.0, -15.5], [22.5, -45.0, -12.5], 5.0, 3.4, 1.0)], jaw));
        let gum = add(gums, 1.5 * fine, &|_| 1.12 * PINK, 0.30);
        let tongue = [([0.0, -84.0, -4.0], [0.0, -64.0, -2.5], 6.0, 9.5, 1.6), ([0.0, -64.0, -2.5], [0.0, -40.0, -3.5], 9.5, 7.5, 1.8), ([0.0, -40.0, -3.5], [0.0, -20.0, -6.0], 7.5, 5.0, 2.1), ([0.0, -20.0, -6.0], [0.0, -13.0, -6.5], 5.0, 3.6, 2.4)];
        add(tongue.iter().map(|&p| piece(jaw, p, 1.0)).collect(), 2.0 * fine, &|p| {
            // Darker down the throat and along the furrow in its middle.
            let own = map.own(p) / k;
            vec3(0.50, 0.200, 0.205) * (1.0 - 0.85 * smooth(-40.0, -85.0, own.y)) * (1.0 - 0.30 * smooth(3.0, 0.0, own.x.abs()))
        }, 0.45);
        // They bend with the skin round them.
        for v in body.vertices[gum..].iter_mut().filter(|v| v.bones[0] == on) {
            let share = back(map.own(v.pos), 1.0);
            (v.bones, v.weights) = ([bone::HEAD as u8, on, 0, 0], [1.0 - share, share, 0.0, 0.0]);
        }
    }
}
