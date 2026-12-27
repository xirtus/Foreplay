use bevy_math::{Mat3, Vec2, Vec3};
use std::collections::HashMap;

/// What a layer is made of.
#[derive(Clone, Copy, Debug)]
pub struct Stuff {
    /// Metres.
    pub thick: f32,
    /// Kilograms in a cubic metre.
    pub dense: f32,
    /// Pascals: how stiff it is while its fibres are still wavy, and once they
    /// are straight.
    pub soft: f32,
    pub stiff: f32,
    /// How much longer it is when its fibres are straight.
    pub slack: f32,
    /// How much longer it is when it breaks.
    pub breaks: f32,
    /// What part of that is enough at the end of a cut: less than 1 where cuts run on,
    /// more where the fibres there turn into the pull and share it, as in skin.
    pub notch: f32,
    /// How much it draws together when it is cut free.
    pub drawn: f32,
    /// How far, in metres, the web that ties it to the layer below stretches
    /// before it gives way.
    pub web: f32,
    /// What it takes to peel it off: newtons for each metre of width.
    pub peel: f32,
}

impl Stuff {
    /// Belly skin of a horse or a zebra. Breaking stretch: human skin, 0.4 to 0.6
    /// (Yang and others 2015). Stiffness is of that order; thickness, the draw
    /// and the web are guesses.
    pub const HIDE: Self = Self {
        thick: 0.003,
        dense: 1100.0,
        soft: 0.10e6,
        stiff: 12.0e6,
        slack: 0.22,
        breaks: 0.55,
        notch: 1.7,
        drawn: 0.10,
        web: 0.015,
        peel: 150.0,
    };
    /// Skin of a person's arm or the back of a hand. Thickness: upper arm and forearm of 74
    /// people, 1.68 to 1.78 mm by ultrasound (Quantitative Imaging in Medicine and Surgery,
    /// <https://qims.amegroups.org/article/view/137923/html>); the hand is a guess from there.
    /// Breaking stretch: human skin, 0.4 to 0.6 (Yang and others 2015). The draw and the web are
    /// guesses.
    pub const HUMAN: Self = Self {
        thick: 0.0017,
        drawn: 0.16,
        web: 0.006,
        ..Self::HIDE
    };
    /// The thin wall of muscle and white sheets round the belly. All guesses.
    pub const WALL: Self = Self {
        thick: 0.010,
        dense: 1060.0,
        soft: 0.03e6,
        stiff: 0.6e6,
        slack: 0.20,
        breaks: 0.60,
        notch: 0.55,
        drawn: 0.08,
        web: 0.012,
        peel: 100.0,
    };
}

/// A layer: a net of even triangles.
#[derive(Clone, Debug)]
pub struct Sheet {
    pub stuff: Stuff,
    pub at: Vec<Vec3>,
    pub speed: Vec<Vec3>,
    /// Those that belong to the rest of the body do not move.
    pub fast: Vec<bool>,
    pub faces: Vec<[u32; 3]>,
    /// Which place of the whole net each point was: a break makes two of one.
    pub root: Vec<u32>,
    /// Where each place of the whole net lay, facing where, and where on the
    /// patch it is, in metres from its middle.
    pub rest: Vec<(Vec3, Vec3, Vec2)>,
    long: Vec<[f32; 3]>,
    weigh: Vec<f32>,
    /// How many times heavier it is to push than to carry. Small stiff parts would
    /// swing faster than a step can follow; what is hauled slowly does not show it.
    heft: f32,
    /// The least that would do for the usual step.
    least: f32,
    /// How strong it is here, about 1: nothing alive is even.
    pub even: Vec<f32>,
    /// Whether the web still holds it to what is below.
    pub tied: Vec<bool>,
    /// Across each side of two faces: the two far corners, and how far apart.
    folds: Vec<([u32; 2], f32)>,
    /// Which points lie at an open side.
    rim: Vec<bool>,
}

/// Teeth, claws or a hand that hold a place.
#[derive(Clone, Copy, Debug)]
pub struct Hold {
    pub sheet: usize,
    /// Which point, and where it is now.
    pub point: u32,
    pub to: Vec3,
}

/// Where something broke, for blood and sound.
#[derive(Clone, Copy, Debug)]
pub struct Break {
    pub sheet: usize,
    pub point: u32,
    /// A web that gave way, not the layer itself.
    pub web: bool,
}

fn split_hash(i: u32) -> f32 {
    let mut x = i.wrapping_mul(0x9E37_79B9) ^ 0x5bd1_e995;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    (x & 0xffff) as f32 / 65535.0
}

impl Sheet {
    /// A round patch of a body: `middle` and `up` say where, `along` is one of its
    /// directions, `cell` the length of a side, and `surface` finds the body's skin
    /// near a place: where, and facing where. Its rim holds on to the body.
    pub fn patch(
        stuff: Stuff,
        [middle, up, along]: [Vec3; 3],
        radius: f32,
        cell: f32,
        surface: impl Fn(Vec3) -> Option<(Vec3, Vec3)>,
    ) -> Self {
        let along = (along - up * along.dot(up)).normalize();
        let side = up.cross(along);
        let high = cell * 0.75f32.sqrt();
        let n = (radius / high) as i32 + 1;
        let mut ids = HashMap::new();
        let (mut rest, mut fast) = (Vec::<(Vec3, Vec3, Vec2)>::new(), Vec::new());
        for j in -n..=n {
            for i in -n - n / 2 - 1..=n + n / 2 + 1 {
                let on = Vec2::new((i as f32 + 0.5 * j as f32) * cell, j as f32 * high);
                if on.length() > radius {
                    continue;
                }
                if let Some((p, n)) = surface(middle + along * on.x + side * on.y) {
                    ids.insert((i, j), rest.len() as u32);
                    rest.push((p, n, on));
                    fast.push(on.length() > radius - 1.6 * cell);
                }
            }
        }
        let mut faces = Vec::new();
        for (&(i, j), &a) in &ids {
            for [q, r] in [[(1, 0), (0, 1)], [(0, 1), (-1, 1)]] {
                if let (Some(&b), Some(&c)) =
                    (ids.get(&(i + q.0, j + q.1)), ids.get(&(i + r.0, j + r.1)))
                {
                    // Where one part of a body hides another the skin does not go on.
                    let jumps = [(a, b), (b, c), (c, a)].into_iter().any(|(a, b)| {
                        let (a, b) = (rest[a as usize], rest[b as usize]);
                        let far = b.0 - a.0;
                        let way = far.normalize_or_zero();
                        far.length() > 3.0 * cell
                            || way.dot(a.1).abs().min(way.dot(b.1).abs()) > 0.6
                    });
                    if jumps {
                        continue;
                    }
                    let [pa, pb, pc] = [a, b, c].map(|k| rest[k as usize].0);
                    let out = (pb - pa).cross(pc - pa).dot(rest[a as usize].1) > 0.0;
                    faces.push(if out { [a, b, c] } else { [a, c, b] });
                }
            }
        }
        // Only what hangs together with the middle.
        let mut mine = vec![false; rest.len()];
        if let Some(i) =
            (0..rest.len()).min_by(|&a, &b| rest[a].2.length().total_cmp(&rest[b].2.length()))
        {
            mine[i] = true;
        }
        loop {
            let mut more = false;
            for t in &faces {
                let any = t.iter().any(|&i| mine[i as usize]);
                for &i in t {
                    more |= any && !mine[i as usize];
                    mine[i as usize] |= any;
                }
            }
            if !more {
                break;
            }
        }
        let mut now = vec![0; rest.len()];
        let mut left = 0;
        for (new, &m) in now.iter_mut().zip(&mine) {
            *new = left;
            left += m as u32;
        }
        faces.retain(|t| mine[t[0] as usize]);
        faces
            .iter_mut()
            .flatten()
            .for_each(|i| *i = now[*i as usize]);
        let keep = |i: usize| mine[i];
        let rest: Vec<_> = rest
            .into_iter()
            .enumerate()
            .filter(|(i, _)| keep(*i))
            .map(|r| r.1)
            .collect();
        let fast: Vec<_> = fast
            .into_iter()
            .enumerate()
            .filter(|(i, _)| keep(*i))
            .map(|f| f.1)
            .collect();
        // The order in a map is not the same twice.
        faces.sort_unstable();
        let mut new = Self::new(stuff, rest, faces, fast);
        // Its edge belongs to the rest of the skin, also where that turns away.
        for i in new.open().into_iter().flatten() {
            new.fast[i as usize] = true;
        }
        new
    }

    fn new(
        stuff: Stuff,
        rest: Vec<(Vec3, Vec3, Vec2)>,
        faces: Vec<[u32; 3]>,
        fast: Vec<bool>,
    ) -> Self {
        let at: Vec<Vec3> = rest.iter().map(|r| r.0).collect();
        let n = at.len();
        let long = faces
            .iter()
            .map(|t| {
                [0, 1, 2].map(|k| {
                    at[t[k] as usize].distance(at[t[(k + 1) % 3] as usize]) * (1.0 - stuff.drawn)
                })
            })
            .collect();
        let mut weigh = vec![1e-9; n];
        for t in &faces {
            let [a, b, c] = t.map(|i| at[i as usize]);
            let third = (b - a).cross(c - a).length() / 6.0 * stuff.thick * stuff.dense;
            t.iter().for_each(|&i| weigh[i as usize] += third);
        }
        let mean = weigh.iter().sum::<f32>() / n.max(1) as f32;
        let least = 0.5 * 0.577 * stuff.thick * stuff.stiff * STEP * STEP / mean;
        let heft = least.max(1.0);
        weigh.iter_mut().for_each(|w| *w *= heft);
        let mut new = Self {
            stuff,
            heft,
            least,
            speed: vec![Vec3::ZERO; n],
            root: (0..n as u32).collect(),
            even: (0..n as u32).map(|i| 0.82 + 0.36 * split_hash(i)).collect(),
            tied: vec![true; n],
            folds: Vec::new(),
            rim: Vec::new(),
            at,
            fast,
            faces,
            rest,
            long,
            weigh,
        };
        new.folds();
        new
    }

    fn sides(&self) -> HashMap<(u32, u32), [u32; 2]> {
        let mut sides = HashMap::with_capacity(self.faces.len() * 2);
        for (f, t) in self.faces.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                sides
                    .entry((a.min(b), a.max(b)))
                    .and_modify(|s: &mut [u32; 2]| s[1] = f as u32)
                    .or_insert([f as u32, u32::MAX]);
            }
        }
        sides
    }

    fn folds(&mut self) {
        let mut rim = vec![false; self.at.len()];
        self.open()
            .iter()
            .flatten()
            .for_each(|&i| rim[i as usize] = true);
        self.rim = rim;
        let mut folds: Vec<_> = self
            .sides()
            .into_iter()
            .filter(|s| {
                s.1[1] != u32::MAX && !(self.fast[s.0.0 as usize] && self.fast[s.0.1 as usize])
            })
            .map(|((a, b), two)| {
                let far = two.map(|f| {
                    *self.faces[f as usize]
                        .iter()
                        .find(|&&i| i != a && i != b)
                        .expect("a face has three corners")
                });
                let rest = far.map(|i| self.rest[self.root[i as usize] as usize].0);
                (far, rest[0].distance(rest[1]) * (1.0 - self.stuff.drawn))
            })
            .collect();
        folds.sort_unstable_by_key(|f| f.0);
        self.folds = folds;
    }

    /// The sides that lie open: at a cut, a tear or the rim, in the order of the face.
    pub fn open(&self) -> Vec<[u32; 2]> {
        let mut open: Vec<[u32; 2]> = self
            .sides()
            .into_iter()
            .filter(|s| s.1[1] == u32::MAX)
            .map(|((a, b), two)| {
                let t = self.faces[two[0] as usize];
                if (0..3).any(|k| t[k] == a && t[(k + 1) % 3] == b) {
                    [a, b]
                } else {
                    [b, a]
                }
            })
            .filter(|s| !(self.fast[s[0] as usize] && self.fast[s[1] as usize]))
            .collect();
        open.sort_unstable();
        open
    }

    /// Which way it faces at each point.
    pub fn normals(&self) -> Vec<Vec3> {
        let mut n = vec![Vec3::ZERO; self.at.len()];
        for t in &self.faces {
            let [a, b, c] = t.map(|i| self.at[i as usize]);
            let f = (b - a).cross(c - a);
            t.iter().for_each(|&i| n[i as usize] += f);
        }
        n.iter()
            .zip(&self.root)
            .map(|(n, &r)| n.normalize_or(self.rest[r as usize].1))
            .collect()
    }

    /// The point nearest to a place.
    pub fn nearest(&self, p: Vec3) -> u32 {
        (0..self.at.len())
            .min_by(|&a, &b| {
                self.at[a]
                    .distance_squared(p)
                    .total_cmp(&self.at[b].distance_squared(p))
            })
            .unwrap_or(0) as u32
    }

    /// What teeth of this reach get hold of at a place: one lip of a cut, the one that
    /// lies towards `way` from it, and nothing of the other.
    pub fn grip(&self, p: Vec3, way: Vec3, reach: f32) -> Vec<u32> {
        let near = |i: u32| self.at[i as usize].distance(p) < reach;
        let middle = |t: &[u32; 3]| t.map(|i| self.at[i as usize]).iter().sum::<Vec3>() / 3.0 - p;
        let Some(first) = self
            .faces
            .iter()
            .filter(|t| t.iter().any(|&i| near(i)))
            .max_by(|a, b| {
                (middle(a).dot(way) - middle(a).length())
                    .total_cmp(&(middle(b).dot(way) - middle(b).length()))
            })
        else {
            return Vec::new();
        };
        let mut own: Vec<u32> = first.iter().copied().filter(|&i| near(i)).collect();
        loop {
            let old = own.len();
            for t in &self.faces {
                if t.iter().any(|i| own.contains(i)) {
                    for &i in t {
                        if near(i) && !own.contains(&i) {
                            own.push(i);
                        }
                    }
                }
            }
            if own.len() == old {
                own.sort_unstable();
                return own;
            }
        }
    }

    /// Physical mass in kilograms of a single vertex (excluding simulation [`Self::heft`] scaling).
    /// Returns `0.0` if `point` is out of bounds.
    pub fn vertex_mass_kg(&self, point: u32) -> f32 {
        self.weigh
            .get(point as usize)
            .map_or(0.0, |&w| w / self.heft)
    }

    /// Remaining movable (non-anchored, uneaten) mass in kilograms.
    ///
    /// [`Sheet`] tracks both body-anchored rim vertices and eaten vertices with
    /// `fast[i] == true` (there is no separate `gone` mask), so this sums
    /// `weigh[i] / heft` over vertices where `!fast[i]`. Anchored rim mass is
    /// excluded because [`Rive::eat_kg`] never removes it; thus
    /// `remaining_kg()` before an eat equals `remaining_kg() + eaten_kg` after.
    pub fn remaining_kg(&self) -> f32 {
        self.weigh
            .iter()
            .zip(&self.fast)
            .filter(|&(_, &f)| !f)
            .map(|(&w, _)| w)
            .sum::<f32>()
            / self.heft
    }

    /// All that still hangs together with this point.
    pub fn whole(&self, point: u32) -> Vec<bool> {
        if point as usize >= self.at.len() {
            return vec![false; self.at.len()];
        }
        let mut own = vec![false; self.at.len()];
        let round = self.around();
        let mut next = vec![point];
        own[point as usize] = true;
        while let Some(i) = next.pop() {
            for &j in round[i as usize]
                .iter()
                .flat_map(|&f| &self.faces[f as usize])
            {
                if !std::mem::replace(&mut own[j as usize], true) {
                    next.push(j);
                }
            }
        }
        own
    }

    /// Every side pulls once.
    fn pulls(&mut self, live: &Live, held: &[bool], dt: f32) {
        let s = self;
        let Stuff {
            thick,
            soft,
            stiff,
            slack,
            ..
        } = s.stuff;
        let inv = |i: usize| if held[i] { 0.0 } else { 1.0 / s.weigh[i] };
        let at = &mut s.at;
        // Each side belongs to two faces and carries half in each.
        let k = 0.5 * 1.1547 * thick;
        for &f in &live.faces {
            let (t, long) = (&s.faces[f as usize], &s.long[f as usize]);
            for c in 0..3 {
                // Start at another corner each time, so that nothing drifts one way.
                let c = (c + f as usize) % 3;
                let (a, b) = (t[c] as usize, t[(c + 1) % 3] as usize);
                let (wa, wb) = (inv(a), inv(b));
                let w = wa + wb;
                if w == 0.0 {
                    continue;
                }
                let d = at[b] - at[a];
                let l = d.length().max(1e-9);
                let e = l / long[c] - 1.0;
                // Slack first, then stiff; pressed together it only folds.
                let (goal, hard) = if e > slack {
                    (long[c] * (1.0 + slack * (1.0 - soft / stiff)), stiff)
                } else {
                    (long[c], if e > 0.0 { soft } else { 0.25 * soft })
                };
                let give = 1.0 / (k * hard * dt * dt);
                let fix = d * ((l - goal) / l / (w + give));
                at[a] += fix * wa;
                at[b] -= fix * wb;
            }
        }
        // It does not like to be folded.
        let hard = 0.02 * k * soft;
        for &([a, b], rest) in &s.folds {
            let (a, b) = (a as usize, b as usize);
            let (wa, wb) = (inv(a), inv(b));
            let d = at[b] - at[a];
            let l = d.length().max(1e-9);
            if l < rest && wa + wb > 0.0 {
                let fix = d * ((l - rest) / l / (wa + wb + 1.0 / (hard * dt * dt)));
                at[a] += fix * wa;
                at[b] -= fix * wb;
            }
        }
    }

    fn around(&self) -> Vec<Vec<u32>> {
        let mut round = vec![Vec::new(); self.at.len()];
        for (f, t) in self.faces.iter().enumerate() {
            t.iter().for_each(|&i| round[i as usize].push(f as u32));
        }
        round
    }

    /// Makes one point of each part of the faces round `v` that hang together,
    /// where `cut` says which sides no longer do. The new points.
    fn part(
        &mut self,
        v: u32,
        round: &mut Vec<Vec<u32>>,
        cut: impl Fn(&Self, u32, u32, u32) -> bool,
    ) -> Vec<u32> {
        let faces = round[v as usize].clone();
        let mut group: Vec<usize> = (0..faces.len()).collect();
        for i in 0..faces.len() {
            for j in 0..i {
                let (a, b) = (self.faces[faces[i] as usize], self.faces[faces[j] as usize]);
                let shared = a
                    .iter()
                    .any(|&w| w != v && b.contains(&w) && !cut(self, faces[i], faces[j], w));
                if shared {
                    let (from, to) = (group[i].max(group[j]), group[i].min(group[j]));
                    group
                        .iter_mut()
                        .filter(|g| **g == from)
                        .for_each(|g| *g = to);
                }
            }
        }
        let mut parts = group.clone();
        parts.sort_unstable();
        parts.dedup();
        let whole = faces.len() as f32;
        let mut new = Vec::new();
        for &g in parts.iter().skip(1) {
            let id = self.at.len() as u32;
            let i = v as usize;
            let own: Vec<u32> = faces
                .iter()
                .zip(&group)
                .filter(|f| *f.1 == g)
                .map(|f| *f.0)
                .collect();
            self.at.push(self.at[i]);
            self.speed.push(self.speed[i]);
            self.fast.push(self.fast[i]);
            self.root.push(self.root[i]);
            self.even.push(self.even[i]);
            self.tied.push(self.tied[i]);
            self.weigh.push(self.weigh[i] * own.len() as f32 / whole);
            for &f in &own {
                self.faces[f as usize]
                    .iter_mut()
                    .filter(|w| **w == v)
                    .for_each(|w| *w = id);
            }
            round[i].retain(|f| !own.contains(f));
            round.push(own);
            new.push(id);
        }
        self.weigh[v as usize] *= round[v as usize].len() as f32 / whole;
        new
    }

    /// How each face is stretched at its corner points: the sum over the faces of
    /// a point, as a matrix whose largest stretch is the pull there.
    fn stretch(&self) -> Vec<Mat3> {
        let mut sum = vec![(Mat3::ZERO, 0.0f32); self.at.len()];
        for (t, long) in self.faces.iter().zip(&self.long) {
            let mut m = Mat3::ZERO;
            for k in 0..3 {
                let d = self.at[t[(k + 1) % 3] as usize] - self.at[t[k] as usize];
                let l = d.length().max(1e-9);
                let e = (l / long[k] - 1.0).max(0.0);
                let u = d / l;
                m += Mat3::from_cols(u * u.x, u * u.y, u * u.z) * e;
            }
            for &i in t {
                sum[i as usize].0 += m;
                sum[i as usize].1 += 1.0;
            }
        }
        // Three sides, each turned by sixty degrees: pulled one way by e, they add up to 9/8 e
        // when they narrow freely.
        sum.into_iter()
            .map(|(m, n)| m * (1.0 / (1.125 * n.max(1.0))))
            .collect()
    }
}

/// The strongest pull in such a matrix, and its way.
fn strongest(m: &Mat3) -> (f32, Vec3) {
    let mut v = [m.x_axis, m.y_axis, m.z_axis]
        .into_iter()
        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
        .unwrap_or(Vec3::X);
    for _ in 0..8 {
        v = (*m * v).normalize_or(Vec3::X);
    }
    ((*m * v).length(), v)
}

/// Layers over each other, the outermost first, and what goes on with them.
#[derive(Clone, Debug)]
pub struct Rive {
    pub sheets: Vec<Sheet>,
    /// Which place of the next sheet lies under each place of a whole net.
    under: Vec<Vec<u32>>,
    /// How far apart they lie there.
    gap: Vec<Vec<f32>>,
    /// How deep the lowest gives way before what is under it holds it.
    pub yields: f32,
    /// Whether a web holds the lowest layer to flesh that stays where it is, until it is peeled off.
    pub rooted: bool,
    /// The points and faces of each layer that can move.
    live: Vec<Live>,
    /// What broke since the last [`Rive::broke`].
    news: Vec<Break>,
    left: f32,
    ticks: u32,
    tick: f32,
}

#[derive(Clone, Debug, Default)]
struct Live {
    points: Vec<u32>,
    faces: Vec<u32>,
    /// How many points there were.
    known: usize,
    /// Where the points were a step ago.
    was: Vec<Vec3>,
}

impl Live {
    fn of(s: &Sheet) -> Self {
        let points = (0..s.at.len() as u32)
            .filter(|&i| !s.fast[i as usize])
            .collect();
        let faces = (0..s.faces.len() as u32)
            .filter(|&f| s.faces[f as usize].iter().any(|&i| !s.fast[i as usize]))
            .collect();
        Self {
            points,
            faces,
            known: s.at.len(),
            was: Vec::new(),
        }
    }
}

/// What lies outside: for a layer, a place of its whole net and where that is now, how far it is from
/// there, less than 0 inside, and the way out.
pub type Free<'a> = &'a dyn Fn(usize, u32, Vec3) -> (f32, Vec3);

/// Seconds: a short step keeps a stiff skin stiff.
const STEP: f32 = 1.0 / 8000.0;

impl Rive {
    pub fn new(sheets: Vec<Sheet>) -> Self {
        let (mut under, mut gap) = (Vec::new(), Vec::new());
        for two in sheets.windows(2) {
            let near: Vec<u32> = two[0].rest.iter().map(|r| two[1].nearest(r.0)).collect();
            gap.push(
                two[0]
                    .rest
                    .iter()
                    .zip(&near)
                    .map(|(r, &j)| (r.0 - two[1].rest[j as usize].0).dot(two[1].rest[j as usize].1))
                    .collect(),
            );
            under.push(near);
        }
        let live = sheets.iter().map(Live::of).collect();
        Self {
            sheets,
            under,
            gap,
            live,
            yields: 0.03,
            rooted: false,
            news: Vec::new(),
            left: 0.0,
            ticks: 0,
            tick: STEP,
        }
    }

    /// Fewer steps in a second than the usual 8000, for a coarse net in a game: 2000 are enough for one
    /// of a centimetre. Stiff skin gets heavier to push then.
    pub fn at_steps(mut self, steps: f32) -> Self {
        self.tick = 1.0 / steps;
        for s in &mut self.sheets {
            let heft = (s.least * (self.tick / STEP).powi(2)).max(1.0);
            s.weigh.iter_mut().for_each(|w| *w *= heft / s.heft);
            s.heft = heft;
        }
        self
    }

    /// Which point of the next layer lay under a place of the whole net of this one.
    pub fn under(&self, sheet: usize, root: u32) -> u32 {
        self.under[sheet][root as usize]
    }

    /// What broke since the last call.
    pub fn broke(&mut self) -> Vec<Break> {
        std::mem::take(&mut self.news)
    }

    /// Cheek teeth or a blade shut on a layer: a cut from one place to another.
    /// How many points came apart.
    pub fn shear(&mut self, sheet: usize, from: Vec3, to: Vec3) -> usize {
        self.cut(sheet, from, to, |s, i| s.at[i as usize])
    }

    /// The same between two places of the patch as it was when it lay whole, however it
    /// hangs now.
    pub fn shear_on(&mut self, sheet: usize, from: Vec2, to: Vec2) -> usize {
        self.cut(sheet, from.extend(0.0), to.extend(0.0), |s, i| {
            s.rest[s.root[i as usize] as usize].2.extend(0.0)
        })
    }

    /// Teeth shut all the way round: what lies inside, asked at its place on the patch as it
    /// was when it lay whole, comes off. How many points came apart.
    pub fn sever(&mut self, sheet: usize, inside: impl Fn(Vec2) -> bool) -> usize {
        let s = &mut self.sheets[sheet];
        let own: Vec<bool> = s
            .faces
            .iter()
            .map(|t| {
                inside(
                    t.map(|i| s.rest[s.root[i as usize] as usize].2)
                        .iter()
                        .sum::<Vec2>()
                        / 3.0,
                )
            })
            .collect();
        let mut round = s.around();
        let mut apart = 0;
        for v in 0..s.at.len() as u32 {
            let some = round[v as usize]
                .iter()
                .filter(|&&f| own[f as usize])
                .count();
            if some == 0 || some == round[v as usize].len() {
                continue;
            }
            let new = s.part(v, &mut round, |_, f, g, _| {
                own[f as usize] != own[g as usize]
            });
            // Where nothing came apart, nothing bleeds.
            if new.is_empty() {
                continue;
            }
            apart += new.len();
            for id in new.into_iter().chain([v]) {
                self.news.push(Break {
                    sheet,
                    point: id,
                    web: false,
                });
            }
        }
        s.folds();
        apart
    }

    /// Eaten mass in kilograms: removes all vertices connected to `point` if the
    /// component is completely detached (`!fast` on every vertex). Returns `0.0`
    /// if `sheet` or `point` is out of bounds, already eaten/anchored, or still
    /// attached to the body.
    pub fn eat_kg(&mut self, sheet: usize, point: u32) -> f32 {
        let Some(s) = self.sheets.get_mut(sheet) else {
            return 0.0;
        };
        let p = point as usize;
        if p >= s.at.len() || s.fast[p] {
            return 0.0;
        }
        let own = s.whole(point);
        if own.iter().zip(&s.fast).any(|(&o, &f)| o && f) {
            return 0.0;
        }
        let at = s.at[p];
        let mut mass_scaled = 0.0f32;
        for i in (0..own.len()).filter(|&i| own[i]) {
            if !s.fast[i] {
                mass_scaled += s.weigh[i];
            }
            (s.at[i], s.speed[i], s.fast[i], s.tied[i]) = (at, Vec3::ZERO, true, false);
        }
        self.live[sheet] = Live::of(s);
        s.folds();
        mass_scaled / s.heft
    }

    /// It is eaten: all that hangs together with this point is no longer there. It must have
    /// come off first; nothing happens to what still belongs to the body.
    pub fn eat(&mut self, sheet: usize, point: u32) -> bool {
        self.eat_kg(sheet, point) > 0.0
    }

    /// Removes detached shreds with fewer than `least` vertices across all sheets,
    /// returning `(removed_kg, piece_count)`.
    pub fn crumbs_kg(&mut self, least: usize) -> (f32, u32) {
        let mut total_kg = 0.0f32;
        let mut pieces = 0u32;
        for k in 0..self.sheets.len() {
            let s = &mut self.sheets[k];
            let mut seen = s.fast.clone();
            let round = s.around();
            let mut mass_scaled = 0.0f32;
            let mut changed = false;
            for first in 0..s.at.len() as u32 {
                if std::mem::replace(&mut seen[first as usize], true) {
                    continue;
                }
                let (mut own, mut done, mut held) = (vec![first], 0, false);
                while done < own.len() {
                    for &j in round[own[done] as usize]
                        .iter()
                        .flat_map(|&f| &s.faces[f as usize])
                    {
                        held |= s.fast[j as usize];
                        if !std::mem::replace(&mut seen[j as usize], true) {
                            own.push(j);
                        }
                    }
                    done += 1;
                }
                if !held && own.len() < least {
                    pieces += 1;
                    changed = true;
                    let at = s.at[first as usize];
                    for i in own {
                        let iu = i as usize;
                        if !s.fast[iu] {
                            mass_scaled += s.weigh[iu];
                        }
                        (s.at[iu], s.speed[iu], s.fast[iu], s.tied[iu]) =
                            (at, Vec3::ZERO, true, false);
                    }
                }
            }
            if changed {
                self.live[k] = Live::of(s);
                s.folds();
                total_kg += mass_scaled / s.heft;
            }
        }
        (total_kg, pieces)
    }

    /// Takes away shreds of fewer points than this that hang on to nothing.
    pub fn crumbs(&mut self, least: usize) {
        let _ = self.crumbs_kg(least);
    }

    fn cut(
        &mut self,
        sheet: usize,
        from: Vec3,
        to: Vec3,
        at: impl Fn(&Sheet, u32) -> Vec3,
    ) -> usize {
        let s = &mut self.sheets[sheet];
        let mut round = s.around();
        let nearest = |p: Vec3| {
            (0..s.at.len() as u32)
                .min_by(|&a, &b| {
                    at(s, a)
                        .distance_squared(p)
                        .total_cmp(&at(s, b).distance_squared(p))
                })
                .unwrap_or(0)
        };
        let mut path = vec![nearest(from)];
        let end = nearest(to);
        while path[path.len() - 1] != end && path.len() < 400 {
            let v = path[path.len() - 1];
            let far = at(s, v).distance(to);
            // On towards the end, close to the straight way, never back.
            let good = |i: u32| {
                let p = at(s, i);
                let line = (to - from).normalize_or_zero();
                let off = (p - from) - line * (p - from).dot(line);
                p.distance(to) + 0.9 * off.length()
            };
            let next = round[v as usize]
                .iter()
                .flat_map(|&f| s.faces[f as usize])
                .filter(|&i| i != v && !path.contains(&i) && at(s, i).distance(to) < far)
                .min_by(|&a, &b| good(a).total_cmp(&good(b)));
            match next {
                Some(i) => path.push(i),
                None => break,
            }
        }
        let cuts: Vec<(u32, u32)> = path
            .windows(2)
            .map(|w| (w[0].min(w[1]), w[0].max(w[1])))
            .collect();
        let mut apart = 0;
        for &v in &path {
            if s.fast[v as usize] {
                continue;
            }
            let new = s.part(v, &mut round, |_, _, _, w| {
                cuts.contains(&(v.min(w), v.max(w)))
            });
            // Where nothing came apart, nothing bleeds.
            if new.is_empty() {
                continue;
            }
            apart += new.len();
            for id in new.into_iter().chain([v]) {
                self.news.push(Break {
                    sheet,
                    point: id,
                    web: false,
                });
            }
        }
        // A cut's two ends open only once their neighbours have.
        for &v in &path {
            let _ = s.part(v, &mut round, |_, _, _, _| false);
        }
        s.folds();
        apart
    }

    /// Let time pass. `pull` is what weighs on everything, such as gravity, and `free` what
    /// it can fall on.
    pub fn step(&mut self, time: f32, pull: Vec3, holds: &[Hold], free: Free) {
        self.left += time;
        let n = (self.left / self.tick) as usize;
        self.left -= n as f32 * self.tick;
        // Held places go to where they are held evenly over the whole time.
        let from: Vec<Vec3> = holds
            .iter()
            .map(|h| self.sheets[h.sheet].at[h.point as usize])
            .collect();
        for k in 0..n {
            let t = (k + 1) as f32 / n as f32;
            self.small(pull, holds, &from, t, free);
            self.ticks += 1;
            if self
                .ticks
                .is_multiple_of((0.004 / self.tick).round().max(1.0) as u32)
            {
                self.breaks(holds);
            }
        }
    }

    fn small(&mut self, pull: Vec3, holds: &[Hold], from: &[Vec3], t: f32, free: Free) {
        let dt = self.tick;
        for (s, live) in self.sheets.iter_mut().zip(&mut self.live) {
            // What broke is new at the end.
            let known = std::mem::replace(&mut live.known, s.at.len());
            live.points
                .extend((known as u32..s.at.len() as u32).filter(|&i| !s.fast[i as usize]));
            live.was.clear();
            for &i in &live.points {
                let i = i as usize;
                live.was.push(s.at[i]);
                s.speed[i] += pull * (dt / s.heft);
                s.at[i] += s.speed[i] * dt;
            }
        }
        let mut held: Vec<Vec<bool>> = self.sheets.iter().map(|s| s.fast.clone()).collect();
        for (h, from) in holds.iter().zip(from) {
            self.sheets[h.sheet].at[h.point as usize] = from.lerp(h.to, t);
            held[h.sheet][h.point as usize] = true;
        }
        let mut layers: Vec<_> = self.sheets.iter_mut().zip(&held).zip(&self.live).collect();
        let much = layers.iter().filter(|l| l.1.faces.len() > 1500).count() > 1;
        std::thread::scope(|scope| {
            let first = if layers.is_empty() {
                None
            } else {
                Some(layers.remove(0))
            };
            for ((s, held), live) in layers {
                if much {
                    scope.spawn(move || s.pulls(live, held, dt));
                } else {
                    s.pulls(live, held, dt);
                }
            }
            if let Some(((s, held), live)) = first {
                s.pulls(live, held, dt);
            }
        });
        // The web between the layers, and one keeps out of the other.
        for k in 0..self.under.len() {
            let (up, low) = self.sheets.split_at_mut(k + 1);
            let (s, below) = (&mut up[k], &mut low[0]);
            for i in self.live[k].points.iter().map(|&i| i as usize) {
                let r = s.root[i] as usize;
                let j = self.under[k][r] as usize;
                let (q, n) = (below.at[j], below.rest[j].1);
                let gap = self.gap[k][r];
                // What is held does not give way, but it takes along what it hangs on to.
                let (wa, wb) = (
                    if held[k][i] { 0.0 } else { 1.0 / s.weigh[i] },
                    if held[k + 1][j] {
                        0.0
                    } else {
                        1.0 / below.weigh[j]
                    },
                );
                if wa + wb == 0.0 {
                    continue;
                }
                let d = s.at[i] - q;
                if s.tied[i] {
                    let own = s.rest[r].0 - below.rest[j].0;
                    let miss = d - own;
                    // A spring that has taken up the work of peeling when it gives way.
                    let area = s.weigh[i] / (s.heft * s.stuff.thick * s.stuff.dense);
                    let hard = 2.0 * s.stuff.peel * area / (s.stuff.web * s.stuff.web);
                    let fix = miss / (wa + wb + 1.0 / (hard * dt * dt));
                    s.at[i] -= fix * wa;
                    below.at[j] += fix * wb;
                }
                let deep = d.dot(n) - 0.8 * gap;
                if deep < 0.0 && (d - n * d.dot(n)).length() < 0.02 {
                    let fix = n * (deep / (wa + wb));
                    s.at[i] -= fix * wa;
                    below.at[j] += fix * wb;
                }
            }
        }
        let last = self.sheets.len() - 1;
        for (k, s) in self.sheets.iter_mut().enumerate() {
            for (&i, &was) in self.live[k].points.iter().zip(&self.live[k].was) {
                let i = i as usize;
                if held[k][i] {
                    s.speed[i] = (s.at[i] - was) / dt;
                    continue;
                }
                if k == last {
                    // What fills the body holds it from below, and it hangs on to that.
                    let r = s.rest[s.root[i] as usize];
                    if self.rooted && s.tied[i] {
                        let area = s.weigh[i] / (s.heft * s.stuff.thick * s.stuff.dense);
                        let hard = 2.0 * s.stuff.peel * area / (s.stuff.web * s.stuff.web);
                        let give = 1.0 / (hard * dt * dt);
                        let own = 1.0 / s.weigh[i];
                        let fix = (s.at[i] - r.0) * (own / (own + give));
                        s.at[i] -= fix;
                    }
                    let deep = (s.at[i] - r.0).dot(r.1);
                    if deep < -self.yields {
                        s.at[i] -= r.1 * (deep + self.yields);
                    }
                }
                let (room, out) = free(k, s.root[i], s.at[i]);
                if room < 0.0 {
                    s.at[i] -= out * room;
                    // Wet, it sticks to what it lies on.
                    let slid = s.at[i] - was;
                    s.at[i] -= (slid - out * slid.dot(out)) * 0.02;
                }
                let v = (s.at[i] - was) / dt;
                // Wet flesh takes the swing out of every move.
                s.speed[i] = (v * (1.0 - 9.0 * dt)).clamp_length_max(8.0);
            }
        }
    }

    fn breaks(&mut self, holds: &[Hold]) {
        for k in 0..self.sheets.len() {
            // The web first.
            if k + 1 == self.sheets.len() && self.rooted {
                let s = &mut self.sheets[k];
                for i in 0..s.at.len() {
                    if s.tied[i]
                        && !s.fast[i]
                        && s.at[i].distance(s.rest[s.root[i] as usize].0) > s.stuff.web * s.even[i]
                    {
                        s.tied[i] = false;
                        self.news.push(Break {
                            sheet: k,
                            point: i as u32,
                            web: true,
                        });
                    }
                }
            }
            if k + 1 < self.sheets.len() {
                let (up, low) = self.sheets.split_at_mut(k + 1);
                let (s, below) = (&mut up[k], &low[0]);
                for i in 0..s.at.len() {
                    if !s.tied[i] || s.fast[i] {
                        continue;
                    }
                    let r = s.root[i] as usize;
                    let j = self.under[k][r] as usize;
                    let off = (s.at[i] - below.at[j]) - (s.rest[r].0 - below.rest[j].0);
                    if off.length() > s.stuff.web * s.even[i] {
                        s.tied[i] = false;
                        self.news.push(Break {
                            sheet: k,
                            point: i as u32,
                            web: true,
                        });
                        self.news.push(Break {
                            sheet: k + 1,
                            point: j as u32,
                            web: true,
                        });
                    }
                }
            }
            let s = &mut self.sheets[k];
            let Stuff { breaks, notch, .. } = s.stuff;
            let pulls = s.stretch();
            // And those beside them.
            let rim = &s.rim;
            let mut open = rim.clone();
            for t in s
                .faces
                .iter()
                .filter(|t| t.iter().any(|&i| rim[i as usize]))
            {
                t.iter().for_each(|&i| open[i as usize] = true);
            }
            // Teeth press where they hold: it breaks beside them, not in them.
            let bitten: Vec<u32> = holds
                .iter()
                .filter(|h| h.sheet == k)
                .map(|h| h.point)
                .collect();
            let mut over: Vec<(f32, u32, Vec3)> = (0..s.at.len())
                .filter(|&i| !s.fast[i] && !bitten.contains(&(i as u32)))
                .filter_map(|i| {
                    let (e, way) = strongest(&pulls[i]);
                    let much = e / (breaks * s.even[i] * if open[i] { notch } else { 1.0 });
                    (much > 1.0).then_some((much, i as u32, way))
                })
                .collect();
            if over.is_empty() {
                continue;
            }
            over.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut round = s.around();
            let mut fresh: Vec<Vec3> = Vec::new();
            for &(_, v, way) in &over {
                let p = s.at[v as usize];
                // One break takes the pull off its neighbours.
                if fresh.len() >= 12 || fresh.iter().any(|q| q.distance(p) < 0.02) {
                    continue;
                }
                let side = |s: &Sheet, f: u32| {
                    let t = s.faces[f as usize];
                    (t.map(|i| s.at[i as usize]).iter().sum::<Vec3>() / 3.0 - p).dot(way) > 0.0
                };
                let new = s.part(v, &mut round, |s, f, g, _| side(s, f) != side(s, g));
                if new.is_empty() {
                    continue;
                }
                fresh.push(p);
                // Where two breaks met, the last corner lets go too.
                let near: Vec<u32> = new
                    .iter()
                    .chain([&v])
                    .flat_map(|&i| {
                        round[i as usize]
                            .iter()
                            .flat_map(|&f| s.faces[f as usize])
                            .collect::<Vec<_>>()
                    })
                    .collect();
                for w in near {
                    let _ = s.part(w, &mut round, |_, _, _, _| false);
                }
                for id in new.into_iter().chain([v]) {
                    self.news.push(Break {
                        sheet: k,
                        point: id,
                        web: false,
                    });
                }
            }
            if !fresh.is_empty() {
                s.folds();
            }
        }
    }
}
