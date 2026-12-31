use crate::fast::{Csr, FastU64Map, FastU64Set, color_order, edge_key};
use bevy_math::{Mat3, Vec2, Vec3};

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
        let i_lo = -n - n / 2 - 1;
        let i_hi = n + n / 2 + 1;
        let gw = (i_hi - i_lo + 1) as usize;
        let gh = (2 * n + 1) as usize;
        let mut grid = vec![u32::MAX; gw * gh];
        let mut rest = Vec::<(Vec3, Vec3, Vec2)>::new();
        let mut fast = Vec::new();
        let mut coords = Vec::<(i32, i32, u32)>::new();
        for j in -n..=n {
            let row = (j + n) as usize * gw;
            for i in i_lo..=i_hi {
                let on = Vec2::new((i as f32 + 0.5 * j as f32) * cell, j as f32 * high);
                if on.length() > radius {
                    continue;
                }
                if let Some((p, normal)) = surface(middle + along * on.x + side * on.y) {
                    let id = rest.len() as u32;
                    grid[row + (i - i_lo) as usize] = id;
                    coords.push((i, j, id));
                    rest.push((p, normal, on));
                    fast.push(on.length() > radius - 1.6 * cell);
                }
            }
        }
        let get = |i: i32, j: i32| -> Option<u32> {
            if i < i_lo || i > i_hi || j < -n || j > n {
                return None;
            }
            let id = grid[(j + n) as usize * gw + (i - i_lo) as usize];
            (id != u32::MAX).then_some(id)
        };
        let jump_sq = 9.0 * cell * cell;
        let mut faces = Vec::new();
        for &(i, j, a) in &coords {
            for [q, r] in [[(1, 0), (0, 1)], [(0, 1), (-1, 1)]] {
                if let (Some(b), Some(c)) = (get(i + q.0, j + q.1), get(i + r.0, j + r.1)) {
                    // Where one part of a body hides another the skin does not go on.
                    let jumps = [(a, b), (b, c), (c, a)].into_iter().any(|(a, b)| {
                        let (a, b) = (rest[a as usize], rest[b as usize]);
                        let far = b.0 - a.0;
                        let d2 = far.length_squared();
                        if d2 > jump_sq {
                            return true;
                        }
                        let way = if d2 > 0.0 { far / d2.sqrt() } else { Vec3::ZERO };
                        way.dot(a.1).abs().min(way.dot(b.1).abs()) > 0.6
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
        // Only what hangs together with the middle (O(V + F) BFS over CSR adjacency).
        let mut mine = vec![false; rest.len()];
        if let Some(start) =
            (0..rest.len()).min_by(|&a, &b| rest[a].2.length_squared().total_cmp(&rest[b].2.length_squared()))
        {
            let round = build_csr(rest.len(), &faces);
            let mut stack = vec![start as u32];
            mine[start] = true;
            while let Some(v) = stack.pop() {
                for &f in round.row(v as usize) {
                    for &j in &faces[f as usize] {
                        if !std::mem::replace(&mut mine[j as usize], true) {
                            stack.push(j);
                        }
                    }
                }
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

    fn sides(&self) -> FastU64Map<[u32; 2]> {
        let mut sides: FastU64Map<[u32; 2]> = FastU64Map::with_capacity(self.faces.len() * 2);
        for (f, t) in self.faces.iter().enumerate() {
            let f = f as u32;
            for k in 0..3 {
                let key = edge_key(t[k], t[(k + 1) % 3]);
                match sides.get(key) {
                    Some([f0, _]) => {
                        sides.insert(key, [f0, f]);
                    }
                    None => {
                        sides.insert(key, [f, u32::MAX]);
                    }
                }
            }
        }
        sides
    }

    fn folds(&mut self) {
        let sides = self.sides();
        let mut rim = vec![false; self.at.len()];
        let mut folds = Vec::new();
        for (key, two) in sides.iter() {
            let (a, b) = ((key >> 32) as u32, key as u32);
            if self.fast[a as usize] && self.fast[b as usize] {
                continue;
            }
            if two[1] == u32::MAX {
                rim[a as usize] = true;
                rim[b as usize] = true;
            } else {
                let far = two.map(|f| {
                    *self.faces[f as usize]
                        .iter()
                        .find(|&&i| i != a && i != b)
                        .expect("a face has three corners")
                });
                let rest = far.map(|i| self.rest[self.root[i as usize] as usize].0);
                folds.push((far, rest[0].distance(rest[1]) * (1.0 - self.stuff.drawn)));
            }
        }
        self.rim = rim;
        folds.sort_unstable_by_key(|f| f.0);
        self.folds = folds;
    }

    /// The sides that lie open: at a cut, a tear or the rim, in the order of the face.
    pub fn open(&self) -> Vec<[u32; 2]> {
        let mut open: Vec<[u32; 2]> = self
            .sides()
            .iter()
            .filter(|&(_, two)| two[1] == u32::MAX)
            .map(|(key, two)| {
                let (a, b) = ((key >> 32) as u32, key as u32);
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
        let reach_sq = reach * reach;
        let near = |i: u32| self.at[i as usize].distance_squared(p) < reach_sq;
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
        let round = build_csr(self.at.len(), &self.faces);
        let mut seen = vec![false; self.at.len()];
        let mut own = Vec::new();
        let mut stack = Vec::new();
        for &i in first {
            if near(i) && !std::mem::replace(&mut seen[i as usize], true) {
                own.push(i);
                stack.push(i);
            }
        }
        while let Some(v) = stack.pop() {
            for &f in round.row(v as usize) {
                for &i in &self.faces[f as usize] {
                    if near(i) && !std::mem::replace(&mut seen[i as usize], true) {
                        own.push(i);
                        stack.push(i);
                    }
                }
            }
        }
        own.sort_unstable();
        own
    }

    /// All that still hangs together with this point.
    pub fn whole(&self, point: u32) -> Vec<bool> {
        let mut own = vec![false; self.at.len()];
        let round = build_csr(self.at.len(), &self.faces);
        let mut next = vec![point];
        own[point as usize] = true;
        while let Some(i) = next.pop() {
            for &f in round.row(i as usize) {
                for &j in &self.faces[f as usize] {
                    if !std::mem::replace(&mut own[j as usize], true) {
                        next.push(j);
                    }
                }
            }
        }
        own
    }

    /// Every unique side and fold pulls once with zero duplicates, precomputed compliance
    /// coefficients, and greedy edge coloring to eliminate store-to-load stalls.
    fn pulls(&mut self, live: &Live) {
        let Stuff { soft, stiff, slack, .. } = self.stuff;
        let slack_scale = 1.0 + slack * (1.0 - soft / stiff);
        let slack_mul_sq = (1.0 + slack) * (1.0 + slack);
        let at = &mut self.at;
        for ed in &live.edges {
            let a = ed.a as usize;
            let b = ed.b as usize;
            let d = at[b] - at[a];
            let d2 = d.length_squared();
            let long_sq = ed.long * ed.long;
            let (goal, coeff) = if d2 > long_sq * slack_mul_sq {
                (ed.long * slack_scale, ed.c_stiff)
            } else if d2 > long_sq {
                (ed.long, ed.c_soft)
            } else {
                (ed.long, ed.c_comp)
            };
            let inv_l = 1.0 / d2.sqrt().max(1e-9);
            let s = (1.0 - goal * inv_l) * coeff;
            let fix = d * s;
            at[a] += fix * ed.wa;
            at[b] -= fix * ed.wb;
        }
        // It does not like to be folded; skip sqrt whenever already unfolded.
        for fl in &live.folds {
            let a = fl.a as usize;
            let b = fl.b as usize;
            let d = at[b] - at[a];
            let d2 = d.length_squared();
            if d2 < fl.rest * fl.rest {
                let s = 1.0 - fl.rest / d2.sqrt().max(1e-9);
                let fix = d * s;
                at[a] += fix * fl.fa;
                at[b] -= fix * fl.fb;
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
                let inv_l = 1.0 / l;
                let e = (l / long[k] - 1.0).max(0.0);
                let u = d * inv_l;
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

fn build_csr(n: usize, faces: &[[u32; 3]]) -> Csr {
    let mut start = vec![0u32; n + 1];
    for t in faces {
        for &i in t {
            start[i as usize + 1] += 1;
        }
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut cur = start[..n].to_vec();
    let mut list = vec![0u32; start[n] as usize];
    for (f, t) in faces.iter().enumerate() {
        for &i in t {
            let p = cur[i as usize] as usize;
            cur[i as usize] += 1;
            list[p] = f as u32;
        }
    }
    Csr { start, list }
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

/// Exactly 32 bytes (2 edges per 64-byte cache line).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct LiveEdge {
    a: u32,
    b: u32,
    wa: f32,
    wb: f32,
    long: f32,
    c_stiff: f32,
    c_soft: f32,
    c_comp: f32,
}

/// 20 bytes per fold constraint.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct LiveFold {
    a: u32,
    b: u32,
    rest: f32,
    fa: f32,
    fb: f32,
}

/// Effective XPBD multiplier for `cnt` consecutive projections of the same edge
/// constraint (matching `(g / (w + g))^cnt` residual error instead of parallel springs).
#[inline]
fn repeated_edge_coeff(w_sum: f32, inv_stiff: f32, cnt: u32) -> f32 {
    let c1 = 1.0 / (w_sum + inv_stiff);
    if cnt <= 1 {
        return c1;
    }
    let retain = 1.0 - w_sum * c1;
    let mut sum = 1.0f32;
    let mut p = 1.0f32;
    for _ in 1..cnt {
        p *= retain;
        sum += p;
    }
    c1 * sum
}

#[derive(Clone, Debug, Default)]
struct Live {
    points: Vec<u32>,
    edges: Vec<LiveEdge>,
    folds: Vec<LiveFold>,
    held: Vec<bool>,
    inv_weigh: Vec<f32>,
    web_give: Vec<f32>,
    /// How many points there were.
    known: usize,
    /// Cached `dt` used for `web_give`.
    cached_dt: f32,
    /// Whether topology or weights changed since last cache build.
    dirty: bool,
    /// Where the points were a step ago.
    was: Vec<Vec3>,
}

impl Live {
    fn of(s: &Sheet) -> Self {
        let points = (0..s.at.len() as u32)
            .filter(|&i| !s.fast[i as usize])
            .collect();
        Self {
            points,
            edges: Vec::new(),
            folds: Vec::new(),
            held: s.fast.clone(),
            inv_weigh: vec![0.0; s.at.len()],
            web_give: vec![0.0; s.at.len()],
            known: s.at.len(),
            cached_dt: 0.0,
            dirty: true,
            was: Vec::new(),
        }
    }

    fn sync(&mut self, s: &Sheet, holds: &[Hold], sheet_idx: usize, dt: f32) {
        let n = s.at.len();
        self.held.resize(n, false);
        self.held.copy_from_slice(&s.fast);
        for h in holds {
            if h.sheet == sheet_idx {
                self.held[h.point as usize] = true;
            }
        }
        self.inv_weigh.resize(n, 0.0);
        for i in 0..n {
            self.inv_weigh[i] = if self.held[i] { 0.0 } else { 1.0 / s.weigh[i] };
        }
        self.points.clear();
        self.points
            .extend((0..n as u32).filter(|&i| !s.fast[i as usize]));
        self.known = n;
        let Stuff { thick, soft, stiff, .. } = s.stuff;
        let k_dt2 = (0.5 * 1.1547 * thick) * dt * dt;
        // Deduplicate interior edges across adjacent faces (multiplicity 1 or 2).
        let mut edge_map: FastU64Map<(f32, u32)> = FastU64Map::with_capacity(s.faces.len() * 2);
        for (t, l) in s.faces.iter().zip(&s.long) {
            for c in 0..3 {
                let a = t[c];
                let b = t[(c + 1) % 3];
                if self.held[a as usize] && self.held[b as usize] {
                    continue;
                }
                let key = edge_key(a, b);
                match edge_map.get(key) {
                    Some((len, cnt)) => {
                        edge_map.insert(key, (len, cnt + 1));
                    }
                    None => {
                        edge_map.insert(key, (l[c], 1));
                    }
                }
            }
        }
        self.edges.clear();
        for (key, (long, cnt)) in edge_map.iter() {
            let a = (key >> 32) as u32;
            let b = key as u32;
            let wa = self.inv_weigh[a as usize];
            let wb = self.inv_weigh[b as usize];
            let w_sum = wa + wb;
            self.edges.push(LiveEdge {
                a,
                b,
                wa,
                wb,
                long,
                c_stiff: repeated_edge_coeff(w_sum, 1.0 / (k_dt2 * stiff), cnt),
                c_soft: repeated_edge_coeff(w_sum, 1.0 / (k_dt2 * soft), cnt),
                c_comp: repeated_edge_coeff(w_sum, 1.0 / (k_dt2 * (0.25 * soft)), cnt),
            });
        }
        self.edges.sort_unstable_by_key(|e| (e.a, e.b));
        color_order(n, &mut self.edges, |e| (e.a, e.b));
        let give_fold = 1.0 / (0.02 * k_dt2 * soft);
        self.folds.clear();
        for &([a, b], rest) in &s.folds {
            let wa = self.inv_weigh[a as usize];
            let wb = self.inv_weigh[b as usize];
            let w_sum = wa + wb;
            if w_sum > 0.0 {
                let c = 1.0 / (w_sum + give_fold);
                self.folds.push(LiveFold {
                    a,
                    b,
                    rest,
                    fa: wa * c,
                    fb: wb * c,
                });
            }
        }
        color_order(n, &mut self.folds, |f| (f.a, f.b));
        let web_factor =
            2.0 * s.stuff.peel / (s.stuff.web * s.stuff.web * s.heft * s.stuff.thick * s.stuff.dense)
                * dt
                * dt;
        self.web_give.resize(n, 0.0);
        for i in 0..n {
            self.web_give[i] = 1.0 / (s.weigh[i] * web_factor);
        }
        self.cached_dt = dt;
        self.dirty = false;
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
        self.live[sheet].dirty = true;
        apart
    }

    /// It is eaten: all that hangs together with this point is no longer there. It must have
    /// come off first; nothing happens to what still belongs to the body.
    pub fn eat(&mut self, sheet: usize, point: u32) -> bool {
        let s = &mut self.sheets[sheet];
        let own = s.whole(point);
        if own.iter().zip(&s.fast).any(|(o, f)| *o && *f) {
            return false;
        }
        let at = s.at[point as usize];
        for i in (0..own.len()).filter(|&i| own[i]) {
            (s.at[i], s.speed[i], s.fast[i], s.tied[i]) = (at, Vec3::ZERO, true, false);
        }
        self.live[sheet].dirty = true;
        s.folds();
        true
    }

    /// Takes away shreds of fewer points than this that hang on to nothing.
    pub fn crumbs(&mut self, least: usize) {
        for k in 0..self.sheets.len() {
            let s = &mut self.sheets[k];
            let mut seen = s.fast.clone();
            let round = build_csr(s.at.len(), &s.faces);
            let mut own = Vec::new();
            let mut ate_any = false;
            for first in 0..s.at.len() as u32 {
                if std::mem::replace(&mut seen[first as usize], true) {
                    continue;
                }
                own.clear();
                own.push(first);
                let mut done = 0;
                let mut held = false;
                while done < own.len() {
                    for &f in round.row(own[done] as usize) {
                        for &j in &s.faces[f as usize] {
                            held |= s.fast[j as usize];
                            if !std::mem::replace(&mut seen[j as usize], true) {
                                own.push(j);
                            }
                        }
                    }
                    done += 1;
                }
                if !held && own.len() < least {
                    let at = s.at[first as usize];
                    for &i in &own {
                        let i = i as usize;
                        (s.at[i], s.speed[i], s.fast[i], s.tied[i]) =
                            (at, Vec3::ZERO, true, false);
                    }
                    ate_any = true;
                }
            }
            if ate_any {
                self.live[k].dirty = true;
                s.folds();
            }
        }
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
            let line = (to - from).normalize_or_zero();
            let good = |i: u32| {
                let p = at(s, i);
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
        let mut cuts = FastU64Set::with_capacity(path.len());
        for w in path.windows(2) {
            cuts.insert(edge_key(w[0], w[1]));
        }
        let mut apart = 0;
        for &v in &path {
            if s.fast[v as usize] {
                continue;
            }
            let new = s.part(v, &mut round, |_, _, _, w| cuts.contains(edge_key(v, w)));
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
        self.live[sheet].dirty = true;
        apart
    }

    /// Let time pass. `pull` is what weighs on everything, such as gravity, and `free` what
    /// it can fall on.
    pub fn step(&mut self, time: f32, pull: Vec3, holds: &[Hold], free: Free) {
        self.left += time;
        let n = (self.left / self.tick) as usize;
        self.left -= n as f32 * self.tick;
        if n == 0 {
            return;
        }
        let dt = self.tick;
        for (k, (s, live)) in self.sheets.iter().zip(&mut self.live).enumerate() {
            live.sync(s, holds, k, dt);
        }
        // Held places go to where they are held evenly over the whole time.
        let from: Vec<Vec3> = holds
            .iter()
            .map(|h| self.sheets[h.sheet].at[h.point as usize])
            .collect();
        let inv_n = 1.0 / n as f32;
        for k in 0..n {
            let t = (k + 1) as f32 * inv_n;
            self.small(pull, holds, &from, t, free);
            self.ticks += 1;
            if self
                .ticks
                .is_multiple_of((0.004 / dt).round().max(1.0) as u32)
            {
                self.breaks(holds);
                for (si, (s, live)) in self.sheets.iter().zip(&mut self.live).enumerate() {
                    if live.dirty || live.cached_dt != dt || s.at.len() != live.known {
                        live.sync(s, holds, si, dt);
                    }
                }
            }
        }
    }

    fn small(&mut self, pull: Vec3, holds: &[Hold], from: &[Vec3], t: f32, free: Free) {
        let dt = self.tick;
        let inv_dt = 1.0 / dt;
        let damp = 1.0 - 9.0 * dt;
        for (s, live) in self.sheets.iter_mut().zip(&mut self.live) {
            let pull_dt = pull * (dt / s.heft);
            live.was.clear();
            live.was.reserve(live.points.len());
            for &i in &live.points {
                let i = i as usize;
                live.was.push(s.at[i]);
                s.speed[i] += pull_dt;
                s.at[i] += s.speed[i] * dt;
            }
        }
        for (h, from) in holds.iter().zip(from) {
            self.sheets[h.sheet].at[h.point as usize] = from.lerp(h.to, t);
        }
        let many_large = self.live.iter().filter(|l| l.edges.len() > 16000).count() > 1;
        if many_large {
            std::thread::scope(|scope| {
                let mut layers: Vec<_> = self.sheets.iter_mut().zip(&self.live).collect();
                let first = layers.remove(0);
                for (s, live) in layers {
                    scope.spawn(move || s.pulls(live));
                }
                first.0.pulls(first.1);
            });
        } else {
            for (s, live) in self.sheets.iter_mut().zip(&self.live) {
                s.pulls(live);
            }
        }
        // The web between the layers, and one keeps out of the other.
        for k in 0..self.under.len() {
            let (up, low) = self.sheets.split_at_mut(k + 1);
            let (s, below) = (&mut up[k], &mut low[0]);
            let inv_a = &self.live[k].inv_weigh;
            let inv_b = &self.live[k + 1].inv_weigh;
            let web_give = &self.live[k].web_give;
            let under = &self.under[k];
            let gaps = &self.gap[k];
            for &i in &self.live[k].points {
                let i = i as usize;
                let r = s.root[i] as usize;
                let j = under[r] as usize;
                let wa = inv_a[i];
                let wb = inv_b[j];
                let w = wa + wb;
                if w == 0.0 {
                    continue;
                }
                let q = below.at[j];
                let d = s.at[i] - q;
                if s.tied[i] {
                    let own = s.rest[r].0 - below.rest[j].0;
                    let fix = (d - own) / (w + web_give[i]);
                    s.at[i] -= fix * wa;
                    below.at[j] += fix * wb;
                }
                let n = below.rest[j].1;
                let dn = d.dot(n);
                let deep = dn - 0.8 * gaps[r];
                if deep < 0.0 && (d - n * dn).length_squared() < 0.0004 {
                    let fix = n * (deep / w);
                    s.at[i] -= fix * wa;
                    below.at[j] += fix * wb;
                }
            }
        }
        let last = self.sheets.len() - 1;
        for (k, s) in self.sheets.iter_mut().enumerate() {
            let live = &self.live[k];
            let held = &live.held;
            let inv_w = &live.inv_weigh;
            let web_give = &live.web_give;
            for (&i, &was) in live.points.iter().zip(&live.was) {
                let i = i as usize;
                if held[i] {
                    s.speed[i] = (s.at[i] - was) * inv_dt;
                    continue;
                }
                if k == last {
                    // What fills the body holds it from below, and it hangs on to that.
                    let r = s.rest[s.root[i] as usize];
                    if self.rooted && s.tied[i] {
                        let own = inv_w[i];
                        let fix = (s.at[i] - r.0) * (own / (own + web_give[i]));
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
                let v = (s.at[i] - was) * inv_dt;
                // Wet flesh takes the swing out of every move.
                s.speed[i] = (v * damp).clamp_length_max(8.0);
            }
        }
    }

    fn breaks(&mut self, holds: &[Hold]) {
        for k in 0..self.sheets.len() {
            // The web first.
            if k + 1 == self.sheets.len() && self.rooted {
                let s = &mut self.sheets[k];
                let web = s.stuff.web;
                for i in 0..s.at.len() {
                    if s.tied[i] && !s.fast[i] {
                        let thresh = web * s.even[i];
                        if s.at[i].distance_squared(s.rest[s.root[i] as usize].0)
                            > thresh * thresh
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
            }
            if k + 1 < self.sheets.len() {
                let (up, low) = self.sheets.split_at_mut(k + 1);
                let (s, below) = (&mut up[k], &low[0]);
                let web = s.stuff.web;
                for i in 0..s.at.len() {
                    if !s.tied[i] || s.fast[i] {
                        continue;
                    }
                    let r = s.root[i] as usize;
                    let j = self.under[k][r] as usize;
                    let off = (s.at[i] - below.at[j]) - (s.rest[r].0 - below.rest[j].0);
                    let thresh = web * s.even[i];
                    if off.length_squared() > thresh * thresh {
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
            let held = &self.live[k].held;
            let mut over: Vec<(f32, u32, Vec3)> = (0..s.at.len())
                .filter(|&i| !held[i])
                .filter_map(|i| {
                    let (e, way) = strongest(&pulls[i]);
                    let much = e / (breaks * s.even[i] * if open[i] { notch } else { 1.0 });
                    (much > 1.0).then_some((much, i as u32, way))
                })
                .collect();
            if over.is_empty() {
                continue;
            }
            let _ = holds;
            over.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut round = s.around();
            let mut fresh: Vec<Vec3> = Vec::new();
            for &(_, v, way) in &over {
                let p = s.at[v as usize];
                // One break takes the pull off its neighbours.
                if fresh.len() >= 12 || fresh.iter().any(|q| q.distance_squared(p) < 0.0004) {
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
                self.live[k].dirty = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::repeated_edge_coeff;

    #[test]
    fn repeated_edge_coeff_matches_sequential_xpbd_solves() {
        for (w, g) in [(2.0f32, 2.0f32), (1.5, 0.3), (0.8, 4.0)] {
            for cnt in 1..=3u32 {
                let mut err = 1.0f32;
                let c1 = 1.0 / (w + g);
                for _ in 0..cnt {
                    err -= w * c1 * err;
                }
                let merged_err = 1.0 - w * repeated_edge_coeff(w, g, cnt);
                assert!(
                    (merged_err - err).abs() < 1e-6,
                    "w={w} g={g} cnt={cnt}: merged={merged_err} seq={err}"
                );
            }
        }
        // Regression check for the exact g == w case (0.25 residual, not 0.333).
        let residual_2 = 1.0 - 2.0 * repeated_edge_coeff(2.0, 2.0, 2);
        assert!((residual_2 - 0.25).abs() < 1e-6, "residual_2={residual_2}");
    }
}
