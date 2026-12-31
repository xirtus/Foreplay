// SPDX-License-Identifier: MPL-2.0
//! Loose pieces that lean on each other: they grip, roll and go to sleep, so they can lie in a heap.
//!
//! Every piece is a ball to the [`Pile`]. Two pieces that touch push each other apart like stiff,
//! damped springs. The pile remembers how far each touch has slid and turned since it began and
//! pulls it back, up to what friction can hold, so a heap stands still instead of creeping flat.
//! The turning part stands for the corners a real clod has and a ball has not. Pieces that have
//! been still for a moment fall asleep and cost next to nothing until something moves them.
//!
//! The same input gives the same result, in whatever order the pieces come: touches belong to the
//! pieces' own numbers, so the owner may remove and reorder them freely.
use crate::util::*;

/// The time one push between two pieces takes. Stiffness follows from it and from the masses, so
/// it is the same number for crumbs and for boulders.
const PUSH: f32 = 0.010;
/// Ten small steps for each push keep a heap calm.
const STEP: f32 = PUSH / 10.0;
/// Pieces that begin inside each other or inside a wall are eased out no faster than this, in m/s.
const EASE: f32 = 0.5;
/// The share of a piece's cross-section that lies against another: our choice, for rough clods
/// that were not pressed together. Pull goes with the square of the size and weight with its cube,
/// so wet crumbs hang on to each other and big clods do not.
const PATCH: f32 = 0.05;
/// Slower than this, in m/s, counts as still.
const STILL: f32 = 0.03;

/// One loose piece.
#[derive(Debug, Clone, Copy, Default)]
pub struct Stone {
    /// its own number for as long as it exists
    pub id: u32,
    pub x: V3,
    pub v: V3,
    pub w: V3,
    pub r: f32,
    pub kg: f32,
    /// what water makes it stick to other pieces with, in Pa over the patch where they touch
    pub stick: f32,
    /// seconds it has been still; after [`Habit::doze`] it sleeps, and 0 wakes it
    pub still: f32,
    /// the hardest blow of the last step: its direction times the speed in m/s
    pub hit: V3,
    /// touched something in the last step
    pub touched: bool,
}
/// The surface of something that is no stone, as it is near one stone: ground, a wall, a boot.
#[derive(Debug, Clone, Copy)]
pub struct Plane {
    /// the same number for the same thing, from step to step
    pub key: u8,
    pub n: V3,
    /// any point of the surface
    pub at: V3,
    pub v: V3,
}
/// What the pieces are like.
#[derive(Debug, Clone, Copy)]
pub struct Habit {
    /// friction: the steepest slope, as rise over run, that a piece that cannot roll holds on to
    pub grip: f32,
    /// the steepest slope, as rise over run, that a round piece stays on without rolling off
    pub roll: f32,
    /// 0 bounces freely, 1 not at all
    pub dull: f32,
    pub gravity: f32,
    /// seconds of stillness before a piece sleeps
    pub doze: f32,
}
impl Default for Habit {
    fn default() -> Self {
        Self {
            grip: 0.7,
            roll: 0.3,
            dull: 0.6,
            gravity: 9.81,
            doze: 0.3,
        }
    }
}
/// The second party of a touch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Other {
    Plane(u8),
    Stone(u32),
}
#[derive(Debug, Clone, Copy)]
struct Touch {
    a: u32,
    b: Other,
    slide: V3,
    turn: V3,
    gap: f32,
    /// Last seen surface normal for plane touches (detects rotation beneath a sleeping stone).
    n: V3,
}
/// A pair that may touch during this step, by place in the list, with step-invariant spring data.
#[derive(Debug, Clone, Copy)]
struct Near {
    a: usize,
    b: Option<usize>,
    plane: Option<Plane>,
    t: Touch,
    kg: f32,
    r: f32,
    stick: f32,
    k: f32,
    c: f32,
}
#[inline(always)]
fn pair_params(stones: &[Stone], a: usize, b: Option<usize>, h: &Habit) -> (f32, f32, f32, f32, f32) {
    let sa = &stones[a];
    let (kg, r, stick) = match b {
        Some(bi) => {
            let sb = &stones[bi];
            let small = sa.r.min(sb.r);
            (
                sa.kg * sb.kg / (sa.kg + sb.kg),
                sa.r * sb.r / (sa.r + sb.r),
                sa.stick.min(sb.stick) * PATCH * std::f32::consts::PI * small * small,
            )
        }
        None => (sa.kg, sa.r, 0.0),
    };
    let k = kg * (std::f32::consts::PI / PUSH).powi(2);
    let c = 2.0 * h.dull * (k * kg).sqrt();
    (kg, r, stick, k, c)
}
#[derive(Debug, Clone, Copy)]
struct Span {
    start: f32,
    end: f32,
    x: f32,
    y: f32,
    z: f32,
    r: f32,
    id: u32,
    idx: usize,
    awake: bool,
}
#[derive(Debug, Default)]
pub struct Pile {
    pub habit: Habit,
    /// sorted by who touches whom
    touches: Vec<Touch>,
    at: Vec<(u32, usize)>,
    last_ids: Vec<u32>,
    pairs: Vec<Near>,
    plane_pairs: Vec<Near>,
    found: Vec<Plane>,
    spans: Vec<Span>,
    cand: Vec<(u32, u32, usize, usize)>,
    push: Vec<(V3, V3)>,
}
fn asleep(s: &Stone, h: &Habit) -> bool {
    s.still >= h.doze
}
fn flat(v: V3, n: V3) -> V3 {
    v - n * v.dot(n)
}
/// The spring and dashpot of friction: the pull for a stretch and a speed, no more than `most`.
/// The stretch is let out when friction gives way.
fn pull(stretch: &mut V3, speed: V3, k: f32, c: f32, most: f32) -> V3 {
    let f = *stretch * -k - speed * c;
    let l = f.len();
    if l <= most {
        return f;
    }
    let f = f * (most / l.max(1e-20));
    *stretch = (f + speed * c) * (-1.0 / k);
    f
}

impl Pile {
    pub fn new(habit: Habit) -> Self {
        Self {
            habit,
            touches: vec![],
            at: vec![],
            last_ids: vec![],
            pairs: vec![],
            plane_pairs: vec![],
            found: vec![],
            spans: vec![],
            cand: vec![],
            push: vec![],
        }
    }
    /// How many touches it remembers.
    pub fn touches(&self) -> usize {
        self.touches.len()
    }
    /// Move the pieces on by `dt`. `near(stone, reach, out)` adds the surfaces within `reach` of the
    /// middle of a stone; it is asked once for every stone.
    pub fn step(
        &mut self,
        stones: &mut [Stone],
        dt: f32,
        mut near: impl FnMut(&Stone, f32, &mut Vec<Plane>),
    ) {
        if stones.is_empty() || !(dt > 0.0) {
            self.touches.clear();
            self.last_ids.clear();
            return;
        }
        let h = self.habit;
        // how far a piece can get in this step, so one list of neighbours lasts for all of it
        let reach = |s: &Stone| {
            let far = if asleep(s, &h) {
                0.0
            } else {
                (s.v.len() + h.gravity * dt) * dt * 1.2
            };
            s.r + far + 0.001
        };
        self.at.clear();
        let mut sorted = true;
        let mut prev_id = 0u32;
        for (i, s) in stones.iter().enumerate() {
            if i > 0 && s.id < prev_id {
                sorted = false;
            }
            prev_id = s.id;
            self.at.push((s.id, i));
        }
        if !sorted {
            self.at.sort_unstable();
        }
        let same_ids = self.at.len() == self.last_ids.len()
            && self.at.iter().zip(&self.last_ids).all(|(a, &b)| a.0 == b);

        // whoever leaned on a piece that is gone wakes up
        if !same_ids {
            let mut ai = 0usize;
            for t in &self.touches {
                if let Other::Stone(b) = t.b {
                    while ai < self.at.len() && self.at[ai].0 < t.a {
                        ai += 1;
                    }
                    let a_idx = (ai < self.at.len() && self.at[ai].0 == t.a).then(|| self.at[ai].1);
                    let b_slice = if b > t.a { &self.at[ai..] } else { &self.at };
                    let b_idx = b_slice
                        .binary_search_by_key(&b, |a| a.0)
                        .ok()
                        .map(|i| b_slice[i].1);
                    match (a_idx, b_idx) {
                        (Some(i), None) | (None, Some(i)) => stones[i].still = 0.0,
                        _ => {}
                    }
                }
            }
        }
        self.plane_pairs.clear();
        let mut ti = 0usize;
        let mut plane_changed = false;
        let mut all_asleep = true;
        for &(id, i) in &self.at {
            while ti < self.touches.len() && self.touches[ti].a < id {
                ti += 1;
            }
            let plane_start = ti;
            while ti < self.touches.len()
                && self.touches[ti].a == id
                && matches!(self.touches[ti].b, Other::Plane(_))
            {
                ti += 1;
            }
            let old_planes = &self.touches[plane_start..ti];
            let r = reach(&stones[i]);
            self.found.clear();
            near(&stones[i], r, &mut self.found);
            if self.found.len() > 1 {
                self.found.sort_unstable_by_key(|p| p.key);
            }
            let mut seen_keys = [0u64; 4];
            let track_seen = !old_planes.is_empty();
            let mut oi = 0usize;
            let s = &mut stones[i];
            for p in &self.found {
                if track_seen {
                    seen_keys[(p.key >> 6) as usize] |= 1u64 << (p.key & 63);
                }
                let b = Other::Plane(p.key);
                while oi < old_planes.len() && old_planes[oi].b < b {
                    oi += 1;
                }
                let old = (oi < old_planes.len() && old_planes[oi].b == b).then(|| old_planes[oi]);
                let gap = (s.x - p.at).dot(p.n) - s.r;
                // the ground was dug away, heaped up, rotated beneath the stone, or moves into it
                let shift = (gap - old.map_or(gap.max(0.0), |t| t.gap)).abs();
                let rotated = old.is_some_and(|ot| !(ot.n.dot(p.n) >= 0.999));
                if shift > 0.002 + s.r * 0.05
                    || rotated
                    || (gap <= 0.0 && p.v.dot(p.v) > 0.0025)
                {
                    s.still = 0.0;
                }
                if old.is_none() && gap <= 0.0 {
                    plane_changed = true;
                }
                let mut t = old.unwrap_or(Touch {
                    a: s.id,
                    b,
                    slide: V3::default(),
                    turn: V3::default(),
                    gap,
                    n: p.n,
                });
                if rotated {
                    t.n = p.n;
                    plane_changed = true;
                }
                let (kg, r_eff, stick, k, c) = (s.kg, s.r, 0.0, 0.0, 0.0);
                self.plane_pairs.push(Near {
                    a: i,
                    b: None,
                    plane: Some(*p),
                    t,
                    kg,
                    r: r_eff,
                    stick,
                    k,
                    c,
                });
            }
            // a surface it lay on is no longer there at all
            if track_seen {
                for ot in old_planes {
                    if let Other::Plane(k) = ot.b
                        && (seen_keys[(k >> 6) as usize] >> (k & 63)) & 1 == 0
                    {
                        s.still = 0.0;
                        plane_changed = true;
                    }
                }
            }
            if !asleep(s, &h) {
                all_asleep = false;
            }
        }
        // Quiescent fast path: every stone is still asleep, no touched neighbour was removed, and
        // no plane appeared, disappeared, or moved.
        if all_asleep && !plane_changed {
            if !same_ids {
                self.last_ids.clear();
                self.last_ids.extend(self.at.iter().map(|a| a.0));
            }
            for s in stones.iter_mut() {
                s.hit = V3::default();
                s.touched = true;
            }
            return;
        }
        // neighbours: sweep along x, looking only at those whose spans meet
        self.cand.clear();
        if !all_asleep {
            self.spans.clear();
            self.spans.reserve(stones.len());
            for (i, s) in stones.iter().enumerate() {
                let r = reach(s);
                self.spans.push(Span {
                    start: s.x.x - r,
                    end: s.x.x + r,
                    x: s.x.x,
                    y: s.x.y,
                    z: s.x.z,
                    r,
                    id: s.id,
                    idx: i,
                    awake: !asleep(s, &h),
                });
            }
            self.spans
                .sort_unstable_by(|a, b| a.start.total_cmp(&b.start).then(a.id.cmp(&b.id)));
            for (k, p) in self.spans.iter().enumerate() {
                let end = p.end;
                for q in &self.spans[k + 1..] {
                    if q.start > end {
                        break;
                    }
                    if !p.awake && !q.awake {
                        continue;
                    }
                    let r = p.r + q.r;
                    let dz = p.z - q.z;
                    if dz.abs() > r {
                        continue;
                    }
                    let dx = p.x - q.x;
                    let dy = p.y - q.y;
                    if dx * dx + dy * dy + dz * dz > r * r {
                        continue;
                    }
                    if p.id < q.id {
                        self.cand.push((p.id, q.id, p.idx, q.idx));
                    } else {
                        self.cand.push((q.id, p.id, q.idx, p.idx));
                    }
                }
            }
            self.cand.sort_unstable_by_key(|c| (c.0, c.1));
        }
        // Deterministic sorted merge of plane pairs, active candidates, and sleeping stone touches;
        // preserves exact `(t.a, t.b)` ordering with no `binary_search` on `self.touches` or `pairs`.
        self.pairs.clear();
        let mut pi = 0usize;
        let mut ci = 0usize;
        let mut ti = 0usize;
        let mut ai = 0usize;
        let keep_sleeping = |ai: &mut usize, t: Touch, tb: u32| -> Option<Near> {
            while *ai < self.at.len() && self.at[*ai].0 < t.a {
                *ai += 1;
            }
            if *ai < self.at.len() && self.at[*ai].0 == t.a {
                let i = self.at[*ai].1;
                if asleep(&stones[i], &h) {
                    let b_slice = if tb > t.a {
                        &self.at[*ai..]
                    } else {
                        &self.at
                    };
                    return b_slice
                        .binary_search_by_key(&tb, |a| a.0)
                        .ok()
                        .map(|k| b_slice[k].1)
                        .filter(|&j| asleep(&stones[j], &h))
                        .map(|j| {
                            let (kg, r, stick, k, c) = pair_params(stones, i, Some(j), &h);
                            Near {
                                a: i,
                                b: Some(j),
                                plane: None,
                                t,
                                kg,
                                r,
                                stick,
                                k,
                                c,
                            }
                        });
                }
            }
            None
        };
        let new_stone_near = |ca: u32, cb: u32, i: usize, j: usize| {
            let (kg, r, stick, k, c) = pair_params(stones, i, Some(j), &h);
            Near {
                a: i,
                b: Some(j),
                plane: None,
                t: Touch {
                    a: ca,
                    b: Other::Stone(cb),
                    slide: V3::default(),
                    turn: V3::default(),
                    gap: 1e-9,
                    n: V3::default(),
                },
                kg,
                r,
                stick,
                k,
                c,
            }
        };
        loop {
            while ti < self.touches.len() && matches!(self.touches[ti].b, Other::Plane(_)) {
                ti += 1;
            }
            let next_c = self.cand.get(ci).copied();
            let next_t = self.touches.get(ti).copied().and_then(|t| match t.b {
                Other::Stone(b) => Some((t, b)),
                Other::Plane(_) => None,
            });
            let (emit_key, near_opt) = match (next_c, next_t) {
                (Some((ca, cb, i, j)), Some((t, tb))) => match (ca, cb).cmp(&(t.a, tb)) {
                    std::cmp::Ordering::Less => {
                        ci += 1;
                        (ca, Some(new_stone_near(ca, cb, i, j)))
                    }
                    std::cmp::Ordering::Equal => {
                        ci += 1;
                        ti += 1;
                        let (kg, r, stick, k, c) = pair_params(stones, i, Some(j), &h);
                        (
                            ca,
                            Some(Near {
                                a: i,
                                b: Some(j),
                                plane: None,
                                t,
                                kg,
                                r,
                                stick,
                                k,
                                c,
                            }),
                        )
                    }
                    std::cmp::Ordering::Greater => {
                        ti += 1;
                        (t.a, keep_sleeping(&mut ai, t, tb))
                    }
                },
                (Some((ca, cb, i, j)), None) => {
                    ci += 1;
                    (ca, Some(new_stone_near(ca, cb, i, j)))
                }
                (None, Some((t, tb))) => {
                    ti += 1;
                    (t.a, keep_sleeping(&mut ai, t, tb))
                }
                (None, None) => break,
            };
            if let Some(n) = near_opt {
                while pi < self.plane_pairs.len() && self.plane_pairs[pi].t.a <= emit_key {
                    let mut pn = self.plane_pairs[pi];
                    let (kg, r, stick, k, c) = pair_params(stones, pn.a, None, &h);
                    pn.kg = kg;
                    pn.r = r;
                    pn.stick = stick;
                    pn.k = k;
                    pn.c = c;
                    self.pairs.push(pn);
                    pi += 1;
                }
                self.pairs.push(n);
            }
        }
        while pi < self.plane_pairs.len() {
            let mut pn = self.plane_pairs[pi];
            let (kg, r, stick, k, c) = pair_params(stones, pn.a, None, &h);
            pn.kg = kg;
            pn.r = r;
            pn.stick = stick;
            pn.k = k;
            pn.c = c;
            self.pairs.push(pn);
            pi += 1;
        }

        for s in stones.iter_mut() {
            s.hit = V3::default();
            s.touched = false;
        }
        let steps = if all_asleep {
            0
        } else {
            (dt / STEP).ceil().max(1.0) as usize
        };
        if steps > 0 {
            let n = stones.len();
            let e = dt / steps as f32;
            self.push.resize(n, (V3::default(), V3::default()));
            for _ in 0..steps {
                for (p, s) in self.push[..n].iter_mut().zip(stones.iter()) {
                    *p = (v3(0.0, -h.gravity * s.kg, 0.0), V3::default());
                }
                for p in &mut self.pairs {
                    Self::touch(p, stones, &mut self.push[..n], &h, e);
                }
                for (s, (f, m)) in stones.iter_mut().zip(&self.push[..n]) {
                    if asleep(s, &h) {
                        s.v = V3::default();
                        s.w = V3::default();
                        continue;
                    }
                    s.v += *f * (e / s.kg);
                    s.w += *m * (e / (0.4 * s.kg * s.r * s.r));
                    s.x += s.v * e;
                }
            }
        }
        for s in stones.iter_mut() {
            if asleep(s, &h) {
                s.touched = true;
            } else if s.touched && s.v.len() < STILL && s.w.len() * s.r < STILL {
                s.still += dt;
            } else {
                s.still = 0.0;
            }
        }
        self.touches.clear();
        self.touches
            .extend(self.pairs.iter().filter(|p| p.t.gap <= 0.0).map(|p| p.t));
        if !same_ids {
            self.last_ids.clear();
            self.last_ids.extend(self.at.iter().map(|a| a.0));
        }
    }
    fn touch(p: &mut Near, stones: &mut [Stone], push: &mut [(V3, V3)], h: &Habit, e: f32) {
        let a = stones[p.a];
        let sleeps = asleep(&a, h);
        // the other side: where its surface is, how it moves and turns
        let (n, gap, v, w) = match (p.b, p.plane) {
            (Some(b), _) => {
                let b = stones[b];
                if sleeps && asleep(&b, h) {
                    return;
                }
                let d = a.x - b.x;
                let l = d.len();
                let gap = l - a.r - b.r;
                if gap > 0.0 {
                    // what a sleeper leaned on has left it
                    if p.t.gap <= 0.0 {
                        for i in [p.a, p.b.unwrap_or(p.a)] {
                            stones[i].still = 0.0;
                        }
                    }
                    p.t.gap = gap;
                    (p.t.slide, p.t.turn) = Default::default();
                    return;
                }
                let n = if l > 1e-9 {
                    d * (1.0 / l)
                } else {
                    v3(0.0, 1.0, 0.0)
                };
                (n, gap, b.v + b.w.cross(n * b.r), b.w)
            }
            (None, Some(g)) => {
                if sleeps {
                    return;
                }
                let gap = (a.x - g.at).dot(g.n) - a.r;
                (g.n, gap, g.v, V3::default())
            }
            (None, None) => return,
        };
        p.t.gap = gap;
        if gap > 0.0 {
            (p.t.slide, p.t.turn) = Default::default();
            return;
        }
        let (kg, r, stick, k, c) = (p.kg, p.r, p.stick, p.k, p.c);
        let past = a.v + a.w.cross(n * -a.r) - v;
        let vn = past.dot(n);
        let press = (-k * gap - c * vn).clamp(0.0, kg * (EASE - vn).max(0.0) / e);
        // slid so far along the surface as it lies now
        let vt = flat(past, n);
        p.t.slide = flat(p.t.slide, n) + vt * e;
        let drag = pull(&mut p.t.slide, vt, k * 0.28, c * 0.28, h.grip * press);
        // turning on the spot like a top is braked too, or it would never end
        let spin = a.w - w;
        p.t.turn += spin * e;
        let i = 0.4 * r * r;
        let brake = pull(&mut p.t.turn, spin, k * i, c * i, h.roll * r * press);
        let f = n * (press - stick) + drag;
        let blow = |s: &mut Stone, n: V3| {
            s.touched = true;
            if -vn > s.hit.len() {
                s.hit = n * -vn;
            }
        };
        push[p.a].0 += f;
        push[p.a].1 += (n * -a.r).cross(drag) + brake;
        blow(&mut stones[p.a], n);
        if let Some(b) = p.b {
            push[b].0 += f * -1.0;
            push[b].1 += (n * stones[b].r).cross(drag * -1.0) + brake * -1.0;
            blow(&mut stones[b], n * -1.0);
            // a real knock wakes a sleeper, a neighbour that settles does not
            if -vn > STILL * 3.0 {
                for s in [p.a, b] {
                    if asleep(&stones[s], h) {
                        stones[s].still = 0.0;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const DT: f32 = 1.0 / 60.0;

    fn stone(id: u32, x: V3, r: f32) -> Stone {
        Stone {
            id,
            x,
            r,
            kg: 4.19 * r * r * r * 1650.0,
            ..Default::default()
        }
    }
    /// A slope that rises `rise` per metre along x.
    fn slope(rise: f32) -> impl Fn(&Stone, f32, &mut Vec<Plane>) {
        let n = v3(-rise, 1.0, 0.0).norm();
        move |s, reach, out| {
            if s.x.dot(n) < reach {
                out.push(Plane {
                    key: 0,
                    n,
                    at: V3::default(),
                    v: V3::default(),
                });
            }
        }
    }
    /// How far a stone gets in three seconds after it was laid on a slope.
    fn runs(rise: f32, habit: Habit) -> f32 {
        let n = v3(-rise, 1.0, 0.0).norm();
        let mut s = [stone(1, n * 0.05, 0.05)];
        let mut p = Pile::new(habit);
        (0..180).for_each(|_| p.step(&mut s, DT, slope(rise)));
        (s[0].x - n * 0.05).len()
    }
    /// Pour stones on one spot; gives the stones, the pile and its slope as rise over run.
    fn pour(habit: Habit, count: u32) -> (Vec<Stone>, Pile, f32) {
        let (mut s, mut p, mut g) = (vec![], Pile::new(habit), Rng(7));
        for f in 0..count * 2 + 240 {
            if f % 2 == 0 && f / 2 < count {
                let r = 0.012 + 0.008 * g.f();
                // let go just above the heap, as a hand would
                let top = s
                    .iter()
                    .filter(|s: &&Stone| s.x.x.hypot(s.x.z) < 0.06 && s.v.len() < 0.3);
                let top = top.map(|s| s.x.y).fold(0.0, f32::max);
                let t = stone(f, v3(g.s() * 0.03, top + 0.06, g.s() * 0.03), r);
                s.push(t);
            }
            p.step(&mut s, DT, slope(0.0));
        }
        // the flank: the highest stone in each ring, and a line through the rings between the blunt
        // top and the scattered foot
        let mut top = [0.0f32; 40];
        for s in &s {
            let i = (s.x.x.hypot(s.x.z) / 0.02) as usize;
            if i < 40 {
                top[i] = top[i].max(s.x.y + s.r);
            }
        }
        let peak = top.iter().copied().fold(0.0, f32::max);
        let foot = top.iter().position(|&t| t < 0.045).unwrap_or(40);
        let on: Vec<(f32, f32)> = (0..foot)
            .filter(|&i| top[i] < peak * 0.85)
            .map(|i| (i as f32 * 0.02 + 0.01, top[i]))
            .collect();
        let n = on.len().max(1) as f32;
        let (mx, my) = on
            .iter()
            .fold((0.0, 0.0), |m, p| (m.0 + p.0 / n, m.1 + p.1 / n));
        let (a, b) = on.iter().fold((0.0, 1e-9), |s, p| {
            (s.0 + (p.0 - mx) * (my - p.1), s.1 + (p.0 - mx).powi(2))
        });
        (s, p, a / b)
    }

    #[test]
    fn grip_and_roll_hold_exactly_as_steep_as_they_say() {
        let square = Habit {
            grip: 0.5,
            roll: 50.0,
            ..Habit::default()
        };
        assert!(runs(0.46, square) < 0.002, "slid {} m", runs(0.46, square));
        assert!(
            runs(0.54, square) > 0.5,
            "slid only {} m",
            runs(0.54, square)
        );
        let round = Habit {
            grip: 0.9,
            roll: 0.3,
            ..Habit::default()
        };
        assert!(runs(0.27, round) < 0.002, "rolled {} m", runs(0.27, round));
        assert!(
            runs(0.33, round) > 0.3,
            "rolled only {} m",
            runs(0.33, round)
        );
    }
    #[test]
    fn a_ball_that_rolls_freely_is_as_fast_as_theory() {
        // five sevenths of what it would do sliding, as a full ball also has to be set turning
        let free = Habit {
            grip: 0.9,
            roll: 0.0,
            ..Habit::default()
        };
        let (rise, t) = (0.2f32, 3.0);
        let theory = 0.5 * 5.0 / 7.0 * 9.81 * rise / rise.hypot(1.0) * t * t;
        let got = runs(rise, free);
        assert!(
            (got / theory - 1.0).abs() < 0.02,
            "{got} m, theory {theory} m"
        );
    }
    #[test]
    fn a_heap_stands_falls_asleep_and_wakes() {
        let (mut s, mut p, slope_of) = pour(Habit::default(), 260);
        let (_, _, runny) = pour(
            Habit {
                grip: 0.7,
                roll: 0.0,
                ..Habit::default()
            },
            260,
        );
        println!("slope {slope_of}, without rolling resistance {runny}");
        assert!(slope_of > runny * 1.3, "{slope_of} against {runny}");
        let up = |s: &[Stone]| s.iter().filter(|s| s.still < 0.3).count();
        assert_eq!(up(&s), 0, "all asleep");
        let before = s.clone();
        for _ in 0..600 {
            p.step(&mut s, DT, slope(0.0));
        }
        assert!(
            s.iter().zip(&before).all(|(a, b)| a.x == b.x),
            "a sleeping heap does not creep"
        );
        // take one from the bottom of the middle
        let low = (0..s.len()).filter(|&i| s[i].x.y < 0.03).min_by(|&a, &b| {
            let d = |i: usize| s[i].x.x.hypot(s[i].x.z);
            d(a).total_cmp(&d(b))
        });
        s.swap_remove(low.unwrap());
        p.step(&mut s, DT, slope(0.0));
        let woken = up(&s);
        assert!(woken > 2 && woken < 40, "{woken} of {} woke", s.len());
        // and dig the ground away under all of them
        for _ in 0..60 {
            p.step(&mut s, DT, |s: &Stone, reach, out: &mut Vec<Plane>| {
                if s.x.y + 0.2 < reach {
                    out.push(Plane {
                        key: 0,
                        n: v3(0.0, 1.0, 0.0),
                        at: v3(0.0, -0.2, 0.0),
                        v: V3::default(),
                    });
                }
            });
        }
        let top = s.iter().map(|s| s.x.y).fold(-1.0, f32::max);
        let was = before.iter().map(|s| s.x.y).fold(-1.0, f32::max);
        assert!(top < was - 0.15, "it fell from {was} to {top}");
    }
    #[test]
    fn the_order_of_the_pieces_does_not_matter_and_nothing_is_pushed_from_nowhere() {
        let mut g = Rng(3);
        let mut a: Vec<Stone> = (0..60)
            .map(|i| {
                let mut s = stone(i, v3(g.s(), g.s(), g.s()) * 0.12, 0.01 + 0.03 * g.f());
                s.v = v3(g.s(), g.s(), g.s());
                s
            })
            .collect();
        let mut b: Vec<Stone> = a.iter().rev().copied().collect();
        let free = Habit {
            gravity: 0.0,
            ..Habit::default()
        };
        let (mut p, mut q) = (Pile::new(free), Pile::new(free));
        let sum = |s: &[Stone]| s.iter().fold(V3::default(), |m, s| m + s.v * s.kg);
        let was = sum(&a);
        for _ in 0..60 {
            p.step(&mut a, DT, |_, _, _| {});
            q.step(&mut b, DT, |_, _, _| {});
        }
        assert!(
            a.iter()
                .zip(b.iter().rev())
                .all(|(a, b)| a.x == b.x && a.v == b.v)
        );
        let kg: f32 = a.iter().map(|s| s.kg).sum();
        assert!((sum(&a) - was).len() / kg < 1e-4);
    }
    #[test]
    fn wet_crumbs_hang_together_and_big_clods_do_not() {
        // two pieces pressed together, the upper one held: does the lower one hang?
        let hangs = |r: f32, stick: f32| {
            let mut s = [
                stone(1, v3(0.0, 1.0, 0.0), r),
                stone(2, v3(0.0, 1.0 - 1.999 * r, 0.0), r),
            ];
            s.iter_mut().for_each(|s| s.stick = stick);
            let mut p = Pile::new(Habit::default());
            for _ in 0..60 {
                (s[0].x, s[0].v) = (v3(0.0, 1.0, 0.0), V3::default());
                p.step(&mut s, DT / 16.0, |_, _, _| {});
            }
            (s[0].x - s[1].x).len() < 2.05 * r
        };
        // damp sand, 1.2 kPa: the pull carries balls of up to 2.8 mm at rest, less when they are shaken
        assert!(hangs(0.0015, 1200.0) && !hangs(0.004, 1200.0) && !hangs(0.0015, 0.0));
    }
    #[test]
    fn pieces_that_begin_inside_each_other_part_gently() {
        let mut s = [
            stone(1, v3(0.0, 1.0, 0.0), 0.05),
            stone(2, v3(0.01, 1.0, 0.0), 0.05),
        ];
        let mut p = Pile::new(Habit {
            gravity: 0.0,
            ..Habit::default()
        });
        for _ in 0..60 {
            p.step(&mut s, DT, |_, _, _| {});
            assert!((s[0].v - s[1].v).len() < EASE * 1.01);
        }
        assert!((s[0].x - s[1].x).len() >= 0.0999);
    }
    #[test]
    fn zero_negative_and_nan_dt_are_safe() {
        let mut s = [stone(1, v3(0.0, 0.05, 0.0), 0.05)];
        let mut p = Pile::new(Habit::default());
        p.step(&mut s, DT, slope(0.0));
        assert!(p.touches() > 0);
        for dt in [0.0, -0.01, f32::NAN] {
            p.step(&mut s, dt, slope(0.0));
            assert_eq!(p.touches(), 0);
        }
    }
    #[test]
    fn quiescent_pile_tracks_plane_drift_and_stays_sorted() {
        let mut s = [
            stone(10, v3(0.0, 0.049, 0.0), 0.05),
            stone(2, v3(0.20, 0.049, 0.0), 0.05),
            stone(7, v3(0.40, 0.049, 0.0), 0.05),
        ];
        s.iter_mut().for_each(|x| x.still = 1.0);
        let mut p = Pile::new(Habit::default());
        // Initial contact with floor plane.
        p.step(&mut s, DT, slope(0.0));
        assert_eq!(p.touches(), 3);
        assert!(p.touches.windows(2).all(|w| (w[0].a, w[0].b) < (w[1].a, w[1].b)));
        // Unchanged quiescent step keeps exact touches.
        p.step(&mut s, DT, slope(0.0));
        assert_eq!(p.touches(), 3);
        assert!(s.iter().all(|x| x.touched && x.still >= 1.0));
        // Tiny sub-threshold plane drift stays asleep and preserves cached touches.
        p.step(&mut s, DT, |st, reach, out| {
            if st.x.y - 0.0005 < reach {
                out.push(Plane {
                    key: 0,
                    n: v3(0.0, 1.0, 0.0),
                    at: v3(0.0, 0.0005, 0.0),
                    v: V3::default(),
                });
            }
        });
        assert_eq!(p.touches(), 3);
        assert!(s.iter().all(|x| x.still >= 1.0));
        assert!(p.touches.iter().all(|t| (t.gap - (-0.001)).abs() < 1e-6));
        // Above-threshold shift wakes the stones cleanly.
        p.step(&mut s, DT, |st, reach, out| {
            if st.x.y - 0.01 < reach {
                out.push(Plane {
                    key: 0,
                    n: v3(0.0, 1.0, 0.0),
                    at: v3(0.0, 0.01, 0.0),
                    v: V3::default(),
                });
            }
        });
        assert!(s.iter().all(|x| x.still < 0.3));
        // Removing plane wakes sleeping stones that lay on it.
        s.iter_mut().for_each(|x| x.still = 1.0);
        p.step(&mut s, DT, |_, _, _| {});
        assert!(s.iter().all(|x| x.still < 0.3));
    }
    #[test]
    fn tilted_or_tangent_moving_plane_wakes_sleeping_stone() {
        // Tilt the plane directly through the stone's center of mass so `gap` stays unchanged.
        let c = v3(0.0, 0.05, 0.0);
        let mut s = [stone(1, c, 0.05)];
        s[0].still = 1.0;
        let mut p = Pile::new(Habit::default());
        p.step(&mut s, DT, |st, reach, out| {
            if st.x.y < reach {
                out.push(Plane {
                    key: 0,
                    n: v3(0.0, 1.0, 0.0),
                    at: v3(0.0, 0.0, 0.0),
                    v: V3::default(),
                });
            }
        });
        assert_eq!(p.touches(), 1);
        assert!(s[0].still >= 1.0);
        let tilted = v3(0.4, 1.0, 0.0).norm();
        let pivot = c - tilted * 0.05;
        p.step(&mut s, DT, |_, _, out| {
            out.push(Plane {
                key: 0,
                n: tilted,
                at: pivot,
                v: V3::default(),
            });
        });
        assert!(s[0].still < 0.3, "tilted plane must wake sleeping stone");

        // Re-sleep on the tilted plane, then verify it stays asleep with unchanged normal.
        s[0].still = 1.0;
        s[0].v = V3::default();
        s[0].w = V3::default();
        let at_now = s[0].x - tilted * 0.05;
        p.step(&mut s, DT, |_, _, out| {
            out.push(Plane {
                key: 0,
                n: tilted,
                at: at_now,
                v: V3::default(),
            });
        });
        assert!(s[0].still >= 1.0, "same tilted normal should remain asleep");

        // Tangent moving plane at exact contact (`gap == 0.0`) must wake the stone.
        let mut s2 = [stone(2, v3(0.0, 0.05, 0.0), 0.05)];
        s2[0].still = 1.0;
        let mut p2 = Pile::new(Habit::default());
        p2.step(&mut s2, DT, |_, _, out| {
            out.push(Plane {
                key: 0,
                n: v3(0.0, 1.0, 0.0),
                at: v3(0.0, 0.0, 0.0),
                v: v3(0.2, 0.0, 0.0),
            });
        });
        assert!(s2[0].still < 0.3, "tangent moving plane at gap==0 must wake");
    }
    #[test]
    #[ignore = "prints a table"]
    fn slopes() {
        for grip in [0.5, 0.7, 0.9] {
            for roll in [0.0, 0.1, 0.2, 0.3, 0.45, 0.6] {
                let (_, _, s) = pour(
                    Habit {
                        grip,
                        roll,
                        ..Habit::default()
                    },
                    900,
                );
                println!(
                    "grip {grip} roll {roll}: {:.1} degrees",
                    s.atan().to_degrees()
                );
            }
        }
    }
    #[test]
    #[ignore = "a stopwatch"]
    fn speed() {
        let (mut s, mut p, _) = pour(Habit::default(), 1300);
        let asleep = std::time::Instant::now();
        (0..60).for_each(|_| p.step(&mut s, DT, slope(0.0)));
        let asleep = asleep.elapsed().as_secs_f32() / 60.0;
        s.iter_mut().for_each(|s| s.still = 0.0);
        let awake = std::time::Instant::now();
        (0..10).for_each(|_| p.step(&mut s, DT, slope(0.0)));
        let awake = awake.elapsed().as_secs_f32() / 10.0;
        println!(
            "{} stones, {} touches: {:.2} ms asleep, {:.2} ms awake",
            s.len(),
            p.touches(),
            asleep * 1e3,
            awake * 1e3
        );
    }
}
