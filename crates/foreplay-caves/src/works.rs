// SPDX-License-Identifier: MPL-2.0
//! What miners leave in a tunnel: timber sets, boards over them, sleepers and rails.
//!
//! These are meshes of their own, not part of the grid. A vertex of [`Part::Timber`] or
//! [`Part::Iron`] keeps the member's own frame in the channels that rock uses for other things:
//! `bed` and `fresh` are the place across it, `0.5 + metres`; `calcite` is metres along it / 16;
//! `dirt` is its heading, `atan2(z, x) / pi * 0.9` for a lying member and 1 for an upright one.

use bevy_math::{Vec2, Vec3};
use foreplay_quarry::grid::{Grid, layers};
use foreplay_quarry::noise::{Rng, noise, smooth};

use crate::lathe::smooth_normals;
use crate::space::{Space, curve};
use crate::spec::{CaveKind, CaveSpec, Stop};
use crate::thin::{Limits, thin};
use crate::{Part, Piece, TimberSet, Vertex};

/// Rings and sides kept at each level of detail.
const SPARE: [f32; 3] = [1.0, 0.45, 0.16];

/// What the wood below the first level may lose.
const THIN: Limits = Limits {
    far: 0.002,
    bend: 0.25,
    edge: 0.25,
};

/// A length of wood.
#[derive(Clone, Copy)]
struct Beam {
    a: Vec3,
    b: Vec3,
    /// Roughly the way its first side looks.
    side: Vec3,
    /// Half its width and thickness.
    half: Vec2,
    /// A log with its bark off, or sawn square.
    log: bool,
    /// How far it hangs through in the middle.
    sag: f32,
    seed: u64,
}

/// A route as a line that can be asked for the place at a distance from its start.
struct Line {
    stops: Vec<Stop>,
    run: Vec<f32>,
}

impl Line {
    fn new(route: &[Stop]) -> Self {
        let stops = curve(route);
        let mut run = vec![0.0];
        for w in stops.windows(2) {
            run.push(run[run.len() - 1] + w[0].at.distance(w[1].at));
        }
        Self { stops, run }
    }
    fn len(&self) -> f32 {
        self.run[self.run.len() - 1]
    }
    /// Place, level way to the right, half width and height there.
    fn at(&self, run: f32) -> (Vec3, Vec3, f32, f32) {
        let i = self
            .run
            .partition_point(|r| *r <= run)
            .clamp(1, self.run.len() - 1);
        let (a, b) = (self.stops[i - 1], self.stops[i]);
        let t = ((run - self.run[i - 1]) / (self.run[i] - self.run[i - 1])).clamp(0.0, 1.0);
        // turn smoothly from leg to leg
        let way = |k: usize| {
            let lo = k.saturating_sub(1);
            let hi = (k + 1).min(self.stops.len() - 1);
            self.stops[hi].at - self.stops[lo].at
        };
        let d = way(i - 1).lerp(way(i), t);
        (
            a.at.lerp(b.at, t),
            Vec3::new(-d.z, 0.0, d.x).normalize_or(Vec3::X),
            a.half_width + (b.half_width - a.half_width) * t,
            a.height + (b.height - a.height) * t,
        )
    }
}

/// Everything the miners left, each with its levels of detail.
pub fn build(
    spec: &CaveSpec,
    space: &Space,
    g: &Grid,
    open: impl Fn(Vec3) -> f32 + Sync,
) -> (Vec<Vec<Piece>>, Vec<TimberSet>) {
    if spec.kind != CaveKind::Hewn {
        return (Vec::new(), Vec::new());
    }
    let lines: Vec<Line> = spec.routes.iter().map(|r| Line::new(r)).collect();
    let mut beams: Vec<Vec<Beam>> = Vec::new();
    let mut rails = Vec::new();
    let mut frames = Vec::new();
    for (n, line) in lines.iter().enumerate() {
        let mut r = Rng::new(spec.seed ^ 0x7113 ^ ((n as u64) << 20));
        // a later route gives way to the ones before it, and no post stands in any of them
        let free = |p: Vec3, room: f32| {
            lines.iter().enumerate().all(|(m, l)| {
                m == n
                    || l.stops.iter().all(|s| {
                        let d = Vec2::new(s.at.x - p.x, s.at.z - p.z).length();
                        d > room || (s.at.y - p.y).abs() > s.height + 1.0
                    })
            })
        };
        if spec.works.sets > 0.0 {
            sets(spec, g, line, &mut r, &free, &mut beams, &mut frames);
        }
        if spec.works.gauge > 0.0 {
            track(
                spec, space, g, line, n, &mut r, &free, &mut beams, &mut rails,
            );
        }
    }
    let mut out: Vec<Vec<Piece>> = vec![Vec::new(); beams.len() + rails.len()];
    let split = beams.len();
    // Flatten `(beam_set, beam, lod)` jobs so all cores share the heaviest timber beams evenly.
    let mut beam_jobs: Vec<(usize, usize, usize)> = Vec::new();
    for (set_idx, set) in beams.iter().enumerate() {
        for beam_idx in 0..set.len() {
            for lod_idx in 0..SPARE.len() {
                beam_jobs.push((set_idx, beam_idx, lod_idx));
            }
        }
    }
    // Schedule finest LODs first (LPT) so tail workers never wait on a single `detail=1.0` beam.
    beam_jobs.sort_unstable_by_key(|&(si, bi, li)| {
        let len_bits = beams[si][bi].a.distance_squared(beams[si][bi].b).to_bits();
        (li, std::cmp::Reverse(len_bits))
    });
    let mut built_beams: Vec<Piece> = vec![Piece::default(); beam_jobs.len()];
    let job_order: Vec<(usize, usize, usize, usize)> = beam_jobs
        .iter()
        .enumerate()
        .map(|(job_idx, &(si, bi, li))| (job_idx, si, bi, li))
        .collect();
    let next_job = std::sync::atomic::AtomicUsize::new(0);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
    let beam_results: Vec<Vec<(usize, Piece)>> = std::thread::scope(|sc| {
        let workers: Vec<_> = (0..cores)
            .map(|_| {
                let next_job = &next_job;
                let beams = &beams;
                let beam_jobs = &beam_jobs;
                let open = &open;
                sc.spawn(move || {
                    let mut mine = Vec::new();
                    loop {
                        let idx = next_job.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&(si, bi, li)) = beam_jobs.get(idx) else {
                            break;
                        };
                        let k = SPARE[li];
                        let mut one = Piece::default();
                        wood(&mut one, &beams[si][bi], k);
                        if k < 1.0 {
                            one = thin(&one, &THIN);
                            bury(&mut one, g);
                        }
                        for v in &mut one.vertices {
                            let at = Vec3::from(v.pos);
                            v.open = open(at + Vec3::from(v.normal) * (0.03 + g.h));
                            v.wet = smooth(0.35, 0.02, g.sample(at + Vec3::Y * 0.02)) * 0.7;
                        }
                        mine.push((idx, one));
                    }
                    mine
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().expect("beam worker"))
            .collect()
    });
    for (idx, p) in beam_results.into_iter().flatten() {
        built_beams[idx] = p;
    }
    // Reassemble in exact original `(set_idx, beam_idx, lod_idx)` order for bit-exact parity.
    let mut job_lookup = vec![vec![[0usize; SPARE.len()]; 0]; split];
    for (si, set) in beams.iter().enumerate() {
        job_lookup[si].resize(set.len(), [0usize; SPARE.len()]);
    }
    for (job_idx, si, bi, li) in job_order {
        job_lookup[si][bi][li] = job_idx;
    }
    for si in 0..split {
        let mut lods: Vec<Piece> = (0..SPARE.len())
            .map(|_| Piece {
                part: Part::Timber,
                ..Piece::default()
            })
            .collect();
        for slots in &job_lookup[si] {
            for (li, &job_idx) in slots.iter().enumerate() {
                let one = &mut built_beams[job_idx];
                let base = lods[li].vertices.len() as u32;
                lods[li].vertices.append(&mut one.vertices);
                lods[li].indices.extend(one.indices.iter().map(|i| i + base));
            }
        }
        out[si] = lods;
    }
    layers(&mut out[split..], 1, |i, l| {
        l[0] = SPARE
            .iter()
            .map(|k| {
                let mut p = rail(&rails[i], *k);
                for v in &mut p.vertices {
                    let at = Vec3::from(v.pos);
                    v.open = open(at + Vec3::from(v.normal) * (0.03 + g.h));
                    // the foot stands in the wet
                    v.wet = smooth(0.35, 0.02, g.sample(at + Vec3::Y * 0.02)) * 0.7;
                }
                p
            })
            .collect();
    });
    (out, frames)
}

/// Leaves out what lies in the rock or in the muck, where nobody sees it.
fn bury(m: &mut Piece, g: &Grid) {
    let deep: Vec<bool> = m
        .vertices
        .iter()
        .map(|v| g.sample(Vec3::from(v.pos)) < -0.35 * g.h)
        .collect();
    let mut map = vec![u32::MAX; deep.len()];
    let mut kept = Vec::new();
    let mut indices = Vec::new();
    for t in m.indices.chunks_exact(3) {
        if t.iter().all(|i| deep[*i as usize]) {
            continue;
        }
        for i in t {
            let to = &mut map[*i as usize];
            if *to == u32::MAX {
                *to = kept.len() as u32;
                kept.push(m.vertices[*i as usize]);
            }
            indices.push(*to);
        }
    }
    m.vertices = kept;
    m.indices = indices;
}

/// Height of the floor below `p`.
fn ground(g: &Grid, p: Vec3) -> f32 {
    let mut y = p.y;
    for _ in 0..400 {
        let d = g.sample(Vec3::new(p.x, y, p.z));
        if d <= 0.0 || y < g.origin.y {
            break;
        }
        y -= d.max(g.h * 0.2);
    }
    y
}

/// Two posts and a cap at even steps, with boards from cap to cap.
#[allow(clippy::too_many_arguments)]
fn sets(
    spec: &CaveSpec,
    g: &Grid,
    line: &Line,
    r: &mut Rng,
    free: &dyn Fn(Vec3, f32) -> bool,
    out: &mut Vec<Vec<Beam>>,
    frames: &mut Vec<TimberSet>,
) {
    let mut last: Option<(Vec3, Vec3, f32)> = None;
    let mut run = 0.6 + 0.5 * spec.works.sets * r.f();
    while run < line.len() - 0.4 {
        let here = run + 0.10 * r.s();
        run += spec.works.sets * r.range(0.9, 1.1);
        let before = last.take();
        let (c, side, w, h) = line.at(here);
        let post = 0.095;
        let cap = 0.115;
        let top = (spec.walker.height + 0.10).max(h * 0.76);
        let spring = (h - w).max(h * 0.45);
        if top + 2.0 * cap > h - 0.05 {
            continue;
        }
        let bulge = ((top - spring) / (h - spring)).clamp(0.0, 0.95);
        let arm = w * libm::sqrtf(1.0 - bulge * bulge) - post - 0.02;
        if arm - post < spec.walker.half_width + 0.05 || !free(c, w + 0.9) {
            continue;
        }
        let roof = c + Vec3::Y * (top + cap);
        // only where rock is close on both sides and above: not in rooms or out in the open
        let snug = |p: Vec3, d: f32| g.sample(p) < d;
        if !(snug(roof + side * arm, 0.45)
            && snug(roof - side * arm, 0.45)
            && snug(roof + Vec3::Y * 0.25, 0.8))
        {
            continue;
        }
        let along = Vec3::new(side.z, 0.0, -side.x);
        let mut set = Vec::new();
        for s in [-1.0f32, 1.0] {
            let head = c + side * (s * arm) + Vec3::Y * top;
            let foot = head + side * (s * r.range(0.02, 0.08)) + along * (0.05 * r.s());
            let y = ground(g, Vec3::new(foot.x, c.y + 1.0, foot.z)) - 0.06;
            set.push(Beam {
                a: Vec3::new(foot.x, y, foot.z),
                b: head + along * (0.02 * r.s()),
                side,
                half: Vec2::splat(post * r.range(0.88, 1.1)),
                log: true,
                sag: 0.012 * r.s(),
                seed: r.next_u64(),
            });
            // a wedge between the cap and the rock
            let wedge = head + side * (s * 0.02) + Vec3::Y * (2.0 * cap + 0.012);
            set.push(Beam {
                a: wedge - along * 0.13,
                b: wedge + along * 0.15 + Vec3::Y * 0.03,
                side,
                half: Vec2::new(0.05, 0.022),
                log: false,
                sag: 0.0,
                seed: r.next_u64(),
            });
        }
        let lean = 0.025 * r.s();
        let reach = arm + r.range(0.10, 0.17);
        set.push(Beam {
            a: c - side * reach + Vec3::Y * (top + cap * 0.93 - lean),
            b: c + side * (arm + r.range(0.10, 0.17)) + Vec3::Y * (top + cap * 0.93 + lean),
            side: Vec3::Y,
            half: Vec2::splat(cap * r.range(0.93, 1.05)),
            log: true,
            sag: 0.02 * r.f(),
            seed: r.next_u64(),
        });
        // each side pushed its post and its wedge, and the cap came last
        let line = |b: &Beam| [b.a, b.b];
        frames.push(TimberSet {
            posts: [line(&set[0]), line(&set[2])],
            cap: line(&set[4]),
            post_radius: set[0].half.x.max(set[2].half.x),
            cap_radius: set[4].half.x,
        });
        out.push(set);
        let deck = c + Vec3::Y * (top + 2.0 * cap + 0.018);
        if let Some((from, fs, farm)) = before {
            boards(from, fs, farm, deck, side, arm, r, out);
        }
        last = Some((deck, side, arm));
    }
}

/// Boards that lie from one cap to the next and hold the small stuff up. Some are gone.
#[allow(clippy::too_many_arguments)]
fn boards(
    from: Vec3,
    fs: Vec3,
    farm: f32,
    to: Vec3,
    ts: Vec3,
    tarm: f32,
    r: &mut Rng,
    out: &mut Vec<Vec<Beam>>,
) {
    let kept = if r.f() < 0.30 { 0.15 } else { 0.85 };
    let mut bay = Vec::new();
    let arm = farm.min(tarm) * 0.93;
    let mut x = -arm;
    while x < arm - 0.05 {
        let half = r.range(0.065, 0.105);
        let mid = x + half;
        x += 2.0 * half + r.range(0.008, 0.05);
        if r.f() > kept || mid > arm {
            continue;
        }
        let a = from + fs * (mid + 0.02 * r.s());
        let b = to + ts * (mid + 0.03 * r.s());
        let d = (b - a).normalize();
        bay.push(Beam {
            a: a - d * r.range(0.08, 0.20) + Vec3::Y * 0.008 * r.f(),
            b: b + d * r.range(0.08, 0.20) + Vec3::Y * 0.008 * r.f(),
            side: fs,
            half: Vec2::new(half, r.range(0.013, 0.019)),
            log: false,
            sag: 0.012 + 0.05 * r.f() * r.f(),
            seed: r.next_u64(),
        });
    }
    if !bay.is_empty() {
        out.push(bay);
    }
}

/// Sleepers half sunk in the muck, and two rails on them, in lengths of a few metres.
#[allow(clippy::too_many_arguments)]
fn track(
    spec: &CaveSpec,
    space: &Space,
    g: &Grid,
    line: &Line,
    route: usize,
    r: &mut Rng,
    free: &dyn Fn(Vec3, f32) -> bool,
    out: &mut Vec<Vec<Beam>>,
    rails: &mut Vec<Vec<Vec3>>,
) {
    let gauge = spec.works.gauge;
    // Height of the top of the sleepers. It eases over what the floor really does.
    let bed = |run: f32| {
        let (c, side, _, _) = line.at(run);
        let mut sum = 0.0;
        for k in [-1.0f32, 0.0, 1.0] {
            let p = c + side * (k * gauge * 0.5);
            sum += ground(g, p + Vec3::Y * 0.9);
        }
        sum / 3.0
    };
    let n = (line.len() / 0.25) as usize + 1;
    let raw: Vec<f32> = (0..=n)
        .map(|i| {
            let run = i as f32 * 0.25;
            let plan = line.at(run).0.y + space.grade(run);
            // a wrong guess of the floor may not throw the rail up
            bed(run).clamp(plan - 0.12, plan + 0.12)
        })
        .collect();
    let top = |run: f32| {
        let x = run / 0.25;
        let (mut s, mut w) = (0.0, 0.0);
        for k in -5i32..=5 {
            let i = (x.round() as i32 + k).clamp(0, n as i32);
            let d = (i as f32 - x) / 2.6;
            let q = libm::expf(-d * d);
            s += raw[i as usize] * q;
            w += q;
        }
        s / w + 0.022
    };
    let ok = |run: f32| route == 0 || free(line.at(run).0, 1.6);
    let mut group = Vec::new();
    let mut run = 0.25;
    while run < line.len() - 0.1 {
        let (c, side, _, _) = line.at(run);
        let along = Vec3::new(side.z, 0.0, -side.x);
        let half = Vec2::new(r.range(0.055, 0.080), r.range(0.045, 0.06));
        let skew = along * (0.04 * r.s());
        let long = gauge * 0.5 + r.range(0.16, 0.26);
        let y = Vec3::Y * (top(run) - c.y - half.y + 0.004 * r.s());
        if ok(run) {
            group.push(Beam {
                a: c - side * long - skew + y,
                b: c + side * (gauge * 0.5 + r.range(0.16, 0.26)) + skew + y,
                side: along,
                half,
                log: false,
                sag: 0.0,
                seed: r.next_u64(),
            });
        }
        if group.len() == 6 {
            out.push(std::mem::take(&mut group));
        }
        run += r.range(0.56, 0.72);
    }
    if !group.is_empty() {
        out.push(group);
    }
    // rails come in lengths, and no joint is quite true
    let mut from = 0.05;
    while from < line.len() - 0.3 {
        let to = (from + 4.0).min(line.len() - 0.05);
        for s in [-1.0f32, 1.0] {
            let (off, dip) = (0.008 * r.s(), 0.006 * r.s());
            let steps = ((to - from) / 0.12).ceil() as usize;
            let mut part = Vec::new();
            for i in 0..=steps {
                let run = from + 0.006 + (to - from - 0.012) * i as f32 / steps as f32;
                if !ok(run) {
                    if part.len() > 1 {
                        rails.push(std::mem::take(&mut part));
                    }
                    part.clear();
                    continue;
                }
                let (c, side, _, _) = line.at(run);
                let wave = 0.006 * noise(Vec3::new(run * 1.3, s * 7.0, 1.0));
                let p = c + side * (s * gauge * 0.5 + off + wave);
                let lift = 0.004 * noise(Vec3::new(run * 0.9, s * 7.0, 9.0)) + dip;
                part.push(Vec3::new(p.x, top(run) + lift.max(-0.004), p.z));
            }
            if part.len() > 1 {
                rails.push(part);
            }
        }
        from = to;
    }
}

/// Heading of a member for the look.
fn heading(w: Vec3) -> f32 {
    if w.y.abs() > 0.7 {
        return 1.0;
    }
    let a = libm::atan2f(w.z, w.x) / std::f32::consts::PI;
    (if a < 0.0 { a + 1.0 } else { a }).min(1.0) * 0.9
}

/// Adds a length of wood: grain that stands up, splits from drying, knots, broken ends.
fn wood(m: &mut Piece, b: &Beam, detail: f32) {
    let mut r = Rng::new(b.seed);
    let o = r.offset();
    let long = b.a.distance(b.b);
    let w = (b.b - b.a) / long;
    let u = (b.side - w * b.side.dot(w)).normalize_or(w.any_orthonormal_vector());
    let v = w.cross(u);
    let size = b.half.max_element();
    let around = ((if b.log { 72.0 } else { 56.0 } * detail) as usize).max(8);
    let rings = ((long / 0.022 * detail) as usize).clamp(2, 220);
    // splits: where they start around the log, how wide, how deep (stack-allocated)
    let split_count = if b.log { 5 } else { 2 };
    let mut splits_buf = [(0.0f32, 0.0f32, 0.0f32, 0.0f32); 5];
    for slot in &mut splits_buf[..split_count] {
        *slot = (
            r.range(0.0, std::f32::consts::TAU),
            r.range(0.03, 0.07),
            r.range(0.05, 0.16),
            r.range(0.0, 1.0),
        );
    }
    let splits = &splits_buf[..split_count];
    let knot_count = if b.log { 5 } else { 1 };
    let mut knots_buf = [(0.0f32, 0.0f32); 5];
    for slot in &mut knots_buf[..knot_count] {
        *slot = (r.range(0.0, std::f32::consts::TAU), r.range(0.1, 0.9));
    }
    let knots = &knots_buf[..knot_count];
    let taper = r.range(0.0, 0.12);
    let trig: Vec<(f32, f32, f32, f32)> = (0..around)
        .map(|i| {
            let t = i as f32 / around as f32 * std::f32::consts::TAU;
            let (s, c) = (libm::sinf(t), libm::cosf(t));
            let p_sq = if b.log {
                1.0
            } else {
                let c2 = c * c;
                let c4 = c2 * c2;
                let s2 = s * s;
                let s4 = s2 * s2;
                1.0 / (c4 * c4 * c4 * c2 + s4 * s4 * s4 * s2).powf(1.0 / 14.0)
            };
            (t, s, c, p_sq)
        })
        .collect();
    let point = |k: f32, (t, s, c, p_sq): (f32, f32, f32, f32), inner: f32| {
        let z = k * long;
        let (mut x, mut y);
        if b.log {
            let fat = 1.0 + taper * (0.5 - k) + 0.05 * noise(o + Vec3::new(c, s, z * 1.6));
            x = c * b.half.x * fat;
            y = s * b.half.y * fat;
        } else {
            // sawn, with corners that wore round
            let chip = 1.0 - 0.75 * smooth(-0.05, 0.6, noise(o + Vec3::new(c, s, z * 3.0)));
            let p = 1.0 + (p_sq - 1.0) * chip;
            x = c * p * b.half.x;
            y = s * p * b.half.y;
        }
        let q = Vec2::new(x, y);
        let out = q.normalize_or_zero();
        // grain runs along: quick to change across, slow along
        let g = Vec3::new(x * 95.0, y * 95.0, z * 1.1) + o;
        let mut d = 0.0016 * noise(g) + 0.0011 * noise(g * Vec3::new(2.2, 2.2, 1.7));
        // knocks, rot and axe cuts
        let knock = noise(o + Vec3::new(x * 9.0, y * 9.0, z * 4.5));
        d -= size * 0.10 * smooth(0.10, 0.55, knock);
        d -= size * 0.035 * noise(o + Vec3::new(x * 22.0, y * 22.0, z * 9.0)).abs();
        for (at, wide, deep, seat) in splits {
            let bend = 0.10 * noise(Vec3::new(z * 1.7, *at, 3.0)) + 0.18 * (k - 0.5) * (seat - 0.5);
            let gap = (t - at - bend + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
                - std::f32::consts::PI;
            let ends = smooth(0.42, 0.05, (k - seat * 0.6 - 0.2).abs());
            d -= size * deep * ends * smooth(*wide, 0.0, gap.abs());
        }
        for (at, seat) in knots {
            let gap = (t - at + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
                - std::f32::consts::PI;
            let far = Vec2::new(gap * size, (k - seat) * long * 0.6).length();
            d += 0.10 * size * smooth(0.035, 0.0, far);
        }
        x += out.x * d;
        y += out.y * d;
        x *= inner;
        y *= inner;
        let hang = b.sag * 4.0 * k * (1.0 - k);
        let droop = if w.y.abs() > 0.7 { u } else { -Vec3::Y };
        let p = b.a + w * z + u * x + v * y + droop * hang;
        (p, x, y, z)
    };
    let head = heading(w);
    let put = |m: &mut Piece, (p, x, y, z): (Vec3, f32, f32, f32)| {
        m.vertices.push(Vertex {
            pos: p.to_array(),
            bed: 0.5 + x,
            fresh: 0.5 + y,
            calcite: (z / 16.0).clamp(0.0, 1.0),
            dirt: head,
            ..Vertex::default()
        });
    };
    let mut part = Piece::default();
    for j in 0..=rings {
        let k = j as f32 / rings as f32;
        for &tr in &trig {
            put(&mut part, point(k, tr, 1.0));
        }
    }
    let n = around as u32;
    let mut quad = |a: u32, b: u32, c: u32, d: u32| {
        part.indices.extend_from_slice(&[a, b, c, a, c, d]);
    };
    for j in 0..rings as u32 {
        for i in 0..n {
            let k = (i + 1) % n;
            quad(j * n + i, j * n + k, (j + 1) * n + k, (j + 1) * n + i);
        }
    }
    // the cut ends have points of their own, so their edge stays sharp
    for (k, flip) in [(0.0f32, true), (1.0, false)] {
        let base = part.vertices.len() as u32;
        let steps = [1.0f32, 0.72, 0.4];
        let mut end = |i: usize, s: f32| {
            let (mut p, x, y, z) = point(k, trig[i], s);
            // the edge itself is the edge of the side, with no gap
            let rough = 0.05 * size * noise(Vec3::new(x * 60.0, y * 60.0, k * 9.0) + o);
            let rough = if s < 1.0 { rough } else { 0.0 };
            p += w * (if flip { -1.0 } else { 1.0 }) * (rough + 0.03 * size * (1.0 - s));
            put(&mut part, (p, x, y, z));
        };
        for s in steps {
            for i in 0..around {
                end(i, s);
            }
        }
        end(0, 0.0);
        let last = base + (steps.len() as u32 - 1) * n;
        for i in 0..n {
            let (a, b, c) = (last + i, last + (i + 1) % n, last + n);
            let t = if flip { [a, c, b] } else { [a, b, c] };
            part.indices.extend_from_slice(&t);
        }
        for j in 0..steps.len() as u32 - 1 {
            for i in 0..n {
                let e = (i + 1) % n;
                let (a, b) = (base + j * n + i, base + j * n + e);
                let (c, d) = (b + n, a + n);
                if flip {
                    part.indices.extend_from_slice(&[a, c, b, a, d, c]);
                } else {
                    part.indices.extend_from_slice(&[a, b, c, a, c, d]);
                }
            }
        }
    }
    smooth_normals(&mut part);
    let base = m.vertices.len() as u32;
    m.vertices.append(&mut part.vertices);
    m.indices.extend(part.indices.iter().map(|i| i + base));
}

/// A flat-footed rail along `line`, whose points are the middle of its foot.
fn rail(line: &[Vec3], detail: f32) -> Piece {
    // right half of the section from the foot up, metres
    const HALF: [(f32, f32); 9] = [
        (0.034, 0.000),
        (0.034, 0.005),
        (0.009, 0.013),
        (0.005, 0.020),
        (0.005, 0.046),
        (0.016, 0.052),
        (0.018, 0.058),
        (0.016, 0.066),
        (0.009, 0.070),
    ];
    let ring: Vec<Vec2> = HALF
        .iter()
        .map(|p| Vec2::new(p.0, p.1))
        .chain(HALF.iter().rev().map(|p| Vec2::new(-p.0, p.1)))
        .collect();
    let every = if detail > 0.9 {
        1
    } else if detail > 0.3 {
        3
    } else {
        8
    };
    let mut spots: Vec<usize> = (0..line.len()).step_by(every).collect();
    if spots.last() != Some(&(line.len() - 1)) {
        spots.push(line.len() - 1);
    }
    let mut m = Piece {
        part: Part::Iron,
        ..Piece::default()
    };
    let n = ring.len();
    let mut z = 0.0;
    let mut last = line[0];
    for &k in &spots {
        let d = line[(k + 1).min(line.len() - 1)] - line[k.saturating_sub(1)];
        let w = d.normalize_or(Vec3::Z);
        let side = Vec3::new(-w.z, 0.0, w.x).normalize_or(Vec3::X);
        z += line[k].distance(last);
        last = line[k];
        // two points at every corner: each face keeps its own normal
        for i in 0..n {
            for c in [ring[i], ring[(i + 1) % n]] {
                let e = (ring[(i + 1) % n] - ring[i]).normalize();
                let out = side * e.y - Vec3::Y * e.x;
                m.vertices.push(Vertex {
                    pos: (line[k] + side * c.x + Vec3::Y * c.y).to_array(),
                    normal: out.to_array(),
                    bed: 0.5 + c.x,
                    fresh: 0.5 + c.y,
                    calcite: (z / 16.0).clamp(0.0, 1.0),
                    dirt: heading(w),
                    ..Vertex::default()
                });
            }
        }
    }
    let row = 2 * n as u32;
    for j in 0..spots.len() as u32 - 1 {
        for i in 0..n as u32 {
            let (a, b) = (j * row + 2 * i, j * row + 2 * i + 1);
            m.indices
                .extend_from_slice(&[a, b + row, b, a, a + row, b + row]);
        }
    }
    // the ends
    for (j, flip) in [(0, false), (spots.len() as u32 - 1, true)] {
        let face = |i: u32| j * row + 2 * i;
        for i in 0..n as u32 / 2 - 1 {
            let o = n as u32 - 1 - i;
            let (a, b, c, d) = (face(i), face(i + 1), face(o - 1), face(o));
            if flip {
                m.indices.extend_from_slice(&[a, c, b, a, d, c]);
            } else {
                m.indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
    }
    m
}
