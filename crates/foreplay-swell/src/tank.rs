// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A wave tank in the computer: one swell runs in from deep water, climbs a
//! reef and throws its lip.
//!
//! Water that has not broken yet is a potential flow, so everything about it is
//! known from its boundary. Each step solves Laplace's equation on the outline
//! of the water (boundary elements, straight pieces with linear values), which
//! gives the speed of every point of the surface; the points then move with the
//! water (Longuet-Higgins & Cokelet 1976, and Grilli's wave tanks after them).
//! Nothing about the barrel is drawn: the hollow, the thin roof and the speed
//! of the water running up the face come out of the sum.
//!
//! Units: the depth before the reef is 1, gravity is 1. `x` runs to the beach.

/// How the reef rises and how big the swell is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reef {
    /// Height of the swell over still water, in depths.
    pub height: f64,
    /// Length of the swell compared with a solitary wave of that height (1 = the same).
    pub length: f64,
    /// Depth of the dip that runs ahead of the crest.
    pub trough: f64,
    /// Depth of water on top of the reef.
    pub shelf: f64,
    /// Horizontal run of the reef's front.
    pub ramp: f64,
}

impl Reef {
    /// A heavy reef: thick lip, wide round tube.
    pub const HOLLOW: Reef = Reef { height: 0.45, length: 0.7, trough: 0.12, shelf: 0.20, ramp: 7.0 };
}

/// One point of the water's surface.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Drop {
    pub x: f64,
    pub y: f64,
    /// Velocity potential.
    pub phi: f64,
    /// Where this bit of water lay on the calm sea.
    pub label: f64,
    pub u: f64,
    pub v: f64,
}

/// The surface at one moment, from the open sea to the beach.
#[derive(Clone, Debug, Default)]
pub struct Moment {
    pub time: f64,
    pub skin: Vec<Drop>,
}

#[derive(Clone, Debug)]
pub struct Tank {
    pub reef: Reef,
    pub time: f64,
    pub skin: Vec<Drop>,
    left: f64,
    right: f64,
    bed: Vec<[f64; 2]>,
    /// The finest spacing the surface is ever cut into.
    pub fine: f64,
    /// Water below still level minus above, plus energy, at the start (for checks).
    pub start: (f64, f64),
}

const FAR: f64 = 0.16;

impl Tank {
    #[must_use]
    pub fn new(reef: Reef, fine: f64) -> Self {
        let (left, right) = (-14.0, reef.ramp + 4.0);
        let h = reef.height;
        let crest = -6.0;
        let k = (0.75 * h).sqrt() / reef.length;
        let c = (1.0 + h).sqrt();
        let eta = |x: f64| {
            let s = x - crest;
            let w = 1.9 / k;
            h / (k * s).cosh().powi(2) - reef.trough * (-((s - w * 1.35) / w).powi(2)).exp()
        };
        // a wave that runs one way: the water under it moves at c * eta / (1 + eta)
        let mut skin = Vec::new();
        let (mut x, mut phi) = (left, 0.0);
        let dx = 0.05;
        while x < right + 1e-9 {
            skin.push(Drop { x, y: eta(x), phi, label: x, u: 0.0, v: 0.0 });
            let e = eta(x + 0.5 * dx);
            phi += dx * c * e / (1.0 + e);
            x += dx;
        }
        let mut bed = Vec::new();
        let mut x = left;
        while x < right {
            bed.push([x, bed_at(&reef, x)]);
            x += (-0.4 * bed_at(&reef, x)).clamp(0.04, if x < -2.0 { 0.25 } else { 0.1 });
        }
        bed.push([right, bed_at(&reef, right)]);
        let mut tank = Self { reef, time: 0.0, skin, left, right, bed, fine, start: (0.0, 0.0) };
        tank.recut();
        let q = tank.speeds(&tank.skin.clone());
        tank.keep(&q);
        tank.start = tank.books();
        tank
    }

    #[must_use]
    pub fn bed_at(&self, x: f64) -> f64 {
        bed_at(&self.reef, x)
    }

    /// Volume above still water and total energy.
    #[must_use]
    pub fn books(&self) -> (f64, f64) {
        let (mut vol, mut energy) = (0.0, 0.0);
        for w in self.skin.windows(2) {
            let (a, b) = (w[0], w[1]);
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            vol += dx * (a.y + b.y) * 0.5;
            energy += dx * (a.y * a.y + a.y * b.y + b.y * b.y) / 6.0;
            // q ds = velocity through the surface, outward normal (-dy, dx)
            let qa = -a.u * dy + a.v * dx;
            let qb = -b.u * dy + b.v * dx;
            energy += (a.phi * qa * 2.0 + a.phi * qb + b.phi * qa + b.phi * qb * 2.0) / 12.0;
        }
        (vol, energy)
    }

    fn keep(&mut self, q: &[[f64; 2]]) {
        for (d, q) in self.skin.iter_mut().zip(q) {
            d.u = q[0];
            d.v = q[1];
        }
    }

    /// Velocity of every point of the surface.
    fn speeds(&self, skin: &[Drop]) -> Vec<[f64; 2]> {
        // outline, counter-clockwise: bed left to right, wall up, surface right to left, wall down
        let ns = skin.len();
        let mut p: Vec<[f64; 2]> = self.bed.clone();
        let nb = p.len();
        let wall = |p: &mut Vec<[f64; 2]>, x: f64, y0: f64, y1: f64| {
            let n = ((y1 - y0).abs() / 0.12).ceil().max(2.0) as usize;
            for i in 1..n {
                p.push([x, y0 + (y1 - y0) * i as f64 / n as f64]);
            }
        };
        wall(&mut p, self.right, self.bed[nb - 1][1], skin[ns - 1].y);
        let wr = p.len();
        p.push([self.right, skin[ns - 1].y]); // the wall's own copy of the corner
        let s0 = p.len();
        for d in skin.iter().rev() {
            p.push([d.x, d.y]);
        }
        let s1 = p.len();
        p.push([self.left, skin[0].y]);
        wall(&mut p, self.left, skin[0].y, self.bed[0][1]);
        let n = p.len();
        let is_skin = |i: usize| (s0..s1).contains(&i);
        let phi = |i: usize| skin[ns - 1 - (i - s0)].phi;
        // Precompute segment geometry once (N sqrt/div instead of N^2 hypot/div).
        let segs: Vec<Seg> = (0..n)
            .map(|a| {
                let b = if a + 1 == n { 0 } else { a + 1 };
                if (a == wr && b == s0) || (a == s1 - 1 && b == s1) {
                    return Seg { b, l: 0.0, tx: 0.0, ty: 0.0, f: 0.0, skip: true };
                }
                let (ex, ey) = (p[b][0] - p[a][0], p[b][1] - p[a][1]);
                let l = (ex * ex + ey * ey).sqrt();
                Seg {
                    b,
                    l,
                    tx: ex / l,
                    ty: ey / l,
                    f: 1.0 / (std::f64::consts::TAU * l),
                    skip: false,
                }
            })
            .collect();
        // rows: a x = b
        let cols = n + 1;
        let mut m = vec![0.0f64; n * cols];
        let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).min(4);
        let asm_threads = if n >= 128 { threads } else { 1 };
        let fill_part = |part: usize, chunk: usize, rows: &mut [f64]| {
            let mut hh = vec![0.0; n];
            let mut gg = vec![0.0; n];
            let mut dx_v = vec![0.0; n];
            let mut dy_v = vec![0.0; n];
            let mut r2 = vec![0.0; n];
            let mut ln_r = vec![0.0; n];
            for (r, row) in rows.chunks_mut(cols).enumerate() {
                let i = part * chunk + r;
                // the wall's corner shares its potential with the surface
                if i == wr || i == s1 {
                    row[i] = 1.0;
                    row[n] = if i == wr { phi(s0) } else { phi(s1 - 1) };
                    continue;
                }
                hh.fill(0.0);
                gg.fill(0.0);
                let (ox, oy) = (p[i][0], p[i][1]);
                // Precompute relative coords, squared distance & log once per vertex (halves ln() calls).
                for j in 0..n {
                    let dx = p[j][0] - ox;
                    let dy = p[j][1] - oy;
                    let d2 = dx * dx + dy * dy;
                    dx_v[j] = dx;
                    dy_v[j] = dy;
                    r2[j] = d2;
                    ln_r[j] = if d2 > 1e-24 { d2.ln() } else { 0.0 };
                }
                for (a, seg) in segs.iter().enumerate() {
                    if seg.skip {
                        continue;
                    }
                    let b = seg.b;
                    let (ax, ay) = (dx_v[a], dy_v[a]);
                    let sa = ax * seg.tx + ay * seg.ty;
                    let sb = sa + seg.l;
                    let d = ax * seg.ty - ay * seg.tx;
                    let (ra, rb, la, lb) = (r2[a], r2[b], ln_r[a], ln_r[b]);
                    let th = if d.abs() > 1e-12 { fast_atan2_subtend(d * seg.l, d * d + sa * sb) } else { 0.0 };
                    let h0 = th;
                    let h1 = 0.5 * d * (lb - la);
                    let g0 = 0.5 * (sb * lb - sa * la) - seg.l + d * th;
                    let g1 = 0.25 * (rb * (lb - 1.0) - ra * (la - 1.0));
                    let f = seg.f;
                    hh[a] += (sb * h0 - h1) * f;
                    hh[b] += (h1 - sa * h0) * f;
                    gg[a] += (sb * g0 - g1) * f;
                    gg[b] += (g1 - sa * g0) * f;
                }
                let c: f64 = hh.iter().sum();
                hh[i] -= c;
                let mut rhs = 0.0;
                for j in 0..n {
                    if is_skin(j) {
                        row[j] = -gg[j];
                        rhs -= hh[j] * phi(j);
                    } else {
                        row[j] = hh[j];
                    }
                }
                row[n] = rhs;
            }
        };
        if asm_threads <= 1 {
            fill_part(0, n, &mut m);
        } else {
            let chunk = n.div_ceil(asm_threads);
            std::thread::scope(|sc| {
                for (part, rows) in m.chunks_mut(chunk * cols).enumerate() {
                    sc.spawn(move || fill_part(part, chunk, rows));
                }
            });
        }
        solve(&mut m, n, threads);
        // along the surface: a smooth curve through the points; across it: what was solved
        let xs: Vec<f64> = skin.iter().map(|d| d.x).collect();
        let ys: Vec<f64> = skin.iter().map(|d| d.y).collect();
        let ps: Vec<f64> = skin.iter().map(|d| d.phi).collect();
        let t = chords(&xs, &ys);
        let (dx, dy, dp) = (slopes(&t, &xs), slopes(&t, &ys), slopes(&t, &ps));
        (0..ns)
            .map(|k| {
                let l = dx[k].hypot(dy[k]);
                let (tx, ty) = (dx[k] / l, dy[k] / l);
                let along = dp[k] / l;
                let across = m[(s0 + ns - 1 - k) * cols + n];
                [along * tx - across * ty, along * ty + across * tx]
            })
            .collect()
    }

    /// One step. Returns the time it covered.
    pub fn step(&mut self) -> f64 {
        let s0 = self.skin.clone();
        // `Tank::new` and the end of every `step` already store `speeds(&self.skin)` in `d.u, d.v`.
        let k1: Vec<[f64; 2]> = s0.iter().map(|d| [d.u, d.v]).collect();
        let mut dt: f64 = 0.05;
        for (w, v) in s0.windows(2).zip(k1.windows(2)) {
            let ds = (w[1].x - w[0].x).hypot(w[1].y - w[0].y);
            let sp = v[0][0].hypot(v[0][1]).max(0.4);
            dt = dt.min(0.45 * ds / sp);
        }
        let rate = |s: &[Drop], v: &[[f64; 2]]| -> Vec<[f64; 3]> {
            s.iter().zip(v).map(|(d, v)| [v[0], v[1], 0.5 * (v[0] * v[0] + v[1] * v[1]) - d.y]).collect()
        };
        let push = |r: &[[f64; 3]], h: f64| -> Vec<Drop> {
            s0.iter().zip(r).map(|(d, r)| Drop { x: d.x + h * r[0], y: d.y + h * r[1], phi: d.phi + h * r[2], ..*d }).collect()
        };
        let walls = |mut s: Vec<Drop>| {
            let n = s.len();
            s[0].x = self.left;
            s[n - 1].x = self.right;
            s
        };
        let r1 = rate(&s0, &k1);
        let s = walls(push(&r1, dt * 0.5));
        let r2 = rate(&s, &self.speeds(&s));
        let s = walls(push(&r2, dt * 0.5));
        let r3 = rate(&s, &self.speeds(&s));
        let s = walls(push(&r3, dt));
        let r4 = rate(&s, &self.speeds(&s));
        let sum: Vec<[f64; 3]> = (0..s0.len())
            .map(|i| std::array::from_fn(|c| (r1[i][c] + 2.0 * r2[i][c] + 2.0 * r3[i][c] + r4[i][c]) / 6.0))
            .collect();
        self.skin = walls(push(&sum, dt));
        self.time += dt;
        self.recut();
        let q = self.speeds(&self.skin);
        self.keep(&q);
        dt
    }

    /// Cut the surface afresh: fine where it bends, coarse where it is flat.
    fn recut(&mut self) {
        let s = &self.skin;
        let n = s.len();
        let xs: Vec<f64> = s.iter().map(|d| d.x).collect();
        let ys: Vec<f64> = s.iter().map(|d| d.y).collect();
        let t = chords(&xs, &ys);
        let (dx, dy) = (slopes(&t, &xs), slopes(&t, &ys));
        let turn: Vec<f64> = dx.iter().zip(&dy).map(|(x, y)| y.atan2(*x)).collect();
        let mut want: Vec<f64> = (0..n)
            .map(|i| {
                let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1));
                let mut d = turn[b] - turn[a];
                d -= (d / std::f64::consts::TAU).round() * std::f64::consts::TAU;
                let bend = d.abs() / (t[b] - t[a]);
                (0.14 / bend.max(1e-6)).clamp(self.fine, FAR).min(FAR)
            })
            .collect();
        // sheets close to another part of the surface are cut as fine as they are thin
        for i in 0..n {
            let (xi, yi, ti) = (xs[i], ys[i], t[i]);
            for j in (i + 6)..n {
                let dx = xi - xs[j];
                if dx.abs() >= 0.2 {
                    continue;
                }
                let dy = yi - ys[j];
                if dy.abs() >= 0.2 {
                    continue;
                }
                let gap2 = dx * dx + dy * dy;
                if gap2 >= 0.04 {
                    continue;
                }
                let gap = gap2.sqrt();
                let along = t[j] - ti;
                if along > 3.0 * gap {
                    let w = (gap * 0.6).max(self.fine);
                    want[i] = want[i].min(w);
                    want[j] = want[j].min(w);
                }
            }
        }
        let grow = 0.12;
        for i in 1..n {
            want[i] = want[i].min(want[i - 1] + grow * (t[i] - t[i - 1]));
        }
        for i in (0..n - 1).rev() {
            want[i] = want[i].min(want[i + 1] + grow * (t[i + 1] - t[i]));
        }
        let mut acc = vec![0.0; n];
        for i in 1..n {
            acc[i] = acc[i - 1] + (t[i] - t[i - 1]) * 0.5 * (1.0 / want[i] + 1.0 / want[i - 1]);
        }
        let m = acc[n - 1].ceil() as usize;
        let mut at = Vec::with_capacity(m + 1);
        let mut k = 0;
        for j in 0..=m {
            let g = acc[n - 1] * j as f64 / m as f64;
            while k + 2 < n && acc[k + 1] < g {
                k += 1;
            }
            at.push(t[k] + (t[k + 1] - t[k]) * ((g - acc[k]) / (acc[k + 1] - acc[k])).clamp(0.0, 1.0));
        }
        let col = |f: &dyn Fn(&Drop) -> f64| -> Vec<f64> {
            let v: Vec<f64> = s.iter().map(f).collect();
            let d = slopes(&t, &v);
            let mut out = Vec::with_capacity(at.len());
            let mut ki = 0usize;
            for &a in &at {
                while ki + 2 < n && t[ki + 1] <= a {
                    ki += 1;
                }
                let h = t[ki + 1] - t[ki];
                let u = ((a - t[ki]) / h).clamp(0.0, 1.0);
                let (u2, u3) = (u * u, u * u * u);
                out.push(
                    (2.0 * u3 - 3.0 * u2 + 1.0) * v[ki]
                        + (u3 - 2.0 * u2 + u) * h * d[ki]
                        + (3.0 * u2 - 2.0 * u3) * v[ki + 1]
                        + (u3 - u2) * h * d[ki + 1],
                );
            }
            out
        };
        let mut c = [col(&|d| d.x), col(&|d| d.y), col(&|d| d.phi), col(&|d| d.label)];
        // zigzag from point to point is noise of the sum, not water: take out that and nothing else
        for c in &mut c[..3] {
            let v = c.clone();
            for i in 2..m - 1 {
                c[i] = v[i] - 0.06 * (v[i - 2] - 4.0 * v[i - 1] + 6.0 * v[i] - 4.0 * v[i + 1] + v[i + 2]) / 16.0 * 4.0;
            }
        }
        self.skin = (0..=m).map(|i| Drop { x: c[0][i], y: c[1][i], phi: c[2][i], label: c[3][i], u: 0.0, v: 0.0 }).collect();
        self.skin[0].x = self.left;
        self.skin[m].x = self.right;
    }

    /// The front point of the lip once the face has gone past upright.
    #[must_use]
    pub fn lip(&self) -> Option<usize> {
        // from the beach side: the surface runs back (dx < 0) only under a lip
        let s = &self.skin;
        let mut best = None;
        for i in 1..s.len() - 1 {
            if s[i].x > s[i - 1].x && s[i].x > s[i + 1].x && s[i].y > 0.0 {
                best = Some(i);
            }
        }
        best
    }

    /// Has the lip met the water in front of it?
    #[must_use]
    pub fn landed(&self) -> bool {
        let Some(l) = self.lip() else { return false };
        let s = &self.skin;
        // down the front of the jet to its lowest point; if there is no roof behind it yet, it is no jet
        let mut low = l;
        while low + 1 < s.len() && s[low + 1].y < s[low].y {
            low += 1;
        }
        let mut back = l;
        while back + 1 < s.len() && s[back + 1].x < s[back].x {
            back += 1;
        }
        low < back && s[back..].windows(2).any(|w| w[0].x <= s[low].x && w[1].x > s[low].x && s[low].y - w[0].y.max(w[1].y) < 0.02)
    }
}

fn bed_at(reef: &Reef, x: f64) -> f64 {
    let s = (x / reef.ramp).clamp(0.0, 1.0);
    -1.0 + (1.0 - reef.shelf) * s * s * (3.0 - 2.0 * s)
}

#[derive(Clone, Copy)]
struct Seg {
    b: usize,
    l: f64,
    tx: f64,
    ty: f64,
    f: f64,
    skip: bool,
}

/// Gauss elimination with row swaps and 4-row fused trailing updates;
/// the answer is left in the last column.
fn solve(m: &mut [f64], n: usize, threads: usize) {
    let w = n + 1;
    let block = 32;
    let solve_threads = if n >= 128 { threads } else { 1 };
    let mut k0 = 0;
    while k0 < n {
        let k1 = (k0 + block).min(n);
        for k in k0..k1 {
            let mut best = k;
            let mut best_v = m[k * w + k].abs();
            for i in k + 1..n {
                let v = m[i * w + k].abs();
                if v > best_v {
                    best = i;
                    best_v = v;
                }
            }
            if best != k {
                let (a, b) = m.split_at_mut(best * w);
                a[k * w..(k + 1) * w].swap_with_slice(&mut b[..w]);
            }
            let (top, rest) = m.split_at_mut((k + 1) * w);
            let pivot = &top[k * w..k * w + k1];
            let inv = 1.0 / pivot[k];
            for row in rest.chunks_mut(w) {
                let f = row[k] * inv;
                row[k] = f;
                for j in k + 1..k1 {
                    row[j] -= f * pivot[j];
                }
            }
        }
        // Finish the pivot rows, then update the trailing submatrix 4 pivot rows per pass
        // to cut tail load/store traffic by 4x.
        for k in k0..k1 {
            for i in k + 1..k1 {
                let (a, b) = m.split_at_mut(i * w);
                let f = b[k];
                axpy(&mut b[k1..w], &a[k * w + k1..k * w + w], f);
            }
        }
        let (top, rest) = m.split_at_mut(k1 * w);
        if !rest.is_empty() {
            let top = &*top;
            let apply_block = |part: &mut [f64]| {
                let mut rows_it = part.chunks_exact_mut(w);
                while let Some(r0) = rows_it.next() {
                    let Some(r1) = rows_it.next() else {
                        let (head, tail) = r0.split_at_mut(k1);
                        let mut k = k0;
                        while k + 4 <= k1 {
                            axpy4(
                                tail,
                                &top[k * w + k1..k * w + w],
                                head[k],
                                &top[(k + 1) * w + k1..(k + 1) * w + w],
                                head[k + 1],
                                &top[(k + 2) * w + k1..(k + 2) * w + w],
                                head[k + 2],
                                &top[(k + 3) * w + k1..(k + 3) * w + w],
                                head[k + 3],
                            );
                            k += 4;
                        }
                        while k < k1 {
                            axpy(tail, &top[k * w + k1..k * w + w], head[k]);
                            k += 1;
                        }
                        break;
                    };
                    let (h0, t0) = r0.split_at_mut(k1);
                    let (h1, t1) = r1.split_at_mut(k1);
                    let mut k = k0;
                    while k + 4 <= k1 {
                        axpy4_2rows(
                            t0,
                            t1,
                            &top[k * w + k1..k * w + w],
                            h0[k],
                            h1[k],
                            &top[(k + 1) * w + k1..(k + 1) * w + w],
                            h0[k + 1],
                            h1[k + 1],
                            &top[(k + 2) * w + k1..(k + 2) * w + w],
                            h0[k + 2],
                            h1[k + 2],
                            &top[(k + 3) * w + k1..(k + 3) * w + w],
                            h0[k + 3],
                            h1[k + 3],
                        );
                        k += 4;
                    }
                    while k < k1 {
                        let x = &top[k * w + k1..k * w + w];
                        axpy(t0, x, h0[k]);
                        axpy(t1, x, h1[k]);
                        k += 1;
                    }
                }
            };
            if solve_threads <= 1 {
                apply_block(rest);
            } else {
                let rows = n - k1;
                let per = rows.div_ceil(solve_threads).max(1);
                std::thread::scope(|s| {
                    for part in rest.chunks_mut(per * w) {
                        s.spawn(move || apply_block(part));
                    }
                });
            }
        }
        k0 = k1;
    }
    for k in (0..n).rev() {
        let mut s = m[k * w + n];
        for j in k + 1..n {
            s -= m[k * w + j] * m[j * w + n];
        }
        m[k * w + n] = s / m[k * w + k];
    }
}

#[inline]
fn axpy(y: &mut [f64], x: &[f64], f: f64) {
    for (y, x) in y.iter_mut().zip(x) {
        *y -= f * x;
    }
}

#[inline]
fn fast_atan2_subtend(y: f64, x: f64) -> f64 {
    // Nearly all BEM segments satisfy x > 0 and |y| <= x; evaluate atan(y/x) inline with
    // full f64 accuracy (< 1e-14) via pi/6 range reduction and odd degree-21 Taylor series.
    if x > 0.0 && y.abs() <= x {
        const TAN_PI_12: f64 = 0.267_949_192_431_122_7;
        const SQRT3: f64 = 1.732_050_807_568_877_2;
        const FRAC_PI_6: f64 = std::f64::consts::FRAC_PI_6;
        let t = y / x;
        let s = t.signum();
        let a = t.abs();
        let (u, off) = if a > TAN_PI_12 {
            ((a * SQRT3 - 1.0) / (a + SQRT3), FRAC_PI_6)
        } else {
            (a, 0.0)
        };
        let u2 = u * u;
        let p = u2
            * (-(1.0 / 3.0)
                + u2 * ((1.0 / 5.0)
                    + u2 * (-(1.0 / 7.0)
                        + u2 * ((1.0 / 9.0)
                            + u2 * (-(1.0 / 11.0)
                                + u2 * ((1.0 / 13.0)
                                    + u2 * (-(1.0 / 15.0)
                                        + u2 * ((1.0 / 17.0)
                                            + u2 * (-(1.0 / 19.0) + u2 * (1.0 / 21.0))))))))));
        return s * (off + u + u * p);
    }
    y.atan2(x)
}

#[inline]
fn axpy4(y: &mut [f64], x0: &[f64], f0: f64, x1: &[f64], f1: f64, x2: &[f64], f2: f64, x3: &[f64], f3: f64) {
    let n = y.len();
    let x0 = &x0[..n];
    let x1 = &x1[..n];
    let x2 = &x2[..n];
    let x3 = &x3[..n];
    for j in 0..n {
        y[j] -= f0 * x0[j] + f1 * x1[j] + f2 * x2[j] + f3 * x3[j];
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn axpy4_2rows(
    y0: &mut [f64],
    y1: &mut [f64],
    x0: &[f64],
    f0: f64,
    g0: f64,
    x1: &[f64],
    f1: f64,
    g1: f64,
    x2: &[f64],
    f2: f64,
    g2: f64,
    x3: &[f64],
    f3: f64,
    g3: f64,
) {
    let n = y0.len();
    let y1 = &mut y1[..n];
    let x0 = &x0[..n];
    let x1 = &x1[..n];
    let x2 = &x2[..n];
    let x3 = &x3[..n];
    for j in 0..n {
        let a = x0[j];
        let b = x1[j];
        let c = x2[j];
        let d = x3[j];
        y0[j] -= f0 * a + f1 * b + f2 * c + f3 * d;
        y1[j] -= g0 * a + g1 * b + g2 * c + g3 * d;
    }
}

fn chords(x: &[f64], y: &[f64]) -> Vec<f64> {
    let mut t = vec![0.0; x.len()];
    for i in 1..x.len() {
        t[i] = t[i - 1] + (x[i] - x[i - 1]).hypot(y[i] - y[i - 1]);
    }
    t
}

/// Slopes of the smooth curve (cubic spline) through `v` at `t`.
pub(crate) fn slopes(t: &[f64], v: &[f64]) -> Vec<f64> {
    let n = t.len();
    let mut lo = vec![0.0; n];
    let mut di = vec![1.0; n];
    let mut up = vec![0.0; n];
    let mut r = vec![0.0; n];
    di[0] = 2.0;
    up[0] = 1.0;
    r[0] = 3.0 * (v[1] - v[0]) / (t[1] - t[0]);
    for i in 1..n - 1 {
        let (a, b) = (t[i] - t[i - 1], t[i + 1] - t[i]);
        lo[i] = b;
        di[i] = 2.0 * (a + b);
        up[i] = a;
        r[i] = 3.0 * (b * (v[i] - v[i - 1]) / a + a * (v[i + 1] - v[i]) / b);
    }
    lo[n - 1] = 1.0;
    di[n - 1] = 2.0;
    r[n - 1] = 3.0 * (v[n - 1] - v[n - 2]) / (t[n - 1] - t[n - 2]);
    for i in 1..n {
        let f = lo[i] / di[i - 1];
        di[i] -= f * up[i - 1];
        r[i] -= f * r[i - 1];
    }
    r[n - 1] /= di[n - 1];
    for i in (0..n - 1).rev() {
        r[i] = (r[i] - up[i] * r[i + 1]) / di[i];
    }
    r
}

/// The smooth curve at `a`.
pub(crate) fn curve(t: &[f64], v: &[f64], d: &[f64], a: f64) -> f64 {
    let i = t.partition_point(|&x| x <= a).clamp(1, t.len() - 1) - 1;
    let h = t[i + 1] - t[i];
    let s = ((a - t[i]) / h).clamp(0.0, 1.0);
    let (s2, s3) = (s * s, s * s * s);
    (2.0 * s3 - 3.0 * s2 + 1.0) * v[i] + (s3 - 2.0 * s2 + s) * h * d[i] + (3.0 * s2 - 2.0 * s3) * v[i + 1] + (s3 - s2) * h * d[i + 1]
}

#[cfg(test)]
mod tests {
    use super::{fast_atan2_subtend, solve};

    #[test]
    fn fast_atan2_matches_std_across_quadrants() {
        let mut max_err = 0.0f64;
        for deg in -360..=360 {
            let rad = (deg as f64).to_radians();
            for r in [1e-6, 0.25, 1.0, 7.5] {
                let y = r * rad.sin();
                let x = r * rad.cos();
                let err = (fast_atan2_subtend(y, x) - y.atan2(x)).abs();
                max_err = max_err.max(err);
            }
        }
        for (y, x) in [(0.0, 1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0)] {
            max_err = max_err.max((fast_atan2_subtend(y, x) - y.atan2(x)).abs());
        }
        assert!(max_err < 1e-14, "fast_atan2_subtend max_err={max_err:e}");
    }

    #[test]
    fn solve_handles_odd_matrix_and_odd_thread_chunks() {
        for (n, threads) in [(33, 1), (34, 3), (161, 4), (160, 3)] {
            let w = n + 1;
            let mut m = vec![0.01f64; n * w];
            let rhs = 2.0 + 0.01 * (n - 1) as f64;
            for i in 0..n {
                m[i * w + i] = 2.0;
                m[i * w + n] = rhs;
            }
            solve(&mut m, n, threads);
            let max_err = (0..n).map(|i| (m[i * w + n] - 1.0).abs()).fold(0.0f64, f64::max);
            assert!(max_err < 1e-12, "n={n} threads={threads} max_err={max_err:e}");
        }
    }
}
