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

#[derive(Clone, Debug, Default)]
struct TankScratch {
    p: Vec<[f64; 2]>,
    segs: Vec<Seg>,
    m: Vec<f64>,
    r2_sym: Vec<f64>,
    ln_sym: Vec<f64>,
    xs: Vec<f64>,
    ys: Vec<f64>,
    ps: Vec<f64>,
    t: Vec<f64>,
    dx: Vec<f64>,
    dy: Vec<f64>,
    dp: Vec<f64>,
    sp_di: Vec<f64>,
    sp_up: Vec<f64>,
    s0: Vec<Drop>,
    s_tmp: Vec<Drop>,
    k1: Vec<[f64; 2]>,
    v_tmp: Vec<[f64; 2]>,
    r1: Vec<[f64; 3]>,
    r2: Vec<[f64; 3]>,
    r3: Vec<[f64; 3]>,
    r4: Vec<[f64; 3]>,
    sum: Vec<[f64; 3]>,
    turn: Vec<f64>,
    want: Vec<f64>,
    acc: Vec<f64>,
    at_recut: Vec<f64>,
    c_cols: [Vec<f64>; 4],
    smooth_tmp: Vec<f64>,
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
    scratch: TankScratch,
}

const FAR: f64 = 0.16;

impl Tank {
    #[must_use]
    pub fn new(reef: Reef, fine: f64) -> Self {
        let fine = if fine.is_finite() { fine.clamp(1e-4, FAR) } else { 0.04 };
        let reef = Reef {
            height: if reef.height.is_finite() { reef.height.max(1e-4) } else { Reef::HOLLOW.height },
            length: if reef.length.is_finite() { reef.length.max(1e-3) } else { Reef::HOLLOW.length },
            trough: if reef.trough.is_finite() { reef.trough.max(0.0) } else { Reef::HOLLOW.trough },
            shelf: if reef.shelf.is_finite() { reef.shelf.clamp(0.02, 1.0) } else { Reef::HOLLOW.shelf },
            ramp: if reef.ramp.is_finite() { reef.ramp.max(1e-3) } else { Reef::HOLLOW.ramp },
        };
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
        let mut tank = Self { reef, time: 0.0, skin, left, right, bed, fine, start: (0.0, 0.0), scratch: TankScratch::default() };
        tank.recut();
        let mut q = Vec::new();
        let mut scratch = std::mem::take(&mut tank.scratch);
        tank.speeds_into(&tank.skin, &mut scratch, &mut q);
        tank.scratch = scratch;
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

    /// Velocity of every point of the surface, reusing `sc` scratch buffers.
    fn speeds_into(&self, skin: &[Drop], sc: &mut TankScratch, out: &mut Vec<[f64; 2]>) {
        let ns = skin.len();
        out.clear();
        if ns < 2 || self.bed.len() < 2 {
            out.resize(ns, [0.0, 0.0]);
            return;
        }
        // outline, counter-clockwise: bed left to right, wall up, surface right to left, wall down
        sc.p.clear();
        sc.p.extend_from_slice(&self.bed);
        let nb = sc.p.len();
        let wall = |p: &mut Vec<[f64; 2]>, x: f64, y0: f64, y1: f64| {
            let n = ((y1 - y0).abs() / 0.12).ceil().max(2.0) as usize;
            for i in 1..n {
                p.push([x, y0 + (y1 - y0) * i as f64 / n as f64]);
            }
        };
        wall(&mut sc.p, self.right, self.bed[nb - 1][1], skin[ns - 1].y);
        let wr = sc.p.len();
        sc.p.push([self.right, skin[ns - 1].y]); // the wall's own copy of the corner
        let s0 = sc.p.len();
        for d in skin.iter().rev() {
            sc.p.push([d.x, d.y]);
        }
        let s1 = sc.p.len();
        sc.p.push([self.left, skin[0].y]);
        wall(&mut sc.p, self.left, skin[0].y, self.bed[0][1]);
        let n = sc.p.len();
        let phi = |i: usize| skin[ns - 1 - (i - s0)].phi;
        // Precompute segment geometry once (N sqrt/div instead of N^2 hypot/div).
        sc.segs.clear();
        sc.segs.extend((0..n).map(|a| {
            let b = if a + 1 == n { 0 } else { a + 1 };
            if (a == wr && b == s0) || (a == s1 - 1 && b == s1) {
                return Seg { b, l: 0.0, tx: 0.0, ty: 0.0, f: 0.0, skip: true };
            }
            let (ex, ey) = (sc.p[b][0] - sc.p[a][0], sc.p[b][1] - sc.p[a][1]);
            let l = (ex * ex + ey * ey).sqrt();
            if l <= 1e-15 || !l.is_finite() {
                return Seg { b, l: 0.0, tx: 0.0, ty: 0.0, f: 0.0, skip: true };
            }
            Seg {
                b,
                l,
                tx: ex / l,
                ty: ey / l,
                f: 1.0 / (std::f64::consts::TAU * l),
                skip: false,
            }
        }));
        // Precompute symmetric r2 and ln(r2) once for the upper triangle (halves f64::ln calls, 0 ULP error).
        let nn = n * n;
        if sc.r2_sym.len() < nn {
            sc.r2_sym.resize(nn, 0.0);
            sc.ln_sym.resize(nn, 0.0);
        }
        let r2_sym = &mut sc.r2_sym[..nn];
        let ln_sym = &mut sc.ln_sym[..nn];
        let p = &sc.p[..n];
        const TILE: usize = 16;
        let mut bi = 0;
        while bi < n {
            let i_end = (bi + TILE).min(n);
            for i in bi..i_end {
                r2_sym[i * n + i] = 0.0;
                ln_sym[i * n + i] = 0.0;
            }
            let mut bj = bi;
            while bj < n {
                let j_end = (bj + TILE).min(n);
                for i in bi..i_end {
                    let (px, py) = (p[i][0], p[i][1]);
                    let j_start = if bi == bj { i + 1 } else { bj };
                    for j in j_start..j_end {
                        let dx = p[j][0] - px;
                        let dy = p[j][1] - py;
                        let d2 = dx * dx + dy * dy;
                        let l = if d2 > 1e-24 { d2.ln() } else { 0.0 };
                        r2_sym[i * n + j] = d2;
                        r2_sym[j * n + i] = d2;
                        ln_sym[i * n + j] = l;
                        ln_sym[j * n + i] = l;
                    }
                }
                bj += TILE;
            }
            bi += TILE;
        }
        // rows: a x = b
        let cols = n + 1;
        let m_len = n * cols;
        if sc.m.len() < m_len {
            sc.m.resize(m_len, 0.0);
        }
        let m = &mut sc.m[..m_len];
        m.fill(0.0);
        let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).min(4);
        let asm_threads = if n >= 128 { threads } else { 1 };
        let segs = &sc.segs[..n];
        let r2_ref: &[f64] = r2_sym;
        let ln_ref: &[f64] = ln_sym;
        let fill_part = |part: usize, chunk: usize, rows: &mut [f64]| {
            let mut hh = vec![0.0; n];
            let mut gg = vec![0.0; n];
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
                let r2 = &r2_ref[i * n..(i + 1) * n];
                let ln_r = &ln_ref[i * n..(i + 1) * n];
                for (a, seg) in segs.iter().enumerate() {
                    if seg.skip {
                        continue;
                    }
                    let b = seg.b;
                    let ax = p[a][0] - ox;
                    let ay = p[a][1] - oy;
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
                row[..s0].copy_from_slice(&hh[..s0]);
                let mut rhs = 0.0;
                for j in s0..s1 {
                    row[j] = -gg[j];
                    rhs -= hh[j] * phi(j);
                }
                row[s1..n].copy_from_slice(&hh[s1..n]);
                row[n] = rhs;
            }
        };
        if asm_threads <= 1 {
            fill_part(0, n, m);
        } else {
            let chunk = n.div_ceil(asm_threads);
            std::thread::scope(|scope| {
                for (part, rows) in m.chunks_mut(chunk * cols).enumerate() {
                    scope.spawn(move || fill_part(part, chunk, rows));
                }
            });
        }
        solve(m, n, threads);
        // along the surface: a smooth curve through the points; across it: what was solved
        sc.xs.clear();
        sc.ys.clear();
        sc.ps.clear();
        for d in skin {
            sc.xs.push(d.x);
            sc.ys.push(d.y);
            sc.ps.push(d.phi);
        }
        chords_into(&sc.xs, &sc.ys, &mut sc.t);
        slopes_into(&sc.t, &sc.xs, &mut sc.sp_di, &mut sc.sp_up, &mut sc.dx);
        slopes_into(&sc.t, &sc.ys, &mut sc.sp_di, &mut sc.sp_up, &mut sc.dy);
        slopes_into(&sc.t, &sc.ps, &mut sc.sp_di, &mut sc.sp_up, &mut sc.dp);
        out.extend((0..ns).map(|k| {
            let l = sc.dx[k].hypot(sc.dy[k]).max(1e-15);
            let (tx, ty) = (sc.dx[k] / l, sc.dy[k] / l);
            let along = sc.dp[k] / l;
            let across = m[(s0 + ns - 1 - k) * cols + n];
            [along * tx - across * ty, along * ty + across * tx]
        }));
    }

    /// One step. Returns the time it covered.
    pub fn step(&mut self) -> f64 {
        if self.skin.len() < 2 {
            return 0.0;
        }
        let mut sc = std::mem::take(&mut self.scratch);
        sc.s0.clear();
        sc.s0.extend_from_slice(&self.skin);
        let ns = sc.s0.len();
        // `Tank::new` and the end of every `step` already store `speeds(&self.skin)` in `d.u, d.v`.
        sc.k1.clear();
        sc.k1.extend(sc.s0.iter().map(|d| [d.u, d.v]));
        let mut dt: f64 = 0.05;
        for (w, v) in sc.s0.windows(2).zip(sc.k1.windows(2)) {
            let ds = (w[1].x - w[0].x).hypot(w[1].y - w[0].y);
            let sp = v[0][0].hypot(v[0][1]).max(0.4);
            dt = dt.min(0.45 * ds / sp);
        }
        let fill_rate = |s: &[Drop], v: &[[f64; 2]], out: &mut Vec<[f64; 3]>| {
            out.clear();
            out.extend(s.iter().zip(v).map(|(d, v)| [v[0], v[1], 0.5 * (v[0] * v[0] + v[1] * v[1]) - d.y]));
        };
        let fill_push = |s0: &[Drop], r: &[[f64; 3]], h: f64, left: f64, right: f64, out: &mut Vec<Drop>| {
            out.clear();
            out.extend(s0.iter().zip(r).map(|(d, r)| Drop { x: d.x + h * r[0], y: d.y + h * r[1], phi: d.phi + h * r[2], ..*d }));
            let len = out.len();
            out[0].x = left;
            out[len - 1].x = right;
        };
        let (left, right) = (self.left, self.right);
        let mut r1 = std::mem::take(&mut sc.r1);
        let mut r2 = std::mem::take(&mut sc.r2);
        let mut r3 = std::mem::take(&mut sc.r3);
        let mut r4 = std::mem::take(&mut sc.r4);
        let mut sum = std::mem::take(&mut sc.sum);
        let s0 = std::mem::take(&mut sc.s0);
        let mut s_tmp = std::mem::take(&mut sc.s_tmp);
        let k1 = std::mem::take(&mut sc.k1);
        let mut v_tmp = std::mem::take(&mut sc.v_tmp);

        fill_rate(&s0, &k1, &mut r1);
        fill_push(&s0, &r1, dt * 0.5, left, right, &mut s_tmp);
        self.speeds_into(&s_tmp, &mut sc, &mut v_tmp);
        fill_rate(&s_tmp, &v_tmp, &mut r2);
        fill_push(&s0, &r2, dt * 0.5, left, right, &mut s_tmp);
        self.speeds_into(&s_tmp, &mut sc, &mut v_tmp);
        fill_rate(&s_tmp, &v_tmp, &mut r3);
        fill_push(&s0, &r3, dt, left, right, &mut s_tmp);
        self.speeds_into(&s_tmp, &mut sc, &mut v_tmp);
        fill_rate(&s_tmp, &v_tmp, &mut r4);
        sum.clear();
        sum.extend((0..ns).map(|i| std::array::from_fn(|c| (r1[i][c] + 2.0 * r2[i][c] + 2.0 * r3[i][c] + r4[i][c]) / 6.0)));
        fill_push(&s0, &sum, dt, left, right, &mut self.skin);
        self.time += dt;

        sc.r1 = r1;
        sc.r2 = r2;
        sc.r3 = r3;
        sc.r4 = r4;
        sc.sum = sum;
        sc.s0 = s0;
        sc.s_tmp = s_tmp;
        sc.k1 = k1;
        self.scratch = sc;

        self.recut();
        let mut sc = std::mem::take(&mut self.scratch);
        self.speeds_into(&self.skin, &mut sc, &mut v_tmp);
        self.keep(&v_tmp);
        sc.v_tmp = v_tmp;
        self.scratch = sc;
        dt
    }

    /// Cut the surface afresh: fine where it bends, coarse where it is flat.
    fn recut(&mut self) {
        let n = self.skin.len();
        if n < 2 {
            return;
        }
        let mut sc = std::mem::take(&mut self.scratch);
        sc.xs.clear();
        sc.ys.clear();
        for d in &self.skin {
            sc.xs.push(d.x);
            sc.ys.push(d.y);
        }
        chords_into(&sc.xs, &sc.ys, &mut sc.t);
        slopes_into(&sc.t, &sc.xs, &mut sc.sp_di, &mut sc.sp_up, &mut sc.dx);
        slopes_into(&sc.t, &sc.ys, &mut sc.sp_di, &mut sc.sp_up, &mut sc.dy);
        sc.turn.clear();
        sc.turn.extend(sc.dx.iter().zip(&sc.dy).map(|(x, y)| y.atan2(*x)));
        sc.want.clear();
        sc.want.extend((0..n).map(|i| {
            let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1));
            let mut d = sc.turn[b] - sc.turn[a];
            d -= (d / std::f64::consts::TAU).round() * std::f64::consts::TAU;
            let bend = d.abs() / (sc.t[b] - sc.t[a]).max(1e-15);
            (0.14 / bend.max(1e-6)).clamp(self.fine, FAR).min(FAR)
        }));
        // sheets close to another part of the surface are cut as fine as they are thin
        for i in 0..n {
            let (xi, yi, ti) = (sc.xs[i], sc.ys[i], sc.t[i]);
            for j in (i + 6)..n {
                let dx = xi - sc.xs[j];
                if dx.abs() >= 0.2 {
                    continue;
                }
                let dy = yi - sc.ys[j];
                if dy.abs() >= 0.2 {
                    continue;
                }
                let gap2 = dx * dx + dy * dy;
                if gap2 >= 0.04 {
                    continue;
                }
                let gap = gap2.sqrt();
                let along = sc.t[j] - ti;
                if along > 3.0 * gap {
                    let w = (gap * 0.6).max(self.fine);
                    sc.want[i] = sc.want[i].min(w);
                    sc.want[j] = sc.want[j].min(w);
                }
            }
        }
        let grow = 0.12;
        for i in 1..n {
            sc.want[i] = sc.want[i].min(sc.want[i - 1] + grow * (sc.t[i] - sc.t[i - 1]));
        }
        for i in (0..n - 1).rev() {
            sc.want[i] = sc.want[i].min(sc.want[i + 1] + grow * (sc.t[i + 1] - sc.t[i]));
        }
        sc.acc.clear();
        sc.acc.resize(n, 0.0);
        for i in 1..n {
            sc.acc[i] = sc.acc[i - 1] + (sc.t[i] - sc.t[i - 1]) * 0.5 * (1.0 / sc.want[i] + 1.0 / sc.want[i - 1]);
        }
        let total = sc.acc[n - 1];
        if !total.is_finite() || total <= 0.0 {
            self.scratch = sc;
            return;
        }
        let m = (total.ceil() as usize).max(2);
        sc.at_recut.clear();
        let mut k = 0;
        for j in 0..=m {
            let g = total * j as f64 / m as f64;
            while k + 2 < n && sc.acc[k + 1] < g {
                k += 1;
            }
            let da = (sc.acc[k + 1] - sc.acc[k]).max(1e-15);
            sc.at_recut.push(sc.t[k] + (sc.t[k + 1] - sc.t[k]) * ((g - sc.acc[k]) / da).clamp(0.0, 1.0));
        }
        let s = &self.skin;
        let fns: [fn(&Drop) -> f64; 4] = [|d| d.x, |d| d.y, |d| d.phi, |d| d.label];
        for (col_idx, f) in fns.into_iter().enumerate() {
            sc.ps.clear();
            sc.ps.extend(s.iter().map(f));
            slopes_into(&sc.t, &sc.ps, &mut sc.sp_di, &mut sc.sp_up, &mut sc.dp);
            let out = &mut sc.c_cols[col_idx];
            out.clear();
            let mut ki = 0usize;
            for &a in &sc.at_recut {
                while ki + 2 < n && sc.t[ki + 1] <= a {
                    ki += 1;
                }
                let h = (sc.t[ki + 1] - sc.t[ki]).max(1e-15);
                let u = ((a - sc.t[ki]) / h).clamp(0.0, 1.0);
                let (u2, u3) = (u * u, u * u * u);
                out.push(
                    (2.0 * u3 - 3.0 * u2 + 1.0) * sc.ps[ki]
                        + (u3 - 2.0 * u2 + u) * h * sc.dp[ki]
                        + (3.0 * u2 - 2.0 * u3) * sc.ps[ki + 1]
                        + (u3 - u2) * h * sc.dp[ki + 1],
                );
            }
        }
        // zigzag from point to point is noise of the sum, not water: take out that and nothing else
        for c in &mut sc.c_cols[..3] {
            sc.smooth_tmp.clear();
            sc.smooth_tmp.extend_from_slice(c);
            let v = &sc.smooth_tmp;
            for i in 2..m - 1 {
                c[i] = v[i] - 0.06 * (v[i - 2] - 4.0 * v[i - 1] + 6.0 * v[i] - 4.0 * v[i + 1] + v[i + 2]) / 16.0 * 4.0;
            }
        }
        self.skin.clear();
        self.skin.extend((0..=m).map(|i| Drop { x: sc.c_cols[0][i], y: sc.c_cols[1][i], phi: sc.c_cols[2][i], label: sc.c_cols[3][i], u: 0.0, v: 0.0 }));
        self.skin[0].x = self.left;
        self.skin[m].x = self.right;
        self.scratch = sc;
    }

    /// The front point of the lip once the face has gone past upright.
    #[must_use]
    pub fn lip(&self) -> Option<usize> {
        // from the beach side: the surface runs back (dx < 0) only under a lip
        let s = &self.skin;
        if s.len() < 3 {
            return None;
        }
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

#[derive(Clone, Copy, Debug)]
struct Seg {
    b: usize,
    l: f64,
    tx: f64,
    ty: f64,
    f: f64,
    skip: bool,
}

/// Gauss elimination with row swaps and 4x4 fused trailing updates;
/// the answer is left in the last column.
fn solve(m: &mut [f64], n: usize, threads: usize) {
    if n == 0 {
        return;
    }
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
            if pivot[k].abs() <= 1e-30 || !pivot[k].is_finite() {
                for row in rest.chunks_mut(w) {
                    row[k] = 0.0;
                }
                continue;
            }
            let inv = 1.0 / pivot[k];
            for row in rest.chunks_mut(w) {
                let f = row[k] * inv;
                row[k] = f;
                for j in k + 1..k1 {
                    row[j] -= f * pivot[j];
                }
            }
        }
        // Finish the pivot rows, then update the trailing submatrix 4x4 per pass.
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
                    if let Some(r2) = rows_it.next() {
                        if let Some(r3) = rows_it.next() {
                            let (h0, t0) = r0.split_at_mut(k1);
                            let (h1, t1) = r1.split_at_mut(k1);
                            let (h2, t2) = r2.split_at_mut(k1);
                            let (h3, t3) = r3.split_at_mut(k1);
                            let mut k = k0;
                            while k + 4 <= k1 {
                                axpy4_4rows(
                                    t0,
                                    t1,
                                    t2,
                                    t3,
                                    [&top[k * w + k1..k * w + w], &top[(k + 1) * w + k1..(k + 1) * w + w], &top[(k + 2) * w + k1..(k + 2) * w + w], &top[(k + 3) * w + k1..(k + 3) * w + w]],
                                    [[h0[k], h0[k + 1], h0[k + 2], h0[k + 3]], [h1[k], h1[k + 1], h1[k + 2], h1[k + 3]], [h2[k], h2[k + 1], h2[k + 2], h2[k + 3]], [h3[k], h3[k + 1], h3[k + 2], h3[k + 3]]],
                                );
                                k += 4;
                            }
                            while k < k1 {
                                let x = &top[k * w + k1..k * w + w];
                                axpy(t0, x, h0[k]);
                                axpy(t1, x, h1[k]);
                                axpy(t2, x, h2[k]);
                                axpy(t3, x, h3[k]);
                                k += 1;
                            }
                            continue;
                        }
                        // 3 trailing rows: handle r0+r1 as 2rows, then r2 as 1row
                        let (h0, t0) = r0.split_at_mut(k1);
                        let (h1, t1) = r1.split_at_mut(k1);
                        let (h2, t2) = r2.split_at_mut(k1);
                        let mut k = k0;
                        while k + 4 <= k1 {
                            let x0 = &top[k * w + k1..k * w + w];
                            let x1 = &top[(k + 1) * w + k1..(k + 1) * w + w];
                            let x2 = &top[(k + 2) * w + k1..(k + 2) * w + w];
                            let x3 = &top[(k + 3) * w + k1..(k + 3) * w + w];
                            axpy4_2rows(t0, t1, x0, h0[k], h1[k], x1, h0[k + 1], h1[k + 1], x2, h0[k + 2], h1[k + 2], x3, h0[k + 3], h1[k + 3]);
                            axpy4(t2, x0, h2[k], x1, h2[k + 1], x2, h2[k + 2], x3, h2[k + 3]);
                            k += 4;
                        }
                        while k < k1 {
                            let x = &top[k * w + k1..k * w + w];
                            axpy(t0, x, h0[k]);
                            axpy(t1, x, h1[k]);
                            axpy(t2, x, h2[k]);
                            k += 1;
                        }
                        break;
                    }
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
            let rows = n - k1;
            let trailing_ops = rows * (w - k1) * (k1 - k0);
            if solve_threads <= 1 || trailing_ops < 2_000_000 {
                apply_block(rest);
            } else {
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
        let diag = m[k * w + k];
        if diag.abs() <= 1e-30 || !diag.is_finite() {
            m[k * w + n] = 0.0;
            continue;
        }
        let mut s = m[k * w + n];
        for j in k + 1..n {
            s -= m[k * w + j] * m[j * w + n];
        }
        m[k * w + n] = s / diag;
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
    // full f64 accuracy (< 1e-14) via pi/6 range reduction and Estrin-evaluated degree-21 Taylor series.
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
        let u4 = u2 * u2;
        let u8 = u4 * u4;
        let p01 = -(1.0 / 3.0) + u2 * (1.0 / 5.0);
        let p23 = -(1.0 / 7.0) + u2 * (1.0 / 9.0);
        let p45 = -(1.0 / 11.0) + u2 * (1.0 / 13.0);
        let p67 = -(1.0 / 15.0) + u2 * (1.0 / 17.0);
        let p89 = -(1.0 / 19.0) + u2 * (1.0 / 21.0);
        let lo = p01 + u4 * p23;
        let hi = (p45 + u4 * p67) + u8 * p89;
        let p = u2 * (lo + u8 * hi);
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

#[inline]
fn axpy4_4rows(
    y0: &mut [f64],
    y1: &mut [f64],
    y2: &mut [f64],
    y3: &mut [f64],
    x: [&[f64]; 4],
    f: [[f64; 4]; 4],
) {
    let n = y0.len();
    let y1 = &mut y1[..n];
    let y2 = &mut y2[..n];
    let y3 = &mut y3[..n];
    let (x0, x1, x2, x3) = (&x[0][..n], &x[1][..n], &x[2][..n], &x[3][..n]);
    let [f0, f1, f2, f3] = f;
    for j in 0..n {
        let (a, b, c, d) = (x0[j], x1[j], x2[j], x3[j]);
        y0[j] -= f0[0] * a + f0[1] * b + f0[2] * c + f0[3] * d;
        y1[j] -= f1[0] * a + f1[1] * b + f1[2] * c + f1[3] * d;
        y2[j] -= f2[0] * a + f2[1] * b + f2[2] * c + f2[3] * d;
        y3[j] -= f3[0] * a + f3[1] * b + f3[2] * c + f3[3] * d;
    }
}

fn chords_into(x: &[f64], y: &[f64], t: &mut Vec<f64>) {
    t.clear();
    t.resize(x.len(), 0.0);
    for i in 1..x.len() {
        t[i] = t[i - 1] + (x[i] - x[i - 1]).hypot(y[i] - y[i - 1]);
    }
}

fn slopes_into(t: &[f64], v: &[f64], di: &mut Vec<f64>, up: &mut Vec<f64>, r: &mut Vec<f64>) {
    let n = t.len().min(v.len());
    r.clear();
    r.resize(n, 0.0);
    if n < 2 {
        return;
    }
    di.clear();
    di.resize(n, 1.0);
    up.clear();
    up.resize(n, 0.0);
    di[0] = 2.0;
    up[0] = 1.0;
    let h0 = (t[1] - t[0]).max(1e-15);
    r[0] = 3.0 * (v[1] - v[0]) / h0;
    for i in 1..n - 1 {
        let a = (t[i] - t[i - 1]).max(1e-15);
        let b = (t[i + 1] - t[i]).max(1e-15);
        let lo = b;
        di[i] = 2.0 * (a + b);
        up[i] = a;
        r[i] = 3.0 * (b * (v[i] - v[i - 1]) / a + a * (v[i + 1] - v[i]) / b);
        let f = lo / di[i - 1];
        di[i] -= f * up[i - 1];
        r[i] -= f * r[i - 1];
    }
    let hn = (t[n - 1] - t[n - 2]).max(1e-15);
    di[n - 1] = 2.0;
    r[n - 1] = 3.0 * (v[n - 1] - v[n - 2]) / hn;
    let f = 1.0 / di[n - 2];
    di[n - 1] -= f * up[n - 2];
    r[n - 1] -= f * r[n - 2];
    r[n - 1] /= di[n - 1];
    for i in (0..n - 1).rev() {
        r[i] = (r[i] - up[i] * r[i + 1]) / di[i];
    }
}

/// Slopes of the smooth curve (cubic spline) through `v` at `t`.
pub(crate) fn slopes(t: &[f64], v: &[f64]) -> Vec<f64> {
    let mut di = Vec::new();
    let mut up = Vec::new();
    let mut r = Vec::new();
    slopes_into(t, v, &mut di, &mut up, &mut r);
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
        for (n, threads) in [(33, 1), (34, 3), (35, 1), (36, 1), (161, 4), (160, 3)] {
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

    #[test]
    fn solve_guards_singular_matrix_and_tank_handles_empty_skin() {
        // Singular 4x4 system must remain finite (no NaN/Inf from 0 pivot).
        let mut m = vec![0.0f64; 4 * 5];
        m[0] = 2.0;
        m[4] = 4.0;
        solve(&mut m, 4, 1);
        assert!(m.iter().all(|v| v.is_finite()), "non-finite solution: {m:?}");
        assert!((m[4] - 2.0).abs() < 1e-12);

        // Degenerate Reef & empty skin must not panic.
        let mut t = super::Tank::new(super::Reef { height: 0.0, length: 0.0, trough: f64::NAN, shelf: 0.0, ramp: 0.0 }, f64::NAN);
        assert!(t.skin.len() >= 2 && t.books().0.is_finite() && t.books().1.is_finite());
        t.skin.clear();
        assert_eq!(t.lip(), None);
        assert!(!t.landed());
        assert_eq!(t.step(), 0.0);
    }

    #[test]
    fn tank_step_reuses_scratch_buffers_in_steady_state() {
        let mut tank = super::Tank::new(super::Reef::HOLLOW, 0.04);
        tank.step();
        let m_cap_before = tank.scratch.m.capacity();
        let r2_cap_before = tank.scratch.r2_sym.capacity();
        for _ in 0..4 {
            tank.step();
        }
        assert!(tank.scratch.m.capacity() >= m_cap_before && m_cap_before > 0);
        assert!(tank.scratch.r2_sym.capacity() >= r2_cap_before && r2_cap_before > 0);
        let (vol, eng) = tank.books();
        assert!(vol.is_finite() && eng.is_finite());
    }
}
