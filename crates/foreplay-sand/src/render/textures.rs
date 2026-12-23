//! Three patterns that repeat, computed once: noise for ripples, lace for foam and cloud, and a cube of
//! round bumps, the same in every direction, for the relief of the sand.

/// The browser version's own number sequence, so that both draw the same clouds and the same grass.
#[derive(Clone, Debug)]
pub struct Seq(u32);
impl Seq {
    pub fn new(seed: u32) -> Seq {
        Seq(seed.max(1))
    }
    pub fn f(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 as f64 / 4294967296.0
    }
}
struct Lattice {
    p: i32,
    a: Vec<f64>,
}
impl Lattice {
    fn new(p: i32, seed: u32) -> Lattice {
        let mut r = Seq::new(seed);
        Lattice {
            p,
            a: (0..p * p).map(|_| r.f()).collect(),
        }
    }
    fn at(&self, x: f64, y: f64) -> f64 {
        let (fx, fy) = (x.floor(), y.floor());
        let s = |t: f64| t * t * (3.0 - 2.0 * t);
        let (u, v) = (s(x - fx), s(y - fy));
        let g = |i: i32, j: i32| {
            self.a[((fy as i32 + j).rem_euclid(self.p) * self.p
                + (fx as i32 + i).rem_euclid(self.p)) as usize]
        };
        (g(0, 0) * (1.0 - u) + g(1, 0) * u) * (1.0 - v) + (g(0, 1) * (1.0 - u) + g(1, 1) * u) * v
    }
}
fn byte(x: f64) -> u8 {
    x.clamp(0.0, 255.0) as u8
}
pub const N: usize = 512;
/// Slope x, slope z, mottling, speckle.
pub fn noise() -> Vec<u8> {
    let n = N as f64;
    let sum = |l: &[(Lattice, f64)], x: usize, y: usize| {
        l.iter()
            .map(|(l, a)| a * l.at(x as f64 * l.p as f64 / n, y as f64 * l.p as f64 / n))
            .sum::<f64>()
    };
    let fine =
        [(64, 0.5, 3), (128, 0.8, 5), (256, 1.0, 7)].map(|(p, a, s)| (Lattice::new(p, s), a));
    let broad = [(4, 0.5, 11), (8, 0.28, 13), (32, 0.16, 17), (128, 0.14, 19)]
        .map(|(p, a, s)| (Lattice::new(p, s), a));
    let h: Vec<f64> = (0..N * N).map(|k| sum(&fine, k % N, k / N)).collect();
    let mut r = Seq::new(77);
    let mut d = Vec::with_capacity(N * N * 4);
    for y in 0..N {
        for x in 0..N {
            let g = |a: usize, b: usize| h[(y + b) % N * N + (x + a) % N];
            d.extend([
                byte(127.5 + (g(1, 0) - g(N - 1, 0)) * 120.0),
                byte(127.5 + (g(0, 1) - g(0, N - 1)) * 120.0),
                byte(sum(&broad, x, y) / 1.08 * 255.0),
                byte(r.f() * 255.0),
            ]);
        }
    }
    d
}
struct Cells {
    p: i32,
    q: Vec<[f64; 2]>,
}
impl Cells {
    fn new(p: i32, seed: u32) -> Cells {
        let mut r = Seq::new(seed);
        Cells {
            p,
            q: (0..p * p).map(|_| [r.f(), r.f()]).collect(),
        }
    }
    /// Distance to the nearest point and to the next one.
    fn at(&self, x: f64, y: f64) -> (f64, f64) {
        let (cx, cy) = (x.floor(), y.floor());
        let (mut a, mut b) = (9.0, 9.0);
        for j in -1..2 {
            for i in -1..2 {
                let k = (cy as i32 + j).rem_euclid(self.p) * self.p
                    + (cx as i32 + i).rem_euclid(self.p);
                let q = self.q[k as usize];
                let (dx, dy) = (cx + i as f64 + q[0] - x, cy + j as f64 + q[1] - y);
                let d = dx * dx + dy * dy;
                if d < a {
                    (a, b) = (d, a);
                } else if d < b {
                    b = d;
                }
            }
        }
        (a.sqrt(), b.sqrt())
    }
}
/// Bubble web, fine web, cloud, bubble shade.
pub fn lace() -> Vec<u8> {
    let (a, b, w) = (Cells::new(13, 5), Cells::new(41, 9), Lattice::new(16, 31));
    let c = [
        (4, 0.5, 21),
        (8, 0.25, 23),
        (16, 0.125, 25),
        (32, 0.07, 27),
        (64, 0.04, 29),
    ]
    .map(|(p, a, s)| (Lattice::new(p, s), a));
    let mut d = Vec::with_capacity(N * N * 4);
    for y in 0..N {
        for x in 0..N {
            let (u, v) = (x as f64 / N as f64, y as f64 / N as f64);
            let k = (w.at(u * 16.0, v * 16.0) - 0.5) * 0.06;
            let p = a.at((u + k) * 13.0 + 13.0, (v - k) * 13.0 + 13.0);
            let q = b.at(u * 41.0, v * 41.0);
            let s: f64 = c
                .iter()
                .map(|(l, m)| m * l.at(u * l.p as f64, v * l.p as f64))
                .sum();
            let e = (-((p.1 - p.0) / 0.16f64).powi(2)).exp();
            let g = (-((q.1 - q.0) / 0.22f64).powi(2)).exp();
            d.extend(
                [e * 0.72 + g * 0.42, g, s / 0.985, q.0 * 1.25].map(|x| byte(255.0 * x.min(1.0))),
            );
        }
    }
    d
}
pub const VOL: usize = 48;
/// Slope in three directions and height.
pub fn bumps() -> Vec<u8> {
    let n = VOL as i32;
    let at = |i: i32, j: i32, k: i32| {
        ((k.rem_euclid(n) * n + j.rem_euclid(n)) * n + i.rem_euclid(n)) as usize
    };
    let mut h = vec![0.0f64; VOL * VOL * VOL];
    let mut r = Seq::new(41);
    for _ in 0..900 {
        let c = [0; 3].map(|_| r.f() * n as f64);
        let s = 1.7 + 1.9 * r.f();
        let a = if r.f() < 0.5 { -1.0 } else { 1.0 };
        let m = (s * 2.6f64).ceil();
        let range = |c: f64| (c - m).floor() as i32..=(c + m).floor() as i32;
        for k in range(c[2]) {
            for j in range(c[1]) {
                for i in range(c[0]) {
                    let d = ((i as f64 - c[0]).powi(2)
                        + (j as f64 - c[1]).powi(2)
                        + (k as f64 - c[2]).powi(2))
                        / (s * s);
                    if d < 6.0 {
                        h[at(i, j, k)] += a * (-d).exp();
                    }
                }
            }
        }
    }
    let e = (h.iter().map(|v| v * v).sum::<f64>() / h.len() as f64).sqrt();
    let cells = || (0..n * n * n).map(|q| (q % n, q / n % n, q / (n * n)));
    let g = (cells()
        .map(|(i, j, k)| (h[at(i + 1, j, k)] - h[at(i - 1, j, k)]).powi(2))
        .sum::<f64>()
        / h.len() as f64)
        .sqrt();
    cells()
        .flat_map(|(i, j, k)| {
            [
                (h[at(i + 1, j, k)] - h[at(i - 1, j, k)]) / g,
                (h[at(i, j + 1, k)] - h[at(i, j - 1, k)]) / g,
                (h[at(i, j, k + 1)] - h[at(i, j, k - 1)]) / g,
                h[at(i, j, k)] / e,
            ]
            .map(|v| byte(127.5 + 127.5 * v * 0.36))
        })
        .collect()
}
/// The next coarser version of a square or cubic picture `n` wide: every texel the mean of those it covers.
pub fn halve(d: &[u8], n: usize, deep: bool) -> Vec<u8> {
    let m = (n / 2).max(1);
    let mut o = Vec::with_capacity(m * m * 4);
    let near: &[usize] = if deep { &[0, 1] } else { &[0] };
    for z in 0..if deep { m } else { 1 } {
        for y in 0..m {
            for x in 0..m {
                for c in 0..4 {
                    let mut s = 0u32;
                    for dz in near {
                        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let at = |a: usize, b: usize| (a * 2 + b).min(n - 1);
                            let z = if deep { at(z, *dz) } else { 0 };
                            s += d[((z * n + at(y, dy)) * n + at(x, dx)) * 4 + c] as u32;
                        }
                    }
                    let k = 4 * near.len() as u32;
                    o.push(((s + k / 2) / k) as u8);
                }
            }
        }
    }
    o
}
