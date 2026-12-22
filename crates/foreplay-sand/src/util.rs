//! Small math, noise and random helpers. No dependencies.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct V3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}
pub const fn v3(x: f32, y: f32, z: f32) -> V3 {
    V3 { x, y, z }
}
impl std::ops::Add for V3 {
    type Output = V3;
    #[inline(always)]
    fn add(self, o: V3) -> V3 {
        v3(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl std::ops::Sub for V3 {
    type Output = V3;
    #[inline(always)]
    fn sub(self, o: V3) -> V3 {
        v3(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl std::ops::Mul<f32> for V3 {
    type Output = V3;
    #[inline(always)]
    fn mul(self, s: f32) -> V3 {
        v3(self.x * s, self.y * s, self.z * s)
    }
}
impl std::ops::AddAssign for V3 {
    #[inline(always)]
    fn add_assign(&mut self, o: V3) {
        self.x += o.x;
        self.y += o.y;
        self.z += o.z;
    }
}
impl V3 {
    #[inline(always)]
    pub fn dot(self, o: V3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline(always)]
    pub fn cross(self, o: V3) -> V3 {
        v3(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline(always)]
    pub fn len(self) -> f32 {
        self.dot(self).sqrt()
    }
    #[inline(always)]
    pub fn norm(self) -> V3 {
        let l = self.len();
        if l > 1e-9 {
            self * (1.0 / l)
        } else {
            v3(0.0, 1.0, 0.0)
        }
    }
}
/// Quaternion as [x, y, z, w].
pub type Q = [f32; 4];
pub fn qmul(a: Q, b: Q) -> Q {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}
pub fn qnorm(q: Q) -> Q {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        .sqrt()
        .max(1e-9);
    [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
}
pub fn qrot(q: Q, v: V3) -> V3 {
    let u = v3(q[0], q[1], q[2]);
    let t = u.cross(v) * 2.0;
    v + t * q[3] + u.cross(t)
}
pub fn qconj(q: Q) -> Q {
    [-q[0], -q[1], -q[2], q[3]]
}
pub fn qspin(q: Q, w: V3, dt: f32) -> Q {
    let d = qmul([w.x * 0.5 * dt, w.y * 0.5 * dt, w.z * 0.5 * dt, 0.0], q);
    qnorm([q[0] + d[0], q[1] + d[1], q[2] + d[2], q[3] + d[3]])
}

#[inline(always)]
pub fn clamp(x: f32, a: f32, b: f32) -> f32 {
    if x < a {
        a
    } else if x > b {
        b
    } else {
        x
    }
}
#[inline(always)]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
#[inline(always)]
pub fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
/// Houdini-style polynomial smooth minimum.
#[inline(always)]
pub fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0);
    a.min(b) - h * h / (4.0 * k)
}

#[derive(Debug)]
pub struct Rng(pub u32);
impl Rng {
    #[inline(always)]
    pub fn u(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    #[inline(always)]
    pub fn f(&mut self) -> f32 {
        (self.u() >> 8) as f32 / 16777216.0
    }
    /// uniform in -1..1
    #[inline(always)]
    pub fn s(&mut self) -> f32 {
        self.f() * 2.0 - 1.0
    }
    pub fn dir(&mut self) -> V3 {
        loop {
            let v = v3(self.s(), self.s(), self.s());
            let l = v.dot(v);
            if l > 0.01 && l < 1.0 {
                return v * (1.0 / l.sqrt());
            }
        }
    }
}

#[inline(always)]
pub fn h2(x: i32, y: i32) -> f32 {
    let mut h = (x as u32)
        .wrapping_mul(374761393)
        .wrapping_add((y as u32).wrapping_mul(668265263));
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) >> 8) as f32 / 16777216.0
}
#[inline(always)]
pub fn h3(x: i32, y: i32, z: i32) -> f32 {
    h2(
        x.wrapping_add(z.wrapping_mul(7919)),
        y.wrapping_sub(z.wrapping_mul(6271)),
    )
}
pub fn vn2(x: f32, y: f32) -> f32 {
    let (fx, fy) = (x.floor(), y.floor());
    let (ix, iy) = (fx as i32, fy as i32);
    let (tx, ty) = (x - fx, y - fy);
    let (u, v) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let a = h2(ix, iy);
    let b = h2(ix + 1, iy);
    let c = h2(ix, iy + 1);
    let d = h2(ix + 1, iy + 1);
    lerp(lerp(a, b, u), lerp(c, d, u), v) * 2.0 - 1.0
}
pub fn vn3(p: V3) -> f32 {
    let (fx, fy, fz) = (p.x.floor(), p.y.floor(), p.z.floor());
    let (ix, iy, iz) = (fx as i32, fy as i32, fz as i32);
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (u, v, w) = (s(p.x - fx), s(p.y - fy), s(p.z - fz));
    let c = |a: i32, b: i32, d: i32| h3(ix + a, iy + b, iz + d);
    let l0 = lerp(
        lerp(c(0, 0, 0), c(1, 0, 0), u),
        lerp(c(0, 1, 0), c(1, 1, 0), u),
        v,
    );
    let l1 = lerp(
        lerp(c(0, 0, 1), c(1, 0, 1), u),
        lerp(c(0, 1, 1), c(1, 1, 1), u),
        v,
    );
    lerp(l0, l1, w) * 2.0 - 1.0
}
pub fn fbm2(x: f32, y: f32, oct: u32) -> f32 {
    let (mut a, mut f, mut s) = (0.5, 1.0, 0.0);
    for i in 0..oct {
        s += a * vn2(x * f + i as f32 * 17.3, y * f - i as f32 * 9.1);
        a *= 0.5;
        f *= 2.03;
    }
    s
}
pub fn fbm3(p: V3, oct: u32) -> f32 {
    let (mut a, mut f, mut s) = (0.5, 1.0, 0.0);
    for _ in 0..oct {
        s += a * vn3(p * f + v3(3.1, 7.7, 1.3));
        a *= 0.5;
        f *= 2.03;
    }
    s
}
/// Shortest turn that takes unit vector `a` to `b`.
pub fn turn(a: V3, b: V3) -> Q {
    let c = a.cross(b);
    let w = 1.0 + a.dot(b);
    if w < 1e-4 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    qnorm([c.x, c.y, c.z, w])
}

/// Transcendental functions from one portable library. The system's own differ in the last bit between
/// macOS, Linux and the browser; with these, the same inputs give the same beach everywhere.
pub trait Det {
    fn dexp(self) -> Self;
    fn dsin(self) -> Self;
    fn dcos(self) -> Self;
    fn dtan(self) -> Self;
    fn datan2(self, x: Self) -> Self;
    fn dpowf(self, e: Self) -> Self;
    fn dcbrt(self) -> Self;
    fn dln(self) -> Self;
}
impl Det for f32 {
    #[inline(always)]
    fn dexp(self) -> f32 {
        libm::expf(self)
    }
    #[inline(always)]
    fn dsin(self) -> f32 {
        libm::sinf(self)
    }
    #[inline(always)]
    fn dcos(self) -> f32 {
        libm::cosf(self)
    }
    #[inline(always)]
    fn dtan(self) -> f32 {
        libm::tanf(self)
    }
    #[inline(always)]
    fn datan2(self, x: f32) -> f32 {
        libm::atan2f(self, x)
    }
    #[inline(always)]
    fn dpowf(self, e: f32) -> f32 {
        libm::powf(self, e)
    }
    #[inline(always)]
    fn dcbrt(self) -> f32 {
        libm::cbrtf(self)
    }
    #[inline(always)]
    fn dln(self) -> f32 {
        libm::logf(self)
    }
}
