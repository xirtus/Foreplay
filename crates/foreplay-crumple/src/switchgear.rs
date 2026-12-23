// SPDX-License-Identifier: MPL-2.0
//! What the everyday cars' dashes share on top of [`crate::cockpit`]: a steering wheel on its
//! column, round vents, rockers, dials in one call, and a console that runs down from the dash.

use crate::cockpit::{Dials, Face, Gauge, Wheel};
use crate::kit::{Bench, Finish, ellipse, rod, turned};
use crate::shape::{Curve, Mesh, ease, path};
use bevy_math::Vec3;
use std::f32::consts::{PI, TAU};

/// Where a steering wheel stands and what it is covered in.
pub(crate) struct Helm<'a> {
    pub mid: Vec3,
    pub axis: Vec3,
    pub wheel: Wheel<'a>,
    /// How far below the middle the rim is flattened; as much as the radius for a round one.
    pub flat: f32,
    /// Rim and spokes, then the pad.
    pub skins: [Finish; 2],
    /// Elbow of the column, and where it goes through the bulkhead.
    pub foot: Vec3,
    pub toe: Vec3,
}

/// The wheel, its column in a shroud and two stalks. `more` draws on the wheel's own plane.
pub(crate) fn steer(b: &mut Bench, k: &Helm, more: impl Fn(&mut Bench, &Face)) {
    let g = "steering wheel";
    let (m, axis) = (k.mid, k.axis.normalize());
    let up = (Vec3::Y - axis * axis.y).normalize();
    let plane = |u: f32, v: f32| m - Vec3::X * u + up * v;
    let face = Face(&plane);
    let (rim, pad) = k.wheel.meshes(&face);
    let rim = rim.map(|p| {
        let (u, v) = (-(p - m).x, (p - m).dot(up));
        let low = -v / u.hypot(v).max(1e-4) * k.wheel.r - k.flat;
        p + up * 0.5 * (low + low.hypot(0.010)).max(0.0) * ease(0.5, 0.9, u.hypot(v) / k.wheel.r)
    });
    b.lump(g, rim, k.skins[0], 2.4, g);
    b.inner("steering wheel pad", pad, k.skins[1], 1.2, g);
    more(b, &face);
    b.lump("steering column", rod(m - axis * 0.012, k.foot, 0.031).with(&rod(k.foot, k.toe, 0.010)), Finish::Black, 6.0, g);
    let shroud = Mesh::grid(26, 56, |s, t| {
        let (q, p) = (t * TAU).sin_cos();
        let f = |v: f32| v.signum() * v.abs().powf(0.62);
        let r = ease(0.0, 0.10, s).powf(0.45);
        m - axis * (0.046 + 0.160 * s) + Vec3::X * (0.052 + 0.012 * s) * r * f(p) + up * ((0.046 + 0.016 * s) * r * f(q) - 0.010)
    });
    b.inner("steering column shroud", shroud, Finish::Black, 0.8, g);
    let stalks = [-1.0f32, 1.0].iter().fold(Mesh::default(), |g, s| {
        let o = m - axis * 0.082;
        let l = path(&[o + Vec3::X * 0.040 * *s, o + Vec3::X * 0.095 * *s + up * 0.012, o + Vec3::X * 0.165 * *s + up * 0.024], 0.006);
        g.with(&Mesh::sweep(&l, &ellipse(0.0098, 0.0058, 16), true, false, |_| up, |t| 0.70 + 0.30 * ease(0.45, 0.62, t)))
    });
    b.inner("stalks", stalks, Finish::Black, 0.3, g);
}

/// A round vent `r` in radius: its ring, its slats, and the dark behind them.
pub(crate) fn puff(on: &Face, mid: [f32; 2], r: f32, slats: usize) -> [Mesh; 3] {
    let (p, n) = on.spot(mid[0], mid[1]);
    let ring = turned(p, n, &[[-0.004, r * 1.02], [0.008, r * 1.00], [0.0115, r * 0.975], [0.0115, r * 0.935], [0.008, r * 0.915], [0.001, r * 0.90]], 64);
    let dark = turned(p, n, &[[0.0015, r * 0.93], [0.0015, 0.0]], 48);
    let mut leaf = Mesh::default();
    for i in 0..slats {
        let v = r * 0.90 * (2.0 * (i as f32 + 0.5) / slats as f32 - 1.0);
        let w = ((r * 0.905).powi(2) - v * v).max(0.0).sqrt();
        leaf.add(&on.lay(Mesh::block(Vec3::new(w, 0.0012, 0.0042), 0.0009).map(|q| Vec3::new(mid[0] + q.x, mid[1] + v + q.y + q.z * 0.5, 0.0062 + q.z))));
    }
    leaf.add(&on.lay(Mesh::block(Vec3::new(0.0080, 0.0046, 0.004), 0.0025).map(|q| Vec3::new(mid[0] + q.x, mid[1] + q.y, 0.0115 + q.z))));
    [ring, leaf, dark]
}

/// Vents in a row, round (`[u, v, r, 0]`) or square (`[u, v, half width, half height]`).
pub(crate) fn vents(b: &mut Bench, host: &str, on: &Face, ring: Finish, all: &[[f32; 4]]) {
    let (mut rims, mut leaves, mut darks) = (Mesh::default(), Mesh::default(), Mesh::default());
    for &[u, v, w, h] in all {
        if h == 0.0 {
            let [r, l, d] = puff(on, [u, v], w, 6);
            rims.add(&r);
            leaves.add(&l);
            darks.add(&d);
        } else {
            let (l, d) = on.vent([u, v], [w, h], ((h / 0.0052) as usize).max(3));
            leaves.add(&l);
            darks.add(&d);
        }
    }
    if !rims.points.is_empty() {
        b.rides("air vent rings", rims, ring, 0.2, host);
    }
    b.rides("air vents", leaves, Finish::Black, 0.6, host);
    b.rides("air vent throats", darks, Finish::Dial, 0.1, host);
}

/// Dials with their figures and hands on a dark face.
pub(crate) fn dials(b: &mut Bench, host: &str, on: &Face, all: &[Gauge]) {
    let mut d = Dials::default();
    for g in all {
        d.add(on, g);
    }
    b.rides("dial marks", d.marks, Finish::White, 0.05, host);
    if !d.red.points.is_empty() {
        b.rides("dial red marks", d.red, Finish::Red, 0.02, host);
    }
    b.rides("dial hands", d.hands, Finish::Amber, 0.05, host);
    b.rides("dial hubs", d.hubs, Finish::Black, 0.05, host);
}

/// The sweep of a full round dial.
pub(crate) const ROUND: [f32; 2] = [PI * 1.22, -PI * 0.22];

/// Heater knobs with the white arcs round them.
pub(crate) fn knobs(b: &mut Bench, host: &str, on: &Face, all: &[[f32; 4]]) {
    let (mut k, mut lines, mut warm) = (Mesh::default(), Mesh::default(), Mesh::default());
    for &[u, v, r, turn] in all {
        let (p, n) = on.spot(u, v);
        // a raised collar, then the grip
        k.add(&turned(p, n, &[[-0.002, r * 1.34], [0.003, r * 1.32], [0.005, r * 1.26], [0.004, r * 1.02]], 48));
        let (m, l) = on.knob([u, v], r, 0.020, turn);
        k.add(&m);
        lines.add(&l).add(&on.arc([u, v], [r * 1.10, r * 1.17], PI * 0.56, PI * 1.15, 0.0056));
        warm.add(&on.arc([u, v], [r * 1.10, r * 1.17], -PI * 0.15, PI * 0.44, 0.0056));
    }
    b.rides("heater knobs", k, Finish::Black, 0.4, host);
    b.rides("heater marks", lines, Finish::White, 0.02, host);
    b.rides("heater warm marks", warm, Finish::Red, 0.01, host);
}

/// A row of rockers from `a` to `z` (their middles), all alike.
pub(crate) fn row(on: &Face, a: [f32; 2], z: [f32; 2], n: usize, half: [f32; 2], up: f32) -> Mesh {
    (0..n).fold(Mesh::default(), |m, i| {
        let s = if n > 1 { i as f32 / (n - 1) as f32 } else { 0.0 };
        m.with(&on.lid([a[0] + (z[0] - a[0]) * s, a[1] + (z[1] - a[1]) * s], half, half[0].min(half[1]) * 0.35, up))
    })
}

/// A console along `line` (behind the nose, height; from the dash rearwards), as wide as `half` at
/// its two ends, with sides `deep`. `c` is the car's own frame.
pub(crate) fn console(c: impl Fn(f32, f32, f32) -> Vec3, line: &[[f32; 2]], half: [f32; 2], deep: f32) -> Mesh {
    let l = Curve::new(line);
    let n = (l.len() / 0.010) as usize;
    Mesh::grid(n, 48, |s, t| {
        let at = l.len() * s;
        let ([x, z], [x0, z0], [x1, z1]) = (l.at(at), l.at((at - 0.01).max(0.0)), l.at((at + 0.01).min(l.len())));
        let d = (x1 - x0).hypot(z1 - z0).max(1e-5);
        let w = t * 2.0 - 1.0;
        // round shoulders, then straight down the sides
        let a = ((w.abs() - 0.70) / 0.30).max(0.0);
        let turn = (a * 3.0).min(1.0);
        let fall = 0.012 * (1.0 - (1.0 - turn * turn).max(0.0).sqrt()) + (deep - 0.012) * ((a * 3.0 - 1.0) * 0.5).max(0.0);
        let y = (half[0] + (half[1] - half[0]) * s) - 0.012;
        let y = w.signum() * (y * (w.abs() / 0.70).min(1.0) + 0.012 * turn);
        c(x + (z1 - z0) / d * fall, if w == 0.0 { 0.0 } else { y }, z - (x1 - x0) / d * fall)
    })
}
