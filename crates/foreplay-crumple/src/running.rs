// SPDX-License-Identifier: MPL-2.0
//! Running gear for cars built on a [`Coupe`] shell that have no live axle: struts in front,
//! trailing arms behind, a slanted four and a single line of exhaust.

use crate::chassis::Coupe;
use crate::hardtop::Bed;
use crate::kit::{Bench, Finish, blob, boxed, coil, ellipse, rod, turned};
use crate::shape::{Mesh, ease, path};
use crate::tailor::{Form, hot, silencer, tip};
use crate::works::beam;
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// Vented disc on the wheel side of `hub`.
fn disc(hub: Vec3, d: f32) -> Mesh {
    let mut m = turned(hub + Vec3::X * 0.004, Vec3::X, &[[0.0, d * 0.45], [0.0, d], [0.008, d], [0.008, d * 0.94], [0.016, d * 0.94], [0.016, d], [0.024, d], [0.024, d * 0.52], [0.050, d * 0.49], [0.050, 0.0]], 90);
    for i in 0..40 {
        let (s, c) = (i as f32 / 40.0 * TAU).sin_cos();
        m.add(&boxed(hub + Vec3::new(0.016, d * 0.93 * c, d * 0.93 * s), [0.004, 0.003, 0.003], 0.001));
    }
    m
}

fn flip(p: Vec3) -> Vec3 {
    Vec3::new(-p.x, p.y, p.z)
}

impl Coupe {
    /// A strut, one lower arm and a rack at the front wheels; `d` is the radius of the discs.
    pub fn struts(&self, b: &mut Bench, d: f32) {
        let f = self.form;
        let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
        let (ax, fl, ry, hub) = (f.axle, self.floor, self.rails, self.tyre.hub);
        let to = c(ax, self.track[0] * 0.5 - 0.075, hub);
        let g = "front ~ corner";
        b.stage = 3;
        // a sickle: across to the crossmember, and back to a bush under the rail
        let ball = to + Vec3::new(-0.022, -0.115, 0.0);
        let (inner, bush) = (c(ax + 0.02, ry - 0.030, fl + 0.070), c(ax + 0.330, ry + 0.015, fl + 0.045));
        let arm = Mesh::tube(&path(&[ball, ball.lerp(inner, 0.5) + Vec3::Y * 0.006, inner], 0.01), 0.017, 16)
            .with(&Mesh::tube(&path(&[ball.lerp(inner, 0.35), ball.lerp(inner, 0.62) - Vec3::Z * 0.13, bush], 0.01), 0.016, 16))
            .with(&blob(Vec3::splat(0.024)).moved(ball)).with(&rod(bush - Vec3::Y * 0.024, bush + Vec3::Y * 0.024, 0.028));
        b.lump("front lower arm ~", arm, Finish::Black, 4.2, g);
        let y = ry + 0.190;
        let top = c(ax + 0.030, y, f.top(ax + 0.030, y, 0.0).y - 0.075);
        let foot = to + Vec3::new(-0.055, 0.010, 0.0);
        b.lump("front strut ~", rod(foot, foot.lerp(top, 0.52), 0.026).with(&rod(foot, top, 0.011)).with(&turned(foot.lerp(top, 0.42), (top - foot).normalize(), &[[0.0, 0.026], [0.004, 0.068], [0.014, 0.076], [0.017, 0.074], [0.008, 0.026]], 36)).with(&turned(top, (foot - top).normalize(), &[[0.0, 0.0], [0.0, 0.058], [0.012, 0.074], [0.030, 0.070], [0.032, 0.0]], 36)), Finish::Black, 8.5, g);
        b.inner("front spring ~", coil(foot.lerp(top, 0.46), foot.lerp(top, 0.95), 0.064, 0.0062, 5.5), Finish::Black, 2.6, g);
        b.inner("front upright ~", Mesh::tube(&path(&[ball, to - Vec3::X * 0.018, foot + Vec3::Y * 0.10], 0.01), 0.024, 16).with(&rod(to - Vec3::X * 0.05, to + Vec3::X * 0.075, 0.032)), Finish::Iron, 6.5, g);
        b.inner("front brake disc ~", disc(to, d), Finish::Steel, 7.0, g);
        b.inner("front caliper ~", boxed(to + Vec3::new(0.016, d * 0.25, -d * 0.80), [0.042, d * 0.42, d * 0.22], 0.012), Finish::Iron, 4.0, g);
        b.bolt("front strut ~", "apron ~", top, 24.0);
        b.bolt("front lower arm ~", "front crossmember", inner, 26.0);
        b.bolt("front lower arm ~", "front rail ~", bush, 24.0);
        let (x, z) = (ax - 0.080, fl + 0.120);
        let (end, tie) = (c(x, ry - 0.045, z), to + Vec3::new(-0.045, -0.075, 0.105));
        b.lump("steering rack", rod(flip(end), end, 0.021).with(&rod(end, tie, 0.008)).with(&rod(flip(end), flip(tie), 0.008)).with(&turned(end, Vec3::X, &[[-0.015, 0.027], [0.02, 0.029], [0.035, 0.021], [0.05, 0.026], [0.065, 0.018], [0.08, 0.022], [0.10, 0.010]], 24)).with(&turned(flip(end), Vec3::NEG_X, &[[-0.015, 0.027], [0.02, 0.029], [0.035, 0.021], [0.05, 0.026], [0.065, 0.018], [0.08, 0.022], [0.10, 0.010]], 24)), Finish::Alloy, 8.0, "steering rack");
        for y in [-0.20f32, 0.20] {
            b.bolt_once("steering rack", "front crossmember", c(ax - 0.03, y, fl + 0.075), 14.0);
        }
    }

    /// Trailing arms on a tube across the car, coils, and a gear case hung between them.
    pub fn trailing(&self, b: &mut Bench, d: f32, kg: f32) {
        let f = self.form;
        let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
        let (rx, ry, hub) = (f.rear, self.rails, self.tyre.hub);
        let to = c(rx, self.track[1] * 0.5 - 0.075, hub);
        let g = "rear ~ corner";
        b.stage = 3;
        let px = rx - 0.300;
        let pz = hub - 0.005;
        b.sheet("rear carrier", beam(&[c(px + 0.02, -ry - 0.13, pz + 0.050), c(px, -0.26, pz), c(px + 0.02, 0.0, pz + 0.020), c(px, 0.26, pz), c(px + 0.02, ry + 0.13, pz + 0.050)], 0.034, 0.036), Finish::Black, 3.0, 15.0 * kg, &hot());
        b.bolt("rear carrier", "rear rail ~", c(px + 0.01, ry + 0.02, pz + 0.075), 30.0);
        b.bolt("rear carrier", "rear torque box ~", c(px - 0.02, ry + 0.09, pz + 0.040), 22.0);
        // the arm: two legs to the tube, boxed together near the wheel
        let (p, q) = (c(px + 0.045, 0.175, pz - 0.010), c(px + 0.045, ry + 0.115, pz + 0.020));
        let knee = to + Vec3::new(-0.105, -0.025, 0.030);
        let arm = beam(&[p, p.lerp(knee, 0.55) - Vec3::Y * 0.012, knee], 0.030, 0.026).with(&beam(&[q, q.lerp(knee, 0.5), knee], 0.030, 0.026)).with(&boxed(knee + Vec3::new(0.025, 0.0, -0.01), [0.055, 0.032, 0.075], 0.018)).with(&rod(p - Vec3::X * 0.035, p + Vec3::X * 0.035, 0.026)).with(&rod(q - Vec3::X * 0.035, q + Vec3::X * 0.035, 0.026));
        b.lump("rear trailing arm ~", arm, Finish::Black, 9.5 * kg, g);
        b.bolt("rear trailing arm ~", "rear carrier", p, 30.0);
        b.bolt("rear trailing arm ~", "rear carrier", q, 30.0);
        let seat = c(rx - 0.075, ry + 0.045, hub + 0.005);
        b.inner("rear spring ~", coil(seat, seat + Vec3::Y * 0.165, 0.054, 0.0065, 5.0), Finish::Black, 2.6, g);
        let (s0, s1) = (to + Vec3::new(-0.075, -0.02, -0.085), c(rx + 0.055, ry + 0.115, hub + 0.300));
        b.inner("rear damper ~", rod(s0, s0.lerp(s1, 0.6), 0.024).with(&rod(s0, s1, 0.008)), Finish::Black, 2.0, g);
        b.inner("rear hub ~", rod(to - Vec3::X * 0.07, to + Vec3::X * 0.075, 0.034), Finish::Iron, 6.0 * kg, g);
        b.inner("rear brake disc ~", disc(to, d), Finish::Steel, 6.0, g);
        b.inner("rear caliper ~", boxed(to + Vec3::new(0.016, d * 0.25, d * 0.80), [0.038, d * 0.36, d * 0.20], 0.012), Finish::Iron, 3.2, g);
        let r = c(rx - 0.010, 0.0, hub + 0.012);
        let boot = [[0.0, 0.046], [0.05, 0.046], [0.07, 0.033], [0.085, 0.035], [0.10, 0.025], [0.115, 0.026], [0.13, 0.016], [0.13, 0.0]];
        let (a, z) = (r + Vec3::X * 0.120, to - Vec3::X * 0.05);
        let dir = (z - a).normalize();
        b.inner("drive shaft ~", rod(a, z, 0.015).with(&turned(a, dir, &boot, 28)).with(&turned(z, -dir, &boot, 28)), Finish::Black, 6.0, g);
        // gear case, held to the tube and by a strap behind
        let mut case = blob(Vec3::new(0.110, 0.115, 0.145)).moved(r).with(&turned(r + Vec3::Z * 0.10, Vec3::Z, &[[0.0, 0.085], [0.08, 0.055], [0.16, 0.045], [0.17, 0.0]], 28)).with(&rod(r - Vec3::X * 0.125, r + Vec3::X * 0.125, 0.052)).with(&boxed(r - Vec3::Z * 0.135, [0.085, 0.085, 0.012], 0.010));
        for i in 0..9 {
            case.add(&boxed(r + Vec3::new(-0.064 + 0.016 * i as f32, 0.0, -0.152), [0.0022, 0.070, 0.012], 0.002));
        }
        b.lump("final drive", case, Finish::Alloy, 34.0 * kg, "final drive");
        b.bolt("final drive", "rear carrier", r + Vec3::new(0.090, -0.005, 0.240), 24.0);
        b.bolt_once("final drive", "boot floor", r + Vec3::new(0.0, 0.110, -0.090), 18.0);
        let g1 = self.wall + 0.46;
        b.inner("propeller shaft", rod(c(g1, 0.0, self.floor + 0.165), c(rx - 0.18, 0.0, hub + 0.012), 0.032), Finish::Under, 8.0, "final drive");
    }

    /// Rails under the floor and a second box inside the sills, so that the nose folds and the
    /// cabin does not. `rail` is how thick the front rails are, in millimetres.
    pub fn stiffen(&self, b: &mut Bench, rail: f32) {
        for p in b.parts.iter_mut().filter(|p| p.name.starts_with("front rail ")) {
            p.sheet = 1e-3 * rail;
        }
        for p in b.parts.iter_mut().filter(|p| p.name.starts_with("apron ")) {
            p.sheet = 0.6e-3 * rail;
        }
        let f = self.form;
        let (w, fl, ry) = (self.wall, self.floor, self.rails);
        let s1 = f.rear - 0.44;
        b.stage = 0;
        b.sheet("floor rail ~", beam(&[f.c(w + 0.02, ry - 0.005, fl + 0.022), f.c(w + 0.30, ry - 0.005, fl - 0.020), f.c(0.5 * (w + s1), ry, fl - 0.022), f.c(s1 - 0.06, ry + 0.015, fl - 0.010)], 0.034, 0.026), Finish::Under, 2.0, 8.5 * self.kg, &hot());
        let inner = |x: f32| { let p = f.side(x, fl + 0.055, 0.0); f.c(x, p.x - 0.128, fl + 0.075) };
        b.sheet("inner sill ~", beam(&[inner(w + 0.12), inner(0.5 * (w + s1)), inner(s1 - 0.02)], 0.020, 0.066), Finish::Under, 1.8, 9.0 * self.kg, &hot());
        for (x, y, reach, kn) in [("floor rail ~", "front rail ~", 0.08, 24.0), ("floor rail ~", "front torque box ~", 0.10, 14.0), ("floor rail ~", "front floor", 0.05, 10.0), ("floor rail ~", "rear floor", 0.05, 10.0), ("floor rail ~", "rear torque box ~", 0.10, 14.0), ("inner sill ~", "sill ~", 0.05, 12.0), ("inner sill ~", "front torque box ~", 0.09, 12.0), ("inner sill ~", "front floor", 0.08, 9.0), ("inner sill ~", "rear floor", 0.08, 9.0)] {
            b.weld(x, y, reach, 0.05, kn);
        }
    }

    /// A bed behind the cab: the shelf behind the seats stays short, and what carries the bed
    /// stays under its floor.
    pub fn open_back(&self, b: &mut Bench, bed: &Bed) {
        let top = bed.floor - 0.016;
        // No boot lid, and the cabin's back wall and posts stand on the bed instead of the boot.
        b.fixes.retain(|x| !matches!(x, crate::rig::Fix::Seam { a, b, .. }
            if a == "boot lid frame" || (a == "rear seat wall" && b == "boot floor") || (a.starts_with("rear post") && b.starts_with("rear wheelhouse"))));
        b.weld("rear post ~", "bed side ~", 0.20, 0.06, 8.0);
        for p in &mut b.parts {
            match p.name.as_str() {
                "parcel shelf" => {
                    let (x0, wide, z) = (self.seat - 0.030, self.rails + 0.19, self.belt - 0.030);
                    p.mesh = Mesh::grid(8, 60, |s, t| self.form.c(x0 + (bed.from - 0.030 - x0) * s, wide * (2.0 * t - 1.0), z));
                }
                "boot floor" | "lower back" | "rear wheelhouse left" | "rear wheelhouse right" => {
                    let hold = p.name.starts_with("rear");
                    let mesh = std::mem::take(&mut p.mesh);
                    let foot = self.boot - 0.03;
                    p.mesh = mesh.map(|q| {
                        let high = if hold { let u = Vec2::new(self.form.axle - q.z - bed.wheel[0], q.y - 0.30); if u.length() > bed.wheel[1] - 0.018 { let u = u.normalize() * (bed.wheel[1] - 0.018); return Vec3::new(q.x, 0.30 + u.y, self.form.axle - bed.wheel[0] - u.x); } f32::MAX } else { top };
                        if q.y > foot && high < f32::MAX { Vec3::new(q.x, foot + (q.y - foot) * ((top - foot) / 0.24).min(1.0), q.z) } else { q }
                    });
                }
                _ => {}
            }
        }
    }

    /// Doors that stay shut in a hard crash: hinges and a wedge latch on top of the usual ones.
    pub fn firm_doors(&self, b: &mut Bench, door: &str, hinge: (&str, f32), lock: (&str, f32)) {
        let at = |x: f32, z: f32| self.form.side(x, z, -0.02);
        for z in [self.floor + 0.24, self.belt - 0.16] {
            b.bolt(door, hinge.0, at(hinge.1, z), 24.0);
        }
        for z in [self.belt - 0.26, self.belt - 0.18] {
            b.bolt(door, lock.0, at(lock.1, z), 16.0);
        }
    }

    /// One line of exhaust on side `s` that ends in two pipes; `from` is where the manifold lets go.
    pub fn single_exhaust(&self, b: &mut Bench, from: Vec3, s: f32, r: f32) {
        let f = self.form;
        let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
        let (rx, fl, hub) = (f.rear, self.floor, self.tyre.hub);
        let z = fl - 0.022;
        let y = 0.150 * s;
        b.stage = 3;
        let run = |k: &[Vec3], r: f32| Mesh::tube(&path(k, 0.012), r, 18);
        b.lump("exhaust pipe", run(&[from, from + Vec3::new(0.0, -0.10, -0.12), c(self.wall + 0.10, y * 0.9, z), c(self.wall + 0.45, y, z - 0.012), c(self.post - 0.42, y, z)], r), Finish::Steel, 5.5, "exhaust");
        b.lump("middle silencer", silencer(c(self.post - 0.45, y, z), c(self.post + 0.05, y, z), 0.095, 0.040), Finish::Steel, 7.0, "exhaust");
        let end = [(self.back - 0.300).min(rx + 0.48), 0.36 * s, self.boot - 0.125];
        let stop = (self.back - 0.02).min(end[0] + 0.42);
        b.lump("tail pipe", run(&[c(self.post + 0.04, y, z), c(rx - 0.42, y * 1.2, fl + 0.02), c(rx - 0.16, 0.240 * s, hub - 0.130), c(rx + 0.16, 0.300 * s, hub - 0.100), c(end[0] - 0.02, end[1], end[2])], r), Finish::Steel, 4.0, "exhaust");
        b.lump("rear silencer", silencer(c(end[0] - 0.02, end[1], end[2]), c(stop, end[1], end[2]), 0.120, 0.072), Finish::Steel, 10.0, "exhaust");
        for (i, dy) in [-0.032f32, 0.032].iter().enumerate() {
            let y = end[1] + 0.050 * s + dy;
            b.lump(&format!("exhaust tip {}", i + 1), tip(&[c(stop - 0.02, y, end[2] - 0.030), c(self.back + 0.02, y, end[2] - 0.032), c(f.tail + 0.010, y, end[2] - 0.038)], 0.024), Finish::Steel, 0.5, "exhaust");
        }
        b.bolt_once("middle silencer", "front floor", c(self.post - 0.30, y, fl + 0.03), 3.0);
        b.bolt_once("middle silencer", "rear floor", c(self.post + 0.05, y, fl + 0.03), 3.0);
        b.bolt_once("rear silencer", "rear crossmember", c(rx + 0.52, end[1], self.boot - 0.08), 3.0);
        b.bolt_once("rear silencer", "boot floor", c(stop - 0.10, end[1], self.boot - 0.02), 3.0);
    }
}

/// Four in a row with two cams, leaning over to the right: crank at `o`, `lean` in radians.
/// Four open trumpets feed from a drum on the high side. Answers where the manifold ends.
pub(crate) fn slant_four(b: &mut Bench, form: &Form, o: [f32; 2], lean: f32) -> Vec3 {
    let o = form.c(o[0], 0.0, o[1]);
    let q = Quat::from_rotation_z(lean);
    let p = |a: f32, u: f32, d: f32| o + q * Vec3::new(a, u, 0.0) - Vec3::Z * d;
    let laid = |mid: Vec3, half: [f32; 3], r: f32| boxed(Vec3::ZERO, half, r).turned(q).moved(mid);
    let k = Finish::Alloy;
    let mut block = laid(p(0.0, 0.085, 0.0), [0.092, 0.140, 0.215], 0.014);
    for i in 0..5 {
        let d = -0.20 + 0.10 * i as f32;
        for s in [1.0f32, -1.0] {
            block.add(&laid(p(0.094 * s, 0.075, d), [0.006, 0.120, 0.008], 0.004));
        }
    }
    b.lump("engine block", block.with(&boxed(o + Vec3::new(0.0, -0.045, 0.0), [0.125, 0.030, 0.220], 0.015)), Finish::Iron, 58.0, "engine");
    b.lump("oil pan", boxed(o + Vec3::new(0.0, -0.095, 0.085), [0.115, 0.042, 0.125], 0.02).with(&boxed(o + Vec3::new(0.0, -0.085, -0.100), [0.110, 0.052, 0.120], 0.02)), k, 5.0, "engine");
    let mut head = laid(p(0.0, 0.280, 0.0), [0.112, 0.058, 0.222], 0.010);
    for i in 0..4 {
        let d = -0.150 + 0.100 * i as f32;
        head.add(&laid(p(0.112, 0.278, d), [0.014, 0.036, 0.034], 0.006));
        head.add(&laid(p(-0.112, 0.270, d), [0.012, 0.032, 0.032], 0.006));
    }
    b.lump("cylinder head", head, k, 19.0, "engine");
    // one wide cover with a cam under each shoulder, plugs down the valley
    let mut cover = Mesh::grid(66, 40, |s, t| {
        let a = 0.112 * (2.0 * t - 1.0);
        let d = 0.216 * (2.0 * s - 1.0);
        let hump = 0.030 * (1.0 - ((a.abs() - 0.064) / 0.050).powi(2)).max(0.0).sqrt();
        let edge = (1.0 - (2.0 * s - 1.0).abs().powi(14)).max(0.0).powf(0.5) * (1.0 - (2.0 * t - 1.0).abs().powi(14)).max(0.0).powf(0.5);
        p(a, 0.336 + (0.026 + hump) * edge, d)
    });
    for i in 0..9 {
        for s in [1.0f32, -1.0] {
            cover.add(&laid(p(0.064 * s, 0.391, -0.16 + 0.04 * i as f32), [0.024, 0.0018, 0.0035], 0.0015));
        }
    }
    b.lump("cam cover", cover, Finish::Black, 4.0, "engine");
    let mut bolts = Mesh::default();
    for i in 0..6 {
        for s in [1.0f32, -1.0] {
            let at = p(0.106 * s, 0.345, -0.195 + 0.078 * i as f32);
            bolts.add(&turned(at, q * Vec3::Y, &[[0.0, 0.007], [0.012, 0.007], [0.014, 0.0]], 6));
        }
    }
    b.inner("cam cover bolts", bolts, Finish::Steel, 0.3, "engine");
    let mut leads = Mesh::default();
    for i in 0..4 {
        let d = -0.150 + 0.100 * i as f32;
        leads.add(&turned(p(0.0, 0.350, d), q * Vec3::Y, &[[0.0, 0.011], [0.030, 0.010], [0.034, 0.0]], 16));
        leads.add(&Mesh::tube(&path(&[p(0.0, 0.380, d), p(-0.004 - 0.006 * i as f32, 0.402, d - 0.04), p(0.0, 0.396, -0.20), p(0.005, 0.350, -0.262)], 0.01), 0.0038, 8));
    }
    leads.add(&turned(p(0.045, 0.330, -0.222), Vec3::Z, &[[0.0, 0.0], [0.0, 0.050], [0.030, 0.050], [0.048, 0.036], [0.050, 0.0]], 32));
    b.inner("ignition", leads, Finish::Black, 1.6, "engine");
    // trumpets, throttles and the drum
    let mut inlet = Mesh::default();
    for i in 0..4 {
        let d = -0.150 + 0.100 * i as f32;
        inlet.add(&turned(p(0.125, 0.282, d), q * Vec3::new(0.95, -0.30, 0.0), &[[0.0, 0.029], [0.03, 0.028], [0.032, 0.034], [0.040, 0.034], [0.042, 0.027], [0.085, 0.027], [0.110, 0.027]], 26));
        inlet.add(&boxed(p(0.180, 0.268, d + 0.035), [0.012, 0.014, 0.010], 0.004));
    }
    inlet.add(&rod(p(0.180, 0.268, -0.18), p(0.180, 0.268, 0.19), 0.005));
    b.lump("throttles", inlet, k, 5.0, "engine");
    let drum = p(0.292, 0.232, 0.0);
    b.lump("air drum", turned(drum + Vec3::Z * 0.235, Vec3::NEG_Z, &[[0.0, 0.0], [0.002, 0.050], [0.012, 0.064], [0.030, 0.068], [0.440, 0.068], [0.458, 0.064], [0.468, 0.050], [0.470, 0.0]], 40).with(&(0..4).fold(Mesh::default(), |m, i| m.with(&boxed(drum + Vec3::new(0.0, 0.066, -0.15 + 0.10 * i as f32), [0.030, 0.004, 0.004], 0.002)))), k, 5.0, "engine");
    b.lump("air box", boxed(form.c(form.axle - 0.29, 0.36, drum.y - 0.035), [0.105, 0.075, 0.120], 0.02).with(&Mesh::tube(&path(&[drum + Vec3::Z * 0.22, drum + Vec3::new(0.01, -0.005, 0.27), form.c(form.axle - 0.25, 0.36, drum.y - 0.01)], 0.01), 0.036, 24)), Finish::Black, 3.5, "engine");
    // a fan of four pipes on the low side
    let end = p(-0.190, -0.055, 0.225);
    let mut pipes = Mesh::default();
    for i in 0..4 {
        let d = -0.150 + 0.100 * i as f32;
        pipes.add(&Mesh::tube(&path(&[p(-0.115, 0.270, d), p(-0.165, 0.255, d), p(-0.195, 0.165, d + 0.03), p(-0.195 - 0.008 * (i % 2) as f32, 0.06, 0.13 + 0.012 * i as f32), end], 0.009), 0.0195, 16));
    }
    b.lump("exhaust manifold", pipes, Finish::Iron, 7.0, "engine");
    // front of the engine
    let nose = |a: f32, u: f32, r: f32| turned(p(a, u, -0.232), Vec3::Z, &[[0.0, 0.0], [0.0, r], [0.012, r], [0.016, r * 0.9], [0.030, r * 0.9], [0.034, r], [0.044, r], [0.044, 0.0]], 40);
    b.inner("pulleys", nose(0.0, 0.0, 0.070).with(&nose(0.0, 0.165, 0.055)).with(&nose(0.165, 0.040, 0.034)).with(&nose(-0.150, 0.020, 0.050)), Finish::Steel, 5.0, "engine");
    let hull = |k: &[[f32; 3]]| {
        let mid = k.iter().fold(Vec2::ZERO, |m, q| m + Vec2::new(q[0], q[1])) / k.len() as f32;
        let v: Vec<Vec3> = (0..110).map(|i| {
            let e = Vec2::from_angle(i as f32 / 110.0 * TAU);
            let r = k.iter().map(|q| (Vec2::new(q[0], q[1]) - mid).dot(e) + q[2]).fold(f32::MIN, f32::max);
            p(mid.x + e.x * r, mid.y + e.y * r, -0.262)
        }).collect();
        Mesh::sweep(&v, &ellipse(0.0045, 0.006, 8), true, true, |_| Vec3::Z, |_| 1.0)
    };
    b.inner("belts", hull(&[[0.0, 0.0, 0.066], [0.0, 0.165, 0.051], [0.165, 0.040, 0.031]]).with(&hull(&[[0.0, 0.0, 0.069], [-0.150, 0.020, 0.047]]).moved(Vec3::Z * 0.013)), Finish::Rubber, 0.4, "engine");
    b.lump("alternator", turned(p(0.165, 0.040, -0.222), Vec3::NEG_Z, &[[0.0, 0.0], [0.0, 0.058], [0.13, 0.058], [0.14, 0.0]], 32), k, 5.5, "engine");
    b.lump("cooling compressor", turned(p(-0.150, 0.020, -0.222), Vec3::NEG_Z, &[[0.0, 0.0], [0.0, 0.056], [0.16, 0.056], [0.17, 0.0]], 32), Finish::Black, 7.0, "engine");
    b.inner("oil filter", turned(p(0.105, 0.075, 0.11), q * Vec3::X, &[[0.0, 0.0], [0.0, 0.042], [0.085, 0.042], [0.092, 0.034], [0.092, 0.0]], 32), Finish::Red, 0.8, "engine");
    let mut fan = turned(p(0.0, 0.165, -0.276), Vec3::Z, &[[0.0, 0.0], [0.0, 0.050], [0.022, 0.050], [0.030, 0.030], [0.030, 0.0]], 32);
    for i in 0..9 {
        let a = i as f32 / 9.0 * TAU;
        fan.add(&boxed(Vec3::Y * 0.110, [0.026, 0.068, 0.0018], 0.0015).turned(Quat::from_rotation_z(a) * Quat::from_rotation_y(0.5)).moved(p(0.0, 0.165, -0.290)));
    }
    b.inner("fan", fan, Finish::Black, 1.6, "engine");
    end
}

impl Coupe {
    /// A gearbox behind an engine that ends at `from` (x), its shaft end where the propeller shaft begins.
    pub fn gearbox(&self, b: &mut Bench, from: f32, size: f32, kg: f32) {
        let g1 = self.wall + 0.46;
        let c = |x: f32, y: f32, z: f32| self.form.c(x, y, z);
        let long = g1 - from;
        let s = size;
        let mut m = turned(c(from, 0.0, self.floor + 0.175), Vec3::NEG_Z, &[[0.0, 0.0], [0.0, 0.165 * s], [0.03, 0.163 * s], [0.15 * s, 0.112 * s], [0.18 * s, 0.100 * s], [0.40 * s, 0.092 * s], [long - 0.09, 0.066], [long, 0.050], [long, 0.0]], 40);
        for i in 0..6 {
            let a = i as f32 / 6.0 * PI + 0.2;
            m.add(&beam(&[c(from + 0.02, 0.158 * s * a.cos(), self.floor + 0.175 + 0.158 * s * a.sin()), c(from + 0.17 * s, 0.105 * s * a.cos(), self.floor + 0.175 + 0.105 * s * a.sin())], 0.004, 0.006));
        }
        b.lump("gearbox", m, Finish::Alloy, kg, "engine");
    }
}

/// A bar bent round one end of the car: it follows the skin at height `z` from the middle out
/// to `reach` behind the nose, starting `gap` from the middle. `section` is its outer face from
/// foot to top as (how far it stands off the skin, height); along the sides it hugs the car to
/// the share `hug` of that. Without a gap both sides are one piece.
pub(crate) fn wrap(form: &Form, z: f32, reach: f32, gap: f32, section: &[[f32; 2]], hug: f32) -> Mesh {
    let behind = reach > 0.5 * form.tail;
    let deep = if behind { form.tail - reach } else { reach };
    // seen from a point on the middle line, level with where the bar ends
    let edge = |a: f32| {
        let (s, k) = a.sin_cos();
        let (mut lo, mut hi) = (0.2f32, 2.0f32);
        for _ in 0..26 {
            let m = 0.5 * (lo + hi);
            let q = Vec3::new(if behind { reach + m * k } else { reach - m * k }, m * s, z);
            if (form.skin)(q) < 0.0 { lo = m } else { hi = m }
        }
        Vec2::new(lo * s, lo * k)
    };
    let l: Vec<Vec2> = (0..=2400).map(|i| edge(i as f32 / 2400.0 * PI * 0.5)).skip_while(|p| p.x < gap).collect();
    let mut s = vec![0.0f32];
    for w in l.windows(2) { s.push(s[s.len() - 1] + w[0].distance(w[1])); }
    let long = s[s.len() - 1];
    let at = |u: f32| { let u = u.clamp(0.0, long); let i = s.partition_point(|x| *x < u).clamp(1, s.len() - 1); l[i - 1].lerp(l[i], ((u - s[i - 1]) / (s[i] - s[i - 1]).max(1e-6)).clamp(0.0, 1.0)) };
    let rows = section.len() - 1;
    let half = Mesh::grid(rows, (long / 0.007) as usize, |a, t| {
        let u = long * t;
        let (p, d) = (at(u), (at(u + 0.035) - at(u - 0.035)).normalize_or_zero());
        let n = Vec2::new(d.y, d.x).abs();
        let [o, h] = section[(a * rows as f32).round() as usize];
        let o = o * (hug + (1.0 - hug) * ease(0.25, 0.80, n.y));
        let q = p + n * o;
        let q = if gap == 0.0 && t == 0.0 { Vec2::new(0.0, q.y) } else { q };
        form.c(if behind { form.tail - deep + q.y } else { reach - q.y }, q.x, h)
    });
    if gap > 0.0 { half } else { half.both() }
}

/// A half round face for [`wrap`]: from `z0` to `z1`, `out` at its edges and `swell` more in the middle.
pub(crate) fn round_face(z0: f32, z1: f32, out: f32, swell: f32) -> Vec<[f32; 2]> {
    let (mid, half) = (0.5 * (z0 + z1), 0.5 * (z1 - z0));
    let mut l = vec![[out - 0.028, z0 + 0.003]];
    l.extend((0..=30).map(|i| {
        let (s, k) = (i as f32 / 30.0 * PI).sin_cos();
        [out + swell * s.max(0.0).powf(0.70), mid - half * k.signum() * k.abs().powf(0.70)]
    }));
    l.push([out - 0.028, z1 - 0.003]);
    l
}
