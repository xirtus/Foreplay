// SPDX-License-Identifier: MPL-2.0
//! Staggered, rooted rosettes in the near understory, then grass, litter,
//! pebbles and low shrubs. Species are stable under edits to other layers.
use super::*;
use super::{ground::noise, objects::radial};
use std::f32::consts::TAU;

impl World {
    pub(super) fn understory(&self, mesh: &mut Mesh) {
        for i in 0..self.route.length() as i32 {
            // Leaf drifts and broken twigs collect in irregular patches
            // just outside the worn line. Anchor both tips to the bank.
            let mut rng = self.data.rng(i, 808);
            let s = i as f32 + rng.next_f32();
            if !self.data.on_deck(s) {
                let (p, t) = self.plan(s);
                let anchor = p + t.cross(Vec3::Y)
                    * if rng.chance(0.5) { -1. } else { 1. }
                    * rng.range_f32(0.38, 1.38);
                let count = (11. + noise(anchor.xz() * 0.55) * 15.) as usize;
                for j in 0..count {
                    let pos = anchor + radial(TAU * rng.next_f32()) * rng.range_f32(0.041, 0.53);
                    if self.ground.hit(pos.xz()).d < 0.23 {
                        continue;
                    }
                    let axis = radial(TAU * rng.next_f32());
                    let len = if j == 0 {
                        rng.range_f32(0.115, 0.23)
                    } else {
                        rng.range_f32(0.024, 0.068)
                    };
                    let [a, b] = [pos - axis * len, pos + axis * len].map(|mut p| {
                        p.y = self.surface(p.xz(), false).0 + 0.016;
                        p
                    });
                    let cross = axis.cross(Vec3::Y);
                    let tint = Vec3::new(0.49, 0.31, 0.13) * rng.range_f32(0.61, 1.21);
                    if j == 0 {
                        let k = vertex(mesh, a + cross * 0.009, Vec3::Y, tint * 0.42, 4.);
                        vertex(mesh, a - cross * 0.009, Vec3::Y, tint * 0.46, 4.);
                        vertex(mesh, b - cross * 0.004, Vec3::Y, tint * 0.59, 4.);
                        vertex(mesh, b + cross * 0.004, Vec3::Y, tint * 0.63, 4.);
                        quad(mesh, k, k + 1, k + 2, k + 3);
                    } else {
                        leaf(mesh, a, b, cross * len * 0.59, tint)
                    }
                }
            }
            for layer in 0..4 {
                let mut rng = self.data.rng(i, layer + 100);
                let count = [4, 19, 33, 8][layer as usize];
                for _ in 0..count {
                    let s = i as f32 + rng.next_f32();
                    if self.data.on_deck(s) {
                        continue;
                    }
                    let (p, axis) = self.plan(s);
                    let side = if rng.chance(0.5) { 1. } else { -1. };
                    let reach = match layer {
                        0 => rng.range_f32(0.61, 2.03),
                        1 => 0.39 + 3.1 * rng.next_f32().powi(2),
                        2 => rng.range_f32(0.18, 1.56),
                        _ => rng.range_f32(1.8, 9.2),
                    };
                    let mut pos = p + axis.cross(Vec3::Y) * side * reach;
                    let (y, hit) = self.surface(pos.xz(), false);
                    if hit.d < 0.17 || ((hit.d < 0.49 || hit.d < reach * 0.65) && layer != 2) {
                        continue;
                    }
                    pos.y = y;
                    let canopy = noise(pos.xz() * 0.40);
                    let blade = Vec3::new(0.13, 0.24, 0.14).lerp(
                        Vec3::new(0.48, 0.51, 0.23),
                        (0.36 + 0.34 * canopy + 0.24 * rng.next_f32()).clamp(0., 1.),
                    );
                    let col = blade * rng.range_f32(0.63, 1.03);
                    match layer {
                        0 if canopy > -0.42 => fern(mesh, pos, col, &mut rng),
                        1 => grass(mesh, pos, col, &mut rng),
                        2 => litter(mesh, pos, &mut rng),
                        3 => shrub(mesh, pos, col, &mut rng),
                        _ => {}
                    }
                }
            }
        }
    }
}

fn leaf(mesh: &mut Mesh, start: Vec3, end: Vec3, wing: Vec3, tint: Vec3) {
    let center = start.lerp(end, 0.52) + Vec3::Y * wing.length() * 0.44;
    let n = wing.cross(end - start).normalize_or(Vec3::Y);
    let n = if n.y < 0. { -n } else { n };
    let k = vertex(mesh, start, n, tint * 0.53, 10.);
    vertex(mesh, center - wing, n, tint, 10.1);
    vertex(mesh, end, n, tint * 1.16, 10.2);
    vertex(mesh, center + wing, n, tint * 0.88, 10.3);
    quad(mesh, k, k + 1, k + 2, k + 3);
}

fn fern(mesh: &mut Mesh, root: Vec3, tint: Vec3, rng: &mut Rng) {
    let size = rng.range_f32(0.48, 0.97);
    let phase = rng.next_f32() * TAU;
    for i in 0..7 {
        let axis = radial(phase + i as f32 * 2.4 + rng.next_f32() * 0.6);
        let wing = axis.cross(Vec3::Y);
        let spread = rng.range_f32(0.48, 0.98) * size;
        let lift = rng.range_f32(0.64, 1.39) * size;
        let c = tint * rng.range_f32(0.74, 1.13);
        let base = root - Vec3::Y * 0.035;
        let pt = |t: f32| base + axis * spread * t + Vec3::Y * lift * t * (1.64 - 1.28 * t);
        for j in 0..8 {
            let t = j as f32 / 8.;
            let a = pt(t);
            let b = pt(t + 0.125);
            let k = vertex(mesh, a - wing * 0.005, Vec3::Y, c * 0.74, 10.);
            vertex(mesh, a + wing * 0.005, Vec3::Y, c * 0.74, 10.);
            vertex(mesh, b + wing * 0.005, Vec3::Y, c, 10.);
            vertex(mesh, b - wing * 0.005, Vec3::Y, c, 10.);
            quad(mesh, k, k + 1, k + 2, k + 3);
            if j == 0 {
                continue;
            }
            for sign in [-1., 1.] {
                let l = size * (t * std::f32::consts::PI).sin().sqrt() * (1. - 0.62 * t);
                let start = a.lerp(b, if sign > 0. { 0.11 } else { 0.36 });
                let end = start
                    + wing * sign * 0.18 * l
                    + axis * (0.053 + 0.052 * t) * size
                    + Vec3::Y * (0.04 - 0.064 * t) * l;
                leaf(mesh, start, end, (b - a) * 0.29, c * (0.74 + 0.54 * t));
            }
        }
    }
}

fn grass(mesh: &mut Mesh, root: Vec3, color: Vec3, rng: &mut Rng) {
    let len = rng.range_f32(0.086, 0.37);
    for _ in 0..7 {
        let dir = radial(rng.next_f32() * TAU);
        let across = dir.cross(Vec3::Y) * rng.range_f32(0.004, 0.015);
        let pos = root - Vec3::Y * 0.023 + dir * rng.next_f32() * 0.071;
        let tip =
            pos + (dir * rng.range_f32(0.16, 0.86) + Vec3::Y * rng.range_f32(0.29, 1.11)) * len;
        let n = (Vec3::Y - dir).normalize();
        let k = vertex(mesh, pos - across, n, color * 0.42, 10.);
        vertex(mesh, pos + across, n, color * 0.42, 10.);
        vertex(mesh, tip, n, color * 1.3, 10.);
        mesh.indices.extend_from_slice(&[k, k + 1, k + 2]);
    }
}

fn litter(mesh: &mut Mesh, p: Vec3, rng: &mut Rng) {
    let dir = radial(rng.next_f32() * TAU);
    let size = rng.range_f32(0.017, 0.078);
    let a = dir * size;
    let b = dir.cross(Vec3::Y) * size * 0.6;
    if rng.chance(0.77) {
        let c = Vec3::new(0.45, 0.32, 0.19) * rng.range_f32(0.53, 1.28);
        leaf(mesh, p - a * 0.52, p + a + Vec3::Y * 0.013, b * 0.59, c);
    } else {
        let c = Vec3::new(0.36, 0.34, 0.30) * rng.range_f32(0.57, 1.37);
        let k = vertex(mesh, p + Vec3::Y * size * 0.64, Vec3::Y, c * 1.15, 3.);
        for offset in [a, b, -a, -b] {
            let n = (offset + Vec3::Y * size * 0.42).normalize();
            vertex(mesh, p + offset - Vec3::Y * 0.02, n, c * 0.77, 3.);
        }
        for j in 0..4 {
            mesh.indices
                .extend_from_slice(&[k, k + (j + 1) % 4 + 1, k + j + 1]);
        }
    }
}

fn shrub(mesh: &mut Mesh, root: Vec3, color: Vec3, rng: &mut Rng) {
    let size = rng.range_f32(0.41, 1.19);
    for i in 0..11 {
        let axis = radial(i as f32 * 2.4 + rng.next_f32() * 0.67);
        let wing = axis.cross(Vec3::Y);
        let tip =
            root + size * (Vec3::Y * rng.range_f32(0.23, 0.87) + axis * rng.range_f32(0.26, 0.59));
        let mid = root.lerp(tip, 0.64) + Vec3::Y * 0.046;
        leaf(
            mesh,
            root - Vec3::Y * 0.09,
            tip,
            wing * size * 0.056,
            color * 0.73,
        );
        for sign in [-1., 1.] {
            let end = mid + size * (axis * 0.16 + wing * sign * 0.26 + Vec3::Y * 0.16);
            leaf(mesh, mid, end, (axis - wing * sign) * 0.048 * size, color);
        }
    }
}
