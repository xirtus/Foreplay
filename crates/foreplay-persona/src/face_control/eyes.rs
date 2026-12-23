// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Eye placement and lids. Everything is measured on the person's own eye
//! opening, so a control does the same on a round eye and on a narrow one.

use bevy_math::Vec3;

use super::table::{EyeMove, Kind, ROWS};
use super::{FaceControls, FaceMesh, smooth01};
use crate::face_space::EyeOpening;

/// Height of a lid margin over even steps along the opening.
struct Margin(Vec<(f32, f32)>);

impl Margin {
    fn new(ids: &[u32], along: impl Fn(Vec3) -> f32, positions: &[Vec3]) -> Self {
        let at = ids.iter().map(|&i| positions[i as usize]);
        let mut line: Vec<(f32, f32)> = at.map(|p| (along(p), p.y)).collect();
        line.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self(line)
    }

    fn at(&self, u: f32) -> f32 {
        let k = self.0.partition_point(|q| q.0 < u).clamp(1, self.0.len() - 1);
        let (a, b) = (self.0[k - 1], self.0[k]);
        a.1 + (b.1 - a.1) * ((u - a.0) / (b.0 - a.0).max(1e-9)).clamp(0.0, 1.0)
    }
}

pub(super) fn add_moves(c: &FaceControls, mesh: &FaceMesh<'_>, out: &mut [Vec3]) {
    for eye in mesh.eyes {
        let side = usize::from(eye.side < 0.0);
        let value = |m: EyeMove| {
            let row = ROWS.iter().find(|r| r.kind == Kind::Eye(m));
            row.map_or(0.0, |r| c.get(r.name)[side])
        };
        let any = ROWS.iter().any(|r| matches!(r.kind, Kind::Eye(_)) && c.get(r.name)[side] != 0.0);
        if any && eye.upper.len() > 2 && eye.lower.len() > 2 {
            move_eye(eye, value, mesh, out);
        }
    }
}

fn move_eye(eye: &EyeOpening, value: impl Fn(EyeMove) -> f32, mesh: &FaceMesh<'_>, out: &mut [Vec3]) {
    let at = |i: u32| mesh.positions[i as usize];
    let ends = |a: Option<&u32>, b: Option<&u32>| match (a, b) {
        (Some(&a), Some(&b)) => (at(a) + at(b)) * 0.5,
        _ => Vec3::ZERO,
    };
    let inner = ends(eye.upper.first(), eye.lower.first());
    let outer = ends(eye.upper.last(), eye.lower.last());
    let width = (outer.x - inner.x) * eye.side;
    if width <= 0.0 {
        return;
    }
    let along = |p: Vec3| (p.x - inner.x) * eye.side / width;
    let upper = Margin::new(&eye.upper, along, mesh.positions);
    let lower = Margin::new(&eye.lower, along, mesh.positions);
    let front = eye.upper.iter().chain(&eye.lower).map(|&i| at(i).z).fold(f32::MIN, f32::max);
    let centre = Vec3::new(
        0.5 * (inner.x + outer.x),
        0.5 * (upper.at(0.5) + lower.at(0.5)),
        front - 0.12 * width,
    );
    let bell = |t: f32| (-t * t).exp();
    let [raise, floor, peak] = [EyeMove::UpperLid, EyeMove::LowerLid, EyeMove::LidPeak].map(&value);
    let [in_up, in_in, out_up, out_out] =
        [EyeMove::InnerUp, EyeMove::InnerIn, EyeMove::OuterUp, EyeMove::OuterOut].map(&value);
    let [crease, hood] = [EyeMove::Crease, EyeMove::Hood].map(&value);
    let [up, apart, forward] = [EyeMove::Up, EyeMove::Apart, EyeMove::Forward].map(&value);
    let [size, turn, wide] = [EyeMove::Size, EyeMove::Turn, EyeMove::Wide].map(&value);
    // The lids slide over the eyeball, so their depth follows their height.
    let radius = 0.42 * width;
    let bulge = |u: f32, y: f32| {
        let r2 = radius * radius - ((u - 0.5) * width).powi(2) * 0.5;
        (r2 - (y - centre.y).powi(2)).max(0.09 * radius * radius).sqrt()
    };
    for (i, &p) in mesh.positions.iter().enumerate() {
        let from = p - centre;
        let r = (from / (width * Vec3::new(1.12, 0.88, 1.0))).length();
        if r >= 1.0 {
            continue;
        }
        let u = along(p);
        let v = u.clamp(0.0, 1.0);
        let beside = 1.0 - smooth01((-u).max(u - 1.0) / 0.35);
        let arch = (std::f32::consts::PI * v).sin().max(0.0).powf(0.8);
        let ends = 0.05 * in_up * bell(u / 0.2) + 0.065 * out_up * bell((u - 1.0) / 0.24);
        let move_up = width * (arch * (0.075 * raise + 0.05 * peak * (std::f32::consts::TAU * v).sin() * -1.0) + ends);
        let move_low = width * (arch * 0.06 * floor + ends);
        let (now_up, now_low) = (upper.at(v), lower.at(v));
        let above = (p.y - now_up) / width;
        let (dy, y0) = if p.y >= now_up {
            (move_up * (1.0 - smooth01(above / 0.42)), now_up)
        } else if p.y <= now_low {
            (move_low * (1.0 - smooth01((now_low - p.y) / (0.36 * width))), now_low)
        } else {
            let t = (p.y - now_low) / (now_up - now_low).max(1e-9);
            (move_low + (move_up - move_low) * t, p.y)
        };
        let dy = dy * beside;
        let mut d = Vec3::new(0.0, dy, (bulge(v, y0 + dy) - bulge(v, y0)) * beside);
        let level = 1.0 - smooth01((p.y - 0.5 * (now_up + now_low)).abs() / (0.34 * width));
        d.x += eye.side * width * level * (0.08 * out_out * bell((u - 1.0) / 0.22) - 0.07 * in_in * bell(u / 0.2));
        if above > 0.0 {
            let run = smooth01((u + 0.12) / 0.3) * smooth01((1.22 - u) / 0.3);
            let band = smooth01(above / 0.05) * smooth01((0.4 - above) / 0.22);
            d.y += width * run * band * (0.045 * crease - 0.06 * hood);
            d.z += width * run * band * 0.035 * hood;
        }
        // Then the whole eye as one piece.
        let w = smooth01((1.0 - r) / 0.45);
        let q = from + d;
        let (s, k) = (0.13 * turn * eye.side).sin_cos();
        let mut t = Vec3::new(q.x * k - q.y * s, q.x * s + q.y * k, q.z);
        t.x *= 1.0 + 0.15 * size + 0.11 * wide;
        t.y *= 1.0 + 0.15 * size;
        t += Vec3::new(0.38 * apart * eye.side, 0.38 * up, 0.32 * forward) * mesh.scale;
        out[i] += d + (t - q) * w;
    }
}
