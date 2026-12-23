// SPDX-License-Identifier: MPL-2.0
//! Clothes of the old pictures: tunic, mantle, veil, loincloth.

use crate::cloth::Garment;
use crate::figure::{Joints, Stance, pose};
use bevy_math::{Vec3, vec3};
use foreplay_people::{Person, PersonError};

/// Someone's measures: where the joints are when the clothes are cut.
#[derive(Debug, Clone, Copy)]
pub struct Measures {
    /// Joints in [`Stance::default`].
    pub j: Joints,
    /// Height against 1.75 m.
    pub k: f32,
}

impl Measures {
    /// # Errors
    /// If the skeleton lacks a bone.
    pub fn of(who: &Person) -> Result<Self, PersonError> {
        Ok(Self { j: pose(who, &Stance::default())?.1, k: who.height_m / 1.75 })
    }
}

/// How much more cloth there is than would just go round.
const AMPLE: f32 = 1.13;

/// Cuts across an arm at `end`: how far a point near the arm lies before it.
fn cuff(p: Vec3, elbow: Vec3, wrist: Vec3, end: Vec3, reach: f32) -> f32 {
    let along = (wrist - elbow).normalize();
    let q = p - elbow;
    let t = q.dot(along);
    if t > 0.0 && (q - along * t).length() < reach { (end - p).dot(along) } else { 1.0 }
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A long tunic with sleeves. `full` is how much cloth: 0 plain, 1 very wide. `hem` is its height
/// over the floor. `belt` draws it together at the waist.
#[must_use]
pub fn tunic(m: &Measures, full: f32, hem: f32, sleeve: f32, belt: bool) -> Garment<'static> {
    let (j, k) = (m.j, m.k);
    let mut bars = Vec::new();
    let back = vec3(0.0, 0.0, -0.01);
    for i in 0..2 {
        let s = [1.0, -1.0][i];
        let x = Vec3::X * s;
        let sh = j.shoulder[i];
        let along = (j.wrist[i] - j.elbow[i]).normalize();
        bars.push((sh + vec3(-0.04 * s, -0.005, 0.0) * k, 0.085 * k, j.elbow[i], (0.075 + 0.03 * full) * k));
        bars.push((j.elbow[i], (0.075 + 0.03 * full) * k, j.wrist[i] + along * 0.10 * k, (0.075 + 0.08 * full) * k));
        bars.push((j.neck + vec3(0.03 * s, -0.045, 0.015) * k, 0.085 * k, sh + vec3(-0.05 * s, -0.02, 0.0) * k, 0.085 * k));
        bars.push((j.chest + (x * 0.075 + Vec3::Y * 0.02 + back) * k, 0.155 * k, j.hips + (x * 0.075 + vec3(0.0, 0.06, 0.01)) * k, (0.15 + 0.03 * full) * k));
        let r = 0.20 + 0.14 * full;
        bars.push((j.hips + (x * 0.075 + vec3(0.0, 0.06, 0.01)) * k, (0.15 + 0.03 * full) * k, vec3(0.10 * s * k, -r * 0.2, 0.0), r * k));
    }
    let wrist = j.wrist;
    let elbow = j.elbow;
    let shoulder = j.shoulder;
    let neck = j.neck;
    let waist = j.waist.y + 0.02 * k;
    let hem = neck.y - (neck.y - hem) / AMPLE;
    Garment {
        ample: AMPLE,
        bars,
        keep: Box::new(move |p| {
            let mut d = p.y - hem;
            // the neck: a round hole, lower in front
            let n = p - (neck + vec3(0.0, 0.02, 0.035) * k);
            d = d.min((n * vec3(1.0, 0.75, 1.0)).length() - 0.088 * k);
            for i in 0..2 {
                // short sleeves end over the elbow
                let from = if sleeve < 0.0 { shoulder[i] } else { elbow[i] };
                let to = if sleeve < 0.0 { elbow[i] } else { wrist[i] };
                let end = from.lerp(to, if sleeve < 0.0 { 1.0 + sleeve } else { 1.0 - (1.0 - sleeve / AMPLE) * 1.6 });
                if p.x * [1.0, -1.0][i] > 0.2 * k {
                    d = d.min(cuff(p, from, to, end, 0.24 * k));
                }
            }
            d
        }),
        pinned: Box::new(move |p| if p.distance(neck + vec3(0.0, 0.0, 0.02) * k) < 0.125 * k { 0.15 } else { 0.0 }),
        gather: Box::new(move |p| {
            let arm = p.x.abs() > 0.29 * k;
            if belt && !arm { 1.0 - (0.38 + 0.12 * full) * (1.0 - smooth(0.012, 0.05, (p.y - waist).abs())) } else { 1.0 }
        }),
        ..Garment::default()
    }
}

/// A great mantle round shoulders and arms, down to `hem`. `across` lays it over the left shoulder
/// and under the right arm, the way the old Romans wore it; otherwise it hangs from both
/// shoulders, open in front by `open` metres.
#[must_use]
pub fn mantle(m: &Measures, full: f32, hem: f32, across: bool, open: f32) -> Garment<'static> {
    let (j, k) = (m.j, m.k);
    let mut bars = Vec::new();
    for i in 0..2 {
        let s = [1.0, -1.0][i];
        let x = Vec3::X * s;
        let sh = j.shoulder[i];
        let r = 0.26 + 0.14 * full;
        bars.push((j.neck + vec3(0.02 * s, -0.045, 0.0) * k, 0.112 * k, sh + vec3(-0.03 * s, -0.01, 0.0) * k, 0.112 * k));
        if !across || i == 0 {
            bars.push((sh + vec3(-0.03 * s, -0.01, 0.0) * k, 0.112 * k, j.elbow[i], (0.13 + 0.03 * full) * k));
            bars.push((j.elbow[i], (0.13 + 0.03 * full) * k, j.wrist[i] + vec3(-0.12 * s, -0.05, 0.0) * k, (0.15 + 0.05 * full) * k));
            bars.push((j.elbow[i], 0.13 * k, vec3(0.30 * s * k, 0.2 * k, 0.0), (0.2 + 0.1 * full) * k));
        }
        bars.push((j.chest + (x * 0.08) * k, 0.19 * k, j.hips + (x * 0.08 + vec3(0.0, 0.04, 0.01)) * k, (0.21 + 0.04 * full) * k));
        bars.push((j.hips + (x * 0.08 + vec3(0.0, 0.04, 0.01)) * k, (0.21 + 0.04 * full) * k, vec3(0.12 * s * k, -r * 0.2, 0.0), r * k));
    }
    let (neck, wrist, elbow, waist, left) = (j.neck, j.wrist, j.elbow, j.waist, j.shoulder[0]);
    let hem = neck.y - (neck.y - hem) / AMPLE;
    Garment {
        ample: AMPLE,
        bars,
        melt: 0.08,
        thick: 0.011,
        stiff: 0.45,
        mesh: 0.013,
        keep: Box::new(move |p| {
            let mut d = p.y - hem;
            for i in 0..if across { 1 } else { 2 } {
                if p.x * [1.0, -1.0][i] > 0.26 * k {
                    d = d.min(cuff(p, elbow[i], wrist[i], elbow[i].lerp(wrist[i], 0.55), 0.26 * k));
                }
            }
            if across {
                // over the left shoulder, under the right arm
                let a = left + vec3(-0.075, 0.12, 0.0) * k;
                let b = waist + vec3(-0.22, 0.03, 0.0) * k;
                let along = (a - b).normalize();
                let side = vec3(along.y, -along.x, 0.0);
                d.min((p - a).dot(side))
            } else {
                let n = p - (neck + vec3(0.0, 0.03, 0.0) * k);
                d = d.min(n.length() - 0.115 * k);
                // open in front, wider towards the floor
                if p.z > 0.0 {
                    d = d.min(p.x.abs() - open * (0.6 + 0.9 * (1.0 - p.y / neck.y)));
                }
                d
            }
        }),
        pinned: Box::new(move |p| {
            if across {
                if p.distance(left + vec3(-0.03, 0.09, 0.0) * k) < 0.07 * k { 0.3 } else { 0.0 }
            } else if p.distance(neck) < 0.19 * k {
                0.25
            } else {
                0.0
            }
        }),
        ..Garment::default()
    }
}

/// A veil over the head and shoulders. `low` is how far it comes down, metres under the neck.
#[must_use]
pub fn veil(m: &Measures, low: f32) -> Garment<'static> {
    let (j, k) = (m.j, m.k);
    let head = j.crown + vec3(0.0, -0.115, 0.005) * k;
    let r = 0.125 * k;
    let mut bars = vec![(head + vec3(0.0, 0.0, 0.015) * k, r, head + vec3(0.0, -0.02, -0.02) * k, r), (head + vec3(0.0, -0.02, -0.02) * k, r, j.neck + vec3(0.0, -0.02, -0.01) * k, 0.15 * k)];
    for s in [1.0, -1.0] {
        bars.push((j.neck + vec3(0.03 * s, -0.03, 0.0) * k, 0.135 * k, j.shoulder[usize::from(s < 0.0)] + vec3(-0.02 * s, -0.02, 0.0) * k, 0.13 * k));
        bars.push((j.shoulder[usize::from(s < 0.0)] + vec3(-0.02 * s, -0.02, 0.0) * k, 0.13 * k, j.elbow[usize::from(s < 0.0)] + vec3(-0.03 * s, 0.0, 0.0) * k, 0.17 * k));
        bars.push((j.chest + vec3(0.09 * s, 0.05, 0.0) * k, 0.2 * k, j.hips + vec3(0.09 * s, 0.1, 0.0) * k, 0.24 * k));
    }
    let neck = j.neck;
    Garment {
        bars,
        melt: 0.06,
        mesh: 0.011,
        thick: 0.016,
        stiff: 0.35,
        keep: Box::new(move |p| {
            let mut d = p.y - (neck.y - low);
            // open round the face and down the front
            let f = p - (head + vec3(0.0, -0.062, 0.12) * k);
            d = d.min((f * vec3(1.0, 0.78, 0.8)).length() - 0.092 * k);
            if p.z > 0.0 && p.y < head.y {
                d = d.min(p.x.abs() - (0.05 + 0.25 * (neck.y - p.y).max(0.0)) * k);
            }
            d
        }),
        pinned: Box::new(move |p| 0.6 * (1.0 - smooth(0.10, 0.17, p.distance(head + vec3(0.0, 1.0, 0.1) * r)))),
        ..Garment::default()
    }
}

/// A cloth wound round the hips.
#[must_use]
pub fn loincloth(m: &Measures) -> Garment<'static> {
    let (j, k) = (m.j, m.k);
    let h = j.hips;
    let bars = [1.0, -1.0].iter().map(|s| (h + vec3(0.07 * s, 0.14, 0.0) * k, 0.135 * k, h + vec3(0.10 * s, -0.36, 0.0) * k, 0.235 * k)).collect();
    Garment {
        bars,
        mesh: 0.009,
        stiff: 0.25,
        keep: Box::new(move |p| {
            // tilted, lower on one side
            let y = p.y - h.y + 0.16 * p.x;
            (0.075 * k - y).min(y + (0.235 + 0.35 * p.x) * k)
        }),
        pinned: Box::new(move |p| 0.5 * smooth(0.035, 0.06, p.y - h.y + 0.16 * p.x)),
        gather: Box::new(move |p| 0.62 + 0.38 * (1.0 - smooth(-0.10, 0.05, p.y - h.y + 0.16 * p.x))),
        ..Garment::default()
    }
}

/// The loose end of the loincloth, knotted at the side; `side` is 1 for the left hip.
#[must_use]
pub fn knot(m: &Measures, side: f32, long: f32) -> Garment<'static> {
    let (h, k) = (m.j.hips, m.k);
    let top = h + vec3(0.185 * side, 0.03, 0.05) * k;
    Garment {
        bars: vec![(top, 0.030 * k, top + vec3(0.02 * side, -0.12, 0.01) * k, 0.055 * k), (top + vec3(0.02 * side, -0.12, 0.01) * k, 0.055 * k, top + vec3(0.03 * side, -long - 0.1, 0.0) * k, 0.085 * k)],
        mesh: 0.008,
        stiff: 0.25,
        keep: Box::new(move |p| (p.y - (top.y - long * k) + 0.5 * (p.z - top.z)).min(0.024 * k - (p.y - top.y)).min((p.z - top.z + 0.02 * k) * 1.0 + 0.03)),
        pinned: Box::new(move |p| smooth(-0.035, -0.005, p.y - top.y)),
        ..Garment::default()
    }
}

/// A breastplate with a short skirt, worn over a tunic.
#[must_use]
pub fn plate(m: &Measures) -> Garment<'static> {
    let (j, k) = (m.j, m.k);
    let mut bars = Vec::new();
    for s in [1.0f32, -1.0] {
        let sh = j.shoulder[usize::from(s < 0.0)];
        bars.push((j.neck + vec3(0.03 * s, -0.06, 0.01) * k, 0.125 * k, sh + vec3(-0.06 * s, -0.03, 0.0) * k, 0.120 * k));
        bars.push((j.chest + vec3(0.08 * s, 0.02, 0.0) * k, 0.190 * k, j.waist + vec3(0.07 * s, 0.0, 0.01) * k, 0.172 * k));
        bars.push((j.waist + vec3(0.07 * s, 0.0, 0.01) * k, 0.172 * k, j.hips + vec3(0.09 * s, -0.12, 0.01) * k, 0.225 * k));
    }
    let (neck, hips) = (j.neck, j.hips);
    Garment {
        bars,
        stiff: 1.0,
        thick: 0.020,
        cling: 0.8,
        keep: Box::new(move |p| {
            let n = p - (neck + vec3(0.0, 0.03, 0.04) * k);
            let arm = p - vec3(0.27 * k * p.x.signum(), neck.y - 0.12 * k, 0.0);
            // the skirt is cut in straps
            let strap = if p.y < hips.y + 0.03 * k { ((p.x.atan2(p.z) * 9.0).cos().abs() - 0.18) * 0.03 } else { 1.0 };
            ((n * vec3(1.0, 0.8, 1.0)).length() - 0.10 * k).min((arm * vec3(1.0, 0.75, 0.9)).length() - 0.115 * k).min(p.y - hips.y + 0.13 * k).min(strap)
        }),
        pinned: Box::new(move |p| if p.y > hips.y + 0.06 * k { 0.35 } else { 0.0 }),
        ..Garment::default()
    }
}
