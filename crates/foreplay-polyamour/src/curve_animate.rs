// SPDX-License-Identifier: MPL-2.0
//! Time-indexed curve animation (`foreplay-polyamour::curve_animate`, register T31).
//!
//! Licensed under `MPL-2.0`.
//!
//! Original Rust kernel inspired by the "Curve Animate" feature described in public Houdini 22
//! release notes (see `docs/design/polymour-overhaul/rea/curve-animate.md`); no SideFX text,
//! code or assets are reproduced.
//!
//! Key curves may have different point counts and start points. A [`CurveTrack`] resamples
//! every key to one count by normalised arc length (so point `i` of every key sits at the same
//! fraction of its length), aligns each key to the previous one (cyclic shift and direction for
//! closed curves, direction for open ones), and stores the keys as deltas from the first key.
//! Sampling interpolates the deltas over time (linear or Catmull-Rom), so a sample at a key
//! time reproduces that key exactly and the correspondence never jumps between keys. The output
//! feeds SectionLoom (sweep a section along an animated spine, or loft animated sections).

use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail};
use crate::section_loom::{align_to, extract_curves, resample_count};
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

/// Interpolation between keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CurveInterp {
    Linear,
    #[default]
    CatmullRom,
}

/// Parameters of the `CurveAnimate` operator. Input 0 holds one curve per key, in primitive
/// order; `key_times` gives each key's time (missing entries default to the key index).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurveAnimateParams {
    pub key_times: Vec<f32>,
    pub time: f32,
    /// Points per curve (default: the largest key count).
    pub points: Option<u32>,
    pub interp: CurveInterp,
}

impl Default for CurveAnimateParams {
    fn default() -> Self {
        Self {
            key_times: Vec::new(),
            time: 0.0,
            points: None,
            interp: CurveInterp::CatmullRom,
        }
    }
}

/// Keys of an animated curve as time-indexed deltas from a base curve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurveTrack {
    pub times: Vec<f32>,
    pub closed: bool,
    pub base: Vec<[f32; 3]>,
    /// `deltas[k][i]` = key `k` point `i` minus base point `i` (key 0 is all zero).
    pub deltas: Vec<Vec<[f32; 3]>>,
}

impl CurveTrack {
    /// Builds a track from key polylines with matching closedness. Keys are sorted by time.
    pub fn from_keys(
        keys: &[(f32, Vec<Vec3>)],
        closed: bool,
        points: Option<usize>,
    ) -> Result<Self, String> {
        if keys.is_empty() {
            return Err("curve animate: no keys".into());
        }
        let mut keys = keys.to_vec();
        keys.sort_by(|a, b| a.0.total_cmp(&b.0));
        let count = points
            .unwrap_or_else(|| keys.iter().map(|k| k.1.len()).max().unwrap_or(2))
            .max(if closed { 3 } else { 2 });
        let mut curves: Vec<Vec<Vec3>> = Vec::with_capacity(keys.len());
        for (_, pos) in &keys {
            let mut r = resample_count(pos, closed, count);
            if let Some(prev) = curves.last() {
                r = align_to(prev, &r, closed);
            }
            curves.push(r);
        }
        let base = curves[0].clone();
        Ok(Self {
            times: keys.iter().map(|k| k.0).collect(),
            closed,
            base: base.iter().map(|v| v.to_array()).collect(),
            deltas: curves
                .iter()
                .map(|c| {
                    c.iter()
                        .zip(&base)
                        .map(|(a, b)| (*a - *b).to_array())
                        .collect()
                })
                .collect(),
        })
    }

    fn key(&self, k: usize) -> Vec<Vec3> {
        self.base
            .iter()
            .zip(&self.deltas[k])
            .map(|(b, d)| Vec3::from_array(*b) + Vec3::from_array(*d))
            .collect()
    }

    /// Curve at time `t` (clamped to the key range).
    pub fn sample(&self, t: f32, interp: CurveInterp) -> Vec<Vec3> {
        let n = self.times.len();
        if n == 1 || t <= self.times[0] {
            return self.key(0);
        }
        if t >= self.times[n - 1] {
            return self.key(n - 1);
        }
        let i = self
            .times
            .windows(2)
            .position(|w| t < w[1])
            .unwrap_or(n - 2);
        let span = (self.times[i + 1] - self.times[i]).max(1e-12);
        let u = (t - self.times[i]) / span;
        let d = |k: usize, j: usize| Vec3::from_array(self.deltas[k][j]);
        self.base
            .iter()
            .enumerate()
            .map(|(j, b)| {
                let p1 = d(i, j);
                let p2 = d(i + 1, j);
                let delta = match interp {
                    CurveInterp::Linear => p1.lerp(p2, u),
                    CurveInterp::CatmullRom => {
                        let p0 = d(i.saturating_sub(1), j);
                        let p3 = d((i + 2).min(n - 1), j);
                        let u2 = u * u;
                        let u3 = u2 * u;
                        0.5 * ((2.0 * p1)
                            + (-p0 + p2) * u
                            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
                            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3)
                    }
                };
                Vec3::from_array(*b) + delta
            })
            .collect()
    }
}

/// `CurveAnimate` operator: the curve at `p.time`, with point attributes `curveu` and
/// `anim_velocity` (central difference in time).
pub fn curve_animate(src: &GeoDetail, p: &CurveAnimateParams) -> Result<GeoDetail, String> {
    let curves = extract_curves(src, true);
    if curves.is_empty() {
        return Err("curve animate: input has no curves".into());
    }
    let closed = curves[0].closed;
    if curves.iter().any(|c| c.closed != closed) {
        return Err("curve animate: keys mix open and closed curves".into());
    }
    let keys: Vec<(f32, Vec<Vec3>)> = curves
        .iter()
        .enumerate()
        .map(|(k, c)| {
            (
                p.key_times.get(k).copied().unwrap_or(k as f32),
                c.positions(src),
            )
        })
        .collect();
    let track = CurveTrack::from_keys(&keys, closed, p.points.map(|c| c as usize))?;
    let pos = track.sample(p.time, p.interp);
    let h = 1e-3f32;
    let a = track.sample(p.time - h, p.interp);
    let b = track.sample(p.time + h, p.interp);
    let mut out = GeoDetail::new();
    out.ensure_attr(
        AttrDomain::Point,
        "curveu",
        AttrType::F32,
        AttrInterpRule::Lerp,
    );
    out.ensure_attr(
        AttrDomain::Point,
        "anim_velocity",
        AttrType::Vec3,
        AttrInterpRule::Lerp,
    );
    let n = pos.len();
    let mut ids = Vec::with_capacity(n + 1);
    for (i, q) in pos.iter().enumerate() {
        let id = out.add_point(*q) as usize;
        let u = if closed {
            i as f32 / n as f32
        } else {
            i as f32 / (n - 1).max(1) as f32
        };
        if let Some(AttrColumn::F32(c)) = out.point_attrs.get_mut("curveu") {
            c.set(id, u);
        }
        if let Some(AttrColumn::Vec3(c)) = out.point_attrs.get_mut("anim_velocity") {
            c.set(id, ((b[i] - a[i]) / (2.0 * h)).to_array());
        }
        ids.push(id as u32);
    }
    if closed {
        out.add_polygon(&ids, &[], None, 0, false);
    } else {
        out.add_polyline(&ids);
    }
    let _ = &mut ids;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(n: usize, r: f32, phase: f32) -> Vec<Vec3> {
        (0..n)
            .map(|i| {
                let a = phase + std::f32::consts::TAU * i as f32 / n as f32;
                Vec3::new(r * a.cos(), 0.0, r * a.sin())
            })
            .collect()
    }

    #[test]
    fn keys_are_exact_and_correspondence_is_stable() {
        // Same-count keys with shifted start points and reversed direction.
        let k0 = ring(12, 1.0, 0.0);
        let mut k1 = ring(12, 2.0, 0.0);
        k1.rotate_left(5);
        let mut k2 = ring(12, 1.5, 0.0);
        k2.reverse();
        let track =
            CurveTrack::from_keys(&[(0.0, k0.clone()), (1.0, k1), (2.0, k2)], true, None).unwrap();
        let s0 = track.sample(0.0, CurveInterp::CatmullRom);
        for (a, b) in s0.iter().zip(&k0) {
            assert!(a.distance(*b) < 1e-5);
        }
        let s1 = track.sample(1.0, CurveInterp::CatmullRom);
        assert!(s1.iter().all(|p| (p.length() - 2.0).abs() < 1e-4));
        // Correspondence: every point keeps its angle (no jump around the loop).
        for t in [0.25f32, 0.5, 1.3, 1.9] {
            let s = track.sample(t, CurveInterp::Linear);
            for (a, b) in s.iter().zip(&s0) {
                let ang = a.normalize().dot(b.normalize());
                assert!(ang > 0.999, "jump at t={t}");
            }
        }
    }

    #[test]
    fn operator_resamples_different_counts_and_round_trips() {
        let mut g = GeoDetail::new();
        for (n, r) in [(6usize, 1.0f32), (10, 1.5)] {
            let ids: Vec<u32> = ring(n, r, 0.3).iter().map(|&p| g.add_point(p)).collect();
            g.add_polygon(&ids, &[], None, 0, false);
        }
        let p = CurveAnimateParams {
            key_times: vec![0.0, 10.0],
            time: 5.0,
            ..Default::default()
        };
        let out = curve_animate(&g, &p).unwrap();
        assert_eq!(out.point_count, 10);
        assert_eq!(out, curve_animate(&g, &p).unwrap());
        let track = CurveTrack::from_keys(
            &[(0.0, ring(6, 1.0, 0.0)), (1.0, ring(9, 1.0, 0.0))],
            true,
            None,
        )
        .unwrap();
        let back: CurveTrack =
            serde_json::from_str(&serde_json::to_string(&track).unwrap()).unwrap();
        assert_eq!(back, track);
    }
}
