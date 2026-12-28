// SPDX-License-Identifier: MPL-2.0
use super::{draw::Mesh, scene::DT};
use bevy_math::{Vec3, Vec3Swizzles};
use foreplay_motion::control::spring_exact;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
pub(super) struct UpperProfile {
    // Subject's left, then right. The latter is the compressed cheek.
    eyes: [[f32; 3]; 2],
    nose: [f32; 3],
    keys: Vec<UpperKey>,
}

#[derive(Deserialize)]
struct UpperKey {
    frame: u32,
    closure: [f32; 2],
    nose_offset: [f32; 2],
    brow_draw: f32,
    cheek_compression: f32,
}

impl UpperKey {
    fn values(&self) -> [f32; 6] {
        [
            self.closure[0],
            self.closure[1],
            self.nose_offset[0],
            self.nose_offset[1],
            self.brow_draw,
            self.cheek_compression,
        ]
    }
}

#[derive(Clone, Copy, Default, Serialize)]
pub(super) struct UpperMetrics {
    closure_target: [f32; 2],
    lid_motion_mm: [f32; 2],
    nose_motion_mm: [f32; 2],
    cheek_inset_mm: f32,
}

struct SkinWeight {
    index: usize,
    eye: usize,
    lid: Vec3,
    upper_lid: Vec3,
    brow: Vec3,
    nose: f32,
    cheek: Vec3,
}

pub(super) struct UpperFace {
    profile: UpperProfile,
    span: f32,
    skin: Vec<SkinWeight>,
    lids: [usize; 2],
    nose: usize,
    cheek: usize,
    state: [f32; 6],
    speed: [f32; 6],
}

impl UpperFace {
    pub(super) fn new(
        profile: UpperProfile,
        rest: &[[f32; 3]],
        wink: Option<&[[f32; 3]]>,
        upper_vertices: impl Iterator<Item = (usize, [f32; 3])>,
        span: f32,
        last_frame: u32,
    ) -> Result<Self, String> {
        let wink = wink.ok_or("the upper-face replay needs the V5 wink morph")?;
        let eyes = profile.eyes.map(Vec3::from_array);
        let nose = Vec3::from_array(profile.nose);
        if eyes.iter().any(|p| !p.is_finite())
            || !nose.is_finite()
            || !((0.8 * span)..=(1.2 * span)).contains(&eyes[0].distance(eyes[1]))
            || eyes[0].x <= eyes[1].x
            || profile.keys.first().is_none_or(|k| k.frame != 0)
            || profile.keys.last().is_none_or(|k| k.frame > last_frame)
            || profile.keys.windows(2).any(|p| p[0].frame >= p[1].frame)
            || profile.keys.iter().any(|k| {
                k.closure
                    .iter()
                    .chain([&k.brow_draw, &k.cheek_compression])
                    .any(|v| !(0.0..=1.0).contains(v))
                    || k.nose_offset.iter().any(|v| !(-0.25..=0.25).contains(v))
            })
        {
            return Err("invalid upper-face profile".into());
        }

        let orbital = |p: Vec3, eye: Vec3| {
            let delta =
                (p - eye - Vec3::new(0.0, 0.0, 0.14) * span) / (Vec3::new(0.41, 0.35, 0.43) * span);
            ((1.0 - delta.length_squared()) / 0.62)
                .clamp(0.0, 1.0)
                .powi(2)
        };
        let lid_at = |p: Vec3, eye: usize, exact: Option<usize>| {
            let weight = orbital(p, eyes[eye]);
            if weight == 0.0 {
                return Vec3::ZERO;
            }
            let mirror = if eye == 0 {
                Vec3::ONE
            } else {
                Vec3::new(-1.0, 1.0, 1.0)
            };
            exact
                .filter(|_| eye == 0)
                .or_else(|| super::facewarp::nearest(rest, p * mirror))
                .map_or(Vec3::ZERO, |index| {
                    Vec3::from_array(wink[index]) * mirror * weight
                })
        };
        let upper_lid_at = |p: Vec3, eye: usize| {
            let center = eyes[eye] + Vec3::new(0.0, 0.12, 0.14) * span;
            let w = patch(p - center, Vec3::new(0.29, 0.18, 0.35) * span)
                * ((p.y - eyes[eye].y) / (0.085 * span)).clamp(0.0, 1.0);
            Vec3::new(0.0, -0.049, 0.020) * (span * w)
        };
        let brow_at = |p: Vec3, eye: usize| {
            let center =
                eyes[eye] + Vec3::new(if eye == 0 { -0.10 } else { 0.10 }, 0.26, 0.27) * span;
            brow_delta(p, center, eye, span)
        };
        let contact = eyes[1] + Vec3::new(-0.23, -0.47, 0.06) * span;
        let mut skin = Vec::new();
        let mut lid_samples = [(0, 0.0f32); 2];
        for (index, &point) in rest.iter().enumerate() {
            let p = Vec3::from_array(point);
            let eye = usize::from(p.x < 0.0);
            let lid = lid_at(p, eye, Some(index));
            if lid.y > lid_samples[eye].1 {
                lid_samples[eye] = (index, lid.y);
            }
            let brow = brow_at(p, eye);
            let upper_lid = upper_lid_at(p, eye);
            let nose = patch(p - nose, Vec3::new(0.33, 0.44, 0.59) * span);
            let core = patch(p - contact, Vec3::new(0.41, 0.41, 0.50) * span);
            let spread = patch(p - contact, Vec3::new(0.63, 0.63, 0.66) * span);
            let cheek = Vec3::new(
                0.127 * core,
                0.15 * spread - 0.055 * core,
                0.080 * spread - 0.195 * core,
            ) * span;
            if lid != Vec3::ZERO
                || upper_lid != Vec3::ZERO
                || brow != Vec3::ZERO
                || nose > 0.0
                || cheek != Vec3::ZERO
            {
                skin.push(SkinWeight {
                    index,
                    eye,
                    lid,
                    upper_lid,
                    brow,
                    nose,
                    cheek,
                });
            }
        }
        // Move the visible tear line and eyebrow groom with the skin.
        for (index, point) in upper_vertices {
            let p = Vec3::from_array(point);
            let eye = usize::from(p.x < 0.0);
            let lid = lid_at(p, eye, None);
            let brow = brow_at(p, eye);
            let upper_lid = upper_lid_at(p, eye);
            if lid != Vec3::ZERO || upper_lid != Vec3::ZERO || brow != Vec3::ZERO {
                skin.push(SkinWeight {
                    index,
                    eye,
                    lid,
                    upper_lid,
                    brow,
                    nose: 0.0,
                    cheek: Vec3::ZERO,
                });
            }
        }
        let lids = lid_samples.map(|(i, _)| i);
        if lids[0] == lids[1] || lid_samples.iter().any(|(_, peak)| *peak < 0.001) {
            return Err("V5 wink could not be registered to both eyelids".into());
        }
        Ok(Self {
            profile,
            span,
            skin,
            lids,
            nose: super::facewarp::nearest(rest, nose).ok_or("nose landmark is off the V5 skin")?,
            cheek: super::facewarp::nearest(rest, contact)
                .ok_or("cheek landmark is off the V5 skin")?,
            state: [0.0; 6],
            speed: [0.0; 6],
        })
    }

    fn target(&self, frame: u32) -> [f32; 6] {
        let keys = &self.profile.keys;
        let i = keys.partition_point(|key| key.frame < frame);
        if i == 0 {
            return keys[0].values();
        }
        let Some(b) = keys.get(i) else {
            return [0.0; 6];
        };
        let a = &keys[i - 1];
        let t = (frame - a.frame) as f32 / (b.frame - a.frame) as f32;
        let a = a.values();
        let b = b.values();
        std::array::from_fn(|i| (b[i] - a[i]) * t + a[i])
    }

    pub(super) fn apply(&mut self, frame: u32, mesh: &mut Mesh, enabled: bool) -> UpperMetrics {
        let target = self.target(frame);
        let mut metrics = UpperMetrics {
            closure_target: [target[0], target[1]],
            ..Default::default()
        };
        if !enabled {
            return metrics;
        }
        for (i, goal) in target.into_iter().enumerate() {
            spring_exact(&mut self.state[i], &mut self.speed[i], goal, 0.031, DT);
        }
        let [left, right, nx, ny, brow, compression] = self.state;
        let lid_amount = [
            (left + 0.065 * compression).min(0.93),
            (right + 0.090 * compression).min(0.93),
        ];
        let nose_delta = Vec3::new(nx, ny, 0.0) * self.span;
        let pos = |mesh: &Mesh, i: usize| Vec3::from_array(mesh.vertices[i].pos);
        let lids_before = self.lids.map(|i| pos(mesh, i).y);
        let nose_before = pos(mesh, self.nose);
        let cheek_before = pos(mesh, self.cheek);
        for w in &self.skin {
            let delta = (w.lid + w.upper_lid) * lid_amount[w.eye]
                + w.brow * brow
                + nose_delta * w.nose
                + w.cheek * compression;
            let vertex = &mut mesh.vertices[w.index];
            vertex.pos = (Vec3::from_array(vertex.pos) + delta).to_array();
        }
        for (i, before) in lids_before.into_iter().enumerate() {
            metrics.lid_motion_mm[i] = (pos(mesh, self.lids[i]).y - before) * 1000.0;
        }
        metrics.nose_motion_mm = ((pos(mesh, self.nose) - nose_before).xy() * 1000.0).to_array();
        metrics.cheek_inset_mm = (cheek_before.z - pos(mesh, self.cheek).z) * 1000.0;
        metrics
    }
}

fn patch(delta: Vec3, radii: Vec3) -> f32 {
    (1.0 - (delta / radii).length_squared())
        .clamp(0.0, 1.0)
        .powi(2)
}

fn brow_delta(p: Vec3, center: Vec3, eye: usize, span: f32) -> Vec3 {
    let sign = if eye == 0 { -1.0 } else { 1.0 };
    let weight = patch(p - center, Vec3::new(0.34, 0.25, 0.37) * span);
    // The brow's inner edge pulls towards the bridge while its tail stays attached.
    let medial = (1.0 - (p.x.abs() - 0.19 * span).abs() / (0.38 * span)).clamp(0.0, 1.0);
    let inward = Vec3::new(sign * 0.116, -0.082, 0.034) * (weight * medial * span);
    let h = (p.y - center.y) / span;
    let fold_x = (p.x.abs() / span - 0.145 - 0.19 * h).abs();
    let fade = patch(
        p - Vec3::new(0.0, center.y + 0.10 * span, center.z),
        Vec3::new(0.30, 0.31, 0.35) * span,
    );
    let groove = (1.0 - (fold_x / 0.065).powi(2)).max(0.0).powi(2);
    let raised_edge = (1.0 - ((fold_x - 0.065) / 0.065).powi(2)).max(0.0).powi(2);
    inward + Vec3::Z * (fade * span * (0.033 * raised_edge - 0.072 * groove))
}
