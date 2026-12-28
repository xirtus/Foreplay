// SPDX-License-Identifier: MPL-2.0
//! Local, head-space deformation driven by measured 2D facial tracks.
use super::{
    draw::Mesh,
    scene::DT,
    upper_face::{UpperFace, UpperMetrics, UpperProfile},
};
use bevy_math::{Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_motion::control::spring_exact;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Copy, Deserialize)]
struct Key {
    frame: u32,
    offset: [[f32; 2]; 3],
    #[serde(default)]
    jaw_open_degrees: f32,
}

#[derive(Deserialize)]
struct CameraKey {
    frame: u32,
    degrees: [f32; 3],
}

#[derive(Deserialize)]
struct Profile {
    eye_span_m: f32,
    anchors: [[f32; 3]; 3],
    jaw_hinge: [f32; 3],
    frames: u32,
    peak_frame: u32,
    keys: Vec<Key>,
    upper: Option<UpperProfile>,
    #[serde(default)]
    camera: Vec<CameraKey>,
}

#[derive(Clone, Copy, Default, Serialize)]
pub struct Metrics {
    pub reference_eye_spans: [[f32; 2]; 3],
    pub displacement_mm: [[f32; 2]; 3],
    pub measured_reference: bool,
    pub moved_skin_vertices: usize,
    pub jaw_open_degrees: f32,
    pub(super) upper: Option<UpperMetrics>,
}

#[derive(Clone, Copy)]
struct Weights {
    cheek: f32,
    lip: f32,
    jaw: f32,
    mouth: f32,
    upper_lip: f32,
    jaw_morph: Vec3,
}

pub struct FaceWarp {
    profile: Profile,
    anchors: [usize; 3],
    weights: Vec<(usize, Weights)>,
    mouth: Vec<usize>,
    offsets: [[f32; 2]; 3],
    speeds: [[f32; 2]; 3],
    upper: Option<UpperFace>,
    gape: f32,
    gape_speed: f32,
    native_jaw: bool,
}

impl FaceWarp {
    pub fn load(
        path: &Path,
        rest: &[[f32; 3]],
        mouth: Vec<usize>,
        wink: Option<&[[f32; 3]]>,
        jaw_open: Option<&[[f32; 3]]>,
        upper_vertices: impl Iterator<Item = (usize, [f32; 3])>,
    ) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut profile: Profile = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        profile.check()?;
        if profile
            .camera
            .windows(2)
            .any(|pair| pair[0].frame >= pair[1].frame)
            || profile.camera.iter().any(|key| {
                key.frame >= profile.frames
                    || key.degrees.iter().any(|v| !(-45.0..=45.0).contains(v))
            })
        {
            return Err("invalid FaceWarp camera track".into());
        }
        let anchors = profile.anchors.map(|p| nearest(rest, Vec3::from_array(p)));
        let anchors = match anchors {
            [Some(cheek), Some(lip), Some(jaw)] => [cheek, lip, jaw],
            _ => return Err("FaceWarp landmarks do not register to this V5 export".into()),
        };
        let weights = rest
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                let mut w = profile.weights(Vec3::from_array(p));
                w.jaw_morph = jaw_open.map_or(Vec3::ZERO, |jaw| Vec3::from_array(jaw[i]));
                (w.cheek + w.lip + w.jaw + w.mouth > 1e-5 || w.jaw_morph.length_squared() > 1e-12)
                    .then_some((i, w))
            })
            .collect();
        let last_frame = profile.keys.last().expect("checked keys").frame;
        let upper = profile
            .upper
            .take()
            .map(|upper| {
                UpperFace::new(
                    upper,
                    rest,
                    wink,
                    upper_vertices,
                    profile.eye_span_m,
                    last_frame,
                )
            })
            .transpose()?;
        Ok(Self {
            profile,
            upper,
            gape: 0.0,
            gape_speed: 0.0,
            native_jaw: jaw_open.is_some(),
            anchors,
            weights,
            mouth,
            offsets: [[0.0; 2]; 3],
            speeds: [[0.0; 2]; 3],
        })
    }

    pub fn camera(&self, frame: u32) -> [f32; 3] {
        let keys = &self.profile.camera;
        let Some(first) = keys.first() else {
            return [0.0; 3];
        };
        let i = keys.partition_point(|key| key.frame < frame);
        let angles = if i == 0 {
            first.degrees
        } else if let Some(b) = keys.get(i) {
            let a = &keys[i - 1];
            let t = (frame - a.frame) as f32 / (b.frame - a.frame) as f32;
            std::array::from_fn(|j| a.degrees[j] + t * (b.degrees[j] - a.degrees[j]))
        } else {
            keys[i - 1].degrees
        };
        angles.map(f32::to_radians)
    }

    pub fn frames(&self) -> u32 {
        self.profile.frames
    }

    pub fn peak_frame(&self) -> u32 {
        self.profile.peak_frame
    }

    pub fn last_reference_frame(&self) -> u32 {
        self.profile.keys.last().expect("nonempty profile").frame
    }

    pub fn eye_span_m(&self) -> f32 {
        self.profile.eye_span_m
    }

    pub fn apply(&mut self, frame: u32, mesh: &mut Mesh, enabled: bool) -> Metrics {
        let reference = self.profile.sample(frame);
        let mut metrics = Metrics {
            reference_eye_spans: reference,
            measured_reference: frame <= self.last_reference_frame(),
            ..Default::default()
        };
        if !enabled {
            metrics.upper = self
                .upper
                .as_mut()
                .map(|upper| upper.apply(frame, mesh, false));
            return metrics;
        }
        let max = self.profile.eye_span_m;
        // Timing is in replay seconds. The slower jaw response leaves the
        // rigid mandible settling after the lip and cheek start recovering.
        let half_lives = [0.038, 0.030, 0.048];
        for (i, half_life) in half_lives.into_iter().enumerate() {
            for axis in 0..2 {
                spring_exact(
                    &mut self.offsets[i][axis],
                    &mut self.speeds[i][axis],
                    if i == 1 && axis == 0 {
                        // A frontal track also picks up projected head turn.
                        // Keep the lower lip inside its attachment range.
                        reference[i][axis].clamp(-0.30, 0.30) * max
                    } else {
                        reference[i][axis] * max
                    },
                    half_life,
                    DT,
                );
            }
        }
        let before = self.anchors.map(|i| Vec3::from_array(mesh.vertices[i].pos));
        let hinge = Vec3::from_array(self.profile.jaw_hinge);
        let chin = Vec3::from_array(self.profile.anchors[2]);
        let lever = (chin.z - hinge.z).max(0.025);
        // V5 starts with the teeth together. Fix the closed limit so
        // the rebound cannot drive the lower teeth through the upper jaw.
        let goal = self.profile.gape(frame).clamp(0.0, 12.0).to_radians();
        spring_exact(&mut self.gape, &mut self.gape_speed, goal, 0.043, DT);
        let track_angle = (-self.offsets[2][1] / lever).clamp(0.0, 0.24);
        let jaw_angle = (track_angle + self.gape).min(0.32);
        metrics.jaw_open_degrees = jaw_angle.to_degrees();
        let jaw_rotation = Quat::from_rotation_x(jaw_angle);
        let jaw_delta =
            |p: Vec3| hinge + jaw_rotation * (p - hinge) - p + Vec3::X * self.offsets[2][0];
        let cheek_jaw = jaw_delta(before[0]).xy() * self.profile.weights(before[0]).jaw;
        let lip_point = before[1];
        let tracked_lip = hinge + Quat::from_rotation_x(track_angle) * (lip_point - hinge)
            - lip_point
            + Vec3::X * self.offsets[2][0];
        let lip_jaw = tracked_lip.xy() * self.profile.weights(lip_point).jaw;
        let cheek = (Vec2::from_array(self.offsets[0]) - cheek_jaw).extend(0.0);
        let aperture = if self.native_jaw {
            Vec3::ZERO
        } else {
            (jaw_delta(lip_point) - tracked_lip) * (1.0 - self.profile.weights(lip_point).jaw)
        };
        let lip = (Vec2::from_array(self.offsets[1]) - lip_jaw).extend(0.0) + aperture;
        for &(i, w) in &self.weights {
            let v = &mut mesh.vertices[i];
            let p = Vec3::from_array(v.pos);
            let round = (self.gape / 0.19).clamp(0.0, 1.0);
            let mouth_center = self.profile.anchors[1][0];
            let lateral = lip.x.clamp(-0.32 * max, 0.32 * max);
            // The corners converge around the moving aperture. The upper
            // vermilion lifts most at its centre and rolls slightly forward.
            let funnel = Vec3::new(
                lateral * (0.68 - w.lip) - (p.x - mouth_center) * 0.28,
                w.upper_lip * max * 0.072,
                (0.032 + 0.025 * w.upper_lip) * max,
            ) * (w.mouth * round);
            // V5's jaw morph also recesses the sealed inner mouth membrane.
            // Use its authored opening to expose the oral cavity.
            let jaw = if self.native_jaw {
                let amount = (jaw_angle / 0.28).min(1.0);
                w.jaw_morph * amount + Vec3::X * (self.offsets[2][0] * w.jaw)
            } else {
                jaw_delta(p) * w.jaw
            };
            let delta = cheek * w.cheek + lip * w.lip + jaw + funnel;
            if delta.length_squared() > 1e-12 {
                v.pos = (p + delta).to_array();
                metrics.moved_skin_vertices += 1;
            }
        }
        for &index in &self.mouth {
            let vertex = &mut mesh.vertices[index];
            let p = Vec3::from_array(vertex.pos);
            vertex.pos = (p + jaw_delta(p)).to_array();
        }
        let after = self.anchors.map(|i| Vec3::from_array(mesh.vertices[i].pos));
        metrics.displacement_mm =
            std::array::from_fn(|i| ((after[i] - before[i]).xy() * 1000.0).to_array());
        metrics.upper = self
            .upper
            .as_mut()
            .map(|upper| upper.apply(frame, mesh, true));
        if metrics.moved_skin_vertices != 0 {
            let center = before[1].y + if self.upper.is_some() { 0.5 * max } else { 0.0 };
            mesh.refresh_normals_near(center, 1.15 * max);
        }
        metrics
    }
}

impl Profile {
    fn check(&self) -> Result<(), String> {
        let finite = self
            .anchors
            .iter()
            .flatten()
            .chain(self.jaw_hinge.iter())
            .all(|v| v.is_finite());
        if !finite
            || self.anchors[1][1] <= self.anchors[2][1]
            || self.jaw_hinge[2] >= self.anchors[2][2]
            || !(0.040..=0.100).contains(&self.eye_span_m)
            || !(32..=480).contains(&self.frames)
        {
            return Err("invalid FaceWarp geometry or duration".into());
        }
        let Some(first) = self.keys.first() else {
            return Err("FaceWarp needs a measured timeline".into());
        };
        if self.keys.len() < 2
            || first.frame != 0
            || self
                .keys
                .last()
                .is_none_or(|key| key.frame >= self.frames - 8 || self.peak_frame > key.frame)
            || self
                .keys
                .windows(2)
                .any(|pair| pair[0].frame >= pair[1].frame)
            || self
                .keys
                .iter()
                .flat_map(|k| k.offset.iter().flatten())
                .any(|v| !v.is_finite() || v.abs() > 0.65)
        {
            return Err("invalid FaceWarp keys or missing recovery tail".into());
        }
        Ok(())
    }

    fn gape(&self, frame: u32) -> f32 {
        let next = self.keys.partition_point(|key| key.frame < frame);
        if next == 0 {
            return self.keys[0].jaw_open_degrees;
        }
        let Some(b) = self.keys.get(next) else {
            return 0.0;
        };
        let a = self.keys[next - 1];
        let t = (frame - a.frame) as f32 / (b.frame - a.frame) as f32;
        a.jaw_open_degrees + (b.jaw_open_degrees - a.jaw_open_degrees) * t
    }

    fn sample(&self, frame: u32) -> [[f32; 2]; 3] {
        let next = self.keys.partition_point(|k| k.frame < frame);
        if next == 0 {
            return self.keys[0].offset;
        }
        let Some(b) = self.keys.get(next) else {
            return [[0.0; 2]; 3];
        };
        let a = self.keys[next - 1];
        let t = (frame - a.frame) as f32 / (b.frame - a.frame) as f32;
        std::array::from_fn(|i| {
            Vec2::from_array(a.offset[i])
                .lerp(Vec2::from_array(b.offset[i]), t)
                .to_array()
        })
    }

    fn weights(&self, p: Vec3) -> Weights {
        let [cheek, lip, jaw] = self.anchors.map(Vec3::from_array);
        let s = self.eye_span_m;
        let cheek_weight = patch(p - cheek, Vec3::new(0.60, 0.55, 0.60) * s);
        let upper_attachment = smooth((lip.y + 0.16 * s - p.y) / (0.16 * s));
        let lip_weight = patch(p - lip, Vec3::new(0.82, 0.39, 0.56) * s) * upper_attachment;
        let jaw_height = smooth((lip.y + 0.10 * s - p.y) / (lip.y + 0.10 * s - jaw.y));
        let jaw_neck = smooth((p.y - jaw.y + 0.42 * s) / (0.42 * s));
        let jaw_depth = smooth((p.z - self.jaw_hinge[2]) / (0.70 * s));
        let seam = lip + Vec3::Y * (0.10 * s);
        let mouth = patch(p - seam, Vec3::new(0.64, 0.43, 0.45) * s);
        let upper_lip = smooth((p.y - seam.y + 0.012 * s) / (0.060 * s));
        Weights {
            cheek: cheek_weight,
            lip: lip_weight,
            jaw: jaw_height * jaw_neck * jaw_depth,
            mouth,
            upper_lip,
            jaw_morph: Vec3::ZERO,
        }
    }
}

fn patch(delta: Vec3, radius: Vec3) -> f32 {
    (1.0 - (delta / radius).length_squared())
        .clamp(0.0, 1.0)
        .powi(3)
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(super) fn nearest(rest: &[[f32; 3]], center: Vec3) -> Option<usize> {
    let (index, distance) = rest
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, Vec3::from_array(p).distance_squared(center)))
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    (distance < 0.013f32.powi(2)).then_some(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_patch_has_zero_tail_and_keys_expire_for_recovery() {
        assert_eq!(patch(Vec3::ZERO, Vec3::ONE), 1.0);
        assert_eq!(patch(Vec3::X, Vec3::ONE), 0.0);
        let p = Profile {
            eye_span_m: 0.070,
            anchors: [[0.03, 1.7, 0.1], [0.0, 1.67, 0.14], [0.0, 1.62, 0.13]],
            jaw_hinge: [0.0, 1.73, 0.04],
            peak_frame: 24,
            upper: None,
            camera: Vec::new(),
            frames: 60,
            keys: vec![
                Key {
                    frame: 0,
                    offset: [[0.0; 2]; 3],
                    jaw_open_degrees: 0.0,
                },
                Key {
                    frame: 24,
                    offset: [[0.2; 2]; 3],
                    jaw_open_degrees: 0.0,
                },
            ],
        };
        p.check().unwrap();
        assert_eq!(p.sample(12), [[0.1; 2]; 3]);
        assert_eq!(p.sample(25), [[0.0; 2]; 3]);
    }
}
