//! Animation of the portable preview skeleton from the source GLB's baked channels.

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_assets::glb::{
    GlbAnimationClip, GlbAnimationTrack, GlbInterpolation, GlbNode, GlbSkin, GlbTrackValues,
    LoadedGlbAsset,
};

#[derive(Debug)]
pub(super) struct PoseClip {
    clip: GlbAnimationClip,
    nodes: Vec<GlbNode>,
    skins: Vec<GlbSkin>,
    looping: bool,
}

impl PoseClip {
    pub(super) fn select(
        asset: &LoadedGlbAsset,
        name: &str,
        looping: bool,
    ) -> Result<Self, String> {
        let mut matches = asset.animations.iter().filter(|clip| clip.name == name);
        let clip = matches
            .next()
            .ok_or_else(|| format!("GLB has no clip named '{name}'"))?;
        if matches.next().is_some() {
            return Err(format!("GLB has multiple clips named '{name}'"));
        }
        if clip.tracks.is_empty() || !clip.duration.is_finite() || clip.duration <= 0.0 {
            return Err(format!("clip '{name}' has no valid playback duration"));
        }
        for track in &clip.tracks {
            if track.interpolation == GlbInterpolation::CubicSpline {
                return Err(format!(
                    "clip '{name}' uses unsupported cubic-spline interpolation"
                ));
            }
            let count = match &track.values {
                GlbTrackValues::Translations(values) | GlbTrackValues::Scales(values) => values
                    .iter()
                    .all(|value| Vec3::from_array(*value).is_finite())
                    .then_some(values.len()),
                GlbTrackValues::Rotations(values) => values
                    .iter()
                    .all(|value| {
                        let q = Quat::from_array(*value);
                        q.length_squared() > 1e-8 && q.length_squared().is_finite()
                    })
                    .then_some(values.len()),
                GlbTrackValues::MorphWeights(_) => {
                    return Err(format!(
                        "clip '{name}' has animated morph weights; publish those controls separately"
                    ));
                }
            };
            let times = &track.timestamps;
            if track.target_node >= asset.nodes.len()
                || times.is_empty()
                || count != Some(times.len())
                || times.iter().any(|time| !time.is_finite() || *time < 0.0)
                || times.windows(2).any(|window| window[0] >= window[1])
            {
                return Err(format!("clip '{name}' has unusable keyframes"));
            }
        }
        Ok(Self {
            clip: clip.clone(),
            nodes: asset.nodes.clone(),
            skins: asset.skins.clone(),
            looping,
        })
    }

    pub(super) fn name(&self) -> &str {
        &self.clip.name
    }

    pub(super) fn sample(&self, elapsed: f64) -> SampledPose {
        let world = self.sample_world(elapsed);
        let palettes = self
            .skins
            .iter()
            .map(|skin| {
                skin.joints
                    .iter()
                    .zip(skin.inverse_bind_mat4s())
                    .map(|(&joint, bind)| world[joint] * bind)
                    .collect()
            })
            .collect();
        SampledPose { world, palettes }
    }

    pub(super) fn loop_index(&self, elapsed: f64) -> Option<f64> {
        self.looping
            .then(|| (elapsed / f64::from(self.clip.duration)).floor())
    }

    pub(super) fn sample_world(&self, elapsed: f64) -> Vec<Mat4> {
        let duration = f64::from(self.clip.duration);
        let time = if self.looping {
            elapsed.rem_euclid(duration)
        } else {
            elapsed.clamp(0.0, duration)
        } as f32;
        self.world_at_clip_time(time)
    }

    pub(super) fn loop_endpoints(&self) -> Option<(Vec<Mat4>, Vec<Mat4>)> {
        self.looping.then(|| {
            (
                self.world_at_clip_time(0.0),
                self.world_at_clip_time(self.clip.duration),
            )
        })
    }

    fn world_at_clip_time(&self, time: f32) -> Vec<Mat4> {
        let mut nodes = self.nodes.clone();
        for track in &self.clip.tracks {
            let (left, right, fraction) = segment(track, time);
            let node = &mut nodes[track.target_node];
            match &track.values {
                GlbTrackValues::Translations(values) => {
                    node.translation = lerp(values, left, right, fraction)
                }
                GlbTrackValues::Scales(values) => node.scale = lerp(values, left, right, fraction),
                GlbTrackValues::Rotations(values) => {
                    let a = Quat::from_array(values[left]).normalize();
                    let b = Quat::from_array(values[right]).normalize();
                    node.rotation = a.slerp(b, fraction).to_array();
                }
                GlbTrackValues::MorphWeights(_) => unreachable!("clip was validated"),
            }
        }
        LoadedGlbAsset {
            nodes,
            default_scene: None,
            scenes: Vec::new(),
            meshes: Vec::new(),
            materials: Vec::new(),
            skins: Vec::new(),
            animations: Vec::new(),
        }
        .compute_node_world_matrices()
    }
}

#[derive(Debug)]
pub(super) struct SampledPose {
    pub(super) world: Vec<Mat4>,
    pub(super) palettes: Vec<Vec<Mat4>>,
}

fn lerp(values: &[[f32; 3]], left: usize, right: usize, fraction: f32) -> [f32; 3] {
    Vec3::from_array(values[left])
        .lerp(Vec3::from_array(values[right]), fraction)
        .to_array()
}

fn segment(track: &GlbAnimationTrack, time: f32) -> (usize, usize, f32) {
    let times = &track.timestamps;
    let right = times.partition_point(|key| *key <= time);
    if right == 0 {
        return (0, 0, 0.0);
    }
    let left = right - 1;
    if right == times.len() || track.interpolation == GlbInterpolation::Step {
        return (left, left, 0.0);
    }
    (
        left,
        right,
        (time - times[left]) / (times[right] - times[left]),
    )
}
