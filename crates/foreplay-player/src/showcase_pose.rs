// SPDX-License-Identifier: MPL-2.0
//! In-place humanoid poses in asset world space (+Y up, +Z facing, metres).
//! For skating the deck runs along X, with the left foot leading toward +X.
//! Apply the actor's world transform after skinning.
use bevy_math::{Mat4, Quat, Vec3, vec3};
use foreplay_assets::glb::{
    GlbAnimationTrack, GlbInterpolation, GlbSkin, GlbTrackValues, LoadedGlbAsset,
};
use std::f32::consts::TAU;

#[path = "showcase_stride.rs"]
mod stride;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pose {
    Walk,
    Skate,
    Guard,
    Cast,
}

fn unit(q: Quat) -> Option<Quat> {
    let length = q.length();
    (length.is_finite() && length > 1e-7).then(|| q / length)
}

// The supplied gait clips use linear rotation keys. Root motion belongs to
// the player controller. Preserve bind offsets (including the cm/m scale)
// and sample just the rotations, with a procedural gait for static rigs.
fn rotation(track: &GlbAnimationTrack, t: f32) -> Option<Quat> {
    let GlbTrackValues::Rotations(values) = &track.values else {
        return None;
    };
    let times = &track.timestamps;
    if times.is_empty()
        || values.len() != times.len()
        || track.interpolation == GlbInterpolation::CubicSpline
    {
        return None;
    }
    let i = times.partition_point(|&k| k <= t).saturating_sub(1);
    let a = unit(Quat::from_array(values[i]))?;
    if i + 1 == times.len() || track.interpolation == GlbInterpolation::Step {
        return Some(a);
    }
    let dt = times[i + 1] - times[i];
    if dt <= 0. || !dt.is_finite() {
        return None;
    }
    let b = unit(Quat::from_array(values[i + 1]))?;
    unit(a.slerp(b, ((t - times[i]) / dt).clamp(0., 1.)))
}

fn bone(asset: &LoadedGlbAsset, skin: &GlbSkin, name: &str) -> Option<usize> {
    skin.joints.iter().copied().find(|&i| {
        let Some(raw) = asset.nodes.get(i).and_then(|n| n.name.as_deref()) else {
            return false;
        };
        let label = raw.rsplit(['|', ':']).next().unwrap_or(raw);
        let short = label
            .get(9..)
            .filter(|_| label[..9].eq_ignore_ascii_case("mixamorig"))
            .unwrap_or(label);
        short
            .trim_start_matches(['_', '-'])
            .eq_ignore_ascii_case(name)
    })
}

fn aim(from: Vec3, to: Vec3) -> Quat {
    match (from.try_normalize(), to.try_normalize()) {
        (Some(a), Some(b)) => Quat::from_rotation_arc(a, b),
        _ => Quat::IDENTITY,
    }
}

// Analytic two-link knee. Clamp unreachable ankles to the reach annulus
// rather than stretching bones. The pole resolves the knee's bend plane.
fn leg(thigh: Vec3, shin: Vec3, offset: Vec3, pole: Vec3) -> [Quat; 2] {
    let (a, b) = (thigh.length(), shin.length());
    if a.min(b) < 1e-5 {
        return [Quat::IDENTITY; 2];
    }
    let dir = offset.normalize_or(Vec3::NEG_Y);
    let d = offset.length().clamp((a - b).abs() + 1e-6, a + b - 1e-6);
    let along = (a * a - b * b + d * d) / (2. * d);
    let bend = (pole - dir * dir.dot(pole)).normalize_or(dir.any_orthonormal_vector());
    let knee = dir * along + bend * (a * a - along * along).max(0.).sqrt();
    [aim(thigh, knee), aim(shin, d * dir - knee)]
}

/// Returns joint-world times inverse-bind matrices in skin order. Motion is
/// the normalized locomotion weight, independent of animation phase in seconds.
/// These poses target Y-up, metre-scale bipeds with uniform armature scale.
pub(crate) fn palette(
    asset: &LoadedGlbAsset,
    skin_idx: usize,
    pose: Pose,
    seconds: f32,
    motion: f32,
) -> Vec<Mat4> {
    let Some(skin) = asset.skins.get(skin_idx) else {
        return vec![];
    };
    let find = |name: &str| bone(asset, skin, name);
    let n = asset.nodes.len();
    let invalid = || vec![Mat4::IDENTITY; skin.joints.len()];
    let seconds = if seconds.is_finite() { seconds } else { 0. };
    let motion = if motion.is_finite() {
        motion.clamp(0., 1.)
    } else {
        0.
    };
    // Node indices in these GLBs run from leaves to roots. Iterate parents
    // first regardless of storage order, rejecting cycles or missing parents.
    let mut order = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    let mut bind = vec![Mat4::IDENTITY; n];
    let mut axes = vec![Quat::IDENTITY; n];
    while order.len() < n {
        let before = order.len();
        for (i, node) in asset.nodes.iter().enumerate() {
            if visited[i] {
                continue;
            }
            let (parent, r) = match node.parent {
                Some(j) if visited.get(j) == Some(&true) => (bind[j], axes[j]),
                Some(_) => continue,
                None => (Mat4::IDENTITY, Quat::IDENTITY),
            };
            let Some(q) = unit(Quat::from_array(node.rotation)) else {
                return invalid();
            };
            bind[i] = parent
                * Mat4::from_scale_rotation_translation(
                    node.scale.into(),
                    q,
                    node.translation.into(),
                );
            if !bind[i].is_finite() {
                return invalid();
            }
            axes[i] = (r * q).normalize();
            visited[i] = true;
            order.push(i);
        }
        if before == order.len() {
            return invalid();
        }
    }
    let rest = |i: usize| bind[i].w_axis.truncate();
    let hips = find("Hips");
    let clip = asset.animations.iter().find(|c| {
        pose == Pose::Walk
            && motion > 0.
            && c.duration > 0.
            && c.duration.is_finite()
            && c.name.to_ascii_lowercase().contains("walk")
            && c.tracks.iter().any(|t| {
                t.timestamps.len() > 1
                    && matches!(t.values, GlbTrackValues::Rotations(_))
                    && t.interpolation != GlbInterpolation::CubicSpline
            })
    });
    let mut animated = vec![None; n];
    if let Some(c) = clip {
        let t = seconds.rem_euclid(c.duration);
        for track in &c.tracks {
            if let Some(slot) = animated.get_mut(track.target_node)
                && let Some(q) = rotation(track, t)
            {
                *slot = Some(q);
            }
        }
    }
    // A partial clip with only hips or a spine must not return the arms to
    // the bind T-pose. Fall back to the complete procedural stride.
    let keyed = ["LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg"]
        .iter()
        .all(|name| find(name).is_some_and(|i| animated[i].is_some()));
    let blend = if keyed { motion } else { 0. };
    let gait = if pose == Pose::Walk && !keyed {
        motion
    } else {
        0.
    };
    let breath = (seconds.rem_euclid(3.6) * TAU / 3.6).sin();
    let stride = if pose == Pose::Walk && motion > 0. {
        stride::sample(
            seconds,
            clip.filter(|_| keyed)
                .map_or(stride::PERIOD, |c| c.duration),
        )
    } else {
        stride::Stride::default()
    };
    let swing = stride.feet[0].translation.z / 0.235;
    let flex = (0.5 + 0.5 * (seconds.rem_euclid(1.6) * TAU / 1.6).sin()) * motion;
    let (drop, lean, turn) = match pose {
        Pose::Walk => (
            0.014 + 0.004 * breath - stride.shift.y * gait,
            0.025 + 0.012 * breath + (0.07 + 0.04 * stride.compression) * gait,
            0.03 * breath,
        ),
        Pose::Guard | Pose::Cast => (
            0.085 + 0.012 * breath + 0.02 * flex,
            0.16 + 0.024 * breath,
            -0.28,
        ),
        Pose::Skate => (
            0.125 + 0.075 * flex + 0.009 * breath,
            0.25 + 0.15 * flex,
            0.32,
        ),
    };
    let shift = vec3(0.012 * breath + stride.shift.x * gait, -drop, -drop * 0.45);
    // Absolute changes to bind orientation, inherited by untargeted children.
    let mut controls = vec![None; n];
    let chest = Quat::IDENTITY.slerp(stride.chest, gait)
        * Quat::from_rotation_y(turn)
        * Quat::from_rotation_x(lean);
    for name in ["Spine", "Spine1", "Spine2", "Spine01", "Spine02"] {
        if let Some(i) = find(name) {
            controls[i] = Some(chest);
        }
    }
    if let Some(head) = find("Head") {
        let yaw = if pose == Pose::Skate {
            1.34
        } else {
            0.04 * breath
        };
        controls[head] =
            Some(Quat::from_rotation_y(yaw) * Quat::from_rotation_x(0.045 + 0.015 * breath));
    }
    for (sign, legs, arms) in [
        (
            1.,
            ["LeftUpLeg", "LeftLeg", "LeftFoot"],
            ["LeftArm", "LeftForeArm", "LeftHand"],
        ),
        (
            -1.,
            ["RightUpLeg", "RightLeg", "RightFoot"],
            ["RightArm", "RightForeArm", "RightHand"],
        ),
    ] {
        if let [Some(hip), Some(knee), Some(ankle)] = legs.map(find) {
            let foot = rest(ankle);
            let step = stride.feet[usize::from(sign < 0.)];
            let (target, yaw) = match pose {
                Pose::Walk => (foot + step.translation * gait, 0.),
                Pose::Guard | Pose::Cast => (vec3(sign * 0.20, foot.y, 0.155 * sign - 0.04), -0.15),
                Pose::Skate => (
                    vec3(sign * 0.235, foot.y, -0.04),
                    if sign > 0. { 0.18 } else { 0.24 },
                ),
            };
            let [upper, lower] = leg(
                rest(knee) - rest(hip),
                foot - rest(knee),
                target - rest(hip) - shift,
                vec3(sign * 0.32, 0., 1.),
            );
            controls[hip] = Some(upper);
            controls[knee] = Some(lower);
            controls[ankle] =
                Some(Quat::from_rotation_y(yaw) * Quat::IDENTITY.slerp(step.rotation, gait));
        }
        if let [Some(arm), Some(elbow), Some(hand)] = arms.map(find) {
            let (upper, lower) = match pose {
                Pose::Walk => (
                    vec3(sign * 0.23, -1., -0.09 - 0.55 * sign * swing * gait),
                    vec3(
                        sign * 0.13,
                        -1.,
                        0.22 + 0.06 * breath - 0.54 * sign * swing * gait,
                    ),
                ),
                Pose::Cast => (
                    vec3(sign * 0.26, -0.22 + 0.24 * sign, 0.88),
                    vec3(-sign * 0.3, 0.48 + 0.11 * breath - 0.21 * sign, 1.0),
                ),
                Pose::Guard => (
                    vec3(sign * 0.32, -0.82, 0.58 + 0.18 * sign),
                    vec3(-sign * 0.42, 0.89 + 0.12 * breath, 0.46 + 0.12 * sign),
                ),
                Pose::Skate => (
                    vec3(
                        sign * (0.65 + 0.22 * motion),
                        -0.85 + 0.18 * sign * breath,
                        -0.18 * sign,
                    ),
                    vec3(sign * 0.57, -0.63 + 0.18 * flex, 0.41),
                ),
            };
            let shoulder = aim(rest(elbow) - rest(arm), upper);
            controls[arm] = Some(shoulder);
            controls[elbow] = Some(aim(shoulder * (rest(hand) - rest(elbow)), lower) * shoulder);
        }
    }

    let mut procedural = vec![Quat::IDENTITY; n];
    let mut walking = vec![Quat::IDENTITY; n];
    let mut delta = vec![Quat::IDENTITY; n];
    let mut pos = vec![Vec3::ZERO; n];
    // A supplied walk clip retains its limb rotations. Add a small weight
    // shift at the hips and contact response above the first spine joint.
    let upper = find("Spine").or_else(|| find("Spine1"));
    let accent = Quat::IDENTITY.slerp(stride.chest, 0.22)
        * Quat::from_rotation_x(stride.compression * 0.025);
    for &i in &order {
        let parent = asset.nodes[i].parent;
        procedural[i] =
            controls[i].unwrap_or_else(|| parent.map_or(Quat::IDENTITY, |p| procedural[p]));
        let inherited = parent.map_or(Quat::IDENTITY, |p| walking[p]);
        walking[i] = if let Some(q) = animated[i] {
            (inherited * parent.map_or(Quat::IDENTITY, |p| axes[p]) * q * axes[i].inverse())
                .normalize()
        } else {
            inherited
        };
        if Some(i) == upper && keyed {
            walking[i] = (accent * walking[i]).normalize();
        }
        delta[i] = procedural[i].slerp(walking[i], blend);
        pos[i] = parent.map_or_else(|| rest(i), |p| pos[p] + delta[p] * (rest(i) - rest(p)));
        if Some(i) == hips {
            pos[i] += shift * (1. - blend);
            pos[i].x += stride.shift.x * (blend * 0.35);
        }
    }
    // Estimate the supporting sole under the heel and forefoot. Source root
    // translation is discarded, so reconstruct bob from the planted foot.
    let mut floor = f32::INFINITY;
    if blend > 0. {
        for foot in ["LeftFoot", "RightFoot"] {
            if let Some(i) = find(foot) {
                for z in [-0.055, 0.107] {
                    floor = floor.min((pos[i] + delta[i] * vec3(0., -rest(i).y, z)).y);
                }
            }
        }
    }
    let correct = if floor.is_finite() { floor } else { 0. };
    skin.joints
        .iter()
        .enumerate()
        .map(|(j, &i)| {
            if i >= n {
                return Mat4::IDENTITY;
            }
            let inverse = skin
                .inverse_bind_matrices
                .get(j)
                .map_or(Mat4::IDENTITY, Mat4::from_cols_array_2d);
            let m = Mat4::from_rotation_translation(
                delta[i],
                pos[i] - Vec3::Y * correct - delta[i] * rest(i),
            ) * bind[i]
                * inverse;
            if m.is_finite() { m } else { Mat4::IDENTITY }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_assets::glb::{GlbAnimationProperty, load_glb_or_gltf_bytes};

    #[test]
    fn rotation_samples_midpoints_steps_and_endpoints() {
        let mut track = GlbAnimationTrack {
            target_node: 3,
            property: GlbAnimationProperty::Rotation,
            interpolation: GlbInterpolation::Linear,
            timestamps: vec![0.25, 0.75],
            values: GlbTrackValues::Rotations(vec![
                Quat::IDENTITY.to_array(),
                Quat::from_rotation_y(1.).to_array(),
            ]),
        };
        for (t, angle) in [(0., 0.), (0.25, 0.), (0.5, 0.5), (0.75, 1.), (2., 1.)] {
            assert!(
                rotation(&track, t)
                    .unwrap()
                    .abs_diff_eq(Quat::from_rotation_y(angle), 1e-5)
            );
        }
        track.interpolation = GlbInterpolation::Step;
        assert_eq!(rotation(&track, 0.5), Some(Quat::IDENTITY));
        track.values = GlbTrackValues::Rotations(vec![[0.; 4]; 2]);
        assert_eq!(rotation(&track, 0.5), None);
    }

    #[test]
    fn pinned_ankle_and_unreachable_targets() {
        let a = Vec3::NEG_Y * 0.4;
        let b = Vec3::NEG_Y * 0.35;
        for target in [vec3(0.13, -0.61, 0.12), Vec3::ZERO, Vec3::Z * 100.] {
            let [u, v] = leg(a, b, target, Vec3::Z);
            assert!(u.is_normalized() && v.is_normalized());
            let foot = u * a + v * b;
            if target.y < 0. {
                assert!(foot.distance(target) < 1e-5);
                assert!((u * a).z > target.z);
            } else {
                assert!((0.049..=0.751).contains(&foot.length()));
            }
        }
        assert_eq!(leg(a, Vec3::ZERO, b, Vec3::Z), [Quat::IDENTITY; 2]);
    }

    // Optional local acceptance test. Paths are provided by the asset owner.
    #[test]
    #[ignore = "set FOREPLAY_POSE_GLBS to a platform-separated list of humanoid GLBs"]
    fn local_character_skinning() {
        let files = std::env::var_os("FOREPLAY_POSE_GLBS").unwrap();
        for file in std::env::split_paths(&files) {
            let asset = load_glb_or_gltf_bytes(&std::fs::read(file).unwrap()).unwrap();
            let skin = &asset.skins[0];
            let worlds = asset.compute_node_world_matrices();
            let joint = |matrices: &[Mat4], name: &str| {
                let node = bone(&asset, skin, name).unwrap();
                let slot = skin.joints.iter().position(|&i| i == node).unwrap();
                matrices[slot].transform_point3(worlds[node].w_axis.truncate().to_array().into())
            };
            assert!(palette(&asset, usize::MAX, Pose::Walk, 0., 1.).is_empty());
            let idle = palette(&asset, 0, Pose::Walk, 0., 0.);
            assert_eq!(
                idle,
                palette(&asset, 0, Pose::Walk, f32::NAN, f32::INFINITY)
            );
            let guard = palette(&asset, 0, Pose::Guard, 0., 0.);
            let cast = palette(&asset, 0, Pose::Cast, 0., 0.);
            for hand in ["LeftHand", "RightHand"] {
                assert!(joint(&idle, hand).y + 0.22 < joint(&guard, hand).y);
                assert!(joint(&guard, hand).z + 0.10 < joint(&cast, hand).z);
            }
            let start = palette(&asset, 0, Pose::Skate, 0., 1.);
            let squat = palette(&asset, 0, Pose::Skate, 0.4, 1.);
            assert!(joint(&squat, "Hips").y < joint(&start, "Hips").y - 0.03);
            let stride = |t| palette(&asset, 0, Pose::Walk, t, 1.);
            let period = asset
                .animations
                .iter()
                .find(|c| c.name.eq_ignore_ascii_case("Walking"))
                .map_or(1.08, |c| c.duration);
            let forward = joint(&stride(period * 0.25), "LeftFoot");
            let backward = joint(&stride(period * 0.75), "LeftFoot");
            assert!(forward.z > backward.z + 0.35);
            assert!(forward.distance(joint(&stride(-period * 0.75), "LeftFoot")) < 1e-5);
            let mut max_error = 0f32;
            for i in 0..=31 {
                let t = i as f32 / 30.;
                let skate = palette(&asset, 0, Pose::Skate, t, 1.);
                for (foot, x) in [("LeftFoot", 0.235), ("RightFoot", -0.235)] {
                    let p = joint(&skate, foot);
                    assert!(p.distance(joint(&start, foot)) < 1e-5);
                    assert!((p.x - x).abs() < 1e-5 && (p.z + 0.04).abs() < 1e-5);
                }
                assert!(
                    (joint(&skate, "headfront") - joint(&skate, "Head"))
                        .normalize()
                        .x
                        > 0.9
                );
                let walk = palette(&asset, 0, Pose::Walk, t, 1.);
                assert_eq!(walk.len(), skin.joints.len());
                assert!(walk.iter().all(|m| m.is_finite()));
                assert!((joint(&walk, "Hips").z - joint(&idle, "Hips").z).abs() < 0.05);
                let mut floor = f32::INFINITY;
                for p in asset.meshes.iter().flat_map(|m| &m.primitives) {
                    for ((point, joints), weights) in
                        p.positions.iter().zip(&p.joints_0).zip(&p.weights_0)
                    {
                        let y: f32 = (0..4)
                            .map(|k| {
                                walk[joints[k] as usize].transform_point3((*point).into()).y
                                    * weights[k]
                            })
                            .sum();
                        floor = floor.min(y);
                    }
                }
                max_error = max_error.max(floor.abs());
            }
            eprintln!(
                "{} joints, peak walking sole error {:.2} mm",
                skin.joints.len(),
                max_error * 1000.
            );
            assert!(max_error < 0.01);
            let mut broken = asset;
            broken.nodes[0].parent = Some(0);
            assert!(
                palette(&broken, 0, Pose::Walk, 0., 1.)
                    .iter()
                    .all(|m| *m == Mat4::IDENTITY)
            );
        }
    }
}
