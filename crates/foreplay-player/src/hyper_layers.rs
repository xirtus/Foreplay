// SPDX-License-Identifier: MPL-2.0
//! Mirrors UAnimMontage::SlotAnimTracks and a single branch mask rooted
//! at spine_01. Simulation owns the 120 Hz clocks, including skipped frames.
//! A sparse clip is sampled into its retained scratch buffer. The layer never
//! modifies the base pose used for gait crossfades or the controller transform.
use super::*;
use foreplay_player::hyper_play::ActionView;

struct Slot {
    clip: MountedMotion,
    rate: f64,
}
impl Slot {
    fn load(
        mount: &Path,
        source: &Path,
        model: &MountedMotion,
        row: &serde_json::Value,
        work: bool,
    ) -> Result<Self, String> {
        let rate = row["rate"].as_f64().ok_or("montage rate")?;
        if !(0.1..=4.).contains(&rate)
            || row["loop"].as_bool() != Some(work)
            || row["slot"].as_str() != Some(if work { "DefaultSlot" } else { "UpperBody" })
        {
            return Err("unsupported action slot".into());
        }
        let clip = mounted_pose(mount, source, row, work)?;
        if clip.parents != model.parents
            || clip.joint_names != model.joint_names
            || !(0.1..=30.).contains(&clip.duration)
        {
            return Err("incompatible action pose".into());
        }
        Ok(Self { clip, rate })
    }
}

pub(super) struct Layers {
    pub(super) gaits: Option<gaits::Gaits>,
    pub(super) action: ActionView,
    pickup: Slot,
    mirror: Slot,
    use_object: Slot,
    sick: Slot,
    hungry: Slot,
    fire: Slot,
    drunk: Slot,
    hand: Option<(u8, Vec3, bool)>,
    work: Slot,
    spine: usize,
    ancestors: Vec<usize>,
    upper: Vec<bool>,
    result: Vec<JointTrs>,
}

impl Layers {
    pub(super) fn load(
        mount: &Path,
        source: &Path,
        model: &MountedMotion,
        secondary: bool,
    ) -> Result<Option<Self>, String> {
        const FILE: &str = "action-layers.json";
        if !mount.join(FILE).try_exists().map_err(|e| e.to_string())? {
            return Ok(None);
        }
        let index: serde_json::Value =
            serde_json::from_slice(&read(mount, FILE)?).map_err(|e| e.to_string())?;
        let load =
            |key: &str| Slot::load(mount, source, model, &index["clips"][key], key == "work");
        let spine = model
            .joint_names
            .iter()
            .position(|name| name.eq_ignore_ascii_case("spine_01"))
            .ok_or("upper body branch")?;
        let mut upper = vec![false; model.parents.len()];
        for (i, &parent) in model.parents.iter().enumerate() {
            upper[i] = i == spine || (parent >= 0 && upper[parent as usize]);
        }
        let mut ancestors = Vec::new();
        let mut p = model.parents[spine];
        while p >= 0 {
            ancestors.push(p as usize);
            p = model.parents[p as usize];
        }
        Ok(Some(Self {
            gaits: gaits::Gaits::load(mount, source, model, &index, secondary)?,
            action: ActionView::default(),
            pickup: load("pickup")?,
            mirror: load("mirror")?,
            use_object: load("use")?,
            sick: load("sick")?,
            hungry: load("hungry")?,
            fire: load("fire")?,
            drunk: load("drunk")?,
            hand: None,
            work: load("work")?,
            spine,
            ancestors,
            upper,
            result: model.rest.joints.clone(),
        }))
    }

    /// Overlay only descendants of spine_01. Keep foot support and any
    /// root travel on the controller while walking through a cue pad.
    pub(super) fn cue<'a>(
        &'a mut self,
        base: &'a [JointTrs],
        clip: &mut MountedMotion,
        age: f64,
    ) -> Result<&'a [JointTrs], String> {
        let weight = (age / 0.12).min((clip.duration - age) / 0.20).clamp(0., 1.) as f32;
        if weight <= 0. {
            return Ok(base);
        }
        let pose = clip.sample_local(age, false).map_err(|e| e.to_string())?;
        if pose.joints.len() != base.len() {
            return Err("Incompatible gesture pose".into());
        }
        for (i, j) in self.result.iter_mut().enumerate() {
            *j = if self.upper[i] {
                blend(base[i], pose.joints[i], weight)
            } else {
                base[i]
            };
        }
        Ok(&self.result)
    }

    /// Select a single slot by priority. Actor forward is local +X after
    /// conversion from the UE mannequin, so lateral right is local +Z.
    pub(super) fn sample<'a>(
        &'a mut self,
        base: &'a [JointTrs],
        actor: Mat4,
        speed: f32,
        low: bool,
    ) -> Result<&'a [JointTrs], String> {
        // Once a reach has started, rotation or passing the object's centre
        // must not switch hands halfway through the authored animation.
        let previous = self.hand.take();
        let (slot, elapsed, remaining, full) =
            if let Some((age, target, paired)) = self.action.reach {
                let right = match previous {
                    Some((prior, point, right)) if prior <= age && target == point => right,
                    _ => {
                        actor
                            .z_axis
                            .truncate()
                            .dot(target - actor.w_axis.truncate())
                            >= 0.
                    }
                };
                self.hand = Some((age, target, right));
                let slot = if !paired {
                    &mut self.use_object
                } else if right {
                    &mut self.pickup
                } else {
                    &mut self.mirror
                };
                (slot, f64::from(age) / 120., None, false)
            } else if let Some((ticks, left)) = self.action.work {
                // Reuse the mounted looping manual-work gesture. The original
                // DefaultSlot affects the whole body. Keep gait under it while moving.
                (
                    &mut self.work,
                    f64::from(ticks) / 120.,
                    Some(f64::from(left) / 120.),
                    !low,
                )
            } else {
                // All status montages are single-play. Newer effects can
                // interrupt older ones. Equal onset follows this fixed order.
                let mut selected = None;
                for (age, slot) in [
                    (self.action.fire, &mut self.fire),
                    (self.action.sick, &mut self.sick),
                    (self.action.drunk, &mut self.drunk),
                    (self.action.hungry, &mut self.hungry),
                ] {
                    if let Some(age) = age {
                        let time = age as f64 / 120.;
                        if time * slot.rate < slot.clip.duration
                            && selected.as_ref().is_none_or(|(t, _)| time < *t)
                        {
                            selected = Some((time, slot));
                        }
                    }
                }
                let Some((time, slot)) = selected else {
                    return Ok(base);
                };
                (slot, time, None, false)
            };
        let time = elapsed * slot.rate;
        let left = remaining.unwrap_or((slot.clip.duration - time) / slot.rate);
        // Local envelopes: the serialized linear blend curves have no explicit
        // length. Preserve at least one fully weighted sample on short pickups.
        let weight = (elapsed / 0.065).min(left / 0.105).clamp(0., 1.) as f32;
        if weight <= 0. {
            return Ok(base);
        }
        let spine = self.spine;
        let pose = &slot
            .clip
            .sample_local(time, true)
            .map_err(|e| e.to_string())?
            .joints;
        let lower = if full {
            weight * (1. - speed / 0.4).clamp(0., 1.)
        } else {
            0.
        };
        // Preserve the montage's mesh-space spine rotation while the pelvis
        // follows a moving, crouched or turning base. Descendants blend locally.
        let mut pose_parent = Quat::IDENTITY;
        let mut blended_parent = Quat::IDENTITY;
        let mut base_parent = Quat::IDENTITY;
        for &i in &self.ancestors {
            base_parent = base[i].rotation * base_parent;
            pose_parent = pose[i].rotation * pose_parent;
            blended_parent = blend(base[i], pose[i], lower).rotation * blended_parent;
        }
        let root = blended_parent.inverse()
            * (base_parent * base[spine].rotation)
                .slerp(pose_parent * pose[spine].rotation, weight);
        for (i, j) in self.result.iter_mut().enumerate() {
            *j = blend(base[i], pose[i], if self.upper[i] { weight } else { lower });
        }
        self.result[spine].rotation = root.normalize();
        Ok(&self.result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires mounted action montages, native motion bank and FOREPLAY_HYPER_ROOT"]
    fn mounted_layers_match_native_and_preserve_walking_legs() -> Result<(), String> {
        let mount = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite/motion")
            .canonicalize()
            .map_err(|e| e.to_string())?;
        let source =
            std::path::PathBuf::from(std::env::var_os("FOREPLAY_HYPER_ROOT").ok_or("set source")?);
        let native = mount.join("native");
        for body in ["outfit0", "outfit1"] {
            let data = read(&mount, &format!("{body}.fpa"))?;
            let mut bytes = Bytes(&data);
            assert!(matches!(bytes.take(8)?, b"FPSKIN01" | b"FPSKIN02"));
            let count = bytes.u()? as usize;
            bytes.take(12)?;
            let mut rig = Rig::load(&mount, &source, &mut bytes, count, body)?;
            let model = &rig.clips[0];
            let mut raw =
                Layers::load(&mount, &source, model, body == "outfit1")?.ok_or("source layers")?;
            let mut cooked =
                Layers::load(&mount, &native, model, body == "outfit1")?.ok_or("native layers")?;
            let find = |n: &str| {
                model
                    .joint_names
                    .iter()
                    .position(|s| s.eq_ignore_ascii_case(n))
                    .unwrap()
            };
            let legs = ["pelvis", "foot_l", "foot_r", "calf_l", "calf_r"].map(find);
            let hands = ["hand_l", "hand_r"].map(find);
            let mut out = [0.; MAX * 16];
            let model = Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2);
            rig.animate(1.5, 1., model, &mut out)?;
            let world = rig.world.clone();
            let mut reaches = Vec::new();
            for action in [
                ActionView {
                    reach: Some((30, Vec3::X, true)),
                    ..Default::default()
                },
                ActionView {
                    reach: Some((30, -Vec3::X, true)),
                    ..Default::default()
                },
                ActionView {
                    reach: Some((30, Vec3::X, false)),
                    ..Default::default()
                },
                ActionView {
                    work: Some((50, 550)),
                    ..Default::default()
                },
                ActionView {
                    sick: Some(180),
                    ..Default::default()
                },
                ActionView {
                    drunk: Some(120),
                    ..Default::default()
                },
                ActionView {
                    hungry: Some(120),
                    ..Default::default()
                },
                ActionView {
                    fire: Some(120),
                    ..Default::default()
                },
            ] {
                raw.action = action;
                cooked.action = action;
                rig.layers = Some(raw);
                rig.last = None;
                rig.animate(1.5, 1., model, &mut out)?;
                let actual = out;
                raw = rig.layers.take().unwrap();
                rig.layers = Some(cooked);
                rig.last = None;
                rig.animate(1.5, 1., model, &mut out)?;
                cooked = rig.layers.take().unwrap();
                assert_eq!(actual, out);
                assert!(out.iter().all(|v| v.is_finite()));
                for i in legs {
                    assert_eq!(rig.world[i], world[i]);
                }
                let diff = hands.map(|i| (rig.world[i].w_axis - world[i].w_axis).length());
                eprintln!("{body} hand displacements {diff:?}");
                assert!(diff[0].max(diff[1]) > 0.03);
                // The opposite arm may travel farther out of its walk swing.
                // Compare the actual final extension along actor forward.
                reaches.push(hands.map(|i| -rig.world[i].w_axis.z));
            }
            assert!(reaches[0][1] - reaches[0][0] > 0.23);
            assert!(reaches[1][0] - reaches[1][1] > 0.23);
            assert!((reaches[1][0] - reaches[0][1]).abs() < 0.002);
            cooked.action = Default::default();
            rig.layers = Some(cooked);
            rig.last = None;
            rig.animate(1.5, 1., model, &mut out)?;
            assert_eq!(world, rig.world);
        }
        Ok(())
    }
}
