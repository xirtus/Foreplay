// SPDX-License-Identifier: MPL-2.0
//! Compile retained editor channels into an allocation-free playback pose.
//! Index schema from scripts/ue_motion_mount.py. Mirrors FRotator::Quaternion
//! (UnrealMath.cpp), FMovieSceneFloatChannel (MovieSceneFloatChannel.h).
//! Assumes local FK transform controls with linear scalar keys. Samples use
//! shortest-arc interpolation between converted quaternion keys. No evaluation
//! of Control Rig code, additive layers, retargeting or virtual bone constraints.

use crate::locomotion_crafter::{HumanoidPoseTrs, JointTrs};
use crate::sparse_motion::{Key, MotionError, Rate, SparseClip, Track};
use bevy_math::{Mat4, Quat, Vec3};

#[derive(Debug, thiserror::Error)]
pub enum MountError {
    #[error("animation index does not match source package")]
    Source,
    #[error("bad animation index or reference skeleton")]
    Index,
    #[error("unsupported or inconsistent linear editor curve")]
    Channel,
    #[error(transparent)]
    Motion(#[from] MotionError),
}

type Result<T> = std::result::Result<T, MountError>;

#[derive(Debug)]
pub struct MountedMotion {
    pub joint_names: Vec<String>,
    /// Topologically sorted. The root uses -1.
    pub parents: Vec<i32>,
    /// Converted local-space reference transforms, in meters.
    pub rest: HumanoidPoseTrs,
    pub duration: f64,
    pub clip: SparseClip,
    pose: HumanoidPoseTrs,
}

struct Input<'a>(&'a [u8]);
impl<'a> Input<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (part, rest) = self.0.split_at_checked(n).ok_or(MountError::Index)?;
        self.0 = rest;
        Ok(part)
    }
    fn u(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u()?))
    }
    fn vec(&mut self) -> Result<Vec3> {
        Ok(Vec3::new(self.f()?, self.f()?, self.f()?))
    }
}

// Accidental source mismatch check. The local indexer verifies the full SHA-256.
fn crc32(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut x = i as u32;
            let mut b = 0;
            while b < 8 {
                x = (x >> 1) ^ if x & 1 == 1 { 0xedb88320 } else { 0 };
                b += 1;
            }
            t[i] = x;
            i += 1;
        }
        t
    };
    !bytes
        .iter()
        .fold(!0_u32, |a, &b| (a >> 8) ^ TABLE[((a as u8) ^ b) as usize])
}

struct Channel<'a> {
    times: &'a [u8],
    values: &'a [u8],
    default: f32,
    rate: Rate,
}
impl<'a> Channel<'a> {
    fn read(bytes: &'a [u8], offset: u32) -> Result<Self> {
        let mut c = Input(bytes.get(offset as usize..).ok_or(MountError::Channel)?);
        c.take(2)?;
        if c.u()? != 4 {
            return Err(MountError::Channel);
        }
        let n = c.u()? as usize;
        if n > 1_000_000 {
            return Err(MountError::Channel);
        }
        let times = c.take(n * 4)?;
        if c.u()? != 28 || c.u()? as usize != n {
            return Err(MountError::Channel);
        }
        let values = c.take(n * 28)?;
        let default = c.f()?;
        let has = c.u()?;
        let rate = Rate::new(c.u()?, c.u()?)?;
        if has > 1
            || c.u()? > 1
            || (n == 0 && (has == 0 || !default.is_finite()))
            || values
                .chunks_exact(28)
                .any(|row| row[20] != 0 || row[24] != 0)
        {
            return Err(MountError::Channel);
        }
        Ok(Self {
            times,
            values,
            default,
            rate,
        })
    }
    fn value(&self, i: usize) -> f32 {
        if self.times.is_empty() {
            self.default
        } else {
            f32::from_le_bytes(self.values[28 * i..28 * i + 4].try_into().unwrap())
        }
    }
}

// P(x,y,z) = (y,z,-x). Quaternions transform as axial vectors under this
// reflection. UE roll and pitch have negative signs relative to axis rotations.
fn xyz(v: Vec3) -> Vec3 {
    Vec3::new(v.y, v.z, -v.x)
}
fn rotation(q: Quat) -> Quat {
    Quat::from_xyzw(-q.y, -q.z, q.x, q.w)
}
fn angles(v: Vec3) -> Quat {
    // Expand Rz * Ry * Rx in a fixed order. The CLI and game can activate
    // different glam features (system math, libm, SIMD). An ulp in a source
    // key can affect a whole skinned triangle. Freeze the conversion here,
    // once per imported key, with no extra work in the playback sampler.
    let (sx, cx) = libm::sincosf(-v.x.to_radians() * 0.5);
    let (sy, cy) = libm::sincosf(-v.y.to_radians() * 0.5);
    let (sz, cz) = libm::sincosf(v.z.to_radians() * 0.5);
    rotation(Quat::from_xyzw(
        (cz * cy) * sx - (sz * sy) * cx,
        (cz * sy) * cx + (sz * cy) * sx,
        (sz * cy) * cx - (cz * sy) * sx,
        (cz * cy) * cx + (sz * sy) * sx,
    ))
}
fn scale(v: Vec3) -> Vec3 {
    Vec3::new(v.y, v.z, v.x)
}
fn matrix(t: &JointTrs) -> Mat4 {
    Mat4::from_scale_rotation_translation(t.scale, t.rotation, t.translation)
}

mod cooked;
struct Imported {
    rest: HumanoidPoseTrs,
    duration: f64,
    tracks: Vec<Track>,
    parents: Vec<i32>,
    joint_names: Vec<String>,
}
impl Imported {
    fn finish(self, looping: bool) -> Result<MountedMotion> {
        let Self {
            duration,
            parents,
            joint_names,
            rest,
            tracks,
        } = self;
        let clip = SparseClip::new(&rest, duration, looping, tracks, vec![])?;
        Ok(MountedMotion {
            duration,
            parents,
            joint_names,
            pose: rest.clone(),
            rest,
            clip,
        })
    }
}
impl MountedMotion {
    /// Load one index plus its original editor package. No paths are opened.
    /// Channels within each TRS triplet must share a time grid or be constant.
    pub fn load(index: &[u8], source_uasset: &[u8], looping: bool) -> Result<Self> {
        Self::read_channels(index, source_uasset)?.finish(looping)
    }
    fn read_channels(index: &[u8], source_uasset: &[u8]) -> Result<Imported> {
        let mut r = Input(index);
        let raw = match r.take(8)? {
            b"FPMOUNT1" => false,
            b"FPMOUNT2" => true,
            _ => return Err(MountError::Index),
        };
        if r.u()? as usize != source_uasset.len() || r.u()? != crc32(source_uasset) {
            return Err(MountError::Source);
        }
        let n = r.u()? as usize;
        let origin_duration = f64::from_le_bytes(r.take(8)?.try_into().unwrap());
        let mut duration = origin_duration;
        if !(1..=4096).contains(&n) || !(0.0..=36000.).contains(&duration) {
            return Err(MountError::Index);
        }
        let mut parents = Vec::with_capacity(n);
        let mut joint_names = Vec::with_capacity(n);
        let mut bind = Vec::with_capacity(n);
        let mut tracks = Vec::with_capacity(n * 3);
        let mut total = 0;
        for i in 0..n {
            let parent = r.u()? as i32;
            if parent < if i == 0 { -1 } else { 0 } || parent >= i as i32 {
                return Err(MountError::Index);
            }
            parents.push(parent);
            let q = Quat::from_xyzw(r.f()?, r.f()?, r.f()?, r.f()?);
            if !q.is_normalized() {
                return Err(MountError::Index);
            }
            bind.push(JointTrs {
                rotation: rotation(q),
                translation: xyz(r.vec()?) * 0.01,
                scale: scale(r.vec()?),
            });
            let mut offsets = [0; 9];
            for v in &mut offsets {
                *v = r.u()?;
            }
            let len = u16::from_le_bytes(r.take(2)?.try_into().unwrap()) as usize;
            let name = std::str::from_utf8(r.take(len)?).map_err(|_| MountError::Index)?;
            if name.is_empty() {
                return Err(MountError::Index);
            }
            joint_names.push(name.to_owned());
            if offsets == [0; 9] {
                continue;
            }
            if raw {
                // UE5.0 UAnimDataModel::BoneAnimationTracks stores uniform
                // FRawAnimSequenceTrack arrays with quaternion rotations.
                let rate = Rate::new(offsets[6], offsets[7])?;
                for (k, pair) in offsets[..6].chunks_exact(2).enumerate() {
                    let (start, n) = (pair[0] as usize, pair[1]);
                    if n == 0 {
                        continue;
                    }
                    total += n as usize;
                    let end = rate.seconds(n - 1);
                    if total > 2_000_000 || end > origin_duration + 0.001 {
                        return Err(MountError::Channel);
                    }
                    duration = duration.max(end);
                    let mut keys = Input(source_uasset.get(start..).ok_or(MountError::Channel)?);
                    if k == 1 {
                        let mut values = Vec::with_capacity(n as usize);
                        for j in 0..n {
                            let q = Quat::from_xyzw(keys.f()?, keys.f()?, keys.f()?, keys.f()?);
                            values.push(Key::linear(j, rotation(q)));
                        }
                        tracks.push(Track::Rotation(i, rate, values));
                    } else {
                        let mut values = Vec::with_capacity(n as usize);
                        for j in 0..n {
                            let v = keys.vec()?;
                            values.push(Key::linear(
                                j,
                                if k == 0 { xyz(v) * 0.01 } else { scale(v) },
                            ));
                        }
                        tracks.push(if k == 0 {
                            Track::Translation(i, rate, values)
                        } else {
                            Track::Scale(i, rate, values)
                        });
                    }
                }
                continue;
            }
            for (k, triplet) in offsets.chunks_exact(3).enumerate() {
                let read = |j: usize| Channel::read(source_uasset, triplet[j]);
                let axes = [read(0)?, read(1)?, read(2)?];
                let basis = axes
                    .iter()
                    .find(|c| !c.times.is_empty())
                    .unwrap_or(&axes[0]);
                if axes.iter().any(|a| {
                    !a.times.is_empty() && (a.times != basis.times || a.rate != basis.rate)
                }) {
                    return Err(MountError::Channel);
                }
                let count = (basis.times.len() / 4).max(1);
                total += count;
                if total > 2_000_000 {
                    return Err(MountError::Channel);
                }
                let rate = basis.rate;
                let ticks = |j: usize| {
                    if basis.times.is_empty() {
                        0
                    } else {
                        u32::from_le_bytes(basis.times[j * 4..j * 4 + 4].try_into().unwrap())
                    }
                };
                let end = rate.seconds(ticks(count - 1));
                if end > origin_duration + 0.001 {
                    return Err(MountError::Channel);
                }
                duration = duration.max(end);
                let value = |j| Vec3::new(axes[0].value(j), axes[1].value(j), axes[2].value(j));
                tracks.push(match k {
                    0 => Track::Translation(
                        i,
                        rate,
                        (0..count)
                            .map(|j| Key::linear(ticks(j), xyz(value(j)) * 0.01))
                            .collect(),
                    ),
                    1 => Track::Rotation(
                        i,
                        rate,
                        (0..count)
                            .map(|j| Key::linear(ticks(j), angles(value(j))))
                            .collect(),
                    ),
                    _ => Track::Scale(
                        i,
                        rate,
                        (0..count)
                            .map(|j| Key::linear(ticks(j), scale(value(j))))
                            .collect(),
                    ),
                });
            }
        }
        if !r.0.is_empty() {
            return Err(MountError::Index);
        }
        let rest = HumanoidPoseTrs::new(bind);
        Ok(Imported {
            rest,
            duration,
            tracks,
            parents,
            joint_names,
        })
    }

    /// Borrow the reusable local pose until the next sample.
    pub fn sample_local(
        &mut self,
        seconds: f64,
        remove_root_motion: bool,
    ) -> Result<&HumanoidPoseTrs> {
        self.clip.sample_into(seconds, &mut self.pose)?;
        if remove_root_motion {
            self.pose.joints[0] = *self.rest.joints.first().ok_or(MountError::Index)?;
        }
        Ok(&self.pose)
    }

    /// Component-space transforms before inverse bind and actor transform.
    pub fn sample_world(
        &mut self,
        seconds: f64,
        remove_root_motion: bool,
        out: &mut [Mat4],
    ) -> Result<()> {
        if out.len() != self.parents.len() || out.len() != self.pose.joints.len() {
            return Err(MountError::Index);
        }
        self.sample_local(seconds, remove_root_motion)?;
        for (i, t) in self.pose.joints.iter().enumerate() {
            let local = matrix(t);
            out[i] = if i == 0 {
                local
            } else {
                *out[..i]
                    .get(self.parents[i] as usize)
                    .ok_or(MountError::Index)?
                    * local
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push(b: &mut Vec<u8>, v: u32) {
        b.extend(v.to_le_bytes())
    }
    #[test]
    fn angle_conversion_is_independent_of_cargo_feature_unification() {
        // This multi-turn key rounds differently under system sincosf on
        // arm64. Preserve the exact axis signs and the conversion to Y-up.
        let key = Vec3::from_array([0x428f3852, 0x42dc0000, 0x463cb980].map(f32::from_bits));
        assert_eq!(
            angles(key).to_array().map(f32::to_bits),
            [0xbe669698, 0x3f092540, 0xbf359aff, 0xbecc30a3]
        );
        for dir in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(1., -0.3, 0.9)] {
            for d in [-180., -44., 15., 90., 510.] {
                let v = dir * d;
                let composed = rotation(
                    Quat::from_rotation_z(v.z.to_radians())
                        * Quat::from_rotation_y(-v.y.to_radians())
                        * Quat::from_rotation_x(-v.x.to_radians()),
                );
                assert!(angles(v).abs_diff_eq(composed, 2e-6));
            }
        }
    }

    fn sample_pair() -> (Vec<u8>, Vec<u8>) {
        let mut asset = vec![0];
        let mut offsets = [0u32; 9];
        for (i, off) in offsets.iter_mut().enumerate() {
            *off = asset.len() as u32;
            asset.extend([0u8; 2]);
            let n = if i == 0 || i == 5 { 2 } else { 0 };
            push(&mut asset, 4);
            push(&mut asset, n);
            if n != 0 {
                push(&mut asset, 0);
                push(&mut asset, 30);
            }
            push(&mut asset, 28);
            push(&mut asset, n);
            if n != 0 {
                asset.extend([0u8; 28]);
                push(&mut asset, if i == 0 { 100f32 } else { 90f32 }.to_bits());
                asset.extend([0u8; 24]);
            }
            push(&mut asset, if i < 6 { 0 } else { 1f32.to_bits() });
            for word in [u32::from(n == 0), 30, 1, 0] {
                push(&mut asset, word);
            }
        }
        let mut index = b"FPMOUNT1".to_vec();
        push(&mut index, asset.len() as u32);
        push(&mut index, crc32(&asset));
        push(&mut index, 2);
        index.extend(1f64.to_le_bytes());
        for i in 0..2 {
            push(&mut index, if i == 0 { u32::MAX } else { 0 });
            for v in [0f32, 0., 0., 1., 100. * i as f32, 0., 0., 1., 1., 1.] {
                push(&mut index, v.to_bits())
            }
            for off in offsets {
                push(&mut index, if i == 0 { off } else { 0 })
            }
            index.extend([1, 0, b'A' + i]);
        }
        (index, asset)
    }

    #[test]
    fn two_bone_mount_converts_axes_and_locks_motion() {
        let (index, source) = sample_pair();
        let mut m = MountedMotion::load(&index, &source, false).unwrap();
        let mut w = [Mat4::ZERO; 2];
        m.sample_world(1., false, &mut w).unwrap();
        assert!(
            w[1].transform_point3(Vec3::ZERO)
                .distance(Vec3::new(1., 0., -1.))
                < 1e-5
        );
        m.sample_world(0.5, false, &mut w).unwrap();
        assert_eq!(w[0].w_axis.z, -0.5);
        m.sample_world(0.5, true, &mut w).unwrap();
        assert_eq!(w[0], Mat4::IDENTITY);
        assert_eq!(w[1].w_axis.z, -1.);
    }

    #[test]
    fn raw_quaternion_and_position_arrays_follow_index_rate() {
        let (mut index, _) = sample_pair();
        let mut data = vec![];
        for value in [0_f32, 0., 0., 0., 100., 0., 0., 0., 0., 1., 0., 0., 1., 0.] {
            data.extend(value.to_le_bytes());
        }
        index[..8].copy_from_slice(b"FPMOUNT2");
        index[8..12].copy_from_slice(&(data.len() as u32).to_le_bytes());
        index[12..16].copy_from_slice(&crc32(&data).to_le_bytes());
        for (slot, v) in index[72..108]
            .chunks_exact_mut(4)
            .zip([0_u32, 2, 24, 2, 0, 0, 2, 2, 0])
        {
            slot.copy_from_slice(&v.to_le_bytes());
        }
        let mut pose = MountedMotion::load(&index, &data, false).unwrap();
        let root = pose.sample_local(0.5, false).unwrap().joints[0];
        assert_eq!(root.translation, Vec3::X * 0.5);
        assert!((root.rotation.w.abs() - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        round_trip(&index, &data);
        index[80..84].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(MountedMotion::load(&index, &data, false).is_err());
    }

    fn round_trip(index: &[u8], source: &[u8]) {
        let cooked = MountedMotion::cook(index, source).unwrap();
        for looping in [false, true] {
            let mut original = MountedMotion::load(index, source, looping).unwrap();
            let mut native = MountedMotion::from_cooked(index, &cooked, looping).unwrap();
            assert_eq!(original.rest, native.rest);
            for t in [0., 0.125, 0.543, 1., 1.25] {
                for lock in [false, true] {
                    assert_eq!(
                        original.sample_local(t, lock).unwrap(),
                        native.sample_local(t, lock).unwrap()
                    );
                }
            }
        }
        for n in 0..cooked.len() {
            assert!(MountedMotion::from_cooked(index, &cooked[..n], false).is_err());
        }
        assert!(MountedMotion::from_cooked(&index[..index.len() - 1], &cooked, false).is_err());
        let mut invalid = cooked;
        invalid[32] ^= 1;
        assert!(MountedMotion::from_cooked(index, &invalid, false).is_err());
    }

    #[test]
    fn replay_native_clip_and_curves_without_source() {
        let (index, source) = sample_pair();
        round_trip(&index, &source);
        let mut pack = vec![];
        for i in 0..3 {
            pack.extend_from_slice(&[2, 0, 0]);
            for v in [i as f32, (i * i) as f32, 0., 0., 1., 0.] {
                pack.extend(v.to_le_bytes());
            }
        }
        let mut ctl = b"FPCURVE1".to_vec();
        for word in [pack.len() as u32, crc32(&pack), 1, 0, 3] {
            push(&mut ctl, word);
        }
        ctl.extend([1, 3, 0, b'j', b'a', b'w']);
        let packet = MountedCurves::cook(&ctl, &pack).unwrap();
        let expected = MountedCurves::load(&ctl, &pack).unwrap();
        let actual = MountedCurves::from_cooked(&ctl, &packet).unwrap();
        assert_eq!(expected, actual);
        assert_eq!(actual.sample("jaw", 1.5), Some(2.625));
        for n in 0..packet.len() {
            assert!(MountedCurves::from_cooked(&ctl, &packet[..n]).is_err());
        }
        assert!(MountedCurves::from_cooked(&index, &packet).is_err());
        assert!(MountedMotion::from_cooked(&ctl, &packet, false).is_err());
    }

    #[test]
    fn rejects_corruption_and_truncations() {
        let (index, mut source) = sample_pair();
        assert_eq!(crc32(b"123456789"), 0xcbf43926);
        for n in 0..index.len() {
            assert!(MountedMotion::load(&index[..n], &source, false).is_err());
        }
        source[10] ^= 1;
        assert!(matches!(
            MountedMotion::load(&index, &source, false),
            Err(MountError::Source)
        ));
    }
}

/// One row in the local transitions.json. Node ids are scoped to file_id.
/// This represents a predicate only. Unknown calls and unbound endpoints
/// retain no executable condition. Automatic timing requires host inputs.
#[derive(Debug, serde::Deserialize)]
pub struct MountedTransition {
    pub crossfade: Option<f32>,
    pub blend: Option<String>,
    pub priority: Option<i32>,
    pub file_id: u32,
    pub machine: u32,
    pub node: u32,
    pub source: Option<String>,
    pub source_id: Option<u32>,
    pub target: Option<String>,
    pub target_id: Option<u32>,
    pub condition: Option<Condition>,
    pub unsupported: Option<String>,
}

/// Values supplied by the movement host. Enumerators use their serialized name.
/// The virtual variable "$elapsed" is current state time in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MotionValue<'a> {
    Names(&'a [&'a str]),
    Vector(Vec3),
    Bool(bool),
    Number(f64),
    Name(&'a str),
}

#[derive(Debug, serde::Deserialize)]
pub enum Condition {
    MapClamped([Box<Self>; 5]),
    Contains(Box<Self>, Box<Self>),
    Choose(Box<Self>, std::collections::BTreeMap<String, Self>),
    NonzeroVector(Box<Self>, Box<Self>),
    DeltaYaw(Box<Self>, Box<Self>),
    Dot(Box<Self>, Box<Self>),
    Near(Box<Self>, Box<Self>, Box<Self>),
    Bool(bool),
    Number(f64),
    Name(String),
    Read(String),
    Not(Box<Self>),
    Abs(Box<Self>),
    All(Vec<Self>),
    Any(Vec<Self>),
    Greater(Box<Self>, Box<Self>),
    Less(Box<Self>, Box<Self>),
    GreaterEqual(Box<Self>, Box<Self>),
    NumberEqual(Box<Self>, Box<Self>),
    Subtract(Box<Self>, Box<Self>),
    LessEqual(Box<Self>, Box<Self>),
    Equal(Box<Self>, Box<Self>),
    Different(Box<Self>, Box<Self>),
}

impl MountedTransition {
    /// None for unsupported conditions, unavailable inputs and mismatched types.
    /// A caller must opt in only on Some(true).
    pub fn evaluate<'a>(&'a self, read: impl Fn(&str) -> Option<MotionValue<'a>>) -> Option<bool> {
        self.condition.as_ref()?.evaluate(&read)?.boolean()
    }
}
impl MotionValue<'_> {
    fn boolean(self) -> Option<bool> {
        if let Self::Bool(v) = self {
            Some(v)
        } else {
            None
        }
    }
    fn number(self) -> Option<f64> {
        if let Self::Number(v) = self {
            v.is_finite().then_some(v)
        } else {
            None
        }
    }
}
impl Condition {
    fn evaluate<'a>(
        &'a self,
        read: &impl Fn(&str) -> Option<MotionValue<'a>>,
    ) -> Option<MotionValue<'a>> {
        use MotionValue as V;
        let b = |child: &'a Self| child.evaluate(read)?.boolean();
        let n = |child: &'a Self| child.evaluate(read)?.number();
        let v = |child: &'a Self| match child.evaluate(read)? {
            V::Vector(vec) if vec.is_finite() => Some(vec),
            _ => None,
        };
        Some(match self {
            Self::MapClamped([x, lo, hi, a, c]) => {
                let (x, lo, hi, a, c) = (n(x)?, n(lo)?, n(hi)?, n(a)?, n(c)?);
                if lo == hi {
                    return None;
                }
                V::Number(a + (c - a) * ((x - lo) / (hi - lo)).clamp(0., 1.))
            }
            Self::Contains(items, name) => {
                let (V::Names(items), V::Name(name)) =
                    (items.evaluate(read)?, name.evaluate(read)?)
                else {
                    return None;
                };
                V::Bool(items.contains(&name))
            }
            Self::Choose(key, options) => {
                let choice = match key.evaluate(read)? {
                    V::Bool(false) => "Option 0",
                    V::Bool(true) => "Option 1",
                    V::Name(k) => k,
                    V::Number(x) if x.fract() == 0. && (0.0..32.).contains(&x) => {
                        return options
                            .iter()
                            .find(|(label, _)| {
                                label
                                    .strip_prefix("Option ")
                                    .and_then(|s| s.parse::<u8>().ok())
                                    == Some(x as u8)
                            })?
                            .1
                            .evaluate(read);
                    }
                    _ => return None,
                };
                options.get(choice)?.evaluate(read)?
            }
            Self::NonzeroVector(x, tolerance) => {
                V::Bool(f64::from(v(x)?.abs().max_element()) > n(tolerance)?)
            }
            Self::Dot(x, y) => V::Number(f64::from(v(x)?.dot(v(y)?))),
            Self::Near(x, y, tolerance) => V::Bool((n(x)? - n(y)?).abs() <= n(tolerance)?),
            Self::DeltaYaw(x, y) => {
                let delta = (n(x)? - n(y)?).rem_euclid(360.);
                V::Number(if delta > 180. { delta - 360. } else { delta })
            }
            Self::Bool(x) => V::Bool(*x),
            Self::Name(x) => V::Name(x),
            Self::Number(x) => V::Number(*x),
            Self::Read(key) => {
                if let Some(source) = key.strip_prefix("$heading.") {
                    let V::Vector(v) = read(source)? else {
                        return None;
                    };
                    if !v.is_finite() {
                        return None;
                    }
                    V::Number(f64::from(v.y.atan2(v.x).to_degrees()))
                } else if let Some(source) = key.strip_prefix("$length.") {
                    let V::Names(values) = read(source)? else {
                        return None;
                    };
                    V::Number(values.len() as f64)
                } else {
                    read(key)?
                }
            }
            Self::Not(c) => V::Bool(!b(c)?),
            Self::Abs(c) => V::Number(n(c)?.abs()),
            Self::All(args) | Self::Any(args) => {
                if args.len() < 2 {
                    return None;
                }
                let all = matches!(self, Self::All(_));
                let mut result = all;
                for arg in args {
                    let value = b(arg)?;
                    result = if all {
                        result && value
                    } else {
                        result || value
                    };
                }
                V::Bool(result)
            }
            Self::Less(x, y) => V::Bool(n(x)? < n(y)?),
            Self::LessEqual(x, y) => V::Bool(n(x)? <= n(y)?),
            Self::Greater(x, y) => V::Bool(n(x)? > n(y)?),
            Self::GreaterEqual(x, y) => V::Bool(n(x)? >= n(y)?),
            Self::NumberEqual(x, y) => V::Bool(n(x)? == n(y)?),
            Self::Subtract(x, y) => V::Number(n(x)? - n(y)?),
            Self::Equal(x, y) | Self::Different(x, y) => {
                let (V::Name(a), V::Name(c)) = (x.evaluate(read)?, y.evaluate(read)?) else {
                    return None;
                };
                V::Bool((a == c) == matches!(self, Self::Equal(..)))
            }
        })
    }
}

#[test]
fn missing_predicates_are_not_false_even_when_negated() {
    let c = Condition::Not(Box::new(Condition::Read("moving".into())));
    assert_eq!(c.evaluate(&|_| None), None);
    assert_eq!(c.evaluate(&|_| Some(MotionValue::Number(0.))), None);
    assert_eq!(
        c.evaluate(&|_| Some(MotionValue::Bool(true))),
        Some(MotionValue::Bool(false))
    );
}

/// Opt-in local validation. See docs/ports/hyper-gamedev-suite/motion-mount.md.
#[test]
#[ignore = "requires locally licensed packages and generated motion indexes"]
fn mounted_editor_corpus() {
    use std::io::BufRead;
    let mut total = 0;
    let mut moving = 0;
    let mut roots = 0;
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let (index, asset) = line.split_once('\t').unwrap();
        let mut m = MountedMotion::load(
            &std::fs::read(index).unwrap(),
            &std::fs::read(asset).unwrap(),
            false,
        )
        .unwrap();
        let mut world = vec![Mat4::IDENTITY; m.joint_names.len()];
        m.sample_world(0., false, &mut world).unwrap();
        let start = world.clone();
        m.sample_world(0.49 * m.duration, false, &mut world)
            .unwrap();
        moving += usize::from(world != start);
        roots += usize::from(world[0] != start[0]);
        for t in [0., 0.49 * m.duration, m.duration] {
            m.sample_world(t, false, &mut world).unwrap();
            assert!(world.iter().all(|x| x.is_finite()));
            m.sample_world(t, true, &mut world).unwrap();
            assert_eq!(world[0], matrix(&m.rest.joints[0]));
            assert!(world.iter().all(|x| x.is_finite()));
        }
        total += 1;
    }
    assert!(total > 0 && moving > 0);
    eprintln!("mounted {total}, different poses {moving}, changed roots {roots}");
}

/// Parallel scalar controls. These values can gate gameplay or morph targets,
/// but a bank without transform channels cannot by itself drive a joint pose.
#[derive(Debug, PartialEq)]
pub struct MountedCurves {
    tracks: Vec<(String, Vec<ControlKey>)>,
}
#[derive(Debug, PartialEq)]
struct ControlKey {
    time: f64,
    value: f32,
    arrive: f32,
    leave: f32,
    mode: u8,
}
impl MountedCurves {
    /// Read linear, stepped and unweighted cubic keys. Tangents are converted
    /// from values per tick to values per second before interpolation.
    pub fn load(index: &[u8], source: &[u8]) -> Result<Self> {
        let mut input = Input(index);
        if input.take(8)? != b"FPCURVE1"
            || input.u()? as usize != source.len()
            || input.u()? != crc32(source)
        {
            return Err(MountError::Source);
        }
        let n = input.u()?;
        if !(1..=16384).contains(&n) {
            return Err(MountError::Index);
        }
        let mut tracks = Vec::with_capacity(n as usize);
        let mut total = 0;
        for _ in 0..n {
            let start = input.u()? as usize;
            let count = input.u()? as usize;
            let mode = input.take(1)?[0];
            let size = u16::from_le_bytes(input.take(2)?.try_into().unwrap()) as usize;
            let name = std::str::from_utf8(input.take(size)?)
                .map_err(|_| MountError::Index)?
                .to_owned();
            if !(1..=1_000_000).contains(&count) || mode > 1 || name.is_empty() {
                return Err(MountError::Index);
            }
            total += count;
            if total > 2_000_000 {
                return Err(MountError::Channel);
            }
            let mut data = Input(source.get(start..).ok_or(MountError::Index)?);
            let mut keys = Vec::with_capacity(count);
            if mode == 0 {
                data.take(2)?;
                if data.u()? != 4 || data.u()? as usize != count {
                    return Err(MountError::Channel);
                }
                let mut times = Input(data.take(4 * count)?);
                if data.u()? != 28 || data.u()? as usize != count {
                    return Err(MountError::Channel);
                }
                let mut values = Input(data.take(28 * count)?);
                data.take(8)?;
                let rate = Rate::new(data.u()?, data.u()?)?;
                let unit = rate.seconds(1);
                for _ in 0..count {
                    let time = (times.u()? as i32) as f64 * unit;
                    let value = values.f()?;
                    let arrive = values.f()? / unit as f32;
                    let leave = values.f()? / unit as f32;
                    let rest = values.take(16)?;
                    if rest[8] != 0 {
                        return Err(MountError::Channel);
                    }
                    keys.push(ControlKey {
                        time,
                        value,
                        arrive,
                        leave,
                        mode: rest[12],
                    });
                }
            } else {
                for _ in 0..count {
                    let flags = data.take(3)?;
                    if flags[2] != 0 {
                        return Err(MountError::Channel);
                    }
                    let time = data.f()? as f64;
                    let value = data.f()?;
                    let arrive = data.f()?;
                    data.take(4)?;
                    let leave = data.f()?;
                    data.take(4)?;
                    keys.push(ControlKey {
                        time,
                        value,
                        arrive,
                        leave,
                        mode: flags[0],
                    });
                }
            }
            if keys.iter().any(|k| {
                k.mode > 2
                    || !k.time.is_finite()
                    || !k.value.is_finite()
                    || !k.arrive.is_finite()
                    || !k.leave.is_finite()
            }) || keys.windows(2).any(|k| k[0].time > k[1].time)
            {
                return Err(MountError::Channel);
            }
            tracks.push((name, keys));
        }
        if !input.0.is_empty() {
            return Err(MountError::Index);
        }
        Ok(Self { tracks })
    }
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tracks.iter().map(|t| t.0.as_str())
    }
    /// Clamp time outside the authored domain. For duplicate times the last key wins.
    pub fn sample(&self, name: &str, seconds: f64) -> Option<f32> {
        if !seconds.is_finite() {
            return None;
        }
        let keys = &self.tracks.iter().find(|t| t.0 == name)?.1;
        let i = keys.partition_point(|k| k.time <= seconds);
        if i == 0 {
            return Some(keys[0].value);
        }
        let a = &keys[i - 1];
        if i == keys.len() || a.mode == 1 {
            return Some(a.value);
        }
        let b = &keys[i];
        let dt = b.time - a.time;
        let t = ((seconds - a.time) / dt) as f32;
        let val = if a.mode == 2 {
            let u = 1. - t;
            a.value * u * u * (1. + 2. * t)
                + b.value * t * t * (1. + 2. * u)
                + (a.leave * u - b.arrive * t) * u * t * dt as f32
        } else {
            a.value + (b.value - a.value) * t
        };
        val.is_finite().then_some(val)
    }
}

#[test]
fn scalar_tangents_have_seconds_units_and_duplicate_keys_take_last() {
    let key = |time, value, mode| ControlKey {
        time,
        value,
        mode,
        arrive: 0.,
        leave: 2.,
    };
    let c = MountedCurves {
        tracks: vec![(
            "control".into(),
            vec![
                key(0., 0., 2),
                key(2., 2., 1),
                key(2., 5., 1),
                key(3., 9., 0),
            ],
        )],
    };
    assert_eq!(c.sample("control", 1.), Some(1.5));
    assert_eq!(c.sample("control", 2.), Some(5.));
    assert_eq!(c.sample("control", 2.9), Some(5.));
    assert_eq!(c.sample("control", f64::NAN), None);
    assert_eq!(c.sample("unknown", 0.), None);
}

#[test]
#[ignore = "requires locally licensed packages and generated curve indexes"]
fn mounted_scalar_corpus() {
    use std::io::BufRead;
    let (mut banks, mut controls) = (0, 0);
    for line in std::io::stdin().lock().lines() {
        let row = line.unwrap();
        let (index, asset) = row.split_once('\t').unwrap();
        let c = MountedCurves::load(
            &std::fs::read(index).unwrap(),
            &std::fs::read(asset).unwrap(),
        )
        .unwrap();
        for name in c.names() {
            assert!(c.sample(name, 0.42).is_some_and(f32::is_finite));
            controls += 1;
        }
        banks += 1;
    }
    assert!(banks > 0 && controls >= banks);
    eprintln!("mounted {banks} scalar banks, {controls} controls");
}
