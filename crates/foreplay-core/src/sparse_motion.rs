// SPDX-License-Identifier: MPL-2.0
//! Sparse, local-space joint animation for [HumanoidPoseTrs].
//!
//! Design inputs include the aggregate tick rates, sparse defaults and interpolation
//! counts in docs/ports/hyper-gamedev-suite/motion-tracks.json. Mirrors the channel
//! concepts of TMovieSceneCurveChannelImpl (MovieSceneCurveChannelImpl.cpp) and
//! FRichCurveKey (RichCurve.cpp). No binary formats or external assets are required.
//! Rotation keys are unit quaternions. Curves use unweighted Hermite derivatives
//! per authored tick, so weighted handles must be resampled before import.

use crate::locomotion_crafter::{HumanoidPoseTrs, JointTrs};
use bevy_math::{Quat, Vec3, Vec4};
use std::mem::size_of_val;

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum MotionError {
    #[error("tick rate numerator and denominator must be positive")]
    Rate,
    #[error("expected a finite positive duration and finite sample times")]
    Time,
    #[error("joint index or output pose length is invalid")]
    Pose,
    #[error("duplicate channel on joint")]
    Duplicate,
    #[error("track keys must be nonempty, strictly increasing and inside the clip")]
    Keys,
    #[error("invalid transform, rotation or derivative")]
    Value,
    #[error("invalid or duplicate contact")]
    Contact,
    #[error("contact interval exceeds the cycle or precision budget")]
    Interval,
}

/// Exact ticks per second, retained as a ratio until sampling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Rate {
    numerator: u32,
    denominator: u32,
}
impl Rate {
    pub fn new(numerator: u32, denominator: u32) -> Result<Self, MotionError> {
        if numerator == 0 || denominator == 0 {
            return Err(MotionError::Rate);
        }
        Ok(Self {
            numerator,
            denominator,
        })
    }
    pub(crate) fn parts(self) -> (u32, u32) {
        (self.numerator, self.denominator)
    }
    pub fn seconds(self, tick: u32) -> f64 {
        tick as f64 * self.denominator as f64 / self.numerator as f64
    }
    fn ticks(self, seconds: f64) -> f64 {
        seconds * self.numerator as f64 / self.denominator as f64
    }
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Step,
    Linear,
    Cubic(Vec4, Vec4),
}

/// Each key selects interpolation for its outgoing interval.
#[derive(Clone, Copy, Debug)]
pub struct Key<T> {
    tick: u32,
    value: T,
    mode: Mode,
}
impl<T> Key<T> {
    pub fn step(tick: u32, value: T) -> Self {
        Self {
            tick,
            value,
            mode: Mode::Step,
        }
    }
    pub(crate) fn linear_parts(&self) -> Option<(u32, T)>
    where
        T: Copy,
    {
        matches!(self.mode, Mode::Linear).then_some((self.tick, self.value))
    }
    pub fn linear(tick: u32, value: T) -> Self {
        Self {
            tick,
            value,
            mode: Mode::Linear,
        }
    }
    /// Derivatives at both ends of this segment, per tick. Vector channels
    /// ignore W. Quaternion derivatives follow the supplied quaternion signs.
    pub fn cubic(tick: u32, value: T, outgoing: Vec4, incoming_next: Vec4) -> Self {
        Self {
            tick,
            value,
            mode: Mode::Cubic(outgoing, incoming_next),
        }
    }
}

/// Local joint index, timebase and keys. A single key is a static override.
#[derive(Clone, Debug)]
pub enum Track {
    Translation(usize, Rate, Vec<Key<Vec3>>),
    Rotation(usize, Rate, Vec<Key<Quat>>),
    Scale(usize, Rate, Vec<Key<Vec3>>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    /// Authored local seconds on input. Absolute playback seconds on dispatch.
    pub time_s: f64,
    pub id: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Translation,
    Rotation,
    Scale,
}

#[derive(Clone, Debug)]
struct Span {
    joint: usize,
    kind: Kind,
    rate: Rate,
    start: usize,
    end: usize,
    stride: u32,
}

// A flat key buffer with a compact mode index keeps cubic controls away from
// linear tracks and eliminates per-joint allocations in the finished clip.
#[derive(Clone, Copy, Debug)]
struct Sample {
    value: [f32; 4],
    tick: u32,
    mode: usize,
}
const STEP: usize = 0;
const LINEAR: usize = 1;
const CUBIC: usize = 2;

#[derive(Clone, Debug)]
pub struct SparseClip {
    duration: f64,
    looping: bool,
    base: Box<[JointTrs]>,
    spans: Box<[Span]>,
    keys: Box<[Sample]>,
    handles: Box<[(Vec4, Vec4)]>,
    events: Box<[Contact]>,
}

fn valid(v: Vec4) -> bool {
    // Reserve headroom for derivatives scaled by a full u32 tick segment.
    v.is_finite() && v.abs().max_element() <= 1e20
}

fn rotation(q: Quat) -> Result<Quat, MotionError> {
    let n = q.length_squared();
    if !n.is_finite() || n < 1e-12 {
        return Err(MotionError::Value);
    }
    Ok(q.normalize())
}

fn write(j: &mut JointTrs, kind: Kind, v: Vec4) {
    match kind {
        Kind::Translation => j.translation = v.truncate(),
        Kind::Scale => j.scale = v.truncate(),
        Kind::Rotation => j.rotation = Quat::from_array(v.to_array()),
    }
}

#[derive(Default)]
struct Builder {
    spans: Vec<Span>,
    keys: Vec<Sample>,
    handles: Vec<(Vec4, Vec4)>,
}

impl Builder {
    fn append(
        &mut self,
        base: &mut [JointTrs],
        seen: &mut [u8],
        duration: f64,
        track: Track,
    ) -> Result<(), MotionError> {
        let (joint, kind, rate, len) = match &track {
            Track::Translation(i, r, k) => (*i, Kind::Translation, *r, k.len()),
            Track::Rotation(i, r, k) => (*i, Kind::Rotation, *r, k.len()),
            Track::Scale(i, r, k) => (*i, Kind::Scale, *r, k.len()),
        };
        let dest = base.get_mut(joint).ok_or(MotionError::Pose)?;
        let bit = 1 << (kind as u8);
        if seen[joint] & bit != 0 {
            return Err(MotionError::Duplicate);
        }
        seen[joint] |= bit;
        if len == 0 {
            return Err(MotionError::Keys);
        }
        let start = self.keys.len();
        let first_handle = self.handles.len();
        let mut stride = 0;
        for idx in 0..len {
            let (tick, mut value, mode) = match &track {
                Track::Translation(_, _, ks) | Track::Scale(_, _, ks) => {
                    let k = ks[idx];
                    (k.tick, k.value.extend(0.), k.mode)
                }
                Track::Rotation(_, _, ks) => {
                    let k = ks[idx];
                    (
                        k.tick,
                        Vec4::from_array(rotation(k.value)?.to_array()),
                        k.mode,
                    )
                }
            };
            if !valid(value) {
                return Err(MotionError::Value);
            }
            if rate.seconds(tick) > duration + 1e-10 * duration {
                return Err(MotionError::Keys);
            }
            let mut flip = false;
            if idx > 0 {
                let prev = self.keys[start + idx - 1];
                if prev.tick >= tick {
                    return Err(MotionError::Keys);
                }
                let delta = tick - prev.tick;
                if idx == 1 {
                    stride = delta;
                } else if stride != delta {
                    stride = 0;
                }
                if kind == Kind::Rotation && value.dot(Vec4::from_array(prev.value)) < 0. {
                    flip = true;
                    value = -value;
                    if prev.mode >= CUBIC {
                        let h = &mut self.handles[prev.mode - CUBIC];
                        h.1 = -h.1;
                    }
                }
            }
            let mode = match mode {
                Mode::Step => STEP,
                Mode::Linear => LINEAR,
                Mode::Cubic(a, b) => {
                    if !valid(a) || !valid(b) {
                        return Err(MotionError::Value);
                    }
                    if idx + 1 == len {
                        LINEAR
                    } else {
                        let id = self.handles.len() + CUBIC;
                        self.handles.push((if flip { -a } else { a }, b));
                        id
                    }
                }
            };
            self.keys.push(Sample {
                value: value.to_array(),
                tick,
                mode,
            });
        }
        let first = self.keys[start].value;
        if self.handles.len() == first_handle && self.keys[start..].iter().all(|s| s.value == first)
        {
            write(dest, kind, Vec4::from_array(first));
            self.keys.truncate(start);
        } else {
            self.spans.push(Span {
                joint,
                kind,
                rate,
                start,
                end: self.keys.len(),
                stride,
            });
        }
        Ok(())
    }
}

impl SparseClip {
    /// Missing channels inherit the rest pose. Time outside the first and
    /// last authored keys holds their endpoint values. Looping clips wrap at
    /// duration and may include a matching terminal key for a smooth seam.
    pub fn new(
        rest: &HumanoidPoseTrs,
        duration_s: f64,
        looping: bool,
        tracks: Vec<Track>,
        mut contacts: Vec<Contact>,
    ) -> Result<Self, MotionError> {
        if !duration_s.is_finite() || duration_s <= 0. {
            return Err(MotionError::Time);
        }
        let mut base = rest.joints.clone();
        for j in &mut base {
            j.rotation = rotation(j.rotation)?;
            if !valid(j.translation.extend(0.)) || !valid(j.scale.extend(0.)) {
                return Err(MotionError::Value);
            }
        }
        let mut seen = vec![0u8; base.len()];
        let mut buf = Builder::default();
        for t in tracks {
            buf.append(&mut base, &mut seen, duration_s, t)?;
        }
        buf.spans.sort_unstable_by_key(|s| s.joint);
        for c in &contacts {
            if !c.time_s.is_finite()
                || c.time_s < 0.
                || c.time_s > duration_s
                || (looping && c.time_s == duration_s)
            {
                return Err(MotionError::Contact);
            }
        }
        for c in &mut contacts {
            if c.time_s == 0. {
                c.time_s = 0.;
            } // canonicalize signed zero before sorting
        }
        contacts.sort_unstable_by(|a, b| a.time_s.total_cmp(&b.time_s).then(a.id.cmp(&b.id)));
        if contacts.windows(2).any(|p| p[0] == p[1]) {
            return Err(MotionError::Contact);
        }
        Ok(Self {
            duration: duration_s,
            looping,
            base: base.into_boxed_slice(),
            spans: buf.spans.into_boxed_slice(),
            keys: buf.keys.into_boxed_slice(),
            handles: buf.handles.into_boxed_slice(),
            events: contacts.into_boxed_slice(),
        })
    }

    pub fn duration(&self) -> f64 {
        self.duration
    }
    pub fn animated_channels(&self) -> usize {
        self.spans.len()
    }
    /// Exact owned element bytes, excluding the struct and allocator overhead.
    pub fn heap_bytes(&self) -> usize {
        size_of_val(&*self.base)
            + size_of_val(&*self.spans)
            + size_of_val(&*self.keys)
            + size_of_val(&*self.handles)
            + size_of_val(&*self.events)
    }

    fn value(&self, span: &Span, time: f64) -> Vec4 {
        let keys = &self.keys[span.start..span.end];
        let last = keys.len() - 1;
        let tick = span.rate.ticks(time);
        // Preserve exact step boundaries after converting seconds to ticks.
        let nearest = tick.round();
        let tick = if (tick - nearest).abs() <= 4. * f64::EPSILON * tick.abs() {
            nearest
        } else {
            tick
        };
        if tick <= keys[0].tick as f64 {
            return Vec4::from_array(keys[0].value);
        }
        if tick >= keys[last].tick as f64 {
            return Vec4::from_array(keys[last].value);
        }
        let i = if span.stride > 0 {
            (((tick - keys[0].tick as f64) / span.stride as f64) as usize).min(last - 1)
        } else {
            keys.partition_point(|k| k.tick as f64 <= tick) - 1
        };
        let a = keys[i];
        let b = keys[i + 1];
        let v = Vec4::from_array(a.value);
        let w = Vec4::from_array(b.value);
        if a.mode == STEP {
            return v;
        }
        let width = b.tick - a.tick;
        let u = ((tick - a.tick as f64) / width as f64) as f32;
        if a.mode >= CUBIC {
            let (leave, arrive) = self.handles[a.mode - CUBIC];
            let h = u * u * (3. - 2. * u);
            let curve = v * (1. - h)
                + w * h
                + (leave * (1. - u) - arrive * u) * (width as f32 * u * (1. - u));
            if span.kind != Kind::Rotation {
                return curve;
            }
            let scale = curve.abs().max_element();
            if scale > 1e-7 {
                return (curve / scale).normalize();
            }
            // A degenerate polynomial can pass through the zero quaternion.
        }
        if span.kind == Kind::Rotation {
            let q = Quat::from_array(a.value).slerp(Quat::from_array(b.value), u);
            Vec4::from_array(q.to_array())
        } else {
            v.lerp(w, u)
        }
    }

    fn cycle(&self, seconds: f64) -> Result<(i64, f64), MotionError> {
        let cycles = seconds / self.duration;
        if cycles.abs() > 1e12 {
            return Err(MotionError::Interval);
        }
        let nearest = cycles.round();
        if (nearest - cycles).abs() <= 4. * f64::EPSILON * cycles.abs() {
            Ok((nearest as i64, 0.))
        } else {
            Ok((cycles.floor() as i64, seconds.rem_euclid(self.duration)))
        }
    }

    /// Reuse an explicitly sized local pose. Validation precedes any writes.
    pub fn sample_into(&self, seconds: f64, out: &mut HumanoidPoseTrs) -> Result<(), MotionError> {
        if !seconds.is_finite() {
            return Err(MotionError::Time);
        }
        if self.base.len() != out.joints.len() {
            return Err(MotionError::Pose);
        }
        let time = if self.looping {
            self.cycle(seconds)?.1
        } else {
            seconds.clamp(0., self.duration)
        };
        out.joints.copy_from_slice(&self.base);
        for span in &self.spans {
            write(
                &mut out.joints[span.joint],
                span.kind,
                self.value(span, time),
            );
        }
        Ok(())
    }

    /// Emit each crossing in travel order. Forward uses (from,to], reverse
    /// uses [to,from). A looping seam belongs to the zero marker. Reject
    /// extreme seeks before dispatch to bound work and preserve precision.
    pub fn contacts(
        &self,
        from: f64,
        to: f64,
        mut emit: impl FnMut(Contact),
    ) -> Result<usize, MotionError> {
        if !from.is_finite() || !to.is_finite() {
            return Err(MotionError::Time);
        }
        if self.events.is_empty() || from == to {
            return Ok(0);
        }
        let forward = to > from;
        let start = if self.looping { self.cycle(from)?.0 } else { 0 };
        let end = if self.looping { self.cycle(to)?.0 } else { 0 };
        if (end - start).unsigned_abs() > 16384 {
            return Err(MotionError::Interval);
        }
        // Compare in the same unwrapped time domain used for emission.
        // Taking the remainder first can put 1.2 just below a 0.2 marker.
        let cut = |time: f64, cycle: i64| {
            self.events.partition_point(|event| {
                let at = (cycle as f64).mul_add(self.duration, event.time_s);
                let boundary = if self.looping {
                    4. * f64::EPSILON * time.abs()
                } else {
                    0.
                };
                if forward {
                    at - time <= boundary
                } else {
                    time - at > boundary
                }
            })
        };
        let (lo, hi) = if forward {
            (cut(from, start), cut(to, end))
        } else {
            (cut(to, end), cut(from, start))
        };
        let mut count = 0;
        for k in 0..=(end - start).unsigned_abs() {
            let cycle = if forward {
                start + k as i64
            } else {
                start - k as i64
            };
            let first = if cycle == start.min(end) { lo } else { 0 };
            let last = if cycle == start.max(end) {
                hi
            } else {
                self.events.len()
            };
            let events = &self.events[first..last];
            count += events.len();
            let dispatch = |e: &Contact| {
                emit(Contact {
                    time_s: (cycle as f64).mul_add(self.duration, e.time_s),
                    id: e.id,
                })
            };
            if forward {
                events.iter().for_each(dispatch);
            } else {
                events.iter().rev().for_each(dispatch);
            }
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rest() -> HumanoidPoseTrs {
        HumanoidPoseTrs::new(vec![
            JointTrs::new(Vec3::Y, Quat::IDENTITY, Vec3::splat(2.)),
            JointTrs::IDENTITY,
        ])
    }

    #[test]
    fn rotation_only_preserves_defaults_and_takes_short_arc() {
        let r = Rate::new(30_000, 1001).unwrap();
        let duration = r.seconds(30);
        let a = Quat::from_rotation_y(170f32.to_radians());
        let b = Quat::from_rotation_y(-170f32.to_radians());
        let clip = SparseClip::new(
            &rest(),
            duration,
            true,
            vec![
                Track::Rotation(
                    0,
                    r,
                    vec![Key::linear(0, a), Key::linear(15, b), Key::linear(30, a)],
                ),
                Track::Scale(1, r, vec![Key::linear(0, Vec3::splat(3.))]),
                Track::Translation(1, r, vec![Key::step(1, Vec3::Z), Key::step(2, Vec3::Z)]),
            ],
            vec![],
        )
        .unwrap();
        assert_eq!(clip.animated_channels(), 1);
        let mut pose = rest();
        for t in [0.25 * duration, -0.25 * duration, 1.25 * duration] {
            clip.sample_into(t, &mut pose).unwrap();
            let j = pose.joints[0];
            assert_eq!(j.translation, Vec3::Y);
            assert_eq!(j.scale, Vec3::splat(2.));
            assert!(j.rotation.w.abs() < 1e-5);
            assert_eq!(pose.joints[1].scale, Vec3::splat(3.));
            assert_eq!(pose.joints[1].translation, Vec3::Z);
        }
        clip.sample_into(-duration, &mut pose).unwrap();
        assert!(pose.joints[0].rotation.dot(a) > 0.99999);
    }

    #[test]
    fn authored_cubic_nonuniform_steps_and_mixed_rates() {
        let r = Rate::new(4, 1).unwrap();
        let q = Quat::from_rotation_z(1.);
        let clip = SparseClip::new(
            &rest(),
            1.,
            false,
            vec![
                Track::Translation(
                    0,
                    r,
                    vec![
                        Key::cubic(0, Vec3::ZERO, Vec4::X, Vec4::ZERO),
                        Key::linear(4, Vec3::ZERO),
                    ],
                ),
                Track::Rotation(
                    0,
                    r,
                    vec![
                        Key::cubic(0, Quat::IDENTITY, Vec4::ZERO, Vec4::Z),
                        Key::linear(4, -q),
                    ],
                ),
                Track::Scale(
                    1,
                    Rate::new(10, 1).unwrap(),
                    vec![
                        Key::step(1, Vec3::ONE),
                        Key::step(5, Vec3::Y),
                        Key::step(7, Vec3::X),
                    ],
                ),
            ],
            vec![],
        )
        .unwrap();
        let mut p = rest();
        clip.sample_into(0.5, &mut p).unwrap();
        assert_eq!(p.joints[0].translation, Vec3::X * 0.5);
        let expected = (Vec4::W + Vec4::from_array(q.to_array()) + Vec4::Z).normalize();
        assert!(Vec4::from_array(p.joints[0].rotation.to_array()).dot(expected) > 0.99999);
        assert_eq!(p.joints[1].scale, Vec3::Y);
        clip.sample_into(-1., &mut p).unwrap();
        assert_eq!(p.joints[1].scale, Vec3::ONE);
        clip.sample_into(2., &mut p).unwrap();
        assert_eq!(p.joints[1].scale, Vec3::X);
    }

    #[test]
    fn markers_cross_forward_reverse_and_negative_loops_once() {
        let clip = SparseClip::new(
            &rest(),
            1.,
            true,
            vec![],
            vec![
                Contact {
                    id: 2,
                    time_s: 0.75,
                },
                Contact { id: 0, time_s: 0. },
                Contact {
                    id: 1,
                    time_s: 0.25,
                },
            ],
        )
        .unwrap();
        let events = |a, b| {
            let mut v = vec![];
            assert_eq!(
                clip.contacts(a, b, |c| v.push((c.id, c.time_s))).unwrap(),
                v.len()
            );
            v
        };
        assert_eq!(events(0.75, 1.25), vec![(0, 1.), (1, 1.25)]);
        assert_eq!(events(1.25, 0.75), vec![(0, 1.), (2, 0.75)]);
        assert_eq!(events(0.25, -0.25), vec![(0, 0.), (2, -0.25)]);
        assert_eq!(events(0., -1.).len(), 3);
        assert_eq!(events(-2., 2.).len(), 12);
        assert!(events(2., 2.).is_empty());
        assert_eq!(
            clip.contacts(0., 17000., |_| panic!()),
            Err(MotionError::Interval)
        );
        let seam = SparseClip::new(
            &rest(),
            0.1,
            true,
            vec![],
            vec![Contact { id: 9, time_s: 0. }],
        )
        .unwrap();
        assert_eq!(seam.contacts(0., 0.3, |_| {}), Ok(3));
        assert_eq!(seam.contacts(0.3, 0., |_| {}), Ok(3));
        let decimal = SparseClip::new(
            &rest(),
            1.,
            true,
            vec![],
            vec![Contact { id: 8, time_s: 0.2 }],
        )
        .unwrap();
        assert_eq!(decimal.contacts(1., 1.2, |_| {}), Ok(1));
        assert_eq!(decimal.contacts(1.2, 1.4, |_| {}), Ok(0));
        assert_eq!(decimal.contacts(1.4, 1.2, |_| {}), Ok(1));
        assert_eq!(decimal.contacts(1.2, 1., |_| {}), Ok(0));
        let clamped = SparseClip::new(
            &rest(),
            1.,
            false,
            vec![],
            vec![Contact { id: 2, time_s: 1. }],
        )
        .unwrap();
        assert_eq!(clamped.contacts(2., -2., |_| {}), Ok(1));
        assert_eq!(clamped.contacts(1., 2., |_| {}), Ok(0));
    }

    #[test]
    fn invalid_inputs_fail_before_output() {
        let r = Rate::new(1, 1).unwrap();
        assert!(Rate::new(1, 0).is_err());
        let bad = |track| SparseClip::new(&rest(), 1., false, vec![track], vec![]).unwrap_err();
        assert_eq!(
            bad(Track::Rotation(
                1,
                r,
                vec![Key::linear(0, Quat::from_array([0.; 4]))]
            )),
            MotionError::Value
        );
        assert_eq!(
            bad(Track::Scale(1, r, vec![Key::linear(0, Vec3::ONE); 2])),
            MotionError::Keys
        );
        let track = Track::Translation(1, r, vec![Key::linear(0, Vec3::ZERO)]);
        assert_eq!(
            SparseClip::new(&rest(), 1., true, vec![track.clone(), track], vec![]).unwrap_err(),
            MotionError::Duplicate
        );
        let clip = SparseClip::new(&rest(), 1., true, vec![], vec![]).unwrap();
        let mut p = rest();
        p.joints[1].translation = Vec3::X;
        assert_eq!(clip.sample_into(f64::NAN, &mut p), Err(MotionError::Time));
        assert_eq!(p.joints[1].translation, Vec3::X);
        assert_eq!(
            clip.sample_into(0., &mut HumanoidPoseTrs::default()),
            Err(MotionError::Pose)
        );
    }
}
