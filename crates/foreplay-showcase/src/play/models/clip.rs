//! Baked clips (retargeted onto one skeleton, root motion removed) and the
//! clip player (loop, speed, cross-fade).

use super::import::{RawClip, TrackKind};
use super::skel::{Bone, Retarget, Skel, Trs};
use bevy_math::{Mat4, Quat, Vec3};

/// Local pose of a target skeleton: rotation per joint + hips translation.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalPose {
    pub rot: Vec<Quat>,
    /// Hips local translation (in the hips' parent space).
    pub hips: Vec3,
}

impl LocalPose {
    pub fn rest(sk: &Skel) -> Self {
        let hips = sk.bone(Bone::Hips).map(|j| sk.joints[j].rest.t).unwrap_or(Vec3::ZERO);
        Self { rot: sk.joints.iter().map(|j| j.rest.r).collect(), hips }
    }

    pub fn from_trs(sk: &Skel, l: &[Trs]) -> Self {
        let hips = sk.bone(Bone::Hips).map(|j| l[j].t).unwrap_or(Vec3::ZERO);
        Self { rot: l.iter().map(|t| t.r).collect(), hips }
    }

    /// Per-joint slerp / lerp toward `o` by `t`.
    pub fn blend_to(&mut self, o: &LocalPose, t: f32) {
        let t = t.clamp(0.0, 1.0);
        if t <= 0.0 {
            return;
        }
        for (a, b) in self.rot.iter_mut().zip(&o.rot) {
            *a = slerp(*a, *b, t);
        }
        self.hips = self.hips.lerp(o.hips, t);
    }

    /// Copy `o` onto the joints where `mask` is true.
    pub fn overlay(&mut self, o: &LocalPose, mask: &[bool], w: f32) {
        for ((a, b), m) in self.rot.iter_mut().zip(&o.rot).zip(mask) {
            if *m {
                *a = slerp(*a, *b, w);
            }
        }
    }

    /// Local transforms for skinning.
    pub fn to_trs(&self, sk: &Skel, out: &mut Vec<Trs>) {
        out.clear();
        out.extend(sk.joints.iter().zip(&self.rot).map(|(j, r)| Trs { r: *r, ..j.rest }));
        if let Some(h) = sk.bone(Bone::Hips) {
            out[h].t = self.hips;
        }
    }
}

pub fn slerp(a: Quat, b: Quat, t: f32) -> Quat {
    let b = if a.dot(b) < 0.0 { -b } else { b };
    a.slerp(b, t).normalize()
}

/// A clip resampled onto a target skeleton at a fixed rate.
#[derive(Clone, Debug)]
pub struct Clip {
    pub name: String,
    pub fps: f32,
    pub frames: usize,
    nj: usize,
    rot: Vec<Quat>,
    hips: Vec<Vec3>,
    /// Ground speed the feet imply (m/s, scene units), 0 for in-place moves.
    pub stride_speed: f32,
}

impl Clip {
    pub fn duration(&self) -> f32 {
        (self.frames.max(2) - 1) as f32 / self.fps
    }

    /// Bake `raw` (tracks on `src`) onto `dst`. Root motion: the hips'
    /// horizontal drift between the first and last frame is removed (the
    /// clip plays in place; sway and height are kept).
    pub fn bake(raw: &RawClip, src: &Skel, dst: &Skel, fps: f32) -> Self {
        let rt = Retarget::new(src, dst);
        let dur = raw.duration.max(1e-3);
        let frames = ((dur * fps).round() as usize).max(1) + 1;
        let nj = dst.len();
        let mut rot = Vec::with_capacity(frames * nj);
        let mut hips_scene = Vec::with_capacity(frames);
        let mut src_local = src.rest_pose();
        let mut out = Vec::new();
        let mut scratch = Vec::new();
        let mut g = Vec::new();
        let hd = dst.bone(Bone::Hips);
        let (mut foot_l, mut foot_r) = (Vec::with_capacity(frames), Vec::with_capacity(frames));
        for f in 0..frames {
            let t = (f as f32 / fps).min(dur);
            for (k, j) in src.joints.iter().enumerate() {
                src_local[k] = j.rest;
            }
            for tr in &raw.tracks {
                let v = tr.sample(t);
                let l = &mut src_local[tr.joint];
                match tr.kind {
                    TrackKind::T => l.t = Vec3::new(v[0], v[1], v[2]),
                    TrackKind::R => l.r = Quat::from_array(v).normalize(),
                    TrackKind::S => {}
                }
            }
            rt.apply(src, &src_local, dst, &mut out, &mut scratch);
            rot.extend(out.iter().map(|t| t.r));
            dst.globals(&out, &mut g);
            hips_scene.push(hd.map(|h| g[h].w_axis.truncate()).unwrap_or(Vec3::ZERO));
            let fp = |b: Bone| dst.bone(b).map(|j| g[j].w_axis.truncate()).unwrap_or(Vec3::ZERO);
            foot_l.push(fp(Bone::LFoot));
            foot_r.push(fp(Bone::RFoot));
        }
        // root motion removal (linear drift in x/z), then back to hips-local
        let d0 = hips_scene[0];
        let d1 = hips_scene[frames - 1];
        let drift = Vec3::new(d1.x - d0.x, 0.0, d1.z - d0.z);
        let ground_speed = drift.length() / dur;
        let mut hips = Vec::with_capacity(frames);
        let pm: Mat4 = hd.map(|h| dst.joints[h].parent.map(|p| dst.rest_global[p]).unwrap_or(dst.base[h])).unwrap_or(Mat4::IDENTITY);
        let pmi = pm.inverse();
        for (f, p) in hips_scene.iter().enumerate() {
            let u = f as f32 / (frames - 1).max(1) as f32;
            hips.push(pmi.transform_point3(*p - drift * u));
        }
        // stride speed: how fast the planted (lower) foot slides back
        let mut sum = 0.0;
        let mut n = 0;
        for f in 1..frames {
            let (a0, a1, b0, b1) = (foot_l[f - 1], foot_l[f], foot_r[f - 1], foot_r[f]);
            let (p0, p1) = if a1.y < b1.y { (a0, a1) } else { (b0, b1) };
            sum += (p0.z - p1.z) * fps;
            n += 1;
        }
        let stride_speed = (if n > 0 { sum / n as f32 } else { 0.0 } + ground_speed).max(0.0);
        Self { name: raw.name.clone(), fps, frames, nj, rot, hips, stride_speed }
    }

    /// Sample at `time` (s); looping wraps, otherwise clamps.
    pub fn sample(&self, time: f32, looped: bool, out: &mut LocalPose) {
        let dur = self.duration();
        let t = if looped { time.rem_euclid(dur.max(1e-3)) } else { time.clamp(0.0, dur) };
        let x = t * self.fps;
        let f0 = (x.floor() as usize).min(self.frames - 1);
        let f1 = if f0 + 1 < self.frames { f0 + 1 } else if looped { 0 } else { f0 };
        let u = x - f0 as f32;
        out.rot.resize(self.nj, Quat::IDENTITY);
        for j in 0..self.nj {
            out.rot[j] = slerp(self.rot[f0 * self.nj + j], self.rot[f1 * self.nj + j], u);
        }
        out.hips = self.hips[f0].lerp(self.hips[f1], u);
    }

    /// Hips local translation of frame 0.
    pub fn hips0(&self) -> Vec3 {
        self.hips[0]
    }
}

/// Plays one clip at a time and cross-fades from the last output pose
/// (frozen-pose blending) whenever the clip changes.
#[derive(Clone, Debug)]
pub struct ClipPlayer {
    pub clip: Option<usize>,
    pub time: f32,
    pub speed: f32,
    pub looped: bool,
    fade_from: Option<LocalPose>,
    fade_t: f32,
    fade_dur: f32,
    pub last: Option<LocalPose>,
}

impl Default for ClipPlayer {
    fn default() -> Self {
        Self { clip: None, time: 0.0, speed: 1.0, looped: true, fade_from: None, fade_t: 1.0, fade_dur: 0.2, last: None }
    }
}

impl ClipPlayer {
    /// Switch to `clip` (no-op if it is already playing): restarts at 0 and
    /// cross-fades over `fade` seconds.
    pub fn play(&mut self, clip: usize, fade: f32, looped: bool) {
        if self.clip == Some(clip) {
            self.looped = looped;
            return;
        }
        self.clip = Some(clip);
        self.time = 0.0;
        self.looped = looped;
        self.crossfade(fade);
    }

    /// Start a cross-fade from whatever was shown last.
    pub fn crossfade(&mut self, fade: f32) {
        if let Some(l) = &self.last {
            self.fade_from = Some(l.clone());
            self.fade_t = 0.0;
            self.fade_dur = fade.max(1e-3);
        }
    }

    pub fn fading(&self) -> bool {
        self.fade_t < 1.0
    }

    /// Advance by `dt` and evaluate. `src` is the pose to show (from a clip
    /// or anything else); the player only adds the fade and remembers it.
    pub fn finish(&mut self, dt: f32, mut pose: LocalPose) -> LocalPose {
        if let Some(from) = &self.fade_from {
            self.fade_t = (self.fade_t + dt / self.fade_dur).min(1.0);
            let s = self.fade_t * self.fade_t * (3.0 - 2.0 * self.fade_t);
            let mut p = from.clone();
            p.blend_to(&pose, s);
            pose = p;
            if self.fade_t >= 1.0 {
                self.fade_from = None;
            }
        }
        self.last = Some(pose.clone());
        pose
    }

    /// Advance the clock and sample the current clip (rest-free: caller
    /// passes a scratch pose sized for the skeleton).
    pub fn update(&mut self, dt: f32, clips: &[Clip], out: &mut LocalPose) -> bool {
        self.time += dt * self.speed;
        let Some(c) = self.clip.and_then(|c| clips.get(c)) else { return false };
        c.sample(self.time, self.looped, out);
        true
    }

    /// Normalised progress of the current clip (unwrapped for loops).
    pub fn progress(&self, clips: &[Clip]) -> f32 {
        self.clip.and_then(|c| clips.get(c)).map(|c| self.time / c.duration().max(1e-3)).unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::super::import::RawTrack;
    use super::super::skel::Joint;
    use super::*;

    fn two_joint() -> Skel {
        Skel::new(
            vec![
                Joint { name: "Hips".into(), parent: None, rest: Trs { t: Vec3::Y, ..Default::default() } },
                Joint { name: "Spine".into(), parent: Some(0), rest: Trs { t: Vec3::Y * 0.2, ..Default::default() } },
            ],
            vec![Mat4::IDENTITY; 2],
        )
    }

    #[test]
    fn clip_sampling_interpolates_and_loops() {
        let sk = two_joint();
        let q1 = Quat::from_rotation_y(1.0);
        let raw = RawClip {
            name: "turn".into(),
            duration: 1.0,
            tracks: vec![
                RawTrack { joint: 1, kind: TrackKind::R, times: vec![0.0, 1.0], values: vec![Quat::IDENTITY.to_array(), q1.to_array()], step: false },
                // hips walk 2 m forward (root motion) while bobbing
                RawTrack { joint: 0, kind: TrackKind::T, times: vec![0.0, 0.5, 1.0], values: vec![[0.0, 1.0, 0.0, 0.0], [0.0, 0.9, 1.0, 0.0], [0.0, 1.0, 2.0, 0.0]], step: false },
            ],
        };
        // linear/slerp track sampling
        let mid = Quat::from_array(raw.tracks[0].sample(0.5));
        assert!(mid.angle_between(Quat::from_rotation_y(0.5)) < 1e-4);
        let c = Clip::bake(&raw, &sk, &sk, 30.0);
        assert_eq!(c.frames, 31);
        let mut p = LocalPose::rest(&sk);
        c.sample(0.25, false, &mut p);
        assert!(p.rot[1].angle_between(Quat::from_rotation_y(0.25)) < 1e-3, "{:?}", p.rot[1]);
        // root motion removed: z stays put, the bob stays
        c.sample(0.5, false, &mut p);
        assert!(p.hips.z.abs() < 1e-3 && (p.hips.y - 0.9).abs() < 1e-3, "{}", p.hips);
        // looping wraps
        let mut q = LocalPose::rest(&sk);
        c.sample(1.25 + c.duration() * 0.0, true, &mut q);
        let mut r = LocalPose::rest(&sk);
        c.sample(0.25, true, &mut r);
        assert!(q.rot[1].angle_between(r.rot[1]) < 2e-2);
    }

    #[test]
    fn player_crossfades_from_last_pose() {
        let sk = two_joint();
        let mut pl = ClipPlayer::default();
        let a = LocalPose::rest(&sk);
        let mut b = a.clone();
        b.rot[1] = Quat::from_rotation_x(1.0);
        let _ = pl.finish(0.016, a.clone());
        pl.crossfade(0.2);
        let mid = pl.finish(0.1, b.clone());
        let ang = mid.rot[1].angle_between(Quat::IDENTITY);
        assert!(ang > 0.2 && ang < 0.8, "{ang}");
        let end = pl.finish(0.2, b.clone());
        assert!(end.rot[1].angle_between(b.rot[1]) < 1e-4);
    }
}
