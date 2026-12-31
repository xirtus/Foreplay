//! The skin of a wolf's muzzle that its muscles move: the upper lip goes up over the teeth and
//! the nose wrinkles behind it, the corners of the mouth are drawn back or forward, the lower
//! lip goes down.
//!
//! Which movements there are is from the coding systems for the faces of dogs and wolves
//! (action units 109+110, 12, 116 and 118). How far the skin goes is by eye, after what shows
//! of the teeth: a snarling wolf bares the whole of its fangs and the gum over them.

use crate::coat::smooth;
use crate::plan::{Bone, Plan, bone};
use crate::wild_coat::Wild;
use bevy_math::{Quat, Vec3, vec3};

/// How a muzzle is drawn, left and right: 0 at rest, 1 as far as it goes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Grin {
    /// The upper lip up, with the wrinkles beside the nose.
    pub snarl: [f32; 2],
    /// The corner of the mouth back, or forward if below 0.
    pub corner: [f32; 2],
    /// The lower lip down.
    pub lower: [f32; 2],
}

/// Bones of a muzzle: left and right each the upper lip, the corner and the lower lip.
pub(crate) const MUZZLE: usize = 2 * EACH;
pub(crate) const EACH: usize = 3;

/// Where they are and where they go, in the millimetres of the wolf's skull that the teeth are
/// from: out, ahead, up.
const LIP: [Vec3; 2] = [vec3(22.0, -26.0, 2.0), vec3(3.5, -5.0, 17.0)];
const CORNER_GOES: Vec3 = vec3(3.0, -15.0, 4.0);
/// And how far forward beside that.
const FORWARD: f32 = 0.6;
const LOWER: [Vec3; 2] = [vec3(17.0, -30.0, -6.0), vec3(1.5, 2.0, -7.0)];

/// A bear shows its upper fangs only with its mouth wide open: from which angle on, to which,
/// and how far its lip is up then. After two living ones, by eye.
const BEARS: [f32; 3] = [0.65, 0.95, 0.75];

/// The wrinkles between nose and eyes: their middle and how far they reach, the way from one
/// to the next, how far that is and how high they stand.
const FOLDS: Vec3 = vec3(14.0, -42.0, 36.0);
const FOLDS_WIDE: Vec3 = vec3(1.0, 30.0, 17.0);
const FOLDS_WAY: Vec3 = vec3(0.25, -0.86, 0.45);
const FOLDS_APART: f32 = 15.0;
const FOLDS_HIGH: f32 = 7.5;

/// The bones, by where such a place is and which way such a move goes, in metres. `corner` is
/// the corner of the mouth, on the left.
pub(crate) fn bones(at: &dyn Fn(Vec3) -> Vec3, way: &dyn Fn(Vec3) -> Vec3, corner: Vec3) -> Vec<Bone> {
    let other = |v: Vec3, side: f32| vec3(v.x * side, v.y, v.z);
    let mut out = Vec::with_capacity(MUZZLE);
    for side in [1.0, -1.0] {
        for (from, goes) in [(LIP[0], LIP[1]), (corner, CORNER_GOES), (LOWER[0], LOWER[1])] {
            let head = at(other(from, side));
            out.push(Bone { parent: Some(bone::HEAD), head, tail: head + way(other(goes, side)) });
        }
    }
    out
}

/// How much of what the skull and the jaw carry at a place goes with the lips instead: the
/// upper lip's share of the skull's, the corner's of both, the lower lip's of the jaw's.
/// `m` is the place, `over` how far above the line between the lips, `ahead` how far ahead of
/// their corner, `low` how much of the skin there is the jaw's; millimetres of that skull.
pub(crate) fn shares(m: Vec3, over: f32, ahead: f32, low: f32) -> [f32; EACH] {
    // From the front all along the fangs, and out before the corner.
    let along = smooth(8.0, 42.0, ahead);
    let lip = along * smooth(46.0, 6.0, over);
    // Under the nose the lip is bound to the gum: it goes up less.
    let lip = lip * (0.55 + 0.45 * smooth(0.0, 14.0, m.x.abs()));
    let lower = along * smooth(-26.0, -5.0, over);
    let d = vec3(0.0, ahead, over) / 34.0;
    // Where skin goes half with the jaw the corner is, however wide the mouth.
    let corner = (4.0 * low * (1.0 - low)).clamp(0.0, 1.0) * (-d.length_squared()).exp();
    [lip, corner, lower]
}

/// How high the skin stands in wrinkles there with the lip all the way up, in the same
/// millimetres.
pub(crate) fn wrinkle(m: Vec3) -> f32 {
    let d = (m - FOLDS) / FOLDS_WIDE;
    let on = (-(d.y * d.y + d.z * d.z)).exp();
    let bent = m.dot(FOLDS_WAY) + 0.012 * (m.x - 12.0).powi(2);
    // Round backs, narrow valleys.
    let wave = 1.0 - 2.0 * (1.0 - (std::f32::consts::PI * bent / FOLDS_APART).sin().abs()).powi(2);
    FOLDS_HIGH * on * wave
}

impl Plan {
    /// Lays the lips so in a pose whose jaw is set.
    pub(crate) fn grins(&self, pose: &mut [(Quat, Vec3)], grin: &Grin) {
        let (Some(first), Some(jaw)) = (self.first_muzzle(), self.jaw()) else { return };
        let on = |id: usize, p: Vec3| pose[id].1 + pose[id].0 * (p - self.bones[id].head);
        let half = pose[bone::HEAD].0.slerp(pose[jaw].0, 0.5);
        let mut grin = *grin;
        if self.skin.wild == Some(Wild::Bear) {
            let up = BEARS[2] * smooth(BEARS[0], BEARS[1], pose[bone::HEAD].0.angle_between(pose[jaw].0));
            grin.snarl = grin.snarl.map(|s| s.max(up));
        }
        let mut new = [(Quat::IDENTITY, Vec3::ZERO); MUZZLE];
        for (k, to) in new.iter_mut().enumerate() {
            let (side, what) = (k / EACH, k % EACH);
            let b = self.bones[first + k];
            let goes = b.tail - b.head;
            *to = match what {
                0 => (pose[bone::HEAD].0, on(bone::HEAD, b.head + goes * grin.snarl[side])),
                1 => {
                    let far = grin.corner[side];
                    let far = if far < 0.0 { FORWARD * far } else { far };
                    (half, 0.5 * (on(bone::HEAD, b.head) + on(jaw, b.head)) + half * goes * far)
                }
                _ => (pose[jaw].0, on(jaw, b.head + goes * grin.lower[side])),
            };
        }
        pose[first..first + MUZZLE].copy_from_slice(&new);
    }
}
