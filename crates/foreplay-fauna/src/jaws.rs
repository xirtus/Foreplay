//! Jaws that open. The skin of a face is grown with its mouth shut; here it is
//! cut along the lips, and behind them lie gums, teeth, palate and tongue.
//!
//! Only for the cats whose heads were solved from photographs, because their
//! lips and their skull are known to the millimetre: see [`Plan::with_jaws`].

use crate::cat_coat::Cat;
use crate::coat::{Skin, smooth};
use crate::dog_jaws::{self, Lie, Soft};
use crate::flesh::{Body, Vertex, field, lie};
use crate::gait::Glance;
use crate::plan::{Bone, Flesh, Plan, bone};
use crate::skeleton::cast;
use crate::slits::{Own, REACHES};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::collections::HashMap;

/// The line between the lips, in the lion's millimetres: out, ahead, up, from the
/// middle to the corner. [`crate::lion_coat::droop`] is taken off its height.
const LIPS: [[f32; 3]; 5] = [[0.0, 12.0, -5.0], [26.0, 9.0, -8.5], [46.0, -6.0, -15.0], [62.0, -40.0, -21.5], [60.0, -92.0, -29.8]];

/// Gums, palate and the inside of the cheeks.
const PINK: Vec3 = vec3(0.40, 0.150, 0.150);

/// The bare lips.
const BLACK: Vec3 = vec3(0.013, 0.010, 0.010);

/// How the lips turn inwards, in the lion's millimetres: in, up. The upper one only
/// rolls over its edge. The lower one stands up behind it, black and bare: that is the
/// band one sees round the open mouth of every cat, and nothing of it with the mouth shut.
const UPPER: [[f32; 2]; 7] = [[0.0, 0.0], [1.2, -1.6], [3.4, -2.0], [6.0, 0.0], [8.5, 4.0], [11.0, 9.0], [14.0, 14.0]];
const LOWER: [[f32; 2]; 7] = [[0.0, 0.0], [0.8, 3.6], [2.4, 6.8], [5.0, 7.8], [8.0, 5.6], [11.0, -1.0], [15.0, -12.0]];

/// Steps from the lips to the back of the mouth.
const DEEP: usize = 11;

/// The corner of an open mouth is round: the lips hang together over this much of them.
const APART: f32 = 60.0;

/// How much larger the lion's face is than the mountain lion's, whose skull the teeth are.
const LION: f32 = 1.74;

/// And than that of the wolf whose skull the dogs' teeth are from: by the length of both
/// skulls.
const DOG: f32 = 1.3;

/// The gums of a cat, above and below.
const CAT_GUMS: [&[Soft]; 2] = [
    &[([2.0, -3.5, 8.8], [12.0, -6.0, 9.5], 5.0, 5.5, 1.0), ([12.0, -6.0, 9.5], [19.0, -12.0, 10.0], 5.5, 8.0, 1.0), ([19.0, -12.0, 10.0], [25.0, -32.0, 10.5], 8.0, 5.8, 1.0), ([25.0, -32.0, 10.5], [29.5, -58.0, 11.5], 5.8, 5.8, 1.0)],
    &[([2.0, -5.0, -14.5], [12.0, -5.5, -15.0], 4.6, 6.5, 1.0), ([12.0, -5.5, -15.0], [20.0, -36.0, -15.5], 6.5, 5.0, 1.0), ([20.0, -36.0, -15.5], [22.5, -45.0, -12.5], 5.0, 3.4, 1.0)],
];

const CAT_TONGUE: [Soft; 4] = [([0.0, -84.0, -4.0], [0.0, -64.0, -2.5], 6.0, 9.5, 1.6), ([0.0, -64.0, -2.5], [0.0, -40.0, -3.5], 9.5, 7.5, 1.8), ([0.0, -40.0, -3.5], [0.0, -20.0, -6.0], 7.5, 5.0, 2.1), ([0.0, -20.0, -6.0], [0.0, -13.0, -6.5], 5.0, 3.6, 2.4)];

/// How dull its teeth are.
const TOOTH: f32 = 0.22;

/// The face of one cat, between its millimetres and the lion's and its own metres.
struct Map<'a> {
    plan: &'a Plan,
    who: Who,
    /// The line between the lips.
    lips: Vec<Vec3>,
    hinge: Vec3,
    /// How long one of its millimetres is.
    mm: f32,
}

/// Whose skull the teeth stand in.
#[derive(Clone, Copy)]
enum Who {
    Cat(Cat),
    Dog(Lie),
}

impl<'a> Map<'a> {
    fn new(plan: &'a Plan) -> Option<Self> {
        let (who, mm) = if let Some(who) = plan.masked() {
            let f = who.face();
            let b = plan.bones[bone::HEAD];
            (Who::Cat(who), (b.head - b.tail).length() / (Vec3::from_array(Plan::poll(f)) - Vec3::from_array(f.tip)).length())
        } else {
            let lie = plan.dog_skull()?;
            (Who::Dog(lie), lie.mm)
        };
        let mut it = Self { plan, who, lips: LIPS.map(Vec3::from_array).to_vec(), hinge: Vec3::ZERO, mm };
        if let Who::Dog(_) = who {
            it.lips = plan.lip_line().into_iter().map(|p| it.lion(p)).collect();
        }
        it.hinge = it.lion(it.metres(it.skull(it.turns()[0])));
        Some(it)
    }

    /// Where the jaw turns, and its other end, on the skull its teeth are from.
    fn turns(&self) -> [[f32; 3]; 2] {
        match self.who {
            Who::Cat(_) => [[0.0, -129.0, 16.0], [0.0, -5.0, -20.0]],
            Who::Dog(_) => [dog_jaws::HINGE, dog_jaws::CHIN],
        }
    }

    fn own(&self, p: Vec3) -> Vec3 {
        match self.who {
            Who::Cat(who) => Skin::face_mm(p, &self.plan.bones, 1.0, who.face()),
            Who::Dog(lie) => lie.own(p),
        }
    }

    fn lion(&self, p: Vec3) -> Vec3 {
        let own = self.own(p);
        let own = vec3(own.x.abs(), own.y, own.z);
        match self.who {
            Who::Cat(who) => crate::mask::as_lion(crate::mask::of(who), own),
            Who::Dog(_) => own * DOG,
        }
    }

    /// A direction in its own millimetres, in the animal's metres.
    fn way(&self, d: Vec3) -> Vec3 {
        match self.who {
            Who::Cat(who) => Skin::face_way(d, &self.plan.bones, who.face()),
            Who::Dog(lie) => lie.way(d),
        }
    }

    /// A place on the skull its teeth are from, on its own.
    fn skull(&self, p: [f32; 3]) -> Vec3 {
        match self.who {
            Who::Cat(who) => Vec3::from_array(who.face().skull(p)),
            Who::Dog(_) => Vec3::from_array(p),
        }
    }

    /// How large its face is beside that skull's, and the lion's beside that.
    fn sizes(&self) -> [f32; 2] {
        match self.who {
            Who::Cat(who) => [who.face().iris[0] / crate::cats::PUMA.iris[0], LION],
            Who::Dog(_) => [1.0, DOG],
        }
    }

    fn droop(&self, x: f32) -> f32 {
        match self.who {
            Who::Cat(who) => crate::lion_coat::droop(who, x),
            Who::Dog(_) => 0.0,
        }
    }

    /// From its own millimetres.
    fn metres(&self, p: Vec3) -> Vec3 {
        match self.who {
            Who::Cat(who) => {
                let f = who.face();
                self.plan.bones[bone::HEAD].tail + Skin::face_way(p - Vec3::from_array(f.tip), &self.plan.bones, f) * self.mm
            }
            Who::Dog(lie) => lie.metres(p),
        }
    }

    /// One of the lion's millimetres on this animal.
    fn lion_mm(&self) -> f32 {
        let [k, lion] = self.sizes();
        self.mm * k / lion
    }

    /// How far above the line between the lips, and how far ahead of the corner of
    /// the mouth. Behind it the line goes on to the hinge.
    fn over(&self, m: Vec3) -> (f32, f32) {
        let corner = self.lips[self.lips.len() - 1];
        let ahead = m.y - corner.y;
        let line = if ahead < 0.0 {
            let end = corner.z - self.droop(corner.x);
            end + (self.hinge.z - end) * (ahead / (self.hinge.y - corner.y)).min(1.0)
        } else {
            // (Beside a bend both its sides count, or the line would jump there.)
            let mut sum = (0.0, 0.0);
            for w in self.lips.windows(2) {
                let [a, b] = [w[0], w[1]];
                let (d, p) = ((b - a).truncate(), (m - a).truncate());
                let t = (p.dot(d) / d.length_squared()).clamp(0.0, 1.0);
                let far = (p - d * t).length();
                let much = (-0.7 * far).exp();
                sum = (sum.0 + much, sum.1 + much * (a.z + (b.z - a.z) * t));
            }
            sum.1 / sum.0.max(1e-30) - self.droop(m.x)
        };
        (m.z - line, ahead)
    }

    /// How far the lips have come apart so far ahead of the corner of the mouth, where
    /// they hang together: 0 to 1.
    fn apart(ahead: f32) -> f32 {
        // They part at once, and in a round bow.
        let t = (ahead / APART).clamp(0.0, 1.0);
        t * (2.0 - t)
    }

    /// How much of the lower jaw there is in a place on the face.
    fn jaw(&self, m: Vec3) -> f32 {
        let (over, ahead) = self.over(m);
        // Behind the corner the cheek stretches, further back over a wider place.
        let half = 9.0 - 0.45 * ahead.min(0.0);
        let cheek = smooth(half, -half, over) * smooth(self.hinge.y - 5.0, self.hinge.y + 75.0, m.y);
        let lip = if over < 0.0 { 1.0 } else { 0.0 };
        cheek + (lip - cheek) * Self::apart(ahead)
    }
}

/// So much of what hangs on the skull goes with the jaw instead.
fn give(v: &mut Vertex, jaw: u8, part: f32) {
    let Some(at) = v.bones.iter().zip(v.weights).position(|(&b, w)| b as usize == bone::HEAD && w > 0.0) else { return };
    let much = v.weights[at] * part;
    if much <= 0.0 {
        return;
    }
    let free = (0..4).filter(|&i| i != at).min_by(|&a, &b| v.weights[a].total_cmp(&v.weights[b])).unwrap_or(3);
    v.weights[at] += v.weights[free] - much;
    (v.bones[free], v.weights[free]) = (jaw, much);
}

/// With how many others each corner of a mesh hangs together over such faces.
fn together(count: usize, faces: impl Iterator<Item = [u32; 3]>) -> Vec<usize> {
    let mut up: Vec<u32> = (0..count as u32).collect();
    fn top(up: &mut [u32], mut i: u32) -> u32 {
        while up[i as usize] != i {
            up[i as usize] = up[up[i as usize] as usize];
            i = up[i as usize];
        }
        i
    }
    for t in faces {
        for k in [1, 2] {
            let (a, b) = (top(&mut up, t[0]), top(&mut up, t[k]));
            up[a as usize] = b;
        }
    }
    let of: Vec<u32> = (0..count as u32).map(|i| top(&mut up, i)).collect();
    let mut many = vec![0; count];
    of.iter().for_each(|&o| many[o as usize] += 1);
    of.iter().map(|&o| many[o as usize]).collect()
}

fn between(a: &Vertex, b: &Vertex, t: f32) -> Vertex {
    let near = if t < 0.5 { a } else { b };
    Vertex {
        pos: a.pos.lerp(b.pos, t),
        normal: a.normal.lerp(b.normal, t).normalize_or(a.normal),
        colour: a.colour.lerp(b.colour, t),
        rough: a.rough + (b.rough - a.rough) * t,
        hair: a.hair + (b.hair - a.hair) * t,
        ..*near
    }
}

impl Plan {
    /// The same animal with a lower jaw that opens, for one that bites: see
    /// [`crate::Walker::gape`]. The cats and the wolves have one, and lids that
    /// shut with it; others stay as they are.
    #[must_use]
    pub fn with_jaws(&self) -> Self {
        let mut out = self.clone();
        if self.jaw().is_none()
            && let Some(map) = Map::new(self)
        {
            if self.masked().is_some() {
                self.eye_bones(&mut out.bones);
                self.looks(&map, &mut out.bones);
            } else {
                out = out.with_lids();
                out.flesh.extend(self.filled());
            }
            let [head, tail] = map.turns().map(|p| map.metres(map.skull(p)));
            out.bones.push(Bone { parent: Some(bone::HEAD), head, tail });
        }
        out
    }

    /// The bone of its lower jaw, if it opens: always the last one.
    #[must_use]
    pub fn jaw(&self) -> Option<usize> {
        let last = self.bones.len() - 1;
        let b = self.bones[last];
        // (A lid is the other thing that may stand last.)
        let long = b.head.distance(b.tail) > 3.0 * self.eye_radius;
        (last >= bone::LEGS && long && (self.masked().is_some() || crate::ways::sits(self.name).is_some()) && b.parent == Some(bone::HEAD)).then_some(last)
    }

    /// The same animal with eyes that move in their sockets, lids that shut, and a brow that
    /// goes up where it has the muscle: it blinks and looks about, and shuts its eyes when it
    /// sleeps. For one that is seen close by. Cats get all that
    /// [with their jaws](Self::with_jaws); crocodiles stay as they are.
    #[must_use]
    pub fn with_lids(&self) -> Self {
        let mut out = self.clone();
        if self.has_lids() && self.first_lid().is_none() {
            self.eye_bones(&mut out.bones);
            for side in [1.0, -1.0] {
                self.lids(side, &mut out.bones);
            }
        }
        out
    }

    /// Those whose faces have nothing else that moves, but for the jaw of a wolf. (Those
    /// of crocodiles shut in another way.)
    fn has_lids(&self) -> bool {
        use foreplay_motion::animal::land::{ALLIGATOR, CROCODILE};
        self.masked().is_none() && !matches!(crate::ways::of(self.name), None | Some(CROCODILE | ALLIGATOR))
    }

    /// The first of those bones: left and right each three for the lids.
    fn first_lid(&self) -> Option<usize> {
        let first = self.jaw().unwrap_or(self.bones.len()).checked_sub(2 * LIDS).filter(|&k| k > self.legs[3].foot)?;
        let b = self.bones[first];
        (self.has_lids() && b.parent == Some(bone::HEAD) && b.head.distance(b.tail) < 3.0 * self.eye_radius).then_some(first)
    }

    /// The first bone of what moves in its face, cat or dog: those are always the last.
    pub(crate) fn first_of_face(&self) -> Option<usize> {
        self.first_socket().or(self.jaw())
    }

    /// The first bone of what moves in and over its sockets: the left and the right ball,
    /// then the left and the right brow. The lids come right after.
    pub(crate) fn first_socket(&self) -> Option<usize> {
        self.first_look().or(self.first_lid()).map(|k| k - SOCKETS)
    }

    fn eye_bones(&self, bones: &mut Vec<Bone>) {
        let head = Some(bone::HEAD);
        for (eye, side) in self.eyes.into_iter().zip([1.0, -1.0]) {
            bones.push(Bone { parent: head, head: eye, tail: eye + self.eye_axes(side)[2] * self.eye_radius });
        }
        for (eye, side) in self.eyes.into_iter().zip([1.0, -1.0]) {
            let [nose, up, gaze] = self.brow_axes(side);
            let at = eye + (nose * BROW.x + up * BROW.y) * self.eye_radius;
            bones.push(Bone { parent: head, head: at, tail: at + (nose * BROW_GOES.x + up * BROW_GOES.y + gaze * BROW_GOES.z) * self.eye_radius });
        }
    }

    /// Towards the nose, up on the skull, and out, for the brow. The slit may lie askew.
    fn brow_axes(&self, side: f32) -> [Vec3; 3] {
        let gaze = self.look_way(side);
        let b = self.bones[bone::HEAD];
        let ahead = (b.tail - b.head).normalize();
        let up = lie(lie(Vec3::Y, ahead), gaze);
        [lie(lie(ahead, gaze), up), up, gaze]
    }

    /// How far the skin at a place goes with the brow over an eye: most over the inner
    /// corner, and on into the forehead further than sideways.
    fn with_brow(&self, k: usize, [nose, up, gaze]: [Vec3; 3], pos: Vec3) -> f32 {
        let d = (pos - self.eyes[k]) / self.eye_radius;
        let p = vec2(d.dot(nose), d.dot(up)) - BROW;
        if d.dot(gaze) < -1.5 || d.length() > 5.0 {
            return 0.0;
        }
        let wide = if p.y > 0.0 { BROW_WIDE.y } else { BROW_WIDE.z };
        let far = (p / vec2(BROW_WIDE.x, wide)).length();
        // Both sides' brows leave the middle of the forehead where it is.
        smooth(1.0, 0.0, far) * smooth(0.0, 0.8, d.dot(up)) * smooth(0.0, 0.7, pos.x.abs() / self.eye_radius)
    }

    /// Hands the balls to their bones.
    fn balled(&self, body: &mut Body) {
        let Some(first) = self.first_socket() else { return };
        for k in 0..body.eyes.len() {
            let on = first + usize::from(body.eyes[k].at.x < 0.0);
            body.eyes[k].bone = on;
            for i in body.eyes[k].indices.clone() {
                let v = &mut body.vertices[body.indices[i] as usize];
                (v.bones, v.weights) = ([on as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
            }
        }
    }

    /// Both lids of an eye turn about its ball: a bone for the upper, one for the lower, and
    /// one that goes half as far as the upper. Skin that is blended between two places so
    /// far apart would cut through the ball. They are as long as the lids are apart at
    /// most: an eye radius for each radian.
    fn lids(&self, side: f32, bones: &mut Vec<Bone>) {
        let eye = self.eyes[usize::from(side < 0.0)];
        let [nose, ..] = self.eye_axes(side);
        let slit = self.apart().iter().map(|e| e[1] - e[0]).fold(0.0, f32::max);
        for _ in 0..LIDS {
            bones.push(Bone { parent: Some(bone::HEAD), head: eye, tail: eye + nose * side * self.eye_radius * slit });
        }
    }

    /// How much of the skin at a place goes with the bones of the lids over it, in their
    /// order. `apart` as from [`Self::apart`].
    fn with_lid(&self, k: usize, axes: [Vec3; 3], pos: Vec3, apart: &Apart) -> [f32; LIDS] {
        let [nose, up, gaze] = axes;
        let d = (pos - self.eyes[k]) / self.eye_radius;
        // The slits of some are far longer than the ball is wide.
        let own = Own::of(self);
        let near = own.map_or_else(|| smooth(LIDS_WIDE, 1.15, d.length()), |own| smooth(2.2, 0.35, own.beside(d.dot(nose), d.dot(up))));
        if d.dot(gaze) <= -0.3 || d.length() >= LIDS_WIDE.max(REACHES * 1.6) || near <= 0.0 {
            return [0.0; LIDS];
        }
        let along = if own.is_some() { (d.dot(nose) / REACHES).clamp(-1.0, 1.0) } else { d.normalize_or(gaze).dot(nose) };
        let (at, last) = ((0.5 + 0.5 * along) * (ALONG - 1) as f32, ALONG - 2);
        let i = (at as usize).min(last);
        let [low, high] = [0, 1].map(|n| apart[i][n] + (apart[i + 1][n] - apart[i][n]) * (at - i as f32));
        let most = (self.bones[self.first_lid_of(k)].tail - self.eyes[k]).length() / self.eye_radius;
        // The lids are further apart in the middle than at the corners, and meet everywhere
        // at once. All of that at the slit, less and less where they go over into brow and cheek.
        let turn = f32::atan2(d.dot(up), d.dot(gaze));
        let above = turn > 0.5 * (low + high);
        let mut far = (high - low) / most * near;
        if own.is_some() {
            // What lies between the lids does not go beyond the line on which they meet.
            let [part, way] = if above { [0.75, turn] } else { [0.25, -turn] };
            let meet = low + 0.25 * (high - low);
            far = far.min(((way - if above { meet } else { -meet }) / (part * most)).max(0.0));
        }
        if !above {
            [0.0, far, 0.0]
        } else if far > 0.5 {
            [2.0 * far - 1.0, 0.0, 2.0 - 2.0 * far]
        } else {
            [0.0, 0.0, 2.0 * far]
        }
    }

    /// The upper lid's bone, of the left or the right eye.
    fn first_lid_of(&self, k: usize) -> usize {
        self.first_look().map_or_else(|| self.first_lid().unwrap_or(0) + LIDS * k, |first| first + FACE * k + 2)
    }

    /// Hands the skin round the eyes to the lids of one that has nothing else in its face
    /// that moves.
    fn lidded(&self, body: &mut Body) {
        let (Some(first), Some(socket)) = (self.first_lid(), self.first_socket()) else { return };
        let mut soft = vec![true; body.vertices.len()];
        for i in body.eyes.iter().flat_map(|e| e.indices.clone()) {
            soft[body.indices[i] as usize] = false;
        }
        let axes = [1.0, -1.0].map(|side| self.eye_axes(side));
        let brows = [1.0, -1.0].map(|side| self.brow_axes(side));
        let apart = self.apart();
        for (v, _) in body.vertices.iter_mut().zip(soft).filter(|(_, soft)| *soft) {
            let skull: f32 = v.bones.iter().zip(v.weights).filter(|(b, _)| usize::from(**b) == bone::HEAD).map(|(_, w)| w).sum();
            let k = usize::from(v.pos.distance(self.eyes[1]) < v.pos.distance(self.eyes[0]));
            let mut much = self.with_lid(k, axes[k], v.pos, &apart);
            let d = (v.pos - self.eyes[k]) / self.eye_radius;
            let sinks = Own::of(self).filter(|_| d.length() < REACHES && d.dot(axes[k][2]) > 0.0).map_or(0.0, |own| own.within(d.dot(axes[k][0]), d.dot(axes[k][1])));
            much = much.map(|w| w * (1.0 - sinks));
            let sum = much.iter().sum::<f32>() + sinks;
            let brow = self.with_brow(k, brows[k], v.pos) * (1.0 - sum);
            let sum = sum + brow;
            if skull <= 0.0 || sum <= 0.0 {
                continue;
            }
            let mut all: Vec<(u8, f32)> = v.bones.iter().zip(v.weights).map(|(&b, w)| (b, if usize::from(b) == bone::HEAD { w * (1.0 - sum) } else { w })).collect();
            all.extend(much.iter().enumerate().map(|(n, w)| ((first + LIDS * k + n) as u8, skull * w)));
            all.extend([((socket + 2 + k) as u8, skull * brow), ((socket + k) as u8, skull * sinks)]);
            v.held(all);
        }
    }

    /// The eyes in this pose, `wide` as in [`Self::opens`]: balls, brows and lids.
    pub(crate) fn sees(&self, pose: &mut [(Quat, Vec3)], wide: f32, glance: &Glance) {
        let Some(first) = self.first_socket() else { return };
        let (turn, start) = pose[bone::HEAD];
        let rest = self.bones[bone::HEAD].head;
        let place = |k: usize| start + turn * (self.bones[k].head - rest);
        for (i, side) in [1.0, -1.0].into_iter().enumerate() {
            let [nose, up, gaze] = self.eye_axes(side);
            let across = nose * side;
            let shut = glance.shut[i];
            // The ball, which sinks into its socket behind shut lids.
            let level = if self.levels() { self.levelled(turn, [nose, up, gaze], side) } else { 0.0 };
            let ball = Quat::from_axis_angle(up, glance.looks.x) * Quat::from_axis_angle(across, glance.looks.y) * Quat::from_axis_angle(gaze, level);
            pose[first + i] = (turn * ball, place(first + i) - turn * gaze * if Own::of(self).is_some() { 0.35 } else { SINKS } * self.eye_radius * shut.min(1.0));
            let brow = self.bones[first + 2 + i];
            pose[first + 2 + i] = (turn, place(first + 2 + i) + turn * (brow.tail - brow.head) * glance.brow);
            // The upper lid does most of it, and goes up and down with the ball as long as it
            // is open.
            let open = 1.0 - shut.min(1.0);
            let of = self.first_lid_of(i);
            let slit = (self.bones[of].tail - self.bones[of].head).length() / self.eye_radius;
            let upper = -(0.75 * slit * shut).max(SQUINT[0] * wide) + open * (glance.looks.y + STARE * glance.wide + LIFTS * glance.brow);
            let lower = (0.25 * slit * shut).max(SQUINT[1] * wide) + open * FOLLOWS * glance.looks.y;
            for (k, by) in [upper, lower, 0.5 * upper].into_iter().enumerate() {
                // The inner part of the upper lid goes up with the brow.
                let askew = if k == 1 { 0.0 } else { -side * SLANTS * open * glance.brow };
                // Thick lids slide over the ball more than they roll: turned as far as they
                // go they would show their undersides.
                let rolls = if Own::of(self).is_some() { ROLLS } else { 1.0 };
                let edge = Quat::from_axis_angle(across, if k == 1 { -0.5 } else { 0.5 } * slit) * gaze * THICK * self.eye_radius;
                let slides = Quat::from_axis_angle(across, by) * edge - Quat::from_axis_angle(across, by * rolls) * edge;
                pose[of + k] = (turn * Quat::from_axis_angle(gaze, askew) * Quat::from_axis_angle(across, by * rolls), place(of + k) + turn * slides);
            }
        }
    }

    /// Whether its long pupils stay level as its head goes down.
    fn levels(&self) -> bool {
        use foreplay_motion::animal::land::{CAMEL, DEER, GIRAFFE, HORSE, OX};
        matches!(crate::ways::of(self.name), Some(HORSE | DEER | OX | CAMEL | GIRAFFE))
    }

    /// How far a ball turns about its own gaze to keep its pupil as level as at rest.
    fn levelled(&self, turn: Quat, [nose, up, _]: [Vec3; 3], side: f32) -> f32 {
        let tilt = |sky: Vec3| {
            let flat = vec2(sky.dot(up), sky.dot(nose));
            // One that looks straight up or down has no level.
            flat.normalize_or(Vec2::X) * smooth(0.0, 0.3, flat.length())
        };
        let sky = turn.inverse() * Vec3::Y;
        let (was, now) = (tilt(Vec3::Y), tilt(sky));
        side * (was.angle_to(now) * now.length()).clamp(-LEVELS, LEVELS)
    }

    /// Cuts the lips open and fills the mouth.
    /// What is hard or lies inside is given back: the skin of the face moves without it.
    pub(crate) fn mouthed(&self, body: &mut Body, cell: f32) -> std::ops::Range<usize> {
        let (Some(jaw), Some(map)) = (self.jaw(), Map::new(self)) else { return 0..0 };
        let on = jaw as u8;
        let dog = matches!(map.who, Who::Dog(_));
        let count = body.vertices.len();
        let on_head = |v: &Vertex| v.bones.iter().zip(v.weights).any(|(&b, w)| b as usize == bone::HEAD && w > 0.0);
        // Where each corner of the skin is to the lips.
        let mut lies: Vec<Option<(f32, f32)>> = vec![None; count];
        for (v, lie) in body.vertices.iter().zip(&mut lies).filter(|(v, _)| on_head(v)) {
            let m = map.lion(v.pos);
            *lie = (m.y > map.hinge.y - 10.0).then(|| map.over(m));
        }
        for (v, lie) in body.vertices.iter_mut().zip(&lies) {
            if let &Some((over, ahead)) = lie {
                give(v, on, map.jaw(map.lion(v.pos)));
                if over < 0.0 {
                    // The edge of the lower lip is bare and black, under the hair of the upper.
                    let bare = smooth(-5.0, -2.5, over) * smooth(-6.0, 6.0, ahead);
                    v.colour = v.colour.lerp(BLACK, bare);
                    v.hair *= 1.0 - bare;
                } else if let Who::Dog(lie) = map.who {
                    // So is the inside of an upper lip that hangs over it.
                    let bare = smooth(-0.15, -0.55, v.normal.dot(lie.way(Vec3::Z))) * smooth(11.0, 6.0, over) * smooth(-6.0, 6.0, ahead);
                    v.colour = v.colour.lerp(BLACK, bare);
                    v.hair *= 1.0 - bare;
                }
            }
        }
        // Faces across the lips are cut in two along them, and each edge there has a
        // corner on either lip.
        let mut cuts: HashMap<(u32, u32), [u32; 2]> = HashMap::new();
        let mut rims: Vec<([u32; 2], bool)> = Vec::new();
        let hollow: Vec<bool> = together(count, body.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]])).iter().map(|many| 2 * many < count).collect();
        let mut faces = Vec::with_capacity(body.indices.len());
        let mut whole = Vec::new();
        for t in body.indices.chunks_exact(3) {
            let t = [t[0], t[1], t[2]];
            let l = t.map(|i| lies[i as usize]);
            // A hollow between the jaws, closed off till they open, is no skin.
            if dog && hollow[t[0] as usize] && l[0].is_some() {
                continue;
            }
            let [Some(a), Some(b), Some(c)] = l else {
                faces.extend(t);
                continue;
            };
            let up = [a, b, c].map(|l| l.0 >= 0.0);
            // (What is on the skin's inside, as an eye, never lies across them.)
            if up == [up[0]; 3] {
                faces.extend(t);
                continue;
            }
            if [a, b, c].iter().any(|l| l.1 < 0.0) {
                whole.push(t);
                continue;
            }
            // The one that is alone on its side comes first.
            let k = (0..3).find(|&k| up[(k + 1) % 3] == up[(k + 2) % 3]).unwrap_or(0);
            let [p, q, r] = [t[k], t[(k + 1) % 3], t[(k + 2) % 3]];
            let mut cut = |a: u32, b: u32| {
                *cuts.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    let (a, b) = (a.min(b), a.max(b));
                    let [da, db] = [a, b].map(|i| lies[i as usize].map_or(0.0, |l| l.0));
                    let t = (da / (da - db)).clamp(0.02, 0.98);
                    let v = between(&body.vertices[a as usize], &body.vertices[b as usize], t);
                    let ahead = [a, b].map(|i| lies[i as usize].map_or(0.0, |l| l.1));
                    let apart = 0.5 * Map::apart(ahead[0] + (ahead[1] - ahead[0]) * t);
                    let first = body.vertices.len() as u32;
                    for low in [0.5 - apart, 0.5 + apart] {
                        body.vertices.push(Vertex { bones: [bone::HEAD as u8, on, 0, 0], weights: [1.0 - low, low, 0.0, 0.0], ..v });
                    }
                    [first, first + 1]
                })
            };
            let (x, y) = (cut(p, q), cut(p, r));
            let (own, other) = if up[k] { (0, 1) } else { (1, 0) };
            faces.extend([p, x[own], y[own]]);
            faces.extend([x[other], q, r, x[other], r, y[other]]);
            rims.push(([y[own], x[own]], own == 0));
            rims.push(([x[other], y[other]], other == 0));
        }
        // Behind the corner the skin is whole; where it meets the cut it closes the mouth.
        let mut ends = Vec::new();
        for t in whole {
            let mut round = Vec::with_capacity(6);
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                round.push(a);
                if let Some(&[high, low]) = cuts.get(&(a.min(b), a.max(b))) {
                    let up = lies[a as usize].is_some_and(|l| l.0 >= 0.0);
                    let two = if up { [high, low] } else { [low, high] };
                    round.extend(two);
                    ends.push([two[1], two[0]]);
                }
            }
            for k in 1..round.len() - 1 {
                faces.extend([round[0], round[k], round[k + 1]]);
            }
        }
        // From the lips inwards: over the palate, or over the floor of the mouth.
        let [k, lion] = map.sizes();
        let throat = map.skull(if dog { dog_jaws::THROAT } else { [0.0, -96.0, 0.0] });
        let size = map.mm * k;
        // Skull and skin were measured apart: what would stand out of the lips is
        // moved in behind them.
        let steep = |p: Vec3| {
            let e = 0.5 * size;
            Vec3::from_array([Vec3::X, Vec3::Y, Vec3::Z].map(|d| field(&self.flesh, p + d * e) - field(&self.flesh, p - d * e))).normalize_or_zero()
        };
        let own_way = |v: Vec3| Vec3::from_array([Vec3::X, Vec3::Y, Vec3::Z].map(|d| map.way(d).dot(v)));
        let hidden = |mut p: Vec3, r: f32| {
            for _ in 0..12 {
                let out = field(&self.flesh, p) + r + 1.5 * size;
                if out <= 0.0 {
                    break;
                }
                p -= steep(p) * out.min(4.0 * size);
            }
            p
        };
        // What lies far back in the mouth hangs between the jaws.
        // Like the skin round it, or it would come out of the throat.
        let goes = |at: Vec3| smooth(map.hinge.y + 20.0, map.hinge.y + 85.0, map.lion(map.metres(at)).y);
        let mid = 0.5 * goes(throat);
        let back = |at: Vec3, part: f32| {
            let own = part * goes(at);
            own + (mid - own) * smooth(0.72, 1.0, at.y / throat.y)
        };
        let mut ways: HashMap<u32, u32> = HashMap::new();
        let mut strips = Vec::new();
        // The pads can fold over the lips, and the edge runs in and out of the fold. What
        // lies behind the edge keeps to an even line.
        let mut even: HashMap<u32, Vec3> = rims.iter().flat_map(|(rim, _)| rim.map(|i| (i, map.own(body.vertices[i as usize].pos)))).collect();
        for _ in 0..150 {
            let mut sums: HashMap<u32, (Vec3, f32)> = HashMap::new();
            for (rim, _) in &rims {
                for (i, other) in [(rim[0], rim[1]), (rim[1], rim[0])] {
                    let sum = sums.entry(i).or_default();
                    *sum = (sum.0 + even[&other], sum.1 + 1.0);
                }
            }
            // The two ends stay where they are.
            for (i, (sum, n)) in sums.into_iter().filter(|s| s.1.1 > 1.5) {
                let at = even.entry(i).or_default();
                *at = 0.5 * (*at + sum / n);
            }
        }
        for (rim, upper) in rims {
            let first = rim.map(|i| {
                *ways.entry(i).or_insert_with(|| {
                    let from = body.vertices[i as usize];
                    let own = map.own(from.pos);
                    // At its corner the mouth is no pocket.
                    let open = (2.0 * from.weights[1] - 1.0).abs();
                    let first = body.vertices.len() as u32;
                    let way = (throat - own).with_z(0.0).normalize_or(Vec3::NEG_Y);
                    let turn = if upper { UPPER } else { LOWER };
                    let start = even[&i];
                    let lip = |j: usize| if j == 0 { own } else { start } + (way * turn[j][0] + Vec3::Z * turn[j][1] * (0.25 + 0.75 * open)) * k;
                    let place = |j: usize| {
                        if j < turn.len() {
                            (lip(j), 0.0)
                        } else {
                            let s = (j + 1 - turn.len()) as f32 / (DEEP + 1 - turn.len()) as f32;
                            let bow = (std::f32::consts::PI * s).sin() * if upper { 7.0 } else { -9.0 };
                            (lip(turn.len() - 1).lerp(throat, s) + Vec3::Z * bow * k * open, s)
                        }
                    };
                    for j in 0..=DEEP {
                        let (at, s) = place(j);
                        // Across the way inwards: each strip by itself, so that they shine as one.
                        let on_way = place((j + 1).min(DEEP)).0 - place(j.saturating_sub(1)).0;
                        let (inn, up) = (on_way.dot(way), on_way.z);
                        let out = if upper { way * up - Vec3::Z * inn } else { Vec3::Z * inn - way * up };
                        let share = back(at, from.weights[1]);
                        // Black along the lips, then pink.
                        let edge = if upper { 4.2 } else { 5.4 } + 2.2 * (1.0 - open);
                        let pink = smooth(edge - 0.8, edge + 0.8, j as f32);
                        let wet = (PINK * (1.0 - 0.35 * smooth(0.0, 0.25, s))).lerp(vec3(0.020, 0.005, 0.005), smooth(0.10, 0.70, s).sqrt());
                        body.vertices.push(Vertex {
                            pos: if upper || j < 5 { map.metres(at) } else { hidden(map.metres(at), 1.5 * size) },
                            normal: map.way(out).normalize_or(Vec3::Z),
                            colour: BLACK.lerp(wet, pink),
                            rough: 0.42,
                            hair: 0.0,
                            grain: Vec3::Z,
                            loose: 0.0,
                            bones: [bone::HEAD as u8, on, 0, 0],
                            weights: [1.0 - share, share, 0.0, 0.0],
                        });
                    }
                    first
                })
            });
            strips.push(first);
        }
        // Palate and floor meet at the corners.
        strips.extend(ends.iter().filter_map(|e| Some([*ways.get(&e[0])?, *ways.get(&e[1])?])));
        for first in strips {
            for s in 0..DEEP as u32 {
                let [a, b, c, d] = [first[0] + s, first[1] + s, first[0] + s + 1, first[1] + s + 1];
                faces.extend([a, b, c, b, d, c]);
            }
        }
        body.indices = faces;

        // Gums, teeth and tongue.
        // The fangs of both jaws meet at the line between the lips, whichever way skull and
        // lips were measured.
        // (A dog's skull is laid in by eye and nose, and stays there.)
        let meet = map.over(map.lion(map.metres(map.skull([16.0, -4.0, -4.0])))).0;
        let lift = if dog { 0.0 } else { (-4.0 - meet) * k / lion };
        let wide = if let Who::Dog(lie) = map.who { self.dog_width(&lie) } else { 1.0 };
        let set = |p: [f32; 3], side: f32| {
            let q = map.skull(p);
            map.metres(vec3(q.x * side * wide, q.y, q.z + lift))
        };
        let piece = |id: usize, (a, b, ra, rb, wide): Soft, side: f32| {
            let [(a, ra), (b, rb)] = [(a, ra), (b, rb)].map(|(p, r)| {
                if !dog {
                    return (hidden(set(p, side), r * size), r * size);
                }
                // In a chin thinner than a wolf's they are thinner, and below the lips they
                // stay below them. Where pieces meet they swell: that needs room as well.
                let (mut p, mut r) = (set(p, side), r * size);
                for _ in 0..12 {
                    p = hidden(p, r + size);
                    r = r.min((-field(&self.flesh, p) - 2.5 * size).max(0.3 * r));
                    let above = map.over(map.lion(p)).0 * map.lion_mm() + 0.6 * r;
                    if id == jaw && above > 0.0 {
                        p -= map.way(Vec3::Z).normalize_or(Vec3::Y) * above;
                        r *= 0.96;
                    }
                }
                (p, r)
            });
            Flesh { bone: id, a, b, ra, rb, wide, soft: 3.0 * size, flush: false }
        };
        let mut add = |parts: Vec<Flesh>, cell: f32, colour: &dyn Fn(usize, Vec3) -> Vec3, rough: f32| {
            let first = body.vertices.len();
            // What touches as the mouth is shut must not grow together.
            for id in [bone::HEAD, jaw] {
                let parts: Vec<Flesh> = parts.iter().filter(|f| f.bone == id).copied().collect();
                if parts.is_empty() {
                    continue;
                }
                let part = cast(&parts, cell, self.hip, self.seed, Vec::new());
                let base = body.vertices.len() as u32;
                body.vertices.extend(part.vertices.iter().map(|v| Vertex { colour: colour(id, v.pos), rough, ..*v }));
                body.indices.extend(part.indices.iter().map(|i| i + base));
            }
            first
        };
        let both = |list: &[Soft], id: usize| -> Vec<Flesh> { list.iter().flat_map(|&p| [piece(id, p, 1.0), piece(id, p, -1.0)]).collect() };
        let mut teeth = Vec::new();
        let mut drawn: Vec<(usize, Vec<[Vec3; 2]>, f32)> = Vec::new();
        let all = if dog { dog_jaws::TEETH } else { crate::cat_skull::TEETH };
        let mut from = 0;
        while from < all.len() {
            // A fang is made of pieces, each going on from the last.
            let mut to = from + 1;
            while to < all.len() && all[to].0 == all[to - 1].1 {
                to += 1;
            }
            let mut tooth = all[from..to].to_vec();
            if let [root, crown] = &mut tooth[..] && crown.1[2] > crown.0[2] {
                // Where the jaw bone hides the bow of its root the gum does not: down it goes, in
                // line with what shows.
                let long = (root.1[2] - root.0[2]) / (crown.1[2] - crown.0[2]);
                root.0 = std::array::from_fn(|k| crown.0[k] - (crown.1[k] - crown.0[k]) * long);
            }
            let tooth = &tooth[..];
            from = to;
            // Those of the lower jaw point up.
            let id = if tooth[0].1[2] > tooth[0].0[2] { jaw } else { bone::HEAD };
            // All of it moves together, till no part of it stands out: back rather than
            // inwards, because the fangs stand at the corners of the front.
            let mut by = Vec3::ZERO;
            for _ in 0..40 {
                let mut worst = (0.0, Vec3::ZERO);
                for &(a, b, ra, rb, ..) in tooth {
                    for (p, r) in [(a, ra), (std::array::from_fn(|k| 0.5 * (a[k] + b[k])), 0.5 * (ra + rb)), (b, rb)] {
                        let p = set(p, 1.0) + by;
                        let out = field(&self.flesh, p) + (r + if dog { 1.0 } else { 0.3 }) * size;
                        if out > worst.0 {
                            worst = (out, p);
                        }
                    }
                }
                if worst.0 <= 0.0 {
                    break;
                }
                // (Beside a dog's fangs the lips lie closer.)
                let side = if dog && tooth.len() > 1 { 0.6 } else { 0.05 };
                let way = own_way(steep(worst.1)) * vec3(side, 1.0, 0.6);
                by -= map.way(way.normalize_or(Vec3::Y)) * worst.0.clamp(0.2 * size, 2.0 * size);
            }
            // As the mouth opens the lips draw back from the teeth: each then stands as far out
            // as on the skull.
            let root = map.own(set(tooth[0].0, 1.0) + by);
            // (A dog draws its lips up as well, off teeth that they hide at rest. By eye.)
            let up = (own_way(by) / map.mm).z.abs() + if dog && id != jaw { 9.0 } else { 0.0 };
            let line = tooth.iter().map(|t| [t.0, t.1].map(|p| map.own(set(p, 1.0) + by))).collect();
            drawn.push((id, line, (up / (0.8 * (root.y - map.skull(map.turns()[0]).y))).min(0.16)));
            for &(a, b, ra, rb, wide, _) in tooth {
                let [a, b] = [a, b].map(|p| set(p, 1.0) + by);
                // The small ones in front stand close together.
                let wide = if ra < 3.0 { 1.08 } else { wide };
                teeth.extend([1.0, -1.0].map(|s| Flesh { bone: id, a: a * vec3(s, 1.0, 1.0), b: b * vec3(s, 1.0, 1.0), ra: ra * size, rb: rb * size, wide, soft: 0.5 * size, flush: false }));
            }
        }
        let fine = (0.0009f32.max(0.22 * cell)).min(1.6 * size);
        let ivory = |id: usize, p: Vec3| {
            // Yellower towards the gum.
            let up = map.own(p).z / k * if id == jaw { -1.0 } else { 1.0 };
            vec3(0.70, 0.56, 0.35).lerp(vec3(0.52, 0.33, 0.14), smooth(-1.0, 9.0, up))
        };
        let first = add(teeth, fine, &ivory, TOOTH);
        let [upper, lower]: [&[Soft]; 2] = if dog { [dog_jaws::UPPER_GUMS, dog_jaws::LOWER_GUMS] } else { [CAT_GUMS[0], CAT_GUMS[1]] };
        let mut gums = both(upper, bone::HEAD);
        gums.extend(both(lower, jaw));
        let gum = add(gums, 1.5 * fine, &|_, _| 1.12 * PINK, 0.30);
        let tongue: &[Soft] = if dog { dog_jaws::TONGUE } else { &CAT_TONGUE };
        let [near, far] = if dog { [-70.0, -128.0] } else { [-32.0, -72.0] };
        add(tongue.iter().map(|&p| piece(jaw, p, 1.0)).collect(), 2.0 * fine, &|_, p| {
            // Darker down the throat and along the furrow in its middle.
            let own = map.own(p) / k;
            vec3(0.50, 0.200, 0.205) * (1.0 - 0.93 * smooth(near, far, own.y)) * (1.0 - 0.30 * smooth(3.0, 0.0, own.x.abs()))
        }, 0.45);
        for v in &mut body.vertices[first..gum] {
            let (id, own) = (v.bones[0] as usize, map.own(v.pos));
            // Each tooth goes as one.
            let own = own.with_x(own.x.abs());
            let far = |line: &[[Vec3; 2]]| {
                let to = |[a, b]: &[Vec3; 2]| {
                    let d = *b - *a;
                    own.distance(*a + d * ((own - *a).dot(d) / d.length_squared().max(1e-6)).clamp(0.0, 1.0))
                };
                line.iter().map(to).fold(f32::MAX, f32::min)
            };
            let Some(&(_, _, part)) = drawn.iter().filter(|d| d.0 == id).min_by(|a, b| far(&a.1).total_cmp(&far(&b.1))) else { continue };
            let low = if id == jaw { 1.0 - part } else { part };
            (v.bones, v.weights) = ([bone::HEAD as u8, on, 0, 0], [1.0 - low, low, 0.0, 0.0]);
        }
        // They bend with the skin round them.
        for v in body.vertices[gum..].iter_mut().filter(|v| v.bones[0] == on) {
            let share = back(map.own(v.pos), 1.0);
            (v.bones, v.weights) = ([bone::HEAD as u8, on, 0, 0], [1.0 - share, share, 0.0, 0.0]);
        }
        first..body.vertices.len()
    }

    /// The bones that carry the skin of an opening face: left and right each a cheek, a
    /// pad with its whiskers and the lids. The first two run as far as they
    /// move with the jaws wide open; the lids turn about theirs.
    fn looks(&self, map: &Map, bones: &mut Vec<Bone>) {
        let head = Some(bone::HEAD);
        let size = map.lion_mm();
        for side in [1.0, -1.0] {
            for (at, goes) in [(CHEEK, CHEEK_GOES), (PAD, PAD_GOES)] {
                let at = map.metres(vec3(at.x * side, at.y, at.z) * size / map.mm);
                let goes = map.way(vec3(goes.x * side, goes.y, goes.z)) * size;
                bones.push(Bone { parent: head, head: at, tail: at + goes });
            }
            self.lids(side, bones);
        }
    }

    /// The first bone of its face, if that moves.
    pub(crate) fn first_look(&self) -> Option<usize> {
        self.jaw().filter(|_| self.masked().is_some()).and_then(|j| j.checked_sub(LOOKS)).filter(|&k| k > self.legs[3].foot)
    }

    /// Hands the skin of cheeks, pads and lids to their bones.
    pub(crate) fn faced(&self, body: &mut Body, hard: std::ops::Range<usize>) {
        self.balled(body);
        let (Some(first), Some(map)) = (self.first_look(), Map::new(self)) else { return self.lidded(body) };
        let balls: Vec<std::ops::Range<usize>> = body.eyes.iter().map(|e| e.indices.clone()).collect();
        let mut soft = vec![true; body.vertices.len()];
        soft[hard].fill(false);
        for i in balls.into_iter().flatten() {
            soft[body.indices[i] as usize] = false;
        }
        let axes = [1.0, -1.0].map(|side| self.eye_axes(side));
        let apart = self.apart();
        let jaw = self.jaw().unwrap_or(0);
        // Drawn up, the skin between pad and eye lies in folds across the pull.
        let folds = body.vertices[..body.under.len()].iter().map(|v| {
            let m = map.lion(v.pos);
            let d = (m - FOLDS) / FOLDS_WIDE;
            let on = (-(d.y * d.y + d.z * d.z)).exp() * smooth(4.0, 15.0, m.x);
            let bent = m.dot(FOLDS_WAY) + 0.010 * (m.x - 20.0).powi(2);
            // Round backs, narrow valleys.
            let wave = 1.0 - 2.0 * (1.0 - (std::f32::consts::PI * bent / FOLDS_APART).sin().abs()).powi(2);
            map.lion_mm() * FOLDS_HIGH * on * wave
        });
        body.folds = Some((jaw, folds.collect()));
        for (v, soft) in body.vertices.iter_mut().zip(soft) {
            let on: f32 = v.bones.iter().zip(v.weights).filter(|(b, _)| [bone::HEAD, jaw].contains(&usize::from(**b))).map(|(_, w)| w).sum();
            if !soft || on <= 0.0 {
                continue;
            }
            let (m, x) = (map.lion(v.pos), v.pos.x / map.lion_mm());
            let near = |at: Vec3, wide: Vec3| {
                let d = (m - at) / wide;
                (-(d.y * d.y + d.z * d.z)).exp()
            };
            let mut much = [0.0; LOOKS];
            let cheek = near(CHEEK, CHEEK_WIDE) * smooth(12.0, 44.0, x.abs());
            let pad = near(PAD, PAD_WIDE);
            for (k, left) in [smooth(-14.0, 14.0, x), smooth(14.0, -14.0, x)].into_iter().enumerate() {
                much[FACE * k] = cheek * left;
                much[FACE * k + 1] = pad * left * (1.0 - cheek);
                much[FACE * k + 2..FACE * (k + 1)].copy_from_slice(&self.with_lid(k, axes[k], v.pos, &apart));
            }
            let whole: f32 = much.iter().sum::<f32>().max(1.0);
            let left = 1.0 - much.iter().sum::<f32>() / whole;
            // What goes with the jaw goes on with it: only the skull's share is handed on, and
            // where there is none a move is lost, not a place.
            let skull: f32 = v.bones.iter().zip(v.weights).filter(|(b, _)| usize::from(**b) == bone::HEAD).map(|(_, w)| w).sum();
            let mut all: Vec<(u8, f32)> = v.bones.iter().zip(v.weights).map(|(&b, w)| (b, if usize::from(b) == bone::HEAD { w * left } else { w })).collect();
            all.extend(much.iter().enumerate().map(|(k, w)| ((first + k) as u8, skull * w / whole)));
            v.held(all);
        }
    }

    /// The face of a cat as its jaws open, 0 shut and 1 as wide as they go: the cheeks
    /// spread and the pads are drawn up. (Its eyes [squint](Self::sees).)
    pub(crate) fn opens(&self, pose: &mut [(Quat, Vec3)], wide: f32) {
        let Some(first) = self.first_look() else { return };
        let (turn, start) = pose[bone::HEAD];
        let rest = self.bones[bone::HEAD].head;
        for k in (0..LOOKS).filter(|k| k % FACE < 2) {
            let b = self.bones[first + k];
            pose[first + k] = (turn, start + turn * (b.head - rest + (b.tail - b.head) * wide));
        }
    }
}

/// How far a face has opened with its jaws at this angle, 0 to 1.
pub(crate) fn wide(gape: f32) -> f32 {
    smooth(0.0, crate::gait::WIDE, gape)
}

/// The folds beside the bridge of the nose: their middle and how far they reach, the way
/// from one to the next, how far that is and how high they stand. By eye, as above.
const FOLDS: Vec3 = vec3(28.0, -56.0, 72.0);
const FOLDS_WIDE: Vec3 = vec3(1.0, 34.0, 26.0);
const FOLDS_WAY: Vec3 = vec3(0.35, -0.70, 0.62);
const FOLDS_APART: f32 = 19.0;
const FOLDS_HIGH: f32 = 5.0;

/// Bones of a face besides the jaw.
const LOOKS: usize = 2 * FACE;
const FACE: usize = 2 + LIDS;
/// Of one eye's lids.
const LIDS: usize = 3;
/// How far apart the lids are: the angles from the gaze down to the lower and up to the upper
/// one, in even steps from the outer to the inner side of the ball.
pub(crate) const ALONG: usize = 33;
pub(crate) type Apart = [[f32; 2]; ALONG];

/// Where cheeks and pads are, how far round it the skin goes with them, and where they go,
/// all in the lion's millimetres: out, ahead, up. After photographs of roaring and yawning
/// cats, by eye.
const CHEEK: Vec3 = vec3(62.0, -88.0, -28.0);
const CHEEK_WIDE: Vec3 = vec3(1.0, 54.0, 60.0);
const CHEEK_GOES: Vec3 = vec3(28.0, -24.0, 2.0);
const PAD: Vec3 = vec3(34.0, -8.0, 6.0);
const PAD_WIDE: Vec3 = vec3(1.0, 30.0, 26.0);
const PAD_GOES: Vec3 = vec3(6.0, -7.0, 9.0);

/// How far the skin round an eye goes with its lids, in eye radii, and how far they turn.
const LIDS_WIDE: f32 = 2.6;

/// How much of the way of a thick lid over the ball is a roll, and how far out its edge lies, in
/// radii of the ball.
const ROLLS: f32 = 0.35;
const THICK: f32 = 1.45;
const SQUINT: [f32; 2] = [0.50, 0.30];

/// Bones of balls and brows.
const SOCKETS: usize = 4;
/// The brow, from the middle of the eye towards the nose and up, in eye radii: where it is,
/// how far round it the skin goes along (to either side, up and down), and where it goes at
/// its highest. The muscle draws the skin over the inner corner up and to the middle, where
/// it bunches; how far is by eye, after photographs of dogs.
const BROW: Vec2 = vec2(0.55, 1.75);
const BROW_WIDE: Vec3 = vec3(2.0, 2.8, 2.0);
const BROW_GOES: Vec3 = vec3(0.25, 1.1, 0.7);
/// How far a ball sinks behind shut lids, in its radii; how far a fright draws the upper
/// lid up; and how much of the way the lower lid goes up and down with the ball: guesses.
const SINKS: f32 = 0.05;
const STARE: f32 = 0.16;
/// How far the brow takes the upper lid with it, so that the eye looks larger.
const LIFTS: f32 = 0.14;
const SLANTS: f32 = 0.45;
const FOLLOWS: f32 = 0.4;
/// The eyes of grazing animals turn by as much as 50 degrees each to keep their pupils level
/// (Banks and others 2015, 10.1126/sciadv.1500391).
const LEVELS: f32 = 50.0 * std::f32::consts::PI / 180.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_tooth_stands_out_of_a_shut_mouth() {
        for plan in [Plan::puma(1), Plan::lion(1), Plan::lioness(1), Plan::tiger(1), Plan::leopard(1), Plan::lynx(1), Plan::bobcat(1), Plan::wolf(1), Plan::wolf_male(1)] {
            let plan = plan.with_jaws();
            let mm = Map::new(&plan).expect("its lips are known").mm;
            let body = plan.grow(0.012);
            let teeth: Vec<&Vertex> = body.vertices.iter().filter(|v| v.rough == TOOTH).collect();
            let out = teeth.iter().map(|v| field(&plan.flesh, v.pos) / mm).fold(f32::MIN, f32::max);
            println!("{}: {} corners of teeth, {out:.1} mm out", plan.name, teeth.len());
            assert!(teeth.len() > 500 && out < 1.0, "{}: a tooth stands {out} mm out of its lips", plan.name);
        }
    }
}
