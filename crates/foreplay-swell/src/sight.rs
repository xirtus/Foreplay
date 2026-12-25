// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Eyes that are seen into, on animals and on people, over the water and under it.
use crate::look::{Bone, Corner, Hung, packed};
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_eyes::{AnimalEye, Eye, EyeAnatomy, EyeRecipe, UvLayout};
use foreplay_fauna::Body;

/// The kind of the first eye a picture knows; the others follow it. A quarter more is for one whose nose is to its right,
/// a half more for a person's, of which only the open part is drawn.
pub const EYE: f32 = 100.0;

/// One of our eyes, number `n` of the picture. Its corners carry what the picture needs to see into
/// it: for a colour the place in the eye's own frame, for a normal its up, a radius long, for a lie its gaze.
/// `e` is its bone, middle, gaze, up and radius; `nose` is above 0 where the nose is on its +x side.
pub(crate) fn set_eye(shape: &EyeAnatomy, n: usize, (bone, at, gaze, up, radius): (usize, Vec3, Vec3, Vec3, f32), nose: f32, hung: &mut Vec<Hung>, tris: &mut Vec<u32>) {
    let ball = shape.outer_mesh(12, 28, UvLayout::default());
    let x = up.cross(gaze).normalize_or(Vec3::X);
    let nose = if nose < 0.0 { -1.0 } else { 1.0 };
    let turn = Mat3::from_cols(x * nose, gaze.cross(x), gaze);
    let first = hung.len() as u32;
    let kind = EYE + n as f32 + if nose < 0.0 { 0.25 } else { 0.0 };
    hung.extend(ball.positions.iter().map(|p| {
        let p = *p / shape.globe_radius;
        Hung { skin: Corner { at: (at + turn * p * radius).to_array(), normal: (up * radius).to_array(), colour: p.to_array(), kind }, bones: [bone as u8, 0, 0, 0], weights: [1.0, 0.0, 0.0, 0.0], grain: packed(gaze) }
    }));
    tris.extend(ball.indices.iter().map(|i| first + i));
}

/// Puts real eyes in place of the plain dark balls of a body, where the picture `knows` them; corners of
/// those it does not know come back.
pub(crate) fn see(body: &Body, knows: &[AnimalEye], hung: &mut Vec<Hung>, tris: &mut Vec<u32>) -> Vec<u32> {
    let mut plain = Vec::new();
    // last first, so that the others keep their place
    let mut eyes: Vec<_> = body.eyes.iter().collect();
    eyes.sort_by_key(|e| std::cmp::Reverse(e.indices.start));
    for e in eyes {
        if let Some(n) = knows.iter().position(|w| *w == e.who) {
            tris.drain(e.indices.clone());
            let gaze = e.gaze.normalize();
            set_eye(&EyeRecipe::animal(e.who, 3).anatomy, n, (e.bone, e.at, gaze, e.up, e.radius), e.up.cross(gaze).z, hung, tris);
        } else {
            plain.extend_from_slice(&body.indices[e.indices.clone()]);
        }
    }
    plain
}

/// An eyeball of a person, from the skull. Only what the lids leave open is drawn: the lids are sheets without
/// thickness, and a whole ball would come through them.
#[derive(Debug)]
pub struct Ball {
    pub at: Vec3,
    pub gaze: Vec3,
    pub radius: f32,
    /// What fills the opening, edge to edge with the lids.
    pub(crate) seen: Vec<Vec3>,
    pub(crate) tris: Vec<u32>,
}

/// Both eyes of a person.
#[derive(Debug)]
pub struct Sight {
    pub eye: Eye,
    pub balls: [Ball; 2],
}

impl Sight {
    /// Both at rest, eye `n` of the picture. What is seen stays with the skull, the third bone; where it
    /// looks is the turn of a bone of its own. Its corners have the way from the ball's middle for a colour.
    #[must_use]
    pub fn corners(&self, n: usize) -> (Vec<Hung>, Vec<u32>) {
        let (mut hung, mut tris) = (Vec::new(), Vec::new());
        for (bone, b) in self.balls.iter().enumerate() {
            let up = (Vec3::Y - b.gaze * b.gaze.y).normalize_or(Vec3::Y) * b.radius;
            let kind = EYE + n as f32 + if b.at.x > 0.0 { 0.75 } else { 0.5 };
            let first = hung.len() as u32;
            hung.extend(b.seen.iter().map(|p| Hung { skin: Corner { at: p.to_array(), normal: up.to_array(), colour: ((*p - b.at) / b.radius).to_array(), kind }, bones: [bone as u8, 2, 0, 0], weights: [1.0, 0.0, 0.0, 0.0], grain: packed(b.gaze) }));
            tris.extend(b.tris.iter().map(|i| first + i));
        }
        (hung, tris)
    }

    /// Those bones when the skull is `at` and turned by `turn` and they look at `to`, as far as eyes turn,
    /// with the small jumps they never stop making.
    #[must_use]
    pub fn bones(&self, at: Vec3, turn: Quat, to: Vec3, time: f32) -> [Bone; 3] {
        let n = (time * 1.4).floor();
        let luck = |k: f32| ((n * 127.1 + k * 311.7).sin() * 43_758.547).rem_euclid(1.0) - 0.5;
        let jump = Vec3::new(luck(1.0), luck(2.0) * 0.5, 0.0) * 0.14;
        let [l, r] = self.balls.each_ref().map(|b| {
            let (c, gaze) = (b.at, b.gaze);
            let p = at + turn * c;
            let want = (turn.inverse() * (to - p)).normalize_or(gaze) + jump;
            // up and down only a little: the lids do not follow
            let x = Vec3::Y.cross(gaze).normalize_or(Vec3::X);
            let ahead = want.dot(gaze).max(0.05);
            let (side, up) = (want.dot(x).atan2(ahead).clamp(-0.42, 0.42), want.dot(gaze.cross(x)).atan2(ahead).clamp(-0.09, 0.13));
            let q = turn * Quat::from_axis_angle(gaze.cross(x), side) * Quat::from_axis_angle(x, -up);
            [q.to_array(), (p - q * c).extend(0.0).to_array()]
        });
        [l, r, [turn.to_array(), at.extend(0.0).to_array()]]
    }
}
