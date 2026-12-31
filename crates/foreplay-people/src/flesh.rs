// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Working muscles and soft flesh together, for a body that moves through the
//! world.
//!
//! [`MuscleRig`] knows what a muscle has to do to hold a pose still.
//! [`MovingMuscles`] adds what moving takes: it watches how each piece of the
//! body speeds up and slows down, so a landing loads the thighs with several
//! times the body's weight and a body in the air weighs nothing. Muscles take
//! time to switch on and longer to let go. [`Flesh`] hands the result to
//! [`Jiggle`] and gives back one move for each point of the skin.
//!
//! ```no_run
//! use bevy_math::Affine3A;
//! use foreplay_people::{Flesh, FleshDrive, Motion, Person};
//!
//! let hero = Person::random(3).unwrap();
//! let mut flesh = Flesh::new(&hero).unwrap(); // seconds: on another thread
//! let dt = 1.0 / 60.0;
//! for frame in 0..60 {
//!     let t = frame as f32 * dt;
//!     let mats = hero.bone_matrices(&Motion::Run.pose(&hero.anatomy, t)).unwrap();
//!     let place = Affine3A::from_translation([0.0, 0.0, 3.0 * t].into());
//!     let mut skin = hero.skin(&mats);
//!     let moved = flesh.step(&mats, &skin, &place, &FleshDrive::default(), dt);
//!     for (p, d) in skin.iter_mut().zip(moved) {
//!         *p = (bevy_math::Vec3::from(*p) + *d).to_array(); // then draw it
//!     }
//! }
//! ```

use bevy_math::{Affine3A, Vec3};
use foreplay_anatomy::pose::Affine;
use foreplay_skin::{BodyMotion, SkinRegion};

use crate::basis::Basis;
use crate::inner_body::BodyScan;
use crate::inner_rig::{InnerRig, affine};
use crate::jiggle::{Jiggle, JiggleDrive};
use crate::living::regions;
use crate::muscles::{Bulge, Flex, Load, MuscleRig, MuscleState};
use crate::person::{Person, PersonError};

/// Seconds a muscle takes to switch on and to let go: the usual values for
/// young adults in muscle models (Thelen 2003, doi 10.1115/1.1531112).
const RISE: f32 = 0.015;
const FALL: f32 = 0.050;
/// Changes of speed are evened out over this long, seconds. GUESS: long enough
/// to hide that games move bodies in steps, shorter than a landing.
const EVEN: f32 = 0.025;
/// Nothing speeds up faster than this, m/s^2: about the hardest landing people
/// walk away from. GUESS.
const HARDEST: f32 = 100.0;
/// Nobody goes this fast from one frame to the next: it is a cut.
const CUT: f32 = 60.0;

/// The muscles of a person who moves.
#[derive(Clone, Debug)]
pub struct MovingMuscles {
    pub rig: MuscleRig,
    /// The body's weights in the world last frame, their speed, and how fast
    /// that changes.
    at: Vec<Vec3>,
    speed: Option<Vec<Vec3>>,
    quickens: Vec<Vec3>,
    states: Vec<MuscleState>,
}

impl MovingMuscles {
    #[must_use]
    pub fn new(rig: MuscleRig) -> Self {
        Self { rig, at: Vec::new(), speed: None, quickens: Vec::new(), states: Vec::new() }
    }

    /// Starts over, for a cut or a teleport.
    pub fn reset(&mut self) {
        self.at.clear();
        self.states.clear();
    }

    /// What each muscle is doing, in the order of [`MuscleRig::strands`].
    #[must_use]
    pub fn states(&self) -> &[MuscleState] {
        &self.states
    }

    /// The muscles `dt` seconds later, in the pose of `mats` (y up) placed in
    /// the world by `place`. `load` is what the pose carries; `None` is a body
    /// that something else carries, such as water.
    pub fn step(&mut self, person: &Person, mats: &[Affine], place: &Affine3A, flex: &Flex, load: Option<&Load>, dt: f32) -> &[MuscleState] {
        let at: Vec<Vec3> = self.rig.weights_at(person, mats).into_iter().map(|p| place.transform_point3(p)).collect();
        let fresh = self.at.len() != at.len() || !(1e-5..=0.25).contains(&dt) || self.at[0].distance(at[0]) > CUT * dt;
        if fresh {
            // The same moment again leaves everything as it was.
            if self.at.len() != at.len() || dt != 0.0 {
                (self.speed, self.quickens) = (None, vec![Vec3::ZERO; at.len()]);
                self.states = self.rig.read_at(person, mats, flex, load, None);
                self.at = at;
            }
            return &self.states;
        }
        let speed: Vec<Vec3> = at.iter().zip(&self.at).map(|(a, b)| (*a - *b) / dt).collect();
        if let Some(was) = &self.speed {
            let share = 1.0 - (-dt / EVEN).exp();
            for (q, (now, was)) in self.quickens.iter_mut().zip(speed.iter().zip(was)) {
                *q = q.lerp((*now - *was) / dt, share).clamp_length_max(HARDEST);
            }
        }
        (self.at, self.speed) = (at, Some(speed));
        let back = place.inverse();
        let felt: Vec<Vec3> = self.quickens.iter().map(|q| back.transform_vector3(*q)).collect();
        let mut now = self.rig.read_at(person, mats, flex, load, Some(&felt));
        self.rig.pace(&mut now, &self.states, dt);
        for ((s, now), was) in self.rig.strands.iter().zip(&mut now).zip(&self.states) {
            // It switches on faster the slacker it is and lets go slower.
            let slow = 0.5 + 1.5 * was.effort;
            let time = if now.effort > was.effort { RISE * slow } else { FALL / slow };
            let effort = was.effort + (now.effort - was.effort) * (1.0 - (-dt / time).exp());
            *now = s.shape(now.stretch, effort);
        }
        self.states = now;
        &self.states
    }
}

/// What the body does, besides its pose.
#[derive(Clone, Copy, Debug)]
pub struct FleshDrive {
    /// What the pose carries; `None` when something else carries the body.
    pub load: Option<Load>,
    /// Effort on purpose, on top of what the pose and the movement need.
    pub flex: Flex,
    /// Breath and the rest, from [`foreplay_skin::Vitals::motion`].
    pub motion: BodyMotion,
}

impl Default for FleshDrive {
    fn default() -> Self {
        Self { load: Some(Load::default()), flex: Flex::default(), motion: BodyMotion::default() }
    }
}

/// One person's muscles and soft layer.
///
/// Hands, feet and the head stay where the pose has them: hands hold things,
/// feet stand on the ground, and cheeks are [`crate::Cheeks`]'s.
#[derive(Clone, Debug)]
pub struct Flesh {
    person: Person,
    pub muscles: MovingMuscles,
    pub jiggle: Jiggle,
    /// How much of the move each point makes.
    share: Vec<f32>,
    bulge: Bulge,
    moved: Vec<Vec3>,
}

impl Flesh {
    /// Fits muscles and fat to `person`. Takes seconds: use another thread.
    ///
    /// # Errors
    /// If the skeleton lacks a bone or a lean copy cannot be built.
    pub fn new(person: &Person) -> Result<Self, PersonError> {
        let rig = MuscleRig::new(person, InnerRig::new(person, BodyScan::builtin())?)?;
        let jiggle = Jiggle::new(person)?;
        let still = |r: SkinRegion| matches!(r, SkinRegion::Hands | SkinRegion::Feet | SkinRegion::Face | SkinRegion::Forehead | SkinRegion::Scalp);
        let mut share: Vec<f32> = regions(Basis::builtin()).iter().map(|&r| f32::from(u8::from(!still(r)))).collect();
        let mut beside = vec![Vec::new(); share.len()];
        for t in person.triangles() {
            for k in 0..3 {
                beside[t[k] as usize].push(t[(k + 1) % 3]);
            }
        }
        // The still parts keep all of theirs: it fades in outside them.
        for _ in 0..6 {
            share = (0..share.len())
                .map(|i| {
                    let near = beside[i].iter().map(|&j| share[j as usize]);
                    share[i].min(near.sum::<f32>() / beside[i].len().max(1) as f32)
                })
                .collect();
        }
        Ok(Self { muscles: MovingMuscles::new(rig), jiggle, share, bulge: Bulge::default(), moved: Vec::new(), person: person.clone() })
    }

    /// Starts over, for a cut or a teleport.
    pub fn reset(&mut self) {
        self.muscles.reset();
        self.jiggle.reset();
    }

    /// How tense the muscle under each point of the skin is, 0..1.
    #[must_use]
    pub fn tension(&self) -> &[f32] {
        &self.bulge.tension
    }

    /// Rigid-part mask: `0.0` on hands/feet/head, fading to `1.0` on soft body.
    #[cfg(feature = "gpu")]
    pub(crate) fn share(&self) -> &[f32] {
        &self.share
    }

    /// The body `dt` seconds later: `mats` and `skin` are its pose (y up,
    /// [`Person::bone_matrices`] and [`Person::skin`]), `place` where that
    /// stands in the world. Gives what to add to `skin`.
    pub fn step(&mut self, mats: &[Affine], skin: &[[f32; 3]], place: &Affine3A, drive: &FleshDrive, dt: f32) -> &[Vec3] {
        self.muscles.step(&self.person, mats, place, &drive.flex, drive.load.as_ref(), dt);
        self.bulge = self.muscles.rig.bulge(mats, self.muscles.states());
        let bones: Vec<Affine> = mats.iter().map(|m| rows(&(*place * affine(m)))).collect();
        let swollen: Vec<[f32; 3]> =
            skin.iter().zip(&self.bulge.offset).map(|(p, b)| place.transform_point3(Vec3::from(*p) + *b).to_array()).collect();
        let felt = JiggleDrive { tension: Some(&self.bulge.tension), motion: drive.motion };
        let now = self.jiggle.step(&bones, &swollen, &felt, dt);
        let back = place.inverse();
        // Differences first: far out in a world the places themselves are coarse.
        self.moved.clear();
        self.moved.extend((0..skin.len()).map(|i| {
            let swing = Vec3::from(now[i]) - Vec3::from(swollen[i]);
            (self.bulge.offset[i] + back.transform_vector3(swing)) * self.share[i]
        }));
        &self.moved
    }
}

fn rows(a: &Affine3A) -> Affine {
    let (m, t) = (a.matrix3, a.translation);
    [0, 1, 2].map(|r| [m.x_axis[r], m.y_axis[r], m.z_axis[r], t[r]])
}
