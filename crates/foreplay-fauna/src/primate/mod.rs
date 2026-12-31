//! Apes and monkeys.

pub mod body;
pub mod coat;
pub mod game;
pub mod head;
pub mod inside;
pub mod mouth;
pub mod skull;

use body::{Build, Shape, Stance, hangs, on_knuckles, on_palms, sits};
use bevy_math::Vec3;
use foreplay_eyes::AnimalEye;

/// One kind of them.
#[derive(Clone, Copy, Debug)]
pub struct Kind {
    pub name: &'static str,
    pub shape: Shape,
    pub pelt: coat::Pelt,
    pub sight: AnimalEye,
    pub stands: fn(&Build) -> Stance,
    pub rest: Rest,
}

/// What it rests on in that pose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rest {
    Ground,
    /// A mossy trunk that lies along `z`, its top at nought.
    Trunk,
    /// A bough overhead.
    Bough,
}

impl Kind {
    /// The middle of the bough it hangs from.
    #[must_use]
    pub fn bough(&self) -> Vec3 {
        hangs(&self.shape.build(), GIBBON_EYES, 0.0).1
    }
}

const GIBBON_EYES: [f32; 2] = [0.30, 0.30];

pub const ALL: &[Kind] = &[
    Kind { name: "gorilla", shape: Shape::GORILLA, pelt: coat::gorilla, sight: AnimalEye::Gorilla, stands: |b| on_knuckles(b, [0.05, 0.45], 0.02, 0.0), rest: Rest::Ground },
    Kind { name: "chimpanzee", shape: Shape::CHIMPANZEE, pelt: coat::chimpanzee, sight: AnimalEye::Chimpanzee, stands: |b| on_knuckles(b, [0.21, 0.39], 0.08, 0.20), rest: Rest::Ground },
    Kind { name: "orangutan", shape: Shape::ORANGUTAN, pelt: coat::orangutan, sight: AnimalEye::Orangutan, stands: |b| sits(b, [0.24, 0.33], 0.05, 0.20), rest: Rest::Ground },
    Kind { name: "gibbon", shape: Shape::GIBBON, pelt: coat::gibbon, sight: AnimalEye::Gibbon, stands: |b| hangs(b, GIBBON_EYES, 0.0).0, rest: Rest::Bough },
    Kind { name: "mandrill", shape: Shape::MANDRILL, pelt: coat::mandrill, sight: AnimalEye::Mandrill, stands: |b| on_palms(b, [0.06, 0.40], 0.26, 0.10), rest: Rest::Ground },
    Kind { name: "macaque", shape: Shape::MACAQUE, pelt: coat::macaque, sight: AnimalEye::Macaque, stands: |b| sits(b, [0.15, 0.27], 0.04, 0.42), rest: Rest::Ground },
    Kind { name: "capuchin", shape: Shape::CAPUCHIN, pelt: coat::capuchin, sight: AnimalEye::Capuchin, stands: |b| on_palms(b, [0.05, 0.43], 0.10, 0.50), rest: Rest::Trunk },
];

/// The kind whose name `what` begins with.
#[must_use]
pub fn called(what: &str) -> Option<&'static Kind> {
    ALL.iter().find(|k| what.starts_with(k.name))
}
