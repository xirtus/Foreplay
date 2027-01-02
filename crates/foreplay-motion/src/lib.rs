// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Instinct: procedural animation. Asks for no clips; makes each move for the
//! moment and keeps it easy on the body.
//!
//! *Body Language* is how a body moves within what its joints allow
//! ([`own`], [`combat`], [`swim`], [`comfort`]); *Muscle Memory* is what it
//! has learned from many moves ([`instinct`], trained by
//! `foreplay-rehearsal`).
//!
//! ```
//! use bevy_math::Vec3;
//! use foreplay_motion::combat::{self, Arms, Blow, Move, Target};
//! use foreplay_motion::control::Wish;
//! use foreplay_motion::own::{self, Style};
//! use foreplay_motion::runtime::{Matcher, Output};
//!
//! // Getting about: say where to go, sixty times a second or as you like.
//! let moves = std::sync::Arc::new(own::database(&Style::default()));
//! let mut body = Matcher::new(moves, "stand", Vec3::ZERO, 0.0);
//! let mut now = Output::default();
//! body.step(&Wish { velocity: Vec3::Z * 1.4, facing: None }, &mut now);
//! assert_eq!(now.contact.len(), 2); // which feet stand, now.globals: every joint
//!
//! // A round kick to the head of somebody a metre ahead.
//! let (skeleton, legs) = combat::body();
//! let kick = Move::new(Blow::RoundKick, Arms::Fists, Target::at(1.0, 1.5), true, None);
//! let mut frame = combat::Frame::default();
//! kick.at(kick.hit, 0.0, &skeleton, &legs, &mut frame); // the moment it lands
//! assert!(kick.hit < kick.end);
//! ```
//!
//! Stage 1 of the learned-animation plan (`docs/LEARNED_ANIMATION.md`):
//!
//! * [`bvh`]: read BVH motion (any skeleton) into [`skeleton::Skeleton`] +
//!   [`skeleton::Clip`].
//! * [`database`]: every frame of every clip becomes a feature row (feet,
//!   hips speed, where the body goes in the next second), normalised so each
//!   group counts as much as its weight says.
//! * [`control`]: the game's wish (stick, AI) becomes a predicted path with
//!   critically damped springs, the same way the database rows describe the
//!   future.
//! * [`runtime::Matcher`]: every 0.1 s it picks the frame whose future best
//!   fits the wish and whose feet best fit the current pose, then plays on
//!   from there; jumps are hidden by [`inertia::Inertializer`] (offsets that
//!   decay, no cross-fade), and [`ik`] pins planted feet so nothing skates.
//! * [`runtime::LoopBaseline`]: the "before": a looping walk / idle clip
//!   moved and turned by the game, cross-faded, like how our people move today.
//! * [`joints`]: how far human ankles, toes and knees go; [`body`] keeps every
//!   driven person inside that, whatever asked for the pose.
//! * [`reflex`]: walking on the ground somebody believes is there. Where they
//!   are wrong, the foot really meets the curb: scuffs, trips, missed steps,
//!   and how they catch themselves; more of it when tired or not looking.
//! * [`riding`]: astride a motorcycle or bicycle, from where its seat, grips
//!   and pedals are.
//! * [`using`]: a thing says how it is used, any body does it; [`knacks`] has a
//!   few.
//! * [`hoops`]: basketball with a real [`ball`].
//! * [`soccer`], [`footbag`] (hacky sack) and [`hockey`] on [`ice`]: footsteps
//!   and blades planned so that a foot or a stick meets the ball on its way.
//!   A [`goalie`] guards the net, and [`hockey::Match`] has two whole teams.
//! * [`comfort`]: which poses are easy and which hurt, per joint, as data for
//!   any skeleton; the rest of the body helps a hand or foot pulled too far.
//! * [`instinct`]: a small network that fills in the body between hands, feet
//!   and head; `foreplay-rehearsal` trains it from a folder of animations.
//! * [`flow`]: whatever moves a body, one movement grows into the next, and its
//!   weight stays balanced over its feet.
//! * [`invent`]: soft pulls that choose what to do in a situation, and new
//!   movements for it out of the nearest recorded ones; [`reach`] does so for
//!   any place within reach.
//! * [`breaking`]: breakdancing from recorded dancers: headspins, windmills,
//!   footwork, on any body, and one move becomes the next in any order.
//! * [`metrics`]: foot skate, pops and turn behaviour as numbers.
//!
//! * [`swim`]: crawl, breaststroke, treading water and more, without clips.
//! * [`surf`]: onto a surfboard and up on the feet.
//! * [`animal`]: every other body, each kind with numbers of its own: dolphins,
//!   whales and sharks that earn their speed with every beat of the tail.
//! * [`duo`]: moves for two people: greeting, hugging, holding hands, talking,
//!   arguing; hands land on the other body and do not pass through it.
//! * [`beat`]: where the music is, for feet and hands that land on it.
//! * [`dance`]: couples dance waltz, Viennese waltz, foxtrot, quickstep, tango,
//!   rumba, cha-cha and jive to any music with a steady beat.
//! * [`using`]: using things: an object says how it is used (where to stand,
//!   what each hand, foot and the face do, and when) and any body follows it;
//!   [`knacks`] has a drinking fountain, a bar and a smoke break.
//! * [`music`]: playing piano, guitar and drums from the notes, any MIDI file.
//! * [`speech`]: lips and jaw of a talking face, from words or from a voice,
//!   learned from filmed people.
//!
//! Units: metres, seconds, Y up, characters face +Z in their own frame.

#![forbid(unsafe_code)]

pub mod animal;
pub mod balance;
pub mod balance_policy;
pub mod ball;
pub mod beat;
pub mod body;
pub mod buried;
pub mod bvh;
pub mod capture_balance;
pub mod combat;
pub mod cab;
pub mod choice;
pub mod clip_audit;
pub mod pose_reconstruct;
pub mod comfort;
pub mod control;
pub mod crowd_instinct;
pub mod crutches;
pub mod dance;
pub mod database;
pub mod duo;
pub mod duo_instinct;
pub mod face_dynamics;
pub mod face_instinct;
pub mod face_jepa;
pub mod fall;
pub mod footbag;
pub mod grow;
pub mod goalie;
pub mod hockey;
pub mod hoops;
pub mod ik;
pub mod inertia;
pub mod invent;
pub mod instinct;
pub mod ice;
pub mod joints;
pub mod knacks;
mod limbs;
pub mod lounge;
pub mod feeling;
mod figures;
pub mod metrics;
pub mod mood;
pub mod mired;
pub mod motion_warp;
pub mod music;
pub mod openxr_face;
pub mod own;
pub mod pack;
pub mod performer;
pub mod physiology_style;
pub mod prosody_face;
pub mod breaking;
pub mod reach;
pub mod reflex;
pub mod riding;
pub mod rig_instinct;
pub mod flow;
pub mod flow_engine;
pub mod give;
pub mod flight;
pub mod trick;
pub mod turn;
pub mod rise;
pub mod runout;
pub mod runtime;
pub mod skeleton;
pub mod ski;
pub mod snowball;
pub mod tumble;
pub mod soccer;
pub mod speech;
mod strides;
pub mod supple;
pub mod surf;
pub mod swim;
pub mod using;
pub mod wade;

pub use bevy_math::{Quat, Vec3};
pub use crowd_instinct::{
    Activation, CrowdInstinctBank, CrowdLod, CrowdStepStats, CrowdVitalsSoA, QuantizedLayer8,
    QuantizedMlp8,
};
pub use face_dynamics::{FaceMicroLife, MicroExpressionKind, SpeechVisemeDriver};
pub use face_instinct::{
    FACE_CHANNEL_NAMES, FACE_CONTEXT_DIM, FACE_HIDDEN_DIM, FACE_INSTINCT_MAGIC,
    FACE_INSTINCT_VERSION, FACE_MUSCLE_CHANNELS, FaceContext, FaceInstinct, FaceMuscleState,
};
pub use face_jepa::{
    CRAFT_MAGIC, CRAFT_RANK, CraftEvalReceipt, EgmFaceConstraints, FaceJepa, JEPA_LATENT_DIM,
    JEPA_MAGIC, JepaTrainReport, SomaFaceCraft,
};
pub use pack::{InstinctPack, PackBusInfo, PackError, PackLicense, PackMetadata};
pub use rig_instinct::{
    InstinctBus, RIG_INSTINCT_MAGIC, RigChannel, RigClass, RigError, RigInstinct, RigSchema,
    is_biped_anatomy_bone, is_biped_face_bone,
};

#[cfg(test)]
mod tests;
