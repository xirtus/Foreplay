//! Animals for Foreplay, grown from measurements.
//!
//! A [`Plan`] is an animal on paper: where its joints are, and how much flesh
//! lies on each bone. [`Plan::grow`] turns it into a skinned [`Body`] with a
//! coat. A [`Walker`] moves it: it plants each foot where the ground is, picks
//! the walk, trot or gallop that fits its speed and size, and bends the legs
//! the way the joints really bend. Nothing here is an animation clip.
//!
//! What does not stand on four legs is a [`Creature`]: birds with real feathers,
//! sea animals, insects and a jelly. An [`Act`] and a time give its pose.
//! Everything has bones or a shell, muscles and organs under its skin.
//!
//! Metres, seconds, y up, the animal faces +z.
//!
//! ```
//! use foreplay_fauna::{Intent, Plan, Walker};
//! let plan = Plan::deer(1);
//! let body = plan.grow(0.03);
//! let mut deer = Walker::new(&plan, bevy_math::Vec3::ZERO, 0.0);
//! deer.step(0.016, &Intent::go(1.2), |_| 0.0);
//! let pose = deer.pose();
//! assert_eq!(pose.joints.len(), body.rest.len());
//! ```

#![allow(clippy::needless_range_loop)] // The index is the side or the joint.
#![allow(clippy::too_many_arguments)]

pub mod batray;
pub mod beak;
mod bear;
mod bear_jaws;
mod polar_bear;
mod bird;
mod bird_inside;
mod bighorn;
mod birds;
pub mod bony;
pub mod breed;
pub mod bug;
pub mod butterfly;
mod camel;
mod brawn;
mod buffalo;
mod cattle;
mod cat_coat;
mod cat_skull;
mod loose_skin;
mod cats;
mod coat;
pub mod condor;
pub mod cormorant;
mod creature;
pub mod crane;
pub mod crow;
pub mod decapod;
pub mod dye;
mod deer;
pub mod dog;
mod breed_coat;
pub mod dolphin;
pub mod duck;
pub mod eagle;
mod elk;
mod feather;
mod fish;
pub mod flamingo;
mod flesh;
pub mod fowl;
pub mod chick;
pub mod hawk;
pub mod hen;
pub mod frigatebird;
pub mod fur;
mod gait;
pub mod elephant;
pub mod elephant_seal;
mod gazelle;
mod giraffe;
pub mod garibaldi;
pub mod gull;
mod hare;
mod hare_coat;
mod hide;
pub mod croc;
pub mod herp;
mod croc_body;
pub mod glb;
pub mod goblin_shark;
pub mod hammerhead;
pub mod manta;
pub mod megalodon;
pub mod hippo;
pub mod honey_bee;
mod horse;
mod horse_coat;
pub mod humpback;
pub mod hummingbird;
mod insect;
mod jaws;
mod muzzle;
mod jelly;
pub mod leopard;
mod leopard_coat;
mod bobcat_coat;
pub mod house;
mod house_coat;
mod puma_coat;
mod strokes;
mod tiger_coat;
mod toes;
mod lids;
mod lion_body;
mod lion_coat;
mod llama;
mod lynx;
mod lynx_coat;
pub mod macaw;
pub mod manatee;
pub mod manatee_life;
mod marine;
mod mask;
mod monarch_wing;
pub mod mien;
pub mod moon_jelly;
mod morpho_wing;
mod mould;
mod mouse;
mod rat;
mod muscle;
mod organs;
pub mod octopus;
pub mod squid;
pub mod ostrich;
pub mod owl;
mod parts;
mod paws;
pub mod pelican;
pub mod penguin;
mod plan;
mod ways;
mod plumage;
mod raccoon;
pub mod reef_shark;
pub mod salmon;
mod scales;
pub mod roadrunner;
pub mod sea_lion;
pub mod sea_lion_life;
pub mod sea_otter;
pub mod seabird;
pub mod seabird_life;
pub mod shape;
mod sight;
pub mod seal;
pub mod seal_life;
pub mod shark;
mod skeleton;
mod slits;
pub mod skin;
pub mod snake;
mod soft;
pub mod spider;
mod squirrel;
mod squirrel_coat;
pub mod stingray;
mod ridge;
mod stock;
mod stock_coat;
mod swine;
pub mod swim;
pub mod tern;
pub mod tide;
pub mod toucan;
pub mod turkey;
pub mod turtle;
pub mod unlace;
pub mod vulture;
pub mod goldfinch;
pub mod goose;
pub mod griffon;
pub mod webfoot;
pub mod whale;
pub mod whale_shark;
mod weigh;
mod wild_coat;
mod wildebeest;
pub mod primate;
mod stripes;
mod zebra;
pub mod zoo;
pub mod wing;
pub mod wink;
pub mod wound;
pub mod habits;
mod wolf;
mod coyote;
mod hyena;
mod dog_coat;
mod dog_jaws;
mod fox;
mod fox_cartoon;
mod fox_coat;

/// The numbers all of this is told in.
pub use bevy_math::{Quat, Vec2, Vec3};
pub use ridge::Pad;
pub use soft::Soft;
pub use cat_coat::Cat;
pub use coat::Skin;
pub use creature::{Act, Creature};
pub use flesh::{Body, Vertex, on_cores};
pub use foreplay_eyes::AnimalEye;
pub use gait::{Blinker, Effort, Glance, Head, Intent, Part, Pose, Pull, Sleep, Trunk, Walker, WalkerTemplate};
pub use hide::Hide;
pub use horse_coat::Paint;
pub use lids::Eyeball;
pub use muscle::{Job, Muscle, State};
pub use organs::{Innards, Organ, Tissue};
pub use paws::Paw;
pub use muzzle::Grin;
pub use sight::Lids;
pub use weigh::{Tape, Weighed};
pub use plan::{Bone, Flesh, Gait, Leg, Lock, Plan, bone};
pub use plumage::{Barb, Feather3, Loft, Slice, Vane, coat};
pub use scales::{Speck, WingSkin};
pub use stock_coat::{Breed, Sty};
pub use wild_coat::Wild;
