//! Animals for Foreplay, grown from measurements.
//!
//! A [`Plan`] is an animal on paper: where its joints are, and how much flesh
//! lies on each bone. [`Plan::grow`] turns it into a skinned [`Body`] with a
//! coat. A [`Walker`] moves it: it plants each foot where the ground is, picks
//! the walk, trot or gallop that fits its speed and size, and bends the legs
//! the way the joints really bend. Nothing here is an animation clip.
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

mod bear;
mod coat;
mod deer;
mod flesh;
mod gait;
mod horse;
mod horse_coat;
mod lids;
mod lynx;
mod mouse;
mod muscle;
mod organs;
mod paws;
mod plan;
mod raccoon;
mod skeleton;
mod wild_coat;
mod wolf;

pub use coat::Skin;
pub use flesh::{Body, Vertex};
pub use foreplay_eyes::AnimalEye;
pub use gait::{Effort, Head, Intent, Pose, Walker};
pub use horse_coat::Paint;
pub use lids::Eyeball;
pub use muscle::{Job, Muscle, State};
pub use organs::{Innards, Organ, Tissue};
pub use paws::Paw;
pub use plan::{Bone, Flesh, Gait, Leg, Lock, Plan, bone};
pub use wild_coat::Wild;
