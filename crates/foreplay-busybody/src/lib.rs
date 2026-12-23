//! Busybody (working name): a world that lives by itself, day and night.
//!
//! People, animals and cars share one small country. Everybody has needs, and
//! everything they do comes from trying to meet them:
//!
//! - **People** get hungry, tired, lonely and bored. Food costs money, money
//!   takes a job, and a job takes a boss who says yes. Those who are refused
//!   ask friends, stand in line for soup, sell the car, or steal.
//! - **Animals** keep their own hours. Prey and hunters need the same water,
//!   remember where it was dangerous, and move their visits.
//! - **Drivers** ([`street`]) see, get distracted, get tired and drunk, and so crash.
//! - **The chronicle** ([`story`]) links every event to the one that caused it.
//!
//! It is cheap because nobody is asked anything until they have something to
//! decide. A sleeping town costs nothing. [`World::watch`] sets the part of the
//! world where cars are really driven; elsewhere a journey is one alarm.
//!
//! ```
//! use foreplay_busybody::{World, life::DAY};
//! let mut world = World::small(7);
//! world.advance(2 * DAY);
//! assert!(world.tell().len() > 20);
//! ```

pub mod animal;
pub mod land;
pub mod law;
pub mod life;
pub mod mind;
pub mod rng;
pub mod story;
pub mod street;
pub mod tell;
pub mod world;

pub use world::{Purse, World};
