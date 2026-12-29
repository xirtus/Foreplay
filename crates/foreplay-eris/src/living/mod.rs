//! The living world: people, wild animals and traffic that go on day and night,
//! whether anybody looks or not.
//!
//! People, animals and cars share one small country. Everybody has needs, and
//! everything they do comes from trying to meet them:
//!
//! - **People** get hungry, tired, lonely and bored. Food costs money, money
//!   takes a job, and a job takes a boss who says yes. Those who are refused
//!   ask friends, stand in line for soup, sell the car, or steal.
//! - **Animals** keep their own hours. Prey and hunters need the same water,
//!   remember where it was dangerous, and move their visits.
//! - **The market** ([`market`]): food is grown, caught and eaten, and prices and wages
//!   move with how much of it and how many hands there are.
//! - **Small life** ([`nature`]) is counted by place: mice live on the grass and fish
//!   in the water, salmon come up in autumn, and all of it can be used up.
//! - **The web** ([`web`]) says who belongs in a kind of country, how many of them, and
//!   who eats whom, in the numbers of real life.
//! - **Drivers** ([`street`]) see, get distracted, get tired and drunk, and so crash.
//! - **The chronicle** ([`story`]) links every event to the one that caused it.
//!
//! What each of them does next is decided by a [`Brain`](crate::brain::Brain);
//! the minds of people and animals are data, in [`minds`].
//!
//! It is cheap because nobody is asked anything until they have something to
//! decide. A sleeping town costs nothing. [`World::watch`] sets the part of the
//! world where cars are really driven; elsewhere a journey is one alarm.
//!
//! ```
//! use foreplay_eris::living::{World, life::DAY};
//! let mut world = World::small(7);
//! world.advance(2 * DAY);
//! assert!(world.tell().len() > 20);
//! ```

pub mod animal;
pub mod body;
/// Hunts, second by second.
pub mod chase;
pub mod circles;
pub mod city;
pub mod danger;
pub mod driving;
pub mod encounter;
pub mod estate;
pub mod fold;
#[cfg(feature = "isla")]
pub mod isla;
pub mod land;
pub mod law;
pub mod life;
pub mod lines;
pub mod love;
pub mod makeup;
pub mod market;
pub mod mind;
pub mod minds;
pub mod moving;
pub mod nature;
pub mod pack;
pub mod batch;
pub mod lod;
pub mod plan;
pub mod player;
pub mod resident;
pub mod rng;
pub mod rumor;
pub mod spaces;
pub mod wheel;
pub mod stalk;
pub mod sea;
pub mod shore;
pub mod story;
pub mod street;
pub mod stuff;
pub mod tell;
pub mod trust;
pub mod ways;
pub mod web;
pub mod world;
pub mod wounds;

pub use world::{Purse, World};
