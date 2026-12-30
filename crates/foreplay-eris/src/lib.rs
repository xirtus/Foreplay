//! Eris: Foreplay's AI, for every game and everybody in it.
//!
//! Characters, enemies, animals and drivers all decide in the same way and can
//! be used one by one or together:
//!
//! | Layer | What it does | Where |
//! |---|---|---|
//! | Decisions | what to do next, and why | [`brain`] |
//! | Characters | see, hear, remember, move, fight, hide, flee, follow, call for help | [`cast`] |
//! | Drives | what runs down, what relieves it, and finding that out by oneself | [`drives`], first life in [`cradle`] |
//! | Curiosity and play | look at what is new, circle, nudge, chase, roll, get bored | [`play`] |
//! | Inner life | memories, hearsay, strain, habits that grow by themselves | [`inner`] |
//! | Traffic | drivers with eyes, patience and bad days | [`living::street`] |
//! | Living world | needs, money, jobs, friends, crime, police, wildlife, stories | [`living`] |
//! | Tools | planners, state trees, smart objects, flocks, crowds, vision | [`toolkit`] |
//!
//! Every layer is plain Rust with no renderer, no global chance and no wall
//! clock, so it runs on a server, in a browser and in a replay.

pub mod acoustic;
pub mod cast;
pub mod clues;
pub mod cradle;
pub mod drives;
pub mod hunt;
pub mod inner;
pub mod living;
pub mod play;
pub mod society;
pub mod world_pulse;

pub use foreplay_ai as toolkit;
pub use foreplay_ai::brain;
pub mod footing;
