//! The application layer that replaces Gelatin's viewer and `src/main.js`:
//! the frame host ([`frame`]), the release views ([`views`]) and the island
//! scene ([`island`]).
pub mod benchmark;
pub mod frame;
pub mod island;
pub mod jet_ski_replay;
mod neptune_clarity;
pub(crate) mod neptune_depth;
pub mod neptune_ocean;
pub mod views;
