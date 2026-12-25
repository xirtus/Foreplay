//! Which step of a frame the game is in, for a host that watches from a thread of its own: when a
//! frame hangs, the watcher can say where. One relaxed store per step.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

macro_rules! steps {
    ($($id:ident = $name:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u32)]
        pub enum Step { $($id),+ }
        const NAMES: &[&str] = &[$($name),+];
    };
}

steps! {
    Host = "host",
    Game = "game ticks",
    Scene = "game frame",
    Target = "picture target",
    Prepare = "moving things",
    Skin = "skinning",
    Views = "views and sky",
    Choose = "choosing what is in view",
    Instances = "instance uploads",
    Falls = "falls",
    Encode = "encoding passes",
    Hud = "hud",
    Submit = "submit",
    Wait = "waiting for the picture",
    Copy = "copying the picture",
    Times = "reading GPU times",
}

static NOW: AtomicU32 = AtomicU32::new(0);
/// Parts of the parallel choosing that have begun and ended, over all frames.
static PARTS: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];

pub(crate) fn at(step: Step) {
    NOW.store(step as u32, Relaxed);
}

/// Counts one part of [`Step::Choose`] from now until the result is dropped.
pub(crate) fn part() -> Part {
    PARTS[0].fetch_add(1, Relaxed);
    Part
}

pub(crate) struct Part;

impl Drop for Part {
    fn drop(&mut self) {
        PARTS[1].fetch_add(1, Relaxed);
    }
}

/// The step the last frame has reached.
#[must_use]
pub fn now() -> &'static str {
    NAMES[NOW.load(Relaxed) as usize]
}

/// Parts of the parallel choosing begun and ended so far; unequal while some are under way.
#[must_use]
pub fn parts() -> (u32, u32) {
    (PARTS[0].load(Relaxed), PARTS[1].load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_step_has_its_name() {
        assert_eq!(NAMES.len(), Step::Times as usize + 1);
        assert_eq!(NAMES[Step::Choose as usize], "choosing what is in view");
        assert_eq!(NAMES[Step::Wait as usize], "waiting for the picture");
    }
}
