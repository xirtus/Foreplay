//! Which step of a frame the game is in, for a host that watches from a thread of its own: when a
//! frame hangs, the watcher can say where, and how long each step takes ([`spent`]).

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

macro_rules! steps {
    ($($id:ident = $name:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u32)]
        pub enum Step { $($id),+ }
        const NAMES: &[&str] = &[$($name),+];
        const IDS: [&str; NAMES.len()] = [$(stringify!($id)),+];
    };
}

steps! {
    Host = "host",
    Game = "game ticks",
    Scene = "game frame",
    Target = "picture target",
    Meet = "meeting moving things",
    Prepare = "sorting moving things",
    Pack = "copying moving things",
    Skin = "skinning",
    Views = "views and sky",
    Ground = "grass and marks on the ground",
    Frame = "lights and cameras",
    Skyline = "skyline",
    Choose = "choosing what is in view",
    Instances = "instance uploads",
    Falls = "falls",
    Encode = "encoding passes",
    Hud = "hud",
    Finish = "finishing command buffer",
    Submit = "submit",
    Wait = "waiting for the picture",
    Copy = "copying the picture",
    Times = "reading GPU times",
}

static NOW: AtomicU32 = AtomicU32::new(0);
/// Parts of the parallel choosing that have begun and ended, over all frames.
static PARTS: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];

/// Microseconds in each step so far, over all threads.
static SPENT: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

thread_local! {
    /// The step this thread is in, and since when.
    static HERE: Cell<Option<(Step, Instant)>> = const { Cell::new(None) };
}

pub(crate) fn at(step: Step) {
    NOW.store(step as u32, Relaxed);
    let now = Instant::now();
    if let Some((was, since)) = HERE.replace(Some((step, now))) {
        SPENT[was as usize].fetch_add((now - since).as_micros() as u64, Relaxed);
    }
}

/// Milliseconds a frame in each step that took any, `frames` since the last call: `Game=5.1 Scene=9.0 ...`.
/// The game's thread and the one that records its pictures go through their steps side by side.
#[must_use]
pub fn spent(frames: u32) -> String {
    let all = SPENT.each_ref().map(|s| s.swap(0, Relaxed) as f64 / 1000.0 / f64::from(frames.max(1)));
    IDS.iter().zip(all).filter(|(_, ms)| *ms >= 0.05).map(|(id, ms)| format!("{id}={ms:.1}")).collect::<Vec<_>>().join(" ")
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

    /// Serializes tests that mutate/reset the global `SPENT` atomics.
    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn every_step_has_its_name() {
        assert_eq!(NAMES.len(), Step::Times as usize + 1);
        assert_eq!(NAMES[Step::Choose as usize], "choosing what is in view");
        assert_eq!(NAMES[Step::Finish as usize], "finishing command buffer");
        assert_eq!(NAMES[Step::Submit as usize], "submit");
        assert_eq!(NAMES[Step::Wait as usize], "waiting for the picture");
    }

    #[test]
    fn finish_and_submit_track_separately() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = spent(1);
        at(Step::Finish);
        std::thread::sleep(std::time::Duration::from_millis(6));
        at(Step::Submit);
        std::thread::sleep(std::time::Duration::from_millis(6));
        at(Step::Wait);
        let all = spent(1);
        let find = |k: &str| all.split(' ').find_map(|s| s.strip_prefix(k)).and_then(|v| v.parse::<f32>().ok());
        assert!(find("Finish=").is_some_and(|v| v >= 4.0), "missing Finish in {all}");
        assert!(find("Submit=").is_some_and(|v| v >= 4.0), "missing Submit in {all}");
    }

    #[test]
    fn the_time_goes_to_the_step_it_was_spent_in() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = spent(1);
        at(Step::Skyline);
        std::thread::sleep(std::time::Duration::from_millis(20));
        at(Step::Copy);
        let all = spent(2);
        let ms: f32 = all.split(' ').find_map(|s| s.strip_prefix("Skyline=")).expect("it took some").parse().expect("a number");
        assert!(ms >= 10.0, "{all}");
    }
}
