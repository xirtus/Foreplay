//! What the start of the game did and when. The lines go to the error output as they come, and are
//! kept, so that a host whose log has rolled on by the first frame can still print them.

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static KEPT: Mutex<Vec<String>> = Mutex::new(Vec::new());
static BEGAN: OnceLock<Instant> = OnceLock::new();

/// Starts the clock; without it the clock starts with the first line.
pub fn begin() {
    BEGAN.get_or_init(Instant::now);
}

/// Writes a line and keeps it with the seconds since the start.
pub(crate) fn note(line: &str) {
    eprintln!("{line}");
    let at = BEGAN.get_or_init(Instant::now).elapsed().as_secs_f32();
    if let Ok(mut kept) = KEPT.lock() {
        // a game that goes on building things must not fill the memory with lines
        if kept.len() < 400 {
            kept.push(format!("at={at:.1} {line}"));
        }
    }
}

/// The lines so far, oldest first; they are given out once.
#[must_use]
pub fn take() -> Vec<String> {
    KEPT.lock().map(|mut k| std::mem::take(&mut *k)).unwrap_or_default()
}
