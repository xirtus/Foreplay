// SPDX-License-Identifier: MPL-2.0
//! What goes on behind the interface: growing on a thread of its own, saving and opening.

use super::{Look, Tool};
use crate::map::{Map, Start};
use crate::world::{Grower, Job, World};
use foreplay_bouquet::{PatchId, Plan, Shelf};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// Metres along a map that was started here, and points of land along it.
pub const SIZE_M: f32 = 300.0;
pub const SIDE: u32 = 769;

#[derive(Default)]
struct Desk {
    /// The newest thing asked for; older ones are dropped.
    job: Mutex<Option<Job>>,
    knock: Condvar,
    done: Mutex<Option<World>>,
    /// Something is asked for that is not worked out yet.
    newer: AtomicBool,
    busy: AtomicBool,
    closed: AtomicBool,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Grows the newest plan on a thread of its own.
pub(super) struct Worker {
    desk: Arc<Desk>,
}

impl Worker {
    pub(super) fn new(shelf: Shelf) -> Self {
        let desk = Arc::new(Desk::default());
        let d = desk.clone();
        std::thread::spawn(move || {
            let mut grower = Grower::new(shelf);
            loop {
                let job = {
                    let mut j = lock(&d.job);
                    loop {
                        if d.closed.load(Ordering::Relaxed) {
                            return;
                        }
                        if let Some(job) = j.take() {
                            d.newer.store(false, Ordering::Relaxed);
                            break job;
                        }
                        d.busy.store(false, Ordering::Release);
                        j = d.knock.wait(j).unwrap_or_else(PoisonError::into_inner);
                    }
                };
                grower.run(&job, &|| d.newer.load(Ordering::Relaxed), &mut |w| *lock(&d.done) = Some(w));
            }
        });
        Self { desk }
    }

    pub(super) fn ask(&self, plan: Plan, map: Arc<Map>, held: Option<PatchId>) {
        let mut j = lock(&self.desk.job);
        *j = Some(Job { plan, map, held });
        self.desk.busy.store(true, Ordering::Release);
        self.desk.newer.store(true, Ordering::Relaxed);
        self.desk.knock.notify_all();
    }

    pub(super) fn take(&self) -> Option<World> {
        lock(&self.desk.done).take()
    }

    /// Whether it still works, or its last world was not taken yet.
    pub(super) fn busy(&self) -> bool {
        self.desk.busy.load(Ordering::Acquire) || lock(&self.desk.done).is_some()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.desk.closed.store(true, Ordering::Relaxed);
        self.desk.newer.store(true, Ordering::Relaxed);
        // under the lock, or it might knock just before the other one listens
        let _j = lock(&self.desk.job);
        self.desk.knock.notify_all();
    }
}

/// A saved world: the land it stands on and what was drawn.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Saved {
    /// One of [`Start::ALL`] by its name in the code.
    pub land: String,
    pub seed: u64,
    pub plan: Plan,
}

impl Tool {
    #[must_use]
    pub fn saved(&self) -> Saved {
        let mut plan = self.plan.clone();
        plan.seen(&self.shelf);
        Saved { land: format!("{:?}", self.place.0), seed: self.place.1, plan }
    }

    pub(super) fn save(&mut self) {
        let text = serde_json::to_string_pretty(&self.saved()).map_err(|e| e.to_string());
        self.message = match text.and_then(|t| std::fs::write(&self.file, t).map_err(|e| e.to_string())) {
            Ok(()) => format!("Saved as {}", self.file.display()),
            Err(e) => format!("Could not save: {e}"),
        };
    }

    /// Opens what was saved.
    ///
    /// # Errors
    /// When the file is not one of these, in words.
    pub fn open(&mut self, path: &std::path::Path) -> Result<(), String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let s: Saved = serde_json::from_str(&text).map_err(|e| format!("This is not a saved world: {e}"))?;
        let start = Start::ALL.into_iter().find(|k| format!("{k:?}") == s.land).ok_or_else(|| format!("There is no land called {}", s.land))?;
        let new = s.plan.renewed(&self.shelf).len();
        self.go_to(start, s.seed, s.plan)?;
        self.file = path.into();
        if new > 0 {
            self.message = format!("{new} of its builders got better since. Everything stands where it stood.");
        }
        Ok(())
    }

    /// Another map with a plan on it.
    pub(super) fn go_to(&mut self, start: Start, seed: u64, plan: Plan) -> Result<(), String> {
        let map = Arc::new(Map::grow(start, seed, SIZE_M, SIDE)?);
        self.remember();
        self.choose(None, None);
        self.plan = plan;
        self.place = (start, seed);
        self.look = Look::over(&map);
        self.map = map;
        self.regrow();
        Ok(())
    }
}
