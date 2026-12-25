// SPDX-License-Identifier: MPL-2.0
//! What goes on behind the interface: growing on a thread of its own, saving and opening.

use super::{Look, Tool};
use crate::map::{Extent, Map, Start};
use crate::world::{Grower, Job, Near, World};
use foreplay_bouquet::{PatchId, Plan, Shelf};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};

/// Land that is being made on a thread of its own, and what comes on it.
pub(super) struct Making {
    land: mpsc::Receiver<Result<Map, String>>,
    place: (Start, u64, Extent),
    plan: Plan,
}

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

    pub(super) fn ask(&self, plan: Plan, map: Arc<Map>, held: Option<PatchId>, near: Option<Near>) {
        let mut j = lock(&self.desk.job);
        *j = Some(Job { plan, map, held, near });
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
    /// One of [`Extent::ALL`] by its name in the code.
    #[serde(default = "garden")]
    pub extent: String,
    pub plan: Plan,
}

fn garden() -> String {
    format!("{:?}", Extent::Garden)
}

impl Tool {
    #[must_use]
    pub fn saved(&self) -> Saved {
        let mut plan = self.plan.clone();
        plan.seen(&self.shelf);
        Saved { land: format!("{:?}", self.place.0), seed: self.place.1, extent: format!("{:?}", self.place.2), plan }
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
        let extent = Extent::ALL.into_iter().find(|k| format!("{k:?}") == s.extent).ok_or_else(|| format!("There is no map as large as {}", s.extent))?;
        self.go_to((start, s.seed, extent), s.plan);
        self.file = path.into();
        if new > 0 {
            self.message = format!("{new} of its builders got better since. Everything stands where it stood.");
        }
        Ok(())
    }

    /// Another map with a plan on it. Large ones take a while, and until then one goes on with
    /// the old one.
    pub fn go_to(&mut self, place: (Start, u64, Extent), plan: Plan) {
        let (done, land) = mpsc::channel();
        std::thread::spawn(move || {
            // nobody listens any more when another map was asked for since
            let _ = done.send(Map::grow(place.0, place.1, place.2.size_m(), place.2.side()));
        });
        self.making = Some(Making { land, place, plan });
    }

    /// Goes over to the new land when it is there.
    pub(super) fn arrive(&mut self) {
        let Some(m) = &self.making else { return };
        let land = match m.land.try_recv() {
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => Err("The land could not be made".into()),
            Ok(l) => l,
        };
        let Some(m) = self.making.take() else { return };
        match land {
            Ok(map) => {
                let said = std::mem::take(&mut self.message);
                self.remember();
                self.message = said;
                self.choose(None, None);
                self.plan = m.plan;
                self.place = m.place;
                self.look = Look::over(&map);
                self.map = Arc::new(map);
                self.regrow();
            }
            Err(e) => self.message = e,
        }
    }
}
