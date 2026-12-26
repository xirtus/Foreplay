//! People to whom a game has given a body.
//!
//! The world reckons how long a walk takes; a body that is seen has to walk it, round
//! the fountain and past the neighbors. So a journey on foot of somebody with a body ends
//! when the game says that they are [`there`](World::there), and not before.
//!
//! ```
//! use foreplay_eris::living::{World, life::{DAY, MINUTE}};
//! let mut town = World::small(1);
//! town.embody(0);
//! for _ in 0..DAY / MINUTE {
//!     town.advance(MINUTE);
//!     if let Some(place) = town.walks_to(0) {
//!         // ... the body has gone to `place`:
//!         town.there(0);
//!         assert_eq!(town.beings[0].at, place);
//!     }
//! }
//! ```

use crate::living::land::PlaceId;
use crate::living::life::*;
use crate::living::world::World;

/// How long the world waits for a body that does not come: so many times the walk, and
/// this much more. After that they count as arrived, wherever the body got stuck.
const PATIENCE: (Time, Time) = (3, 90 * MINUTE);

impl World {
    /// From now on the game walks this one itself. They leave their car at home.
    pub fn embody(&mut self, id: Id) {
        if !self.bodied.contains(&id) {
            self.bodied.push(id);
        }
    }

    /// Nobody sees this one any more: journeys take the time that they take.
    pub fn disembody(&mut self, id: Id) {
        self.bodied.retain(|&o| o != id);
        let b = &self.beings[id as usize];
        if let Some(t) = b.trip.as_ref().filter(|_| b.alive) {
            let at = t.arrive;
            self.alarm(id, at);
        }
    }

    pub fn has_body(&self, id: Id) -> bool {
        self.bodied.contains(&id)
    }

    /// Where they are going on foot now.
    pub fn walks_to(&self, id: Id) -> Option<PlaceId> {
        let t = self.beings[id as usize].trip.as_ref()?;
        (t.mode == Mode::Walk).then_some(t.plan.place)
    }

    /// The body of `id` has come to where they were going.
    pub fn there(&mut self, id: Id) {
        if self.has_body(id) && self.walks_to(id).is_some() {
            self.own_dice(id.into());
            self.feel(id);
            if self.beings[id as usize].alive {
                self.arrive(id);
            }
        }
    }

    /// Until when the world waits for the body of `id`, if it should not be there yet.
    pub(crate) fn awaits(&self, id: Id) -> Option<Time> {
        if self.bodied.is_empty() || !self.has_body(id) {
            return None;
        }
        let t = self.beings[id as usize].trip.as_ref()?;
        let last = t.left + (t.arrive - t.left) * PATIENCE.0 + PATIENCE.1;
        (t.mode == Mode::Walk && self.now < last).then_some(last)
    }
}
