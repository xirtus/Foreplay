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
//!
//! It is the same with blows. When two grown people with bodies come to blows where others
//! can see it, the world waits for the fight that the game shows: it is in
//! [`brawls`](World::brawls) until the game says how it ended, with
//! [`fought`](World::fought). What follows from it (the wounds, the grudge, who saw it, who
//! calls the police, who takes the hurt to the clinic) is the world's again.

use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::story::EventId;
use crate::living::world::World;
use crate::living::wounds::Blow;

/// How long the world waits for a body that does not come: so many times the walk, and
/// this much more. After that they count as arrived, wherever the body got stuck.
const PATIENCE: (Time, Time) = (3, 90 * MINUTE);

/// How long it waits for the end of a fight. After that it decides by itself.
const FIGHTS: Time = 90 * MINUTE;

/// Two who come to blows, and whose bodies have not fought it out yet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brawl {
    /// Who began, and with whom.
    pub two: [Id; 2],
    pub place: PlaceId,
    pub since: Time,
    /// What it is about.
    pub why: EventId,
}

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
        if let Some(i) = self.brawls.iter().position(|b| b.two.contains(&id)) {
            let b = self.brawls.remove(i);
            self.own_dice(id.into());
            self.settle_fight(b.two[0], b.two[1], b.place, b.why);
            self.let_go(b.two);
        }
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

    /// `one` attacks `other` where they are now: something in the game made them. With bodies
    /// they are in [`brawls`](Self::brawls) from now on; otherwise it is decided at once.
    pub fn attacks(&mut self, one: Id, other: Id) {
        let alive = |id: Id| self.is_person(id) && self.beings[id as usize].alive;
        if one != other && alive(one) && alive(other) {
            self.own_dice(one.into());
            let here = self.beings[one as usize].at;
            self.fight(one, other, here, 0);
        }
    }

    /// Who is to fight now. Both stay out of everything else until it is over.
    pub fn brawls(&self) -> &[Brawl] {
        &self.brawls
    }

    /// The bodies of `won` and `lost` have fought it out. `hurts` is how much health each
    /// lost by it, from 0 to 1, the winner's first.
    ///
    /// `blows` are the ones that somebody saw land, and whom each of them hit: they decide what
    /// is broken and what is only blue. Without any the world works out some of its own.
    pub fn fought(&mut self, won: Id, lost: Id, hurts: [f32; 2], blows: &[(Id, Blow)]) {
        let is = |b: &Brawl| b.two == [won, lost] || b.two == [lost, won];
        let Some(i) = self.brawls.iter().position(is) else {
            return;
        };
        let b = self.brawls.remove(i);
        for id in b.two {
            self.feel(id);
        }
        if b.two.iter().all(|&id| self.beings[id as usize].alive) {
            self.own_dice(b.two[0].into());
            let hurts = hurts.map(|h| h.clamp(0.0, 1.0));
            let mut all = blows.to_vec();
            if all.is_empty() {
                all = self.blows_of(won, lost, hurts);
            }
            self.after_fight(b.two, won, hurts, &all, b.place, b.why);
        }
        self.let_go(b.two);
    }

    /// Nobody fights: they were pulled apart, or thought better of it.
    pub fn parted(&mut self, one: Id) {
        if let Some(i) = self.brawls.iter().position(|b| b.two.contains(&one)) {
            let b = self.brawls.remove(i);
            self.let_go(b.two);
        }
    }

    fn let_go(&mut self, two: [Id; 2]) {
        for id in two {
            let b = &self.beings[id as usize];
            if b.alive && b.trip.is_none() {
                let at = b.until.max(self.now + MINUTE);
                self.alarm(id, at);
            }
        }
    }

    /// Leaves this fight to the bodies of these two, if they have some and are out among
    /// people. False: the world has to decide it.
    pub(crate) fn fight_it_out(&mut self, a: Id, b: Id, here: PlaceId, why: EventId) -> bool {
        let seen = |id: Id| self.has_body(id) && self.is_person(id) && self.who(id).age >= 18;
        if self.bodied.is_empty() || !seen(a) || !seen(b) || self.kind(here) == PlaceKind::Home {
            return false;
        }
        if !self
            .brawls
            .iter()
            .any(|w| w.two.contains(&a) || w.two.contains(&b))
        {
            self.brawls.push(Brawl {
                two: [a, b],
                place: here,
                since: self.now,
                why,
            });
        }
        true
    }

    /// Whoever is in a fight does nothing else. True when that is so for `id`.
    pub(crate) fn holds_for_fight(&mut self, id: Id) -> bool {
        let Some(i) = self.brawls.iter().position(|b| b.two.contains(&id)) else {
            return false;
        };
        let b = self.brawls[i];
        if self.now < b.since + FIGHTS {
            self.alarm(id, b.since + FIGHTS);
            return true;
        }
        // Nobody showed it. Then it went as fights go.
        self.brawls.remove(i);
        if b.two.iter().all(|&o| self.beings[o as usize].alive) {
            self.settle_fight(b.two[0], b.two[1], b.place, b.why);
        }
        self.let_go(b.two);
        true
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A town where two grown people with bodies have just met at a public place.
    fn two_meet() -> (World, Id, Id, PlaceId) {
        let mut w = World::small(5);
        w.advance(DAY + 12 * HOUR);
        let grown = |w: &World, id: Id| w.is_person(id) && w.who(id).age >= 18;
        let mut all = (0..w.beings.len() as Id).filter(|&id| grown(&w, id));
        let (a, b) = (all.next().unwrap(), all.next().unwrap());
        let bar = (0..w.land.places.len() as PlaceId)
            .find(|&p| w.kind(p) == PlaceKind::Bar)
            .unwrap();
        w.embody(a);
        w.embody(b);
        (w, a, b, bar)
    }

    #[test]
    fn a_fight_waits_for_the_bodies() {
        let (mut w, a, b, bar) = two_meet();
        w.fight(a, b, bar, 0);
        assert_eq!(w.brawls().len(), 1);
        let health = |w: &World| [a, b].map(|i| w.beings[i as usize].health);
        let (was, act) = (health(&w), w.beings[a as usize].act);
        w.advance(20 * MINUTE);
        assert!(health(&w).iter().zip(was).all(|(n, h)| *n >= h));
        assert_eq!(w.beings[a as usize].act, act, "nothing else meanwhile");
        // The one who was attacked wins.
        w.fought(b, a, [0.05, 0.3], &[]);
        assert!(w.brawls().is_empty());
        let now = health(&w);
        assert!(now[0] < was[0] - 0.2 && now[1] > was[1] - 0.1, "{now:?}");
        assert!(w.who(a).tie(b).is_some_and(|t| t.foes));
        // And life goes on.
        let since = w.beings[a as usize].since;
        w.advance(DAY);
        assert!(w.beings[a as usize].since > since);
    }

    #[test]
    fn a_fight_that_nobody_shows_ends_all_the_same() {
        let (mut w, a, b, bar) = two_meet();
        w.fight(a, b, bar, 0);
        w.advance(3 * HOUR);
        assert!(w.brawls().is_empty());
        assert!(w.who(a).tie(b).is_some_and(|t| t.foes));
        // Whoever is not seen any more settles it at once, and so do two at home.
        w.fight(a, b, bar, 0);
        w.disembody(b);
        assert!(w.brawls().is_empty());
    }
}
