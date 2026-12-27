//! Places people are afraid of, and what they do about it.
//!
//! Fear is learned as animals learn it: from what happened to somebody, what they
//! saw, or what they were told ([`Being::fear`]). It belongs to a place and to the
//! street before it, and to the hour it happened at ([`Being::bad_hours`]): the same
//! street is an ordinary one at noon. The dark is always a little worse. Fear fades
//! over weeks, and faster by going there and coming home well. Whoever is afraid
//! comes at a better hour, goes round, takes the car, or has a friend come along. That puts the friend on
//! the street, a car on the road, or makes two people closer.
//!
//! Robbers and gangs read the same streets the other way round: they wait where
//! many pass at night, and keep away from where they were caught. The police walk
//! where the most happened.

use crate::living::circles::CircleKind;
use crate::living::land::{Leg, PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::nature::YEAR;
use crate::living::story::{EventId, What};
use crate::living::stuff::{Spot, Stuff};
use crate::living::world::{Purse, World};
use crate::living::wounds::{Blow, How};
use serde::{Deserialize, Serialize};

/// What a street has seen.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Street {
    /// Who passed on foot after dark lately.
    pub feet: f32,
    /// How much happened to people here lately.
    pub bad: f32,
    /// The last of it.
    pub event: EventId,
    /// What people say of it, from 0 for a good street to 1.
    pub name: f32,
}

impl What {
    /// How frightening the place becomes for those it happened to: the one who did
    /// it or had it happen, and the other one.
    fn scares(self) -> (f32, f32) {
        match self {
            Self::Mugged => (0.0, 0.8),
            Self::FoughtOffMugger => (0.4, 0.7),
            Self::Threatened => (0.0, 0.6),
            Self::Fought => (0.1, 0.25),
            Self::Mauled => (0.0, 1.0),
            Self::Scared => (0.5, 0.0),
            Self::ShotByMistake => (0.4, 1.0),
            _ => (0.0, 0.0),
        }
    }
}

/// What happened longer ago than this scares nobody who only hears of it.
const NEWS: Time = 20 * DAY;
/// Above this, somebody does something about it.
const AFRAID: f32 = 0.35;
/// Days until most of a fear has gone.
pub(crate) const FORGETS: f32 = 14.0;

impl World {
    /// `e` happened. Those involved will not forget where.
    pub(crate) fn marks_the_place(&mut self, e: EventId) {
        let v = self.book.events[e as usize];
        let (Some(place), (mine, theirs)) = (v.place, v.what.scares()) else {
            return;
        };
        if mine.max(theirs) == 0.0 {
            return;
        }
        for (id, much) in [(Some(v.who), mine), (v.other, theirs)] {
            if let Some(id) = id.filter(|&id| self.is_person(id)) {
                self.fears(id, place, v.when, much);
            }
        }
        if !self.kind(place).wild() {
            let s = self
                .streets
                .entry(self.land.places[place as usize].road)
                .or_default();
            s.bad += mine.max(theirs);
            s.event = e;
        }
    }

    /// Hears or sees that something happened somewhere.
    pub(crate) fn hears_of_danger(&mut self, id: Id, e: EventId, share: f32) {
        let v = self.book.events[e as usize];
        if v.when + NEWS < self.now {
            return;
        }
        let (mine, theirs) = v.what.scares();
        if let Some(place) = v.place.filter(|_| mine.max(theirs) > 0.0) {
            self.fears(id, place, v.when, mine.max(theirs) * share);
        }
    }

    fn fears(&mut self, id: Id, place: PlaceId, when: Time, much: f32) {
        let own = self.who(id).home == Some(place);
        let much = much * (1.25 - self.who(id).nature.bold);
        if much > 0.05 && !own && self.beings[id as usize].alive {
            // Hearing the same thing twice is not twice as bad.
            let was = self.fear_of(id, place);
            let now = (was.max(much) + 0.2 * was.min(much)).min(1.0);
            self.frighten(id, place, now - was);
            self.learns_hour(id, place, when, 1.0);
        }
    }

    /// How dangerous `place` seems to `id` at an hour: worst at the hours when something
    /// happened there, and otherwise in the dark.
    pub(crate) fn peril_at(&self, id: Id, place: PlaceId, at: Time) -> f32 {
        let fear = self.fear_of(id, place);
        if fear == 0.0 {
            return 0.0;
        }
        // Who does not know the hour is afraid of the dark.
        let knows = self.beings[id as usize]
            .bad_hours
            .iter()
            .any(|h| h.0 == place);
        if !knows {
            return fear * (0.4 + 0.6 * dark(at));
        }
        // GUESS: at the hours when nothing happened a little of it is left, more in the dark.
        fear * self.expects_harm(id, place, at).max(0.08 + 0.3 * dark(at))
    }

    /// Went by at this hour, and nothing was wrong with it.
    fn trusts_the_hour(&mut self, id: Id, legs: &[Leg]) {
        let there: Vec<PlaceId> = self.beings[id as usize]
            .bad_hours
            .iter()
            .map(|h| h.0)
            .filter(|&p| {
                let road = self.land.places[p as usize].road;
                legs.iter().any(|l| l.road == road)
            })
            .collect();
        for p in there {
            self.learns_hour(id, p, self.now, 0.0);
        }
    }

    /// How dangerous a road seems to `id` now.
    fn peril(&self, id: Id, road: u32) -> f32 {
        self.beings[id as usize]
            .fear
            .iter()
            .filter(|f| {
                let p = &self.land.places[f.0 as usize];
                p.road == road && !p.kind.wild()
            })
            .map(|f| self.peril_at(id, f.0, self.now))
            .fold(0.0, f32::max)
    }

    fn worst(&self, id: Id, legs: &[Leg]) -> f32 {
        legs.iter()
            .map(|l| self.peril(id, l.road))
            .fold(0.0, f32::max)
    }

    /// The way `id` walks, and whether they had rather not go alone.
    pub(crate) fn careful_way(
        &mut self,
        id: Id,
        from: PlaceId,
        to: PlaceId,
        legs: Vec<Leg>,
    ) -> (Vec<Leg>, bool) {
        if self.beings[id as usize].fear.is_empty() || self.is_player(id) {
            return (legs, false);
        }
        let worst = self.worst(id, &legs);
        if worst < AFRAID {
            self.trusts_the_hour(id, &legs);
            return (legs, false);
        }
        let long = |l: &[Leg]| l.iter().map(|l| l.length()).sum::<f32>();
        let round = self
            .land
            .route_round(from, to, |road| 1.0 + 8.0 * self.peril(id, road));
        if !round.is_empty() && self.worst(id, &round) < worst * 0.6 {
            // Not to the end of the world, though.
            if long(&round) < long(&legs) * 2.0 + 150.0 {
                self.beings[id as usize].why.push(Why::GoesRound);
                return (round, false);
            }
        }
        (legs, dark(self.now) > 0.5)
    }

    /// Asks a friend who is here to come along.
    pub(crate) fn walks_with(&mut self, id: Id, from: PlaceId, legs: &[Leg]) -> Option<Id> {
        let friend = self.land.places[from as usize]
            .here
            .iter()
            .copied()
            .filter(|&o| {
                o != id
                    && self.is_person(o)
                    && !self.is_player(o)
                    && self.who(o).likes(id) > 0.25
                    && self.beings[o as usize].health > 0.6
                    && matches!(
                        self.beings[o as usize].act,
                        Act::Idle | Act::Bar | Act::Visit(_) | Act::Cards | Act::Party(_)
                    )
            })
            .max_by(|&a, &b| self.who(a).likes(id).total_cmp(&self.who(b).likes(id)))?;
        // The first time is worth a word. After that it is what they do.
        if !self.escorts.contains_key(&(friend, id)) {
            self.escorts.insert((friend, id), self.now);
            let why = legs
                .iter()
                .filter_map(|l| self.streets.get(&l.road))
                .max_by(|a, b| a.bad.total_cmp(&b.bad))
                .map_or(0, |s| s.event);
            let e = self.note(What::WalkedHome, friend, Some(id), Some(from), why, 0);
            self.warm(id, friend, 0.12, e);
            self.warm(friend, id, 0.06, e);
        }
        self.beings[id as usize].why.push(Why::NotAlone);
        Some(friend)
    }

    /// Walks here at night. Somebody may be waiting for that.
    pub(crate) fn passes_by(&mut self, id: Id, legs: &[Leg]) {
        if dark(self.now) < 0.5 || !self.is_person(id) {
            return;
        }
        for l in legs {
            self.streets.entry(l.road).or_default().feet += 1.0;
        }
        let alone = !self.beings[id as usize]
            .why
            .iter()
            .any(|w| matches!(w, Why::NotAlone | Why::Escorts));
        if !alone {
            return;
        }
        let on = |p: PlaceId, w: &Self| {
            let road = w.land.places[p as usize].road;
            legs.iter().any(|l| l.road == road)
        };
        let waits = self.lurking.iter().copied().find(|&m| {
            let b = &self.beings[m as usize];
            m != id
                && b.alive
                && b.act == Act::Mug
                && b.trip.is_none()
                && on(b.at, self)
                && self.who(m).likes(id) < 0.2
        });
        if let Some(m) = waits.filter(|_| self.rng.chance(0.5)) {
            let at = self.beings[m as usize].at;
            self.rob(m, id, at);
            return;
        }
        let corner = self.circles.iter().position(|c| {
            c.kind == CircleKind::Gang && !c.over && !c.members.contains(&id) && on(c.place, self)
        });
        if let Some(i) = corner {
            self.stopped_by_gang(id, i);
        }
    }

    /// The street belongs to somebody tonight.
    fn stopped_by_gang(&mut self, id: Id, i: usize) {
        let c = &self.circles[i];
        let (place, why) = (c.place, c.because);
        let there: Vec<Id> = c
            .members
            .iter()
            .copied()
            .filter(|&m| {
                let b = &self.beings[m as usize];
                b.alive && b.at == place && b.trip.is_none() && b.act == Act::Circle(i as u32)
            })
            .collect();
        let friend = there.iter().any(|&m| self.who(m).likes(id) > 0.2);
        let Some(&m) = there.first().filter(|_| there.len() > 1 && !friend) else {
            return;
        };
        if self.is_player(m) || !self.rng.chance(0.4) {
            return;
        }
        let n = self.who(id).nature;
        let toll = self.who(id).money.min(2_000 + self.rng.below(3_000) as i64);
        let got = self.pay(Purse::Person(id), Purse::Outside, toll);
        self.circles[i].cash += got;
        let e = self.note(What::Threatened, m, Some(id), Some(place), why, got);
        self.beings[id as usize].threads.law = e;
        self.warm(id, m, -0.4, e);
        let tells = 0.5 * n.honest * n.bold;
        if n.bold + 0.4 * n.hot > 1.0 {
            self.fight(id, m, place, e);
        } else if self.rng.chance(tells) {
            self.report(id, e, place, m, true, 4.0, 20_000);
        }
    }

    /// Where a robber waits: where people pass, and where it went well before.
    pub(crate) fn robbers_corner(&self, id: Id) -> Option<PlaceId> {
        let b = &self.beings[id as usize];
        let good = |p: PlaceId| {
            let place = &self.land.places[p as usize];
            let feet = self.streets.get(&place.road).map_or(0.0, |s| s.feet);
            let watched = place
                .here
                .iter()
                .any(|&o| matches!(self.beings[o as usize].act, Act::Patrol | Act::Answer(_)));
            let far = place.pos.distance(self.land.places[b.at as usize].pos);
            (feet / (feet + 6.0))
                + if place.kind == PlaceKind::Park {
                    0.3
                } else {
                    0.0
                }
                + if place.kind == PlaceKind::Bar {
                    0.2
                } else {
                    0.0
                }
                - 1.5 * self.fear_of(id, p)
                - f32::from(u8::from(watched))
                - far / 4000.0
                + 0.2 * ((id as f32 * 0.37 + p as f32 * 0.61).fract())
        };
        let town = self.land.towns[b.town as usize].places.clone();
        town.filter(|&p| {
            let k = self.kind(p);
            !k.wild()
                && !matches!(k, PlaceKind::Home | PlaceKind::Police | PlaceKind::Clinic)
                && self.land.places[p as usize].house.is_none()
        })
        .max_by(|&a, &b| good(a).total_cmp(&good(b)))
    }

    /// The place in a street where the most has happened lately.
    pub(crate) fn worst_corner(&self, town: u16) -> Option<PlaceId> {
        let bad = |p: PlaceId| {
            self.streets
                .get(&self.land.places[p as usize].road)
                .map_or(0.0, |s| s.bad)
        };
        self.land.towns[town as usize]
            .places
            .clone()
            .filter(|&p| self.kind(p) != PlaceKind::Home && !self.kind(p).wild() && bad(p) > 0.5)
            .max_by(|&a, &b| bad(a).total_cmp(&bad(b)))
    }

    /// Streets forget too.
    pub(crate) fn danger_hour(&mut self) {
        self.names_hour();
        self.streets.retain(|_, s| {
            s.feet *= 0.99;
            s.bad *= 0.996;
            s.feet + s.bad > 0.05 || s.name > 0.02
        });
        let now = self.now;
        self.escorts.retain(|_, since| *since + YEAR * DAY > now);
        let beings = &self.beings;
        self.lurking.retain(|&m| {
            let b = &beings[m as usize];
            b.alive && b.act == Act::Mug
        });
    }

    // ---- living off the land ----

    /// Berries and mushrooms, for as long as nobody else has been here first.
    pub(crate) fn picks_berries(&mut self, id: Id, at: PlaceId) {
        let b = &self.beings[id as usize];
        let why = b.threads.money;
        self.who_mut(id).bored *= 0.4;
        let there = self.land.places[at as usize].small.berries;
        let got = (there * self.rng.range(2.0, 7.0)).round();
        if got < 1.0 {
            return;
        }
        let s = &mut self.land.places[at as usize].small;
        s.berries = (s.berries - got * 0.02).max(0.0);
        let e = self.note(What::Gathered, id, None, Some(at), why, got as i64);
        self.brings_food(id, got as u32);
        // Knowing which ones comes with years, or with care.
        let p = self.who(id);
        let wrong = 0.03 * (1.2 - p.nature.diligent) * if p.age < 30 { 1.5 } else { 0.8 };
        if self.rng.chance(wrong) {
            self.falls_ill(id, e);
        }
    }

    /// The kitchen first. What is over is sold.
    fn brings_food(&mut self, id: Id, got: u32) {
        let keep = 6u32
            .saturating_sub(self.who(id).larder)
            .clamp(1, got.max(1))
            .min(got);
        self.who_mut(id).larder += keep;
        self.sell_fish(id, got - keep);
    }

    /// Whether somebody has a rifle in the house. It is a matter of character.
    pub fn hunts_game(&self, id: Id) -> bool {
        let n = self.who(id).nature;
        n.bold > 0.45 && (id.wrapping_mul(2_654_435_761) >> 16).is_multiple_of(5)
    }

    /// Waits for deer, and for rabbits when there are none.
    pub(crate) fn hunts_here(&mut self, id: Id, at: PlaceId) {
        let why = self.beings[id as usize].threads.money;
        self.who_mut(id).bored *= 0.2;
        let here = self.land.places[at as usize].here.clone();
        let is = |w: &Self, o: Id, s: Species| {
            w.beings[o as usize].alive && w.beings[o as usize].soul == Soul::Animal(s)
        };
        let game = [Species::Deer, Species::Rabbit]
            .into_iter()
            .find_map(|s| here.iter().copied().find(|&o| is(self, o, s)));
        let (sober, tired) = (
            1.0 - 0.6 * self.who(id).drunk,
            self.beings[id as usize].tired,
        );
        // Somebody else among the trees, in bad light.
        let somebody = here.iter().copied().find(|&o| {
            o != id
                && self.is_person(o)
                && matches!(self.beings[o as usize].act, Act::Forage | Act::Hunt)
        });
        let blind = 0.012 + 0.04 * dark(self.now) + 0.05 * (1.0 - sober) + 0.02 * tired;
        if let Some(o) = somebody.filter(|_| self.rng.chance(blind)) {
            let e = self.note(What::ShotByMistake, id, Some(o), Some(at), why, 0);
            let hit = self.rng.range(0.25, 0.8);
            self.struck(o, Blow::new(How::Shot, hit), Some(id), e);
            self.spill(Spot::At(at), Stuff::Blood, 300.0, e, Some(id));
            self.beings[id as usize].threads.law = e;
            if self.beings[o as usize].alive {
                self.warm(o, id, -0.5, e);
                self.somebody_helps(o, &[id], at, e);
            }
            let dead = !self.beings[o as usize].alive;
            self.report(o, e, at, id, true, if dead { 20.0 } else { 3.0 }, 80_000);
            return;
        }
        let Some(game) = game.filter(|_| self.rng.chance(0.45 * sober)) else {
            // The shot is heard, whatever it hits.
            for o in here {
                if !self.is_person(o) && self.beings[o as usize].alive {
                    self.frighten(o, at, 0.3);
                }
            }
            return;
        };
        let e = self.note(What::ShotGame, id, Some(game), Some(at), why, 0);
        let mass = self.mass(game);
        self.die(game, Some(id), e);
        // It takes what it can carry. The rest is for whoever finds it.
        let takes = (mass * 0.4).min(14.0);
        if let Some(c) = self.carcasses.last_mut().filter(|c| c.of == game) {
            c.meat = (c.meat - takes).max(0.0);
        }
        self.spill(Spot::At(at), Stuff::Blood, 400.0, e, Some(id));
        self.brings_food(id, (takes / 0.7) as u32);
        for o in here {
            if o != game && !self.is_person(o) && self.beings[o as usize].alive {
                self.frighten(o, at, 0.7);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hunts_here_never_steals_meat_from_unrelated_carcass() {
        let mut w = World::small(7);
        let hunter = (0..w.beings.len() as Id)
            .find(|&id| w.is_person(id) && w.beings[id as usize].alive)
            .unwrap();
        let mut deer = (0..w.beings.len() as Id)
            .filter(|&id| w.beings[id as usize].soul == Soul::Animal(Species::Deer));
        let other_deer = deer.next().unwrap();
        let game = deer.next().unwrap();
        let at = w.land.in_town(0, PlaceKind::Meadow).next().unwrap();

        // Isolate `at` so no stray person or other animal interferes with the shot.
        for o in w.land.places[at as usize].here.clone() {
            w.land.places[at as usize].here.retain(|&x| x != o);
            let fallback = w.land.in_town(0, PlaceKind::Park).next().unwrap();
            w.beings[o as usize].at = fallback;
            w.land.places[fallback as usize].here.push(o);
        }
        for id in [hunter, other_deer, game] {
            let old = w.beings[id as usize].at;
            w.land.places[old as usize].here.retain(|&o| o != id);
            w.beings[id as usize].at = at;
            w.beings[id as usize].trip = None;
            w.land.places[at as usize].here.push(id);
        }
        w.who_mut(hunter).drunk = 0.0;

        // Seed an unrelated carcass belonging to `other_deer`.
        w.die(other_deer, None, 0);
        assert_eq!(w.carcasses.len(), 1);
        let other_meat_before = w.carcasses[0].meat;

        // Remove `game` temporarily: hunting with no new carcass must leave `other_deer`'s meat intact.
        w.land.places[at as usize].here.retain(|&o| o != game);
        w.hunts_here(hunter, at);
        assert_eq!(w.carcasses.len(), 1);
        assert_eq!(w.carcasses[0].of, other_deer);
        assert_eq!(w.carcasses[0].meat, other_meat_before);

        // Restore alive `game` and hunt until it is shot: meat must be deducted only from `game`'s carcass.
        w.land.places[at as usize].here.push(game);
        let game_mass = w.mass(game);
        let expected_takes = (game_mass * 0.4).min(14.0);
        let expected_remaining = (Species::Deer.nature().mass * 0.6 - expected_takes).max(0.0);
        for _ in 0..64 {
            if !w.beings[game as usize].alive {
                break;
            }
            w.hunts_here(hunter, at);
        }
        assert!(!w.beings[game as usize].alive, "hunter should have shot game");
        assert_eq!(w.carcasses.len(), 2);
        assert_eq!(w.carcasses[0].of, other_deer);
        assert_eq!(w.carcasses[0].meat, other_meat_before);
        assert_eq!(w.carcasses[1].of, game);
        assert!(
            (w.carcasses[1].meat - expected_remaining).abs() < 1e-4,
            "expected {}, got {}",
            expected_remaining,
            w.carcasses[1].meat
        );
    }
}
