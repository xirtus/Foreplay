//! Good streets, bad streets, and who can afford to choose.
//!
//! What happens in a street gives it a name, for better or worse, that outlasts
//! the thing itself. Rents follow the name. Those who are afraid and can pay move
//! away, those who are short move to where it is cheap. So a bad corner empties
//! the houses round it of the ones who could have changed it, and a quiet year
//! brings them back.

use crate::living::land::PlaceId;
use crate::living::life::*;
use crate::living::story::{EventId, What};
use crate::living::world::World;

/// Hours until most of a street's name has changed.
const NAME: f32 = 24.0 * 24.0;

/// Why a household goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Push {
    /// It is not safe there.
    Rough,
    /// It costs too much.
    Dear,
    /// There is no work.
    Idle,
    /// They can pay for something better.
    Up,
}

impl World {
    /// How bad a name the street of `place` has: 0 for a good one, up to 1.
    pub fn rough(&self, place: PlaceId) -> f32 {
        let road = self.land.places[place as usize].road;
        self.streets.get(&road).map_or(0.0, |s| s.name)
    }

    /// The same for all the homes of a town.
    pub fn rough_town(&self, town: u16) -> f32 {
        let (mut sum, mut n) = (0.0, 0);
        for (i, e) in self.estates.iter().enumerate() {
            let p = &self.land.places[i];
            if e.is_some() && p.town == town && p.kind == crate::living::land::PlaceKind::Home {
                sum += self.rough(i as PlaceId);
                n += 1;
            }
        }
        sum / n.max(1) as f32
    }

    /// Streets get their names, slowly.
    pub(crate) fn names_hour(&mut self) {
        for s in self.streets.values_mut() {
            s.name += (1.0 - (-s.bad / 1.5).exp() - s.name) / NAME;
        }
    }

    /// What last happened in the street of `place`.
    pub(crate) fn last_trouble(&self, place: PlaceId) -> EventId {
        let road = self.land.places[place as usize].road;
        self.streets.get(&road).map_or(0, |s| s.event)
    }

    /// Who lives with `id` and would come along: the one they love.
    pub(crate) fn with(&self, id: Id) -> Option<Id> {
        let home = self.who(id).home;
        self.partner(id).filter(|&o| self.who(o).home == home)
    }

    /// Whether this one has had enough of where they live.
    pub(crate) fn pushed(&self, id: Id) -> Option<Push> {
        let p = self.who(id);
        let home = p.home?;
        let free = self.beings[id as usize].alive
            && !self.is_player(id)
            && p.student.is_none()
            && p.jailed_until < self.now
            && self.beings[id as usize].act != Act::Heal
            && self.with(id).is_none_or(|o| !self.is_player(o) && o > id);
        // Nobody walks away from houses of their own, or of the one they live with.
        let owns = |o: Id| self.owned_by(o).next().is_some();
        if !free || owns(id) || self.with(id).is_some_and(owns) {
            return None;
        }
        let rent = self.rent_of(id);
        let nerves = 1.3 - p.nature.bold;
        if self.rough(home) * nerves + 0.3 * self.fear_of(id, home) > 0.3 {
            return Some(Push::Rough);
        }
        if rent > 0 && p.money < rent * 2 && p.weeks_owed > 0 {
            return Some(Push::Dear);
        }
        // Not everybody who could do so wants to.
        (rent > 0 && p.money > rent * 50 && p.nature.social + p.nature.bold > 0.9)
            .then_some(Push::Up)
    }

    /// Once a week some look for another place, and find one or do not.
    pub(crate) fn moving_week(&mut self, people: &[Id]) {
        for &id in people {
            let Some(push) = self.pushed(id).filter(|_| self.rng.chance(0.3)) else {
                continue;
            };
            if push == Push::Up {
                self.leaves_for(id, push);
                continue;
            }
            let old = self.who(id).home.unwrap_or(0);
            let rent = self.estate(old).map_or(0, |e| e.rent);
            let mate = self.with(id);
            let Some(new) = self.free_room(id).filter(|&h| h != old) else {
                self.leaves_for(id, push);
                continue;
            };
            let to = self.estate(new).map_or(0, |e| e.rent);
            let better = match push {
                Push::Rough => self.rough(new) < self.rough(old) * 0.6,
                _ => to * 100 < rent * 85,
            };
            let room = self.estate(new).map_or(0, |e| e.rooms as usize);
            if !better || self.lives(new) + usize::from(mate.is_some()) >= room {
                self.leaves_for(id, push);
                continue;
            }
            let why = match push {
                Push::Rough => self.last_trouble(old),
                _ => self.beings[id as usize].threads.money,
            };
            let e = self.note(What::MovedHouse, id, mate, Some(new), why, push as i64);
            for x in [Some(id), mate].into_iter().flatten() {
                self.who_mut(x).home = Some(new);
                self.who_mut(x).weeks_owed = 0;
                self.beings[x as usize].threads.home = e;
            }
        }
    }
}
