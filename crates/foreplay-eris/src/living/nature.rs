//! Nature as an economy: grass feeds mice, mice feed owls, and the salmon that
//! spawn this autumn are the salmon that come back next autumn.
//!
//! Small life is counted by place rather than being by being: a meadow has so
//! many mice and a pond so many fish. They grow on what there is and are eaten
//! by those who find them, so when one of them fails, everybody above it goes
//! hungry. Big animals are beings and have meetings here: they greet the ones
//! they know, or stand their ground.

use crate::living::land::{Place, PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::story::{EventId, What};
use crate::living::world::World;
use bevy_math::Vec2;

/// Days in a year. With a day of one real hour, that is two real days.
pub const YEAR: Time = 48;
/// Days that the salmon run lasts, from the first day of autumn.
pub const RUN: Time = 8;
/// Below this share of what it can hold, a water counts as fished out.
const EMPTY: f32 = 0.1;
/// Minimum carcass meat (kg) worth offering to animals or contesting.
pub(crate) const CARCASS_OFFER_MEAT: f32 = 0.3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Season {
    Spring,
    Summer,
    Autumn,
    Winter,
}

impl Season {
    pub fn at(now: Time) -> Self {
        [Self::Spring, Self::Summer, Self::Autumn, Self::Winter]
            [(now / DAY % YEAR / (YEAR / 4)) as usize]
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Spring => "spring",
            Self::Summer => "summer",
            Self::Autumn => "autumn",
            Self::Winter => "winter",
        }
    }

    /// How fast green things grow, around 1.
    pub fn growth(self) -> f32 {
        match self {
            Self::Spring => 1.6,
            Self::Summer => 1.2,
            Self::Autumn => 0.8,
            Self::Winter => 0.4,
        }
    }
}

/// The small life of one place.
#[derive(Clone, Debug, Default)]
pub struct Small {
    pub mice: f32,
    pub mice_max: f32,
    /// Berries and mushrooms, 1 when it is full of them.
    pub berries: f32,
    /// Fish that live here all year.
    pub fish: f32,
    pub fish_max: f32,
    /// Salmon in the water now, and how many come up this year in all.
    pub salmon: f32,
    pub run: f32,
    /// The first to come away with nothing since the water was last full.
    pub noticed: EventId,
}

impl Small {
    pub fn of(kind: PlaceKind) -> Self {
        let (mice_max, fish_max) = match kind {
            PlaceKind::Meadow => (400.0, 0.0),
            PlaceKind::Woods => (220.0, 0.0),
            PlaceKind::Farm => (120.0, 0.0),
            PlaceKind::Waterhole => (60.0, 1200.0),
            _ => (0.0, 0.0),
        };
        Self {
            mice: mice_max * 0.7,
            mice_max,
            fish: fish_max * 0.8,
            fish_max,
            run: fish_max,
            berries: if matches!(kind, PlaceKind::Woods | PlaceKind::Meadow) {
                0.3
            } else {
                0.0
            },
            ..Self::default()
        }
    }

    /// How easy it is to catch a fish, from 0 to 1 on a common day and up to 2 in a run.
    pub fn fishing(&self) -> f32 {
        if self.fish_max <= 0.0 {
            return 0.0;
        }
        ((self.fish + 2.0 * self.salmon) / self.fish_max).min(2.0)
    }

    pub fn mousing(&self) -> f32 {
        if self.mice_max <= 0.0 {
            0.0
        } else {
            self.mice / self.mice_max
        }
    }

    /// Takes up to `n` fish, salmon first, and says how many there were.
    pub fn take_fish(&mut self, n: f32) -> f32 {
        let salmon = n.min(self.salmon);
        let fish = (n - salmon).min(self.fish);
        self.salmon -= salmon;
        self.fish -= fish;
        salmon + fish
    }

    fn hour(&mut self, now: Time, grass: f32) {
        let season = Season::at(now);
        if self.mice_max > 0.0 {
            // Mice breed fast on good grass. The last few are never found.
            let room = 1.0 - self.mice / (self.mice_max * (0.3 + 0.7 * grass));
            self.mice += self.mice * 0.007 * season.growth() * room.max(-1.0);
            self.mice = self.mice.clamp(self.mice_max * 0.01, self.mice_max);
        }
        if self.mice_max > 200.0 {
            // Only woods and meadows have them. The first frost ends it.
            let grows = match season {
                Season::Spring => 0.004,
                Season::Summer => 0.012,
                Season::Autumn => 0.015,
                Season::Winter => -0.03,
            };
            self.berries = (self.berries + grows).clamp(0.0, 1.0);
        }
        if self.fish_max > 0.0 {
            let room = 1.0 - self.fish / self.fish_max;
            self.fish += self.fish * 0.004 * season.growth() * room;
            let day = now / DAY % YEAR;
            let autumn = YEAR / 2;
            if (autumn..autumn + RUN).contains(&day) {
                self.salmon += self.run / (RUN * 24) as f32;
            } else if day == autumn + RUN + 2 && now % DAY < HOUR {
                // Those that are left spawn and die. Their young are the next run:
                // too few parents or too many both make it small.
                let k = self.fish_max * 0.7;
                self.run = (4.0 * self.salmon * (-self.salmon / k).exp()).max(2.0);
                self.salmon = 0.0;
            }
        }
    }
}

impl World {
    pub fn season(&self) -> Season {
        Season::at(self.now)
    }

    pub(crate) fn small_life(&mut self) {
        let now = self.now;
        for p in &mut self.land.places {
            let Place {
                small,
                grass,
                grass_max,
                ..
            } = p;
            small.hour(
                now,
                if *grass_max > 0.0 {
                    *grass / *grass_max
                } else {
                    0.0
                },
            );
        }
        // In spring a plane drops young fish into water that somebody found empty.
        if self.season() == Season::Spring && now % DAY / HOUR == 9 {
            for p in 0..self.land.places.len() {
                let s = &mut self.land.places[p].small;
                if s.noticed == 0 {
                    continue;
                }
                let cause = std::mem::take(&mut s.noticed);
                if s.fish >= s.fish_max * 0.4 {
                    continue;
                }
                let young = (s.fish_max * 0.5).round();
                s.fish += young;
                s.run = s.run.max(s.fish_max * 0.4);
                let who = self.book.events[cause as usize].who;
                let at = Some(p as PlaceId);
                self.note(What::Restocked, who, None, at, cause, young as i64);
            }
        }
    }

    /// Fishes here for a while, for `most` fish on a good day.
    pub(crate) fn catch_fish(&mut self, id: Id, at: PlaceId, most: f32) -> f32 {
        let luck = self.rng.range(0.0, 1.0);
        let s = &mut self.land.places[at as usize].small;
        let got = s.take_fish((most * s.fishing() * luck).round());
        if got == 0.0 && s.noticed == 0 && s.fish < s.fish_max * EMPTY {
            let e = self.note(What::FishedOut, id, None, Some(at), 0, 0);
            self.land.places[at as usize].small.noticed = e;
        }
        got
    }

    /// Somebody the world does not know, such as the player, is at `pos`. Animals
    /// within `radius` that are awake take fright, run, and avoid the place for a while.
    /// Says who ran.
    pub fn startle(&mut self, pos: Vec2, radius: f32) -> Vec<Id> {
        let mut ran = self.near(pos, radius);
        ran.retain(|&i| self.beings[i as usize].act != Act::Rest && self.scare(i));
        ran
    }

    /// Something frightening is right beside this animal, asleep or not. It runs to
    /// another place and avoids this one for a while. False if it does not run:
    /// it is on its way already, or nothing frightens it.
    pub fn scare(&mut self, id: Id) -> bool {
        let b = &self.beings[id as usize];
        let runs =
            b.alive && b.trip.is_none() && matches!(b.soul, Soul::Animal(s) if s != Species::Bear);
        if runs {
            let here = b.at;
            self.frighten(id, here, 0.5);
            self.flee(id, here);
        }
        runs
    }

    // ---- meetings ----

    /// What `id` thinks of `other`: above 0 a friend, below 0 one to give way to.
    pub fn regard(&self, id: Id, other: Id) -> f32 {
        self.beings[id as usize]
            .known
            .iter()
            .find(|k| k.0 == other)
            .map_or(0.0, |k| k.1)
    }

    fn regard_by(&mut self, id: Id, other: Id, by: f32) -> f32 {
        let known = &mut self.beings[id as usize].known;
        if let Some(k) = known.iter_mut().find(|k| k.0 == other) {
            k.1 = (k.1 + by).clamp(-1.0, 1.0);
            return k.1;
        }
        if known.len() >= 8 {
            known.remove(0);
        }
        known.push((other, by));
        by
    }

    /// Two animals that do not eat each other come face to face.
    pub(crate) fn face(&mut self, id: Id, other: Id, here: PlaceId) {
        let (Soul::Animal(a), Soul::Animal(b)) = (
            self.beings[id as usize].soul,
            self.beings[other as usize].soul,
        ) else {
            return;
        };
        let asleep = |i: Id| self.beings[i as usize].act == Act::Rest;
        if asleep(id) || asleep(other) {
            return;
        }
        let (na, nb) = (a.nature(), b.nature());
        if a == b && na.herd > 1 {
            // Those that live together sniff, call, and remember each other.
            let was = self.regard(id, other);
            let now = self.regard_by(id, other, 0.12);
            self.regard_by(other, id, 0.12);
            if was < 0.5 && now >= 0.5 && !na.grazes {
                self.note(What::Bonded, id, Some(other), Some(here), 0, 0);
            }
            return;
        }
        let proud = |n: &Nature| n.mass > 5.0 && !n.grazes;
        let worth_it = self.kind(here) == PlaceKind::Waterhole
            || self
                .carcasses
                .iter()
                .any(|c| c.place == here && c.meat > CARCASS_OFFER_MEAT);
        if proud(na) && proud(nb) && worth_it {
            self.stand(id, other, here);
        }
    }

    /// Neither wants to leave the water or the meat. Weight, health and hunger decide.
    fn stand(&mut self, id: Id, other: Id, here: PlaceId) {
        let mut might = |i: Id| {
            let b = &self.beings[i as usize];
            let Soul::Animal(s) = b.soul else { return 0.0 };
            s.nature().mass * b.health * (1.0 + 0.5 * b.hunger) * self.rng.range(0.7, 1.3)
        };
        let (a, b) = (might(id), might(other));
        let (win, lose) = if a >= b { (id, other) } else { (other, id) };
        let near = a.min(b) / a.max(b).max(0.001);
        let known = self.regard(lose, win) < -0.3;
        // Cheetahs yield rather than risk a lethal brawl with heavier rivals over meat or water.
        let yields = matches!(self.beings[lose as usize].soul, Soul::Animal(Species::Cheetah))
            && !matches!(self.beings[win as usize].soul, Soul::Animal(Species::Cheetah));
        if near > 0.75 && !known && !yields && self.rng.chance(0.35) {
            let e = self.note(What::Clashed, win, Some(lose), Some(here), 0, 0);
            let (deep, light) = (self.rng.range(0.1, 0.4), self.rng.range(0.02, 0.15));
            self.weakens(lose, deep, Some(win), e);
            self.weakens(win, light, Some(lose), e);
        } else if !known {
            self.note(What::StoodGround, win, Some(lose), Some(here), 0, 0);
        }
        self.regard_by(lose, win, -0.4);
        if self.beings[lose as usize].alive && self.beings[lose as usize].trip.is_none() {
            self.frighten(lose, here, 0.35);
            self.flee(lose, here);
        }
    }

    /// Friends of `id` that are here with it.
    pub(crate) fn packmates(&self, id: Id, here: PlaceId) -> usize {
        self.land.places[here as usize]
            .here
            .iter()
            .filter(|&&o| self.regard(id, o) >= 0.5)
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_ignores_carcass_scraps_below_threshold() {
        let mut w = World::small(7);
        let bear = (0..w.beings.len() as Id)
            .find(|&i| w.beings[i as usize].soul == Soul::Animal(Species::Bear))
            .unwrap();
        let puma = (0..w.beings.len() as Id)
            .find(|&i| w.beings[i as usize].soul == Soul::Animal(Species::Puma))
            .unwrap();
        let meadow = w.land.in_town(0, PlaceKind::Meadow).next().unwrap();
        for id in [bear, puma] {
            let old = w.beings[id as usize].at;
            w.land.places[old as usize].here.retain(|&o| o != id);
            w.beings[id as usize].at = meadow;
            w.beings[id as usize].trip = None;
            w.beings[id as usize].act = Act::Idle;
            w.land.places[meadow as usize].here.push(id);
        }
        let pos = w.land.places[meadow as usize].pos;
        w.carcasses.push(Carcass {
            place: meadow,
            pos,
            of: 9999,
            meat: CARCASS_OFFER_MEAT * 0.5,
            since: w.now,
            event: 0,
        });

        w.face(bear, puma, meadow);
        assert_eq!(w.regard(bear, puma), 0.0);
        assert_eq!(w.regard(puma, bear), 0.0);
        assert!(w.beings[bear as usize].trip.is_none());
        assert!(w.beings[puma as usize].trip.is_none());

        w.carcasses[0].meat = CARCASS_OFFER_MEAT + 1.0;
        w.face(bear, puma, meadow);
        assert!(w.regard(bear, puma) < 0.0 || w.regard(puma, bear) < 0.0);
    }
}
