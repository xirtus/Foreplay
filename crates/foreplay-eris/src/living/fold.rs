//! A whole quarter in as few bytes as it takes.
//!
//! People, animals and the book go through [`World::pack`]. Everything else is
//! written field by field, so what somebody adds to a job or a circle is kept
//! without a line here. The land is not written at all: it grows again from its
//! seed, and only what changed on it is.

use crate::living::circles::{Circle, Mayor, Race};
use crate::living::danger::Street;
use crate::living::estate::Estate;
use crate::living::land::{Land, PlaceId};
use crate::living::life::*;
use crate::living::love::{Funeral, Kid};
use crate::living::market::Market;
use crate::living::rng::Rng;
use crate::living::spaces::Project;
use crate::living::stuff::{Pile, Spot};
use crate::living::ways::Party;
use crate::living::world::{Rules, Tally, World};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::BTreeMap;

/// What changes on a place.
#[derive(Default, Serialize, Deserialize)]
struct Ground {
    grass: f32,
    scraps: f32,
    mice: f32,
    berries: f32,
    fish: f32,
    salmon: f32,
    run: f32,
    noticed: u32,
}

#[derive(Serialize, Deserialize)]
struct Fold {
    now: Time,
    seed: u64,
    rules: Rules,
    /// Only for places where there is something.
    ground: Vec<(PlaceId, Ground)>,
    here: Vec<(PlaceId, Vec<Id>)>,
    firms: Vec<Firm>,
    jobs: Vec<Job>,
    cases: Vec<Case>,
    kids: Vec<Kid>,
    funerals: Vec<Funeral>,
    parties: Vec<Party>,
    circles: Vec<Circle>,
    races: Vec<Option<Race>>,
    mayors: Vec<Option<Mayor>>,
    projects: Vec<Project>,
    estates: Vec<Option<Estate>>,
    carcasses: Vec<Carcass>,
    streets: BTreeMap<u32, Street>,
    lurking: Vec<Id>,
    escorts: BTreeMap<(Id, Id), Time>,
    lying: BTreeMap<Spot, Vec<Pile>>,
    town_cash: Vec<i64>,
    outside: i64,
    tally: Tally,
    driving: Vec<Vec<Id>>,
    markets: Vec<Market>,
    hens: Vec<u32>,
    wild: Vec<Vec<u32>>,
    carries: Vec<Vec<u32>>,
    next_hour: Time,
    player: Option<Id>,
    along: Option<(Id, Time)>,
    /// Seconds from now, and who.
    alarms: Vec<(Time, Id)>,
    /// The kind of each being: 0 is a person.
    souls: Vec<u8>,
    beings: Vec<u8>,
    events: u32,
    book: Vec<u8>,
}

impl World {
    /// Writes everything down. Nothing of it can be watched or played while folded.
    pub fn fold(mut self) -> Vec<u8> {
        self.watch(None);
        let mut alarms: Vec<(Time, Id)> = self
            .alarms
            .iter()
            .filter(|Reverse((_, stamp, id))| {
                let b = &self.beings[*id as usize];
                b.alive && b.stamp == *stamp
            })
            .map(|Reverse((at, _, id))| (at.saturating_sub(self.now), *id))
            .collect();
        alarms.sort_unstable();
        let souls = self.beings.iter().map(|b| match b.soul {
            Soul::Person(_) => 0,
            Soul::Animal(s) => s as u8 + 1,
        });
        let mut ground = Vec::new();
        let mut here = Vec::new();
        for (i, p) in self.land.places.iter_mut().enumerate() {
            let s = &p.small;
            let g = Ground {
                grass: p.grass,
                scraps: p.scraps,
                mice: s.mice,
                berries: s.berries,
                fish: s.fish,
                salmon: s.salmon,
                run: s.run,
                noticed: s.noticed,
            };
            if [
                g.grass, g.scraps, g.mice, g.berries, g.fish, g.salmon, g.run,
            ] != [0.0; 7]
                || g.noticed != 0
            {
                ground.push((i as PlaceId, g));
            }
            if !p.here.is_empty() {
                here.push((i as PlaceId, std::mem::take(&mut p.here)));
            }
        }
        let f = Fold {
            now: self.now,
            seed: self.seed,
            rules: self.rules,
            ground,
            here,
            alarms,
            souls: souls.collect(),
            beings: self.pack_all(),
            events: self.book.events.len() as u32,
            book: self.pack_book(),
            firms: self.firms,
            jobs: self.jobs,
            cases: self.cases,
            kids: self.kids,
            funerals: self.funerals,
            parties: self.parties,
            circles: self.circles,
            races: self.races,
            mayors: self.mayors,
            projects: self.projects,
            estates: self.estates,
            carcasses: self.carcasses,
            streets: self.streets,
            lurking: self.lurking,
            escorts: self.escorts,
            lying: self.lying,
            town_cash: self.town_cash,
            outside: self.outside,
            tally: self.tally,
            driving: self.driving,
            markets: self.markets,
            hens: self.hens,
            wild: self.wild.iter().map(|w| w.to_vec()).collect(),
            carries: self.carries.iter().map(|w| w.to_vec()).collect(),
            next_hour: self.next_hour,
            player: self.player,
            along: self.along,
        };
        let plain = postcard::to_allocvec(&f).expect("plain data");
        miniz_oxide::deflate::compress_to_vec(&plain, 6)
    }

    /// Opens what [`World::fold`] wrote, on the same land.
    pub fn unfold(land: Land, folded: &[u8]) -> Self {
        let plain = miniz_oxide::inflate::decompress_to_vec(folded).expect("a folded world");
        let f: Fold = postcard::from_bytes(&plain).expect("a folded world");
        let mut w = Self::empty(land, f.seed);
        w.now = f.now;
        w.rules = f.rules;
        for (i, g) in f.ground {
            let p = &mut w.land.places[i as usize];
            (p.grass, p.scraps) = (g.grass, g.scraps);
            let s = &mut p.small;
            (s.mice, s.berries, s.fish) = (g.mice, g.berries, g.fish);
            (s.salmon, s.run, s.noticed) = (g.salmon, g.run, g.noticed);
        }
        w.unpack_book(&f.book);
        w.book.events.next_is(f.events);
        w.unpack_all(&f.souls, &f.beings);
        for p in &mut w.land.places {
            p.here.clear();
        }
        for (i, h) in f.here {
            w.land.places[i as usize].here = h;
        }
        for b in &mut w.beings {
            b.stamp = 0;
        }
        w.alarms = f
            .alarms
            .into_iter()
            .map(|(at, id)| Reverse((f.now + at, 0, id)))
            .collect();
        for (to, from) in w.wild.iter_mut().zip(&f.wild) {
            to.copy_from_slice(from);
        }
        for (to, from) in w.carries.iter_mut().zip(&f.carries) {
            to.copy_from_slice(from);
        }
        w.firms = f.firms;
        w.jobs = f.jobs;
        w.cases = f.cases;
        w.kids = f.kids;
        w.funerals = f.funerals;
        w.parties = f.parties;
        w.circles = f.circles;
        w.races = f.races;
        w.mayors = f.mayors;
        w.projects = f.projects;
        w.estates = f.estates;
        w.carcasses = f.carcasses;
        w.streets = f.streets;
        w.lurking = f.lurking;
        w.escorts = f.escorts;
        w.lying = f.lying;
        w.town_cash = f.town_cash;
        w.outside = f.outside;
        w.tally = f.tally;
        w.driving = f.driving;
        w.markets = f.markets;
        w.hens = f.hens;
        w.next_hour = f.next_hour;
        w.player = f.player;
        w.along = f.along;
        for (id, b) in w.beings.iter().enumerate() {
            if b.alive {
                if matches!(b.soul, Soul::Person(_)) {
                    w.people.push(id as Id);
                }
                if b.trip.is_some() {
                    w.travelling.push(id as Id);
                }
            }
        }
        w.rng = Rng::new(f.seed ^ u64::from(f.now));
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_preserves_noticed_when_ground_floats_are_zero() {
        let mut w = World::small(13);
        let idx = 0;
        let p = &mut w.land.places[idx];
        p.grass = 0.0;
        p.scraps = 0.0;
        p.small.mice = 0.0;
        p.small.berries = 0.0;
        p.small.fish = 0.0;
        p.small.salmon = 0.0;
        p.small.run = 0.0;
        p.small.noticed = 42;

        let bytes = w.fold();
        let reopened = World::unfold(Land::grow(13, 1, 42), &bytes);
        assert_eq!(reopened.land.places[idx].small.noticed, 42);
    }
}
