//! Many spaces under one roof, and what people want them for.
//!
//! A big building is a [`House`]: a stack of places at one address, each with
//! its own use, rent and people. An office and a lab give work, a hotel takes
//! guests on holiday or on business and couples for an evening, flats are
//! homes like any other, and a studio waits for somebody with an idea that
//! will not leave them alone.

use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::nature::Season;
use crate::living::story::What;
use crate::living::world::{Purse, World};
use serde::{Deserialize, Serialize};

/// Something somebody has to make, whether or not anybody wants it.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Project {
    pub who: Id,
    pub place: PlaceId,
    /// Which of [`IDEAS`].
    pub idea: u8,
    /// Hours put in, and hours it takes.
    pub done: f32,
    pub takes: f32,
    /// Weeks the rent was not paid.
    pub owed: u8,
}

pub const IDEAS: [&str; 14] = [
    "a map of every cat in town",
    "an organ made of milk bottles",
    "a film without an ending",
    "a quilt of everybody's old shirts",
    "a perfume that smells of rain",
    "a clock that only runs at night",
    "songs for owls",
    "a museum of lost buttons",
    "the whole town in matchsticks",
    "a chess set for crows",
    "a chair for two people who are not talking",
    "letters to the moon, set in lead type",
    "a radio play about the waterhole",
    "a boat for a town without a sea",
];

/// Rooms in a hotel, for a small one.
const BEDS: f32 = 9.0;
const NIGHT: i64 = 9_500;

impl World {
    pub fn project(&self, id: Id) -> Option<&Project> {
        self.projects.iter().find(|p| p.who == id)
    }

    pub(crate) fn is_let(&self, studio: PlaceId) -> bool {
        self.projects.iter().any(|p| p.place == studio)
    }

    /// How many strangers sleep in this hotel tonight, for a game to show.
    pub fn guests(&self, hotel: PlaceId) -> u16 {
        self.estate(hotel).map_or(0, |e| e.guests)
    }

    /// The evening train: people on holiday, most in summer, and people on
    /// business, most in the middle of the week.
    pub(crate) fn guests_come(&mut self) {
        let holiday = match self.season() {
            Season::Summer => 0.6,
            Season::Spring | Season::Autumn => 0.35,
            Season::Winter => 0.2,
        };
        let business = if self.now / DAY % 7 < 4 { 0.35 } else { 0.05 };
        for f in 0..self.firms.len() {
            let place = self.firms[f].place;
            if self.kind(place) != PlaceKind::Hotel {
                continue;
            }
            let full = (holiday + business) * self.rng.range(0.7, 1.2);
            // Nobody at the desk, nobody gets a key.
            let n = if self.open(place) {
                (BEDS * full.min(1.0)).round() as i64
            } else {
                0
            };
            self.pay(Purse::Outside, Purse::Firm(f as u32), n * NIGHT);
            if let Some(e) = &mut self.estates[place as usize] {
                e.guests = n as u16;
            }
        }
    }

    /// Hours at the studio. In the end it is done, and people come, or not.
    pub(crate) fn work_on_it(&mut self, id: Id, hours: f32) {
        let Some(i) = self.projects.iter().position(|p| p.who == id) else {
            return;
        };
        self.who_mut(id).bored *= 0.25;
        self.projects[i].done += hours;
        let p = self.projects[i];
        if p.done < p.takes {
            return;
        }
        self.projects.remove(i);
        let good = self.who(id).nature.diligent * 0.45 + self.rng.unit() * 0.75;
        let luck = i64::from(good > 0.5) + i64::from(good > 0.8);
        if luck == 2 {
            // Word gets out of town.
            let paid = 150_000 + self.rng.below(90) as i64 * 10_000;
            self.pay(Purse::Outside, Purse::Person(id), paid);
        }
        let why = self.beings[id as usize].threads.dream;
        let n = i64::from(p.idea) + 100 * luck;
        let e = self.note(What::Finished, id, None, Some(p.place), why, n);
        self.beings[id as usize].threads.dream = e;
        if luck == 2 {
            self.beings[id as usize].threads.money = e;
        }
    }

    pub(crate) fn take_studio(&mut self, id: Id, place: PlaceId) -> bool {
        let Some(e) = self.estate(place).copied() else {
            return false;
        };
        if self.is_let(place) || self.project(id).is_some() || self.who(id).money < e.rent {
            return false;
        }
        self.pay(Purse::Person(id), self.landlord(place), e.rent);
        let idea = self.rng.below(IDEAS.len()) as u8;
        let takes = self.rng.range(60.0, 220.0);
        self.projects.push(Project {
            who: id,
            place,
            idea,
            done: 0.0,
            takes,
            owed: 0,
        });
        // A broken heart, a lost job or a death often comes before it.
        let t = self.beings[id as usize].threads;
        let why = [t.love, t.work, t.home]
            .into_iter()
            .filter(|&e| e != 0 && self.book.events[e as usize].when + 20 * DAY > self.now)
            .max()
            .unwrap_or(0);
        let e = self.note(
            What::TookStudio,
            id,
            None,
            Some(place),
            why,
            i64::from(idea),
        );
        self.beings[id as usize].threads.dream = e;
        true
    }

    /// No money for the rent, or no heart for the idea.
    fn gave_up(&mut self, i: usize) {
        let p = self.projects.remove(i);
        let t = self.beings[p.who as usize].threads;
        let broke = p.owed >= 2;
        let why = if broke { t.money } else { t.dream };
        let n = i64::from(p.idea) + 100 * i64::from(broke);
        let e = self.note(What::GaveUp, p.who, None, Some(p.place), why, n);
        self.beings[p.who as usize].threads.dream = e;
    }

    /// Rent for the studios, and somebody for those that stand empty.
    pub(crate) fn studio_week(&mut self, people: &[Id]) {
        let mut i = 0;
        while i < self.projects.len() {
            let p = self.projects[i];
            let rent = self.estate(p.place).map_or(0, |e| e.rent);
            let b = &self.beings[p.who as usize];
            if !b.alive {
                self.projects.remove(i);
                continue;
            }
            // Some of them lose heart, the untidy ones more.
            let lost_heart = 0.02 + 0.12 * (1.0 - self.who(p.who).nature.diligent);
            // Food and the room come first.
            if p.done < p.takes * 0.7 && self.rng.chance(lost_heart) {
                self.gave_up(i);
                continue;
            } else if self.who(p.who).money >= rent + self.rent_of(p.who) {
                self.pay(Purse::Person(p.who), self.landlord(p.place), rent);
                self.projects[i].owed = 0;
            } else {
                self.projects[i].owed += 1;
                if p.owed >= 2 {
                    self.gave_up(i);
                    continue;
                }
            }
            i += 1;
        }
        for place in 0..self.estates.len() as PlaceId {
            if self.kind(place) != PlaceKind::Studio || self.is_let(place) {
                continue;
            }
            let Some(e) = self.estate(place).copied() else {
                continue;
            };
            let town = self.land.places[place as usize].town;
            let itch = |id: Id| {
                let p = self.who(id);
                p.nature.bold * 0.5
                    + (1.0 - p.nature.social) * 0.2
                    + p.bored * 0.3
                    + self.rng_peek(id + place, 100) as f32 * 0.005
            };
            let best = people
                .iter()
                .copied()
                .filter(|&i| {
                    let (b, p) = (&self.beings[i as usize], self.who(i));
                    b.alive
                        && b.town == town
                        && !self.is_player(i)
                        && p.jailed_until < self.now
                        && p.money > e.rent * 4
                        && self.project(i).is_none()
                })
                .max_by(|&a, &b| itch(a).total_cmp(&itch(b)).then(a.cmp(&b)));
            if let Some(id) = best.filter(|&i| itch(i) > 0.75)
                && self.rng.chance(0.3)
            {
                self.take_studio(id, place);
            }
        }
    }
}
