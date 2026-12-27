//! What lies about, and what comes of it.
//!
//! There is one table of materials and a handful of laws that ask nothing but
//! what the table says:
//!
//! - **Touching passes it on.** Whoever walks through something carries a little of
//!   it on shoes, paws or fur, and leaves some where they go next.
//! - **Licking swallows it.** An animal cleans itself when it rests; a person eats
//!   with the hands they have.
//! - **Size sets the dose.** What does nothing to a cook can kill a cat.
//! - **Wet is slippery, sharp cuts,** and it is worse in the dark, drunk or old.
//! - **Noses follow smell**, and whoever finds something of worth has to decide.
//! - **It dries, rots, or somebody mops it up**, and then the floor is wet.
//!
//! No law names two materials, and none knows what will happen. Everything that
//! lies about remembers the event it came from, so a chain can be read back.

use crate::living::land::{Leg, PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::nature::Season;
use crate::living::story::{EventId, What};
use crate::living::ways::Part;
use crate::living::world::{Purse, World};
use crate::living::wounds::{Blow, How};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum Stuff {
    Drink,
    Glass,
    Blood,
    Oil,
    Coolant,
    Food,
    Trash,
    Sick,
    Soap,
    Bait,
    Pills,
    Chocolate,
    Purse,
}

/// All that the laws know of a material.
#[derive(Clone, Copy, Debug)]
pub struct Matter {
    pub name: &'static str,
    /// How slippery it makes the floor.
    pub wet: f32,
    /// How well it clings to whoever touches it.
    pub sticky: f32,
    pub sharp: f32,
    /// How far it draws a nose.
    pub smell: f32,
    /// Grams for each kilogram of body that kill. 0 is harmless.
    pub deadly: f32,
    /// How much of it is food.
    pub feeds: f32,
    /// How easily it makes ill.
    pub germs: f32,
    /// Money to whoever finds it.
    pub worth: bool,
    /// Hours until half of it is gone.
    pub lasts: f32,
}

const INERT: Matter = Matter {
    name: "",
    wet: 0.0,
    sticky: 0.0,
    sharp: 0.0,
    smell: 0.0,
    deadly: 0.0,
    feeds: 0.0,
    germs: 0.0,
    worth: false,
    lasts: 24.0,
};

impl Stuff {
    pub const ALL: [Self; 13] = [
        Self::Drink,
        Self::Glass,
        Self::Blood,
        Self::Oil,
        Self::Coolant,
        Self::Food,
        Self::Trash,
        Self::Sick,
        Self::Soap,
        Self::Bait,
        Self::Pills,
        Self::Chocolate,
        Self::Purse,
    ];

    pub fn matter(self) -> &'static Matter {
        static ALL: [Matter; 13] = [
            Matter {
                name: "spilled liquor",
                wet: 0.7,
                sticky: 0.5,
                // About 5 g of alcohol for each kilogram.
                deadly: 13.0,
                lasts: 9.0,
                ..INERT
            },
            Matter {
                name: "broken glass",
                sharp: 1.0,
                lasts: 60.0,
                ..INERT
            },
            Matter {
                name: "blood",
                wet: 0.4,
                sticky: 0.6,
                smell: 0.6,
                germs: 0.1,
                lasts: 16.0,
                ..INERT
            },
            Matter {
                name: "oil",
                wet: 1.0,
                sticky: 0.8,
                deadly: 30.0,
                lasts: 60.0,
                ..INERT
            },
            Matter {
                // Sweet, and a spoonful kills a cat.
                name: "coolant",
                wet: 0.6,
                sticky: 0.6,
                smell: 0.3,
                deadly: 1.6,
                feeds: 0.02,
                lasts: 14.0,
                ..INERT
            },
            Matter {
                name: "leftovers",
                wet: 0.1,
                sticky: 0.1,
                smell: 0.8,
                feeds: 1.0,
                germs: 0.05,
                lasts: 20.0,
                ..INERT
            },
            Matter {
                name: "trash",
                sticky: 0.05,
                sharp: 0.05,
                smell: 0.7,
                feeds: 0.2,
                germs: 0.3,
                lasts: 72.0,
                ..INERT
            },
            Matter {
                name: "vomit",
                wet: 0.7,
                sticky: 0.5,
                smell: 0.4,
                germs: 1.0,
                lasts: 10.0,
                ..INERT
            },
            Matter {
                name: "soapy water",
                wet: 1.0,
                sticky: 0.2,
                deadly: 60.0,
                lasts: 1.5,
                ..INERT
            },
            Matter {
                name: "poisoned meat",
                smell: 1.0,
                deadly: 4.0,
                feeds: 1.0,
                lasts: 70.0,
                ..INERT
            },
            Matter {
                name: "pills",
                smell: 0.1,
                deadly: 0.15,
                feeds: 0.05,
                lasts: 60.0,
                ..INERT
            },
            Matter {
                name: "chocolate",
                sticky: 0.1,
                smell: 0.8,
                deadly: 28.0,
                feeds: 1.0,
                lasts: 40.0,
                ..INERT
            },
            Matter {
                name: "a purse",
                worth: true,
                lasts: 300.0,
                ..INERT
            },
        ];
        &ALL[self as usize]
    }

    pub(crate) fn of(n: i64) -> Self {
        Self::ALL[n as usize % Self::ALL.len()]
    }
}

/// Where something can lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Spot {
    At(PlaceId),
    /// On a road, by its number.
    Road(u32),
}

/// Something on the ground.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Pile {
    pub stuff: Stuff,
    /// Grams, or cents where it is worth something.
    pub much: f32,
    /// What it came from.
    pub event: EventId,
    /// Whose doing it was, or whose it is.
    pub whose: Option<Id>,
    /// On a road: how far along it (m).
    pub along: f32,
}

/// Something on a body, in grams, or in it, where 1 is deadly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Smear {
    pub stuff: Stuff,
    pub much: f32,
    pub event: EventId,
}

/// The most kinds of stuff one body carries.
const MOST: usize = 4;
/// Hours until half a dose has left the body.
const CLEARS: f32 = 16.0;

impl World {
    /// Puts something down.
    pub fn spill(
        &mut self,
        spot: Spot,
        stuff: Stuff,
        much: f32,
        event: EventId,
        whose: Option<Id>,
    ) {
        self.leave_at(spot, 0.0, stuff, much, event, whose);
    }

    fn leave_at(
        &mut self,
        spot: Spot,
        along: f32,
        stuff: Stuff,
        much: f32,
        event: EventId,
        whose: Option<Id>,
    ) {
        if much < 0.5 {
            return;
        }
        let all = self.lying.entry(spot).or_default();
        let same = |p: &&mut Pile| {
            p.stuff == stuff && !stuff.matter().worth && (p.along - along).abs() < 30.0
        };
        match all.iter_mut().find(same) {
            Some(p) => {
                // The bigger part says where it came from.
                if much > p.much {
                    (p.event, p.whose) = (event, whose);
                }
                p.much += much;
            }
            None => all.push(Pile {
                stuff,
                much,
                event,
                whose,
                along,
            }),
        }
    }

    /// Everything that lies at a place.
    pub fn lies_at(&self, spot: Spot) -> &[Pile] {
        self.lying.get(&spot).map_or(&[], Vec::as_slice)
    }

    /// The road somebody is on, and how far along it.
    pub(crate) fn road_under(&self, id: Id) -> Option<(u32, f32)> {
        let t = self.beings[id as usize].trip.as_ref()?;
        let whole: f32 = t.legs.iter().map(|l| l.length()).sum();
        let gone = self.now.saturating_sub(t.left) as f32;
        let mut go = whole * (gone / (t.arrive - t.left).max(1) as f32).min(1.0);
        for l in &t.legs {
            if go <= l.length() {
                return Some((l.road, l.s0 + (l.s1 - l.s0).signum() * go));
            }
            go -= l.length();
        }
        t.legs.last().map(|l| (l.road, l.s1))
    }

    /// Leaves something on the road under somebody, or where they stand.
    pub(crate) fn leave_under(
        &mut self,
        under: Option<(u32, f32)>,
        at: PlaceId,
        stuff: Stuff,
        much: f32,
        event: EventId,
        whose: Option<Id>,
    ) {
        match under {
            Some((r, along)) => self.leave_at(Spot::Road(r), along, stuff, much, event, whose),
            None => self.spill(Spot::At(at), stuff, much, event, whose),
        }
    }

    // ---- what the laws do ----

    /// Everything on the way that `id` has just gone.
    pub(crate) fn walked(&mut self, id: Id, legs: &[Leg]) {
        if self.lying.is_empty() {
            return;
        }
        let wide = if self.is_person(id) { 0.4 } else { 0.1 };
        let mut hits = [0usize; 8];
        let mut spill = Vec::new();
        for l in legs {
            let spot = Spot::Road(l.road);
            let Some(piles) = self.lying.get(&spot) else {
                continue;
            };
            if piles.is_empty() {
                continue;
            }
            let (low, high) = (l.s0.min(l.s1), l.s0.max(l.s1));
            let mut count = 0usize;
            spill.clear();
            for (i, p) in piles.iter().enumerate() {
                if (low..=high).contains(&p.along) {
                    if count < hits.len() && spill.is_empty() {
                        hits[count] = i;
                        count += 1;
                    } else {
                        if spill.is_empty() {
                            spill.extend_from_slice(&hits[..count]);
                        }
                        spill.push(i);
                    }
                }
            }
            let indices: &[usize] = if spill.is_empty() {
                &hits[..count]
            } else {
                &spill
            };
            for &i in indices {
                // A road is wide, and a small thing walks round a puddle.
                if self.rng.chance(wide) {
                    self.touch(id, spot, i);
                }
                if !self.beings[id as usize].alive {
                    return;
                }
            }
        }
    }

    /// Comes in with what is on the shoes, and meets what lies here.
    pub(crate) fn steps_in(&mut self, id: Id, place: PlaceId) {
        if self.lying.is_empty() && self.beings[id as usize].on.is_empty() {
            return;
        }
        let spot = Spot::At(place);
        let n = self.lying.get(&spot).map_or(0, Vec::len);
        for i in 0..n {
            if self.rng.chance(0.6) {
                self.touch(id, spot, i);
            }
            if !self.beings[id as usize].alive {
                return;
            }
        }
        if self.beings[id as usize].on.is_empty() {
            return;
        }
        let mut on = std::mem::take(&mut self.beings[id as usize].on);
        for s in &mut on {
            if s.much > 3.0 {
                let left = s.much * 0.35;
                s.much -= left;
                self.spill(spot, s.stuff, left, s.event, Some(id));
            }
        }
        self.beings[id as usize].on = on;
    }

    /// One body and one thing on the ground.
    fn touch(&mut self, id: Id, spot: Spot, i: usize) {
        let Some(&pile) = self.lies_at(spot).get(i) else {
            return;
        };
        let m = pile.stuff.matter();
        if m.worth {
            if self.is_person(id) && pile.whose != Some(id) {
                self.finds(id, spot, i, pile);
            }
            return;
        }
        // A puddle is easier to miss than a flood.
        if pile.much < 1.0 || !self.rng.chance(pile.much / (pile.much + 90.0)) {
            return;
        }
        let place = self.near_spot(id, spot);
        let person = self.is_person(id);
        let mass = self.mass(id);
        let dark = dark(self.now);
        let blame = pile.whose.filter(|&w| w != id);
        if person {
            let p = self.who(id);
            let old = (p.age as f32 - 55.0).max(0.0) / 25.0;
            let clumsy = 1.0 + 3.0 * p.drunk + old + 0.7 * dark + 2.0 * p.hampered(Part::Leg);
            // Mats, handrails and a look at the floor.
            if self.rng.chance(m.wet * 0.008 * clumsy) {
                let e = self.note(
                    What::Slipped,
                    id,
                    blame,
                    Some(place),
                    pile.event,
                    pile.stuff as i64,
                );
                let hard = self.rng.range(0.03, 0.3) * (1.0 + 0.4 * old);
                self.struck(id, Blow::new(How::Fall, hard), None, e);
                self.holds_it_against(id, blame, 0.15, e);
            } else if self.rng.chance(m.sharp * 0.006 * clumsy) {
                self.cut(id, place, pile, blame);
            }
        } else if self.rng.chance(m.sharp * 0.08) && !self.flies(id) {
            self.cut(id, place, pile, blame);
        }
        if !self.beings[id as usize].alive {
            return;
        }
        // What can be eaten is eaten, by whoever is not too proud.
        if !person && m.feeds > 0.0 && self.beings[id as usize].hunger > 0.1 {
            self.eats_pile(id, spot, pile.stuff);
            return;
        }
        let room = mass.powf(0.7) * if person { 1.0 } else { 3.0 };
        let takes = m.sticky * (pile.much * 0.12).min(room);
        if takes > 0.3 {
            if let Some(p) = self.lying.get_mut(&spot).and_then(|l| l.get_mut(i)) {
                p.much -= takes;
            }
            self.smear(id, pile.stuff, takes, pile.event);
        }
    }

    fn cut(&mut self, id: Id, place: PlaceId, pile: Pile, blame: Option<Id>) {
        let e = self.note(
            What::Cut,
            id,
            blame,
            Some(place),
            pile.event,
            pile.stuff as i64,
        );
        let deep = self.rng.range(0.02, 0.12);
        self.struck(id, Blow::new(How::Sharp, deep), None, e);
        self.smear(id, Stuff::Blood, 5.0, e);
        if let Some(b) = blame {
            self.holds_it_against(id, Some(b), 0.08, e);
        }
    }

    fn near_spot(&self, id: Id, spot: Spot) -> PlaceId {
        match spot {
            Spot::At(p) => p,
            Spot::Road(_) => self.beings[id as usize].at,
        }
    }

    pub(crate) fn mass(&self, id: Id) -> f32 {
        match self.beings[id as usize].soul {
            Soul::Person(_) => 70.0,
            Soul::Animal(s) => s.nature().mass,
        }
    }

    fn flies(&self, id: Id) -> bool {
        matches!(self.beings[id as usize].soul, Soul::Animal(s) if s.flies())
    }

    pub(crate) fn smear(&mut self, id: Id, stuff: Stuff, much: f32, event: EventId) {
        self.has_stuff = true;
        let on = &mut self.beings[id as usize].on;
        if let Some(s) = on.iter_mut().find(|s| s.stuff == stuff) {
            if much > s.much {
                s.event = event;
            }
            s.much += much;
        } else if on.len() < MOST {
            on.push(Smear { stuff, much, event });
        }
    }

    /// Eats from a pile until it is full or the pile is gone.
    pub(crate) fn eats_pile(&mut self, id: Id, spot: Spot, stuff: Stuff) -> f32 {
        let full = self.mass(id) * 60.0;
        let hunger = self.beings[id as usize].hunger.clamp(0.0, 1.0);
        let m = stuff.matter();
        let Some(p) = self
            .lying
            .get_mut(&spot)
            .and_then(|l| l.iter_mut().find(|p| p.stuff == stuff))
        else {
            return 0.0;
        };
        // Of what hardly feeds it takes a few mouthfuls.
        let ate = (hunger * full * m.feeds.max(0.1)).min(p.much);
        p.much -= ate;
        let event = p.event;
        let b = &mut self.beings[id as usize];
        b.hunger = (b.hunger - ate * m.feeds / full).max(0.0);
        if m.feeds > 0.5 && ate > 1.0 {
            self.tally.meals += 1;
        }
        self.swallow(id, stuff, ate, event);
        ate
    }

    /// Cleans itself with its tongue.
    pub(crate) fn licks_itself(&mut self, id: Id) {
        for s in std::mem::take(&mut self.beings[id as usize].on) {
            self.swallow(id, s.stuff, s.much, s.event);
            if !self.beings[id as usize].alive {
                return;
            }
        }
    }

    /// Eats with the hands it has.
    pub(crate) fn eats_with_hands(&mut self, id: Id) {
        for i in 0..self.beings[id as usize].on.len() {
            let Some(&s) = self.beings[id as usize].on.get(i) else {
                return;
            };
            self.swallow(id, s.stuff, s.much * 0.05, s.event);
        }
    }

    fn swallow(&mut self, id: Id, stuff: Stuff, much: f32, event: EventId) {
        let m = stuff.matter();
        if self.is_person(id) {
            let sick = m.germs * much / (much + 25.0);
            if self.rng.chance(sick) && self.beings[id as usize].health > 0.6 {
                self.falls_ill(id, event);
            }
            return;
        }
        if m.deadly <= 0.0 {
            return;
        }
        let more = much / (m.deadly * self.mass(id));
        let was = self.beings[id as usize].dose.map_or(0.0, |d| d.much);
        self.has_stuff = true;
        let dose = &mut self.beings[id as usize].dose;
        match dose {
            Some(d) if d.much > more => d.much += more,
            _ => {
                *dose = Some(Smear {
                    stuff,
                    much: was + more,
                    event,
                });
            }
        }
        let d = dose.unwrap_or(Smear { stuff, much, event });
        if was < 0.4 && d.much >= 0.4 {
            let (at, owner) = (self.beings[id as usize].at, self.beings[id as usize].owner);
            let e = self.note(What::Poisoned, id, owner, Some(at), d.event, d.stuff as i64);
            if let Some(d) = &mut self.beings[id as usize].dose {
                d.event = e;
            }
            let b = &mut self.beings[id as usize];
            b.threads.body = e;
            self.pay_the_vet(id, e);
        }
    }

    /// Whoever can pay for it, and is up to see it, saves the animal.
    fn pay_the_vet(&mut self, pet: Id, e: EventId) {
        let cost = 18_000;
        let Some(o) = self.beings[pet as usize].owner else {
            return;
        };
        let awake = self.beings[o as usize].alive
            && !matches!(
                self.beings[o as usize].act,
                Act::Sleep | Act::Work | Act::Jail | Act::Heal
            );
        if awake && self.who(o).money > cost * 2 {
            self.pay(Purse::Person(o), Purse::Outside, cost);
            self.beings[pet as usize].dose = None;
            self.beings[o as usize].threads.money = e;
        }
    }

    /// Falls ill, and it shows.
    pub(crate) fn falls_ill(&mut self, id: Id, cause: EventId) {
        let at = self.beings[id as usize].at;
        let e = self.note(What::FellIll, id, None, Some(at), cause, 0);
        self.beings[id as usize].health = self.rng.range(0.3, 0.6);
        self.beings[id as usize].threads.body = e;
        self.spill(Spot::At(at), Stuff::Sick, 150.0, e, Some(id));
    }

    /// A night on which somebody may wake up ill, and what brought it.
    pub(crate) fn may_fall_ill(&mut self, id: Id) {
        let (strain, hunger) = (self.who(id).strain.0, self.beings[id as usize].hunger);
        let near = self.land.places[self.beings[id as usize].at as usize]
            .here
            .iter()
            .copied()
            .find(|&o| {
                o != id && self.is_person(o) && {
                    let b = &self.beings[o as usize];
                    b.health < 0.6
                        && self.book.events[b.threads.body as usize].what == What::FellIll
                }
            });
        let winter = self.season() == Season::Winter;
        // Whatever weighs most is what it came from.
        let ways = [
            (
                0.05,
                near.map_or(0, |o| self.beings[o as usize].threads.body),
            ),
            (0.05 * strain, self.strained_by(id)),
            (
                0.02 * (hunger - 0.8).max(0.0),
                self.beings[id as usize].threads.money,
            ),
        ];
        for (chance, cause) in ways {
            if cause != 0 && self.rng.chance(chance) {
                self.falls_ill(id, cause);
                return;
            }
        }
        // And the cold needs no reason.
        if winter && self.rng.chance(0.004) {
            self.falls_ill(id, 0);
        }
    }

    /// `id` thinks less of whoever left it there.
    fn holds_it_against(&mut self, id: Id, whom: Option<Id>, by: f32, e: EventId) {
        if let Some(w) = whom.filter(|&w| w != id && self.is_person(w))
            && self.is_person(id)
            && self.beings[id as usize].alive
        {
            self.warm(id, w, -by, e);
        }
    }

    // ---- lost and found ----

    /// Drops the purse on the way home.
    pub(crate) fn may_lose_purse(&mut self, id: Id, under: Option<(u32, f32)>) {
        let p = self.who(id);
        let lost = (p.money / 3).min(20_000);
        if p.drunk < 0.45 || lost < 2_000 || under.is_none() || !self.rng.chance(0.025 * p.drunk) {
            return;
        }
        let lost = self.pay(Purse::Person(id), Purse::Outside, lost);
        let (at, why) = (
            self.beings[id as usize].at,
            self.beings[id as usize].threads.body,
        );
        let e = self.note(What::LostPurse, id, None, Some(at), why, lost);
        self.leave_under(under, at, Stuff::Purse, lost as f32, e, Some(id));
    }

    fn finds(&mut self, id: Id, spot: Spot, i: usize, pile: Pile) {
        let Some(l) = self.lying.get_mut(&spot).filter(|l| i < l.len()) else {
            return;
        };
        // Its place stays, so that whoever counts along here does not miss one.
        l[i].much = 0.0;
        let cents = pile.much as i64;
        if cents == 0 {
            return;
        }
        let at = self.near_spot(id, spot);
        let owner = pile.whose.filter(|&o| self.beings[o as usize].alive);
        let p = self.who(id);
        let good = p.nature.honest + 0.4 * p.nature.kind - 0.5 * p.poor()
            + owner.map_or(0.0, |o| 0.5 * p.likes(o));
        let n = cents;
        if let Some(o) = owner.filter(|_| good > 0.9) {
            self.pay(Purse::Outside, Purse::Person(o), cents);
            let e = self.note(What::GaveBack, id, Some(o), Some(at), pile.event, n);
            self.warm(o, id, 0.3, e);
            self.warm(id, o, 0.1, e);
        } else {
            self.pay(Purse::Outside, Purse::Person(id), cents);
            self.note(What::KeptFind, id, pile.whose, Some(at), pile.event, n);
        }
    }

    // ---- where it comes from ----

    /// Drops a glass at the bar.
    pub(crate) fn may_spill(&mut self, id: Id, at: PlaceId) {
        let p = self.who(id);
        let drunk = p.drunk;
        let hand = p.hampered(Part::Arm);
        if !self.rng.chance(0.015 + 0.2 * drunk * drunk + 0.15 * hand) {
            return;
        }
        let body = self.beings[id as usize].threads.body;
        let why = if drunk > 0.62 || hand > 0.2 {
            body
        } else {
            self.strained_by(id)
        };
        let e = self.note(What::Spilled, id, None, Some(at), why, Stuff::Drink as i64);
        let much = self.rng.range(120.0, 450.0);
        self.spill(Spot::At(at), Stuff::Drink, much, e, Some(id));
        self.spill(Spot::At(at), Stuff::Glass, 120.0, e, Some(id));
    }

    /// What a crash leaves on the road.
    pub(crate) fn wreckage(
        &mut self,
        under: Option<(u32, f32)>,
        at: PlaceId,
        speed: f32,
        e: EventId,
        who: Id,
    ) {
        if speed < 6.0 {
            return;
        }
        let share = (speed / 16.0).min(1.0);
        for (stuff, much) in [
            (Stuff::Glass, 900.0),
            (Stuff::Oil, 1200.0),
            (Stuff::Coolant, 900.0),
        ] {
            self.leave_under(under, at, stuff, much * share, e, Some(who));
        }
    }

    /// What makes this way slippery for cars, if anything does.
    pub(crate) fn slick(&self, legs: &[Leg]) -> Option<EventId> {
        legs.iter()
            .flat_map(|l| {
                let (low, high) = (l.s0.min(l.s1), l.s0.max(l.s1));
                self.lies_at(Spot::Road(l.road))
                    .iter()
                    .filter(move |p| (low..=high).contains(&p.along))
            })
            .filter(|p| p.stuff.matter().wet * p.much > 300.0)
            .map(|p| p.event)
            .find(|&e| e != 0)
    }

    /// Somebody who has lost hens and has little patience puts out poisoned meat.
    /// So does somebody who has had enough of bears in the yard.
    pub(crate) fn may_lay_bait(&mut self, farm: PlaceId, thief: Id, e: EventId) {
        let home = self.kind(farm) == PlaceKind::Home;
        let boss = if home {
            self.folk_of(farm)
        } else {
            self.firm(farm).and_then(|f| f.boss)
        };
        let Some(boss) = boss else {
            return;
        };
        if self.is_player(boss) || !self.beings[boss as usize].alive {
            return;
        }
        let n = self.who(boss).nature;
        if self.rng.chance((0.75 - n.kind - 0.3 * n.honest).max(0.0)) {
            let e = self.note(What::LaidBait, boss, Some(thief), Some(farm), e, 0);
            self.spill(Spot::At(farm), Stuff::Bait, 400.0, e, Some(boss));
        }
    }

    /// A party leaves its traces.
    pub(crate) fn after_the_guests(&mut self, home: PlaceId, host: Id, guests: u32, e: EventId) {
        let n = guests as f32;
        for (stuff, much) in [
            (Stuff::Food, 150.0),
            (Stuff::Chocolate, 15.0),
            (Stuff::Drink, 60.0),
            (Stuff::Glass, 15.0),
        ] {
            self.spill(Spot::At(home), stuff, much * n, e, Some(host));
        }
    }

    // ---- noses ----

    /// What draws an animal from where it is: the place, how strong it smells, and
    /// how far off it is.
    pub(crate) fn scents(&self, id: Id, reach: f32) -> Vec<(PlaceId, f32, f32)> {
        let b = &self.beings[id as usize];
        let here = self.land.places[b.at as usize].pos;
        let mut out = Vec::new();
        let town = self.land.towns[b.town as usize].places.clone();
        for (spot, piles) in self.lying.range(Spot::At(town.start)..Spot::At(town.end)) {
            let &Spot::At(p) = spot else { continue };
            let far = self.land.places[p as usize].pos.distance(here);
            let smell: f32 = piles
                .iter()
                .filter(|p| p.stuff.matter().feeds > 0.1)
                .map(|p| p.stuff.matter().smell * (p.much / 400.0).min(1.5))
                .sum();
            if far < reach * smell.min(1.0) && smell > 0.15 {
                out.push((p, smell, far));
            }
        }
        out.sort_by(|a, b| (a.2 / a.1).total_cmp(&(b.2 / b.1)));
        out.truncate(3);
        out
    }

    /// An animal has come for what smelled so good.
    pub(crate) fn follows_nose(&mut self, id: Id, at: PlaceId) {
        let spot = Spot::At(at);
        let best = self
            .lies_at(spot)
            .iter()
            .filter(|p| p.stuff.matter().feeds > 0.0 && p.much > 1.0)
            .max_by(|a, b| {
                let good = |p: &Pile| p.stuff.matter().smell * p.stuff.matter().feeds;
                good(a).total_cmp(&good(b))
            })
            .copied();
        let Some(pile) = best else { return };
        let starved = self.beings[id as usize].hunger > 0.7;
        self.eats_pile(id, spot, pile.stuff);
        if !self.beings[id as usize].alive || self.beings[id as usize].owner.is_some() {
            return;
        }
        // The bins are an everyday matter, unless something big comes, or it is in need.
        let bins = matches!(pile.stuff, Stuff::Food | Stuff::Trash);
        if bins && self.mass(id) < 30.0 {
            if starved {
                self.note(What::Bins, id, pile.whose, Some(at), pile.event, 0);
            }
            return;
        }
        let e = self.note(
            What::CameForSmell,
            id,
            pile.whose,
            Some(at),
            pile.event,
            pile.stuff as i64,
        );
        // Something this size in the yard is another matter.
        if self.mass(id) < 30.0 {
            return;
        }
        let seen = self.land.places[at as usize]
            .here
            .iter()
            .copied()
            .find(|&o| {
                self.is_person(o)
                    && !matches!(
                        self.beings[o as usize].act,
                        Act::Sleep | Act::Jail | Act::Heal
                    )
            });
        if let Some(o) = seen {
            let e = self.note(What::Scared, o, Some(id), Some(at), e, 0);
            self.holds_it_against(o, pile.whose, 0.2, e);
            self.frighten(id, at, 0.8);
            self.may_lay_bait(at, id, e);
        }
    }

    // ---- once an hour ----

    pub(crate) fn stuff_hour(&mut self, h: Time, today: Time) {
        if h == 21 {
            self.trash_out(today);
        }
        self.mop();
        if self.has_stuff {
            let mut any = false;
            for id in 0..self.beings.len() as Id {
                let b = &mut self.beings[id as usize];
                if !b.alive || b.on.is_empty() && b.dose.is_none() {
                    continue;
                }
                any = true;
                b.on.retain_mut(|s| {
                    s.much *= 0.5_f32.powf(1.0 / s.stuff.matter().lasts);
                    s.much > 0.5
                });
                let Some(d) = &mut b.dose else { continue };
                // It works for as long as it is in there.
                d.much *= 0.5_f32.powf(1.0 / CLEARS);
                let d = *d;
                if d.much > 0.4 {
                    b.health -= 0.09 * d.much * d.much;
                }
                if d.much < 0.03 {
                    b.dose = None;
                }
                if b.health <= 0.02 {
                    self.die(id, None, d.event);
                }
            }
            self.has_stuff = any;
        }
        if h == 12 {
            self.lonely_find_company();
        }
    }

    /// The bins go out, a different street each night, and the kitchens close.
    fn trash_out(&mut self, today: Time) {
        for p in 0..self.land.places.len() as PlaceId {
            let place = &self.land.places[p as usize];
            let kitchen = matches!(place.kind, PlaceKind::Diner);
            let home = place.kind == PlaceKind::Home && (p + today).is_multiple_of(7);
            if !kitchen && !home {
                continue;
            }
            // Whoever lives or cooks here filled it, and what brought them here is why.
            let who = if kitchen {
                self.jobs
                    .iter()
                    .filter(|j| j.place == p)
                    .find_map(|j| j.holder)
            } else {
                self.folk_of(p)
            };
            let Some(who) = who else { continue };
            let t = self.beings[who as usize].threads;
            let e = if kitchen { t.work } else { t.home };
            let stuff = if kitchen { Stuff::Food } else { Stuff::Trash };
            self.spill(Spot::At(p), stuff, 260.0, e, Some(who));
        }
    }

    /// Somebody who lives at `home`.
    fn folk_of(&self, home: PlaceId) -> Option<Id> {
        self.land.places[home as usize]
            .here
            .iter()
            .copied()
            .find(|&o| self.is_person(o) && self.who(o).home == Some(home))
    }

    /// It dries, it rots, and people clean up after each other.
    fn mop(&mut self) {
        let now = hour(self.now);
        let mut wet: Vec<(PlaceId, EventId, Option<Id>)> = Vec::new();
        for (spot, piles) in &mut self.lying {
            let mut mopped = None;
            // At a place somebody sees it, if anybody is up.
            let hand = match spot {
                &Spot::At(p) => {
                    let place = &self.land.places[p as usize];
                    let works = |o: &&Id| {
                        let b = &self.beings[**o as usize];
                        let Soul::Person(i) = b.soul else {
                            return false;
                        };
                        b.act == Act::Work
                            || place.kind == PlaceKind::Home
                                && self.folk[i as usize].home == Some(p)
                                && b.act != Act::Sleep
                                && self.folk[i as usize].drunk < 0.4
                    };
                    place.here.iter().find(works).copied()
                }
                Spot::Road(_) => None,
            };
            for p in piles.iter_mut() {
                let m = p.stuff.matter();
                p.much *= 0.5_f32.powf(1.0 / m.lasts);
                // The bins are where they should be, until the truck comes.
                let bins = m.feeds > 0.0 && m.germs > 0.0;
                if let Some(hand) = hand.filter(|_| !m.worth && p.stuff != Stuff::Soap) {
                    if bins || p.stuff == Stuff::Bait {
                        continue;
                    }
                    // Nobody finds every splinter.
                    let was = p.much;
                    p.much *= if m.sharp > 0.5 { 0.45 } else { 0.3 };
                    if m.wet > 0.3 && was > 60.0 {
                        mopped = Some((p.event, hand));
                    }
                } else if bins && (7.0..8.0).contains(&now) {
                    p.much *= 0.1;
                }
            }
            if let (Some((e, hand)), &Spot::At(p)) = (mopped, spot) {
                wet.push((p, e, Some(hand)));
            }
        }
        for (p, e, hand) in wet {
            self.spill(Spot::At(p), Stuff::Soap, 150.0, e, hand);
        }
        self.lying.retain(|_, l| {
            l.retain(|p| p.much > 2.0);
            !l.is_empty()
        });
    }

    // ---- cats and dogs ----

    /// Some homes have a cat, some a dog.
    pub(crate) fn first_pets(&mut self, first: Id) {
        for id in first..self.beings.len() as Id {
            if !self.is_person(id) || self.who(id).home.is_none() {
                continue;
            }
            let roll = self.rng.unit();
            let s = match roll {
                r if r < 0.16 => Species::Cat,
                r if r < 0.28 => Species::Dog,
                _ => continue,
            };
            self.take_pet(id, s);
        }
    }

    fn take_pet(&mut self, owner: Id, s: Species) -> Id {
        let (town, home) = (
            self.beings[owner as usize].town,
            self.who(owner).home.unwrap_or(0),
        );
        let pet = self.animal(s, town, home);
        self.beings[pet as usize].owner = Some(owner);
        pet
    }

    pub fn pets_of(&self, owner: Id) -> impl Iterator<Item = Id> + '_ {
        (0..self.beings.len() as Id).filter(move |&i| {
            self.beings[i as usize].alive && self.beings[i as usize].owner == Some(owner)
        })
    }

    /// Where a pet is at home: with its owner, or wherever soup is given out.
    pub(crate) fn pet_home(&self, id: Id) -> Option<PlaceId> {
        let b = &self.beings[id as usize];
        b.owner
            .and_then(|o| self.who(o).home)
            .or_else(|| self.land.in_town(b.town, PlaceKind::Chapel).next())
    }

    /// Now and then somebody who comes home to nobody gets a cat or a dog.
    fn lonely_find_company(&mut self) {
        for id in 0..self.beings.len() as Id {
            if !self.is_person(id) || !self.beings[id as usize].alive || self.is_player(id) {
                continue;
            }
            let p = self.who(id);
            let wants = p.home.is_some()
                && p.heart.partner.is_none()
                && p.lonely > 0.06
                && p.money > 40_000;
            if !wants || !self.rng.chance(0.03 * p.lonely) || self.pets_of(id).next().is_some() {
                continue;
            }
            let why = self.strained_by(id);
            let s = if self.rng.chance(0.55) {
                Species::Cat
            } else {
                Species::Dog
            };
            // One without a home comes first.
            let town = self.beings[id as usize].town;
            let stray = (0..self.beings.len() as Id).find(|&i| {
                let b = &self.beings[i as usize];
                b.alive && b.town == town && b.owner.is_none() && self.is_pet(i)
            });
            let pet = match stray {
                Some(i) => {
                    self.beings[i as usize].owner = Some(id);
                    i
                }
                None => self.take_pet(id, s),
            };
            self.note(What::TookPet, id, Some(pet), None, why, 0);
        }
    }

    pub fn is_pet(&self, id: Id) -> bool {
        matches!(
            self.beings[id as usize].soul,
            Soul::Animal(Species::Cat | Species::Dog)
        )
    }

    /// Somebody's cat or dog is dead. They want to know why, and whose fault it was.
    pub(crate) fn mourn_pet(&mut self, pet: Id, cause: EventId) {
        let Some(owner) = self.beings[pet as usize]
            .owner
            .filter(|&o| self.beings[o as usize].alive)
        else {
            return;
        };
        let at = self.beings[pet as usize].at;
        let of = self.book.events[cause as usize];
        let n = if of.what == What::Poisoned {
            1 + of.n
        } else {
            0
        };
        let e = self.note(What::PetDied, pet, Some(owner), Some(at), cause, n);
        self.beings[owner as usize].threads.love = e;
        // Follows the trail back to the first person on it.
        let mut at = cause;
        for _ in 0..6 {
            let v = self.book.events[at as usize];
            if at == 0 {
                break;
            }
            if self.is_person(v.who) {
                // Whoever spilled it themselves has nobody else to blame.
                if v.who != owner {
                    self.holds_it_against(owner, Some(v.who), 0.45, e);
                }
                break;
            }
            at = v.cause;
        }
    }

    /// Pets of the dead go to whoever was closest, or to nobody.
    pub(crate) fn pass_on_pets(&mut self, id: Id, partner: Option<Id>) {
        let pets: Vec<Id> = self.pets_of(id).collect();
        if pets.is_empty() {
            return;
        }
        let friend = self
            .who(id)
            .ties
            .iter()
            .filter(|t| t.friends && self.beings[t.who as usize].alive)
            .max_by(|a, b| a.like.total_cmp(&b.like))
            .map(|t| t.who);
        for pet in pets {
            self.beings[pet as usize].owner = partner.or(friend);
        }
    }
}
