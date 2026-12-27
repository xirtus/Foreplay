//! Animals: their hours, their water, what they fear, and who eats whom.

use crate::brain::{FactId, TaskId};
use crate::living::chase::{self, Legs, Match};
use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::mind::Offer;
use crate::living::minds::{Wild, wild};
use crate::living::nature::{CARCASS_OFFER_MEAT, Season};
use crate::living::story::What;
use crate::living::world::{Purse, World};
use crate::living::wounds::{Blow, How};

/// So hungry hunters come out in the wrong hours. GUESS, set so that lions and hyenas make about
/// 15 % of their kills between 8 and 16 (Droege 2017, PMC5215178).
const STRAYS: f32 = 0.35;

/// Which three hours of the day.
fn part_of_day(at: Time) -> usize {
    (at / (3 * HOUR) % 8) as usize
}

impl World {
    pub(crate) fn species(&self, id: Id) -> Species {
        match self.beings[id as usize].soul {
            Soul::Animal(s) => s,
            Soul::Person(_) => unreachable!("{id} is a person"),
        }
    }

    pub(crate) fn fear_of(&self, id: Id, place: PlaceId) -> f32 {
        self.beings[id as usize]
            .fear
            .iter()
            .find(|f| f.0 == place)
            .map_or(0.0, |f| f.1)
    }

    /// What somebody has learned to expect of a place at an hour, 0 to 1.
    pub(crate) fn expects_harm(&self, id: Id, place: PlaceId, at: Time) -> f32 {
        self.beings[id as usize]
            .bad_hours
            .iter()
            .find(|h| h.0 == place)
            .map_or(0.0, |h| f32::from(h.1[part_of_day(at)]) / 255.0)
    }

    /// How it went at a water at this hour. One bad time is learned nearly at once, and it
    /// takes many quiet ones to forget it. Hunters that change their hours are learned anew.
    /// People learn the hours of a street the same way ([`World::peril_at`]).
    pub(crate) fn learns_hour(&mut self, id: Id, place: PlaceId, at: Time, harm: f32) {
        if !self.is_person(id) && self.kind(place) != PlaceKind::Waterhole {
            return;
        }
        let part = part_of_day(at);
        let all = &mut self.beings[id as usize].bad_hours;
        let i = match all.iter().position(|h| h.0 == place) {
            Some(i) => i,
            None if harm > 0.0 => {
                all.push((place, [0; 8]));
                all.len() - 1
            }
            None => return,
        };
        let was = f32::from(all[i].1[part]) / 255.0;
        let now = if harm > 0.0 {
            was + 0.9 * (harm - was).max(0.0)
        } else {
            0.95 * was - 0.004
        };
        all[i].1[part] = (now.clamp(0.0, 1.0) * 255.0) as u8;
        if all[i].1 == [0; 8] {
            all.swap_remove(i);
        }
    }

    pub(crate) fn frighten(&mut self, id: Id, place: PlaceId, by: f32) {
        // A quarrel at the water is no reason to change one's hours, a hunter is.
        if by >= 0.5 && !self.is_person(id) {
            self.learns_hour(id, place, self.now, (by * 1.4).min(1.0));
        }
        let fear = &mut self.beings[id as usize].fear;
        match fear.iter_mut().find(|f| f.0 == place) {
            Some(f) => f.1 = (f.1 + by).min(1.0),
            None => fear.push((place, by)),
        }
    }

    pub(crate) fn think_animal(&mut self, id: Id) {
        self.tally.decisions += 1;
        let offers = self.weigh_animal(id);
        self.decide(id, offers);
    }

    pub(crate) fn weigh_animal(&mut self, id: Id) -> Vec<Offer> {
        let Wild {
            facts: f, tasks: t, ..
        } = wild();
        let s = self.species(id);
        let n = s.nature();
        let now = self.now;
        let b = &self.beings[id as usize];
        let (at, town, hunger) = (b.at, b.town, b.hunger);
        let sleeps = s == Species::Bear && self.season() == Season::Winter;
        let awake = if sleeps {
            0.0
        } else {
            n.hours.activity_weight(hour(now))
        };
        if self.is_pet(id) {
            return self.weigh_pet(id, awake);
        }
        // Hours are a habit. An empty stomach breaks it, and a hunter comes out by day.
        let awake = if sleeps || n.prey.is_empty() {
            awake
        } else {
            awake.max(((hunger - STRAYS) * 2.0).clamp(0.0, 0.9))
        };
        if n.sea {
            return self.weigh_sea(id, awake);
        }
        let known = [
            (f.hunger, hunger),
            (f.thirst, b.thirst),
            (f.tired, b.tired),
            (f.awake, awake),
            (f.skill, n.forages.sqrt()),
        ];
        let here = self.land.places[at as usize].pos;
        let mut out: Vec<Offer> = Vec::with_capacity(16);
        let mut add = |task: TaskId,
                       act: Act,
                       place: PlaceId,
                       lasts: Time,
                       why: &[Why],
                       with: &[(FactId, f32)]| {
            out.push(Offer {
                task,
                plan: Plan {
                    act,
                    place,
                    lasts,
                    why: why.to_vec(),
                },
                with: with.to_vec(),
            });
        };
        let land = &self.land;
        let metres = |p: PlaceId| land.places[p as usize].pos.distance(here);
        let wild = |kinds: &'static [PlaceKind]| {
            land.towns[town as usize]
                .places
                .clone()
                .filter(move |&p| kinds.contains(&land.places[p as usize].kind))
        };

        // Rest where it is hidden, longest in the wrong hours.
        // Safe, near, and not too long a walk to the water everybody shares.
        let water = |p: PlaceId| {
            wild(&[PlaceKind::Waterhole])
                .map(|w| {
                    land.places[w as usize]
                        .pos
                        .distance(land.places[p as usize].pos)
                })
                .fold(6000.0, f32::min)
        };
        let hidden = |p: PlaceId| metres(p) / 2500.0 + water(p) / 5000.0 + self.fear_of(id, p);
        // Prides and packs that are not full lie in the shade by the water, where prey must come:
        // lions stay six to seven hours at a time (Hwange, pcjournal.705).
        let waits = n.herd > 1 && !n.prey.is_empty() && n.mass > 20.0 && hunger > 0.45;
        let dens = &[
            PlaceKind::Woods,
            PlaceKind::Ridge,
            PlaceKind::Meadow,
            PlaceKind::Waterhole,
        ];
        let den = wild(dens)
            .filter(|&p| self.kind(p) == n.den || waits && self.kind(p) == PlaceKind::Waterhole)
            .min_by(|&a, &b| hidden(a).total_cmp(&hidden(b)))
            .unwrap_or(at);
        let spread = (id % 5) as Time * 11 * MINUTE;
        add(
            t.rest,
            Act::Rest,
            den,
            70 * MINUTE + spread,
            if sleeps {
                &[Why::Winter]
            } else if b.tired > 0.6 {
                &[Why::Tired, Why::Safe]
            } else {
                &[Why::Safe]
            },
            &[],
        );

        for w in wild(&[PlaceKind::Waterhole]) {
            let fear = self.fear_of(id, w);
            let fear = fear.max(self.expects_harm(id, w, now));
            add(
                t.drink,
                Act::Drink,
                w,
                (6 + id % 9) * MINUTE,
                if fear > 0.3 {
                    &[Why::Thirsty, Why::Afraid]
                } else {
                    &[Why::Thirsty]
                },
                &[(f.fear, fear)],
            );
        }
        if hunger > 0.15 {
            if n.grazes {
                for g in wild(&[PlaceKind::Meadow, PlaceKind::Woods, PlaceKind::Farm]) {
                    let place = &self.land.places[g as usize];
                    if place.grass < n.mass * 0.05
                        || place.kind == PlaceKind::Farm && s != Species::Rabbit
                    {
                        continue;
                    }
                    let fear = self.fear_of(id, g);
                    let with = [
                        (f.fear, fear),
                        (f.far, metres(g)),
                        (f.grass, place.grass / place.grass_max),
                    ];
                    add(
                        t.graze,
                        Act::Graze,
                        g,
                        80 * MINUTE + spread,
                        if fear > 0.3 {
                            &[Why::Hungry, Why::Afraid]
                        } else {
                            &[Why::Hungry]
                        },
                        &with,
                    );
                }
            }
            if n.forages > 0.0 {
                for g in wild(&[PlaceKind::Meadow, PlaceKind::Woods]) {
                    let whim = (id as f32 * 0.37 + g as f32 * 0.61).fract();
                    add(
                        t.forage,
                        Act::Forage,
                        g,
                        90 * MINUTE + spread,
                        &[Why::Hungry],
                        &[(f.far, metres(g)), (f.luck, whim)],
                    );
                }
            }
        }
        if hunger > 0.15 && n.mouses > 0.0 {
            for g in wild(&[PlaceKind::Meadow, PlaceKind::Woods, PlaceKind::Farm]) {
                let whim = (id as f32 * 0.43 + g as f32 * 0.57).fract();
                add(
                    t.mouse,
                    Act::Mouse,
                    g,
                    80 * MINUTE + spread,
                    &[Why::Hungry, Why::ManyMice],
                    &[
                        (f.far, metres(g)),
                        (f.luck, whim),
                        (f.plenty, land.places[g as usize].small.mousing()),
                    ],
                );
            }
        }
        if hunger > 0.15 && n.fishes > 0.0 {
            for w in wild(&[PlaceKind::Waterhole]) {
                let small = &land.places[w as usize].small;
                add(
                    t.catch,
                    Act::Catch,
                    w,
                    80 * MINUTE + spread,
                    if small.salmon > small.fish
                        && small.salmon > small.fish_max * 0.01
                        && small.salmon >= 1.0
                    {
                        &[Why::Hungry, Why::SalmonRun]
                    } else {
                        &[Why::Hungry]
                    },
                    &[
                        (f.far, metres(w)),
                        (f.fear, self.fear_of(id, w)),
                        (f.plenty, small.fishing() / 2.0),
                    ],
                );
            }
        }
        if n.scavenges || !n.prey.is_empty() {
            for c in &self.carcasses {
                let own =
                    !n.scavenges && c.event != 0 && self.book.events[c.event as usize].who != id;
                if self.land.places[c.place as usize].town == town
                    && c.meat > CARCASS_OFFER_MEAT
                    && !own
                    && c.pos.distance(here) < 1800.0
                {
                    add(
                        t.carcass,
                        Act::Carcass(c.of),
                        c.place,
                        50 * MINUTE,
                        &[Why::Hungry, Why::FoundCarcass],
                        &[(f.far, metres(c.place))],
                    );
                }
            }
        }
        if !n.prey.is_empty() && hunger > 0.3 {
            // Goes where prey was met before, and always to the water.
            for g in wild(&[PlaceKind::Waterhole, PlaceKind::Meadow, PlaceKind::Woods]) {
                let whim =
                    (id as f32 * 0.71 + (now / (5 * HOUR)) as f32 * 0.317 + g as f32 * 0.193)
                        .fract();
                let lure = u8::from(self.kind(g) == PlaceKind::Waterhole).into();
                add(
                    t.hunt,
                    Act::Hunt,
                    g,
                    100 * MINUTE,
                    &[Why::Hungry, Why::SmellsPrey],
                    &[(f.far, metres(g)), (f.lure, lure), (f.luck, whim)],
                );
            }
        }
        if s == Species::Raccoon && dark(now) > 0.7 {
            for d in self.land.in_town(town, PlaceKind::Diner) {
                if self.land.places[d as usize].scraps > 0.4 {
                    add(
                        t.bins,
                        Act::Bins,
                        d,
                        40 * MINUTE,
                        &[Why::Hungry, Why::TownIsQuiet],
                        &[(f.fear, self.fear_of(id, d))],
                    );
                }
            }
        }
        // What people leave out smells of food, once the streets are empty.
        // Bears come into town when there is too little outside.
        let bold = if s == Species::Bear { 0.6 } else { 0.3 };
        if n.scavenges && hunger > bold && (dark(now) > 0.6 || s == Species::Crow) {
            // The shy ones stay out of the streets.
            let reach = if s == Species::Coyote { 700.0 } else { 1800.0 };
            for (p, smell, far) in self.scents(id, reach) {
                let fear = self.fear_of(id, p) + if n.mass > 10.0 { 0.25 } else { 0.0 };
                add(
                    t.nose,
                    Act::Nose,
                    p,
                    25 * MINUTE,
                    &[Why::Hungry, Why::SmellsFood],
                    &[(f.fear, fear), (f.far, far), (f.lure, smell.min(1.0))],
                );
            }
        }
        if s == Species::Coyote && dark(now) > 0.7 && hunger > 0.3 && self.hens[town as usize] > 0 {
            for p in self.land.in_town(town, PlaceKind::Farm) {
                let whim = (id as f32 * 0.53 + (now / (9 * HOUR)) as f32 * 0.271).fract();
                add(
                    t.hens,
                    Act::Hens,
                    p,
                    25 * MINUTE,
                    &[Why::Hungry, Why::TownIsQuiet],
                    &[(f.fear, self.fear_of(id, p)), (f.luck, whim)],
                );
            }
        }
        let brain = &mut self.beings[id as usize].brain;
        for (fact, raw) in known {
            brain.set(fact, raw);
        }
        out
    }

    /// Cats and dogs: home, the bowl, and whatever is going on in the street.
    fn weigh_pet(&mut self, id: Id, awake: f32) -> Vec<Offer> {
        let Wild {
            facts: f, tasks: t, ..
        } = wild();
        let s = self.species(id);
        let (now, b) = (self.now, &self.beings[id as usize]);
        let (at, town, owner) = (b.at, b.town, b.owner);
        let known = [
            (f.hunger, b.hunger),
            (f.thirst, b.thirst),
            (f.tired, b.tired),
            (f.awake, awake),
            (f.skill, 0.0),
        ];
        let (hunger, thirst) = (b.hunger, b.thirst);
        let home = self.pet_home(id).unwrap_or(at);
        let here = self.land.places[at as usize].pos;
        let metres = |p: PlaceId| self.land.places[p as usize].pos.distance(here);
        let offer = |task, act, place, lasts, why: &[Why], with: &[(FactId, f32)]| Offer {
            task,
            plan: Plan {
                act,
                place,
                lasts,
                why: why.to_vec(),
            },
            with: with.to_vec(),
        };
        let mut out = vec![offer(
            t.rest,
            Act::Rest,
            home,
            90 * MINUTE + (id % 5) * 11 * MINUTE,
            &[Why::Safe],
            &[],
        )];
        if thirst > 0.2 {
            out.push(offer(
                t.drink,
                Act::Drink,
                home,
                3 * MINUTE,
                &[Why::Thirsty],
                &[(f.fear, 0.0)],
            ));
        }
        if hunger > 0.15 {
            // The bowl is full while there is something for it.
            if owner.is_none_or(|o| self.who(o).money > 200 || self.who(o).larder > 0) {
                let with = [(f.far, metres(home))];
                out.push(offer(
                    t.bowl,
                    Act::Bowl,
                    home,
                    8 * MINUTE,
                    &[Why::Hungry],
                    &with,
                ));
            }
            for (p, smell, far) in self.scents(id, 600.0) {
                let with = [
                    (f.fear, self.fear_of(id, p)),
                    (f.far, far),
                    (f.lure, smell.min(1.0)),
                ];
                let why = [Why::Hungry, Why::SmellsFood];
                out.push(offer(t.nose, Act::Nose, p, 10 * MINUTE, &why, &with));
            }
        }
        // A dog goes where its owner is. A cat goes where it likes.
        let whim = |p: PlaceId| {
            (id as f32 * 0.37 + p as f32 * 0.61 + (now / (3 * HOUR)) as f32 * 0.283).fract()
        };
        let mut goals: Vec<(PlaceId, f32)> = Vec::new();
        match (s, owner) {
            (Species::Dog, Some(o)) => {
                let o = &self.beings[o as usize];
                if o.trip.is_none() && matches!(o.act, Act::Park | Act::Idle | Act::Fish | Act::Bar)
                {
                    goals.push((o.at, 1.0));
                }
            }
            _ => goals.extend(
                self.land.towns[town as usize]
                    .places
                    .clone()
                    .filter(|&p| metres(p) < 500.0 && !matches!(self.kind(p), PlaceKind::Police))
                    // Where there is company at night, and something falls off the table.
                    .map(|p| match self.kind(p) {
                        PlaceKind::Bar | PlaceKind::Diner => (p, 0.35),
                        _ => (p, 0.0),
                    }),
            ),
        }
        goals.sort_by(|a, b| (whim(b.0) + b.1).total_cmp(&(whim(a.0) + a.1)));
        for &(p, lure) in goals.iter().take(2) {
            let with = [
                (f.fear, self.fear_of(id, p)),
                (f.luck, whim(p)),
                (f.lure, lure),
            ];
            let lasts = 35 * MINUTE + (id % 7) * 5 * MINUTE;
            out.push(offer(t.roam, Act::Roam, p, lasts, &[Why::Bored], &with));
        }
        let brain = &mut self.beings[id as usize].brain;
        for (fact, raw) in known {
            brain.set(fact, raw);
        }
        out
    }

    fn eats_at_home(&mut self, id: Id) {
        if let Some(o) = self.beings[id as usize].owner {
            self.pay(Purse::Person(o), Purse::Outside, 90);
        }
        self.beings[id as usize].hunger = 0.0;
        self.tally.meals += 1;
    }

    pub(crate) fn begin_animal(&mut self, id: Id, plan: Plan) {
        let here = plan.place;
        self.start(id, plan.act, plan.lasts);
        self.meet_wild(id, here);
    }

    /// Somebody new is here. Hunters look at prey, prey looks for hunters.
    fn meet_wild(&mut self, id: Id, here: PlaceId) {
        if self.is_pet(id) && !self.kind(here).wild() {
            return;
        }
        let mut others: Vec<Id> = self.land.places[here as usize]
            .here
            .iter()
            .copied()
            .filter(|&o| o != id && self.beings[o as usize].trip.is_none())
            .collect();
        let me = self.species(id);
        if me.nature().sea {
            self.best_first(me, &mut others);
        }
        for &o in &others {
            if !self.beings[id as usize].alive || self.beings[id as usize].trip.is_some() {
                return;
            }
            if !self.beings[o as usize].alive {
                continue;
            }
            match self.beings[o as usize].soul {
                Soul::Animal(s) => {
                    if self.kind(here) == PlaceKind::Offshore || self.clears_the_bay(id, o, here) {
                        continue;
                    }
                    if self.hunts(id, me, s) {
                        self.try_kill(id, o, here);
                    } else if self.hunts(o, s, me) {
                        self.try_kill(o, id, here);
                    } else if me != s && s == Species::Hippo {
                        self.clears_the_water(o, id, here);
                    } else if me != s && me == Species::Hippo {
                        self.clears_the_water(id, o, here);
                    } else {
                        self.face(id, o, here);
                    }
                }
                Soul::Person(_) => self.meet_human(id, o, here),
            }
        }
        // Once in a while a quiet moment at the water is worth a line.
        if self.kind(here) == PlaceKind::Waterhole
            && self.beings[id as usize].alive
            && matches!(me, Species::Puma | Species::Deer)
            && let Some(&p) = others.iter().find(|&&o| {
                self.is_person(o)
                    && self.beings[o as usize].alive
                    && self.beings[o as usize].act == Act::Fish
            })
            && self.rng.chance(0.25)
        {
            self.note(What::MetAtWater, p, Some(id), Some(here), 0, 0);
        }
    }

    fn hunts(&self, hunter: Id, h: Species, prey: Species) -> bool {
        let b = &self.beings[hunter as usize];
        h.nature().prey.iter().any(|p| p.0 == prey)
            && (prey != Species::SeaOtter || self.mistakes(hunter))
            && b.hunger > if b.act == Act::Hunt { 0.25 } else if b.act == Act::Rest && self.kind(b.at) == PlaceKind::Waterhole { 0.5 } else { 0.55 }
            // What waits by the water or in it is never quite asleep, and the starving wake up.
            && (b.act != Act::Rest || self.kind(b.at) == PlaceKind::Waterhole || b.hunger > 0.8)
    }

    /// How well this body runs today: born so, fed, rested and healthy.
    pub(crate) fn fit(&self, id: Id) -> f32 {
        let b = &self.beings[id as usize];
        chase::born(id) * (0.55 + 0.45 * b.health) * (1.0 - 0.12 * b.hunger.max(b.thirst))
    }

    fn try_kill(&mut self, hunter: Id, prey: Id, here: PlaceId) {
        let (h, p) = (self.species(hunter), self.species(prey));
        let Some(both) = Match::of(h, p) else { return };
        // Many eyes see more. Drinking heads are down. The hidden are hard to find.
        let eyes = self.land.places[here as usize]
            .here
            .iter()
            .filter(|&&o| self.beings[o as usize].soul == Soul::Animal(p))
            .count() as f32;
        let act = self.beings[prey as usize].act;
        let guard = match act {
            Act::Drink => 1.5,
            Act::Rest => 0.45,
            _ => 1.0,
        };
        let night = if h.nature().hours.activity_weight(hour(self.now)) > 0.5 {
            1.25
        } else {
            0.8
        };
        // The last ones left have the best hiding places.
        let town = self.beings[prey as usize].town;
        let cap = self.carries(town, p) as f32;
        let few = if cap > 0.0 {
            (self.count(town, p) as f32 / (cap * 0.45)).clamp(0.15, 1.0)
        } else {
            1.0
        };
        let pack = 1.0 + 0.3 * self.packmates(hunter, here).min(2) as f32;
        let unseen = 1.15 * pack * few * guard * night * (1.0 + self.kind(here).cover())
            / (0.6 + 0.4 * eyes.min(6.0).sqrt());
        // It creeps up as far as it can, and goes for the slowest it can see from there.
        let away = both.creeps * self.rng.unit() / unseen.max(0.05);
        let prey = self.land.places[here as usize]
            .here
            .iter()
            .copied()
            .filter(|&o| {
                let b = &self.beings[o as usize];
                b.alive && b.trip.is_none() && b.soul == Soul::Animal(p) && !self.is_pet(o)
            })
            .take(chase::SEEN)
            .chain([prey])
            .min_by(|&a, &b| self.fit(a).total_cmp(&self.fit(b)))
            .unwrap_or(prey);
        let ground = 1.0 + chase::GROUND * self.rng.range(-1.0, 1.0);
        let fit = [self.fit(hunter), self.fit(prey) * ground];
        let reached = away < both.gets(fit[1] / fit[0]);
        // The strong tear themselves loose, more easily from one than from three.
        let holds = both.holds * pack * (1.0 + 2.0 * (1.0 - fit[1] / ground).max(0.0));
        let won = reached
            && (both.holds > 0.99 || self.rng.chance(holds))
            && !self.comes_between(hunter, prey, here);
        // What they ran, for the story and for their legs.
        let ran = chase::run(
            Legs::of(h).at(fit[0]),
            Legs::of(p).at(fit[1]),
            away.min(400.0),
            chase::safe(p),
        );
        let metres = ran.metres.round() as i64;
        let herd: Vec<Id> = self.land.places[here as usize]
            .here
            .iter()
            .copied()
            .filter(|&o| o != prey && self.beings[o as usize].soul == Soul::Animal(p))
            .collect();
        if won {
            let cause = self.beings[prey as usize].threads.body;
            let e = self.note(What::Killed, hunter, Some(prey), Some(here), cause, metres);
            self.die(prey, Some(hunter), e);
            if let Some(c) = self.carcasses.last_mut().filter(|c| c.of == prey) {
                let full = h.nature().mass * 0.16;
                // A shark bites an otter and lets go of it.
                let eats = if p == Species::SeaOtter {
                    0.0
                } else {
                    (self.beings[hunter as usize].hunger * full).min(c.meat)
                };
                c.meat -= eats;
                let b = &mut self.beings[hunter as usize];
                b.hunger = (b.hunger - eats / full).max(0.0);
                self.tally.meals += 1;
            }
            self.start(hunter, Act::Rest, 2 * HOUR);
        } else {
            if reached {
                // Both carry something away from it, and neither is quick for a while.
                let heavy = (p.nature().mass / h.nature().mass / 4.0).min(1.0);
                for (id, most) in [(prey, 0.30), (hunter, 0.22 * heavy)] {
                    let by = most * self.rng.unit();
                    let b = &mut self.beings[id as usize];
                    b.health = (b.health - by).max(b.health.min(0.2));
                }
            }
            self.note(What::Escaped, prey, Some(hunter), Some(here), 0, metres);
            self.frighten(prey, here, 0.7);
            self.flee(prey, here);
            // Everybody has seen it now. Out of breath, it waits for the next chance.
            if self.beings[hunter as usize].trip.is_none() {
                self.start(hunter, Act::Rest, 35 * MINUTE);
            }
        }
        for o in herd {
            self.frighten(o, here, if won { 0.8 } else { 0.4 });
            if self.beings[o as usize].trip.is_none() && self.beings[o as usize].act != Act::Rest {
                self.flee(o, here);
            }
        }
    }

    pub(crate) fn flee(&mut self, id: Id, here: PlaceId) {
        let town = self.beings[id as usize].town;
        let away = self.land.towns[town as usize]
            .places
            .clone()
            .filter(|&p| p != here && matches!(self.kind(p), PlaceKind::Woods | PlaceKind::Meadow))
            .min_by(|&a, &b| {
                let d = |p: PlaceId| {
                    self.land.places[p as usize]
                        .pos
                        .distance(self.land.places[here as usize].pos)
                        * (1.0 + self.fear_of(id, p))
                };
                d(a).total_cmp(&d(b))
            });
        if let Some(place) = away {
            self.interrupt(
                id,
                Plan {
                    act: Act::Rest,
                    place,
                    lasts: 45 * MINUTE,
                    why: vec![Why::Afraid],
                },
            );
        }
    }

    fn meet_human(&mut self, id: Id, person: Id, here: PlaceId) {
        if self.is_pet(id) {
            return;
        }
        let s = self.species(id);
        if matches!(
            self.beings[person as usize].act,
            Act::Sleep | Act::Jail | Act::Heal
        ) {
            return;
        }
        if self.at_the_edge(id, person, here) {
            return;
        }
        // Over berries, a bear does not make room.
        if s == Species::Bear
            && self.beings[person as usize].act == Act::Forage
            && self.rng.chance(0.3)
        {
            let why = self.beings[person as usize].threads.money;
            if self.rng.chance(0.12) {
                let e = self.note(What::Mauled, id, Some(person), Some(here), why, 0);
                let hit = self.rng.range(0.2, 0.6);
                self.struck(person, Blow::new(How::Teeth, hit), Some(id), e);
            } else {
                self.note(What::Scared, person, Some(id), Some(here), why, 0);
            }
            if self.beings[person as usize].alive && self.beings[person as usize].trip.is_none() {
                self.leave(person);
            }
            return;
        }
        if s == Species::Puma {
            let hungry = self.beings[id as usize].hunger;
            if hungry > 0.85
                && self.kind(here).wild()
                && self.rng.chance(0.12 * dark(self.now).max(0.3))
            {
                let e = self.note(What::Mauled, id, Some(person), Some(here), 0, 0);
                let hit = self.rng.range(0.3, 0.8);
                self.struck(person, Blow::new(How::Teeth, hit), Some(id), e);
                self.frighten(id, here, 1.0);
                if self.beings[person as usize].alive {
                    let around: Vec<Id> = self.land.places[here as usize]
                        .here
                        .iter()
                        .copied()
                        .filter(|&o| o != person && self.is_person(o))
                        .collect();
                    self.somebody_helps(person, &around, here, e);
                }
                self.flee(id, here);
                return;
            }
        }
        // Everything else keeps its distance from people, a little.
        self.frighten(
            id,
            here,
            if matches!(s, Species::Raccoon | Species::Crow) {
                0.08
            } else {
                0.22
            },
        );
    }

    pub(crate) fn finish_animal(&mut self, id: Id) {
        let s = self.species(id);
        let n = s.nature();
        let b = &self.beings[id as usize];
        let (act, at, town) = (b.act, b.at, b.town);
        match act {
            Act::Drink => {
                self.beings[id as usize].thirst = 0.0;
                self.learns_hour(id, at, self.now, 0.0);
                self.tally.drinks += 1;
            }
            Act::Graze => {
                let want = (self.beings[id as usize].hunger * n.mass * 0.08).min(n.mass * 0.03);
                let place = &mut self.land.places[at as usize];
                let ate = want.min(place.grass);
                place.grass -= ate;
                let b = &mut self.beings[id as usize];
                b.hunger = (b.hunger - ate / (n.mass * 0.08)).max(0.0);
                self.tally.meals += 1;
            }
            Act::Forage => {
                let found = n.forages * self.rng.range(0.1, 0.42);
                // Berries that people will not find.
                let small = &mut self.land.places[at as usize].small;
                small.berries = (small.berries - 0.002 * n.mass.sqrt()).max(0.0);
                let b = &mut self.beings[id as usize];
                b.hunger = (b.hunger - found).max(0.0);
            }
            Act::Mouse => {
                let small = &mut self.land.places[at as usize].small;
                let found = n.mouses * small.mousing() * self.rng.range(0.3, 1.0);
                // A mouse is about twenty grams.
                small.mice = (small.mice - found * n.mass * 0.16 / 0.02 * 0.5).max(0.0);
                let b = &mut self.beings[id as usize];
                b.hunger = (b.hunger - found).max(0.0);
                if found > 0.3 && n.mouses > 0.5 {
                    self.note(What::CaughtMice, id, None, Some(at), 0, 0);
                }
            }
            Act::Catch => {
                let got = self.catch_fish(id, at, n.fishes);
                let b = &mut self.beings[id as usize];
                b.hunger = (b.hunger - got * 2.5 / (n.mass * 0.16)).max(0.0);
                if got >= 1.0 {
                    self.tally.meals += 1;
                    self.note(What::CaughtFish, id, None, Some(at), 0, got as i64);
                }
            }
            Act::Carcass(of) => {
                if let Some(c) = self.carcasses.iter_mut().find(|c| c.of == of && c.place == at) {
                    let full = n.mass * 0.16;
                    let ate = (self.beings[id as usize].hunger * full).min(c.meat);
                    c.meat -= ate;
                    let (of, event) = (c.of, c.event);
                    let b = &mut self.beings[id as usize];
                    b.hunger = (b.hunger - ate / full).max(0.0);
                    self.tally.meals += 1;
                    if ate > full * 0.3
                        && s != Species::Crow
                        && self.book.events[event as usize].who != id
                    {
                        self.note(What::Scavenged, id, Some(of), Some(at), event, 0);
                    }
                }
            }
            Act::Bins => {
                let ate = self.land.places[at as usize].scraps.min(1.2);
                self.land.places[at as usize].scraps -= ate;
                let b = &mut self.beings[id as usize];
                b.hunger = (b.hunger - ate / 1.2).max(0.0);
                // Whoever cooked too much is why it is there.
                let cook = self
                    .jobs
                    .iter()
                    .filter(|j| j.place == at)
                    .find_map(|j| j.holder);
                let why = cook.map_or(0, |c| self.beings[c as usize].threads.work);
                self.note(What::Bins, id, cook, Some(at), why, 0);
            }
            Act::Hens => {
                let awake = self.land.places[at as usize]
                    .here
                    .iter()
                    .copied()
                    .find(|&o| self.is_person(o));
                if let Some(p) = awake {
                    self.note(What::ChasedOff, p, Some(id), Some(at), 0, 0);
                    self.frighten(id, at, 1.0);
                } else if self.hens[town as usize] > 0 {
                    self.hens[town as usize] -= 1;
                    self.beings[id as usize].hunger =
                        (self.beings[id as usize].hunger - 0.7).max(0.0);
                    let why = self.beings[id as usize].threads.body;
                    let e = self.note(What::TookHen, id, None, Some(at), why, 0);
                    self.may_lay_bait(at, id, e);
                    if self.rng.chance(0.4) {
                        self.frighten(id, at, 0.9);
                    }
                }
            }
            Act::Rest => {
                self.licks_itself(id);
                if self.beings[id as usize].alive && !self.is_pet(id) {
                    self.maybe_breed(id, s);
                }
            }
            Act::Nose => self.follows_nose(id, at),
            Act::Bowl => self.eats_at_home(id),
            _ => {}
        }
    }

    fn maybe_breed(&mut self, id: Id, s: Species) {
        let n = s.nature();
        // Even ids carry the young.
        let b = &self.beings[id as usize];
        if self.rules.closed || !id.is_multiple_of(2) || b.hunger > 0.6 || b.health < 0.8 {
            return;
        }
        let gap = (n.litter_days * DAY as f32) as Time;
        let ready = if b.bred == 0 {
            gap.saturating_sub(b.born)
        } else {
            b.bred + gap
        };
        if self.now < ready || self.now == 0 {
            return;
        }
        let (at, town) = (b.at, b.town);
        let count = self.count(town, s);
        // A full country raises fewer young.
        let cap = self.carries(town, s) as f32;
        let room = if cap > 0.0 {
            1.0 - count as f32 / (cap * 1.7)
        } else {
            -1.0
        };
        self.beings[id as usize].bred = self.now;
        if count < 2 || room <= 0.0 {
            return;
        }
        let young = (n.litter as f32 * (0.5 + room)).round().max(1.0) as usize;
        for _ in 0..young {
            let k = self.animal(s, town, at);
            self.beings[k as usize].born = 0;
            self.beings[k as usize].bred = self.now;
        }
        self.note(What::Born, id, None, Some(at), 0, young as i64);
    }

    pub fn count(&self, town: u16, s: Species) -> usize {
        self.wild[town as usize][s as usize] as usize
    }

    /// How many of them the country round this town carries.
    pub fn carries(&self, town: u16, s: Species) -> usize {
        self.carries[town as usize][s as usize] as usize
    }

    /// Animals from beyond the hills find empty country.
    pub(crate) fn wander_in(&mut self, town: u16) {
        for s in Species::ALL {
            let n = s.nature();
            let count = self.count(town, s);
            let cap = self.carries(town, s) as f32;
            let gap = if cap > 0.0 {
                1.0 - count as f32 / cap
            } else {
                0.0
            };
            if gap > 0.25 && self.rng.chance(gap * if count == 0 { 0.02 } else { 0.1 }) {
                let dens: Vec<PlaceId> = self.land.in_town(town, n.den).collect();
                if let Some(&den) = dens.get(self.rng.below(dens.len())) {
                    let mut first = 0;
                    for i in 0..n.herd.min(3) {
                        let id = self.animal(s, town, den);
                        if i == 0 {
                            first = id;
                        }
                    }
                    self.note(
                        if count == 0 {
                            What::CameBack
                        } else {
                            What::Wandered
                        },
                        first,
                        None,
                        Some(den),
                        0,
                        n.herd.min(3) as i64,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shooting starts at dusk, then the hunters come at dawn instead. How much of the
    /// drinking is done while they are there, in percent, for both.
    fn hunted(seed: u64, learns: bool) -> [f32; 2] {
        let mut w = World::small(seed);
        w.rules.closed = true;
        w.advance(5 * DAY);
        let (mut there, mut all) = ([0.0; 2], [0.0; 2]);
        let mut was = vec![false; w.beings.len()];
        let mut dice = crate::living::rng::Rng::new(seed ^ 99);
        for day in 0..40 {
            let k = day / 20;
            for _ in 0..24 * 30 {
                w.advance(2 * MINUTE);
                for id in 0..was.len() as Id {
                    let b = &w.beings[id as usize];
                    let drinks = b.alive && b.trip.is_none() && b.act == Act::Drink;
                    let wild = matches!(b.soul, Soul::Animal(s) if s.nature().grazes);
                    if std::mem::replace(&mut was[id as usize], drinks) || !drinks || !wild {
                        continue;
                    }
                    all[k] += 1.0;
                    if part_of_day(w.now) == [6, 2][k] {
                        there[k] += 1.0;
                        if dice.chance(0.5) {
                            let here = w.beings[id as usize].at;
                            w.frighten(id, here, 0.7);
                            w.flee(id, here);
                        }
                    }
                    if !learns {
                        w.beings[id as usize].bad_hours.clear();
                    }
                }
            }
        }
        [100.0 * there[0] / all[0], 100.0 * there[1] / all[1]]
    }

    #[test]
    fn animals_learn_the_hunters_hours_and_learn_anew() {
        let mean = |learns| {
            let all: Vec<_> = (1..5).map(|s| hunted(s, learns)).collect();
            [0, 1].map(|k| all.iter().map(|r| r[k]).sum::<f32>() / all.len() as f32)
        };
        let (dull, wise) = (mean(false), mean(true));
        println!("drinks while the hunters are there: {dull:.1?} %, having learned {wise:.1?} %");
        assert!(wise[0] < dull[0] * 0.8 && wise[1] < dull[1] * 0.8);
    }

    #[test]
    fn carries_zero_never_produces_nan() {
        let mut w = World::small(1);
        w.carries[0] = [0; Species::ALL.len()];
        let before = w.beings.len();
        w.wander_in(0);
        assert_eq!(w.beings.len(), before);
        let deer = (0..w.beings.len() as Id)
            .find(|&i| w.beings[i as usize].soul == Soul::Animal(Species::Deer))
            .unwrap();
        let puma = (0..w.beings.len() as Id)
            .find(|&i| w.beings[i as usize].soul == Soul::Animal(Species::Puma))
            .unwrap();
        let at = w.beings[deer as usize].at;
        w.beings[puma as usize].at = at;
        w.beings[deer as usize].hunger = 0.0;
        w.beings[deer as usize].health = 1.0;
        w.now = 400 * DAY;
        w.maybe_breed(deer, Species::Deer);
        assert_eq!(w.beings.len(), before);
        w.try_kill(puma, deer, at);
        assert!(w.beings[puma as usize].hunger.is_finite());
        assert!(w.beings[deer as usize].health.is_finite());
    }

    #[test]
    fn carcass_target_survives_hourly_retain() {
        let mut w = World::small(11);
        let coyote = (0..w.beings.len() as Id)
            .find(|&i| w.beings[i as usize].soul == Soul::Animal(Species::Coyote))
            .unwrap();
        let mut deer = (0..w.beings.len() as Id)
            .filter(|&i| w.beings[i as usize].soul == Soul::Animal(Species::Deer));
        let d1 = deer.next().unwrap();
        let d2 = deer.next().unwrap();
        let place = w.land.in_town(0, PlaceKind::Meadow).next().unwrap();
        for id in [coyote, d1, d2] {
            let old = w.beings[id as usize].at;
            w.land.places[old as usize].here.retain(|&o| o != id);
            w.beings[id as usize].at = place;
            w.beings[id as usize].trip = None;
            w.land.places[place as usize].here.push(id);
        }
        w.die(d1, None, 0);
        w.die(d2, None, 0);
        assert_eq!(w.carcasses.len(), 2);

        w.beings[coyote as usize].hunger = 0.8;
        let offered = w.weigh_animal(coyote);
        assert!(
            offered
                .iter()
                .any(|o| o.plan.act == Act::Carcass(d2)),
            "expected weigh_animal to target carcass by Carcass::of"
        );
        w.beings[coyote as usize].act = Act::Carcass(d2);
        let meat_before = w.carcasses.iter().find(|c| c.of == d2).unwrap().meat;
        // Mark the earlier carcass spent so hourly retain removes index 0 and shifts d2 to 0.
        w.carcasses[0].meat = 0.0;
        let wait = w.next_hour.saturating_sub(w.now);
        w.advance(wait);
        assert_eq!(w.carcasses.len(), 1);
        assert_eq!(w.carcasses[0].of, d2);

        w.beings[coyote as usize].act = Act::Carcass(d2);
        w.beings[coyote as usize].at = place;
        w.beings[coyote as usize].hunger = 0.8;
        w.finish_animal(coyote);
        assert!(w.carcasses[0].meat < meat_before);
        assert!(w.beings[coyote as usize].hunger < 0.8);
    }

    #[test]
    fn try_kill_respects_hunter_hunger() {
        let mut killed = false;
        for seed in 1..40 {
            let mut w = World::small(seed);
            let puma = (0..w.beings.len() as Id)
                .find(|&i| w.beings[i as usize].soul == Soul::Animal(Species::Puma))
                .unwrap();
            let deer = (0..w.beings.len() as Id)
                .find(|&i| w.beings[i as usize].soul == Soul::Animal(Species::Deer))
                .unwrap();
            let woods = w.land.in_town(0, PlaceKind::Woods).next().unwrap();
            for id in [puma, deer] {
                let old = w.beings[id as usize].at;
                w.land.places[old as usize].here.retain(|&o| o != id);
                w.beings[id as usize].at = woods;
                w.beings[id as usize].trip = None;
                w.land.places[woods as usize].here.push(id);
            }
            w.beings[puma as usize].act = Act::Hunt;
            w.beings[puma as usize].hunger = 0.25;
            w.beings[deer as usize].act = Act::Drink;
            w.beings[deer as usize].health = 0.1;
            let initial_meat = Species::Deer.nature().mass * 0.6;
            let full = Species::Puma.nature().mass * 0.16;
            w.try_kill(puma, deer, woods);
            if !w.beings[deer as usize].alive {
                let c = w.carcasses.iter().find(|c| c.of == deer).unwrap();
                let eaten = initial_meat - c.meat;
                assert!(
                    (eaten - 0.25 * full).abs() < 1e-3,
                    "expected hunter to eat {expected} kg, ate {eaten} kg",
                    expected = 0.25 * full
                );
                assert_eq!(w.beings[puma as usize].hunger, 0.0);
                killed = true;
                break;
            }
        }
        assert!(killed, "expected puma to kill deer on at least one seed");
    }

    #[test]
    fn salmon_run_not_offered_for_stray_salmon() {
        let mut w = World::small(3);
        let bear = (0..w.beings.len() as Id)
            .find(|&i| w.beings[i as usize].soul == Soul::Animal(Species::Bear))
            .unwrap();
        let water = w.land.in_town(0, PlaceKind::Waterhole).next().unwrap();
        w.beings[bear as usize].hunger = 0.5;
        let small = &mut w.land.places[water as usize].small;
        small.fish = 0.0;
        small.salmon = 0.5;

        let offers = w.weigh_animal(bear);
        let catch = offers.iter().find(|o| o.plan.act == Act::Catch && o.plan.place == water).unwrap();
        assert!(!catch.plan.why.contains(&Why::SalmonRun));

        let small = &mut w.land.places[water as usize].small;
        small.salmon = small.fish_max * 0.1;
        let offers = w.weigh_animal(bear);
        let catch = offers.iter().find(|o| o.plan.act == Act::Catch && o.plan.place == water).unwrap();
        assert!(catch.plan.why.contains(&Why::SalmonRun));
    }
}
