//! Fights, thefts, the police who look into them, and those who stop to help.

use crate::living::circles::Value;
use crate::living::land::{Leg, PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::story::{EventId, What};
use crate::living::stuff::{Spot, Stuff};
use crate::living::world::{Purse, World};
use crate::living::wounds::{Blow, How, Site};
use bevy_math::Vec2;

impl World {
    /// People here who are awake and could see something, other than these two.
    pub(crate) fn witnesses(&self, here: PlaceId, a: Id, b: Id) -> Vec<Id> {
        self.land.places[here as usize]
            .here
            .iter()
            .copied()
            .filter(|&o| {
                o != a
                    && o != b
                    && self.is_person(o)
                    && !matches!(
                        self.beings[o as usize].act,
                        Act::Sleep | Act::Jail | Act::Heal
                    )
            })
            .collect()
    }

    fn sight(&self, here: PlaceId) -> f32 {
        (1.0 - dark(self.now) * 0.55) * (1.0 - self.kind(here).cover())
    }

    pub(crate) fn fight(&mut self, a: Id, b: Id, here: PlaceId, why: EventId) {
        if !self.fight_it_out(a, b, here, why) {
            self.settle_fight(a, b, here, why);
        }
    }

    /// Who wins, and how badly it ends, when nobody has to show it.
    pub(crate) fn settle_fight(&mut self, a: Id, b: Id, here: PlaceId, why: EventId) {
        let strong = |w: &World, i: Id| {
            w.who(i).nature.bold + w.beings[i as usize].health
                - (w.who(i).age as f32 - 30.0).max(0.0) * 0.012
                - w.who(i).drunk * 0.3
        };
        let edge = strong(self, a) - strong(self, b) + self.rng.range(-0.5, 0.5);
        let won = if edge > 0.0 { a } else { b };
        let (bad, small) = (self.rng.range(0.12, 0.48), self.rng.range(0.0, 0.16));
        let blows = self.blows_of(won, if won == a { b } else { a }, [small, bad]);
        self.after_fight([a, b], won, [small, bad], &blows, here, why);
    }

    /// The blows that count in a fight that nobody saw, and whom each of them hit.
    ///
    /// The worst of it is often the pavement.
    pub(crate) fn blows_of(
        &mut self,
        won: Id,
        lost: Id,
        [small, bad]: [f32; 2],
    ) -> Vec<(Id, Blow)> {
        let fist = |spot, hard| Blow {
            how: How::Fist,
            spot: Some(spot),
            hard,
        };
        let spot = self.lands(How::Fist);
        let mut blows = vec![(lost, fist(spot, bad))];
        if bad > 0.25 {
            blows.push((lost, fist(self.lands(How::Fist), 0.5 * bad)));
        }
        if small > 0.04 {
            blows.push((won, fist(self.lands(How::Fist), small)));
        }
        // A face is harder than a hand.
        if matches!(spot, Site::Eye | Site::Nose | Site::Mouth | Site::Head) {
            let hand = bad * self.rng.range(0.2, 0.65);
            blows.push((won, fist(Site::Hand, hand)));
        }
        // Whoever goes down does so on stone, and mostly gets the hands out.
        if bad > 0.36 {
            let hard = self.rng.range(0.0, 0.36);
            blows.push((lost, Blow::new(How::Fall, hard)));
        }
        blows
    }

    /// What comes of a fight that `won` has won. `hurts`: theirs, and the other's.
    pub(crate) fn after_fight(
        &mut self,
        [a, b]: [Id; 2],
        won: Id,
        [small, bad]: [f32; 2],
        blows: &[(Id, Blow)],
        here: PlaceId,
        why: EventId,
    ) {
        let lost = if won == a { b } else { a };
        let e = self.note(What::Fought, a, Some(b), Some(here), why, 0);
        for (id, from, by) in [(lost, won, bad), (won, lost, small)] {
            self.weakens(id, by, Some(from), e);
            for (_, blow) in blows.iter().filter(|b| b.0 == id) {
                if self.beings[id as usize].alive {
                    self.wounds(id, *blow, Some(from), e);
                }
            }
        }
        for (x, y) in [(a, b), (b, a)] {
            if self.beings[x as usize].alive {
                self.warm(x, y, -0.2, e);
                let now = self.now;
                let t = self.who_mut(x).tie_mut(y);
                t.foes = true;
                t.fought = now;
            }
        }
        self.spill(Spot::At(here), Stuff::Blood, 400.0 * bad, e, Some(won));
        let seen = self.witnesses(here, a, b);
        let dead = !self.beings[lost as usize].alive;
        if dead || seen.iter().any(|_| self.rng.unit() < 0.16) {
            self.report(
                seen.first().copied().unwrap_or(b),
                e,
                here,
                a,
                true,
                if dead { 40.0 } else { 1.0 },
                12_000,
            );
        }
        if self.beings[lost as usize].alive && self.beings[lost as usize].health < 0.45 {
            self.somebody_helps(lost, &seen, here, e);
        }
    }

    /// Takes the hurt to the clinic, if anybody will.
    pub(crate) fn somebody_helps(&mut self, id: Id, around: &[Id], here: PlaceId, cause: EventId) {
        let town = self.beings[id as usize].town;
        let helper = around
            .iter()
            .copied()
            .find(|&o| self.who(o).nature.kind + self.who(o).likes(id) * 0.4 + 0.1 > 0.42);
        let Some(clinic) = self.nearest(here, town, PlaceKind::Clinic) else {
            return;
        };
        if let Some(h) = helper {
            let e = self.note(What::Helped, h, Some(id), Some(here), cause, 0);
            self.warm(id, h, 0.5, e);
            self.warm(h, id, 0.15, e);
            self.beings[id as usize].threads.body = e;
        } else {
            let e = self.note(What::LeftLying, id, None, Some(here), cause, 0);
            let worse = self.rng.range(0.0, 0.22);
            self.weakens(id, worse, None, e);
            if !self.beings[id as usize].alive {
                return;
            }
        }
        // A friend at their side speaks for it. Somebody half dead is not asked.
        let urged = if helper.is_some() { 0.35 } else { 0.1 };
        let faint = self.beings[id as usize].health < 0.25;
        let lasts = match self.minds_wound(id, urged) {
            Some(hours) => hours,
            None if faint => 22 * HOUR,
            None => return,
        };
        self.interrupt(
            id,
            Plan {
                act: Act::Heal,
                place: clinic,
                lasts,
                why: vec![Why::Hurt],
            },
        );
    }

    pub(crate) fn steal(&mut self, id: Id, shop: PlaceId) {
        let why = self.beings[id as usize].threads.money;
        let clerk = self.staff(shop);
        let hunger = self.beings[id as usize].hunger;
        self.who_mut(id).larder += 2;
        self.fed_now(id, 0.6);
        let seen = clerk.filter(|_| self.rng.unit() < 0.55);
        let Some(clerk) = seen else {
            let e = self.note(What::Stole, id, None, Some(shop), why, 0);
            self.keeps_secret(id, e, id);
            self.beings[id as usize].threads.law = e;
            // Somebody counts the shelves in the evening.
            if self.rng.chance(0.4) {
                self.report(clerk.unwrap_or(id), e, shop, id, false, 1.0, 8_000);
            }
            self.leave(id);
            return;
        };
        // One lets it go, one gives chase, one calls the police.
        let c = self.who(clerk).nature;
        let soft = c.kind + self.who(clerk).likes(id) * 0.5 + hunger * 0.25;
        if soft > 0.75 {
            let e = self.note(What::StoleLetGo, clerk, Some(id), Some(shop), why, 0);
            self.warm(id, clerk, 0.35, e);
            self.beings[id as usize].threads.money = e;
        } else {
            let e = self.note(What::Stole, id, Some(clerk), Some(shop), why, 0);
            self.beings[id as usize].threads.law = e;
            self.warm(clerk, id, -0.4, e);
            if c.bold + c.hot > 1.15 {
                self.fight(clerk, id, shop, e);
            } else {
                self.report(clerk, e, shop, id, true, 2.0, 15_000);
            }
        }
        self.leave(id);
    }

    fn fed_now(&mut self, id: Id, by: f32) {
        let b = &mut self.beings[id as usize];
        b.hunger = (b.hunger - by).max(0.0);
    }

    /// Gets away from here.
    pub(crate) fn leave(&mut self, id: Id) {
        let b = &self.beings[id as usize];
        if !b.alive || b.trip.is_some() {
            return;
        }
        let (at, town) = (b.at, b.town);
        let place = self
            .who(id)
            .home
            .or_else(|| self.nearest(at, town, PlaceKind::Woods))
            .unwrap_or(at);
        self.set_off(
            id,
            Plan {
                act: Act::Idle,
                place,
                lasts: 40 * MINUTE,
                why: Vec::new(),
            },
        );
    }

    pub(crate) fn burgle(&mut self, id: Id, house: PlaceId) {
        let why = self.beings[id as usize].threads.money;
        let inside: Vec<Id> = self.land.places[house as usize]
            .here
            .iter()
            .copied()
            .filter(|&o| o != id && self.is_person(o))
            .collect();
        let owners: Vec<Id> = (0..self.beings.len() as Id)
            .filter(|&o| {
                self.beings[o as usize].alive
                    && self.is_person(o)
                    && self.who(o).home == Some(house)
            })
            .collect();
        if let Some(&o) = inside.first() {
            let e = self.note(What::CaughtBurglar, o, Some(id), Some(house), why, 0);
            self.beings[id as usize].threads.law = e;
            self.warm(o, id, -0.7, e);
            if self.who(o).nature.bold > 0.6 {
                self.fight(o, id, house, e);
            }
            if self.beings[o as usize].alive {
                self.report(o, e, house, id, true, 3.0, 20_000);
            }
        } else if !owners.is_empty() {
            // Few people keep much in a drawer.
            let mut loot = 0;
            for &o in &owners {
                let part = (self.who(o).money / 6).min(18_000);
                loot += self.pay(Purse::Person(o), Purse::Person(id), part);
            }
            let e = self.note(What::Burgled, id, Some(owners[0]), Some(house), why, loot);
            self.keeps_secret(id, e, id);
            self.beings[id as usize].threads.law = e;
            self.beings[id as usize].threads.money = e;
            for &o in &owners {
                self.beings[o as usize].threads.money = e;
            }
            self.report(owners[0], e, house, id, false, 6.0, 25_000);
        }
        self.leave(id);
    }

    /// Has waited here for somebody alone.
    pub(crate) fn mug(&mut self, id: Id, here: PlaceId) {
        let around = self.witnesses(here, id, id);
        let Some(&victim) = around
            .iter()
            .max_by_key(|&&o| (self.who(o).money.min(30_000), o))
        else {
            return;
        };
        if self.who(id).likes(victim) > 0.2 || around.len() > 5 {
            return;
        }
        self.rob(id, victim, here);
    }

    /// `id` wants the money of `victim`.
    pub(crate) fn rob(&mut self, id: Id, victim: Id, here: PlaceId) {
        let why = self.beings[id as usize].threads.money;
        let v = self.who(victim).nature;
        let fights_back = v.bold + v.hot * 0.4 + self.rng.range(-0.3, 0.3) > 0.85;
        if fights_back {
            let e = self.note(What::FoughtOffMugger, victim, Some(id), Some(here), why, 0);
            self.beings[id as usize].threads.law = e;
            self.warm(victim, id, -0.7, e);
            let hit = self.rng.range(0.1, 0.45);
            self.struck(id, Blow::new(How::Fist, hit), Some(victim), e);
            let known = self.rng.unit() < 0.4 + self.sight(here);
            self.report(victim, e, here, id, known, 4.0, 20_000);
        } else {
            let carried = self
                .who(victim)
                .money
                .min(9_000 + (self.rng.unit() * 16_000.0) as i64);
            let got = self.pay(Purse::Person(victim), Purse::Person(id), carried);
            let e = self.note(What::Mugged, id, Some(victim), Some(here), why, got);
            self.beings[id as usize].threads.law = e;
            self.beings[id as usize].threads.money = e;
            self.beings[victim as usize].threads.money = e;
            if self.rng.chance(0.25) {
                let hit = self.rng.range(0.1, 0.5);
                self.struck(victim, Blow::new(How::Fist, hit), Some(id), e);
            }
            if self.beings[victim as usize].alive {
                let known = self.rng.unit()
                    < self.sight(here) * 0.8
                        + self.who(victim).tie(id).map_or(0.0, |t| t.known) * 0.5;
                if known {
                    self.warm(victim, id, -0.8, e);
                }
                self.report(victim, e, here, id, known, 8.0, 30_000);
            }
        }
        self.leave(id);
    }

    // ---- the police ----

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn report(
        &mut self,
        by: Id,
        crime: EventId,
        place: PlaceId,
        who: Id,
        known: bool,
        days: f32,
        fine: i64,
    ) {
        let town = self.land.places[place as usize].town;
        // For the player it counts what somebody could see.
        let mut known = known;
        if self.is_player(who) {
            known = known || !self.witnesses(place, who, by).is_empty();
            if known {
                self.describes(place, days);
            }
        }
        self.note(
            What::ToldPolice,
            by,
            if known && !self.hidden(who) { Some(who) } else { None },
            Some(place),
            crime,
            0,
        );
        self.cases.push(Case {
            crime,
            town,
            place,
            who,
            known,
            looked: known && self.is_player(who),
            officer: None,
            tries: 0,
            open: true,
            days,
            fine,
        });
        // Whoever is on duty and free goes now.
        let case = self.cases.len() as u32 - 1;
        let free = self
            .jobs
            .iter()
            .filter(|j| {
                j.trade == Trade::Officer && self.land.places[j.place as usize].town == town
            })
            .filter_map(|j| j.holder)
            .find(|&o| {
                let b = &self.beings[o as usize];
                b.act == Act::Patrol && b.trip.is_none()
            });
        if let Some(o) = free.filter(|&o| o != who && o != by) {
            self.cases[case as usize].officer = Some(o);
            self.interrupt(
                o,
                Plan {
                    act: Act::Answer(case),
                    place,
                    lasts: 20 * MINUTE,
                    why: vec![Why::OnDuty],
                },
            );
        }
    }

    /// An officer with a moment: the oldest open case, or a walk where people are.
    pub(crate) fn patrol(&mut self, id: Id) {
        let town = self.beings[id as usize].town;
        let Some(j) = self
            .who(id)
            .job
            .filter(|&j| self.jobs[j as usize].trade == Trade::Officer)
        else {
            self.think_person(id);
            return;
        };
        if self.meets_player(id) {
            return;
        }
        let (start, end) = self.jobs[j as usize].shift(self.now);
        let hungry = self.beings[id as usize].hunger > 0.75;
        if self.now < start || end < self.now + 20 * MINUTE || self.beings[id as usize].health < 0.5
        {
            self.think_person(id);
            return;
        }
        if hungry {
            // Eats on duty.
            if self.who(id).larder > 0 {
                self.who_mut(id).larder -= 1;
            }
            self.pay(Purse::Person(id), Purse::Outside, 900);
            self.fed_now(id, 0.6);
        }
        self.tally.decisions += 1;
        let open = self.cases.iter().position(|c| {
            c.open
                && c.town == town
                && c.who != id
                // Who sits in the cell already can wait there: nobody has to go and look for them.
                && !(self.is_person(c.who) && self.who(c.who).jailed_until > self.now)
                && c.officer.is_none_or(|o| {
                    o == id
                        || !matches!(self.beings[o as usize].act, Act::Answer(_))
                            && self.beings[o as usize].trip.is_none()
                })
        });
        if let Some(c) = open {
            let case = &self.cases[c];
            let place = if case.known && self.is_player(case.who) {
                self.last_seen(case.tries)
            } else if case.known && case.looked {
                self.where_to_look(case.who)
            } else {
                case.place
            };
            self.cases[c].officer = Some(id);
            self.set_off(
                id,
                Plan {
                    act: Act::Answer(c as u32),
                    place,
                    lasts: 20 * MINUTE,
                    why: vec![Why::OnDuty],
                },
            );
            return;
        }
        let beat = [
            PlaceKind::Bar,
            PlaceKind::Park,
            PlaceKind::Diner,
            PlaceKind::Grocery,
            PlaceKind::Police,
            PlaceKind::Waterhole,
        ];
        let k = beat[self.rng.below(if dark(self.now) > 0.5 { 5 } else { 6 })];
        let all: Vec<PlaceId> = self.land.in_town(town, k).collect();
        let usual = all.get(self.rng.below(all.len())).copied();
        // Half of the time where the most has happened.
        let worst = self.worst_corner(town).filter(|_| self.rng.chance(0.5));
        if let Some(place) = worst.or(usual) {
            self.set_off(
                id,
                Plan {
                    act: Act::Patrol,
                    place,
                    lasts: 30 * MINUTE,
                    why: vec![Why::OnDuty],
                },
            );
        }
    }

    fn where_to_look(&self, who: Id) -> PlaceId {
        let b = &self.beings[who as usize];
        if b.trip.is_some() {
            self.who(who).home.unwrap_or(b.at)
        } else {
            b.at
        }
    }

    /// The officer has arrived where the case leads.
    pub(crate) fn on_the_scene(&mut self, officer: Id, c: u32) {
        self.start(officer, Act::Answer(c), 20 * MINUTE);
        let case = self.cases[c as usize].clone();
        if !case.open {
            return;
        }
        let here = self.beings[officer as usize].at;
        if !self.beings[case.who as usize].alive {
            self.cases[c as usize].open = false;
            return;
        }
        if !case.known {
            self.cases[c as usize].looked = true;
            self.cases[c as usize].tries += 1;
            // The more somebody does it, the easier they are to find.
            let before = self
                .cases
                .iter()
                .rev()
                .take(60)
                .filter(|o| o.who == case.who)
                .count() as f32;
            let town = self.beings[officer as usize].town;
            let strict = match self.town_cares(town) {
                Some(Value::Law) => 0.14,
                Some(Value::Freedom) => -0.1,
                _ => 0.0,
            };
            if self.rng.chance((0.24 + 0.06 * before + strict).min(0.9)) {
                self.cases[c as usize].known = true;
                let e = self.note(
                    What::FoundOut,
                    officer,
                    Some(case.who),
                    Some(here),
                    case.crime,
                    0,
                );
                self.cases[c as usize].crime = e;
                if self.is_player(case.who) {
                    self.worked_out(case.place, case.days);
                }
            } else if case.tries >= 2 {
                self.cases[c as usize].open = false;
                self.note(
                    What::CaseCold,
                    officer,
                    None,
                    Some(case.place),
                    case.crime,
                    0,
                );
            }
            return;
        }
        self.cases[c as usize].looked = true;
        let who = case.who;
        if self.is_player(who) {
            if !self.meets_player(officer) {
                self.looks_in_vain(officer, c as usize);
            }
            return;
        }
        let present =
            self.beings[who as usize].trip.is_none() && self.beings[who as usize].at == here;
        if !present {
            self.cases[c as usize].tries += 1;
            if case.tries > 7 {
                self.cases[c as usize].open = false;
                self.note(
                    What::CaseCold,
                    officer,
                    None,
                    Some(case.place),
                    case.crime,
                    0,
                );
            }
            return;
        }
        if self.beings[who as usize].act == Act::Heal || self.who(who).jailed_until > self.now {
            self.cases[c as usize].tries += 1;
            return;
        }
        let n = self.who(who).nature;
        if case.tries < 6 && self.rng.chance(0.5 * n.bold * (1.2 - n.honest)) {
            let e = self.note(What::Ran, who, Some(officer), Some(here), case.crime, 0);
            self.cases[c as usize].crime = e;
            self.cases[c as usize].tries += 1;
            self.cases[c as usize].days += 2.0;
            let town = self.beings[who as usize].town;
            if let Some(woods) = self.nearest(here, town, PlaceKind::Woods) {
                self.interrupt(
                    who,
                    Plan {
                        act: Act::Idle,
                        place: woods,
                        lasts: 3 * HOUR,
                        why: vec![Why::Afraid],
                    },
                );
            }
            return;
        }
        if self.may_bribe(who, officer, c as usize, here) {
            return;
        }
        self.cases[c as usize].open = false;
        let e = self.note(
            What::Arrested,
            who,
            Some(officer),
            Some(here),
            case.crime,
            (case.days * 10.0) as i64,
        );
        self.beings[who as usize].threads.law = e;
        self.beings[who as usize].threads.money = e;
        self.warm(who, officer, -0.25, e);
        let now = self.now;
        let p = self.who_mut(who);
        p.record += 1;
        p.jailed_until = now + (case.days * DAY as f32) as Time;
        p.bills += case.fine;
        if let Some(cell) = self.nearest(here, self.beings[who as usize].town, PlaceKind::Police) {
            self.interrupt(
                who,
                Plan {
                    act: Act::Jail,
                    place: cell,
                    lasts: ((case.days * DAY as f32) as Time).min(11 * HOUR),
                    why: Vec::new(),
                },
            );
        }
    }

    // ---- the road ----

    /// The chance that this drive ends in a crash, when nobody is there to watch it.
    pub(crate) fn crash_risk(&self, id: Id, legs: &[Leg]) -> f32 {
        let slick = if self.slick(legs).is_some() { 2.5 } else { 1.0 };
        let km = legs.iter().map(|l| l.length()).sum::<f32>() / 1000.0;
        let tired = (self.beings[id as usize].tired - 0.75).max(0.0) * 8.0;
        let p = self.who(id);
        let care = 1.0
            + 9.0 * p.drunk
            + tired
            + 0.8 * dark(self.now)
            + 0.8 * p.nature.hot
            + 1.4 * (0.6 - p.at_the_wheel()).max(0.0);
        // Speed, and a mind that is elsewhere.
        let d = self.driver(id);
        let calm = 0.004 + 0.012 * (1.0 - p.nature.diligent);
        let away = (d.drift_off / self.rules.mishaps.max(1e-6) / calm)
            .clamp(0.4, 4.0)
            .sqrt();
        (0.006 * slick * km * care * d.haste * d.haste * away * self.rules.mishaps).min(0.5)
    }

    pub(crate) fn far_crash(&mut self, id: Id) {
        // Into another car on the same road, if there is one.
        let town = self.beings[id as usize].town as usize;
        let mine: Vec<u32> = self.beings[id as usize]
            .trip
            .iter()
            .flat_map(|t| t.legs.iter().map(|l| l.road))
            .collect();
        let other = self.driving[town].iter().copied().find(|&o| {
            o != id
                && self.is_person(o)
                && self.beings[o as usize]
                    .trip
                    .as_ref()
                    .is_some_and(|t| t.legs.iter().any(|l| mine.contains(&l.road)))
        });
        let staged = self.beings[id as usize]
            .trip
            .as_ref()
            .is_some_and(|t| t.staged);
        match other {
            // Brakes in front of the other one, at a speed that hurts little.
            Some(o) if staged => {
                let speed = self.rng.range(3.0, 7.0);
                self.crash(o, Some(id), speed, true, None);
            }
            None if staged => self.arrive(id),
            _ => {
                let speed = self.rng.range(4.0, 16.0);
                self.crash(id, other, speed, false, None);
            }
        }
    }

    /// Two cars, or one and a tree. `speed` is the change of speed in the crash (m/s).
    pub fn crashed(&mut self, id: Id, other: Option<Id>, speed: f32) {
        self.crash(id, other, speed, false, None);
    }

    /// `staged` when the other one wanted it. `into` is the crash whose wreck
    /// was in the way.
    pub(crate) fn crash(
        &mut self,
        id: Id,
        other: Option<Id>,
        speed: f32,
        staged: bool,
        into: Option<EventId>,
    ) -> EventId {
        self.feel(id);
        let p = self.who(id);
        let mut why = 0;
        if p.drunk > 0.3 {
            why = self.beings[id as usize].threads.body;
        } else if self.beings[id as usize]
            .trip
            .as_ref()
            .is_some_and(|t| t.late)
        {
            why = self.beings[id as usize].threads.work;
        }
        if let Some(wreck) = into {
            why = wreck;
        } else if why == 0
            && let Some(t) = &self.beings[id as usize].trip
        {
            // Something on the road, or something on their mind.
            why = self.slick(&t.legs).unwrap_or_else(|| self.strained_by(id));
        }
        let under = self.road_under(id);
        let drunk = p.drunk > 0.3;
        let near = self.nearest_place(id);
        let e = self.note(
            if other.is_some() {
                What::Crashed
            } else {
                What::CrashedAlone
            },
            id,
            other,
            Some(near),
            why,
            (speed * 3.6) as i64 | if drunk { 1 << 20 } else { 0 },
        );
        self.wreckage(under, near, speed, e, id);
        let both: Vec<Id> = std::iter::once(id).chain(other).collect();
        // Everybody ends up at the roadside by the nearest place.
        for &x in &both {
            if self.beings[x as usize].trip.take().is_some() {
                self.off_the_road(x);
                self.beings[x as usize].at = near;
                self.land.places[near as usize].here.push(x);
            }
            self.beings[x as usize].act = Act::Idle;
            let hit = (speed / 21.0).powi(2) * self.rng.range(0.4, 1.7);
            if speed > 6.0 {
                self.who_mut(x).car_broken = true;
            }
            self.struck(x, Blow::new(How::Car, hit), None, e);
            if self.beings[x as usize].alive {
                self.start(x, Act::Idle, 35 * MINUTE);
            }
        }
        if let Some(o) =
            other.filter(|&o| self.beings[o as usize].alive && self.beings[id as usize].alive)
        {
            self.warm(o, id, -0.35, e);
            let n = self.who(o).nature;
            if staged {
                self.staged_crash(o, id, near, e);
            } else if n.hot + n.bold * 0.4 + self.rng.range(-0.3, 0.3) > 0.95 {
                self.fight(o, id, near, e);
            } else if self.rng.chance(0.3) && n.honest < 0.4 && speed < 8.0 {
                self.note(What::DroveOff, o, Some(id), Some(near), e, 0);
            }
        }
        if drunk && self.beings[id as usize].alive {
            self.report(other.unwrap_or(id), e, near, id, true, 2.0, 60_000);
        }
        let seen = self.witnesses(near, id, other.unwrap_or(id));
        for x in both {
            let b = &self.beings[x as usize];
            if b.alive && b.health < 0.5 && b.trip.is_none() {
                self.somebody_helps(x, &seen, near, e);
            }
        }
        self.mend_cars(id, other);
        e
    }

    /// The garage fetches the wrecks. Those who cannot pay go on foot.
    fn mend_cars(&mut self, id: Id, other: Option<Id>) {
        for x in std::iter::once(id).chain(other) {
            if !self.beings[x as usize].alive || !self.who(x).car_broken {
                continue;
            }
            let town = self.beings[x as usize].town;
            let Some(garage) = self.land.in_town(town, PlaceKind::Garage).next() else {
                continue;
            };
            let cost = 45_000;
            if self.who(x).car.is_some() && self.who(x).money > cost * 2 {
                let f = self.firm_at(garage) as u32;
                self.pay(Purse::Person(x), Purse::Firm(f), cost);
                let p = self.who_mut(x);
                p.car_broken = false;
                p.car = p.home.or(Some(garage));
            }
        }
    }

    fn nearest_place(&self, id: Id) -> PlaceId {
        let pos = self.position(id);
        let town = self.beings[id as usize].town;
        self.land.towns[town as usize]
            .places
            .clone()
            .min_by(|&a, &b| {
                self.land.places[a as usize]
                    .pos
                    .distance_squared(pos)
                    .total_cmp(&self.land.places[b as usize].pos.distance_squared(pos))
            })
            .unwrap_or(0)
    }

    /// An animal sets off across country. Cars may be coming.
    pub(crate) fn cross_roads(&mut self, id: Id, a: Vec2, b: Vec2, seconds: f32) {
        let town = self.beings[id as usize].town;
        let Soul::Animal(s) = self.beings[id as usize].soul else {
            return;
        };
        if self.driving[town as usize].is_empty() || s.flies() {
            return;
        }
        let whole = a.distance(b).max(1.0);
        for (road, along) in self.land.crossings(town, a, b) {
            let when =
                self.now as f32 + seconds * self.land.on_road(road, along).distance(a) / whole;
            for i in 0..self.driving[town as usize].len() {
                let d = self.driving[town as usize][i];
                let Some(t) = self.beings[d as usize].trip.as_ref().filter(|t| !t.held) else {
                    continue;
                };
                let total: f32 = t.legs.iter().map(|l| l.length()).sum();
                let mut before = 0.0;
                let mut passes = None;
                for l in &t.legs {
                    let (low, high) = (l.s0.min(l.s1), l.s0.max(l.s1));
                    if l.road == road && (low..=high).contains(&along) {
                        passes = Some(before + (along - l.s0).abs());
                    }
                    before += l.length();
                }
                let Some(m) = passes else { continue };
                let car = t.left as f32 + (t.arrive - t.left) as f32 * m / total.max(1.0);
                if (car - when).abs() < 12.0 * self.rules.mishaps
                    && self.rng.chance(0.25 + 0.4 * dark(self.now))
                {
                    self.hit_animal(d, id);
                    return;
                }
            }
        }
    }

    pub fn hit_animal(&mut self, driver: Id, animal: Id) {
        let place = self.nearest_place(driver);
        let why = self.strained_by(driver);
        let e = self.note(What::HitAnimal, driver, Some(animal), Some(place), why, 0);
        let under = self.road_under(driver);
        self.die(animal, None, e);
        self.leave_under(under, place, Stuff::Blood, 300.0, e, Some(driver));
        let Soul::Animal(s) = self.beings[animal as usize].soul else {
            return;
        };
        if s == Species::Deer {
            let hit = self.rng.range(0.0, 0.3);
            self.struck(driver, Blow::new(How::Car, hit), None, e);
            self.who_mut(driver).car_broken = true;
            self.mend_cars(driver, None);
        }
    }
}
