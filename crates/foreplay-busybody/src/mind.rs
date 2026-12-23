//! How a person decides what to do next, and what comes of it.
//!
//! Every need offers a few ways to meet it. Each way is scored by how pressing
//! the need is, what it costs, and what kind of person this is; the best one
//! wins. A way that is closed opens the next question: hungry, nothing at
//! home, no money, no job, so ask for work. That chain is kept and can be read.

use crate::land::{PlaceId, PlaceKind};
use crate::life::*;
use crate::story::{EventId, What};
use crate::world::{Purse, World};
use foreplay_ai::ResponseCurve;

pub const MEAL_OUT: i64 = 1_400;
/// One meal to cook at home.
pub const GROCERIES: i64 = 650;
pub const RENT: i64 = 14_000;
const CAR: i64 = 260_000;

/// The ways weighed so far, and the best of them.
struct Weighing {
    best: Option<(f32, Plan)>,
}

impl Weighing {
    fn offer(&mut self, score: f32, act: Act, place: Option<PlaceId>, lasts: Time, why: &[Why]) {
        let Some(place) = place else { return };
        if score > 0.0 && self.best.as_ref().is_none_or(|b| score > b.0) {
            self.best = Some((score, Plan { act, place, lasts, why: why.to_vec() }));
        }
    }
}

/// Needs press gently at first and hard at the end.
fn press(need: f32, middle: f64, steep: f64) -> f32 {
    ResponseCurve::Logistic { steepness: steep, midpoint: middle }.evaluate(f64::from(need)) as f32
}

impl World {
    pub(crate) fn think_person(&mut self, id: Id) {
        self.tally.decisions += 1;
        let now = self.now;
        let h = hour(now);
        let b = &self.beings[id as usize];
        let (at, town) = (b.at, b.town);
        let (hunger, tired, health) = (b.hunger, b.tired, b.health);
        let p = self.who(id);
        let n = p.nature;
        let poor = p.poor();
        let home = p.home;
        let mut w = Weighing { best: None };
        let near = |k: PlaceKind| self.nearest(at, town, k);

        if p.jailed_until > now {
            let cell = self.land.in_town(town, PlaceKind::Police).next();
            // Two meals a day are brought to the cell.
            let left = (p.jailed_until - now).min(11 * HOUR);
            w.offer(9.0, Act::Jail, cell, left, &[]);
        }

        // ---- the body ----
        if health < 0.62 {
            w.offer(0.35 + (1.0 - health) * 1.3, Act::Heal, near(PlaceKind::Clinic), 9 * HOUR, &[Why::Hurt]);
        }
        let shift = p.job.map(|j| self.jobs[j as usize].shift(now));
        let until_work = shift.map_or(99.0, |s| (s.0.saturating_sub(now)) as f32 / HOUR as f32);
        let on_shift = shift.is_some_and(|s| s.0 <= now);
        // Night is the nine hours before the next shift, or the dark hours.
        let night = if until_work < 14.0 { until_work < 9.5 && !on_shift } else { !(6.5..22.5).contains(&h) };
        let bed = home.or_else(|| if self.sleepers(near(PlaceKind::Chapel)) < 12 { near(PlaceKind::Chapel) } else { near(PlaceKind::Park) });
        let mut sleep = (tired * 7.5).clamp(1.0, 9.0);
        if until_work < 12.0 && !on_shift {
            sleep = sleep.min((until_work - 0.9).max(0.7));
        }
        let score = press(tired, 0.8, 13.0) * 1.15 + if night && tired > 0.35 { 0.42 } else { 0.0 };
        w.offer(score, Act::Sleep, bed, (sleep * HOUR as f32) as Time, if home.is_some() { &[Why::Tired] } else { &[Why::Tired, Why::NoHome] });

        // ---- food, and how to come by it ----
        let hungry = press(hunger, 0.52, 11.0) * 1.1;
        let mut need_money = false;
        if home.is_some() && p.larder > 0 {
            w.offer(hungry, Act::Eat, home, 30 * MINUTE, &[Why::Hungry]);
        }
        if p.money > MEAL_OUT * 3 {
            let treat = 0.72 + 0.25 * p.bored + 0.1 * n.social;
            for d in self.land.in_town(town, PlaceKind::Diner) {
                if self.open(d) {
                    w.offer(hungry * treat, Act::EatOut, Some(d), 45 * MINUTE, &[Why::Hungry]);
                }
            }
        }
        let shop = near(PlaceKind::Grocery).filter(|&s| self.open(s));
        if p.larder < 3 && home.is_some() {
            if p.money >= GROCERIES {
                let score = (0.34 * (3 - p.larder) as f32 / 3.0).max(if p.larder == 0 { hungry * 0.97 } else { 0.0 });
                w.offer(score, Act::Shop, shop, 20 * MINUTE, &[Why::NoFood]);
            } else if p.larder == 0 {
                need_money = true;
            }
        }
        need_money |= home.is_none() && p.money < MEAL_OUT * 3;
        let mut chain = vec![Why::Hungry];
        if need_money {
            chain.extend([Why::NoFood, Why::NoMoney]);
            if (11.0..14.0).contains(&h) || (17.0..20.5).contains(&h) {
                // Pride keeps people away until they are really hungry.
                let pride = 0.28 * (1.0 - hunger).max(0.0) + 0.1 * n.bold;
                w.offer(hungry * 1.05 - pride, Act::Soup, near(PlaceKind::Chapel), 40 * MINUTE, &chain);
            }
        }

        // ---- work ----
        if let (Some(j), Some((start, end))) = (p.job, shift) {
            let job = &self.jobs[j as usize];
            let way = self.land.places[at as usize].pos.distance(self.land.places[job.place as usize].pos);
            let travel = if p.car == Some(at) && way > 240.0 { way / 6.0 } else { way / 0.95 } * self.rules.pace;
            let lead = travel as Time + 6 * MINUTE;
            if start.saturating_sub(now) <= lead && end > now + 40 * MINUTE {
                let mut score = 0.72 + 0.4 * n.diligent + 0.15 * poor;
                score -= 1.1 * (tired - 0.86).max(0.0) * 3.0 + if health < 0.5 { 0.6 } else { 0.0 } + p.drunk * 0.6;
                let lasts = end.saturating_sub(now.max(start));
                w.offer(score, if job.trade == Trade::Officer { Act::Patrol } else { Act::Work }, Some(job.place), lasts, &[Why::ShiftStarts]);
            }
        }
        let mut stuck = false;
        let asked_today = p.asked.iter().filter(|a| now - a.1 < DAY / 2).count();
        if p.job.is_none() && !p.pension && asked_today < 1 && health > 0.5 && p.drunk < 0.2 && (8.0..17.5).contains(&h) {
            let ask = self.employer_to_ask(id);
            if let Some((place, heard)) = ask {
                let score = 0.22 + poor * (0.38 + 0.4 * n.diligent) + if heard { 0.25 } else { 0.0 };
                let mut why = if need_money { chain.clone() } else if poor > 0.5 { vec![Why::LowMoney] } else { vec![] };
                why.push(Why::NoJob);
                if heard {
                    why.push(Why::HeardOfWork);
                }
                w.offer(score, Act::SeekWork, Some(place), 25 * MINUTE, &why);
            } else {
                stuck = true;
            }
        }

        // ---- money some other way ----
        if p.money < 1_500 && poor > 0.8 && !on_shift {
            let mut why = chain.clone();
            if !need_money {
                why = vec![Why::LowMoney];
            }
            if p.job.is_none() {
                why.push(Why::NoJob);
            }
            if stuck {
                why.push(Why::TriedEverywhere);
            }
            if now.saturating_sub(p.begged) > 2 * DAY || p.begged == 0 {
                let friend = p.ties.iter().filter(|t| t.like > 0.3 && t.known > 0.3 && t.owes < 6_000).filter(|t| {
                    let f = &self.beings[t.who as usize];
                    f.alive && f.trip.is_none() && !matches!(f.act, Act::Sleep | Act::Jail) && f.town == town
                });
                if let Some(t) = friend.max_by(|a, b| a.like.total_cmp(&b.like)) {
                    let mut why = why.clone();
                    why.push(Why::AFriendMightHelp);
                    w.offer(0.3 + 0.3 * n.social + 0.45 * hunger, Act::Ask(t.who), Some(self.beings[t.who as usize].at), 15 * MINUTE, &why);
                }
            }
            if p.car.is_some() && p.job.is_none() {
                w.offer(0.36 + 0.3 * hunger, Act::SellCar, near(PlaceKind::Garage).filter(|&g| self.open(g)), 30 * MINUTE, &why);
            }
            // Hunger bends honesty. Prison memories straighten it again.
            let bent = (1.0 - n.honest) * 0.95 + (hunger - 0.45).max(0.0) * 0.75 - p.record as f32 * 0.07;
            if bent > 0.5 && health > 0.6 {
                why.push(Why::NothingToLose);
                w.offer(bent * 0.95 + 0.1 * hunger, Act::Steal, shop, 12 * MINUTE, &why);
                if dark(now) > 0.5 && n.bold > 0.45 && bent > 0.55 {
                    let spot = if self.rng_peek(id, 3) == 0 { PlaceKind::Park } else { PlaceKind::Bar };
                    w.offer(bent + 0.12 * n.bold + 0.1 * n.hot, Act::Mug, near(spot), 70 * MINUTE, &why);
                }
                if n.bold > 0.35 && bent > 0.52 {
                    w.offer(bent * 0.98 + 0.05, Act::Burgle, self.empty_home(id), 20 * MINUTE, &why);
                }
            }
        }
        if home.is_none() && p.money > RENT * 3 / 2 {
            w.offer(0.6, Act::FindHome, self.free_home(town), 30 * MINUTE, &[Why::NoHome]);
        }
        if p.car.is_none() && p.money > CAR + 90_000 && (8.0..17.0).contains(&h) {
            w.offer(0.42, Act::BuyCar, near(PlaceKind::Garage).filter(|&g| self.open(g)), 40 * MINUTE, &[]);
        }

        // ---- company, and something to do ----
        if !on_shift && health > 0.5 {
            let lonely = press(p.lonely, 0.62, 8.0);
            let bored = press(p.bored, 0.62, 8.0);
            let evening = if (17.5..24.0).contains(&h) { 1.0 } else { 0.55 };
            let rest = (1.0 - tired * 0.45) * if until_work < 2.0 { 0.2 } else { 1.0 };
            if let Some(bar) = near(PlaceKind::Bar).filter(|&b| self.open(b))
                && p.money > 6_000
            {
                let score = (lonely * 0.6 + bored * 0.45) * (0.55 + 0.6 * n.social) * evening * rest;
                w.offer(score, Act::Bar, Some(bar), 2 * HOUR, &[if lonely > bored { Why::Lonely } else { Why::Bored }]);
            }
            if (9.0..22.0).contains(&h)
                && let Some(t) = p.ties.iter().filter(|t| t.like > 0.25).max_by(|a, b| (a.like + self.whim(id, a.who)).total_cmp(&(b.like + self.whim(id, b.who))))
                && self.beings[t.who as usize].alive
                && let Some(place) = self.who(t.who).home.filter(|&h| Some(h) != home)
            {
                w.offer(lonely * 0.72 * evening * rest, Act::Visit(t.who), Some(place), 100 * MINUTE, &[Why::Lonely]);
            }
            if (7.0..20.0).contains(&h) {
                w.offer((bored * 0.62 + lonely * 0.2) * rest, Act::Park, near(PlaceKind::Park), 70 * MINUTE, &[Why::Bored]);
                let dawn = if (5.0..9.0).contains(&h) || (17.0..20.0).contains(&h) { 1.15 } else { 0.8 };
                let likes = 0.4 + 0.6 * ((id * 7) % 10) as f32 / 10.0;
                w.offer((bored * 0.8 + 0.12 * need_money as u32 as f32) * dawn * likes * rest, Act::Fish, near(PlaceKind::Waterhole), 150 * MINUTE, &[Why::Bored]);
            }
        }
        w.offer(0.1, Act::Idle, home.or(near(PlaceKind::Chapel)), 50 * MINUTE, &[]);

        if need_money && hunger > 0.95 && now.saturating_sub(self.last_hungry(id)) > 3 * DAY {
            let cause = self.beings[id as usize].threads.money;
            let e = self.note(What::WentHungry, id, None, None, cause, 0);
            self.beings[id as usize].threads.money = e;
        }
        if let Some((_, plan)) = w.best {
            self.set_off(id, plan);
        }
    }

    fn last_hungry(&self, id: Id) -> Time {
        let e = self.beings[id as usize].threads.money;
        let e = &self.book.events[e as usize];
        if e.what == What::WentHungry && e.who == id { e.when } else { 0 }
    }

    /// A choice that stays the same within one hour, so that weighing has no side effects.
    fn rng_peek(&self, id: Id, n: u32) -> u32 {
        (((id.wrapping_mul(2_654_435_761) ^ (self.now / HOUR).wrapping_mul(97_531)) >> 7) & 0xffff) % n
    }

    fn whim(&self, id: Id, other: Id) -> f32 {
        ((id ^ other.wrapping_mul(31) ^ (self.now / DAY).wrapping_mul(101)).wrapping_mul(2_654_435_761) >> 22) as f32 / 1024.0 * 0.5
    }

    pub(crate) fn nearest(&self, at: PlaceId, town: u16, kind: PlaceKind) -> Option<PlaceId> {
        let here = self.land.places[at as usize].pos;
        self.land.in_town(town, kind).min_by(|&a, &b| self.land.places[a as usize].pos.distance_squared(here).total_cmp(&self.land.places[b as usize].pos.distance_squared(here)))
    }

    fn sleepers(&self, place: Option<PlaceId>) -> usize {
        place.map_or(99, |p| self.land.places[p as usize].here.iter().filter(|&&i| self.beings[i as usize].act == Act::Sleep).count())
    }

    /// The next boss to ask, and whether a friend said there is a place.
    fn employer_to_ask(&self, id: Id) -> Option<(PlaceId, bool)> {
        let p = self.who(id);
        if let Some(t) = p.tip {
            return Some((t, true));
        }
        let town = self.beings[id as usize].town;
        let at = self.land.places[self.beings[id as usize].at as usize].pos;
        let fresh = |place: PlaceId| !p.asked.iter().any(|a| a.0 == place && self.now - a.1 < 5 * DAY);
        self.jobs
            .iter()
            .filter(|j| self.land.places[j.place as usize].town == town && fresh(j.place))
            .max_by(|a, b| {
                let score = |j: &Job| p.skill[j.trade as usize] * 1.2 + j.trade.wage() as f32 / 6000.0 - self.land.places[j.place as usize].pos.distance(at) / 1500.0;
                score(a).total_cmp(&score(b)).then(b.place.cmp(&a.place))
            })
            .map(|j| (j.place, false))
    }

    fn empty_home(&self, id: Id) -> Option<PlaceId> {
        let town = self.beings[id as usize].town;
        let own = self.who(id).home;
        let homes: Vec<PlaceId> = self.land.in_town(town, PlaceKind::Home).collect();
        // Watches a few houses and takes the first that looks empty.
        (0..5).map(|i| homes[(self.rng_peek(id, 60_000) as usize + i * 7) % homes.len()]).find(|&h| Some(h) != own && self.land.places[h as usize].here.is_empty())
    }

    /// How many live under this roof.
    fn lives(&self, home: PlaceId) -> usize {
        self.beings.iter().filter(|b| b.alive && matches!(b.soul, Soul::Person(i) if self.folk[i as usize].home == Some(home))).count()
    }

    fn free_home(&self, town: u16) -> Option<PlaceId> {
        let mut living = std::collections::BTreeMap::new();
        for (b, p) in self.beings.iter().filter_map(|b| if let Soul::Person(i) = b.soul { Some((b, &self.folk[i as usize])) } else { None }) {
            if b.alive
                && let Some(h) = p.home
            {
                *living.entry(h).or_insert(0) += 1;
            }
        }
        self.land.in_town(town, PlaceKind::Home).min_by_key(|h| (living.get(h).copied().unwrap_or(0), *h)).filter(|h| living.get(h).copied().unwrap_or(0) < 3)
    }

    // ---- getting there ----

    /// The journey is over: is the thing still possible, and who else is here?
    pub(crate) fn begin(&mut self, id: Id, plan: Plan) {
        if !self.is_person(id) {
            self.begin_animal(id, plan);
            return;
        }
        let here = plan.place;
        let shut = match plan.act {
            Act::EatOut | Act::Shop | Act::Bar | Act::SellCar | Act::BuyCar | Act::Steal => !self.open(here),
            Act::Ask(f) => self.beings[f as usize].at != here || self.beings[f as usize].trip.is_some(),
            Act::Burgle => false,
            _ => false,
        };
        if shut {
            // Stands before a shut door for a moment, then thinks again.
            self.start(id, Act::Idle, 4 * MINUTE);
            return;
        }
        let lasts = plan.lasts;
        match plan.act {
            Act::Work | Act::Patrol => {
                let p = self.who_mut(id);
                p.lonely = (p.lonely - 0.12).max(0.0);
                let hungry = self.beings[id as usize].hunger > 0.3;
                let town = self.beings[id as usize].town;
                let counter = if hungry && self.who(id).money > 18_000 { self.land.in_town(town, PlaceKind::Diner).filter(|&d| d != here && self.open(d)).min_by_key(|&d| self.firms[self.firm_at(d)].cash) } else { None };
                if let Some(d) = counter {
                    // Something from the diner on the way in.
                    let f = Purse::Firm(self.firm_at(d) as u32);
                    self.pay(Purse::Person(id), f, MEAL_OUT);
                    self.pay(f, Purse::Outside, 350);
                    self.fed(id, 0.5);
                } else if self.who(id).larder > 0 && hungry {
                    // A packed lunch.
                    self.who_mut(id).larder -= 1;
                    self.beings[id as usize].hunger -= 0.45;
                }
                // Too early for the shift: waits at the door as if at work.
                let end = self.who(id).job.map(|j| self.jobs[j as usize].shift(self.now).1);
                let lasts = end.map_or(lasts, |e| e.saturating_sub(self.now)).min(14 * HOUR);
                if plan.act == Act::Patrol {
                    let round = (25 + self.rng.below(30) as Time) * MINUTE;
                    self.start(id, Act::Patrol, lasts.min(round));
                } else {
                    self.start(id, Act::Work, lasts);
                }
            }
            Act::SeekWork => {
                self.start(id, Act::SeekWork, lasts);
            }
            Act::Steal => self.steal(id, here),
            Act::Burgle => self.burgle(id, here),
            Act::Answer(c) => self.on_the_scene(id, c),
            act => self.start(id, act, lasts),
        }
        if self.beings[id as usize].trip.is_none() && self.beings[id as usize].alive && !matches!(plan.act, Act::Sleep | Act::Burgle | Act::Jail | Act::Heal | Act::Steal) {
            self.meet_people(id, here);
        }
    }

    /// Runs into up to three of those already there.
    fn meet_people(&mut self, id: Id, here: PlaceId) {
        let mut others: Vec<Id> = self.land.places[here as usize].here.iter().copied().filter(|&o| o != id && self.is_person(o) && !matches!(self.beings[o as usize].act, Act::Sleep | Act::Jail | Act::Heal)).collect();
        for _ in 0..3 {
            if others.is_empty() {
                break;
            }
            let o = others.swap_remove(self.rng.below(others.len()));
            self.meet(id, o, here);
            if self.beings[id as usize].trip.is_some() || !self.beings[id as usize].alive {
                break;
            }
        }
    }

    pub(crate) fn meet(&mut self, a: Id, b: Id, here: PlaceId) {
        // The same two in the same room all day meet once.
        if self.who(a).tie(b).is_some_and(|t| t.met + 6 * HOUR > self.now && t.met > 0) {
            return;
        }
        let (na, nb) = (self.who(a).nature, self.who(b).nature);
        let alike = 1.0 - ((na.social - nb.social).abs() + (na.honest - nb.honest).abs() + (na.hot - nb.hot).abs()) * 0.8;
        let now = self.now;
        let drink = self.who(a).drunk.max(self.who(b).drunk);
        for (x, y, heat) in [(a, b, nb.hot), (b, a, na.hot)] {
            let mood = self.rng.range(-0.55, 0.55);
            let t = self.who_mut(x).tie_mut(y);
            let warm = 0.16 * (alike - 0.33) + 0.07 * mood - 0.1 * (heat - 0.55).max(0.0) - 0.05 * drink * (mood < 0.0) as u32 as f32;
            // First impressions count most. Old acquaintances rarely change their minds.
            let warm = warm * (1.0 - 0.8 * t.known);
            t.like = (t.like + warm * (1.0 - t.like.abs() * 0.5)).clamp(-1.0, 1.0);
            t.known = (t.known + 0.07).min(1.0);
            t.met = now;
            let p = self.who_mut(x);
            p.lonely = (p.lonely - 0.16).max(0.0);
        }
        // An old debt is settled when there is money for it.
        for (x, y) in [(a, b), (b, a)] {
            let owed = self.who(x).tie(y).map_or(0, |t| t.owes);
            if owed > 0 && self.who(x).money > owed * 3 && self.who(x).nature.honest > 0.3 {
                let paid = self.pay(Purse::Person(x), Purse::Person(y), owed);
                let because = self.who(x).tie(y).map_or(0, |t| t.because);
                self.note(What::PaidBack, x, Some(y), Some(here), because, paid);
                self.who_mut(x).tie_mut(y).owes = 0;
                self.who_mut(y).tie_mut(x).like += 0.15;
            } else if owed > 0 {
                let t = self.who_mut(y).tie_mut(x);
                t.like = (t.like - 0.06).max(-1.0);
            }
        }
        let (la, lb) = (self.who(a).likes(b), self.who(b).likes(a));
        let known = self.who(a).tie(b).map_or(0.0, |t| t.known);
        let friends = self.who(a).tie(b).is_some_and(|t| t.friends);
        if la.min(lb) > 0.42 && known > 0.5 && !friends {
            let why = self.who(a).tie(b).map_or(0, |t| t.because);
            let e = self.note(What::Friends, a, Some(b), Some(here), why, 0);
            for (x, y) in [(a, b), (b, a)] {
                let t = self.who_mut(x).tie_mut(y);
                t.friends = true;
                t.foes = false;
                t.because = e;
            }
        } else if la.min(lb) < -0.4 && !self.who(a).tie(b).is_some_and(|t| t.foes) {
            let why = self.who(a).tie(b).map_or(0, |t| t.because);
            let about = self.quarrel(a, b);
            let e = self.note(What::FellOut, a, Some(b), Some(here), why, about);
            for (x, y) in [(a, b), (b, a)] {
                let t = self.who_mut(x).tie_mut(y);
                t.friends = false;
                t.foes = true;
                t.because = e;
            }
        }
        if la.min(lb) < -0.38 {
            let (angry, target) = if na.hot + self.who(a).drunk > nb.hot + self.who(b).drunk { (a, b) } else { (b, a) };
            let p = self.who(angry);
            let heat = p.nature.hot * 0.9 + p.drunk * 0.6 - la.min(lb) * 0.3;
            let why = p.tie(target).map_or(0, |t| t.because);
            // After one round most people keep out of each other's way.
            let fought = self.who(a).tie(b).map_or(0, |t| t.fought);
            let again = fought > 0 && now - fought < 20 * DAY;
            let calm = (na.kind + nb.kind) * 0.5 - drink * 0.5;
            if fought > 0 && calm > 0.45 && now - fought > 2 * DAY && self.rng.chance(calm * 0.3) {
                let e = self.note(What::MadePeace, a, Some(b), Some(here), why, 0);
                for (x, y) in [(a, b), (b, a)] {
                    let t = self.who_mut(x).tie_mut(y);
                    t.foes = false;
                    t.like = 0.05;
                    t.because = e;
                }
                return;
            }
            if heat > 0.72 && self.rng.chance((heat - 0.62) * if again { 0.05 } else { 0.3 }) {
                self.fight(angry, target, here, why);
                return;
            }
        }
        // Help, and news of work.
        for (x, y) in [(a, b), (b, a)] {
            let giver = self.who(x);
            let need = self.who(y);
            let hard_up = need.money < 900 && need.larder == 0;
            if hard_up && giver.money > 24_000 && giver.nature.kind + giver.likes(y) * 0.5 > 0.62 {
                let gift = 2_000 + (giver.nature.kind * 4_000.0) as i64 / 500 * 500;
                let why = self.beings[y as usize].threads.money;
                let gift = self.pay(Purse::Person(x), Purse::Person(y), gift);
                let e = self.note(What::Gave, x, Some(y), Some(here), why, gift);
                self.warm(y, x, 0.4, e);
                self.beings[y as usize].threads.money = e;
            }
            // A roof, from somebody who likes them.
            if self.who(y).home.is_none()
                && self.beings[y as usize].town == self.beings[x as usize].town
                && let Some(roof) = self.who(x).home
                && self.who(x).likes(y) > 0.3
                && self.who(x).nature.kind + self.who(x).likes(y) * 0.4 > 0.62
                && self.lives(roof) < 4
            {
                let why = self.beings[y as usize].threads.home;
                let e = self.note(What::TookIn, x, Some(y), Some(roof), why, 0);
                self.who_mut(y).home = Some(roof);
                self.who_mut(y).weeks_owed = 0;
                self.warm(y, x, 0.4, e);
                self.beings[y as usize].threads.home = e;
            }
            let jobless = self.who(y).job.is_none() && self.who(y).tip.is_none();
            if jobless && self.who(x).likes(y) > 0.05 {
                let told_no = |p: PlaceId| self.who(y).asked.iter().any(|a| a.0 == p && now - a.1 < 6 * DAY && self.book.events[self.beings[y as usize].threads.work as usize].what != What::RefusedFull);
                let own = self.who(x).job.map(|j| self.jobs[j as usize].place);
                if let Some(place) = own.filter(|&p| !told_no(p) && self.firm(p).is_some_and(|f| f.hires(self.now)) && self.jobs.iter().any(|j| j.place == p && j.holder.is_none())) {
                    let why = self.beings[y as usize].threads.work;
                    let e = self.note(What::ToldOfWork, x, Some(y), Some(place), why, 0);
                    self.who_mut(y).tip = Some(place);
                    self.who_mut(y).asked.retain(|a| a.0 != place);
                    self.beings[y as usize].threads.work = e;
                }
            }
        }
    }

    /// What two people quarrel about: whatever really stands between them.
    fn quarrel(&self, a: Id, b: Id) -> i64 {
        let (na, nb) = (self.who(a).nature, self.who(b).nature);
        if [(a, b), (b, a)].iter().any(|&(x, y)| self.who(x).tie(y).is_some_and(|t| t.owes > 0)) {
            return 1;
        }
        if self.who(a).drunk.max(self.who(b).drunk) > 0.3 {
            return 2;
        }
        let honest = (na.honest - nb.honest).abs();
        let hot = (na.hot - nb.hot).abs().max(na.hot.max(nb.hot) - 0.4);
        let social = (na.social - nb.social).abs();
        if honest > hot && honest > social {
            if na.honest < nb.honest { 3 } else { 4 }
        } else if hot > social {
            if na.hot > nb.hot { 5 } else { 6 }
        } else if na.social > nb.social {
            7
        } else {
            8
        }
    }

    /// `who` thinks better (or worse) of `of`, and remembers why.
    pub(crate) fn warm(&mut self, who: Id, of: Id, by: f32, because: EventId) {
        let t = self.who_mut(who).tie_mut(of);
        t.like = (t.like + by).clamp(-1.0, 1.0);
        t.known = (t.known + 0.12).min(1.0);
        t.because = because;
        if t.like < 0.0 {
            t.friends = false;
        }
    }

    // ---- and what came of it ----

    pub(crate) fn finish_person(&mut self, id: Id) {
        let b = &self.beings[id as usize];
        let (act, at, town) = (b.act, b.at, b.town);
        let firm = self.firm_at(at) as u32;
        match act {
            Act::Eat => {
                let p = self.who_mut(id);
                if p.larder > 0 {
                    p.larder -= 1;
                    self.fed(id, 0.8);
                }
            }
            Act::EatOut => {
                if self.pay(Purse::Person(id), Purse::Firm(firm), MEAL_OUT) == MEAL_OUT {
                    self.pay(Purse::Firm(firm), Purse::Outside, 350);
                    self.fed(id, 0.85);
                    self.who_mut(id).bored *= 0.8;
                }
            }
            Act::Shop => {
                while self.who(id).money >= GROCERIES && self.who(id).larder < 7 {
                    self.pay(Purse::Person(id), Purse::Firm(firm), GROCERIES);
                    self.pay(Purse::Firm(firm), Purse::Outside, 290);
                    self.who_mut(id).larder += 1;
                }
            }
            Act::Soup => self.fed(id, 0.7),
            Act::Bar => {
                for _ in 0..3 {
                    if self.pay(Purse::Person(id), Purse::Firm(firm), 800) == 800 {
                        self.pay(Purse::Firm(firm), Purse::Outside, 250);
                    }
                }
                let more = self.rng.range(0.1, 0.68);
                let p = self.who_mut(id);
                p.drunk = (p.drunk + more).min(1.0);
                p.lonely *= 0.35;
                p.bored *= 0.4;
                let (drunk, why) = (p.drunk, self.beings[id as usize].threads.work);
                if drunk > 0.62 {
                    let why = if self.who(id).job.is_none() { why } else { 0 };
                    self.beings[id as usize].threads.body = self.note(What::Drunk, id, None, Some(at), why, 0);
                }
            }
            Act::Visit(friend) => {
                let there = self.beings[friend as usize].at == at && self.beings[friend as usize].trip.is_none();
                let p = self.who_mut(id);
                p.lonely *= if there { 0.25 } else { 0.8 };
                p.bored *= 0.7;
                if there && self.beings[friend as usize].alive {
                    self.meet(id, friend, at);
                }
            }
            Act::Park => {
                self.who_mut(id).bored *= 0.5;
            }
            Act::Fish => {
                self.who_mut(id).bored *= 0.2;
                if self.rng.chance(0.4) {
                    self.who_mut(id).larder += 2;
                    self.note(What::Fish, id, None, Some(at), 0, 0);
                }
            }
            Act::SeekWork => self.ask_for_work(id, at),
            Act::Ask(friend) => self.ask_friend(id, friend, at),
            Act::SellCar => {
                if self.who_mut(id).car.take().is_some() {
                    let price = if self.who(id).car_broken { 45_000 } else { 120_000 };
                    self.pay(Purse::Outside, Purse::Person(id), price);
                    let why = self.beings[id as usize].threads.money;
                    let e = self.note(What::SoldCar, id, None, Some(at), why, price);
                    self.beings[id as usize].threads.money = e;
                }
            }
            Act::BuyCar => {
                if self.pay(Purse::Person(id), Purse::Firm(firm), CAR) == CAR {
                    self.pay(Purse::Firm(firm), Purse::Outside, CAR * 9 / 10);
                    let p = self.who_mut(id);
                    p.car = Some(at);
                    p.car_broken = false;
                    let why = self.beings[id as usize].threads.work;
                    self.note(What::BoughtCar, id, None, Some(at), why, CAR);
                }
            }
            Act::FindHome => {
                if self.pay(Purse::Person(id), Purse::Town(town), RENT) == RENT {
                    let p = self.who_mut(id);
                    p.home = Some(at);
                    p.weeks_owed = 0;
                    let why = self.beings[id as usize].threads.home;
                    let why = if why == 0 { self.beings[id as usize].threads.work } else { why };
                    self.note(What::FoundHome, id, None, Some(at), why, 0);
                }
            }
            Act::Heal => {
                let why = self.beings[id as usize].threads.body;
                if self.beings[id as usize].health > 0.6 && (why == 0 || self.book.events[why as usize].what != What::Recovered) {
                    let e = self.note(What::Recovered, id, None, Some(at), why, 0);
                    self.beings[id as usize].threads.body = e;
                    self.who_mut(id).bills += 9_000;
                }
                self.fed(id, 0.7);
            }
            Act::Jail => {
                self.fed(id, 1.0);
                if self.who(id).jailed_until <= self.now {
                    let why = self.beings[id as usize].threads.law;
                    let e = self.note(What::Released, id, None, Some(at), why, 0);
                    self.beings[id as usize].threads.law = e;
                }
            }
            Act::Mug => self.mug(id, at),
            Act::Patrol => {
                self.settle_work(id);
                self.beings[id as usize].act = Act::Idle;
                self.patrol(id);
                return;
            }
            Act::Answer(_) => {
                self.settle_work(id);
                self.beings[id as usize].act = Act::Idle;
                self.patrol(id);
                return;
            }
            _ => {}
        }
        self.settle_work(id);
        if self.beings[id as usize].trip.is_none() {
            self.beings[id as usize].act = Act::Idle;
        }
        // Now and then somebody falls ill.
        if act == Act::Sleep && self.rng.chance(0.004) {
            let e = self.note(What::FellIll, id, None, None, 0, 0);
            self.beings[id as usize].health = self.rng.range(0.3, 0.6);
            self.beings[id as usize].threads.body = e;
        }
    }

    fn fed(&mut self, id: Id, by: f32) {
        self.tally.meals += 1;
        let b = &mut self.beings[id as usize];
        b.hunger = (b.hunger - by).max(0.0);
    }

    /// Counts the hours just worked.
    pub(crate) fn settle_work(&mut self, id: Id) {
        if !self.is_person(id) {
            return;
        }
        let b = &self.beings[id as usize];
        if matches!(b.act, Act::Work | Act::Patrol | Act::Answer(_)) && b.trip.is_none() {
            let worked = self.now - b.since;
            self.beings[id as usize].since = self.now;
            self.who_mut(id).worked += worked;
        }
    }

    fn ask_for_work(&mut self, id: Id, place: PlaceId) {
        let heard = self.who_mut(id).tip.take_if(|t| *t == place).is_some();
        let now = self.now;
        let p = self.who_mut(id);
        p.asked.retain(|a| now - a.1 < 6 * DAY && a.0 != place);
        p.asked.push((place, now));
        let why = self.beings[id as usize].threads.work;
        let why = if why == 0 { self.beings[id as usize].threads.money } else { why };
        let boss = self.firm(place).and_then(|f| f.boss);
        // A word from somebody who works there is worth a lot.
        let vouch = self.jobs.iter().filter(|j| j.place == place).filter_map(|j| j.holder).map(|h| self.who(h).likes(id)).fold(0.0, f32::max);
        let liked = boss.map_or(0.0, |b| self.who(b).likes(id));
        let p = self.who(id);
        let mut no = What::RefusedFull;
        let mut got = None;
        // Nobody hires who cannot pay the first wages.
        let sound = self.firm(place).is_some_and(|f| f.hires(self.now));
        for (j, job) in self.jobs.iter().enumerate().filter(|(_, j)| sound && j.place == place && j.holder.is_none()) {
            let bar = job.trade.needs() - 0.15 * vouch - 0.1 * u32::from(heard) as f32;
            if liked < -0.3 {
                no = What::RefusedDislike;
            } else if p.record > 0 && vouch < 0.45 && (job.trade == Trade::Officer || (p.record as f32 * 0.35 + (now / DAY + id) as f32 * 0.618 % 1.0) > 0.7) {
                no = What::RefusedRecord;
            } else if p.skill[job.trade as usize] < bar {
                if no == What::RefusedFull {
                    no = What::RefusedSkill;
                }
            } else {
                got = Some(j as u32);
                break;
            }
        }
        let e = if let Some(j) = got {
            self.jobs[j as usize].holder = Some(id);
            // Nobody is blamed for the shift that was already running.
            self.jobs[j as usize].settled = now / DAY;
            let trade = self.jobs[j as usize].trade;
            let p = self.who_mut(id);
            p.job = Some(j);
            p.missed = 0;
            p.worked = 0;
            p.asked.clear();
            let f = self.firm_at(place);
            self.firms[f].boss.get_or_insert(id);
            self.note(What::Hired, id, boss.filter(|&b| b != id), Some(place), why, trade as i64)
        } else {
            let e = self.note(no, id, boss, Some(place), why, 0);
            if let Some(b) = boss.filter(|_| no == What::RefusedDislike || no == What::RefusedRecord) {
                self.warm(id, b, -0.15, e);
            }
            self.beings[id as usize].threads.money = e;
            e
        };
        self.beings[id as usize].threads.work = e;
    }

    fn ask_friend(&mut self, id: Id, friend: Id, here: PlaceId) {
        self.who_mut(id).begged = self.now;
        if self.beings[friend as usize].at != here || self.beings[friend as usize].trip.is_some() || !self.beings[friend as usize].alive {
            return;
        }
        let why = self.beings[id as usize].threads.money;
        let f = self.who(friend);
        let willing = f.nature.kind * 0.6 + f.likes(id) * 0.6 - if f.tie(id).is_some_and(|_| self.who(id).tie(friend).is_some_and(|t| t.owes > 0)) { 0.3 } else { 0.0 };
        if f.money > 14_000 && willing > 0.42 {
            let loan = self.pay(Purse::Person(friend), Purse::Person(id), if f.money > 60_000 { 8_000 } else { 4_000 });
            let e = self.note(What::Lent, friend, Some(id), Some(here), why, loan);
            self.who_mut(id).tie_mut(friend).owes += loan;
            self.warm(id, friend, 0.25, e);
            self.warm(friend, id, -0.05, e);
            self.beings[id as usize].threads.money = e;
        } else {
            let broke = f.money <= 14_000;
            let e = self.note(What::WouldNotLend, friend, Some(id), Some(here), why, i64::from(broke));
            self.warm(id, friend, if broke { -0.02 } else { -0.22 }, e);
            self.beings[id as usize].threads.money = e;
        }
    }

    // ---- the working world, settled by the hour ----

    pub(crate) fn settle_shift(&mut self, j: usize) {
        let Some(id) = self.jobs[j].holder else { return };
        let Some((start, end)) = self.jobs[j].last_shift(self.now) else { return };
        let day = start / DAY + 1;
        if self.jobs[j].settled >= day || end + HOUR < self.now && self.jobs[j].settled == 0 && end < 2 * HOUR {
            return;
        }
        self.jobs[j].settled = day;
        self.settle_work(id);
        let (trade, place, hours) = (self.jobs[j].trade, self.jobs[j].place, self.jobs[j].hours);
        let firm = self.firm_at(place);
        let town = self.land.places[place as usize].town;
        let worked = std::mem::take(&mut self.who_mut(id).worked).min(hours * HOUR + HOUR);
        let share = worked as f32 / (hours * HOUR) as f32;
        let wage = trade.wage() * i64::from(worked) / i64::from(HOUR);
        if matches!(trade, Trade::Mill | Trade::Hand) {
            // What they made is sold out of town.
            self.pay(Purse::Outside, Purse::Firm(firm as u32), i64::from(worked) * 2_350 / i64::from(HOUR));
        } else if trade == Trade::Mechanic {
            self.pay(Purse::Outside, Purse::Firm(firm as u32), i64::from(worked) * 2_700 / i64::from(HOUR));
        } else if trade == Trade::Cook {
            // People passing through eat too.
            self.pay(Purse::Outside, Purse::Firm(firm as u32), i64::from(worked) * 1_250 / i64::from(HOUR));
        }
        let paid = self.pay(Purse::Firm(firm as u32), Purse::Person(id), wage);
        // A fifth goes to the town, bills first after that.
        self.pay(Purse::Person(id), Purse::Town(town), paid / 5);
        let bill = self.who(id).bills.min(paid / 4);
        let bill = self.pay(Purse::Person(id), Purse::Town(town), bill);
        let p = self.who_mut(id);
        p.bills -= bill;
        let s = &mut p.skill[trade as usize];
        *s = (*s + 0.006 * share).min(1.0);
        if paid < wage {
            let why = self.beings[id as usize].threads.work;
            self.lose_job(id, What::LaidOff, why, 0);
            return;
        }
        if share < 0.5 {
            self.who_mut(id).missed += 1;
            let b = &self.beings[id as usize];
            let p = self.who(id);
            // Whatever kept them away is the cause.
            let why = if p.jailed_until > start {
                b.threads.law
            } else if b.health < 0.65 || b.act == Act::Heal || self.book.events[b.threads.body as usize].when + DAY > start {
                b.threads.body
            } else {
                0
            };
            let ill = b.health < 0.65 || b.act == Act::Heal;
            let e = self.note(What::MissedWork, id, None, Some(place), why, 0);
            let missed = self.who(id).missed;
            if missed > if ill { 6 } else { 2 } || (self.who(id).jailed_until > start && missed > 1) {
                self.lose_job(id, What::Fired, e, 0);
            }
        } else {
            let p = self.who_mut(id);
            p.missed = p.missed.saturating_sub(u32::from(day.is_multiple_of(5)));
        }
    }

    pub(crate) fn lose_job(&mut self, id: Id, what: What, cause: EventId, n: i64) {
        let Some(j) = self.who_mut(id).job.take() else { return };
        self.jobs[j as usize].holder = None;
        let place = self.jobs[j as usize].place;
        let f = self.firm_at(place);
        if self.firms[f].boss == Some(id) {
            self.firms[f].boss = self.jobs.iter().filter(|x| x.place == place).find_map(|x| x.holder);
        }
        let boss = self.firms[f].boss;
        let e = self.note(what, id, boss, Some(place), cause, n);
        if let Some(b) = boss {
            self.warm(id, b, -0.3, e);
        }
        self.beings[id as usize].threads.work = e;
        self.beings[id as usize].threads.money = e;
        self.who_mut(id).missed = 0;
    }

    pub(crate) fn rent_day(&mut self) {
        let people: Vec<Id> = (0..self.beings.len() as Id).filter(|&i| self.beings[i as usize].alive && self.is_person(i)).collect();
        let mut roofs = std::collections::BTreeMap::<PlaceId, Vec<Id>>::new();
        for &id in &people {
            if let Some(h) = self.who(id).home {
                roofs.entry(h).or_default().push(id);
            }
        }
        for &id in &people {
            if self.who(id).pension {
                self.pay(Purse::Outside, Purse::Person(id), 38_000);
            }
            let Some(home) = self.who(id).home else { continue };
            let town = self.beings[id as usize].town;
            let due = RENT * (1 + i64::from(self.who(id).weeks_owed));
            if self.who(id).money >= due {
                self.pay(Purse::Person(id), Purse::Town(town), due);
                self.who_mut(id).weeks_owed = 0;
                continue;
            }
            let why = self.beings[id as usize].threads.money;
            // Somebody under the same roof may pay.
            let mate = roofs[&home].iter().copied().find(|&o| o != id && self.who(o).home == Some(home) && self.who(o).money > due * 3 && self.who(o).nature.kind + self.who(o).likes(id) * 0.6 > 0.45);
            if let Some(m) = mate {
                self.pay(Purse::Person(m), Purse::Town(town), due);
                let e = self.note(What::RentCovered, m, Some(id), Some(home), why, due);
                self.who_mut(id).weeks_owed = 0;
                self.warm(id, m, 0.3, e);
                self.warm(m, id, -0.12, e);
                continue;
            }
            self.who_mut(id).weeks_owed += 1;
            if self.who(id).weeks_owed >= 2 {
                let e = self.note(What::Evicted, id, None, Some(home), why, 0);
                let p = self.who_mut(id);
                p.home = None;
                p.larder = 0;
                p.weeks_owed = 0;
                self.beings[id as usize].threads.home = e;
                self.beings[id as usize].threads.money = e;
            }
        }
        for f in 0..self.firms.len() {
            let place = self.firms[f].place;
            if self.kind(place) == PlaceKind::Mill && self.now > self.firms[f].slack_until && self.rng.chance(0.05) {
                // A customer far away has gone elsewhere. The least skilled go first.
                self.firms[f].slack_until = self.now + (14 + self.rng.below(21) as Time) * DAY;
                let boss = self.firms[f].boss;
                let mut hands: Vec<(Id, usize)> = self.jobs.iter().filter(|j| j.place == place).filter_map(|j| j.holder.filter(|&h| Some(h) != boss).map(|h| (h, j.trade as usize))).collect();
                hands.sort_by(|a, b| self.who(a.0).skill[a.1].total_cmp(&self.who(b.0).skill[b.1]).then(a.0.cmp(&b.0)));
                for &(h, _) in &hands[..hands.len() / 4] {
                    self.lose_job(h, What::LaidOff, 0, 1);
                }
            }
            if !self.firms[f].public && self.firms[f].cash < 60_000 && self.jobs.iter().all(|j| j.place != self.firms[f].place || j.holder.is_none()) {
                self.reopen(f, &people);
            }
        }
        // Good weeks go to the boss, very good ones out of town.
        for f in 0..self.firms.len() {
            let spare = self.firms[f].cash - 1_200_000;
            if spare > 0 && !self.firms[f].public {
                if let Some(b) = self.firms[f].boss {
                    self.pay(Purse::Firm(f as u32), Purse::Person(b), (spare / 4).min(60_000));
                }
                self.pay(Purse::Firm(f as u32), Purse::Outside, spare / 2);
            }
        }
    }

    /// A shop that went under waits for somebody with savings and nerve.
    fn reopen(&mut self, f: usize, people: &[Id]) {
        let place = self.firms[f].place;
        let town = self.land.places[place as usize].town;
        let Some(j) = self.jobs.iter().position(|j| j.place == place) else { return };
        let bosses: Vec<Id> = self.firms.iter().filter_map(|f| f.boss).collect();
        let buyer = people.iter().copied().filter(|&p| self.beings[p as usize].alive && self.beings[p as usize].town == town && self.who(p).money > 320_000 && !self.who(p).pension && self.who(p).jailed_until < self.now && !bosses.contains(&p) && self.who(p).nature.bold + self.who(p).nature.diligent > 0.9).max_by_key(|&p| (self.who(p).money, p));
        let Some(id) = buyer else { return };
        // Gives up the old post for the new one.
        if let Some(old) = self.who_mut(id).job.take() {
            self.jobs[old as usize].holder = None;
        }
        let paid = self.who(id).money * 4 / 5;
        self.pay(Purse::Person(id), Purse::Firm(f as u32), paid);
        self.firms[f].boss = Some(id);
        self.jobs[j].holder = Some(id);
        self.jobs[j].settled = self.now / DAY;
        let why = self.beings[id as usize].threads.work;
        let e = self.note(What::Reopened, id, None, Some(place), why, paid);
        let p = self.who_mut(id);
        p.job = Some(j as u32);
        p.worked = 0;
        p.missed = 0;
        self.beings[id as usize].threads.work = e;
        self.beings[id as usize].threads.money = e;
    }

    /// The weekly bus brings somebody hopeful when the town has room.
    pub(crate) fn newcomer(&mut self, town: u16) {
        let open = self.jobs.iter().filter(|j| j.holder.is_none() && self.land.places[j.place as usize].town == town).count();
        let looking = self.beings.iter().filter(|b| b.alive && b.town == town && matches!(b.soul, Soul::Person(i) if self.folk[i as usize].job.is_none() && !self.folk[i as usize].pension)).count();
        if open < 2 + looking / 3 {
            return;
        }
        let Some(chapel) = self.land.in_town(town, PlaceKind::Chapel).next() else { return };
        let id = self.person(town, None);
        self.who_mut(id).car = None;
        let e = self.note(What::CameToTown, id, None, Some(chapel), 0, 0);
        self.beings[id as usize].threads = Threads { money: e, work: e, body: 0, law: 0, home: e };
    }
}
