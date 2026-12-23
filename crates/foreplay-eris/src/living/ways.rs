//! Everyday ways: keeping clean, drink and cards and what they do to those
//! who cannot stop, parties, injuries that stay, and company on the road.

use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::nature::YEAR;
use crate::living::story::{EventId, What};
use crate::living::world::{Purse, World};
use serde::{Deserialize, Serialize};

/// What somebody can get hooked on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vice {
    Drink,
    Cards,
}

impl Vice {
    pub const ALL: [Self; 2] = [Self::Drink, Self::Cards];

    pub fn name(self) -> &'static str {
        match self {
            Self::Drink => "drinking",
            Self::Cards => "playing cards for money",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Craving {
    /// How much this person depends on it, 0 to 1.
    pub hooked: f32,
    /// How badly they want it now.
    pub want: f32,
    pub last: Time,
    /// Swore to stop then. 0 is never.
    pub quit: Time,
    /// What they last did about it.
    pub because: EventId,
    /// Everybody can see it by now.
    pub known: bool,
}

/// This much is more than a pastime.
pub const HOOKED: f32 = 0.5;

/// Where an injury is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Leg,
    Arm,
    Back,
    Eye,
    Face,
}

impl Part {
    pub const ALL: [Self; 5] = [Self::Leg, Self::Arm, Self::Back, Self::Eye, Self::Face];

    pub fn name(self) -> &'static str {
        match self {
            Self::Leg => "leg",
            Self::Arm => "arm",
            Self::Back => "back",
            Self::Eye => "eye",
            Self::Face => "face",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Injury {
    pub part: Part,
    /// How bad it is now, 0 to 1.
    pub bad: f32,
    /// What will be left of it.
    pub stays: f32,
    pub event: EventId,
}

/// Days until a bad injury is as good as it will get.
const MENDS: f32 = 24.0;

/// An evening at somebody's home.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Party {
    pub host: Id,
    pub place: PlaceId,
    pub at: Time,
    pub guests: Vec<Id>,
    pub came: u32,
    /// What there is to celebrate.
    pub because: EventId,
    /// Of the whole town, in the park.
    pub feast: bool,
}

const PARTY: Time = 3 * HOUR;

/// How long somebody comes along with the player.
const ALONG: Time = 5 * HOUR;

impl Person {
    /// How much an injury to this part gets in the way, 0 to 1.
    pub fn hampered(&self, part: Part) -> f32 {
        self.injuries
            .iter()
            .filter(|i| i.part == part)
            .fold(0.0, |m, i| m.max(i.bad))
    }

    /// How well this person drives with what is left of eyes and arms.
    pub fn at_the_wheel(&self) -> f32 {
        self.wheel * (1.0 - 0.5 * self.hampered(Part::Eye)) * (1.0 - 0.3 * self.hampered(Part::Arm))
    }

    pub fn craving(&self, v: Vice) -> &Craving {
        &self.cravings[v as usize]
    }

    /// The pull of a vice on the next evening. Whoever swore to stop holds out
    /// until life gets hard.
    pub(crate) fn pull_of(&self, v: Vice) -> f32 {
        let c = self.craving(v);
        let holds = c.quit > 0;
        let will = 0.4 + 0.5 * self.nature.diligent - 0.7 * self.strain.0;
        c.want * c.hooked.sqrt() - if holds { will.max(0.0) } else { 0.0 }
    }
}

impl World {
    // ---- drink and cards ----

    /// `id` just did it. Those who are low get hooked faster.
    pub(crate) fn indulged(&mut self, id: Id, v: Vice, much: f32, here: PlaceId) {
        let now = self.now;
        let low = (-self.who(id).memories.mood(now as f64)).max(0.0);
        let p = self.who_mut(id);
        let step = 0.07 * much * p.prone * p.prone * (0.5 + p.strain.0 + low);
        let c = &mut p.cravings[v as usize];
        c.hooked = (c.hooked + step * (1.0 - c.hooked)).min(1.0);
        c.want = 0.0;
        c.last = now;
        let (c, n) = (*c, v as i64);
        if c.quit > 0 {
            // Weeks of holding out, gone.
            let e = self.note(What::Relapsed, id, None, Some(here), c.because, n);
            let p = self.who_mut(id);
            p.strain.0 = (p.strain.0 + 0.08).min(1.0);
            let c = &mut p.cravings[v as usize];
            (c.quit, c.because) = (0, e);
            c.hooked = (c.hooked + 0.08).min(1.0);
        } else if c.hooked > HOOKED && !c.known {
            let why = self.strained_by(id);
            let e = self.note(What::Hooked, id, None, Some(here), why, n);
            let c = &mut self.who_mut(id).cravings[v as usize];
            (c.known, c.because) = (true, e);
        }
    }

    /// An evening of cards. The bar takes a little for the table.
    pub(crate) fn play_cards(&mut self, id: Id, here: PlaceId) {
        let hooked = self.who(id).craving(Vice::Cards).hooked;
        let had = self.who(id).money;
        // The deeper in, the higher the stakes.
        let stake = 1_000 + (had as f32 * (0.02 + 0.15 * hooked * hooked)) as i64;
        // Against somebody at the same table, or a stranger passing through.
        let table = self.land.places[here as usize].here.iter().copied();
        let across = table
            .filter(|&o| o != id && self.is_person(o))
            .filter(|&o| self.beings[o as usize].act == Act::Cards)
            .max_by_key(|&o| self.who(o).money);
        let other = across.map_or(Purse::Outside, Purse::Person);
        let me = Purse::Person(id);
        let stake = stake.min(had).min(400_000);
        self.pay(me, Purse::Firm(self.firm_at(here) as u32), stake.min(1_000));
        let won = self.rng.chance(0.46);
        let moved = if won {
            self.pay(other, me, stake)
        } else {
            self.pay(me, other, stake)
        };
        let p = self.who_mut(id);
        p.bored *= 0.3;
        p.lonely *= 0.7;
        // Winning is what hooks people.
        self.indulged(id, Vice::Cards, if won { 1.5 } else { 0.8 }, here);
        if moved > 30_000 {
            let why = self.who(id).craving(Vice::Cards).because;
            let what = if won { What::WonBig } else { What::LostBig };
            let e = self.note(what, id, across, Some(here), why, moved);
            if !won {
                self.beings[id as usize].threads.money = e;
            }
        }
    }

    /// Wants it more by the hour, and is a little freer of it by the week.
    fn cravings_hour(&mut self, id: Id, h: Time) {
        let now = self.now;
        for v in Vice::ALL {
            let p = self.who_mut(id);
            let c = &mut p.cravings[v as usize];
            if c.hooked < 0.02 {
                continue;
            }
            c.want = (c.want + (0.2 + c.hooked) / 40.0).min(1.0);
            if now > c.last + 2 * DAY {
                c.hooked -= 1.0 / (24.0 * 70.0);
            }
            let c = *c;
            if c.hooked > HOOKED && c.want > 0.9 {
                // Without it everything grates.
                p.strain.0 = (p.strain.0 + 0.0015).min(1.0);
            }
            if c.quit > 0 && c.hooked < 0.22 {
                let e = self.note(What::CameOff, id, None, None, c.because, v as i64);
                let c = &mut self.who_mut(id).cravings[v as usize];
                (c.quit, c.known, c.because) = (0, false, e);
            } else if h == 10 && c.quit == 0 && c.known && !self.is_player(id) {
                self.may_quit(id, v);
            }
        }
    }

    /// Something has to happen before somebody stops.
    fn may_quit(&mut self, id: Id, v: Vice) {
        let t = self.beings[id as usize].threads;
        let shock = [t.love, t.body, t.law, t.work, t.money]
            .into_iter()
            .filter(|&e| {
                let e = &self.book.events[e as usize];
                self.now < e.when + 6 * DAY
                    && matches!(
                        e.what,
                        What::Argued
                            | What::BrokeUp
                            | What::Crashed
                            | What::CrashedAlone
                            | What::Fired
                            | What::Arrested
                            | What::LostBig
                            | What::Expecting
                            | What::ChildBorn
                            | What::Snapped
                    )
            })
            .max();
        let Some(why) = shock else { return };
        if self.rng.chance(0.05 + 0.2 * self.who(id).nature.diligent) {
            let e = self.note(What::SworeOff, id, None, None, why, v as i64);
            let now = self.now;
            let c = &mut self.who_mut(id).cravings[v as usize];
            (c.quit, c.because) = (now.max(1), e);
        }
    }

    // ---- injuries ----

    /// A blow this hard may leave something behind.
    pub(crate) fn injure(&mut self, id: Id, by: f32, from: Option<Id>, cause: EventId) {
        if by < 0.3 || !self.is_person(id) || !self.rng.chance(by * 1.1) {
            return;
        }
        let part = Part::ALL[self.rng.below(Part::ALL.len())];
        let bad = (by * self.rng.range(1.1, 1.8)).min(1.0);
        let stays = if self.rng.chance(bad * 0.45) {
            bad * self.rng.range(0.3, 0.6)
        } else {
            0.0
        };
        let from = from.filter(|&f| f != id);
        let here = self.beings[id as usize].at;
        let e = self.note(What::Injured, id, from, Some(here), cause, part as i64);
        self.who_mut(id).injuries.push(Injury {
            part,
            bad,
            stays,
            event: e,
        });
        self.beings[id as usize].threads.body = e;
    }

    fn injuries_hour(&mut self, id: Id) {
        let mut settled = Vec::new();
        self.who_mut(id).injuries.retain_mut(|i| {
            if i.bad > i.stays {
                i.bad = (i.bad - 1.0 / (24.0 * MENDS)).max(i.stays);
                if i.bad == i.stays && i.stays > 0.0 {
                    settled.push(*i);
                }
            }
            i.bad > 0.0
        });
        for i in settled {
            self.note(What::Maimed, id, None, None, i.event, i.part as i64);
        }
    }

    // ---- parties ----

    /// The party `id` is asked to, or gives, about now.
    pub fn party_for(&self, id: Id) -> Option<&Party> {
        self.parties.iter().find(|p| {
            self.now + 70 * MINUTE > p.at
                && self.now < p.at + 2 * HOUR
                && (p.host == id
                    || p.guests.contains(&id)
                    || p.feast
                        && self.land.places[p.place as usize].town == self.beings[id as usize].town)
        })
    }

    pub(crate) fn came_to_party(&mut self, id: Id, host: Id) {
        let now = self.now;
        if let Some(p) = self
            .parties
            .iter_mut()
            .find(|p| p.host == host && p.at < now + 2 * HOUR)
            && host != id
        {
            p.came += 1;
        }
    }

    pub(crate) fn after_party(&mut self, id: Id, host: Id, here: PlaceId) {
        let drinks = self.rng.range(0.0, 0.5);
        let p = self.who_mut(id);
        p.lonely *= 0.2;
        p.bored *= 0.15;
        p.drunk = (p.drunk + drinks).min(1.0);
        p.strain.0 = (p.strain.0 - 0.04).max(0.0);
        if drinks > 0.2 {
            self.indulged(id, Vice::Drink, drinks, here);
        }
        if id != host {
            for (x, y) in [(id, host), (host, id)] {
                let t = self.who_mut(x).tie_mut(y);
                t.like = (t.like + 0.05).min(1.0);
                t.known = (t.known + 0.08).min(1.0);
                t.kept(0.4);
            }
        }
    }

    /// Whoever has a reason and enough friends asks them over.
    fn plan_parties(&mut self) {
        for host in 0..self.beings.len() as Id {
            if !self.is_person(host) || self.is_player(host) || !self.beings[host as usize].alive {
                continue;
            }
            let p = self.who(host);
            let Some(place) = p.home else { continue };
            let ready = p.money > 40_000
                && p.jailed_until < self.now
                && p.shut_in < self.now
                && p.strain.0 < 0.5
                && (p.hosted == 0 || p.hosted + 18 * DAY < self.now);
            if !ready || !self.rng.chance(0.04 * p.nature.social) {
                continue;
            }
            let guests = self.would_ask(host);
            if guests.len() < 3 {
                continue;
            }
            // The best thing that happened lately.
            let now = self.now as f64;
            let p = self.who(host);
            let because = p
                .memories
                .list
                .iter()
                .filter(|m| m.feel > 0.45 && now - m.when < 12.0 * DAY as f64)
                .max_by(|a, b| a.feel.total_cmp(&b.feel))
                .map_or(0, |m| m.event);
            self.invite(host, place, guests, because);
        }
    }

    /// Whom `host` would want at their home.
    pub(crate) fn would_ask(&self, host: Id) -> Vec<Id> {
        let p = self.who(host);
        let town = self.beings[host as usize].town;
        let mut all: Vec<&Tie> = p
            .ties
            .iter()
            .filter(|t| {
                let b = &self.beings[t.who as usize];
                t.like > 0.18 && t.known > 0.2 && b.alive && b.town == town && t.irked < 0.4
            })
            .collect();
        all.sort_by(|a, b| b.like.total_cmp(&a.like).then(a.who.cmp(&b.who)));
        all.iter().take(12).map(|t| t.who).collect()
    }

    pub(crate) fn invite(
        &mut self,
        host: Id,
        place: PlaceId,
        guests: Vec<Id>,
        because: EventId,
    ) -> EventId {
        let n = guests.len() as i64;
        let now = self.now;
        self.who_mut(host).hosted = now.max(1);
        let shop = self.land.places[place as usize].town;
        let costs = Purse::Person(host);
        match self.nearest(place, shop, PlaceKind::Grocery) {
            Some(s) => self.pay(costs, Purse::Firm(self.firm_at(s) as u32), 600 * n),
            None => self.pay(costs, Purse::Outside, 600 * n),
        };
        let e = self.note(What::Invited, host, None, Some(place), because, n);
        self.parties.push(Party {
            host,
            place,
            at: (now / DAY + 1) * DAY + 19 * HOUR + 30 * MINUTE,
            guests,
            came: 0,
            because: e,
            feast: false,
        });
        e
    }

    fn parties_over(&mut self) {
        let now = self.now;
        let over: Vec<Party> = self
            .parties
            .extract_if(.., |p| p.at + PARTY + HOUR < now)
            .collect();
        for p in over {
            if !self.beings[p.host as usize].alive {
                continue;
            }
            if p.feast {
                let (n, season) = (i64::from(p.came), (p.at / DAY % YEAR / (YEAR / 4)) as i64);
                self.note(What::Feast, p.host, None, Some(p.place), 0, n * 4 + season);
                continue;
            }
            if p.came == 0 {
                self.note(What::NobodyCame, p.host, None, Some(p.place), p.because, 0);
                continue;
            }
            let n = i64::from(p.came);
            let e = self.note(What::Partied, p.host, None, Some(p.place), p.because, n);
            self.after_the_guests(p.place, p.host, p.came, e);
            // Whoever thought they were a friend hears about it.
            let hurt: Vec<Id> = (0..self.beings.len() as Id)
                .filter(|&o| {
                    o != p.host
                        && self.is_person(o)
                        && self.beings[o as usize].alive
                        && !p.guests.contains(&o)
                        && self
                            .who(o)
                            .tie(p.host)
                            .is_some_and(|t| t.friends && t.like > 0.3)
                })
                .take(2)
                .collect();
            for o in hurt {
                let e = self.note(What::LeftOut, o, Some(p.host), None, e, 0);
                self.warm(o, p.host, -0.15, e);
            }
        }
    }

    // ---- company for the player ----

    /// Asks somebody to come along for a few hours.
    pub(crate) fn ask_along(&mut self, id: Id, o: Id, here: PlaceId) {
        let q = self.who(o);
        let free = q.job.is_none_or(|j| {
            let (from, to) = self.jobs[j as usize].shift(self.now);
            from > self.now + 3 * HOUR || to < self.now
        });
        let b = &self.beings[o as usize];
        let yes = free
            && q.likes(id) > 0.2
            && self.trust(o, id) > 0.3
            && b.tired < 0.75
            && b.health > 0.5
            && q.shut_in < self.now;
        let why = q.tie(id).map_or(0, |t| t.because);
        if !yes {
            self.note(What::NoCompany, o, Some(id), Some(here), why, 0);
            return;
        }
        self.note(What::CameAlong, o, Some(id), Some(here), why, 0);
        self.along = Some((o, self.now + ALONG));
        self.brings_along(here);
    }

    /// Whoever is with the player goes where the player goes.
    pub(crate) fn brings_along(&mut self, place: PlaceId) {
        let (Some(id), Some((o, until))) = (self.player, self.along) else {
            return;
        };
        if self.with_player() != Some(o) && self.beings[o as usize].at != place {
            // Lost on the way.
            let near = self.beings[o as usize].at == self.beings[id as usize].at;
            if !near {
                return;
            }
        }
        self.interrupt(
            o,
            Plan {
                act: Act::Along(id),
                place,
                lasts: until.saturating_sub(self.now).max(MINUTE),
                why: Vec::new(),
            },
        );
    }

    /// Who is out with the player now.
    pub fn with_player(&self) -> Option<Id> {
        let id = self.player?;
        let (o, until) = self.along?;
        let b = &self.beings[o as usize];
        let act = b.trip.as_ref().map_or(b.act, |t| t.plan.act);
        (b.alive && self.now < until && act == Act::Along(id)).then_some(o)
    }

    pub(crate) fn part_ways(&mut self) {
        let (Some(id), Some((o, _))) = (self.player, self.along.take()) else {
            return;
        };
        if !self.beings[o as usize].alive {
            return;
        }
        for (x, y) in [(id, o), (o, id)] {
            let p = self.who_mut(x);
            p.lonely *= 0.3;
            p.bored *= 0.5;
            let t = p.tie_mut(y);
            t.like = (t.like + 0.06).min(1.0);
            t.known = (t.known + 0.12).min(1.0);
            t.kept(0.5);
        }
        if self.beings[o as usize].trip.is_none() && self.beings[o as usize].act == Act::Along(id) {
            self.alarm(o, self.now);
        }
    }

    // ---- by the hour ----

    pub(crate) fn ways_hour(&mut self, h: Time) {
        for id in 0..self.beings.len() as Id {
            if self.is_person(id) && self.beings[id as usize].alive {
                self.cravings_hour(id, h);
                self.injuries_hour(id);
            }
        }
        if self.along.is_some() && self.with_player().is_none() {
            self.part_ways();
        }
        if h == 11 {
            self.plan_parties();
        }
        self.parties_over();
    }
}
