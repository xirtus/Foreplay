//! Love and family. Nobody is written for anybody: two adults who happen to
//! meet may find that each has what the other looks for, and what comes of it
//! hangs on who they are, what they need and how they treat each other.
//!
//! Children live at home and are never out in the world alone: they are not
//! [beings](Being), so nothing in the town can happen to them. When they are
//! eighteen they become people like all others.

use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::minds::can_glance;
use crate::living::nature::YEAR;
use crate::living::player::Wish;
use crate::living::rng::Rng;
use crate::living::story::{EventId, What};
use crate::living::ways::Vice;
use crate::living::world::{Purse, World};
use serde::{Deserialize, Serialize};

/// Two who said a time and a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Date {
    pub with: Id,
    pub place: PlaceId,
    pub at: Time,
    pub came: bool,
}

/// What somebody looks for in others, what others find, and whom they love.
#[derive(Clone, Copy, Debug, Default)]
pub struct Heart {
    /// How much this person wants to be with somebody. Some hardly do.
    pub yearns: f32,
    /// What there is about them, and what they look for in somebody.
    pub charm: [f32; 3],
    pub taste: [f32; 3],
    /// How soon this person fears to lose the one they love.
    pub jealous: f32,
    pub sulked: Time,
    /// What it was about the last time.
    pub over: EventId,
    pub partner: Option<Id>,
    /// How close the two are, 0 to 1.
    pub bond: f32,
    pub since: Time,
    pub married: bool,
    /// Moved in with the other, and would be the one to go.
    pub guest: bool,
    pub kissed: bool,
    /// They have had words and not made up yet.
    pub cross: bool,
    pub date: Option<Date>,
    /// When a child is due. 0 is never.
    pub due: Time,
}

/// A child at home.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Kid {
    pub name: String,
    pub parents: [Id; 2],
    /// Who looks after the child. The town does when there is nobody.
    pub with: Option<Id>,
    /// Turns eighteen then.
    pub grown: Time,
    pub gone: bool,
}

impl Kid {
    pub fn age(&self, now: Time) -> u32 {
        18u32.saturating_sub(self.grown.saturating_sub(now).div_ceil(YEAR * DAY))
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Funeral {
    pub who: Id,
    pub place: PlaceId,
    pub at: Time,
    pub because: EventId,
    pub came: u32,
}

/// How two people are close at this moment, for a game to show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Close {
    HoldHands,
    Dance,
    Kiss,
    Cuddle,
    /// Asleep next to each other.
    Asleep,
    Argue,
    /// Side by side at a funeral.
    Comfort,
}

/// Days before somebody can fall for the same person again. A second time
/// takes three times as long, and so on.
const OVER_IT: Time = 14;

/// Days from hoping for a child to its birth: three quarters of a year.
const CARRIED: Time = YEAR * 3 / 4;

impl Heart {
    pub(crate) fn grown(seed: u64) -> Self {
        let mut r = Rng::new(seed);
        let mut three = || [r.unit(), r.unit(), r.unit()];
        let (charm, taste) = (three(), three());
        Self {
            yearns: (r.bell() * 1.6).min(1.0),
            charm,
            taste,
            jealous: r.bell(),
            ..Self::default()
        }
    }
}

impl Tie {
    /// It came to nothing, and that takes a while.
    fn hurt(&mut self, now: Time) {
        self.spark *= 0.3;
        self.still = now + OVER_IT * Time::from(3u8).pow(u32::from(self.hurts.min(4))) * DAY;
        self.hurts = self.hurts.saturating_add(1);
    }
}

impl World {
    /// How well `b` is what `a` looks for, 0 to 1. The other way round is
    /// another matter.
    pub fn chemistry(&self, a: Id, b: Id) -> f32 {
        let (p, q) = (self.who(a), self.who(b));
        let off: f32 = (0..3)
            .map(|i| (p.heart.taste[i] - q.heart.charm[i]).abs())
            .sum();
        let alike = 1.0
            - ((p.nature.social - q.nature.social).abs()
                + (p.nature.honest - q.nature.honest).abs()
                + (p.nature.diligent - q.nature.diligent).abs());
        (1.05 - off * 0.62 + alike * 0.25 + (q.nature.kind - 0.5) * 0.3 - 0.2).clamp(0.0, 1.0)
    }

    /// Family, by blood.
    pub fn kin(&self, a: Id, b: Id) -> bool {
        let (pa, pb) = (self.who(a).parents, self.who(b).parents);
        let has = |p: Option<[Id; 2]>, x: Id| p.is_some_and(|p| p.contains(&x));
        has(pa, b) || has(pb, a) || pa.is_some_and(|p| p.iter().any(|&x| has(pb, x)))
    }

    /// Both grown up, not family, and of an age.
    pub(crate) fn may_love(&self, a: Id, b: Id) -> bool {
        let (x, y) = (self.who(a).age, self.who(b).age);
        x.min(y) >= 18 && x.min(y) >= x.max(y) / 2 + 7 && !self.kin(a, b)
    }

    pub fn partner(&self, id: Id) -> Option<Id> {
        self.who(id).heart.partner
    }

    pub(crate) fn live_together(&self, a: Id, b: Id) -> bool {
        self.who(a).home.is_some() && self.who(a).home == self.who(b).home
    }

    fn love_event(&mut self, what: What, a: Id, b: Id, here: PlaceId, why: EventId, n: i64) {
        let e = self.note(what, a, Some(b), Some(here), why, n);
        for (x, y) in [(a, b), (b, a)] {
            self.beings[x as usize].threads.love = e;
            self.who_mut(x).tie_mut(y).because = e;
        }
    }

    /// Two people have just met, by chance or not. Something may begin.
    pub(crate) fn court(&mut self, a: Id, b: Id, here: PlaceId) -> bool {
        if self.partner(a) == Some(b) || !self.may_love(a, b) {
            return false;
        }
        let now = self.now;
        let mut changed = false;
        let mut sparks = [0.0f32; 2];
        for (slot, (x, y)) in [(a, b), (b, a)].into_iter().enumerate() {
            // What the player feels is nobody else's to say.
            if self.is_player(x) {
                continue;
            }
            let p = self.who(x);
            let ti = p.tie_idx(y);
            if let Some(i) = ti
                && p.ties[i].still > now
            {
                sparks[slot] = p.ties[i].spark;
                continue;
            }
            let like = ti.map_or(0.0, |i| p.ties[i].like);
            let pull = if like < -0.1 {
                0.0
            } else {
                let true_to = if p.heart.partner.is_some() {
                    p.heart.bond * (0.6 + 0.4 * p.nature.honest)
                } else {
                    0.0
                };
                let taken = self.who(y).heart.partner.is_some();
                // A heart that is full has little room for another.
                let full = if p.has_spark {
                    p.ties
                        .iter()
                        .filter(|t| t.who != y)
                        .fold(0.0, |m: f32, t| m.max(t.spark))
                } else {
                    0.0
                };
                let pull = (self.chemistry(x, y) * (0.45 + 0.55 * p.heart.yearns) + like * 0.35)
                    * (1.0 - true_to)
                    * (1.0 - 0.45 * full)
                    * if taken { 0.75 } else { 1.0 };
                // Not quite over the last one yet.
                if p.heart.partner.is_none() && now < p.heart.since + 8 * DAY {
                    pull - 0.15 * f32::from(u8::from(p.heart.since > 0))
                } else {
                    pull
                }
            };
            let idx = ti.unwrap_or_else(|| self.who_mut(x).tie_mut_idx(y));
            let pm = self.who_mut(x);
            let t = &mut pm.ties[idx];
            t.still = now + 10 * HOUR;
            let was = t.spark;
            t.spark = if like < -0.1 || pull < 0.5 {
                was * 0.8
            } else {
                was + (pull.min(1.0) - was) * 0.22
            };
            let (spark, because) = (t.spark, t.because);
            if spark > 0.0 {
                pm.has_spark = true;
            }
            pm.update_tie_least(idx);
            sparks[slot] = spark;
            if was < 0.45 && spark >= 0.45 {
                let e = self.note(What::FellInLove, x, Some(y), Some(here), because, 0);
                self.beings[x as usize].threads.love = e;
                self.who_mut(x).tie_mut(y).because = e;
                changed = true;
            }
            // Not everybody keeps it to themselves, whoever is at home.
            let p = self.who(x);
            if p.heart.partner.is_some() && like > -0.1 {
                let holds = p.heart.bond * p.nature.honest;
                let drawn = self.chemistry(x, y).max(spark * 2.0) - 0.45;
                if self
                    .rng
                    .chance(0.12 * drawn * (1.0 - holds) * (0.4 + 0.6 * self.who(x).nature.bold))
                {
                    let why = self.who(x).tie(y).map_or(0, |t| t.because);
                    self.note(What::Flirted, x, Some(y), Some(here), why, 0);
                    changed = true;
                }
            }
        }
        // Whoever dares speaks up.
        for (slot, (x, y)) in [(a, b), (b, a)].into_iter().enumerate() {
            let p = self.who(x);
            let spark = if changed {
                p.tie(y).map_or(0.0, |t| t.spark)
            } else {
                sparks[slot]
            };
            let dares = 0.1 + 0.55 * p.nature.bold;
            if spark < 0.45 || p.heart.partner.is_some() && p.heart.bond > 0.35 {
                continue;
            }
            if self.rng.chance(dares) {
                self.ask_out(x, y, here);
                return true;
            }
        }
        changed
    }

    /// `x` asks `y`, who says yes or no.
    pub(crate) fn ask_out(&mut self, x: Id, y: Id, here: PlaceId) {
        if self.is_player(y) {
            if self.partner(y).is_none() {
                self.ask_player(x, Wish::GoOut);
            }
            return;
        }
        let q = self.who(y);
        let back = q.tie(x).map_or(0.0, |t| t.spark);
        let why = self.who(x).tie(y).map_or(0, |t| t.because);
        let free = q.heart.partner.is_none() || q.heart.bond < 0.3 && q.nature.honest < 0.6;
        // Not in love yet, but why not find out.
        let curious = self.chemistry(y, x) * (0.4 + 0.6 * q.heart.yearns) > 0.3
            && q.likes(x) > 0.0
            && self.who(x).grime < 0.9
            && q.tie(x).is_none_or(|t| t.hurts < 2 && t.irked < 0.4);
        if (back > 0.28 || curious) && free {
            self.go_out(x, y, here, why);
        } else {
            self.turned_down(x, y, here);
        }
    }

    pub(crate) fn turned_down(&mut self, x: Id, by: Id, here: PlaceId) {
        let why = self.who(x).tie(by).map_or(0, |t| t.because);
        let e = self.note(What::TurnedDown, by, Some(x), Some(here), why, 0);
        self.beings[x as usize].threads.love = e;
        let now = self.now;
        let t = self.who_mut(x).tie_mut(by);
        t.hurt(now);
        t.because = e;
        let again = f32::from(t.hurts.saturating_sub(1).min(3));
        self.pestered(by, x, 0.12 + 0.2 * again, e);
    }

    /// They are a couple now.
    pub(crate) fn go_out(&mut self, x: Id, y: Id, here: PlaceId, why: EventId) {
        for z in [x, y] {
            if let Some(old) = self.partner(z) {
                self.part(z, old, here, 5, why);
            }
        }
        let now = self.now;
        for (z, o) in [(x, y), (y, x)] {
            let h = &mut self.who_mut(z).heart;
            (h.partner, h.bond, h.since) = (Some(o), 0.34, now);
            (h.married, h.guest, h.kissed, h.cross) = (false, false, false, false);
        }
        self.love_event(What::Dating, x, y, here, why, 0);
        self.say_when(x, y);
    }

    /// They agree on a time and a place where both are free, if there is one.
    pub(crate) fn say_when(&mut self, a: Id, b: Id) {
        let town = self.beings[a as usize].town;
        let Some((at, h)) = self.both_free(a, b) else {
            return;
        };
        let kind = match h {
            19 if self.who(a).money.min(self.who(b).money) > 6_000 => PlaceKind::Bar,
            19 => return,
            _ => PlaceKind::Park,
        };
        let rich = self.who(a).money.min(self.who(b).money) > 40_000;
        let kind = if h == 19 && rich && self.rng.chance(0.2) {
            PlaceKind::Hotel
        } else {
            kind
        };
        let near = self.beings[a as usize].at;
        let Some(place) = self.nearest(near, town, kind) else {
            return;
        };
        for (x, with) in [(a, b), (b, a)] {
            self.who_mut(x).heart.date = Some(Date {
                with,
                place,
                at,
                came: false,
            });
        }
    }

    /// The next time in a few days that suits both, and its hour.
    pub(crate) fn both_free(&self, a: Id, b: Id) -> Option<(Time, Time)> {
        if self.beings[a as usize].town != self.beings[b as usize].town {
            return None;
        }
        let today = self.now / DAY;
        let free = |id: Id, at: Time| {
            let p = self.who(id);
            p.jailed_until < at
                && p.job.is_none_or(|j| {
                    let (from, to) = self.jobs[j as usize].shift(at.saturating_sub(HOUR));
                    from > at + 10 * HOUR || to < at.saturating_sub(HOUR)
                })
        };
        [
            (0, 19),
            (1, 19),
            (1, 15),
            (2, 19),
            (2, 15),
            (3, 19),
            (3, 11),
        ]
        .into_iter()
        .map(|(d, h)| ((today + d) * DAY + h * HOUR, h))
        .find(|&(at, _)| at > self.now + 3 * HOUR && free(a, at) && free(b, at))
    }

    /// Turned up for it.
    pub(crate) fn came_to_date(&mut self, id: Id) {
        if let Some(d) = &mut self.who_mut(id).heart.date {
            d.came = true;
        }
    }

    /// The evening is over, or nobody else came.
    pub(crate) fn after_date(&mut self, id: Id, with: Id, here: PlaceId) {
        let Some(d) = self.who_mut(id).heart.date.take_if(|d| d.with == with) else {
            return;
        };
        let theirs = self.who_mut(with).heart.date.take_if(|o| o.with == id);
        if self.partner(id) != Some(with) {
            return;
        }
        self.who_mut(id).bored *= 0.4;
        if theirs.is_some_and(|t| t.came) {
            let costs = match self.kind(here) {
                PlaceKind::Bar => 1_800,
                PlaceKind::Hotel => 6_000,
                _ => 0,
            };
            if d.place == here && costs > 0 {
                for x in [id, with] {
                    let f = self.firm_at(here) as u32;
                    self.pay(Purse::Person(x), Purse::Firm(f), costs);
                }
            }
            for (x, y) in [(id, with), (with, id)] {
                self.who_mut(x).tie_mut(y).kept(0.6);
            }
            self.together(id, with, here);
        } else {
            // What kept them.
            let (n, why) = self.kept_away(with);
            let why = if why == 0 {
                self.beings[id as usize].threads.love
            } else {
                why
            };
            self.closer(id, with, if n == 0 || n == 3 { -0.14 } else { -0.04 });
            self.love_event(What::StoodUp, id, with, here, why, n);
            let e = self.beings[id as usize].threads.love;
            let much = if n == 0 || n == 3 { 0.6 } else { 0.15 };
            self.who_mut(id).tie_mut(with).failed(much, e);
        }
    }

    pub(crate) fn closer(&mut self, a: Id, b: Id, by: f32) {
        for x in [a, b] {
            let h = &mut self.who_mut(x).heart;
            h.bond = (h.bond + by).clamp(0.0, 1.0);
        }
    }

    /// What stands between the two: how much, and what (see `Argued`).
    fn trouble(&self, a: Id, b: Id) -> (f32, i64, EventId) {
        let (p, q) = (self.who(a), self.who(b));
        let mut worst = ((p.nature.hot + q.nature.hot) * 0.14, 4, 0);
        let mut weigh = |much: f32, n: i64, why: EventId| {
            if much > worst.0 {
                worst = (much, n, why);
            }
        };
        for (x, id, other) in [(p, a, b), (q, b, a)] {
            let t = &self.beings[id as usize].threads;
            if x.weeks_owed > 0 {
                weigh(0.4, 1, t.money);
            }
            weigh((x.poor() - 0.3) * 0.45, 1, t.money);
            // Sat there alone the other day.
            let last = &self.book.events[t.love as usize];
            if last.what == What::StoodUp && last.who == id && self.now - last.when < 5 * DAY {
                weigh(0.45, 7, t.love);
            }
            if last.what == What::Jealous && self.now - last.when < 8 * DAY {
                weigh(0.35 + 0.3 * x.heart.jealous, 5, t.love);
            }
            weigh((0.3 - x.tie(other).map_or(1.0, |t| t.trust)) * 2.0, 10, 0);
            weigh(x.drunk * 0.6, 2, t.body);
            for (v, n) in [(Vice::Drink, 2), (Vice::Cards, 12)] {
                let c = x.craving(v);
                if c.known && c.quit == 0 {
                    weigh(0.2 + 0.4 * c.hooked, n, c.because);
                }
            }
            if x.record > 0 && t.law != 0 {
                let e = &self.book.events[t.law as usize];
                if self.now - e.when < 12 * DAY {
                    weigh(0.4, 6, t.law);
                }
            }
            let eye = x
                .ties
                .iter()
                .filter(|t| t.who != other && t.spark > 0.5)
                .max_by(|a, b| a.spark.total_cmp(&b.spark));
            if let Some(t) = eye {
                weigh(0.2 + t.spark * 0.35, 5, t.because);
            }
        }
        if self.live_together(a, b) {
            weigh((p.nature.diligent - q.nature.diligent).abs() * 0.5, 8, 0);
        }
        let apart = self.now.saturating_sub(p.tie(b).map_or(0, |t| t.met));
        if apart > 6 * DAY {
            weigh(0.3, 3, 0);
        }
        worst
    }

    /// Time for each other, and what comes of it.
    pub(crate) fn together(&mut self, a: Id, b: Id, here: PlaceId) {
        let suit = (self.chemistry(a, b) + self.chemistry(b, a)) * 0.5;
        let (much, about, why) = self.trouble(a, b);
        let mut love = self.beings[a as usize].threads.love;
        for (x, y) in [(a, b), (b, a)] {
            let now = self.now;
            let p = self.who_mut(x);
            p.lonely *= 0.2;
            let t = p.tie_mut(y);
            t.met = now;
            t.known = (t.known + 0.08).min(1.0);
            t.like = (t.like + 0.05).min(1.0);
            t.spark = (t.spark + 0.05).min(1.0);
            p.has_spark = true;
        }
        let cross = self.who(a).heart.cross;
        if self
            .rng
            .chance((much - 0.05) * if cross { 0.6 } else { 0.8 })
        {
            let hot = self.who(a).nature.hot.max(self.who(b).nature.hot);
            self.closer(a, b, -0.07 - 0.14 * hot);
            for (x, y) in [(a, b), (b, a)] {
                self.who_mut(x).heart.cross = true;
                self.who_mut(x).tie_mut(y).like -= 0.12;
            }
            let why = if why == 0 || why > self.book.events.len() as EventId {
                love
            } else {
                why
            };
            self.love_event(What::Argued, a, b, here, why, about);
            if self.who(a).heart.bond < 0.2 {
                let why = self.beings[a as usize].threads.love;
                let (goes, stays) = if self.who(a).heart.guest {
                    (a, b)
                } else {
                    (b, a)
                };
                self.part(goes, stays, here, about, why);
            }
            return;
        }
        if cross {
            let kind = (self.who(a).nature.kind + self.who(b).nature.kind) * 0.5;
            if !self.rng.chance(0.25 + kind * 0.6) {
                return;
            }
            for x in [a, b] {
                self.who_mut(x).heart.cross = false;
            }
            self.love_event(What::MadeUp, a, b, here, love, 0);
            love = self.beings[a as usize].threads.love;
        }
        self.closer(a, b, 0.015 + 0.075 * suit);
        let h = self.who(a).heart;
        let days = (self.now - h.since) / DAY;
        if !h.kissed {
            for x in [a, b] {
                self.who_mut(x).heart.kissed = true;
            }
            self.love_event(What::FirstKiss, a, b, here, love, 0);
        } else if h.bond > 0.56 && days >= 6 && !self.live_together(a, b) {
            self.agree(a, b, Wish::MoveIn, here);
        } else if h.bond > 0.74
            && days >= 20
            && !h.married
            && self.who(a).money.min(self.who(b).money) > 40_000
        {
            self.agree(a, b, Wish::Marry, here);
        } else if h.bond > 0.68
            && h.due == 0
            && self.live_together(a, b)
            && self.may_have_child(a, b)
        {
            let have = self.children(a, b);
            if self.rng.chance(0.05 / (1 + have) as f32) {
                self.agree(a, b, Wish::Child, here);
            }
        }
    }

    /// Both have come to want it. The player is asked first.
    fn agree(&mut self, a: Id, b: Id, wish: Wish, here: PlaceId) {
        if self.is_player(a) {
            self.ask_player(b, wish);
        } else if self.is_player(b) {
            self.ask_player(a, wish);
        } else {
            self.grant(a, b, wish, here);
        }
    }

    fn children(&self, a: Id, b: Id) -> usize {
        self.kids
            .iter()
            .filter(|k| !k.gone && k.with.is_some_and(|w| w == a || w == b))
            .count()
    }

    pub(crate) fn may_have_child(&self, a: Id, b: Id) -> bool {
        self.who(a).age.max(self.who(b).age) < 46
            && self.who(a).money + self.who(b).money > 60_000
            && self.children(a, b) < 3
    }

    pub(crate) fn expect_child(&mut self, a: Id, b: Id, here: PlaceId, why: EventId) {
        let due = self.now + CARRIED * DAY;
        for x in [a, b] {
            self.who_mut(x).heart.due = due;
        }
        self.love_event(What::Expecting, a, b, here, why, 0);
    }

    pub(crate) fn marry(&mut self, a: Id, b: Id, here: PlaceId, why: EventId) {
        let town = self.beings[a as usize].town;
        for x in [a, b] {
            self.pay(Purse::Person(x), Purse::Town(town), 15_000);
            self.who_mut(x).heart.married = true;
        }
        let chapel = self.land.in_town(town, PlaceKind::Chapel).next();
        self.love_event(What::Married, a, b, chapel.unwrap_or(here), why, 0);
    }

    pub(crate) fn move_in(&mut self, a: Id, b: Id, why: EventId) {
        // Into the home with room, or the one there is.
        let room = |x: Id| {
            self.who(x)
                .home
                .map(|h| (self.lives(h), h))
                .filter(|r| r.0 < 4)
        };
        let (host, guest) = match (room(a), room(b)) {
            (Some(x), Some(y)) if y.0 < x.0 => (b, a),
            (Some(_), _) => (a, b),
            (None, Some(_)) => (b, a),
            _ => return,
        };
        let home = self.who(host).home;
        let p = self.who_mut(guest);
        p.home = home;
        p.weeks_owed = 0;
        p.heart.guest = true;
        let kids: Vec<Id> = vec![guest];
        for k in &mut self.kids {
            if k.with.is_some_and(|w| kids.contains(&w)) && !k.gone {
                k.with = Some(host);
            }
        }
        self.love_event(What::MovedIn, guest, host, home.unwrap_or(0), why, 0);
        self.beings[guest as usize].threads.home = self.beings[guest as usize].threads.love;
    }

    /// It is over. `goes` moves out if they lived together.
    pub(crate) fn part(&mut self, goes: Id, stays: Id, here: PlaceId, about: i64, why: EventId) {
        let shared = self.live_together(goes, stays) && self.who(goes).heart.guest;
        let now = self.now;
        for x in [goes, stays] {
            let h = &mut self.who_mut(x).heart;
            (h.partner, h.bond, h.date) = (None, 0.0, None);
            (h.married, h.guest, h.cross, h.kissed) = (false, false, false, false);
            h.since = now;
        }
        for (x, y) in [(goes, stays), (stays, goes)] {
            let t = self.who_mut(x).tie_mut(y);
            t.hurt(now);
            t.like = (t.like - 0.35).max(-1.0);
            t.friends = false;
            self.who_mut(x).lonely = 0.9;
        }
        let n = about + if shared { 100 } else { 0 };
        self.love_event(What::BrokeUp, goes, stays, here, why, n);
        if shared {
            let e = self.beings[goes as usize].threads.love;
            self.who_mut(goes).home = None;
            self.beings[goes as usize].threads.home = e;
            for k in &mut self.kids {
                if k.with == Some(goes) && !k.gone {
                    k.with = Some(stays);
                }
            }
        }
    }

    // ---- by the hour ----

    pub(crate) fn love_hour(&mut self, h: Time, today: Time) {
        self.time_to_go();
        match h {
            5 => {
                self.birthdays(today);
                self.college_day();
            }
            6 => self.births(),
            9 => {
                for (a, b) in self.couples() {
                    let often = if self.live_together(a, b) { 0.14 } else { 0.55 };
                    if self.who(a).heart.date.is_none() && self.rng.chance(often) {
                        self.say_when(a, b);
                    }
                }
                if today.is_multiple_of(7) {
                    for k in 0..self.kids.len() {
                        if let Some(p) = self.kids[k].with.filter(|_| !self.kids[k].gone) {
                            self.pay(Purse::Person(p), Purse::Outside, 4_000);
                        }
                    }
                }
            }
            16 => {
                let now = self.now;
                let held: Vec<Funeral> = self
                    .funerals
                    .extract_if(.., |f| f.at + HOUR <= now)
                    .collect();
                for f in held {
                    let n = i64::from(f.came);
                    self.note(What::Buried, f.who, None, Some(f.place), f.because, n);
                }
            }
            21 => {
                for (a, b) in self.couples() {
                    let Some(home) = self.who(a).home else {
                        continue;
                    };
                    let in_ = |x: Id| {
                        let b = &self.beings[x as usize];
                        b.at == home && b.trip.is_none()
                    };
                    if self.live_together(a, b) && in_(a) && in_(b) {
                        self.together(a, b, home);
                    }
                }
            }
            23 => {
                let now = self.now;
                for p in &mut self.folk {
                    p.heart.date.take_if(|d| d.at + 4 * HOUR < now);
                }
            }
            _ => {}
        }
    }

    /// Whoever has somewhere to be looks up from what they do.
    fn time_to_go(&mut self) {
        let now = self.now;
        let near = |at: Time| at > now && at <= now + HOUR;
        let near_funerals: Vec<usize> = self
            .funerals
            .iter()
            .enumerate()
            .filter(|(_, f)| near(f.at))
            .map(|(i, _)| i)
            .collect();
        let mut near_party_guests: Vec<Id> = Vec::new();
        let mut near_feast_towns: Vec<u16> = Vec::new();
        for p in &self.parties {
            if !near(p.at) {
                continue;
            }
            if p.feast {
                near_feast_towns.push(self.land.places[p.place as usize].town);
            } else {
                near_party_guests.push(p.host);
                near_party_guests.extend_from_slice(&p.guests);
            }
        }
        near_party_guests.sort_unstable();
        near_party_guests.dedup();
        let has_parties = !near_feast_towns.is_empty() || !near_party_guests.is_empty();
        let mut wake = Vec::new();
        for &id in &self.people {
            let b = &self.beings[id as usize];
            if !b.alive || b.trip.is_some() {
                continue;
            }
            let can = can_glance(b.act) || b.act == Act::Sleep && b.tired < 0.8;
            if !can {
                continue;
            }
            let p = self.who(id);
            let date = p.heart.date.is_some_and(|d| near(d.at));
            let last = !near_funerals.is_empty()
                && near_funerals.iter().any(|&fi| {
                    let f = &self.funerals[fi];
                    self.beings[f.who as usize].town == b.town
                        && (p.likes(f.who) > 0.3 || p.parents.is_some_and(|pa| pa.contains(&f.who)))
                });
            let met = !p.vows.is_empty() && self.expected(id).is_some_and(|(v, _)| near(v.by));
            let party = has_parties
                && (near_feast_towns.contains(&b.town)
                    || (!near_party_guests.is_empty()
                        && near_party_guests.binary_search(&id).is_ok()));
            let circle = !p.circles.is_empty() && self.gathering(id).is_some_and(|g| near(g.2));
            if date || last || met || party || circle {
                wake.push(id);
            }
        }
        for id in wake {
            self.alarm(id, now);
        }
    }

    /// Every couple once.
    pub fn couples(&self) -> Vec<(Id, Id)> {
        self.people
            .iter()
            .copied()
            .filter(|&i| self.beings[i as usize].alive)
            .filter_map(|i| self.partner(i).filter(|&o| i < o).map(|o| (i, o)))
            .collect()
    }

    fn birthdays(&mut self, today: Time) {
        let people = self.people.clone();
        for id in people {
            if !self.beings[id as usize].alive {
                continue;
            }
            if today == 0 || !(today + id * 7).is_multiple_of(YEAR) {
                continue;
            }
            self.who_mut(id).age += 1;
            let age = self.who(id).age;
            if age > 64 && !self.who(id).pension {
                self.who_mut(id).pension = true;
                if let Some(j) = self.who_mut(id).job.take() {
                    self.jobs[j as usize].holder = None;
                }
            }
            if age > 72 && self.rng.chance((age - 72) as f32 * 0.03) {
                self.die(id, None, 0);
            }
        }
        for k in 0..self.kids.len() {
            if !self.kids[k].gone && self.kids[k].grown <= self.now {
                self.grow_up(k);
            }
        }
    }

    fn births(&mut self) {
        for i in 0..self.people.len() {
            let id = self.people[i];
            if !self.beings[id as usize].alive {
                continue;
            }
            let due = self.who(id).heart.due;
            if due == 0 || due > self.now {
                continue;
            }
            // The other parent, who may be gone by now.
            let why = self.beings[id as usize].threads.love;
            let other = self
                .people
                .iter()
                .copied()
                .find(|&o| o != id && self.who(o).heart.due == due)
                .unwrap_or(id);
            for x in [id, other] {
                self.who_mut(x).heart.due = 0;
            }
            let k = self.child([id, other], self.now + 18 * YEAR * DAY);
            let home = self.who(id).home.unwrap_or(self.beings[id as usize].at);
            if other == id {
                let e = self.note(What::ChildBorn, id, None, Some(home), why, k as i64);
                self.beings[id as usize].threads.love = e;
            } else {
                self.love_event(What::ChildBorn, id, other, home, why, k as i64);
            }
        }
    }

    pub(crate) fn child(&mut self, parents: [Id; 2], grown: Time) -> usize {
        let last = self.beings[parents[0] as usize].name.clone();
        let last = last.rsplit(' ').next().unwrap_or_default();
        let mut r = Rng::new(self.kids.len() as u64 * 977 + u64::from(parents[0]));
        let name = format!("{} {last}", self.first_name(&mut r));
        self.kids.push(Kid {
            name,
            parents,
            with: Some(parents[0]),
            grown,
            gone: false,
        });
        self.kids.len() - 1
    }

    fn grow_up(&mut self, k: usize) {
        self.kids[k].gone = true;
        let kid = self.kids[k].clone();
        let raised = kid.with.unwrap_or(kid.parents[0]);
        let town = self.beings[raised as usize].town;
        let home = kid.with.and_then(|w| self.who(w).home);
        let id = self.person(town, home);
        let had = self.who(id).money;
        self.pay(Purse::Person(id), Purse::Outside, had);
        self.beings[id as usize].name = kid.name;
        let (x, y) = (
            self.who(kid.parents[0]).nature,
            self.who(kid.parents[1]).nature,
        );
        let of = |i: usize| self.who(kid.parents[i]).values.0;
        let raised_with: Vec<(f32, f32)> = of(0).into_iter().zip(of(1)).collect();
        let mut r = Rng::new(k as u64 * 31 + 5);
        // Something of each, and something of their own.
        let mut mix = |a: f32, b: f32| {
            ((if r.chance(0.5) { a } else { b }) * 0.7 + r.bell() * 0.3).clamp(0.0, 1.0)
        };
        let p = self.who_mut(id);
        p.nature = Nature5 {
            diligent: mix(x.diligent, y.diligent),
            hot: mix(x.hot, y.hot),
            kind: mix(x.kind, y.kind),
            honest: mix(x.honest, y.honest),
            bold: mix(x.bold, y.bold),
            social: mix(x.social, y.social),
        };
        (p.age, p.car, p.pension) = (18, None, false);
        for (v, (a, b)) in p.values.0.iter_mut().zip(raised_with) {
            *v = *v * 0.4 + (a + b) * 0.3;
        }
        p.parents = Some(kid.parents);
        for o in kid.parents.into_iter().chain(kid.with) {
            if self.beings[o as usize].alive {
                for (a, b) in [(id, o), (o, id)] {
                    let t = self.who_mut(a).tie_mut(b);
                    (t.like, t.known, t.friends) = (0.75, 1.0, true);
                }
            }
        }
        if let Some(w) = kid.with {
            self.pay(Purse::Person(w), Purse::Person(id), 20_000);
        }
        let e = self.note(What::GrewUp, id, kid.with, home, 0, 0);
        self.beings[id as usize].threads = Threads {
            money: e,
            work: e,
            ..Threads::default()
        };
    }

    // ---- goodbye ----

    /// Those who are left: grief, a funeral, the money, the children.
    pub(crate) fn leave_behind(&mut self, id: Id, e: EventId) {
        let town = self.beings[id as usize].town;
        let partner = self.who_mut(id).heart.partner.take();
        self.pass_on_pets(id, partner);
        let near: Vec<Id> = (0..self.beings.len() as Id)
            .filter(|&o| o != id && self.is_person(o) && self.beings[o as usize].alive)
            .collect();
        for &o in &near {
            let much = if partner == Some(o) {
                1.0
            } else if self.who(o).parents.is_some_and(|p| p.contains(&id))
                || self.who(id).parents.is_some_and(|p| p.contains(&o))
            {
                0.9
            } else {
                self.who(o).likes(id) - 0.3
            };
            if much > 0.1 {
                self.remember(o, e, -much.min(1.0));
            }
            if much > 0.8 {
                self.beings[o as usize].threads.love = e;
                self.who_mut(o).lonely = 1.0;
            }
        }
        if let Some(o) = partner {
            let h = &mut self.who_mut(o).heart;
            (h.partner, h.bond, h.date, h.married) = (None, 0.0, None, false);
            (h.guest, h.cross, h.kissed) = (false, false, false);
        }
        if let Some(place) = self.land.in_town(town, PlaceKind::Chapel).next() {
            self.funerals.push(Funeral {
                who: id,
                place,
                at: (self.now / DAY + 1) * DAY + 14 * HOUR,
                because: e,
                came: 0,
            });
        }
        // Whoever was closest gets what is left; without anybody the town does.
        let heirs: Vec<Id> = match partner {
            Some(o) => vec![o],
            None => near
                .iter()
                .copied()
                .filter(|&o| self.who(o).parents.is_some_and(|p| p.contains(&id)))
                .collect(),
        };
        let left = self.who(id).money;
        for (i, &o) in heirs.iter().enumerate() {
            let part = self.who(id).money / (heirs.len() - i) as i64;
            let got = self.pay(Purse::Person(id), Purse::Person(o), part);
            if got >= 10_000 {
                let e = self.note(What::Inherited, o, Some(id), None, e, got);
                self.beings[o as usize].threads.money = e;
            }
        }
        self.pass_on(id, heirs.first().copied(), town);
        if heirs.is_empty() {
            self.pay(Purse::Person(id), Purse::Town(town), left);
        }
        for k in 0..self.kids.len() {
            if self.kids[k].gone || self.kids[k].with != Some(id) {
                continue;
            }
            let [x, y] = self.kids[k].parents;
            let other = if x == id { y } else { x };
            if other != id && self.beings[other as usize].alive {
                self.kids[k].with = Some(other);
                continue;
            }
            let kindest = near
                .iter()
                .copied()
                .filter(|&o| {
                    let p = self.who(o);
                    p.home.is_some() && p.age > 24 && p.jailed_until < self.now
                })
                .max_by(|&a, &b| {
                    let good = |o: Id| self.who(o).nature.kind + self.who(o).likes(id) * 2.0;
                    good(a).total_cmp(&good(b))
                });
            self.kids[k].with = kindest;
            if let Some(o) = kindest {
                self.note(What::Adopted, o, Some(id), None, e, k as i64);
            }
        }
    }

    /// A funeral that `id` would go to now.
    pub(crate) fn funeral_for(&self, id: Id) -> Option<&Funeral> {
        let p = self.who(id);
        self.funerals.iter().find(|f| {
            self.now + 75 * MINUTE > f.at
                && self.now < f.at + 30 * MINUTE
                && self.beings[f.who as usize].town == self.beings[id as usize].town
                && (p.likes(f.who) > 0.3 || p.parents.is_some_and(|p| p.contains(&f.who)))
        })
    }

    // ---- for a game to show ----

    /// Who is close to `id` right now, and how.
    pub fn closeness(&self, id: Id) -> Option<(Close, Id)> {
        let b = &self.beings[id as usize];
        if !self.is_person(id) || !b.alive || b.trip.is_some() {
            return None;
        }
        let h = &self.who(id).heart;
        let with = |o: Id| {
            let o = &self.beings[o as usize];
            o.alive && o.trip.is_none() && o.at == b.at
        };
        let o = h.partner.filter(|&o| with(o))?;
        let theirs = self.beings[o as usize].act;
        // Changes slowly enough (24 game min = 60 real s at pace=24) to avoid rapid snaps.
        let turn = (self.now / (24 * MINUTE) + id.min(o)) % 4;
        let how = match (b.act, theirs) {
            (Act::Sleep, Act::Sleep) => Close::Asleep,
            (Act::Sleep, _) | (_, Act::Sleep) => return None,
            (Act::Mourn(_), Act::Mourn(_)) => Close::Comfort,
            _ if h.cross => Close::Argue,
            (Act::Date(_), Act::Date(_)) if self.kind(b.at) == PlaceKind::Bar => {
                [Close::Dance, Close::HoldHands, Close::Dance, Close::Kiss][turn as usize]
            }
            (Act::Date(_), Act::Date(_)) => [
                Close::HoldHands,
                Close::Cuddle,
                Close::HoldHands,
                Close::Kiss,
            ][turn as usize],
            (Act::Idle, Act::Idle) if [id, o].iter().any(|&p| self.who(p).home == Some(b.at)) => {
                [Close::Cuddle, Close::Cuddle, Close::Dance, Close::Kiss][turn as usize]
            }
            _ => return None,
        };
        Some((how, o))
    }

    // ---- a town that has been there for a while ----

    /// Some of those who share a home are couples, and some have children.
    pub(crate) fn old_loves(&mut self, people: &[Id], seed: u64) {
        if people.len() < 2 {
            return;
        }
        let mut homed: Vec<(PlaceId, u32)> = Vec::with_capacity(people.len());
        for (i, &id) in people.iter().enumerate() {
            let p = self.who(id);
            if let Some(home) = p.home
                && p.heart.partner.is_none()
                && p.age >= 18
            {
                homed.push((home, i as u32));
            }
        }
        if homed.len() < 2 {
            return;
        }
        homed.sort_unstable();
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        let mut start = 0;
        while start < homed.len() {
            let home = homed[start].0;
            let mut end = start + 1;
            while end < homed.len() && homed[end].0 == home {
                end += 1;
            }
            for p in start..end {
                let i = homed[p].1;
                let a = people[i as usize];
                for q in p + 1..end {
                    let j = homed[q].1;
                    let b = people[j as usize];
                    if self.may_love(a, b) {
                        pairs.push((i, j));
                    }
                }
            }
            start = end;
        }
        if pairs.is_empty() {
            return;
        }
        // Restore exact nested-(i, j) traversal order so RNG draws and mutations stay bit-exact.
        pairs.sort_unstable();
        let mut r = Rng::new(seed ^ 0x10e5);
        for (i, j) in pairs {
            let (a, b) = (people[i as usize], people[j as usize]);
            if self.partner(a).is_some() || self.partner(b).is_some() || !r.chance(0.75) {
                continue;
            }
            let (bond, married) = (r.range(0.45, 0.9), r.chance(0.65));
            for (x, y) in [(a, b), (b, a)] {
                let pm = self.who_mut(x);
                let t = pm.tie_mut(y);
                (t.like, t.known, t.spark, t.friends) = (0.4 + bond * 0.5, 1.0, bond, true);
                t.trust = 0.4 + 0.5 * bond;
                if bond > 0.0 {
                    pm.has_spark = true;
                }
                let h = &mut self.who_mut(x).heart;
                (h.partner, h.bond, h.married, h.kissed) = (Some(y), bond, married, true);
                h.guest = x == b;
            }
            let young = self.who(a).age.min(self.who(b).age);
            if (24..55).contains(&young) && r.chance(0.6) {
                for _ in 0..1 + r.below(2) {
                    // Nobody was a parent before they were grown up.
                    let most = (young - 19).min(17);
                    let age = r.below(most as usize + 1) as Time;
                    let day = r.below(YEAR as usize) as Time;
                    self.child([a, b], ((17 - age) * YEAR + day + 1) * DAY);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closeness_dwells_past_four_minutes() {
        let mut w = World::small(1);
        let (a, b) = w.couples()[0];
        let home = w.who(a).home.expect("couple has home");
        for x in [a, b] {
            w.beings[x as usize].trip = None;
            w.beings[x as usize].at = home;
            w.beings[x as usize].act = Act::Idle;
            w.who_mut(x).heart.cross = false;
        }
        w.now = 24 * MINUTE;
        let first = w.closeness(a).expect("close at home");
        assert_eq!(w.closeness(b), Some((first.0, a)));
        // Advancing by the old 4-minute flip interval must not snap to a new state.
        w.now += 4 * MINUTE;
        assert_eq!(w.closeness(a), Some(first));
        let mut seen = Vec::new();
        for k in 0..4 {
            w.now = (k + 1) * 24 * MINUTE;
            let cur = w.closeness(a).expect("close");
            assert_eq!(w.closeness(b), Some((cur.0, a)));
            if !seen.contains(&cur.0) {
                seen.push(cur.0);
            }
        }
        assert!(seen.len() >= 2, "expected phase variety, got {seen:?}");
    }
}

#[cfg(test)]
mod wave6_tests {
    use super::*;
    use crate::living::land::Land;

    fn legacy_old_loves(w: &mut World, people: &[Id], seed: u64) {
        let mut r = Rng::new(seed ^ 0x10e5);
        for (i, &a) in people.iter().enumerate() {
            for &b in &people[i + 1..] {
                if w.partner(a).is_some()
                    || w.partner(b).is_some()
                    || !w.live_together(a, b)
                    || !w.may_love(a, b)
                    || !r.chance(0.75)
                {
                    continue;
                }
                let (bond, married) = (r.range(0.45, 0.9), r.chance(0.65));
                for (x, y) in [(a, b), (b, a)] {
                    let pm = w.who_mut(x);
                    let t = pm.tie_mut(y);
                    (t.like, t.known, t.spark, t.friends) = (0.4 + bond * 0.5, 1.0, bond, true);
                    t.trust = 0.4 + 0.5 * bond;
                    if bond > 0.0 {
                        pm.has_spark = true;
                    }
                    let h = &mut w.who_mut(x).heart;
                    (h.partner, h.bond, h.married, h.kissed) = (Some(y), bond, married, true);
                    h.guest = x == b;
                }
                let young = w.who(a).age.min(w.who(b).age);
                if (24..55).contains(&young) && r.chance(0.6) {
                    for _ in 0..1 + r.below(2) {
                        let most = (young - 19).min(17);
                        let age = r.below(most as usize + 1) as Time;
                        let day = r.below(YEAR as usize) as Time;
                        w.child([a, b], ((17 - age) * YEAR + day + 1) * DAY);
                    }
                }
            }
        }
    }

    fn assert_world_love_eq(fast: &mut World, oracle: &mut World) {
        assert_eq!(fast.folk.len(), oracle.folk.len());
        for (p, q) in fast.folk.iter().zip(&oracle.folk) {
            assert_eq!(p.heart.partner, q.heart.partner);
            assert_eq!(p.heart.bond.to_bits(), q.heart.bond.to_bits());
            assert_eq!(p.heart.married, q.heart.married);
            assert_eq!(p.heart.kissed, q.heart.kissed);
            assert_eq!(p.heart.guest, q.heart.guest);
            assert_eq!(p.has_spark, q.has_spark);
            assert_eq!(p.ties.len(), q.ties.len());
            for (ta, tb) in p.ties.iter().zip(&q.ties) {
                assert_eq!(ta.who, tb.who);
                assert_eq!(ta.like.to_bits(), tb.like.to_bits());
                assert_eq!(ta.known.to_bits(), tb.known.to_bits());
                assert_eq!(ta.spark.to_bits(), tb.spark.to_bits());
                assert_eq!(ta.trust.to_bits(), tb.trust.to_bits());
                assert_eq!(ta.friends, tb.friends);
            }
        }
        assert_eq!(fast.kids.len(), oracle.kids.len());
        for (ka, kb) in fast.kids.iter().zip(&oracle.kids) {
            assert_eq!(ka.name, kb.name);
            assert_eq!(ka.parents, kb.parents);
            assert_eq!(ka.with, kb.with);
            assert_eq!(ka.grown, kb.grown);
            assert_eq!(ka.gone, kb.gone);
        }
        assert_eq!(fast.book.events.len(), oracle.book.events.len());
        assert_eq!(fast.rng.bits(), oracle.rng.bits());
    }

    #[test]
    fn old_loves_matches_legacy_oracle_bit_for_bit() {
        for seed in [1u64, 7, 42] {
            let homes_count = 48;
            let land = Land::grow(seed, 1, homes_count);
            let homes: Vec<PlaceId> = land.in_town(0, PlaceKind::Home).collect();
            let mut w = World::empty(land, seed);
            let total = homes.len() * 4;
            let mut all = Vec::with_capacity(total);
            for i in 0..total {
                let home = if i % 11 == 0 {
                    None
                } else {
                    // Scramble home assignment so same-home indices are non-contiguous.
                    Some(homes[(i * 7 + (i / homes.len()) * 3) % homes.len()])
                };
                let id = w.person(0, home);
                // Mix ages including minors and wide gaps, plus a few kin pairs.
                if i % 13 == 0 {
                    w.who_mut(id).age = 16;
                } else if i % 5 == 0 {
                    w.who_mut(id).age = 24 + (i as u32 % 30);
                } else if i % 17 == 0 {
                    w.who_mut(id).age = 70;
                }
                all.push(id);
            }
            if all.len() >= 10 {
                let a = all[2];
                let b = all[9];
                let home = w.who(a).home;
                w.who_mut(b).home = home;
                w.who_mut(a).parents = Some([all[0], all[1]]);
                w.who_mut(b).parents = Some([all[0], all[3]]);
                let pre_a = all[4];
                let pre_b = all[5];
                w.who_mut(pre_a).heart.partner = Some(pre_b);
                w.who_mut(pre_b).heart.partner = Some(pre_a);
            }
            let mut oracle = w.clone();
            w.old_loves(&all, seed + 99);
            legacy_old_loves(&mut oracle, &all, seed + 99);
            assert_world_love_eq(&mut w, &mut oracle);
        }
    }

    #[test]
    fn old_loves_handles_empty_single_and_all_homeless() {
        let land = Land::grow(3, 1, 8);
        let mut w = World::empty(land, 3);
        let mut oracle = w.clone();
        w.old_loves(&[], 3);
        legacy_old_loves(&mut oracle, &[], 3);
        assert_world_love_eq(&mut w, &mut oracle);

        let a = w.person(0, None);
        let mut oracle = w.clone();
        w.old_loves(&[a], 5);
        legacy_old_loves(&mut oracle, &[a], 5);
        assert_world_love_eq(&mut w, &mut oracle);

        let b = w.person(0, None);
        let mut oracle = w.clone();
        w.old_loves(&[a, b], 7);
        legacy_old_loves(&mut oracle, &[a, b], 7);
        assert_world_love_eq(&mut w, &mut oracle);
    }
}
