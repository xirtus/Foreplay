//! What holds people together and what wears them down: trust, promises,
//! jealousy, being pestered, saying sorry, breaking down under strain, and the
//! few memories that change somebody for good.
//!
//! Trust is not liking. It grows slowly out of kept promises and falls fast
//! with a broken one, so somebody can love a person they do not trust.

use crate::inner::{Feels, Mark, Source};
use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::story::{Event, EventId, What};
use crate::living::world::{Purse, World};

/// What somebody gave their word for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pledge {
    /// To pay back what they owe.
    PayBack,
    /// To be there. Both have promised it.
    Meet(PlaceId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vow {
    pub to: Id,
    pub what: Pledge,
    /// Kept by then, or broken.
    pub by: Time,
    pub came: bool,
    /// When the word was given.
    pub said: EventId,
}

/// How long somebody has to pay back a loan.
const LOAN: Time = 14 * DAY;

/// A side of somebody's nature that life can change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trait {
    Diligent,
    Hot,
    Kind,
    Honest,
    Bold,
    Social,
}

impl Trait {
    pub const ALL: [Self; 6] = [
        Self::Diligent,
        Self::Hot,
        Self::Kind,
        Self::Honest,
        Self::Bold,
        Self::Social,
    ];

    fn of(self, n: &mut Nature5) -> &mut f32 {
        match self {
            Self::Diligent => &mut n.diligent,
            Self::Hot => &mut n.hot,
            Self::Kind => &mut n.kind,
            Self::Honest => &mut n.honest,
            Self::Bold => &mut n.bold,
            Self::Social => &mut n.social,
        }
    }
}

/// How something that is never forgotten changes the one it happened to. The
/// same blow makes one person hard and another careful.
fn shapes(e: &Event, first: bool, n: Nature5) -> Option<(Trait, f32)> {
    use What::*;
    Some(match e.what {
        Mugged | Burgled if !first => {
            if n.hot > 0.55 {
                (Trait::Kind, -0.12)
            } else {
                (Trait::Bold, -0.14)
            }
        }
        Mauled if !first => (Trait::Bold, -0.16),
        CameOff => (Trait::Diligent, 0.12),
        Maimed => (Trait::Bold, -0.12),
        Helped if !first => (Trait::Kind, 0.12),
        TookIn if !first => (Trait::Kind, 0.1),
        Died => {
            if n.social > 0.5 {
                (Trait::Social, -0.12)
            } else {
                (Trait::Kind, 0.1)
            }
        }
        // Only when they had a home together.
        BrokeUp if e.n >= 100 => {
            if n.hot > 0.6 {
                (Trait::Hot, 0.08)
            } else {
                (Trait::Social, -0.1)
            }
        }
        ChildBorn => (Trait::Diligent, 0.1),
        Evicted | Foreclosed | WentUnder => {
            if n.diligent > 0.5 {
                (Trait::Diligent, 0.1)
            } else {
                (Trait::Honest, -0.12)
            }
        }
        _ => return None,
    })
}

impl Tie {
    /// A word that was kept, from 0 (a small thing) to 1.
    pub fn kept(&mut self, much: f32) {
        self.trust += (1.0 - self.trust) * 0.16 * much;
    }

    /// And one that was not.
    pub fn failed(&mut self, much: f32, because: EventId) {
        self.trust *= 1.0 - 0.6 * much;
        self.sore = because;
    }
}

impl World {
    /// How far `id` would rely on `of`, 0 to 1. Strangers get a little.
    pub fn trust(&self, id: Id, of: Id) -> f32 {
        self.who(id).tie(of).map_or(STRANGER, |t| t.trust)
    }

    // ---- promises ----

    /// Borrowed money comes with a word.
    pub(crate) fn vow_to_pay(&mut self, id: Id, to: Id, said: EventId) {
        let by = self.now + LOAN;
        let vows = &mut self.who_mut(id).vows;
        if vows.iter().any(|v| v.to == to && v.what == Pledge::PayBack) {
            return;
        }
        vows.push(Vow {
            to,
            what: Pledge::PayBack,
            by,
            came: false,
            said,
        });
    }

    /// The debt is gone, and the word with it.
    pub(crate) fn paid_back(&mut self, id: Id, to: Id) {
        let p = self.who_mut(id);
        let slot = p.tie_mut_idx(to);
        p.ties[slot].owes = 0;
        p.update_tie_least(slot);
        let had = p.vows.len();
        p.vows.retain(|v| v.to != to || v.what != Pledge::PayBack);
        let in_time = p.vows.len() < had;
        let q = self.who_mut(to);
        let slot = q.tie_mut_idx(id);
        let t = &mut q.ties[slot];
        t.like = (t.like + 0.15).min(1.0);
        t.kept(if in_time { 1.0 } else { 0.4 });
        q.update_tie_least(slot);
    }

    /// Two who like each other may promise to meet again.
    pub(crate) fn promise_to_meet(&mut self, a: Id, b: Id, here: PlaceId) -> bool {
        if self.partner(a) == Some(b) {
            return false;
        }
        let keen = |x: Id, y: Id| {
            let p = self.who(x);
            p.vows.len() < 3
                && p.shut_in < self.now
                && !p.vows.iter().any(|v| matches!(v.what, Pledge::Meet(_)))
                && p.tie(y)
                    .is_some_and(|t| t.like > 0.3 && t.known > 0.35 && t.trust > 0.2)
        };
        if !keen(a, b) || !keen(b, a) {
            return false;
        }
        let ask = 0.04 + 0.14 * self.who(a).nature.social.max(self.who(b).nature.social);
        if !self.rng.chance(ask) {
            return false;
        }
        let Some((at, h)) = self.both_free(a, b) else {
            return false;
        };
        let kind = if h >= 18 {
            PlaceKind::Bar
        } else {
            PlaceKind::Park
        };
        let b_ = &self.beings[a as usize];
        let Some(place) = self.nearest(b_.at, b_.town, kind) else {
            return false;
        };
        let why = self.who(a).tie(b).map_or(0, |t| t.because);
        let said = self.note(What::Promised, a, Some(b), Some(here), why, place.into());
        for (x, y) in [(a, b), (b, a)] {
            self.who_mut(x).vows.push(Vow {
                to: y,
                what: Pledge::Meet(place),
                by: at,
                came: false,
                said,
            });
        }
        true
    }

    /// The meeting `id` promised and should set out for about now.
    pub fn expected(&self, id: Id) -> Option<(Vow, PlaceId)> {
        self.who(id).vows.iter().find_map(|v| match v.what {
            Pledge::Meet(p)
                if !v.came && self.now + 70 * MINUTE > v.by && self.now < v.by + HOUR =>
            {
                Some((*v, p))
            }
            _ => None,
        })
    }

    pub(crate) fn came_as_promised(&mut self, id: Id, with: Id) {
        for v in &mut self.who_mut(id).vows {
            if v.to == with && matches!(v.what, Pledge::Meet(_)) {
                v.came = true;
            }
        }
    }

    /// `id` was there. Was the other?
    pub(crate) fn after_meeting(&mut self, id: Id, with: Id, here: PlaceId) {
        let mut take = |x: Id, y: Id| {
            let vows = &mut self.who_mut(x).vows;
            let i = vows
                .iter()
                .position(|v| v.to == y && matches!(v.what, Pledge::Meet(_)))?;
            Some(vows.swap_remove(i))
        };
        let (Some(mine), theirs) = (take(id, with), take(with, id)) else {
            return;
        };
        self.who_mut(id).bored *= 0.5;
        if theirs.is_some_and(|v| v.came) {
            self.note(What::KeptWord, id, Some(with), Some(here), mine.said, 0);
            for (x, y) in [(id, with), (with, id)] {
                let p = self.who_mut(x);
                p.lonely *= 0.25;
                let slot = p.tie_mut_idx(y);
                let t = &mut p.ties[slot];
                t.kept(0.7);
                t.like = (t.like + 0.06).min(1.0);
                t.known = (t.known + 0.1).min(1.0);
                p.update_tie_least(slot);
            }
            self.meet(id, with, here);
        } else if self.beings[with as usize]
            .trip
            .as_ref()
            .is_some_and(|t| t.plan.act == Act::Meet(id))
        {
            // Late, but on the way.
            let p = self.who_mut(id);
            let slot = p.tie_mut_idx(with);
            p.ties[slot].failed(0.1, 0);
        } else if self.beings[with as usize].alive {
            let (n, why) = self.kept_away(with);
            let much = if n == 0 || n == 3 { 0.7 } else { 0.25 };
            let why = if why == 0 { mine.said } else { why };
            self.broke_word(with, id, Some(here), why, n, much);
        }
    }

    /// What somebody was held up by (see `StoodUp`), and what led to that.
    pub(crate) fn kept_away(&self, id: Id) -> (i64, EventId) {
        let b = &self.beings[id as usize];
        match b.act {
            Act::Jail => (1, b.threads.law),
            Act::Heal => (2, b.threads.body),
            Act::Sleep => (3, 0),
            Act::Work | Act::Patrol => (4, b.threads.work),
            _ => (0, 0),
        }
    }

    fn broke_word(
        &mut self,
        id: Id,
        to: Id,
        here: Option<PlaceId>,
        why: EventId,
        n: i64,
        much: f32,
    ) {
        let e = self.note(What::BrokeWord, id, Some(to), here, why, n);
        self.warm(to, id, -0.16 * much, e);
        let p = self.who_mut(to);
        let slot = p.tie_mut_idx(id);
        p.ties[slot].failed(much, e);
    }

    /// Words whose day has come.
    fn vows_due(&mut self, id: Id) {
        let now = self.now;
        // Neither came to it, so nobody can blame the other.
        self.who_mut(id)
            .vows
            .retain(|v| v.what == Pledge::PayBack || v.by + 5 * HOUR > now);
        let Some(i) = self
            .who(id)
            .vows
            .iter()
            .position(|v| v.what == Pledge::PayBack && v.by <= now)
        else {
            return;
        };
        let v = self.who_mut(id).vows.swap_remove(i);
        let p = self.who(id);
        let owed = p.tie(v.to).map_or(0, |t| t.owes);
        if owed == 0 || !self.beings[v.to as usize].alive {
            return;
        }
        let could = p.money > owed + 4_000;
        // What the player owes, the player hands over in person.
        if could && !self.is_player(id) && p.nature.honest + p.likes(v.to) * 0.3 > 0.35 {
            let paid = self.pay(Purse::Person(id), Purse::Person(v.to), owed);
            self.note(What::PaidBack, id, Some(v.to), None, v.said, paid);
            self.who_mut(id).vows.push(v);
            self.paid_back(id, v.to);
            return;
        }
        let why = if could {
            v.said
        } else {
            self.beings[id as usize].threads.money.max(v.said)
        };
        // Who has nothing is forgiven more than who has it and keeps it.
        let (n, much) = if could { (10, 0.9) } else { (11, 0.4) };
        self.broke_word(id, v.to, None, why, n, much);
    }

    // ---- jealousy ----

    /// `id` sees or hears that the one they love is close to `third`.
    pub(crate) fn jealous(&mut self, id: Id, third: Id, because: EventId) {
        let now = self.now;
        let Some(love) = self.partner(id) else { return };
        let p = self.who(id);
        // The player knows best what they feel.
        if self.is_player(id)
            || third == id
            || because <= p.heart.over
            || p.heart.sulked + 5 * DAY > now && p.heart.sulked > 0
        {
            return;
        }
        // Trust is what keeps it down.
        let heat = 0.45 + 0.8 * p.heart.jealous + 0.2 * p.nature.hot - 0.6 * self.trust(id, love);
        if heat < 0.3 {
            return;
        }
        let e = self.note(
            What::Jealous,
            id,
            Some(love),
            None,
            because,
            i64::from(third),
        );
        self.closer(id, love, -0.12 * heat);
        let p = self.who_mut(id);
        p.heart.sulked = now.max(1);
        p.heart.over = because;
        p.heart.cross |= heat > 0.6;
        p.strain.0 = (p.strain.0 + 0.08 * heat).min(1.0);
        let slot = p.tie_mut_idx(love);
        let t = &mut p.ties[slot];
        t.failed(0.4 * heat.min(1.0), e);
        t.because = e;
        if heat > 0.6 {
            self.who_mut(love).heart.cross = true;
        }
        self.warm(id, third, -0.35 * heat, e);
        for x in [id, love] {
            self.beings[x as usize].threads.love = e;
        }
    }

    /// When what somebody saw or was told is about the one they love.
    pub(crate) fn takes_it_badly(&mut self, id: Id, about: Id, event: EventId) -> bool {
        let e = self.book.events[event as usize];
        let Some(love) = self.partner(id).filter(|_| e.what == What::Flirted) else {
            return false;
        };
        // It may have reached them with the wrong name in it.
        let third = if love == e.who { e.other } else { Some(e.who) };
        if let Some(third) = third.filter(|&t| love == about && t != love) {
            self.jealous(id, third, event);
            return true;
        }
        false
    }

    // ---- pestering, and being sorry ----

    /// Asked again after a no.
    pub(crate) fn pestered(&mut self, id: Id, by: Id, much: f32, because: EventId) {
        let p = self.who_mut(id);
        let slot = p.tie_mut_idx(by);
        let t = &mut p.ties[slot];
        t.irked = (t.irked + much).min(1.0);
        if t.irked > 0.4 {
            t.like = (t.like - 0.1 * t.irked).max(-1.0);
            t.sore = because;
            p.update_tie_least(slot);
        }
    }

    /// Whether `x` has something to be sorry for with `y`.
    pub fn owes_sorry(&self, x: Id, y: Id) -> bool {
        self.who(y)
            .tie(x)
            .is_some_and(|t| t.sore != 0 && (t.trust < STRANGER || t.irked > 0.3 || t.foes))
    }

    pub(crate) fn may_say_sorry(&mut self, x: Id, y: Id, here: PlaceId) -> bool {
        if self.is_player(x) || !self.owes_sorry(x, y) {
            return false;
        }
        let p = self.who(x);
        let means_it = (p.nature.kind + p.nature.honest) * 0.4 + p.likes(y) * 0.4;
        if self.rng.chance(means_it - 0.25) {
            self.say_sorry(x, y, here);
            return true;
        }
        false
    }

    pub(crate) fn say_sorry(&mut self, x: Id, y: Id, here: PlaceId) {
        let why = self.who(y).tie(x).map_or(0, |t| t.sore);
        let kind = self.who(y).nature.kind;
        let e = self.note(What::Apologised, x, Some(y), Some(here), why, 0);
        let p = self.who_mut(y);
        let slot = p.tie_mut_idx(x);
        let t = &mut p.ties[slot];
        t.sore = 0;
        t.irked *= 0.3;
        // It mends the liking sooner than the trust.
        t.like = (t.like + 0.08 + 0.16 * kind).min(1.0);
        t.trust = (t.trust + 0.05 + 0.08 * kind).min(1.0);
        t.because = e;
        if kind > 0.4 {
            t.foes = false;
            p.update_tie_least(slot);
            let q = self.who_mut(x);
            let q_slot = q.tie_mut_idx(y);
            q.ties[q_slot].foes = false;
        } else {
            p.update_tie_least(slot);
        }
        if self.partner(x) == Some(y) && self.who(x).heart.cross && self.rng.chance(0.4 + kind) {
            for z in [x, y] {
                self.who_mut(z).heart.cross = false;
                self.beings[z as usize].threads.love = e;
            }
            self.closer(x, y, 0.03);
        }
    }

    // ---- strain ----

    /// A friend notices, and sits down with them.
    pub(crate) fn may_comfort(&mut self, x: Id, y: Id, here: PlaceId) -> bool {
        if self.is_player(x) {
            return false;
        }
        let now = self.now;
        let (p, q) = (self.who(x), self.who(y));
        if (q.eased + 3 * DAY > now && q.eased > 0)
            || p.likes(y) < 0.3
            || q.tie(x).map_or(STRANGER, |t| t.trust) < 0.25
        {
            return false;
        }
        let low = q.strain.0 > 0.5 || q.memories.mood(now as f64) < -0.35;
        if !low {
            return false;
        }
        if self.rng.chance(p.nature.kind) {
            let why = self.strained_by(y);
            self.comfort(x, y, here, why);
            return true;
        }
        false
    }

    pub(crate) fn comfort(&mut self, x: Id, y: Id, here: PlaceId, why: EventId) {
        let e = self.note(What::Comforted, x, Some(y), Some(here), why, 0);
        let (now, kind) = (self.now, self.who(x).nature.kind);
        let q = self.who_mut(y);
        q.eased = now.max(1);
        q.strain.0 = (q.strain.0 - 0.08 - 0.12 * kind).max(0.0);
        q.lonely *= 0.4;
        let slot = q.tie_mut_idx(x);
        q.ties[slot].kept(0.8);
        self.warm(y, x, 0.15, e);
        self.warm(x, y, 0.05, e);
    }

    /// The worst of what somebody carries around.
    pub(crate) fn strained_by(&self, id: Id) -> EventId {
        let now = self.now as f64;
        let m = &self.who(id).memories;
        m.list
            .iter()
            .map(|m| (m.event, m.feel * m.now(now)))
            .chain(m.marks.iter().map(|m| (m.event, m.feel * 0.2)))
            .filter(|m| m.1 < 0.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |m| m.0)
    }

    /// It was too much. Everybody breaks in their own way, and feels lighter
    /// for a while.
    fn breaks_down(&mut self, id: Id) {
        let here = self.beings[id as usize].at;
        let why = self.strained_by(id);
        let n = self.who(id).nature;
        let around: Vec<Id> = self.land.places[here as usize]
            .here
            .iter()
            .copied()
            .filter(|&o| {
                o != id
                    && self.is_person(o)
                    && self.beings[o as usize].alive
                    && !matches!(self.beings[o as usize].act, Act::Sleep)
            })
            .collect();
        let how = if n.hot > 0.58 {
            1
        } else if n.social < 0.4 {
            3
        } else {
            2
        };
        let e = self.note(What::Snapped, id, None, Some(here), why, how);
        let now = self.now;
        let p = self.who_mut(id);
        p.broke = now.max(1);
        p.strain.0 = (p.strain.0 - 0.3).max(0.0);
        self.beings[id as usize].threads.body = e;
        match how {
            1 => {
                let worst = around
                    .iter()
                    .copied()
                    .filter(|&o| self.who(id).likes(o) < -0.2 && !self.is_player(o))
                    .min_by(|&a, &b| self.who(id).likes(a).total_cmp(&self.who(id).likes(b)));
                if let Some(o) = worst {
                    self.fight(id, o, here, e);
                } else {
                    for o in around {
                        self.warm(o, id, -0.06, e);
                    }
                }
            }
            3 => self.who_mut(id).shut_in = now + 4 * DAY,
            _ => {
                let friend = around
                    .into_iter()
                    .filter(|&o| !self.is_player(o))
                    .map(|o| (o, self.who(o).nature.kind + self.who(o).likes(id)))
                    .filter(|o| o.1 > 0.5)
                    .max_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((o, _)) = friend {
                    self.comfort(o, id, here, e);
                }
            }
        }
    }

    // ---- what is never forgotten ----

    /// Keeps what happened, and says so when it changed somebody for good.
    pub(crate) fn remember(&mut self, id: Id, event: EventId, feel: f32) {
        let now = self.now as f64;
        let e = self.book.events[event as usize];
        let p = self.who_mut(id);
        p.memories.keep(event, feel, now);
        p.invalidate_mood();
        self.stirred(id, event, feel);
        if self.is_player(id) {
            return;
        }
        let p = self.who(id);
        let Some((side, by)) = shapes(&e, e.who == id, p.nature) else {
            return;
        };
        // The second time does not cut as deep.
        let again = |m: &Mark| self.book.events[m.event as usize].what == e.what;
        if feel.abs() < 0.65 || p.memories.marks.iter().any(again) {
            return;
        }
        let p = self.who_mut(id);
        if !p.memories.mark(event, feel, now) {
            return;
        }
        p.invalidate_mood();
        let v = side.of(&mut p.nature);
        *v = (*v + by).clamp(0.02, 0.98);
        let n = side as i64 * 2 + i64::from(by > 0.0);
        self.note(What::Changed, id, None, e.place, event, n);
    }

    /// Where it happened, or face to face with who was in it, it comes back.
    fn it_comes_back(&mut self, id: Id) {
        let b = &self.beings[id as usize];
        let (now, at) = (self.now as f64, b.at);
        let hit = self.who(id).memories.marks.iter().position(|m| {
            let e = self.book.events[m.event as usize];
            let other = if e.who == id { e.other } else { Some(e.who) };
            let there = e.place == Some(at) && Some(at) != self.who(id).home;
            let them = other.is_some_and(|o| {
                m.feel < 0.0
                    && self.beings[o as usize].alive
                    && self.beings[o as usize].at == at
                    && self.beings[o as usize].trip.is_none()
            });
            now - m.back > 20.0 * DAY as f64 && (there || them)
        });
        let Some(i) = hit else { return };
        if !self.rng.chance(0.15) {
            return;
        }
        let m = &mut self.who_mut(id).memories.marks[i];
        m.back = now;
        let (event, feel) = (m.event, m.feel * 0.45);
        let e = self.note(
            What::Relived,
            id,
            None,
            Some(at),
            event,
            i64::from(feel > 0.0),
        );
        let p = self.who_mut(id);
        p.memories.keep(e, feel, now);
        p.invalidate_mood();
    }

    /// What shows on their face now. What just happened shows strongest and is
    /// gone after an hour or so (minutes for the player, days being short), over
    /// how life has been lately. An animal's is calm.
    ///
    /// For whoever draws them. Nothing here may decide by it.
    pub fn feels(&self, id: Id) -> Feels {
        let b = &self.beings[id as usize];
        if !b.alive || !self.is_person(id) || b.act == Act::Sleep {
            return Feels::CALM;
        }
        let (now, p) = (self.now as f64, self.who(id));
        // A fright is over long before the fear is.
        let fresh = |f: Feels, when: f64| {
            let ago = (now - when).max(0.0) as f32 / 60.0;
            let slow = (-ago / 25.0).exp();
            let quick = (-ago / 2.5).exp();
            Feels {
                surprised: f.surprised * quick,
                pain: f.pain * (-ago / 12.0).exp(),
                ..Feels::from_all(f.all().map(|x| x * slow))
            }
        };
        let recent = |when: f64| now - when < 2.5 * HOUR as f64;
        let mut all = Feels::CALM;
        for m in p.memories.list.iter().filter(|m| recent(m.when)) {
            let e = self.book.events[m.event as usize];
            let [mine, theirs, seen] = e.what.stirs();
            let what = match () {
                // What came back feels as it did.
                () if e.what == What::Relived && e.n > 0 => Feels {
                    happy: 1.0,
                    ..Feels::CALM
                },
                () if e.who == id => mine,
                () if e.other == Some(id) => theirs,
                () => seen,
            };
            all = all.and(fresh(what, m.when), (1.2 * m.feel.abs()).min(1.0));
        }
        // What they saw others do.
        for w in &p.hearsay.list {
            let e = self.book.events[w.event as usize];
            if w.source == Source::Saw && recent(w.when) && e.who != id && e.other != Some(id) {
                all = all.and(fresh(e.what.stirs()[2], w.when), 0.8 * w.worth.abs());
            }
        }
        let mood = p.memories.mood(now);
        let worn = (p.strain.0 - 0.35).max(0.0);
        let sad = matches!(b.act, Act::Mourn(_));
        let glad = matches!(b.act, Act::Date(_) | Act::Party(_));
        let injury_pain = p
            .injuries
            .iter()
            .filter(|i| i.bad > 0.0)
            .map(|i| {
                let factor = if i.stays > 0.0 && i.bad <= i.stays + 0.001 {
                    0.15
                } else if i.is_open() {
                    0.85
                } else {
                    0.35
                };
                factor * i.bad
            })
            .fold(0.0f32, f32::max)
            .clamp(0.0, 1.0);
        let beneath = Feels {
            happy: 0.25 * mood.max(0.0) + if glad { 0.35 } else { 0.0 },
            sad: 0.25 * (-mood).max(0.0)
                + 0.4 * worn * (1.0 - p.nature.hot)
                + if sad { 0.6 } else { 0.0 }
                + 0.3 * (0.4 - b.health).max(0.0),
            angry: 0.4 * worn * p.nature.hot,
            pain: (0.5 * (0.5 - b.health).max(0.0)).max(injury_pain),
            ..Feels::CALM
        };
        all.and(beneath, 1.0)
    }

    pub(crate) fn inner_hour(&mut self) {
        let mut i = 0;
        while i < self.people.len() {
            let id = self.people[i];
            if !self.beings[id as usize].alive {
                i += 1;
                continue;
            }
            if !self.who(id).vows.is_empty() {
                self.vows_due(id);
            }
            let b = &self.beings[id as usize];
            if self.is_player(id) || b.trip.is_some() || matches!(b.act, Act::Sleep | Act::Heal) {
                i += 1;
                continue;
            }
            if !self.who(id).memories.marks.is_empty() {
                self.it_comes_back(id);
            }
            let p = self.who(id);
            let ready = p.broke == 0 || p.broke + 20 * DAY < self.now;
            if p.strain.0 > 0.75 && ready && self.rng.chance((p.strain.0 - 0.7) * 0.15) {
                let len_before = self.people.len();
                self.breaks_down(id);
                if self.people.len() != len_before {
                    // `breaks_down` may kill via `fight`, removing from sorted `self.people`.
                    i = self.people.partition_point(|&o| o <= id);
                    continue;
                }
            }
            i += 1;
        }
    }
}
