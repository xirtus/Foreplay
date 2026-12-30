//! What people do together, and what they hold dear: values, clubs, faiths,
//! guilds and gangs, elections and town feasts, and secrets.
//!
//! The faiths are made up. No real one is meant.

use crate::inner::{Source, Word};
use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::nature::YEAR;
use crate::living::story::{EventId, What};
use crate::living::ways::Party;
use crate::living::world::{Purse, World};
use serde::{Deserialize, Serialize};

/// What somebody can hold dear.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Value {
    Family,
    Money,
    Law,
    Faith,
    Work,
    Freedom,
}

impl Value {
    pub const ALL: [Self; 6] = [
        Self::Family,
        Self::Money,
        Self::Law,
        Self::Faith,
        Self::Work,
        Self::Freedom,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Family => "family",
            Self::Money => "money",
            Self::Law => "the law",
            Self::Faith => "faith",
            Self::Work => "work",
            Self::Freedom => "freedom",
        }
    }
}

/// From -1 (means nothing, or worse) to 1 (above all), by [`Value`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Values(pub [f32; 6]);

impl Values {
    pub(crate) fn grown(n: &Nature5, mut bell: impl FnMut() -> f32) -> Self {
        let lean = [n.kind, 1.0 - n.kind, n.honest, 0.5, n.diligent, n.bold];
        Self(lean.map(|l| ((bell() * 1.4 + l * 0.6 - 1.0) * 1.4).clamp(-1.0, 1.0)))
    }

    pub fn of(&self, v: Value) -> f32 {
        self.0[v as usize]
    }

    /// 1 when they agree on everything, about 0 for two strangers.
    pub fn alike(&self, o: &Self) -> f32 {
        let off: f32 = self.0.iter().zip(o.0).map(|(a, b)| (a - b).abs()).sum();
        1.0 - off / 6.0 / 0.5
    }

    /// What they disagree on most, and by how much.
    pub fn rift(&self, o: &Self) -> (Value, f32) {
        let off = |v: Value| (self.of(v) - o.of(v)).abs();
        let v = Value::ALL
            .into_iter()
            .max_by(|&a, &b| off(a).total_cmp(&off(b)))
            .unwrap_or(Value::Family);
        (v, off(v))
    }

    pub fn dearest(&self) -> Value {
        Value::ALL
            .into_iter()
            .max_by(|&a, &b| self.of(a).total_cmp(&self.of(b)))
            .unwrap_or(Value::Family)
    }
}

/// What a club is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Pastime {
    Fishing,
    Singing,
    Chess,
    Running,
    Books,
}

impl Pastime {
    pub const ALL: [Self; 5] = [
        Self::Fishing,
        Self::Singing,
        Self::Chess,
        Self::Running,
        Self::Books,
    ];

    fn place(self) -> PlaceKind {
        match self {
            Self::Fishing => PlaceKind::Waterhole,
            Self::Singing => PlaceKind::Chapel,
            Self::Chess => PlaceKind::Diner,
            Self::Running => PlaceKind::Park,
            Self::Books => PlaceKind::College,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Fishing => "Anglers",
            Self::Singing => "Choir",
            Self::Chess => "Chess Club",
            Self::Running => "Runners",
            Self::Books => "Reading Circle",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CircleKind {
    Club(Pastime),
    Faith,
    /// Of those who work at `place`.
    Guild,
    Gang,
}

/// People who belong together.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Circle {
    pub kind: CircleKind,
    pub name: String,
    pub town: u16,
    /// Where they meet, and for a guild where they work.
    pub place: PlaceId,
    /// Day of the week, 0 is Monday, and hour.
    pub day: Time,
    pub hour: Time,
    pub leader: Option<Id>,
    pub members: Vec<Id>,
    pub cash: i64,
    /// Last asked the boss, or a shop, for something.
    pub asked: Time,
    pub because: EventId,
    pub over: bool,
}

/// Something about somebody that few know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Secret {
    pub event: EventId,
    /// Whose it is.
    pub of: Id,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Runner {
    pub who: Id,
    /// What they promise to care for.
    pub cares: Value,
    pub votes: u32,
}

/// Two weeks of campaign.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Race {
    pub runners: Vec<Runner>,
    /// Whom the player will vote for.
    pub mine: Option<Id>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mayor {
    pub who: Id,
    pub cares: Value,
    pub elected: EventId,
}

/// Days between two elections, the day the race opens, and the day of the vote.
const TERM: Time = YEAR;
const RACE: Time = 8;
const VOTE: Time = 14;

/// How deep something shakes what somebody holds dear.
fn stirs(what: What) -> Option<(Value, f32)> {
    use What::*;
    Some(match what {
        ChildBorn => (Value::Family, 0.3),
        BrokeUp => (Value::Family, -0.15),
        Arrested => (Value::Law, -0.15),
        Mugged | Burgled => (Value::Law, 0.2),
        Fired | LaidOff => (Value::Work, -0.15),
        Hired => (Value::Work, 0.05),
        Evicted | WentHungry => (Value::Money, 0.1),
        Released => (Value::Freedom, 0.2),
        _ => return None,
    })
}

/// Mixes a being `Id` into an open-addressed power-of-two table slot.
#[inline]
fn leader_slot(id: Id, mask: usize) -> usize {
    ((id ^ (id >> 16)).wrapping_mul(0x45d9_f3b) as usize) & mask
}

#[derive(Debug)]
struct FoundersTables {
    staff_at: Vec<u32>,
    mine_stamp: Vec<u32>,
    guild_stamp: Vec<u32>,
    friends: Vec<Id>,
}

impl World {
    // ---- values ----

    /// What happened moves what they hold dear.
    pub(crate) fn stirred(&mut self, id: Id, event: EventId, feel: f32) {
        let e = self.book.events[event as usize];
        if e.what == What::Died && feel < -0.6 {
            // Loss brings some to faith and takes it from others.
            let was = self.who(id).values.of(Value::Faith);
            let to = if self.who(id).nature.social > 0.5 {
                0.5
            } else {
                -0.5
            };
            self.who_mut(id).values.0[Value::Faith as usize] = (was + to).clamp(-1.0, 1.0);
            if was <= 0.2 && was + to > 0.2 {
                self.note(What::FoundFaith, id, None, None, event, 0);
            } else if was >= 0.0 && was + to < 0.0 {
                self.note(What::LostFaith, id, None, None, event, 0);
            }
        } else if let Some((v, by)) = stirs(e.what) {
            let x = &mut self.who_mut(id).values.0[v as usize];
            *x = (*x + by).clamp(-1.0, 1.0);
        }
    }

    /// Friends grow alike.
    pub(crate) fn rub_off(&mut self, a: Id, b: Id, like_ab: f32, trust_ab: f32, like_ba: f32, trust_ba: f32) {
        for (x, y, like, trust) in [(a, b, like_ab, trust_ab), (b, a, like_ba, trust_ba)] {
            let by = 0.012 * trust * like.max(0.0);
            if by <= 0.0 {
                continue;
            }
            let theirs = self.who(y).values.0;
            for (v, t) in self.who_mut(x).values.0.iter_mut().zip(theirs) {
                *v += (t - *v) * by;
            }
        }
    }

    // ---- circles ----

    pub fn circles_of(&self, id: Id) -> impl Iterator<Item = (u32, &Circle)> {
        let mine = &self.who(id).circles;
        mine.iter().map(|&c| (c, &self.circles[c as usize]))
    }

    /// The meeting `id` should be at about now.
    pub fn gathering(&self, id: Id) -> Option<(u32, &Circle, Time)> {
        let (day, now) = (self.now / DAY, self.now);
        // Whoever has a date goes there.
        if self
            .who(id)
            .heart
            .date
            .is_some_and(|d| d.at < now + 4 * HOUR)
        {
            return None;
        }
        self.circles_of(id).find_map(|(i, c)| {
            let at = day * DAY + c.hour * HOUR;
            let on = !c.over
                && day % 7 == c.day
                && now + 70 * MINUTE > at
                && now < at + HOUR
                && self.beings[id as usize].town == c.town;
            on.then_some((i, c, at))
        })
    }

    /// How much this circle is for `id`, 0 to 1.
    pub fn fits(&self, id: Id, c: &Circle) -> f32 {
        let p = self.who(id);
        match c.kind {
            CircleKind::Club(k) => {
                let taste = (id * 13 + k as u32 * 7) % 10;
                0.6 * p.nature.social + taste as f32 / 15.0
            }
            CircleKind::Faith => {
                // Each of the two has its own people.
                let ours = !(id * 7 + c.hour / 3).is_multiple_of(2);
                0.5 + 0.5 * p.values.of(Value::Faith) - if ours { 0.0 } else { 0.35 }
            }
            CircleKind::Guild => {
                let there = p
                    .job
                    .is_some_and(|j| self.jobs[j as usize].place == c.place)
                    && self.firm(c.place).is_none_or(|f| f.boss != Some(id));
                if there {
                    0.6 - 0.3 * self.job_feel(id)
                } else {
                    0.0
                }
            }
            CircleKind::Gang => {
                if p.job
                    .is_some_and(|j| self.jobs[j as usize].trade == Trade::Officer)
                {
                    return 0.0;
                }
                (0.75 - p.nature.honest - 0.25 * p.values.of(Value::Law)
                    + 0.2 * p.poor()
                    + 0.1 * p.record.min(3) as f32)
                    .clamp(0.0, 1.0)
            }
        }
    }

    fn found_circle(&mut self, c: Circle) -> u32 {
        let i = self.circles.len() as u32;
        for &m in &c.members {
            self.who_mut(m).circles.push(i);
        }
        self.circles.push(c);
        i
    }

    /// Every town has had its two faiths for as long as anybody remembers.
    pub(crate) fn old_faiths(&mut self, town: u16, people: &[Id]) {
        let Some(place) = self.land.in_town(town, PlaceKind::Chapel).next() else {
            return;
        };
        for (name, hour) in [("the Quiet Water", 9), ("the Long Thread", 12)] {
            let i = self.found_circle(Circle {
                kind: CircleKind::Faith,
                name: name.into(),
                town,
                place,
                day: 6,
                hour,
                leader: None,
                members: Vec::new(),
                cash: 0,
                asked: 0,
                because: 0,
                over: false,
            });
            let all: Vec<Id> = people
                .iter()
                .copied()
                .filter(|&id| {
                    self.who(id).circles.is_empty()
                        && self.fits(id, &self.circles[i as usize]) > 0.6
                })
                .collect();
            for &m in &all {
                self.who_mut(m).circles.push(i);
            }
            let c = &mut self.circles[i as usize];
            c.members = all;
            self.new_leader(i);
        }
    }

    /// Whoever the others like best.
    fn new_leader(&mut self, i: u32) {
        let c = &self.circles[i as usize];
        let mut candidates = 0usize;
        let mut single: Id = 0;
        for &m in &c.members {
            if !self.is_player(m) {
                candidates += 1;
                single = m;
            }
        }
        if candidates == 0 {
            self.circles[i as usize].leader = None;
            return;
        }
        if candidates == 1 {
            self.circles[i as usize].leader = Some(single);
            return;
        }

        // Accumulate incoming `like` scores for every non-player member in a single
        // O(M * deg) pass over members' ties while preserving exact `c.members`
        // summation order (adding +/-0.0 to a non-negative-zero f32 accumulator is bit-exact).
        let cap = candidates.saturating_mul(2).next_power_of_two().max(8);
        let mask = cap - 1;
        let mut table = vec![(Id::MAX, 0.0f32); cap];
        for &m in &c.members {
            if self.is_player(m) || m == Id::MAX {
                continue;
            }
            let mut slot = leader_slot(m, mask);
            loop {
                let key = table[slot].0;
                if key == Id::MAX {
                    table[slot] = (m, 0.0);
                    break;
                }
                if key == m {
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        for &m in &c.members {
            for t in &self.who(m).ties {
                if t.like == 0.0 || t.who == Id::MAX {
                    continue;
                }
                let mut slot = leader_slot(t.who, mask);
                loop {
                    let key = table[slot].0;
                    if key == t.who {
                        table[slot].1 += t.like;
                        break;
                    }
                    if key == Id::MAX {
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }

        // Match `Iterator::max_by` tie-breaking: last maximum in `c.members` wins.
        let mut best: Option<(Id, f32)> = None;
        for &m in &c.members {
            if self.is_player(m) || m == Id::MAX {
                continue;
            }
            let mut slot = leader_slot(m, mask);
            let by = loop {
                let entry = table[slot];
                if entry.0 == m {
                    break entry.1;
                }
                slot = (slot + 1) & mask;
            };
            let n = self.who(m).nature;
            let score = by + n.bold + n.social;
            if best.is_none_or(|(_, bs)| score.total_cmp(&bs).is_ge()) {
                best = Some((m, score));
            }
        }
        self.circles[i as usize].leader = best.map(|(id, _)| id);
    }

    pub(crate) fn join_circle(&mut self, id: Id, i: u32, by: Option<Id>, here: PlaceId) {
        let why = by
            .and_then(|b| self.who(id).tie(b))
            .map_or(0, |t| t.because);
        self.who_mut(id).circles.push(i);
        self.circles[i as usize].members.push(id);
        self.note(What::Joined, id, by, Some(here), why, i.into());
    }

    pub(crate) fn leave_circle(&mut self, id: Id, i: u32) {
        self.who_mut(id).circles.retain(|&c| c != i);
        let c = &mut self.circles[i as usize];
        c.members.retain(|&m| m != id);
        if c.leader == Some(id) {
            self.new_leader(i);
        }
        let c = &self.circles[i as usize];
        if c.members.len() < 2 && c.kind != CircleKind::Faith && !c.over {
            let (last, because) = (c.members.first().copied().unwrap_or(id), c.because);
            self.circles[i as usize].over = true;
            for m in std::mem::take(&mut self.circles[i as usize].members) {
                self.who_mut(m).circles.retain(|&c| c != i);
            }
            self.note(What::Disbanded, last, None, None, because, i.into());
        }
    }

    /// `x` tells `y` about what they belong to.
    pub(crate) fn may_bring(&mut self, x: Id, y: Id, here: PlaceId) -> bool {
        if self.is_player(x)
            || self.is_player(y)
            || self.who(y).circles.len() >= 3
            || self.who(y).likes(x) < 0.12
        {
            return false;
        }
        let town = self.beings[y as usize].town;
        let new = self
            .circles_of(x)
            .find(|(i, c)| {
                let taken = self.circles_of(y).any(|(j, o)| {
                    j == *i || std::mem::discriminant(&o.kind) == std::mem::discriminant(&c.kind)
                });
                !c.over && c.town == town && !taken && self.fits(y, c) > 0.55
            })
            .map(|c| c.0);
        if let Some(i) = new
            && self.rng.chance(0.12)
        {
            self.join_circle(y, i, Some(x), here);
            return true;
        }
        false
    }

    pub(crate) fn after_gathering(&mut self, id: Id, i: u32) {
        let kind = self.circles[i as usize].kind;
        let here = self.beings[id as usize].at;
        let others: Vec<Id> = self.circles[i as usize]
            .members
            .iter()
            .copied()
            .filter(|&o| o != id && self.beings[o as usize].at == here)
            .take(6)
            .collect();
        let gives = match kind {
            CircleKind::Faith => 200 + self.who(id).money / 200,
            CircleKind::Gang => 0,
            _ => 300,
        }
        .min(3_000);
        // What they put in the box, held for them by the town's bank.
        let gave = self.pay(Purse::Person(id), Purse::Outside, gives);
        self.circles[i as usize].cash += gave;
        let p = self.who_mut(id);
        p.bored *= 0.5;
        if !others.is_empty() {
            p.lonely *= 0.3;
        }
        if kind == CircleKind::Faith {
            p.strain.0 = (p.strain.0 - 0.06).max(0.0);
            let v = &mut p.values.0[Value::Faith as usize];
            *v = (*v + 0.02).min(1.0);
        }
        for o in others {
            let t = self.who_mut(id).tie_mut(o);
            t.like = (t.like + 0.01).min(1.0);
            t.known = (t.known + 0.02).min(1.0);
        }
    }

    /// New circles, once a day.
    fn founders(&mut self, town: u16) {
        let stamp = u32::from(town) + 1;
        let mut mine = Vec::new();
        let mut mine_stamp = vec![0u32; self.beings.len()];
        for &i in &self.people {
            let b = &self.beings[i as usize];
            if b.alive && b.town == town && !self.is_player(i) {
                mine.push(i);
                mine_stamp[i as usize] = stamp;
            }
        }
        if mine.is_empty() {
            return;
        }
        let mut staff_at = vec![0u32; self.land.places.len()];
        for j in &self.jobs {
            if j.holder.is_some()
                && let Some(slot) = staff_at.get_mut(j.place as usize)
            {
                *slot += 1;
            }
        }
        let mut has_gang = false;
        let mut has_club = [false; 5];
        let mut guild_stamp = vec![0u32; self.land.places.len()];
        for c in &self.circles {
            if !c.over && c.town == town {
                match c.kind {
                    CircleKind::Gang => has_gang = true,
                    CircleKind::Club(k) => has_club[k as usize] = true,
                    CircleKind::Guild => {
                        if let Some(slot) = guild_stamp.get_mut(c.place as usize) {
                            *slot = stamp;
                        }
                    }
                    CircleKind::Faith => {}
                }
            }
        }
        let mut tables = FoundersTables {
            staff_at,
            mine_stamp,
            guild_stamp,
            friends: Vec::new(),
        };
        self.founders_in_town(town, &mine, &mut has_gang, &mut has_club, &mut tables);
    }

    /// Runs `founders` across every town using one shared O(N + J + C + P) table build.
    fn founders_all(&mut self, by_town: &[Vec<Id>]) {
        let towns = by_town.len();
        if towns == 0 {
            return;
        }
        let mut mine_stamp = vec![0u32; self.beings.len()];
        for (t, tp) in by_town.iter().enumerate() {
            let stamp = t as u32 + 1;
            for &i in tp {
                if !self.is_player(i)
                    && let Some(slot) = mine_stamp.get_mut(i as usize)
                {
                    *slot = stamp;
                }
            }
        }
        let mut staff_at = vec![0u32; self.land.places.len()];
        for j in &self.jobs {
            if j.holder.is_some()
                && let Some(slot) = staff_at.get_mut(j.place as usize)
            {
                *slot += 1;
            }
        }
        let mut has_gang = vec![false; towns];
        let mut has_club = vec![[false; 5]; towns];
        let mut town_guilds: Vec<Vec<PlaceId>> = vec![Vec::new(); towns];
        for c in &self.circles {
            if !c.over && (c.town as usize) < towns {
                let t = c.town as usize;
                match c.kind {
                    CircleKind::Gang => has_gang[t] = true,
                    CircleKind::Club(k) => has_club[t][k as usize] = true,
                    CircleKind::Guild => town_guilds[t].push(c.place),
                    CircleKind::Faith => {}
                }
            }
        }
        let mut tables = FoundersTables {
            staff_at,
            mine_stamp,
            guild_stamp: vec![0u32; self.land.places.len()],
            friends: Vec::new(),
        };
        for t in 0..towns {
            if by_town[t].is_empty() {
                continue;
            }
            let stamp = t as u32 + 1;
            for &p in &town_guilds[t] {
                if let Some(slot) = tables.guild_stamp.get_mut(p as usize) {
                    *slot = stamp;
                }
            }
            self.founders_in_town(
                t as u16,
                &by_town[t],
                &mut has_gang[t],
                &mut has_club[t],
                &mut tables,
            );
        }
    }

    fn founders_in_town(
        &mut self,
        town: u16,
        candidates: &[Id],
        has_gang: &mut bool,
        has_club: &mut [bool; 5],
        tables: &mut FoundersTables,
    ) {
        let stamp = u32::from(town) + 1;
        for &id in candidates {
            if self.is_player(id) {
                continue;
            }
            let (n, circles_len, jailed_until, record, job) = {
                let p = self.who(id);
                (p.nature, p.circles.len(), p.jailed_until, p.record, p.job)
            };
            if circles_len >= 3 || jailed_until > self.now {
                continue;
            }
            tables.friends.clear();
            for t in &self.who(id).ties {
                if t.like > 0.25
                    && t.known > 0.3
                    && tables.mine_stamp.get(t.who as usize).copied() == Some(stamp)
                {
                    tables.friends.push(t.who);
                }
            }
            if tables.friends.len() < 2 {
                continue;
            }
            let here = self.beings[id as usize].at;
            let (kind, place, chance) = if n.honest < 0.4 && n.bold > 0.5 && record > 0 {
                (
                    CircleKind::Gang,
                    self.nearest(here, town, PlaceKind::Bar),
                    0.03,
                )
            } else if let Some(j) = job.filter(|_| self.job_feel(id) < -0.15 && n.bold > 0.5) {
                let at = self.jobs[j as usize].place;
                let many = tables.staff_at.get(at as usize).copied().unwrap_or(0) >= 4;
                let private = self
                    .firm(at)
                    .is_some_and(|f| !f.public && f.boss != Some(id));
                (CircleKind::Guild, (many && private).then_some(at), 0.04)
            } else {
                let k = Pastime::ALL[(id as usize * 13 / 10) % 5];
                let near = self.nearest(here, town, k.place());
                (CircleKind::Club(k), near, 0.006 * n.social)
            };
            let Some(place) = place else { continue };
            let same = match kind {
                CircleKind::Gang => *has_gang,
                CircleKind::Club(k) => has_club[k as usize],
                CircleKind::Guild => tables.guild_stamp.get(place as usize).copied() == Some(stamp),
                CircleKind::Faith => false,
            };
            if same || !self.rng.chance(chance) {
                continue;
            }
            let name = match kind {
                CircleKind::Club(k) => {
                    format!("the {} {}", self.land.towns[town as usize].name, k.name())
                }
                CircleKind::Gang => {
                    let last = self.beings[id as usize].name.rsplit(' ').next();
                    format!("the {} crew", last.unwrap_or("night"))
                }
                _ => format!("the workers of {}", self.place_name(Some(place))),
            };
            let mut c = Circle {
                kind,
                name,
                town,
                place,
                day: Time::from(id % 6),
                hour: if kind == CircleKind::Gang { 23 } else { 18 },
                leader: Some(id),
                members: vec![id],
                cash: 0,
                asked: self.now,
                because: 0,
                over: false,
            };
            let with: Vec<Id> = tables
                .friends
                .iter()
                .copied()
                .filter(|&o| self.who(o).circles.len() < 3 && self.fits(o, &c) > 0.5)
                .take(5)
                .collect();
            if with.is_empty() {
                continue;
            }
            c.members.extend(&with);
            let t = self.beings[id as usize].threads;
            let why = match kind {
                CircleKind::Gang => t.law,
                CircleKind::Guild => t.work,
                _ => self.who(id).tie(with[0]).map_or(0, |t| t.because),
            };
            let i = self.found_circle(c);
            let e = self.note(What::Founded, id, Some(with[0]), Some(place), why, i.into());
            self.circles[i as usize].because = e;
            match kind {
                CircleKind::Gang => *has_gang = true,
                CircleKind::Club(k) => has_club[k as usize] = true,
                CircleKind::Guild => {
                    if let Some(slot) = tables.guild_stamp.get_mut(place as usize) {
                        *slot = stamp;
                    }
                }
                CircleKind::Faith => {}
            }
        }
    }

    /// Once a week every circle does what it is there for.
    fn circle_week(&mut self, i: u32) {
        self.circle_week_from(i, None, None);
    }

    fn circle_week_from(
        &mut self,
        i: u32,
        town_people: Option<&[Id]>,
        town_firms: Option<&[usize]>,
    ) {
        let c = self.circles[i as usize].clone();
        for &m in &c.members {
            let b = &self.beings[m as usize];
            let gone = !b.alive || b.town != c.town;
            let tired_of = !self.is_player(m) && self.fits(m, &c) < 0.3 && self.rng.chance(0.4);
            if gone || tired_of {
                if !gone {
                    self.note(What::LeftCircle, m, None, None, c.because, i.into());
                }
                self.leave_circle(m, i);
            }
        }
        let c = &self.circles[i as usize];
        let (Some(leader), false) = (c.leader, c.over) else {
            return;
        };
        match c.kind {
            CircleKind::Club(_) => {}
            CircleKind::Faith => match town_people {
                Some(tp) => self.alms_from(i, leader, Some(tp)),
                None => self.alms(i, leader),
            },
            CircleKind::Guild => self.ask_for_more(i, leader),
            CircleKind::Gang => match town_firms {
                Some(tf) => self.protection_from(i, leader, Some(tf)),
                None => self.protection(i, leader),
            },
        }
    }

    /// What was in the box goes to whoever has least.
    fn alms(&mut self, i: u32, leader: Id) {
        self.alms_from(i, leader, None);
    }

    fn alms_from(&mut self, i: u32, leader: Id, town_people: Option<&[Id]>) {
        let (town, cash) = (self.circles[i as usize].town, self.circles[i as usize].cash);
        if cash < 4_000 {
            return;
        }
        let candidates = town_people.unwrap_or(&self.people);
        let poorest = candidates
            .iter()
            .copied()
            .filter(|&o| {
                let b = &self.beings[o as usize];
                b.alive && b.town == town && o != leader
            })
            .min_by_key(|&o| self.who(o).money);
        let Some(o) = poorest.filter(|&o| self.who(o).money < 6_000) else {
            return;
        };
        let gift = self.pay(Purse::Outside, Purse::Person(o), cash.min(12_000));
        self.circles[i as usize].cash -= gift;
        let why = self.beings[o as usize].threads.money;
        let e = self.note(What::Alms, leader, Some(o), None, why, gift);
        self.beings[o as usize].threads.money = e;
        self.warm(o, leader, 0.25, e);
        // Kindness wins more people than words.
        let v = &mut self.who_mut(o).values.0[Value::Faith as usize];
        *v = (*v + 0.15).min(1.0);
    }

    fn ask_for_more(&mut self, i: u32, leader: Id) {
        let c = &self.circles[i as usize];
        let (place, asked, because) = (c.place, c.asked, c.because);
        let f = self.firm_at(place);
        let (raise, cash, boss, strike) = {
            let f = &self.firms[f];
            (f.raise, f.cash, f.boss, f.strike_until)
        };
        if raise >= 0.2 || asked + 12 * DAY > self.now || strike > self.now {
            return;
        }
        let now = self.now;
        self.circles[i as usize].asked = now;
        let soft = boss.map_or(0.4, |b| self.who(b).nature.kind);
        let other = boss.filter(|&b| b != leader);
        if cash > 700_000 && self.rng.chance(soft * 0.7) {
            self.firms[f].raise += 0.05;
            self.note(
                What::RaiseWon,
                leader,
                other,
                Some(place),
                because,
                i.into(),
            );
            return;
        }
        let days = 2 + self.rng.below(3) as Time;
        let e = self.note(What::Strike, leader, other, Some(place), because, i.into());
        self.firms[f].strike_until = now + days * DAY;
        self.circles[i as usize].because = e;
        if let Some(b) = other {
            self.warm(b, leader, -0.25, e);
        }
    }

    /// Whether `id` stays out because of a strike.
    pub fn on_strike(&self, id: Id) -> Option<PlaceId> {
        let place = self.jobs[self.who(id).job? as usize].place;
        let out = self.firm(place)?.strike_until > self.now
            && self
                .circles_of(id)
                .any(|(_, c)| c.kind == CircleKind::Guild && c.place == place);
        out.then_some(place)
    }

    fn strikes_end(&mut self) {
        for i in 0..self.circles.len() as u32 {
            let c = &self.circles[i as usize];
            if c.kind != CircleKind::Guild || c.over {
                continue;
            }
            let (place, because, leader) = (c.place, c.because, c.leader);
            let f = self.firm_at(place);
            let until = self.firms[f].strike_until;
            let Some(leader) = leader.filter(|_| until > 0 && until <= self.now) else {
                continue;
            };
            self.firms[f].strike_until = 0;
            let boss = self.firms[f].boss.filter(|&b| b != leader);
            let many = self.circles[i as usize].members.len() as f32;
            let won = self.firms[f].cash > 300_000 && self.rng.chance(0.25 + 0.06 * many);
            if won {
                self.firms[f].raise += 0.06;
            }
            let what = if won {
                What::RaiseWon
            } else {
                What::StrikeLost
            };
            let e = self.note(what, leader, boss, Some(place), because, i.into());
            self.circles[i as usize].because = e;
        }
    }

    /// Pay, or something may happen to your windows.
    fn protection(&mut self, i: u32, leader: Id) {
        self.protection_from(i, leader, None);
    }

    fn protection_from(&mut self, i: u32, leader: Id, town_firms: Option<&[usize]>) {
        if self.is_player(leader) || self.who(leader).jailed_until > self.now {
            return;
        }
        let (town, because) = {
            let c = &self.circles[i as usize];
            (c.town, c.because)
        };
        let is_target = |f_idx: usize| {
            let f = &self.firms[f_idx];
            let kind = self.kind(f.place);
            !f.public
                && self.land.places[f.place as usize].town == town
                && matches!(
                    kind,
                    PlaceKind::Diner | PlaceKind::Grocery | PlaceKind::Garage | PlaceKind::Bar
                )
                && f.cash > 60_000
                && f.boss.is_some_and(|b| {
                    b != leader && self.beings[b as usize].alive && !self.is_player(b)
                })
        };
        let shops: Vec<usize> = match town_firms {
            Some(tf) => tf.iter().copied().filter(|&f| is_target(f)).collect(),
            None => (0..self.firms.len()).filter(|&f| is_target(f)).collect(),
        };
        if shops.is_empty() {
            return;
        }
        let f = shops[self.rng.below(shops.len())];
        let place = self.firms[f].place;
        let Some(boss) = self.firms[f].boss else {
            return;
        };
        let n = self.who(boss).nature;
        let brave = n.bold + 0.3 * self.who(boss).values.of(Value::Law) > 0.62;
        if brave {
            let e = self.note(
                What::Smashed,
                leader,
                Some(boss),
                Some(place),
                because,
                i.into(),
            );
            let harm = (self.firms[f].cash / 8).min(90_000);
            self.pay(Purse::Firm(f as u32), Purse::Outside, harm);
            self.firms[f].shut_until = self.now + 10 * HOUR;
            self.beings[leader as usize].threads.law = e;
            self.keeps_secret(leader, e, leader);
            let known = self.rng.chance(0.35);
            self.report(boss, e, place, leader, known, 6.0, 60_000);
            if known {
                self.warm(boss, leader, -0.8, e);
            }
        } else {
            let sum = 12_000 + self.rng.below(18) as i64 * 1_000;
            let got = self.pay(Purse::Firm(f as u32), Purse::Person(leader), sum);
            let e = self.note(
                What::Extorted,
                leader,
                Some(boss),
                Some(place),
                because,
                got,
            );
            self.beings[leader as usize].threads.law = e;
            self.warm(boss, leader, -0.6, e);
            self.keeps_secret(leader, e, leader);
            self.keeps_secret(boss, e, leader);
            let crew: Vec<Id> = self.circles[i as usize].members.clone();
            let part = got / (crew.len() as i64 + 1);
            for m in crew.into_iter().filter(|&m| m != leader) {
                self.pay(Purse::Person(leader), Purse::Person(m), part);
                self.keeps_secret(m, e, leader);
            }
        }
    }

    // ---- secrets ----

    pub(crate) fn keeps_secret(&mut self, id: Id, event: EventId, of: Id) {
        let s = &mut self.who_mut(id).secrets;
        if s.iter().any(|s| s.event == event) {
            return;
        }
        if s.len() >= 8 {
            s.remove(0);
        }
        s.push(Secret { event, of });
    }

    /// An officer who can be bought, and somebody with the money for it.
    pub(crate) fn may_bribe(&mut self, who: Id, officer: Id, c: usize, here: PlaceId) -> bool {
        let asks = 25_000 + self.cases[c].fine;
        let n = self.who(officer).nature;
        if self.is_player(who)
            || self.is_player(officer)
            || self.who(who).money < asks
            || self.who(who).nature.honest > 0.55
            || !self.rng.chance((0.62 - n.honest) * 1.6)
        {
            return false;
        }
        let paid = self.pay(Purse::Person(who), Purse::Person(officer), asks);
        let why = self.cases[c].crime;
        let e = self.note(What::Bribed, who, Some(officer), Some(here), why, paid);
        self.cases[c].open = false;
        self.keeps_secret(who, e, officer);
        self.keeps_secret(officer, e, officer);
        true
    }

    /// Somebody who carries something around tells the one they trust.
    pub(crate) fn may_confide(&mut self, x: Id, y: Id, here: PlaceId) -> bool {
        if self.is_player(x) || self.is_player(y) || self.trust(x, y) < 0.55 {
            return false;
        }
        let p = self.who(x);
        let Some(s) = p
            .secrets
            .iter()
            .copied()
            .find(|s| s.of == x && !self.who(y).secrets.iter().any(|o| o.event == s.event))
        else {
            return false;
        };
        if !self.rng.chance(0.06 + 0.3 * p.strain.0) {
            return false;
        }
        let e = self.note(What::Confided, x, Some(y), Some(here), s.event, 0);
        let p = self.who_mut(x);
        p.strain.0 = (p.strain.0 - 0.08).max(0.0);
        self.keeps_secret(y, s.event, x);
        self.warm(y, x, 0.04, e);
        true
    }

    /// `x` knows something of somebody, and meets `y`.
    pub(crate) fn may_tell_on(&mut self, x: Id, y: Id, here: PlaceId) -> bool {
        if self.is_player(x) || self.who(x).secrets.is_empty() {
            return false;
        }
        // Their own silence is for sale.
        let known = |s: &&Secret| s.of == y && s.of != x;
        if let Some(s) = self.who(x).secrets.iter().find(known).copied() {
            let (p, q) = (self.who(x), self.who(y));
            let greedy = p.nature.honest < 0.45 && p.likes(y) < 0.4 && q.money > 12_000;
            let (sum, brave) = ((q.money / 8).min(40_000), q.nature.bold > 0.65);
            if greedy && self.rng.chance(0.3) {
                let e = if brave && !self.is_player(y) {
                    self.note(What::WouldNotPay, y, Some(x), Some(here), s.event, sum)
                } else {
                    let paid = self.pay(Purse::Person(y), Purse::Person(x), sum);
                    self.note(What::Blackmailed, x, Some(y), Some(here), s.event, paid)
                };
                self.warm(y, x, -0.5, e);
                // Done with it, one way or the other.
                self.who_mut(x).secrets.retain(|o| o.event != s.event);
                if self.book.events[e as usize].what == What::WouldNotPay {
                    self.comes_out(x, s, e);
                }
                return true;
            }
            return false;
        }
        let p = self.who(x);
        let Some(s) = p.secrets.iter().copied().find(|s| s.of != x) else {
            return false;
        };
        let loose = 0.004 * (1.0 - p.nature.honest) + 0.05 * (-p.likes(s.of) - 0.1).max(0.0);
        if !self.beings[s.of as usize].alive || !self.rng.chance(loose) {
            return false;
        }
        let e = self.note(What::Betrayed, x, Some(s.of), Some(here), s.event, y.into());
        self.who_mut(x).secrets.retain(|o| o.event != s.event);
        self.warm(s.of, x, -0.5, e);
        self.who_mut(s.of).tie_mut(x).failed(0.9, e);
        let (now, about) = (self.now as f64, s.of);
        self.who_mut(y).hearsay.learn(Word {
            event: s.event,
            about,
            worth: -0.7,
            source: Source::Told(x),
            passed: 1,
            when: now,
        });
        self.warm(y, about, -0.25, e);
        let minds = 0.25 + 0.4 * self.who(y).values.of(Value::Law);
        if self.rng.chance(minds) {
            self.comes_out(y, s, e);
        }
        true
    }

    /// The police, or the town, hear of it.
    fn comes_out(&mut self, by: Id, s: Secret, why: EventId) {
        let was = self.book.events[s.event as usize];
        if was.what == What::Bribed {
            // Whoever took the money loses the uniform.
            let officer = was.other.unwrap_or(s.of);
            let e = self.note(What::Exposed, by, Some(officer), None, why, 0);
            self.who_mut(officer).record += 1;
            let job = self.who(officer).job;
            if job.is_some_and(|j| self.jobs[j as usize].trade == Trade::Officer) {
                self.lose_job(officer, What::Fired, e, 1);
            }
            return;
        }
        let open = self
            .cases
            .iter()
            .position(|c| c.crime == s.event && c.open && !c.known);
        let e = self.note(What::Exposed, by, Some(s.of), None, why, 1);
        match open {
            Some(c) => {
                self.cases[c].known = true;
                self.cases[c].looked = false;
                self.cases[c].crime = e;
            }
            None => {
                let at = was.place.unwrap_or(self.beings[by as usize].at);
                self.report(by, e, at, s.of, true, 4.0, 20_000);
            }
        }
    }

    // ---- the town ----

    /// Who stands, five days or so before the vote.
    fn race_opens(&mut self, town: u16) {
        self.race_opens_from(town, None);
    }

    fn race_opens_from(&mut self, town: u16, town_people: Option<&[Id]>) {
        let candidates = town_people.unwrap_or(&self.people);
        let mut all: Vec<(f32, Id)> = candidates
            .iter()
            .copied()
            .filter(|&i| {
                !self.is_player(i)
                    && self.beings[i as usize].alive
                    && self.beings[i as usize].town == town
            })
            .filter(|&i| {
                let p = self.who(i);
                p.age > 24 && p.record == 0 && p.strain.0 < 0.6 && p.student.is_none()
            })
            .map(|i| {
                let n = self.who(i).nature;
                let friends = self.who(i).ties.iter().filter(|t| t.friends).count();
                (n.social + n.bold + 0.1 * friends as f32, i)
            })
            .collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        all.truncate(3);
        if all.len() < 2 {
            return;
        }
        let mut runners = Vec::new();
        for (_, who) in all {
            let cares = self.who(who).values.dearest();
            self.note(What::Runs, who, None, None, 0, cares as i64);
            runners.push(Runner {
                who,
                cares,
                votes: 0,
            });
        }
        self.races[town as usize] = Some(Race {
            runners,
            mine: None,
        });
    }

    fn vote(&mut self, town: u16) {
        self.vote_from(town, None);
    }

    fn vote_from(&mut self, town: u16, town_people: Option<&[Id]>) {
        let Some(mut race) = self.races[town as usize].take() else {
            return;
        };
        race.runners.retain(|r| self.beings[r.who as usize].alive);
        let voters = town_people.unwrap_or(&self.people);
        for &id in voters {
            let b = &self.beings[id as usize];
            if !b.alive || b.town != town {
                continue;
            }
            let p = self.who(id);
            let choice = if self.is_player(id) {
                race.runners.iter().position(|r| Some(r.who) == race.mine)
            } else {
                let good = |r: &Runner| {
                    let own = f32::from(u8::from(r.who == id));
                    let home = f32::from(u8::from(p.heart.partner == Some(r.who)));
                    p.likes(r.who) + 0.6 * p.values.of(r.cares) + 3.0 * own + home
                };
                (0..race.runners.len())
                    .max_by(|&a, &b| good(&race.runners[a]).total_cmp(&good(&race.runners[b])))
            };
            if let Some(c) = choice {
                race.runners[c].votes += 1;
            }
        }
        race.runners.sort_by_key(|r| std::cmp::Reverse(r.votes));
        let Some(&won) = race.runners.first() else {
            return;
        };
        let second = race.runners.get(1).map(|r| r.who);
        let all: u32 = race.runners.iter().map(|r| r.votes).sum();
        let hall = self.land.in_town(town, PlaceKind::Chapel).next();
        let n = i64::from(won.votes) * 10_000 + i64::from(all);
        let elected = self.note(What::Elected, won.who, second, hall, 0, n);
        self.mayors[town as usize] = Some(Mayor {
            who: won.who,
            cares: won.cares,
            elected,
        });
    }

    /// What the mayor of this town cares for, while there is one.
    pub fn town_cares(&self, town: u16) -> Option<Value> {
        let m = self.mayors.get(town as usize)?.as_ref()?;
        self.beings[m.who as usize].alive.then_some(m.cares)
    }

    /// Once a week the mayor does what was promised.
    fn mayor_week(&mut self, town: u16) {
        self.mayor_week_from(town, None, None);
    }

    fn mayor_week_from(
        &mut self,
        town: u16,
        town_people: Option<&[Id]>,
        town_firms: Option<&[usize]>,
    ) {
        let Some(m) = self.mayors[town as usize] else {
            return;
        };
        if !self.beings[m.who as usize].alive {
            self.mayors[town as usize] = None;
            return;
        }
        self.pay(Purse::Town(town), Purse::Person(m.who), 30_000);
        match m.cares {
            Value::Family | Value::Faith => match town_people {
                Some(tp) => {
                    for &o in tp {
                        let b = &self.beings[o as usize];
                        if b.alive && b.town == town && self.who(o).money < 5_000 {
                            self.pay(Purse::Town(town), Purse::Person(o), 6_000);
                        }
                    }
                }
                None => {
                    for idx in 0..self.people.len() {
                        let o = self.people[idx];
                        let b = &self.beings[o as usize];
                        if b.alive && b.town == town && self.who(o).money < 5_000 {
                            self.pay(Purse::Town(town), Purse::Person(o), 6_000);
                        }
                    }
                }
            },
            Value::Money | Value::Work => match town_firms {
                Some(tf) => {
                    for &f in tf {
                        let here = self.land.places[self.firms[f].place as usize].town == town;
                        if here && !self.firms[f].public && self.firms[f].cash < 250_000 {
                            self.pay(Purse::Town(town), Purse::Firm(f as u32), 60_000);
                        }
                    }
                }
                None => {
                    for f in 0..self.firms.len() {
                        let here = self.land.places[self.firms[f].place as usize].town == town;
                        if here && !self.firms[f].public && self.firms[f].cash < 250_000 {
                            self.pay(Purse::Town(town), Purse::Firm(f as u32), 60_000);
                        }
                    }
                }
            },
            Value::Law | Value::Freedom => {}
        }
    }

    fn partition_people_by_town(&self) -> Vec<Vec<Id>> {
        let mut out = vec![Vec::new(); self.land.towns.len()];
        for &id in &self.people {
            let b = &self.beings[id as usize];
            if b.alive
                && let Some(bucket) = out.get_mut(b.town as usize)
            {
                bucket.push(id);
            }
        }
        out
    }

    fn partition_firms_by_town(&self) -> Vec<Vec<usize>> {
        let mut out = vec![Vec::new(); self.land.towns.len()];
        for (idx, f) in self.firms.iter().enumerate() {
            let town = self.land.places[f.place as usize].town;
            if let Some(bucket) = out.get_mut(town as usize) {
                bucket.push(idx);
            }
        }
        out
    }

    /// Once in every season the whole town is out in the park.
    fn feast(&mut self, town: u16) {
        let Some(place) = self.land.in_town(town, PlaceKind::Park).next() else {
            return;
        };
        let host = self.mayors[town as usize].map(|m| m.who).or_else(|| {
            let faith = self.circles.iter().find(|c| c.town == town)?;
            faith.leader
        });
        let Some(host) = host.filter(|&h| self.beings[h as usize].alive) else {
            return;
        };
        self.pay(Purse::Town(town), Purse::Outside, 100_000);
        self.parties.push(Party {
            host,
            place,
            at: self.now / DAY * DAY + 17 * HOUR,
            guests: Vec::new(),
            came: 0,
            because: 0,
            feast: true,
        });
    }

    pub(crate) fn circles_hour(&mut self, h: Time) {
        let today = self.now / DAY;
        let towns = self.land.towns.len() as u16;
        self.strikes_end();
        if towns == 0 {
            return;
        }
        match h {
            7 if today % (YEAR / 4) == 6 => (0..towns).for_each(|t| self.feast(t)),
            8 if today % TERM == RACE => {
                if towns == 1 {
                    self.race_opens(0);
                } else {
                    let by_town = self.partition_people_by_town();
                    for (t, tp) in by_town.iter().enumerate() {
                        self.race_opens_from(t as u16, Some(tp));
                    }
                }
            }
            12 => {
                if towns == 1 {
                    self.founders(0);
                    if today % 7 == 2 {
                        for i in 0..self.circles.len() as u32 {
                            if !self.circles[i as usize].over {
                                self.circle_week(i);
                            }
                        }
                        self.mayor_week(0);
                    }
                } else {
                    let by_town = self.partition_people_by_town();
                    self.founders_all(&by_town);
                    if today % 7 == 2 {
                        let firms_by_town = self.partition_firms_by_town();
                        for i in 0..self.circles.len() as u32 {
                            let c = &self.circles[i as usize];
                            if !c.over {
                                let t = c.town as usize;
                                let tp = by_town.get(t).map_or(&[][..], Vec::as_slice);
                                let tf = firms_by_town.get(t).map_or(&[][..], Vec::as_slice);
                                self.circle_week_from(i, Some(tp), Some(tf));
                            }
                        }
                        for t in 0..towns {
                            self.mayor_week_from(
                                t,
                                Some(&by_town[t as usize]),
                                Some(&firms_by_town[t as usize]),
                            );
                        }
                    }
                }
            }
            20 if today % TERM == VOTE => {
                if towns == 1 {
                    self.vote(0);
                } else {
                    let by_town = self.partition_people_by_town();
                    for (t, tp) in by_town.iter().enumerate() {
                        self.vote_from(t as u16, Some(tp));
                    }
                }
            }
            _ => {}
        }
    }

    // ---- the player ----

    /// The circles the player could join here: somebody of them is around.
    pub(crate) fn open_circles(&self, id: Id, at: PlaceId) -> Vec<u32> {
        let mine = &self.who(id).circles;
        (0..self.circles.len() as u32)
            .filter(|i| !mine.contains(i) && mine.len() < 5)
            .filter(|&i| {
                let c = &self.circles[i as usize];
                let of_them = |m: &Id| {
                    let b = &self.beings[*m as usize];
                    let ok = match c.kind {
                        CircleKind::Gang => self.who(*m).likes(id) > 0.25,
                        _ => self.who(*m).likes(id) > -0.1,
                    };
                    b.at == at && b.trip.is_none() && ok
                };
                let works = self.who(id).job.map(|j| self.jobs[j as usize].place);
                !c.over
                    && (c.kind != CircleKind::Guild || works == Some(c.place))
                    && c.members.iter().any(of_them)
            })
            .take(3)
            .collect()
    }

    /// Stands for mayor. What the player cares for is up to them.
    pub(crate) fn player_runs(&mut self, id: Id, cares: Value) {
        let town = self.beings[id as usize].town as usize;
        if let Some(r) = &mut self.races[town] {
            r.runners.push(Runner {
                who: id,
                cares,
                votes: 0,
            });
            r.mine = Some(id);
            self.note(What::Runs, id, None, None, 0, cares as i64);
        }
    }
}

#[cfg(test)]
mod linear_tests {
    use super::*;
    use crate::living::land::Land;

    fn naive_new_leader(w: &World, i: u32) -> Option<Id> {
        let c = &w.circles[i as usize];
        let liked = |id: Id| {
            let by: f32 = c.members.iter().map(|&m| w.who(m).likes(id)).sum();
            by + w.who(id).nature.bold + w.who(id).nature.social
        };
        c.members
            .iter()
            .copied()
            .filter(|&m| !w.is_player(m))
            .max_by(|&a, &b| liked(a).total_cmp(&liked(b)))
    }

    fn naive_founders(w: &mut World, town: u16) {
        let mine: Vec<Id> = (0..w.beings.len() as Id)
            .filter(|&i| {
                let b = &w.beings[i as usize];
                b.alive && b.town == town && w.is_person(i) && !w.is_player(i)
            })
            .collect();
        for &id in &mine {
            let p = w.who(id);
            let n = p.nature;
            let friends: Vec<Id> = p
                .ties
                .iter()
                .filter(|t| t.like > 0.25 && t.known > 0.3)
                .map(|t| t.who)
                .filter(|o| mine.contains(o))
                .collect();
            if p.circles.len() >= 3 || p.jailed_until > w.now || friends.len() < 2 {
                continue;
            }
            let here = w.beings[id as usize].at;
            let (kind, place, chance) = if n.honest < 0.4 && n.bold > 0.5 && p.record > 0 {
                (
                    CircleKind::Gang,
                    w.nearest(here, town, PlaceKind::Bar),
                    0.03,
                )
            } else if let Some(j) = p.job.filter(|_| w.job_feel(id) < -0.15 && n.bold > 0.5) {
                let at = w.jobs[j as usize].place;
                let there = w.jobs.iter().filter(|j| j.place == at);
                let many = there.filter(|j| j.holder.is_some()).count() >= 4;
                let private = w.firm(at).is_some_and(|f| !f.public && f.boss != Some(id));
                (CircleKind::Guild, (many && private).then_some(at), 0.04)
            } else {
                let k = Pastime::ALL[(id as usize * 13 / 10) % 5];
                let near = w.nearest(here, town, k.place());
                (CircleKind::Club(k), near, 0.006 * n.social)
            };
            let Some(place) = place else { continue };
            let same = w.circles.iter().any(|c| {
                !c.over
                    && c.town == town
                    && c.kind == kind
                    && (c.place == place || kind != CircleKind::Guild)
            });
            if same || !w.rng.chance(chance) {
                continue;
            }
            let name = match kind {
                CircleKind::Club(k) => {
                    format!("the {} {}", w.land.towns[town as usize].name, k.name())
                }
                CircleKind::Gang => {
                    let last = w.beings[id as usize].name.rsplit(' ').next();
                    format!("the {} crew", last.unwrap_or("night"))
                }
                _ => format!("the workers of {}", w.place_name(Some(place))),
            };
            let mut c = Circle {
                kind,
                name,
                town,
                place,
                day: Time::from(id % 6),
                hour: if kind == CircleKind::Gang { 23 } else { 18 },
                leader: Some(id),
                members: vec![id],
                cash: 0,
                asked: w.now,
                because: 0,
                over: false,
            };
            let with: Vec<Id> = friends
                .into_iter()
                .filter(|&o| w.who(o).circles.len() < 3 && w.fits(o, &c) > 0.5)
                .take(5)
                .collect();
            if with.is_empty() {
                continue;
            }
            c.members.extend(&with);
            let t = w.beings[id as usize].threads;
            let why = match kind {
                CircleKind::Gang => t.law,
                CircleKind::Guild => t.work,
                _ => w.who(id).tie(with[0]).map_or(0, |t| t.because),
            };
            let i = w.found_circle(c);
            let e = w.note(What::Founded, id, Some(with[0]), Some(place), why, i.into());
            w.circles[i as usize].because = e;
        }
    }

    fn naive_alms(w: &mut World, i: u32, leader: Id) {
        let (town, cash) = (w.circles[i as usize].town, w.circles[i as usize].cash);
        let poorest = (0..w.beings.len() as Id)
            .filter(|&o| {
                let b = &w.beings[o as usize];
                b.alive && b.town == town && w.is_person(o) && o != leader
            })
            .min_by_key(|&o| w.who(o).money);
        let Some(o) = poorest.filter(|&o| w.who(o).money < 6_000 && cash >= 4_000) else {
            return;
        };
        let gift = w.pay(Purse::Outside, Purse::Person(o), cash.min(12_000));
        w.circles[i as usize].cash -= gift;
        let why = w.beings[o as usize].threads.money;
        let e = w.note(What::Alms, leader, Some(o), None, why, gift);
        w.beings[o as usize].threads.money = e;
        w.warm(o, leader, 0.25, e);
        let v = &mut w.who_mut(o).values.0[Value::Faith as usize];
        *v = (*v + 0.15).min(1.0);
    }

    fn assert_circles_and_events_exact(a: &World, b: &World) {
        assert_eq!(a.circles.len(), b.circles.len());
        for (ca, cb) in a.circles.iter().zip(&b.circles) {
            assert_eq!(
                (
                    ca.kind,
                    &ca.name,
                    ca.town,
                    ca.place,
                    ca.day,
                    ca.hour,
                    ca.leader,
                    &ca.members,
                    ca.cash,
                    ca.asked,
                    ca.because,
                    ca.over,
                ),
                (
                    cb.kind,
                    &cb.name,
                    cb.town,
                    cb.place,
                    cb.day,
                    cb.hour,
                    cb.leader,
                    &cb.members,
                    cb.cash,
                    cb.asked,
                    cb.because,
                    cb.over,
                )
            );
        }
        assert_eq!(a.book.events.len(), b.book.events.len());
        for (ea, eb) in a.book.events.iter().zip(b.book.events.iter()) {
            assert_eq!(ea, eb);
        }
        assert_eq!(a.all_money(), b.all_money());
        for (pa, pb) in a.folk.iter().zip(&b.folk) {
            assert_eq!(pa.money, pb.money);
            assert_eq!(pa.circles, pb.circles);
            assert_eq!(pa.values, pb.values);
        }
    }

    #[test]
    fn new_leader_bit_exact_on_ties_player_and_large_circle() {
        let mut w = World::small(7);
        w.advance(14 * DAY);
        let player = w.join(0, "Test Voter", 31);
        let living: Vec<Id> = w
            .people
            .iter()
            .copied()
            .filter(|&id| w.beings[id as usize].alive)
            .collect();
        let non_players: Vec<Id> = living.iter().copied().filter(|&id| id != player).collect();
        assert!(non_players.len() >= 4);

        // Give the player strong likes toward a candidate so player voting matters.
        w.who_mut(player).tie_mut(non_players[1]).like = 0.85;

        let place = w.land.in_town(0, PlaceKind::Park).next().unwrap_or(0);
        let cases: Vec<Vec<Id>> = vec![
            Vec::new(),
            vec![player],
            vec![player, non_players[0]],
            living.clone(),
        ];
        for members in cases {
            let idx = w.circles.len() as u32;
            w.circles.push(Circle {
                kind: CircleKind::Club(Pastime::Chess),
                name: "test".into(),
                town: 0,
                place,
                day: 0,
                hour: 18,
                leader: None,
                members,
                cash: 0,
                asked: 0,
                because: 0,
                over: false,
            });
            let expected = naive_new_leader(&w, idx);
            w.new_leader(idx);
            assert_eq!(w.circles[idx as usize].leader, expected);
        }

        // Exact score tie: last maximum in `members` must win (matching `Iterator::max_by`).
        let (a, b) = (non_players[0], non_players[1]);
        w.who_mut(a).nature.bold = 0.5;
        w.who_mut(a).nature.social = 0.5;
        w.who_mut(b).nature.bold = 0.5;
        w.who_mut(b).nature.social = 0.5;
        w.who_mut(a).ties.clear();
        w.who_mut(a).sync_tie_cache();
        w.who_mut(b).ties.clear();
        w.who_mut(b).sync_tie_cache();
        let idx = w.circles.len() as u32;
        w.circles.push(Circle {
            kind: CircleKind::Club(Pastime::Books),
            name: "tie".into(),
            town: 0,
            place,
            day: 0,
            hour: 18,
            leader: None,
            members: vec![a, b],
            cash: 0,
            asked: 0,
            because: 0,
            over: false,
        });
        let expected = naive_new_leader(&w, idx);
        assert_eq!(expected, Some(b));
        w.new_leader(idx);
        assert_eq!(w.circles[idx as usize].leader, expected);
    }

    #[test]
    fn founders_and_alms_match_naive_single_and_multi_town() {
        for (seed, towns, homes) in [(3u64, 1usize, 36usize), (11, 3, 24)] {
            let mut fast = World::county(seed, towns, homes);
            fast.advance(35 * DAY);
            let mut naive = fast.clone();

            if towns == 1 {
                fast.founders(0);
                naive_founders(&mut naive, 0);
            } else {
                let by_town = fast.partition_people_by_town();
                fast.founders_all(&by_town);
                for t in 0..towns as u16 {
                    naive_founders(&mut naive, t);
                }
            }
            assert_circles_and_events_exact(&fast, &naive);

            // Verify alms parity on low-cash skip, exact minimum-money tie-break, and leader exclusion.
            if let Some(fi) = fast
                .circles
                .iter()
                .position(|c| c.kind == CircleKind::Faith && c.leader.is_some())
            {
                let leader = fast.circles[fi].leader.unwrap();
                let town = fast.circles[fi].town;

                // Cash below threshold: must be a no-op.
                fast.circles[fi].cash = 3_999;
                naive.circles[fi].cash = 3_999;
                fast.alms(fi as u32, leader);
                naive_alms(&mut naive, fi as u32, leader);
                assert_circles_and_events_exact(&fast, &naive);

                // Raise everyone in `town` above 500, then force leader to 0 and two
                // non-leaders to tie at 500 cents so leader exclusion and first-min tie-break run.
                for id in 0..fast.beings.len() as Id {
                    let b = &fast.beings[id as usize];
                    if b.alive && b.town == town && fast.is_person(id) && fast.who(id).money < 2_000
                    {
                        fast.who_mut(id).money = 2_000;
                        naive.who_mut(id).money = 2_000;
                    }
                }
                fast.who_mut(leader).money = 0;
                naive.who_mut(leader).money = 0;
                let mut tied_ids = Vec::new();
                for id in 0..fast.beings.len() as Id {
                    let b = &fast.beings[id as usize];
                    if b.alive && b.town == town && fast.is_person(id) && id != leader {
                        fast.who_mut(id).money = 500;
                        naive.who_mut(id).money = 500;
                        tied_ids.push(id);
                        if tied_ids.len() == 2 {
                            break;
                        }
                    }
                }
                fast.circles[fi].cash = 10_000;
                naive.circles[fi].cash = 10_000;
                fast.alms(fi as u32, leader);
                naive_alms(&mut naive, fi as u32, leader);
                assert_circles_and_events_exact(&fast, &naive);
                if let Some(&first_tied) = tied_ids.first() {
                    assert!(fast.who(first_tied).money > 500);
                }
            }

            // Advancing both worlds after the step verifies identical RNG state.
            fast.advance(7 * DAY);
            naive.advance(7 * DAY);
            assert_circles_and_events_exact(&fast, &naive);
        }
    }

    #[test]
    fn circles_hour_handles_empty_world_without_panic() {
        let mut w = World::empty(Land::default(), 1);
        for (day, hour) in [(0, 12), (2, 12), (6, 7), (RACE, 8), (VOTE, 20)] {
            w.now = day * DAY + hour * HOUR;
            w.circles_hour(hour);
        }
        assert!(w.circles.is_empty());
    }
}
