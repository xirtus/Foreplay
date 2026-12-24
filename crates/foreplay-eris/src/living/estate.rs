//! Who owns the buildings, what the rooms in them cost, and what happens to
//! those who cannot pay.
//!
//! A building is worth what its rooms bring in, and a room is worth what
//! somebody would give to be there: near the middle, near the college, in a
//! town with nothing else free. People, the town and rich people far away own
//! them. Whoever has a mortgage pays the bank first, whoever cannot loses the
//! house, and a shop that does not sell enough for its rent goes under.

use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::moving::Push;
use crate::living::rng::Rng;
use crate::living::story::What;
use crate::living::world::{Purse, World};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Owner {
    Person(Id),
    Town(u16),
    /// Somebody rich who does not live here, by number in [`AWAY`].
    Away(u8),
}

/// Those who own things in places they have never been to.
pub const AWAY: [&str; 5] = [
    "Cornelius Ashworth, a billionaire",
    "Halvorsen Holdings",
    "Octavia Brandt, a billionaire",
    "Meridian Trust",
    "the bank",
];
const BANK: Owner = Owner::Away(4);

/// A building and the paper that goes with it. All money in cents.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Estate {
    pub owner: Owner,
    /// How many can live here. A shop is let whole.
    pub rooms: u16,
    /// For a week, for a room or for the whole shop.
    pub rent: i64,
    /// What is still owed to the bank.
    pub loan: i64,
    /// Weeks the bank has not been paid.
    pub behind: u8,
    /// Weeks the shop has not paid its rent.
    pub owed: u8,
    /// Strangers in the hotel tonight.
    pub guests: u16,
}

impl Estate {
    /// What it would sell for: ten years of rent.
    pub fn value(&self) -> i64 {
        self.rent * i64::from(self.rooms.max(1)) * 52 * 10 / 100_000 * 100_000
    }

    /// What the bank wants for a week.
    pub fn mortgage(&self) -> i64 {
        self.loan * 14 / 10_000
    }
}

/// How many weeks without rent before the door is locked.
const PATIENCE: u8 = 4;

impl Owner {
    fn purse(self) -> Purse {
        match self {
            Self::Person(i) => Purse::Person(i),
            Self::Town(t) => Purse::Town(t),
            Self::Away(_) => Purse::Outside,
        }
    }
}

impl World {
    pub fn estate(&self, place: PlaceId) -> Option<&Estate> {
        self.estates.get(place as usize)?.as_ref()
    }

    /// For the few calls that know there is one.
    fn deed(&mut self, place: PlaceId) -> &mut Estate {
        self.estates[place as usize].as_mut().expect("a building")
    }

    pub fn owner_name(&self, place: PlaceId) -> String {
        match self.estate(place).map(|e| e.owner) {
            Some(Owner::Person(i)) => self.beings[i as usize].name.clone(),
            Some(Owner::Away(i)) => AWAY[i as usize % AWAY.len()].into(),
            _ => "the town".into(),
        }
    }

    /// Buildings somebody owns.
    pub fn owned_by(&self, id: Id) -> impl Iterator<Item = PlaceId> + '_ {
        (0..self.estates.len() as PlaceId)
            .filter(move |&p| self.estate(p).is_some_and(|e| e.owner == Owner::Person(id)))
    }

    /// The most a place can be worth for where it stands. A big city asks
    /// many times what a village does, for the same shop.
    fn worth_a_week(&self, place: PlaceId) -> i64 {
        let p = &self.land.places[place as usize];
        let away = |k: PlaceKind| {
            self.land
                .in_town(p.town, k)
                .map(|o| self.land.places[o as usize].pos.distance(p.pos))
                .fold(f32::MAX, f32::min)
        };
        let homes = self.land.in_town(p.town, PlaceKind::Home).count() as f32;
        let city = 1.0 + (homes / 1_200.0).ln_1p();
        let base = match p.kind {
            PlaceKind::Home => {
                13_000.0
                    * self.land.towns[p.town as usize].worth
                    * (0.85
                        + 0.3 * (-away(PlaceKind::Grocery) / 200.0).exp()
                        + 0.35 * (-away(PlaceKind::College) / 150.0).exp())
            }
            PlaceKind::Mill => 110_000.0 * city,
            PlaceKind::Farm => 45_000.0,
            PlaceKind::Studio => 8_000.0 * city,
            PlaceKind::Lab => 80_000.0 * city,
            PlaceKind::Garage => 55_000.0 * city * city,
            // Shops live off those who pass: 20,000 dollars a month and more
            // in the middle of a city.
            _ => 60_000.0 * city * city,
        };
        (base * (1.0 - 0.35 * self.rough(place))) as i64 / 100 * 100
    }

    /// Hands out the deeds of a town that has been there for a while.
    pub(crate) fn deeds(&mut self, town: u16, people: &[Id], seed: u64) {
        let mut r = Rng::new(seed ^ 0xdeed);
        self.estates.resize(self.land.places.len(), None);
        let spread = |r: &mut Rng| r.below(AWAY.len() - 1) as u8;
        // One in forty has money, and it is in houses.
        let mut rich: Vec<Id> = people
            .iter()
            .copied()
            .filter(|&i| self.who(i).age > 38)
            .collect();
        rich.sort_by(|&a, &b| {
            let push = |i: Id| self.who(i).nature.diligent + self.who(i).nature.bold;
            push(b).total_cmp(&push(a)).then(a.cmp(&b))
        });
        rich.truncate(people.len().div_ceil(40));
        for &i in &rich {
            let has = 12_000_000 + r.below(300) as i64 * 100_000;
            self.pay(Purse::Outside, Purse::Person(i), has);
        }
        let mut roof = BTreeMap::new();
        for place in self.land.towns[town as usize].places.clone() {
            let kind = self.land.places[place as usize].kind;
            let shop = self.firm(place).filter(|f| !f.public).map(|f| f.boss);
            let studio = kind == PlaceKind::Studio;
            if kind != PlaceKind::Home && !studio && shop.is_none() {
                continue;
            }
            let rent = self.worth_a_week(place) * (92 + r.below(17) as i64) / 100;
            let lives: Vec<Id> = people
                .iter()
                .copied()
                .filter(|&i| self.who(i).home == Some(place))
                .collect();
            // Those with work and years behind them own where they live.
            let settled = lives
                .iter()
                .copied()
                .filter(|&i| {
                    let p = self.who(i);
                    p.student.is_none() && p.age > 27 && (p.job.is_some() || p.pension)
                })
                .max_by_key(|&i| (self.who(i).age, i));
            let owner = match (settled, shop.flatten()) {
                (Some(i), _) if r.chance(0.5) => Owner::Person(i),
                (_, Some(b)) if r.chance(0.35) => Owner::Person(b),
                _ => match r.below(10) {
                    0..5 if !rich.is_empty() => Owner::Person(rich[r.below(rich.len())]),
                    5 if kind == PlaceKind::Home => Owner::Town(town),
                    _ => Owner::Away(spread(&mut r)),
                },
            };
            // One roof, one owner, but for the flats people have bought.
            let owner = match self.land.places[place as usize].house {
                Some(h) if settled.is_none() || owner != Owner::Person(settled.unwrap_or(0)) => {
                    *roof.entry(h).or_insert(owner)
                }
                _ => owner,
            };
            let mut e = Estate {
                owner,
                rooms: if kind == PlaceKind::Home { 3 } else { 1 },
                rent,
                loan: 0,
                behind: 0,
                owed: 0,
                guests: 0,
            };
            if let Owner::Person(i) = owner {
                // The young have paid off little of it.
                let left = (0.95 - (self.who(i).age as f32 - 25.0) * 0.024).clamp(0.0, 0.9);
                e.loan = (e.value() as f32 * left) as i64;
                if self.who(i).home == Some(place) {
                    let h = &mut self.who_mut(i).heart;
                    h.guest = false;
                    if let Some(o) = h.partner {
                        self.who_mut(o).heart.guest = true;
                    }
                }
            }
            self.estates[place as usize] = Some(e);
        }
    }

    /// What `id` pays for a week at home. The owner and the owner's family pay nothing.
    pub fn rent_of(&self, id: Id) -> i64 {
        let Some(e) = self.who(id).home.and_then(|h| self.estate(h)) else {
            return 0;
        };
        match e.owner {
            Owner::Person(o) if o == id || self.partner(id) == Some(o) || self.kin(id, o) => 0,
            _ => e.rent,
        }
    }

    pub(crate) fn landlord(&self, place: PlaceId) -> Purse {
        self.estate(place)
            .map_or(Purse::Outside, |e| e.owner.purse())
    }

    /// How many sleep in each house, children too.
    pub(crate) fn roofs(&self) -> BTreeMap<PlaceId, usize> {
        let mut roofs = BTreeMap::new();
        for id in 0..self.beings.len() as Id {
            if self.is_person(id)
                && self.beings[id as usize].alive
                && let Some(h) = self.who(id).home
            {
                *roofs.entry(h).or_insert(0) += 1;
            }
        }
        for k in self.kids.iter().filter(|k| !k.gone) {
            if let Some(h) = k.with.and_then(|w| self.who(w).home) {
                *roofs.entry(h).or_insert(0) += 1;
            }
        }
        roofs
    }

    /// A room this person can pay for: cheap, not crowded, near what they do.
    pub(crate) fn free_room(&self, id: Id) -> Option<PlaceId> {
        let (p, town) = (self.who(id), self.beings[id as usize].town);
        let roofs = self.roofs();
        let near = if p.student.is_some() {
            self.land.in_town(town, PlaceKind::College).next()
        } else {
            p.job.map(|j| self.jobs[j as usize].place)
        };
        self.land
            .in_town(town, PlaceKind::Home)
            .filter_map(|h| {
                let e = self.estate(h)?;
                let taken = roofs.get(&h).copied().unwrap_or(0);
                if taken >= e.rooms as usize || p.money < e.rent * 3 / 2 {
                    return None;
                }
                let far = near.map_or(0.0, |n| {
                    let at = |p: PlaceId| self.land.places[p as usize].pos;
                    at(n).distance(at(h))
                });
                let bad = e.rent as f32 / 14_000.0 + taken as f32 * 0.25 + far / 700.0
                    // Those with money can be choosy.
                    + self.rough(h) * (0.5 + 1.5 * (p.money as f32 / 200_000.0).min(1.0));
                Some((h, bad))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .map(|h| h.0)
    }

    /// Once a week, when the people have paid: shops, banks, prices, sales.
    pub(crate) fn estate_week(&mut self, people: &[Id]) {
        let roofs = self.roofs();
        for place in 0..self.estates.len() as PlaceId {
            let Some(e) = self.estates[place as usize] else {
                continue;
            };
            let town = self.land.places[place as usize].town;
            if self.kind(place) == PlaceKind::Home {
                let lives = roofs.get(&place).copied().unwrap_or(0);
                let let_out = lives.min(e.rooms as usize) as i64 * e.rent;
                self.upkeep(place, let_out / 5);
            } else if self.kind(place) != PlaceKind::Studio {
                self.shop_rent(place);
            }
            self.bank_day(place);
            self.new_rent(place, town, &roofs);
        }
        self.studio_week(people);
        self.moving_week(people);
        for t in 0..self.land.towns.len() as u16 {
            self.sell_a_house(t, people);
            self.move_away(t, people);
        }
    }

    /// Roofs leak, and the town wants its share.
    fn upkeep(&mut self, place: PlaceId, cost: i64) {
        let from = self.landlord(place);
        let town = self.land.places[place as usize].town;
        self.pay(from, Purse::Outside, cost * 2 / 3);
        self.pay(from, Purse::Town(town), cost / 3);
    }

    fn shop_rent(&mut self, place: PlaceId) {
        let f = self.firm_at(place);
        let e = *self.deed(place);
        let open = self.firms[f].boss.is_some()
            || self
                .jobs
                .iter()
                .any(|j| j.place == place && j.holder.is_some());
        if !open || e.owner == self.firms[f].boss.map_or(BANK, Owner::Person) {
            return;
        }
        let due = e.rent * (1 + i64::from(e.owed));
        let from = Purse::Firm(f as u32);
        if self.firms[f].cash >= due {
            self.pay(from, e.owner.purse(), due);
            self.deed(place).owed = 0;
            self.upkeep(place, due / 5);
            return;
        }
        self.deed(place).owed += 1;
        if e.owed + 1 < PATIENCE {
            return;
        }
        // The lock is changed. What is in the till goes to the landlord.
        let boss = self.firms[f].boss;
        let left = self.firms[f].cash;
        self.pay(from, e.owner.purse(), left);
        self.deed(place).owed = 0;
        let staff: Vec<Id> = self
            .jobs
            .iter()
            .filter(|j| j.place == place)
            .filter_map(|j| j.holder)
            .collect();
        let who = boss.or(staff.first().copied());
        let Some(who) = who else { return };
        let why = self.beings[who as usize].threads.work;
        let event = self.note(What::WentUnder, who, None, Some(place), why, due);
        for s in staff {
            self.lose_job(s, What::LaidOff, event, 2);
        }
        self.firms[f].boss = None;
    }

    fn bank_day(&mut self, place: PlaceId) {
        let e = *self.deed(place);
        let Owner::Person(id) = e.owner else { return };
        if e.loan <= 0 {
            return;
        }
        let due = e.mortgage().min(e.loan);
        if self.who(id).money >= due {
            self.pay(Purse::Person(id), Purse::Outside, due);
            let d = self.deed(place);
            d.behind = d.behind.saturating_sub(1);
            // More than half of it is interest.
            d.loan -= due * 2 / 5;
            return;
        }
        self.deed(place).behind += 1;
        if e.behind + 1 < PATIENCE {
            return;
        }
        let why = self.beings[id as usize].threads.money;
        let event = self.note(What::Foreclosed, id, None, Some(place), why, e.loan);
        let d = self.deed(place);
        (d.owner, d.loan, d.behind) = (BANK, 0, 0);
        let b = &mut self.beings[id as usize];
        b.threads.money = event;
        if self.who(id).home == Some(place) {
            self.who_mut(id).home = None;
            self.beings[id as usize].threads.home = event;
        }
    }

    /// Empty rooms get cheaper. Where nothing is free, landlords ask for more.
    fn new_rent(&mut self, place: PlaceId, town: u16, roofs: &BTreeMap<PlaceId, usize>) {
        let e = *self.deed(place);
        let worth = self.worth_a_week(place);
        let home = self.kind(place) == PlaceKind::Home;
        let used = if home {
            roofs.get(&place).copied().unwrap_or(0)
        } else {
            usize::from(self.is_let(place) || self.firm(place).is_some_and(|f| f.boss.is_some()))
        };
        if used == 0 {
            self.deed(place).rent = (e.rent * 95 / 100).max(worth / 3);
            return;
        }
        // Looked at every eight weeks.
        if !(self.now / DAY / 7 + Time::from(place)).is_multiple_of(8) {
            return;
        }
        let (mut full, mut all) = (0, 0);
        for h in self.land.in_town(town, PlaceKind::Home) {
            all += self.estate(h).map_or(0, |e| e.rooms as usize);
            full += roofs.get(&h).copied().unwrap_or(0);
        }
        let tight = full as f32 / all.max(1) as f32;
        let greed = match e.owner {
            Owner::Person(o) => 1.3 - self.who(o).nature.kind,
            Owner::Town(_) => 0.2,
            Owner::Away(_) => 1.0,
        };
        let ask = if home {
            1.0 + (tight - 0.7) * greed * 0.5 - 0.3 * self.rough(place)
        } else {
            1.0 + 0.04 * greed
        };
        let rent = ((e.rent as f32 * ask.clamp(0.9, 1.2)) as i64)
            .clamp(worth / 3, (worth * 8 / 5).max(e.rent))
            / 100
            * 100;
        self.deed(place).rent = rent;
        if !home || rent * 100 < e.rent * 105 {
            return;
        }
        let owner = match e.owner {
            Owner::Person(o) => Some(o),
            _ => None,
        };
        let pays: Vec<Id> = (0..self.beings.len() as Id)
            .filter(|&i| self.is_person(i) && self.beings[i as usize].alive)
            .filter(|&i| self.who(i).home == Some(place) && self.rent_of(i) > 0)
            .collect();
        for i in pays {
            let event = self.note(What::RentRaised, i, owner, Some(place), 0, rent);
            self.beings[i as usize].threads.home = event;
            if self.who(i).job.is_some() && self.who(i).money < rent * 3 {
                self.beings[i as usize].threads.money = event;
            }
            if let Some(o) = owner {
                self.warm(i, o, -0.12, event);
            }
        }
    }

    /// At most one a week in each town: to live in, or to let.
    fn sell_a_house(&mut self, town: u16, people: &[Id]) {
        let owned: Vec<Id> = self
            .estates
            .iter()
            .flatten()
            .filter_map(|e| match e.owner {
                Owner::Person(i) => Some(i),
                _ => None,
            })
            .collect();
        let mut best: Option<(f32, Id, PlaceId)> = None;
        for &id in people {
            let b = &self.beings[id as usize];
            let p = self.who(id);
            if !b.alive
                || self.is_player(id)
                || b.town != town
                || p.jailed_until > self.now
                || p.student.is_some()
            {
                continue;
            }
            let has = owned.iter().filter(|&&o| o == id).count();
            let to_let = p.money > 6_000_000 && has < 12;
            if has > 0 && !to_let || !to_let && p.job.is_none() {
                continue;
            }
            for h in self.land.in_town(town, PlaceKind::Home) {
                let Some(e) = self.estate(h) else { continue };
                // People sell when they must, everybody else for the price.
                let theirs = matches!(e.owner, Owner::Person(_));
                let down = e.value() / if to_let { 4 } else { 20 };
                if theirs || p.money < down + 60_000 {
                    continue;
                }
                let lives = p.home == Some(h);
                let cheap = 14_000.0 / e.rent as f32;
                let wish = cheap
                    + f32::from(u8::from(lives)) * 0.6
                    + f32::from(u8::from(e.owner == BANK)) * 0.5
                    + p.nature.diligent * 0.3
                    + self.rng_peek(id + h, 1_000) as f32 * 0.0003;
                if best.is_none_or(|b| wish > b.0) {
                    best = Some((wish, id, h));
                }
            }
        }
        let Some((wish, id, place)) = best else {
            return;
        };
        if self.rng.chance((wish - 0.9).clamp(0.05, 0.5)) {
            self.purchase(id, place);
        }
    }

    /// `id` buys the place, with the bank. False without the money.
    pub(crate) fn purchase(&mut self, id: Id, place: PlaceId) -> bool {
        if self.price(id, place).is_none() {
            return false;
        }
        let e = *self.deed(place);
        let shop = self.kind(place) != PlaceKind::Home;
        let to_let = shop || self.who(id).money > 6_000_000 && self.who(id).home.is_some();
        let price = e.value();
        let down = self.pay(
            Purse::Person(id),
            e.owner.purse(),
            price / if to_let && !self.is_player(id) { 4 } else { 20 },
        );
        // The bank pays the rest.
        self.pay(Purse::Outside, e.owner.purse(), price - down);
        let d = self.deed(place);
        (d.owner, d.loan, d.behind) = (Owner::Person(id), price - down, 0);
        let why = self.beings[id as usize].threads.work;
        if to_let {
            self.note(What::BoughtToLet, id, None, Some(place), why, price);
            return true;
        }
        let event = self.note(What::BoughtHouse, id, None, Some(place), why, price);
        self.beings[id as usize].threads.home = event;
        let partner = self.partner(id);
        let old = self.who(id).home;
        let roof = self.lives(place);
        for x in [Some(id), partner].into_iter().flatten() {
            if self.who(x).home == old && (old == Some(place) || roof < 2) {
                self.who_mut(x).home = Some(place);
                self.who_mut(x).weeks_owed = 0;
                self.who_mut(x).heart.guest = x != id;
            }
        }
        true
    }

    /// Where there is no work for years, those with nothing to stay for take the bus.
    fn move_away(&mut self, town: u16, people: &[Id]) {
        let here = |&&i: &&Id| {
            let b = &self.beings[i as usize];
            b.alive && b.town == town && self.who(i).can_work()
        };
        let all = people.iter().filter(here).count();
        let idle: Vec<Id> = people
            .iter()
            .filter(here)
            .copied()
            .filter(|&i| self.who(i).job.is_none())
            .collect();
        if idle.len() * 12 < all {
            return;
        }
        let free = |i: Id| {
            let (b, p) = (&self.beings[i as usize], self.who(i));
            let ties = p.heart.partner.is_some()
                || self.kids.iter().any(|k| !k.gone && k.with == Some(i))
                || self.owned_by(i).next().is_some();
            b.trip.is_none()
                && !self.is_player(i)
                && b.act != Act::Heal
                && p.jailed_until < self.now
                && !ties
        };
        let goes = idle
            .into_iter()
            .filter(|&i| free(i) && self.who(i).money < 40_000)
            .min_by_key(|&i| (self.who(i).home.is_some(), self.who(i).money, i));
        let Some(id) = goes.filter(|_| self.rng.chance(0.4)) else {
            return;
        };
        if self.city.is_some() && self.leaves_for(id, Push::Idle) {
            return;
        }
        let at = self.beings[id as usize].at;
        let why = self.beings[id as usize].threads.work;
        self.note(What::LeftTown, id, None, None, why, 0);
        let money = self.who(id).money;
        self.pay(Purse::Person(id), Purse::Outside, money);
        let p = self.who_mut(id);
        (p.home, p.car, p.heart.date) = (None, None, None);
        let b = &mut self.beings[id as usize];
        b.alive = false;
        b.stamp += 1;
        self.land.places[at as usize].here.retain(|&o| o != id);
    }

    /// Houses go to the first heir, or to the town.
    pub(crate) fn pass_on(&mut self, from: Id, heir: Option<Id>, town: u16) {
        for e in self.estates.iter_mut().flatten() {
            if e.owner == Owner::Person(from) {
                e.owner = heir.map_or(Owner::Town(town), Owner::Person);
                if heir.is_none() {
                    // The town settles with the bank.
                    e.loan = 0;
                }
            }
        }
    }

    // ---- the college ----

    /// Young people who came to learn, in the houses round the college.
    pub(crate) fn students(&mut self, town: u16, houses: &[PlaceId]) {
        for i in 0..houses.len() * 3 {
            let years = self.rng.below(4) as Time;
            let left = (years * 48 + self.rng.below(48) as Time + 1) * DAY;
            self.student(town, Some(houses[i / 3]), left);
        }
    }

    fn student(&mut self, town: u16, home: Option<PlaceId>, stays: Time) -> Id {
        let id = self.person(town, home);
        let until = self.now + stays;
        let p = self.who_mut(id);
        p.age = (22u32.saturating_sub(stays / (48 * DAY))).max(18);
        (p.car, p.pension, p.student) = (None, false, Some(until));
        id
    }

    /// Those who are done look for work, and somebody new takes the seat.
    pub(crate) fn college_day(&mut self) {
        for id in 0..self.beings.len() as Id {
            if !self.is_person(id) || !self.beings[id as usize].alive {
                continue;
            }
            if self.who(id).student.is_none_or(|t| t > self.now) {
                continue;
            }
            let town = self.beings[id as usize].town;
            let place = self.land.in_town(town, PlaceKind::College).next();
            // What they leave with hangs on how much they did there.
            let learned = 0.25 + 0.4 * self.who(id).nature.diligent;
            let taught = [
                Trade::Desk,
                Trade::Researcher,
                Trade::Nurse,
                Trade::Mechanic,
                Trade::Officer,
                Trade::Clerk,
            ];
            let trade = taught[self.rng.below(taught.len())] as usize;
            let p = self.who_mut(id);
            p.student = None;
            p.skill[trade] = p.skill[trade].max(learned);
            let why = self.beings[id as usize].threads.home;
            let e = self.note(What::Graduated, id, None, place, why, trade as i64);
            self.beings[id as usize].threads.work = e;
            self.beings[id as usize].threads.money = e;
            let new = self.student(town, None, 4 * 48 * DAY);
            self.pay(Purse::Outside, Purse::Person(new), 60_000);
            let e = self.note(What::CameToStudy, new, None, place, 0, 0);
            self.beings[new as usize].threads = Threads {
                money: e,
                work: e,
                home: e,
                ..Threads::default()
            };
        }
    }
}
