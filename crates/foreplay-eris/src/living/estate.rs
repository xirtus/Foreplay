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
use bevy_math::Vec2;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
struct TownWorth {
    city: f32,
    groceries: Vec<Vec2>,
    colleges: Vec<Vec2>,
}

#[derive(Debug)]
struct EstateWeekCtx {
    roofs: Vec<usize>,
    home_res_head: Vec<u32>,
    home_res_ids: Vec<Id>,
    town_worth: Vec<TownWorth>,
    town_tight: Vec<f32>,
    let_studio: Vec<bool>,
    has_staff: Vec<bool>,
}

#[derive(Clone, Copy, Debug)]
struct ForSaleHome {
    place: PlaceId,
    down_live: i64,
    down_let: i64,
    cheap: f32,
    bank_bonus: f32,
    home_ub: f32,
}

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

    fn town_worth(&self, town: u16) -> TownWorth {
        let mut homes = 0usize;
        let mut groceries = Vec::new();
        let mut colleges = Vec::new();
        if let Some(t) = self.land.towns.get(town as usize) {
            for place in t.places.clone() {
                let p = &self.land.places[place as usize];
                match p.kind {
                    PlaceKind::Home => homes += 1,
                    PlaceKind::Grocery => groceries.push(p.pos),
                    PlaceKind::College => colleges.push(p.pos),
                    _ => {}
                }
            }
        }
        TownWorth {
            city: 1.0 + (homes as f32 / 1_200.0).ln_1p(),
            groceries,
            colleges,
        }
    }

    /// The most a place can be worth for where it stands. A big city asks
    /// many times what a village does, for the same shop.
    fn worth_a_week(&self, place: PlaceId, tw: &TownWorth) -> i64 {
        let p = &self.land.places[place as usize];
        let base = match p.kind {
            PlaceKind::Home => {
                let away_g = tw
                    .groceries
                    .iter()
                    .map(|&pos| pos.distance(p.pos))
                    .fold(f32::MAX, f32::min);
                let away_c = tw
                    .colleges
                    .iter()
                    .map(|&pos| pos.distance(p.pos))
                    .fold(f32::MAX, f32::min);
                13_000.0
                    * self.land.towns[p.town as usize].worth
                    * (0.85 + 0.3 * (-away_g / 200.0).exp() + 0.35 * (-away_c / 150.0).exp())
            }
            PlaceKind::Mill => 110_000.0 * tw.city,
            PlaceKind::Farm => 45_000.0,
            PlaceKind::Studio => 8_000.0 * tw.city,
            PlaceKind::Lab => 80_000.0 * tw.city,
            PlaceKind::Garage => 55_000.0 * tw.city * tw.city,
            // Shops live off those who pass: 20,000 dollars a month and more
            // in the middle of a city.
            _ => 60_000.0 * tw.city * tw.city,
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
        let Some(town_places) = self.land.towns.get(town as usize).map(|t| t.places.clone()) else {
            return;
        };
        let tw = self.town_worth(town);
        let base_place = town_places.start;
        let place_count = town_places.end.saturating_sub(base_place) as usize;
        // Precompute the oldest settled resident per home in a single O(N) pass.
        let mut settled_at: Vec<Option<Id>> = vec![None; place_count];
        for &i in people {
            let p = self.who(i);
            if p.student.is_none()
                && p.age > 27
                && (p.job.is_some() || p.pension)
                && let Some(home) = p.home
                && home >= base_place
                && home < town_places.end
            {
                let slot = &mut settled_at[(home - base_place) as usize];
                if slot.is_none_or(|cur| (p.age, i) >= (self.who(cur).age, cur)) {
                    *slot = Some(i);
                }
            }
        }
        let mut roof = BTreeMap::new();
        for place in town_places {
            let kind = self.land.places[place as usize].kind;
            let shop = self.firm(place).filter(|f| !f.public).map(|f| f.boss);
            let studio = kind == PlaceKind::Studio;
            if kind != PlaceKind::Home && !studio && shop.is_none() {
                continue;
            }
            let rent = self.worth_a_week(place, &tw) * (92 + r.below(17) as i64) / 100;
            // Those with work and years behind them own where they live.
            let settled = settled_at[(place - base_place) as usize];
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
        for &id in &self.people {
            if self.beings[id as usize].alive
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
        let town_places = self.land.towns.get(town as usize)?.places.clone();
        let start = town_places.start;
        let end = town_places.end;
        let len = end.saturating_sub(start) as usize;
        if len == 0 {
            return None;
        }
        let any_affordable = self.land.in_town(town, PlaceKind::Home).any(|h| {
            self.estate(h)
                .is_some_and(|e| e.rooms > 0 && p.money >= e.rent * 3 / 2)
        });
        if !any_affordable {
            return None;
        }

        const STACK_CAP: usize = 256;
        let mut stack_buf = [0u32; STACK_CAP];
        let mut heap_buf = Vec::new();
        let taken: &mut [u32] = if len <= STACK_CAP {
            &mut stack_buf[..len]
        } else {
            heap_buf.resize(len, 0);
            &mut heap_buf
        };
        for &other in &self.people {
            if self.beings[other as usize].alive
                && let Some(h) = self.who(other).home
                && h >= start
                && h < end
            {
                taken[(h - start) as usize] += 1;
            }
        }
        for k in self.kids.iter().filter(|k| !k.gone) {
            if let Some(h) = k.with.and_then(|w| self.who(w).home)
                && h >= start
                && h < end
            {
                taken[(h - start) as usize] += 1;
            }
        }

        let near = if p.student.is_some() {
            self.land.in_town(town, PlaceKind::College).next()
        } else {
            p.job.map(|j| self.jobs[j as usize].place)
        };
        let near_pos = near.map(|n| self.land.places[n as usize].pos);
        // Those with money can be choosy.
        let choosy = 0.5 + 1.5 * (p.money as f32 / 200_000.0).min(1.0);
        self.land
            .in_town(town, PlaceKind::Home)
            .filter_map(|h| {
                let e = self.estate(h)?;
                let occ = taken[(h - start) as usize] as usize;
                if occ >= e.rooms as usize || p.money < e.rent * 3 / 2 {
                    return None;
                }
                let far = near_pos.map_or(0.0, |np| np.distance(self.land.places[h as usize].pos));
                let bad = e.rent as f32 / 14_000.0
                    + occ as f32 * 0.25
                    + far / 700.0
                    + self.rough(h) * choosy;
                Some((h, bad))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .map(|h| h.0)
    }

    fn build_estate_week_ctx(&self) -> EstateWeekCtx {
        let n_places = self.land.places.len().max(self.estates.len());
        let n_towns = self.land.towns.len();
        let mut roofs = vec![0usize; n_places];
        let mut res_count = vec![0u32; n_places];
        let mut adult_homes: Vec<(PlaceId, Id)> = Vec::with_capacity(self.people.len());
        for &id in &self.people {
            if self.beings[id as usize].alive
                && let Some(h) = self.who(id).home
                && (h as usize) < n_places
            {
                roofs[h as usize] += 1;
                res_count[h as usize] += 1;
                adult_homes.push((h, id));
            }
        }
        for k in self.kids.iter().filter(|k| !k.gone) {
            if let Some(h) = k.with.and_then(|w| self.who(w).home)
                && (h as usize) < n_places
            {
                roofs[h as usize] += 1;
            }
        }
        let mut home_res_head = vec![0u32; n_places + 1];
        for i in 0..n_places {
            home_res_head[i + 1] = home_res_head[i] + res_count[i];
        }
        let mut cursor = home_res_head[..n_places].to_vec();
        let mut home_res_ids = vec![0 as Id; adult_homes.len()];
        for (h, id) in adult_homes {
            let dst = cursor[h as usize] as usize;
            home_res_ids[dst] = id;
            cursor[h as usize] += 1;
        }

        let mut town_worth = Vec::with_capacity(n_towns);
        let mut town_tight = Vec::with_capacity(n_towns);
        for t in 0..n_towns as u16 {
            town_worth.push(self.town_worth(t));
            let (mut full, mut all) = (0usize, 0usize);
            for h in self.land.in_town(t, PlaceKind::Home) {
                all += self.estate(h).map_or(0, |e| e.rooms as usize);
                full += roofs[h as usize];
            }
            town_tight.push(full as f32 / all.max(1) as f32);
        }

        let mut let_studio = vec![false; n_places];
        for pr in &self.projects {
            if let Some(slot) = let_studio.get_mut(pr.place as usize) {
                *slot = true;
            }
        }
        let mut has_staff = vec![false; n_places];
        for j in &self.jobs {
            if j.holder.is_some()
                && let Some(slot) = has_staff.get_mut(j.place as usize)
            {
                *slot = true;
            }
        }

        EstateWeekCtx {
            roofs,
            home_res_head,
            home_res_ids,
            town_worth,
            town_tight,
            let_studio,
            has_staff,
        }
    }

    /// Once a week, when the people have paid: shops, banks, prices, sales.
    pub(crate) fn estate_week(&mut self, people: &[Id]) {
        let ctx = self.build_estate_week_ctx();
        for place in 0..self.estates.len() as PlaceId {
            let Some(e) = self.estates[place as usize] else {
                continue;
            };
            let town = self.land.places[place as usize].town;
            if self.kind(place) == PlaceKind::Home {
                let lives = ctx.roofs[place as usize];
                let let_out = lives.min(e.rooms as usize) as i64 * e.rent;
                self.upkeep(place, let_out / 5);
            } else if self.kind(place) != PlaceKind::Studio {
                self.shop_rent(place, ctx.has_staff[place as usize]);
            }
            self.bank_day(place);
            self.new_rent(place, town, &ctx);
        }
        self.studio_week(people);
        self.moving_week(people);
        let towns = self.land.towns.len();
        if towns == 0 {
            return;
        }
        let mut owned_count = vec![0u32; self.beings.len()];
        for e in self.estates.iter().flatten() {
            if let Owner::Person(i) = e.owner
                && let Some(slot) = owned_count.get_mut(i as usize)
            {
                *slot += 1;
            }
        }
        let mut has_kid = vec![false; self.beings.len()];
        for k in &self.kids {
            if !k.gone
                && let Some(w) = k.with
                && let Some(slot) = has_kid.get_mut(w as usize)
            {
                *slot = true;
            }
        }
        let mut town_people: Vec<Vec<Id>> = vec![Vec::new(); towns];
        for &id in people {
            let b = &self.beings[id as usize];
            if b.alive
                && let Some(bucket) = town_people.get_mut(b.town as usize)
            {
                bucket.push(id);
            }
        }
        for t in 0..towns as u16 {
            let tp = &town_people[t as usize];
            self.sell_a_house(t, tp, &mut owned_count);
            self.move_away(t, tp, &owned_count, &has_kid);
        }
    }

    /// Roofs leak, and the town wants its share.
    fn upkeep(&mut self, place: PlaceId, cost: i64) {
        let from = self.landlord(place);
        let town = self.land.places[place as usize].town;
        self.pay(from, Purse::Outside, cost * 2 / 3);
        self.pay(from, Purse::Town(town), cost / 3);
    }

    fn shop_rent(&mut self, place: PlaceId, has_staff: bool) {
        let f = self.firm_at(place);
        let e = *self.deed(place);
        let open = self.firms[f].boss.is_some() || has_staff;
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
        let staff: Vec<Id> = if has_staff {
            self.jobs
                .iter()
                .filter(|j| j.place == place)
                .filter_map(|j| j.holder)
                .collect()
        } else {
            Vec::new()
        };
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
    fn new_rent(&mut self, place: PlaceId, town: u16, ctx: &EstateWeekCtx) {
        let e = *self.deed(place);
        let home = self.kind(place) == PlaceKind::Home;
        let used = if home {
            ctx.roofs[place as usize]
        } else {
            usize::from(
                ctx.let_studio[place as usize]
                    || self.firm(place).is_some_and(|f| f.boss.is_some()),
            )
        };
        if used == 0 {
            let worth = self.worth_a_week(place, &ctx.town_worth[town as usize]);
            self.deed(place).rent = (e.rent * 95 / 100).max(worth / 3);
            return;
        }
        // Looked at every eight weeks.
        if !(self.now / DAY / 7 + Time::from(place)).is_multiple_of(8) {
            return;
        }
        let worth = self.worth_a_week(place, &ctx.town_worth[town as usize]);
        let tight = ctx.town_tight[town as usize];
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
        let start = ctx.home_res_head[place as usize] as usize;
        let end = ctx.home_res_head[place as usize + 1] as usize;
        let pays: Vec<Id> = ctx.home_res_ids[start..end]
            .iter()
            .copied()
            .filter(|&i| {
                self.beings[i as usize].alive
                    && self.who(i).home == Some(place)
                    && self.rent_of(i) > 0
            })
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
    fn sell_a_house(&mut self, town: u16, people: &[Id], owned_count: &mut [u32]) {
        let Some(town_places) = self.land.towns.get(town as usize).map(|t| t.places.clone()) else {
            return;
        };
        let mut for_sale = Vec::new();
        let mut min_down_live = i64::MAX;
        let mut min_down_let = i64::MAX;
        for h in self.land.in_town(town, PlaceKind::Home) {
            let Some(e) = self.estate(h) else { continue };
            // People sell when they must, everybody else for the price.
            if matches!(e.owner, Owner::Person(_)) {
                continue;
            }
            let val = e.value();
            let down_live = val / 20 + 60_000;
            let down_let = val / 4 + 60_000;
            min_down_live = min_down_live.min(down_live);
            min_down_let = min_down_let.min(down_let);
            let cheap = 14_000.0 / e.rent as f32;
            let bank_bonus = f32::from(u8::from(e.owner == BANK)) * 0.5;
            for_sale.push(ForSaleHome {
                place: h,
                down_live,
                down_let,
                cheap,
                bank_bonus,
                home_ub: cheap + bank_bonus,
            });
        }
        if for_sale.is_empty() {
            return;
        }
        for_sale.sort_by(|a, b| b.home_ub.total_cmp(&a.home_ub).then(a.place.cmp(&b.place)));
        let max_home_ub = for_sale[0].home_ub;

        let mut best: Option<(f32, usize, PlaceId, Id)> = None;
        for (buyer_idx, &id) in people.iter().enumerate() {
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
            let has = owned_count.get(id as usize).copied().unwrap_or(0) as usize;
            let to_let = p.money > 6_000_000 && has < 12;
            if has > 0 && !to_let || !to_let && p.job.is_none() {
                continue;
            }
            let min_down = if to_let { min_down_let } else { min_down_live };
            if p.money < min_down {
                continue;
            }
            let dil = p.nature.diligent * 0.3;
            if let Some((bw, _, _, _)) = best {
                let buyer_ub = max_home_ub + dil + 0.901 + (max_home_ub.abs() + dil.abs()) * 1e-5;
                if buyer_ub.is_finite() && bw.is_finite() && buyer_ub < bw {
                    continue;
                }
            }

            let own_home = p.home;
            if let Some(h) = own_home
                && town_places.contains(&h)
                && self.kind(h) == PlaceKind::Home
                && let Some(e) = self.estate(h)
                && !matches!(e.owner, Owner::Person(_))
            {
                let down = e.value() / if to_let { 4 } else { 20 };
                if p.money >= down + 60_000 {
                    let cheap = 14_000.0 / e.rent as f32;
                    let wish = cheap
                        + 0.6
                        + f32::from(u8::from(e.owner == BANK)) * 0.5
                        + dil
                        + self.rng_peek(id + h, 1_000) as f32 * 0.0003;
                    let better = match best {
                        None => true,
                        Some((bw, b_idx, b_h, _)) => {
                            wish > bw || (wish == bw && (buyer_idx, h) < (b_idx, b_h))
                        }
                    };
                    if better {
                        best = Some((wish, buyer_idx, h, id));
                    }
                }
            }

            for fs in &for_sale {
                if Some(fs.place) == own_home {
                    continue;
                }
                if let Some((bw, _, _, _)) = best {
                    let ub = fs.home_ub + dil + 0.301 + (fs.home_ub.abs() + dil.abs()) * 1e-5;
                    if ub.is_finite() && bw.is_finite() && ub < bw {
                        break;
                    }
                }
                let down_req = if to_let { fs.down_let } else { fs.down_live };
                if p.money < down_req {
                    continue;
                }
                let wish = fs.cheap
                    + 0.0
                    + fs.bank_bonus
                    + dil
                    + self.rng_peek(id + fs.place, 1_000) as f32 * 0.0003;
                let better = match best {
                    None => true,
                    Some((bw, b_idx, b_h, _)) => {
                        wish > bw || (wish == bw && (buyer_idx, fs.place) < (b_idx, b_h))
                    }
                };
                if better {
                    best = Some((wish, buyer_idx, fs.place, id));
                }
            }
        }
        let Some((wish, _, place, id)) = best else {
            return;
        };
        if self.rng.chance((wish - 0.9).clamp(0.05, 0.5))
            && self.purchase(id, place)
            && let Some(slot) = owned_count.get_mut(id as usize)
        {
            *slot += 1;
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
    fn move_away(&mut self, town: u16, people: &[Id], owned_count: &[u32], has_kid: &[bool]) {
        let mut all = 0usize;
        let mut idle_count = 0usize;
        let mut best: Option<((bool, i64, Id), Id)> = None;
        for &i in people {
            let b = &self.beings[i as usize];
            let p = self.who(i);
            if !b.alive || b.town != town || !p.can_work() {
                continue;
            }
            all += 1;
            if p.job.is_some() {
                continue;
            }
            idle_count += 1;
            if p.money >= 40_000
                || b.trip.is_some()
                || self.is_player(i)
                || b.act == Act::Heal
                || p.jailed_until >= self.now
                || p.heart.partner.is_some()
                || has_kid.get(i as usize).copied().unwrap_or(false)
                || owned_count.get(i as usize).copied().unwrap_or(0) > 0
            {
                continue;
            }
            let key = (p.home.is_some(), p.money, i);
            if best.is_none_or(|(bk, _)| key < bk) {
                best = Some((key, i));
            }
        }
        if idle_count * 12 < all {
            return;
        }
        let Some(id) = best.map(|(_, i)| i).filter(|_| self.rng.chance(0.4)) else {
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
        let count = self.people.len();
        for idx in 0..count {
            let id = self.people[idx];
            if !self.beings[id as usize].alive {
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

#[cfg(test)]
mod linear_tests {
    use super::*;
    use crate::living::land::{Land, Town};

    fn naive_worth_a_week(w: &World, place: PlaceId) -> i64 {
        let p = &w.land.places[place as usize];
        let away = |k: PlaceKind| {
            w.land
                .in_town(p.town, k)
                .map(|o| w.land.places[o as usize].pos.distance(p.pos))
                .fold(f32::MAX, f32::min)
        };
        let homes = w.land.in_town(p.town, PlaceKind::Home).count() as f32;
        let city = 1.0 + (homes / 1_200.0).ln_1p();
        let base = match p.kind {
            PlaceKind::Home => {
                13_000.0
                    * w.land.towns[p.town as usize].worth
                    * (0.85
                        + 0.3 * (-away(PlaceKind::Grocery) / 200.0).exp()
                        + 0.35 * (-away(PlaceKind::College) / 150.0).exp())
            }
            PlaceKind::Mill => 110_000.0 * city,
            PlaceKind::Farm => 45_000.0,
            PlaceKind::Studio => 8_000.0 * city,
            PlaceKind::Lab => 80_000.0 * city,
            PlaceKind::Garage => 55_000.0 * city * city,
            _ => 60_000.0 * city * city,
        };
        (base * (1.0 - 0.35 * w.rough(place))) as i64 / 100 * 100
    }

    fn naive_free_room(w: &World, id: Id) -> Option<PlaceId> {
        let (p, town) = (w.who(id), w.beings[id as usize].town);
        let roofs = w.roofs();
        let near = if p.student.is_some() {
            w.land.in_town(town, PlaceKind::College).next()
        } else {
            p.job.map(|j| w.jobs[j as usize].place)
        };
        w.land
            .in_town(town, PlaceKind::Home)
            .filter_map(|h| {
                let e = w.estate(h)?;
                let taken = roofs.get(&h).copied().unwrap_or(0);
                if taken >= e.rooms as usize || p.money < e.rent * 3 / 2 {
                    return None;
                }
                let far = near.map_or(0.0, |n| {
                    let at = |p: PlaceId| w.land.places[p as usize].pos;
                    at(n).distance(at(h))
                });
                let bad = e.rent as f32 / 14_000.0
                    + taken as f32 * 0.25
                    + far / 700.0
                    + w.rough(h) * (0.5 + 1.5 * (p.money as f32 / 200_000.0).min(1.0));
                Some((h, bad))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .map(|h| h.0)
    }

    fn naive_estate_week(w: &mut World, people: &[Id]) {
        let roofs = w.roofs();
        for place in 0..w.estates.len() as PlaceId {
            let Some(e) = w.estates[place as usize] else {
                continue;
            };
            let town = w.land.places[place as usize].town;
            if w.kind(place) == PlaceKind::Home {
                let lives = roofs.get(&place).copied().unwrap_or(0);
                let let_out = lives.min(e.rooms as usize) as i64 * e.rent;
                w.upkeep(place, let_out / 5);
            } else if w.kind(place) != PlaceKind::Studio {
                let has_staff = w
                    .jobs
                    .iter()
                    .any(|j| j.place == place && j.holder.is_some());
                w.shop_rent(place, has_staff);
            }
            w.bank_day(place);

            // Original `new_rent`.
            let e = *w.deed(place);
            let worth = naive_worth_a_week(w, place);
            let home = w.kind(place) == PlaceKind::Home;
            let used = if home {
                roofs.get(&place).copied().unwrap_or(0)
            } else {
                usize::from(w.is_let(place) || w.firm(place).is_some_and(|f| f.boss.is_some()))
            };
            if used == 0 {
                w.deed(place).rent = (e.rent * 95 / 100).max(worth / 3);
                continue;
            }
            if !(w.now / DAY / 7 + Time::from(place)).is_multiple_of(8) {
                continue;
            }
            let (mut full, mut all) = (0, 0);
            for h in w.land.in_town(town, PlaceKind::Home) {
                all += w.estate(h).map_or(0, |e| e.rooms as usize);
                full += roofs.get(&h).copied().unwrap_or(0);
            }
            let tight = full as f32 / all.max(1) as f32;
            let greed = match e.owner {
                Owner::Person(o) => 1.3 - w.who(o).nature.kind,
                Owner::Town(_) => 0.2,
                Owner::Away(_) => 1.0,
            };
            let ask = if home {
                1.0 + (tight - 0.7) * greed * 0.5 - 0.3 * w.rough(place)
            } else {
                1.0 + 0.04 * greed
            };
            let rent = ((e.rent as f32 * ask.clamp(0.9, 1.2)) as i64)
                .clamp(worth / 3, (worth * 8 / 5).max(e.rent))
                / 100
                * 100;
            w.deed(place).rent = rent;
            if !home || rent * 100 < e.rent * 105 {
                continue;
            }
            let owner = match e.owner {
                Owner::Person(o) => Some(o),
                _ => None,
            };
            let pays: Vec<Id> = (0..w.beings.len() as Id)
                .filter(|&i| w.is_person(i) && w.beings[i as usize].alive)
                .filter(|&i| w.who(i).home == Some(place) && w.rent_of(i) > 0)
                .collect();
            for i in pays {
                let event = w.note(What::RentRaised, i, owner, Some(place), 0, rent);
                w.beings[i as usize].threads.home = event;
                if w.who(i).job.is_some() && w.who(i).money < rent * 3 {
                    w.beings[i as usize].threads.money = event;
                }
                if let Some(o) = owner {
                    w.warm(i, o, -0.12, event);
                }
            }
        }
        w.studio_week(people);
        w.moving_week(people);
        for town in 0..w.land.towns.len() as u16 {
            // Original `sell_a_house`.
            let owned: Vec<Id> = w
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
                let b = &w.beings[id as usize];
                let p = w.who(id);
                if !b.alive
                    || w.is_player(id)
                    || b.town != town
                    || p.jailed_until > w.now
                    || p.student.is_some()
                {
                    continue;
                }
                let has = owned.iter().filter(|&&o| o == id).count();
                let to_let = p.money > 6_000_000 && has < 12;
                if has > 0 && !to_let || !to_let && p.job.is_none() {
                    continue;
                }
                for h in w.land.in_town(town, PlaceKind::Home) {
                    let Some(e) = w.estate(h) else { continue };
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
                        + w.rng_peek(id + h, 1_000) as f32 * 0.0003;
                    if best.is_none_or(|b| wish > b.0) {
                        best = Some((wish, id, h));
                    }
                }
            }
            if let Some((wish, id, place)) = best
                && w.rng.chance((wish - 0.9).clamp(0.05, 0.5))
            {
                w.purchase(id, place);
            }

            // Original `move_away`.
            let here = |&&i: &&Id| {
                let b = &w.beings[i as usize];
                b.alive && b.town == town && w.who(i).can_work()
            };
            let all = people.iter().filter(here).count();
            let idle: Vec<Id> = people
                .iter()
                .filter(here)
                .copied()
                .filter(|&i| w.who(i).job.is_none())
                .collect();
            if idle.len() * 12 < all {
                continue;
            }
            let free = |i: Id| {
                let (b, p) = (&w.beings[i as usize], w.who(i));
                let ties = p.heart.partner.is_some()
                    || w.kids.iter().any(|k| !k.gone && k.with == Some(i))
                    || w.owned_by(i).next().is_some();
                b.trip.is_none()
                    && !w.is_player(i)
                    && b.act != Act::Heal
                    && p.jailed_until < w.now
                    && !ties
            };
            let goes = idle
                .into_iter()
                .filter(|&i| free(i) && w.who(i).money < 40_000)
                .min_by_key(|&i| (w.who(i).home.is_some(), w.who(i).money, i));
            let Some(id) = goes.filter(|_| w.rng.chance(0.4)) else {
                continue;
            };
            if w.city.is_some() && w.leaves_for(id, Push::Idle) {
                continue;
            }
            let at = w.beings[id as usize].at;
            let why = w.beings[id as usize].threads.work;
            w.note(What::LeftTown, id, None, None, why, 0);
            let money = w.who(id).money;
            w.pay(Purse::Person(id), Purse::Outside, money);
            let p = w.who_mut(id);
            (p.home, p.car, p.heart.date) = (None, None, None);
            let b = &mut w.beings[id as usize];
            b.alive = false;
            b.stamp += 1;
            w.land.places[at as usize].here.retain(|&o| o != id);
        }
    }

    fn assert_worlds_estate_exact(a: &World, b: &World) {
        assert_eq!(a.all_money(), b.all_money());
        assert_eq!(a.estates.len(), b.estates.len());
        for (ea, eb) in a.estates.iter().zip(&b.estates) {
            let key = |e: &Option<Estate>| {
                e.map(|x| (x.owner, x.rooms, x.rent, x.loan, x.behind, x.owed, x.guests))
            };
            assert_eq!(key(ea), key(eb));
        }
        assert_eq!(a.beings.len(), b.beings.len());
        for (ba, bb) in a.beings.iter().zip(&b.beings) {
            assert_eq!(
                (ba.alive, ba.at, ba.town, ba.threads.home, ba.threads.money),
                (bb.alive, bb.at, bb.town, bb.threads.home, bb.threads.money)
            );
        }
        assert_eq!(a.folk.len(), b.folk.len());
        for (pa, pb) in a.folk.iter().zip(&b.folk) {
            assert_eq!(
                (pa.money, pa.home, pa.weeks_owed, pa.car),
                (pb.money, pb.home, pb.weeks_owed, pb.car)
            );
        }
        assert_eq!(a.book.events.len(), b.book.events.len());
        for (ea, eb) in a.book.events.iter().zip(b.book.events.iter()) {
            assert_eq!(ea, eb);
        }
    }

    #[test]
    fn free_room_and_worth_a_week_match_naive_across_multi_town() {
        let mut w = World::county(5, 3, 28);
        w.advance(45 * DAY);
        for t in 0..w.land.towns.len() as u16 {
            let tw = w.town_worth(t);
            for place in w.land.towns[t as usize].places.clone() {
                assert_eq!(
                    w.worth_a_week(place, &tw),
                    naive_worth_a_week(&w, place),
                    "worth_a_week mismatch at town {t} place {place}"
                );
            }
        }
        let living: Vec<Id> = (0..w.beings.len() as Id)
            .filter(|&i| w.is_person(i) && w.beings[i as usize].alive)
            .collect();
        for &id in &living {
            assert_eq!(
                w.free_room(id),
                naive_free_room(&w, id),
                "free_room mismatch for person {id}"
            );
        }
        // Check broke fast-reject and wealthy choosy edge cases.
        if let Some(&broke) = living.first() {
            w.who_mut(broke).money = 0;
            assert_eq!(w.free_room(broke), naive_free_room(&w, broke));
            assert_eq!(w.free_room(broke), None);
        }
        if let Some(&rich) = living.last() {
            w.who_mut(rich).money = 8_000_000;
            assert_eq!(w.free_room(rich), naive_free_room(&w, rich));
        }
    }

    #[test]
    fn estate_week_bit_exact_parity_with_naive_reference() {
        let mut fast = World::county(7, 3, 24);
        fast.advance(90 * DAY);
        let people: Vec<Id> = fast
            .people
            .iter()
            .copied()
            .filter(|&i| fast.beings[i as usize].alive)
            .collect();
        let mut naive = fast.clone();

        fast.estate_week(&people);
        naive_estate_week(&mut naive, &people);
        assert_worlds_estate_exact(&fast, &naive);

        // Advancing both worlds proves RNG state remained bit-identical.
        fast.advance(14 * DAY);
        naive.advance(14 * DAY);
        assert_worlds_estate_exact(&fast, &naive);
    }

    #[test]
    fn empty_and_degenerate_towns_do_not_panic() {
        let mut empty = World::empty(Land::default(), 1);
        empty.estate_week(&[]);
        empty.deeds(0, &[], 99);
        assert!(empty.estates.is_empty());

        let mut land = Land::default();
        land.towns.push(Town {
            name: "Nowhere".into(),
            worth: 1.0,
            places: 0..0,
        });
        let mut deg = World::empty(land, 2);
        deg.deeds(0, &[], 77);
        deg.estate_week(&[]);
        assert!(deg.estates.is_empty());
    }
}
