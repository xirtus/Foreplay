//! The first market: food that is grown, caught, carried and eaten, and prices
//! and wages that move because of it.
//!
//! A town has a store of food, in meals. Farm hands fill it, most in spring and
//! summer; whoever fishes sells what the kitchen does not need. Everybody eats
//! from it. When the store runs low food gets dear, when it is full it gets
//! cheap, and when it is dear enough traders bring some from outside. A post
//! that nobody takes pays more each week, and one that many want pays less.

use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::nature::Season;
use crate::living::story::{EventId, What};
use crate::living::world::{Purse, World};
use serde::{Deserialize, Serialize};

/// Cents, when food costs what it usually does.
pub const MEAL_OUT: i64 = 1_400;
pub const GROCERIES: i64 = 650;
/// What a shop pays for one meal's worth of food.
pub const WHOLESALE: i64 = 290;

/// Days of food a town likes to have in store: most before the winter.
fn wanted(season: Season) -> f32 {
    match season {
        Season::Spring => 4.5,
        Season::Summer => 8.0,
        Season::Autumn => 12.0,
        Season::Winter => 8.0,
    }
}

/// Hours that are worked on a farm on a common day with every post filled.
const FARM_HOURS: f32 = 34.0;
/// Above this price traders find the town worth the drive.
const TRADERS: f32 = 1.4;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Market {
    /// Meals in store.
    pub food: f32,
    /// What food costs, as a multiple of the usual price.
    pub price: f32,
    /// Meals eaten in a day, lately.
    pub eaten: f32,
    today: f32,
    /// Meals one farm hand brings in, in an hour of a common season.
    yields: f32,
    /// What each trade pays, as a multiple of the usual wage.
    pub wage: [f32; Trade::COUNT],
    /// Traders can reach the town. A flood or a closed road stops them.
    pub open_road: bool,
    /// Food got dear in this event, and is dear still.
    pub dear: EventId,
}

impl Market {
    pub fn new(people: usize) -> Self {
        let eaten = people as f32 * 2.0;
        Self {
            food: eaten * wanted(Season::Spring),
            price: 1.0,
            eaten,
            today: 0.0,
            yields: eaten * 1.1 / FARM_HOURS,
            wage: [1.0; Trade::COUNT],
            open_road: true,
            dear: 0,
        }
    }

    /// Sets whether external traders and delivery trucks can reach this town.
    /// Returns `true` if road access changed.
    #[inline]
    pub fn set_road_access(&mut self, open: bool) -> bool {
        let changed = self.open_road != open;
        self.open_road = open;
        changed
    }

    /// Returns `true` when external traders and delivery trucks can reach this town.
    #[inline]
    #[must_use]
    pub const fn is_road_open(&self) -> bool {
        self.open_road
    }

    /// Moves the price toward what the store says it should be.
    fn reprice(&mut self, season: Season) {
        self.eaten += (self.today - self.eaten) * 0.15;
        self.today = 0.0;
        let days = self.food / self.eaten.max(1.0);
        let short = (1.0 - days / wanted(season)).clamp(-1.0, 1.0);
        self.price = (self.price * (0.12 * short).exp()).clamp(0.6, 4.0);
        // Without a reason to be dear or cheap it drifts back.
        self.price += (1.0 - self.price) * 0.04;
    }
}

impl World {
    pub fn meal_price(&self, town: u16) -> i64 {
        // Half of a meal out is the cooking.
        (MEAL_OUT as f32 * (0.5 + 0.5 * self.markets[town as usize].price)) as i64
    }

    pub fn food_price(&self, town: u16) -> i64 {
        (GROCERIES as f32 * self.markets[town as usize].price) as i64
    }

    pub fn wage(&self, town: u16, trade: Trade) -> i64 {
        (trade.wage() as f32 * self.markets[town as usize].wage[trade as usize]) as i64
    }

    fn farm(&self, town: u16) -> Option<Purse> {
        let place = self.land.in_town(town, PlaceKind::Farm).next()?;
        self.firm(place)?;
        Some(Purse::Firm(self.firm_at(place) as u32))
    }

    /// A shop takes one meal's worth of food out of the store and pays the farm
    /// for it. False when there is none.
    pub(crate) fn supply(&mut self, town: u16, shop: Purse) -> bool {
        let m = &mut self.markets[town as usize];
        if m.food < 1.0 {
            return false;
        }
        m.food -= 1.0;
        m.today += 1.0;
        let cost = (WHOLESALE as f32 * m.price) as i64;
        let farm = self.farm(town).unwrap_or(Purse::Outside);
        self.pay(shop, farm, cost);
        true
    }

    /// Farm work of so many hours.
    pub(crate) fn harvest(&mut self, town: u16, hours: f32) {
        let growth = self.season().growth();
        let m = &mut self.markets[town as usize];
        m.food += m.yields * hours * growth;
    }

    /// Somebody sells spare fish to the grocer.
    pub(crate) fn sell_fish(&mut self, id: Id, n: u32) {
        let town = self.beings[id as usize].town;
        let Some(shop) = self.land.in_town(town, PlaceKind::Grocery).next() else {
            return;
        };
        let cost = (WHOLESALE as f32 * self.markets[town as usize].price) as i64 * i64::from(n);
        let shop = Purse::Firm(self.firm_at(shop) as u32);
        let paid = self.pay(shop, Purse::Person(id), cost);
        if paid > 0 {
            self.markets[town as usize].food += n as f32;
        }
    }

    pub(crate) fn market_day(&mut self, town: u16) {
        let t = town as usize;
        let season = self.season();
        let m = &mut self.markets[t];
        let keep = m.eaten * wanted(season) * 1.4;
        let away = if m.open_road {
            let spare = (m.food - keep).max(0.0);
            m.food -= spare;
            // What the town does not need is sold away, cheaper.
            (spare * WHOLESALE as f32 * 0.8) as i64
        } else {
            0
        };
        let farm = self.farm(town).is_some();
        let m = &mut self.markets[t];
        if m.open_road && !farm {
            // In the middle of a city lorries fill the stores every night.
            m.food = m.food.max(keep);
        } else if m.open_road && m.price > TRADERS {
            m.food += m.eaten * (m.price - TRADERS + 0.5);
        }
        m.reprice(season);
        let (price, dear) = (m.price, m.dear);
        if away > 0
            && let Some(farm) = self.farm(town)
        {
            self.pay(Purse::Outside, farm, away);
        }
        let shop = self.land.in_town(town, PlaceKind::Grocery).next();
        let boss = shop.and_then(|p| self.firm(p)).and_then(|f| f.boss);
        let Some(who) = boss else { return };
        if dear == 0 && price > 1.35 {
            let cause = self.why_dear(town);
            let n = self.food_price(town);
            let e = self.note(What::FoodDear, who, None, shop, cause, n);
            self.markets[t].dear = e;
        } else if dear != 0 && price < 1.1 {
            self.note(
                What::FoodCheap,
                who,
                None,
                shop,
                dear,
                self.food_price(town),
            );
            self.markets[t].dear = 0;
        }
    }

    /// Hands lost at the farm not long ago, if that is what emptied the store.
    fn why_dear(&self, town: u16) -> EventId {
        let Some(farm) = self.land.in_town(town, PlaceKind::Farm).next() else {
            return 0;
        };
        let from = self.now.saturating_sub(14 * DAY);
        self.book
            .events
            .numbered()
            .rev()
            .take_while(|(_, e)| e.when >= from)
            .find(|(_, e)| {
                let short = matches!(e.what, What::Fired | What::LaidOff | What::MissedWork);
                e.place == Some(farm) && short
            })
            .map_or(0, |(i, _)| i)
    }

    /// Once a week: posts that stay empty pay more, crowded trades pay less.
    pub(crate) fn wage_day(&mut self) {
        #[derive(Clone, Copy, Debug, Default)]
        struct TradeBucket {
            posts: u32,
            empty: u32,
            able: u32,
            at: Option<PlaceId>,
        }

        let towns = self.land.towns.len().min(self.markets.len());
        if towns == 0 {
            return;
        }

        let needs = Trade::ALL.map(Trade::needs);
        let mut buckets = vec![[TradeBucket::default(); Trade::COUNT]; towns];

        // Single O(N) pass over beings to count idle eligible workers per (town, trade).
        for b in &self.beings {
            if !b.alive {
                continue;
            }
            let Soul::Person(pi) = b.soul else {
                continue;
            };
            let town = b.town as usize;
            if town >= towns {
                continue;
            }
            let p = &self.folk[pi as usize];
            if p.job.is_none() && p.can_work() && p.jailed_until <= self.now {
                let row = &mut buckets[town];
                for (ti, &need) in needs.iter().enumerate() {
                    if p.skill[ti] >= need {
                        row[ti].able = row[ti].able.saturating_add(1);
                    }
                }
            }
        }

        // Single O(J) pass over jobs to count posts, vacancies, and last empty workplace.
        for j in &self.jobs {
            let Some(place) = self.land.places.get(j.place as usize) else {
                continue;
            };
            let town = place.town as usize;
            if town >= towns {
                continue;
            }
            let slot = &mut buckets[town][j.trade as usize];
            slot.posts = slot.posts.saturating_add(1);
            if j.holder.is_none() {
                slot.empty = slot.empty.saturating_add(1);
                slot.at = Some(j.place);
            }
        }

        // O(T * Trade::COUNT) wage updates & chronicle notes in exact (town, trade) order.
        for (town, row) in buckets.iter().enumerate() {
            let town_u16 = town as u16;
            for trade in Trade::ALL {
                let ti = trade as usize;
                let bucket = row[ti];
                if bucket.posts == 0 {
                    continue;
                }
                let old = self.markets[town].wage[ti];
                let pull = 0.05 * (bucket.empty as f32 - bucket.able as f32 * 0.25)
                    / bucket.posts as f32;
                let new = old * (1.0 + pull.clamp(-0.03, 0.05));
                // What a trade is used to pulls it back a little.
                let new = (new + (1.0 - new) * 0.04).clamp(0.75, 1.5);
                self.markets[town].wage[ti] = new;
                // Every tenth more is news.
                if (new * 10.0 + 0.01).floor() > (old * 10.0 + 0.01).floor()
                    && new > 1.05
                    && let Some(place) = bucket.at
                    && let Some(boss) = self.firm(place).and_then(|f| f.boss)
                {
                    let pay = self.wage(town_u16, trade);
                    self.note(What::PaysMore, boss, None, Some(place), 0, pay);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy_wage_day(w: &mut World) {
        for town in 0..w.land.towns.len() as u16 {
            let idle: Vec<Id> = (0..w.beings.len() as Id)
                .filter(|&i| {
                    let b = &w.beings[i as usize];
                    b.alive && b.town == town && w.is_person(i) && {
                        let p = w.who(i);
                        p.job.is_none() && p.can_work() && p.jailed_until <= w.now
                    }
                })
                .collect();
            for trade in Trade::ALL {
                let (mut posts, mut empty, mut at) = (0, 0, None);
                for j in &w.jobs {
                    if j.trade == trade && w.land.places[j.place as usize].town == town {
                        posts += 1;
                        if j.holder.is_none() {
                            empty += 1;
                            at = Some(j.place);
                        }
                    }
                }
                if posts == 0 {
                    continue;
                }
                let able = idle
                    .iter()
                    .filter(|&&i| w.who(i).skill[trade as usize] >= trade.needs())
                    .count();
                let old = w.markets[town as usize].wage[trade as usize];
                let pull = 0.05 * (empty as f32 - able as f32 * 0.25) / posts as f32;
                let new = old * (1.0 + pull.clamp(-0.03, 0.05));
                let new = (new + (1.0 - new) * 0.04).clamp(0.75, 1.5);
                w.markets[town as usize].wage[trade as usize] = new;
                if (new * 10.0 + 0.01).floor() > (old * 10.0 + 0.01).floor()
                    && new > 1.05
                    && let Some(place) = at
                    && let Some(boss) = w.firm(place).and_then(|f| f.boss)
                {
                    let pay = w.wage(town, trade);
                    w.note(What::PaysMore, boss, None, Some(place), 0, pay);
                }
            }
        }
    }

    #[test]
    fn wage_day_single_pass_matches_legacy_scan_bit_for_bit() {
        let mut base = World::county(23, 4, 20);
        // Zero out unemployed skills in alternating residents so multiple trades cross
        // the +10% threshold and emit `What::PaysMore` chronicle events.
        for (idx, p) in base.folk.iter_mut().enumerate() {
            if p.job.is_none() && idx % 2 == 0 {
                p.skill = [0.0; Trade::COUNT];
            }
        }
        base.advance(2 * DAY);

        let mut fast = base.clone();
        let mut legacy = base;

        for round in 0..10 {
            fast.wage_day();
            legacy_wage_day(&mut legacy);

            assert_eq!(fast.markets.len(), legacy.markets.len());
            for (t, (fm, lm)) in fast.markets.iter().zip(&legacy.markets).enumerate() {
                for ti in 0..Trade::COUNT {
                    assert_eq!(
                        fm.wage[ti].to_bits(),
                        lm.wage[ti].to_bits(),
                        "round {round} town {t} trade {ti} wage bit mismatch"
                    );
                    assert!(fm.wage[ti].is_finite() && fm.wage[ti] >= 0.75 && fm.wage[ti] <= 1.5);
                }
            }

            let fast_events: Vec<_> = fast
                .book
                .events
                .iter()
                .filter(|e| e.what == What::PaysMore)
                .copied()
                .collect();
            let legacy_events: Vec<_> = legacy
                .book
                .events
                .iter()
                .filter(|e| e.what == What::PaysMore)
                .copied()
                .collect();
            assert_eq!(
                fast_events, legacy_events,
                "round {round} PaysMore chronicle mismatch"
            );
        }

        let pays_more_count = fast
            .book
            .events
            .iter()
            .filter(|e| e.what == What::PaysMore)
            .count();
        assert!(pays_more_count > 0, "expected at least one PaysMore event across 8 rounds");
    }

    #[test]
    fn market_set_road_access_tracks_state_transitions() {
        let mut m = Market::new(40);
        assert!(m.is_road_open());
        assert!(!m.set_road_access(true));
        assert!(m.set_road_access(false));
        assert!(!m.is_road_open());
        assert!(!m.set_road_access(false));
        assert!(m.set_road_access(true));
        assert!(m.is_road_open());
    }
}
