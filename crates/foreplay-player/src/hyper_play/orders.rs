// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_CH_Vendor::Get Buy Amount By Trade Type (selector 511)
//! and Get Amount Buyer Can Buy, plus AC_Crafting quantity actions. Keep both inventories and event credit atomic.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum Mode {
    Trade(usize, bool),
    Storage(usize, bool),
    Craft(Option<usize>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Order {
    mode: Mode,
    key: [u8; 24],
    custom: u32,
}

const OPTIONS: [&str; 6] = ["One", "Five", "Ten", "Stack", "All of type", "Custom"];

impl Order {
    fn id(&self) -> &str {
        std::str::from_utf8(&self.key).unwrap_or_default()
    }
    pub(super) fn len(self) -> usize {
        match self.mode {
            Mode::Trade(..) | Mode::Storage(..) => OPTIONS.len(),
            Mode::Craft(_) => 5,
        }
    }
    pub(super) fn storage(self) -> bool {
        matches!(self.mode, Mode::Storage(..))
    }
    fn seller<'a>(&self, s: &'a PlayState) -> Option<&'a Inventory> {
        match self.mode {
            Mode::Trade(_, true) | Mode::Storage(_, true) => Some(&s.hero.bag),
            Mode::Trade(i, false) => s.shops.get(&i),
            Mode::Storage(i, false) => s.chests.get(&i),
            Mode::Craft(_) => None,
        }
    }
    fn stock(&self, s: &PlayState) -> u32 {
        self.seller(s).map_or(0, |seller| seller.count(self.id()))
    }
    fn limit(&self, s: &PlayState) -> u32 {
        match self.mode {
            Mode::Trade(..) | Mode::Storage(..) => self.stock(s).min(10000),
            Mode::Craft(_) => s.book.recipes.get(self.id()).map_or(0, |r| r.queue),
        }
    }
    pub(super) fn valid(&self, s: &PlayState) -> bool {
        if !(1..=self.limit(s)).contains(&self.custom) {
            return false;
        }
        match self.mode {
            Mode::Storage(i, _) => {
                s.chests.contains_key(&i) && s.book.items.contains_key(self.id())
            }
            Mode::Trade(i, sell) => {
                s.shops.contains_key(&i)
                    && s.play.items.get(self.id()).is_some_and(|it| it.sell)
                    && s.book
                        .items
                        .get(self.id())
                        .is_some_and(|it| it.trade.contains_key(if sell { "sell" } else { "buy" }))
            }
            Mode::Craft(i) => {
                s.queue_available(i).is_ok()
                    && i.is_none_or(|v| {
                        matches!(s.objects.get(v).map(|obj| &obj.kind), Some(Kind::Bench(_)))
                    })
                    && s.book.recipes.get(self.id()).is_some_and(|r| {
                        s.hero.knows(&s.book, self.id())
                            && (r.stations.is_empty()
                                || r.stations.iter().any(|v| v == s.station(i)))
                    })
            }
        }
    }
    fn quantity(&self, index: usize) -> Quantity {
        match index {
            0 => Quantity::One,
            1 => Quantity::Five,
            2 => Quantity::Ten,
            3 => Quantity::All,
            _ => Quantity::Custom(self.custom),
        }
    }
    fn amount(&self, s: &PlayState, index: usize) -> u32 {
        match index {
            0 => 1,
            1 => 5,
            2 => 10,
            3 => self
                .seller(s)
                .and_then(|seller| seller.slots.iter().find(|v| v.item_id == self.id()))
                .map_or(0, |v| v.quantity),
            4 => self.stock(s),
            _ => self.custom,
        }
    }
    pub(super) fn rows(&self, s: &PlayState) -> Vec<(String, String)> {
        if let Mode::Storage(i, deposit) = self.mode {
            let mut rows = vec![(
                if deposit {
                    "Store quantity"
                } else {
                    "Withdraw quantity"
                }
                .into(),
                s.label(self.id()),
            )];
            for (j, label) in OPTIONS.iter().enumerate() {
                let amount = self.amount(s, j);
                let mut to = if deposit {
                    s.chests[&i].clone()
                } else {
                    s.hero.bag.clone()
                };
                let detail = if amount > self.stock(s) || amount > 10000 {
                    format!("Available {}", self.stock(s))
                } else if to.add_item(self.id(), amount, &s.book.catalog).is_err() {
                    "No space".into()
                } else {
                    format!(
                        "{} left / {} held",
                        self.stock(s) - amount,
                        to.count(self.id())
                    )
                };
                rows.push((
                    format!(
                        "{}{} {label} ×{amount}",
                        if j == s.cursor { ">" } else { " " },
                        j + 1
                    ),
                    detail,
                ));
            }
            return rows;
        }
        let Mode::Trade(shop, sell) = self.mode else {
            let r = &s.book.recipes[self.id()];
            let mut rows = vec![(
                "Craft".into(),
                s.label(r.output.id.as_deref().unwrap_or("")),
            )];
            let Mode::Craft(bench) = self.mode else {
                unreachable!()
            };
            let forecast = s.after_orders(bench).ok();
            let max = guidance::requirements(r)
                .into_iter()
                .filter_map(|(id, n)| {
                    forecast
                        .as_ref()
                        .map_or(0, |h| h.bag.count(id))
                        .checked_div(n)
                })
                .min()
                .unwrap_or(r.queue)
                .min(r.queue);
            for (j, (label, n)) in [
                ("One", 1),
                ("Five", 5),
                ("Ten", 10),
                ("All", max),
                ("Custom", self.custom),
            ]
            .into_iter()
            .enumerate()
            {
                let detail = if n > r.queue {
                    format!("Limit {}", r.queue)
                } else if n == 0 || n > max {
                    "Need supplies".into()
                } else if s.unlit(bench) {
                    "Station off".into()
                } else {
                    format!(
                        "{} items / {:.1}s",
                        r.output.quantity.saturating_mul(n),
                        r.seconds * f64::from(n)
                    )
                };
                rows.push((
                    format!(
                        "{}{} {label} ×{n}",
                        if j == s.cursor { ">" } else { " " },
                        j + 1
                    ),
                    detail,
                ));
            }
            return rows;
        };
        let price = &s.book.items[self.id()].trade[if sell { "sell" } else { "buy" }];
        let unit = s.unit_price(self.id(), sell);
        let currency = price.id.as_deref().unwrap_or("");
        let funds = if sell { &s.shops[&shop] } else { &s.hero.bag }.count(currency);
        let mut rows = vec![(
            if sell {
                "Sell quantity"
            } else {
                "Buy quantity"
            }
            .into(),
            format!("{} ×{}", s.label(self.id()), self.stock(s)),
        )];
        for (i, name) in OPTIONS.iter().enumerate() {
            let n = self.amount(s, i);
            let cost = u64::from(unit) * u64::from(n);
            let detail = if unit == 0 || n > self.stock(s) || n > 10000 {
                "Unavailable".into()
            } else if cost > u64::from(funds) {
                format!("{cost} / {funds} available")
            } else {
                format!("{cost} {}", s.label(currency))
            };
            rows.push((
                format!(
                    "{}{} {name} ×{n}",
                    if i == s.cursor { ">" } else { " " },
                    i + 1
                ),
                detail,
            ));
        }
        rows
    }
}
impl PlayState {
    pub(super) fn order_input(&mut self, feet: Vec3, input: PlayInput) -> bool {
        let Menu::Order(mut o) = self.menu else {
            return false;
        };
        let owner = match o.mode {
            Mode::Trade(i, _) | Mode::Storage(i, _) => Some(i),
            Mode::Craft(i) => i,
        };
        if owner.is_some_and(|i| feet.distance_squared(self.objects[i].pos) > 9.) {
            self.menu(Menu::Walk);
            return true;
        }
        if input.back || !o.valid(self) {
            self.return_to_list(&o);
            return true;
        }
        if input.single && (input.previous || input.next) {
            self.cursor = o.len() - 1;
            o.custom = if input.next {
                (o.custom + 1).min(o.limit(self))
            } else {
                o.custom.saturating_sub(1).max(1)
            };
            self.menu = Menu::Order(o);
            return true;
        }
        if input.next {
            self.cursor = (self.cursor + 1) % o.len();
        }
        if input.previous {
            self.cursor = (self.cursor + o.len() - 1) % o.len();
        }
        if let Some(n) = input.selected {
            if !(1..=o.len()).contains(&usize::from(n)) {
                return true;
            }
            self.cursor = usize::from(n - 1);
        }
        if input.confirm || input.use_object || input.selected.is_some() {
            let result = match o.mode {
                Mode::Storage(i, deposit) => {
                    self.move_stock(i, deposit, o.id(), o.amount(self, self.cursor))
                }
                Mode::Trade(i, sell) => self.trade(i, sell, o.id(), o.amount(self, self.cursor)),
                Mode::Craft(i) => self.start_work(i, o.id(), o.quantity(self.cursor)),
            };
            match result {
                Ok(()) => self.return_to_list(&o),
                Err(e) => self.message(e),
            }
        }
        true
    }
    fn return_to_list(&mut self, o: &Order) {
        self.menu(match o.mode {
            Mode::Trade(i, sell) => Menu::Market(i, sell),
            Mode::Storage(i, d) => Menu::Storage(i, d),
            Mode::Craft(i) => Menu::Craft(i),
        });
        self.cursor = self.choices().iter().position(|k| k == o.id()).unwrap_or(0);
    }
    pub(super) fn transfer_order(
        &mut self,
        i: usize,
        deposit: bool,
        id: &str,
    ) -> Result<(), String> {
        let o = Order {
            mode: Mode::Storage(i, deposit),
            key: id.as_bytes().try_into().map_err(|_| "Invalid item")?,
            custom: 1,
        };
        if !o.valid(self) {
            return Err("No item".into());
        }
        self.menu(Menu::Order(o));
        Ok(())
    }
    pub(super) fn move_stock(
        &mut self,
        i: usize,
        deposit: bool,
        id: &str,
        amount: u32,
    ) -> Result<(), String> {
        let mut candidate = self.hero.clone();
        let mut chest = self.chests[&i].clone();
        let (from, to) = if deposit {
            (&mut candidate.bag, &mut chest)
        } else {
            (&mut chest, &mut candidate.bag)
        };
        if amount == 0 {
            return Err("Item unavailable".into());
        }
        from.remove_item(id, amount).map_err(|e| e.to_string())?;
        to.add_item(id, amount, &self.book.catalog)
            .map_err(|e| e.to_string())?;
        let before = std::mem::replace(&mut self.hero, candidate);
        if !deposit && let Err(e) = self.item_event(Task::Collect, id, amount) {
            self.hero = before;
            return Err(e);
        }
        let empty = if deposit {
            self.hero.bag.count(id) == 0
        } else {
            chest.count(id) == 0
        };
        self.food.transfer(id, self.objects[i].node, deposit, empty);
        self.chests.insert(i, chest);
        self.message(format!(
            "{} {amount} x {}",
            if deposit { "Stored" } else { "Took" },
            self.label(id)
        ));

        Ok(())
    }
    pub(super) fn batch_order(&mut self, i: Option<usize>, id: &str) -> Result<(), String> {
        let order = Order {
            mode: Mode::Craft(i),
            key: id.as_bytes().try_into().map_err(|_| "Invalid recipe")?,
            custom: 1,
        };
        if !order.valid(self) {
            return Err("Recipe unavailable".into());
        }
        self.menu(Menu::Order(order));
        Ok(())
    }
    pub(super) fn start_work(
        &mut self,
        i: Option<usize>,
        id: &str,
        q: Quantity,
    ) -> Result<(), String> {
        if self.unlit(i) {
            return Err("Station off / K to ignite with stored fuel".into());
        }
        let seconds = self.book.recipes[id].seconds;
        let mut preview = self.after_orders(i)?;
        let batches = preview.craft(
            &self.book,
            id,
            q,
            Some(self.station(i)),
            seconds * f64::from(self.book.recipes[id].queue),
        )?;
        let mut job = Work {
            per_batch: batches > 1 && self.station_stock(i) && !self.queue.aggregate_stock,
            held: Vec::new(),
            retry: 0,
            bench: i,
            recipe: id.into(),
            ticks: ((seconds * 120. * f64::from(batches)).ceil() as u32).max(1),
            batches,
        };
        self.reserve_stock(&mut job)?;
        if self.work.is_none() {
            self.work = Some(job);
            self.message(format!("Crafting {batches} batch(es)"));
        } else {
            self.queue.waiting.push(job);
            self.message(format!("Queued order {}", 1 + self.queue.waiting.len()));
        }

        if self.station_stock(i) && self.menu == Menu::Craft(i) {
            self.cursor = self.choices().iter().position(|k| k == id).unwrap_or(0);
        }
        Ok(())
    }
    pub(super) fn merchant(
        &mut self,
        i: usize,
        sell: bool,
        id: &str,
        quantity: bool,
    ) -> Result<(), String> {
        if quantity {
            let key = id.as_bytes().try_into().map_err(|_| "Invalid offer")?;
            let order = Order {
                mode: Mode::Trade(i, sell),
                key,
                custom: 1,
            };
            if !order.valid(self) {
                return Err("Offer unavailable".into());
            }
            self.menu(Menu::Order(order));
            Ok(())
        } else {
            self.trade(i, sell, id, 1)
        }
    }
    fn trade(&mut self, i: usize, sell: bool, id: &str, n: u32) -> Result<(), String> {
        let before = self.hero.clone();
        let old = self.shops.get(&i).ok_or("No merchant")?.clone();
        let side = if sell { Trade::Sell } else { Trade::Buy };
        let rate = self.trade_rate(id, sell);
        self.hero.trade_at(
            &self.book,
            &self.play,
            self.shops.get_mut(&i).ok_or("No merchant")?,
            id,
            (side, n),
            rate,
        )?;
        if !sell && let Err(e) = self.item_event(Task::Collect, id, n) {
            self.shops.insert(i, old);
            self.hero = before;
            return Err(e);
        }
        let action = if sell { "Sold" } else { "Bought" };
        let label = self.label(id);
        self.message(if n == 1 {
            format!("{action} {label}")
        } else {
            format!("{action} {n} x {label}")
        });
        Ok(())
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn order_validation_and_limited_funds() {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = Project::mount(&dir).unwrap();
    let scene = project
        .instantiate(project.resolve("LI_Vendors").unwrap())
        .unwrap()
        .scene;
    let mut s = PlayState::load(&dir, &scene).unwrap();
    let (i, id) = s
        .shops
        .iter()
        .find_map(|(&i, bag)| {
            bag.slots
                .iter()
                .find(|slot| slot.quantity == 2 && s.label(&slot.item_id) == "Aloe Vera")
                .map(|slot| (i, slot.item_id.clone()))
        })
        .unwrap();
    s.merchant(i, false, &id, true).unwrap();
    let Menu::Order(o) = s.menu else { panic!() };
    assert_eq!(s.rows().len(), 7);
    assert_eq!(
        (0..6).map(|index| o.amount(&s, index)).collect::<Vec<_>>(),
        [1, 5, 10, 2, 2, 1]
    );
    let mut bad = o;
    bad.key = [255; 24];
    assert!(!bad.valid(&s));
    assert!(!Order { custom: 0, ..o }.valid(&s));
    assert!(
        !Order {
            mode: Mode::Trade(usize::MAX, false),
            ..o
        }
        .valid(&s)
    );
    let stock = s.shops[&i].clone();
    s.step(
        s.objects[i].pos,
        PlayInput {
            selected: Some(4),
            ..Default::default()
        },
    );
    assert_eq!(s.menu, Menu::Order(o));
    assert!(s.hero.bag.slots.is_empty());
    assert_eq!(s.shops[&i], stock);
    s.step(
        s.objects[i].pos,
        PlayInput {
            back: true,
            ..Default::default()
        },
    );
    assert_eq!(s.menu, Menu::Market(i, false));
    assert_eq!(s.choices()[s.cursor], id);
}

#[test]
#[ignore = "requires local Hyper mount"]
fn market_condition_changes_quote_and_actual_payment() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let scene = p.instantiate(p.resolve("LI_Vendors")?)?.scene;
    let mut s = PlayState::load(&dir, &scene)?;
    let (shop, item) = s
        .shops
        .iter()
        .find_map(|(&i, bag)| {
            bag.slots
                .iter()
                .find(|slot| s.label(&slot.item_id) == "Raw Fish")
                .map(|slot| (i, slot.item_id.clone()))
        })
        .ok_or("missing fish offer")?;
    let money = s.book.items[&item].trade["buy"]
        .id
        .clone()
        .ok_or("no price")?;
    let coins = s
        .objects
        .iter()
        .find(|o| matches!(&o.kind, Kind::Pickup(id, 3000) if *id == money))
        .ok_or("missing coins")?
        .node;
    s.award_pickup(coins)?;
    let old = s.shops[&shop].count(&money);
    assert_eq!(s.unit_price(&item, false), 27); // 18 x 1.5
    s.trade(shop, false, &item, 1)?;
    assert_eq!(s.hero.bag.count(&money), 2973);
    assert_eq!(s.unit_price(&item, true), 11); // round(15 x .75)
    for _ in 0..60_000 {
        s.age_products();
    }
    assert_eq!(s.unit_price(&item, true), 6); // round(15 x .75 x .5)
    s.merchant(shop, true, &item, true)?;
    assert!(s.rows()[1].1.starts_with("6 "));
    let mut resumed = PlayState::load(&dir, &scene)?;
    resumed.restore(s.snapshot())?;
    assert_eq!(resumed.unit_price(&item, true), 6);
    resumed.trade(shop, true, &item, 1)?;
    assert_eq!(resumed.hero.bag.count(&money), 2979);
    assert_eq!(resumed.shops[&shop].count(&money), old + 21);
    for _ in 0..59_999 {
        s.age_products();
    }
    assert_eq!(s.unit_price(&item, true), 1); // minimum .05
    assert_eq!(s.unit_price(&item, false), 27); // shelf stock stays fresh
    Ok(())
}
