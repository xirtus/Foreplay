//! How a person decides what to do next, and what comes of it.
//!
//! Every need offers a few ways to meet it. Each way is scored by how pressing
//! the need is, what it costs, and what kind of person this is; the best one
//! wins. A way that is closed opens the next question: hungry, nothing at
//! home, no money, no job, so ask for work. That chain is kept and can be read.

use super::minds::{Town, town};
use crate::brain::{Choice, End, FactId, Reason, TaskId};
use crate::inner::{Habits, Source, Twist, Word};
use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::nature::Season;
use crate::living::story::{EventId, What};
use crate::living::trust::{Pledge, Vow};
use crate::living::ways::{Part, Vice};
use crate::living::world::{Purse, World};
use std::time::Instant;

pub const CAR: i64 = 260_000;

/// One way to meet a need, with the facts that belong to it alone.
#[derive(Clone, Debug)]
pub struct Offer {
    pub task: TaskId,
    pub plan: Plan,
    pub with: Vec<(FactId, f32)>,
}

/// Zero-allocation offer stored inside [`OfferArena`] while weighing a person.
#[derive(Clone, Copy, Debug)]
struct RawOffer {
    task: TaskId,
    act: Act,
    place: PlaceId,
    lasts: Time,
    why_start: u32,
    why_end: u32,
    with_start: u32,
    with_end: u32,
    extra_with: Option<(FactId, f32)>,
}

/// Reused scratch storage for `weigh_person_into` / `decide_arena`: zero heap
/// allocations per decision after warmup.
#[derive(Clone, Debug, Default)]
pub(crate) struct OfferArena {
    items: Vec<RawOffer>,
    whys: Vec<Why>,
    withs: Vec<(FactId, f32)>,
}

impl OfferArena {
    pub(crate) fn clear(&mut self) {
        self.items.clear();
        self.whys.clear();
        self.withs.clear();
    }

    pub(crate) fn add(
        &mut self,
        task: TaskId,
        act: Act,
        place: Option<PlaceId>,
        lasts: Time,
        why: &[Why],
        with: &[(FactId, f32)],
    ) {
        if let Some(place) = place {
            let why_start = self.whys.len() as u32;
            self.whys.extend_from_slice(why);
            let why_end = self.whys.len() as u32;
            let with_start = self.withs.len() as u32;
            self.withs.extend_from_slice(with);
            let with_end = self.withs.len() as u32;
            self.items.push(RawOffer {
                task,
                act,
                place,
                lasts,
                why_start,
                why_end,
                with_start,
                with_end,
                extra_with: None,
            });
        }
    }

    pub(crate) fn to_offers(&self) -> Vec<Offer> {
        self.items
            .iter()
            .map(|o| {
                let mut with = self.withs[o.with_start as usize..o.with_end as usize].to_vec();
                if let Some(ew) = o.extra_with {
                    with.push(ew);
                }
                Offer {
                    task: o.task,
                    plan: Plan {
                        act: o.act,
                        place: o.place,
                        lasts: o.lasts,
                        why: self.whys[o.why_start as usize..o.why_end as usize].to_vec(),
                    },
                    with,
                }
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
struct WhyBuf {
    data: [Why; 8],
    len: usize,
}

impl WhyBuf {
    fn new(first: Why) -> Self {
        let mut data = [Why::Hungry; 8];
        data[0] = first;
        Self { data, len: 1 }
    }

    fn empty() -> Self {
        Self {
            data: [Why::Hungry; 8],
            len: 0,
        }
    }

    fn push(&mut self, w: Why) {
        if self.len < self.data.len() {
            self.data[self.len] = w;
            self.len += 1;
        }
    }

    fn as_slice(&self) -> &[Why] {
        &self.data[..self.len]
    }
}

impl World {
    pub(crate) fn think_person(&mut self, id: Id) {
        if self.is_player(id) {
            // The game decides for this one. A cell is a cell, though.
            let left = self.who(id).jailed_until.saturating_sub(self.now);
            if left > 0 && self.kind(self.beings[id as usize].at) == PlaceKind::Police {
                self.start(id, Act::Jail, left.min(11 * HOUR));
            } else {
                self.start(id, Act::Idle, DAY);
            }
            return;
        }
        self.tally.decisions += 1;
        if self.prof_on {
            self.adv_prof.decisions += 1;
        }
        let t_w = self.prof_on.then(Instant::now);
        self.weigh_person_into(id);
        if let Some(t) = t_w {
            self.adv_prof.weigh_ns += t.elapsed().as_nanos() as u64;
        }
        self.go_hungry(id);
        let t_d = self.prof_on.then(Instant::now);
        self.decide_arena(id);
        if let Some(t) = t_d {
            self.adv_prof.decide_ns += t.elapsed().as_nanos() as u64;
        }
    }

    pub(crate) fn decide_arena(&mut self, id: Id) {
        let arena = std::mem::take(&mut self.offers);
        let now = f64::from(self.now);
        let mut tmp_with = [(FactId(0), 0.0f32); 8];
        let mut tmp_spill = Vec::new();
        let mut look = self.beings[id as usize].brain.look_best(now);
        for o in arena.items.iter() {
            let base = &arena.withs[o.with_start as usize..o.with_end as usize];
            let slice: &[(FactId, f32)] = match o.extra_with {
                None => base,
                Some(ew) if base.len() < tmp_with.len() => {
                    tmp_with[..base.len()].copy_from_slice(base);
                    tmp_with[base.len()] = ew;
                    &tmp_with[..base.len() + 1]
                }
                Some(ew) => {
                    tmp_spill.clear();
                    tmp_spill.extend_from_slice(base);
                    tmp_spill.push(ew);
                    &tmp_spill
                }
            };
            look.offer(o.task, o.place, slice);
        }
        let (outcome, best_idx) = look.choose_index();
        match outcome {
            Choice::Start(_) => {
                if let Some(i) = best_idx {
                    let o = arena.items[i];
                    let whys = &arena.whys[o.why_start as usize..o.why_end as usize];
                    let from = self.beings[id as usize].at;
                    if o.place == from {
                        let t_so = self.prof_on.then(Instant::now);
                        let pressed = self.pressure(id);
                        let b = &mut self.beings[id as usize];
                        b.pressed = pressed;
                        b.why.clear();
                        b.why.extend_from_slice(whys);
                        let plan = Plan {
                            act: o.act,
                            place: o.place,
                            lasts: o.lasts,
                            why: Vec::new(),
                        };
                        self.offers = arena;
                        self.begin(id, plan);
                        if let Some(t) = t_so {
                            self.adv_prof.set_off_ns += t.elapsed().as_nanos() as u64;
                        }
                    } else {
                        let plan = Plan {
                            act: o.act,
                            place: o.place,
                            lasts: o.lasts,
                            why: whys.to_vec(),
                        };
                        self.offers = arena;
                        self.beings[id as usize].pressed = self.pressure(id);
                        self.set_off(id, plan);
                    }
                } else {
                    self.offers = arena;
                }
            }
            Choice::Keep => {
                self.offers = arena;
                let until = self.beings[id as usize].until;
                self.alarm(id, until);
            }
            Choice::Nothing => {
                self.offers = arena;
                self.start(id, Act::Idle, 20 * MINUTE);
            }
        }
    }

    /// Lets the brain choose, and sets off. While something is going on it may
    /// also choose to carry on.
    pub(crate) fn decide(&mut self, id: Id, mut offers: Vec<Offer>) {
        let now = f64::from(self.now);
        // Capture scores before `choose()` calls `brain.end(...)`, which can
        // bump `worn` or `shut_until` for the winning task.
        let mut inline = [0.0f32; 64];
        let mut spill = Vec::new();
        let n = offers.len();
        let scores: &mut [f32] = if n <= inline.len() {
            &mut inline[..n]
        } else {
            spill.resize(n, 0.0);
            &mut spill
        };
        let mut look = self.beings[id as usize].brain.look_best(now);
        for (i, o) in offers.iter().enumerate() {
            scores[i] = look.offer(o.task, o.plan.place, &o.with);
        }
        match look.choose() {
            Choice::Start(d) => {
                // Pick the actual highest-scoring offer matching (d.task, d.target);
                // ties keep the first offer, matching `Look::beats`.
                let best = offers
                    .iter()
                    .enumerate()
                    .filter(|(_, o)| o.task == d.task && o.plan.place == d.target)
                    .map(|(i, _)| (i, scores[i]))
                    .reduce(|a, b| if b.1 > a.1 { b } else { a })
                    .map(|(i, _)| i);
                if let Some(i) = best {
                    let o = offers.swap_remove(i);
                    self.beings[id as usize].pressed = self.pressure(id);
                    self.set_off(id, o.plan);
                }
            }
            Choice::Keep => {
                let until = self.beings[id as usize].until;
                self.alarm(id, until);
            }
            Choice::Nothing => self.start(id, Act::Idle, 20 * MINUTE),
        }
    }

    /// What somebody weighs now, best first, and what speaks for each.
    pub fn weighing(&mut self, id: Id) -> Vec<(String, f32, Vec<Reason>)> {
        let offers = if self.is_person(id) {
            self.weigh_person_into(id);
            self.offers.to_offers()
        } else {
            self.weigh_animal(id)
        };
        let b = &self.beings[id as usize].brain;
        let mut out: Vec<_> = offers
            .iter()
            .map(|o| {
                (
                    b.mind().tasks[o.task.0 as usize].name.clone(),
                    b.score(o.task, &o.with, f64::from(self.now)),
                    b.explain(o.task, &o.with),
                )
            })
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    fn weigh_person_into(&mut self, id: Id) {
        let Town {
            facts: f, tasks: t, ..
        } = town();
        let now = self.now;
        let h = hour(now);
        let mut w = std::mem::take(&mut self.offers);
        w.clear();
        // A wound that somebody should look at, or an illness without one.
        let open = self.who(id).worst_open().map(|i| i.bad);
        let care = match open {
            Some(_) => self.minds_wound(id, 0.0),
            None if self.beings[id as usize].health < 0.62 && self.who(id).injuries.is_empty() => {
                Some(9 * HOUR)
            }
            None if self.beings[id as usize].health < 0.3 => Some(22 * HOUR),
            None => None,
        };
        let sore = open
            .filter(|_| care.is_some())
            .map_or(0.0, |s| 0.4 + 0.6 * s);
        let mood = self.who_mut(id).mood_cached(f64::from(now));
        let b = &self.beings[id as usize];
        let (at, town, hunger, tired, health) = (b.at, b.town, b.hunger, b.tired, b.health);
        let has_fear = !b.fear.is_empty();
        let fp = &self.land.places[at as usize];
        let (from, fp_road, fp_along) = (fp.pos, fp.road, fp.along);
        let p = self.who(id);
        let n = p.nature;
        let (poor, home) = (p.poor(), p.home);
        let has_car = p.car == Some(at) && !p.car_broken;
        let date = p.heart.date;
        let shift = p.job.map(|j| self.jobs[j as usize].shift(now));
        let until_work = shift.map_or(99.0, |s| (s.0.saturating_sub(now)) as f32 / HOUR as f32);
        let on_shift = shift.is_some_and(|s| s.0 <= now);
        let free_now = !on_shift && health > 0.5;
        let can_go_out = free_now && p.shut_in < now;
        // Night is the nine hours before the next shift, or the dark hours.
        let night = if until_work < 14.0 {
            until_work < 9.5 && !on_shift
        } else {
            !(6.5..22.5).contains(&h)
        };
        let evening = if (17.5..24.0).contains(&h) { 1.0 } else { 0.55 };
        let rested = (1.0 - tired * 0.45) * if until_work < 2.0 { 0.2 } else { 1.0 };
        let known = [
            (f.hunger, hunger),
            (f.tired, tired),
            (f.unwell, (1.0 - health).max(sore)),
            (f.lonely, p.lonely),
            (f.bored, p.bored),
            (f.drunk, p.drunk),
            (f.urge, p.urge),
            (f.grime, p.grime),
            (f.low, p.strain.0 * 0.5 - mood * 0.7),
            (f.poor, poor),
            (f.bedtime, u8::from(night && tired > 0.35).into()),
            (f.diligent, n.diligent),
            (f.honest, n.honest),
            (f.bold, n.bold),
            (f.social, n.social),
            (f.hot, n.hot),
            (f.evening, evening),
            (f.dark, dark(now)),
            (f.awake, rested),
        ];
        let near = |k: PlaceKind| self.nearest(at, town, k);
        let mut chapel_cache: Option<Option<PlaceId>> = None;
        let mut get_chapel = || *chapel_cache.get_or_insert_with(|| near(PlaceKind::Chapel));
        let mut park_cache: Option<Option<PlaceId>> = None;
        let mut get_park = || *park_cache.get_or_insert_with(|| near(PlaceKind::Park));
        let mut shop_cache: Option<Option<PlaceId>> = None;
        let mut get_shop = || {
            *shop_cache.get_or_insert_with(|| near(PlaceKind::Grocery).filter(|&s| self.open(s)))
        };
        let part = Habits::part(h);
        let habit = |task: TaskId, place: PlaceId| (f.habit, p.habits.pull(part, task.0, place));

        // Hoist single-pass scan over vows for both sleep cap and expected meeting.
        let mut promised_min: Option<Time> = None;
        let mut expected_vow: Option<(Vow, PlaceId)> = None;
        if !p.vows.is_empty() {
            for v in &p.vows {
                if v.what != Pledge::PayBack && v.by > now {
                    promised_min = Some(promised_min.map_or(v.by, |m| m.min(v.by)));
                }
                if expected_vow.is_none()
                    && let Pledge::Meet(place) = v.what
                    && !v.came
                    && now + 70 * MINUTE > v.by
                    && now < v.by + HOUR
                {
                    expected_vow = Some((*v, place));
                }
            }
        }

        if p.jailed_until > now {
            let cell = self.land.in_town(town, PlaceKind::Police).next();
            // Two meals a day are brought to the cell.
            w.add(
                t.jail,
                Act::Jail,
                cell,
                (p.jailed_until - now).min(11 * HOUR),
                &[],
                &[],
            );
        }

        // ---- the body ----
        if let Some(lasts) = care {
            let why = [Why::Hurt];
            w.add(t.heal, Act::Heal, near(PlaceKind::Clinic), lasts, &why, &[]);
        }
        let bed = home.or_else(|| {
            let chapel = get_chapel();
            if self.sleepers(chapel) < 12 {
                chapel
            } else {
                get_park()
            }
        });
        let mut sleep = (tired * 7.5).clamp(1.0, 9.0);
        if until_work < 12.0 && !on_shift {
            sleep = sleep.min((until_work - 0.9).max(0.7));
        }
        // Only a nap before going out.
        let soonest = match (date.map(|d| d.at).filter(|&t| t > now), promised_min) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if let Some(at) = soonest {
            sleep = sleep.min(((at - now) as f32 / HOUR as f32 - 0.7).max(0.5));
        }
        w.add(
            t.sleep,
            Act::Sleep,
            bed,
            (sleep * HOUR as f32) as Time,
            if home.is_some() {
                &[Why::Tired]
            } else {
                &[Why::Tired, Why::NoHome]
            },
            &[],
        );

        // ---- keeping clean ----
        if p.urge > 0.45 {
            let indoors = !matches!(self.kind(at), PlaceKind::Park) && !self.kind(at).wild();
            let where_ = if indoors { Some(at) } else { home };
            let where_ = where_.or_else(&mut get_chapel);
            w.add(
                t.toilet,
                Act::Toilet,
                where_,
                4 * MINUTE,
                &[Why::MustGo],
                &[],
            );
        }
        if p.grime > 0.25 {
            let bath = home.or_else(&mut get_chapel);
            w.add(t.wash, Act::Wash, bath, 25 * MINUTE, &[Why::Dirty], &[]);
        }

        // ---- food, and how to come by it ----
        let mut need_money = false;
        if home.is_some() && p.larder > 0 {
            w.add(t.eat, Act::Eat, home, 30 * MINUTE, &[Why::Hungry], &[]);
        }
        let meal_price = self.meal_price(town);
        if p.money > meal_price * 3 {
            for d in self.land.in_town(town, PlaceKind::Diner) {
                if self.open(d) {
                    w.add(
                        t.eat_out,
                        Act::EatOut,
                        Some(d),
                        45 * MINUTE,
                        &[Why::Hungry],
                        &[habit(t.eat_out, d), (f.outdoors, self.rules.outdoors)],
                    );
                }
            }
        }
        if p.larder < 3 && home.is_some() {
            if p.money >= self.food_price(town) && self.markets[town as usize].food >= 1.0 {
                if let Some(shop) = get_shop() {
                    w.add(
                        t.stock_up,
                        Act::Shop,
                        Some(shop),
                        20 * MINUTE,
                        &[Why::NoFood],
                        &[
                            (f.bare, (3 - p.larder) as f32 / 3.0),
                            habit(t.stock_up, shop),
                        ],
                    );
                    if p.larder == 0 {
                        w.add(
                            t.shop,
                            Act::Shop,
                            Some(shop),
                            20 * MINUTE,
                            &[Why::Hungry, Why::NoFood],
                            &[],
                        );
                    }
                }
            } else if p.larder == 0 {
                need_money = true;
            }
        }
        need_money |= home.is_none() && p.money < meal_price * 3;
        let broke = u8::from(need_money).into();
        let mut chain = WhyBuf::new(Why::Hungry);
        if need_money {
            chain.push(Why::NoFood);
            chain.push(Why::NoMoney);
            if (11.0..14.0).contains(&h) || (17.0..20.5).contains(&h) {
                w.add(
                    t.soup,
                    Act::Soup,
                    get_chapel(),
                    40 * MINUTE,
                    chain.as_slice(),
                    &[],
                );
            }
        }

        // ---- work ----
        let mut leaves = None;
        if let (Some(j), Some((start, end))) = (p.job, shift) {
            let job = &self.jobs[j as usize];
            let way = from.distance(self.land.places[job.place as usize].pos);
            let travel = if p.car == Some(at) && way > 240.0 {
                way / 6.0
            } else {
                way / 0.95
            } * self.rules.pace;
            // The keen leave in good time. Those who hate it put it off.
            let spare = 5.0 + 9.0 * n.diligent + 5.0 * self.job_feel(id);
            let lead = travel as Time + (spare.max(0.0) * MINUTE as f32) as Time;
            leaves = Some(start.saturating_sub(lead)).filter(|&l| l > now);
            let out = self.on_strike(id).is_some();
            if out && start.saturating_sub(now) <= lead && end > now + 40 * MINUTE {
                w.add(
                    t.picket,
                    Act::Picket,
                    Some(job.place),
                    2 * HOUR,
                    &[Why::Strikes],
                    &[],
                );
            } else if start.saturating_sub(now) <= lead && end > now + 40 * MINUTE {
                let lasts = end.saturating_sub(now.max(start));
                w.add(
                    t.work,
                    if job.trade == Trade::Officer {
                        Act::Patrol
                    } else {
                        Act::Work
                    },
                    Some(job.place),
                    lasts,
                    &[Why::ShiftStarts],
                    &[],
                );
            }
        }
        let mut stuck = false;
        if p.job.is_none()
            && p.can_work()
            && health > 0.5
            && p.drunk < 0.2
            && (8.0..17.5).contains(&h)
            && !p.asked.iter().any(|a| now - a.1 < DAY / 2)
        {
            if let Some((place, heard)) = self.employer_to_ask(id) {
                let mut why = if need_money {
                    chain
                } else if poor > 0.5 {
                    WhyBuf::new(Why::LowMoney)
                } else {
                    WhyBuf::empty()
                };
                why.push(Why::NoJob);
                if heard {
                    why.push(Why::HeardOfWork);
                }
                w.add(
                    t.seek_work,
                    Act::SeekWork,
                    Some(place),
                    25 * MINUTE,
                    why.as_slice(),
                    &[(f.heard, u8::from(heard).into())],
                );
            } else {
                stuck = true;
            }
        }

        // ---- money some other way ----
        if p.money < 1_500 && poor > 0.8 && !on_shift {
            let mut why = if need_money {
                chain
            } else {
                WhyBuf::new(Why::LowMoney)
            };
            if p.job.is_none() {
                why.push(Why::NoJob);
            }
            if stuck {
                why.push(Why::TriedEverywhere);
            }
            if now.saturating_sub(p.begged) > 2 * DAY || p.begged == 0 {
                let friend = p
                    .ties
                    .iter()
                    .filter(|t| t.like > 0.3 && t.known > 0.3 && t.owes < 6_000)
                    .filter(|t| {
                        let f = &self.beings[t.who as usize];
                        f.alive
                            && f.trip.is_none()
                            && !matches!(f.act, Act::Sleep | Act::Jail)
                            && f.town == town
                    });
                if let Some(tie) = friend.max_by(|a, b| a.like.total_cmp(&b.like)) {
                    let mut why = why;
                    why.push(Why::AFriendMightHelp);
                    w.add(
                        t.ask,
                        Act::Ask(tie.who),
                        Some(self.beings[tie.who as usize].at),
                        15 * MINUTE,
                        why.as_slice(),
                        &[],
                    );
                }
            }
            if p.car.is_some() && p.job.is_none() {
                w.add(
                    t.sell_car,
                    Act::SellCar,
                    near(PlaceKind::Garage).filter(|&g| self.open(g)),
                    30 * MINUTE,
                    why.as_slice(),
                    &[],
                );
            }
            // Hunger bends honesty. Prison memories straighten it again.
            let bent =
                (1.0 - n.honest) * 0.95 + (hunger - 0.45).max(0.0) * 0.75 - p.record as f32 * 0.07;
            if bent > 0.5 && health > 0.6 {
                why.push(Why::NothingToLose);
                let tempted = [(f.temptation, bent)];
                w.add(
                    t.steal,
                    Act::Steal,
                    get_shop(),
                    12 * MINUTE,
                    why.as_slice(),
                    &tempted,
                );
                if n.bold > 0.45 && bent > 0.55 {
                    w.add(
                        t.mug,
                        Act::Mug,
                        self.robbers_corner(id),
                        70 * MINUTE,
                        why.as_slice(),
                        &tempted,
                    );
                }
                if n.bold > 0.35 && bent > 0.52 {
                    w.add(
                        t.burgle,
                        Act::Burgle,
                        self.empty_home(id),
                        20 * MINUTE,
                        why.as_slice(),
                        &tempted,
                    );
                }
            }
        }
        if home.is_none() {
            w.add(
                t.find_home,
                Act::FindHome,
                self.free_room(id),
                30 * MINUTE,
                &[Why::NoHome],
                &[],
            );
        }
        if p.car.is_none() && p.money > CAR + 90_000 && (8.0..17.0).contains(&h) {
            w.add(
                t.buy_car,
                Act::BuyCar,
                near(PlaceKind::Garage).filter(|&g| self.open(g)),
                40 * MINUTE,
                &[],
                &[],
            );
        }

        if p.student.is_some() && (8.0..15.0).contains(&h) && now / DAY % 7 < 5 {
            w.add(
                t.study,
                Act::Study,
                near(PlaceKind::College),
                (((15.5 - h) * HOUR as f32) as Time).min(4 * HOUR),
                &[],
                &[],
            );
        }

        if !on_shift
            && until_work > 3.0
            && !self.projects.is_empty()
            && let Some(x) = self.project(id)
        {
            let near = (x.done / x.takes).min(1.0);
            w.add(
                t.make,
                Act::Make,
                Some(x.place),
                150 * MINUTE,
                &[Why::Idea],
                &[(f.liking, 0.6 + 0.4 * near), habit(t.make, x.place)],
            );
        }

        // ---- love, and goodbye ----
        if free_now
            && let Some(d) = date.filter(|d| now + 70 * MINUTE > d.at && now < d.at + HOUR)
        {
            let close = [(f.love, p.heart.bond.max(0.3))];
            let lasts = (d.at + 2 * HOUR).saturating_sub(now).min(150 * MINUTE);
            w.add(
                t.date,
                Act::Date(d.with),
                Some(d.place),
                lasts,
                &[Why::InLove],
                &close,
            );
        }
        if free_now && let Some((v, place)) = expected_vow {
            let lasts = (v.by + 90 * MINUTE).saturating_sub(now).min(150 * MINUTE);
            w.add(
                t.promise,
                Act::Meet(v.to),
                Some(place),
                lasts,
                &[Why::Promised],
                &[(f.liking, p.likes(v.to).max(0.0))],
            );
        }
        if can_go_out
            && !p.circles.is_empty()
            && let Some((i, c, at)) = self.gathering(id)
        {
            w.add(
                t.gather,
                Act::Circle(i),
                Some(c.place),
                (at + 2 * HOUR).saturating_sub(now),
                &[Why::Belongs],
                &[(f.liking, self.fits(id, c))],
            );
        }
        if can_go_out
            && !self.parties.is_empty()
            && let Some(party) = self.party_for(id)
        {
            let host = party.host;
            let lasts = (party.at + 3 * HOUR).saturating_sub(now).max(30 * MINUTE);
            let liking = if host == id {
                1.0
            } else {
                p.likes(host).max(0.0)
            };
            w.add(
                t.party,
                Act::Party(host),
                Some(party.place),
                lasts,
                &[if host == id { Why::Bored } else { Why::Invited }],
                &[(f.liking, liking)],
            );
        }
        if !self.funerals.is_empty()
            && let Some(g) = self.funeral_for(id)
        {
            w.add(
                t.mourn,
                Act::Mourn(g.who),
                Some(g.place),
                70 * MINUTE,
                &[Why::Grieves],
                &[],
            );
        }

        // ---- company, and something to do ----
        if can_go_out {
            if p.money > 6_000
                && let Some(bar) = near(PlaceKind::Bar).filter(|&b| self.open(b))
            {
                let drink = p.pull_of(Vice::Drink);
                w.add(
                    t.bar,
                    Act::Bar,
                    Some(bar),
                    2 * HOUR,
                    &[if drink > 0.35 {
                        Why::Craves
                    } else if p.lonely > p.bored {
                        Why::Lonely
                    } else {
                        Why::Bored
                    }],
                    &[habit(t.bar, bar), (f.craves, drink)],
                );
                let cards = p.pull_of(Vice::Cards);
                w.add(
                    t.cards,
                    Act::Cards,
                    Some(bar),
                    2 * HOUR,
                    &[if cards > 0.35 {
                        Why::Craves
                    } else {
                        Why::Bored
                    }],
                    &[(f.craves, cards)],
                );
            }
            if !p.ties.is_empty() && (9.0..22.0).contains(&h) {
                let id_mix = id ^ (now / DAY).wrapping_mul(101);
                let mut best_tie: Option<(f32, Id)> = None;
                for tie in &p.ties {
                    if tie.like <= 0.25 {
                        continue;
                    }
                    let w_sc = ((id_mix ^ tie.who.wrapping_mul(31)).wrapping_mul(2_654_435_761)
                        >> 22) as f32
                        / 1024.0
                        * 0.5;
                    let sc = tie.like + w_sc;
                    if best_tie.is_none_or(|(bs, _)| sc.total_cmp(&bs).is_ge()) {
                        best_tie = Some((sc, tie.who));
                    }
                }
                if let Some((_, friend_id)) = best_tie
                    && self.beings[friend_id as usize].alive
                    && let Some(place) = self.who(friend_id).home.filter(|&h| Some(h) != home)
                {
                    w.add(
                        t.visit,
                        Act::Visit(friend_id),
                        Some(place),
                        100 * MINUTE,
                        &[Why::Lonely],
                        &[habit(t.visit, place)],
                    );
                }
            }
            if self.rules.outdoors > 0.0 && (7.0..23.0).contains(&h) {
                w.add(
                    t.square,
                    Act::Park,
                    get_park(),
                    45 * MINUTE,
                    &[if p.lonely > p.bored {
                        Why::Lonely
                    } else {
                        Why::Bored
                    }],
                    &[(f.outdoors, self.rules.outdoors)],
                );
            }
            if (7.0..20.0).contains(&h) {
                if let Some(park) = get_park() {
                    w.add(
                        t.park,
                        Act::Park,
                        Some(park),
                        70 * MINUTE,
                        &[Why::Bored],
                        &[habit(t.park, park), (f.outdoors, self.rules.outdoors)],
                    );
                }
                let dawn = if (5.0..9.0).contains(&h) || (17.0..20.0).contains(&h) {
                    1.0
                } else {
                    0.7
                };
                let likes = 0.4 + 0.6 * ((id * 7) % 10) as f32 / 10.0;
                // Single pass over woods/meadow for both berries and hunting stand.
                let season = self.season() == Season::Autumn;
                let hunts = (season || broke > 0.5) && health > 0.7 && self.hunts_game(id);
                let has_deer = hunts && self.wild[town as usize][Species::Deer as usize] > 0;
                let mut best_woods: Option<(f32, PlaceId, f32)> = None;
                let mut best_stand: Option<(usize, PlaceId)> = None;
                for k in [PlaceKind::Woods, PlaceKind::Meadow] {
                    for wp in self.land.in_town(town, k) {
                        let pl = &self.land.places[wp as usize];
                        let berries = pl.small.berries;
                        let good = if has_fear {
                            berries - 1.5 * self.fear_of(id, wp)
                        } else {
                            berries
                        };
                        if best_woods.is_none_or(|(bg, _, _)| good.total_cmp(&bg).is_ge()) {
                            best_woods = Some((good, wp, berries));
                        }
                        if hunts {
                            let count = if has_deer {
                                pl.here
                                    .iter()
                                    .filter(|&&o| {
                                        matches!(
                                            self.beings[o as usize].soul,
                                            Soul::Animal(Species::Deer)
                                        )
                                    })
                                    .count()
                            } else {
                                0
                            };
                            if best_stand.is_none_or(|(bc, _)| count >= bc) {
                                best_stand = Some((count, wp));
                            }
                        }
                    }
                }
                if let Some((_, woods, berries)) = best_woods.filter(|&(_, _, b)| b > 0.15) {
                    let why = [
                        if broke > 0.5 {
                            Why::NoMoney
                        } else {
                            Why::Bored
                        },
                        Why::Season,
                    ];
                    let taste = 0.3 + 0.7 * ((id * 3) % 10) as f32 / 10.0;
                    let with = [
                        (f.liking, (taste.max(broke)) * berries.sqrt()),
                        (f.broke, broke),
                        habit(t.berries, woods),
                    ];
                    w.add(
                        t.berries,
                        Act::Forage,
                        Some(woods),
                        120 * MINUTE,
                        &why,
                        &with,
                    );
                }
                if hunts {
                    let stand = best_stand.map(|(_, wp)| wp);
                    w.add(
                        t.game,
                        Act::Hunt,
                        stand,
                        150 * MINUTE,
                        &[if season { Why::Season } else { Why::NoMoney }],
                        &[(f.liking, dawn), (f.broke, broke)],
                    );
                }
                if let Some(water) = near(PlaceKind::Waterhole) {
                    // Word gets round when nothing bites.
                    let small = &self.land.places[water as usize].small;
                    let bites = 0.3 + 0.7 * small.fishing().min(1.0);
                    w.add(
                        t.fish,
                        Act::Fish,
                        Some(water),
                        150 * MINUTE,
                        &[Why::Bored],
                        &[
                            (f.liking, dawn * likes * bites),
                            (f.broke, broke),
                            habit(t.fish, water),
                        ],
                    );
                }
            }
        }
        w.add(
            t.idle,
            Act::Idle,
            home.or_else(&mut get_chapel),
            50 * MINUTE,
            &[],
            &[],
        );
        // Keeps an eye on the clock before a shift.
        if let Some(l) = leaves {
            for o in &mut w.items {
                if matches!(o.act, Act::Idle | Act::Eat) && o.place == at {
                    o.lasts = o.lasts.min((l - now).max(3 * MINUTE));
                }
            }
        }
        // Nor does anybody go for fun to where it takes half the day to get.
        let speed = if has_car { 12.0 } else { 1.4 };
        let reach = 3.0 * HOUR as f32 / self.rules.pace * speed;
        let reach_sq = reach * reach;
        let is_fun = |task: TaskId| {
            task == t.park || task == t.bar || task == t.fish || task == t.berries || task == t.game
        };
        let mut road_sum_fits: Option<bool> = None;
        w.items.retain(|o| {
            let to = o.place;
            if !is_fun(o.task) || to == at {
                return true;
            }
            let tp = &self.land.places[to as usize];
            if tp.pos.distance_squared(from) >= reach_sq {
                return false;
            }
            if fp_road == tp.road {
                return (tp.along - fp_along).abs() < reach;
            }
            let fits = *road_sum_fits.get_or_insert_with(|| {
                if reach <= 0.0 {
                    return false;
                }
                let limit = reach / 1.001;
                let mut sum = 0.0f32;
                for r in &self.land.roads {
                    sum += r.length;
                    if sum >= limit {
                        return false;
                    }
                }
                true
            });
            if fits {
                return true;
            }
            self.land.route_dist(at, to) < reach
        });
        // Nobody goes for fun to where they are afraid.
        if has_fear {
            for o in &mut w.items {
                if is_fun(o.task) {
                    let fear = self.peril_at(id, o.place, now);
                    o.extra_with = Some((f.fear, fear.min(1.0)));
                }
            }
        }
        let brain = &mut self.beings[id as usize].brain;
        for (fact, raw) in known {
            brain.set(fact, raw);
        }
        self.offers = w;
    }

    /// Somebody with nothing to eat and nothing to buy it with says so once.
    fn go_hungry(&mut self, id: Id) {
        let p = self.who(id);
        let broke = if p.home.is_none() {
            p.money < self.meal_price(self.beings[id as usize].town) * 3
        } else {
            p.larder == 0 && p.money < self.food_price(self.beings[id as usize].town)
        };
        // Money does not help when the shops are empty.
        let empty =
            p.larder == 0 && self.markets[self.beings[id as usize].town as usize].food < 1.0;
        if (broke || empty)
            && self.beings[id as usize].hunger > 0.95
            && self.now.saturating_sub(self.last_hungry(id)) > 3 * DAY
        {
            let mut cause = self.beings[id as usize].threads.money;
            if cause == 0 {
                cause = self.markets[self.beings[id as usize].town as usize].dear;
            }
            let e = self.note(What::WentHungry, id, None, None, cause, i64::from(!broke));
            self.beings[id as usize].threads.money = e;
        }
    }

    // ---- the inner life ----

    /// All that presses on somebody now.
    pub(crate) fn pressure(&self, id: Id) -> f32 {
        let b = &self.beings[id as usize];
        let company = if self.is_person(id) {
            self.who(id).lonely + self.who(id).bored
        } else {
            0.0
        };
        b.hunger * 1.5 + b.thirst + b.tired + company
    }

    /// Learns from how it went: what helped at this hour becomes a habit.
    pub(crate) fn learn_from(&mut self, id: Id, before: f32, part: u8, place: PlaceId) {
        let better = ((before - self.pressure(id)) * 1.6).clamp(0.0, 1.0);
        if let Some(task) = self.beings[id as usize]
            .brain
            .end(End::Done, f64::from(self.now))
        {
            self.who_mut(id).habits.learn(part, task.0, place, better);
        }
    }

    /// Those who stand by see it, and have something to tell.
    pub(crate) fn witness(&mut self, event: EventId) {
        let e = self.book.events[event as usize];
        let Some((about, worth)) = e.what.judged(e.who, e.other) else {
            return;
        };
        let Some(place) = e.place else { return };
        if !self.is_person(about) {
            return;
        }
        let now = f64::from(self.now);
        let mut saw = [0 as Id; 8];
        let mut n_saw = 0usize;
        for &o in &self.land.places[place as usize].here {
            if o != about
                && self.is_person(o)
                && !matches!(self.beings[o as usize].act, Act::Sleep)
            {
                saw[n_saw] = o;
                n_saw += 1;
                if n_saw == 8 {
                    break;
                }
            }
        }
        for &o in &saw[..n_saw] {
            if self.who_mut(o).hearsay.learn(Word {
                event,
                about,
                worth,
                source: Source::Saw,
                passed: 0,
                when: now,
            }) && Some(o) != e.other
                && o != e.who
            {
                self.hears_of_danger(o, event, 0.5);
                self.judge(o, about, worth, 0.35, event);
            }
            self.takes_it_badly(o, about, event);
        }
    }

    /// Thinks better or worse of somebody. The honest mind crime more, the
    /// kind forgive more.
    fn judge(&mut self, who: Id, about: Id, worth: f32, weight: f32, because: EventId) {
        let n = self.who(who).nature;
        let minds = if worth < 0.0 {
            0.5 + 0.7 * n.honest - 0.4 * n.kind
        } else {
            0.4 + 0.6 * n.kind
        };
        self.warm(who, about, worth * weight * minds.max(0.1), because);
    }

    #[inline]
    fn pair_ties_cached(&self, a: Id, b: Id, idxs: &mut [usize; 2]) -> (Tie, Tie) {
        let lookup = |x: Id, y: Id, hint: &mut usize| -> Tie {
            let p = self.who(x);
            if let Some(t) = p.ties.get(*hint).filter(|t| t.who == y) {
                return *t;
            }
            if let Some(i) = p.tie_idx(y) {
                *hint = i;
                p.ties[i]
            } else {
                Tie {
                    who: y,
                    trust: STRANGER,
                    ..Tie::default()
                }
            }
        };
        (lookup(a, b, &mut idxs[0]), lookup(b, a, &mut idxs[1]))
    }

    #[inline]
    fn tie_like_hint(&self, x: Id, y: Id, hint: &mut usize) -> f32 {
        let p = self.who(x);
        if let Some(t) = p.ties.get(*hint).filter(|t| t.who == y) {
            return t.like;
        }
        match p.tie_idx(y) {
            Some(i) => {
                *hint = i;
                p.ties[i].like
            }
            None => 0.0,
        }
    }

    /// Tells the best story it knows. It may come out wrong.
    /// Returns `true` if the pair `(teller, to)` ties may have changed (via
    /// jealousy, bystander `witness`, judging either party, or tie eviction).
    fn gossip(
        &mut self,
        teller: Id,
        to: Id,
        here: PlaceId,
        like_to: f32,
        trust_to: f32,
        teller_hint: usize,
    ) -> bool {
        let (a, b) = (self.who(teller), self.who(to));
        if a.hearsay.list.is_empty() {
            return false;
        }
        let now = f64::from(self.now);
        // What a friend ought to know about the one they love comes first.
        let theirs = b
            .heart
            .partner
            .filter(|&partner| partner != teller)
            .and_then(|partner| {
                a.hearsay.list.iter().find(|w| {
                    w.about == partner
                        && self.book.events[w.event as usize].what == What::Flirted
                        && self.book.events[w.event as usize].who != teller
                        && b.hearsay.knows(w.event).is_none()
                })
            });
        let Some(word) = theirs
            .copied()
            .or_else(|| a.hearsay.worth_telling(teller, to, now, &b.hearsay))
        else {
            return false;
        };
        // Not everybody talks, and not to everybody.
        if !self.rng.chance(0.25 + 0.6 * self.who(teller).nature.social) {
            return false;
        }
        if self.prof_on {
            self.adv_prof.gossip_told += 1;
        }
        let e = self.book.events[word.event as usize];
        let there = if word.about == e.who {
            e.other
        } else {
            Some(e.who)
        }
        .filter(|&o| self.is_person(o) && o != to && o != teller);
        let (luck, how, loose) = (
            self.rng.unit(),
            self.rng.unit(),
            1.0 - self.who(teller).nature.honest,
        );
        let (told, twist) = word.retold(teller, luck, how, loose, there);
        let trust = (0.2 + 0.3 * like_to + 0.7 * trust_to).max(0.05);
        let mut changed = false;
        if trust > 0.3 && self.partner(to).is_some() && e.what == What::Flirted {
            if self.takes_it_badly(to, told.about, word.event) {
                changed = true;
            }
        }
        if self.who_mut(to).hearsay.learn(told) {
            if self.prof_on {
                self.adv_prof.gossip_learned += 1;
            }
            if self.rumor_board.is_some() {
                let need = (to as usize) + 1;
                if self.patron_rumors.len() < need {
                    self.patron_rumors
                        .resize(need, crate::living::rumor::PatronRumorState::default());
                }
                if let Some(board) = self.rumor_board.as_mut() {
                    let now_s = self.now as f32;
                    let venue = here as usize;
                    let state = &mut self.patron_rumors[to as usize];
                    let top = (!state.top.is_empty()).then_some(state.top);
                    board.on_patron_enter(venue, top, state.bloom, now_s);
                    let mut buf = [crate::living::rumor::RumorSlot::EMPTY; 2];
                    let got = board.on_patron_exit(
                        venue,
                        state.bloom,
                        now_s,
                        crate::living::rumor::DEFAULT_HALF_LIFE_S,
                        2,
                        &mut buf,
                    );
                    for &slot in &buf[..got] {
                        state.record_learned_courier(slot);
                    }
                    self.rumor_learned += got as u64;
                }
            }
            let mut because = word.event;
            if twist == Twist::Blame {
                because = self.note(
                    What::ToldWrong,
                    teller,
                    Some(to),
                    Some(here),
                    word.event,
                    i64::from(told.about),
                );
                // `note()` invokes `witness()`, which may judge or provoke jealousy.
                changed = true;
            }
            let pair_hit = told.about == teller || told.about == to;
            let len_before = self.who(to).ties.len();
            let had_teller_at_hint = !pair_hit
                && len_before >= 32
                && self
                    .who(to)
                    .ties
                    .get(teller_hint)
                    .is_some_and(|t| t.who == teller);
            self.judge(to, told.about, told.worth, 0.3 * trust, because);
            self.hears_of_danger(to, word.event, 0.7 * trust);
            if pair_hit
                || (len_before >= 32
                    && (!had_teller_at_hint
                        || self
                            .who(to)
                            .ties
                            .get(teller_hint)
                            .is_none_or(|t| t.who != teller)))
            {
                changed = true;
            }
        }
        changed
    }

    /// Friends pick up each other's habits.
    fn swap_habits(&mut self, a: Id, b: Id, like_ab: f32, like_ba: f32) {
        for (from, to, like_to_from) in [(a, b, like_ba), (b, a, like_ab)] {
            if like_to_from > 0.4
                && self.rng.chance(0.12)
                && let Some(h) = self.who(from).habits.best().copied()
            {
                self.who_mut(to).habits.pick_up(&h);
            }
        }
    }

    fn last_hungry(&self, id: Id) -> Time {
        let e = self.beings[id as usize].threads.money;
        let e = &self.book.events[e as usize];
        if e.what == What::WentHungry && e.who == id {
            e.when
        } else {
            0
        }
    }

    /// A choice that stays the same within one hour, so that weighing has no side effects.
    pub(crate) fn rng_peek(&self, id: Id, n: u32) -> u32 {
        (((id.wrapping_mul(2_654_435_761) ^ (self.now / HOUR).wrapping_mul(97_531)) >> 7) & 0xffff)
            % n
    }

    pub(crate) fn nearest(&self, at: PlaceId, town: u16, kind: PlaceKind) -> Option<PlaceId> {
        if let Some(res) = self.land.nearest_cached(at, town, kind) {
            return res;
        }
        let here = self.land.places[at as usize].pos;
        self.land.in_town(town, kind).min_by(|&a, &b| {
            self.land.places[a as usize]
                .pos
                .distance_squared(here)
                .total_cmp(&self.land.places[b as usize].pos.distance_squared(here))
        })
    }

    pub(crate) fn sleepers(&self, place: Option<PlaceId>) -> usize {
        place.map_or(99, |p| {
            self.land.places[p as usize]
                .here
                .iter()
                .filter(|&&i| self.beings[i as usize].act == Act::Sleep)
                .count()
        })
    }

    /// The next boss to ask, and whether a friend said there is a place.
    fn employer_to_ask(&self, id: Id) -> Option<(PlaceId, bool)> {
        let p = self.who(id);
        if let Some(t) = p.tip {
            return Some((t, true));
        }
        let town = self.beings[id as usize].town;
        let at = self.land.places[self.beings[id as usize].at as usize].pos;
        let has_asked = !p.asked.is_empty();
        let fresh = |place: PlaceId| {
            !has_asked
                || !p
                    .asked
                    .iter()
                    .any(|a| a.0 == place && self.now - a.1 < 5 * DAY)
        };
        let mut best: Option<(f32, PlaceId)> = None;
        for j in &self.jobs {
            let pl = &self.land.places[j.place as usize];
            if pl.town != town {
                continue;
            }
            let base = p.skill[j.trade as usize] * 1.2 + self.wage(town, j.trade) as f32 / 6000.0;
            if best.is_some_and(|(bs, _)| base.is_finite() && bs.is_finite() && base < bs) {
                continue;
            }
            if !fresh(j.place) {
                continue;
            }
            let sc = base - pl.pos.distance(at) / 1500.0;
            debug_assert!(pl.pos.is_finite() && at.is_finite());
            let take = match best {
                None => true,
                Some((bs, bp)) => !matches!(
                    bs.total_cmp(&sc).then(j.place.cmp(&bp)),
                    std::cmp::Ordering::Greater
                ),
            };
            if take {
                best = Some((sc, j.place));
            }
        }
        best.map(|(_, place)| (place, false))
    }

    fn empty_home(&self, id: Id) -> Option<PlaceId> {
        let town = self.beings[id as usize].town;
        let own = self.who(id).home;
        let start = self.rng_peek(id, 60_000) as usize;
        let pick = |homes: &[PlaceId]| {
            // Watches a few houses and takes the first that looks empty.
            (0..5)
                .map(|i| homes[(start + i * 7) % homes.len()])
                .find(|&h| Some(h) != own && self.land.places[h as usize].here.is_empty())
        };
        if let Some(homes) = self.land.in_town_slice(town, PlaceKind::Home) {
            return pick(homes);
        }
        let homes: Vec<PlaceId> = self.land.in_town(town, PlaceKind::Home).collect();
        pick(&homes)
    }

    /// How many live under this roof.
    pub(crate) fn lives(&self, home: PlaceId) -> usize {
        self.people
            .iter()
            .filter(|&&id| self.beings[id as usize].alive && self.who(id).home == Some(home))
            .count()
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
            Act::EatOut
            | Act::Shop
            | Act::Bar
            | Act::Cards
            | Act::SellCar
            | Act::BuyCar
            | Act::Steal => !self.open(here),
            Act::Ask(f) => {
                self.beings[f as usize].at != here || self.beings[f as usize].trip.is_some()
            }
            Act::Burgle => false,
            _ => false,
        };
        if shut {
            // Stands before a shut door for a moment, then thinks again.
            let now = f64::from(self.now);
            self.beings[id as usize].brain.end(End::Failed, now);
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
                let counter = if hungry && self.who(id).money > 18_000 {
                    self.land
                        .in_town(town, PlaceKind::Diner)
                        .filter(|&d| d != here && self.open(d))
                        .min_by_key(|&d| self.firms[self.firm_at(d)].cash)
                } else {
                    None
                };
                if let Some(d) = counter {
                    // Something from the diner on the way in.
                    let f = Purse::Firm(self.firm_at(d) as u32);
                    if self.supply(town, f) {
                        self.pay(Purse::Person(id), f, self.meal_price(town));
                        self.fed(id, 0.5);
                    }
                } else if self.who(id).larder > 0 && hungry {
                    // A packed lunch.
                    self.who_mut(id).larder -= 1;
                    self.beings[id as usize].hunger -= 0.45;
                }
                // Too early for the shift: waits at the door as if at work.
                let end = self
                    .who(id)
                    .job
                    .map(|j| self.jobs[j as usize].shift(self.now).1);
                let lasts = end
                    .map_or(lasts, |e| e.saturating_sub(self.now))
                    .min(14 * HOUR);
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
            Act::Jail => {
                // Whoever is brought in hungry gets something first.
                if self.beings[id as usize].hunger > 0.6 {
                    self.fed(id, 1.0);
                }
                self.start(id, Act::Jail, lasts);
            }
            Act::Date(_) => {
                self.came_to_date(id);
                self.start(id, plan.act, lasts);
            }
            Act::Party(host) => {
                self.came_to_party(id, host);
                self.start(id, plan.act, lasts);
            }
            Act::Meet(with) => {
                self.came_as_promised(id, with);
                self.start(id, plan.act, lasts);
            }
            Act::Mourn(of) => {
                if let Some(f) = self.funerals.iter_mut().find(|f| f.who == of) {
                    f.came += 1;
                }
                self.start(id, plan.act, lasts);
            }
            Act::Steal => self.steal(id, here),
            Act::Burgle => self.burgle(id, here),
            Act::Answer(c) => self.on_the_scene(id, c),
            Act::Mug => {
                self.lurking.push(id);
                self.start(id, Act::Mug, lasts);
            }
            act => self.start(id, act, lasts),
        }
        if self.beings[id as usize].trip.is_none()
            && self.beings[id as usize].alive
            && !matches!(
                plan.act,
                Act::Sleep
                    | Act::Burgle
                    | Act::Jail
                    | Act::Heal
                    | Act::Steal
                    | Act::Wash
                    | Act::Toilet
            )
        {
            self.meet_people(id, here);
        }
    }

    /// Runs into up to three of those already there.
    fn meet_people(&mut self, id: Id, here: PlaceId) {
        // The player walks up to people, or does not.
        if self.is_player(id) {
            return;
        }
        let t_col = self.prof_on.then(Instant::now);
        let mut others = std::mem::take(&mut self.meet_buf);
        others.clear();
        for &o in &self.land.places[here as usize].here {
            if o != id
                && self.is_person(o)
                && !matches!(
                    self.beings[o as usize].act,
                    Act::Sleep | Act::Jail | Act::Heal
                )
            {
                others.push(o);
            }
        }
        if let Some(t) = t_col {
            self.adv_prof.meet_collect_ns += t.elapsed().as_nanos() as u64;
        }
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
        self.meet_buf = others;
    }

    pub(crate) fn meet(&mut self, a: Id, b: Id, here: PlaceId) {
        if self.prof_on {
            self.adv_prof.meet_calls += 1;
        }
        // The same two in the same room all day meet once. The player may go up to them again.
        let gap = if self.is_player(a) { HOUR } else { 6 * HOUR };
        let ia_init = self.who(a).tie_idx(b);
        if ia_init.is_some_and(|i| {
            let t = &self.who(a).ties[i];
            t.met + gap > self.now && t.met > 0
        }) {
            return;
        }
        if self.prof_on {
            self.adv_prof.meets += 1;
        }
        let t_ties = self.prof_on.then(Instant::now);
        let (na, nb) = (self.who(a).nature, self.who(b).nature);
        let alike = 1.0
            - ((na.social - nb.social).abs()
                + (na.honest - nb.honest).abs()
                + (na.hot - nb.hot).abs())
                * 0.8;
        let now = self.now;
        let (dr_a, dr_b) = (self.who(a).drunk, self.who(b).drunk);
        let drink = dr_a.max(dr_b);
        let agree = 0.03 * self.who(a).values.alike(&self.who(b).values);
        let mut idxs = [0usize; 2];
        for (slot, (x, y, heat)) in [(a, b, nb.hot), (b, a, na.hot)].into_iter().enumerate() {
            let smells = (self.who(y).grime - 0.8).max(0.0);
            let mood = self.rng.range(-0.55, 0.55);
            let i = if slot == 0
                && let Some(i) = ia_init
            {
                i
            } else {
                let (i, evicted) = self.who_mut(x).tie_mut_idx_ev(y);
                if evicted && self.prof_on {
                    self.adv_prof.tie_evicts += 1;
                }
                i
            };
            idxs[slot] = i;
            let pm = self.who_mut(x);
            let t = &mut pm.ties[i];
            // A week or two without being asked, and it is forgotten.
            if t.irked > 0.0 {
                t.irked *= (-(now.saturating_sub(t.met) as f32) / (8.0 * DAY as f32)).exp();
            }
            let warm = 0.16 * (alike - 0.33) + 0.07 * mood
                - 0.1 * (heat - 0.55).max(0.0)
                - 0.06 * t.irked
                - 0.2 * smells
                + agree
                - 0.05 * drink * (mood < 0.0) as u32 as f32;
            // First impressions count most. Old acquaintances rarely change their minds.
            let warm = warm * (1.0 - 0.8 * t.known);
            t.like = (t.like + warm * (1.0 - t.like.abs() * 0.5)).clamp(-1.0, 1.0);
            t.known = (t.known + 0.07).min(1.0);
            t.trust += (0.6 - t.trust).max(0.0) * 0.02;
            t.met = now;
            pm.update_tie_least(i);
            pm.lonely = (pm.lonely - 0.16).max(0.0);
        }
        let mut ta = self.who(a).ties[idxs[0]];
        let mut tb = self.who(b).ties[idxs[1]];
        // An old debt is settled when there is money for it.
        if ta.owes > 0 || tb.owes > 0 {
            for (slot, (x, y, owed, because)) in
                [(a, b, ta.owes, ta.because), (b, a, tb.owes, tb.because)]
                    .into_iter()
                    .enumerate()
            {
                if owed > 0 && self.who(x).money > owed * 3 && self.who(x).nature.honest > 0.3 {
                    let paid = self.pay(Purse::Person(x), Purse::Person(y), owed);
                    self.note(What::PaidBack, x, Some(y), Some(here), because, paid);
                    self.paid_back(x, y);
                } else if owed > 0 {
                    let ys = 1 - slot;
                    let pm = self.who_mut(y);
                    let i = match pm.ties.get(idxs[ys]) {
                        Some(t) if t.who == x => idxs[ys],
                        _ => {
                            let j = pm.tie_mut_idx(x);
                            idxs[ys] = j;
                            j
                        }
                    };
                    pm.ties[i].like = (pm.ties[i].like - 0.06).max(-1.0);
                    pm.update_tie_least(i);
                }
            }
            (ta, tb) = self.pair_ties_cached(a, b, &mut idxs);
        }
        let min_like = ta.like.min(tb.like);
        let trust = ta.trust.min(tb.trust);
        if min_like > 0.42 && ta.known > 0.5 && trust > 0.2 && !ta.friends {
            let e = self.note(What::Friends, a, Some(b), Some(here), ta.because, 0);
            for (slot, (x, y)) in [(a, b), (b, a)].into_iter().enumerate() {
                let pm = self.who_mut(x);
                let i = match pm.ties.get(idxs[slot]) {
                    Some(t) if t.who == y => idxs[slot],
                    _ => {
                        let j = pm.tie_mut_idx(y);
                        idxs[slot] = j;
                        j
                    }
                };
                let t = &mut pm.ties[i];
                t.friends = true;
                t.foes = false;
                t.because = e;
            }
            (ta, tb) = self.pair_ties_cached(a, b, &mut idxs);
        } else if min_like < -0.4 && !ta.foes {
            let mut why = ta.because;
            if why == 0 {
                // Nothing between them. Then one of them brought it along.
                why = self.strained_by(a);
            }
            if why == 0 {
                why = self.strained_by(b);
            }
            let about = self.quarrel(a, b);
            let e = self.note(What::FellOut, a, Some(b), Some(here), why, about);
            for (slot, (x, y)) in [(a, b), (b, a)].into_iter().enumerate() {
                let pm = self.who_mut(x);
                let i = match pm.ties.get(idxs[slot]) {
                    Some(t) if t.who == y => idxs[slot],
                    _ => {
                        let j = pm.tie_mut_idx(y);
                        idxs[slot] = j;
                        j
                    }
                };
                let t = &mut pm.ties[i];
                t.friends = false;
                t.foes = true;
                t.because = e;
            }
            (ta, tb) = self.pair_ties_cached(a, b, &mut idxs);
        }
        if min_like < -0.38 {
            let (angry, target, why, angry_hot, angry_drunk) = if na.hot + dr_a > nb.hot + dr_b {
                (a, b, ta.because, na.hot, dr_a)
            } else {
                (b, a, tb.because, nb.hot, dr_b)
            };
            let heat = angry_hot * 0.9 + angry_drunk * 0.6 - min_like * 0.3;
            // After one round most people keep out of each other's way.
            let fought = ta.fought;
            let again = fought > 0 && now - fought < 20 * DAY;
            let calm = (na.kind + nb.kind) * 0.5 - drink * 0.5;
            if fought > 0 && calm > 0.45 && now - fought > 2 * DAY && self.rng.chance(calm * 0.3) {
                let e = self.note(What::MadePeace, a, Some(b), Some(here), why, 0);
                for (slot, (x, y)) in [(a, b), (b, a)].into_iter().enumerate() {
                    let pm = self.who_mut(x);
                    let i = match pm.ties.get(idxs[slot]) {
                        Some(t) if t.who == y => idxs[slot],
                        _ => {
                            let j = pm.tie_mut_idx(y);
                            idxs[slot] = j;
                            j
                        }
                    };
                    let t = &mut pm.ties[i];
                    t.foes = false;
                    t.like = 0.05;
                    t.because = e;
                    pm.update_tie_least(i);
                }
                if let Some(t) = t_ties {
                    self.adv_prof.meet_ties_ns += t.elapsed().as_nanos() as u64;
                }
                return;
            }
            if heat > 0.72
                && !self.is_player(angry)
                && self
                    .rng
                    .chance((heat - 0.62) * if again { 0.05 } else { 0.3 })
            {
                self.fight(angry, target, here, why);
                if let Some(t) = t_ties {
                    self.adv_prof.meet_ties_ns += t.elapsed().as_nanos() as u64;
                }
                return;
            }
        }
        if let Some(t) = t_ties {
            self.adv_prof.meet_ties_ns += t.elapsed().as_nanos() as u64;
        }
        // People who get along talk about others, and copy each other.
        let t_gos = self.prof_on.then(Instant::now);
        if ta.like > -0.1 && self.gossip(a, b, here, tb.like, tb.trust, idxs[1]) {
            (ta, tb) = self.pair_ties_cached(a, b, &mut idxs);
        }
        if tb.like > -0.1 && self.gossip(b, a, here, ta.like, ta.trust, idxs[0]) {
            (ta, tb) = self.pair_ties_cached(a, b, &mut idxs);
        }
        if let Some(t) = t_gos {
            self.adv_prof.meet_gossip_ns += t.elapsed().as_nanos() as u64;
        }
        let t_soc = self.prof_on.then(Instant::now);
        self.swap_habits(a, b, ta.like, tb.like);
        for (x, y) in [(a, b), (b, a)] {
            let (mut txy, mut tyx) = if x == a { (ta, tb) } else { (tb, ta) };
            if tyx.sore != 0 && self.may_say_sorry(x, y, here) {
                (ta, tb) = self.pair_ties_cached(a, b, &mut idxs);
                (txy, tyx) = if x == a { (ta, tb) } else { (tb, ta) };
            }
            if txy.like >= 0.3 && tyx.trust >= 0.25 && self.may_comfort(x, y, here) {
                (ta, tb) = self.pair_ties_cached(a, b, &mut idxs);
                tyx = if x == a { tb } else { ta };
            }
            if tyx.like >= 0.12 && self.may_bring(x, y, here) {
                (ta, tb) = self.pair_ties_cached(a, b, &mut idxs);
                txy = if x == a { ta } else { tb };
            }
            let has_secrets = !self.who(x).secrets.is_empty();
            if has_secrets {
                if txy.trust >= 0.55 && self.may_confide(x, y, here) {
                    (ta, tb) = self.pair_ties_cached(a, b, &mut idxs);
                }
                if self.may_tell_on(x, y, here) {
                    (ta, tb) = self.pair_ties_cached(a, b, &mut idxs);
                }
            }
        }
        self.rub_off(a, b, ta.like, ta.trust, tb.like, tb.trust);
        if ta.like > 0.3
            && ta.known > 0.35
            && ta.trust > 0.2
            && tb.like > 0.3
            && tb.known > 0.35
            && tb.trust > 0.2
            && self.promise_to_meet(a, b, here)
        {
            (ta, tb) = self.pair_ties_cached(a, b, &mut idxs);
        }
        if let Some(t) = t_soc {
            self.adv_prof.meet_social_ns += t.elapsed().as_nanos() as u64;
        }
        let t_ct = self.prof_on.then(Instant::now);
        if self.court(a, b, here) {
            (ta, tb) = self.pair_ties_cached(a, b, &mut idxs);
        }
        if let Some(t) = t_ct {
            self.adv_prof.meet_court_ns += t.elapsed().as_nanos() as u64;
        }
        // Help, and news of work.
        let t_hlp = self.prof_on.then(Instant::now);
        for (slot, (x, y)) in [(a, b), (b, a)].into_iter().enumerate() {
            // What the player gives is the player's to say.
            if self.is_player(x) {
                continue;
            }
            let mut like_xy = if slot == 0 { ta.like } else { tb.like };
            let mut dirty = false;
            let giver = self.who(x);
            let need = self.who(y);
            let hard_up = need.money < 900 && need.larder == 0;
            if hard_up && giver.money > 24_000 && giver.nature.kind + like_xy * 0.5 > 0.62 {
                let gift = 2_000 + (giver.nature.kind * 4_000.0) as i64 / 500 * 500;
                let why = self.beings[y as usize].threads.money;
                let gift = self.pay(Purse::Person(x), Purse::Person(y), gift);
                let e = self.note(What::Gave, x, Some(y), Some(here), why, gift);
                self.warm(y, x, 0.4, e);
                self.beings[y as usize].threads.money = e;
                like_xy = self.tie_like_hint(x, y, &mut idxs[slot]);
                dirty = true;
            }
            // A roof, from somebody who likes them.
            if self.who(y).home.is_none()
                && self.beings[y as usize].town == self.beings[x as usize].town
                && let Some(roof) = self.who(x).home
                && like_xy > 0.3
                && self.who(x).nature.kind + like_xy * 0.4 > 0.62
                && self.lives(roof) < 4
            {
                let why = self.beings[y as usize].threads.home;
                let e = self.note(What::TookIn, x, Some(y), Some(roof), why, 0);
                self.who_mut(y).home = Some(roof);
                self.who_mut(y).weeks_owed = 0;
                self.warm(y, x, 0.4, e);
                self.beings[y as usize].threads.home = e;
                like_xy = self.tie_like_hint(x, y, &mut idxs[slot]);
                dirty = true;
            }
            let jobless = self.who(y).job.is_none() && self.who(y).tip.is_none();
            if jobless
                && like_xy > 0.05
                && let Some(j) = self.who(x).job
            {
                let place = self.jobs[j as usize].place;
                if self.firm(place).is_some_and(|f| f.hires(self.now)) {
                    let work_what =
                        self.book.events[self.beings[y as usize].threads.work as usize].what;
                    let told_no = self.who(y).asked.iter().any(|a| {
                        a.0 == place && now - a.1 < 6 * DAY && work_what != What::RefusedFull
                    });
                    if !told_no && self.jobs.iter().any(|j| j.place == place && j.holder.is_none())
                    {
                        let why = self.beings[y as usize].threads.work;
                        let e = self.note(What::ToldOfWork, x, Some(y), Some(place), why, 0);
                        let y_p = self.who_mut(y);
                        y_p.tip = Some(place);
                        if !y_p.asked.is_empty() {
                            y_p.asked.retain(|a| a.0 != place);
                        }
                        self.beings[y as usize].threads.work = e;
                        dirty = true;
                    }
                }
            }
            if dirty && slot == 0 {
                (ta, tb) = self.pair_ties_cached(a, b, &mut idxs);
            }
        }
        if let Some(t) = t_hlp {
            self.adv_prof.meet_help_ns += t.elapsed().as_nanos() as u64;
        }
    }

    /// What two people quarrel about: whatever really stands between them.
    fn quarrel(&self, a: Id, b: Id) -> i64 {
        let (na, nb) = (self.who(a).nature, self.who(b).nature);
        if [(a, b), (b, a)]
            .iter()
            .any(|&(x, y)| self.who(x).tie(y).is_some_and(|t| t.owes > 0))
        {
            return 1;
        }
        if self.who(a).drunk.max(self.who(b).drunk) > 0.3 {
            return 2;
        }
        let (over, much) = self.who(a).values.rift(&self.who(b).values);
        if much > 1.05 {
            return 20 + over as i64;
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
        let pm = self.who_mut(who);
        let i = pm.tie_mut_idx(of);
        let t = &mut pm.ties[i];
        t.like = (t.like + by).clamp(-1.0, 1.0);
        t.known = (t.known + 0.12).min(1.0);
        t.because = because;
        t.trust = (t.trust + by * if by > 0.0 { 0.2 } else { 0.35 }).clamp(0.0, 1.0);
        if t.like < 0.0 {
            t.friends = false;
        }
        pm.update_tie_least(i);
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
                let price = self.meal_price(town);
                if self.who(id).money >= price && self.supply(town, Purse::Firm(firm)) {
                    self.pay(Purse::Person(id), Purse::Firm(firm), price);
                    self.fed(id, 0.85);
                    self.who_mut(id).bored *= 0.8;
                }
            }
            Act::Wash => {
                self.who_mut(id).grime = 0.0;
                self.beings[id as usize].on.clear();
            }
            Act::Toilet => self.who_mut(id).urge = 0.0,
            Act::Cards => self.play_cards(id, at),
            Act::Party(host) => self.after_party(id, host, at),
            Act::Circle(i) => self.after_gathering(id, i),
            Act::Along(_) if self.along.is_some_and(|a| a.0 == id) => self.part_ways(),
            Act::Shop => {
                let price = self.food_price(town);
                while self.who(id).money >= price
                    && self.who(id).larder < 7
                    && self.supply(town, Purse::Firm(firm))
                {
                    self.pay(Purse::Person(id), Purse::Firm(firm), price);
                    self.who_mut(id).larder += 1;
                }
            }
            Act::Soup => {
                self.supply(town, Purse::Town(town));
                self.fed(id, 0.7);
            }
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
                self.indulged(id, Vice::Drink, 0.4 + more, at);
                let p = self.who(id);
                let drunk = p.drunk;
                if drunk > 0.62 {
                    let why = self.why_drink(id);
                    self.beings[id as usize].threads.body =
                        self.note(What::Drunk, id, None, Some(at), why, 0);
                }
                self.may_spill(id, at);
            }
            Act::Visit(friend) => {
                let there = self.beings[friend as usize].at == at
                    && self.beings[friend as usize].trip.is_none();
                let p = self.who_mut(id);
                p.lonely *= if there { 0.25 } else { 0.8 };
                p.bored *= 0.7;
                if there && self.beings[friend as usize].alive {
                    self.meet(id, friend, at);
                }
            }
            Act::Make => {
                let hours = (self.now - self.beings[id as usize].since) as f32 / HOUR as f32;
                self.work_on_it(id, hours);
            }
            Act::Study => {
                let p = self.who_mut(id);
                p.lonely *= 0.7;
                p.bored = (p.bored + 0.1).min(1.0);
            }
            Act::Park => {
                self.who_mut(id).bored *= 0.5;
            }
            Act::Forage => self.picks_berries(id, at),
            Act::Hunt => self.hunts_here(id, at),
            Act::Fish => {
                self.who_mut(id).bored *= 0.2;
                let got = self.catch_fish(id, at, 4.0);
                if got >= 1.0 {
                    // The kitchen first. What is over is sold.
                    let keep = (6u32.saturating_sub(self.who(id).larder)).clamp(1, got as u32);
                    self.who_mut(id).larder += keep;
                    self.sell_fish(id, got as u32 - keep);
                    let why = self.beings[id as usize]
                        .threads
                        .money
                        .max(self.beings[id as usize].threads.work);
                    self.note(What::Fish, id, None, Some(at), why, got as i64);
                }
            }
            Act::SeekWork => self.ask_for_work(id, at),
            Act::Ask(friend) => self.ask_friend(id, friend, at),
            Act::SellCar => {
                if self.who_mut(id).car.take().is_some() {
                    let price = if self.who(id).car_broken {
                        45_000
                    } else {
                        120_000
                    };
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
                // Somebody else may have been quicker.
                let e = self.estate(at).copied();
                let free =
                    e.filter(|e| self.lives(at) < e.rooms as usize && self.who(id).money >= e.rent);
                if let Some(e) = free {
                    self.pay(Purse::Person(id), self.landlord(at), e.rent);
                    let p = self.who_mut(id);
                    p.home = Some(at);
                    p.weeks_owed = 0;
                    let why = self.beings[id as usize].threads.home;
                    let why = if why == 0 {
                        self.beings[id as usize].threads.work
                    } else {
                        why
                    };
                    self.note(What::FoundHome, id, None, Some(at), why, 0);
                }
            }
            Act::Heal if self.who(id).worst_open().is_some() => {
                self.treated(id, at);
                self.fed(id, 0.7);
            }
            Act::Heal => {
                let why = self.beings[id as usize].threads.body;
                if self.beings[id as usize].health > 0.6
                    && (why == 0
                        || !matches!(
                            self.book.events[why as usize].what,
                            What::Recovered | What::Treated
                        ))
                {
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
            Act::Date(with) => self.after_date(id, with, at),
            Act::Meet(with) => self.after_meeting(id, with, at),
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
        if act == Act::Sleep && self.beings[id as usize].health > 0.6 {
            self.may_fall_ill(id);
        }
    }

    fn fed(&mut self, id: Id, by: f32) {
        self.tally.meals += 1;
        let b = &mut self.beings[id as usize];
        b.hunger = (b.hunger - by).max(0.0);
        if self.is_person(id) {
            self.eats_with_hands(id);
        }
    }

    /// What somebody drinks about: what weighs on them, or else the habit.
    fn why_drink(&self, id: Id) -> EventId {
        let b = &self.beings[id as usize];
        let habit = self.who(id).craving(Vice::Drink).because;
        [self.strained_by(id), habit, b.threads.work, b.threads.love]
            .into_iter()
            .find(|&e| e != 0)
            .unwrap_or(0)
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
            // A bad back or arm makes slow work of what is done by hand.
            let p = self.who(id);
            let hand = p.job.is_some_and(|j| self.jobs[j as usize].trade.by_hand());
            let held = p.hampered(Part::Arm).max(p.hampered(Part::Back));
            let share = if hand { 1.0 - 0.35 * held } else { 1.0 };
            self.who_mut(id).worked += (worked as f32 * share) as Time;
        }
    }

    fn ask_for_work(&mut self, id: Id, place: PlaceId) {
        let heard = self.who_mut(id).tip.take_if(|t| *t == place).is_some();
        let now = self.now;
        let p = self.who_mut(id);
        if !p.asked.is_empty() {
            p.asked.retain(|a| now - a.1 < 6 * DAY && a.0 != place);
        }
        p.asked.push((place, now));
        let why = self.beings[id as usize].threads.work;
        let why = if why == 0 {
            self.beings[id as usize].threads.money
        } else {
            why
        };
        let boss = self.firm(place).and_then(|f| f.boss);
        // A word from somebody who works there is worth a lot.
        let vouch = self
            .jobs
            .iter()
            .filter(|j| j.place == place)
            .filter_map(|j| j.holder)
            .map(|h| self.who(h).likes(id))
            .fold(0.0, f32::max);
        let liked = boss.map_or(0.0, |b| self.who(b).likes(id));
        let p = self.who(id);
        let mut no = What::RefusedFull;
        let mut got = None;
        // Nobody hires who cannot pay the first wages.
        let sound = self.firm(place).is_some_and(|f| f.hires(self.now));
        for (j, job) in self
            .jobs
            .iter()
            .enumerate()
            .filter(|(_, j)| sound && j.place == place && j.holder.is_none())
        {
            let bar = job.trade.needs() - 0.15 * vouch - 0.1 * u32::from(heard) as f32;
            if liked < -0.3 {
                no = What::RefusedDislike;
            } else if p.record > 0
                && (job.trade == Trade::Officer
                    || vouch < 0.45
                        && (p.record as f32 * 0.35 + (now / DAY + id) as f32 * 0.618 % 1.0) > 0.7)
            {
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
            self.note(
                What::Hired,
                id,
                boss.filter(|&b| b != id),
                Some(place),
                why,
                trade as i64,
            )
        } else {
            let e = self.note(no, id, boss, Some(place), why, 0);
            if let Some(b) =
                boss.filter(|_| no == What::RefusedDislike || no == What::RefusedRecord)
            {
                self.warm(id, b, -0.15, e);
            }
            self.beings[id as usize].threads.money = e;
            e
        };
        self.beings[id as usize].threads.work = e;
    }

    fn ask_friend(&mut self, id: Id, friend: Id, here: PlaceId) {
        self.who_mut(id).begged = self.now;
        if self.beings[friend as usize].at != here
            || self.beings[friend as usize].trip.is_some()
            || !self.beings[friend as usize].alive
        {
            return;
        }
        let why = self.beings[id as usize].threads.money;
        let f = self.who(friend);
        let willing =
            f.nature.kind * 0.6 + f.likes(id) * 0.6 + (self.trust(friend, id) - STRANGER) * 0.5
                - if f
                    .tie(id)
                    .is_some_and(|_| self.who(id).tie(friend).is_some_and(|t| t.owes > 0))
                {
                    0.3
                } else {
                    0.0
                };
        if f.money > 14_000 && willing > 0.42 {
            let loan = self.pay(
                Purse::Person(friend),
                Purse::Person(id),
                if f.money > 60_000 { 8_000 } else { 4_000 },
            );
            let e = self.note(What::Lent, friend, Some(id), Some(here), why, loan);
            let pm = self.who_mut(id);
            let i = pm.tie_mut_idx(friend);
            pm.ties[i].owes += loan;
            pm.update_tie_least(i);
            self.vow_to_pay(id, friend, e);
            self.warm(id, friend, 0.25, e);
            self.warm(friend, id, -0.05, e);
            self.beings[id as usize].threads.money = e;
        } else {
            let broke = f.money <= 14_000;
            let e = self.note(
                What::WouldNotLend,
                friend,
                Some(id),
                Some(here),
                why,
                i64::from(broke),
            );
            self.pestered(friend, id, 0.15, e);
            self.warm(id, friend, if broke { -0.02 } else { -0.22 }, e);
            self.beings[id as usize].threads.money = e;
        }
    }

    // ---- the working world, settled by the hour ----

    pub(crate) fn settle_shift(&mut self, j: usize) {
        let Some(id) = self.jobs[j].holder else {
            return;
        };
        let Some((start, end)) = self.jobs[j].last_shift(self.now) else {
            return;
        };
        let day = start / DAY + 1;
        if self.jobs[j].settled >= day
            || end + HOUR < self.now && self.jobs[j].settled == 0 && end < 2 * HOUR
        {
            return;
        }
        self.jobs[j].settled = day;
        self.settle_work(id);
        let (trade, place, hours) = (self.jobs[j].trade, self.jobs[j].place, self.jobs[j].hours);
        let firm = self.firm_at(place);
        let town = self.land.places[place as usize].town;
        let worked = std::mem::take(&mut self.who_mut(id).worked).min(hours * HOUR + HOUR);
        let share = worked as f32 / (hours * HOUR) as f32;
        self.works_safely(id, trade, worked as f32 / HOUR as f32);
        if !self.beings[id as usize].alive {
            return;
        }
        let wage = self.wage(town, trade) * i64::from(worked) / i64::from(HOUR);
        let wage = (wage as f32 * (1.0 + self.firms[firm].raise)) as i64;
        if trade == Trade::Hand {
            self.harvest(town, worked as f32 / HOUR as f32);
        } else if trade == Trade::Mill {
            // What they made is sold out of town.
            self.pay(
                Purse::Outside,
                Purse::Firm(firm as u32),
                i64::from(worked) * 2_350 / i64::from(HOUR),
            );
        } else if trade == Trade::Mechanic {
            self.pay(
                Purse::Outside,
                Purse::Firm(firm as u32),
                i64::from(worked) * 2_700 / i64::from(HOUR),
            );
        } else if matches!(trade, Trade::Desk | Trade::Researcher) {
            // Paid for by customers all over the country.
            let sells = if trade == Trade::Desk { 3_400 } else { 5_000 };
            self.pay(
                Purse::Outside,
                Purse::Firm(firm as u32),
                i64::from(worked) * sells / i64::from(HOUR),
            );
        } else if trade == Trade::Cook {
            // People passing through eat too.
            self.pay(
                Purse::Outside,
                Purse::Firm(firm as u32),
                i64::from(worked) * 1_250 / i64::from(HOUR),
            );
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
        if share < 0.5 && self.on_strike(id).is_none() {
            self.who_mut(id).missed += 1;
            let b = &self.beings[id as usize];
            let p = self.who(id);
            // Whatever kept them away is the cause.
            let why = if p.jailed_until > start {
                b.threads.law
            } else if b.health < 0.65
                || b.act == Act::Heal
                || self.book.events[b.threads.body as usize].when + DAY > start
            {
                b.threads.body
            } else {
                0
            };
            let ill = b.health < 0.65 || b.act == Act::Heal;
            let e = self.note(What::MissedWork, id, None, Some(place), why, 0);
            let missed = self.who(id).missed;
            if missed > if ill { 6 } else { 2 } || (self.who(id).jailed_until > start && missed > 1)
            {
                self.lose_job(id, What::Fired, e, 0);
            }
        } else {
            let p = self.who_mut(id);
            p.missed = p.missed.saturating_sub(u32::from(day.is_multiple_of(5)));
        }
    }

    pub(crate) fn lose_job(&mut self, id: Id, what: What, cause: EventId, n: i64) {
        let Some(j) = self.who_mut(id).job.take() else {
            return;
        };
        self.jobs[j as usize].holder = None;
        let place = self.jobs[j as usize].place;
        let f = self.firm_at(place);
        if self.firms[f].boss == Some(id) {
            self.firms[f].boss = self
                .jobs
                .iter()
                .filter(|x| x.place == place)
                .find_map(|x| x.holder);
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
        self.wage_day();
        let people: Vec<Id> = self
            .people
            .iter()
            .copied()
            .filter(|&i| self.beings[i as usize].alive)
            .collect();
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
            if self.who(id).student.is_some() {
                // From home, or a loan.
                self.pay(Purse::Outside, Purse::Person(id), 31_000);
            }
            let Some(home) = self.who(id).home else {
                continue;
            };
            let rent = self.rent_of(id);
            if rent == 0 {
                self.who_mut(id).weeks_owed = 0;
                continue;
            }
            let landlord = self.landlord(home);
            let due = rent * (1 + i64::from(self.who(id).weeks_owed));
            if self.who(id).money >= due {
                self.pay(Purse::Person(id), landlord, due);
                self.who_mut(id).weeks_owed = 0;
                continue;
            }
            let why = self.beings[id as usize].threads.money;
            // Somebody under the same roof may pay.
            let mate = roofs[&home].iter().copied().find(|&o| {
                o != id
                    && !self.is_player(o)
                    && self.who(o).home == Some(home)
                    && self.who(o).money > due * 3
                    && self.who(o).nature.kind + self.who(o).likes(id) * 0.6 > 0.45
            });
            if let Some(m) = mate {
                self.pay(Purse::Person(m), landlord, due);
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
        self.estate_week(&people);
        for f in 0..self.firms.len() {
            let place = self.firms[f].place;
            if matches!(self.kind(place), PlaceKind::Mill | PlaceKind::Office)
                && self.now > self.firms[f].slack_until
                && self.rng.chance(0.05)
            {
                // A customer far away has gone elsewhere. The least skilled go first.
                self.firms[f].slack_until = self.now + (14 + self.rng.below(21) as Time) * DAY;
                let boss = self.firms[f].boss;
                let mut hands: Vec<(Id, usize)> = self
                    .jobs
                    .iter()
                    .filter(|j| j.place == place)
                    .filter_map(|j| {
                        j.holder
                            .filter(|&h| Some(h) != boss)
                            .map(|h| (h, j.trade as usize))
                    })
                    .collect();
                hands.sort_by(|a, b| {
                    self.who(a.0).skill[a.1]
                        .total_cmp(&self.who(b.0).skill[b.1])
                        .then(a.0.cmp(&b.0))
                });
                for &(h, _) in &hands[..hands.len() / 4] {
                    self.lose_job(h, What::LaidOff, 0, 1);
                }
            }
            if !self.firms[f].public
                && self.firms[f].cash < 60_000
                && self
                    .jobs
                    .iter()
                    .all(|j| j.place != self.firms[f].place || j.holder.is_none())
            {
                self.reopen(f, &people);
            }
        }
        // Good weeks go to the boss, very good ones out of town.
        for f in 0..self.firms.len() {
            let spare = self.firms[f].cash - 1_200_000;
            if spare > 0 && !self.firms[f].public {
                if let Some(b) = self.firms[f].boss {
                    self.pay(
                        Purse::Firm(f as u32),
                        Purse::Person(b),
                        (spare / 4).min(60_000),
                    );
                }
                self.pay(Purse::Firm(f as u32), Purse::Outside, spare / 2);
            }
        }
    }

    /// A shop that went under waits for somebody with savings and nerve.
    fn reopen(&mut self, f: usize, people: &[Id]) {
        let place = self.firms[f].place;
        let town = self.land.places[place as usize].town;
        let bosses: Vec<Id> = self.firms.iter().filter_map(|f| f.boss).collect();
        let buyer = people
            .iter()
            .copied()
            .filter(|&p| {
                self.beings[p as usize].alive
                    && self.beings[p as usize].town == town
                    && self.who(p).money > 320_000
                    && self.who(p).can_work()
                    && self.who(p).jailed_until < self.now
                    && !bosses.contains(&p)
                    && !self.is_player(p)
                    && self.who(p).nature.bold + self.who(p).nature.diligent > 0.9
            })
            .max_by_key(|&p| (self.who(p).money, p));
        if let Some(id) = buyer {
            self.open_shop(f, id);
        }
    }

    /// `id` puts most of what they have into the shop and stands behind the counter.
    pub(crate) fn open_shop(&mut self, f: usize, id: Id) {
        let place = self.firms[f].place;
        let Some(j) = self.jobs.iter().position(|j| j.place == place) else {
            return;
        };
        if let Some(was) = self.jobs[j].holder {
            self.who_mut(was).job = None;
        }
        // Gives up the old post for the new one.
        if let Some(old) = self.who_mut(id).job.take() {
            self.jobs[old as usize].holder = None;
        }
        let paid = (self.who(id).money * 4 / 5).min(3_000_000);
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
        let open = self
            .jobs
            .iter()
            .filter(|j| j.holder.is_none() && self.land.places[j.place as usize].town == town)
            .filter(|j| self.firm(j.place).is_some_and(|f| f.hires(self.now)))
            .count();
        let looking = self.beings.iter().filter(|b| b.alive && b.town == town && matches!(b.soul, Soul::Person(i) if self.folk[i as usize].job.is_none() && self.folk[i as usize].can_work())).count();
        if open < 2 + looking / 3 {
            return;
        }
        let Some(chapel) = self.land.in_town(town, PlaceKind::Chapel).next() else {
            return;
        };
        let id = self.person(town, None);
        self.who_mut(id).car = None;
        let e = self.note(What::CameToTown, id, None, Some(chapel), 0, 0);
        self.beings[id as usize].threads = Threads {
            money: e,
            work: e,
            body: 0,
            law: 0,
            home: e,
            love: 0,
            dream: 0,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decide_picks_max_score_offer_for_same_task_and_place() {
        let mut w = World::small(1);
        let id = w.people[0];
        let from = w.beings[id as usize].at;
        let place = w
            .land
            .in_town(0, PlaceKind::Park)
            .find(|&p| p != from)
            .expect("park distinct from start");
        let Town {
            facts: f, tasks: t, ..
        } = town();
        let now = f64::from(w.now);
        let b = &mut w.beings[id as usize].brain;
        b.set(f.hunger, 0.9);
        let low = vec![(f.habit, 0.0)];
        let high = vec![(f.habit, 1.0)];
        let low_s = b.score(t.eat_out, &low, now);
        let high_s = b.score(t.eat_out, &high, now);
        assert!(low_s > 0.0 && high_s > low_s, "low={low_s} high={high_s}");
        let offers = vec![
            Offer {
                task: t.eat_out,
                plan: Plan {
                    act: Act::Idle,
                    place,
                    lasts: 11 * MINUTE,
                    why: vec![Why::Hungry],
                },
                with: low,
            },
            Offer {
                task: t.eat_out,
                plan: Plan {
                    act: Act::Idle,
                    place,
                    lasts: 37 * MINUTE,
                    why: vec![Why::Hungry],
                },
                with: high,
            },
        ];
        w.decide(id, offers);
        let b = &w.beings[id as usize];
        let chosen = b
            .trip
            .as_ref()
            .map_or(b.until.saturating_sub(b.since), |tr| tr.plan.lasts);
        assert_eq!(chosen, 37 * MINUTE);
    }
}
