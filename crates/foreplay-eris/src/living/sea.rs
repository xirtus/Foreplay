//! The sea: seals and sea lions, otters in the kelp, whales that pass, and what hunts them.
//!
//! Nobody drinks here, and the danger lies between the rocks and the food. Who is there changes
//! with the month: a year of 48 days has twelve months of four. Whoever is away is at an
//! [`Offshore`](PlaceKind::Offshore) place, where nobody meets.
//!
//! From measured data, for Monterey Bay:
//! - What orcas killed there, 2006 to 2021 (McInnes 2024, 87 kills): 42 sea lions, 19 grey whale
//!   calves, 6 elephant seals, 5 harbour seals, 10 dolphins and porpoises. Calves in April
//!   and May only, over deep water; one got away into the kelp.
//! - White sharks leave when orcas come: 17 of 17 tagged ones within 8 hours (Jorgensen 2019,
//!   PMC6467992).
//! - Humpbacks go to hunting orcas and disturb them, mostly for the sake of other kinds; they
//!   mobbed in 55 of 100 meetings (Pitman 2016).
//! - Sharks bite otters and do not eat them; more than half of the dead otters found have
//!   such bites, most in late summer and autumn (Tinker 2015).
//! - Months: the sanctuary's calendar, montereybay.noaa.gov/visitor/seasons.html.
use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::mind::Offer;
use crate::living::minds::{Wild, wild};
use crate::living::nature::YEAR;
use crate::living::story::What;
use crate::living::world::World;

/// The month, 1 for January. The year of this world begins with spring, in March.
pub fn month(now: Time) -> usize {
    ((now / DAY % YEAR) as usize * 12 / YEAR as usize + 2) % 12 + 1
}

/// How many of ten are in the bay, month by month from January. Those with no line in the
/// sanctuary's calendar are GUESSES, and so are the shares.
fn there(s: Species) -> [u8; 12] {
    use Species::*;
    match s {
        // Mothers with calves on their way north, close to the shore.
        GreyWhale => [0, 0, 6, 10, 10, 0, 0, 0, 0, 0, 0, 0],
        Humpback => [0, 0, 6, 10, 10, 10, 10, 10, 10, 10, 6, 0],
        // They come for the calves, and for sea lions in autumn.
        Orca => [4, 4, 6, 10, 10, 5, 5, 5, 5, 8, 8, 5],
        // Grown ones, from late summer until the pups of the elephant seals have gone.
        WhiteShark => [8, 5, 3, 2, 2, 3, 6, 9, 10, 10, 10, 9],
        SeaLion => [7, 7, 7, 7, 6, 5, 5, 8, 10, 10, 10, 8],
        Dolphin => [6, 6, 6, 6, 6, 6, 8, 10, 10, 8, 6, 6],
        _ => [10; 12],
    }
}

/// Where it finds its food.
fn feeds(s: Species) -> &'static [PlaceKind] {
    use PlaceKind::*;
    match s {
        Species::SeaOtter => &[Kelp],
        Species::HarborSeal => &[Kelp, Shallows],
        // Shoals at the edge of the shelf, a swim away from the rocks.
        Species::SeaLion => &[Deep],
        Species::GreyWhale => &[Shallows, Deep],
        Species::WhiteShark => &[Shallows, Kelp],
        Species::Humpback => &[Deep, Shallows],
        _ => &[Deep],
    }
}

/// Where it goes for whoever it hunts.
fn hunts_in(s: Species) -> &'static [PlaceKind] {
    match s {
        Species::WhiteShark => &[PlaceKind::Shallows, PlaceKind::Kelp],
        // Sea lions over 220 m of water in the middle, calves over 420, elephant seals over 520.
        _ => &[PlaceKind::Deep],
    }
}

impl World {
    /// `id` is in the bay this month.
    pub fn in_season(&self, id: Id) -> bool {
        // The same ones come early every year.
        (id % 10) < u32::from(there(self.species(id))[month(self.now) - 1])
    }

    /// A hunter in the sea goes for what is worth most: the meat, by how often it gets it.
    pub(crate) fn best_first(&self, hunter: Species, others: &mut [Id]) {
        let n = hunter.nature();
        let worth = |o: Id| {
            let Soul::Animal(s) = self.beings[o as usize].soul else {
                return 0.0;
            };
            let works = n.prey.iter().find(|p| p.0 == s).map_or(0.0, |p| p.1);
            works * s.nature().mass.min(n.mass * 0.16)
        };
        others.sort_by(|&a, &b| worth(b).total_cmp(&worth(a)));
    }

    /// Sharks do not mean to bite otters. On one hunt in so many they take one for a seal: GUESS.
    pub(crate) fn mistakes(&self, shark: Id) -> bool {
        let turn = (self.now / (6 * HOUR)) as u32;
        (shark.wrapping_mul(31) ^ turn.wrapping_mul(0x9E37_79B1)) >> 7 & 31 == 0
    }

    pub(crate) fn weigh_sea(&mut self, id: Id, awake: f32) -> Vec<Offer> {
        let Wild {
            facts: f, tasks: t, ..
        } = wild();
        let s = self.species(id);
        let n = s.nature();
        let b = &self.beings[id as usize];
        let (at, town, hunger, tired) = (b.at, b.town, b.hunger, b.tired);
        let here = self.land.places[at as usize].pos;
        let w = &*self;
        let all = |kinds: &'static [PlaceKind]| {
            w.land.towns[town as usize]
                .places
                .clone()
                .filter(move |&p| kinds.contains(&w.kind(p)))
        };
        let metres = |p: PlaceId| w.land.places[p as usize].pos.distance(here);
        let near = |kinds: &'static [PlaceKind]| {
            let cost = |p: PlaceId| metres(p) / 2500.0 + self.fear_of(id, p);
            all(kinds).min_by(|&a, &b| cost(a).total_cmp(&cost(b)))
        };
        let offer = |task, act, place, lasts, why: &[Why], with: Vec<_>| Offer {
            task,
            plan: Plan {
                act,
                place,
                lasts,
                why: why.to_vec(),
            },
            with,
        };
        let spread = (id % 5) as Time * 11 * MINUTE;
        let mut out = Vec::with_capacity(8);
        // Out of season, or driven out: a day at sea, and then it looks again.
        let driven = s == Species::WhiteShark
            && all(&[PlaceKind::Shallows]).any(|p| self.fear_of(id, p) > 0.3);
        if (driven || !self.in_season(id))
            && let Some(off) = near(&[PlaceKind::Offshore])
        {
            let why = if driven { Why::Afraid } else { Why::Safe };
            out.push(offer(
                t.rest,
                Act::Rest,
                off,
                DAY / 2 + spread,
                &[why],
                vec![],
            ));
        } else {
            let den = match n.den {
                PlaceKind::Rocks => near(&[PlaceKind::Rocks]),
                PlaceKind::Kelp => near(&[PlaceKind::Kelp]),
                _ => near(&[PlaceKind::Deep]),
            }
            .unwrap_or(at);
            let why: &[Why] = if tired > 0.6 {
                &[Why::Tired, Why::Safe]
            } else {
                &[Why::Safe]
            };
            let lasts = 70 * MINUTE + spread;
            out.push(offer(t.rest, Act::Rest, den, lasts, why, vec![]));
            if hunger > 0.15 && n.forages > 0.0 {
                for p in all(feeds(s)) {
                    let whim = (id as f32 * 0.37 + p as f32 * 0.61).fract();
                    // The task knows no fear of its own, and what is feared seems far.
                    let far = metres(p) + 3000.0 * self.fear_of(id, p);
                    let with = vec![(f.far, far), (f.luck, whim)];
                    let lasts = 90 * MINUTE + spread;
                    out.push(offer(t.forage, Act::Forage, p, lasts, &[Why::Hungry], with));
                }
            }
            if hunger > 0.3 && !n.prey.is_empty() {
                for p in all(hunts_in(s)) {
                    let turn = (self.now / (5 * HOUR)) as f32;
                    let whim = (id as f32 * 0.71 + turn * 0.317 + p as f32 * 0.193).fract();
                    let with = vec![(f.far, metres(p)), (f.lure, 1.0), (f.luck, whim)];
                    let why = &[Why::Hungry, Why::SmellsPrey];
                    out.push(offer(t.hunt, Act::Hunt, p, 100 * MINUTE, why, with));
                }
            }
        }
        if out.len() == 1 && self.kind(at) == PlaceKind::Offshore {
            // It eats out there as well.
            self.beings[id as usize].hunger = hunger.min(0.4);
        }
        let known = [
            (f.hunger, hunger),
            (f.thirst, 0.0),
            (f.tired, tired),
            (f.awake, awake),
            (f.skill, n.forages.sqrt()),
        ];
        let brain = &mut self.beings[id as usize].brain;
        for (fact, raw) in known {
            brain.set(fact, raw);
        }
        out
    }

    /// Orcas are here, and a white shark is gone the same day. It stays away for some weeks.
    /// True when `a` and `b` are such a pair.
    pub(crate) fn clears_the_bay(&mut self, a: Id, b: Id, here: PlaceId) -> bool {
        let (orca, shark) = match (self.species(a), self.species(b)) {
            (Species::Orca, Species::WhiteShark) => (a, b),
            (Species::WhiteShark, Species::Orca) => (b, a),
            _ => return false,
        };
        if self.beings[shark as usize].trip.is_some() {
            return true;
        }
        self.note(What::StoodGround, orca, Some(shark), Some(here), 0, 0);
        let town = self.beings[shark as usize].town;
        let water: Vec<PlaceId> = self.land.towns[town as usize]
            .places
            .clone()
            .filter(|&p| matches!(self.kind(p), PlaceKind::Shallows | PlaceKind::Kelp))
            .collect();
        for p in water {
            self.frighten(shark, p, 1.0);
        }
        let off = self.land.in_town(town, PlaceKind::Offshore).next();
        if let Some(place) = off {
            self.interrupt(
                shark,
                Plan {
                    act: Act::Rest,
                    place,
                    lasts: DAY,
                    why: vec![Why::Afraid],
                },
            );
        }
        true
    }

    /// A humpback that is near hears orcas hunt and comes between. True when that saves the prey.
    pub(crate) fn comes_between(&mut self, hunter: Id, prey: Id, here: PlaceId) -> bool {
        if self.species(hunter) != Species::Orca {
            return false;
        }
        let hump = self.land.places[here as usize]
            .here
            .iter()
            .copied()
            .find(|&o| {
                let b = &self.beings[o as usize];
                b.alive && b.trip.is_none() && b.soul == Soul::Animal(Species::Humpback)
            });
        let Some(hump) = hump else { return false };
        if !self.rng.chance(0.55) {
            return false;
        }
        let e = self.note(What::StoodGround, hump, Some(hunter), Some(here), 0, 0);
        // It is often too late for the prey. GUESS.
        let saved = self.rng.chance(0.5);
        if saved {
            self.note(What::Escaped, prey, Some(hunter), Some(here), e, 0);
        }
        saved
    }
}
