//! Animals: their hours, their water, what they fear, and who eats whom.

use crate::living::chase::{self, Legs, Match};
use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::mind::Offer;
use crate::living::minds::{Wild, wild};
use crate::living::nature::Season;
use crate::living::story::What;
use crate::living::world::{Purse, World};
use crate::living::wounds::{Blow, How};

/// So hungry hunters come out in the wrong hours. GUESS, set so that lions and hyenas make about
/// 15 % of their kills between 8 and 16 (Droege 2017, PMC5215178).
const STRAYS: f32 = 0.35;

/// Which three hours of the day.
fn part_of_day(at: Time) -> usize {
    (at / (3 * HOUR) % 8) as usize
}

impl World {
    pub(crate) fn species(&self, id: Id) -> Species {
        match self.beings[id as usize].soul {
            Soul::Animal(s) => s,
            Soul::Person(_) => unreachable!("{id} is a person"),
        }
    }

    pub(crate) fn fear_of(&self, id: Id, place: PlaceId) -> f32 {
        self.beings[id as usize]
            .fear
            .iter()
            .find(|f| f.0 == place)
            .map_or(0.0, |f| f.1)
    }

    /// What somebody has learned to expect of a place at an hour, 0 to 1.
    pub(crate) fn expects_harm(&self, id: Id, place: PlaceId, at: Time) -> f32 {
        self.beings[id as usize]
            .bad_hours
            .iter()
            .find(|h| h.0 == place)
            .map_or(0.0, |h| f32::from(h.1[part_of_day(at)]) / 255.0)
    }

    /// How it went at a water at this hour. One bad time is learned nearly at once, and it
    /// takes many quiet ones to forget it. Hunters that change their hours are learned anew.
    /// People learn the hours of a street the same way ([`World::peril_at`]).
    pub(crate) fn learns_hour(&mut self, id: Id, place: PlaceId, at: Time, harm: f32) {
        if !self.is_person(id) && self.kind(place) != PlaceKind::Waterhole {
            return;
        }
        let part = part_of_day(at);
        let all = &mut self.beings[id as usize].bad_hours;
        let i = match all.iter().position(|h| h.0 == place) {
            Some(i) => i,
            None if harm > 0.0 => {
                all.push((place, [0; 8]));
                all.len() - 1
            }
            None => return,
        };
        let was = f32::from(all[i].1[part]) / 255.0;
        let now = if harm > 0.0 {
            was + 0.9 * (harm - was).max(0.0)
        } else {
            0.95 * was - 0.004
        };
        all[i].1[part] = (now.clamp(0.0, 1.0) * 255.0) as u8;
        if all[i].1 == [0; 8] {
            all.swap_remove(i);
        }
    }

    pub(crate) fn frighten(&mut self, id: Id, place: PlaceId, by: f32) {
        // A quarrel at the water is no reason to change one's hours, a hunter is.
        if by >= 0.5 && !self.is_person(id) {
            self.learns_hour(id, place, self.now, (by * 1.4).min(1.0));
        }
        let fear = &mut self.beings[id as usize].fear;
        match fear.iter_mut().find(|f| f.0 == place) {
            Some(f) => f.1 = (f.1 + by).min(1.0),
            None => fear.push((place, by)),
        }
    }

    pub(crate) fn think_animal(&mut self, id: Id) {
        self.tally.decisions += 1;
        if self.prof_on {
            self.adv_prof.animal_dec += 1;
        }
        if self.far_wildlife_lod && self.street.watch.is_none() {
            self.think_animal_far_lod(id);
            return;
        }
        let s = self.species(id);
        let n = s.nature();
        if !self.is_pet(id) && n.sea {
            let sleeps = s == Species::Bear && self.season() == Season::Winter;
            let awake = if sleeps {
                0.0
            } else {
                n.hours.activity_weight(hour(self.now))
            };
            let awake = if sleeps || n.prey.is_empty() {
                awake
            } else {
                awake.max(((self.beings[id as usize].hunger - STRAYS) * 2.0).clamp(0.0, 0.9))
            };
            let offers = self.weigh_sea(id, awake);
            self.decide(id, offers);
            return;
        }
        self.weigh_animal_into(id);
        self.decide_arena(id);
    }

    fn pick_wild_place(&self, town: u16, kind: PlaceKind, pick: usize) -> Option<PlaceId> {
        if let Some(sl) = self.land.in_town_slice(town, kind) {
            (!sl.is_empty()).then(|| sl[pick % sl.len()])
        } else {
            let count = self.land.in_town(town, kind).count();
            if count == 0 {
                None
            } else {
                self.land.in_town(town, kind).nth(pick % count)
            }
        }
    }

    fn find_wild_place_with(
        &self,
        town: u16,
        kind: PlaceKind,
        pred: impl Fn(PlaceId) -> bool,
    ) -> Option<PlaceId> {
        if let Some(sl) = self.land.in_town_slice(town, kind) {
            sl.iter().copied().find(|&p| pred(p))
        } else {
            self.land.in_town(town, kind).find(|&p| pred(p))
        }
    }

    fn move_animal_far(&mut self, id: Id, dest: PlaceId) {
        let old = self.beings[id as usize].at;
        if old == dest {
            return;
        }
        self.land.places[old as usize].here.retain(|&o| o != id);
        self.beings[id as usize].at = dest;
        self.land.places[dest as usize].here.push(id);
    }

    /// 3-hour `part_of_day` macro-cadence step for animals in unwatched quarters
    /// when `far_wildlife_lod` (`FP_ERIS_FAR_WILDLIFE=1`) is enabled. Skips
    /// 70-minute `WildSpot` / town-place scans and brain offer allocation while
    /// preserving real resource consumption (no phantom food), un-warmed `Land`
    /// fallback, real predation, pack bonding, pet feeding, and breeding.
    fn think_animal_far_lod(&mut self, id: Id) {
        let next_part = (self.now / (3 * HOUR) + 1) * (3 * HOUR);
        let macro_dur = next_part
            .saturating_sub(self.now)
            .max(2 * HOUR)
            + (id % 5) * 7 * MINUTE;

        if self.is_pet(id) {
            let (hunger, owner) = {
                let b = &self.beings[id as usize];
                (b.hunger, b.owner)
            };
            if hunger > 0.35
                && owner.is_none_or(|o| self.who(o).money > 200 || self.who(o).larder > 0)
            {
                self.eats_at_home(id);
            }
            self.beings[id as usize].thirst = 0.0;
            self.start(id, Act::Rest, macro_dur);
            return;
        }

        let s = self.species(id);
        let n = s.nature();
        let sleeps = s == Species::Bear && self.season() == Season::Winter;
        if n.sea {
            // Sea species stay on their real marine ecology, paced to the 3h macro cadence.
            let awake = if sleeps {
                0.0
            } else {
                n.hours.activity_weight(hour(self.now))
            };
            let awake = if sleeps || n.prey.is_empty() {
                awake
            } else {
                awake.max(((self.beings[id as usize].hunger - STRAYS) * 2.0).clamp(0.0, 0.9))
            };
            let offers = self.weigh_sea(id, awake);
            self.decide(id, offers);
            return;
        }

        let (at, town, hunger, thirst) = {
            let b = &self.beings[id as usize];
            (b.at, b.town, b.hunger, b.thirst)
        };
        let part = part_of_day(self.now);
        let day_idx = (self.now / DAY) as usize;
        let pick = (id as usize).wrapping_add(part).wrapping_add(day_idx);
        let awake = if sleeps {
            0.0
        } else {
            let base = n.hours.activity_weight(hour(self.now));
            if n.prey.is_empty() {
                base
            } else {
                base.max(((hunger - STRAYS) * 2.0).clamp(0.0, 0.9))
            }
        };

        // 1. Real drinking from a town Waterhole (also naturally aggregates prey & hunters).
        if thirst > 0.45
            && let Some(wp) = self.pick_wild_place(town, PlaceKind::Waterhole, pick)
        {
            if thirst > 0.55 || awake > 0.3 {
                self.move_animal_far(id, wp);
            }
            self.beings[id as usize].thirst = 0.0;
            self.learns_hour(id, wp, self.now, 0.0);
            self.tally.drinks += 1;
        } else if !sleeps && awake > 0.25 {
            // 2. Rotate across real wild spots on 3h macro-cadence so herds meet and hunters find prey.
            let dest = if !n.prey.is_empty() && hunger > 0.3 {
                // Predators seek a wild tile carrying live prey (starting at waterholes/meadows/woods).
                let has_prey = |p: PlaceId| {
                    self.land.places[p as usize].here.iter().any(|&o| {
                        o != id
                            && self.beings[o as usize].alive
                            && matches!(self.beings[o as usize].soul, Soul::Animal(os) if n.prey.iter().any(|pr| pr.0 == os))
                    })
                };
                self.find_wild_place_with(town, PlaceKind::Waterhole, has_prey)
                    .or_else(|| self.find_wild_place_with(town, PlaceKind::Meadow, has_prey))
                    .or_else(|| self.find_wild_place_with(town, PlaceKind::Woods, has_prey))
                    .or_else(|| self.pick_wild_place(town, PlaceKind::Waterhole, pick))
            } else {
                // Herd/pack species group by small cohort (`id / 3`) so pack-mates
                // naturally co-locate across wild spots and form bonds.
                let group_pick = if n.herd > 1 {
                    (id as usize / 3)
                        .wrapping_add(part)
                        .wrapping_add(day_idx)
                        .wrapping_add(s as usize)
                } else {
                    pick
                };
                let target_kind = match group_pick % 3 {
                    0 => n.den,
                    1 => PlaceKind::Meadow,
                    _ => PlaceKind::Woods,
                };
                self.pick_wild_place(town, target_kind, group_pick)
            };
            if let Some(d) = dest {
                self.move_animal_far(id, d);
            }
        }

        // 3. Real grazing from actual grass (with un-warmed `in_town()` fallback and ZERO phantom food).
        if !sleeps && self.beings[id as usize].hunger > 0.25 && n.grazes {
            let cur_at = self.beings[id as usize].at;
            let cur_h = self.beings[id as usize].hunger;
            let want = (cur_h * n.mass * 0.08).min(n.mass * 0.05);
            let min_bite = (n.mass * 0.05).min(0.01_f32.max(want * 0.1));
            let graze_at = if self.land.places[cur_at as usize].grass >= min_bite
                && matches!(
                    self.land.places[cur_at as usize].kind,
                    PlaceKind::Meadow | PlaceKind::Woods | PlaceKind::Farm
                )
                && (self.land.places[cur_at as usize].kind != PlaceKind::Farm
                    || s == Species::Rabbit)
            {
                Some(cur_at)
            } else {
                let has_grass = |p: PlaceId| self.land.places[p as usize].grass > 0.0;
                self.find_wild_place_with(town, PlaceKind::Meadow, has_grass)
                    .or_else(|| self.find_wild_place_with(town, PlaceKind::Woods, has_grass))
                    .or_else(|| {
                        if s == Species::Rabbit {
                            self.find_wild_place_with(town, PlaceKind::Farm, has_grass)
                        } else {
                            None
                        }
                    })
            };
            if let Some(gp) = graze_at {
                self.move_animal_far(id, gp);
                let place = &mut self.land.places[gp as usize];
                let ate = want.min(place.grass);
                if ate > 0.0 {
                    place.grass -= ate;
                    let drop = ate / (n.mass * 0.08);
                    let b = &mut self.beings[id as usize];
                    b.hunger = (b.hunger - drop).max(0.0);
                    self.tally.meals += 1;
                }
            }
        }

        // 4. Real predation (with `Act::Hunt` active so `hunts()` triggers honestly) and same-species pack bonding.
        let here = self.beings[id as usize].at;
        if !sleeps && self.land.places[here as usize].here.len() > 1 {
            if !n.prey.is_empty() && (awake > 0.2 || self.beings[id as usize].hunger > 0.3) {
                self.beings[id as usize].act = Act::Hunt;
                self.meet_wild(id, here);
                if !self.beings[id as usize].alive || self.beings[id as usize].trip.is_some() {
                    return;
                }
            } else {
                // Co-located same-species encounter for herd/pack bonding (`What::Bonded`).
                self.beings[id as usize].act = Act::Roam;
                let my_soul = Soul::Animal(s);
                let mut peers = [0u32; 2];
                let mut n_peers = 0usize;
                for &o in &self.land.places[here as usize].here {
                    if o != id
                        && self.beings[o as usize].alive
                        && self.beings[o as usize].trip.is_none()
                        && self.beings[o as usize].soul == my_soul
                    {
                        peers[n_peers] = o;
                        n_peers += 1;
                        if n_peers == 2 {
                            break;
                        }
                    }
                }
                for &peer in &peers[..n_peers] {
                    if self.beings[id as usize].alive && self.beings[peer as usize].alive {
                        self.face(id, peer, here);
                    }
                }
            }
        }

        // 5. Real secondary food sources (carcasses, mice, fish, berries, diner scraps) — ZERO phantom food!
        if !sleeps && self.beings[id as usize].hunger > 0.3 {
            if (n.scavenges || !n.prey.is_empty()) && !self.carcasses.is_empty() {
                let scavenges = n.scavenges;
                let found_c = self.carcasses.iter().enumerate().find_map(|(ci, c)| {
                    if c.meat <= 0.1 || self.land.places[c.place as usize].town != town {
                        return None;
                    }
                    if !scavenges && c.event != 0 && self.book.events[c.event as usize].who != id {
                        return None;
                    }
                    Some((ci, c.place))
                });
                if let Some((ci, cp)) = found_c {
                    self.move_animal_far(id, cp);
                    let full = n.mass * 0.16;
                    let ate = (self.beings[id as usize].hunger * full).min(self.carcasses[ci].meat);
                    if ate > 0.0 {
                        self.carcasses[ci].meat -= ate;
                        let (of, event) = (self.carcasses[ci].of, self.carcasses[ci].event);
                        let b = &mut self.beings[id as usize];
                        b.hunger = (b.hunger - ate / full).max(0.0);
                        self.tally.meals += 1;
                        if ate > full * 0.3
                            && s != Species::Crow
                            && self.book.events[event as usize].who != id
                        {
                            self.note(What::Scavenged, id, Some(of), Some(cp), event, 0);
                        }
                    }
                }
            }
            if self.beings[id as usize].hunger > 0.3 && n.mouses > 0.0 {
                let has_mice = |p: PlaceId| self.land.places[p as usize].small.mice > 1.0;
                let cur_at = self.beings[id as usize].at;
                let mp = if has_mice(cur_at) {
                    Some(cur_at)
                } else {
                    self.find_wild_place_with(town, PlaceKind::Meadow, has_mice)
                        .or_else(|| self.find_wild_place_with(town, PlaceKind::Woods, has_mice))
                        .or_else(|| self.find_wild_place_with(town, PlaceKind::Farm, has_mice))
                };
                if let Some(mp) = mp {
                    self.move_animal_far(id, mp);
                    let luck = self.rng.range(0.3, 1.0);
                    let small = &mut self.land.places[mp as usize].small;
                    let mousing = small.mousing();
                    if mousing > 0.0 {
                        let found = n.mouses * mousing * luck;
                        small.mice = (small.mice - found * n.mass * 0.16 / 0.02 * 0.5).max(0.0);
                        let b = &mut self.beings[id as usize];
                        b.hunger = (b.hunger - found).max(0.0);
                        if found > 0.3 && n.mouses > 0.5 {
                            self.note(What::CaughtMice, id, None, Some(mp), 0, 0);
                        }
                    }
                }
            }
            if self.beings[id as usize].hunger > 0.3 && n.fishes > 0.0 {
                let has_fish = |p: PlaceId| self.land.places[p as usize].small.fishing() > 0.0;
                if let Some(wp) = self.find_wild_place_with(town, PlaceKind::Waterhole, has_fish) {
                    self.move_animal_far(id, wp);
                    let got = self.catch_fish(id, wp, n.fishes);
                    if got > 0.0 {
                        let b = &mut self.beings[id as usize];
                        b.hunger = (b.hunger - got * 2.5 / (n.mass * 0.16)).max(0.0);
                        if got >= 1.0 {
                            self.tally.meals += 1;
                            self.note(What::CaughtFish, id, None, Some(wp), 0, got as i64);
                        }
                    }
                }
            }
            if self.beings[id as usize].hunger > 0.3 && n.forages > 0.0 {
                let has_berries = |p: PlaceId| self.land.places[p as usize].small.berries > 0.002;
                let cur_at = self.beings[id as usize].at;
                let fp = if has_berries(cur_at) {
                    Some(cur_at)
                } else {
                    self.find_wild_place_with(town, PlaceKind::Woods, has_berries)
                        .or_else(|| self.find_wild_place_with(town, PlaceKind::Meadow, has_berries))
                };
                if let Some(fp) = fp {
                    self.move_animal_far(id, fp);
                    let luck = self.rng.range(0.1, 0.42);
                    let small = &mut self.land.places[fp as usize].small;
                    let take = (0.002 * n.mass.sqrt()).min(small.berries);
                    if take > 0.0 {
                        let scale = take / (0.002 * n.mass.sqrt()).max(1e-6);
                        small.berries -= take;
                        let found = n.forages * luck * scale;
                        let b = &mut self.beings[id as usize];
                        b.hunger = (b.hunger - found).max(0.0);
                    }
                }
            }
            if self.beings[id as usize].hunger > 0.3
                && s == Species::Raccoon
                && dark(self.now) > 0.6
            {
                let has_scraps = |p: PlaceId| self.land.places[p as usize].scraps > 0.4;
                if let Some(dp) = self.find_wild_place_with(town, PlaceKind::Diner, has_scraps) {
                    self.move_animal_far(id, dp);
                    let ate = self.land.places[dp as usize].scraps.min(1.2);
                    self.land.places[dp as usize].scraps -= ate;
                    let b = &mut self.beings[id as usize];
                    b.hunger = (b.hunger - ate / 1.2).max(0.0);
                    self.note(What::Bins, id, None, Some(dp), 0, 0);
                }
            }
        }

        // Preserve `at` reference in case animal stayed put.
        let _ = at;
        let resting = sleeps || awake <= 0.12 || self.beings[id as usize].tired > 0.72;
        let next_act = if resting { Act::Rest } else { Act::Roam };
        let dur = if resting && self.beings[id as usize].hunger < 0.7 && self.beings[id as usize].thirst < 0.7 {
            macro_dur + 3 * HOUR
        } else {
            macro_dur
        };
        self.start(id, next_act, dur);
    }

    pub(crate) fn weigh_animal(&mut self, id: Id) -> Vec<Offer> {
        let s = self.species(id);
        let n = s.nature();
        if !self.is_pet(id) && n.sea {
            let sleeps = s == Species::Bear && self.season() == Season::Winter;
            let awake = if sleeps {
                0.0
            } else {
                n.hours.activity_weight(hour(self.now))
            };
            let awake = if sleeps || n.prey.is_empty() {
                awake
            } else {
                awake.max(((self.beings[id as usize].hunger - STRAYS) * 2.0).clamp(0.0, 0.9))
            };
            return self.weigh_sea(id, awake);
        }
        self.weigh_animal_into(id);
        self.offers.to_offers()
    }

    fn weigh_animal_into(&mut self, id: Id) {
        let Wild {
            facts: f, tasks: t, ..
        } = wild();
        let s = self.species(id);
        let n = s.nature();
        let now = self.now;
        let sleeps = s == Species::Bear && self.season() == Season::Winter;
        let awake = if sleeps {
            0.0
        } else {
            n.hours.activity_weight(hour(now))
        };
        if self.is_pet(id) {
            self.weigh_pet_into(id, awake);
            return;
        }
        // Hours are a habit. An empty stomach breaks it, and a hunter comes out by day.
        let awake = if sleeps || n.prey.is_empty() {
            awake
        } else {
            awake.max(((self.beings[id as usize].hunger - STRAYS) * 2.0).clamp(0.0, 0.9))
        };
        let mut w = std::mem::take(&mut self.offers);
        w.clear();
        let (at, town, hunger, thirst, tired) = {
            let b = &self.beings[id as usize];
            (b.at, b.town, b.hunger, b.thirst, b.tired)
        };
        let known = [
            (f.hunger, hunger),
            (f.thirst, thirst),
            (f.tired, tired),
            (f.awake, awake),
            (f.skill, n.forages.sqrt()),
        ];
        let land = &self.land;
        let here = land.places[at as usize].pos;
        let fear_list = &self.beings[id as usize].fear;
        let bad_hours = &self.beings[id as usize].bad_hours;
        let part = part_of_day(now);
        let expects_harm = |place: PlaceId| -> f32 {
            if bad_hours.is_empty() {
                0.0
            } else {
                bad_hours
                    .iter()
                    .find(|h| h.0 == place)
                    .map_or(0.0, |h| f32::from(h.1[part]) / 255.0)
            }
        };

        // Gather all wild/farm places once (zero full-town scans when `kind_ranges` is warmed)
        // in exact ascending `PlaceId` order.
        #[derive(Clone, Copy)]
        struct WildSpot {
            id: PlaceId,
            kind: PlaceKind,
            dist: f32,
            fear: f32,
        }
        const WILD_CAP: usize = 32;
        let mut wild_stack = [WildSpot {
            id: 0,
            kind: PlaceKind::Meadow,
            dist: -1.0,
            fear: f32::NAN,
        }; WILD_CAP];
        let mut wild_overflow: Vec<WildSpot> = Vec::new();
        let mut wild_len = 0usize;
        let mut overflow = false;
        let from_slices = {
            const KINDS: [PlaceKind; 5] = [
                PlaceKind::Farm,
                PlaceKind::Waterhole,
                PlaceKind::Meadow,
                PlaceKind::Woods,
                PlaceKind::Ridge,
            ];
            let mut ok = true;
            let mut sorted = true;
            let mut prev_id = 0u32;
            let mut len = 0usize;
            for k in KINDS {
                let Some(slice) = land.in_town_slice(town, k) else {
                    ok = false;
                    break;
                };
                if len + slice.len() > WILD_CAP {
                    ok = false;
                    break;
                }
                for &p in slice {
                    if len > 0 && p < prev_id {
                        sorted = false;
                    }
                    prev_id = p;
                    wild_stack[len] = WildSpot {
                        id: p,
                        kind: k,
                        dist: -1.0,
                        fear: f32::NAN,
                    };
                    len += 1;
                }
            }
            if ok {
                if !sorted {
                    wild_stack[..len].sort_unstable_by_key(|sp| sp.id);
                }
                wild_len = len;
                true
            } else {
                false
            }
        };
        if !from_slices {
            for p in land.towns[town as usize].places.clone() {
                let k = land.places[p as usize].kind;
                if matches!(
                    k,
                    PlaceKind::Waterhole
                        | PlaceKind::Meadow
                        | PlaceKind::Woods
                        | PlaceKind::Ridge
                        | PlaceKind::Farm
                ) {
                    let spot = WildSpot {
                        id: p,
                        kind: k,
                        dist: -1.0,
                        fear: f32::NAN,
                    };
                    if !overflow && wild_len < WILD_CAP {
                        wild_stack[wild_len] = spot;
                        wild_len += 1;
                    } else {
                        if !overflow {
                            wild_overflow.extend_from_slice(&wild_stack[..wild_len]);
                            overflow = true;
                        }
                        wild_overflow.push(spot);
                    }
                }
            }
        }
        let spots: &mut [WildSpot] = if overflow {
            &mut wild_overflow
        } else {
            &mut wild_stack[..wild_len]
        };
        let get_dist = |sp: &mut WildSpot| -> f32 {
            if sp.dist < 0.0 {
                sp.dist = land.places[sp.id as usize].pos.distance(here);
            }
            sp.dist
        };
        let get_fear = |sp: &mut WildSpot| -> f32 {
            if fear_list.is_empty() {
                return 0.0;
            }
            if sp.fear.is_nan() {
                sp.fear = fear_list
                    .iter()
                    .find(|fl| fl.0 == sp.id)
                    .map_or(0.0, |fl| fl.1);
            }
            sp.fear
        };

        // Rest where it is hidden, longest in the wrong hours.
        // Safe, near, and not too long a walk to the water everybody shares.
        // Prides and packs that are not full lie in the shade by the water, where prey must come:
        // lions stay six to seven hours at a time (Hwange, pcjournal.705).
        let waits = n.herd > 1 && !n.prey.is_empty() && n.mass > 20.0 && hunger > 0.45;
        let mut water_idx = 0usize;
        let mut water_count = 0usize;
        for (idx, sp) in spots.iter().enumerate() {
            if sp.kind == PlaceKind::Waterhole {
                water_idx = idx;
                water_count += 1;
            }
        }
        let mut best_den: Option<(PlaceId, f32)> = None;
        for i in 0..spots.len() {
            let sp_id = spots[i].id;
            let sp_kind = spots[i].kind;
            if sp_kind == PlaceKind::Farm {
                continue;
            }
            if !(sp_kind == n.den || waits && sp_kind == PlaceKind::Waterhole) {
                continue;
            }
            let fear = get_fear(&mut spots[i]);
            let p_pos = land.places[sp_id as usize].pos;
            if let Some((_, best_h)) = best_den {
                if fear > best_h {
                    continue;
                }
                let bound = (best_h - fear) * 2500.0;
                let slack = bound * 1.0001 + 0.01;
                if p_pos.distance_squared(here) > slack * slack {
                    continue;
                }
            }
            let m = get_dist(&mut spots[i]);
            let wd = match land.nearest_cached(sp_id, town, PlaceKind::Waterhole) {
                Some(Some(wp)) => land.places[wp as usize].pos.distance(p_pos).min(6000.0),
                Some(None) => 6000.0,
                None if water_count == 0 => 6000.0,
                None if water_count == 1 => {
                    let wp = spots[water_idx].id;
                    land.places[wp as usize].pos.distance(p_pos).min(6000.0)
                }
                None => {
                    let mut min_sq = 6000.0_f32 * 6000.0_f32;
                    for w_sp in spots.iter() {
                        if w_sp.kind == PlaceKind::Waterhole {
                            let d2 = land.places[w_sp.id as usize].pos.distance_squared(p_pos);
                            if d2 < min_sq {
                                min_sq = d2;
                            }
                        }
                    }
                    min_sq.sqrt().min(6000.0)
                }
            };
            let h = m / 2500.0 + wd / 5000.0 + fear;
            if best_den.is_none_or(|(_, bh)| h.total_cmp(&bh).is_lt()) {
                best_den = Some((sp_id, h));
            }
        }
        let den = best_den.map_or(at, |(p, _)| p);
        let spread = (id % 5) as Time * 11 * MINUTE;
        w.add(
            t.rest,
            Act::Rest,
            Some(den),
            70 * MINUTE + spread,
            if sleeps {
                &[Why::Winter]
            } else if tired > 0.6 {
                &[Why::Tired, Why::Safe]
            } else {
                &[Why::Safe]
            },
            &[],
        );

        for sp in spots.iter_mut() {
            if sp.kind != PlaceKind::Waterhole {
                continue;
            }
            let wp = sp.id;
            let fear = get_fear(sp);
            let fear = fear.max(expects_harm(wp));
            w.add(
                t.drink,
                Act::Drink,
                Some(wp),
                (6 + id % 9) * MINUTE,
                if fear > 0.3 {
                    &[Why::Thirsty, Why::Afraid]
                } else {
                    &[Why::Thirsty]
                },
                &[(f.fear, fear)],
            );
        }
        if hunger > 0.15 {
            if n.grazes {
                for sp in spots.iter_mut() {
                    if !matches!(
                        sp.kind,
                        PlaceKind::Meadow | PlaceKind::Woods | PlaceKind::Farm
                    ) {
                        continue;
                    }
                    let g = sp.id;
                    let place = &land.places[g as usize];
                    if place.grass < n.mass * 0.05
                        || place.kind == PlaceKind::Farm && s != Species::Rabbit
                    {
                        continue;
                    }
                    let fear = get_fear(sp);
                    let with = [
                        (f.fear, fear),
                        (f.far, get_dist(sp)),
                        (f.grass, place.grass / place.grass_max),
                    ];
                    w.add(
                        t.graze,
                        Act::Graze,
                        Some(g),
                        80 * MINUTE + spread,
                        if fear > 0.3 {
                            &[Why::Hungry, Why::Afraid]
                        } else {
                            &[Why::Hungry]
                        },
                        &with,
                    );
                }
            }
            if n.forages > 0.0 {
                let forage_base = id as f32 * 0.37;
                for sp in spots.iter_mut() {
                    if !matches!(sp.kind, PlaceKind::Meadow | PlaceKind::Woods) {
                        continue;
                    }
                    let g = sp.id;
                    let whim = (forage_base + g as f32 * 0.61).fract();
                    w.add(
                        t.forage,
                        Act::Forage,
                        Some(g),
                        90 * MINUTE + spread,
                        &[Why::Hungry],
                        &[(f.far, get_dist(sp)), (f.luck, whim)],
                    );
                }
            }
        }
        if hunger > 0.15 && n.mouses > 0.0 {
            let mouse_base = id as f32 * 0.43;
            for sp in spots.iter_mut() {
                if !matches!(
                    sp.kind,
                    PlaceKind::Meadow | PlaceKind::Woods | PlaceKind::Farm
                ) {
                    continue;
                }
                let g = sp.id;
                let whim = (mouse_base + g as f32 * 0.57).fract();
                w.add(
                    t.mouse,
                    Act::Mouse,
                    Some(g),
                    80 * MINUTE + spread,
                    &[Why::Hungry, Why::ManyMice],
                    &[
                        (f.far, get_dist(sp)),
                        (f.luck, whim),
                        (f.plenty, land.places[g as usize].small.mousing()),
                    ],
                );
            }
        }
        if hunger > 0.15 && n.fishes > 0.0 {
            for sp in spots.iter_mut() {
                if sp.kind != PlaceKind::Waterhole {
                    continue;
                }
                let wp = sp.id;
                let small = &land.places[wp as usize].small;
                w.add(
                    t.catch,
                    Act::Catch,
                    Some(wp),
                    80 * MINUTE + spread,
                    if small.salmon > small.fish {
                        &[Why::Hungry, Why::SalmonRun]
                    } else {
                        &[Why::Hungry]
                    },
                    &[
                        (f.far, get_dist(sp)),
                        (f.fear, get_fear(sp)),
                        (f.plenty, small.fishing() / 2.0),
                    ],
                );
            }
        }
        if (n.scavenges || !n.prey.is_empty()) && !self.carcasses.is_empty() {
            const MAX_CARCASS_SQ: f32 = 1800.0 * 1800.0;
            let scavenges = n.scavenges;
            for (i, c) in self.carcasses.iter().enumerate() {
                if !(c.meat > 0.3) || !(c.pos.distance_squared(here) < MAX_CARCASS_SQ) {
                    continue;
                }
                let place = &land.places[c.place as usize];
                if place.town != town {
                    continue;
                }
                if !scavenges && c.event != 0 && self.book.events[c.event as usize].who != id {
                    continue;
                }
                let far = place.pos.distance(here);
                w.add(
                    t.carcass,
                    Act::Carcass(i as u32),
                    Some(c.place),
                    50 * MINUTE,
                    &[Why::Hungry, Why::FoundCarcass],
                    &[(f.far, far)],
                );
            }
        }
        if !n.prey.is_empty() && hunger > 0.3 {
            // Goes where prey was met before, and always to the water.
            let hunt_base = id as f32 * 0.71 + (now / (5 * HOUR)) as f32 * 0.317;
            for sp in spots.iter_mut() {
                if !matches!(
                    sp.kind,
                    PlaceKind::Waterhole | PlaceKind::Meadow | PlaceKind::Woods
                ) {
                    continue;
                }
                let g = sp.id;
                let whim = (hunt_base + g as f32 * 0.193).fract();
                let lure = u8::from(sp.kind == PlaceKind::Waterhole).into();
                w.add(
                    t.hunt,
                    Act::Hunt,
                    Some(g),
                    100 * MINUTE,
                    &[Why::Hungry, Why::SmellsPrey],
                    &[(f.far, get_dist(sp)), (f.lure, lure), (f.luck, whim)],
                );
            }
        }
        if s == Species::Raccoon && dark(now) > 0.7 {
            let fear_of = |p: PlaceId| {
                if fear_list.is_empty() {
                    0.0
                } else {
                    fear_list.iter().find(|fl| fl.0 == p).map_or(0.0, |fl| fl.1)
                }
            };
            if let Some(diners) = self.land.in_town_slice(town, PlaceKind::Diner) {
                for &d in diners {
                    if self.land.places[d as usize].scraps > 0.4 {
                        w.add(
                            t.bins,
                            Act::Bins,
                            Some(d),
                            40 * MINUTE,
                            &[Why::Hungry, Why::TownIsQuiet],
                            &[(f.fear, fear_of(d))],
                        );
                    }
                }
            } else {
                for d in self.land.in_town(town, PlaceKind::Diner) {
                    if self.land.places[d as usize].scraps > 0.4 {
                        w.add(
                            t.bins,
                            Act::Bins,
                            Some(d),
                            40 * MINUTE,
                            &[Why::Hungry, Why::TownIsQuiet],
                            &[(f.fear, fear_of(d))],
                        );
                    }
                }
            }
        }
        // What people leave out smells of food, once the streets are empty.
        // Bears come into town when there is too little outside.
        let bold = if s == Species::Bear { 0.6 } else { 0.3 };
        if n.scavenges && hunger > bold && (dark(now) > 0.6 || s == Species::Crow) && !self.lying.is_empty() {
            // The shy ones stay out of the streets.
            let reach = if s == Species::Coyote { 700.0 } else { 1800.0 };
            let shy = if n.mass > 10.0 { 0.25 } else { 0.0 };
            for (p, smell, far) in self.scents(id, reach) {
                let fear = if fear_list.is_empty() {
                    shy
                } else {
                    fear_list.iter().find(|fl| fl.0 == p).map_or(0.0, |fl| fl.1) + shy
                };
                w.add(
                    t.nose,
                    Act::Nose,
                    Some(p),
                    25 * MINUTE,
                    &[Why::Hungry, Why::SmellsFood],
                    &[(f.fear, fear), (f.far, far), (f.lure, smell.min(1.0))],
                );
            }
        }
        if s == Species::Coyote && dark(now) > 0.7 && hunger > 0.3 && self.hens[town as usize] > 0 {
            let whim = (id as f32 * 0.53 + (now / (9 * HOUR)) as f32 * 0.271).fract();
            for sp in spots.iter_mut() {
                if sp.kind != PlaceKind::Farm {
                    continue;
                }
                let p = sp.id;
                let fear = get_fear(sp);
                w.add(
                    t.hens,
                    Act::Hens,
                    Some(p),
                    25 * MINUTE,
                    &[Why::Hungry, Why::TownIsQuiet],
                    &[(f.fear, fear), (f.luck, whim)],
                );
            }
        }
        let brain = &mut self.beings[id as usize].brain;
        for (fact, raw) in known {
            brain.set(fact, raw);
        }
        self.offers = w;
    }

    /// Cats and dogs: home, the bowl, and whatever is going on in the street.
    fn weigh_pet_into(&mut self, id: Id, awake: f32) {
        let Wild {
            facts: f, tasks: t, ..
        } = wild();
        let mut w = std::mem::take(&mut self.offers);
        w.clear();
        let s = self.species(id);
        let (now, b) = (self.now, &self.beings[id as usize]);
        let (at, town, owner) = (b.at, b.town, b.owner);
        let known = [
            (f.hunger, b.hunger),
            (f.thirst, b.thirst),
            (f.tired, b.tired),
            (f.awake, awake),
            (f.skill, 0.0),
        ];
        let (hunger, thirst, has_fear) = (b.hunger, b.thirst, !b.fear.is_empty());
        let home = self.pet_home(id).unwrap_or(at);
        let here = self.land.places[at as usize].pos;
        let metres = |p: PlaceId| self.land.places[p as usize].pos.distance(here);
        w.add(
            t.rest,
            Act::Rest,
            Some(home),
            90 * MINUTE + (id % 5) * 11 * MINUTE,
            &[Why::Safe],
            &[],
        );
        if thirst > 0.2 {
            w.add(
                t.drink,
                Act::Drink,
                Some(home),
                3 * MINUTE,
                &[Why::Thirsty],
                &[(f.fear, 0.0)],
            );
        }
        if hunger > 0.15 {
            // The bowl is full while there is something for it.
            if owner.is_none_or(|o| self.who(o).money > 200 || self.who(o).larder > 0) {
                let with = [(f.far, metres(home))];
                w.add(
                    t.bowl,
                    Act::Bowl,
                    Some(home),
                    8 * MINUTE,
                    &[Why::Hungry],
                    &with,
                );
            }
            if !self.lying.is_empty() {
                for (p, smell, far) in self.scents(id, 600.0) {
                    let fear = if has_fear { self.fear_of(id, p) } else { 0.0 };
                    let with = [(f.fear, fear), (f.far, far), (f.lure, smell.min(1.0))];
                    let why = [Why::Hungry, Why::SmellsFood];
                    w.add(t.nose, Act::Nose, Some(p), 10 * MINUTE, &why, &with);
                }
            }
        }
        // A dog goes where its owner is. A cat goes where it likes.
        let whim_id = id as f32 * 0.37;
        let whim_hour = (now / (3 * HOUR)) as f32 * 0.283;
        let whim = |p: PlaceId| (whim_id + p as f32 * 0.61 + whim_hour).fract();
        let mut best: [Option<(PlaceId, f32, f32)>; 2] = [None, None];
        let mut keep = |p: PlaceId, lure: f32| {
            let score = whim(p) + lure;
            if best[0].is_none_or(|b| score.total_cmp(&b.2).is_gt()) {
                best[1] = best[0];
                best[0] = Some((p, lure, score));
            } else if best[1].is_none_or(|b| score.total_cmp(&b.2).is_gt()) {
                best[1] = Some((p, lure, score));
            }
        };
        match (s, owner) {
            (Species::Dog, Some(o)) => {
                let o = &self.beings[o as usize];
                if o.trip.is_none() && matches!(o.act, Act::Park | Act::Idle | Act::Fish | Act::Bar)
                {
                    keep(o.at, 1.0);
                }
            }
            _ => {
                for p in self.land.towns[town as usize].places.clone() {
                    let pl = &self.land.places[p as usize];
                    if pl.pos.distance_squared(here) < 500.0 * 500.0
                        && pl.kind != PlaceKind::Police
                    {
                        // Where there is company at night, and something falls off the table.
                        let lure = match pl.kind {
                            PlaceKind::Bar | PlaceKind::Diner => 0.35,
                            _ => 0.0,
                        };
                        keep(p, lure);
                    }
                }
            }
        }
        for (p, lure, _) in best.into_iter().flatten() {
            let fear = if has_fear { self.fear_of(id, p) } else { 0.0 };
            let with = [(f.fear, fear), (f.luck, whim(p)), (f.lure, lure)];
            let lasts = 35 * MINUTE + (id % 7) * 5 * MINUTE;
            w.add(t.roam, Act::Roam, Some(p), lasts, &[Why::Bored], &with);
        }
        let brain = &mut self.beings[id as usize].brain;
        for (fact, raw) in known {
            brain.set(fact, raw);
        }
        self.offers = w;
    }

    fn eats_at_home(&mut self, id: Id) {
        if let Some(o) = self.beings[id as usize].owner {
            self.pay(Purse::Person(o), Purse::Outside, 90);
        }
        self.beings[id as usize].hunger = 0.0;
        self.tally.meals += 1;
    }

    pub(crate) fn begin_animal(&mut self, id: Id, plan: Plan) {
        let here = plan.place;
        self.start(id, plan.act, plan.lasts);
        self.meet_wild(id, here);
    }

    /// Somebody new is here. Hunters look at prey, prey looks for hunters.
    fn meet_wild(&mut self, id: Id, here: PlaceId) {
        let here_kind = self.kind(here);
        if self.is_pet(id) && !here_kind.wild() {
            return;
        }
        const OTHERS_CAP: usize = 32;
        let mut others_stack = [0u32; OTHERS_CAP];
        let mut others_overflow: Vec<Id> = Vec::new();
        let mut others_len = 0usize;
        let mut overflow = false;
        for &o in &self.land.places[here as usize].here {
            if o != id && self.beings[o as usize].trip.is_none() {
                if !overflow && others_len < OTHERS_CAP {
                    others_stack[others_len] = o;
                    others_len += 1;
                } else {
                    if !overflow {
                        others_overflow.extend_from_slice(&others_stack[..others_len]);
                        overflow = true;
                    }
                    others_overflow.push(o);
                }
            }
        }
        let others: &mut [Id] = if overflow {
            &mut others_overflow
        } else {
            &mut others_stack[..others_len]
        };
        if others.is_empty() {
            return;
        }
        let me = self.species(id);
        if me.nature().sea {
            self.best_first(me, others);
        }
        for &o in &*others {
            if !self.beings[id as usize].alive || self.beings[id as usize].trip.is_some() {
                return;
            }
            if !self.beings[o as usize].alive {
                continue;
            }
            match self.beings[o as usize].soul {
                Soul::Animal(s) => {
                    if here_kind == PlaceKind::Offshore || self.clears_the_bay(id, o, here) {
                        continue;
                    }
                    if self.hunts(id, me, s) {
                        self.try_kill(id, o, here);
                    } else if self.hunts(o, s, me) {
                        self.try_kill(o, id, here);
                    } else if me != s && s == Species::Hippo {
                        self.clears_the_water(o, id, here);
                    } else if me != s && me == Species::Hippo {
                        self.clears_the_water(id, o, here);
                    } else {
                        self.face(id, o, here);
                    }
                }
                Soul::Person(_) => self.meet_human(id, o, here),
            }
        }
        // Once in a while a quiet moment at the water is worth a line.
        if here_kind == PlaceKind::Waterhole
            && self.beings[id as usize].alive
            && matches!(me, Species::Puma | Species::Deer)
            && let Some(&p) = others.iter().find(|&&o| {
                self.is_person(o)
                    && self.beings[o as usize].alive
                    && self.beings[o as usize].act == Act::Fish
            })
            && self.rng.chance(0.25)
        {
            self.note(What::MetAtWater, p, Some(id), Some(here), 0, 0);
        }
    }

    fn hunts(&self, hunter: Id, h: Species, prey: Species) -> bool {
        let b = &self.beings[hunter as usize];
        h.nature().prey.iter().any(|p| p.0 == prey)
            && (prey != Species::SeaOtter || self.mistakes(hunter))
            && b.hunger > if b.act == Act::Hunt { 0.25 } else if b.act == Act::Rest && self.kind(b.at) == PlaceKind::Waterhole { 0.5 } else { 0.55 }
            // What waits by the water or in it is never quite asleep, and the starving wake up.
            && (b.act != Act::Rest || self.kind(b.at) == PlaceKind::Waterhole || b.hunger > 0.8)
    }

    /// How well this body runs today: born so, fed, rested and healthy.
    pub(crate) fn fit(&self, id: Id) -> f32 {
        let b = &self.beings[id as usize];
        chase::born(id) * (0.55 + 0.45 * b.health) * (1.0 - 0.12 * b.hunger.max(b.thirst))
    }

    fn try_kill(&mut self, hunter: Id, prey: Id, here: PlaceId) {
        let (h, p) = (self.species(hunter), self.species(prey));
        let Some(both) = Match::of(h, p) else { return };
        // Single pass over `places[here].here`: gather herd, eyes, pack count (capped at 2),
        // and the weakest of the first `chase::SEEN` live stationary non-pet prey.
        const HERD_CAP: usize = 32;
        let mut herd_stack = [0u32; HERD_CAP];
        let mut herd_overflow: Vec<Id> = Vec::new();
        let mut herd_len = 0usize;
        let mut overflow = false;
        let mut pack_count = 0usize;
        let mut seen_count = 0usize;
        let mut best_prey: Option<(Id, f32)> = None;
        let prey_soul = Soul::Animal(p);
        let prey_is_not_pet = !matches!(p, Species::Cat | Species::Dog);
        let hunter_known = &self.beings[hunter as usize].known;
        let check_pack = !hunter_known.is_empty();
        for &o in &self.land.places[here as usize].here {
            if check_pack
                && pack_count < 2
                && hunter_known
                    .iter()
                    .find(|k| k.0 == o)
                    .is_some_and(|k| k.1 >= 0.5)
            {
                pack_count += 1;
            }
            let b = &self.beings[o as usize];
            if b.soul == prey_soul {
                if !overflow && herd_len < HERD_CAP {
                    herd_stack[herd_len] = o;
                    herd_len += 1;
                } else {
                    if !overflow {
                        herd_overflow.extend_from_slice(&herd_stack[..herd_len]);
                        overflow = true;
                    }
                    herd_overflow.push(o);
                }
                if prey_is_not_pet
                    && seen_count < chase::SEEN
                    && b.alive
                    && b.trip.is_none()
                {
                    seen_count += 1;
                    let fo = self.fit(o);
                    if best_prey.is_none_or(|(_, bf)| fo.total_cmp(&bf).is_lt()) {
                        best_prey = Some((o, fo));
                    }
                }
            }
        }
        // Many eyes see more. Drinking heads are down. The hidden are hard to find.
        let eyes = if overflow {
            herd_overflow.len()
        } else {
            herd_len
        } as f32;
        let act = self.beings[prey as usize].act;
        let guard = match act {
            Act::Drink => 1.5,
            Act::Rest => 0.45,
            _ => 1.0,
        };
        let night = if h.nature().hours.activity_weight(hour(self.now)) > 0.5 {
            1.25
        } else {
            0.8
        };
        // The last ones left have the best hiding places.
        let town = self.beings[prey as usize].town;
        let cap = self.carries(town, p) as f32;
        let few = if cap > 0.0 {
            (self.count(town, p) as f32 / (cap * 0.45)).clamp(0.15, 1.0)
        } else {
            1.0
        };
        let pack = 1.0 + 0.3 * pack_count as f32;
        let unseen = 1.15 * pack * few * guard * night * (1.0 + self.kind(here).cover())
            / (0.6 + 0.4 * eyes.min(6.0).sqrt());
        // It creeps up as far as it can, and goes for the slowest it can see from there.
        let away = both.creeps * self.rng.unit() / unseen.max(0.05);
        let orig_fit = self.fit(prey);
        let (prey, prey_fit) = match best_prey {
            Some((bp, bf)) if bf.total_cmp(&orig_fit).is_le() => (bp, bf),
            _ => (prey, orig_fit),
        };
        let ground = 1.0 + chase::GROUND * self.rng.range(-1.0, 1.0);
        let fit = [self.fit(hunter), prey_fit * ground];
        let reached = away < both.gets(fit[1] / fit[0]);
        // The strong tear themselves loose, more easily from one than from three.
        let holds = both.holds * pack * (1.0 + 2.0 * (1.0 - fit[1] / ground).max(0.0));
        let won = reached
            && (both.holds > 0.99 || self.rng.chance(holds))
            && !self.comes_between(hunter, prey, here);
        // What they ran, for the story and for their legs.
        let ran = chase::run(
            Legs::of(h).at(fit[0]),
            Legs::of(p).at(fit[1]),
            away.min(400.0),
            chase::safe(p),
        );
        let metres = ran.metres.round() as i64;
        if won {
            let cause = self.beings[prey as usize].threads.body;
            let e = self.note(What::Killed, hunter, Some(prey), Some(here), cause, metres);
            self.die(prey, Some(hunter), e);
            let meat = self.carcasses.last().map_or(0.0, |c| c.meat);
            // A shark bites an otter and lets go of it.
            let eats = if p == Species::SeaOtter {
                0.0
            } else {
                (h.nature().mass * 0.16).min(meat)
            };
            if let Some(c) = self.carcasses.last_mut() {
                c.meat -= eats;
            }
            let b = &mut self.beings[hunter as usize];
            b.hunger = (b.hunger - eats / (h.nature().mass * 0.16)).max(0.0);
            self.tally.meals += 1;
            self.start(hunter, Act::Rest, 2 * HOUR);
        } else {
            if reached {
                // Both carry something away from it, and neither is quick for a while.
                let heavy = (p.nature().mass / h.nature().mass / 4.0).min(1.0);
                for (id, most) in [(prey, 0.30), (hunter, 0.22 * heavy)] {
                    let by = most * self.rng.unit();
                    let b = &mut self.beings[id as usize];
                    b.health = (b.health - by).max(b.health.min(0.2));
                }
            }
            self.note(What::Escaped, prey, Some(hunter), Some(here), 0, metres);
            self.frighten(prey, here, 0.7);
            self.flee(prey, here);
            // Everybody has seen it now. Out of breath, it waits for the next chance.
            if self.beings[hunter as usize].trip.is_none() {
                self.start(hunter, Act::Rest, 35 * MINUTE);
            }
        }
        let herd: &[Id] = if overflow {
            &herd_overflow
        } else {
            &herd_stack[..herd_len]
        };
        let fear_by = if won { 0.8 } else { 0.4 };
        for &o in herd {
            if o == prey {
                continue;
            }
            self.frighten(o, here, fear_by);
            if self.beings[o as usize].trip.is_none() && self.beings[o as usize].act != Act::Rest {
                self.flee(o, here);
            }
        }
    }

    pub(crate) fn flee(&mut self, id: Id, here: PlaceId) {
        let town = self.beings[id as usize].town;
        let here_pos = self.land.places[here as usize].pos;
        let fear_list = &self.beings[id as usize].fear;
        let mut best: Option<(PlaceId, f32)> = None;
        let mut consider = |p: PlaceId| {
            if p == here {
                return;
            }
            let pos = self.land.places[p as usize].pos;
            let d2 = pos.distance_squared(here_pos);
            let fear = if fear_list.is_empty() {
                0.0
            } else {
                fear_list.iter().find(|f| f.0 == p).map_or(0.0, |f| f.1)
            };
            let factor = 1.0 + fear;
            if let Some((_, best_d)) = best
                && best_d >= 0.0
                && best_d.is_finite()
                && factor > 0.0
                && factor.is_finite()
                && d2.is_finite()
            {
                let bound = best_d / factor;
                let slack = bound * 1.0001 + 0.01;
                if d2 > slack * slack {
                    return;
                }
            }
            let d = d2.sqrt() * factor;
            let better = match best {
                None => true,
                Some((best_p, best_d)) => match d.total_cmp(&best_d) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Equal => p < best_p,
                    std::cmp::Ordering::Greater => false,
                },
            };
            if better {
                best = Some((p, d));
            }
        };
        if let (Some(woods), Some(meadow)) = (
            self.land.in_town_slice(town, PlaceKind::Woods),
            self.land.in_town_slice(town, PlaceKind::Meadow),
        ) {
            for &p in woods {
                consider(p);
            }
            for &p in meadow {
                consider(p);
            }
        } else {
            for p in self.land.towns[town as usize].places.clone() {
                if matches!(self.land.places[p as usize].kind, PlaceKind::Woods | PlaceKind::Meadow)
                {
                    consider(p);
                }
            }
        }
        if let Some((place, _)) = best {
            self.interrupt(
                id,
                Plan {
                    act: Act::Rest,
                    place,
                    lasts: 45 * MINUTE,
                    why: vec![Why::Afraid],
                },
            );
        }
    }

    fn meet_human(&mut self, id: Id, person: Id, here: PlaceId) {
        if self.is_pet(id) {
            return;
        }
        let s = self.species(id);
        if matches!(
            self.beings[person as usize].act,
            Act::Sleep | Act::Jail | Act::Heal
        ) {
            return;
        }
        if self.at_the_edge(id, person, here) {
            return;
        }
        // Over berries, a bear does not make room.
        if s == Species::Bear
            && self.beings[person as usize].act == Act::Forage
            && self.rng.chance(0.3)
        {
            let why = self.beings[person as usize].threads.money;
            if self.rng.chance(0.12) {
                let e = self.note(What::Mauled, id, Some(person), Some(here), why, 0);
                let hit = self.rng.range(0.2, 0.6);
                self.struck(person, Blow::new(How::Teeth, hit), Some(id), e);
            } else {
                self.note(What::Scared, person, Some(id), Some(here), why, 0);
            }
            if self.beings[person as usize].alive && self.beings[person as usize].trip.is_none() {
                self.leave(person);
            }
            return;
        }
        if s == Species::Puma {
            let hungry = self.beings[id as usize].hunger;
            if hungry > 0.85
                && self.kind(here).wild()
                && self.rng.chance(0.12 * dark(self.now).max(0.3))
            {
                let e = self.note(What::Mauled, id, Some(person), Some(here), 0, 0);
                let hit = self.rng.range(0.3, 0.8);
                self.struck(person, Blow::new(How::Teeth, hit), Some(id), e);
                self.frighten(id, here, 1.0);
                if self.beings[person as usize].alive {
                    const AROUND_CAP: usize = 16;
                    let mut around_stack = [0u32; AROUND_CAP];
                    let mut around_overflow: Vec<Id> = Vec::new();
                    let mut around_len = 0usize;
                    let mut overflow = false;
                    for &o in &self.land.places[here as usize].here {
                        if o != person && self.is_person(o) {
                            if !overflow && around_len < AROUND_CAP {
                                around_stack[around_len] = o;
                                around_len += 1;
                            } else {
                                if !overflow {
                                    around_overflow.extend_from_slice(&around_stack[..around_len]);
                                    overflow = true;
                                }
                                around_overflow.push(o);
                            }
                        }
                    }
                    let around: &[Id] = if overflow {
                        &around_overflow
                    } else {
                        &around_stack[..around_len]
                    };
                    self.somebody_helps(person, around, here, e);
                }
                self.flee(id, here);
                return;
            }
        }
        // Everything else keeps its distance from people, a little.
        self.frighten(
            id,
            here,
            if matches!(s, Species::Raccoon | Species::Crow) {
                0.08
            } else {
                0.22
            },
        );
    }

    pub(crate) fn finish_animal(&mut self, id: Id) {
        let s = self.species(id);
        let n = s.nature();
        let b = &self.beings[id as usize];
        let (act, at, town) = (b.act, b.at, b.town);
        match act {
            Act::Drink => {
                self.beings[id as usize].thirst = 0.0;
                self.learns_hour(id, at, self.now, 0.0);
                self.tally.drinks += 1;
            }
            Act::Graze => {
                let want = (self.beings[id as usize].hunger * n.mass * 0.08).min(n.mass * 0.03);
                let place = &mut self.land.places[at as usize];
                let ate = want.min(place.grass);
                place.grass -= ate;
                let b = &mut self.beings[id as usize];
                b.hunger = (b.hunger - ate / (n.mass * 0.08)).max(0.0);
                self.tally.meals += 1;
            }
            Act::Forage => {
                let found = n.forages * self.rng.range(0.1, 0.42);
                // Berries that people will not find.
                let small = &mut self.land.places[at as usize].small;
                small.berries = (small.berries - 0.002 * n.mass.sqrt()).max(0.0);
                let b = &mut self.beings[id as usize];
                b.hunger = (b.hunger - found).max(0.0);
            }
            Act::Mouse => {
                let small = &mut self.land.places[at as usize].small;
                let found = n.mouses * small.mousing() * self.rng.range(0.3, 1.0);
                // A mouse is about twenty grams.
                small.mice = (small.mice - found * n.mass * 0.16 / 0.02 * 0.5).max(0.0);
                let b = &mut self.beings[id as usize];
                b.hunger = (b.hunger - found).max(0.0);
                if found > 0.3 && n.mouses > 0.5 {
                    self.note(What::CaughtMice, id, None, Some(at), 0, 0);
                }
            }
            Act::Catch => {
                let got = self.catch_fish(id, at, n.fishes);
                let b = &mut self.beings[id as usize];
                b.hunger = (b.hunger - got * 2.5 / (n.mass * 0.16)).max(0.0);
                if got >= 1.0 {
                    self.tally.meals += 1;
                    self.note(What::CaughtFish, id, None, Some(at), 0, got as i64);
                }
            }
            Act::Carcass(i) => {
                if let Some(c) = self.carcasses.get_mut(i as usize).filter(|c| c.place == at) {
                    let full = n.mass * 0.16;
                    let ate = (self.beings[id as usize].hunger * full).min(c.meat);
                    c.meat -= ate;
                    let (of, event) = (c.of, c.event);
                    let b = &mut self.beings[id as usize];
                    b.hunger = (b.hunger - ate / full).max(0.0);
                    self.tally.meals += 1;
                    if ate > full * 0.3
                        && s != Species::Crow
                        && self.book.events[event as usize].who != id
                    {
                        self.note(What::Scavenged, id, Some(of), Some(at), event, 0);
                    }
                }
            }
            Act::Bins => {
                let ate = self.land.places[at as usize].scraps.min(1.2);
                self.land.places[at as usize].scraps -= ate;
                let b = &mut self.beings[id as usize];
                b.hunger = (b.hunger - ate / 1.2).max(0.0);
                // Whoever cooked too much is why it is there.
                let cook = self
                    .jobs
                    .iter()
                    .filter(|j| j.place == at)
                    .find_map(|j| j.holder);
                let why = cook.map_or(0, |c| self.beings[c as usize].threads.work);
                self.note(What::Bins, id, cook, Some(at), why, 0);
            }
            Act::Hens => {
                let awake = self.land.places[at as usize]
                    .here
                    .iter()
                    .copied()
                    .find(|&o| self.is_person(o));
                if let Some(p) = awake {
                    self.note(What::ChasedOff, p, Some(id), Some(at), 0, 0);
                    self.frighten(id, at, 1.0);
                } else if self.hens[town as usize] > 0 {
                    self.hens[town as usize] -= 1;
                    self.beings[id as usize].hunger =
                        (self.beings[id as usize].hunger - 0.7).max(0.0);
                    let why = self.beings[id as usize].threads.body;
                    let e = self.note(What::TookHen, id, None, Some(at), why, 0);
                    self.may_lay_bait(at, id, e);
                    if self.rng.chance(0.4) {
                        self.frighten(id, at, 0.9);
                    }
                }
            }
            Act::Rest => {
                self.licks_itself(id);
                if self.beings[id as usize].alive && !self.is_pet(id) {
                    self.maybe_breed(id, s);
                }
            }
            Act::Nose => self.follows_nose(id, at),
            Act::Bowl => self.eats_at_home(id),
            _ => {}
        }
    }

    fn maybe_breed(&mut self, id: Id, s: Species) {
        let n = s.nature();
        // Even ids carry the young.
        let b = &self.beings[id as usize];
        if self.rules.closed || !id.is_multiple_of(2) || b.hunger > 0.6 || b.health < 0.8 {
            return;
        }
        let gap = (n.litter_days * DAY as f32) as Time;
        let ready = if b.bred == 0 {
            gap.saturating_sub(b.born)
        } else {
            b.bred + gap
        };
        if self.now < ready || self.now == 0 {
            return;
        }
        let (at, town) = (b.at, b.town);
        let count = self.count(town, s);
        // A full country raises fewer young.
        let cap = self.carries(town, s) as f32;
        let room = if cap > 0.0 {
            1.0 - count as f32 / (cap * 1.7)
        } else {
            -1.0
        };
        self.beings[id as usize].bred = self.now;
        if count < 2 || room <= 0.0 {
            return;
        }
        let young = (n.litter as f32 * (0.5 + room)).round().max(1.0) as usize;
        for _ in 0..young {
            let k = self.animal(s, town, at);
            self.beings[k as usize].born = 0;
            self.beings[k as usize].bred = self.now;
        }
        self.note(What::Born, id, None, Some(at), 0, young as i64);
    }

    pub fn count(&self, town: u16, s: Species) -> usize {
        self.wild[town as usize][s as usize] as usize
    }

    /// How many of them the country round this town carries.
    pub fn carries(&self, town: u16, s: Species) -> usize {
        self.carries[town as usize][s as usize] as usize
    }

    /// Animals from beyond the hills find empty country.
    pub(crate) fn wander_in(&mut self, town: u16) {
        for s in Species::ALL {
            let n = s.nature();
            let count = self.count(town, s);
            let cap = self.carries(town, s) as f32;
            let gap = if cap > 0.0 {
                1.0 - count as f32 / cap
            } else {
                0.0
            };
            if gap > 0.25 && self.rng.chance(gap * if count == 0 { 0.02 } else { 0.1 }) {
                let picked = if let Some(dens) = self.land.in_town_slice(town, n.den) {
                    let i = self.rng.below(dens.len());
                    dens.get(i).copied()
                } else {
                    let dens: Vec<PlaceId> = self.land.in_town(town, n.den).collect();
                    let i = self.rng.below(dens.len());
                    dens.get(i).copied()
                };
                if let Some(den) = picked {
                    let mut first = 0;
                    for i in 0..n.herd.min(3) {
                        let id = self.animal(s, town, den);
                        if i == 0 {
                            first = id;
                        }
                    }
                    self.note(
                        if count == 0 {
                            What::CameBack
                        } else {
                            What::Wandered
                        },
                        first,
                        None,
                        Some(den),
                        0,
                        n.herd.min(3) as i64,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shooting starts at dusk, then the hunters come at dawn instead. How much of the
    /// drinking is done while they are there, in percent, for both.
    fn hunted(seed: u64, learns: bool) -> [f32; 2] {
        let mut w = World::small(seed);
        w.rules.closed = true;
        w.advance(5 * DAY);
        let (mut there, mut all) = ([0.0; 2], [0.0; 2]);
        let mut was = vec![false; w.beings.len()];
        let mut dice = crate::living::rng::Rng::new(seed ^ 99);
        for day in 0..40 {
            let k = day / 20;
            for _ in 0..24 * 30 {
                w.advance(2 * MINUTE);
                for id in 0..was.len() as Id {
                    let b = &w.beings[id as usize];
                    let drinks = b.alive && b.trip.is_none() && b.act == Act::Drink;
                    let wild = matches!(b.soul, Soul::Animal(s) if s.nature().grazes);
                    if std::mem::replace(&mut was[id as usize], drinks) || !drinks || !wild {
                        continue;
                    }
                    all[k] += 1.0;
                    if part_of_day(w.now) == [6, 2][k] {
                        there[k] += 1.0;
                        if dice.chance(0.5) {
                            let here = w.beings[id as usize].at;
                            w.frighten(id, here, 0.7);
                            w.flee(id, here);
                        }
                    }
                    if !learns {
                        w.beings[id as usize].bad_hours.clear();
                    }
                }
            }
        }
        [100.0 * there[0] / all[0], 100.0 * there[1] / all[1]]
    }

    #[test]
    fn animals_learn_the_hunters_hours_and_learn_anew() {
        let mean = |learns| {
            let all: Vec<_> = (1..5).map(|s| hunted(s, learns)).collect();
            [0, 1].map(|k| all.iter().map(|r| r[k]).sum::<f32>() / all.len() as f32)
        };
        let (dull, wise) = (mean(false), mean(true));
        println!("drinks while the hunters are there: {dull:.1?} %, having learned {wise:.1?} %");
        assert!(wise[0] < dull[0] * 0.8 && wise[1] < dull[1] * 0.8);
    }

    #[test]
    fn carries_zero_never_produces_nan() {
        let mut w = World::small(1);
        w.carries[0] = [0; Species::ALL.len()];
        let before = w.beings.len();
        w.wander_in(0);
        assert_eq!(w.beings.len(), before);
        let deer = (0..w.beings.len() as Id)
            .find(|&i| w.beings[i as usize].soul == Soul::Animal(Species::Deer))
            .unwrap();
        let puma = (0..w.beings.len() as Id)
            .find(|&i| w.beings[i as usize].soul == Soul::Animal(Species::Puma))
            .unwrap();
        let at = w.beings[deer as usize].at;
        w.beings[puma as usize].at = at;
        w.beings[deer as usize].hunger = 0.0;
        w.beings[deer as usize].health = 1.0;
        w.now = 400 * DAY;
        w.maybe_breed(deer, Species::Deer);
        assert_eq!(w.beings.len(), before);
        w.try_kill(puma, deer, at);
        assert!(w.beings[puma as usize].hunger.is_finite());
        assert!(w.beings[deer as usize].health.is_finite());
    }
}
