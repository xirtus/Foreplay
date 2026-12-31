//! The accident hunter: lives through many towns, and picks out the strangest
//! chains of events that nobody wrote.
//!
//! An accident worth telling runs through several areas of life by links that
//! hardly ever happen. [`hunt`] counts how often each kind of event leads to
//! each other kind, then ranks the chains by how rare their links are. It also
//! says which areas never touch, which is where a new rule would do the most.
//!
//! Picking what is rare among its like follows Kreminski and others, "Select
//! the Unexpected" (2022). Only the idea is used.

use crate::living::World;
use crate::living::life::DAY;
use crate::living::story::{EventId, What};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Area {
    Work,
    Trade,
    Home,
    Money,
    Friends,
    Love,
    Family,
    Crime,
    Law,
    Vice,
    Road,
    Body,
    Mind,
    Dreams,
    Circles,
    Animals,
    /// A kind of event that [`Area::of`] has no line for yet.
    Unsorted,
}

impl Area {
    pub const ALL: [Self; 16] = [
        Self::Work,
        Self::Trade,
        Self::Home,
        Self::Money,
        Self::Friends,
        Self::Love,
        Self::Family,
        Self::Crime,
        Self::Law,
        Self::Vice,
        Self::Road,
        Self::Body,
        Self::Mind,
        Self::Dreams,
        Self::Circles,
        Self::Animals,
    ];

    pub fn of(what: What) -> Self {
        use What::*;
        match what {
            Hired | RefusedFull | RefusedSkill | RefusedRecord | RefusedDislike | Fired
            | LaidOff | MissedWork | Quit | PaysMore | ToldOfWork => Self::Work,
            Reopened | ShopShut | WentUnder | FoodDear | FoodCheap => Self::Trade,
            CameToTown | LeftTown | MovedHouse | MovedAway | MovedHere | Evicted | RentCovered
            | FoundHome | TookIn | RentRaised | BoughtHouse | BoughtToLet | Foreclosed => {
                Self::Home
            }
            Gave | Lent | PaidBack | WouldNotLend | SoldCar | BoughtCar => Self::Money,
            Friends | FellOut | MadePeace | ToldWrong | Promised | KeptWord | BrokeWord
            | Apologised | Comforted | Invited | Partied | NobodyCame | LeftOut | CameAlong
            | NoCompany => Self::Friends,
            FellInLove | TurnedDown | Dating | FirstKiss | StoodUp | Argued | MadeUp | BrokeUp
            | MovedIn | Married | NotYet | Flirted | Jealous => Self::Love,
            Expecting | ChildBorn | GrewUp | Buried | Inherited | Adopted => Self::Family,
            Fought | Mugged | FoughtOffMugger | Stole | StoleLetGo | Burgled | CaughtBurglar
            | Staged | Extorted | Smashed | Blackmailed | WouldNotPay => Self::Crime,
            ToldPolice | FoundOut | Arrested | Ran | CaseCold | Released | Bribed => Self::Law,
            Drunk | Hooked | SworeOff | Relapsed | CameOff | WonBig | LostBig => Self::Vice,
            Crashed | CrashedAlone | HitAnimal | Helped | LeftLying | DroveOff | WentRound => {
                Self::Road
            }
            WalkedHome => Self::Friends,
            Threatened | DrewGun | HeldUp | TookCar | Insulted | Followed => Self::Crime,
            Gathered => Self::Trade,
            ShotGame => Self::Animals,
            Slipped | Cut | ShotByMistake | RefusedCare | Accident => Self::Body,
            Spilled => Self::Vice,
            LostPurse | KeptFind => Self::Money,
            GaveBack => Self::Friends,
            TookPet | PetDied => Self::Family,
            Poisoned | CameForSmell | Scared => Self::Animals,
            LaidBait => Self::Crime,
            WentHungry | Treated | Recovered | FellIll | Died | Injured | Maimed => Self::Body,
            Snapped | Changed | Relived => Self::Mind,
            CameToStudy | Graduated | TookStudio | Finished | GaveUp => Self::Dreams,
            FoundFaith | LostFaith | Founded | Joined | LeftCircle | Disbanded | Alms
            | RaiseWon | Strike | StrikeLost | Confided | Betrayed | Exposed | Runs | Elected
            | Feast => Self::Circles,
            Fish | MetAtWater | Mauled | Killed | Escaped | Scavenged | Born | Wandered
            | TookHen | ChasedOff | Bins | Starved | Bonded | StoodGround | Clashed
            | CaughtFish | CaughtMice | FishedOut | Restocked | DiedOut | CameBack => Self::Animals,
            #[allow(
                unreachable_patterns,
                reason = "a new kind of event must not break the build"
            )]
            _ => Self::Unsorted,
        }
    }
}

/// A chain that really happened, and how to see it again.
#[derive(Clone, Debug)]
pub struct Find {
    pub seed: u64,
    pub score: f32,
    /// The areas it runs through, in order.
    pub path: Vec<Area>,
    pub events: Vec<EventId>,
    pub told: Vec<String>,
}

impl Find {
    /// The same for two chains that run through the same areas in the same order.
    pub fn mark(&self) -> String {
        let names: Vec<_> = self.path.iter().map(|a| format!("{a:?}")).collect();
        names.join(">")
    }
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub events: usize,
    /// Events that name no cause. No chain can run through them.
    pub uncaused: usize,
    /// For each kind of event, how many there were and how many had no cause.
    pub because: BTreeMap<What, (u32, u32)>,
    /// How often something in one area led to something in another.
    pub links: BTreeMap<(Area, Area), u32>,
    pub finds: Vec<Find>,
}

impl Report {
    /// Kinds of event that come from nowhere, the most frequent first: how many
    /// had no cause, of how many. A good story says "therefore" and "but", and
    /// each of these says "and then".
    pub fn and_then(&self) -> Vec<(What, u32, u32)> {
        let all = self.because.iter().map(|(&w, &(n, none))| (w, none, n));
        let mut from_nowhere: Vec<_> = all.filter(|k| k.1 > 0).collect();
        from_nowhere.sort_by_key(|k| std::cmp::Reverse(k.1));
        from_nowhere
    }

    /// Areas that never led to each other.
    pub fn untouched(&self) -> Vec<(Area, Area)> {
        let all = Area::ALL.iter();
        all.flat_map(|&a| Area::ALL.iter().map(move |&b| (a, b)))
            .filter(|(a, b)| a != b && !self.links.contains_key(&(*a, *b)))
            .collect()
    }
}

/// A longer chain is cut to its last events: nobody follows more.
const LONGEST: usize = 9;
/// Fewer areas than this is a day like any other.
const AREAS: usize = 4;

const AREA_STRIDE: usize = Area::Unsorted as usize + 1;
const _: () = assert!(AREA_STRIDE <= u32::BITS as usize);
const _: () = assert!(AREA_STRIDE == Area::ALL.len() + 1);

const ALL_AREAS: [Area; AREA_STRIDE] = [
    Area::Work,
    Area::Trade,
    Area::Home,
    Area::Money,
    Area::Friends,
    Area::Love,
    Area::Family,
    Area::Crime,
    Area::Law,
    Area::Vice,
    Area::Road,
    Area::Body,
    Area::Mind,
    Area::Dreams,
    Area::Circles,
    Area::Animals,
    Area::Unsorted,
];

#[cold]
fn grow_what_tables(
    old_n: usize,
    new_n: usize,
    pairs: &mut Vec<u32>,
    leads: &mut Vec<u32>,
    because_total: &mut Vec<u32>,
    because_none: &mut Vec<u32>,
    because_kind: &mut Vec<What>,
) {
    let mut new_pairs = vec![0u32; new_n * new_n];
    for row in 0..old_n {
        let src = &pairs[row * old_n..(row + 1) * old_n];
        new_pairs[row * new_n..row * new_n + old_n].copy_from_slice(src);
    }
    *pairs = new_pairs;
    leads.resize(new_n, 0);
    because_total.resize(new_n, 0);
    because_none.resize(new_n, 0);
    because_kind.resize(new_n, What::Nothing);
}

/// Lives `days` in one small town for each seed, and gives the `most` strangest
/// chains whose [`Find::mark`] is not in `seen`.
pub fn hunt(seeds: &[u64], days: u32, most: usize, seen: &BTreeSet<String>) -> Report {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let share = seeds.len().div_ceil(cores).max(1);
    let towns: Vec<(u64, World)> = std::thread::scope(|s| {
        let live = |part: &[u64]| -> Vec<(u64, World)> {
            let one = |&seed| {
                let mut w = World::small(seed);
                // A chain with forgotten links would not be the real one.
                w.rules.keeps = None;
                w.advance(DAY * days);
                (seed, w)
            };
            part.iter().map(one).collect()
        };
        let running: Vec<_> = seeds
            .chunks(share)
            .map(|part| s.spawn(move || live(part)))
            .collect();
        running
            .into_iter()
            .flat_map(|r| r.join().expect("a town"))
            .collect()
    });

    let mut report = Report::default();
    let mut what_n = What::ALL.len();
    let mut pairs = vec![0u32; what_n * what_n];
    let mut leads = vec![0u32; what_n];
    let mut because_total = vec![0u32; what_n];
    let mut because_none = vec![0u32; what_n];
    let mut because_kind = vec![What::Nothing; what_n];
    let mut links_dense = [0u32; AREA_STRIDE * AREA_STRIDE];
    for (_, w) in &towns {
        for e in &w.book.events[1..] {
            report.events += 1;
            let cur_i = e.what as usize;
            if e.cause == 0 {
                if cur_i >= what_n {
                    let new_n = cur_i + 1;
                    grow_what_tables(
                        what_n,
                        new_n,
                        &mut pairs,
                        &mut leads,
                        &mut because_total,
                        &mut because_none,
                        &mut because_kind,
                    );
                    what_n = new_n;
                }
                because_total[cur_i] += 1;
                because_none[cur_i] += 1;
                because_kind[cur_i] = e.what;
                report.uncaused += 1;
                continue;
            }
            let before = w.book.events[e.cause as usize].what;
            let before_i = before as usize;
            if before_i >= what_n || cur_i >= what_n {
                let new_n = before_i.max(cur_i) + 1;
                grow_what_tables(
                    what_n,
                    new_n,
                    &mut pairs,
                    &mut leads,
                    &mut because_total,
                    &mut because_none,
                    &mut because_kind,
                );
                what_n = new_n;
            }
            because_total[cur_i] += 1;
            because_kind[cur_i] = e.what;
            pairs[before_i * what_n + cur_i] += 1;
            leads[before_i] += 1;
            let (a, b) = (Area::of(before), Area::of(e.what));
            if a != b {
                links_dense[a as usize * AREA_STRIDE + b as usize] += 1;
            }
        }
    }
    for wi in 0..what_n {
        let total = because_total[wi];
        if total > 0 {
            report
                .because
                .insert(because_kind[wi], (total, because_none[wi]));
        }
    }
    for &a in &ALL_AREAS {
        let row = a as usize * AREA_STRIDE;
        for &b in &ALL_AREAS {
            let count = links_dense[row + b as usize];
            if count > 0 {
                report.links.insert((a, b), count);
            }
        }
    }

    struct Candidate {
        score: f32,
        town: usize,
        chain: [EventId; LONGEST],
        chain_len: u8,
        path: [Area; LONGEST],
        path_len: u8,
    }

    let mut found: Vec<Candidate> = Vec::new();
    for (town, (_, w)) in towns.iter().enumerate() {
        for id in 1..w.book.events.len() as EventId {
            let mut chain = [0 as EventId; LONGEST];
            let mut kinds = [What::Nothing; LONGEST];
            let mut step_areas = [Area::Work; LONGEST];
            let mut len = 0usize;
            let mut at = id;
            let mut area_mask = 0u32;
            while at != 0 && len < LONGEST {
                let ev = &w.book.events[at as usize];
                let kind = ev.what;
                let area = Area::of(kind);
                chain[len] = at;
                kinds[len] = kind;
                step_areas[len] = area;
                area_mask |= 1u32 << (area as u32);
                len += 1;
                at = ev.cause;
            }
            let area_count = area_mask.count_ones() as usize;
            if area_count < AREAS {
                continue;
            }
            chain[..len].reverse();
            kinds[..len].reverse();
            step_areas[..len].reverse();
            // How surprising each step is, given the step before it. One extra
            // lead stands for what has not been seen yet.
            let rare: f32 = kinds[..len]
                .windows(2)
                .map(|p| {
                    let p0 = p[0] as usize;
                    let p1 = p[1] as usize;
                    ((leads[p0] + 1) as f32 / pairs[p0 * what_n + p1] as f32).ln()
                })
                .sum();
            let mut told = 0usize;
            for k in 0..len {
                if !kinds[..k].contains(&kinds[k]) {
                    told += 1;
                }
            }
            let fresh = told as f32 / len as f32;
            let score = rare / (len - 1) as f32 * area_count as f32 * fresh;
            let mut path = [Area::Work; LONGEST];
            let mut path_len = 0usize;
            for &a in &step_areas[..len] {
                if path_len == 0 || path[path_len - 1] != a {
                    path[path_len] = a;
                    path_len += 1;
                }
            }
            found.push(Candidate {
                score,
                town,
                chain,
                chain_len: len as u8,
                path,
                path_len: path_len as u8,
            });
        }
    }
    found.sort_by(|a, b| {
        b.score.total_cmp(&a.score).then(
            (a.town, &a.chain[..a.chain_len as usize])
                .cmp(&(b.town, &b.chain[..b.chain_len as usize])),
        )
    });

    let mut marks = seen.clone();
    let mut used: BTreeSet<(usize, EventId)> = BTreeSet::new();
    for c in found {
        if report.finds.len() == most {
            break;
        }
        let evs = &c.chain[..c.chain_len as usize];
        if evs.iter().any(|&e| used.contains(&(c.town, e))) {
            continue;
        }
        let (seed, w) = &towns[c.town];
        let told = evs.iter().map(|&e| w.say(e)).collect();
        let find = Find {
            seed: *seed,
            score: c.score,
            path: c.path[..c.path_len as usize].to_vec(),
            events: evs.to_vec(),
            told,
        };
        if marks.insert(find.mark()) {
            used.extend(find.events.iter().map(|&e| (c.town, e)));
            report.finds.push(find);
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_are_real_chains_and_come_only_once() {
        let first = hunt(&[1, 2], 40, 5, &BTreeSet::new());
        assert_eq!(first.finds.len(), 5);
        let none: u32 = first.and_then().iter().map(|k| k.1).sum();
        assert_eq!(none as usize, first.uncaused);
        for f in &first.finds {
            let mut w = World::small(f.seed);
            w.rules.keeps = None;
            w.advance(DAY * 40);
            for pair in f.events.windows(2) {
                assert_eq!(w.book.events[pair[1] as usize].cause, pair[0]);
            }
            let told: Vec<_> = f.events.iter().map(|&e| w.say(e)).collect();
            assert_eq!(told, f.told);
            assert!(f.path.iter().collect::<BTreeSet<_>>().len() >= AREAS);
        }
        let seen: BTreeSet<String> = first.finds.iter().map(Find::mark).collect();
        let second = hunt(&[1, 2], 40, 5, &seen);
        assert!(second.finds.iter().all(|f| !seen.contains(&f.mark())));
    }

    #[test]
    fn every_kind_of_event_in_a_town_has_an_area() {
        let mut w = World::small(3);
        w.advance(DAY * 60);
        let lost: BTreeSet<What> = w.book.events[1..]
            .iter()
            .map(|e| e.what)
            .filter(|&k| Area::of(k) == Area::Unsorted)
            .collect();
        assert!(lost.is_empty(), "give these an area in Area::of: {lost:?}");
    }
}

#[cfg(test)]
mod wave6_tests {
    use super::*;

    fn legacy_hunt(seeds: &[u64], days: u32, most: usize, seen: &BTreeSet<String>) -> Report {
        let towns: Vec<(u64, World)> = seeds
            .iter()
            .map(|&seed| {
                let mut w = World::small(seed);
                w.rules.keeps = None;
                w.advance(DAY * days);
                (seed, w)
            })
            .collect();

        let mut report = Report::default();
        let mut pairs: BTreeMap<(What, What), u32> = BTreeMap::new();
        let mut leads: BTreeMap<What, u32> = BTreeMap::new();
        for (_, w) in &towns {
            for e in &w.book.events[1..] {
                report.events += 1;
                let kind = report.because.entry(e.what).or_default();
                kind.0 += 1;
                kind.1 += u32::from(e.cause == 0);
                if e.cause == 0 {
                    report.uncaused += 1;
                    continue;
                }
                let before = w.book.events[e.cause as usize].what;
                *pairs.entry((before, e.what)).or_default() += 1;
                *leads.entry(before).or_default() += 1;
                let (a, b) = (Area::of(before), Area::of(e.what));
                if a != b {
                    *report.links.entry((a, b)).or_default() += 1;
                }
            }
        }

        let mut found: Vec<(f32, Vec<Area>, usize, Vec<EventId>)> = Vec::new();
        for (town, (_, w)) in towns.iter().enumerate() {
            for id in 1..w.book.events.len() as EventId {
                let mut chain = w.book.back(id);
                chain.drain(..chain.len().saturating_sub(LONGEST));
                let kinds: Vec<What> = chain
                    .iter()
                    .map(|&i| w.book.events[i as usize].what)
                    .collect();
                let areas: BTreeSet<Area> = kinds.iter().map(|&k| Area::of(k)).collect();
                if areas.len() < AREAS {
                    continue;
                }
                let rare: f32 = kinds
                    .windows(2)
                    .map(|p| ((leads[&p[0]] + 1) as f32 / pairs[&(p[0], p[1])] as f32).ln())
                    .sum();
                let told: BTreeSet<What> = kinds.iter().copied().collect();
                let fresh = told.len() as f32 / kinds.len() as f32;
                let score = rare / (kinds.len() - 1) as f32 * areas.len() as f32 * fresh;
                let mut path: Vec<Area> = kinds.iter().map(|&k| Area::of(k)).collect();
                path.dedup();
                found.push((score, path, town, chain));
            }
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.2, &a.3).cmp(&(b.2, &b.3))));

        let mut marks = seen.clone();
        let mut used: BTreeSet<(usize, EventId)> = BTreeSet::new();
        for (score, path, town, events) in found {
            if report.finds.len() == most {
                break;
            }
            if events.iter().any(|&e| used.contains(&(town, e))) {
                continue;
            }
            let (seed, w) = &towns[town];
            let told = events.iter().map(|&e| w.say(e)).collect();
            let find = Find {
                seed: *seed,
                score,
                path,
                events,
                told,
            };
            if marks.insert(find.mark()) {
                used.extend(find.events.iter().map(|&e| (town, e)));
                report.finds.push(find);
            }
        }
        report
    }

    fn assert_reports_bit_exact(actual: &Report, expected: &Report) {
        assert_eq!(actual.events, expected.events);
        assert_eq!(actual.uncaused, expected.uncaused);
        assert_eq!(actual.because, expected.because);
        assert_eq!(actual.links, expected.links);
        assert_eq!(actual.finds.len(), expected.finds.len());
        for (a, b) in actual.finds.iter().zip(&expected.finds) {
            assert_eq!(a.seed, b.seed);
            assert_eq!(a.score.to_bits(), b.score.to_bits());
            assert_eq!(a.path, b.path);
            assert_eq!(a.events, b.events);
            assert_eq!(a.told, b.told);
        }
    }

    #[test]
    fn area_discriminants_match_table_order() {
        for (i, &area) in ALL_AREAS.iter().enumerate() {
            assert_eq!(area as usize, i);
        }
    }

    #[test]
    fn hunt_matches_legacy_oracle_bit_for_bit() {
        let empty = BTreeSet::new();
        let fast = hunt(&[1, 2], 40, 5, &empty);
        let oracle = legacy_hunt(&[1, 2], 40, 5, &empty);
        assert_eq!(fast.finds.len(), 5);
        assert_reports_bit_exact(&fast, &oracle);

        let seen: BTreeSet<String> = fast.finds.iter().map(Find::mark).collect();
        let fast_next = hunt(&[1, 2], 40, 5, &seen);
        let oracle_next = legacy_hunt(&[1, 2], 40, 5, &seen);
        assert_reports_bit_exact(&fast_next, &oracle_next);

        let fast_single = hunt(&[3], 30, 4, &empty);
        let oracle_single = legacy_hunt(&[3], 30, 4, &empty);
        assert_reports_bit_exact(&fast_single, &oracle_single);

        let fast_empty = hunt(&[], 10, 5, &empty);
        let oracle_empty = legacy_hunt(&[], 10, 5, &empty);
        assert_reports_bit_exact(&fast_empty, &oracle_empty);

        let fast_zero = hunt(&[5], 15, 0, &empty);
        let oracle_zero = legacy_hunt(&[5], 15, 0, &empty);
        assert_reports_bit_exact(&fast_zero, &oracle_zero);
    }
}
