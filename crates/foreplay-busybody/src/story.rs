//! What happened, why, and the stories that come of it.
//!
//! Every event points at the earlier event that caused it. Following those
//! pointers back from an arrest gives the robbery, the empty pocket, the
//! refused job and the crash that started it all.

use crate::life::{DAY, HOUR, Id, Time};
use crate::land::PlaceId;

/// 0 means no event.
pub type EventId = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum What {
    Nothing,
    CameToTown,
    Hired,
    RefusedFull,
    RefusedSkill,
    RefusedRecord,
    RefusedDislike,
    Fired,
    LaidOff,
    Reopened,
    MissedWork,
    Evicted,
    RentCovered,
    FoundHome,
    TookIn,
    WentHungry,
    Gave,
    Lent,
    PaidBack,
    WouldNotLend,
    ToldOfWork,
    Friends,
    FellOut,
    Fought,
    MadePeace,
    Mugged,
    FoughtOffMugger,
    Stole,
    StoleLetGo,
    Burgled,
    CaughtBurglar,
    ToldPolice,
    FoundOut,
    Arrested,
    Ran,
    CaseCold,
    Released,
    Drunk,
    Crashed,
    CrashedAlone,
    HitAnimal,
    Helped,
    LeftLying,
    Treated,
    Recovered,
    FellIll,
    Died,
    SoldCar,
    BoughtCar,
    ShopShut,
    Fish,
    MetAtWater,
    Mauled,
    Killed,
    Escaped,
    Scavenged,
    Born,
    Wandered,
    TookHen,
    ChasedOff,
    Bins,
    Starved,
    DroveOff,
    WentRound,
}

impl What {
    /// How much it matters to whoever reads about it.
    pub fn weight(self) -> f32 {
        use What::*;
        match self {
            Nothing | WentRound => 0.0,
            Bins | Fish | Wandered | Escaped | MetAtWater => 0.5,
            Scavenged | RefusedFull | Recovered | ToldPolice | MissedWork | CaseCold | Born | RefusedSkill => 1.0,
            PaidBack | WouldNotLend | ToldOfWork | FellIll | Treated | Drunk | ChasedOff | TookHen | CameToTown | FoundOut | ShopShut => 1.5,
            Killed | Friends | RefusedRecord | RefusedDislike | Released | SoldCar | BoughtCar | FoundHome | Starved | StoleLetGo | DroveOff => 2.0,
            Hired | TookIn | Gave | Lent | RentCovered | FellOut | MadePeace | HitAnimal | Helped | WentHungry | CrashedAlone | LeftLying => 3.0,
            Fired | LaidOff | Reopened | Fought | Stole | Crashed | Ran | FoughtOffMugger | Mauled | CaughtBurglar => 4.0,
            Evicted | Mugged | Burgled | Arrested => 5.0,
            Died => 7.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Event {
    pub when: Time,
    pub what: What,
    pub who: Id,
    pub other: Option<Id>,
    pub place: Option<PlaceId>,
    pub cause: EventId,
    /// Cents, or a count, by kind of event.
    pub n: i64,
}

#[derive(Clone, Debug)]
pub struct Chronicle {
    pub events: Vec<Event>,
}

impl Default for Chronicle {
    fn default() -> Self {
        // Event 0 stands for "no event".
        Self { events: vec![Event { when: 0, what: What::Nothing, who: 0, other: None, place: None, cause: 0, n: 0 }] }
    }
}

impl Chronicle {
    pub fn add(&mut self, e: Event) -> EventId {
        self.events.push(e);
        self.events.len() as EventId - 1
    }

    /// The event and everything that led to it, oldest first.
    pub fn back(&self, id: EventId) -> Vec<EventId> {
        let mut chain = Vec::new();
        let mut at = id;
        while at != 0 && chain.len() < 40 {
            chain.push(at);
            at = self.events[at as usize].cause;
        }
        chain.reverse();
        chain
    }

    pub fn of(&self, who: Id) -> impl Iterator<Item = EventId> + '_ {
        self.events.iter().enumerate().skip(1).filter(move |(_, e)| e.who == who || e.other == Some(who)).map(|(i, _)| i as EventId)
    }

    /// The best stories so far: long chains, with weight, variety and more than one person.
    pub fn stories(&self, most: usize) -> Vec<Vec<EventId>> {
        let n = self.events.len();
        let mut has_child = vec![false; n];
        for e in &self.events[1..] {
            has_child[e.cause as usize] = true;
        }
        let mut found: Vec<(f32, Vec<EventId>)> = Vec::new();
        for (id, &led_on) in has_child.iter().enumerate().skip(1) {
            if led_on {
                continue;
            }
            let chain = self.back(id as EventId);
            if chain.len() < 3 {
                continue;
            }
            let mut kinds: Vec<What> = chain.iter().map(|&i| self.events[i as usize].what).collect();
            let weight: f32 = kinds.iter().map(|k| k.weight()).sum();
            kinds.sort_unstable();
            kinds.dedup();
            let mut cast: Vec<Id> = chain.iter().flat_map(|&i| [Some(self.events[i as usize].who), self.events[i as usize].other]).flatten().collect();
            cast.sort_unstable();
            cast.dedup();
            let variety = kinds.len() as f32 / chain.len() as f32;
            found.push((weight * variety * variety * (cast.len() as f32).sqrt(), chain));
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut told: Vec<Vec<EventId>> = Vec::new();
        for (_, chain) in found {
            // A story mostly told already is not a new one.
            let fresh = |t: &Vec<EventId>| chain.iter().filter(|e| t.contains(e)).count() * 3 < chain.len();
            if told.iter().all(fresh) {
                told.push(chain);
                if told.len() == most {
                    break;
                }
            }
        }
        told
    }
}

pub fn clock(t: Time) -> String {
    let day = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][(t / DAY % 7) as usize];
    format!("Day {:>2} {day} {:02}:{:02}", t / DAY + 1, t % DAY / HOUR, t % HOUR / 60)
}

pub fn dollars(cents: i64) -> String {
    if cents % 100 == 0 { format!("${}", cents / 100) } else { format!("${}.{:02}", cents / 100, cents % 100) }
}
