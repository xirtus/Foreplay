//! What happened, why, and the stories that come of it.
//!
//! Every event points at the earlier event that caused it. Following those
//! pointers back from an arrest gives the robbery, the empty pocket, the
//! refused job and the crash that started it all.

use crate::living::land::PlaceId;
use crate::living::life::{DAY, HOUR, Id, Time};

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
    /// A rumour changed in the telling, and the wrong one got the blame.
    ToldWrong,
    /// Braked on purpose to be hit, for the insurance money.
    Staged,
    /// Two animals that live together know each other by now.
    Bonded,
    /// Did not give way, so the other one did.
    StoodGround,
    Clashed,
    CaughtFish,
    CaughtMice,
    /// Came for fish, and there are hardly any left.
    FishedOut,
    /// A plane brought young fish.
    Restocked,
    /// The last of its kind here is gone.
    DiedOut,
    CameBack,
    /// Food costs much more than usual.
    FoodDear,
    FoodCheap,
    /// A post that nobody took pays more now.
    PaysMore,
    FellInLove,
    /// Said no to somebody who had asked them out.
    TurnedDown,
    Dating,
    FirstKiss,
    /// Waited for the other, who did not come.
    StoodUp,
    Argued,
    MadeUp,
    BrokeUp,
    MovedIn,
    Married,
    Expecting,
    ChildBorn,
    GrewUp,
    Buried,
    Inherited,
    Adopted,
    RentRaised,
    BoughtHouse,
    BoughtToLet,
    /// The bank took the house.
    Foreclosed,
    /// A shop could not pay its rent.
    WentUnder,
    CameToStudy,
    Graduated,
    /// Gave up on finding work here.
    LeftTown,
    Quit,
    /// Rents a studio for an idea.
    TookStudio,
    Finished,
    GaveUp,
    /// Said not now to somebody they love.
    NotYet,
    /// Two gave each other their word to meet.
    Promised,
    KeptWord,
    BrokeWord,
    /// Made eyes at somebody, though there is somebody at home.
    Flirted,
    /// Of the one they love, and of somebody else (`n`).
    Jealous,
    Apologised,
    Comforted,
    /// It was too much.
    Snapped,
    /// Something happened that made them another person.
    Changed,
    /// An old memory came back.
    Relived,
    /// Cannot do without it any more.
    Hooked,
    SworeOff,
    Relapsed,
    /// Free of it.
    CameOff,
    WonBig,
    LostBig,
    Injured,
    /// It healed as far as it will.
    Maimed,
    Invited,
    Partied,
    NobodyCame,
    /// Heard of a party they were not asked to.
    LeftOut,
    CameAlong,
    NoCompany,
    FoundFaith,
    LostFaith,
    /// Started a circle (`n`).
    Founded,
    Joined,
    LeftCircle,
    Disbanded,
    /// What a faith gave to somebody poor.
    Alms,
    RaiseWon,
    Strike,
    StrikeLost,
    /// Took money from a shop for leaving it alone.
    Extorted,
    Smashed,
    Bribed,
    Confided,
    /// Told what was told in trust.
    Betrayed,
    Blackmailed,
    WouldNotPay,
    /// Brought it out into the open.
    Exposed,
    Runs,
    Elected,
    Feast,
}

impl What {
    /// Who is judged for it by those who see it or hear of it, and how good (1)
    /// or bad (-1) it looks. Most things are nobody else's business.
    pub fn judged(self, who: Id, other: Option<Id>) -> Option<(Id, f32)> {
        use What::*;
        let worth = match self {
            Gave | Lent | RentCovered | TookIn | Adopted => 0.6,
            Helped => 0.8,
            PaidBack => 0.25,
            WouldNotLend => -0.15,
            Comforted => 0.3,
            Alms => 0.5,
            Betrayed => -0.4,
            Smashed => -0.8,
            BrokeWord => -0.25,
            Flirted => -0.35,
            Drunk => -0.2,
            Fought => -0.45,
            Stole | Ran | Crashed | Arrested => -0.5,
            Mugged => -0.9,
            StoleLetGo => return other.map(|o| (o, -0.5)),
            CaughtBurglar | FoughtOffMugger => return other.map(|o| (o, -0.8)),
            _ => return None,
        };
        Some((who, worth))
    }

    /// How it feels to the one it is about, and to the other one in it, from
    /// terrible (-1) to wonderful (1). 0 is soon forgotten.
    pub fn felt(self) -> (f32, f32) {
        use What::*;
        match self {
            Hired | FoundHome => (0.6, 0.0),
            RefusedFull | RefusedSkill => (-0.2, 0.0),
            RefusedRecord | RefusedDislike => (-0.45, 0.0),
            Fired | LaidOff | SoldCar => (-0.6, 0.0),
            Evicted => (-0.9, 0.0),
            Reopened | BoughtCar | Released | Recovered => (0.5, 0.0),
            Gave | Lent | RentCovered | TookIn => (0.3, 0.7),
            PaidBack => (0.1, 0.2),
            WouldNotLend => (0.0, -0.4),
            WentHungry | FellIll => (-0.5, 0.0),
            Friends | MadePeace => (0.6, 0.6),
            FellOut => (-0.4, -0.4),
            Fought => (-0.4, -0.6),
            Mugged | Burgled => (0.0, -0.9),
            CaughtBurglar => (-0.7, -0.6),
            FoughtOffMugger => (0.2, -0.6),
            Arrested => (-0.8, 0.1),
            Crashed => (-0.7, -0.7),
            CrashedAlone | LeftLying => (-0.8, 0.0),
            HitAnimal => (-0.3, 0.0),
            Helped => (0.4, 0.8),
            Fish => (0.3, 0.0),
            MetAtWater => (0.4, 0.0),
            Mauled => (0.0, -0.9),
            FellInLove => (0.4, 0.0),
            TurnedDown => (-0.1, -0.6),
            Dating | FirstKiss => (0.8, 0.8),
            NotYet => (0.0, -0.4),
            KeptWord => (0.35, 0.35),
            Hooked => (-0.3, 0.0),
            FoundFaith | Founded => (0.5, 0.0),
            LostFaith => (-0.4, 0.0),
            Joined => (0.3, 0.0),
            Alms => (0.2, 0.5),
            RaiseWon => (0.6, 0.0),
            StrikeLost => (-0.5, 0.2),
            Extorted => (0.0, -0.6),
            Smashed => (0.0, -0.8),
            Confided => (0.3, 0.0),
            Betrayed => (0.0, -0.8),
            Blackmailed => (0.0, -0.7),
            Exposed => (0.0, -0.7),
            Elected => (0.9, -0.5),
            Feast => (0.4, 0.0),
            SworeOff => (0.2, 0.0),
            Relapsed => (-0.6, 0.0),
            CameOff => (0.8, 0.0),
            WonBig => (0.6, 0.0),
            LostBig => (-0.6, 0.0),
            Injured => (-0.6, 0.0),
            Maimed => (-0.7, 0.0),
            Partied => (0.6, 0.0),
            NobodyCame => (-0.8, 0.0),
            LeftOut => (-0.35, 0.0),
            CameAlong => (0.3, 0.3),
            BrokeWord => (-0.1, -0.45),
            Jealous => (-0.6, -0.2),
            Apologised => (0.1, 0.3),
            Comforted => (0.2, 0.6),
            Snapped => (-0.5, 0.0),
            StoodUp => (-0.6, -0.1),
            Argued => (-0.4, -0.4),
            MadeUp => (0.5, 0.5),
            BrokeUp => (-0.9, -0.9),
            MovedIn => (0.7, 0.7),
            Married | ChildBorn => (1.0, 1.0),
            Expecting => (0.8, 0.8),
            Adopted => (0.4, 0.0),
            RentRaised => (-0.4, 0.0),
            BoughtHouse => (0.9, 0.0),
            BoughtToLet => (0.3, 0.0),
            Foreclosed | WentUnder => (-1.0, 0.0),
            Finished => (0.7, 0.0),
            GaveUp => (-0.6, 0.0),
            TookStudio => (0.4, 0.0),
            Graduated => (0.8, 0.0),
            _ => (0.0, 0.0),
        }
    }

    /// How much it matters to whoever reads about it.
    pub fn weight(self) -> f32 {
        use What::*;
        match self {
            Nothing | WentRound => 0.0,
            Bins | Fish | CaughtFish | CaughtMice | Wandered | Escaped | MetAtWater => 0.5,
            Scavenged | Bonded | StoodGround | RefusedFull | Recovered | ToldPolice
            | MissedWork | CaseCold | Born | RefusedSkill => 1.0,
            PaysMore | PaidBack | WouldNotLend | ToldOfWork | FellIll | Treated | Drunk
            | ChasedOff | TookHen | CameToTown | FoundOut | ShopShut | ToldWrong => 1.5,
            Killed | Clashed | Restocked | CameBack | FoodDear | FoodCheap | Friends
            | RefusedRecord | RefusedDislike | Released | SoldCar | BoughtCar | FoundHome
            | Starved | StoleLetGo | DroveOff => 2.0,
            FirstKiss | Inherited | GrewUp | Expecting | MadeUp | Argued | StoodUp => 2.0,
            FellInLove | TurnedDown | Dating | MovedIn | Buried => 3.0,
            RentRaised | BoughtToLet | CameToStudy | Graduated | LeftTown | Quit | NotYet => 2.0,
            TookStudio | GaveUp => 3.0,
            Promised | Invited | NoCompany => 0.5,
            CameAlong | Joined | LeftCircle => 1.0,
            Confided | Alms | Runs => 1.5,
            FoundFaith | LostFaith | Founded | Disbanded | WouldNotPay => 3.0,
            RaiseWon | Strike | StrikeLost | Feast | Bribed | Betrayed | Blackmailed => 4.0,
            Extorted | Smashed | Exposed | Elected => 5.0,
            WonBig | LostBig | Partied | LeftOut => 2.0,
            Injured | Maimed | Hooked | SworeOff | Relapsed | NobodyCame => 3.0,
            CameOff => 4.0,
            KeptWord => 1.0,
            Relived => 1.5,
            Flirted | Apologised | Comforted => 2.0,
            BrokeWord | Jealous => 3.0,
            Snapped => 4.0,
            Changed => 3.0,
            Finished => 5.0,
            Foreclosed | WentUnder | BoughtHouse => 5.0,
            BrokeUp | Married | ChildBorn | Adopted => 5.0,
            Hired | TookIn | Gave | Lent | RentCovered | FellOut | MadePeace | HitAnimal
            | Helped | WentHungry | CrashedAlone | LeftLying => 3.0,
            DiedOut | FishedOut | Fired | LaidOff | Reopened | Fought | Stole | Crashed | Ran
            | FoughtOffMugger | Mauled | CaughtBurglar => 4.0,
            Evicted | Mugged | Burgled | Arrested | Staged => 5.0,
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
        Self {
            events: vec![Event {
                when: 0,
                what: What::Nothing,
                who: 0,
                other: None,
                place: None,
                cause: 0,
                n: 0,
            }],
        }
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
        self.events
            .iter()
            .enumerate()
            .skip(1)
            .filter(move |(_, e)| e.who == who || e.other == Some(who))
            .map(|(i, _)| i as EventId)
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
            let mut kinds: Vec<What> = chain
                .iter()
                .map(|&i| self.events[i as usize].what)
                .collect();
            let weight: f32 = kinds.iter().map(|k| k.weight()).sum();
            kinds.sort_unstable();
            kinds.dedup();
            let mut cast: Vec<Id> = chain
                .iter()
                .flat_map(|&i| {
                    [
                        Some(self.events[i as usize].who),
                        self.events[i as usize].other,
                    ]
                })
                .flatten()
                .collect();
            cast.sort_unstable();
            cast.dedup();
            let variety = kinds.len() as f32 / chain.len() as f32;
            found.push((
                weight * variety * variety * (cast.len() as f32).sqrt(),
                chain,
            ));
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut told: Vec<Vec<EventId>> = Vec::new();
        for (_, chain) in found {
            // A story mostly told already is not a new one.
            let fresh =
                |t: &Vec<EventId>| chain.iter().filter(|e| t.contains(e)).count() * 3 < chain.len();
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
    format!(
        "Day {:>2} {day} {:02}:{:02}",
        t / DAY + 1,
        t % DAY / HOUR,
        t % HOUR / 60
    )
}

pub fn dollars(cents: i64) -> String {
    if cents % 100 == 0 {
        format!("${}", cents / 100)
    } else {
        format!("${}.{:02}", cents / 100, cents % 100)
    }
}
