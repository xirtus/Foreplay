//! What happened, why, and the stories that come of it.
//!
//! Every event points at the earlier event that caused it. Following those
//! pointers back from an arrest gives the robbery, the empty pocket, the
//! refused job and the crash that started it all.

use crate::inner::Feels;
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
    MovedHouse,
    MovedAway,
    MovedHere,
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
    /// Dropped a glass. `n` is the [`Stuff`](crate::living::stuff::Stuff).
    Spilled,
    /// On what somebody (`other`) had left there.
    Slipped,
    /// By something sharp on the ground.
    Cut,
    /// With so many cents in it.
    LostPurse,
    /// Found a purse and brought it back.
    GaveBack,
    /// Found a purse and said nothing.
    KeptFind,
    /// An animal has swallowed too much of `n`.
    Poisoned,
    /// Put out poisoned meat for an animal.
    LaidBait,
    /// Took in a cat or a dog.
    TookPet,
    /// Somebody's (`other`) cat or dog. `n` is 1 more than the poison, or 0.
    PetDied,
    /// An animal came for what smelled.
    CameForSmell,
    /// Met a big animal by the house.
    Scared,
    /// Went along with a friend (`other`) who did not want to go alone.
    WalkedHome,
    /// Made somebody pay to go down the street.
    Threatened,
    /// Berries and mushrooms, so many meals.
    Gathered,
    /// Shot an animal to eat it.
    ShotGame,
    /// Took somebody for a deer.
    ShotByMistake,
    /// Hurt, and will not go to the clinic. `n` is the wound times 4, and what speaks against it.
    RefusedCare,
    /// Something happened: a fall, a machine. `n` is [`How`](crate::living::wounds::How).
    Accident,
    /// Said something ugly to somebody.
    Insulted,
    /// Stood there with a gun in the hand.
    DrewGun,
    /// Made somebody open the till. `n` is what was in it.
    HeldUp,
    /// Drove off in somebody's car. `n` is 1 when they were there.
    TookCar,
    /// Went after somebody (`other`), who noticed.
    Followed,
}

impl What {
    pub const ALL: [Self; 179] = {
        use What::*;
        [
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
            ToldWrong,
            Staged,
            Bonded,
            StoodGround,
            Clashed,
            CaughtFish,
            CaughtMice,
            FishedOut,
            Restocked,
            DiedOut,
            CameBack,
            FoodDear,
            FoodCheap,
            PaysMore,
            FellInLove,
            TurnedDown,
            Dating,
            FirstKiss,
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
            Foreclosed,
            WentUnder,
            CameToStudy,
            Graduated,
            LeftTown,
            MovedHouse,
            MovedAway,
            MovedHere,
            Quit,
            TookStudio,
            Finished,
            GaveUp,
            NotYet,
            Promised,
            KeptWord,
            BrokeWord,
            Flirted,
            Jealous,
            Apologised,
            Comforted,
            Snapped,
            Changed,
            Relived,
            Hooked,
            SworeOff,
            Relapsed,
            CameOff,
            WonBig,
            LostBig,
            Injured,
            Maimed,
            Invited,
            Partied,
            NobodyCame,
            LeftOut,
            CameAlong,
            NoCompany,
            FoundFaith,
            LostFaith,
            Founded,
            Joined,
            LeftCircle,
            Disbanded,
            Alms,
            RaiseWon,
            Strike,
            StrikeLost,
            Extorted,
            Smashed,
            Bribed,
            Confided,
            Betrayed,
            Blackmailed,
            WouldNotPay,
            Exposed,
            Runs,
            Elected,
            Feast,
            Spilled,
            Slipped,
            Cut,
            LostPurse,
            GaveBack,
            KeptFind,
            Poisoned,
            LaidBait,
            TookPet,
            PetDied,
            CameForSmell,
            Scared,
            WalkedHome,
            Threatened,
            Gathered,
            ShotGame,
            ShotByMistake,
            RefusedCare,
            Accident,
            Insulted,
            DrewGun,
            HeldUp,
            TookCar,
            Followed,
        ]
    };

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
            GaveBack => 0.5,
            WalkedHome => 0.3,
            Threatened | ShotByMistake => -0.6,
            LaidBait => -0.4,
            Insulted | Followed => -0.35,
            DrewGun => -0.6,
            HeldUp => -0.9,
            TookCar => -0.7,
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
            Accident => return other.filter(|&o| o != who).map(|o| (o, -0.75)),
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
            Slipped | Cut => (-0.3, 0.0),
            LostPurse => (-0.6, 0.0),
            GaveBack => (0.3, 0.7),
            KeptFind => (0.2, 0.0),
            TookPet => (0.5, 0.0),
            PetDied => (0.0, -0.8),
            Scared => (-0.4, 0.0),
            WalkedHome => (0.2, 0.4),
            Threatened => (0.0, -0.6),
            Insulted | Followed => (0.0, -0.4),
            HeldUp | TookCar => (0.0, -0.9),
            Gathered | ShotGame => (0.3, 0.0),
            ShotByMistake => (-0.9, -0.9),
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

    /// What it stirs in the one it is about, in the other one in it, and in
    /// whoever sees it or loses somebody by it. Only faces show it.
    pub fn stirs(self) -> [Feels; 3] {
        use What::*;
        const NONE: Feels = Feels::CALM;
        const GLAD: Feels = Feels { happy: 1.0, ..NONE };
        const SAD: Feels = Feels { sad: 1.0, ..NONE };
        const ANGRY: Feels = Feels { angry: 1.0, ..NONE };
        const AFRAID: Feels = Feels {
            afraid: 1.0,
            ..NONE
        };
        const SICKENED: Feels = Feels {
            disgusted: 1.0,
            ..NONE
        };
        const STARTLED: Feels = Feels {
            surprised: 1.0,
            ..NONE
        };
        const SHOCK: Feels = Feels {
            surprised: 1.0,
            ..AFRAID
        };
        const HURT: Feels = Feels { sad: 0.6, ..ANGRY };
        const THREAT: Feels = Feels {
            angry: 0.3,
            ..AFRAID
        };
        const ROBBED: Feels = Feels {
            afraid: 0.5,
            ..ANGRY
        };
        const LOST: Feels = Feels { afraid: 0.5, ..SAD };
        const OUCH: Feels = Feels {
            pain: 1.0,
            surprised: 0.6,
            ..NONE
        };
        const BEATEN: Feels = Feels {
            pain: 0.8,
            ..ROBBED
        };
        const TORN: Feels = Feels { pain: 1.0, ..SHOCK };
        const DELIGHT: Feels = Feels {
            surprised: 0.8,
            ..GLAD
        };
        match self {
            // What went well.
            Hired | FoundHome | Reopened | BoughtCar | Released | Recovered | Fish | MetAtWater
            | FellInLove | FoundFaith | Founded | Joined | KeptFind | TookPet | Gathered
            | ShotGame | RaiseWon | Feast | SworeOff | CameOff | Partied | Adopted
            | BoughtHouse | BoughtToLet | Finished | TookStudio | Graduated | Confided => {
                [GLAD, NONE, NONE]
            }
            Friends | MadePeace | MadeUp | Dating | FirstKiss | MovedIn | KeptWord | CameAlong
            | Married | ChildBorn | Expecting | PaidBack | Gave | Lent | RentCovered | TookIn
            | Helped | Alms | WalkedHome | Apologised | Comforted | Flirted => [GLAD, GLAD, NONE],
            WonBig => [DELIGHT, NONE, NONE],
            GaveBack => [GLAD, DELIGHT, NONE],
            // One wins, the other does not.
            Elected => [DELIGHT, SAD, NONE],
            StrikeLost => [SAD, GLAD, NONE],
            FoughtOffMugger => [ROBBED, THREAT, AFRAID],
            // What makes them cross.
            RefusedRecord | RefusedDislike => [HURT, NONE, NONE],
            Fired => [HURT, NONE, NONE],
            RentRaised | Snapped => [ANGRY, NONE, NONE],
            WouldNotLend => [NONE, ANGRY, NONE],
            FellOut | Argued => [ANGRY, ANGRY, NONE],
            Fought => [ANGRY, BEATEN, AFRAID],
            StoodUp => [HURT, NONE, NONE],
            Jealous => [HURT, NONE, NONE],
            BrokeWord => [NONE, HURT, NONE],
            Betrayed => [NONE, HURT, SICKENED],
            Burgled => [NONE, ROBBED, AFRAID],
            CaughtBurglar => [ROBBED, SHOCK, NONE],
            Smashed => [NONE, ROBBED, AFRAID],
            Blackmailed => [NONE, ROBBED, NONE],
            Exposed => [NONE, LOST, SICKENED],
            Bribed | LaidBait => [NONE, NONE, SICKENED],
            // What frightens them.
            Mugged | Threatened | Extorted | HeldUp | Followed => [NONE, THREAT, AFRAID],
            DrewGun => [NONE, NONE, SHOCK],
            Insulted => [NONE, HURT, NONE],
            TookCar => [NONE, ROBBED, AFRAID],
            Mauled => [NONE, TORN, SHOCK],
            Scared => [SHOCK, NONE, NONE],
            Crashed | ShotByMistake => [SHOCK, SHOCK, SHOCK],
            CrashedAlone | HitAnimal | LeftLying => [SHOCK, NONE, SHOCK],
            Accident => [Feels { pain: 0.8, ..SHOCK }, SHOCK, SHOCK],
            Arrested => [LOST, NONE, NONE],
            Relived => [AFRAID, NONE, NONE],
            Injured => [Feels { pain: 1.0, ..LOST }, NONE, SHOCK],
            Evicted | FellIll => [LOST, NONE, NONE],
            // What they mourn or miss.
            Died => [NONE, NONE, SAD],
            PetDied => [NONE, SAD, NONE],
            BrokeUp => [SAD, SAD, NONE],
            TurnedDown | NotYet => [NONE, SAD, NONE],
            RefusedFull | RefusedSkill | LaidOff | SoldCar | WentHungry | Buried | LeftOut
            | NobodyCame | LostBig | LostPurse | Relapsed | Hooked | Maimed | LostFaith
            | Foreclosed | WentUnder | GaveUp => [SAD, NONE, NONE],
            Slipped | Cut => [OUCH, NONE, NONE],
            Spilled => [STARTLED, NONE, NONE],
            _ => [NONE; 3],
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
            RentRaised | BoughtToLet | CameToStudy | Graduated | LeftTown | MovedHouse
            | MovedAway | MovedHere | Quit | NotYet => 2.0,
            TookStudio | GaveUp => 3.0,
            Promised | Invited | NoCompany => 0.5,
            CameAlong | Joined | LeftCircle => 1.0,
            Confided | Alms | Runs => 1.5,
            CameForSmell | Gathered => 0.5,
            WalkedHome | ShotGame => 1.0,
            Threatened | DrewGun => 3.0,
            Insulted | Followed => 1.0,
            HeldUp | TookCar => 5.0,
            ShotByMistake => 5.0,
            Spilled | Cut => 1.0,
            Slipped | Scared | KeptFind | RefusedCare => 1.5,
            Accident => 2.0,
            LostPurse | TookPet => 2.0,
            Poisoned => 2.0,
            GaveBack | LaidBait => 3.0,
            PetDied => 4.0,
            // There are so many that a season is enough for each.
            FellOut => 2.5,
            Arrested => 4.0,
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
            Hired | TookIn | Gave | Lent | RentCovered | MadePeace | HitAnimal | Helped
            | WentHungry | CrashedAlone | LeftLying => 3.0,
            DiedOut | FishedOut | Fired | LaidOff | Reopened | Fought | Stole | Crashed | Ran
            | FoughtOffMugger | Mauled | CaughtBurglar => 4.0,
            Evicted | Mugged | Burgled | Staged => 5.0,
            Died => 7.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

/// All events that are still known. An event keeps its number for good, also when
/// others around it have been forgotten; `events[n]` of a forgotten one is
/// [`What::Nothing`].
#[derive(Clone, Debug)]
pub struct Events {
    /// The first stands for "no event".
    list: Vec<Event>,
    /// The number of each, once some are gone. Empty while none are.
    ids: Vec<EventId>,
    next: EventId,
}

impl Events {
    fn at(&self, id: usize) -> Option<usize> {
        if self.ids.is_empty() {
            (id < self.list.len()).then_some(id)
        } else {
            self.ids.binary_search(&(id as EventId)).ok()
        }
    }

    /// Adds an event under its number, which is above all others.
    pub(crate) fn put(&mut self, id: EventId, e: Event) {
        if self.ids.is_empty() && id as usize != self.list.len() {
            self.ids = (0..self.list.len() as EventId).collect();
        }
        if !self.ids.is_empty() {
            self.ids.push(id);
        }
        self.list.push(e);
        self.next = id + 1;
    }

    /// The number the next event gets. Some below it may be forgotten.
    pub fn len(&self) -> usize {
        self.next as usize
    }

    pub fn is_empty(&self) -> bool {
        self.next <= 1
    }

    /// After reading a book back: the last ones may have been forgotten.
    pub(crate) fn next_is(&mut self, next: EventId) {
        if self.ids.is_empty() && next as usize != self.list.len() {
            self.ids = (0..self.list.len() as EventId).collect();
        }
        self.next = next;
    }

    /// How many are still known.
    pub fn known(&self) -> usize {
        self.list.len() - 1
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Event> {
        self.list.iter()
    }

    /// With their numbers, oldest first.
    pub fn numbered(&self) -> impl DoubleEndedIterator<Item = (EventId, &Event)> {
        (1..self.list.len()).map(|i| (self.ids.get(i).map_or(i as EventId, |&n| n), &self.list[i]))
    }

    /// Drops what `keep` does not hold on to. What follows from a dropped event
    /// then follows from the last kept one before it.
    pub fn forget(&mut self, keep: impl Fn(EventId, &Event) -> bool) {
        let n = self.list.len();
        let ids: Vec<EventId> = (0..n)
            .map(|i| self.ids.get(i).map_or(i as EventId, |&n| n))
            .collect();
        // For each event the one that stands for it from now on.
        let mut stands: Vec<EventId> = Vec::with_capacity(n);
        let (mut list, mut kept) = (Vec::new(), Vec::new());
        for (i, e) in self.list.iter().enumerate() {
            let cause = ids[..i].binary_search(&e.cause).map_or(0, |c| stands[c]);
            if i == 0 || keep(ids[i], e) {
                stands.push(ids[i]);
                kept.push(ids[i]);
                list.push(Event { cause, ..*e });
            } else {
                stands.push(cause);
            }
        }
        (self.list, self.ids) = (list, kept);
    }
}

impl std::ops::Index<usize> for Events {
    type Output = Event;

    fn index(&self, id: usize) -> &Event {
        &self.list[self.at(id).unwrap_or(0)]
    }
}

/// `events[1..]` is every event that is still known.
impl std::ops::Index<std::ops::RangeFrom<usize>> for Events {
    type Output = [Event];

    fn index(&self, from: std::ops::RangeFrom<usize>) -> &[Event] {
        let start = match self.ids.is_empty() {
            true => from.start,
            false => self.ids.partition_point(|&i| (i as usize) < from.start),
        };
        &self.list[start..]
    }
}

impl<'a> IntoIterator for &'a Events {
    type Item = &'a Event;
    type IntoIter = std::slice::Iter<'a, Event>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Chronicle {
    pub events: Events,
}

impl Default for Events {
    fn default() -> Self {
        Self {
            list: vec![Event {
                when: 0,
                what: What::Nothing,
                who: 0,
                other: None,
                place: None,
                cause: 0,
                n: 0,
            }],
            ids: Vec::new(),
            next: 1,
        }
    }
}

/// Counts elements of sorted `a` that appear in sorted, deduplicated `b`.
fn sorted_overlap(a: &[EventId], b: &[EventId]) -> usize {
    let (mut i, mut j, mut count) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                count += 1;
                i += 1;
            }
        }
    }
    count
}

impl Chronicle {
    pub fn add(&mut self, mut e: Event) -> EventId {
        // Nobody knows any more what led to it.
        if self.events.at(e.cause as usize).is_none() {
            e.cause = 0;
        }
        let id = self.events.next;
        self.events.put(id, e);
        id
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
            .numbered()
            .filter(move |(_, e)| e.who == who || e.other == Some(who))
            .map(|(i, _)| i)
    }

    /// The best stories so far: long chains, with weight, variety and more than one person.
    pub fn stories(&self, most: usize) -> Vec<Vec<EventId>> {
        let mut led_on: std::collections::HashSet<EventId> =
            std::collections::HashSet::with_capacity(self.events.list.len());
        led_on.extend(self.events.iter().map(|e| e.cause));
        let mut chain: Vec<EventId> = Vec::new();
        let mut kinds: Vec<What> = Vec::new();
        let mut cast: Vec<Id> = Vec::new();
        let mut found: Vec<(f32, Vec<EventId>)> = Vec::new();
        for (id, _) in self.events.numbered() {
            if led_on.contains(&id) {
                continue;
            }
            chain.clear();
            let mut at = id;
            while at != 0 && chain.len() < 40 {
                chain.push(at);
                at = self.events[at as usize].cause;
            }
            if chain.len() < 3 {
                continue;
            }
            chain.reverse();
            kinds.clear();
            cast.clear();
            let mut weight: f32 = 0.0;
            for &i in &chain {
                let ev = &self.events[i as usize];
                weight += ev.what.weight();
                kinds.push(ev.what);
                cast.push(ev.who);
                if let Some(other) = ev.other {
                    cast.push(other);
                }
            }
            kinds.sort_unstable();
            kinds.dedup();
            cast.sort_unstable();
            cast.dedup();
            let variety = kinds.len() as f32 / chain.len() as f32;
            found.push((
                weight * variety * variety * (cast.len() as f32).sqrt(),
                chain.clone(),
            ));
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut told: Vec<Vec<EventId>> = Vec::new();
        let mut told_sorted: Vec<Vec<EventId>> = Vec::new();
        let mut sorted_buf: Vec<EventId> = Vec::new();
        for (_, chain) in found {
            sorted_buf.clear();
            sorted_buf.extend_from_slice(&chain);
            sorted_buf.sort_unstable();
            // A story mostly told already is not a new one.
            let fresh = |t: &Vec<EventId>| sorted_overlap(&sorted_buf, t) * 3 < sorted_buf.len();
            if told_sorted.iter().all(fresh) {
                sorted_buf.dedup();
                told_sorted.push(sorted_buf.clone());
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
    let neg = cents < 0;
    let abs = cents.unsigned_abs();
    let sign = if neg { "-" } else { "" };
    if abs % 100 == 0 {
        format!("{sign}${}", abs / 100)
    } else {
        format!("{sign}${}.{:02}", abs / 100, abs % 100)
    }
}

#[cfg(test)]
mod wave6_tests {
    use super::*;

    fn legacy_stories(chronicle: &Chronicle, most: usize) -> Vec<Vec<EventId>> {
        let led_on: std::collections::HashSet<EventId> =
            chronicle.events.iter().map(|e| e.cause).collect();
        let mut found: Vec<(f32, Vec<EventId>)> = Vec::new();
        for (id, _) in chronicle.events.numbered() {
            if led_on.contains(&id) {
                continue;
            }
            let chain = chronicle.back(id);
            if chain.len() < 3 {
                continue;
            }
            let mut kinds: Vec<What> = chain
                .iter()
                .map(|&i| chronicle.events[i as usize].what)
                .collect();
            let weight: f32 = kinds.iter().map(|k| k.weight()).sum();
            kinds.sort_unstable();
            kinds.dedup();
            let mut cast: Vec<Id> = chain
                .iter()
                .flat_map(|&i| {
                    [
                        Some(chronicle.events[i as usize].who),
                        chronicle.events[i as usize].other,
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

    fn ev(when: Time, what: What, who: Id, other: Option<Id>, cause: EventId) -> Event {
        Event {
            when,
            what,
            who,
            other,
            place: None,
            cause,
            n: 0,
        }
    }

    #[test]
    fn dollars_handles_zero_positive_negative_and_extremes() {
        assert_eq!(dollars(0), "$0");
        assert_eq!(dollars(5), "$0.05");
        assert_eq!(dollars(100), "$1");
        assert_eq!(dollars(105), "$1.05");
        assert_eq!(dollars(-5), "-$0.05");
        assert_eq!(dollars(-100), "-$1");
        assert_eq!(dollars(-105), "-$1.05");
        assert_eq!(dollars(i64::MIN), "-$92233720368547758.08");
        assert_eq!(dollars(i64::MAX), "$92233720368547758.07");
    }

    #[test]
    fn stories_matches_legacy_dedup_oracle_exactly() {
        let mut ch = Chronicle::default();
        // Shared trunk with two branching leaves (heavy overlap -> dedup exercised).
        let e1 = ch.add(ev(10, What::Fired, 1, None, 0));
        let e2 = ch.add(ev(20, What::WentHungry, 1, None, e1));
        let e3 = ch.add(ev(30, What::Mugged, 1, Some(2), e2));
        let _e4 = ch.add(ev(40, What::Arrested, 1, Some(3), e3));
        let _e5 = ch.add(ev(50, What::Ran, 1, Some(3), e3));

        // Distinct story with different participants and events.
        let b1 = ch.add(ev(100, What::Drunk, 4, None, 0));
        let b2 = ch.add(ev(110, What::Crashed, 4, Some(5), b1));
        let b3 = ch.add(ev(120, What::Treated, 5, Some(6), b2));
        let _b4 = ch.add(ev(130, What::Recovered, 5, None, b3));

        // Short chain (< 3) that must be ignored.
        let s1 = ch.add(ev(200, What::CameToTown, 7, None, 0));
        let _s2 = ch.add(ev(210, What::Hired, 7, None, s1));

        // Partially overlapping branch sharing only 1 of 4 events (< 1/3 -> kept).
        let c1 = ch.add(ev(300, What::Fought, 8, Some(9), b1));
        let c2 = ch.add(ev(310, What::ToldPolice, 9, Some(3), c1));
        let _c3 = ch.add(ev(320, What::CaseCold, 9, None, c2));

        // Disjoint story with equal length for tie-breaking coverage.
        let d1 = ch.add(ev(400, What::Friends, 10, Some(11), 0));
        let d2 = ch.add(ev(410, What::Lent, 10, Some(11), d1));
        let _d3 = ch.add(ev(420, What::PaidBack, 11, Some(10), d2));

        for most in [0, 1, 2, 3, 5, 10] {
            assert_eq!(ch.stories(most), legacy_stories(&ch, most), "most={most}");
        }

        // Duplicate-ID edge case for sorted_overlap parity with linear contains().
        let a = [2, 2, 5, 7];
        let b_sorted_dedup = [2, 4, 7];
        let expected = a.iter().filter(|e| b_sorted_dedup.contains(e)).count();
        assert_eq!(sorted_overlap(&a, &b_sorted_dedup), expected);
    }
}
