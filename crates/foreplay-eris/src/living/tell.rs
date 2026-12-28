//! Puts what happened, and what somebody is thinking, into plain words.

use crate::living::circles::Value;
use crate::living::land::{PlaceId, PlaceKind, quarter_name};
use crate::living::life::*;
use crate::living::story::*;
use crate::living::stuff::Stuff;
use crate::living::ways::{Against, Part, Vice, Wound};
use crate::living::world::World;
use crate::living::wounds::How;

impl World {
    pub fn name(&self, id: Id) -> String {
        let b = &self.beings[id as usize];
        match b.soul {
            Soul::Person(_) => b.name.clone(),
            Soul::Animal(_) if b.owner.is_some() => format!("the {}", b.name),
            Soul::Animal(_) => format!(
                "{} {}",
                if b.name.starts_with(['a', 'e', 'i', 'o', 'u']) {
                    "an"
                } else {
                    "a"
                },
                b.name
            ),
        }
    }

    fn at(&self, p: Option<PlaceId>) -> String {
        let Some(p) = p else { return String::new() };
        let p = &self.land.places[p as usize];
        if p.kind == PlaceKind::Home {
            format!("at {}", p.name)
        } else if matches!(
            p.kind,
            PlaceKind::Woods | PlaceKind::Meadow | PlaceKind::Park
        ) {
            format!("in {}", p.name)
        } else if p.kind == PlaceKind::Ridge {
            format!("on {}", p.name)
        } else {
            format!("at {}", p.name)
        }
    }

    pub(crate) fn place_name(&self, p: Option<PlaceId>) -> String {
        p.map_or(String::new(), |p| self.land.places[p as usize].name.clone())
    }

    /// One event as a sentence.
    pub fn say(&self, id: EventId) -> String {
        use What::*;
        let e = self.book.events[id as usize];
        let who = self.name(e.who);
        let other = e.other.map_or("somebody".to_string(), |o| self.name(o));
        let at = self.at(e.place);
        let the = self.place_name(e.place);
        let n = e.n;
        let animals = |k: i64, name: &str| match (k, name) {
            (1, _) | (_, "deer") => name.to_string(),
            (_, "puma") => "pumas".into(),
            (_, "grey whale calf") => "grey whale calves".into(),
            _ => format!("{name}s"),
        };
        let kind = &self.beings[e.who as usize].name;
        let sea = e.place.is_some_and(|p| self.kind(p).sea());
        let over = if sea {
            "in from the ocean"
        } else {
            "over the hills"
        };
        let circle = |i: i64| {
            let c = self.circles.get(i as usize);
            c.map_or("it", |c| c.name.as_str())
        };
        let s = match e.what {
            Nothing => String::new(),
            CameToTown => format!(
                "{who} came to town on the bus with {} and no place to stay",
                dollars(self.who(e.who).money.min(99_999) / 100 * 100)
            ),
            RentRaised if e.other.is_some() => {
                format!("{other} put {who}'s rent up to {} a week", dollars(n))
            }
            RentRaised => format!("{who}'s rent went up to {} a week", dollars(n)),
            BoughtHouse => format!("{who} bought {} for {}", the, dollars(n)),
            BoughtToLet => format!("{who} bought {} for {}, to let the rooms", the, dollars(n)),
            Foreclosed => format!(
                "{who} could not pay the mortgage, and the bank took {}",
                the
            ),
            WentUnder => format!(
                "{who} could not pay the {} of rent for {}, and it went out of business",
                dollars(n),
                the
            ),
            Quit => format!("{who} quit {at}"),
            NotYet => format!(
                "{who} said not yet when {other} spoke of {}",
                match n {
                    2 => "moving in together",
                    3 => "getting married",
                    4 => "having a child",
                    _ => "meeting again",
                }
            ),
            Promised => {
                let p = self.place_name(Some(n as PlaceId));
                format!("{who} and {other} promised to meet at {p}")
            }
            KeptWord => format!("{who} and {other} met {at}, as promised"),
            BrokeWord if n >= 10 => {
                let had = if n == 10 {
                    ", though the money was there"
                } else {
                    ", and had nothing to pay with"
                };
                format!("{who} did not pay {other} back as promised{had}")
            }
            BrokeWord => format!("{other} waited {at} for {who}{}", kept(n)),
            Flirted => format!("{who} made eyes at {other} {at}"),
            Jealous => format!("{who} was jealous: {other} and {}", self.name(n as Id)),
            Apologised => format!("{who} said sorry to {other} {at}"),
            Comforted => format!("{who} sat down with {other} and listened"),
            Snapped => match n {
                1 => format!("{who} lost all patience and smashed things up {at}"),
                2 => format!("{who} broke down in tears {at}"),
                _ => format!("{who} could not take any more and wants to see nobody"),
            },
            Changed => format!(
                "{who} was never quite the same after that: {}",
                match n {
                    0 => "less careful with work",
                    1 => "works harder",
                    2 => "calmer",
                    3 => "quicker to anger",
                    4 => "harder on others",
                    5 => "kinder",
                    6 => "cares less for the rules",
                    7 => "more honest",
                    8 => "more afraid",
                    9 => "bolder",
                    10 => "keeps to themselves more",
                    _ => "seeks company more",
                }
            ),
            Hooked => format!("{who} cannot do without {} any more", vice(n)),
            SworeOff => format!("{who} swore to stop {}", vice(n)),
            Relapsed => format!("{who} started {} again {at}", vice(n)),
            CameOff => format!("{who} is free of {}", vice(n)),
            WonBig | LostBig => {
                let (did, whom) = if e.what == WonBig {
                    ("won", "from")
                } else {
                    ("lost", "to")
                };
                let whom = e
                    .other
                    .map_or(String::new(), |_| format!(" {whom} {other}"));
                format!("{who} {did} {} at cards{whom} {at}", dollars(n))
            }
            Injured => format!("{who} got {}", wound(n).name()),
            Accident => match How::ALL[n as usize] {
                How::Fall => format!("{who} fell {at}"),
                How::Sharp => format!("{who} cut themselves {at}"),
                How::Machine => format!("{who} was caught in a machine {at}"),
                How::RunOver => format!("{who} was hit by a car {at}"),
                How::Ski => format!("{who} fell at speed {at}"),
                _ => format!("{who} had an accident {at}"),
            },
            RefusedCare => {
                let why = Against::ALL[n as usize % 4].words();
                format!(
                    "{who} would not go to the clinic with {}: {who} {why}",
                    wound(n / 4).name()
                )
            }
            Maimed => match wound(n).facts().part {
                Part::Leg => format!("{who} will always limp"),
                Part::Arm => format!("{who} will never have full use of that arm again"),
                Part::Back => format!("{who} will always have a bad back"),
                Part::Eye => format!("{who} will never see well with that eye again"),
                Part::Face => format!("{who} will always have the mark of {}", wound(n).name()),
                Part::Chest => format!("{who} will always feel it when breathing deep"),
                Part::Belly => format!("{who} will never be quite well again"),
                Part::Head => format!("{who} will always have headaches"),
            },
            FoundFaith => format!("{who} found faith"),
            LostFaith => format!("{who} lost faith"),
            Founded => format!("{who} started {} with {other}", circle(n)),
            Joined => match e.other {
                Some(_) => format!("{who} joined {}, brought by {other}", circle(n)),
                None => format!("{who} joined {}", circle(n)),
            },
            LeftCircle => format!("{who} left {}", circle(n)),
            Disbanded => format!("{} broke up", circle(n)),
            Alms => format!("{who} brought {other} {} from the box", dollars(n)),
            RaiseWon => format!("{who} got {} a better wage", circle(n)),
            Strike => format!("{who} called a strike of {}", circle(n)),
            StrikeLost => format!("{who} had to give up the strike of {}", circle(n)),
            Extorted => format!(
                "{who} made {other} pay {} to be left alone {at}",
                dollars(n)
            ),
            Smashed => format!(
                "{who} and {} smashed the windows {at}: {other} would not pay",
                circle(n)
            ),
            Bribed => format!("{who} paid {other} {} to look the other way", dollars(n)),
            Confided => format!("{who} told {other} a secret {at}"),
            Betrayed => format!("{who} told {} the secret of {other}", self.name(n as Id)),
            Blackmailed => format!("{who} took {} from {other} to keep quiet", dollars(n)),
            WouldNotPay => format!("{who} would not pay {other} {} to keep quiet", dollars(n)),
            Exposed if n == 0 => format!("{who} brought out that {other} takes bribes"),
            Exposed => format!("{who} told the police what {other} had done"),
            Runs => format!(
                "{who} wants to be mayor, for {}",
                Value::ALL[n as usize].name()
            ),
            Elected => {
                format!(
                    "{who} was elected mayor with {} of {} votes",
                    n / 10_000,
                    n % 10_000
                )
            }
            Feast => {
                let name = ["the Thaw", "the Long Day", "the Harvest", "Lantern Night"];
                format!(
                    "{} people were out {at} for {}",
                    n / 4,
                    name[n as usize % 4]
                )
            }
            Invited => format!("{who} asked {n} people to a party"),
            Partied => format!("{who} gave a party {at}, and {n} came"),
            NobodyCame => format!("{who} gave a party {at}, and nobody came"),
            LeftOut => format!("{who} heard of the party of {other} and had not been asked"),
            CameAlong => format!("{who} went along with {other}"),
            NoCompany => format!("{who} had no time to go along with {other}"),
            Relived if n == 1 => format!("{who} smiled at an old memory {at}"),
            Relived => format!("it all came back to {who} {at}"),
            TookStudio => format!("{who} rented {the} to make {}", idea(n)),
            GaveUp if n >= 100 => format!(
                "{who} could not pay for the studio any more and gave up on {}",
                idea(n)
            ),
            GaveUp => format!("{who} lost heart and gave up on {}", idea(n)),
            Finished => match n / 100 {
                2 => format!(
                    "{who} finished {}, and people came from far away for it",
                    idea(n)
                ),
                1 => format!("{who} finished {}, and a few people liked it", idea(n)),
                _ => format!("{who} finished {}, and nobody came", idea(n)),
            },
            MovedHouse | MovedAway | MovedHere => {
                let who = match e.other {
                    Some(_) => format!("{who} and {other}"),
                    None => who,
                };
                let far = quarter_name(n as usize / 4);
                match (e.what, n % 4) {
                    (MovedHouse, 0) => {
                        format!("{who} did not feel safe at home any more and moved to {the}")
                    }
                    (MovedHouse, _) => format!("{who} moved to {the}, where it is cheaper"),
                    (MovedAway, 0) => format!("{who} had enough of this street and moved to {far}"),
                    (MovedAway, 1) => format!("{who} could not pay for it here and moved to {far}"),
                    (MovedAway, 3) => format!("{who} could afford better and moved to {far}"),
                    (MovedAway, _) => format!("{who} moved to {far} to find work"),
                    (_, 0) => format!("{who} came from {far}, where it was not safe"),
                    (_, 1) => format!("{who} came from {far}, which got too dear"),
                    (_, 3) => format!("{who} came from {far} for something better"),
                    (_, _) => format!("{who} came from {far} to find work"),
                }
            }
            LeftTown => format!("{who} took the bus out of town to look for work"),
            CameToStudy => format!("{who} came to study {at}"),
            Graduated => format!("{who} finished {at} as a {}", Trade::ALL[n as usize].name()),
            FellInLove => format!("{who} fell in love with {other} {at}"),
            TurnedDown => format!("{who} turned {other} down {at}"),
            Dating => format!("{who} asked {other} out {at}, and {other} said yes"),
            FirstKiss => format!("{who} and {other} kissed for the first time {at}"),
            StoodUp => {
                format!("{who} waited {at} for {other}{}", kept(n))
            }
            Argued => format!("{who} and {other} argued about {}", rows(n)),
            MadeUp => format!("{who} and {other} made up"),
            BrokeUp if n % 100 == 5 => {
                format!("{who} left {other}: there was somebody else{}", moved(n))
            }
            BrokeUp => format!(
                "{who} and {other} broke up over {}{}",
                rows(n % 100),
                moved(n)
            ),
            MovedIn => format!("{who} moved in with {other}"),
            Married => format!("{who} and {other} got married {at}"),
            Expecting => format!("{who} and {other} are expecting a child"),
            ChildBorn => {
                let kid = self.kids.get(n as usize).map_or("", |k| k.name.as_str());
                match e.other {
                    Some(_) => format!("{who} and {other} had a child, {kid}"),
                    None => format!("{who} had a child, {kid}"),
                }
            }
            GrewUp => format!("{who} turned eighteen"),
            Buried if n == 0 => format!("{who} was buried, and nobody came"),
            Buried => format!("{who} was buried {at}, with {n} there to say goodbye"),
            Inherited => format!("{who} inherited {} from {other}", dollars(n)),
            Adopted => {
                let kid = self.kids.get(n as usize).map_or("", |k| k.name.as_str());
                format!("{who} took in {kid}, the child of {other}")
            }
            Hired => format!("{who} got work as a {} {at}", Trade::ALL[n as usize].name()),
            RefusedFull => format!("{who} asked for work {at}, and there was none"),
            RefusedSkill => {
                format!("{who} asked for work {at} and was told to learn the trade first")
            }
            RefusedRecord => {
                format!("{who} asked for work {at} and was turned away for having been in jail")
            }
            RefusedDislike => {
                format!("{who} asked for work {at}, but {other} can't stand them and said no")
            }
            Fired if n == 1 => format!("{who} was fired from {the} for taking bribes"),
            Fired => format!("{who} was fired from {the} for not turning up"),
            LaidOff if n == 2 => format!("{who} lost the job {at}: it went out of business"),
            LaidOff if n == 1 => {
                format!("{who} lost the job {at}: orders were down and somebody had to go")
            }
            LaidOff => format!("{who} lost the job {at}: there was no money left to pay wages"),
            Reopened => format!(
                "{who} put {} of savings into {the} and opened it again",
                dollars(n / 100 * 100)
            ),
            MissedWork => format!("{who} missed a shift {at}"),
            Evicted => format!("{who} could not pay the rent and lost the room {at}"),
            RentCovered => format!("{who} paid {other}'s rent, {}", dollars(n)),
            FoundHome => format!("{who} moved into {the}"),
            TookIn => format!("{who} took {other} in {at}"),
            WentHungry if n == 1 => format!("{who} had nothing to eat, and the shops were empty"),
            WentHungry => format!("{who} had nothing to eat and nothing to buy it with"),
            Gave => format!("{who} gave {other} {} for food", dollars(n)),
            Lent => format!("{who} lent {other} {}", dollars(n)),
            PaidBack => format!("{who} paid {other} back, {}", dollars(n)),
            WouldNotLend => {
                if n == 1 {
                    format!("{other} asked {who} for money, but {who} had none to spare")
                } else {
                    format!("{other} asked {who} for money, and {who} said no")
                }
            }
            ToldOfWork => format!("{who} told {other} that {the} needs people"),
            ToldWrong => {
                let blamed = self
                    .beings
                    .get(n as usize)
                    .map_or("somebody else", |b| b.name.as_str());
                format!(
                    "{who} told {other} the story {at} and got it wrong: {blamed} got the blame"
                )
            }
            Friends => format!("{who} and {other} became friends"),
            FellOut => {
                let about = match n {
                    1 => " over money that was owed".into(),
                    2 => " over drink".into(),
                    3 => format!(" over a lie {who} told"),
                    4 => format!(" over a lie {other} told"),
                    5 => format!(" over an insult from {who}"),
                    6 => format!(" over an insult from {other}"),
                    7 => format!(" because {who} would not stop talking"),
                    8 => format!(" because {other} would not stop talking"),
                    20.. => format!(" over {}", Value::ALL[(n - 20) as usize].name()),
                    _ => String::new(),
                };
                format!("{who} and {other} fell out {at}{about}")
            }
            Fought => format!("{who} went for {other} {at}"),
            MadePeace => format!("{who} and {other} made peace {at}"),
            Mugged => {
                if n == 0 {
                    format!("{who} tried to rob {other} {at}, who had nothing")
                } else {
                    format!("{who} robbed {other} of {} {at}", dollars(n))
                }
            }
            FoughtOffMugger => format!("{who} fought off {other}, who had tried to rob them {at}"),
            Stole => match e.other {
                Some(_) => format!("{who} was seen stealing food {at} by {other}"),
                None => format!("{who} stole food from {the}"),
            },
            StoleLetGo => format!("{who} saw {other} stealing food {at} and let them keep it"),
            Burgled => format!(
                "{who} broke into {the} while {other} was out and took {}",
                dollars(n)
            ),
            CaughtBurglar => format!("{who} was at home when {other} broke in {at}"),
            ToldPolice => format!("{who} called the police"),
            FoundOut => format!("Officer {who} worked out that it was {other}"),
            Arrested => format!(
                "Officer {who2} arrested {name} {at}: {days} in jail",
                who2 = other,
                name = who,
                days = days(n)
            ),
            Ran => format!("{who} ran from Officer {other}"),
            CaseCold => format!("Officer {who} gave up on the case"),
            Released => format!("{who} was let out of jail"),
            Drunk => format!("{who} drank too much {at}"),
            Crashed => format!(
                "{who}{} drove into {other} near {the} at {} km/h",
                if n >> 20 & 1 == 1 { ", drunk," } else { "" },
                n & 0xfffff
            ),
            CrashedAlone => format!(
                "{who}{} drove off the road near {the} at {} km/h",
                if n >> 20 & 1 == 1 { ", drunk," } else { "" },
                n & 0xfffff
            ),
            Staged => format!(
                "{who} had braked on purpose to be hit by {other}, and the insurance paid {}",
                dollars(n)
            ),
            HitAnimal => format!("{who} hit {other} with the car near {the}"),
            Helped => format!("{who} took {other}, who was hurt, to the clinic"),
            LeftLying => format!("{who} lay hurt {at} and nobody stopped"),
            Treated => format!(
                "{who} had {} seen to {at}: {}",
                wound(n).name(),
                wound(n).treatment()
            ),
            Recovered => format!("{who} was well again and left the clinic, with a bill"),
            FellIll => format!("{who} fell ill"),
            Died => match e.other {
                Some(_) => format!("{who} died of what {other} did"),
                None if n == 1 => format!("{who} died of hunger"),
                None if n == 2 => format!("{who} died of illness"),
                None if n == 3 => format!("{who} died of old age"),
                None => format!("{who} died of the wounds"),
            },
            SoldCar => format!("{who} sold the car for {}", dollars(n)),
            BoughtCar => format!("{who} bought a car"),
            ShopShut => format!("{the} stayed shut"),
            Fish => format!("{who} caught supper {at}"),
            MetAtWater => format!("{who}, fishing, saw {other} come down to drink"),
            Mauled => format!("{who} attacked {other} {at}"),
            Killed if n > 30 && !sea => format!("{who} ran {other} down after {n} metres {at}"),
            Killed => format!("{who} killed {other} {at}"),
            Escaped => format!("{who} got away from {other} {at}"),
            Scavenged => format!(
                "{who} ate from the dead {} {at}",
                e.other
                    .map_or(String::new(), |o| self.beings[o as usize].name.clone())
            ),
            Born => format!("{n} young {} were born {at}", animals(2, kind)),
            Wandered => format!("{n} {} came {over} to {the}", animals(n, kind)),
            TookHen => format!("{who} took a hen from {the}"),
            ChasedOff => format!("{who} chased {other} from the hens {at}"),
            WalkedHome => {
                format!("{who} walked {other} home from {the}, so that they were not alone")
            }
            Threatened if n > 0 => {
                format!("{who} made {other} pay {} to get past {the}", dollars(n))
            }
            Threatened => format!("{who} would not let {other} past {the}"),
            Insulted => format!("{who} insulted {other} {at}"),
            DrewGun => format!("{who} pulled out a gun {at}"),
            HeldUp if n > 0 => format!("{who} held up {other} at {the} and got {}", dollars(n)),
            HeldUp => format!("{who} tried to hold up {other} at {the} and got nothing"),
            TookCar if n > 0 => format!("{who} took {other}'s car from under their nose {at}"),
            TookCar => format!("{who} drove off in {other}'s car {at}"),
            Followed => format!("{other} noticed {who} following them {at}"),
            Gathered => format!("{who} brought home berries and mushrooms from {the}"),
            ShotGame => format!("{who} shot {other} {at}"),
            ShotByMistake => format!("{who} took {other} for a deer {at}, and fired"),
            Spilled => format!("{who} dropped a full glass {at}"),
            Slipped => match e.other {
                Some(_) => format!(
                    "{who} slipped on {} {at}, left there by {other}",
                    Stuff::of(n).matter().name
                ),
                None => format!("{who} slipped on {} {at}", Stuff::of(n).matter().name),
            },
            Cut => format!("{who} got cut by {} {at}", Stuff::of(n).matter().name),
            LostPurse => format!(
                "{who} lost a purse with {} on the way from {the}",
                dollars(n)
            ),
            GaveBack => format!("{who} found the purse of {other} and gave it back"),
            KeptFind => format!(
                "{who} found the purse of {other}, with {}, and kept it",
                dollars(n)
            ),
            Poisoned => format!("{who} was ill from {} {at}", Stuff::of(n).matter().name),
            LaidBait => format!("{who} put out poisoned meat {at} for {other}"),
            TookPet => format!("{who} took in {other}"),
            PetDied if n > 0 => format!(
                "{} of {other} died of {}",
                self.name(e.who),
                Stuff::of(n - 1).matter().name
            ),
            PetDied => format!("{} of {other} died", self.name(e.who)),
            CameForSmell => format!("{who} came for the {} {at}", Stuff::of(n).matter().name),
            Scared => format!("{who} met {other} {at}"),
            Bins => format!("{who} went through the bins behind {the}"),
            Starved => format!(
                "{who} died of {} {at}",
                if n == 1 {
                    "hunger"
                } else {
                    "thirst or old wounds"
                }
            ),
            Bonded => format!("{who} and {other} greeted each other {at} and stayed together"),
            StoodGround => format!("{who} stood its ground {at}, and {other} gave way"),
            Clashed => format!("{who} and {other} fought {at}, and {other} ran"),
            CaughtFish => format!("{who} caught {n} fish {at}"),
            CaughtMice => format!("{who} caught mice {at}"),
            FishedOut => format!("{who} found hardly a fish left {at}"),
            Restocked => format!("a plane dropped {n} young fish into {the}"),
            DiedOut => format!("the last {kind} of this country died {at}"),
            CameBack => format!(
                "{n} {} came {over}, where there were none left",
                animals(n, kind)
            ),
            FoodDear => format!(
                "food ran short, and {who} asks {} for a meal's worth",
                dollars(n)
            ),
            FoodCheap => format!(
                "there is enough food again: a meal's worth costs {}",
                dollars(n)
            ),
            PaysMore => format!(
                "nobody wanted the work {at}, so {who} pays {} an hour now",
                dollars(n)
            ),
            DroveOff => format!("{who} drove off without waiting"),
            WentRound => format!("{who} lost patience and drove round"),
        };
        let mut c = s.trim_end().chars();
        c.next().map_or(String::new(), |f| {
            f.to_uppercase().collect::<String>() + c.as_str()
        })
    }

    /// Everything that happened, one line each.
    pub fn tell(&self) -> Vec<String> {
        (1..self.book.events.len() as EventId)
            .filter(|&i| self.book.events[i as usize].what.weight() >= 1.0)
            .map(|i| {
                format!(
                    "{}  {}.",
                    clock(self.book.events[i as usize].when),
                    self.say(i)
                )
            })
            .collect()
    }

    /// A chain of events as lines to read. Doors that shut one after another are told once.
    pub fn tell_story(&self, chain: &[EventId]) -> Vec<String> {
        let mut lines = Vec::new();
        let mut i = 0;
        while i < chain.len() {
            let e = self.book.events[chain[i] as usize];
            let refused = |j: usize| {
                chain.get(j).is_some_and(|&c| {
                    self.book.events[c as usize].what == What::RefusedFull
                        && self.book.events[c as usize].who == e.who
                })
            };
            let mut n = 0;
            while refused(i + n) {
                n += 1;
            }
            if n > 1 {
                lines.push(format!(
                    "{}  {} asked for work at {n} places, and there was none.",
                    clock(e.when),
                    self.name(e.who)
                ));
                i += n;
            } else {
                lines.push(format!("{}  {}.", clock(e.when), self.say(chain[i])));
                i += 1;
            }
        }
        lines
    }

    /// What somebody is doing and the thinking that led there.
    pub fn thinking(&self, id: Id) -> String {
        let b = &self.beings[id as usize];
        if !b.alive {
            return "dead".into();
        }
        if let Some(f) = self.brawls().iter().find(|f| f.two.contains(&id)) {
            let [a, c] = f.two;
            return format!("fighting with {}", self.name(if a == id { c } else { a }));
        }
        let (act, place, going) = b
            .trip
            .as_ref()
            .map_or((b.act, b.at, false), |t| (t.plan.act, t.plan.place, true));
        let the = self.place_name(Some(place));
        // To be done there, and being done.
        let (to, doing) = match act {
            Act::Idle => ("take it easy", "taking it easy".to_string()),
            Act::Sleep => ("sleep", "asleep".into()),
            Act::Eat => ("eat", "eating".into()),
            Act::EatOut => ("eat", "eating out".into()),
            Act::Shop => ("buy food", "buying food".into()),
            Act::Work => ("work", "working".into()),
            Act::SeekWork => ("ask for work", "asking for work".into()),
            Act::Ask(f) => ("borrow money", format!("asking {} for money", self.name(f))),
            Act::Soup => ("get soup", "having soup".into()),
            Act::Bar => ("have a drink", "having a drink".into()),
            Act::Visit(f) => ("visit a friend", format!("visiting {}", self.name(f))),
            Act::Circle(i) => {
                let c = &self.circles[i as usize].name;
                ("meet the others", format!("with {c}"))
            }
            Act::Picket => ("strike", "on strike".into()),
            Act::Wash => ("wash", "washing".into()),
            Act::Toilet => ("find a toilet", "in the bathroom".into()),
            Act::Cards => ("play cards", "playing cards for money".into()),
            Act::Party(h) if h == id => ("give a party", "giving a party".into()),
            Act::Party(h) => ("go to a party", format!("at the party of {}", self.name(h))),
            Act::Along(o) => ("keep somebody company", format!("with {}", self.name(o))),
            Act::Meet(o) => (
                "keep a promise",
                format!("with {}, as promised", self.name(o)),
            ),
            Act::Date(o) => (
                "meet the one they love",
                format!("out with {}", self.name(o)),
            ),
            Act::Mourn(o) => ("say goodbye", format!("at the funeral of {}", self.name(o))),
            Act::Make => {
                let what = self
                    .project(id)
                    .map_or("something", |p| idea(i64::from(p.idea)));
                ("work on their idea", format!("making {what}"))
            }
            Act::Study => ("go to class", "in class".into()),
            Act::Park => ("sit outside", "sitting outside".into()),
            Act::Fish => ("fish", "fishing".into()),
            Act::Steal => ("steal food", "stealing food".into()),
            Act::Mug => ("rob somebody", "waiting for somebody to rob".into()),
            Act::Burgle => ("break in", "breaking in".into()),
            Act::SellCar => ("sell the car", "selling the car".into()),
            Act::BuyCar => ("buy a car", "buying a car".into()),
            Act::FindHome => ("take a room", "taking a room".into()),
            Act::Heal => ("get well", "getting well".into()),
            Act::Jail => ("go to jail", "locked up".into()),
            Act::Answer(_) => ("look into a case", "looking into a case".into()),
            Act::Patrol => ("patrol", "on patrol".into()),
            Act::Drink => ("drink", "drinking".into()),
            Act::Graze => ("graze", "grazing".into()),
            Act::Forage => ("look for small food", "looking for small food".into()),
            Act::Mouse => ("hunt mice", "hunting mice".into()),
            Act::Catch => ("catch fish", "catching fish".into()),
            Act::Hunt => ("hunt", "hunting".into()),
            Act::Carcass(_) => ("eat from a carcass", "eating from a carcass".into()),
            Act::Bins => ("search the bins", "searching the bins".into()),
            Act::Nose => ("follow a smell", "eating what it smelled".into()),
            Act::Bowl => ("eat at home", "eating from its bowl".into()),
            Act::Roam => ("look around", "looking around".into()),
            Act::Hens => ("steal a hen", "stealing a hen".into()),
            Act::Rest => ("rest", "resting".into()),
        };
        let why: Vec<&str> = b.why.iter().map(|w| w.words()).collect();
        let why = if why.is_empty() {
            String::new()
        } else {
            format!("{}: ", why.join(", "))
        };
        if going {
            let drives =
                b.trip.as_ref().is_some_and(|t| t.mode == Mode::Drive) && self.is_person(id);
            let how: Vec<&str> = if drives {
                self.driving_reasons(id).iter().map(|r| r.words()).collect()
            } else {
                Vec::new()
            };
            let how = if how.is_empty() {
                String::new()
            } else {
                format!(". At the wheel: {}", how.join(", "))
            };
            format!("{why}on the way to {the} to {to}{how}")
        } else {
            format!("{why}{doing} {}", self.at(Some(place)))
        }
    }

    /// Everything that happened to one being.
    pub fn life_of(&self, id: Id) -> Vec<String> {
        self.book
            .of(id)
            .filter(|&i| self.book.events[i as usize].what.weight() > 0.0)
            .map(|i| {
                format!(
                    "{}  {}.",
                    clock(self.book.events[i as usize].when),
                    self.say(i)
                )
            })
            .collect()
    }
}

fn idea(n: i64) -> &'static str {
    crate::living::spaces::IDEAS[n as usize % 100 % crate::living::spaces::IDEAS.len()]
}

fn vice(n: i64) -> &'static str {
    Vice::ALL[n as usize].name()
}

fn wound(n: i64) -> Wound {
    Wound::ALL[n as usize]
}

/// Why somebody did not come.
fn kept(n: i64) -> &'static str {
    match n {
        1 => ", who was in jail",
        2 => ", who was in the clinic",
        3 => ", who had fallen asleep",
        4 => ", who had to work",
        _ => ", who never came",
    }
}

/// What a couple argues about.
fn rows(n: i64) -> &'static str {
    match n {
        1 => "money",
        2 => "drink",
        3 => "never having time for each other",
        5 => "somebody else",
        6 => "trouble with the law",
        7 => "a date that one of them missed",
        9 => "how it had become",
        10 => "trust",
        12 => "money lost at cards",
        8 => "who does the work at home",
        _ => "nothing much",
    }
}

fn moved(n: i64) -> &'static str {
    if n >= 100 { ", and moved out" } else { "" }
}

fn days(tenths: i64) -> String {
    let d = (tenths as f32 / 10.0).round() as i64;
    if d == 1 {
        "a day".into()
    } else {
        format!("{d} days")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hired_formats_all_ten_trades() {
        let mut w = World::small(1);
        for trade in Trade::ALL {
            let e = w.note(What::Hired, 0, None, Some(0), 0, trade as i64);
            let line = w.say(e);
            assert!(
                line.contains(&format!("as a {}", trade.name())),
                "trade {trade:?} formatted as: {line}"
            );
        }
    }
}
