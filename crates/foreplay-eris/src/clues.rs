//! The past is in the things: what a place still shows of what happened there,
//! and what people say when somebody asks about it.
//!
//! Nothing here is stored. A sign follows from an event in the chronicle and
//! from how long ago that was, so it costs no memory, and two players who come
//! by at the same hour see the same.
//!
//! [`look`] only says what an eye can see. Who did it and why has to be asked,
//! and people answer from what they saw or were told: some know nothing, some
//! are wrong, and whoever did it says so only to somebody they trust.

use crate::inner::Source;
use crate::living::World;
use crate::living::land::PlaceId;
use crate::living::life::{DAY, HOUR, Id, Time};
use crate::living::story::{EventId, What};

/// Something left behind that a game can put into the world.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Sign {
    BoardedWindow,
    BrokenGlass,
    Blood,
    SkidMarks,
    PoliceTape,
    /// Flowers and candles where somebody died.
    Flowers,
    /// Belongings on the sidewalk after somebody lost their home.
    ThingsOutside,
    ClosedSign,
    BankNotice,
    BrokenFurniture,
    PartyLitter,
    /// Placards of a strike.
    Placards,
    Posters,
    DeadAnimal,
    /// Bins turned over by an animal.
    BinsOver,
    /// Feathers, and a hole in the fence.
    Feathers,
}

impl Sign {
    /// What an event leaves, and for how long.
    pub fn of(what: What) -> Option<(Self, Time)> {
        Some(match what {
            What::Burgled | What::HeldUp => (Self::BoardedWindow, 5 * DAY),
            What::Smashed => (Self::BrokenGlass, 3 * DAY),
            What::Fought | What::Mugged | What::Mauled => (Self::Blood, 2 * DAY),
            What::Crashed | What::CrashedAlone => (Self::SkidMarks, 12 * DAY),
            What::Arrested => (Self::PoliceTape, 6 * HOUR),
            What::Died => (Self::Flowers, 14 * DAY),
            What::Evicted => (Self::ThingsOutside, 2 * DAY),
            What::WentUnder | What::ShopShut => (Self::ClosedSign, 30 * DAY),
            What::Foreclosed => (Self::BankNotice, 20 * DAY),
            What::Snapped => (Self::BrokenFurniture, DAY),
            What::Partied => (Self::PartyLitter, DAY),
            What::Strike => (Self::Placards, 2 * DAY),
            What::Elected => (Self::Posters, 5 * DAY),
            What::HitAnimal => (Self::DeadAnimal, DAY),
            What::Bins => (Self::BinsOver, 10 * HOUR),
            What::TookHen => (Self::Feathers, 3 * DAY),
            _ => return None,
        })
    }

    /// What makes it go before its time.
    fn ended_by(self, what: What) -> bool {
        match self {
            Self::ClosedSign => what == What::Reopened,
            Self::BankNotice => matches!(what, What::BoughtHouse | What::BoughtToLet),
            _ => false,
        }
    }

    /// The longest any sign lasts.
    const LONGEST: Time = 30 * DAY;
}

/// One sign at one place, now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clue {
    pub sign: Sign,
    pub place: PlaceId,
    /// What it comes from. Not for the player's eyes: see [`look`].
    pub event: EventId,
    /// 1 when new, 0 when gone. Good for fading a stain or thinning flowers.
    pub fresh: f32,
}

/// Every sign to be seen in the world now, newest first.
pub fn all(world: &World) -> Vec<Clue> {
    let mut clues: Vec<Clue> = Vec::new();
    // What ended a sign comes later than the sign, so going back in time meets it first.
    let mut ends: Vec<(PlaceId, What)> = Vec::new();
    for (event, e) in world.book.events.numbered().rev() {
        let age = world.now.saturating_sub(e.when);
        if age > Sign::LONGEST {
            break;
        }
        let Some(place) = e.place else { continue };
        if let Some((sign, lasts)) = Sign::of(e.what) {
            let over = ends.iter().any(|&(p, w)| p == place && sign.ended_by(w));
            if age < lasts && !over {
                clues.push(Clue {
                    sign,
                    place,
                    event,
                    fresh: 1.0 - age as f32 / lasts as f32,
                });
            }
        }
        if matches!(
            e.what,
            What::Reopened | What::BoughtHouse | What::BoughtToLet
        ) {
            ends.push((place, e.what));
        }
    }
    clues
}

/// The signs at one place, newest first.
pub fn at(world: &World, place: PlaceId) -> Vec<Clue> {
    let mut clues = all(world);
    clues.retain(|c| c.place == place);
    clues
}

/// What an eye can see of it. No names and no reasons.
pub fn look(clue: &Clue) -> &'static str {
    let new = clue.fresh > 0.6;
    match (clue.sign, new) {
        (Sign::BoardedWindow, true) => {
            "A window is boarded up. There is still sawdust on the sill."
        }
        (Sign::BoardedWindow, false) => "A window is boarded up, and the wood has gone grey.",
        (Sign::BrokenGlass, true) => {
            "The front window is smashed, with glass all over the sidewalk."
        }
        (Sign::BrokenGlass, false) => {
            "The front window is gone. Somebody swept the glass into a corner."
        }
        (Sign::Blood, true) => "There is blood on the ground, and it is not quite dry.",
        (Sign::Blood, false) => "A brown stain that somebody tried to wash away.",
        (Sign::SkidMarks, true) => "Black skid marks, and bits of a headlight.",
        (Sign::SkidMarks, false) => "Faded skid marks that end all at once.",
        (Sign::PoliceTape, _) => "Police tape moves in the wind.",
        (Sign::Flowers, true) => "Fresh flowers and candles, and a photo in a plastic sleeve.",
        (Sign::Flowers, false) => "Dry flowers around a candle that burned down.",
        (Sign::ThingsOutside, _) => "A mattress, boxes and a lamp stand on the sidewalk.",
        (Sign::ClosedSign, true) => "The lights are off. A handwritten sign says closed.",
        (Sign::ClosedSign, false) => "The windows are dusty, and mail lies behind the door.",
        (Sign::BankNotice, _) => "A notice from the bank is taped to the door.",
        (Sign::BrokenFurniture, _) => "A chair in pieces, and a dent in the wall.",
        (Sign::PartyLitter, _) => "Bottles and paper cups lie everywhere.",
        (Sign::Placards, _) => "Placards lean against the fence.",
        (Sign::Posters, _) => "Election posters, one with a mustache drawn on it.",
        (Sign::DeadAnimal, _) => "A dead animal lies by the road.",
        (Sign::BinsOver, _) => "The bins are turned over, and there are small paw prints.",
        (Sign::Feathers, _) => "Feathers everywhere, and a hole in the fence.",
    }
}

/// How somebody answers "what happened here?".
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Answer {
    /// Never heard of it.
    Nothing,
    /// Knows, and will not say: it was them.
    Denies,
    /// Was part of it, and says so.
    Part,
    /// Saw `about` do it.
    Saw { about: Id },
    /// Was told by `by` that it was `about`. It may have been somebody else.
    Heard { about: Id, by: Id },
}

/// Asks one person about one event. `who` asks: whoever did wrong tells the
/// truth only to somebody they trust.
pub fn ask(world: &World, person: Id, who: Option<Id>, event: EventId) -> Answer {
    if !world.is_person(person) || !world.beings[person as usize].alive {
        return Answer::Nothing;
    }
    let e = world.book.events[event as usize];
    let p = world.who(person);
    let blame = e.what.judged(e.who, e.other);
    if blame.is_some_and(|(about, worth)| about == person && worth < 0.0) {
        let trusts = who.and_then(|w| p.tie(w)).is_some_and(|t| t.trust > 0.6);
        return if trusts { Answer::Part } else { Answer::Denies };
    }
    if let Some(w) = p.hearsay.knows(event) {
        return match w.source {
            Source::Saw => Answer::Saw { about: w.about },
            Source::Told(by) => Answer::Heard { about: w.about, by },
        };
    }
    let remembers = p.memories.list.iter().any(|m| m.event == event)
        || p.memories.marks.iter().any(|m| m.event == event);
    // Whose home was broken into knows that much, and not who it was.
    let hidden = matches!(e.what, What::Burgled) && e.who != person;
    if remembers && (e.who == person || e.other == Some(person)) && !hidden {
        return Answer::Part;
    }
    Answer::Nothing
}

/// Whom somebody would send you to: one they know who lives, works or often is
/// at the place. It may lead nowhere, because nobody knows what others know.
pub fn lead(world: &World, person: Id, place: PlaceId) -> Option<Id> {
    let often = |id: Id| {
        let p = world.who(id);
        let works = p.job.is_some_and(|j| world.jobs[j as usize].place == place);
        let goes = p.habits.list.iter().filter(|h| h.place == place);
        let goes = goes.map(|h| {
            let times = f32::from(h.times);
            h.worth * times / (times + 3.0)
        });
        let goes = goes.fold(0.0, f32::max);
        goes.max(if works || p.home == Some(place) {
            1.0
        } else {
            0.0
        })
    };
    let ties = world.who(person).ties.iter();
    ties.filter(|t| t.known > 0.25 && world.beings[t.who as usize].alive)
        .map(|t| (t.who, often(t.who)))
        .filter(|&(_, o)| o > 0.0)
        .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
        .map(|l| l.0)
}

/// The answer in words.
pub fn tell(world: &World, answer: Answer, event: EventId) -> String {
    match answer {
        Answer::Nothing => "No idea. I must have missed that.".into(),
        Answer::Denies => "Why are you asking me? I was not even here.".into(),
        Answer::Part => format!("I was there. {}.", world.say(event)),
        Answer::Saw { about } => {
            format!("It was {}. I saw it myself.", world.name(about))
        }
        Answer::Heard { about, by } => format!(
            "{} says it was {}. I was not there.",
            world.name(by),
            world.name(about)
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn town(seed: u64) -> World {
        let mut w = World::small(seed);
        // Forgets the small things, so events no longer lie at their number.
        w.rules.keeps = Some(7);
        w.advance(60 * DAY);
        assert!(w.book.events.known() + 1 < w.book.events.len());
        w
    }

    #[test]
    fn signs_come_from_real_events_and_go_away() {
        let mut w = town(4);
        let before = all(&w);
        assert!(!before.is_empty());
        for c in &before {
            let e = w.book.events[c.event as usize];
            assert_eq!(e.place, Some(c.place));
            assert_eq!(Sign::of(e.what).map(|s| s.0), Some(c.sign));
            assert!(c.fresh > 0.0 && c.fresh <= 1.0);
        }
        w.advance(Sign::LONGEST + DAY);
        let after = all(&w);
        assert!(
            before
                .iter()
                .all(|c| after.iter().all(|a| a.event != c.event))
        );
    }

    #[test]
    fn a_shop_that_opens_again_takes_its_sign_down() {
        let mut w = World::small(4);
        let shop = w.firms[0].place;
        let shut = w.note(What::ShopShut, 0, None, Some(shop), 0, 0);
        assert!(at(&w, shop).iter().any(|c| c.event == shut));
        w.note(What::Reopened, 0, None, Some(shop), 0, 0);
        assert!(at(&w, shop).iter().all(|c| c.event != shut));
    }

    #[test]
    fn whoever_did_it_says_nothing_to_a_stranger() {
        let w = town(4);
        let theft = (1..w.book.events.len() as EventId).rev().find(|&i| {
            let e = w.book.events[i as usize];
            e.what == What::Stole && w.beings[e.who as usize].alive
        });
        let theft = theft.expect("somebody stole");
        let thief = w.book.events[theft as usize].who;
        assert_eq!(ask(&w, thief, None, theft), Answer::Denies);
    }
}
