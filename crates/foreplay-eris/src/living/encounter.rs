//! What people in the street do about the player.
//!
//! The player can greet, insult, calm or threaten anybody, show a gun, hold up a shop, take a
//! car, or simply walk behind somebody for too long. Nobody has a line for it that was picked
//! for them. What they do comes from the same nature, memories, gossip and worries that decide
//! the rest of their day, and it goes on into that day: a clerk who was held up may quit, whoever
//! ran home is late for work, and a town talks.
//!
//! **The police know what somebody told them, and nothing else** ([`Sought`]): a face, clothes, a
//! car, and where that was. They look there, then round about. An officer who comes past knows
//! the player only by what was described, so another jacket and a covered face help. A witness who
//! sees the player change tells them that too. Being told to stop is a chance to stand still or
//! to run; whoever runs is looked for where they went.
//!
//! A game shows what [`World::take_reactions`] gives out: who does what, why, and [`Reaction::says`],
//! in words for a voice. For a player who walks by themselves, [`World::trails`] says how close
//! they are behind somebody, and [`World::wears`] how they look.

use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::rng::Rng;
use crate::living::story::{EventId, What};
use crate::living::world::{Purse, World};
use crate::living::wounds::{Blow, How};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// How the player looks to somebody who does not know them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Guise {
    /// The face is covered.
    pub mask: bool,
    /// Any number that stands for what they wear. Another outfit is another number.
    pub clothes: u16,
    /// A gun in the hand, for all to see.
    pub gun: bool,
    /// They are in, or just got out of, the car of this person.
    pub car: Option<Id>,
}

/// What the police have been told about the player.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Sought {
    pub face: bool,
    pub clothes: Option<u16>,
    pub car: Option<Id>,
    /// Where somebody last saw them, and when.
    pub place: PlaceId,
    pub seen: Time,
    /// How many different things were reported, and how bad they are together, in days of jail.
    pub crimes: u32,
    pub days: f32,
}

impl Sought {
    /// How hard they look, from 0 to 6.
    pub fn stars(&self) -> u8 {
        match self.days {
            d if d <= 0.0 => 0,
            d if d < 3.0 => 1,
            d if d < 8.0 => 2,
            d if d < 16.0 => 3,
            d if d < 30.0 => 4,
            d if d < 60.0 => 5,
            _ => 6,
        }
    }
}

/// What the player did that somebody reacts to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Cue {
    Greeted,
    Insulted,
    Calmed,
    Threatened,
    GunOut,
    HeldUp,
    CarTaken,
    Followed,
    /// The police have found them.
    Found,
    /// Hit or shot by the player.
    Struck,
}

/// What somebody does about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Does {
    Greets,
    /// Has no time, or does not want to.
    Brushes,
    /// Swears back.
    Swears,
    Laughs,
    /// Tells the player to stop it, or else.
    Warns,
    /// Lets it go.
    Settles,
    Freezes,
    /// Hands it over.
    Complies,
    /// Hands it over and has already pressed the button.
    Alarms,
    Refuses,
    Flees,
    /// Walks to the police station and tells them.
    TellsPolice,
    /// With the fists.
    Fights,
    Shoots,
    /// An officer tells the player to stop.
    Stops,
    /// An officer looked at the player and saw nobody they are looking for.
    PassesBy,
}

/// Somebody did something about the player.
#[derive(Clone, Debug, PartialEq)]
pub struct Reaction {
    pub who: Id,
    pub cue: Cue,
    pub does: Does,
    /// What they say, for a voice. Empty when they say nothing.
    pub says: String,
    pub place: PlaceId,
    pub when: Time,
    /// What it follows from, in the chronicle. 0 when it is only their mood.
    pub because: EventId,
}

/// The street's side of the player. It is folded away with the world, but for what nobody has
/// fetched yet.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Encounters {
    pub guise: Guise,
    pub sought: Option<Sought>,
    /// The officer who has told the player to stop.
    pub(crate) stopped: Option<Id>,
    /// The game shows these people and the player with bodies. Then blows, shots and arrests are
    /// its own: the first two are only told ([`Does::Fights`], [`Does::Shoots`]).
    pub(crate) staged: bool,
    /// Since the gun came out: that event, and whether anybody has told the police.
    drawn: Option<(EventId, bool)>,
    /// How cross the player has made somebody, and when.
    riled: BTreeMap<Id, (f32, Time)>,
    /// How sure somebody is that they are being followed, and when they last thought so.
    trail: BTreeMap<Id, (f32, Time)>,
    /// Who was there when the player was last somewhere.
    company: Vec<Id>,
    /// How often somebody has already done something about being followed, and when last.
    minded: BTreeMap<Id, (u8, Time)>,
    #[serde(skip)]
    out: Vec<Reaction>,
}

/// Reactions kept for a game that does not fetch them.
const KEPT: usize = 64;
/// How sure somebody has to be before they do something about being followed.
const SURE: f32 = 2.0;
/// Crossness is gone after about this long.
const COOLS: Time = 40 * MINUTE;
/// Time to put the hands up.
const STOP: Time = 2 * MINUTE;

impl World {
    /// How the player looks now. Whoever sees them change can tell the police.
    pub fn wears(&mut self, guise: Guise) {
        let was = self.encounters.guise;
        self.encounters.guise = guise;
        let (Some(id), Some(s)) = (self.player, self.encounters.sought) else {
            return;
        };
        let here = self.beings[id as usize].at;
        if was.clothes == guise.clothes || s.clothes != Some(was.clothes) {
            return;
        }
        // GUESS: only somebody honest goes to the trouble, and only somebody who saw what it
        // was about, or has heard of it.
        let told = self.witnesses(here, id, id).into_iter().find(|&o| {
            let p = self.who(o);
            (here == s.place || self.knows_of(o, id).is_some())
                && p.nature.honest > 0.55
                && p.likes(id) < 0.3
        });
        if told.is_some()
            && let Some(s) = &mut self.encounters.sought
        {
            s.clothes = Some(guise.clothes);
            (s.place, s.seen) = (here, self.now);
        }
    }

    pub fn guise(&self) -> Guise {
        self.encounters.guise
    }

    /// What the police know of the player, while they are looking.
    pub fn sought(&self) -> Option<&Sought> {
        self.encounters.sought.as_ref()
    }

    /// The officer who wants the player to stand still. Going anywhere now is running away.
    pub fn told_to_stop(&self) -> Option<Id> {
        self.encounters.stopped
    }

    /// What people did about the player since this was last asked.
    pub fn take_reactions(&mut self) -> Vec<Reaction> {
        std::mem::take(&mut self.encounters.out)
    }

    /// Whoever sees this face knows it is the player: not under a mask.
    pub(crate) fn hidden(&self, id: Id) -> bool {
        self.encounters.guise.mask && self.player == Some(id)
    }

    /// Carries a gun. The same people always do, and the police.
    pub fn armed(&self, id: Id) -> bool {
        let p = self.who(id);
        if p.job
            .is_some_and(|j| self.jobs[j as usize].trade == Trade::Officer)
        {
            return true;
        }
        // GUESS: about one adult in four, more of the bold and of those who have been inside.
        let one = Rng::new(self.seed ^ u64::from(id).wrapping_mul(0x517c_c1b7_2722_0295)).unit();
        one < 0.08 + 0.3 * p.nature.bold + 0.12 * p.record.min(2) as f32
    }

    /// What `id` knows the player for: the worst they saw or were told, if it is bad.
    fn knows_of(&self, id: Id, player: Id) -> Option<(EventId, bool)> {
        if self.hidden(player) {
            return None;
        }
        let p = self.who(id);
        let heard = p
            .hearsay
            .list
            .iter()
            .filter(|w| w.about == player && w.worth < -0.3)
            .min_by(|a, b| a.worth.total_cmp(&b.worth))
            .map(|w| (w.event, w.source == crate::inner::Source::Saw));
        // What somebody did to oneself is not hearsay.
        let own = p.tie(player).filter(|t| t.like < -0.2 && t.because != 0);
        own.map(|t| (t.because, true)).or(heard)
    }

    fn react(&mut self, who: Id, cue: Cue, does: Does, because: EventId) {
        let says = self.words(who, cue, does, because);
        let out = &mut self.encounters.out;
        if out.len() >= KEPT {
            out.remove(0);
        }
        out.push(Reaction {
            who,
            cue,
            does,
            says,
            place: self.beings[who as usize].at,
            when: self.now,
            because,
        });
    }

    /// Still cross with the player about something just now.
    pub fn is_cross(&self, id: Id) -> bool {
        self.riled(id) > 0.2
    }

    fn riled(&self, id: Id) -> f32 {
        self.encounters.riled.get(&id).map_or(0.0, |&(much, at)| {
            much * (1.0 - (self.now - at) as f32 / COOLS as f32).max(0.0)
        })
    }

    fn rile(&mut self, id: Id, by: f32) -> f32 {
        let now = (self.riled(id) + by).clamp(0.0, 2.0);
        self.encounters.riled.insert(id, (now, self.now));
        now
    }

    /// Courage of the moment, about 0 to 1.5.
    fn nerve(&mut self, id: Id) -> f32 {
        let b = &self.beings[id as usize];
        let health = b.health;
        let p = self.who(id);
        let n = p.nature;
        0.8 * n.bold
            + 0.35 * n.hot
            + 0.3 * p.drunk
            + 0.2 * p.strain.0
            + 0.2 * (health - 1.0)
            + self.rng.range(-0.15, 0.15)
    }

    fn runs(&mut self, id: Id, to: Option<PlaceId>) {
        let b = &self.beings[id as usize];
        let (at, town) = (b.at, b.town);
        let safe = to.or(self.who(id).home).filter(|&p| p != at).or_else(|| {
            [
                PlaceKind::Diner,
                PlaceKind::Grocery,
                PlaceKind::Chapel,
                PlaceKind::Bar,
            ]
            .into_iter()
            .filter_map(|k| self.nearest(at, town, k))
            .find(|&p| p != at)
        });
        if let Some(place) = safe {
            self.interrupt(
                id,
                Plan {
                    act: Act::Idle,
                    place,
                    lasts: 40 * MINUTE,
                    why: vec![Why::Afraid],
                },
            );
        }
    }

    // ---- words and threats ----

    /// Awake, here, and not on the way somewhere.
    pub fn may_be_spoken_to(&self, o: Id) -> bool {
        self.may_speak_to(o)
    }

    pub(crate) fn may_speak_to(&self, o: Id) -> bool {
        let b = &self.beings[o as usize];
        b.alive && b.trip.is_none() && !matches!(b.act, Act::Sleep | Act::Heal | Act::Jail)
    }

    /// A game with bodies: the player has hit `o`. They are hurt by it, know who it was, and
    /// decide what now. That event, for whoever saw it ([`World::witness_harm`]).
    pub fn player_strikes(&mut self, o: Id, blow: Blow) -> Option<EventId> {
        let id = self.player.filter(|&id| id != o && self.is_person(o))?;
        if !self.beings[o as usize].alive {
            return None;
        }
        self.own_dice(u64::from(o) ^ 0x57);
        self.feel(o);
        let here = self.beings[o as usize].at;
        // One fight is one event, however many blows it takes.
        let again = self.riled(o) > 0.9;
        let e = match self.beings[o as usize].threads.body {
            last if again && last != 0 => last,
            _ => self.note(What::Fought, id, Some(o), Some(here), 0, 0),
        };
        self.struck(o, blow, Some(id), e);
        if !self.beings[o as usize].alive {
            return Some(e);
        }
        self.rile(o, 1.0);
        let now = self.now;
        self.warm(o, id, -0.4, e);
        let t = self.who_mut(o).tie_mut(id);
        (t.foes, t.fought, t.sore) = (true, now, e);
        let shot = blow.how == How::Shot;
        let bare = blow.how == How::Fist;
        let fear = match blow.how {
            How::Shot => 0.35,
            How::Fist => 0.0,
            _ => 0.2,
        };
        let nerve = self.nerve(o) - fear;
        let does = if !self.can_stand(o) {
            Does::Freezes
        } else if self.armed(o) && nerve > if bare { 0.85 } else { 0.35 } {
            Does::Shoots
        } else if !shot && nerve > 0.5 {
            Does::Fights
        } else {
            Does::Flees
        };
        self.react(o, Cue::Struck, does, e);
        let (days, fine) = match blow.how {
            How::Shot => (30.0, 80_000),
            How::Fist => (3.0, 20_000),
            _ => (15.0, 50_000),
        };
        match does {
            // They tell it wherever they are taken.
            Does::Freezes => self.report(o, e, here, id, true, days, fine),
            Does::Fights => {}
            _ if again => {}
            _ => self.does_it(id, o, does, e, days, fine),
        }
        Some(e)
    }

    /// The player says hello to `o`, face to face in the game.
    pub fn player_greets(&mut self, o: Id) {
        if let Some(id) = self.player.filter(|&id| id != o && self.is_person(o)) {
            self.greets(id, o);
        }
    }

    /// The player threatens `o`, face to face in the game: with the gun, if it is out.
    pub fn player_threatens(&mut self, o: Id) {
        if let Some(id) = self.player.filter(|&id| id != o && self.is_person(o)) {
            self.threatens(id, o);
        }
    }

    pub(crate) fn greets(&mut self, id: Id, o: Id) {
        self.own_dice(u64::from(o) ^ 0x6e);
        let known = self.knows_of(o, id);
        let like = if self.hidden(id) {
            0.0
        } else {
            self.who(o).likes(id)
        };
        let g = self.encounters.guise;
        let n = self.who(o).nature;
        let at_home = self.stranger_at_home(id, o);
        let does = if at_home {
            match self.nerve(o) {
                x if x > 0.45 => Does::Warns,
                _ if n.honest > 0.5 => Does::TellsPolice,
                _ => Does::Flees,
            }
        } else if g.gun || g.mask {
            if self.nerve(o) > 0.6 {
                Does::Warns
            } else {
                Does::Flees
            }
        } else if known.is_some() && like < 0.15 {
            let nerve = self.nerve(o);
            if nerve > 0.75 {
                Does::Swears
            } else if nerve > 0.4 {
                Does::Warns
            } else {
                Does::Flees
            }
        } else if self.riled(o) > 0.5 {
            Does::Swears
        } else if like > 0.05 || n.social + 0.5 * n.kind + self.mood_of(o) * 0.4 > 0.62 {
            Does::Greets
        } else {
            Does::Brushes
        };
        self.react(o, Cue::Greeted, does, known.map_or(0, |k| k.0));
        match does {
            Does::Greets => {
                let why = self.beings[o as usize].threads.love;
                self.warm(o, id, 0.02, why);
            }
            Does::Flees => self.runs(o, None),
            Does::TellsPolice => {
                let here = self.beings[o as usize].at;
                self.describes(here, 0.0);
                self.goes_to_police(o);
            }
            _ => {}
        }
    }

    /// The player stands in somebody's home, and is nobody they know.
    pub(crate) fn stranger_at_home(&self, id: Id, o: Id) -> bool {
        let p = self.who(o);
        // Where there are bodies, one meets them out of doors: at their door, at most.
        !self.encounters.staged
            && p.home == Some(self.beings[o as usize].at)
            && self.who(id).home != p.home
            && (self.hidden(id) || p.tie(id).is_none_or(|t| t.known < 0.25 && t.like < 0.2))
    }

    fn mood_of(&self, id: Id) -> f32 {
        self.who(id).memories.mood(f64::from(self.now))
    }

    pub(crate) fn insults(&mut self, id: Id, o: Id) {
        self.own_dice(u64::from(o) ^ 0x15);
        let n = self.who(o).nature;
        let friend = !self.hidden(id) && self.who(o).likes(id) > 0.4;
        let cross = self.rile(o, 0.3 + 0.4 * n.hot + 0.2 * self.who(o).strain.0);
        let nerve = self.nerve(o) - if self.encounters.guise.gun { 0.5 } else { 0.0 };
        let does = if friend && cross < 0.7 {
            Does::Laughs
        } else if cross > 0.9 && nerve > 0.75 {
            Does::Fights
        } else if nerve > 0.55 {
            Does::Swears
        } else if nerve > 0.32 {
            Does::Warns
        } else {
            Does::Flees
        };
        let here = self.beings[o as usize].at;
        let e = self.note(What::Insulted, id, Some(o), Some(here), 0, 0);
        self.react(o, Cue::Insulted, does, e);
        if does != Does::Laughs {
            self.warm(o, id, -0.12, e);
        }
        match does {
            Does::Fights => self.comes_to_blows(o, id, here, e),
            Does::Flees => self.runs(o, None),
            _ => {}
        }
    }

    /// Hands up, a quiet voice. It works better on the kind, and never twice as well.
    pub(crate) fn calms(&mut self, id: Id, o: Id) {
        self.own_dice(u64::from(o) ^ 0xca);
        let n = self.who(o).nature;
        let gun = self.encounters.guise.gun;
        let was = self.riled(o);
        let by = if gun {
            0.0
        } else {
            0.25 + 0.45 * n.kind + 0.2 * self.rng.unit()
        };
        let left = self.rile(o, -by);
        let does = if left < 0.45 {
            Does::Settles
        } else if n.hot > 0.6 {
            Does::Swears
        } else {
            Does::Warns
        };
        let because = self.who(o).tie(id).map_or(0, |t| t.because);
        self.react(o, Cue::Calmed, does, because);
        if does == Does::Settles && was > 0.0 && !self.hidden(id) {
            self.warm(o, id, 0.06, because);
        }
    }

    pub(crate) fn threatens(&mut self, id: Id, o: Id) {
        self.own_dice(u64::from(o) ^ 0x7e);
        let here = self.beings[o as usize].at;
        let gun = self.encounters.guise.gun;
        let nerve = self.nerve(o) - if gun { 0.45 } else { 0.0 };
        self.rile(o, 0.5);
        let e = self.note(What::Threatened, id, Some(o), Some(here), 0, 0);
        let does = if self.armed(o) && nerve > if gun { 0.35 } else { 0.95 } {
            Does::Shoots
        } else if nerve > 0.8 {
            Does::Fights
        } else if nerve > 0.6 {
            Does::Warns
        } else if self.who(o).nature.honest > 0.55 && nerve > 0.3 {
            Does::TellsPolice
        } else {
            Does::Flees
        };
        self.react(o, Cue::Threatened, does, e);
        self.does_it(id, o, does, e, 2.0, 20_000);
    }

    /// What is the same whatever it was about.
    fn does_it(&mut self, id: Id, o: Id, does: Does, e: EventId, days: f32, fine: i64) {
        let here = self.beings[o as usize].at;
        match does {
            Does::Shoots if self.encounters.staged => self.report(o, e, here, id, true, days, fine),
            Does::Fights => self.comes_to_blows(o, id, here, e),
            Does::Shoots => {
                // Most shots in a hurry miss. GUESS: one in three hits, worse in the dark.
                if self.rng.chance(0.35 * (1.0 - 0.4 * dark(self.now))) {
                    let hard = self.rng.range(0.15, 0.5);
                    self.struck(id, Blow::new(How::Shot, hard), Some(o), e);
                }
                self.report(o, e, here, id, true, days, fine);
            }
            Does::Flees => {
                // Tells the police once they are safe, if they are the kind who does.
                if self.who(o).nature.honest > 0.5 {
                    self.report(o, e, here, id, true, days, fine);
                }
                self.runs(o, None);
            }
            Does::TellsPolice => {
                self.report(o, e, here, id, true, days, fine);
                self.goes_to_police(o);
            }
            Does::Alarms => self.report(o, e, here, id, true, days, fine),
            _ => {}
        }
    }

    fn comes_to_blows(&mut self, o: Id, id: Id, here: PlaceId, e: EventId) {
        if !self.encounters.staged {
            self.fight(o, id, here, e);
        }
    }

    fn goes_to_police(&mut self, id: Id) {
        let b = &self.beings[id as usize];
        if let Some(station) = self.nearest(b.at, b.town, PlaceKind::Police) {
            self.runs(id, Some(station));
        }
    }

    // ---- a gun in the hand ----

    pub(crate) fn shows_gun(&mut self, id: Id, out: bool) {
        let was = std::mem::replace(&mut self.encounters.guise.gun, out);
        if !out || was {
            self.encounters.drawn = self.encounters.drawn.filter(|_| out);
            return;
        }
        let here = self.beings[id as usize].at;
        let around = self.witnesses(here, id, id);
        self.gun_before(id, here, &around);
    }

    /// The game moves the bodies of these people and of the player. From now on blows, shots and
    /// arrests between them are its own to show: Eris tells who wants to hit or shoot
    /// ([`Does::Fights`], [`Does::Shoots`]) and leaves the rest to it.
    pub fn stages_player(&mut self) {
        self.encounters.staged = true;
        // Whoever was after them has no body any more.
        self.encounters.stopped = None;
    }

    /// An officer on patrol or on a case, or on the way there.
    pub fn on_duty(&self, o: Id) -> bool {
        let b = &self.beings[o as usize];
        let act = b.trip.as_ref().map_or(b.act, |t| t.plan.act);
        b.alive && self.is_person(o) && matches!(act, Act::Patrol | Act::Answer(_))
    }

    /// Would officer `o`, with the player in view, take them for the one they are looking for?
    pub fn would_arrest(&self, o: Id) -> bool {
        self.player != Some(o) && self.on_duty(o) && self.matches_description()
    }

    /// Officer `o` has the player in view and knows them: tells them to stop, the first who does.
    /// For a game with bodies, which then says [`World::officer_catches`] or
    /// [`World::player_got_away`]. False when they are nobody the police look for.
    pub fn officer_sees(&mut self, o: Id) -> bool {
        let Some(id) = self.player.filter(|_| self.would_arrest(o)) else {
            return false;
        };
        let here = self.beings[o as usize].at;
        if let Some(s) = &mut self.encounters.sought {
            (s.place, s.seen) = (here, self.now);
        }
        if self.encounters.stopped.is_none() {
            self.encounters.stopped = Some(o);
            let e = self.beings[id as usize].threads.law;
            self.react(o, Cue::Found, Does::Stops, e);
        }
        true
    }

    /// Officer `o` has the player by the arm. True when that is an arrest: nobody looks for them
    /// any more, and it is on their record. How long they are gone is for the game to say.
    pub fn officer_catches(&mut self, o: Id) -> bool {
        let Some(id) = self.player.filter(|_| self.encounters.sought.is_some()) else {
            return false;
        };
        self.encounters.stopped = None;
        let here = self.beings[o as usize].at;
        self.takes_in(id, o, here);
        true
    }

    /// No officer sees the player any more who was after them.
    pub fn player_got_away(&mut self) {
        let (Some(id), Some(o)) = (self.player, self.encounters.stopped) else {
            return;
        };
        self.runs_from_police(id, self.beings[o as usize].at);
    }

    /// The police have reason to look for the player, for something worth so many `days`. For a
    /// game whose own story had them do it.
    pub fn sought_for(&mut self, days: f32) {
        if let Some(id) = self.player {
            self.worked_out(self.beings[id as usize].at, days);
        }
    }

    /// The gun is in the player's hand, and `o` has just seen it. For a game with bodies, which
    /// knows who looks that way; without them [`Do::Gun`] tells whoever is there.
    pub fn sees_gun(&mut self, o: Id) {
        let Some(id) = self.player else { return };
        if !self.is_person(o) || o == id {
            return;
        }
        self.encounters.guise.gun = true;
        let here = self.beings[o as usize].at;
        self.gun_before(id, here, &[o]);
    }

    /// Nobody sees a gun on the player any more.
    pub fn puts_gun_away(&mut self) {
        self.encounters.guise.gun = false;
        self.encounters.drawn = None;
    }

    fn gun_before(&mut self, id: Id, here: PlaceId, around: &[Id]) {
        if around.is_empty() {
            return;
        }
        let (e, mut told) = match self.encounters.drawn {
            Some(d) => d,
            None => (self.note(What::DrewGun, id, None, Some(here), 0, 0), false),
        };
        self.own_dice(u64::from(here) ^ (u64::from(around[0]) << 20) ^ 0x60);
        // Whoever stands behind the till cannot get past the gun.
        let till = self.at_the_till(id, here);
        for (k, &o) in around.iter().take(12).enumerate() {
            let nerve = self.nerve(o);
            let honest = self.who(o).nature.honest;
            let officer = matches!(self.beings[o as usize].act, Act::Patrol | Act::Answer(_));
            let does = if officer {
                Does::Stops
            } else if till == Some(o) {
                Does::Freezes
            } else if self.armed(o) && nerve > 0.85 {
                Does::Warns
            } else if nerve < 0.42 {
                Does::Flees
            } else if honest > 0.5 && !told {
                Does::TellsPolice
            } else if k > 0 && nerve < 0.55 {
                Does::Flees
            } else {
                Does::Freezes
            };
            self.react(o, Cue::GunOut, does, e);
            match does {
                Does::Flees => self.runs(o, None),
                Does::TellsPolice => {
                    told = true;
                    self.report(o, e, here, id, true, 1.0, 15_000);
                    self.goes_to_police(o);
                }
                Does::Stops => {
                    self.report(o, e, here, id, true, 1.0, 15_000);
                    self.encounters.stopped = Some(o);
                    self.start(o, Act::Patrol, STOP);
                }
                _ => {}
            }
        }
        self.encounters.drawn = Some((e, told));
    }

    // ---- the till ----

    /// Whoever could be made to open the till here.
    pub(crate) fn at_the_till(&self, id: Id, here: PlaceId) -> Option<Id> {
        let firm = self.firm(here).filter(|f| !f.public)?;
        (firm.shut_until <= self.now)
            .then(|| self.staff(here))
            .flatten()
            .filter(|&o| o != id)
    }

    pub(crate) fn holds_up(&mut self, id: Id, here: PlaceId) {
        let Some(clerk) = self.at_the_till(id, here) else {
            return;
        };
        let f = self.firm_at(here);
        self.own_dice(u64::from(clerk) ^ 0x57);
        let own_shop = self.firms[f].boss == Some(clerk);
        let gun = self.encounters.guise.gun;
        let p = self.who(clerk);
        let (honest, diligent) = (p.nature.honest, p.nature.diligent);
        let sick_of_it = p.poor() > 0.5 || diligent < 0.4;
        let others = self.witnesses(here, id, clerk).len() as f32;
        let nerve = self.nerve(clerk) + if own_shop { 0.15 } else { 0.0 } + 0.03 * others.min(5.0)
            - if gun { 0.35 } else { 0.0 };
        let does = if self.armed(clerk) && nerve > if gun { 0.4 } else { 0.75 } {
            Does::Shoots
        } else if nerve > 0.75 {
            Does::Fights
        } else if nerve > 0.55 && !gun {
            Does::Refuses
        } else if honest > 0.45 && nerve > 0.18 && (own_shop || !sick_of_it) {
            Does::Alarms
        } else if nerve < 0.05 {
            Does::Flees
        } else {
            Does::Complies
        };
        let gives = matches!(does, Does::Complies | Does::Alarms | Does::Flees);
        let want = 15_000 + (self.rng.unit() * 45_000.0) as i64;
        let got = if gives {
            self.pay(Purse::Firm(f as u32), Purse::Person(id), want)
        } else {
            0
        };
        let why = self.beings[id as usize].threads.money;
        let e = self.note(What::HeldUp, id, Some(clerk), Some(here), why, got);
        self.beings[id as usize].threads.law = e;
        self.react(clerk, Cue::HeldUp, does, e);
        self.warm(clerk, id, -0.6, e);
        self.does_it(id, clerk, does, e, 9.0, 60_000);
        // Whoever gave it away freely says so later, and remembers less.
        if matches!(does, Does::Complies | Does::Fights) && honest > 0.3 {
            self.report(clerk, e, here, id, true, 9.0, 60_000);
        }
        if does != Does::Refuses {
            // As after any other robbery: closed while the police look round.
            self.firms[f].shut_until = self.now + 10 * HOUR;
        }
        // GUESS: one clerk in five has had enough, more of the timid.
        let enough = 0.1 + 0.35 * (0.6 - self.who(clerk).nature.bold).max(0.0);
        if !own_shop && self.beings[clerk as usize].alive && self.rng.chance(enough) {
            self.lose_job(clerk, What::Quit, e, 0);
        }
    }

    /// Whoever serves here knows the player for a robber, and will not.
    pub(crate) fn will_not_serve(&self, id: Id, here: PlaceId) -> Option<(Id, EventId)> {
        if self.hidden(id) {
            return None;
        }
        let clerk = self.staff(here).filter(|&o| o != id)?;
        let t = self.who(clerk).tie(id).filter(|t| t.like < -0.25)?;
        let e = self.book.events[t.because as usize];
        (matches!(
            e.what,
            What::HeldUp | What::Mugged | What::Stole | What::Threatened
        ) && e.who == id)
            .then_some((clerk, t.because))
    }

    // ---- cars ----

    /// Whose car stands here to be taken.
    pub(crate) fn cars_here(&self, id: Id, here: PlaceId) -> Vec<Id> {
        let mut cars: Vec<Id> = self
            .people
            .iter()
            .copied()
            .filter(|&o| o != id && self.beings[o as usize].alive)
            .filter(|&o| self.who(o).car == Some(here) && !self.who(o).car_broken)
            .collect();
        // Those whose owner is beside it first.
        cars.sort_by_key(|&o| {
            let b = &self.beings[o as usize];
            b.at != here || b.trip.is_some()
        });
        cars
    }

    pub(crate) fn takes_car(&mut self, id: Id, owner: Id) {
        let here = self.beings[id as usize].at;
        self.own_dice(u64::from(owner) ^ 0xca2);
        let there = self.beings[owner as usize].at == here && self.may_speak_to(owner);
        let gun = self.encounters.guise.gun;
        let does = if !there {
            Does::Complies
        } else {
            let nerve = self.nerve(owner) - if gun { 0.4 } else { 0.0 };
            if self.armed(owner) && nerve > 0.6 {
                Does::Shoots
            } else if nerve > 0.62 {
                Does::Fights
            } else if self.who(owner).nature.honest > 0.5 {
                Does::TellsPolice
            } else {
                Does::Flees
            }
        };
        let why = self.beings[id as usize].threads.money;
        let e = self.note(
            What::TookCar,
            id,
            Some(owner),
            Some(here),
            why,
            i64::from(there),
        );
        self.beings[id as usize].threads.law = e;
        self.beings[owner as usize].threads.money = e;
        self.who_mut(owner).car = None;
        let p = self.who_mut(id);
        (p.car, p.car_broken) = (Some(here), false);
        // Everybody knows their own car.
        self.encounters.guise.car = Some(owner);
        if there {
            self.react(owner, Cue::CarTaken, does, e);
            self.warm(owner, id, -0.6, e);
            self.does_it(id, owner, does, e, 6.0, 40_000);
            if does == Does::Fights {
                self.report(owner, e, here, id, true, 6.0, 40_000);
            }
        } else {
            // Finds the empty space later, and can only say what is gone.
            self.report(owner, e, here, id, false, 6.0, 40_000);
        }
    }

    // ---- somebody behind them ----

    /// The player is `metres` behind `who`, or beside them, for `seconds` of play. Call it as
    /// often as you like while they walk by themselves.
    pub fn trails(&mut self, who: Id, metres: f32, seconds: f32) {
        // GUESS: sure after half a minute at ten paces; from 30 m on nobody minds.
        let near = ((30.0 - metres) / 24.0).clamp(0.0, 1.0);
        if near > 0.0 {
            self.suspects(who, near * seconds / 15.0);
        }
    }

    /// The player has come in where these people are. Whoever they were with a moment ago,
    /// somewhere else, begins to wonder.
    pub(crate) fn turns_up_again(&mut self, id: Id, here: PlaceId) {
        let now_here = self.witnesses(here, id, id);
        let before = std::mem::replace(&mut self.encounters.company, now_here.clone());
        for o in now_here {
            if before.contains(&o) {
                self.suspects(o, 1.0);
            }
        }
    }

    fn suspects(&mut self, o: Id, more: f32) {
        let Some(id) = self.player else { return };
        if !self.is_person(o) || !self.may_speak_to(o) && self.beings[o as usize].trip.is_none() {
            return;
        }
        if self.along.is_some_and(|a| a.0 == o) || self.partner(o) == Some(id) {
            return;
        }
        let now = self.now;
        let t = self.encounters.trail.entry(o).or_insert((0.0, now));
        // Half a day without it, and it was nothing.
        if t.1 + 12 * HOUR < now {
            t.0 = 0.0;
        }
        let was = t.0;
        *t = (was + more, now);
        if was < SURE && was + more >= SURE {
            self.minds_being_followed(id, o);
            // Again if it goes on, but nobody makes the same scene every few minutes.
            let times = self.times_minded(o).saturating_add(1);
            self.encounters.minded.insert(o, (times, now));
            let calm = SURE - f32::from(times.min(5));
            self.encounters.trail.insert(o, (calm, now));
        }
    }

    fn times_minded(&self, o: Id) -> u8 {
        let m = self.encounters.minded.get(&o);
        m.filter(|m| m.1 + 2 * DAY > self.now).map_or(0, |m| m.0)
    }

    fn minds_being_followed(&mut self, id: Id, o: Id) {
        self.own_dice(u64::from(o) ^ 0xf0);
        let friend = !self.hidden(id) && self.who(o).likes(id) > 0.3;
        if friend {
            self.react(o, Cue::Followed, Does::Greets, 0);
            return;
        }
        let known = self.knows_of(o, id);
        let cross = self.rile(o, 0.45);
        let threat = f32::from(u8::from(self.encounters.guise.gun)) * 0.5
            + 0.15 * dark(self.now)
            + if known.is_some() { 0.15 } else { 0.0 };
        let nerve = self.nerve(o) - threat;
        let honest = self.who(o).nature.honest;
        let times = self.times_minded(o);
        let does = if times >= 2 && nerve < 0.75 {
            // Has said it, has told the police. Goes home and stays there.
            Does::Flees
        } else if cross > 0.8 && nerve > 0.75 {
            Does::Fights
        } else if nerve > 0.5 {
            Does::Warns
        } else if honest > 0.42 {
            Does::TellsPolice
        } else {
            Does::Flees
        };
        let here = self.beings[o as usize].at;
        let why = known.map_or(0, |k| k.0);
        let e = self.note(What::Followed, id, Some(o), Some(here), why, 0);
        self.react(o, Cue::Followed, does, e);
        self.warm(o, id, -0.1, e);
        match does {
            Does::Fights => self.comes_to_blows(o, id, here, e),
            Does::TellsPolice => {
                if times > 0 {
                    // Told them once already. Now it is a case.
                    self.report(o, e, here, id, true, 0.5, 5_000);
                } else {
                    // No crime yet. But now they know what to look for.
                    self.describes(here, 0.0);
                }
                self.goes_to_police(o);
            }
            Does::Flees => self.runs(o, None),
            _ => {}
        }
    }

    // ---- the police ----

    /// Somebody who has heard what the player did, and knows the face or the jacket from what
    /// is told, sees them here and says so.
    pub(crate) fn somebody_tips_off(&mut self) {
        let Some(id) = self.player.filter(|_| self.matches_description()) else {
            return;
        };
        let b = &self.beings[id as usize];
        if self.encounters.staged
            || !b.alive
            || b.trip.is_some()
            || self.encounters.stopped.is_some()
        {
            return;
        }
        let here = b.at;
        self.own_dice(u64::from(id) ^ 0x71);
        // The jacket alone is something people have only read about. GUESS: one in eight honest
        // people looks twice, each hour.
        let jacket = self
            .encounters
            .sought
            .is_some_and(|s| s.clothes == Some(self.guise().clothes))
            && self.rng.chance(0.12);
        let law = self.beings[id as usize].threads.law;
        let who = self.witnesses(here, id, id).into_iter().find_map(|o| {
            let e = match self.knows_of(o, id) {
                Some((e, _)) => e,
                None if jacket && law != 0 => law,
                None => return None,
            };
            let p = self.who(o);
            // GUESS: friends keep quiet, and so do those who have been inside.
            let tells = p.nature.honest > 0.5 && p.likes(id) < 0.2 && p.record == 0;
            tells.then_some((o, e))
        });
        if let Some((o, e)) = who {
            self.report(o, e, here, id, true, 0.0, 0);
        }
    }

    /// Adds what can be said about the player as they look now.
    pub(crate) fn describes(&mut self, place: PlaceId, days: f32) {
        let g = self.encounters.guise;
        let light = 1.0 - 0.55 * dark(self.now);
        let face = !g.mask && self.rng.chance(0.35 + 0.65 * light);
        let clothes = self.rng.chance(0.5 + 0.5 * light);
        let now = self.now;
        let s = self.encounters.sought.get_or_insert_default();
        s.face |= face;
        if clothes {
            s.clothes = Some(g.clothes);
        }
        if g.car.is_some() {
            s.car = g.car;
        }
        (s.place, s.seen) = (place, now);
        if days > 0.0 {
            s.crimes += 1;
            s.days += days;
        }
    }

    /// The police have found out by themselves that it was the player.
    pub(crate) fn worked_out(&mut self, place: PlaceId, days: f32) {
        let now = self.now;
        let s = self.encounters.sought.get_or_insert_default();
        s.face = true;
        s.crimes += 1;
        s.days += days;
        if s.seen == 0 {
            (s.place, s.seen) = (place, now);
        }
    }

    /// Where the police go to look for the player: where they were last seen, then a little
    /// further out with every try.
    pub(crate) fn last_seen(&self, tries: u32) -> PlaceId {
        let Some(s) = self.encounters.sought else {
            return self.player.map_or(0, |i| self.beings[i as usize].at);
        };
        if tries < 2 {
            return s.place;
        }
        let from = &self.land.places[s.place as usize];
        let mut near: Vec<(f32, PlaceId)> = self
            .land
            .places
            .iter()
            .enumerate()
            .filter(|(_, p)| p.town == from.town && p.kind != PlaceKind::Home)
            .map(|(i, p)| (p.pos.distance_squared(from.pos), i as PlaceId))
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        near.get(tries as usize - 1).map_or(s.place, |p| p.1)
    }

    /// Does this officer see that it is the one they are looking for?
    pub fn matches_description(&self) -> bool {
        let (Some(s), g) = (self.encounters.sought, self.encounters.guise) else {
            return false;
        };
        if s.days <= 0.0 {
            return false;
        }
        (s.face && !g.mask) || s.clothes == Some(g.clothes) || s.car.is_some() && s.car == g.car
    }

    /// An officer is where the player is. True when they have something to do with them now.
    pub(crate) fn meets_player(&mut self, officer: Id) -> bool {
        let Some(id) = self.player.filter(|&p| p != officer) else {
            return false;
        };
        let here = self.beings[officer as usize].at;
        let b = &self.beings[id as usize];
        // Where the player's body is, only the game knows: arresting it is not done here.
        let there = !self.encounters.staged && b.alive && b.trip.is_none() && b.at == here;
        if self.encounters.staged && self.encounters.stopped == Some(officer) {
            // Still after them. The game says how it ends.
            self.start(officer, Act::Patrol, STOP);
            return true;
        }
        if self.encounters.stopped == Some(officer) {
            self.encounters.stopped = None;
            if there {
                self.takes_in(id, officer, here);
                return true;
            }
            return false;
        }
        if !there
            || self.encounters.sought.is_none_or(|s| s.days <= 0.0)
            || self.who(id).jailed_until > self.now
        {
            return false;
        }
        if !self.matches_description() {
            self.react(officer, Cue::Found, Does::PassesBy, 0);
            return false;
        }
        let e = self.beings[id as usize].threads.law;
        self.react(officer, Cue::Found, Does::Stops, e);
        self.encounters.stopped = Some(officer);
        if let Some(s) = &mut self.encounters.sought {
            (s.place, s.seen) = (here, self.now);
        }
        self.start(officer, Act::Patrol, STOP);
        true
    }

    /// The player went on although an officer had told them to stop.
    pub(crate) fn runs_from_police(&mut self, id: Id, to: PlaceId) {
        let Some(officer) = self.encounters.stopped.take() else {
            return;
        };
        let here = self.beings[id as usize].at;
        let why = self.beings[id as usize].threads.law;
        let e = self.note(What::Ran, id, Some(officer), Some(here), why, 0);
        self.beings[id as usize].threads.law = e;
        // The officer saw which way.
        if let Some(s) = &mut self.encounters.sought {
            (s.place, s.seen) = (to, self.now);
            s.days += 2.0;
        }
    }

    pub(crate) fn gives_up(&mut self, id: Id) {
        if let Some(officer) = self.encounters.stopped.take() {
            let here = self.beings[id as usize].at;
            // Standing still counts for something.
            if let Some(s) = &mut self.encounters.sought {
                s.days *= 0.7;
            }
            self.takes_in(id, officer, here);
        }
    }

    /// Arrested, for everything they were looked for.
    fn takes_in(&mut self, id: Id, officer: Id, here: PlaceId) {
        let Some(s) = self.encounters.sought.take() else {
            return;
        };
        let days = s.days.max(0.5);
        let mut fine = 0;
        for c in self.cases.iter_mut().filter(|c| c.who == id && c.open) {
            c.open = false;
            fine += c.fine;
        }
        let why = self.beings[id as usize].threads.law;
        let e = self.note(
            What::Arrested,
            id,
            Some(officer),
            Some(here),
            why,
            (days * 10.0) as i64,
        );
        self.beings[id as usize].threads.law = e;
        self.beings[id as usize].threads.money = e;
        self.encounters.guise.gun = false;
        self.encounters.guise.mask = false;
        let now = self.now;
        let p = self.who_mut(id);
        p.record += 1;
        p.bills += fine;
        if self.encounters.staged {
            return;
        }
        self.who_mut(id).jailed_until = now + (days * DAY as f32) as Time;
        if let Some(cell) = self.nearest(here, self.beings[id as usize].town, PlaceKind::Police) {
            self.interrupt(
                id,
                Plan {
                    act: Act::Jail,
                    place: cell,
                    lasts: ((days * DAY as f32) as Time).min(11 * HOUR),
                    why: Vec::new(),
                },
            );
        }
    }

    /// An officer has come to look for the player over case `c`, and they are not here, or
    /// nobody the officer would know.
    pub(crate) fn looks_in_vain(&mut self, officer: Id, c: usize) {
        self.cases[c].tries += 1;
        if self.cases[c].tries <= 7 {
            return;
        }
        self.cases[c].open = false;
        let (place, crime) = (self.cases[c].place, self.cases[c].crime);
        self.note(What::CaseCold, officer, None, Some(place), crime, 0);
    }

    /// The description on the wall gets old. For something bad it hangs there longer, and what
    /// somebody wore is forgotten first.
    pub(crate) fn police_forget(&mut self) {
        let now = self.now;
        let Some(s) = &mut self.encounters.sought else {
            return;
        };
        // GUESS: as many days as they would get for it, and a day at least.
        if s.seen + ((s.days.max(1.0) * DAY as f32) as Time) < now {
            self.encounters.sought = None;
        } else if s.seen + 2 * DAY < now {
            s.clothes = None;
        }
    }
}
