// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Which kind of movement a body is in, and how it gets from one to another.
//!
//! What somebody wants comes from elsewhere (Eris, or the player's hands).
//! What the body is in for comes first: who is knocked down falls and who has
//! no ground swims, whatever they want. The rest is manners: a dance ends with
//! its figure, a glass goes back on the bar, unless there is danger. No two
//! kinds are ever mixed; each keeps its own way of moving, and one hands over
//! to the next.
//!
//! ```
//! use foreplay_motion::choice::{Chooser, Move, Senses, Word};
//! let mut body = Chooser::default();
//! let music = Senses { wish: Move::Dance, ..Senses::default() };
//! assert_eq!(body.step(&music, true, 0.1), Word::Begin(Move::Dance));
//! // Hungry now, but in the middle of a figure.
//! let hungry = Senses { wish: Move::Use, ..Senses::default() };
//! assert_eq!(body.step(&hungry, false, 0.1), Word::Finish);
//! assert_eq!(body.step(&hungry, true, 0.1), Word::Begin(Move::Use));
//! ```

/// The kinds of movement, each with its own part of this crate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Move {
    /// Standing, walking, running, and catching one's balance: [`crate::reflex`].
    #[default]
    Walk,
    /// [`crate::swim`].
    Swim,
    /// A thing: [`crate::using`].
    Use,
    /// A ball game: [`crate::hoops`].
    Play,
    /// With a partner: [`crate::dance`].
    Dance,
    /// [`crate::combat`].
    Fight,
    /// Off one's feet: [`crate::runout`], ragdolls.
    Fall,
}

impl Move {
    /// How long somebody may take to end it well (`s`). GUESS.
    #[must_use]
    pub fn manners(self) -> f32 {
        match self {
            Self::Walk | Self::Swim | Self::Fall => 0.0,
            Self::Fight => 0.8,
            Self::Play => 4.0,
            Self::Use => 8.0,
            Self::Dance => 20.0,
        }
    }
}

/// What there is to go by, now.
#[derive(Clone, Copy, Debug, Default)]
pub struct Senses {
    /// What they want to do. [`Move::Walk`] when nothing else.
    pub wish: Move,
    /// No ground within reach of the feet, but water.
    pub afloat: bool,
    /// Knocked off their feet and not up again.
    pub down: bool,
    /// Something is about to hurt them: no time for manners.
    pub danger: bool,
}

impl Senses {
    /// What the body is in for, and whether that waits for nothing.
    fn due(&self) -> (Move, bool) {
        if self.down {
            (Move::Fall, true)
        } else if self.afloat {
            (Move::Swim, true)
        } else if self.danger && !matches!(self.wish, Move::Fight) {
            // Nobody finishes a drink or a dance now; they need their legs.
            (Move::Walk, true)
        } else {
            (self.wish, matches!(self.wish, Move::Fight))
        }
    }
}

/// What the movement they are in is told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    /// Go on.
    Stay,
    /// Come to an end, well.
    Finish,
    /// This one starts now, from the pose the body is in.
    Begin(Move),
}

/// One body's kind of movement.
#[derive(Clone, Copy, Debug, Default)]
pub struct Chooser {
    now: Move,
    /// How long it has been in it, and how long it has been asked to end it.
    since: f32,
    asked: f32,
}

impl Chooser {
    #[must_use]
    pub fn now(&self) -> Move {
        self.now
    }

    /// Seconds since it began.
    #[must_use]
    pub fn since(&self) -> f32 {
        self.since
    }

    /// `dt` seconds later. `over` says that the movement they are in is at an
    /// end, or can be left at any time.
    pub fn step(&mut self, senses: &Senses, over: bool, dt: f32) -> Word {
        self.since += dt;
        let (due, at_once) = senses.due();
        if due == self.now {
            self.asked = 0.0;
            return Word::Stay;
        }
        self.asked += dt;
        if at_once || over || self.asked > self.now.manners() {
            *self = Self { now: due, since: 0.0, asked: 0.0 };
            return Word::Begin(due);
        }
        Word::Finish
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Move; 7] = [Move::Walk, Move::Swim, Move::Use, Move::Play, Move::Dance, Move::Fight, Move::Fall];

    fn wants(wish: Move) -> Senses {
        Senses { wish, ..Senses::default() }
    }

    fn into(m: Move) -> Chooser {
        Chooser { now: m, since: 1.0, asked: 0.0 }
    }

    #[test]
    fn the_body_comes_before_the_wish() {
        for from in ALL {
            for wish in ALL {
                let mut c = into(from);
                c.step(&Senses { afloat: true, ..wants(wish) }, false, 0.01);
                assert_eq!(c.now(), Move::Swim, "{from:?} wants {wish:?}");
                c.step(&Senses { afloat: true, down: true, ..wants(wish) }, false, 0.01);
                assert_eq!(c.now(), Move::Fall);
            }
        }
    }

    #[test]
    fn manners_unless_there_is_danger() {
        let mut c = into(Move::Dance);
        for _ in 0..50 {
            assert_eq!(c.step(&wants(Move::Walk), false, 0.1), Word::Finish);
        }
        // Changed their mind: dance on.
        assert_eq!(c.step(&wants(Move::Dance), false, 0.1), Word::Stay);
        assert_eq!(c.step(&Senses { danger: true, ..wants(Move::Dance) }, false, 0.1), Word::Begin(Move::Walk));
        let mut c = into(Move::Use);
        assert_eq!(c.step(&wants(Move::Fight), false, 0.1), Word::Begin(Move::Fight));
    }

    /// Whatever happens, they get where they are due in the end.
    #[test]
    fn nobody_is_stuck() {
        for from in ALL {
            for wish in ALL {
                let mut c = into(from);
                (0..210).for_each(|_| {
                    c.step(&wants(wish), false, 0.1);
                });
                assert_eq!(c.now(), wish, "from {from:?}");
            }
        }
    }
}
