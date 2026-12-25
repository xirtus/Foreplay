//! How a cat hunts, once it has picked somebody: it walks up to where it could be
//! seen, creeps on while the other one looks down, waits while it looks up, and
//! rushes the last few metres. If that does not do it soon, it gives up.
//!
//! [`World`](super::World) settles by itself who gets whom, for places nobody looks
//! at. A [`Hunt`] plays such a meeting out where somebody does: a game tells it how
//! far apart the two are and what the hunted one is doing, and does what it says.
//!
//! Measured: a puma's rush is 10 m or less (Laundré and Hernández 2003, as cited by
//! Bryce, Wilmers and Williams 2017, PeerJ 5, e3701). Lynx took 45 % of their hares
//! from ambush and the others after 33 m on average, and squirrels from 2 to 3 m
//! (Squires and Ruggiero 2007, J. Wildl. Manage. 71, 310-315); hares that got away
//! were followed for 24 m (O'Donoghue and others 1998, as cited in a thesis on the
//! bobcat in deep snow). A bobcat gives up soon after a first jump that missed
//! (Marston 1942, cited there). All else is a guess, and says so.

use super::life::Species;

/// How one kind hunts another, in metres and metres a second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stalk {
    /// From here on it goes low. A guess.
    pub low: f32,
    /// How fast it creeps. A guess: the slowest that wild pumas often went was 0.4
    /// (Dunford and others 2020), and a crouched cat need not be slower than an
    /// upright one (Bishop, Pai and Schmitt 2008).
    pub creep: f32,
    /// So near it must be before it rushes.
    pub rush: f32,
    /// How far it runs after one that got away.
    pub follows: f32,
}

impl Stalk {
    /// How `hunter` goes after `prey`; none if it does not stalk.
    #[must_use]
    pub fn of(hunter: Species, prey: Species) -> Option<Self> {
        let small = prey == Species::Squirrel;
        Some(match hunter {
            // It covers more than the gap, for the other one runs too: with this
            // gap its rush stays within the 10 m.
            Species::Puma => Self {
                low: 26.0,
                creep: 0.4,
                rush: 5.5,
                follows: 10.0,
            },
            Species::Lynx => Self {
                low: 18.0,
                creep: 0.35,
                rush: if small { 2.5 } else { 4.0 },
                follows: 24.0,
            },
            Species::Bobcat => Self {
                low: 18.0,
                creep: 0.35,
                rush: if small { 2.5 } else { 4.0 },
                follows: 6.0,
            },
            _ => return None,
        })
    }
}

/// What a hunter has before its eyes.
#[derive(Clone, Copy, Debug)]
pub struct Sight {
    /// How far away the other one is.
    pub gap: f32,
    /// Whether nothing stands between them.
    pub clear: bool,
    /// Whether the other one has its head up and could see it.
    pub looks: bool,
    /// Whether it runs away.
    pub runs: bool,
}

/// What it does now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    /// Walks up, still far off.
    Near,
    /// Creeps, low on the ground.
    Creep,
    /// Not a hair moves, as low.
    Wait,
    /// All it has, and a leap at the end.
    Rush,
    /// It has given up.
    Quit,
}

/// It waits no longer than this for a head to go down, seconds. A guess.
const PATIENCE: f32 = 9.0;
/// Before it creeps on, the head must have been down for so long. A guess.
const SURE: f32 = 0.4;

/// One hunt.
#[derive(Clone, Copy, Debug)]
pub struct Hunt {
    pub stalk: Stalk,
    pub now: Move,
    /// At what distance the other one finds it out; none if it gets it.
    found: Option<f32>,
    /// Seconds it has been waiting, and since the head went down.
    waits: f32,
    down: f32,
    /// How far it has run.
    ran: f32,
}

impl Hunt {
    /// `won` as the [`World`](super::World) has it, `dice` from 0 to 1.
    #[must_use]
    pub fn new(stalk: Stalk, won: bool, dice: f32) -> Self {
        Self {
            stalk,
            now: Move::Near,
            // Just before it would have rushed, or a good deal earlier: a guess.
            found: (!won).then_some(stalk.rush * (1.1 + 1.4 * dice)),
            waits: 0.0,
            down: 0.0,
            ran: 0.0,
        }
    }

    /// Whether it gets the other one.
    #[must_use]
    pub fn wins(&self) -> bool {
        self.found.is_none()
    }

    /// Whether the other one knows by now, and runs.
    #[must_use]
    pub fn known(&self, gap: f32) -> bool {
        self.now == Move::Rush || self.found.is_some_and(|f| gap < f)
    }

    /// How far it has run after it.
    #[must_use]
    pub fn ran(&self) -> f32 {
        self.ran
    }

    /// On by `dt` seconds, in which it went `went` metres.
    pub fn step(&mut self, dt: f32, went: f32, sight: &Sight) -> Move {
        let s = &self.stalk;
        self.down = if sight.looks { 0.0 } else { self.down + dt };
        self.now = match self.now {
            Move::Quit => Move::Quit,
            Move::Rush => {
                self.ran += went;
                // One that Eris has given it does not get away.
                if self.found.is_some() && self.ran > s.follows {
                    Move::Quit
                } else {
                    Move::Rush
                }
            }
            _ if sight.runs => {
                // Something else frightened it, or it was seen. Far off it is no use.
                if self.found.is_none() {
                    Move::Near
                } else if sight.gap < 1.6 * s.rush {
                    Move::Rush
                } else {
                    Move::Quit
                }
            }
            _ if sight.gap > s.low => Move::Near,
            _ if sight.gap < s.rush && sight.clear && (!sight.looks || self.waits > PATIENCE) => {
                Move::Rush
            }
            Move::Wait if self.down < SURE && self.waits < PATIENCE => Move::Wait,
            Move::Creep | Move::Near if sight.looks && self.waits < PATIENCE => Move::Wait,
            _ => Move::Creep,
        };
        if self.now == Move::Wait {
            self.waits += dt;
        } else if !sight.looks {
            self.waits = 0.0;
        }
        self.now
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deer that feeds and looks up by turns, and the longest the puma runs.
    fn hunt(won: bool, dice: f32) -> (Hunt, Vec<(Move, bool)>, f32) {
        let stalk = Stalk::of(Species::Puma, Species::Deer).unwrap();
        let mut hunt = Hunt::new(stalk, won, dice);
        let (mut gap, mut told) = (40.0f32, Vec::new());
        for k in 0..20_000 {
            let looks = (k as f32 * 0.05).rem_euclid(12.0) > 9.0;
            let runs = hunt.known(gap);
            let sight = Sight {
                gap,
                clear: true,
                looks,
                runs,
            };
            let went = 0.05
                * match hunt.now {
                    Move::Near => 0.75,
                    Move::Creep => stalk.creep,
                    Move::Rush => 7.0,
                    Move::Wait | Move::Quit => 0.0,
                };
            gap += if runs { 0.05 * 5.6 } else { 0.0 } - went;
            told.push((hunt.step(0.05, went, &sight), looks));
            if gap < 1.0 || hunt.now == Move::Quit {
                break;
            }
        }
        (hunt, told, gap)
    }

    #[test]
    fn it_creeps_while_the_head_is_down_and_rushes_at_the_end() {
        let (hunt, told, gap) = hunt(true, 0.5);
        assert!(gap < 1.0, "it never got there");
        assert_eq!(told.first().unwrap().0, Move::Near);
        assert_eq!(hunt.now, Move::Rush);
        assert!(told.contains(&(Move::Wait, true)));
        let seen = told.iter().filter(|t| **t == (Move::Creep, true)).count();
        assert_eq!(seen, 0, "it crept while it was looked at");
        // Nothing comes between the first step of the rush and the last.
        let first = told.iter().position(|t| t.0 == Move::Rush).unwrap();
        assert!(told[first..].iter().all(|t| t.0 == Move::Rush));
    }

    #[test]
    fn one_that_was_seen_gives_up_soon() {
        for dice in [0.0, 0.3, 0.6, 1.0] {
            let (hunt, _, gap) = hunt(false, dice);
            assert_eq!(hunt.now, Move::Quit, "at {gap} m");
            assert!(hunt.ran() < hunt.stalk.follows + 0.5);
        }
    }

    #[test]
    fn one_that_never_looks_down_is_rushed_all_the_same() {
        let stalk = Stalk::of(Species::Lynx, Species::Squirrel).unwrap();
        let mut hunt = Hunt::new(stalk, true, 0.0);
        let sight = Sight {
            gap: 2.0,
            clear: true,
            looks: true,
            runs: false,
        };
        let long = (0..2000).take_while(|_| hunt.step(0.05, 0.0, &sight) != Move::Rush);
        assert!((long.count() as f32 * 0.05 - PATIENCE).abs() < 1.0);
    }

    #[test]
    fn only_cats_stalk() {
        assert!(Stalk::of(Species::Wolf, Species::Deer).is_none());
        assert!(Stalk::of(Species::Bobcat, Species::Rabbit).is_some());
    }
}
