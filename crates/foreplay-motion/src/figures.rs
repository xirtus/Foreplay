// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The figures of [`crate::dance`], step by step, as dance books chart them:
//! beats, the way the couple goes, how far it has turned, rise and sway.
//! The leader's steps are written; the follower's are the natural opposite.
//!
//! Turns follow the standard syllabus (natural and reverse turns, closed
//! changes, feather and three step, quarter turn and lock, closed promenade);
//! distances are those of social dancers, about two thirds of what
//! competitors cover (Prosen and others 2022, doi 10.3389/fspor.2022.941042).

use crate::dance::Style;

/// How the two hold each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hold {
    /// Not at all.
    Free,
    /// Arms open for the partner to come in.
    Offer,
    /// Ballroom hold.
    Closed,
    /// Both hands, at arm's length.
    Both,
    /// One hand: the leader's left (0) or right (1).
    Lead(usize),
    /// The follower turns under the leader's left hand.
    Over,
}

impl Hold {
    pub(crate) const COUNT: usize = 7;
    pub(crate) const ALL: [Self; Self::COUNT] =
        [Self::Free, Self::Offer, Self::Closed, Self::Both, Self::Lead(0), Self::Lead(1), Self::Over];

    pub(crate) fn index(self) -> usize {
        match self {
            Self::Free => 0,
            Self::Offer => 1,
            Self::Closed => 2,
            Self::Both => 3,
            Self::Lead(0) => 4,
            Self::Lead(_) => 5,
            Self::Over => 6,
        }
    }
}

/// One step of the leader.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Step {
    /// Until the next step.
    pub(crate) beats: f32,
    /// How far the couple goes for a 1.75 m pair: along the room and towards
    /// its middle, or ahead and to the left of the leader if `own`.
    pub(crate) go: [f32; 2],
    pub(crate) own: bool,
    /// The way the leader faces by then, degrees to the left of the way round
    /// the room.
    pub(crate) yaw: f32,
    /// Hips above (or below) an easy stand, metres.
    pub(crate) rise: f32,
    /// The couple leans to the leader's left, radians.
    pub(crate) sway: f32,
    /// Leader and follower turned out of facing each other, degrees.
    pub(crate) twist: [f32; 2],
    pub(crate) hold: Hold,
    /// Further apart than the hold has them, metres.
    pub(crate) wide: f32,
    /// The feet come together.
    pub(crate) shut: bool,
    /// The foot lands this far to the leader's left of its place, and ahead.
    pub(crate) nudge: [f32; 2],
}

const fn step(beats: f32, along: f32, inside: f32, yaw: f32) -> Step {
    Step { beats, go: [along, inside], own: false, yaw, rise: 0.0, sway: 0.0, twist: [0.0; 2], hold: Hold::Closed, wide: 0.0, shut: false, nudge: [0.0; 2] }
}

/// Ahead and to the left of the leader.
const fn own(beats: f32, ahead: f32, left: f32, yaw: f32) -> Step {
    Step { own: true, ..step(beats, ahead, left, yaw) }
}

impl Step {
    pub(crate) const fn on_the_spot(yaw: f32) -> Self {
        own(1.0, 0.0, 0.0, yaw)
    }

    const fn rise(self, rise: f32, sway: f32) -> Self {
        Self { rise, sway, ..self }
    }

    const fn shut(self) -> Self {
        Self { shut: true, ..self }
    }

    const fn twist(self, leader: f32, follower: f32) -> Self {
        Self { twist: [leader, follower], ..self }
    }

    const fn hold(self, hold: Hold) -> Self {
        Self { hold, ..self }
    }

    const fn wide(self, wide: f32) -> Self {
        Self { wide, ..self }
    }

    const fn nudge(self, left: f32, ahead: f32) -> Self {
        Self { nudge: [left, ahead], ..self }
    }
}

// ---- waltz: low on one, up through two and three ------------------------

const LOW: f32 = -0.022;
const UP: f32 = 0.040;
const TOP: f32 = 0.052;

const WALTZ: [&[Step]; 4] = [
    // Natural turn: three quarters to the right.
    &[
        step(1.0, 0.42, -0.32, -58.0).rise(LOW, 0.0),
        step(1.0, 0.42, -0.04, -135.0).rise(UP, -0.09),
        step(1.0, 0.05, 0.0, -180.0).rise(TOP, -0.09).shut(),
        step(1.0, 0.48, 0.0, -192.0).rise(LOW, 0.0),
        step(1.0, 0.38, 0.08, -272.0).rise(UP, 0.09),
        step(1.0, 0.05, 0.04, -315.0).rise(TOP, 0.09).shut(),
    ],
    // Closed change on the right foot.
    &[
        step(1.0, 0.40, 0.32, 45.0).rise(LOW, 0.0),
        step(1.0, 0.02, 0.34, 45.0).rise(UP, -0.07),
        step(1.0, 0.02, 0.02, 45.0).rise(TOP, -0.07).shut(),
    ],
    // Reverse turn: three quarters to the left.
    &[
        step(1.0, 0.42, 0.32, 58.0).rise(LOW, 0.0),
        step(1.0, 0.42, 0.04, 135.0).rise(UP, 0.09),
        step(1.0, 0.05, 0.0, 180.0).rise(TOP, 0.09).shut(),
        step(1.0, 0.48, 0.0, 192.0).rise(LOW, 0.0),
        step(1.0, 0.38, -0.08, 272.0).rise(UP, -0.09),
        step(1.0, 0.05, -0.04, 315.0).rise(TOP, -0.09).shut(),
    ],
    // Closed change on the left foot.
    &[
        step(1.0, 0.40, -0.32, -45.0).rise(LOW, 0.0),
        step(1.0, 0.02, -0.34, -45.0).rise(UP, 0.07),
        step(1.0, 0.02, -0.02, -45.0).rise(TOP, 0.07).shut(),
    ],
];

// ---- Viennese waltz: half a turn a bar, hardly any rise -----------------

const VIENNESE: [&[Step]; 4] = [
    &[
        step(1.0, 0.46, 0.0, -45.0).rise(-0.012, 0.0),
        step(1.0, 0.40, 0.0, -125.0).rise(0.012, -0.05),
        step(1.0, 0.08, 0.0, -180.0).rise(0.014, -0.05).shut(),
        step(1.0, 0.44, 0.0, -225.0).rise(-0.012, 0.0),
        step(1.0, 0.38, 0.0, -305.0).rise(0.012, 0.05),
        step(1.0, 0.08, 0.0, -360.0).rise(0.014, 0.05).shut(),
    ],
    &[step(1.0, 0.46, 0.05, 0.0).rise(-0.012, 0.0), step(1.0, 0.30, 0.15, 5.0).rise(0.012, -0.03), step(1.0, 0.08, 0.02, 5.0).rise(0.014, -0.03).shut()],
    &[
        step(1.0, 0.46, 0.0, 45.0).rise(-0.012, 0.0),
        step(1.0, 0.40, 0.0, 125.0).rise(0.012, 0.05),
        step(1.0, 0.08, 0.0, 180.0).rise(0.014, 0.05).shut(),
        step(1.0, 0.44, 0.0, 225.0).rise(-0.012, 0.0),
        step(1.0, 0.38, 0.0, 305.0).rise(0.012, -0.05),
        step(1.0, 0.08, 0.0, 360.0).rise(0.014, -0.05).shut(),
    ],
    &[step(1.0, 0.46, -0.05, 0.0).rise(-0.012, 0.0), step(1.0, 0.30, -0.15, -5.0).rise(0.012, 0.03), step(1.0, 0.08, -0.02, -5.0).rise(0.014, 0.03).shut()],
];

// ---- foxtrot: slow, quick, quick; feet pass, nothing closes ----------------

const FOXTROT: [&[Step]; 4] = [
    // Feather step.
    &[
        step(2.0, 0.54, 0.16, 30.0).rise(-0.022, 0.0),
        step(1.0, 0.46, 0.14, 35.0).rise(0.018, -0.06),
        step(1.0, 0.46, 0.12, 40.0).rise(0.022, -0.05),
    ],
    // Reverse turn.
    &[
        step(2.0, 0.44, 0.24, 58.0).rise(-0.022, 0.0),
        step(1.0, 0.40, 0.02, 130.0).rise(0.018, 0.06),
        step(1.0, 0.42, 0.0, 178.0).rise(0.020, 0.05),
        step(2.0, 0.50, 0.0, 188.0).rise(-0.022, 0.0),
        step(1.0, 0.32, -0.12, 262.0).rise(0.018, -0.06),
        step(1.0, 0.42, -0.20, 326.0).rise(0.020, -0.05),
    ],
    // Three step.
    &[
        step(2.0, 0.54, -0.16, -30.0).rise(-0.022, 0.0),
        step(1.0, 0.46, -0.14, -35.0).rise(0.016, 0.06),
        step(1.0, 0.46, -0.12, -40.0).rise(0.018, 0.05),
    ],
    // Natural turn, finished like an impetus.
    &[
        step(2.0, 0.44, -0.24, -58.0).rise(-0.022, 0.0),
        step(1.0, 0.40, -0.02, -130.0).rise(0.018, -0.06),
        step(1.0, 0.42, 0.0, -178.0).rise(0.020, -0.05),
        step(2.0, 0.50, 0.0, -188.0).rise(-0.022, 0.0),
        step(1.0, 0.32, 0.12, -262.0).rise(0.018, 0.06),
        step(1.0, 0.42, 0.20, -326.0).rise(0.020, 0.05),
    ],
];

// ---- quickstep: slows and quicks, up on the quicks ---------------------------

const QUICKSTEP: [&[Step]; 3] = [
    // Quarter turn to the right.
    &[
        step(2.0, 0.46, -0.32, -50.0).rise(-0.018, 0.0),
        step(1.0, 0.28, -0.03, -95.0).rise(0.018, -0.05),
        step(1.0, 0.05, 0.0, -130.0).rise(0.026, -0.05).shut(),
        step(2.0, 0.32, 0.02, -135.0).rise(0.0, 0.0),
    ],
    // Progressive chassé.
    &[
        step(2.0, 0.36, 0.30, -135.0).rise(-0.018, 0.0),
        step(1.0, 0.30, 0.05, -80.0).rise(0.018, 0.0),
        step(1.0, 0.05, 0.0, -50.0).rise(0.026, 0.0).shut(),
        step(2.0, 0.32, 0.03, -40.0).rise(0.0, 0.0),
    ],
    // Forward lock.
    &[
        step(2.0, 0.50, -0.14, -30.0).rise(-0.018, 0.0),
        step(1.0, 0.32, -0.08, -30.0).rise(0.018, 0.0),
        step(1.0, 0.14, -0.04, -30.0).rise(0.024, 0.0).nudge(0.10, -0.13),
        step(2.0, 0.38, -0.08, -34.0).rise(0.0, 0.0),
    ],
];

// ---- tango: no rise, no sway, sudden ------------------------------------------

const TANGO: [&[Step]; 2] = [
    // Two walks, progressive link, closed promenade.
    &[
        step(2.0, 0.28, -0.20, -50.0),
        step(2.0, 0.36, -0.10, -22.0),
        step(1.0, 0.32, -0.02, -22.0),
        step(1.0, 0.08, 0.10, -78.0).twist(18.0, -50.0),
        step(2.0, 0.36, 0.03, -82.0).twist(20.0, -52.0),
        step(1.0, 0.38, 0.03, -82.0).twist(20.0, -46.0),
        step(1.0, 0.26, 0.04, -80.0),
        step(2.0, 0.05, 0.05, -75.0).shut(),
    ],
    // Two walks and an open reverse turn.
    &[
        step(2.0, 0.28, -0.20, -50.0),
        step(2.0, 0.36, -0.10, -22.0),
        step(1.0, 0.36, 0.10, 25.0),
        step(1.0, 0.30, 0.06, 105.0),
        step(2.0, 0.34, 0.0, 165.0),
        step(1.0, 0.36, 0.0, 182.0),
        step(1.0, 0.24, 0.0, 262.0),
        step(2.0, 0.05, 0.0, 285.0).shut(),
    ],
];

// ---- rumba and cha-cha: break on two, three, then to the side ------------------

/// The last step of half a figure: to the side `left`, for rumba in two
/// beats, for cha-cha as a chassé on four, and, one.
fn side(cha: bool, s: Step, left: f32, out: &mut Vec<Step>) {
    if cha {
        let k = Step { go: [0.0, 0.5 * left], own: true, ..s };
        out.push(Step { beats: 0.5, ..k });
        out.push(Step { beats: 0.5, go: [0.0, 0.12 * left], ..k }.shut());
        out.push(Step { beats: 1.0, go: [0.0, 0.55 * left], ..k });
    } else {
        out.push(Step { beats: 2.0, go: [0.0, left], own: true, ..s });
    }
}

const SIDE: f32 = 0.24;

/// Forward and back basic, turning a quarter to the left.
fn basic(cha: bool, from: f32) -> Vec<Step> {
    let h = Hold::Both;
    let mut f = vec![own(1.0, 0.24, 0.0, from).hold(h), own(1.0, -0.24, 0.0, from + 12.0).hold(h)];
    side(cha, own(0.0, 0.0, 0.0, from + 45.0).hold(h), SIDE, &mut f);
    f.extend([own(1.0, -0.24, 0.0, from + 45.0).hold(h), own(1.0, 0.24, 0.0, from + 57.0).hold(h)]);
    side(cha, own(0.0, 0.0, 0.0, from + 90.0).hold(h), -SIDE, &mut f);
    f
}

/// New Yorkers: side by side and through, to one side and to the other.
fn new_yorker(cha: bool, from: f32) -> Vec<Step> {
    let mut f = vec![];
    for (hand, s) in [(0, 1.0), (1, -1.0)] {
        let open = own(1.0, 0.0, -0.26 * s, from).hold(Hold::Lead(hand)).twist(-72.0 * s, 72.0 * s);
        f.extend([open, Step { go: [0.0, 0.26 * s], ..open }.twist(-50.0 * s, 50.0 * s)]);
        side(cha, own(0.0, 0.0, 0.0, from).hold(Hold::Both), SIDE * s, &mut f);
    }
    f
}

/// A forward basic, then the follower turns once to the right under the arm.
fn under_the_arm(cha: bool, from: f32) -> Vec<Step> {
    let h = Hold::Both;
    let mut f = vec![own(1.0, 0.24, 0.0, from).hold(h), own(1.0, -0.24, 0.0, from).hold(h)];
    side(cha, own(0.0, 0.0, 0.0, from).hold(Hold::Over), SIDE, &mut f);
    f.extend([
        own(1.0, -0.12, 0.0, from).hold(Hold::Over).twist(0.0, -110.0),
        own(1.0, 0.12, 0.0, from).hold(Hold::Over).twist(0.0, -255.0),
    ]);
    side(cha, own(0.0, 0.0, 0.0, from).hold(Hold::Over).twist(0.0, -360.0), -SIDE, &mut f);
    f
}

// ---- jive: rock, replace, and two chassés ----------------------------------------

fn jive(from: f32, under: bool) -> Vec<Step> {
    let (rock, turned) = if under { (Hold::Lead(0), -360.0) } else { (Hold::Closed, 0.0) };
    let bounce = |s: Step| s.rise(-0.012, 0.0);
    let mut f = vec![
        bounce(own(1.0, 0.0, -0.10, from).hold(rock).twist(38.0, -38.0)).nudge(-0.04, 0.0).wide(0.16),
        bounce(own(1.0, 0.0, 0.10, from).hold(rock).twist(22.0, -22.0)),
        own(0.75, 0.0, 0.18, from).hold(rock),
        own(0.25, 0.0, 0.04, from).hold(rock).rise(0.008, 0.0).shut(),
        bounce(own(1.0, 0.0, 0.18, from + 10.0).hold(if under { Hold::Over } else { Hold::Closed }).twist(0.0, turned * 0.12)),
    ];
    let over = if under { Hold::Over } else { Hold::Closed };
    f.extend([
        own(0.75, 0.0, -0.18, from + 25.0).hold(over).twist(0.0, turned * 0.50),
        own(0.25, 0.0, -0.04, from + 30.0).hold(over).rise(0.008, 0.0).twist(0.0, turned * 0.84).shut(),
        bounce(own(1.0, 0.0, -0.18, from + 45.0).hold(over).twist(0.0, turned)),
    ]);
    f
}

// ---- salsa: three steps and a rest ----------------------------------------------

// Measured on a real couple: subjects 60 and 61 of the Carnegie Mellon motion
// capture database (mocap.cs.cmu.edu, free for any use), 15 takes, about 320
// half bars of eight. The numbers below are medians over the same figure; the
// takes ran at 60 frames a second, not the 120 the files say, which puts the
// music at 162 to 209 beats a minute.

/// Three steps of a half bar: how far ahead and to the left the couple goes
/// as seen by the leader when the figure began, how far the line between the
/// two has turned, and how far each has turned.
fn three(from: f32, steps: [([f32; 2], [f32; 3]); 3]) -> [Step; 3] {
    let (sin, cos) = from.to_radians().sin_cos();
    let mut n = 0;
    steps.map(|([ahead, left], [line, his, hers])| {
        n += 1;
        let go = [ahead * cos - left * sin, ahead * sin + left * cos];
        step(if n == 3 { 2.0 } else { 1.0 }, go[0], go[1], from + line).twist(his - line, hers - line).hold(Hold::Both)
    })
}

/// Left foot forward on one, back on three.
fn salsa_forward(from: f32) -> [Step; 3] {
    let [a, b, c] = three(from, [([0.05, 0.0], [0.0; 3]), ([-0.07, 0.0], [0.0; 3]), ([-0.28, 0.0], [0.0; 3])]);
    [a.nudge(0.0, 0.20).wide(0.08), b, c]
}

/// Right foot back on five, forward on seven; the follower may turn.
fn salsa_back(from: f32, hers: [f32; 3]) -> [Step; 3] {
    let [a, b, c] = hers.map(|h| [0.0, 0.0, h]);
    let [a, b, c] = three(from, [([0.0, 0.0], a), ([0.08, 0.0], b), ([0.22, 0.0], c)]);
    [a.nudge(0.0, -0.20).wide(0.04), b, c]
}

fn salsa(kind: SalsaFigure, from: f32) -> Vec<Step> {
    match kind {
        SalsaFigure::Basic => [salsa_forward(from), salsa_back(from, [0.0; 3])].concat(),
        // She turns once to the right on five, six, seven.
        SalsaFigure::RightTurn => {
            let mut f = salsa_forward(from).to_vec();
            f[2] = f[2].hold(Hold::Over);
            f.extend(salsa_back(from, [-80.0, -180.0, -298.0]).map(|s| Step { wide: 0.0, ..s.hold(Hold::Over) }));
            f
        }
        // He opens the way to the left, she walks past him, and both have
        // changed places.
        SalsaFigure::CrossBody => {
            let one = Hold::Lead(0);
            let [a, b, c] = three(from, [([0.05, 0.0], [4.0, 16.0, -20.0]), ([-0.04, -0.04], [17.0, 47.0, 2.0]), ([-0.10, -0.04], [42.0, 80.0, 0.0])]);
            let [d, e, g] = three(from, [([-0.06, 0.0], [126.0, 122.0, 62.0]), ([-0.12, 0.0], [163.0, 147.0, 153.0]), ([-0.08, 0.0], [180.0; 3])]);
            vec![a.nudge(0.0, 0.16), b.hold(one), c.hold(one).wide(-0.07), d.hold(one).wide(-0.22), e.hold(one).wide(-0.08), g.wide(0.10)]
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SalsaFigure {
    Basic,
    RightTurn,
    CrossBody,
}

/// About as often as the real couple did them; a basic first.
fn salsa_kind(seed: u32, drawn: u32) -> SalsaFigure {
    match if drawn == 0 { 0 } else { dice(seed, drawn, 10) } {
        0..=2 => SalsaFigure::Basic,
        3..=5 => SalsaFigure::RightTurn,
        _ => SalsaFigure::CrossBody,
    }
}

/// A number from 0 up to `n`, the same for the same dance and place in it.
fn dice(seed: u32, drawn: u32, n: u32) -> u32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9) ^ drawn.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 13;
    x % n
}

/// Figure number `drawn` of a dance. Each starts on the foot and with the
/// facing the last one ended with.
pub(crate) fn next_figure(style: Style, drawn: u32, seed: u32) -> Vec<Step> {
    let round = |all: &[&[Step]]| all[drawn as usize % all.len()].to_vec();
    match style {
        Style::Waltz => round(&WALTZ),
        Style::VienneseWaltz => {
            // Two bars a turn, four times, then a change to the other way.
            let n = drawn % 10;
            VIENNESE[if n < 4 { 0 } else if n == 4 { 1 } else if n < 9 { 2 } else { 3 }].to_vec()
        }
        Style::Foxtrot => round(&FOXTROT),
        Style::Quickstep => round(&QUICKSTEP),
        Style::Tango => TANGO[if drawn == 0 { 0 } else { dice(seed, drawn, 2) as usize }].to_vec(),
        Style::Rumba | Style::ChaCha => {
            let cha = style == Style::ChaCha;
            // The basic turns a quarter each time.
            let turns = |n: u32| (0..n).filter(|n| kind(seed, *n) == 0).count() as f32 * 90.0;
            let from = turns(drawn) % 360.0;
            match kind(seed, drawn) {
                0 => basic(cha, from),
                1 => new_yorker(cha, from),
                _ => under_the_arm(cha, from),
            }
        }
        Style::Salsa => {
            let half = (0..drawn).filter(|n| salsa_kind(seed, *n) == SalsaFigure::CrossBody).count() % 2;
            salsa(salsa_kind(seed, drawn), half as f32 * 180.0)
        }
        Style::Jive => jive((drawn as f32 * 45.0) % 360.0, drawn > 0 && dice(seed, drawn, 3) == 0),
    }
}

/// Which Latin figure: a basic first and after every two others.
fn kind(seed: u32, drawn: u32) -> u32 {
    if drawn % 3 == 0 { 0 } else { 1 + dice(seed, drawn / 3, 2).wrapping_add(drawn) % 2 }
}
