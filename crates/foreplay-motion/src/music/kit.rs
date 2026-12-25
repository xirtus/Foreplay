// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Playing drums: which hand strikes what, and where the sticks are.
//!
//! The tip of a stick is on the skin exactly when the note is. Between two
//! strokes it bounces off, swings up as high as the next stroke is loud and
//! the time allows, and falls faster than it rose.

use super::score::{Note, Score};
use super::smooth;
use crate::limbs::ease;
use bevy_math::Vec3;
use std::f32::consts::{FRAC_PI_2, TAU};

/// The parts of a kit for somebody who leads with the right hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Drum {
    Kick,
    Snare,
    Hat,
    HighTom,
    MidTom,
    FloorTom,
    Crash,
    Ride,
    /// On the other side, over the ride.
    SecondCrash,
}

impl Drum {
    pub const ALL: [Self; 9] = [Self::Kick, Self::Snare, Self::Hat, Self::HighTom, Self::MidTom, Self::FloorTom, Self::Crash, Self::Ride, Self::SecondCrash];

    /// What a General MIDI drum key is played on. The hat's pedal (44) is for
    /// the foot and none of these.
    #[must_use]
    pub fn of(key: u8) -> Option<Self> {
        Some(match key {
            35 | 36 => Self::Kick,
            37..=40 => Self::Snare,
            42 | 46 => Self::Hat,
            48 | 50 => Self::HighTom,
            45 | 47 => Self::MidTom,
            41 | 43 => Self::FloorTom,
            49 | 55 => Self::Crash,
            52 | 57 => Self::SecondCrash,
            51 | 53 | 59 => Self::Ride,
            _ => return None,
        })
    }

    #[must_use]
    pub fn is_cymbal(self) -> bool {
        matches!(self, Self::Hat | Self::Crash | Self::Ride | Self::SecondCrash)
    }
}

/// Where a skin or cymbal is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    pub drum: Drum,
    /// The middle of what is struck, seen from the drummer: +X is their left.
    pub at: Vec3,
    pub up: Vec3,
    pub radius: f32,
}

/// A kit put up round somebody of size 1 (1.75 m).
#[derive(Clone, Debug, PartialEq)]
pub struct Kit {
    pub pieces: [Piece; 9],
    /// Under the balls of the left and the right foot.
    pub pedals: [Vec3; 2],
}

impl Kit {
    /// A five-piece kit with four cymbals, for somebody `size` times 1.75 m.
    #[must_use]
    pub fn new(size: f32) -> Self {
        // Far enough back for the elbows to hang beside the ribs.
        const BACK: f32 = 0.08;
        let p = |drum, at: [f32; 3], up: [f32; 3], inch: f32| Piece {
            drum,
            at: Vec3::new(at[0] * size, 0.60 + (at[1] - 0.60) * size, (at[2] + BACK) * size),
            up: Vec3::from(up).normalize(),
            radius: inch * 0.0127,
        };
        Self {
            pieces: [
                // The kick's is the side that the beater strikes.
                p(Drum::Kick, [-0.17, 0.285, 0.80], [0.0, 0.0, -1.0], 22.0),
                p(Drum::Snare, [0.10, 0.655, 0.47], [0.0, 1.0, -0.06], 14.0),
                p(Drum::Hat, [0.44, 0.835, 0.52], [0.0, 1.0, 0.0], 14.0),
                p(Drum::HighTom, [0.03, 0.845, 0.76], [0.03, 1.0, -0.42], 10.0),
                p(Drum::MidTom, [-0.30, 0.835, 0.74], [0.12, 1.0, -0.42], 12.0),
                p(Drum::FloorTom, [-0.53, 0.640, 0.40], [0.08, 1.0, -0.05], 16.0),
                p(Drum::Crash, [0.40, 1.155, 0.86], [-0.10, 1.0, -0.34], 16.0),
                p(Drum::Ride, [-0.70, 0.985, 0.72], [0.24, 1.0, -0.28], 20.0),
                p(Drum::SecondCrash, [-0.36, 1.175, 0.88], [0.10, 1.0, -0.34], 17.0),
            ],
            pedals: [Vec3::new(0.38, 0.045, 0.50 + BACK) * size, Vec3::new(-0.17, 0.045, 0.55 + BACK) * size],
        }
    }

    #[must_use]
    pub fn piece(&self, drum: Drum) -> &Piece {
        &self.pieces[Drum::ALL.iter().position(|d| *d == drum).unwrap_or(0)]
    }

    /// Where a hand strikes a drum.
    fn spot(&self, drum: Drum, hand: usize) -> Vec3 {
        let p = self.piece(drum);
        let side = [1.0, -1.0][hand];
        let to = (Vec3::new(0.05 * side, 0.0, 0.0) - p.at).reject_from_normalized(p.up).normalize();
        let share = match drum {
            Drum::Hat => 0.72,
            Drum::Crash | Drum::SecondCrash => 0.90,
            Drum::Ride => 0.58,
            _ => 0.18,
        };
        let across = Vec3::Y.cross(to).normalize();
        // The two sticks lie beside each other, not on each other.
        let apart = if p.drum.is_cymbal() { 0.02 } else { 0.035 };
        let at = p.at + to * (share * p.radius) + across * (apart * if across.x * side > 0.0 { 1.0 } else { -1.0 });
        at + p.up * self.dome(p, share)
    }

    /// Cymbals rise to their middle.
    fn dome(&self, p: &Piece, share: f32) -> f32 {
        if p.drum.is_cymbal() { 0.075 * p.radius * (1.0 - share * share) } else { 0.0 }
    }
}

#[derive(Clone, Copy, Debug)]
struct Hit {
    at: f32,
    drum: Drum,
    force: f32,
    spot: Vec3,
    /// How far up the stick may go.
    room: f32,
}

/// A stick in a hand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stick {
    /// Where thumb and finger hold it.
    pub grip: Vec3,
    pub tip: Vec3,
}

impl Stick {
    /// Grip to tip; so much more is behind the hand.
    pub const AHEAD: f32 = 0.275;
    pub const BEHIND: f32 = 0.131;
    pub const RADIUS: f32 = 0.0072;
}

/// Somebody's way through a piece on the drums.
#[derive(Clone, Debug)]
pub(crate) struct Strokes {
    pub(crate) kit: Kit,
    lines: [Vec<Hit>; 2],
    kicks: Vec<(f32, f32)>,
    /// When the hat is open: from, to; and when the pedal alone shuts it.
    open: Vec<[f32; 2]>,
    chicks: Vec<f32>,
    /// Beside the ribs: where forearms come from.
    elbows: [Vec3; 2],
}

/// Tip below the level of the grip when it lands, radians.
const LANDS: f32 = 0.10;
const LEAD: f32 = 0.035;

impl Strokes {
    pub(crate) fn new(kit: Kit, score: &Score, elbows: [Vec3; 2]) -> Self {
        let mut me = Self { kit, lines: Default::default(), kicks: vec![], open: vec![], chicks: vec![], elbows };
        for n in &score.notes {
            match (Drum::of(n.key), n.key) {
                (Some(Drum::Kick), _) => me.kicks.push((n.at, n.force)),
                (_, 44) => me.chicks.push(n.at),
                _ => {}
            }
            if matches!(n.key, 42 | 44 | 46) {
                if let Some(o) = me.open.last_mut().filter(|o| o[1] == f32::MAX) {
                    o[1] = n.at;
                }
                if n.key == 46 {
                    me.open.push([n.at - 0.05, f32::MAX]);
                }
            }
        }
        for o in &mut me.open {
            o[1] = o[1].min(o[0] + 1.6);
        }
        let notes: Vec<Note> = score.notes.iter().copied().filter(|n| Drum::of(n.key).is_some_and(|d| d != Drum::Kick)).collect();
        let chords = Score::chords(&notes, 0.02);
        for (chord, hands) in chords.iter().zip(me.sticking(&chords)) {
            for (n, hand) in chord.iter().zip(hands) {
                let (Some(drum), Some(hand)) = (Drum::of(n.key), hand) else { continue };
                let spot = me.kit.spot(drum, hand);
                me.lines[hand].push(Hit { at: n.at, drum, force: n.force, spot, room: 1.0 });
            }
        }
        // A hand under the other one stays low.
        for hand in 0..2 {
            for i in 0..me.lines[hand].len() {
                let h = me.lines[hand][i];
                let other = &me.lines[1 - hand];
                let n = other.partition_point(|o| o.at < h.at - 0.3);
                let side = [1.0, -1.0][hand];
                let under = other[n..].iter().take_while(|o| o.at < h.at + 0.3).any(|o| (o.spot.x - h.spot.x) * side > 0.05 && o.spot.y > h.spot.y);
                me.lines[hand][i].room = if under { 0.50 } else { 1.0 };
            }
        }
        me
    }

    /// The hand for every stroke: whatever is least way for both, over the
    /// whole piece.
    fn sticking(&self, chords: &[Vec<Note>]) -> Vec<Vec<Option<usize>>> {
        #[derive(Clone)]
        struct State {
            cost: f32,
            from: usize,
            hands: Vec<Option<usize>>,
            at: [(f32, Drum); 2],
            last: usize,
        }
        let rest = [(-9.0, Drum::Snare), (-9.0, Drum::Hat)];
        let mut steps = vec![vec![State { cost: 0.0, from: 0, hands: vec![], at: rest, last: 0 }]];
        for chord in chords {
            let t = chord[0].at;
            let ways: Vec<Vec<Option<usize>>> = match chord.len() {
                1 => vec![vec![Some(0)], vec![Some(1)]],
                n => [[0, 1], [1, 0]].map(|w| (0..n).map(|i| w.get(i).copied()).collect()).to_vec(),
            };
            let mut next: Vec<State> = vec![];
            for (from, s) in steps.last().into_iter().flatten().enumerate() {
                for way in &ways {
                    let (mut cost, mut at) = (s.cost, s.at);
                    for (n, hand) in chord.iter().zip(way) {
                        let (Some(drum), Some(h)) = (Drum::of(n.key), *hand) else { continue };
                        let (since, was) = s.at[h];
                        let gap = (t - since).max(0.02);
                        let way = self.kit.piece(was).at.distance(self.kit.piece(drum).at);
                        // Speed, and the same hand twice in a hurry.
                        cost += 0.35 * way / gap.min(0.8) + (0.17 / gap).powi(2);
                        cost += match (drum, h) {
                            (Drum::Hat | Drum::Ride | Drum::SecondCrash, 0) => 0.9,
                            (Drum::FloorTom, 0) => 0.5,
                            (Drum::Crash, 0) => 0.15,
                            (Drum::Snare, 1) => 0.15,
                            _ => 0.0,
                        };
                        at[h] = (t, drum);
                    }
                    // Arms crossed for no reason.
                    let x = [0, 1].map(|h| self.kit.piece(at[h].1).at.x);
                    let near = at.iter().all(|a| t - a.0 < 0.4);
                    if near && x[1] > x[0] + 0.02 && at[1].1 != Drum::Hat {
                        cost += 0.8;
                    }
                    let last = if way.len() == 1 { way[0].unwrap_or(0) } else { 1 };
                    if way.len() == 1 && s.last == last && t - s.at[last].0 < 0.20 {
                        cost += 0.5;
                    }
                    next.push(State { cost, from, hands: way.clone(), at, last });
                }
            }
            next.sort_by(|a, b| a.cost.total_cmp(&b.cost));
            next.truncate(32);
            steps.push(next);
        }
        let (mut out, mut k) = (vec![], 0);
        for s in steps.iter().skip(1).rev() {
            out.push(s[k].hands.clone());
            k = s[k].from;
        }
        out.reverse();
        out
    }

    /// How far up, 0 on the skin, and by which stroke it is meant.
    fn lift(&self, hand: usize, t: f32) -> f32 {
        let line = &self.lines[hand];
        let n = line.partition_point(|h| h.at <= t);
        let (was, is) = (n.checked_sub(1).map(|i| line[i]), line.get(n).copied());
        const HOVER: f32 = 0.24;
        let high = |h: &Hit, time: f32| (0.16 + 0.84 * h.force) * h.room * (time / 0.34).min(1.0);
        let up = |u: f32| (u.clamp(0.0, 1.0) * FRAC_PI_2).sin();
        let down = |h: &Hit, time: f32| (0.13 - 0.05 * h.force).min(0.42 * time);
        match (was, is) {
            (None, None) => HOVER,
            (Some(a), None) => HOVER * up((t - a.at) / 0.22),
            (a, Some(b)) => {
                let from = a.map_or(b.at - 9.0, |a| a.at);
                let time = b.at - from;
                let (top, fall) = (high(&b, time), down(&b, time));
                if t > b.at - fall {
                    let u = (t - b.at + fall) / fall;
                    return top * (1.0 - u * u);
                }
                if time < 0.62 {
                    return top * up((t - from) / (time - fall));
                }
                // Off the skin, wait, and up for the next.
                let bounce = HOVER * up((t - from) / 0.22);
                let raise = ease((t - (b.at - fall - 0.24)) / 0.24);
                bounce + (top - bounce) * raise
            }
        }
    }

    /// The spot a stick is over.
    fn over(&self, hand: usize, t: f32) -> Vec3 {
        let line = &self.lines[hand];
        let n = line.partition_point(|h| h.at <= t);
        let (was, is) = (n.checked_sub(1).map(|i| line[i]), line.get(n).copied());
        let rest = self.kit.spot(if hand == 0 { Drum::Snare } else { Drum::Hat }, hand);
        let (a, b) = match (was, is) {
            (Some(a), Some(b)) => (a, b),
            (Some(a), None) => return a.spot,
            (None, Some(b)) => return b.spot,
            _ => return rest,
        };
        let time = b.at - a.at;
        // Off once it has bounced, there before it falls.
        let from = a.at + (0.08 * time).min(0.10);
        let to = b.at - (0.16 * time).min(0.10);
        let from = from.max(to - 0.55);
        let u = ease((t - from) / (to - from).max(0.01));
        // Up and round, not past the own shoulder.
        let climb = (a.spot.y - b.spot.y).abs();
        let bow = Vec3::Y * (0.20 * climb + 0.08 * a.spot.distance(b.spot)) + Vec3::Z * 0.45 * climb;
        a.spot.lerp(b.spot, u) + bow * 4.0 * u * (1.0 - u)
    }

    pub(crate) fn stick(&self, hand: usize, t: f32) -> Stick {
        let spot = self.over(hand, t);
        let force = {
            let line = &self.lines[hand];
            let n = line.partition_point(|h| h.at <= t);
            line.get(n).or(line.last()).map_or(0.5, |h| h.force)
        };
        let lift = self.lift(hand, t);
        // The arm goes ahead of the stick, up and down.
        let early = smooth(t, 0.030, |t| Vec3::X * self.lift(hand, t + LEAD)).x;
        let way = (spot - self.elbows[hand]).with_y(0.0).normalize();
        let flat = Stick::AHEAD * LANDS.cos();
        let grip_up = Stick::AHEAD * LANDS.sin() + early * (0.05 + 0.12 * force);
        let grip = (spot - way * flat).with_y(spot.y + grip_up);
        // As high over the skin as the stroke asks.
        let tip_up = lift * (0.10 + 0.24 * force);
        let pitch = ((tip_up - grip_up) / Stick::AHEAD).clamp(-0.5, 0.86).asin();
        let pitch = pitch + 0.45 * lift;
        Stick { grip, tip: grip + (way * pitch.cos() + Vec3::Y * pitch.sin()) * Stick::AHEAD }
    }

    /// How far down the pedals are, 0..1: hat, kick.
    pub(crate) fn pedals(&self, t: f32) -> [f32; 2] {
        // A foot goes up a little, stamps, and lets the beater come back.
        let stamp = |at: f32| {
            let d = t - at;
            if d < 0.0 { (1.0 + d / 0.07).max(0.0).powi(2) } else { 1.0 - ease((d - 0.05) / 0.12) }
        };
        let n = self.kicks.partition_point(|k| k.0 < t - 0.3);
        let kick = self.kicks[n..].iter().take_while(|k| k.0 < t + 0.3).map(|k| stamp(k.0)).fold(0.0, f32::max);
        let mut hat: f32 = 1.0;
        for [from, to] in &self.open {
            hat = hat.min(1.0 - ease((t - from) / 0.05) * (1.0 - ease((t - to + 0.06) / 0.06)));
        }
        for c in &self.chicks {
            let d = t - c;
            hat = hat.min(1.0 - 0.8 * ease((d + 0.22) / 0.10) * (1.0 - ease((d + 0.05) / 0.05)));
        }
        [hat, kick]
    }

    /// How far each foot is raised for its next stamp, 0..1.
    pub(crate) fn heels(&self, t: f32) -> [f32; 2] {
        let hump = |at: f32| {
            let d = t - at;
            if d < 0.0 { ease((d + 0.20) / 0.12) * (1.0 - (1.0 + d / 0.08).max(0.0).powi(2)) } else { 0.0 }
        };
        let near = |all: &mut dyn Iterator<Item = f32>| all.filter(|a| (a - t).abs() < 0.3).map(hump).fold(0.0, f32::max);
        [near(&mut self.chicks.iter().copied()), near(&mut self.kicks.iter().map(|k| k.0))]
    }

    /// How far each piece has tipped (radians, away from the drummer), in the
    /// order of [`Drum::ALL`].
    pub(crate) fn sway(&self, t: f32) -> [f32; 9] {
        let mut out = [0.0; 9];
        for h in self.lines.iter().flatten().filter(|h| h.at <= t && t - h.at < 3.5) {
            let (most, pace, fade) = match h.drum {
                Drum::Crash | Drum::SecondCrash => (0.30, 1.15, 1.1),
                Drum::Ride => (0.035, 1.4, 1.8),
                Drum::Hat => (0.012, 5.0, 9.0),
                _ => (0.004, 9.0, 14.0),
            };
            let d = t - h.at;
            out[Drum::ALL.iter().position(|x| *x == h.drum).unwrap_or(0)] += most * h.force * (-fade * d).exp() * (TAU * pace * d).sin();
        }
        out.map(|s: f32| s.clamp(-0.45, 0.45))
    }

    /// When, which hand (0 left), which drum: for those who learn.
    pub(crate) fn hits(&self) -> Vec<(f32, usize, Drum)> {
        let mut out: Vec<_> = (0..2).flat_map(|h| self.lines[h].iter().map(move |x| (x.at, h, x.drum))).collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    }

    /// Where the eyes go: the biggest thing that comes next.
    pub(crate) fn busy(&self, t: f32) -> Vec3 {
        let next = |hand: usize| {
            let line = &self.lines[hand];
            line.get(line.partition_point(|h| h.at < t)).or(line.last())
        };
        let near: Vec<&Hit> = (0..2).filter_map(next).collect();
        let sum = near.iter().map(|h| h.spot).sum::<Vec3>();
        if near.is_empty() { Vec3::new(0.0, 0.7, 0.8) } else { sum / near.len() as f32 }
    }
}
