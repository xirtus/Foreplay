// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Playing the guitar with the fingers: which string and fret give each note,
//! which finger is on it, and which finger of the other hand plucks.
//!
//! Places are in the guitar's own axes: the middle of the bridge is the
//! origin, X runs along the strings to the head, Y across them to the lowest
//! string, Z out of the front. All strings lie at z = 0.

use super::fingers::{Bend, HandShape, Tip};
use super::score::{Note, Score};
use super::{HandAt, Track, hand_turn, smooth};
use crate::limbs::ease;
use bevy_math::Vec3;

/// A classical guitar's measures.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Guitar;

impl Guitar {
    /// Bridge to nut.
    pub const SCALE: f32 = 0.650;
    /// The open strings, highest first.
    pub const OPEN: [u8; 6] = [64, 59, 55, 50, 45, 40];
    pub const FRETS: u8 = 19;
    /// The fingerboard, below the strings.
    pub const BOARD: f32 = -0.0042;
    /// The front and the back of the body.
    pub const FRONT: f32 = -0.012;
    pub const BACK: f32 = -0.108;

    /// Where the wire of a fret is; 0 is the nut.
    #[must_use]
    pub fn fret(n: u8) -> f32 {
        Self::SCALE * (-f32::from(n) / 12.0).exp2()
    }

    /// Across to string `s` (0 the highest) at `x`.
    #[must_use]
    pub fn string(s: usize, x: f32) -> f32 {
        (s as f32 - 2.5) * (0.0116 + (0.0086 - 0.0116) * x / Self::SCALE)
    }

    /// Half the width of the body at `x`, 0 beyond it.
    #[must_use]
    pub fn body(x: f32) -> f32 {
        // Lower bout, waist, upper bout.
        const LINE: [[f32; 2]; 16] = [
            [-0.165, 0.0], [-0.160, 0.060], [-0.145, 0.108], [-0.110, 0.155], [-0.055, 0.181], [0.005, 0.180], [0.060, 0.156],
            [0.115, 0.126], [0.160, 0.118], [0.215, 0.132], [0.255, 0.139], [0.285, 0.133], [0.305, 0.118], [318.0 / 1000.0, 0.094], // 318 mm bout coordinate, not 1/pi
            [0.324, 0.066], [0.325, 0.050],
        ];
        let Some(i) = LINE.windows(2).position(|w| x >= w[0][0] && x <= w[1][0]) else {
            return 0.0;
        };
        let (a, b) = (LINE[i], LINE[i + 1]);
        let slope = |i: usize| {
            let (p, q) = (LINE[i.saturating_sub(1)], LINE[(i + 1).min(LINE.len() - 1)]);
            (q[1] - p[1]) / (q[0] - p[0])
        };
        let (w, u) = (b[0] - a[0], (x - a[0]) / (b[0] - a[0]));
        let (m0, m1) = (if i == 0 { 1.5 * (b[1] - a[1]) } else { slope(i) * w }, slope(i + 1) * w);
        let (u2, u3) = (u * u, u * u * u);
        (2.0 * u3 - 3.0 * u2 + 1.0) * a[1] + (u3 - 2.0 * u2 + u) * m0 + (3.0 * u2 - 2.0 * u3) * b[1] + (u3 - u2) * m1
    }

    /// Where the pad of a finger goes. Fingers stand upright on the strings,
    /// with the pad on the palm's side of them: the middle of the fingertip
    /// is on the string then, and clear of the ones beside it.
    pub(crate) fn spot(s: usize, fret: u8) -> Vec3 {
        let (wire, before) = (Self::fret(fret), Self::fret(fret - 1));
        let x = wire + (0.42 * (before - wire)).min(0.010);
        Vec3::new(x, Self::string(s, x) - PW, -0.0028)
    }
}

/// From the middle of an upright fingertip to its pad.
const PW: f32 = 0.0042;

/// The fretting hand at ease over the strings, thumb first.
const LEFT: [Bend; 5] = [
    [0.75, 0.25, 0.05, 0.05],
    [0.16, 0.69, 1.14, 0.57],
    [0.05, 0.69, 1.14, 0.57],
    [-0.08, 0.69, 1.14, 0.57],
    [-0.22, 0.64, 1.04, 0.52],
];
/// The first finger laid flat over several strings.
const BARRE: Bend = [-0.0181, 0.7125, 0.0315, 0.0094];
/// The more strings, the flatter.
fn lying(string: usize) -> Bend {
    let mut b = BARRE;
    b[1] -= 0.017 * (string as f32 - 2.0);
    b
}
/// Idle fingers are this far over the strings.
const CLEAR: f32 = 0.010;
/// The others meanwhile, off the strings.
const AWAY: Bend = [0.0, 0.3518, 0.20, 0.05];
/// The plucking hand.
const RIGHT: [Bend; 5] = [
    [0.30, 0.0, 0.05, 0.10],
    [0.02, 0.45, 0.65, 0.18],
    [0.0, 0.48, 0.65, 0.18],
    [-0.02, 0.45, 0.65, 0.18],
    [-0.06, 0.40, 0.60, 0.20],
];

#[derive(Clone, Copy, Debug)]
struct Press {
    on: f32,
    off: f32,
    string: usize,
    fret: u8,
    barre: bool,
    spot: Vec3,
    /// It has to be off the string after this.
    lifts: bool,
}

#[derive(Clone, Copy, Debug)]
struct Pluck {
    at: f32,
    string: usize,
    force: f32,
}

#[derive(Clone, Copy, Debug)]
struct Stop {
    at: f32,
    /// The note before, which has to have sounded.
    before: f32,
    free: f32,
    wrist: Vec3,
    /// What the thumb is against.
    behind: f32,
    /// How much it has to say in where the hand goes.
    thumb: f32,
}

/// A note with its place.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Placed {
    pub(crate) note: Note,
    pub(crate) string: usize,
    pub(crate) fret: u8,
    /// 1 to 4; 0 is an open string.
    pub(crate) finger: usize,
    pub(crate) barre: bool,
    /// A finger that lies across does so as far as this string.
    pub(crate) across: usize,
}

/// Both hands of somebody who plays a piece.
#[derive(Clone, Debug)]
pub(crate) struct Frets {
    hands: [HandShape; 2],
    left: [Vec<Press>; 5],
    right: [Vec<Pluck>; 5],
    stops: Vec<Stop>,
    sets: Track,
    pub(crate) placed: Vec<Placed>,
}

/// The way palm and fingers of each hand lie to the strings: along the
/// fingers, out of the back of the hand.
const LEFT_LIES: [Vec3; 2] = [Vec3::new(0.0321, 0.80, 0.5547), Vec3::new(0.1118, -0.555, 0.80)];
/// How much a finger lying across has to say in where the hand goes: more
/// than the others, because only one place of the hand lets it lie.
const LYING: f32 = 2.0;
/// How much the thumb of the fretting hand has to say in where it goes.
const THUMB: f32 = 0.3;
/// And when a finger lies across.
const THUMB_LOW: f32 = 0.0;
const RIGHT_LIES: [Vec3; 2] = [Vec3::new(0.34, -0.92, -0.14), Vec3::new(-0.10, -0.14, 1.0)];

/// The string of each finger of the plucking hand.
const HOME: [usize; 5] = [4, 2, 1, 0, 0];

fn choose(chords: &[Vec<Note>]) -> Vec<Vec<Placed>> {
    #[derive(Clone)]
    struct State {
        cost: f32,
        from: usize,
        placed: Vec<Placed>,
        hand: u8,
        at: f32,
        /// String, fret and end for each finger; the first may lie across.
        last: [Option<(usize, u8, f32)>; 5],
        rings: [f32; 6],
        /// The first finger lies flat, as far as this string.
        flat: Option<usize>,
        /// The highest string that sounded open since it is where it is.
        open: usize,
    }
    let start = State { cost: 0.0, from: 0, placed: vec![], hand: 1, at: -10.0, last: [None; 5], rings: [0.0; 6], flat: None, open: 9 };
    let mut steps = vec![vec![start]];
    for chord in chords {
        let at = chord[0].at;
        // Every way to have the notes on strings of their own.
        let mut ways: Vec<Vec<(usize, u8)>> = vec![vec![]];
        for n in chord.iter().take(6) {
            ways = ways
                .iter()
                .flat_map(|w| {
                    (0..6).filter_map(move |s| {
                        let fret = n.key.checked_sub(Guitar::OPEN[s])?;
                        (fret <= Guitar::FRETS - 2 && w.iter().all(|o| o.0 != s)).then(|| {
                            let mut w = w.clone();
                            w.push((s, fret));
                            w
                        })
                    })
                })
                .collect();
        }
        ways.retain(|w| {
            let f = || w.iter().map(|w| w.1).filter(|f| *f > 0);
            f().max().unwrap_or(0) <= f().min().unwrap_or(0) + 4
        });
        let mut next: Vec<State> = vec![];
        for (from, s) in steps.last().into_iter().flatten().enumerate() {
            let hurry = (0.35 / (at - s.at).max(0.05)).clamp(0.15, 1.5);
            for way in &ways {
                let mut down: Vec<usize> = (0..way.len()).filter(|i| way[*i].1 > 0).collect();
                // Up the frets, and from the lowest string on each.
                down.sort_by_key(|i| (way[*i].1, 6 - way[*i].0));
                let low = down.first().map(|i| way[*i].1);
                let hands: Vec<u8> = low.map_or(vec![s.hand], |l| (l.saturating_sub(3).max(1)..=l).collect());
                for (hand, barre) in hands.iter().flat_map(|h| [(*h, false), (*h, true)]) {
                    let flat = down.iter().filter(|i| way[**i].1 == hand).count();
                    if barre && flat < 2 {
                        continue;
                    }
                    let mut placed: Vec<Placed> =
                        way.iter().zip(chord).map(|(w, n)| Placed { note: *n, string: w.0, fret: w.1, finger: 0, barre: false, across: w.0 }).collect();
                    let mut cost = 0.6 * hurry * f32::from(hand.abs_diff(s.hand)) + if barre { 0.3 } else { 0.0 };
                    let mut finger = 0;
                    let mut works = true;
                    for i in &down {
                        let fret = way[*i].1;
                        cost += 0.35 + 0.06 * f32::from(fret);
                        if barre && fret == hand {
                            finger = 1;
                            (placed[*i].finger, placed[*i].barre) = (1, true);
                            continue;
                        }
                        let natural = usize::from(fret - hand) + 1;
                        finger = (finger + 1).max(natural);
                        // The little finger reaches one further.
                        if finger > 4 {
                            works = natural == 5 && placed.iter().all(|p| p.finger != 4);
                            finger = 4;
                            cost += 1.5;
                        }
                        cost += 0.8 * (finger - natural.min(4)) as f32 + [0.0, 0.0, 0.0, 0.1, 0.3][finger];
                        // The little one is short.
                        cost += if finger == 4 { 0.4 * way[*i].0 as f32 } else { 0.0 };
                        placed[*i].finger = finger;
                    }
                    if !works {
                        continue;
                    }
                    let mut last = s.last;
                    let mut rings = s.rings;
                    let (mut flat, mut open) = (s.flat, s.open);
                    for p in &mut placed {
                        // A note that still sounds on that string is cut off.
                        if rings[p.string] > at + 0.03 {
                            cost += 2.5;
                        }
                        rings[p.string] = p.note.end();
                        if p.finger == 0 {
                            open = open.min(p.string);
                            // Not under a finger that lies across.
                            let held = s.last[1].is_some_and(|l| l.2 > at + 0.03);
                            if flat.is_some_and(|f| p.string <= f) {
                                cost += if held { 5.0 } else if s.last[1].is_some_and(|l| l.2 > at - 0.12) { 1.5 } else { 0.0 };
                                flat = None;
                            }
                            continue;
                        }
                        if let Some((string, fret, end)) = s.last[p.finger] {
                            let stays = p.finger == 1 && fret == p.fret && end > at - 0.5 && (string == p.string || string.max(p.string) < open);
                            if stays && !p.barre && (flat.is_some() || string != p.string) {
                                // It lies down over both, and has from the start.
                                cost += if flat.is_none_or(|f| p.string > f) { 0.2 } else { 0.0 };
                                p.barre = true;
                            }
                            if p.finger == 1 && !stays {
                                (flat, open) = (None, 9);
                            }
                            let same = fret == p.fret && (string == p.string || p.barre);
                            if same {
                                cost -= 0.4;
                            } else if end > at + 0.03 {
                                cost += 5.0;
                            } else {
                                cost += 0.5 * hurry;
                            }
                        }
                        if p.barre {
                            flat = Some(flat.unwrap_or(0).max(p.string).max(s.last[1].filter(|l| l.1 == p.fret).map_or(0, |l| l.0)));
                        }
                        // Lying across it holds the longest of its notes.
                        let longer = last[p.finger].filter(|l| p.barre && l.1 == p.fret).map_or(0.0, |l| l.2);
                        last[p.finger] = Some((p.string, p.fret, p.note.end().max(longer)));
                    }
                    // Fingers that stay down hold the hand where it is.
                    if hand != s.hand && s.last.iter().enumerate().any(|(f, l)| last[f] == *l && l.is_some_and(|l| l.2 > at + 0.03)) {
                        cost += 2.0;
                    }
                    next.push(State { cost: s.cost + cost, from, placed, hand, at, last, rings, flat, open });
                }
            }
        }
        if next.is_empty() {
            // Not on this instrument: left out.
            let was = steps.last().cloned().unwrap_or_default();
            next = was.into_iter().enumerate().map(|(from, s)| State { from, placed: vec![], ..s }).collect();
        }
        next.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        // Of hands that lie the same only the easiest way there.
        let mut seen = std::collections::HashSet::new();
        next.retain(|s| seen.insert((s.hand, s.flat, s.open, s.last.map(|l| l.filter(|l| l.2 > at + 0.03).map(|l| (l.0, l.1))), s.rings.map(|r| r > at + 0.03))));
        next.truncate(160);
        steps.push(next);
    }
    let (mut out, mut k) = (vec![], 0);
    for s in steps.iter().skip(1).rev() {
        out.push(s[k].placed.clone());
        k = s[k].from;
    }
    out.reverse();
    lie_down(&mut out);
    out
}

/// A first finger that is to lie across lies so from its first note on that
/// fret to its last.
fn lie_down(all: &mut [Vec<Placed>]) {
    let mut run: Vec<(usize, usize)> = vec![];
    let (mut fret, mut open) = (0, 9);
    for i in 0..=all.len() {
        for j in 0..all.get(i).map_or(1, Vec::len) {
            let p = all.get(i).map(|c| c[j]);
            let end = run.iter().map(|(i, j)| all[*i][*j].note.end()).fold(0.0, f32::max);
            if let Some(p) = p.filter(|p| p.finger != 1) {
                if p.finger == 0 {
                    open = open.min(p.string);
                }
                continue;
            }
            // Not over a string that sounded open meanwhile.
            let far = run.iter().map(|(i, j)| all[*i][*j].string).chain(p.map(|p| p.string)).max().unwrap_or(0);
            let one = run.iter().all(|(i, j)| p.is_some_and(|p| all[*i][*j].string == p.string));
            if p.is_none_or(|p| p.fret != fret || p.note.at > end + 0.5 || (far >= open && !one)) {
                let flat = run.iter().any(|(i, j)| all[*i][*j].barre);
                let across = run.iter().map(|(i, j)| all[*i][*j].string).max().unwrap_or(0);
                run.drain(..).for_each(|(i, j)| (all[i][j].barre, all[i][j].across) = (flat, across));
                (fret, open) = (p.map_or(0, |p| p.fret), 9);
            }
            if p.is_some() {
                run.push((i, j));
            }
        }
    }
}

impl Frets {
    pub(crate) fn new(score: &Score, hands: [HandShape; 2]) -> Self {
        let chords = Score::chords(&score.notes, 0.02);
        let chosen = choose(&chords);
        let mut me = Self { hands, left: Default::default(), right: Default::default(), stops: vec![], sets: Track::default(), placed: chosen.concat() };
        let mut used: [f32; 5] = [f32::MIN; 5];
        for placed in chosen.iter().filter(|p| !p.is_empty()) {
            me.fretted(placed);
            // Thumb for the lowest strings, a finger each for the others.
            let mut order: Vec<&Placed> = placed.iter().collect();
            order.sort_by_key(|p| p.string);
            let mut taken = [false; 5];
            for p in order {
                let home = [3, 2, 1, 0, 0, 0][p.string];
                let again = p.note.at - used[home] < 0.22 && home != 0;
                let f = if again && !taken[home % 3 + 1] { home % 3 + 1 } else { home };
                let f = if taken[f] { (0..4).find(|f| !taken[*f]).unwrap_or(0) } else { f };
                taken[f] = true;
                used[f] = p.note.at;
                me.right[f].push(Pluck { at: p.note.at, string: p.string, force: p.note.force });
            }
        }
        for line in &mut me.left {
            for i in 1..line.len() {
                let next = line[i];
                let p = &mut line[i - 1];
                let same = p.fret == next.fret && p.string == next.string && p.barre == next.barre;
                if same && !p.lifts && next.on - p.off < 0.5 {
                    p.off = next.on;
                } else {
                    p.off = p.off.min(next.on - 0.09).max(p.on + 0.02);
                }
            }
        }
        for i in 1..me.stops.len() {
            let next = me.stops[i].at;
            me.stops[i - 1].free = me.stops[i - 1].free.min(next);
        }
        me.sets = Track::new(score.seconds() + 1.0, 0.16, |t| me.set(t));
        me
    }

    fn fretted(&mut self, placed: &[Placed]) {
        // A string that is to sound longer is let go first.
        for p in placed {
            for held in self.left.iter_mut().filter_map(|l| l.last_mut()).filter(|h| h.fret > p.fret && (h.string == p.string || h.barre && h.string > p.string)) {
                (held.off, held.lifts) = (held.off.min(p.note.at - 0.05).max(held.on + 0.02), true);
            }
        }
        let down: Vec<&Placed> = placed.iter().filter(|p| p.finger > 0).collect();
        if down.is_empty() {
            return;
        }
        let at = down[0].note.at;
        let mut goals: [Option<(Vec3, Option<usize>)>; 5] = [None; 5];
        for (f, goal) in goals.iter_mut().enumerate().skip(1) {
            let mine: Vec<&&Placed> = down.iter().filter(|p| p.finger == f).collect();
            if let Some(p) = mine.iter().max_by_key(|p| p.string) {
                let string = if p.barre { p.across } else { p.string };
                let mut spot = Guitar::spot(string, p.fret);
                if f == 4 {
                    // It leans, and is thin.
                    spot.y += 0.0011;
                    spot.z -= 0.0011;
                }
                if f == 3 {
                    spot.z -= 0.0007;
                }
                if p.barre {
                    // Its whole underside is on the strings, not the end.
                    spot += Vec3::new(0.0, PW + 0.0044, 0.0007);
                    let wire = Guitar::fret(p.fret);
                    spot.x = wire + 0.62 * (Guitar::fret(p.fret - 1) - wire);
                }
                let off = mine.iter().map(|p| p.note.end()).fold(0.0, f32::max);
                self.left[f].push(Press { on: at, off, string, fret: p.fret, barre: p.barre, spot, lifts: false });
                *goal = Some((spot, p.barre.then_some(string)));
            } else if let Some(p) = self.left[f].last().filter(|p| p.off > at - 0.02) {
                *goal = Some((p.spot, p.barre.then_some(p.string)));
            }
        }
        // The hand where the fingers that press are at ease, and the others
        // over the frets beside them.
        let h = self.lies(0);
        let known: Vec<(usize, Vec3)> = goals.iter().enumerate().filter_map(|(f, g)| g.map(|g| (f, g.0))).collect();
        let fret = |x: f32| 12.0 * (Guitar::SCALE / x).log2();
        let first = known.iter().map(|(f, p)| fret(p.x) - *f as f32).sum::<f32>() / known.len() as f32;
        let across = known.iter().map(|k| k.1.y).sum::<f32>() / known.len() as f32;
        let (mut sum, mut weight) = (Vec3::ZERO, 0.0);
        for f in 1..5 {
            let x = Guitar::SCALE * (-(first + f as f32) / 12.0).exp2();
            let (to, w, flat) = goals[f].map_or((Vec3::new(x, across, 0.008), 0.15, None), |g| (g.0, if g.1.is_some() { 40.0 } else { 1.0 }, g.1));
            let like = flat.map_or(LEFT[f], lying);
            sum += (to - h * self.hands[0].pad(f, like)) * w;
            weight += w;
        }
        let behind = Guitar::SCALE * (-(first + 1.7) / 12.0).exp2();
        let thumb = if goals.iter().flatten().any(|g| g.1.is_some()) { THUMB_LOW } else { THUMB };
        let (mut tips, mut matters) = ([None; 5], [thumb, 0.0, 0.0, 0.0, 0.0f32]);
        tips[0] = Some(self.behind(behind));
        for (f, goal) in goals.iter().enumerate() {
            if let Some((at, flat)) = goal {
                (tips[f], matters[f]) = (Some(Tip { at: *at, like: flat.map_or(LEFT[f], lying) }), if flat.is_some() { LYING } else { 1.0 });
            }
        }
        // A finger that was down stays only while the others get to theirs.
        let wrist = loop {
            let wrist = self.hands[0].settle(sum / weight, h, &tips, &matters);
            let worst = (1..5).filter_map(|f| Some(self.hands[0].short(f, wrist, h, &tips[f]?))).fold(0.0, f32::max);
            // Nor does it stay when it has to lie down over other strings.
            let lies = |f: usize| {
                tips[f].is_some_and(|tip| {
                    let to = Tip { at: h.inverse() * (tip.at - wrist), ..tip };
                    let c = self.hands[0].chain(f, self.hands[0].reach(f, to));
                    tip.like == LEFT[f] && (h * (c[3] - c[2])).normalize().z > -0.7
                })
            };
            let mut held = (1..5).filter(|f| tips[*f].is_some() && down.iter().all(|p| p.finger != *f));
            let Some(f) = held.find(|f| worst > 0.002 || lies(*f)) else { break wrist };
            (tips[f], matters[f]) = (None, 0.0);
            if let Some(p) = self.left[f].last_mut() {
                (p.off, p.lifts) = (p.off.min(at - 0.05).max(p.on + 0.02), true);
            }
        };
        // The more a finger leans, the more of its pad and not its end is on
        // the string.
        for p in down.iter().filter(|p| !p.barre) {
            let f = p.finger;
            let Some(tip) = &mut tips[f] else { continue };
            let to = Tip { at: h.inverse() * (tip.at - wrist), ..*tip };
            let c = self.hands[0].chain(f, self.hands[0].reach(f, to));
            let lean = 1.0 + (h * (c[3] - c[2])).normalize().z;
            tip.at.y += (2.5 * lean).min(1.0) * PW;
            if let Some(press) = self.left[f].last_mut() {
                press.spot = tip.at;
            }
        }
        let wrist = self.hands[0].settle(wrist, h, &tips, &matters);
        let free = known.iter().filter_map(|(f, _)| self.left[*f].last()).map(|p| p.off).fold(0.0, f32::max);
        let before = self.placed.iter().map(|p| p.note.at).filter(|t| *t < at - 0.01).fold(f32::MIN, f32::max);
        self.stops.push(Stop { at, before, free, wrist, behind, thumb });
    }

    fn behind(&self, x: f32) -> Tip {
        Tip { at: Vec3::new(x, -0.020, -0.0250), like: LEFT[0] }
    }

    fn lies(&self, hand: usize) -> bevy_math::Quat {
        let [f, b] = [LEFT_LIES, RIGHT_LIES][hand];
        hand_turn(self.hands[hand].side, f, b)
    }

    fn stop(&self, t: f32) -> Option<Stop> {
        let n = self.stops.partition_point(|s| s.at <= t);
        let b = self.stops.get(n);
        let Some(a) = n.checked_sub(1).map(|i| self.stops[i]) else {
            return b.copied();
        };
        let Some(b) = b else { return Some(a) };
        let far = a.wrist.distance(b.wrist);
        let need = (0.14 + 0.9 * far).min(b.at - a.at);
        let to = b.at - 0.05;
        let from = a.free.min(to - need).max(a.at).max(b.before + 0.06);
        let u = ease((t - from) / (to - from).max(0.03));
        Some(Stop { wrist: a.wrist.lerp(b.wrist, u), behind: a.behind + (b.behind - a.behind) * u, ..a })
    }

    /// When the fretting hand has to be where.
    pub(crate) fn stops(&self) -> Vec<f32> {
        self.stops.iter().map(|s| s.at).collect()
    }

    pub(crate) fn shift(&mut self, by: &[Vec3]) {
        self.stops.iter_mut().zip(by).for_each(|(s, by)| s.wrist += *by);
    }

    /// The first way to hold an idle finger, from its ease on, whose tip is
    /// clear of the strings: `high` says how far that is over them.
    fn clear(&self, f: usize, high: impl Fn(Bend) -> f32) -> Bend {
        let mix = |a: Bend, b: Bend, u: f32| -> Bend { std::array::from_fn(|i| a[i] + (b[i] - a[i]) * u) };
        let up = [LEFT[f][0], -0.20, 0.85, 0.40];
        let bend = |u: f32| if u < 1.0 { mix(LEFT[f], up, u) } else { mix(up, AWAY, u - 1.0) };
        if high(LEFT[f]) >= CLEAR {
            return LEFT[f];
        }
        const STEPS: usize = 16;
        let at = |i: usize| 2.0 * i as f32 / STEPS as f32;
        let Some(i) = (1..=STEPS).find(|i| high(bend(at(*i))) >= CLEAR) else { return bend(1.0) };
        let (mut a, mut b) = (at(i - 1), at(i));
        for _ in 0..8 {
            let m = 0.5 * (a + b);
            if high(bend(m)) >= CLEAR { b = m } else { a = m }
        }
        bend(b)
    }

    /// The middle of the fingertips at ease.
    fn pivot(&self, hand: usize) -> Vec3 {
        (1..5).map(|f| self.hands[hand].pad(f, [LEFT, RIGHT][hand][f])).sum::<Vec3>() / 4.0
    }

    /// Both hands at `t`, in the guitar's axes.
    pub(crate) fn hand(&self, hand: usize, t: f32) -> HandAt {
        let turn = self.lies(hand);
        if hand == 1 {
            return self.plucks(t, turn);
        }
        let rest = Stop { at: 0.0, before: 0.0, free: 0.0, wrist: Vec3::new(0.55, -0.12, 0.02), behind: 0.56, thumb: THUMB };
        let at = |t: f32| self.stop(t).unwrap_or(rest);
        let wrist = smooth(t, 0.05, |t| at(t).wrist);
        let behind = smooth(t, 0.12, |t| Vec3::X * at(t).behind).x;
        let (mut tips, mut matters) = ([None; 5], [at(t).thumb, 0.0, 0.0, 0.0, 0.0f32]);
        // The thumb is against the back of the neck.
        tips[0] = Some(self.behind(behind));
        for (f, tip) in tips.iter_mut().enumerate().skip(1) {
            let easy = wrist + turn * self.hands[0].pad(f, LEFT[f]);
            // From a low hand they lift from the knuckle, still curled, and
            // stretch out only when that is not enough.
            let mut like = self.clear(f, |b| (wrist + turn * self.hands[0].pad(f, b)).z);
            let mut now = wrist + turn * self.hands[0].pad(f, like);
            now.z = now.z.min(easy.z.clamp(0.007, 0.022).max(CLEAR));
            let line = &self.left[f];
            let n = line.partition_point(|p| p.on - 0.035 <= t);
            let mut go = |p: &Press, share: f32, up: f32| {
                now = now.lerp(p.spot + Vec3::Z * up, share);
                matters[f] = matters[f].max(if p.barre { LYING } else { 1.0 } * ease((t - p.on + 0.10) / 0.07) * (1.0 - ease((t - p.off + 0.04) / 0.05)));
                if p.barre {
                    like = std::array::from_fn(|i| like[i] + (lying(p.string)[i] - like[i]) * share);
                } else {
                    like = std::array::from_fn(|i| like[i] + (LEFT[f][i] - like[i]) * share);
                }
            };
            if let Some(p) = n.checked_sub(1).map(|i| &line[i]) {
                go(p, 1.0 - ease((t - p.off - 0.02) / 0.14), 0.010 * ease((t - p.off) / 0.08));
            }
            if let Some(p) = line.get(n) {
                let before = n.checked_sub(1).map_or(f32::MIN, |i| line[i].off + 0.02);
                let ready = (p.on - 0.035 - before).clamp(0.03, 0.22);
                let u = (t - p.on + 0.035 + ready) / ready;
                go(p, ease(u / 0.8), 0.009 * (1.0 - ease((u - 0.6) / 0.4)));
            }
            *tip = Some(Tip { at: now, like });
        }
        HandAt { wrist, turn, tips, matters, pivot: self.pivot(0) }
    }

    /// How far the plucking hand is off its home, for the strings it plays.
    fn set(&self, t: f32) -> Vec3 {
        let mut y = 0.0;
        for (line, home) in self.right.iter().zip(HOME).take(4) {
            let n = line.partition_point(|p| p.at < t);
            if let Some(p) = line.get(n).or(line.last()) {
                y += 0.25 * (Guitar::string(p.string, 0.14) - Guitar::string(home, 0.14));
            }
        }
        Vec3::Y * y
    }

    fn plucks(&self, t: f32, turn: bevy_math::Quat) -> HandAt {
        const AT: [f32; 5] = [0.140, 0.146, 0.134, 0.123, 0.112];
        let shape = &self.hands[1];
        let over = |f: usize, s: usize| {
            let side = if f == 0 { 0.005 } else { -0.005 };
            Vec3::new(AT[f], Guitar::string(s, AT[f]) + side, 0.0035)
        };
        // The hand goes along with the strings it plays, half of the way.
        let set = self.sets.at(t);
        let mut wrist = Vec3::ZERO;
        for f in 1..4 {
            wrist += (over(f, HOME[f]) - turn * shape.pad(f, RIGHT[f])) / 3.0;
        }
        // And close enough for the thumb to get to the low strings.
        wrist += set * 0.6 + Vec3::new(0.010, -0.005, -0.008);
        let mut tips = [None; 5];
        for f in 0..5 {
            let line = &self.right[f];
            let way = if f == 0 { Vec3::new(0.45, -0.75, 0.48) } else { Vec3::new(0.0, 0.80, 0.60) };
            let n = line.partition_point(|p| p.at <= t);
            let (was, is) = (n.checked_sub(1).map(|i| line[i]), line.get(n).copied());
            let mut at = if f == 4 {
                // The little finger goes along with its neighbour.
                wrist + turn * shape.pad(4, RIGHT[4])
            } else {
                over(f, is.or(was).map_or(HOME[f], |p| p.string))
            };
            if let Some(p) = was {
                let since = t - p.at;
                let far = 0.010 + 0.012 * p.force;
                let out = if since < 0.05 { (since / 0.05 * std::f32::consts::FRAC_PI_2).sin() } else { 1.0 };
                let through = over(f, p.string).with_z(0.0) + way * (0.004 + far * out);
                at = through.lerp(at, ease((since - 0.05) / 0.17));
                wrist.z += 0.0015 * p.force * (-(since / 0.08).powi(2)).exp();
            }
            if let Some(p) = is {
                // On the string a little before it is let go.
                let left = p.at - t;
                let string = over(f, p.string).with_z(0.0);
                let on = string + way * 0.004 * ease(1.0 - left / 0.025);
                at = at.lerp(on, ease((0.105 - left) / 0.065));
            }
            tips[f] = Some(Tip { at, like: RIGHT[f] });
        }
        HandAt { wrist, turn, tips, matters: [0.0; 5], pivot: self.pivot(1) }
    }

    /// String, seconds since it was plucked and how hard, for strings that
    /// swing; and the fret it is held at.
    pub(crate) fn swing(&self, t: f32) -> [Option<(f32, f32, u8)>; 6] {
        let mut out = [None; 6];
        for p in self.placed.iter().filter(|p| p.note.at <= t && t < p.note.end()) {
            out[p.string] = Some((t - p.note.at, p.note.force, p.fret));
        }
        out
    }

    /// When, key, string (0 the highest), fret, finger (0 open).
    pub(crate) fn fingering(&self) -> Vec<(f32, u8, usize, u8, usize)> {
        self.placed.iter().map(|p| (p.note.at, p.note.key, p.string, p.fret, p.finger)).collect()
    }

    /// Where the fretting hand is about to go, and how far that is.
    pub(crate) fn busy(&self, t: f32) -> (Vec3, f32) {
        let n = self.stops.partition_point(|s| s.at < t);
        let Some(s) = self.stops.get(n).or(self.stops.last()) else {
            return (Vec3::X * 0.5, 0.0);
        };
        let far = n.checked_sub(1).map_or(0.0, |i| self.stops[i].wrist.distance(s.wrist));
        (Vec3::new(s.behind, 0.0, 0.0), far)
    }
}
