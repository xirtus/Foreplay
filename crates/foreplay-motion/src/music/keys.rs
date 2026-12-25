// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Playing the piano: which finger takes which key, and where the hands are.
//!
//! Fingers are chosen as pianists choose them, by what is easy between any
//! two fingers (the spans of Parncutt and others 1997, "An ergonomic model of
//! keyboard fingering for melodic fragments"), over the whole piece at once.

use super::fingers::{Bend, HandShape, Tip};
use super::score::{Note, Score};
use super::{HandAt, hand_turn, smooth};
use crate::limbs::ease;
use bevy_math::Vec3;

/// A keyboard, seen from whoever sits at it: they look along +Z, low notes
/// are on their left (+X).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piano {
    /// Top of the white keys, metres off the floor.
    pub top: f32,
    /// The front edge of the keys, ahead of the hips.
    pub front: f32,
}

impl Piano {
    pub const WHITE: f32 = 0.0235;
    /// How long the keys are that one sees.
    pub const LONG: f32 = 0.150;
    /// Where the black keys start behind the front edge, how high they stand.
    pub const BLACK: f32 = 0.050;
    pub const RAISED: f32 = 0.0115;
    /// How far a key goes down.
    pub const DIP: f32 = 0.010;
    pub const KEYS: std::ops::RangeInclusive<u8> = 21..=108;

    #[must_use]
    pub fn is_black(key: u8) -> bool {
        matches!(key % 12, 1 | 3 | 6 | 8 | 10)
    }

    /// The middle of a key, to the left of the player's middle.
    #[must_use]
    pub fn across(key: u8) -> f32 {
        const PLACE: [f32; 12] = [0.0, 0.42, 1.0, 1.58, 2.0, 3.0, 3.40, 4.0, 4.5, 5.0, 5.60, 6.0];
        // The player's middle is between E and F above middle C.
        let whites = f32::from(key / 12) * 7.0 + PLACE[usize::from(key % 12)];
        (5.0 * 7.0 + 2.5 - whites) * Self::WHITE
    }

    /// Where a finger goes down on a key `deep` behind the front edge: white
    /// keys are narrow and out of the middle between the black ones.
    #[must_use]
    pub fn touch(key: u8, deep: f32) -> f32 {
        let inside = ease((deep - Self::BLACK + 0.014) / 0.012);
        let [low, high] = Self::room(key);
        Self::across(key) - if Self::is_black(key) { 0.0 } else { 0.5 * (low + high) * inside }
    }

    /// From where to where a white key is free behind the front of the black
    /// ones, off its middle, high notes up.
    #[must_use]
    pub fn room(key: u8) -> [f32; 2] {
        let to = |k: Option<u8>, side: f32| match k {
            Some(k) if Self::is_black(k) => (Self::across(key) - Self::across(k)).abs() - 0.0048,
            _ => 0.5 * Self::WHITE,
        } * side;
        [to(key.checked_sub(1), -1.0), to(key.checked_add(1), 1.0)]
    }

    /// The highest thing at a place on the keyboard, going up to the black
    /// keys over a few millimetres.
    fn surface(&self, x: f32, z: f32) -> f32 {
        let whites = (2.5 - x / Self::WHITE) + 35.0;
        let near = (whites / 7.0).floor() as i32 * 12;
        let side = (near - 1..near + 12)
            .filter(|k| (0..128).contains(k) && Self::is_black(*k as u8))
            .map(|k| (x - Self::across(k as u8)).abs())
            .fold(f32::MAX, f32::min);
        let over = |d: f32, from: f32| ease(1.0 - (d - from) / 0.007);
        self.top + Self::RAISED * over(side, 0.007) * over(self.front + Self::BLACK - z, 0.0)
    }
}

/// How a hand lies on the keys when nothing is asked of it.
const LIKE: [Bend; 5] = [
    [0.08, -0.52, 1.10, 0.30],
    [0.10, 0.41, 0.76, 0.45],
    [0.0, 0.49, 0.82, 0.47],
    [-0.09, 0.45, 0.76, 0.45],
    [-0.20, 0.33, 0.56, 0.37],
];

/// Most a finger's key moves before and after a note, seconds.
const DOWN: f32 = 0.045;
const UP: f32 = 0.060;

#[derive(Clone, Copy, Debug)]
struct Press {
    on: f32,
    off: f32,
    key: u8,
    force: f32,
    spot: Vec3,
}

impl Press {
    /// How far the fingertip is above the key at rest; less than nothing is
    /// how far the key is down.
    fn height(&self, t: f32) -> f32 {
        let ready = 0.008 + 0.014 * self.force;
        if t < self.on {
            let u = ((t - self.on + DOWN) / DOWN).clamp(0.0, 1.0);
            ready - (ready + Piano::DIP) * u * u
        } else if t < self.off {
            -Piano::DIP
        } else {
            let u = ease((t - self.off) / UP);
            -Piano::DIP + (Piano::DIP + 0.010) * u
        }
    }
}

/// Where a hand is when something starts, and from when it may go on.
#[derive(Clone, Copy, Debug)]
struct Stop {
    at: f32,
    free: f32,
    wrist: Vec3,
    force: f32,
}

/// Both hands of somebody who plays a piece.
#[derive(Clone, Debug)]
pub(crate) struct Keys {
    pub(crate) piano: Piano,
    hands: [HandShape; 2],
    /// Left and right, thumb first.
    lines: [[Vec<Press>; 5]; 2],
    stops: [Vec<Stop>; 2],
    /// What a hand turns out by when it goes out.
    shoulders: [f32; 2],
}

/// Comfortable and relaxed spans in semitones between two fingers.
fn spans(a: usize, b: usize) -> [f32; 6] {
    match (a, b) {
        (0, 1) => [-5.0, -3.0, 1.0, 5.0, 8.0, 10.0],
        (0, 2) => [-4.0, -2.0, 3.0, 7.0, 10.0, 12.0],
        (0, 3) => [-3.0, -1.0, 5.0, 9.0, 12.0, 14.0],
        (0, 4) => [-1.0, 1.0, 7.0, 11.0, 13.0, 15.0],
        (1, 2) => [1.0, 1.0, 1.0, 2.0, 3.0, 5.0],
        (1, 3) => [1.0, 1.0, 3.0, 4.0, 5.0, 7.0],
        (1, 4) => [2.0, 2.0, 5.0, 6.0, 8.0, 10.0],
        (2, 3) => [1.0, 1.0, 1.0, 2.0, 2.0, 4.0],
        (2, 4) => [1.0, 1.0, 3.0, 4.0, 5.0, 7.0],
        _ => [1.0, 1.0, 1.0, 2.0, 3.0, 5.0],
    }
}

/// What it costs to have two keys `d` semitones apart under two fingers.
fn stretch(a: usize, b: usize, d: f32) -> f32 {
    let (a, b, d) = if a < b { (a, b, d) } else { (b, a, -d) };
    let [least, near, from, to, far, most] = spans(a, b);
    let out = |lo: f32, hi: f32| (lo - d).max(d - hi).max(0.0);
    out(from, to) + 2.0 * out(near, far) + 10.0 * out(least, most)
}

/// Fingers for a hand's chords, thumb = 0. `side` is 1 for the left hand.
fn choose(chords: &[Vec<Note>], side: f32) -> Vec<Vec<usize>> {
    #[derive(Clone)]
    struct State {
        cost: f32,
        from: usize,
        fingers: Vec<usize>,
        /// Key and end of what each finger did last, and whether it was in
        /// the chord before.
        last: [Option<(u8, f32, f32)>; 5],
    }
    // The thumb is to the inside: up for the left hand, down for the right.
    let way = |k: u8| -side * f32::from(k);
    let mut steps: Vec<Vec<State>> = vec![vec![State { cost: 0.0, from: 0, fingers: vec![], last: [None; 5] }]];
    for chord in chords {
        let at = chord[0].at;
        // From the thumb's side out.
        let mut order: Vec<usize> = (0..chord.len()).collect();
        order.sort_by(|a, b| way(chord[*a].key).total_cmp(&way(chord[*b].key)));
        order.truncate(5);
        let mut next: Vec<State> = vec![];
        for (from, s) in steps.last().into_iter().flatten().enumerate() {
            let held: Vec<bool> = s.last.iter().map(|l| l.is_some_and(|l| l.1 > at + 0.03)).collect();
            for mask in 0u32..32 {
                if mask.count_ones() as usize != order.len() {
                    continue;
                }
                let picks: Vec<usize> = (0..5).filter(|f| mask >> f & 1 == 1).collect();
                let mut cost = 0.0;
                for (n, f) in order.iter().zip(&picks) {
                    let key = chord[*n].key;
                    if held[*f] && s.last[*f].is_some_and(|l| l.0 != key) {
                        cost += 40.0;
                    }
                    cost += [0.0, 0.0, 0.0, 0.5, 0.4][*f];
                    if Piano::is_black(key) {
                        cost += [1.6, 0.0, 0.0, 0.0, 0.6][*f];
                    }
                    for (m, g) in order.iter().zip(&picks) {
                        if g > f {
                            cost += stretch(*f, *g, way(chord[*m].key) - way(key));
                        }
                    }
                    for (g, l) in s.last.iter().enumerate() {
                        let Some((k, end, start)) = *l else { continue };
                        let d = way(key) - way(k);
                        if held[g] {
                            if g != *f {
                                cost += stretch(g, *f, d);
                            }
                            continue;
                        }
                        // Long ago is long forgotten.
                        let hurry = (0.30 / (at - start).max(0.02)).min(1.5) * if end > at - 0.6 { 1.0 } else { 0.3 };
                        if start < at - 1.2 {
                            continue;
                        }
                        cost += hurry
                            * if g == *f {
                                if d == 0.0 { 0.0 } else { 3.0 + 0.5 * d.abs() }
                            } else {
                                0.7 * stretch(g, *f, d)
                            };
                    }
                }
                let mut last = s.last;
                for (n, f) in order.iter().zip(&picks) {
                    last[*f] = Some((chord[*n].key, chord[*n].end(), at));
                }
                let mut fingers = vec![5; chord.len()];
                order.iter().zip(&picks).for_each(|(n, f)| fingers[*n] = *f);
                next.push(State { cost: s.cost + cost, from, fingers, last });
            }
        }
        next.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        next.truncate(48);
        steps.push(next);
    }
    let mut out = vec![];
    let mut k = 0;
    for s in steps.iter().skip(1).rev() {
        out.push(s[k].fingers.clone());
        k = s[k].from;
    }
    out.reverse();
    out
}

/// Which hand takes which note when the music does not say.
fn share(notes: &[Note]) -> Vec<u8> {
    let mut centre = [48.0f32, 72.0];
    let mut out = vec![];
    for chord in Score::chords(notes, 0.03) {
        let mut keys: Vec<f32> = chord.iter().map(|n| f32::from(n.key)).collect();
        keys.sort_by(f32::total_cmp);
        let cost = |cut: usize| {
            let (l, r) = keys.split_at(cut);
            let wide = |k: &[f32]| k.last().map_or(0.0, |b| (b - k[0] - 12.0).max(0.0) * 20.0);
            l.iter().map(|k| (k - centre[0]).abs()).sum::<f32>() + r.iter().map(|k| (k - centre[1]).abs()).sum::<f32>() + wide(l) + wide(r)
        };
        let cut = (0..=keys.len()).min_by(|a, b| cost(*a).total_cmp(&cost(*b))).unwrap_or(0);
        for (hand, part) in [&keys[..cut], &keys[cut..]].into_iter().enumerate() {
            if !part.is_empty() {
                let mean = part.iter().sum::<f32>() / part.len() as f32;
                centre[hand] += 0.4 * (mean - centre[hand]);
            }
        }
        out.extend(chord.iter().map(|n| u8::from(cut == 0 || f32::from(n.key) > keys[cut - 1])));
    }
    out
}

impl Keys {
    pub(crate) fn new(piano: Piano, score: &Score, hands: [HandShape; 2], shoulders: [f32; 2]) -> Self {
        let notes: Vec<Note> = score.notes.iter().copied().filter(|n| Piano::KEYS.contains(&n.key)).collect();
        let parts = share(&notes);
        let mut me = Self { piano, hands, lines: Default::default(), stops: Default::default(), shoulders };
        for hand in 0..2 {
            let mine: Vec<Note> = notes.iter().zip(&parts).filter(|(n, p)| usize::from(n.hand.unwrap_or(**p).min(1)) == hand).map(|(n, _)| *n).collect();
            let chords = Score::chords(&mine, 0.03);
            let fingers = choose(&chords, [1.0, -1.0][hand]);
            for (i, (chord, now)) in chords.iter().zip(&fingers).enumerate() {
                // It lies ready for what comes next as well.
                let soon: Vec<(usize, u8)> = chords
                    .iter()
                    .zip(&fingers)
                    .skip(i + 1)
                    .take_while(|(c, _)| c[0].at < chord[0].at + 0.35)
                    .flat_map(|(c, f)| f.iter().copied().zip(c.iter().map(|n| n.key)))
                    .filter(|(f, _)| *f < 5)
                    .collect();
                let end = chord.iter().map(Note::end).fold(0.0, f32::max);
                let within = chords.iter().skip(i + 1).take_while(|c| c[0].at < end - 0.05).flatten().any(|n| Piano::is_black(n.key));
                me.stop(hand, chord, now, &soon, within);
            }
            // A finger leaves in time for its next key.
            for line in &mut me.lines[hand] {
                for i in 1..line.len() {
                    let next = line[i].on;
                    let early = if line[i].key == line[i - 1].key { 0.10 } else { 0.08 };
                    let p = &mut line[i - 1];
                    p.off = p.off.min(next - early).max(p.on + 0.02);
                }
            }
            for i in 1..me.stops[hand].len() {
                let next = me.stops[hand][i].at;
                let far = me.stops[hand][i].wrist.distance(me.stops[hand][i - 1].wrist);
                let s = &mut me.stops[hand][i - 1];
                s.free = s.free.min(next);
                // Before a leap every key is let go; the pedal holds the sound.
                let leaves = next - 0.10 - 0.6 * far;
                if far > 0.08 {
                    for p in me.lines[hand].iter_mut().flatten().filter(|p| p.on < next - 0.01) {
                        p.off = p.off.min(leaves - 0.03).max(p.on + 0.04).min(p.off);
                    }
                }
            }
        }
        me
    }

    /// Fingers, and the wrist that suits them.
    fn stop(&mut self, hand: usize, chord: &[Note], fingers: &[usize], soon: &[(usize, u8)], within: bool) {
        let at = chord[0].at;
        // What the hand has down already stays under it.
        let mut keys: Vec<(usize, u8)> = (0..5)
            .filter(|f| !fingers.contains(f))
            .filter_map(|f| self.lines[hand][f].last().filter(|p| p.off > at + 0.03).map(|p| (f, p.key)))
            .collect();
        let new: Vec<(usize, u8)> = fingers.iter().zip(chord).filter(|(f, _)| **f < 5).map(|(f, n)| (*f, n.key)).collect();
        keys.extend(&new);
        if keys.is_empty() {
            return;
        }
        let (front, top) = (self.piano.front, self.piano.top);
        // What it just played and is about to play has a say in where it
        // lies, as far as that is near.
        let mean = keys.iter().map(|k| Piano::across(k.1)).sum::<f32>() / keys.len() as f32;
        let mut near: Vec<(usize, u8)> = vec![];
        let before = (0..5).filter_map(|f| self.lines[hand][f].last().filter(|p| p.off > at - 0.24).map(|p| (f, p.key)));
        for (f, k) in before.chain(soon.iter().copied()) {
            if keys.iter().chain(&near).all(|o| o.0 != f && o.1 != k) && (Piano::across(k) - mean).abs() < 0.10 {
                near.push((f, k));
            }
        }
        let votes: Vec<(usize, u8, f32)> = keys.iter().map(|k| (k.0, k.1, 1.0)).chain(near.iter().map(|k| (k.0, k.1, 0.43))).collect();
        let all: f32 = votes.iter().map(|v| v.2).sum();
        let mut x = mean;
        let mut z = 0.0;
        let range = |f: usize, key: u8, inside: bool| {
            if Piano::is_black(key) {
                [front + Piano::BLACK + if f == 0 { 0.0045 } else { 0.012 }, front + Piano::BLACK + 0.055]
            } else {
                [front + if f == 0 { 0.006 } else { 0.014 }, front + if inside { 0.09 } else { 0.04 }]
            }
        };
        // It goes in between the black keys only with one of them to play,
        // now or while this is held.
        let inside = keys.iter().any(|k| Piano::is_black(k.1)) || (within && near.iter().any(|k| Piano::is_black(k.1) && soon.contains(k)));
        let mut like = [Vec3::ZERO; 5];
        for _ in 0..4 {
            let h = hand_turn(self.hands[hand].side, self.ahead(hand, x), Vec3::Y);
            like = std::array::from_fn(|f| h * self.hands[hand].pad(f, LIKE[f]));
            x = votes.iter().map(|(f, k, w)| (Piano::across(*k) - like[*f].x) * w).sum::<f32>() / all;
            // The middle finger lies on the front of the white keys, and the
            // hand goes in as far as it takes.
            z = front + 0.034 - like[2].z;
            for _ in 0..12 {
                let push: f32 = votes
                    .iter()
                    .map(|(f, k, w)| {
                        let [a, b] = range(*f, *k, inside);
                        let tip = z + like[*f].z;
                        (tip.clamp(a, b) - tip) * w
                    })
                    .sum();
                z += push / all;
            }
        }
        let low = like[1..4].iter().map(|n| n.y).sum::<f32>() / 3.0;
        let mut wrist = Vec3::new(x, top - low + if inside { 0.006 } else { 0.0 }, z);
        // What the hand can't hold any longer the pedal does.
        let h = hand_turn(self.hands[hand].side, self.ahead(hand, x), Vec3::Y);
        loop {
            let (mut tips, mut matters) = ([None; 5], [0.0f32; 5]);
            for (f, k) in &keys {
                let [a, b] = range(*f, *k, inside);
                let up = if Piano::is_black(*k) { Piano::RAISED } else { 0.0 };
                let deep = (z + like[*f].z).clamp(a, b);
                let at = Vec3::new(Piano::touch(*k, deep - front), top + up - Piano::DIP, deep);
                (tips[*f], matters[*f]) = (Some(Tip { at, like: LIKE[*f] }), 1.0);
            }
            let there = self.hands[hand].settle(wrist, h, &tips, &matters);
            let held = keys.iter().position(|k| !new.contains(k));
            let spread = |i: usize| {
                let (f, _) = keys[i];
                tips[f].is_some_and(|tip| self.hands[hand].reach(f, Tip { at: h.inverse() * (tip.at - there), ..tip })[0].abs() > 0.28)
            };
            let worst = (0..5).filter_map(|f| Some(self.hands[hand].short(f, there, h, &tips[f]?))).fold(0.0, f32::max);
            match held {
                Some(i) if worst > 0.0005 || (keys[i].0 > 0 && spread(i)) => {
                    let f = keys[i].0;
                    if let Some(p) = self.lines[hand][f].last_mut() {
                        p.off = p.off.min(at - 0.097).max(p.on + 0.02);
                    }
                    // The hand lies better without it.
                    return self.stop(hand, chord, fingers, soon, within);
                }
                _ => {
                    wrist = there;
                    break;
                }
            }
        }
        for (f, n) in fingers.iter().zip(chord).filter(|(f, _)| **f < 5) {
            let [a, b] = range(*f, n.key, inside);
            let deep = (z + like[*f].z).clamp(a, b);
            let spot = Vec3::new(Piano::touch(n.key, deep - front), top + if Piano::is_black(n.key) { Piano::RAISED } else { 0.0 }, deep);
            self.lines[hand][*f].push(Press { on: n.at, off: (n.end() - 0.03).max(n.at + 0.08), key: n.key, force: n.force, spot });
        }
        let force = chord.iter().map(|n| n.force).fold(0.0, f32::max);
        let free = chord.iter().map(Note::end).fold(0.0, f32::max);
        self.stops[hand].push(Stop { at, free, wrist, force });
    }

    /// The way the fingers point with the hand so far out.
    fn ahead(&self, hand: usize, x: f32) -> Vec3 {
        let out = (x - self.shoulders[hand]).atan2(0.42) * 0.55;
        Vec3::new(out.sin(), -0.05, out.cos())
    }

    /// The wrist on its way from stop to stop.
    fn wrist(&self, hand: usize, t: f32) -> Vec3 {
        let stops = &self.stops[hand];
        let Some(first) = stops.first() else {
            return Vec3::ZERO;
        };
        let n = stops.partition_point(|s| s.at <= t);
        if n == 0 {
            return first.wrist;
        }
        let a = &stops[n - 1];
        let Some(b) = stops.get(n) else {
            return a.wrist;
        };
        // Steps flow; for a leap the hand stays as long as it can.
        let far = a.wrist.distance(b.wrist);
        let need = (0.10 + 0.6 * far).min(b.at - a.at);
        // With time to spare it stays until its keys are done as well.
        let spare = ease((b.at - a.at - 0.25) / 0.20);
        let leap = ((far - 0.05) / 0.04).clamp(0.0, 1.0);
        let stays = leap.max(spare);
        // The key is all the way down before the hand goes on.
        let first = (0.41 * (b.at - a.at)).min(0.10);
        let from = a.at + first.max((a.free.min(b.at - need) - a.at).max(0.0) * stays);
        let to = b.at - 0.03 * leap;
        let u = ((t - from) / (to - from).max(0.02)).clamp(0.0, 1.0);
        a.wrist.lerp(b.wrist, ease(u)) + Vec3::Y * ((0.14 * far).min(0.05) * leap * 4.0 * u * (1.0 - u))
    }

    /// When a hand has to be where.
    pub(crate) fn stops(&self, hand: usize) -> Vec<f32> {
        self.stops[hand].iter().map(|s| s.at).collect()
    }

    pub(crate) fn shift(&mut self, hand: usize, by: &[Vec3]) {
        self.stops[hand].iter_mut().zip(by).for_each(|(s, by)| s.wrist += *by);
    }

    /// Both hands at `t`.
    pub(crate) fn hand(&self, hand: usize, t: f32) -> Option<HandAt> {
        if self.stops[hand].is_empty() {
            return None;
        }
        let mut wrist = smooth(t, 0.035, |t| self.wrist(hand, t));
        // The arm gives weight: up a little before a strong note, down in it.
        let stops = &self.stops[hand];
        let near = stops.partition_point(|s| s.at < t - 0.3);
        for s in stops[near..].iter().take_while(|s| s.at < t + 0.3) {
            let d = (t - s.at) / 0.11;
            wrist.y -= 0.007 * s.force * (d + 0.5) * (-d * d).exp();
        }
        let h = hand_turn(self.hands[hand].side, self.ahead(hand, wrist.x), Vec3::Y);
        let (mut tips, mut matters) = ([None; 5], [0.0f32; 5]);
        for (f, tip) in tips.iter_mut().enumerate() {
            let easy = wrist + h * self.hands[hand].pad(f, LIKE[f]);
            let (at, share) = self.tip(hand, f, t, h, easy);
            (*tip, matters[f]) = (Some(Tip { at, like: LIKE[f] }), share);
        }
        let pivot = (1..5).map(|f| self.hands[hand].pad(f, LIKE[f])).sum::<Vec3>() / 4.0;
        Some(HandAt { wrist, turn: h, tips, matters, pivot })
    }

    /// Where a fingertip is, `easy` where it is when nothing is asked of it,
    /// and how much that matters.
    fn tip(&self, hand: usize, f: usize, t: f32, turn: bevy_math::Quat, easy: Vec3) -> (Vec3, f32) {
        let over = |p: Vec3, up: f32| p.with_y((self.piano.surface(p.x, p.z) + up).max(p.y.min(self.piano.top + 0.03)));
        // A thumb at rest may hang in front of the keys; it does not curl to
        // stay on them, and lifts from its root.
        let easy = if f == 0 {
            let up = over(easy, 0.011).y - easy.y;
            easy + turn * (self.hands[hand].pad(0, [LIKE[0][0] - (up / 0.075).clamp(0.0, 0.6), LIKE[0][1], LIKE[0][2], LIKE[0][3]]) - self.hands[hand].pad(0, LIKE[0]))
        } else {
            easy.with_z(easy.z.max(self.piano.front + 0.008))
        };
        // Lifted, a finger goes ahead as well as up: it stretches, and does
        // not curl under itself.
        let rise = |z: f32| (over(easy.with_z(z), 0.011).y - easy.y).max(0.0);
        let ahead = if f == 0 { 0.0 } else { 0.8 };
        let mut at = easy.with_z(easy.z + ahead * rise(easy.z + ahead * rise(easy.z)));
        at = over(at, 0.011);
        let mut matters: f32 = 0.0;
        let line = &self.lines[hand][f];
        let n = line.partition_point(|p| p.on - DOWN <= t);
        // Away over the keys, not through the black ones.
        let mut go = |p: &Press, share: f32, h: f32| {
            if share <= 0.0 {
                return;
            }
            // The hand is there for what is down, or just about to be.
            matters = matters.max(ease((t - p.on + 0.08) / 0.07) * (1.0 - ease((t - p.off + 0.04) / 0.05)));
            let on = p.spot + Vec3::Y * h;
            let mid = at.lerp(on, share);
            at = if h < 0.0 && share >= 1.0 { on } else { mid.with_y(mid.y.max(self.piano.surface(mid.x, mid.z) + h.min(0.004))) };
        };
        if let Some(p) = n.checked_sub(1).map(|i| &line[i]) {
            go(p, 1.0 - ease((t - p.off - 0.03) / 0.15), p.height(t));
        }
        if let Some(p) = line.get(n) {
            let before = n.checked_sub(1).map_or(f32::MIN, |i| line[i].off + 0.03);
            let ready = (p.on - DOWN - before).clamp(0.03, 0.20);
            go(p, ease((t - p.on + DOWN + ready) / ready), p.height(t));
        }
        (at, matters)
    }

    /// How far every key is down, metres, from the lowest on.
    pub(crate) fn down(&self, t: f32, out: &mut Vec<f32>) {
        out.clear();
        out.resize(88, 0.0);
        for line in self.lines.iter().flatten() {
            let n = line.partition_point(|p| p.on - DOWN <= t);
            for p in &line[n.saturating_sub(2)..n] {
                let k = usize::from(p.key - 21);
                out[k] = out[k].max(-p.height(t));
            }
        }
    }

    /// Finger (thumb 1) and hand of every note, in order: for those who learn.
    pub(crate) fn fingering(&self) -> Vec<(f32, u8, usize, usize)> {
        let mut out: Vec<(f32, u8, usize, usize)> = vec![];
        for (hand, lines) in self.lines.iter().enumerate() {
            for (f, line) in lines.iter().enumerate() {
                out.extend(line.iter().map(|p| (p.on, p.key, hand, f + 1)));
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        out
    }

    /// Where a hand has to do something next, or did last.
    pub(crate) fn busy(&self, hand: usize, t: f32) -> Option<(Vec3, f32)> {
        let stops = &self.stops[hand];
        let n = stops.partition_point(|s| s.at < t);
        let s = stops.get(n).or(stops.last())?;
        let far = n.checked_sub(1).map_or(0.0, |i| stops[i].wrist.distance(s.wrist));
        Some((s.wrist.with_y(self.piano.top), far))
    }
}
