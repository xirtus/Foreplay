// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tunes to start with, all long out of copyright or our own.

use super::score::{Note, Score};
use crate::beat::Beat;

/// Beethoven, Bagatelle in A minor (1810), the theme.
#[must_use]
pub fn fur_elise() -> Score {
    // Sixteenths; a moderate Allegretto that breathes.
    const STEP: f32 = 0.19;
    // Each hand as (step, key, steps held).
    const RIGHT: [(u16, u8, u16); 51] = [
        (0, 76, 1), (1, 75, 1), (2, 76, 1), (3, 75, 1), (4, 76, 1), (5, 71, 1), (6, 74, 1), (7, 72, 1), (8, 69, 3),
        (11, 60, 1), (12, 64, 1), (13, 69, 1), (14, 71, 3), (17, 64, 1), (18, 68, 1), (19, 71, 1), (20, 72, 3), (23, 64, 1),
        (24, 76, 1), (25, 75, 1), (26, 76, 1), (27, 75, 1), (28, 76, 1), (29, 71, 1), (30, 74, 1), (31, 72, 1), (32, 69, 3),
        (35, 60, 1), (36, 64, 1), (37, 69, 1), (38, 71, 3), (41, 64, 1), (42, 72, 1), (43, 71, 1), (44, 69, 3),
        (47, 71, 1), (48, 72, 1), (49, 74, 1), (50, 76, 3), (53, 67, 1), (54, 77, 1), (55, 76, 1), (56, 74, 3), (59, 65, 1),
        (60, 76, 1), (61, 74, 1), (62, 72, 3), (65, 64, 1), (66, 74, 1), (67, 72, 1), (68, 71, 6),
    ];
    const LEFT: [(u16, u8, u16); 30] = [
        (8, 45, 2), (9, 52, 2), (10, 57, 2), (14, 40, 2), (15, 52, 2), (16, 56, 2), (20, 45, 2), (21, 52, 2), (22, 57, 2),
        (32, 45, 2), (33, 52, 2), (34, 57, 2), (38, 40, 2), (39, 52, 2), (40, 56, 2), (44, 45, 2), (45, 52, 2), (46, 57, 2),
        (50, 48, 2), (51, 55, 2), (52, 60, 2), (56, 43, 2), (57, 55, 2), (58, 59, 2), (62, 45, 2), (63, 52, 2), (64, 57, 2),
        (68, 40, 2), (69, 52, 2), (70, 64, 4),
    ];
    // A little time before the long notes, and a line that swells and falls.
    let when = |s: u16| f32::from(s) * STEP + 0.035 * f32::from(s / 24) + if s >= 68 { 0.06 } else { 0.0 };
    let force = |s: u16, key: u8| 0.34 + 0.14 * (f32::from(s % 24) / 24.0 * std::f32::consts::PI).sin() + 0.05 * f32::from(s / 24) + 0.004 * (f32::from(key) - 64.0);
    let hand = |notes: &[(u16, u8, u16)], hand: u8| {
        notes
            .iter()
            .map(|(s, key, long)| Note {
                at: when(*s),
                long: when(s + long) - when(*s) + 0.02,
                key: *key,
                force: force(*s, *key) - if hand == 0 { 0.07 } else { 0.0 },
                hand: Some(hand),
            })
            .collect::<Vec<_>>()
    };
    let mut notes = hand(&RIGHT, 1);
    notes.extend(hand(&LEFT, 0));
    let mut out = Score::new(notes, 2.0 * STEP);
    out.pedal = [8, 14, 20, 32, 38, 44, 50, 56, 62, 68].iter().map(|s| [when(*s) + 0.06, when(s + 5)]).collect();
    out
}

/// The old Spanish romance for guitar, nobody knows by whom: the first part.
#[must_use]
pub fn romance() -> Score {
    const STEP: f32 = 0.215;
    // The three tunes notes of each bar, the two that go with them, the bass.
    const BARS: [([u8; 3], [u8; 2], u8); 16] = [
        ([71, 71, 71], [59, 55], 40), ([71, 69, 67], [59, 55], 40), ([67, 66, 64], [59, 55], 40), ([64, 67, 71], [59, 55], 40),
        ([76, 76, 76], [59, 55], 40), ([76, 74, 72], [59, 55], 40), ([72, 71, 69], [64, 60], 45), ([69, 71, 72], [64, 60], 45),
        ([71, 72, 71], [66, 63], 47), ([75, 72, 71], [66, 63], 47), ([71, 69, 67], [59, 55], 40), ([67, 66, 64], [59, 55], 40),
        ([66, 66, 66], [59, 57], 47), ([66, 67, 66], [59, 57], 47), ([64, 64, 64], [59, 55], 40), ([64, 64, 64], [59, 55], 40),
    ];
    let mut notes = vec![];
    for (bar, (tune, with, bass)) in BARS.into_iter().enumerate() {
        let from = bar as f32 * 9.0 * STEP;
        let swell = 0.05 * (bar as f32 / 16.0 * std::f32::consts::PI).sin();
        notes.push(Note { at: from, long: 8.8 * STEP, key: bass, force: 0.55 + swell, hand: None });
        for (b, key) in tune.into_iter().enumerate() {
            let at = from + b as f32 * 3.0 * STEP;
            notes.push(Note { at, long: 2.95 * STEP, key, force: 0.62 + swell, hand: None });
            for (i, key) in with.into_iter().enumerate() {
                let after = (i + 1) as f32 * STEP;
                notes.push(Note { at: at + after, long: 2.8 * STEP, key, force: 0.34 + swell, hand: None });
            }
        }
    }
    Score::new(notes, 3.0 * STEP)
}

/// A rock groove of our own with fills round the kit: `bars` bars.
#[must_use]
pub fn groove(bars: usize) -> Score {
    // Sixteen steps a bar. x a stroke, X a loud one, o an open hat, . rest.
    type Bar = [(&'static str, u8); 8];
    const BEAT: Bar = [
        ("X.x.X.x.X.x.X.x.", 42), ("....X.......X...", 38), (".......g.g.....g", 38), ("X......xX.x.....", 36),
        ("................", 48), ("................", 45), ("................", 43), ("................", 49),
    ];
    const OPEN: Bar = [
        ("X.x.X.x.X.x.X...", 42), ("....X.......X...", 38), ("..............o.", 46), ("X..x...xX.x.....", 36),
        ("................", 48), ("................", 45), ("................", 43), ("................", 49),
    ];
    const FILL: Bar = [
        ("X.x.X.x.........", 42), ("....X...XxxX....", 38), ("X.....x.X...X...", 36), ("............Xx..", 48),
        ("..............X.", 45), ("...............X", 43), ("................", 46), ("................", 49),
    ];
    const RIDE: Bar = [
        ("..x.X.x.X.x.X.x.", 51), ("....X.......X...", 38), ("X.....x.X.x...x.", 36), ("................", 49),
        ("................", 48), ("................", 45), ("................", 43), ("................", 42),
    ];
    const ROLL: Bar = [
        ("Xxxx............", 38), ("....Xxxx........", 48), ("........Xxxx....", 45), ("............XxX.", 43),
        ("X...X...X...X...", 36), ("................", 42), ("................", 46), ("................", 49),
    ];
    const STEP: f32 = 60.0 / 104.0 / 4.0;
    const SONG: [&Bar; 8] = [&BEAT, &OPEN, &BEAT, &FILL, &RIDE, &RIDE, &RIDE, &ROLL];
    let mut notes = vec![];
    let mut hit = |step: usize, key: u8, force: f32| {
        // Hands are never quite on the grid.
        let own = ((step * 7919 + usize::from(key) * 104_729) % 1000) as f32 / 1000.0 - 0.5;
        // Offbeats a hair late.
        let late = if step % 4 == 2 { 0.006 } else { 0.0 };
        let at = (step as f32 * STEP + late + 0.006 * own).max(0.0);
        notes.push(Note { at, long: 0.10, key, force: (force + 0.08 * own).clamp(0.05, 1.0), hand: None });
    };
    for bar in 0..bars {
        if matches!(bar % 8, 0 | 4) && bar > 0 {
            hit(bar * 16, 57, 0.9);
        }
        for (line, key) in SONG[bar % 8] {
            for (i, c) in line.chars().enumerate() {
                let force = match c {
                    'X' => 0.88,
                    'x' => 0.56,
                    'o' => 0.75,
                    'g' => 0.20,
                    _ => continue,
                };
                hit(bar * 16 + i, *key, force);
            }
        }
    }
    hit(bars * 16, 57, 0.95);
    hit(bars * 16, 36, 0.95);
    Score::new(notes, 4.0 * STEP)
}

/// Everybody's part of a piece for three.
#[derive(Clone, Debug)]
pub struct Trio {
    pub piano: Score,
    pub guitar: Score,
    pub drums: Score,
    /// Its clock, with the first bar at 0 s.
    pub beat: Beat,
}

/// A slow waltz of our own for piano, guitar and drums, to dance to: 40 bars
/// at 87 beats a minute, 84 seconds.
#[must_use]
pub fn plaza_waltz() -> Trio {
    // The bass, and three strings of the guitar over it, low to high.
    type Chord = (u8, [u8; 3]);
    const D: Chord = (50, [57, 62, 66]);
    const BM: Chord = (47, [59, 62, 66]);
    const EM: Chord = (40, [55, 59, 64]);
    const A7: Chord = (45, [55, 61, 64]);
    const G: Chord = (43, [55, 59, 62]);
    const E7: Chord = (40, [50, 56, 59]);
    const VERSE: [Chord; 8] = [D, BM, EM, A7, D, BM, A7, D];
    const BRIDGE: [Chord; 8] = [G, D, A7, D, G, D, E7, A7];
    // The tune: beat, key, beats held.
    const SONG: [(f32, u8, f32); 20] = [
        (0.0, 78, 2.0), (2.0, 81, 1.0), (3.0, 78, 1.0), (4.0, 76, 1.0), (5.0, 74, 1.0), (6.0, 76, 2.0), (8.0, 79, 1.0),
        (9.0, 76, 1.0), (10.0, 73, 1.0), (11.0, 69, 1.0), (12.0, 78, 2.0), (14.0, 81, 1.0), (15.0, 83, 1.0), (16.0, 81, 1.0),
        (17.0, 78, 1.0), (18.0, 79, 1.0), (19.0, 76, 1.0), (20.0, 73, 1.0), (21.0, 74, 2.0), (23.0, 69, 1.0),
    ];
    const OTHER: [(f32, u8, f32); 24] = [
        (0.0, 83, 1.0), (1.0, 81, 0.5), (1.5, 79, 0.5), (2.0, 83, 1.0), (3.0, 81, 2.0), (5.0, 78, 1.0), (6.0, 79, 1.0), (7.0, 78, 0.5),
        (7.5, 76, 0.5), (8.0, 79, 1.0), (9.0, 78, 3.0), (12.0, 83, 1.0), (13.0, 85, 0.5), (13.5, 86, 0.5), (14.0, 83, 1.0), (15.0, 81, 1.0),
        (16.0, 78, 1.0), (17.0, 74, 1.0), (18.0, 76, 1.0), (19.0, 80, 1.0), (20.0, 83, 1.0), (21.0, 81, 1.0), (22.0, 79, 1.0), (23.0, 76, 1.0),
    ];
    const BARS: usize = 40;
    let beat = Beat::new(87.0, 3);
    let one = 60.0 / 87.0_f32;
    let mut parts: [Vec<Note>; 3] = Default::default();
    let mut add = |part: usize, at: f32, long: f32, key: u8, force: f32, hand: Option<u8>| {
        parts[part].push(Note { at: at * one, long: long * one * 0.97, key, force, hand });
    };
    let mut pedal = vec![];
    for bar in 0..BARS {
        let from = bar as f32 * 3.0;
        // Four bars of guitar and drums, verse, verse, bridge, verse, and out.
        let (bridge, tune) = ((20..28).contains(&bar), (4..36).contains(&bar));
        let swell = 0.06 * ((bar % 8) as f32 / 8.0 * std::f32::consts::PI).sin() + if bridge { 0.05 } else { 0.0 };
        let (bass, chord) = match bar {
            0..4 => [D, BM, EM, A7][bar],
            36..39 => [EM, A7, D][bar - 36],
            39 => D,
            _ if bridge => BRIDGE[bar - 20],
            _ => VERSE[(bar - 4) % 8],
        };
        if bar == BARS - 1 {
            // Everybody together, and let it ring.
            add(1, from, 3.0, bass, 0.60, None);
            chord.iter().for_each(|k| add(1, from, 3.0, *k, 0.50, None));
            for (key, hand) in [(38, 0), (45, 0), (66, 1), (69, 1), (74, 1)] {
                add(0, from, 3.0, key, 0.48, Some(hand));
            }
            pedal.push([from * one + 0.05, (from + 3.0) * one]);
            add(2, from, 0.15, 36, 0.55, None);
            add(2, from, 0.15, 49, 0.45, None);
            continue;
        }
        add(1, from, 2.9, bass, 0.58 + swell, None);
        for (i, k) in [0, 1, 2, 1, 0].into_iter().enumerate() {
            let at = 0.5 + 0.5 * i as f32;
            add(1, from + at, (3.0 - at).min(1.0), chord[k], 0.40 + swell + if i == 1 || i == 3 { 0.05 } else { 0.0 }, None);
        }
        if bar >= 4 {
            // The left hand: one low, two light ones over it.
            let low = if bass >= 45 { bass - 12 } else { bass };
            add(0, from, 1.0, low, 0.44 + swell, Some(0));
            for b in [1.0, 2.0] {
                add(0, from + b, 0.6, chord[0], 0.28 + swell, Some(0));
                add(0, from + b, 0.6, chord[1], 0.28 + swell, Some(0));
            }
            pedal.push([from * one + 0.06, (from + 2.6) * one]);
        }
        if tune && (bar - 4) % 8 == 0 {
            let line: &[_] = if bridge { &OTHER } else { &SONG };
            for (at, key, long) in line {
                let high = 0.006 * (f32::from(*key) - 76.0);
                add(0, from + at, *long, *key, 0.54 + high + if at % 3.0 == 0.0 { 0.05 } else { 0.0 }, Some(1));
            }
        }
        // Boom, tick, tick; the bridge on the ride.
        add(2, from, 0.15, 36, 0.52 + swell, None);
        if matches!(bar, 4 | 20 | 28) {
            add(2, from, 0.15, 49, 0.42, None);
        } else {
            add(2, from, 0.15, if bridge { 51 } else { 42 }, 0.36, None);
        }
        for b in [1.0, 2.0] {
            add(2, from + b, 0.15, if bridge { 51 } else { 42 }, 0.40, None);
            add(2, from + b, 0.15, 38, if b > 1.5 { 0.26 } else { 0.32 } + swell, None);
        }
        if matches!(bar, 3 | 19 | 27) {
            // Into the next part.
            add(2, from + 2.5, 0.15, 45, 0.45, None);
        } else if bridge || bar % 2 == 1 {
            add(2, from + 1.5, 0.15, if bridge { 51 } else { 42 }, 0.24, None);
        }
    }
    let [mut piano, guitar, drums] = parts.map(|p| Score::new(p, one));
    piano.pedal = pedal;
    Trio { piano, guitar, drums, beat }
}
