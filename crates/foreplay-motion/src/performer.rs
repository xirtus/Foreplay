// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Eyes, brows and head of someone who sings or speaks to you.
//!
//! [`crate::speech`] moves the mouth. A face whose mouth alone moves stares.
//! [`perform`] adds the rest: before a line they find you with their eyes, while
//! it lasts they look from one of your eyes to the other and to your mouth, on
//! a long note they look away with softer lids, and the head comes after the
//! eyes. The sizes of the hops come from a listener's face 0.8 m away and their
//! speed from people (2.2 ms a degree and 21 more). When somebody looks away,
//! and how far, is our own choice.

use crate::face_instinct::FaceMuscleState;
use crate::feeling::Felt;
use crate::speech::{Phone, Sound};

/// Degrees of an eye for 1 in the muscle channels, sideways and up, as finished
/// faces draw them.
const EYE_DEG: [f32; 2] = [33.0, 24.0];
/// From the middle between a listener's eyes to either, and down to the mouth.
const EYE: f32 = 2.2;
const MOUTH: f32 = -5.0;
/// A sound held this long is a long note, seconds.
const LONG: f32 = 0.5;

/// Eyes that jump to `to` (degrees left and up of the listener) at `at`.
#[derive(Clone, Copy, Debug)]
struct Look {
    at: f32,
    to: [f32; 2],
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 0 to 1, the same every time for a person and a use.
fn random(person: u64, n: u64) -> f32 {
    let mut x = person ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xD1B5_4A32_D192_ED03);
    for _ in 0..2 {
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
    }
    (x >> 40) as f32 / (1_u64 << 24) as f32
}

/// Stretches with a voice, and the notes held long within them.
fn lines(sounds: &[Sound]) -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
    let mut lines: Vec<[f32; 2]> = Vec::new();
    let mut long = Vec::new();
    for s in sounds.iter().filter(|s| s.phone != Phone::Rest && s.start.is_finite() && s.end.is_finite()) {
        match lines.last_mut() {
            Some(l) if s.start - l[1] < 0.25 => l[1] = l[1].max(s.end),
            _ => lines.push([s.start, s.end]),
        }
        if s.end - s.start >= LONG && matches!(s.phone, Phone::A | Phone::E | Phone::I | Phone::O | Phone::U) {
            long.push([s.start, s.end]);
        }
    }
    (lines, long)
}

/// Where the eyes go, in order of time.
fn looks(lines: &[[f32; 2]], long: &[[f32; 2]], person: u64) -> Vec<Look> {
    let mut n = 0;
    let mut r = || {
        n += 1;
        random(person, n)
    };
    let side = if r() < 0.5 { 1.0 } else { -1.0 };
    let mut out = vec![Look { at: f32::MIN, to: [side * (9.0 + 4.0 * r()), -7.0 - 3.0 * r()] }];
    for (i, &[from, to]) in lines.iter().enumerate() {
        let mut eye = if r() < 0.5 { EYE } else { -EYE };
        let mut t = from - 0.35 - 0.1 * r();
        // One long note a line is enough: the longest.
        let mut off = long
            .iter()
            .filter(|l| l[0] >= from && l[1] <= to)
            .max_by(|a, b| (a[1] - a[0]).total_cmp(&(b[1] - b[0])))
            .map(|l| [l[0] + 0.1, (l[1] - 0.05).max(l[0] + 0.45)]);
        out.push(Look { at: t, to: [eye, 0.0] });
        loop {
            t += 0.35 + 0.45 * r();
            if let Some([a, b]) = off
                && t > a - 0.2
            {
                off = None;
                out.push(Look { at: a, to: [-side * (8.0 + 4.0 * r()), 5.0 + 2.0 * r()] });
                t = b;
            }
            if t > to + 0.6 {
                break;
            }
            eye = -eye;
            let mouth = r() < 0.3;
            out.push(Look { at: t, to: if mouth { [0.0, MOUTH] } else { [eye, 0.0] } });
        }
        // Down between two lines that are far enough apart, as to gather oneself.
        if lines.get(i + 1).is_some_and(|next| next[0] - to > 1.6) {
            out.push(Look { at: to + 0.7, to: [side * 8.0 * r(), -9.0] });
        }
    }
    out.sort_by(|a, b| a.at.total_cmp(&b.at));
    out
}

fn far(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Where the eyes are, degrees, and how shut the lids are from a blink that
/// goes with a big jump.
fn eyes(looks: &[Look], t: f32) -> ([f32; 2], f32) {
    let k = looks.partition_point(|l| l.at <= t).max(1) - 1;
    let to = looks[k].to;
    let Some(from) = k.checked_sub(1).map(|j| looks[j].to) else { return (to, 0.0) };
    let (since, way) = (t - looks[k].at, far(from, to));
    let x = smooth01(since / (0.021 + 0.0022 * way));
    let blink = if way > 11.0 && from[1] < 0.0 {
        smooth01(since / 0.08) * (1.0 - smooth01((since - 0.12) / 0.2))
    } else {
        0.0
    };
    ([0, 1].map(|i| from[i] + (to[i] - from[i]) * x), blink)
}

/// `faces`, `fps` a second, of someone who sings or says `sounds`, with eyes,
/// brows and head. The same every time for a `person`.
#[must_use]
pub fn perform(faces: &[FaceMuscleState], sounds: &[Sound], fps: f32, person: u64) -> Vec<Felt> {
    if !(fps.is_finite() && fps > 0.0) {
        return faces.iter().map(|f| Felt { face: *f, head: [0.0; 3] }).collect();
    }
    let (lines, long) = lines(sounds);
    let looks = looks(&lines, &long, person);
    let inside = |spans: &[[f32; 2]], t: f32, slow: f32| {
        spans
            .iter()
            .map(|s| smooth01((t - s[0]) / slow) * smooth01((s[1] + 0.6 * slow - t) / slow))
            .fold(0.0, f32::max)
    };
    // The head: two soft springs in a row, so that it neither starts nor stops
    // at once.
    let start = eyes(&looks, 0.0).0;
    let head_to = |look: [f32; 2], held: f32| [-0.22 * look[1] - 2.0 * held, 0.22 * look[0], 0.0];
    let mut head = [head_to(start, 0.0); 2];
    const STEPS: usize = 8;
    let ease = 1.0 - (-1.0 / (fps * STEPS as f32 * 0.13)).exp();
    faces
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let t = (i as f32 + 0.5) / fps;
            let (look, blink) = eyes(&looks, t);
            let held = inside(&long, t, 0.3);
            let to = head_to(look, held);
            for _ in 0..STEPS {
                for k in 0..3 {
                    head[0][k] += (to[k] - head[0][k]) * ease;
                    head[1][k] += (head[0][k] - head[1][k]) * ease;
                }
            }
            let mut face = *f;
            let onset = sounds
                .iter()
                .filter(|s| matches!(s.phone, Phone::A | Phone::E | Phone::I | Phone::O | Phone::U))
                .filter(|s| s.end - s.start > 0.2)
                .map(|s| smooth01((t - s.start + 0.12) / 0.15) * (1.0 - smooth01((t - s.start - 0.08) / 0.3)))
                .fold(0.0, f32::max);
            for k in 0..2 {
                let more = |v: &mut f32, by: f32| *v = (*v + by).clamp(0.0, 1.0);
                more(&mut face.values[k], 0.3 * held + 0.1 * onset);
                more(&mut face.values[2 + k], 0.12 * held + 0.12 * onset);
                more(&mut face.values[8 + k], 0.12 * held);
                more(&mut face.values[10 + k], (0.16 * held).max(blink));
                // Never quite still, even on one spot.
                let drift = 0.15 * (t * 5.3 + 1.7 * (t * 3.1).sin()).sin();
                face.values[52 + k] = ((look[0] + drift) / EYE_DEG[0]).clamp(-1.0, 1.0);
                face.values[54 + k] = ((look[1] + 0.6 * drift) / EYE_DEG[1]).clamp(-1.0, 1.0);
            }
            Felt { face, head: head[1] }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech::timed;

    const LINE: &str = "sil,0,0.8\nsh,0.8,1\now,1,1.3\nm,1.3,1.4\niy,1.4,1.85\ndh,1.85,1.9\nah,1.9,2.2\nw,2.2,2.25\ney,2.25,3.05\nsil,3.05,4\n";

    #[test]
    fn the_eyes_live() {
        let sounds = timed(LINE).unwrap();
        let fps = 100.0;
        for person in 0..40 {
            let all = perform(&vec![FaceMuscleState::neutral(); 400], &sounds, fps, person);
            let look = |t: f32| {
                let v = &all[(t * fps) as usize].face.values;
                [v[52] * EYE_DEG[0], v[54] * EYE_DEG[1]]
            };
            assert!(far(look(0.1), [0.0; 2]) > 9.0, "{person} looks elsewhere first");
            assert!(far(look(0.85), [0.0; 2]) < 6.0, "{person} has found you: {:?}", look(0.85));
            assert!(far(look(2.7), [0.0; 2]) > 7.0, "{person} looks away on the long note");
            let jumps = (1..400)
                .filter(|&i| far(look(i as f32 / fps), look((i - 1) as f32 / fps)) > 0.6)
                .fold((0, 0), |(n, last), i| (n + usize::from(i > last + 5), i));
            assert!(jumps.0 >= 5, "{person}: only {} jumps", jumps.0);
            for w in all.windows(2) {
                for k in 0..3 {
                    let step = (w[1].head[k] - w[0].head[k]).abs() * fps;
                    assert!(step < 20.0, "{person}: the head jerks, {step} degrees a second");
                }
                assert!(w[0].head.iter().all(|h| h.abs() < 6.0));
            }
        }
    }

    #[test]
    fn nothing_breaks_it() {
        let faces = [FaceMuscleState::neutral(); 5];
        assert_eq!(perform(&faces, &[], 24.0, 1).len(), 5);
        assert_eq!(perform(&faces, &[], f32::NAN, 1).len(), 5);
        assert!(perform(&[], &timed(LINE).unwrap(), 24.0, 1).is_empty());
        let odd = [Sound { phone: Phone::A, start: f32::NAN, end: 1.0 }];
        assert!(perform(&faces, &odd, 24.0, 1).iter().all(|f| f.face.values.iter().all(|v| v.is_finite())));
    }
}
