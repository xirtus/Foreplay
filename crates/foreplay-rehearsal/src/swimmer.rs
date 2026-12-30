// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Whatever swims with its body or its wings: how often it beats, how far each
//! part of it goes, and how late, in the terms `foreplay_motion::animal::water`
//! moves by. For holding a clip against the measured animal, not for copying.

use crate::read::{FPS, Take, find, read};
use bevy_math::Vec3;
use std::f32::consts::TAU;
use std::path::Path;

/// How one joint goes to and fro.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    /// How far back from the foremost joint, in lengths.
    pub back: f32,
    /// How far out to its left, in lengths.
    pub out: f32,
    /// From end to end of its swing, in lengths.
    pub swing: f32,
    /// How much later than the tail tip it goes, in parts of a beat. Less
    /// than nothing is ahead of it.
    pub late: f32,
}

/// One clip of a swimmer.
#[derive(Clone, Debug)]
pub struct Swim {
    /// From the foremost joint to the hindmost, in the file's own units.
    pub long: f32,
    pub seconds: f32,
    /// Beats in the clip.
    pub beats: usize,
    /// Beats up and down, not from side to side.
    pub rises: bool,
    /// How much of the hindmost joint's motion the plain beat explains, 0 to 1.
    pub plain: f32,
    /// How far the body bends to its left (or up), from chest to tail, on
    /// average over the clip, in radians.
    pub bent: f32,
    /// The midline from the snout back.
    pub line: Vec<Part>,
    /// The joint that swings furthest off the midline: a wing, a flipper.
    pub wing: Option<Part>,
}

fn named(n: &str, any: &[&str]) -> bool {
    let n = n.to_lowercase();
    any.iter().any(|a| n.contains(a))
}

/// Size and lateness of the `k`-th wave of a loop.
fn wave(v: &[f32], k: usize) -> (f32, f32) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let (a, b) = v.iter().enumerate().fold((0.0, 0.0), |(a, b), (i, x)| {
        let w = TAU * k as f32 * i as f32 / v.len() as f32;
        (a + x * w.cos(), b + x * w.sin())
    });
    (2.0 * a.hypot(b) / v.len() as f32, b.atan2(a) / TAU)
}

/// Measures a clip. `None` when it cannot tell head from tail, or nothing moves.
pub fn swim(t: &Take) -> Option<Swim> {
    let n = t.frames.len().checked_sub(1).filter(|n| *n >= 8)?;
    let all: Vec<usize> = t.skin_joints.clone().unwrap_or_else(|| (0..t.joints.len()).collect());
    let mean = |j: usize| t.frames[..n].iter().map(|g| g.pos[j]).sum::<Vec3>() / n as f32;
    let still: Vec<(usize, Vec3)> = all.iter().map(|j| (*j, mean(*j))).collect();
    let some = |any: &[&str]| {
        let v: Vec<Vec3> = still.iter().filter(|(j, _)| named(&t.joints[*j], any)).map(|x| x.1).collect();
        (!v.is_empty()).then(|| v.iter().sum::<Vec3>() / v.len() as f32)
    };
    let head = some(&["head", "jaw", "mouth", "eye", "lobe"])?;
    let back = some(&["tail", "caudal", "fluke"])?;
    let ahead = (head - back).with_y(0.0).try_normalize()?;
    let left = Vec3::Y.cross(ahead);
    // The backbone: from the hindmost joint in the middle up to the root, and
    // whatever else lies in the middle ahead of it.
    let far = |v: Vec3| v.dot(ahead);
    let (front, end) = still.iter().fold((f32::MIN, f32::MAX), |(a, b), x| (a.max(far(x.1)), b.min(far(x.1))));
    let long = front - end;
    if !long.is_finite() || long <= 1e-6 {
        return None;
    }
    let middle = some(&["tail", "caudal", "fluke", "head", "body", "spine"])?.dot(left);
    let near = |v: Vec3| (v.dot(left) - middle).abs() < 0.02 * long;
    let spine = |j: usize| {
        named(&t.joints[j], &["body", "tail", "spine", "neck", "head", "pelvis", "chest"]) && !named(&t.joints[j], &["bot", "top", "low", "fin", "appendage", "dorsal", "eye", "ik"])
    };
    let mut line: Vec<(usize, Vec3)> = still.iter().copied().filter(|(j, p)| spine(*j) && near(*p)).collect();
    line.sort_by(|a, b| far(b.1).total_cmp(&far(a.1)));
    line.dedup_by(|a, b| (far(a.1) - far(b.1)).abs() < 0.01 * long);
    let tail = *line.last().filter(|_| line.len() > 2)?;
    // Turned out what the clip does with the whole animal.
    let drift = |i: usize| (t.frames[n].pos[line[0].0] - t.frames[0].pos[line[0].0]) * (i as f32 / n as f32);
    let path = |j: usize, to: Vec3| -> Vec<f32> { (0..n).map(|i| (t.frames[i].pos[j] - drift(i)).dot(to) / long).collect() };
    let power = |j: usize, to: Vec3| (1..=(n / 6).clamp(1, 40)).map(|k| (k, wave(&path(j, to), k).0)).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((1, 0.0));
    let (up, side) = (power(tail.0, Vec3::Y), power(tail.0, left));
    let rises = up.1 > side.1;
    let to = if rises { Vec3::Y } else { left };
    let off = still.iter().copied().filter(|x| !near(x.1)).map(|x| (x, power(x.0, Vec3::Y))).max_by(|a, b| a.1.1.total_cmp(&b.1.1));
    let strongest = if rises { up } else { side };
    let flies = off.filter(|o| o.1.1 > strongest.1);
    let beats = flies.map_or(strongest.0, |o| o.1.0);
    if strongest.1.max(flies.map_or(0.0, |o| o.1.1)) < 0.002 {
        return None;
    }
    let end_wave = wave(&path(tail.0, to), beats);
    let part = |(j, p): (usize, Vec3), to: Vec3| {
        let (size, late) = wave(&path(j, to), beats);
        let late = late - end_wave.1;
        Part { back: (front - far(p)) / long, out: (p.dot(left) - middle) / long, swing: 2.0 * size, late: late - late.round() }
    };
    let v = path(tail.0, to);
    let m = v.iter().sum::<f32>() / n as f32;
    let whole = v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / n as f32;
    let half = |a: usize, b: usize| (0..n).map(|i| t.frames[i].pos[line[a].0] - t.frames[i].pos[line[b].0]).sum::<Vec3>() / n as f32;
    let mid = line.len() / 2;
    let (fore, hind) = (half(0, mid), half(mid, line.len() - 1));
    let lean = |d: Vec3| d.dot(to).atan2(d.dot(ahead));
    Some(Swim {
        long,
        seconds: n as f32 / FPS,
        beats,
        rises,
        plain: end_wave.0.powi(2) * 0.5 / whole.max(1e-12),
        bent: lean(fore) - lean(hind),
        line: line.iter().map(|x| part(*x, to)).collect(),
        wing: off.map(|o| part(o.0, Vec3::Y)),
    })
}

/// Reads every move under a folder and says how the swimmers go.
/// Labels each line with its effective [`crate::rights::Right`] (`study` = measure only).
pub fn study(folder: &Path, rights: &crate::rights::Rights) {
    for f in find(folder) {
        let rel = f.strip_prefix(folder).unwrap_or(&f).to_string_lossy();
        for t in read(&f).unwrap_or_default() {
            let Some(s) = swim(&t) else { continue };
            let right = rights.of(&rel, &t.joints);
            let tag = match right {
                crate::rights::Right::Open => "open",
                crate::rights::Right::Private => "private",
                crate::rights::Right::Study => "study",
            };
            let file = f.file_stem().unwrap_or_default().to_string_lossy();
            let way = if s.rises { "up and down" } else { "side to side" };
            println!(
                "[{tag}] {file} {}: {:.2} s, {} beats = {:.2} Hz {way}, {:.0}% plain, bent {:.0} deg, {:.2} long",
                t.name,
                s.seconds,
                s.beats,
                s.beats as f32 / s.seconds,
                100.0 * s.plain,
                s.bent.to_degrees(),
                s.long
            );
            let show = |p: &Part| format!("{:.2}:{:.3}@{:+.2}", p.back, p.swing, p.late);
            println!("  line {}", s.line.iter().map(show).collect::<Vec<_>>().join(" "));
            if let Some(w) = s.wing {
                println!("  wing {} out {:.2}", show(&w), w.out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Quat;
    use foreplay_motion::skeleton::Globals;

    /// An eel of ten joints, two beats in two seconds, its wave running back.
    #[test]
    fn a_wave_comes_back_as_it_was_made() {
        let joints: Vec<String> = (0..10).map(|i| if i == 0 { "head".into() } else { format!("tail_{i}") }).collect();
        let frames = (0..=60)
            .map(|f| {
                let pos = (0..10)
                    .map(|i| {
                        let back = i as f32 / 9.0;
                        Vec3::new(0.1 * back * (TAU * (f as f32 / 30.0 - 0.8 * (back - 1.0))).cos(), 0.0, -back)
                    })
                    .collect();
                Globals { pos, rot: vec![Quat::IDENTITY; 10] }
            })
            .collect();
        let t = Take { file: "eel".into(), name: "swim".into(), joints, parents: vec![None; 10], frames, rest: None, skin_joints: None };
        let s = swim(&t).unwrap();
        assert!(!s.rises && s.beats == 2 && (s.long - 1.0).abs() < 1e-3, "{s:?}");
        let (tail, mid) = (s.line[9], s.line[6]);
        assert!((tail.swing - 0.2).abs() < 1e-3 && tail.late.abs() < 1e-3, "{tail:?}");
        assert!((mid.swing - 0.2 * 6.0 / 9.0).abs() < 1e-3 && (mid.late - (0.8 * (6.0 / 9.0 - 1.0))).abs() < 1e-2, "{mid:?}");
    }

    #[test]
    fn empty_wave_and_collapsed_swimmer_return_cleanly() {
        let (amp, phase) = wave(&[], 1);
        assert_eq!((amp, phase), (0.0, 0.0));
        let collapsed = Take {
            file: "flat".into(),
            name: "flat".into(),
            joints: vec!["head".into(), "tail_1".into(), "tail_2".into()],
            parents: vec![None, Some(0), Some(1)],
            frames: vec![
                Globals {
                    pos: vec![Vec3::ZERO; 3],
                    rot: vec![Quat::IDENTITY; 3],
                };
                12
            ],
            rest: None,
            skin_joints: None,
        };
        assert!(swim(&collapsed).is_none());
    }
}
