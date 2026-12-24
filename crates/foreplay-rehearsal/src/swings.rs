// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! `--swings`: how weapons are swung. Every swing in a move is found from the
//! speed of the blade's tip and measured, kind by kind, beside our own
//! ([`foreplay_motion::combat`]). Numbers only.

use crate::measure::globals;
use crate::report::Row;
use bevy_math::Vec3;
use foreplay_motion::combat::{Arms, Blow, Frame, Move, Target, body, reach};
use foreplay_motion::skeleton::{Clip, Globals, Skeleton};
use std::collections::BTreeMap;

/// The blows among the swings: not the wind-ups and the way back to guard.
fn blows(all: Vec<Swing>) -> Vec<Swing> {
    let most = all.iter().map(|s| s.tip).fold(0.0, f32::max);
    all.into_iter().filter(|s| s.tip > 0.7 * most).collect()
}

/// A swing slower than this at the tip is only carrying.
const SLOW: f32 = 7.0;

/// One swing.
#[derive(Clone, Debug, Default)]
pub struct Swing {
    /// Fastest speed of the tip, m/s, and of the right hand.
    pub tip: f32,
    pub hand: f32,
    /// Seconds from the last rest or swing to the fastest moment, seconds of
    /// that in which the tip speeds up, and seconds until it is slow again.
    pub before: f32,
    pub speed_up: f32,
    pub after: f32,
    /// Seconds to the next swing; 0 for the last.
    pub next: f32,
    /// The way the tip goes at the fastest moment as the fighter sees it:
    /// 0 to the left, 90 up, 180 to the right, -90 down.
    pub angle: f32,
    /// Degrees hips and chest turn from wind-up to follow-through, and how
    /// many seconds before the tip they are fastest.
    pub hips: [f32; 2],
    pub chest: [f32; 2],
    /// Metres the hips go along the floor and down.
    pub travel: f32,
    pub drop: f32,
    /// Feet that leave their place.
    pub steps: f32,
    /// How far the blade leans back over the shoulder at its furthest,
    /// degrees from straight ahead.
    pub back: f32,
    /// Elbow (right), degrees from straight: most bent in the wind-up and at
    /// the fastest moment.
    pub elbow: [f32; 2],
}

fn unwrap(v: &mut [f32]) {
    for i in 1..v.len() {
        v[i] = v[i - 1] + (v[i] - v[i - 1] + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    }
}

/// The swings in a move, for a blade this long that comes out of the right
/// hand by the thumb.
pub fn swings(sk: &Skeleton, gl: &[Globals], fps: f32, blade: f32) -> Vec<Swing> {
    let n = gl.len();
    if n < 8 {
        return vec![];
    }
    let j = |name: &str| sk.find(&[name]).expect("our own skeleton");
    let (hand, fore, arm, chest) = (j("RightHand"), j("RightForeArm"), j("RightArm"), j("Chest"));
    let feet = [j("LeftToeBase"), j("RightToeBase")];
    let tip: Vec<Vec3> = gl.iter().map(|g| g.pos[hand] + g.rot[hand] * Vec3::Z * blade - g.pos[0].with_y(0.0)).collect();
    let speed = |p: &dyn Fn(usize) -> Vec3| -> Vec<f32> {
        let raw: Vec<f32> = (0..n).map(|i| { let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1)); p(b).distance(p(a)) * fps / (b - a) as f32 }).collect();
        (0..n).map(|i| { let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1)); (raw[a] + 2.0 * raw[i] + raw[b]) / 4.0 }).collect()
    };
    let v = speed(&|i| tip[i]);
    let vh = speed(&|i| gl[i].pos[hand] - gl[i].pos[0].with_y(0.0));
    let yaw = |k: usize| {
        let mut y: Vec<f32> = gl.iter().map(|g| { let f = g.rot[k] * Vec3::Z; f.x.atan2(f.z) }).collect();
        unwrap(&mut y);
        y
    };
    let (hips, ribs) = (yaw(0), yaw(chest));
    let most = v.iter().copied().fold(0.0, f32::max);
    let floor = SLOW.max(0.4 * most);
    // Tops of the speed, a clear dip apart.
    let mut tops: Vec<usize> = vec![];
    for i in 1..n - 1 {
        if v[i] < floor || v[i] < v[i - 1] || v[i] < v[i + 1] {
            continue;
        }
        if let Some(&last) = tops.last() {
            let dip = v[last..=i].iter().copied().fold(f32::MAX, f32::min);
            if dip > 0.6 * v[last].min(v[i]) {
                if v[i] > v[last] { *tops.last_mut().unwrap() = i }
                continue;
            }
        }
        tops.push(i);
    }
    let sec = |frames: usize| frames as f32 / fps;
    let at = |k: usize| -> (usize, usize) {
        let i = tops[k];
        let from = if k > 0 { (tops[k - 1]..i).min_by(|a, b| v[*a].total_cmp(&v[*b])).unwrap() } else { 0 };
        let to = tops.get(k + 1).map_or(n - 1, |next| (i..*next).min_by(|a, b| v[*a].total_cmp(&v[*b])).unwrap());
        (from, to)
    };
    (0..tops.len()).map(|k| {
        let i = tops[k];
        let (from, to) = at(k);
        let start = (from..i).rev().find(|f| v[*f] < 0.25 * v[i]).unwrap_or(from);
        let stop = (i..=to).find(|f| v[*f] < 0.25 * v[i]).unwrap_or(to);
        let early = start.saturating_sub((0.4 * fps) as usize).max(from);
        let turn = |y: &[f32]| {
            let part = &y[early..=stop];
            let range = part.iter().copied().fold(f32::MIN, f32::max) - part.iter().copied().fold(f32::MAX, f32::min);
            let fast = (early.max(1)..stop.max(early.max(1) + 1).min(n - 1)).max_by(|a, b| (y[a + 1] - y[a - 1]).abs().total_cmp(&(y[b + 1] - y[b - 1]).abs())).unwrap_or(i);
            [range.to_degrees(), (i as f32 - fast as f32) / fps]
        };
        let go = tip[(i + 1).min(n - 1)] - tip[i - 1];
        // The fighter looks where the hips look when the swing is over, or
        // rather between hips at start and end.
        let look = 0.5 * (hips[early] + hips[stop]);
        let left = Vec3::new(look.cos(), 0.0, -look.sin());
        let bent = |g: &Globals| (g.pos[fore] - g.pos[arm]).angle_between(g.pos[hand] - g.pos[fore]).to_degrees();
        let ahead = Vec3::new(look.sin(), 0.0, look.cos());
        let y: Vec<f32> = gl[early..=stop].iter().map(|g| g.pos[0].y).collect();
        Swing {
            tip: v[i],
            hand: vh[start..=stop].iter().copied().fold(0.0, f32::max),
            before: sec(i - from),
            speed_up: sec(i - start),
            after: sec(stop - i),
            next: tops.get(k + 1).map_or(0.0, |x| sec(x - i)),
            angle: go.y.atan2(go.dot(left)).to_degrees(),
            hips: turn(&hips),
            chest: turn(&ribs),
            travel: (gl[stop].pos[0] - gl[early].pos[0]).with_y(0.0).length(),
            drop: y[0].max(y[y.len() / 3]) - y.iter().copied().fold(f32::MAX, f32::min),
            steps: feet.iter().filter(|f| gl[early].pos[**f].with_y(0.0).distance(gl[stop].pos[**f].with_y(0.0)) > 0.12).count() as f32,
            back: gl[early..=i].iter().map(|g| (g.rot[hand] * Vec3::Z).angle_between(ahead).to_degrees()).fold(0.0, f32::max),
            elbow: [gl[early..=i].iter().map(bent).fold(0.0, f32::max), bent(&gl[i])],
        }
    }).collect()
}

/// What is in the hands, by the words in a name.
fn kind(name: &str) -> Option<(&'static str, f32)> {
    let n = name.to_lowercase();
    let has = |w: &[&str]| w.iter().any(|w| n.contains(w));
    if has(&["idle", "walk", "run", "jog", "equip", "holster", "death", "block", "react", "turn", "magic", "cast", "punch", "kick", "strafe", "crouch", "draw", "sheath", "guard", "hit"]) || !has(&["attack", "combo", "melee", "swing", "slash", "primary", "heavy", "light", "cut", "stab", "jab", "great_", "spin"]) {
        return None;
    }
    Some(if has(&["great", "twohanded", "two-handed", "claymore"]) { ("great sword", 1.15) }
    else if has(&["dual"]) { ("dual blades", 0.75) }
    else if has(&["dagger", "knife"]) { ("dagger", 0.3) }
    else if has(&["spear", "halberd"]) { ("spear", 1.0) }
    else if has(&["staff"]) { ("staff", 0.8) }
    else if has(&["axe", "hatchet", "hammer"]) { ("hatchet", 0.5) }
    else if has(&["sword", "blade", "katana"]) { ("sword", 0.85) }
    else { return None })
}

fn middle(mut v: Vec<f32>) -> [f32; 3] {
    v.sort_by(f32::total_cmp);
    [0.2, 0.5, 0.8].map(|p| v.get((p * (v.len().max(1) - 1) as f32).round() as usize).copied().unwrap_or(0.0))
}

fn tell(what: &str, moves: usize, all: &[Swing]) {
    println!("\n{what}: {} swings in {moves} moves (20 % / middle / 80 %)", all.len());
    let row = |name: &str, f: &dyn Fn(&Swing) -> f32| {
        let [a, b, c] = middle(all.iter().map(f).collect());
        println!("  {name:<34}{a:>8.2}{b:>8.2}{c:>8.2}");
    };
    row("tip m/s", &|s| s.tip);
    row("hand m/s", &|s| s.hand);
    row("before the fastest moment, s", &|s| s.before);
    row("speeding up, s", &|s| s.speed_up);
    row("until slow again, s", &|s| s.after);
    row("hips turn, degrees", &|s| s.hips[0]);
    row("hips fastest before the tip, s", &|s| s.hips[1]);
    row("chest turns, degrees", &|s| s.chest[0]);
    row("chest fastest before the tip, s", &|s| s.chest[1]);
    row("body goes, m", &|s| s.travel);
    row("hips drop, m", &|s| s.drop);
    row("feet that move", &|s| s.steps);
    row("blade back, degrees", &|s| s.back);
    row("elbow most bent, degrees", &|s| s.elbow[0]);
    row("elbow at the fastest, degrees", &|s| s.elbow[1]);
    let next: Vec<f32> = all.iter().map(|s| s.next).filter(|n| *n > 0.0).collect();
    if !next.is_empty() {
        let [a, b, c] = middle(next);
        println!("  {:<34}{a:>8.2}{b:>8.2}{c:>8.2}", "to the next swing, s");
    }
    let mut ways = [0usize; 8];
    for s in all {
        ways[((s.angle + 382.5).rem_euclid(360.0) / 45.0) as usize % 8] += 1;
    }
    let names = ["left", "up left", "up", "up right", "right", "down right", "down", "down left"];
    println!("  ways: {}", ways.iter().zip(names).filter(|w| *w.0 > 0).map(|(n, w)| format!("{w} {n}")).collect::<Vec<_>>().join(", "));
}

fn clip_of(m: &Move) -> Vec<Globals> {
    let (sk, rig) = body();
    let mut f = Frame::default();
    (0..(m.end * 60.0) as usize).map(|i| { m.at(i as f32 / 60.0, 0.0, &sk, &rig, &mut f); f.globals.clone() }).collect()
}

pub fn study(sk: &Skeleton, rows: &[&Row], each: bool) {
    let mut kinds: BTreeMap<&str, (usize, Vec<Swing>)> = BTreeMap::new();
    for r in rows {
        let Some((what, long)) = kind(&r.name).or_else(|| kind(&format!("{} {}", r.name, r.group.rsplit('/').next().unwrap_or("")))) else { continue };
        let clip: &Clip = &r.clip;
        let found = blows(swings(sk, &globals(sk, clip), clip.fps, long));
        if each {
            for s in &found {
                println!("{what}\t{}\t{:.1}\t{:.0}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.0}\t{:.0}\t{:.2}\t{:.0}", r.name, s.tip, s.angle, s.before, s.speed_up, s.after, s.next, s.hips[0], s.chest[0], s.travel, s.back);
            }
        }
        let k = kinds.entry(what).or_default();
        k.0 += 1;
        k.1.extend(found);
    }
    for (what, (n, all)) in &kinds {
        tell(what, *n, all);
    }
    let own = body().0;
    for (what, arms, long) in [
        ("OURS great sword", Arms::Great, 1.15),
        ("OURS sword", Arms::Blade, 0.85),
        ("OURS dual blades", Arms::Dual, 0.75),
        ("OURS staff", Arms::Staff, 0.80),
        ("OURS spear", Arms::Spear, 1.00),
        ("OURS dagger", Arms::Dagger, 0.30),
        ("OURS hatchet", Arms::Hatchet, 0.50),
    ] {
        let mut all = vec![];
        for k in 0..12 {
            for left in [true, false] {
                let blow = Blow::Cut { angle: -180.0 + 30.0 * k as f32 };
                let m = Move::new(blow, arms, Target::at(reach(blow, arms), 1.2), left, None);
                let found = swings(&own, &clip_of(&m), 60.0, long);
                all.extend(found.into_iter().max_by(|a, b| a.tip.total_cmp(&b.tip)));
            }
        }
        tell(what, 24, &all);
    }
}
