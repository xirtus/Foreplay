// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use super::*;

const WIDE: Haunt = Haunt { centre: Vec3::ZERO, round: 1e6, between: [-1e6, 1e6] };

/// The way to the nearest of each: the mean, and the least of all.
fn gaps(f: &Flock) -> (f32, f32) {
    let all: Vec<f32> = f.mates.iter().enumerate().map(|(k, a)| f.mates.iter().enumerate().filter(|(j, _)| *j != k).map(|(_, b)| a.at.distance(b.at)).fold(f32::MAX, f32::min)).collect();
    (all.iter().sum::<f32>() / all.len() as f32, all.iter().copied().fold(f32::MAX, f32::min))
}

/// How thick, wide and long it is.
fn sizes(f: &Flock) -> [f32; 3] {
    let mid = f.middle();
    let mut s = Vec3::ZERO;
    for m in &f.mates {
        let p = f.within(m.at - mid);
        s += p * p;
    }
    let s = (s / f.mates.len() as f32).map(f32::sqrt);
    [s.y, s.z, s.x]
}

/// How much the nearest is ahead or behind: a third when it is anywhere.
fn ahead(f: &Flock) -> f32 {
    f.mates.iter().enumerate().map(|(k, a)| {
        let b = f.mates.iter().enumerate().filter(|(j, _)| *j != k).map(|(_, b)| b.at).min_by(|p, q| p.distance(a.at).total_cmp(&q.distance(a.at))).unwrap();
        (b - a.at).normalize_or_zero().dot(a.vel.normalize_or_zero()).powi(2)
    }).sum::<f32>() / f.mates.len() as f32
}

#[test]
fn look_at_it() {
    for (way, n) in [(STARLING, 600), (school(0.13, 0.3), 400)] {
        let mut f = Flock::new(way, n, Vec3::ZERO, Vec3::X, 7);
        let t0 = std::time::Instant::now();
        for s in 0..1800 {
            f.step(1.0 / 60.0, &WIDE, &[]);
            if s % 300 == 299 {
                let v = f.mates.iter().map(|m| m.vel.length()).sum::<f32>() / n as f32;
                println!("{s} gaps {:?} order {:.3} sizes {:?} ahead {:.2} v {v:.2} lvl {:.2}", gaps(&f), f.order(), sizes(&f), ahead(&f), f.mates.iter().map(|m| m.vel.normalize().y.abs()).sum::<f32>() / n as f32);
            }
        }
        println!("{:?} a step", t0.elapsed() / 1800);
    }
}

#[test]
fn turn_it() {
    let mut f = Flock::new(STARLING, 600, Vec3::ZERO, Vec3::X, 7);
    for _ in 0..600 { f.step(1.0 / 60.0, &WIDE, &[]); }
    // a ball they are leaving
    let mid = f.middle();
    let r = 40.0;
    let h = Haunt { centre: mid, round: r, between: [mid.y - 30.0, mid.y + 30.0] };
    let head: Vec<Vec3> = f.mates.iter().map(|m| m.vel.normalize()).collect();
    let mut when = vec![0.0; 600];
    for s in 0..3600 {
        f.step(1.0 / 60.0, &h, &[]);
        let t = s as f32 / 60.0;
        for (k, m) in f.mates.iter().enumerate() {
            if when[k] == 0.0 && m.vel.normalize().dot(head[k]) < 0.7 { when[k] = t; }
        }
        if s % 60 == 59 && s < 1200 || s % 600 == 599 { println!("t {t:.1} off {:.0} order {:.3} gaps {:?} spin {:.2} sizes {:?} fast {:.1}", (f.middle() - mid).length(), f.order(), gaps(&f), f.mates.iter().map(|m| m.spin.length()).sum::<f32>() / 600.0, sizes(&f), f.mates.iter().map(|m| m.vel.length()).sum::<f32>()/600.); }
    }
    when.sort_by(f32::total_cmp);
    println!("turned: {:?}", when.iter().step_by(60).collect::<Vec<_>>());
}

#[test]
fn hunt_it() {
    for (way, n) in [(STARLING, 600), (school(0.13, 0.3), 400)] {
        let mut f = Flock::new(way, n, Vec3::ZERO, Vec3::X, 7);
        for _ in 0..600 { f.step(1.0 / 60.0, &WIDE, &[]); }
        let start = f.middle() - Vec3::Z * way.apart * 20.0;
        let fast = way.speed[1] * 1.2;
        for s in 0..900 {
            let t = s as f32 / 60.0;
            f.step(1.0 / 60.0, &WIDE, &[start + f.mates[0].vel.normalize() * 0.0 + Vec3::Z * fast * t + Vec3::X * way.speed[0] * t]);
            if s % 60 == 59 { println!("t {t:.1} afraid {} order {:.3} gaps {:?} sizes {:?}", f.mates.iter().filter(|m| m.fright > 0.3).count(), f.order(), gaps(&f), sizes(&f)); }
        }
    }
}

#[test]
fn wave_it() {
    let mut f = Flock::new(STARLING, 1500, Vec3::ZERO, Vec3::X, 7);
    for _ in 0..600 { f.step(1.0 / 60.0, &WIDE, &[]); }
    f.way.whim = 0.0;
    for _ in 0..200 { f.step(1.0 / 60.0, &WIDE, &[]); }
    let mid = f.middle();
    let along: Vec<f32> = f.mates.iter().map(|m| f.within(m.at - mid).x).collect();
    let end = along.iter().copied().fold(f32::MAX, f32::min);
    let mut twin = f.clone();
    let mut peak = vec![(0.0f32, 0.0f32); 1500];
    for s in 0..400 {
        let t = s as f32 / 240.0;
        if t < 0.3 { for (k, a) in along.iter().enumerate() { if a - end < 5.0 { f.mates[k].spin = Vec3::Y * 1.0; } } }
        f.step(1.0 / 240.0, &WIDE, &[]);
        twin.step(1.0 / 240.0, &WIDE, &[]);
        for (k, m) in f.mates.iter().enumerate() {
            let turned = m.vel.normalize().cross(twin.mates[k].vel.normalize()).length();
            if turned > 0.03 && peak[k].0 == 0.0 { peak[k] = (t, turned); }
        }
    }
    for b in 0..8 {
        let lo = end + 5.0 * b as f32;
        let ts: Vec<f32> = (0..1500).filter(|k| along[*k] >= lo && along[*k] < lo + 5.0 && peak[*k].0 > 0.0).map(|k| peak[k].0).collect();
        println!("wave {b} {} {:.3}", ts.len(), ts.iter().sum::<f32>() / ts.len() as f32);
    }
}
