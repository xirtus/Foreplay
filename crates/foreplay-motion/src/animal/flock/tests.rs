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

fn on(f: &mut Flock, seconds: f32) {
    for _ in 0..(seconds * 60.0) as u32 {
        f.step(1.0 / 60.0, &WIDE, &[]);
    }
}

/// How fast (m/s) `tell` spreads from one end to the other: the times it
/// takes to reach each, against how far they are.
fn runs(f: &Flock, start: impl Fn(&mut Mate), has: impl Fn(&Mate, &Mate) -> bool) -> f32 {
    let mid = f.middle();
    let along: Vec<f32> = f.mates.iter().map(|m| f.within(m.at - mid).x).collect();
    let end = along.iter().copied().fold(f32::MAX, f32::min) + 3.0 * f.way.apart;
    let (mut told, mut twin) = (f.clone(), f.clone());
    for (m, a) in told.mates.iter_mut().zip(&along) {
        if *a < end {
            start(m);
        }
    }
    let mut when = vec![None; along.len()];
    for n in 1..600 {
        told.step(1.0 / 240.0, &WIDE, &[]);
        twin.step(1.0 / 240.0, &WIDE, &[]);
        for (w, (a, b)) in when.iter_mut().zip(told.mates.iter().zip(&twin.mates)) {
            if w.is_none() && has(a, b) {
                *w = Some(n as f32 / 240.0);
            }
        }
    }
    let all: Vec<(f32, f32)> = along.iter().zip(&when).filter(|(a, _)| **a > end).filter_map(|(a, w)| Some((*a, (*w)?))).collect();
    assert!(all.len() * 10 > along.len() * 7, "it reached {} of {}", all.len(), along.len());
    let many = all.len() as f32;
    let (x, t) = all.iter().fold((0.0, 0.0), |s, a| (s.0 + a.0 / many, s.1 + a.1 / many));
    let (up, down) = all.iter().fold((0.0, 0.0), |s, a| (s.0 + (a.0 - x) * (a.0 - x), s.1 + (a.0 - x) * (a.1 - t)));
    up / down
}

#[test]
fn starlings_keep_as_measured() {
    let mut f = Flock::new(STARLING, 600, Vec3::ZERO, Vec3::X, 7);
    on(&mut f, 20.0);
    let ((mean, least), [thick, wide, long]) = (gaps(&f), sizes(&f));
    println!("{mean} {least} {} {:?} {}", f.order(), sizes(&f), ahead(&f));
    assert!((0.68..1.51).contains(&mean), "{mean} m apart");
    assert!(least > 0.25, "two are {least} m apart");
    assert!(f.order() > 0.93, "{} go one way", f.order());
    assert!(wide / thick > 1.4 && long / thick > 2.4, "{thick} thick, {wide} wide, {long} long");
    assert!(ahead(&f) < 0.30, "the nearest are ahead: {}", ahead(&f));
}

/// 20 to 40 m/s, measured.
#[test]
fn a_turn_runs_through_starlings() {
    let mut f = Flock::new(STARLING, 1500, Vec3::ZERO, Vec3::X, 7);
    on(&mut f, 8.0);
    let fast = runs(&f, |m| m.spin += Vec3::Y * 2.0, |a, b| a.vel.angle_between(b.vel) > 0.01);
    println!("{fast}");
    assert!((20.0..40.0).contains(&fast), "{fast} m/s");
}

/// 7.45 m/s, measured, give or take 3.5.
#[test]
fn a_fright_runs_through_fish() {
    let mut f = Flock::new(school(0.13, 0.3), 1200, Vec3::ZERO, Vec3::X, 7);
    on(&mut f, 8.0);
    let fast = runs(&f, |m| m.fright = 1.0, |a, _| a.fright > 0.5);
    println!("{fast}");
    assert!((5.0..9.0).contains(&fast), "{fast} m/s");
}

#[test]
fn fish_keep_as_measured() {
    let mut f = Flock::new(school(0.13, 0.3), 400, Vec3::ZERO, Vec3::X, 7);
    on(&mut f, 20.0);
    let (mean, least) = gaps(&f);
    println!("{} {} {} {:?}", mean / 0.13, least / 0.13, f.order(), sizes(&f));
    assert!((1.4..2.0).contains(&(mean / 0.13)), "{} lengths apart", mean / 0.13);
    assert!(least > 0.9 * 0.13, "two are {least} m apart");
    assert!(f.order() > 0.9, "{} go one way", f.order());
}

/// They turn back by themselves, over and over, and stay one flock.
#[test]
fn they_stay_over_their_roost() {
    let mut f = Flock::new(STARLING, 400, Vec3::Y * 40.0, Vec3::X, 3);
    let haunt = Haunt { centre: Vec3::Y * 40.0, round: 45.0, between: [20.0, 70.0] };
    let long = f.half(400).x;
    for n in 0..7200 {
        f.step(1.0 / 60.0, &haunt, &[]);
        let mid = f.middle();
        assert!(mid.with_y(0.0).length() < 90.0, "gone {mid} at {n}");
        assert!((15.0..75.0).contains(&mid.y), "{mid} at {n}");
        let strayed = f.mates.iter().filter(|m| m.at.distance(mid) > 2.5 * long).count();
        assert!(strayed < 8, "{strayed} strayed at {n}");
    }
}

/// A hunter goes right through a school: it opens before him and closes after.
#[test]
fn a_school_opens_for_a_hunter() {
    let mut f = Flock::new(school(0.13, 0.3), 400, Vec3::ZERO, Vec3::X, 7);
    on(&mut f, 5.0);
    let (from, snug) = (f.middle() - Vec3::Z * 4.0, sizes(&f));
    let (mut near, mut wide) = (f32::MAX, 0.0f32);
    for n in 0..480 {
        let hunter = from + Vec3::Z * n as f32 / 60.0 * 1.5 + Vec3::X * n as f32 / 60.0 * 0.3;
        f.step(1.0 / 60.0, &WIDE, &[Hunter { at: hunter, sees: 1.8 }]);
        near = f.mates.iter().map(|m| m.at.distance(hunter)).fold(near, f32::min);
        wide = wide.max(sizes(&f)[1]);
    }
    assert!(wide > 1.3 * snug[1], "it opened to {wide} from {}", snug[1]);
    on(&mut f, 12.0);
    println!("{near} {wide} {snug:?} {:?}", sizes(&f));
    assert!(near > 0.1, "he came within {near} m");
    assert!(sizes(&f)[2] < 1.5 * snug[2], "still open: {:?}", sizes(&f));
}

#[test]
fn a_v_as_measured() {
    assert_eq!(in_a_v(0, true), [0.0, 0.0]);
    assert_eq!(in_a_v(1, true), [-0.753, 1.0]);
    assert_eq!(in_a_v(2, true), [0.753, 1.0]);
    assert_eq!(in_a_v(3, false), [2.259, 3.0]);
    // a beat behind by the time it takes to get there
    assert!((late(3.0, 15.0, 4.0) - 0.8).abs() < 1e-4);
}

#[test]
fn nobody_alone_breaks() {
    for many in 0..3 {
        let mut f = Flock::new(STARLING, many, Vec3::ZERO, Vec3::X, 1);
        on(&mut f, 1.0);
        assert!(f.mates.iter().all(|m| m.at.is_finite()));
    }
}
