// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use super::*;

const DT: f32 = 1.0 / 60.0;

fn one() -> Octopus {
    let mut o = Octopus::new(eight(0.40, 0.14), 0.14, Vec3::Y * 0.042, 0.0, 0.3);
    o.sits(|_| 0.0);
    o
}

const LONG: f32 = 0.40;
const BODY: f32 = 0.14;

/// Goes for `seconds`, and looks at it after each step.
fn go(o: &mut Octopus, seconds: f32, ask: Ask, mut see: impl FnMut(&Octopus)) {
    for _ in 0..(seconds / DT) as u32 {
        o.step(DT, ask, |_| 0.0);
        see(o);
    }
}

#[test]
fn it_crawls_as_measured() {
    let mut o = one();
    let ask = Ask { place: Vec3::new(1.0, 0.0, 6.0), hurry: false };
    go(&mut o, 2.0, ask, |_| ());
    let (from, mut stands, mut n, mut front, mut slid) = (o.at, 0, 0, 0, 0.0f32);
    let mut last: Vec<Option<Vec3>> = o.feet().collect();
    go(&mut o, 30.0, ask, |o| {
        let many = o.standing();
        assert!((1..=6).contains(&many), "{many} arms hold");
        stands += many;
        n += 1;
        front += o.feet().take(2).flatten().count();
        for (k, f) in o.feet().enumerate() {
            let l = &o.limbs[k];
            if let (Some(f), Some(was)) = (f, last[k]) && l.held > 0.99 {
                let j = l.along.partition_point(|a| *a < FOOT);
                slid = slid.max((l.at[j] - f).with_y(0.0).length()).max(f.distance(was));
            }
        }
        last = o.feet().collect();
    });
    let pace = o.at.distance(from) / 30.0 / BODY;
    let mean = stands as f32 / n as f32;
    assert!((0.53..0.71).contains(&pace), "{pace} body lengths a second, not 0.62");
    assert!((2.0..4.0).contains(&mean), "{mean} arms hold, not 3");
    assert!(front as f32 / 2.0 < 0.8 * (stands - front) as f32 / 6.0, "the front arms hold {front} of {stands}");
    assert!(slid < 0.02 * LONG, "a foot slides {slid} m");
}

#[test]
fn at_rest_all_arms_lie() {
    let mut o = one();
    let still = Ask { place: o.at, hurry: false };
    go(&mut o, 5.0, still, |_| ());
    assert_eq!(o.standing(), 8);
    for k in 0..8 {
        let arm = o.arm(k);
        // the suckers on the ground
        assert!(arm[12..].iter().all(|b| (b.turn * Vec3::Y).y > 0.6 && b.at.y < 0.05 * LONG), "arm {k}");
    }
}

/// The bend is never faster than 50 cm/s and is fastest late, and the arm grows
/// as far as it must.
#[test]
fn it_reaches_as_measured() {
    for far in [0.30, 0.55] {
        let mut o = one();
        let still = Ask { place: o.at, hurry: false };
        go(&mut o, 1.0, still, |_| ());
        let place = o.limbs[1].at[0] + Vec3::new(-0.3, 0.5, 0.8).normalize() * far;
        o.reach(1, Some(place));
        let took = o.limbs[1].reach.unwrap().2;
        assert!((0.5..2.0).contains(&took), "{far} m in {took} s");
        go(&mut o, took + 0.8, still, |_| ());
        let l = &o.limbs[1];
        let near = l.at.iter().map(|p| p.distance(place)).fold(f32::MAX, f32::min);
        assert!(near < 0.05 * LONG, "{near} m off at {far}");
        let most = l.grown[..23].iter().copied().fold(0.0, f32::max);
        if far > LONG {
            assert!((1.3..1.98).contains(&most), "grew {most}");
        } else {
            assert!(most < 1.1, "grew {most}");
        }
        o.reach(1, None);
        go(&mut o, 4.0, still, |_| ());
        assert_eq!(o.standing(), 8);
    }
    let speed: Vec<f32> = (0..100).map(|k| runs((k + 1) as f32 / 100.0) - runs(k as f32 / 100.0)).collect();
    let top = speed.iter().copied().fold(0.0, f32::max);
    let when = speed.iter().position(|v| *v == top).unwrap();
    assert!((60..80).contains(&when) && (runs(1.0) - 1.0).abs() < 1e-5);
    // 30 cm at 50 cm/s
    let fastest = top * 100.0 * 0.30 / takes(0.30);
    assert!((0.45..0.55).contains(&fastest), "{fastest}");
}

#[test]
fn it_swims_and_jets_as_measured() {
    for (hurry, pace) in [(false, 1.27), (true, 1.73)] {
        let mut o = one();
        let ask = Ask { place: Vec3::new(0.0, 6.0, 9.0), hurry };
        go(&mut o, 4.0, ask, |_| ());
        let (from, lead) = (o.at, o.vel.normalize());
        let (mut least, mut most) = (9.0f32, 0.0f32);
        go(&mut o, 6.0 * STROKE[0], ask, |o| {
            // how wide its arms are, off the way it came
            let wide = o.limbs.iter().map(|l| (l.at[12] - l.at[0]).angle_between(-lead)).sum::<f32>() / 8.0;
            (least, most) = (least.min(wide), most.max(wide));
        });
        let v = o.at.distance(from) / (6.0 * STROKE[0]) / BODY;
        assert!((0.85..1.15).contains(&(v / pace)), "{v} body lengths a second, not {pace}");
        if hurry {
            assert!(most < 0.4, "its arms trail {most} rad off");
        } else {
            assert!(least < 0.6 && most > 1.0, "its arms go from {least} to {most}");
        }
    }
}

/// No joint is thrown or stretched past what an arm can do, whatever is asked.
#[test]
fn nothing_jerks() {
    let mut o = one();
    let mut last: [Vec<Vec3>; 2] = Default::default();
    let mut worst = 0.0f32;
    for k in 0..60 * 40 {
        let t = k as f32 * DT;
        let (place, hurry) = match (t / 5.0) as u32 % 4 {
            0 => (Vec3::new(1.0, 0.0, 2.0), false),
            1 => (Vec3::new(-1.0, 1.0, 1.0), false),
            2 => (Vec3::new(2.0, 1.0, -1.0), true),
            _ => (Vec3::new(o.at.x, 0.0, o.at.z), false),
        };
        // hills
        o.step(DT, Ask { place, hurry }, |p| 0.05 * (p.x * 3.0).sin() * (p.y * 2.0).cos());
        let all: Vec<Vec3> = (0..8).flat_map(|k| o.arm(k)).map(|b| b.at).collect();
        assert!(all.iter().all(|p| p.is_finite()));
        if k > 2 {
            for (p, (a, b)) in all.iter().zip(last[0].iter().zip(&last[1])) {
                worst = worst.max((*p - *a * 2.0 + *b).length() / DT / DT);
            }
        }
        last.swap(0, 1);
        last[0] = all;
        for l in &o.limbs {
            assert!(l.grown[..23].iter().all(|g| (0.3..2.3).contains(g)), "{:?} at {t}", l.grown);
        }
    }
    assert!(worst < 150.0, "thrown with {worst} m/s2");
}

#[test]
fn tentacles_strike_as_measured() {
    // a stalk of 70 mm
    let v = (0..60).map(|k| (strike((k + 1) as f32 * 1e-3) - strike(k as f32 * 1e-3)) * 0.070 / 1e-3).fold(0.0, f32::max);
    assert!((1.75..2.5).contains(&v), "{v} m/s");
    assert!((0.43..0.80).contains(&strike(0.04)) && strike(1.0) < 1e-4);
}

/// Our own Kraken: arms of 15 m. It goes by the same rules, and slower.
#[test]
fn a_kraken_takes_its_time() {
    let mut o = Octopus::new(eight(15.0, 5.0), 5.0, Vec3::Y * 3.75, 0.0, 0.6);
    o.sits(|_| 0.0);
    let ask = Ask { place: Vec3::new(0.0, 0.0, 90.0), hurry: false };
    let (mut last, mut fast) = (Vec::new(), 0.0f32);
    go(&mut o, 40.0, ask, |o| {
        assert!((1..=6).contains(&o.standing()) || o.vel.with_y(0.0).length() < 0.2, "{} arms hold", o.standing());
        let tips: Vec<Vec3> = o.limbs.iter().map(|l| l.at[23]).collect();
        fast = tips.iter().zip(&last).map(|(a, b): (&Vec3, &Vec3)| a.distance(*b) / DT).fold(fast, f32::max);
        last = tips;
    });
    assert!(o.at.z > 12.0, "it got to {}", o.at);
    assert!(fast < 15.0, "a tip goes {fast} m/s");
}

/// How far apart two neighbours are, seen from the middle, where the web ends.
fn nearest(o: &Octopus) -> f32 {
    let back = o.turn.inverse();
    let mut round: Vec<(f32, f32)> = o
        .limbs
        .iter()
        .map(|l| {
            let k = l.along.partition_point(|a| *a < WEB) - 1;
            let p = back * (l.at[k] - o.at);
            (l.built.out.x.atan2(l.built.out.z), p.x.atan2(p.z))
        })
        .collect();
    round.sort_by(|a, b| a.0.total_cmp(&b.0));
    (0..round.len())
        .map(|i| {
            let (a, b) = (round[i], round[(i + 1) % round.len()]);
            let was = (b.0 - a.0).rem_euclid(TAU);
            was + (b.1 - a.1 - was + PI).rem_euclid(TAU) - PI
        })
        .fold(f32::MAX, f32::min)
}

#[test]
fn neighbours_keep_apart_so_the_web_never_pinches() {
    let (mut worst, mut all) = (f32::MAX, Vec::new());
    for n in 0..12 {
        let mut o = Octopus::new(eight(0.80, 0.30), 0.30, Vec3::Y * 0.21, 0.0, n as f32 * 0.083);
        o.sits(|_| 0.0);
        assert!(nearest(&o) > 0.3, "sitting {n}: {}", nearest(&o));
        let a = n as f32 * 0.7;
        for i in 0..1800 {
            let place = if i < 1200 { Vec3::new(a.sin(), 0.05, a.cos()) * 3.0 } else { o.at };
            o.step(1.0 / 60.0, Ask { place, hurry: false }, |_| 0.0);
            worst = worst.min(nearest(&o));
            all.push(nearest(&o));
        }
    }
    all.sort_by(f32::total_cmp);
    println!("nearest {worst}, 1 in 100 {}, middle {}", all[all.len() / 100], all[all.len() / 2]);
    assert!(worst > 0.02 && all[all.len() / 100] > 0.2, "{worst}");
}

#[test]
fn it_breathes_ten_times_a_minute_and_in_faster_than_out() {
    let mut o = Octopus::new(eight(0.80, 0.30), 0.30, Vec3::Y * 0.21, 0.0, 0.3);
    o.sits(|_| 0.0);
    let (mut ups, mut tops, mut was, mut rose) = (0, 0, o.full(), false);
    let at = o.at;
    for _ in 0..3600 {
        o.step(1.0 / 60.0, Ask { place: at, hurry: false }, |_| 0.0);
        let up = o.full() > was;
        ups += i32::from(up);
        tops += i32::from(rose && !up);
        (was, rose) = (o.full(), up);
        assert!((0.0..=1.0).contains(&was), "{was}");
    }
    assert!((8..=12).contains(&tops), "{tops}");
    assert!(ups < 3600 / 3 + 120, "{ups}");
    let high = o.at.y / 0.80;
    assert!((0.22..0.30).contains(&high), "{high}");
}

#[test]
fn a_jet_empties_the_sack_and_drives_it_on() {
    let mut o = Octopus::new(eight(0.80, 0.30), 0.30, Vec3::Y * 1.5, 0.0, 0.3);
    let (mut least, mut most, mut was) = (f32::MAX, f32::MIN, o.full());
    for i in 0..900 {
        let place = o.at + Vec3::Z * 5.0;
        o.step(1.0 / 60.0, Ask { place, hurry: true }, |_| 0.0);
        assert!((o.full() - was).abs() < 0.25, "{was} {}", o.full());
        was = o.full();
        if i > 300 {
            (least, most) = (least.min(was), most.max(was));
        }
    }
    assert!(least < -0.8 && most > 0.6, "{least} {most}");
    // the siphon points along the arms, against the way it goes
    let jet = o.trunk().0 * o.aim() * Vec3::NEG_Z;
    assert!(jet.dot(o.vel.normalize()) < -0.5, "{jet}");
}
