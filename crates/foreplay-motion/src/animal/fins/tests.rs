// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use super::*;

const FOLDS: [f32; 4] = [0.105, 0.21, 0.31, 0.405];

/// Height of the wing `s` spans out, as its folds stand.
fn height(folds: [[f32; 2]; 4], s: f32) -> f32 {
    let (mut up, mut high, mut from) = (0.0f32, 0.0, 0.0);
    for ([lift, _], at) in folds.into_iter().zip(FOLDS) {
        high += up.sin() * (at.min(s) - from).max(0.0);
        from = at;
        up += lift;
    }
    high + up.sin() * (s - from).max(0.0)
}

#[test]
fn wings_go_as_far_as_measured() {
    for w in [MANTA, BAT_RAY] {
        let tips: Vec<f32> = (0..400)
            .map(|i| height(w.folds(FOLDS, i as f32 / 400.0, 1.0), 0.5))
            .collect();
        let top = tips.iter().copied().fold(f32::MIN, f32::max);
        let low = tips.iter().copied().fold(f32::MAX, f32::min);
        assert!(
            ((top - low) / w.tips[0] - 1.0).abs() < 0.12,
            "{}",
            top - low
        );
        assert!(top > -low, "higher above the back than below");
    }
    // 30 degrees at three quarters of the way out.
    let most = (0..400)
        .map(|i| {
            let f = MANTA.folds(FOLDS, i as f32 / 400.0, 1.0);
            f[..3].iter().map(|f| f[1]).sum::<f32>()
        })
        .fold(0.0f32, f32::max);
    assert!((most.to_degrees() - 30.0).abs() < 8.0, "{most}");
}

/// The front edge is down while the wing goes down, and up while it goes up.
#[test]
fn a_wing_is_turned_the_way_it_goes() {
    let of = |p| MANTA.folds(FOLDS, p, 1.0).iter().map(|f| f[1]).sum::<f32>();
    assert!(of(0.3) > 0.3 && of(0.8) < -0.3, "{} {}", of(0.3), of(0.8));
}

#[test]
fn rays_beat_as_often_as_measured() {
    assert!((MANTA.rate(1.0) - 0.412).abs() < 1e-3);
    // Half as wide as a bat ray, the cownose ray beats once a second at 0.6
    // m/s; twice as wide, a manta 0.36 times at 0.75.
    let bat = BAT_RAY.rate(0.65 / 0.52);
    assert!((0.36..1.0).contains(&bat), "{bat}");
    // A river stingray 12.8 cm long: 2.5 waves a second at 1.5 lengths, 3.8
    // at 2.5.
    for (speed, is) in [(1.5, 2.53), (2.5, 3.80)] {
        let of = STINGRAY.rate(speed);
        assert!((of / is - 1.0).abs() < 0.12, "{of} for {is}");
    }
}

/// Its waves run back, and its front hardly moves.
#[test]
fn the_rim_waves_from_front_to_rear() {
    let when = |x: f32| {
        (0..1000)
            .map(|i| 0.9 + i as f32 / 1000.0)
            .max_by(|a, b| {
                STINGRAY
                    .high(x, *a, 1.0)
                    .total_cmp(&STINGRAY.high(x, *b, 1.0))
            })
            .unwrap()
    };
    assert!(when(0.6) > when(0.5) && when(0.7) > when(0.6));
    let most = |x| {
        (0..100)
            .map(|i| STINGRAY.high(x, i as f32 / 100.0, 1.0))
            .fold(0.0f32, f32::max)
    };
    assert!(most(0.1) < 0.2 * most(0.7));
    assert!((2.0 * most(0.7) / STINGRAY.reach - 1.0).abs() < 0.02);
}

#[test]
fn a_turtle_turns_its_flippers_as_measured() {
    let deg = |p: f32| GREEN_TURTLE.at(p).z.to_degrees();
    // On the way down and on the way up.
    assert!((deg(0.10) - 72.4).abs() < 6.0, "{}", deg(0.10));
    assert!((deg(0.74) + 27.9).abs() < 6.0, "{}", deg(0.74));
    let up = |p: f32| GREEN_TURTLE.at(p).x;
    assert!(up(0.197) < up(0.0) - 1.0 && up(0.857) > up(0.577) + 1.0);
    // A shell of 0.61 m at 0.6 m/s is one shell a second; a grown one half.
    assert!((0.18..0.22).contains(&GREEN_TURTLE.rate(0.56)));
}

#[test]
fn a_sea_lion_claps_and_glides() {
    let o = SEA_LION;
    // Nothing moves as a glide begins and ends.
    let e = 0.004;
    assert_eq!(o.at(0.0), o.at(1.0));
    assert!(o.at(e).distance(o.at(0.0)) < 0.004 && o.at(1.0 - e).distance(o.at(1.0)) < 0.004);
    assert!(o.at(0.40).x > 0.8 && o.at(0.84).x < -0.9);
    assert!((o.glide(0.75) - 1.38).abs() < 0.02 && o.glide(2.4) < 0.1);
}

/// No stroke has a corner anywhere.
#[test]
fn strokes_are_round() {
    for o in [GREEN_TURTLE, SEA_LION] {
        let e = 1e-3;
        for i in 0..1000 {
            let p = i as f32 / 1000.0;
            let (a, b, c) = (o.at(p - e), o.at(p), o.at(p + e));
            let bend = ((c - b) - (b - a)).length() / e;
            assert!(bend < 0.35, "{bend} at {p}");
        }
    }
}

/// How the speed of one goes up and down as it strokes, against the average.
fn speeds(o: Oar, speed: f32) -> [f32; 2] {
    let (mut ride, dt) = (Ride::default(), 1.0 / 60.0);
    let (mut t, mut all) = (0.0f32, Vec::new());
    let rate = o.rate(speed);
    let each = o.takes.map_or(1.0 / rate, |t| t + o.glide(speed));
    for i in 0..6000 {
        t = (t + dt) % each;
        let p = t / o.takes.unwrap_or(each);
        let push = if p < 1.0 { o.push(p) } else { 0.0 };
        ride.step(dt, push, o.usual(speed), 0.0, rate);
        if i > 3000 {
            all.push(1.0 + o.ride[0] * ride.surge());
        }
    }
    let mean = all.iter().sum::<f32>() / all.len() as f32;
    assert!((mean - 1.0).abs() < 0.03, "{mean}");
    [
        all.iter().copied().fold(f32::MAX, f32::min),
        all.iter().copied().fold(f32::MIN, f32::max),
    ]
}

#[test]
fn strokes_drive_them_on() {
    let [low, high] = speeds(GREEN_TURTLE, 0.56);
    assert!((high - 0.71 / 0.602).abs() < 0.05, "{low} to {high}");
    // What a sea lion loses in a glide by its drag: about 0.4 m/s each second
    // at 2.2 m/s.
    let [low, high] = speeds(SEA_LION, 0.8);
    assert!((0.12..0.35).contains(&(high - low)), "{low} to {high}");
}
