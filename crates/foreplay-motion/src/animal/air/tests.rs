use super::*;

/// Every kind, with a wing about like its own.
const ALL: [(&str, Way, [f32; 3]); 13] = [
    ("western gull", WESTERN_GULL, [0.13, 0.15, 0.39]),
    ("brown pelican", PELICAN, [0.27, 0.32, 0.45]),
    ("cormorant", CORMORANT, [0.14, 0.15, 0.31]),
    ("tern", TERN, [0.08, 0.09, 0.30]),
    ("frigatebird", FRIGATEBIRD, [0.21, 0.26, 0.65]),
    ("condor", CONDOR, [0.35, 0.36, 0.75]),
    ("eagle", EAGLE, [0.22, 0.23, 0.51]),
    ("vulture", VULTURE, [0.17, 0.18, 0.48]),
    ("crow", CROW, [0.09, 0.11, 0.28]),
    ("owl", OWL, [0.13, 0.15, 0.37]),
    ("flamingo", FLAMINGO, [0.14, 0.15, 0.42]),
    ("macaw", MACAW, [0.08, 0.10, 0.34]),
    ("toucan", TOUCAN, [0.05, 0.06, 0.16]),
];

const N: usize = 400;

/// How far the line to the tip is above level, in degrees, and how much of its
/// length the wing reaches out, all through a beat.
fn beat(way: &Way, wing: Wing, strain: f32) -> Vec<[f32; 2]> {
    let long: f32 = wing.bones.iter().sum();
    (0..N)
        .map(|i| {
            let limb = way.limb(wing, i as f32 / N as f32, 1.0, strain);
            let tip = limb.places(wing)[3];
            [
                tip.y.atan2(tip.with_y(0.0).length()).to_degrees(),
                // Not counting how far back it lies: that is no reach.
                tip.with_z(0.0).length() / long,
            ]
        })
        .collect()
}

#[test]
fn the_tips_go_as_far_as_measured() {
    for (name, way, bones) in ALL {
        for (k, strain) in [0.0, 1.0].into_iter().enumerate() {
            let all = beat(&way, Wing { bones }, strain);
            let top = all.iter().map(|a| a[0]).fold(f32::MIN, f32::max);
            let low = all.iter().map(|a| a[0]).fold(f32::MAX, f32::min);
            let open = all.iter().map(|a| a[1]).fold(f32::MAX, f32::min);
            println!(
                "{name}: {low:.1} to {top:.1}, wants {}, open {open:.2}",
                way.stroke[k]
            );
            assert!(
                (top - low - way.stroke[k]).abs() < 0.07 * way.stroke[k],
                "{name}"
            );
            // Down as far as the top is high, but for the middle of the stroke.
            assert!((0.5 * (top + low) - way.high).abs() < 6.0, "{name}");
            assert!((open - way.open[k]).abs() < 0.09, "{name}: open {open}");
        }
    }
}

/// Wide open while it pushes, drawn in on the way up.
#[test]
fn a_wing_pushes_open_and_comes_up_folded() {
    for (name, way, bones) in ALL {
        let all = beat(&way, Wing { bones }, 0.0);
        let at = |p: f32| all[(p * N as f32) as usize][1];
        assert!(at(0.5 * way.down) > 0.93, "{name}: {}", at(0.5 * way.down));
        let up = at(way.down + 0.5 * (1.0 - way.down));
        assert!(up < way.open[0] + 0.15, "{name}: {up}");
    }
}

/// The formula gives the beats that were measured, to a fifth.
#[test]
fn beats_follow_from_weight_and_wings() {
    for (way, weight, span, area) in [
        (PELICAN, 2.65, 2.10, 0.45),
        (CORMORANT, 1.41, 1.16, 0.179),
        (FRIGATEBIRD, 1.52, 2.29, 0.408),
        (VULTURE, 1.55, 1.75, 0.442),
    ] {
        let is = beats(weight, span, area);
        assert!(
            (is / way.beats[0] - 1.0).abs() < 0.2,
            "{is} {}",
            way.beats[0]
        );
    }
}

/// It never throws a joint, however it starts and stops.
#[test]
fn a_beat_is_round() {
    for (name, way, bones) in ALL {
        let wing = Wing { bones };
        let long: f32 = bones.iter().sum();
        let dt = 1.0 / 240.0;
        let (mut phase, mut was) = (0.0f32, Vec::new());
        for i in 0..960 {
            let t = i as f32 * dt;
            let full = smooth(0.0, 0.8, t) * smooth(3.6, 2.8, t);
            let limb = way.limb(wing, phase, full, smooth(1.0, 2.0, t));
            phase = (phase + dt * way.rate(smooth(1.0, 2.0, t))).fract();
            was.push(limb.places(wing)[3] / long);
        }
        // Against a tip that swings just as fast without any kink.
        let round = way.beats[1] * TAU;
        for w in was.windows(3) {
            let a = (w[2] - 2.0 * w[1] + w[0]).length() / (dt * dt);
            assert!(a < 5.0 * round * round, "{name}: {}", a / (round * round));
        }
    }
}

/// On still wings nothing is left of the beat.
#[test]
fn still_wings_are_still() {
    for (_, way, bones) in ALL {
        let of = |p| way.limb(Wing { bones }, p, 0.0, 0.3).places(Wing { bones });
        assert_eq!(of(0.1), of(0.7));
    }
}
