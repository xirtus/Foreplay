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
fn the_tips_go_as_far_as_filmed() {
    for (name, way, bones) in ALL {
        for strain in [0.0, 1.0] {
            let all = beat(&way, Wing { bones }, strain);
            let top = all.iter().map(|a| a[0]).fold(f32::MIN, f32::max);
            let low = all.iter().map(|a| a[0]).fold(f32::MAX, f32::min);
            let wants = way.stroke(strain);
            println!("{name}: {low:.1} to {top:.1}, wants {wants:.1}");
            assert!((top - low - wants).abs() < 0.12 * wants, "{name}");
            // The top is where the beat begins.
            let first = all.iter().position(|a| a[0] == top).unwrap_or(0) as f32;
            let first = (first / N as f32 + 0.5).fract() - 0.5;
            assert!(first.abs() < 0.07, "{name}: {first}");
        }
    }
}

/// The joints go where the film says, for a bird as large as the one in it:
/// the way from bones to angles and back loses nothing.
#[test]
fn the_joints_follow_the_film() {
    for film in [&PELICAN_FILM, &GULL_FILM, &CRANE_FILM, &GOOSE_FILM] {
        let way = Way {
            film,
            span: film.span,
            folds: 1.0,
            ..GULL
        };
        let wing = Wing {
            bones: [0.3, 0.33, 0.5],
        };
        for i in 0..40 {
            let phase = i as f32 / 40.0;
            let at = way.limb(wing, phase, 1.0, 0.0).places(wing);
            let of = |line: [&[f32]; 2]| {
                line.map(|l| {
                    let (mean, off) = super::line(l, phase + film.top);
                    (mean + off).to_radians()
                })
            };
            for (d, [up, back]) in [
                (at[2] - at[0], of(film.arm)),
                (at[3] - at[2], of(film.hand)),
            ] {
                let wants = Bend {
                    up,
                    back,
                    roll: 0.3,
                }
                .turn(1.0)
                    * Vec3::X;
                assert!(d.normalize().distance(wants) < 1e-3, "{phase}: {d} {wants}");
            }
        }
    }
}

/// Wide open while it pushes, drawn in on the way up, with the hand hanging
/// below the arm as the wrist goes up.
#[test]
fn a_wing_pushes_open_and_comes_up_folded() {
    for (name, way, bones) in ALL {
        let all = beat(&way, Wing { bones }, 0.0);
        let down = all[(0.5 * way.film.down * N as f32) as usize][1];
        // Birds with long hands draw them in at the bottom, gulls keep them so
        // all the way up.
        let least = |from: f32, to: f32| {
            all[(from * N as f32) as usize..(to * N as f32) as usize]
                .iter()
                .map(|a| a[1])
                .fold(f32::MAX, f32::min)
        };
        let up = least(way.film.down, 1.0);
        assert!(down > 0.85, "{name}: {down}");
        assert!(up < down - 0.06, "{name}: {up} {down}");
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
            assert!(a < 8.0 * round * round, "{name}: {}", a / (round * round));
        }
    }
}

/// On still wings nothing is left of the beat.
#[test]
fn still_wings_are_still() {
    for (_, way, bones) in ALL {
        let of = |p| way.limb(Wing { bones }, p, 0.0, 0.3).places(Wing { bones });
        let (a, b) = (of(0.1), of(0.7));
        assert!(a.iter().zip(b).all(|(a, b)| a.distance(b) < 1e-5));
    }
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A gliding pelican's wings go to and fro as much and as fast as on film: arms
/// 1.1 to 1.7 degrees, hands 0.9 to 1.8, the whole bird 1.7, and the two wings
/// are not alike.
#[test]
fn a_glide_is_never_still() {
    const N: usize = 60_000;
    let dt = 1.0 / 60.0;
    let all: Vec<Float> = (0..N).map(|i| PELICAN.floats(i as f32 * dt, 0.3)).collect();
    let of = |f: &dyn Fn(&Float) -> f32| {
        let v: Vec<f32> = all.iter().map(|a| f(a).to_degrees()).collect();
        let mean = v.iter().sum::<f32>() / N as f32;
        let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / N as f32).sqrt();
        let fast = (v
            .windows(2)
            .map(|w| ((w[1] - w[0]) / dt).powi(2))
            .sum::<f32>()
            / N as f32)
            .sqrt();
        [sd, std::f32::consts::TAU * sd / fast]
    };
    let arm = of(&|a| a.arms[0]);
    let hand = of(&|a| a.hands[1]);
    let roll = of(&|a| a.roll);
    let apart = of(&|a| a.arms[0] - a.arms[1]);
    println!("arm {arm:.2?}, hand {hand:.2?}, roll {roll:.2?}, apart {apart:.2?}");
    assert!((1.1..1.7).contains(&arm[0]) && (0.42..0.56).contains(&arm[1]));
    assert!((0.9..1.8).contains(&hand[0]) && (0.38..0.55).contains(&hand[1]));
    assert!((1.4..2.0).contains(&roll[0]) && (0.6..0.8).contains(&roll[1]));
    assert!(apart[0] > 1.0);
}
