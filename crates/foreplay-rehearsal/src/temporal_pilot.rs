// SPDX-License-Identifier: MPL-2.0
//! Optional procedural training pilots. Only the swim comparison reads local
//! reference networks for evaluation. All training data comes from own.rs and swim.rs.

use super::{det_learn_core, det_steps};
use crate::learn;
use bevy_math::Quat;
use foreplay_motion::instinct::{Instinct, JOINTS, TIPS};
use foreplay_motion::own::{self, Style};
use foreplay_motion::skeleton::{Clip, Globals, Skeleton};

const SEEDS: [u64; 3] = [17, 23, 41];
const WIDTH: usize = 48;
const BUDGET: f32 = 30.0;
const SOURCE: &str =
    "Foreplay own.rs procedural locomotion pilot v1 (training variants A and B), seed 17";

// Interpolate speed, direction, phase and style on the held-out take. Do
// not split frames, and never use a mirror of an exam take for training.
fn family_set(i: usize) -> [(&'static str, Clip); 6] {
    let s = [Style::relaxed(), Style::confident(), Style::default()][i];
    let speed = [1.1, 1.9, 1.5][i];
    let phase = [0.1, 0.35, 0.23][i];
    [
        ("walk", own::walk(&s)),
        ("run", own::run(&s, [2.8, 4.5, 3.6][i])),
        ("turn", own::turn(&s, [1.2, 4.0, 2.4][i], 1.8, phase)),
        ("strafe", own::strafe(&s, [60., 100., 85.][i], speed)),
        ("back", own::strafe(&s, 180., speed)),
        ("start-stop", own::strafe_burst(&s, 90., speed, phase)),
    ]
}

// Compare normalized relative rotations so quaternion sign does not matter.
// An atan2 measure retains precision for small inter-frame differences.
fn degrees(a: Quat, b: Quat) -> f64 {
    let q = a.inverse() * b;
    (2.0 * q.xyz().length().atan2(q.w.abs())).to_degrees() as f64
}

// Use the same mirrored pose inference as the runtime. Measure raw network
// accuracy before IK can conceal an error. Changes are local angular steps,
// not the absolute speed of the output, so a frozen pose still pays for motion.
fn score(sk: &Skeleton, net: &Instinct, clip: &Clip) -> [f64; 2] {
    let tips = TIPS.map(|n| sk.find(&[n]).unwrap());
    let joints = JOINTS.map(|n| sk.find(&[n]).unwrap());
    let mut g = Globals::default();
    let mut predicted = vec![Quat::IDENTITY; sk.len()];
    let mut prev = predicted.clone();
    let (mut pose, mut change) = (0.0, 0.0);
    assert!(clip.len() >= 2);
    for t in 0..clip.len() {
        sk.fk(clip.root[t], &clip.rot[t], &mut g);
        net.pose(
            sk,
            (g.pos[0], g.rot[0]),
            tips.map(|j| g.pos[j]),
            &mut predicted,
        );
        for j in joints {
            pose += degrees(predicted[j], clip.rot[t][j]);
            if t > 0 {
                change += degrees(
                    prev[j].inverse() * predicted[j],
                    clip.rot[t - 1][j].inverse() * clip.rot[t][j],
                );
            }
        }
        prev.copy_from_slice(&predicted);
    }
    let errors = [
        pose / (clip.len() * joints.len()) as f64,
        change / ((clip.len() - 1) * joints.len()) as f64,
    ];
    assert!(errors.iter().all(|v| v.is_finite()));
    errors
}

#[test]
#[ignore = "explicit seeded body-network training pilot"]
fn procedural_temporal_pilot() {
    let sk = own::skeleton();
    let train = [family_set(0), family_set(1)];
    let exam = family_set(2);
    let (rows, linked): (Vec<_>, Vec<_>) = train
        .iter()
        .flatten()
        .flat_map(|(_, c)| learn::sequence(&sk, c, c.len()))
        .unzip();
    let pairs = linked.iter().filter(|&&v| v).count();
    assert_eq!(pairs, rows.len() - 2 * train.iter().flatten().count());
    for (_, c) in &exam {
        assert!(train.iter().flatten().all(|(_, t)| c.rot != t.rot));
    }
    println!(
        "pilot steps={} width={WIDTH} rows={} links={pairs}",
        det_steps(BUDGET),
        rows.len()
    );
    let mut totals = [[0.0; 4]; 6];
    let mut first = None;
    let mut seed_wins = 0;
    for seed in SEEDS {
        let fit = |l: &[bool]| {
            det_learn_core(
                &rows,
                l,
                &[WIDTH],
                BUDGET,
                seed,
                SOURCE.replace("seed 17", &format!("seed {seed}")),
                None,
                |_, _| {},
            )
        };
        let plain = fit(&[]);
        let paired = fit(&linked);
        let mut average = [0.0; 4];
        for (i, (name, clip)) in exam.iter().enumerate() {
            let a = score(&sk, &plain, clip);
            let b = score(&sk, &paired, clip);
            let values = [a[0], b[0], a[1], b[1]];
            for j in 0..4 {
                totals[i][j] += values[j] / SEEDS.len() as f64;
                average[j] += values[j] / exam.len() as f64;
            }
            println!(
                "pilot {seed} {name} {} {} {values:.8?}",
                clip.len(),
                clip.fps
            );
        }
        println!("pilot seed {seed} {average:.8?}");
        if average[3] < average[2] {
            seed_wins += 1;
        }
        if first.is_none() {
            first = Some(paired);
        }
    }
    let mean = totals.iter().fold([0.0; 4], |v, row| {
        std::array::from_fn(|i| v[i] + row[i] / exam.len() as f64)
    });
    println!("pilot mean {mean:.8?} change_wins={seed_wins}");
    // A pilot must help on average, across seeds and without hiding large
    // regressions on one family. Export only the prespecified first seed.
    let pass = seed_wins == SEEDS.len()
        && mean[3] < mean[2] * 0.99
        && mean[1] <= mean[0] * 1.01
        && totals
            .iter()
            .all(|r| r[1] <= r[0] * 1.05 && r[3] <= r[2] * 1.05);
    println!("pilot accepted={pass}");
    if pass && let Some(dir) = std::env::var_os("FOREPLAY_PILOT_DIR") {
        use std::io::Write;
        let bytes = first.unwrap().to_bytes();
        assert!(Instinct::from_bytes(&bytes).is_some());
        let out = std::path::PathBuf::from(dir).join("procedural-temporal-v1.bin");
        let mut f = std::fs::File::create_new(out).unwrap();
        f.write_all(&bytes).unwrap();
    }
}

use foreplay_motion::{comfort::Body, pack::fnv1a_64, swim};
use serde_json::json;

fn swim_take(swimmer: &swim::Swimmer, stroke: swim::Stroke, ease: f32, side: f32) -> Clip {
    let mut clip = Clip {
        fps: 30.,
        root: vec![],
        rot: vec![],
    };
    let mut moment = swim::Moment::default();
    let n = (swim::seconds(stroke) * clip.fps).round() as usize;
    for i in 0..n {
        swimmer.at_with_cadence(
            stroke,
            i as f32 / n as f32,
            0.,
            ease,
            Some(side),
            &mut moment,
        );
        clip.root.push(moment.root);
        clip.rot.push(moment.rot.clone());
    }
    clip
}

/// World-position deviations from the animated targets. The head is a moving
/// target. This measures corruption of the plan, not absolute bob or sway.
fn contacts(
    sk: &Skeleton,
    body: &Body,
    net: &Instinct,
    clip: &Clip,
) -> ([f32; 3], [f64; 3], usize) {
    let tips = TIPS.map(|n| sk.find(&[n]).unwrap());
    let mut g = Globals::default();
    let mut max = [0f32; 3];
    let mut sum = [0f64; 3];
    let mut unchanged = 0;
    for i in 0..clip.len() {
        sk.fk(clip.root[i], &clip.rot[i], &mut g);
        let orig = g.clone();
        net.advise(sk, body, 0.5, &mut g);
        if g.pos
            .iter()
            .zip(&orig.pos)
            .all(|(p, q)| p.distance(*q) <= 1e-5)
        {
            unchanged += 1;
        }
        for (k, j) in tips.into_iter().enumerate() {
            let mm = 1000. * g.pos[j].distance(orig.pos[j]);
            assert!(mm.is_finite());
            max[k / 2] = max[k / 2].max(mm);
            sum[k / 2] += mm as f64 / (clip.len() * if k < 4 { 2 } else { 1 }) as f64;
        }
    }
    (max, sum, unchanged)
}

/// Shared unchanged v2 data split for transfer and the step-matched control.
fn mixed_split() -> (Vec<Clip>, Vec<(String, Clip)>, Vec<serde_json::Value>) {
    use swim::Stroke::{Crawl, Dolphin, Frog};
    let swimmer = swim::Swimmer::default();
    let mut train = Vec::new();
    let mut exam = Vec::new();
    let mut split = Vec::new();
    let mut add = |name: String, test: bool, clip: Clip| {
        split.push(
            json!({"id":name,"split": if test {"holdout"} else {"train"},
            "frames":clip.len(),"fps":clip.fps}),
        );
        if test {
            exam.push((name, clip));
        } else {
            train.push(clip);
        }
    };
    for (i, id) in ["A", "B", "C"].iter().enumerate() {
        for (name, c) in family_set(i) {
            add(format!("land/{name}/{id}"), i == 2, c);
        }
    }
    for stroke in swim::ALL {
        let held = matches!(stroke, Crawl | Dolphin | Frog);
        for (ease, side) in [(0., -1.), (1., 1.)] {
            if held && ease == 1. {
                continue;
            }
            add(
                format!("water/{stroke:?}/ease{ease}/side{side}"),
                held,
                swim_take(&swimmer, stroke, ease, side),
            );
        }
    }
    assert_eq!((train.len(), exam.len()), (28, 9));
    for (_, clip) in &exam {
        assert!(train.iter().all(|t| t.rot != clip.rot));
    }
    (train, exam, split)
}

#[test]
#[ignore = "requires local Apex and locomotion pilot weights for comparison"]
fn swim_transfer_pilot() {
    use std::io::Write;
    let dir = std::path::PathBuf::from(
        std::env::var_os("FOREPLAY_PILOT_DIR").expect("reference directory"),
    );
    let read = |name: &str| Instinct::from_bytes(&std::fs::read(dir.join(name)).unwrap()).unwrap();
    let v1 = read("procedural-temporal-v1.bin");
    let apex = read("instinct.bin");
    assert_eq!(v1.sources, SOURCE);
    assert!(apex.sources.starts_with("open-v6-apex-ema"));
    let sk = own::skeleton();
    let body = Body::human(&sk);
    let (train, exam, split) = mixed_split();
    let (rows, links): (Vec<_>, Vec<_>) = train
        .iter()
        .flat_map(|c| learn::sequence(&sk, c, c.len()))
        .unzip();
    let budget = 90.;
    let hidden = [96, 96];
    let source = format!(
        "Foreplay own.rs + swim.rs v2 seed 17, 1800 steps, hidden 96/96. {}",
        json!(split)
    );
    let mixed = det_learn_core(&rows, &links, &hidden, budget, 17, source, None, |_, _| {});
    // Matched optimizer budget and architecture for the land-only control.
    // Land takes precede swimming. Keep both sides of every mirrored pair.
    let land_rows: usize = train[..12].iter().map(|c| 2 * c.len()).sum();
    let control = det_learn_core(
        &rows[..land_rows],
        &links[..land_rows],
        &hidden,
        budget,
        17,
        "Foreplay own.rs land-only A and B control, seed 17".into(),
        None,
        |_, _| {},
    );
    let mut results = vec![];
    let mut hashes = serde_json::Map::new();
    let mut land = [[0.; 2]; 4];
    let mut water = [[0.; 2]; 4];
    let mut max_mm = 0f32;
    for (k, (label, net)) in [
        ("v1", &v1),
        ("apex", &apex),
        ("mixed", &mixed),
        ("land_control", &control),
    ]
    .into_iter()
    .enumerate()
    {
        hashes.insert(
            label.to_string(),
            json!(format!("{:016x}", fnv1a_64(&net.to_bytes()))),
        );
        for (name, clip) in &exam {
            let errors = score(&sk, net, clip);
            let (max, mean, unchanged) = contacts(&sk, &body, net, clip);
            if k == 2 {
                max_mm = max.into_iter().fold(max_mm, f32::max);
            }
            let totals = if name.starts_with("land/") {
                &mut land
            } else {
                &mut water
            };
            for i in 0..2 {
                totals[k][i] += errors[i];
            }
            results.push(
                json!({"network":label,"id":name,"pose_deg":errors[0],"change_deg":errors[1],
                "max_mm":max,"mean_mm":mean,"unchanged_frames":unchanged}),
            );
        }
    }
    // Retain only as an offline study, without routing or auto-installation.
    let qualified = max_mm <= 12.1
        && (0..2).all(|i| water[2][i] < water[0][i] && land[2][i] <= land[0][i] * 1.05);
    println!(
        "swim_pilot {}",
        json!({"version":2,"seed":17,"hidden":hidden,"steps":det_steps(budget),
        "land_control_rows":land_rows,"rows":rows.len(),"links":links.iter().filter(|&&x|x).count(),"qualified":qualified,"split":split,
        "model_fnv1a64":hashes,"metrics":results})
    );
    if qualified && let Some(out) = std::env::var_os("FOREPLAY_SWIM_EXPORT_DIR") {
        let bytes = mixed.to_bytes();
        assert!(Instinct::from_bytes(&bytes).is_some());
        let file = std::path::PathBuf::from(out).join("procedural-swim-v2.bin");
        std::fs::File::create_new(file)
            .unwrap()
            .write_all(&bytes)
            .unwrap();
    }
}

#[path = "adviser_pilot.rs"]
mod adviser_pilot;
