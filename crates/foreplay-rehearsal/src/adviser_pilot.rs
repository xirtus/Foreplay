// SPDX-License-Identifier: MPL-2.0
//! Three independent procedural advisers. Each neighboring pair shares
//! handoff examples, never weights. Held-out takes supply evaluation only.
use super::*;
use bevy_math::Vec3;
use foreplay_motion::{
    duo::Build,
    instinct::{AdviserBank, AdviserHistory, AdviserRoute},
    wade::{Wader, Wading, Wish},
};
use std::{io::Write, path::PathBuf};

fn powder(sk: &Skeleton, depth: f32, turn: f32, seed: u32) -> Clip {
    let snow = |_: f32, _: f32, load: f32| depth * (1. - load.clamp(0., 1.).sqrt());
    let mut w = Wader::new(Build::plain(1.75), Vec3::ZERO, 0., &snow, seed);
    let mut now = Wading::default();
    let mut c = Clip {
        fps: 30.,
        root: vec![],
        rot: vec![],
    };
    for tick in 0..720 {
        let wish = Wish {
            velocity: if tick < 600 {
                Quat::from_rotation_y(if tick < 360 { 0. } else { turn }) * Vec3::Z * 1.4
            } else {
                Vec3::ZERO
            },
            effort: 4.,
            ..Wish::default()
        };
        w.step(1. / 120., &wish, &snow, &mut now);
        if tick % 4 == 3 {
            let g = &now.body;
            c.root.push(g.pos[0]);
            c.rot.push(
                sk.parents
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        p.map_or(g.rot[i], |j| g.rot[j].inverse() * g.rot[i])
                            .normalize()
                    })
                    .collect(),
            );
        }
    }
    c
}

// Controlled, short pose-space transitions. Joint rotations are interpolated
// on the skeleton; these are not observations of people crossing an actual shore.
fn bridge(a: &Clip, b: &Clip, offset: usize) -> Clip {
    let mut c = Clip {
        fps: 30.,
        root: vec![],
        rot: vec![],
    };
    for t in 0..48 {
        let i = (offset + t) % a.len();
        let j = (offset + t) % b.len();
        let x = t as f32 / 47.;
        let k = x * x * (3. - 2. * x);
        c.root.push(a.root[i].lerp(b.root[j], k));
        c.rot.push(
            a.rot[i]
                .iter()
                .zip(&b.rot[j])
                .map(|(a, b)| a.slerp(*b, k).normalize())
                .collect(),
        );
    }
    c
}

type Cases = Vec<(String, Clip)>;

// Break correlations between an arm recovery and a particular kick. The
// complete leg chains are local to the hips, so replacing them moves neither
// the pelvis nor the upper body. Keep each chain's native 30 Hz timing.
fn kick_drills(sk: &Skeleton, swimming: &Cases) -> Cases {
    let legs = JOINTS[14..]
        .iter()
        .map(|n| sk.find(&[n]).unwrap())
        .collect::<Vec<_>>();
    // Each stroke contributes adjacent ease 0 and 1 takes. Cross only
    // different strokes at matching ease, including the two breathing sides.
    assert_eq!(swimming.len() % 2, 0);
    let mut drills = Vec::new();
    for (i, (name, upper)) in swimming.iter().enumerate() {
        for (j, (kick, lower)) in swimming.iter().enumerate() {
            if i / 2 == j / 2 || i % 2 != j % 2 {
                continue;
            }
            let offset = (i * 11 + j * 7) % lower.len();
            let mut c = upper.clone();
            for (t, frame) in c.rot.iter_mut().enumerate() {
                for &joint in &legs {
                    frame[joint] = lower.rot[(t + offset) % lower.len()][joint];
                }
            }
            drills.push((format!("drill/{name}/{kick}/offset{offset}"), c));
        }
    }
    drills
}

#[derive(Clone, Copy, PartialEq)]
enum Handoff {
    Switch,
    Route,
    Settled,
}

fn degree_steps(
    sk: &Skeleton,
    body: &Body,
    bank: &AdviserBank,
    a: usize,
    b: usize,
    c: &Clip,
    method: Handoff,
) -> serde_json::Value {
    let mut plan = Globals::default();
    let mut prev: Option<(Globals, Globals)> = None;
    let mut route = AdviserRoute::default();
    let mut history = AdviserHistory::default();
    let ids = JOINTS.map(|n| sk.find(&[n]).unwrap());
    let tips = TIPS.map(|n| sk.find(&[n]).unwrap());
    let mut peak = [0f32; 3];
    let mut max = 0f64;
    let mut total = 0f64;
    for t in 0..c.len() {
        sk.fk(c.root[t], &c.rot[t], &mut plan);
        let mut g = plan.clone();
        let mut weights = [0.; 3];
        weights[if t < c.len() / 2 { a } else { b }] = 1.;
        if method != Handoff::Switch {
            weights = route.step(weights, 1. / c.fps);
        }
        if method == Handoff::Settled {
            history.advise(bank, sk, body, 0.5, weights, 1. / c.fps, &mut g);
            if weights.contains(&1.) || weights[2] == 0. {
                let mut direct = plan.clone();
                bank.advise(sk, body, 0.5, weights, &mut direct);
                assert_eq!(direct.rot, g.rot);
                assert_eq!(direct.pos, g.pos);
            }
        } else {
            bank.advise(sk, body, 0.5, weights, &mut g);
        }
        for (i, j) in tips.into_iter().enumerate() {
            let mm = 1000. * g.pos[j].distance(plan.pos[j]);
            assert!(mm.is_finite() && mm <= 12.1);
            peak[i / 2] = peak[i / 2].max(mm);
        }
        if let Some((before, after)) = &prev {
            let step = ids
                .iter()
                .map(|&j| {
                    degrees(
                        before.rot[j].inverse() * plan.rot[j],
                        after.rot[j].inverse() * g.rot[j],
                    )
                })
                .sum::<f64>()
                / ids.len() as f64;
            assert!(step.is_finite());
            max = max.max(step);
            total += step;
        }
        prev = Some((plan.clone(), g));
    }
    json!({"peak_joint_change_error_deg":max,"mean_joint_change_error_deg":total/(c.len()-1) as f64,"peak_mm":peak})
}

#[test]
#[ignore = "local specialist pilot writes three new FPINST01 files"]
fn train_adviser_bank() {
    let dir =
        PathBuf::from(std::env::var_os("FOREPLAY_ADVISER_DIR").expect("fresh output directory"));
    std::fs::create_dir_all(&dir).unwrap();
    assert!(AdviserBank::FILES.iter().all(|f| !dir.join(f).exists()));
    let sk = own::skeleton();
    let body = Body::human(&sk);
    let swimmer = swim::Swimmer::default();
    let mut train: [Cases; 3] = std::array::from_fn(|_| vec![]);
    let mut test: [Cases; 3] = std::array::from_fn(|_| vec![]);
    for i in 0..3 {
        let set = if i == 2 { &mut test } else { &mut train };
        for (n, c) in family_set(i) {
            set[0].push((format!("land/{n}/{i}"), c));
        }
    }
    for (i, d) in [4, 12, 24, 40, 56, 18, 34].into_iter().enumerate() {
        let set = if i >= 5 { &mut test } else { &mut train };
        for side in [-1, 1] {
            let seed = 43 + i as u32;
            let yaw = side as f32 * if i >= 5 { 0.44 } else { 0.66 };
            set[1].push((
                format!("snow/{d}cm/yaw{yaw}/seed{seed}"),
                powder(&sk, d as f32 / 100., yaw, seed),
            ));
        }
    }
    for stroke in swim::ALL {
        let held = matches!(
            stroke,
            swim::Stroke::Crawl | swim::Stroke::Dolphin | swim::Stroke::Frog
        );
        for (ease, side) in [(0., -1.), (1., 1.)] {
            if held && ease == 1. {
                continue;
            }
            let set = if held { &mut test } else { &mut train };
            set[2].push((
                format!("water/{stroke:?}/ease{ease}/side{side}"),
                swim_take(&swimmer, stroke, ease, side),
            ));
        }
    }
    let drills = kick_drills(&sk, &train[2]);
    assert_eq!(drills.len(), 112);
    train[2].extend(drills);
    let edges = [(0, 1), (1, 2), (0, 2)];
    for (a, b) in edges {
        for (i, j) in [(0, 0), (1, 2), (3, 4), (5, 6)] {
            let c = bridge(&train[a][i].1, &train[b][j].1, 12 + i * 3);
            let id = format!(
                "bridge/{}/{}/offset{}",
                train[a][i].0,
                train[b][j].0,
                12 + i * 3
            );
            train[a].push((id.clone(), c.clone()));
            train[b].push((id, c));
        }
    }
    for i in 0..3 {
        let (rows, links): (Vec<_>, Vec<_>) = train[i]
            .iter()
            .flat_map(|(_, c)| learn::sequence(&sk, c, c.len()))
            .unzip();
        let ids = |cases: &Cases| {
            cases
                .iter()
                .map(|(id, c)| json!([id, c.len()]))
                .collect::<Vec<_>>()
        };
        let budget = if i == 2 { 180. } else { 90. };
        let manifest = json!({"role":AdviserBank::TAGS[i],"seed":17,"steps":det_steps(budget),"width":[96,96],"fps":30,
            "train":ids(&train[i]),"held":ids(&test[i]),"rows":rows.len(),"links":links.iter().filter(|&&b|b).count()});
        let source = format!(
            "{}\nForeplay procedural only\n{}",
            AdviserBank::TAGS[i],
            manifest
        );
        let model = det_learn_core(
            &rows,
            &links,
            &[96, 96],
            budget,
            17,
            source,
            None,
            |_, _| {},
        );
        let bytes = model.to_bytes();
        assert!(Instinct::from_bytes(&bytes).is_some());
        std::fs::File::create_new(dir.join(AdviserBank::FILES[i]))
            .unwrap()
            .write_all(&bytes)
            .unwrap();
        println!("bank_manifest {manifest}");
        for (id, c) in &test[i] {
            assert!(train[i].iter().all(|(_, t)| t.rot != c.rot));
            let errors = score(&sk, &model, c);
            let (peak, mean, unchanged) = contacts(&sk, &body, &model, c);
            assert!(peak.iter().all(|&p| p <= 12.1));
            println!(
                "bank_score {}",
                json!({"id":id,"pose_change_deg":errors,"peak_mm":peak,"mean_mm":mean,"unchanged":unchanged})
            );
        }
    }
    let bank = AdviserBank::load(&dir).unwrap();
    let baseline = handoffs(&sk, &body, &bank, &test, 0);
    // Keep all three withheld stroke families. Move the start by eight
    // frames and change the water cadence and breathing side independently.
    for ((id, c), stroke) in test[2].iter_mut().zip([
        swim::Stroke::Crawl,
        swim::Stroke::Dolphin,
        swim::Stroke::Frog,
    ]) {
        *id = format!("water/{stroke:?}/ease0.5/side1");
        *c = swim_take(&swimmer, stroke, 0.5, 1.);
    }
    let varied = handoffs(&sk, &body, &bank, &test, 8);
    for [route, settled] in [baseline, varied] {
        assert!(
            settled < route,
            "expected lower mean peak on blended handoffs"
        );
    }
}

fn handoffs(
    sk: &Skeleton,
    body: &Body,
    bank: &AdviserBank,
    test: &[Cases; 3],
    shift: usize,
) -> [f64; 2] {
    let mut overall = [0.; 2];
    for (a, b) in [(0, 1), (1, 2), (0, 2)] {
        for (a, b) in [(a, b), (b, a)] {
            let mut direction = [0.; 2];
            for k in 0..3 {
                let (left, right) = (&test[a][k], &test[b][k]);
                let offset = 17 + k * 11 + shift;
                let c = bridge(&left.1, &right.1, offset);
                let run = |method| degree_steps(sk, body, bank, a, b, &c, method);
                let hard = run(Handoff::Switch);
                let route = run(Handoff::Route);
                let smooth = run(Handoff::Settled);
                for (i, result) in [&route, &smooth].iter().enumerate() {
                    let v = result["peak_joint_change_error_deg"].as_f64().unwrap();
                    overall[i] += v / 18.;
                    direction[i] += v / 3.;
                }
                println!(
                    "{} {}",
                    if shift == 0 {
                        "bank_bridge"
                    } else {
                        "variant_bridge"
                    },
                    json!({"from":left.0,"to":right.0,"offset":offset,
                    "hard":hard,"route":route,"smooth":smooth})
                );
            }
            assert!(
                direction[1] <= direction[0] + 1e-5,
                "handoff {a} to {b} regressed at shift {shift}: {direction:?}"
            );
        }
    }
    overall
}

/// The reference model is frozen before fitting Aqua. Both networks receive
/// exactly the same root transforms and end-effector positions, without IK.
/// Keep the original transfer split as the primary test. Vary breathing and
/// cadence in a separate test, never as extra votes in the primary mean.
#[test]
#[ignore = "requires a local adviser bank, regenerates the v2 training split"]
fn compare_aqua_to_mixed() {
    let dir = PathBuf::from(std::env::var_os("FOREPLAY_ADVISER_DIR").expect("bank directory"));
    let sk = own::skeleton();
    let (clips, _, split) = mixed_split();
    let (data, linked): (Vec<_>, Vec<_>) = clips
        .iter()
        .flat_map(|c| learn::sequence(&sk, c, c.len()))
        .unzip();
    let fit = |budget| {
        let source = format!(
            "Foreplay own.rs + swim.rs v2 seed 17, {} steps, hidden 96/96. {}",
            det_steps(budget),
            json!(split)
        );
        det_learn_core(
            &data,
            &linked,
            &[96, 96],
            budget,
            17,
            source,
            None,
            |_, _| {},
        )
    };
    let mixed_bytes = if let Some(path) = std::env::var_os("FOREPLAY_MIXED_MODEL") {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(
            fnv1a_64(&bytes),
            0x43ac8287e6c42abb,
            "unexpected frozen mixed pilot"
        );
        bytes
    } else {
        fit(90.).to_bytes()
    };
    let matched = fit(180.);
    let aqua_bytes = std::fs::read(dir.join(AdviserBank::FILES[2])).unwrap();
    let mixed = Instinct::from_bytes(&mixed_bytes).unwrap();
    let aqua = Instinct::from_bytes(&aqua_bytes).unwrap();
    assert_eq!(aqua.sources.lines().next(), Some(AdviserBank::TAGS[2]));
    let manifest: serde_json::Value =
        serde_json::from_str(aqua.sources.lines().nth(2).unwrap()).unwrap();
    let train = manifest["train"].as_array().unwrap();
    let swimmer = swim::Swimmer::default();
    let body = Body::human(&sk);
    let mut rows = vec![];
    for (ease, side) in [(0., -1.), (0.5, 1.)] {
        let mut totals = [[0.; 2]; 3];
        for stroke in [
            swim::Stroke::Crawl,
            swim::Stroke::Dolphin,
            swim::Stroke::Frog,
        ] {
            let prefix = format!("water/{stroke:?}/");
            assert!(
                train
                    .iter()
                    .all(|t| !t[0].as_str().unwrap().contains(&prefix)),
                "held-out family in training"
            );
            let take = swim_take(&swimmer, stroke, ease, side);
            let id = format!("{prefix}ease{ease}/side{side}");
            for (i, (name, net)) in [("mixed", &mixed), ("aqua", &aqua), ("matched", &matched)]
                .into_iter()
                .enumerate()
            {
                let errors = score(&sk, net, &take);
                let (peak, mean, unchanged) = contacts(&sk, &body, net, &take);
                assert!(peak.iter().all(|&x| x <= 12.1));
                assert_eq!(unchanged, 0);
                rows.push(json!({"id":id,"network":name,"frames":take.len(),"pose_change_deg":errors,"peak_mm":peak,"mean_mm":mean}));
                for (sum, err) in totals[i].iter_mut().zip(errors) {
                    *sum += err / 3.;
                }
            }
        }
        println!(
            "water_compare {}",
            json!({"ease":ease,"side":side,"mixed":totals[0],"aqua":totals[1],"matched":totals[2]})
        );
        if ease == 0. {
            assert!(
                totals[1][0] < totals[2][0] && totals[1][1] < totals[2][1],
                "Aqua lost to matched mixed control"
            );
            assert!(totals[1][0] < totals[0][0], "Aqua lost on mean pose");
            assert!(totals[1][1] < totals[0][1], "Aqua lost on mean motion");
        }
    }
    println!(
        "water_details {}",
        json!({"metrics":rows,"matched_fnv1a64":format!("{:016x}",fnv1a_64(&matched.to_bytes())),"mixed_fnv1a64":format!("{:016x}",fnv1a_64(&mixed_bytes)),"aqua_fnv1a64":format!("{:016x}",fnv1a_64(&aqua_bytes))})
    );
}

#[test]
fn water_drills_keep_root_upper_body_and_native_kick_timing() {
    let sk = own::skeleton();
    let swimmer = swim::Swimmer::default();
    let mut takes = Vec::new();
    for stroke in [swim::Stroke::Breast, swim::Stroke::Fin] {
        for (ease, side) in [(0., -1.), (1., 1.)] {
            takes.push((
                format!("water/{stroke:?}/ease{ease}/side{side}"),
                swim_take(&swimmer, stroke, ease, side),
            ));
        }
    }
    let drills = kick_drills(&sk, &takes);
    assert_eq!(drills.len(), 4);
    for (i, (name, c)) in drills.iter().enumerate() {
        let upper = &takes[i].1;
        let lower = &takes[(i + 2) % 4].1;
        assert_eq!(c.root, upper.root);
        let offset: usize = name.rsplit_once("offset").unwrap().1.parse().unwrap();
        for (t, frame) in c.rot.iter().enumerate() {
            for (k, &joint) in JOINTS.iter().enumerate() {
                let j = sk.find(&[joint]).unwrap();
                if k >= 14 {
                    assert_eq!(frame[j], lower.rot[(t + offset) % lower.len()][j]);
                } else {
                    assert_eq!(frame[j], upper.rot[t][j]);
                }
            }
        }
    }
}
