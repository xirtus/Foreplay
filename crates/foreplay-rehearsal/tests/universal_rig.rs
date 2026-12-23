// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use bevy_math::{Quat, Vec3};
use foreplay_motion::pack::{InstinctPack, PACK_MAGIC, PackLicense};
use foreplay_motion::rig_instinct::{RigClass, RigError};
use foreplay_motion::skeleton::Skeleton;
use foreplay_rehearsal::pack::{
    PackConfig, RigMode, ScanOptions, inspect_pack, scan_and_fit, train_and_export,
};
use std::f32::consts::TAU;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "fp_universal_instinct_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

struct NodeSpec {
    name: &'static str,
    offset: [f32; 3],
    children: Vec<NodeSpec>,
}

fn node(name: &'static str, offset: [f32; 3], children: Vec<NodeSpec>) -> NodeSpec {
    NodeSpec {
        name,
        offset,
        children,
    }
}

fn write_hierarchy(s: &mut String, n: &NodeSpec, depth: usize, order: &mut Vec<&'static str>) {
    let pad = "  ".repeat(depth);
    let kind = if depth == 0 { "ROOT" } else { "JOINT" };
    writeln!(s, "{pad}{kind} {}", n.name).unwrap();
    writeln!(s, "{pad}{{").unwrap();
    writeln!(
        s,
        "{pad}  OFFSET {:.4} {:.4} {:.4}",
        n.offset[0], n.offset[1], n.offset[2]
    )
    .unwrap();
    if depth == 0 {
        writeln!(
            s,
            "{pad}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
        )
        .unwrap();
    } else {
        writeln!(s, "{pad}  CHANNELS 3 Zrotation Xrotation Yrotation").unwrap();
    }
    order.push(n.name);
    if n.children.is_empty() {
        writeln!(s, "{pad}  End Site").unwrap();
        writeln!(s, "{pad}  {{").unwrap();
        writeln!(s, "{pad}    OFFSET 0.0000 0.0000 1.0000").unwrap();
        writeln!(s, "{pad}  }}").unwrap();
    } else {
        for c in &n.children {
            write_hierarchy(s, c, depth + 1, order);
        }
    }
    writeln!(s, "{pad}}}").unwrap();
}

fn write_bvh(
    path: &Path,
    root: &NodeSpec,
    frames: usize,
    frame_time: f32,
    motion: impl Fn(&str, usize, usize) -> ([f32; 3], [f32; 3]),
) {
    let mut text = String::from("HIERARCHY\n");
    let mut order = Vec::new();
    write_hierarchy(&mut text, root, 0, &mut order);
    writeln!(text, "MOTION").unwrap();
    writeln!(text, "Frames: {frames}").unwrap();
    writeln!(text, "Frame Time: {frame_time:.6}").unwrap();
    for f in 0..frames {
        let mut vals = Vec::with_capacity(order.len() * 3 + 3);
        for (i, &name) in order.iter().enumerate() {
            let (pos, rot_zxy) = motion(name, f, frames);
            if i == 0 {
                vals.extend_from_slice(&pos);
            }
            vals.extend_from_slice(&rot_zxy);
        }
        let line: Vec<String> = vals.iter().map(|v| format!("{v:.3}")).collect();
        writeln!(text, "{}", line.join(" ")).unwrap();
    }
    std::fs::write(path, text).unwrap();
}

fn humanoid_with_anatomy_tree() -> NodeSpec {
    // Units are cm because read_bvh scales by 0.01.
    node(
        "Hips",
        [0.0, 95.0, 0.0],
        vec![
            node(
                "Spine",
                [0.0, 12.0, 0.0],
                vec![node(
                    "Chest",
                    [0.0, 18.0, 0.0],
                    vec![
                        node(
                            "Neck",
                            [0.0, 18.0, 0.0],
                            vec![node("Head", [0.0, 12.0, 0.0], vec![])],
                        ),
                        node("Breast.L", [8.0, 4.0, 10.0], vec![]),
                        node("Breast.R", [-8.0, 4.0, 10.0], vec![]),
                        node(
                            "LeftShoulder",
                            [6.0, 14.0, 0.0],
                            vec![node(
                                "LeftArm",
                                [12.0, 0.0, 0.0],
                                vec![node(
                                    "LeftForeArm",
                                    [26.0, 0.0, 0.0],
                                    vec![node("LeftHand", [24.0, 0.0, 0.0], vec![])],
                                )],
                            )],
                        ),
                        node(
                            "RightShoulder",
                            [-6.0, 14.0, 0.0],
                            vec![node(
                                "RightArm",
                                [-12.0, 0.0, 0.0],
                                vec![node(
                                    "RightForeArm",
                                    [-26.0, 0.0, 0.0],
                                    vec![node("RightHand", [-24.0, 0.0, 0.0], vec![])],
                                )],
                            )],
                        ),
                    ],
                )],
            ),
            node("Vulva", [0.0, -6.0, 4.0], vec![]),
            node("Anus.L.001", [2.5, -7.0, -6.0], vec![]),
            node(
                "LeftLeg",
                [10.0, -4.0, 0.0],
                vec![node(
                    "LeftShin",
                    [0.0, -44.0, 0.0],
                    vec![node(
                        "LeftFoot",
                        [0.0, -42.0, 0.0],
                        vec![node("LeftToeBase", [0.0, -5.0, 12.0], vec![])],
                    )],
                )],
            ),
            node(
                "RightLeg",
                [-10.0, -4.0, 0.0],
                vec![node(
                    "RightShin",
                    [0.0, -44.0, 0.0],
                    vec![node(
                        "RightFoot",
                        [0.0, -42.0, 0.0],
                        vec![node("RightToeBase", [0.0, -5.0, 12.0], vec![])],
                    )],
                )],
            ),
        ],
    )
}

#[test]
fn humanoid_plus_extra_anatomy_bones_round_trip() {
    let in_dir = make_temp_dir("hum_aux_in");
    let out_dir = make_temp_dir("hum_aux_out");
    std::fs::write(in_dir.join("rights.txt"), "open\n").unwrap();
    let tree = humanoid_with_anatomy_tree();

    for c in 0..12 {
        let freq = 1.0 + (c as f32) * 0.12;
        let phase_bias = (c as f32) * 0.4;
        let amp = 0.6 + (c % 4) as f32 * 0.25;
        let path = in_dir.join(format!("stride_{c:02}.bvh"));
        write_bvh(&path, &tree, 24, 1.0 / 30.0, |name, f, n| {
            let t = (f as f32 / n as f32) * TAU * freq + phase_bias;
            let rot = match name {
                "Hips" => [0.0, 3.0 * t.sin(), 2.0 * t.cos()],
                "Spine" => [0.0, 6.0 * t.sin() * amp, 4.0 * t.cos()],
                "Chest" => [0.0, 5.0 * t.sin() * amp, -3.0 * t.cos()],
                "LeftArm" => [-65.0 * amp, 20.0 * t.sin() * amp, 0.0],
                "RightArm" => [65.0 * amp, -20.0 * t.sin() * amp, 0.0],
                "LeftForeArm" => [0.0, -25.0 - 20.0 * t.sin().abs(), 0.0],
                "RightForeArm" => [0.0, -25.0 - 20.0 * t.cos().abs(), 0.0],
                "LeftLeg" => [0.0, 28.0 * t.sin() * amp, 0.0],
                "RightLeg" => [0.0, -28.0 * t.sin() * amp, 0.0],
                "LeftShin" => [0.0, 25.0 * (0.5 + 0.5 * t.cos()) * amp, 0.0],
                "RightShin" => [0.0, 25.0 * (0.5 - 0.5 * t.cos()) * amp, 0.0],
                // Extra anatomy bones with smooth motion coupled to the stride.
                "Vulva" => [0.0, 12.0 * t.sin() * amp, 6.0 * t.cos()],
                "Anus.L.001" => [0.0, 9.0 * t.cos() * amp, 4.0 * t.sin()],
                "Breast.L" => [5.0 * t.sin(), 14.0 * (t + 0.3).sin() * amp, 0.0],
                "Breast.R" => [-5.0 * t.sin(), 14.0 * (t - 0.3).sin() * amp, 0.0],
                _ => [0.0, 0.0, 0.0],
            };
            ([0.0, 95.0 + 3.0 * (2.0 * t).sin().abs(), f as f32 * 2.0], rot)
        });
    }

    let scan = scan_and_fit(
        &[in_dir.clone()],
        &ScanOptions {
            rig_mode: RigMode::Auto,
            ..ScanOptions::default()
        },
        |_| {},
    )
    .expect("scan humanoid+aux");
    assert_eq!(scan.rig_mode, "humanoid+aux");
    for expected in ["Vulva", "Anus.L.001", "Breast.L", "Breast.R"] {
        assert!(
            scan.aux_channel_names.iter().any(|n| n == expected),
            "missing aux bone '{expected}' in {:?}",
            scan.aux_channel_names
        );
    }

    let selected = scan.default_selection();
    let cfg = PackConfig {
        name: "Humanoid Aux Test".into(),
        author: "Test".into(),
        version: "1.0.0".into(),
        description: "synthetic humanoid + anatomy".into(),
        license: PackLicense::Open,
        out_dir: out_dir.clone(),
        minutes: 0.05,
        size: 32,
        rig_mode: RigMode::Auto,
        ..PackConfig::default()
    };
    let out = train_and_export(&scan, &selected, &cfg, None, |_| {}).expect("train humanoid+aux");
    let raw = std::fs::read(&out.pack_path).unwrap();
    assert_eq!(&raw[..7], PACK_MAGIC);
    let loaded = InstinctPack::load(&out.pack_path).expect("reload pack");
    assert!(loaded.core().is_some());
    assert!(loaded.universal().is_none());
    let aux = loaded.aux().expect("aux FPINST02 present");
    assert!(aux.schema.channels.len() >= 4);

    let preds = aux.predict(
        (Vec3::new(0.0, 0.95, 0.0), Quat::IDENTITY),
        &[
            Vec3::new(0.35, 1.15, 0.2),
            Vec3::new(-0.35, 1.15, 0.2),
            Vec3::new(0.12, 0.05, 0.15),
            Vec3::new(-0.12, 0.05, -0.15),
            Vec3::new(0.0, 1.65, 0.0),
        ],
    );
    assert_eq!(preds.len(), aux.schema.channels.len());
    assert!(preds.iter().all(|(q, _)| q.is_finite()));

    let inspected = inspect_pack(&out.pack_path).expect("inspect humanoid+aux");
    assert!(inspected.contains("Format:       FPACK02"));
    assert!(inspected.contains("/rig/biped/anatomy"));
    assert!(inspected.contains("Vulva"));
    assert!(inspected.contains("Anus.L.001"));

    let _ = std::fs::remove_dir_all(&in_dir);
    let _ = std::fs::remove_dir_all(&out_dir);
}

fn horse_tree() -> NodeSpec {
    node(
        "HorsePelvis",
        [0.0, 120.0, 0.0],
        vec![
            node(
                "HorseSpine",
                [0.0, 5.0, 55.0],
                vec![
                    node(
                        "HorseChest",
                        [0.0, 2.0, 55.0],
                        vec![
                            node(
                                "HorseNeck",
                                [0.0, 30.0, 35.0],
                                vec![node("HorseHeadTip", [0.0, 25.0, 30.0], vec![])],
                            ),
                            node(
                                "FL_Upper",
                                [22.0, -15.0, 10.0],
                                vec![node(
                                    "FL_Lower",
                                    [0.0, -50.0, 0.0],
                                    vec![node("FL_Hoof", [0.0, -50.0, 0.0], vec![])],
                                )],
                            ),
                            node(
                                "FR_Upper",
                                [-22.0, -15.0, 10.0],
                                vec![node(
                                    "FR_Lower",
                                    [0.0, -50.0, 0.0],
                                    vec![node("FR_Hoof", [0.0, -50.0, 0.0], vec![])],
                                )],
                            ),
                        ],
                    ),
                ],
            ),
            node(
                "HorseTail1",
                [0.0, -2.0, -25.0],
                vec![node("HorseTailTip", [0.0, -28.0, -22.0], vec![])],
            ),
            node(
                "HL_Upper",
                [24.0, -12.0, -5.0],
                vec![node(
                    "HL_Lower",
                    [0.0, -52.0, 0.0],
                    vec![node("HL_Hoof", [0.0, -52.0, 0.0], vec![])],
                )],
            ),
            node(
                "HR_Upper",
                [-24.0, -12.0, -5.0],
                vec![node(
                    "HR_Lower",
                    [0.0, -52.0, 0.0],
                    vec![node("HR_Hoof", [0.0, -52.0, 0.0], vec![])],
                )],
            ),
        ],
    )
}

#[test]
fn quadruped_horse_auto_discovered_and_trained() {
    let in_dir = make_temp_dir("horse_in");
    let out_dir = make_temp_dir("horse_out");
    std::fs::write(in_dir.join("rights.txt"), "open\n").unwrap();
    let tree = horse_tree();

    for (name, phase_fl, phase_fr, phase_hl, phase_hr, amp) in [
        ("walk", 0.0, 0.5, 0.25, 0.75, 22.0f32),
        ("trot", 0.0, 0.5, 0.5, 0.0, 32.0),
        ("canter", 0.0, 0.2, 0.55, 0.75, 38.0),
        ("gallop", 0.0, 0.12, 0.5, 0.62, 46.0),
    ] {
        let path = in_dir.join(format!("horse_{name}.bvh"));
        write_bvh(&path, &tree, 28, 1.0 / 30.0, |bone, f, n| {
            let u = f as f32 / n as f32;
            let swing = |p: f32| (TAU * (u + p)).sin() * amp;
            let bend = |p: f32| (TAU * (u + p)).cos().max(0.0) * amp * 0.9;
            let rot = match bone {
                "HorseSpine" => [0.0, 6.0 * (TAU * u).sin(), 0.0],
                "HorseChest" => [0.0, -4.0 * (TAU * u).sin(), 0.0],
                "HorseNeck" => [0.0, 12.0 * (TAU * u).sin(), 0.0],
                "HorseTail1" => [10.0 * (TAU * u).cos(), 16.0 * (TAU * u).sin(), 0.0],
                "FL_Upper" => [0.0, swing(phase_fl), 0.0],
                "FL_Lower" => [0.0, bend(phase_fl), 0.0],
                "FR_Upper" => [0.0, swing(phase_fr), 0.0],
                "FR_Lower" => [0.0, bend(phase_fr), 0.0],
                "HL_Upper" => [0.0, swing(phase_hl), 0.0],
                "HL_Lower" => [0.0, -bend(phase_hl), 0.0],
                "HR_Upper" => [0.0, swing(phase_hr), 0.0],
                "HR_Lower" => [0.0, -bend(phase_hr), 0.0],
                _ => [0.0, 0.0, 0.0],
            };
            ([0.0, 120.0 + 4.0 * (TAU * u).sin(), f as f32 * 5.0], rot)
        });
    }

    let scan = scan_and_fit(
        &[in_dir.clone()],
        &ScanOptions {
            rig_mode: RigMode::Auto,
            ..ScanOptions::default()
        },
        |_| {},
    )
    .expect("scan horse");
    assert_eq!(scan.rig_mode, "universal");
    let spec = scan.universal_spec.as_ref().expect("universal spec");
    assert_eq!(spec.schema.root, "HorsePelvis");
    for tip in ["FL_Hoof", "FR_Hoof", "HL_Hoof", "HR_Hoof", "HorseHeadTip", "HorseTailTip"] {
        assert!(
            spec.schema.tips.iter().any(|t| t == tip),
            "missing horse tip '{tip}' in {:?}",
            spec.schema.tips
        );
    }

    let selected = scan.default_selection();
    let cfg = PackConfig {
        name: "Horse Gait Pack".into(),
        author: "Test".into(),
        license: PackLicense::Open,
        out_dir: out_dir.clone(),
        minutes: 0.05,
        size: 32,
        rig_mode: RigMode::Auto,
        ..PackConfig::default()
    };
    let out = train_and_export(&scan, &selected, &cfg, None, |_| {}).expect("train horse");
    let loaded = InstinctPack::load(&out.pack_path).expect("reload horse pack");
    assert!(loaded.core().is_none());
    assert!(loaded.aux().is_none());
    let univ = loaded.universal().expect("universal FPINST02 present");
    assert_eq!(univ.schema.tips.len(), 6);

    let fake_tips = vec![Vec3::new(0.2, 0.1, 0.8); univ.schema.tips.len()];
    let preds = univ.predict((Vec3::new(0.0, 1.2, 0.0), Quat::IDENTITY), &fake_tips);
    assert_eq!(preds.len(), univ.schema.channels.len());
    assert!(preds.iter().all(|(q, _)| q.is_finite()));

    let inspected = inspect_pack(&out.pack_path).expect("inspect horse");
    assert!(inspected.contains("Format:       FPACK02"));
    assert!(inspected.contains("/rig/quadruped"));
    assert!(inspected.contains("class=quadruped"));

    let _ = std::fs::remove_dir_all(&in_dir);
    let _ = std::fs::remove_dir_all(&out_dir);
}

fn spider_tree() -> NodeSpec {
    let mut children = vec![node(
        "Abdomen",
        [0.0, 2.0, -14.0],
        vec![node("Abdomen_Tip", [0.0, 0.0, -22.0], vec![])],
    )];
    let leg_names = [
        ("Leg1", 1.0f32, 0.9f32),
        ("Leg2", 1.0, 0.3),
        ("Leg3", 1.0, -0.3),
        ("Leg4", 1.0, -0.9),
        ("Leg5", -1.0, 0.9),
        ("Leg6", -1.0, 0.3),
        ("Leg7", -1.0, -0.3),
        ("Leg8", -1.0, -0.9),
    ];
    for (prefix, side, fwd) in leg_names {
        let base: &'static str = Box::leak(format!("{prefix}_Hip").into_boxed_str());
        let knee: &'static str = Box::leak(format!("{prefix}_Knee").into_boxed_str());
        let tip: &'static str = Box::leak(format!("{prefix}_Tip").into_boxed_str());
        children.push(node(
            base,
            [side * 8.0, 0.0, fwd * 8.0],
            vec![node(
                knee,
                [side * 16.0, 12.0, fwd * 6.0],
                vec![node(tip, [side * 18.0, -22.0, fwd * 4.0], vec![])],
            )],
        ));
    }
    node("Thorax", [0.0, 14.0, 0.0], children)
}

#[test]
fn eight_legged_spider_auto_discovered_and_trained() {
    let in_dir = make_temp_dir("spider_in");
    let out_dir = make_temp_dir("spider_out");
    std::fs::write(in_dir.join("rights.txt"), "open\n").unwrap();
    let tree = spider_tree();

    for c in 0..4 {
        let speed = 1.0 + c as f32 * 0.35;
        let path = in_dir.join(format!("scuttle_{c}.bvh"));
        write_bvh(&path, &tree, 24, 1.0 / 30.0, |bone, f, n| {
            let u = f as f32 / n as f32;
            let phase = if bone.contains('1')
                || bone.contains('3')
                || bone.contains('6')
                || bone.contains('8')
            {
                0.0
            } else {
                0.5
            };
            let w = TAU * (u * speed + phase);
            let rot = if bone.ends_with("_Hip") {
                [18.0 * w.sin(), 20.0 * w.cos(), 0.0]
            } else if bone.ends_with("_Knee") {
                [0.0, 0.0, 22.0 * w.sin()]
            } else if bone == "Abdomen" {
                [8.0 * w.sin(), 10.0 * w.cos(), 0.0]
            } else {
                [0.0, 0.0, 0.0]
            };
            ([0.0, 14.0 + 1.5 * w.sin(), f as f32 * 1.5], rot)
        });
    }

    let scan = scan_and_fit(
        &[in_dir.clone()],
        &ScanOptions {
            rig_mode: RigMode::Auto,
            ..ScanOptions::default()
        },
        |_| {},
    )
    .expect("scan spider");
    assert_eq!(scan.rig_mode, "universal");
    let spec = scan.universal_spec.as_ref().expect("spider spec");
    assert_eq!(spec.schema.root, "Thorax");
    assert_eq!(spec.schema.tips.len(), 9, "tips: {:?}", spec.schema.tips);

    let selected = scan.default_selection();
    let cfg = PackConfig {
        name: "Spider Scuttle Pack".into(),
        author: "Test".into(),
        license: PackLicense::Open,
        out_dir: out_dir.clone(),
        minutes: 0.05,
        size: 32,
        rig_mode: RigMode::Auto,
        ..PackConfig::default()
    };
    let out = train_and_export(&scan, &selected, &cfg, None, |_| {}).expect("train spider");
    let loaded = InstinctPack::load(&out.pack_path).expect("reload spider pack");
    let univ = loaded.universal().expect("spider FPINST02 present");
    assert_eq!(univ.schema.tips.len(), 9);

    // Apply predicted transforms onto a matching Skeleton.
    let sk = Skeleton {
        names: vec!["Thorax".into(), "Leg1_Hip".into(), "Leg1_Knee".into()],
        parents: vec![None, Some(0), Some(1)],
        offsets: vec![
            Vec3::ZERO,
            Vec3::new(0.08, 0.0, 0.07),
            Vec3::new(0.16, 0.12, 0.06),
        ],
    };
    let mut rot = vec![Quat::IDENTITY; sk.len()];
    let tips = vec![Vec3::new(0.3, 0.0, 0.1); univ.schema.tips.len()];
    univ.apply_to_skeleton(
        &sk,
        (Vec3::new(0.0, 0.14, 0.0), Quat::IDENTITY),
        &tips,
        &mut rot,
        None,
    );
    assert!(rot.iter().all(|q| q.is_finite()));

    let _ = std::fs::remove_dir_all(&in_dir);
    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn loads_legacy_rosebud_fpack01_if_present() {
    let legacy = Path::new(
        "/Users/xmacbookm5/Projects/_publish/instinct-packs/rosebud-test/rosebud-test-pack.fipack",
    );
    if !legacy.exists() {
        return;
    }
    let loaded = InstinctPack::load(legacy).expect("load legacy FPACK01");
    assert!(loaded.core().is_some());
    assert!(loaded.aux().is_none());
    assert!(loaded.universal().is_none());
    assert_eq!(loaded.metadata().rig_mode, "humanoid");

    let inspected = inspect_pack(legacy).expect("inspect legacy FPACK01");
    assert!(inspected.contains("Format:       FPACK01"));
    assert!(inspected.contains("Rig mode:     Humanoid"));
    assert!(inspected.contains("Checksum:     OK"));
}

#[test]
fn mixed_batch_isolates_humanoid_anatomy_horse_and_spider_buses() {
    let in_dir = make_temp_dir("mixed_in");
    let out_dir = make_temp_dir("mixed_out");
    std::fs::write(in_dir.join("rights.txt"), "open\n").unwrap();

    // 1. Humanoid + anatomy (12 clips)
    let hum = humanoid_with_anatomy_tree();
    for c in 0..12 {
        let freq = 1.0 + c as f32 * 0.1;
        let path = in_dir.join(format!("human_{c:02}.bvh"));
        write_bvh(&path, &hum, 20, 1.0 / 30.0, |bone, f, n| {
            let t = (f as f32 / n as f32) * TAU * freq + c as f32 * 0.3;
            let rot = match bone {
                "LeftArm" => [-60.0, 18.0 * t.sin(), 0.0],
                "RightArm" => [60.0, -18.0 * t.sin(), 0.0],
                "LeftForeArm" => [0.0, -25.0 - 15.0 * t.sin().abs(), 0.0],
                "RightForeArm" => [0.0, -25.0 - 15.0 * t.cos().abs(), 0.0],
                "LeftLeg" => [0.0, 24.0 * t.sin(), 0.0],
                "RightLeg" => [0.0, -24.0 * t.sin(), 0.0],
                "Vulva" => [0.0, 10.0 * t.sin(), 5.0 * t.cos()],
                "Anus.L.001" => [0.0, 8.0 * t.cos(), 4.0 * t.sin()],
                "Breast.L" => [4.0 * t.sin(), 12.0 * t.sin(), 0.0],
                "Breast.R" => [-4.0 * t.sin(), 12.0 * t.sin(), 0.0],
                _ => [0.0, 0.0, 0.0],
            };
            ([0.0, 95.0, f as f32 * 2.0], rot)
        });
    }

    // 2. Quadruped horse (3 clips)
    let horse = horse_tree();
    for (idx, name) in ["walk", "trot", "gallop"].iter().enumerate() {
        let amp = 20.0 + idx as f32 * 10.0;
        let path = in_dir.join(format!("horse_{name}.bvh"));
        write_bvh(&path, &horse, 20, 1.0 / 30.0, |bone, f, n| {
            let u = f as f32 / n as f32;
            let w = TAU * u;
            let rot = match bone {
                "HorseSpine" => [0.0, 6.0 * w.sin(), 0.0],
                "HorseNeck" => [0.0, 10.0 * w.sin(), 0.0],
                "HorseTail1" => [8.0 * w.cos(), 14.0 * w.sin(), 0.0],
                "FL_Upper" => [0.0, amp * w.sin(), 0.0],
                "FR_Upper" => [0.0, -amp * w.sin(), 0.0],
                "HL_Upper" => [0.0, -amp * w.sin(), 0.0],
                "HR_Upper" => [0.0, amp * w.sin(), 0.0],
                _ => [0.0, 0.0, 0.0],
            };
            ([0.0, 120.0, f as f32 * 4.0], rot)
        });
    }

    // 3. Arachnid spider (3 clips)
    let spider = spider_tree();
    for c in 0..3 {
        let speed = 1.0 + c as f32 * 0.4;
        let path = in_dir.join(format!("spider_{c}.bvh"));
        write_bvh(&path, &spider, 20, 1.0 / 30.0, |bone, f, n| {
            let u = f as f32 / n as f32;
            let w = TAU * u * speed;
            let rot = if bone.ends_with("_Hip") {
                [15.0 * w.sin(), 18.0 * w.cos(), 0.0]
            } else if bone.ends_with("_Knee") {
                [0.0, 0.0, 20.0 * w.sin()]
            } else if bone == "Abdomen" {
                [7.0 * w.sin(), 9.0 * w.cos(), 0.0]
            } else {
                [0.0, 0.0, 0.0]
            };
            ([0.0, 14.0, f as f32 * 1.5], rot)
        });
    }

    let scan = scan_and_fit(
        &[in_dir.clone()],
        &ScanOptions {
            rig_mode: RigMode::Auto,
            ..ScanOptions::default()
        },
        |_| {},
    )
    .expect("mixed scan");
    assert_eq!(scan.rig_mode, "multi-bus");
    assert_eq!(scan.universal_specs.len(), 2, "horse + spider isolated specs");

    let selected = scan.default_selection();
    let cfg = PackConfig {
        name: "Mixed Isolation Pack".into(),
        author: "Test".into(),
        license: PackLicense::Open,
        out_dir: out_dir.clone(),
        minutes: 0.08,
        size: 32,
        rig_mode: RigMode::Auto,
        ..PackConfig::default()
    };
    let out = train_and_export(&scan, &selected, &cfg, None, |_| {}).expect("mixed train");
    let loaded = InstinctPack::load(&out.pack_path).expect("reload mixed pack");
    assert!(loaded.core().is_some(), "missing /rig/biped/core");
    assert_eq!(loaded.buses().len(), 3, "expected 3 isolated FPINST02 buses");

    let router = loaded.router();
    let anat = router.get("/rig/biped/anatomy").expect("anatomy bus");
    let quad = router.get("/rig/quadruped").expect("quadruped bus");
    let arach = router.get("/rig/arachnid").expect("arachnid bus");
    assert_eq!(anat.rig_class(), &RigClass::BipedAnatomy);
    assert_eq!(quad.rig_class(), &RigClass::Quadruped);
    assert_eq!(arach.rig_class(), &RigClass::Arachnid);

    // Distinct schema hashes — zero cross-class weight or contract sharing.
    assert_ne!(anat.schema_hash(), quad.schema_hash());
    assert_ne!(quad.schema_hash(), arach.schema_hash());
    assert_ne!(anat.schema_hash(), arach.schema_hash());

    // Strict runtime cross-talk rejection with zero bone mutation.
    let sk = Skeleton {
        names: vec!["Root".into(), "Vulva".into(), "FL_Upper".into(), "Leg1_Hip".into()],
        parents: vec![None, Some(0), Some(0), Some(0)],
        offsets: vec![Vec3::ZERO; 4],
    };
    let sentinel = vec![
        Quat::IDENTITY,
        Quat::from_rotation_x(0.13),
        Quat::from_rotation_y(0.27),
        Quat::from_rotation_z(-0.31),
    ];
    let mut rot = sentinel.clone();
    let tips = vec![Vec3::Y; 9];

    assert!(matches!(
        router.apply_checked("/rig/biped/anatomy", &RigClass::Quadruped, None, &sk, (Vec3::ZERO, Quat::IDENTITY), &tips[..5], &mut rot, None),
        Err(RigError::ClassMismatch { expected: RigClass::BipedAnatomy, got: RigClass::Quadruped })
    ));
    assert_eq!(rot, sentinel);

    assert!(matches!(
        router.apply_checked("/rig/quadruped", &RigClass::Arachnid, None, &sk, (Vec3::ZERO, Quat::IDENTITY), &tips[..6], &mut rot, None),
        Err(RigError::ClassMismatch { expected: RigClass::Quadruped, got: RigClass::Arachnid })
    ));
    assert_eq!(rot, sentinel);

    assert!(matches!(
        router.apply_checked("/rig/arachnid", &RigClass::BipedCore, None, &sk, (Vec3::ZERO, Quat::IDENTITY), &tips[..9], &mut rot, None),
        Err(RigError::ClassMismatch { expected: RigClass::Arachnid, got: RigClass::BipedCore })
    ));
    assert_eq!(rot, sentinel);

    let inspected = inspect_pack(&out.pack_path).expect("inspect mixed");
    assert!(inspected.contains("Format:       FPACK02"));
    assert!(inspected.contains("Buses (3):"));
    assert!(inspected.contains("/rig/biped/anatomy [class=biped_anatomy, schema="));
    assert!(inspected.contains("/rig/quadruped [class=quadruped, schema="));
    assert!(inspected.contains("/rig/arachnid [class=arachnid, schema="));

    let _ = std::fs::remove_dir_all(&in_dir);
    let _ = std::fs::remove_dir_all(&out_dir);
}
