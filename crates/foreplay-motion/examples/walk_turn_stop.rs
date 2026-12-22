// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! One character walks, turns left, turns around, jogs and stops, twice from
//! the same wishes: left the looping-clip baseline ("before"), right the
//! motion matcher ("after"). Writes PPM frames + metrics.json.
//!
//! cargo run --release -p foreplay-motion --example walk_turn_stop -- BVH_DIR OUT_DIR [frames-every-n]
//!
//! BVH_DIR holds the motion clips (kept outside the repo, see
//! docs/LEARNED_ANIMATION.md); clips missing from it are skipped.

#[path = "common/capsules.rs"]
mod capsules;

use bevy_math::Vec3;
use capsules::{Camera, Capsule, Mark, render};
use foreplay_motion::control::Wish;
use foreplay_motion::database::{Database, Weights};
use foreplay_motion::metrics::Recorder;
use foreplay_motion::runtime::{LoopBaseline, Matcher, Output};
use foreplay_motion::skeleton::{Clip, Skeleton};
use std::io::Write;

const CLIPS: &[&str] = &[
    "idle_neutral",
    "idle_relaxed_weight_shift",
    "walk_forward",
    "walk_confident",
    "run_jog",
    "run_sprint",
    "start_sprint",
    "stop_from_run",
    "turn_left_90",
    "turn_right_90",
    "turn_180",
    "direction_change_sharp",
    "walk_strafe_left",
    "walk_strafe_right",
];

/// The wish script: (until second, velocity, label).
fn wish_at(t: f32) -> (Wish, &'static str) {
    let dir = |deg: f32| Vec3::new(deg.to_radians().sin(), 0.0, deg.to_radians().cos());
    let (v, label) = if t < 1.5 {
        (Vec3::ZERO, "stand")
    } else if t < 5.5 {
        (dir(0.0) * 1.4, "walk")
    } else if t < 8.5 {
        (dir(90.0) * 1.4, "turn left 90, walk")
    } else if t < 11.5 {
        (dir(-90.0) * 1.4, "turn around 180, walk")
    } else if t < 15.0 {
        (dir(180.0) * 4.0, "turn right 90, run")
    } else {
        (Vec3::ZERO, "stop, stand")
    };
    (Wish { velocity: v, facing: None }, label)
}

fn radius(name: &str) -> Option<(f32, Vec3)> {
    let skin = Vec3::new(0.78, 0.55, 0.45);
    let top = Vec3::new(0.20, 0.55, 0.85);
    let legs = Vec3::new(0.25, 0.26, 0.32);
    let shoe = Vec3::new(0.95, 0.35, 0.55);
    let n = name.to_ascii_lowercase();
    if ["thumb", "index", "middle", "ring", "pinky", "eye", "jaw", "end"].iter().any(|s| n.contains(s)) {
        return None;
    }
    Some(match () {
        _ if n.contains("head") => (0.10, skin),
        _ if n.contains("neck") => (0.05, skin),
        _ if n.contains("spine") || n.contains("chest") => (0.11, top),
        _ if n.contains("shoulder") => (0.06, top),
        _ if n.contains("forearm") => (0.04, skin),
        _ if n.contains("hand") => (0.035, skin),
        _ if n.contains("arm") => (0.05, top),
        _ if n.contains("shin") => (0.055, legs),
        _ if n.contains("toe") => (0.04, shoe),
        _ if n.contains("foot") => (0.045, shoe),
        _ if n.contains("leg") || n.contains("thigh") => (0.075, legs),
        _ => (0.06, legs),
    })
}

fn capsules(sk: &Skeleton, o: &Output) -> Vec<Capsule> {
    let mut v = Vec::new();
    for j in 0..sk.len() {
        let Some(p) = sk.parents[j] else { continue };
        // The bone ends at joint j; its look comes from the parent joint name.
        let Some((r, c)) = radius(&sk.names[p]) else { continue };
        if radius(&sk.names[j]).is_none() && !sk.names[j].to_ascii_lowercase().contains("head") {
            continue;
        }
        v.push(Capsule { a: o.globals.pos[p], b: o.globals.pos[j], r, color: c });
    }
    // Head ball.
    if let Some(h) = sk.find(&["Head"]) {
        let up = o.globals.rot[h] * Vec3::Y * 0.09;
        v.push(Capsule { a: o.globals.pos[h] + up * 0.6, b: o.globals.pos[h] + up * 1.1, r: 0.1, color: Vec3::new(0.78, 0.55, 0.45) });
    }
    v
}

struct Track {
    marks: Vec<(Vec3, f32)>,
    cam_target: Vec3,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).ok_or("BVH_DIR")?);
    let out = std::path::PathBuf::from(args.get(2).ok_or("OUT_DIR")?);
    let every: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    std::fs::create_dir_all(&out)?;
    let mut skel: Option<Skeleton> = None;
    let mut clips: Vec<(String, Clip)> = Vec::new();
    for name in CLIPS {
        let p = dir.join(format!("{name}.bvh"));
        let Ok(text) = std::fs::read_to_string(&p) else { continue };
        let (sk, clip) = foreplay_motion::bvh::parse(&text, 0.01)?;
        skel.get_or_insert(sk);
        clips.push((name.to_string(), clip));
    }
    let skel = skel.ok_or("no clips found")?;
    if std::env::var_os("FP_NO_MIRROR").is_none() {
        let m: Vec<(String, Clip)> = clips.iter().map(|(n, c)| (format!("{n}_mirror"), foreplay_motion::skeleton::mirror_clip(&skel, c))).collect();
        clips.extend(m);
    }
    let db = Database::build(skel, &clips, Weights::default());
    eprintln!("database: {} clips, {} frames, {} joints", clips.len(), db.frames.len(), db.skeleton.len());
    let ground = {
        let mut v: Vec<f32> = Vec::new();
        let mut g = foreplay_motion::skeleton::Globals::default();
        let c = &clips[0].1;
        for f in 0..c.len() {
            db.skeleton.fk(c.root[f], &c.rot[f], &mut g);
            for l in db.rig.legs {
                v.push(g.pos[l.toe].y.min(g.pos[l.ankle].y - 0.04));
            }
        }
        v.sort_by(f32::total_cmp);
        v[v.len() / 10] - 0.02
    };
    let fps = db.fps;
    let total = (19.0 * fps) as usize;
    let mut before = LoopBaseline::new(&db, "idle_neutral", "walk_forward", "run_sprint", Vec3::ZERO, 0.0);
    let mut after = Matcher::new(&db, "idle_neutral", Vec3::ZERO, 0.0);
    let (mut ob, mut oa) = (Output::default(), Output::default());
    let (mut rb, mut ra) = (Recorder::default(), Recorder::default());
    let mut tracks = [Track { marks: vec![], cam_target: Vec3::new(0.0, 1.0, 0.0) }, Track { marks: vec![], cam_target: Vec3::new(0.0, 1.0, 0.0) }];
    let (w, h) = (960usize, 720usize);
    let mut panel = vec![0u8; w * h * 3];
    let mut frame = vec![0u8; w * 2 * h * 3];
    let mut captions = std::fs::File::create(out.join("captions.tsv"))?;
    let mut search_us = Vec::new();
    for i in 0..total {
        let t = i as f32 / fps;
        let (wish, label) = wish_at(t);
        before.step(&wish, &mut ob);
        // Gait gate: running clips only while running is asked for or still
        // happening, so a walk is a walk.
        let running = wish.velocity.length().max(after.sim.vel.length()) > 2.2;
        after.allowed = db.names.iter().map(|n| running || !["run_", "start_sprint", "stop_from_run", "direction_change"].iter().any(|r| n.starts_with(r))).collect();
        after.step(&wish, &mut oa);
        search_us.push(after.last_search_us);
        rb.push(&ob, db.rig.legs);
        ra.push(&oa, db.rig.legs);
        let feet = |o: &Output| {
            db.rig.legs.iter().enumerate().map(|(k, l)| {
                let p = o.globals.pos[l.ankle];
                format!("{:.3},{:.3},{:.3},{}", p.x, p.y, p.z, o.contact[k] as u8)
            }).collect::<Vec<_>>().join("\t")
        };
        writeln!(captions, "{i}\t{t:.2}\t{label}\t{}\t{}\t{}\t{}\t{}\t{}", ob.clip, ob.frame, oa.clip, oa.frame, feet(&ob), feet(&oa))?;
        for (k, o) in [&ob, &oa].into_iter().enumerate() {
            let tr = &mut tracks[k];
            for (f, l) in db.rig.legs.iter().enumerate() {
                if o.contact[f] {
                    let p = o.globals.pos[l.ankle];
                    tr.marks.push((Vec3::new(p.x, 0.0, p.z), t));
                }
            }
            let goal = Vec3::new(o.pos.x, 0.9, o.pos.z);
            tr.cam_target = tr.cam_target.lerp(goal, 0.16);
        }
        if i % every != 0 {
            continue;
        }
        for (k, o) in [&ob, &oa].into_iter().enumerate() {
            let tr = &tracks[k];
            let cam = Camera { eye: tr.cam_target + Vec3::new(3.6, 1.7, -3.2), target: tr.cam_target, fov_y: 0.75 };
            let marks: Vec<Mark> = tr
                .marks
                .iter()
                .filter(|m| t - m.1 < 8.0)
                .map(|m| Mark { p: m.0, color: if k == 0 { Vec3::new(0.85, 0.25, 0.2) } else { Vec3::new(0.15, 0.45, 0.85) }, alpha: 0.35 * (1.0 - (t - m.1) / 8.0) })
                .collect();
            let caps = capsules(&db.skeleton, o);
            render(&mut panel, w, h, &cam, &caps, &marks, ground, o.pos);
            for y in 0..h {
                let dst = (y * w * 2 + k * w) * 3;
                frame[dst..dst + w * 3].copy_from_slice(&panel[y * w * 3..(y + 1) * w * 3]);
            }
        }
        let mut f = std::fs::File::create(out.join(format!("f{:05}.ppm", i / every)))?;
        write!(f, "P6\n{} {}\n255\n", w * 2, h)?;
        f.write_all(&frame)?;
    }
    let (b, a) = (rb.report(fps), ra.report(fps));
    search_us.sort_by(f64::total_cmp);
    let json = format!(
        "{{\n  \"database_frames\": {},\n  \"clips\": {},\n  \"search_p50_us\": {:.1},\n  \"transitions\": {},\n  \"before\": {:?},\n  \"after\": {:?}\n}}\n",
        db.frames.len(),
        clips.len(),
        search_us[search_us.len() / 2],
        after.transitions,
        b,
        a
    );
    std::fs::write(out.join("metrics.json"), &json)?;
    println!("{json}");
    Ok(())
}
