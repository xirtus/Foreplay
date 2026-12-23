//! A hand or a foot led further and further out of an easy place: left the
//! limb is on its own, right the rest of the body helps it because it hurts
//! (`foreplay_motion::comfort`). Drawn on the CPU.
//!
//!   cargo run --release -p foreplay-showcase --example comfort_pull -- OUT_DIR behind|low|kick [FRAMES] [WIDTH] [FROM] [TO]
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::body::{BodyDriver, BodyPose, GENNY};
use foreplay_motion::own;
use foreplay_motion::skeleton::Globals;
use foreplay_people::PoseSpec;
use foreplay_people::mover::{body_bones, pose_spec};
use foreplay_showcase::mesh::{Vertex, mat};
use foreplay_showcase::play::people::{GamePerson, PLAYER};

#[path = "../../foreplay-motion/examples/common/stage.rs"]
mod stage;
use stage::{Actor, View, render};

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Skin, shirt or trousers, as `play::skin` packs them for the shader.
fn colour(v: &Vertex) -> [f32; 3] {
    if v.mat != mat::PERSON_SKIN {
        return [v.color[0], v.color[1], v.color[2]];
    }
    let part = |w: f32, at: u32, bits: u32| ((w as u32 >> at) & ((1 << bits) - 1)) as f32 / ((1u32 << bits) - 1) as f32;
    let dye = |w: f32| Vec3::new(part(w, 0, 8), part(w, 8, 8), part(w, 16, 8)).powf(2.0);
    let (cloth, lower) = (part(v.color[3], 0, 5), part(v.color[3], 5, 5));
    if cloth < 0.5 { dye(v.aux) } else if lower < 0.5 { dye(v.wind) } else { dye(v.ao) }.to_array()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).cloned().unwrap_or("/tmp/comfort".into()));
    let scene = args.get(2).cloned().unwrap_or("behind".into());
    let num = |i: usize, d: f32| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (frames, w, from, to) = (num(3, 24.0) as usize, num(4, 480.0) as usize, num(5, 0.0), num(6, 1.0));
    std::fs::create_dir_all(&dir).unwrap();

    let who = GamePerson::named(PLAYER, 6_000).unwrap();
    let bones = body_bones(&who.person);
    let ratio = BodyDriver::new(&own::skeleton(), &GENNY, bones.clone()).unwrap().leg_ratio;
    let sk = own::skeleton().scaled(ratio);
    let helped = BodyDriver::new(&sk, &GENNY, bones.clone()).unwrap();
    let alone = BodyDriver::new(&sk, &GENNY, bones).unwrap().alone();
    let j = |n: &str| sk.find(&[n]).unwrap();
    let skull = helped.bones.iter().position(|b| b.name == "skull").unwrap();
    let foot = -(sk.offsets[j("LeftLeg")] + sk.offsets[j("LeftShin")] + sk.offsets[j("LeftFoot")]).y;

    // Standing easy, arms hanging.
    let mut local = vec![Quat::IDENTITY; sk.len()];
    for (s, w) in [(1.0, "Left"), (-1.0, "Right")] {
        local[j(&format!("{w}Arm"))] = Quat::from_rotation_z(-1.32 * s) * Quat::from_rotation_x(-0.2);
        local[j(&format!("{w}ForeArm"))] = Quat::from_rotation_y(-0.35 * s);
        local[j(&format!("{w}Leg"))] = Quat::from_rotation_z(0.06 * s);
        local[j(&format!("{w}Foot"))] = Quat::from_rotation_z(-0.06 * s);
    }
    let mut g = Globals::default();
    sk.fk(Vec3::Y * (foot + 0.075), &local, &mut g);

    let (tip, limb) = if scene == "kick" { ("RightFoot", ["RightLeg", "RightShin"]) } else { ("RightHand", ["RightArm", "RightForeArm"]) };
    let (tip, limb) = (j(tip), limb.map(&j));
    let root = g.pos[limb[0]];
    let (l1, l2) = (sk.offsets[limb[1]].length(), sk.offsets[tip].length());
    let bend = if scene == "kick" { Vec3::Z } else { Vec3::NEG_Y + Vec3::NEG_X * 0.4 };
    let rest = g.pos[tip];
    let goal = |a: f32| -> Vec3 {
        let long = l1 + l2;
        match scene.as_str() {
            // Something stands behind him at the height of the shoulder.
            "behind" => rest.lerp(root + Vec3::new(-0.30, 0.05, -0.92) * long * 0.98, a) + Vec3::NEG_X * 0.25 * (a * std::f32::consts::PI).sin(),
            "low" => rest.lerp(root + Vec3::new(0.75, 0.05, 0.55) * long * 0.98, a) + Vec3::Z * 0.12 * (a * std::f32::consts::PI).sin(),
            _ => rest.lerp(root + Vec3::new(-0.93, 0.36, 0.05) * long, a) + Vec3::Z * 0.45 * (a * std::f32::consts::PI).sin(),
        }
    };
    // The limb alone gets there, whatever it costs.
    let ask = |a: f32| {
        let mut out = g.clone();
        let d = goal(a) - root;
        let dist = d.length().min((l1 + l2) * 0.995);
        let dir = d.normalize();
        let pole = (bend - dir * bend.dot(dir)).normalize();
        let along = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * dist);
        let knee = root + dir * along + pole * (l1 * l1 - along * along).max(0.0).sqrt();
        let aim = |out: &mut Globals, k: usize, end: usize, to: Vec3| {
            let (at, now) = (out.pos[k], out.pos[end]);
            let q = Quat::from_rotation_arc((now - at).normalize(), (to - at).normalize());
            foreplay_motion::comfort::Body::human(&sk).spin(out, k, q);
        };
        aim(&mut out, limb[0], limb[1], knee);
        aim(&mut out, limb[1], tip, root + dir * dist);
        out
    };
    let h = w * 5 / 4;
    let (eye, at) = match scene.as_str() {
        "behind" => (Vec3::new(-2.0, 1.75, -2.3), Vec3::new(0.0, 1.12, 0.0)),
        "low" => (Vec3::new(-0.7, 1.6, 3.0), Vec3::new(0.05, 1.12, 0.0)),
        _ => (Vec3::new(-0.8, 1.35, 3.6), Vec3::new(-0.15, 1.0, 0.0)),
    };
    let view = View { eye, target: at, fov_y: 0.62 };
    let mut poses = [BodyPose::default(), BodyPose::default()];
    for f in 0..frames {
        let a = smooth(from + (to - from) * f as f32 / (frames.max(2) - 1) as f32);
        let asked = ask(a);
        let mut sheet = vec![0u8; w * 2 * h * 3];
        for (k, d) in [&alone, &helped].into_iter().enumerate() {
            d.copy(&asked, 1.0, &mut poses[k]);
            let p = &poses[k];
            let spec: PoseSpec = pose_spec(d, p, 0.0);
            let skin = who.person.pose(&spec).unwrap();
            let (mut pos, mut tri, mut col) = (vec![], vec![], vec![]);
            for d in who.draws(&skin, p.pos[skull], p.world[skull], Mat4::IDENTITY) {
                let first = pos.len() as u32;
                for v in &d.mesh.vertices {
                    pos.push(d.model.transform_point3(v.pos.into()).to_array());
                    col.push(colour(v));
                }
                tri.extend(d.mesh.indices.chunks_exact(3).map(|t| [t[0] + first, t[1] + first, t[2] + first]));
            }
            let mut rgb = vec![0u8; w * h * 3];
            render(&mut rgb, w, h, &view, &Actor { positions: &pos, triangles: &tri, colors: &col }, &[]);
            for y in 0..h {
                sheet[(y * 2 * w + k * w) * 3..][..w * 3].copy_from_slice(&rgb[y * w * 3..][..w * 3]);
            }
        }
        let mut out = format!("P6\n{} {h}\n255\n", w * 2).into_bytes();
        out.extend(sheet);
        std::fs::write(dir.join(format!("f{f:05}.ppm")), out).unwrap();
    }
}
