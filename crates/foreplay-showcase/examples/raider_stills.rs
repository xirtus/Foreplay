//! A raider after somebody, through the same code as in the game: Eris thinks,
//! the pilot finds the way, the Oxide body moves. Drawn on the CPU, with what
//! it is thinking printed beside every frame.
//!
//!   cargo run --release -p foreplay-showcase --example raider_stills -- OUT_DIR roof|wall|shot|pool|feels [FROM_S] [FRAMES] [FPS] [WIDTH]
//!
//! `feels`: it spots you, fights, is hurt twice and sees you fall, seen from close to
//! its face. `feels.txt` beside the frames says what it feels in each, for
//! `foreplay-persona`'s `persona_face_sweep --feels`.
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::testworld::{Pool, SolidBox, TestWorld};
use foreplay_showcase::mesh::{mat, Vertex};
use foreplay_showcase::play::combat::enemies::{Enemy, EnemyKind, Minds, PlayerView};
use foreplay_showcase::play::combat::people::Raiders;

#[path = "../../foreplay-motion/examples/common/stage.rs"]
mod stage;
use stage::{render, Actor, View};

const DT: f32 = 1.0 / 120.0;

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

fn block(min: Vec3, max: Vec3, at: &mut Vec<[f32; 3]>, tri: &mut Vec<[u32; 3]>, col: &mut Vec<[f32; 3]>) {
    for (axis, up) in [(0, false), (0, true), (1, true), (2, false), (2, true)] {
        let first = at.len() as u32;
        for k in 0..4 {
            let side = [(axis + 1) % 3, (axis + 2) % 3];
            let mut p = if up { max } else { min };
            p[side[0]] = if k == 1 || k == 2 { max } else { min }[side[0]];
            p[side[1]] = if k >= 2 { max } else { min }[side[1]];
            at.push(p.to_array());
            col.push([0.36, 0.33, 0.3]);
        }
        let q = if up { [[0, 1, 2], [0, 2, 3]] } else { [[0, 2, 1], [0, 3, 2]] };
        tri.extend(q.map(|t: [u32; 3]| t.map(|i| i + first)));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).cloned().unwrap_or("/tmp/raider".into()));
    let what = args.get(2).cloned().unwrap_or("roof".into());
    let num = |i: usize, d: f32| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (from, frames, fps, w) = (num(3, 0.0), num(4, 12.0) as usize, num(5, 6.0), num(6, 480.0) as usize);
    let h = w * 5 / 8;
    std::fs::create_dir_all(&dir).unwrap();

    let mut land = TestWorld::flat();
    let mut you = Vec3::new(0.0, 0.0, 16.0);
    match what.as_str() {
        "roof" => {
            land.boxes.push(SolidBox { min: Vec3::new(-5.0, -1.0, 6.0), max: Vec3::new(5.0, 3.2, 16.0) });
            you = Vec3::new(0.0, 3.2, 11.0);
        }
        "wall" => land.boxes.push(SolidBox { min: Vec3::new(-40.0, -1.0, 6.0), max: Vec3::new(40.0, 0.9, 6.4) }),
        "pool" => {
            land = TestWorld::with_ground(|_, z| if (5.0..11.0).contains(&z) { -3.0 } else { 0.0 });
            land.pools.push(Pool { min: Vec2::new(-40.0, 5.0), max: Vec2::new(40.0, 11.0), level: -0.2, flow: Vec2::ZERO });
        }
        _ => {}
    }
    let feels = what == "feels";
    let mut e = Enemy::new(EnemyKind::Raider, Vec3::ZERO, 7);
    e.alert = if feels { 0.0 } else { 8.0 };
    let mut felt = String::new();
    let mut people = Raiders::build(1, vec![0], 5);
    people.poll(true);
    let mut minds = Minds::default();
    let every = (120.0 / fps).round() as usize;
    let first = (from * 120.0) as usize;
    let mut draws = Vec::new();
    for i in 0..first + frames * every {
        let t = i as f32 * DT;
        let look = if what == "shot" { (e.pos - you).normalize_or(Vec3::NEG_Z) } else { Vec3::Z };
        let noise_radius = if what == "shot" && i % 60 == 30 { 90.0 } else { 0.0 };
        let p = PlayerView { feet: you, chest: you + Vec3::Y * 1.3, vel: Vec3::ZERO, alive: !feels || t < 11.0, noise_radius, look };
        if feels && (i == 660 || i == 960) {
            e.take_hit(0.42 * e.duel.max_hp as f32, 0.0, Vec3::NEG_Z);
        }
        minds.think(std::slice::from_mut(&mut e), &land, &p, t);
        e.step(0, &land, &p, t);
        // Posed at the game's 60 frames a second.
        if i % 2 == 0 {
            draws.clear();
            let eye = e.pos;
            people.draw(0, &mut e, eye, &land, t, &mut draws);
        }
        if i < first || (i - first) % every != 0 {
            continue;
        }
        let n = (i - first) / every;
        let low = draws.iter().flat_map(|d| d.mesh.vertices.iter().map(|v| d.model.transform_point3(v.pos.into()).y)).fold(f32::MAX, f32::min);
        println!("{n:3} {t:5.2}s feet {:+.2} y {:.2} z {:.2} {:?} {:.1} m/s breath {:.2}  {}", low - e.pos.y, e.pos.y, e.pos.z, e.anim().mode, e.vel.length(), e.body.as_ref().map_or(1.0, |b| b.avatar.stamina), minds.thought(0).unwrap_or_default());
        let (mut at, mut tri, mut col) = (vec![], vec![], vec![]);
        for d in &draws {
            let first = at.len() as u32;
            for v in &d.mesh.vertices {
                at.push(d.model.transform_point3(v.pos.into()).to_array());
                col.push(colour(v));
            }
            tri.extend(d.mesh.indices.chunks_exact(3).map(|t| [t[0] + first, t[1] + first, t[2] + first]));
        }
        for b in &land.boxes {
            let reach = Vec3::new(3.0, 9.0, 9.0);
            block(b.min.max(e.pos - reach).with_y(0.0), b.max.min(e.pos + reach), &mut at, &mut tri, &mut col);
        }
        let mut target = e.pos + Vec3::Y * 0.95;
        let mut view = View { eye: target + Vec3::new(-3.9, 0.9, -1.6), target, fov_y: 0.62 };
        if feels {
            felt += &e.feels.all().map(|f| format!("{f:.3}")).join(" ");
            felt.push('\n');
            // The second mesh of a person is the eyes and brows.
            let eyes = &draws[1];
            target = eyes.mesh.vertices.iter().map(|v| eyes.model.transform_point3(v.pos.into())).sum::<Vec3>() / eyes.mesh.vertices.len() as f32 - Vec3::Y * 0.04;
            view = View { eye: target + bevy_math::Quat::from_rotation_y(e.yaw + 0.3) * Vec3::Z * 1.2, target, fov_y: 0.3 };
        }
        let mut rgb = vec![0u8; w * h * 3];
        render(&mut rgb, w, h, &view, &Actor { positions: &at, triangles: &tri, colors: &col }, &[]);
        let mut file = format!("P6\n{w} {h}\n255\n").into_bytes();
        file.extend(rgb);
        std::fs::write(dir.join(format!("f{n:05}.ppm")), file).unwrap();
    }
    if feels {
        std::fs::write(dir.join("feels.txt"), felt).unwrap();
    }
}
