//! The player swimming in a pool, through the same code as in the game. Drawn
//! on the CPU.
//!
//!   cargo run --release -p foreplay-showcase --example swim_stills -- OUT_DIR SPEED|dive|still [FRAMES] [FPS] [WIDTH] [front]
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode, Surface, WaterSample, WorldQuery};
use foreplay_motion::own;
use foreplay_showcase::mesh::{mat, Vertex};
use foreplay_showcase::play::hero::swimming::FEET_UNDER;
use foreplay_showcase::play::hero::Hero;
use foreplay_showcase::play::people::{GamePerson, PLAYER};
use std::sync::Arc;

#[path = "../../foreplay-motion/examples/common/stage.rs"]
mod stage;
use stage::{render, Actor, View};

/// Water this far over the tiles.
const DEEP: f32 = 2.2;

struct Pool;
impl WorldQuery for Pool {
    fn height(&self, _: f32, _: f32) -> f32 {
        0.0
    }
    fn normal(&self, _: f32, _: f32) -> Vec3 {
        Vec3::Y
    }
    fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
        Some(WaterSample { height: DEEP, normal: Vec3::Y, flow: Vec2::ZERO, breaking: 0.0 })
    }
    fn blocked(&self, _: Vec3, _: f32) -> bool {
        false
    }
    fn push_out(&self, _: Vec3, _: f32) -> Vec2 {
        Vec2::ZERO
    }
    fn surface(&self, _: f32, _: f32) -> Surface {
        Surface::Rock
    }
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
    let dir = std::path::PathBuf::from(args.get(1).cloned().unwrap_or("/tmp/swim".into()));
    let how = args.get(2).cloned().unwrap_or("1.4".into());
    let num = |i: usize, d: f32| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (frames, fps, w) = (num(3, 8.0) as usize, num(4, 6.0), num(5, 640.0) as usize);
    let front = args.iter().any(|a| a == "front");
    let h = w * 5 / 8;
    std::fs::create_dir_all(&dir).unwrap();
    let body = GamePerson::named(PLAYER, 6_000).unwrap();
    let mut hero = Hero::of_person(body, Arc::new(own::database(&own::Style::default()))).unwrap();
    let dive = how == "dive";
    let v = match how.parse::<f32>() {
        Ok(v) => Vec3::Z * v,
        _ if dive => Vec3::new(0.0, -0.25, 1.8),
        _ => Vec3::ZERO,
    };
    let mode = if dive { AvatarMode::Dive } else { AvatarMode::Swim };
    let dt = 1.0 / 60.0;
    let every = (60.0 / fps).round() as usize;
    let mut pos = Vec3::Y * (DEEP - if dive { 1.9 } else { FEET_UNDER });
    let warm = 90;
    for i in 0..warm + frames * every {
        let t = i as f32 * dt;
        pos += v * dt;
        let a = AnimState { mode, pos, velocity: v, speed: v.with_y(0.0).length(), action: -1.0, mode_time: t, ..Default::default() };
        let draws = hero.pose(&a, &Pool, t);
        if i < warm || !(i - warm).is_multiple_of(every) {
            continue;
        }
        let (mut at, mut tri, mut col) = (vec![], vec![], vec![]);
        for d in &draws {
            let first = at.len() as u32;
            for v in &d.mesh.vertices {
                at.push(d.model.transform_point3(v.pos.into()).to_array());
                col.push(colour(v));
            }
            tri.extend(d.mesh.indices.chunks_exact(3).map(|t| [t[0] + first, t[1] + first, t[2] + first]));
        }
        let look = Vec3::new(0.0, if dive { pos.y + 0.95 } else { DEEP - if how == "still" { 0.6 } else { 0.15 } }, pos.z);
        let eye = look + if front { Vec3::new(-1.2, 0.9, 3.0) } else { Vec3::new(-3.4, 1.05, 0.5) };
        let view = View { eye, target: look, fov_y: 0.62 };
        let shot = |col: &[[f32; 3]]| {
            let mut rgb = vec![0u8; w * h * 3];
            render(&mut rgb, w, h, &view, &Actor { positions: &at, triangles: &tri, colors: col }, &[]);
            rgb
        };
        let mut rgb = shot(&col);
        // What is out of the water shows where its colour matters; the water
        // lies over all the rest.
        let paint = |on: f32| shot(&at.iter().map(|p| if p[1] > DEEP { [on; 3] } else { [0.0; 3] }).collect::<Vec<_>>());
        let (lit, dark) = (paint(1.0), paint(0.0));
        let fwd = (view.target - view.eye).normalize();
        let right = fwd.cross(Vec3::Y).normalize();
        let up = right.cross(fwd);
        let k = (view.fov_y * 0.5).tan();
        for (n, px) in rgb.chunks_exact_mut(3).enumerate() {
            let (x, y) = ((n % w) as f32 + 0.5, (n / w) as f32 + 0.5);
            let ray = fwd + right * ((x / w as f32 * 2.0 - 1.0) * k * w as f32 / h as f32) + up * ((1.0 - y / h as f32 * 2.0) * k);
            if ray.y >= 0.0 {
                continue;
            }
            let out = (f32::from(lit[n * 3 + 1]) - f32::from(dark[n * 3 + 1])).max(0.0) / 60.0;
            let p = view.eye + ray * ((DEEP - view.eye.y) / ray.y);
            let wave = ((p.x * 9.0 + t * 2.0 + (p.z * 5.0).sin()).sin() * (p.z * 8.0 - t * 1.5 + (p.x * 4.0).cos()).sin()).powi(3);
            let water = Vec3::new(20.0, 120.0, 150.0) + Vec3::splat(45.0 * wave.max(0.0));
            let share = 0.42 * (1.0 - out.min(1.0));
            for (c, q) in px.iter_mut().zip(water.to_array()) {
                *c = (f32::from(*c) * (1.0 - share) + q * share) as u8;
            }
        }
        let mut file = format!("P6\n{w} {h}\n255\n").into_bytes();
        file.extend(rgb);
        std::fs::write(dir.join(format!("f{:05}.ppm", (i - warm) / every)), file).unwrap();
    }
}
