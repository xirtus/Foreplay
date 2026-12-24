//! Pictures of Instinct, our procedural animation system, through the same
//! code as in the game. Drawn on the CPU.
//!
//!   cargo run --release -p foreplay-showcase --example instinct_shots -- OUT_DIR group [WIDTH]
//!   cargo run --release -p foreplay-showcase --example instinct_shots -- OUT_DIR cuts|sword|dual|staff|spear|dagger|hatchet|hurt [WIDTH] [near]
//!   cargo run --release -p foreplay-showcase --example instinct_shots -- OUT_DIR run|jump [WIDTH] [FRAMES] [FPS]
use bevy_math::{Mat4, Vec2, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode, Surface, WaterSample, WorldQuery};
use foreplay_motion::combat::{reach, Arms, Blow, Move, Target};
use foreplay_motion::database::Database;
use foreplay_motion::own;
use foreplay_showcase::mesh::{mat, Vertex};
use foreplay_showcase::play::combat::fight::Cue;
use foreplay_showcase::play::hero::anim::Held;
use foreplay_showcase::play::hero::Hero;
use foreplay_showcase::play::people::{GamePerson, PLAYER};
use foreplay_showcase::play::DynDraw;
use std::sync::Arc;

#[path = "../../foreplay-motion/examples/common/stage.rs"]
mod stage;
use stage::{render, Actor, View};

struct Floor;
impl WorldQuery for Floor {
    fn height(&self, _: f32, _: f32) -> f32 {
        0.0
    }
    fn normal(&self, _: f32, _: f32) -> Vec3 {
        Vec3::Y
    }
    fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
        None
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

#[derive(Default)]
struct Picture {
    at: Vec<[f32; 3]>,
    tri: Vec<[u32; 3]>,
    col: Vec<[f32; 3]>,
}

impl Picture {
    fn add(&mut self, draws: &[DynDraw], place: Mat4) {
        for d in draws {
            let first = self.at.len() as u32;
            let m = place * d.model;
            for v in &d.mesh.vertices {
                self.at.push(m.transform_point3(v.pos.into()).to_array());
                self.col.push(colour(v));
            }
            self.tri.extend(d.mesh.indices.chunks_exact(3).map(|t| [t[0] + first, t[1] + first, t[2] + first]));
        }
    }

    fn save(&self, view: &View, w: usize, h: usize, file: std::path::PathBuf) {
        let mut rgb = vec![0u8; w * h * 3];
        render(&mut rgb, w, h, view, &Actor { positions: &self.at, triangles: &self.tri, colors: &self.col }, &[]);
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        out.extend(rgb);
        std::fs::write(file, out).unwrap();
    }
}

const DT: f32 = 1.0 / 60.0;
const GRAVITY: f32 = 18.0;

/// Somebody running along, who can jump.
struct Runner {
    hero: Hero,
    pos: Vec3,
    v: Vec3,
    t: f32,
}

impl Runner {
    fn new(name: &str, moves: &Arc<Database>) -> Self {
        let body = GamePerson::named(name, 6_000).unwrap();
        Self { hero: Hero::of_person(body, moves.clone()).unwrap(), pos: Vec3::ZERO, v: Vec3::ZERO, t: 0.0 }
    }

    fn step(&mut self, speed: f32, jump: bool) -> Vec<DynDraw> {
        self.t += DT;
        let up = if jump && self.pos.y <= 0.0 { 4.2 } else { self.v.y - GRAVITY * DT };
        let ahead = self.v.z + (speed - self.v.z) * (1.0 - (-6.0 * DT).exp());
        self.v = Vec3::new(0.0, up, ahead);
        self.pos += self.v * DT;
        if self.pos.y <= 0.0 {
            (self.pos.y, self.v.y) = (0.0, 0.0);
        }
        let ground = self.pos.y <= 0.0;
        let mode = if !ground { AvatarMode::Air } else if speed > 5.0 { AvatarMode::Sprint } else { AvatarMode::Walk };
        let a = AnimState { mode, pos: self.pos, velocity: self.v, speed: self.v.z, grounded: ground, action: -1.0, mode_time: self.t, ..Default::default() };
        self.hero.pose(&a, &Floor, self.t)
    }
}

/// `name` caught in the middle of a blow.
fn fighter(name: &str, moves: &Arc<Database>, held: Held, arms: Arms, blow: Blow, height: f32, when: f32) -> Vec<DynDraw> {
    let mut hero = Runner::new(name, moves).hero;
    hero.set_held(held);
    let play = Arc::new(Move::new(blow, arms, Target::at(reach(blow, arms), height), true, None));
    let shown = play.hit + when;
    let (mut draws, mut t) = (vec![], 0.0);
    while t < shown {
        t += DT;
        let cue = Cue { play: play.clone(), time: t.min(shown), pos: Vec3::ZERO, yaw: 0.0, serial: 1, alive: t, guard: false };
        hero.set_fight(Some(&cue));
        let a = AnimState { grounded: true, action: -1.0, mode_time: t, ..Default::default() };
        draws = hero.pose(&a, &Floor, t);
    }
    draws
}

/// `name` at `when` seconds into the last of `chain`, whose cuts flow into each
/// other.
fn chained(name: &str, moves: &Arc<Database>, held: Held, arms: Arms, chain: &[(Blow, f32)], when: f32) -> (Vec<DynDraw>, Vec3) {
    let mut hero = Runner::new(name, moves).hero;
    hero.set_held(held);
    let (mut pos, mut alive, mut draws) = (Vec3::ZERO, 0.0, vec![]);
    let mut play: Option<Arc<Move>> = None;
    for (i, (blow, height)) in chain.iter().enumerate() {
        let to = Target::at(reach(*blow, arms) + 0.3, *height);
        let next = Arc::new(match &play {
            Some(m) => Move::after(m, m.through, *blow, to, 0.0, None),
            None => Move::new(*blow, arms, to, true, None),
        });
        let until = if i + 1 == chain.len() { when } else { next.through };
        let mut t = 0.0;
        while t < until {
            t = (t + DT).min(until);
            alive += DT;
            let cue = Cue { play: next.clone(), time: t, pos, yaw: 0.0, serial: i as u32 + 1, alive, guard: false };
            hero.set_fight(Some(&cue));
            let a = AnimState { pos: pos + next.place(t), grounded: true, action: -1.0, mode_time: alive, ..Default::default() };
            draws = hero.pose(&a, &Floor, alive);
        }
        pos += next.place(until);
        play = Some(next);
    }
    (draws, pos)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).cloned().unwrap_or("/tmp/instinct".into()));
    let what = args.get(2).cloned().unwrap_or("group".into());
    let num = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    std::fs::create_dir_all(&dir).unwrap();
    let moves = Arc::new(own::database(&own::Style::default()));

    if what == "group" {
        let w = num(3, 1600);
        let mut all = Picture::default();
        // Seen from their left, all heading to the right of the picture.
        let mut stand = |draws: &[DynDraw], along: f32, deep: f32, back: Vec3| all.add(draws, Mat4::from_translation(Vec3::new(deep, 0.0, along) - back));
        let mut r = Runner::new("Wren", &moves);
        let mut draws = vec![];
        for _ in 0..150 {
            draws = r.step(6.2, false);
        }
        stand(&draws, -3.0, 0.1, r.pos.with_y(0.0));
        let mut j = Runner::new("Ellis", &moves);
        for i in 0..150 {
            draws = j.step(4.0, i == 137);
        }
        stand(&draws, -1.35, -0.3, j.pos.with_y(0.0));
        stand(&fighter(PLAYER, &moves, Held::None, Arms::Fists, Blow::RoundKick, 1.45, 0.0), 0.0, 0.2, Vec3::ZERO);
        stand(&fighter("Alma", &moves, Held::Great, Arms::Great, Blow::Cut { angle: 180.0 }, 1.2, 0.0), 1.45, -0.2, Vec3::ZERO);
        let view = View { eye: Vec3::new(-8.7, 1.5, 0.8), target: Vec3::new(0.0, 0.86, 0.3), fov_y: 0.455 };
        all.save(&view, w, w * 9 / 16, dir.join("group.ppm"));
        return;
    }

    if what == "hurt" {
        let w = num(3, 2000);
        let samples = [
            (0.75, 0.3),
            (0.75, 1.0),
            (1.12, 0.3),
            (1.12, 1.0),
            (1.60, 0.3),
            (1.60, 1.0),
        ];
        let mut all = Picture::default();
        for (k, (height, power)) in samples.iter().enumerate() {
            let name = if k % 2 == 0 { "Alma" } else { PLAYER };
            let draws = fighter(name, &moves, Held::Machete, Arms::Blade, Blow::Hurt { left: 0.25, ahead: -0.97, power: *power }, *height, 0.04);
            all.add(&draws, Mat4::from_translation(Vec3::Z * (k as f32 - 2.5) * 2.0));
        }
        let view = View { eye: Vec3::new(-16.0, 2.0, 3.0), target: Vec3::new(0.0, 1.0, 0.0), fov_y: 0.17 };
        all.save(&view, w, w * 7 / 32, dir.join("hurt.ppm"));
        return;
    }

    if matches!(what.as_str(), "cuts" | "sword" | "dual" | "staff" | "spear" | "dagger" | "hatchet") {
        // Two rows: a chain of three cuts, and the jump.
        let (held, arms) = match what.as_str() {
            "cuts" => (Held::Great, Arms::Great),
            "dual" => (Held::Dual, Arms::Dual),
            "staff" => (Held::Staff, Arms::Staff),
            "spear" => (Held::Spear, Arms::Spear),
            "dagger" => (Held::Dagger, Arms::Dagger),
            "hatchet" => (Held::Hatchet, Arms::Hatchet),
            _ => (Held::Machete, Arms::Blade),
        };
        let w = num(3, 2000);
        let cut = |angle| (Blow::Cut { angle }, 1.25);
        let chain = [cut(-35.0), cut(180.0), (Blow::Spin { left: false }, 1.2)];
        let leap = [(Blow::Leap, 1.3)];
        let of = |blow| Move::new(blow, arms, Target::at(reach(blow, arms), 1.2), true, None);
        let (c, s, l) = (of(chain[0].0), of(chain[2].0), of(Blow::Leap));
        let rows: [Vec<(&[(Blow, f32)], f32)>; 2] = [
            vec![(&chain[..1], 0.5 * c.hit), (&chain[..1], c.hit), (&chain[..1], c.through), (&chain[..2], 0.5 * c.hit), (&chain[..2], c.hit), (&chain[..2], c.through)],
            vec![(&chain, 0.45 * s.hit), (&chain, 0.7 * s.hit), (&chain, s.hit), (&leap, 0.35 * l.hit), (&leap, 0.72 * l.hit), (&leap, l.hit)],
        ];
        for (i, row) in rows.iter().enumerate() {
            let mut all = Picture::default();
            for (k, (chain, when)) in row.iter().enumerate() {
                let name = if k < 3 { "Alma" } else { PLAYER };
                let (draws, pos) = chained(name, &moves, held, arms, chain, *when);
                all.add(&draws, Mat4::from_translation(Vec3::Z * (k as f32 - 2.5) * 2.0 - pos));
            }
            let view = View { eye: Vec3::new(-16.0, 2.4, 3.0), target: Vec3::new(0.0, 1.05, 0.0), fov_y: 0.17 };
            all.save(&view, w, w * 7 / 32, dir.join(format!("{what}{i}.ppm")));
            // Arms and hands, close.
            for k in 0..args.get(4).map_or(0, |_| 6) {
                let z = (k as f32 - 2.5) * 2.0;
                let y = if i == 1 && k == 4 { 1.75 } else { 1.25 };
                let view = View { eye: Vec3::new(-3.2, y + 0.35, z + 1.9), target: Vec3::new(0.0, y, z + 0.1), fov_y: 0.36 };
                all.save(&view, 640, 640, dir.join(format!("{what}-near{}.ppm", i * 6 + k)));
            }
        }
        return;
    }

    if what == "hurt" {
        let w = num(3, 2000);
        let samples = [
            (0.75, 0.3),
            (0.75, 1.0),
            (1.12, 0.3),
            (1.12, 1.0),
            (1.60, 0.3),
            (1.60, 1.0),
        ];
        let mut all = Picture::default();
        for (k, (height, power)) in samples.iter().enumerate() {
            let name = if k % 2 == 0 { "Alma" } else { PLAYER };
            let draws = fighter(name, &moves, Held::Machete, Arms::Blade, Blow::Hurt { left: 0.25, ahead: -0.97, power: *power }, *height, 0.04);
            all.add(&draws, Mat4::from_translation(Vec3::Z * (k as f32 - 2.5) * 2.0));
        }
        let view = View { eye: Vec3::new(-16.0, 2.0, 3.0), target: Vec3::new(0.0, 1.0, 0.0), fov_y: 0.17 };
        all.save(&view, w, w * 7 / 32, dir.join("hurt.ppm"));
        return;
    }

    let (w, frames, fps) = (num(3, 800), num(4, 24), num(5, 12));
    let mut r = Runner::new(PLAYER, &moves);
    let every = 60 / fps;
    let speed = if what == "jump" { 4.0 } else { 4.4 };
    let warm = 120;
    for i in 0..warm + frames * every {
        let draws = r.step(speed, what == "jump" && i == warm + 20);
        if i < warm || !(i - warm).is_multiple_of(every) {
            continue;
        }
        let mut p = Picture::default();
        p.add(&draws, Mat4::IDENTITY);
        let look = Vec3::new(0.0, if what == "jump" { 1.2 } else { 1.0 }, r.pos.z);
        let view = View { eye: look + Vec3::new(-3.9, 0.5, 1.6), target: look, fov_y: 0.60 };
        p.save(&view, w, w * 5 / 8, dir.join(format!("f{:05}.ppm", (i - warm) / every)));
    }
}
