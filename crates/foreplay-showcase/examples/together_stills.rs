//! Two people of the cast together: waving, shaking hands, hugging, holding
//! hands, talking, arguing. Drawn on the CPU.
//!
//!   cargo run --release -p foreplay-showcase --example together_stills -- OUT_DIR hug Dorian Alma TIME[,TIME..] [WIDTH] [side|front|back|DEGREES] [zoom HEIGHT]
//!
//! Times are seconds from the moment the two meet.
use bevy_math::{Mat4, Vec3};
use foreplay_motion::duo::{Duo, Kind, Together};
use foreplay_people::{FaceMuscles, Partner};
use foreplay_showcase::mesh::{mat, Vertex};
use foreplay_showcase::play::people::GamePerson;
use foreplay_showcase::play::DynDraw;

#[path = "../../foreplay-motion/examples/common/stage.rs"]
mod stage;
use stage::{render, Actor, View};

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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, or: &str| args.get(i).cloned().unwrap_or(or.into());
    let dir = std::path::PathBuf::from(arg(1, "/tmp/together"));
    let kind = match arg(2, "hug").as_str() {
        "wave" => Kind::Wave,
        "handshake" => Kind::Handshake,
        "hold" => Kind::HoldHands,
        "talk" => Kind::Talk,
        "argue" => Kind::Argue,
        _ => Kind::Hug,
    };
    let names = [arg(3, "Dorian"), arg(4, "Alma")];
    let times: Vec<f32> = arg(5, "0").split(',').filter_map(|t| t.trim().parse().ok()).collect();
    let w: usize = arg(6, "900").parse().unwrap_or(900);
    let way: f32 = match arg(7, "side").as_str() {
        "side" => 90.0,
        "front" => 0.0,
        "back" => 180.0,
        d => d.parse().unwrap_or(90.0),
    };
    let zoom: Option<f32> = args.iter().position(|a| a == "zoom").and_then(|i| args.get(i + 1)?.parse().ok());
    std::fs::create_dir_all(&dir).unwrap();
    let mut people = names.each_ref().map(|n| GamePerson::named(n, 6_000).unwrap());
    let mut two = [0, 1].map(|k| Partner::new(&people[k].person).unwrap());
    for (n, t) in names.iter().zip(&two) {
        println!("{n}: size {:.3}, palms {:.3?}", t.build.size, t.build.palms);
    }
    let mut duo = Duo::new(kind, [two[0].build.clone(), two[1].build.clone()], 7);
    println!("touch at {:.2} s, {:.2} s in all", duo.touch(), duo.seconds());
    let mut now = Together::default();
    for (i, t) in times.iter().enumerate() {
        let t = duo.touch() + t;
        duo.at(t, &mut now);
        let mut all = Picture::default();
        for k in 0..2 {
            let spec = two[k].pose(&now, k);
            people[k].live(&FaceMuscles::default(), t);
            let skin = people[k].person.pose(&spec).unwrap();
            let (at, turn) = two[k].skull();
            all.add(&people[k].draws(&skin, at, turn, Mat4::IDENTITY), Mat4::IDENTITY);
        }
        let look = Vec3::Y * zoom.unwrap_or(0.92);
        let (s, c) = way.to_radians().sin_cos();
        let view = View { eye: look + Vec3::new(s * 4.2, 0.35, c * 4.2), target: look, fov_y: if zoom.is_some() { 0.17 } else { 0.50 } };
        all.save(&view, w, w, dir.join(format!("f{i:02}.ppm")));
    }
}
