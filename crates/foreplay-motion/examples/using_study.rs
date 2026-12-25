//! Somebody uses something, as stills, drawn on the CPU: for whoever writes a
//! new knack. The thing is drawn as the boxes it is solid in.
//!
//!   cargo run --release -p foreplay-motion --example using_study -- OUT.ppm fountain|bar|smoke SEED T0,T1,.. [DEGREES] [zoom HEIGHT]
use foreplay_motion::using::{Now, Using};
use foreplay_motion::{Quat, Vec3, knacks};
use foreplay_people::{Person, using::User};

#[path = "common/stage.rs"]
mod stage;
use stage::{Actor, View, render};

#[derive(Default)]
struct Scene {
    at: Vec<[f32; 3]>,
    tri: Vec<[u32; 3]>,
    col: Vec<[f32; 3]>,
}

impl Scene {
    fn lump(&mut self, sides: usize, c: [f32; 3], ring: impl Fn(usize, usize) -> Vec3) {
        let first = self.at.len() as u32;
        let n = sides as u32;
        for r in 0..4 {
            for s in 0..sides {
                self.at.push(ring(r, s).to_array());
                self.col.push(c);
            }
        }
        for r in 0..3 {
            for s in 0..n {
                let (a, b) = (first + r * n + s, first + r * n + (s + 1) % n);
                self.tri.extend([[a, a + n, b], [b, a + n, b + n]]);
            }
        }
    }

    fn cuboid(&mut self, [lo, hi]: [Vec3; 2], c: [f32; 3]) {
        let (m, h) = (lo.midpoint(hi), (hi - lo) * 0.5);
        self.lump(4, c, |r, s| {
            let k = if r == 0 || r == 3 { 0.0 } else { 1.0 };
            let (x, z) = [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)][s];
            m + Vec3::new(x * h.x * k, if r < 2 { -h.y } else { h.y }, z * h.z * k)
        });
    }

    fn rod(&mut self, at: Vec3, turn: Quat, long: f32, r: f32, c: [f32; 3]) {
        self.lump(12, c, |k, s| {
            let a = s as f32 / 12.0 * std::f32::consts::TAU;
            let w = if k == 0 || k == 3 { 0.0 } else { r };
            at + turn * Vec3::new(a.sin() * w, if k < 2 { 0.0 } else { long }, a.cos() * w)
        });
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, or: &str| args.get(i).cloned().unwrap_or(or.into());
    let what = arg(2, "fountain");
    let knack = match what.as_str() {
        "bar" => knacks::bar(1.07, 1),
        "smoke" => knacks::smoke_break(0.75),
        _ => knacks::drinking_fountain(0.97),
    };
    let seed: u64 = arg(3, "1").parse().unwrap();
    let times: Vec<f32> = arg(4, "2")
        .split(',')
        .filter_map(|t| t.parse().ok())
        .collect();
    let way: f32 = arg(5, "60").parse().unwrap_or(60.0);
    let zoom: Option<f32> = args
        .iter()
        .position(|a| a == "zoom")
        .and_then(|i| args.get(i + 1)?.parse().ok());
    let mut person = Person::random(seed).unwrap();
    let mut user = User::new(&person).unwrap();
    let mut using = Using::new(&knack, user.able.clone(), seed as u32);
    using.stay(20.0);
    println!("{} m, {} s in all", person.height_m, using.seconds());
    let (w, h) = (460, 640);
    let mut sheet = vec![0u8; w * h * times.len() * 3];
    let mut now = Now::default();
    for (n, t) in times.iter().enumerate() {
        using.at(*t, &mut now);
        let spec = user.pose(&now);
        person.set_face(&user.face(&now));
        let skin = person.pose(&spec).unwrap();
        let mesh = person.mesh(&skin);
        let mut s = Scene {
            at: mesh.positions.clone(),
            tri: mesh
                .indices
                .chunks_exact(3)
                .map(|t| [t[0], t[1], t[2]])
                .collect(),
            col: mesh.colors.iter().map(|c| [c[0], c[1], c[2]]).collect(),
        };
        for b in &knack.solid {
            s.cuboid(*b, [0.35, 0.37, 0.40]);
        }
        if what == "bar" {
            s.rod(
                Vec3::new(0.0, 0.71, -0.20),
                Quat::IDENTITY,
                0.04,
                0.17,
                [0.30, 0.10, 0.06],
            );
            s.rod(
                Vec3::new(0.0, 0.0, -0.20),
                Quat::IDENTITY,
                0.71,
                0.025,
                [0.30, 0.30, 0.30],
            );
            s.rod(
                Vec3::new(-0.2, 0.30, 0.02),
                Quat::from_rotation_z(-1.5708),
                0.4,
                0.01,
                [0.30, 0.30, 0.30],
            );
        }
        for (i, l) in user.items(&now).iter().enumerate().filter(|l| !l.1.hidden) {
            match knack.items[i].name.as_str() {
                "cigarette" => s.rod(
                    l.at + l.turn * Vec3::new(0.0, 0.0, -0.04),
                    l.turn * Quat::from_rotation_x(1.5708),
                    0.084,
                    0.004,
                    [0.9, 0.9, 0.85],
                ),
                "lighter" => s.rod(l.at, l.turn, 0.07, 0.012, [0.7, 0.1, 0.05]),
                _ => s.rod(l.at, l.turn, 0.135, 0.034, [0.75, 0.55, 0.15]),
            }
        }
        let look = zoom.map_or(Vec3::new(0.0, 0.9, 0.15), |y| Vec3::new(0.0, y, 0.2));
        let (sin, cos) = way.to_radians().sin_cos();
        let far = if zoom.is_some() { 1.7 } else { 4.0 };
        let view = View {
            eye: look + Vec3::new(sin * far, 0.12 * far, cos * far),
            target: look,
            fov_y: 0.52,
        };
        let mut rgb = vec![0u8; w * h * 3];
        render(
            &mut rgb,
            w,
            h,
            &view,
            &Actor {
                positions: &s.at,
                triangles: &s.tri,
                colors: &s.col,
            },
            &[],
        );
        for y in 0..h {
            let row = w * times.len() * 3;
            sheet[y * row + n * w * 3..][..w * 3].copy_from_slice(&rgb[y * w * 3..][..w * 3]);
        }
    }
    let mut out = format!("P6\n{} {h}\n255\n", w * times.len()).into_bytes();
    out.extend(sheet);
    std::fs::write(arg(1, "/tmp/using.ppm"), out).unwrap();
}
