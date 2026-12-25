//! Two people dance, as stills in a row, drawn on the CPU: for whoever writes
//! a new figure.
//!
//!   cargo run --release -p foreplay-motion --example dance_study -- OUT.ppm waltz LEADER FOLLOWER T0,T1,.. [DEGREES] [ZOOM]
//!
//! The view stands still in the room but follows the couple; people are seeds.
use foreplay_motion::dance::{Dance, Floor, Style};
use foreplay_motion::duo::Together;
use foreplay_motion::{Quat, Vec3};
use foreplay_people::{Partner, Person};

#[path = "common/stage.rs"]
mod stage;
use stage::{Actor, View, render};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, or: &str| args.get(i).cloned().unwrap_or(or.into());
    let what = arg(2, "waltz");
    let style = Style::ALL.into_iter().find(|s| format!("{s:?}").eq_ignore_ascii_case(&what)).expect("no such dance");
    let people = [arg(3, "1"), arg(4, "2")].map(|n| Person::random(n.parse().unwrap()).unwrap());
    let times: Vec<f32> = arg(5, "8").split(',').filter_map(|t| t.parse().ok()).collect();
    let way: f32 = arg(6, "60").parse().unwrap_or(60.0);
    let zoom: f32 = arg(7, "1").parse().unwrap_or(1.0);
    let mut two = [0, 1].map(|k| Partner::new(&people[k]).unwrap());
    let mut dance = Dance::new(style, [two[0].build.clone(), two[1].build.clone()], Floor::room(9.0, 7.0), style.beat(), 7);
    println!("{} m and {} m, first step at {:.2} s", people[0].height_m, people[1].height_m, dance.first_step());
    let (w, h) = (400, 560);
    let mut sheet = vec![0u8; w * h * times.len() * 3];
    let mut now = Together::default();
    for (n, t) in times.iter().enumerate() {
        dance.at(*t, &mut now);
        let (mut at, mut tri, mut col) = (vec![], vec![], vec![]);
        for k in 0..2 {
            let skin = people[k].pose(&two[k].pose(&now, k)).unwrap();
            let mesh = people[k].mesh(&skin);
            let first = at.len() as u32;
            at.extend(mesh.positions.iter().copied());
            tri.extend(mesh.indices.chunks_exact(3).map(|t| [t[0] + first, t[1] + first, t[2] + first]));
            col.extend(mesh.colors.iter().map(|c| [c[0], c[1], c[2]]));
        }
        let mid = (0.5 * (now.bodies[0].pos[0] + now.bodies[1].pos[0])).with_y(0.90);
        let eye = mid + Quat::from_rotation_y(way.to_radians()) * Vec3::new(0.0, 0.45, 4.6);
        let mut one = vec![0u8; w * h * 3];
        render(&mut one, w, h, &View { eye, target: mid, fov_y: 0.46 / zoom }, &Actor { positions: &at, triangles: &tri, colors: &col }, &[]);
        for y in 0..h {
            let row = (y * w * times.len() + n * w) * 3;
            sheet[row..row + w * 3].copy_from_slice(&one[y * w * 3..(y + 1) * w * 3]);
        }
    }
    let mut out = format!("P6\n{} {h}\n255\n", w * times.len()).into_bytes();
    out.extend(sheet);
    std::fs::write(arg(1, "/tmp/dance.ppm"), out).unwrap();
}
