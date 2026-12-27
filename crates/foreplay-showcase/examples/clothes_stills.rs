//! The island's people in their real clothes, side by side: standing, walking, running and
//! sitting. Drawn on the CPU, to see that the clothes follow and nothing pokes through.
//!
//!   cargo run --release -p foreplay-showcase --example clothes_stills -- OUT.ppm walk Mateo,Selene [SECONDS] [DEGREES] [WIDTH] [dark]
//!
//! `dash` instead of `walk` moves them as the game does: standing, then off at 7 m/s (`dash4.2`
//! for another speed). It says how much skin comes out of the clothes on the way.
//!
//! The first time somebody's clothes are hung it takes some ten seconds.
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_showcase::mesh::mat;
use foreplay_people::{Motion, PoseSpec};
use foreplay_showcase::play::people::{GamePerson, PLAYER, TOWN};
use foreplay_showcase::play::{cloth, wardrobe, DynDraw};
use foreplay_showcase::play::hero::Hero;
use foreplay_gameplay::{AnimState, AvatarMode, Surface, WaterSample, WorldQuery};

#[path = "../../foreplay-motion/examples/common/stage.rs"]
mod stage;
#[path = "common/photo.rs"]
#[allow(dead_code)]
mod photo;
#[path = "common/set.rs"]
#[allow(dead_code)]
mod set;
use stage::{render_with, Actor, Matter, View};

fn add(draws: &[DynDraw], place: Mat4, at: &mut Vec<[f32; 3]>, tri: &mut Vec<[u32; 3]>, col: &mut Vec<[f32; 3]>, worn: &mut Vec<Option<(usize, Vec2, f32)>>) {
    for d in draws {
        let first = at.len() as u32;
        for v in &d.mesh.vertices {
            at.push((place * d.model).transform_point3(v.pos.into()).to_array());
            col.push(if v.mat == mat::CLOTH { [v.color[0], v.color[1], v.color[2]] } else { set::colour(v).0.to_array() });
            worn.push((v.mat == mat::CLOTH).then_some((v.aux as usize, v.uv.into(), v.color[3])));
        }
        tri.extend(d.mesh.indices.chunks_exact(3).map(|t| [t[0] + first, t[1] + first, t[2] + first]));
    }
}

/// Flat ground.
struct Flat;
impl WorldQuery for Flat {
    fn height(&self, _: f32, _: f32) -> f32 {
        0.0
    }
    fn blocked(&self, _: Vec3, _: f32) -> bool {
        false
    }
    fn push_out(&self, _: Vec3, _: f32) -> bevy_math::Vec2 {
        bevy_math::Vec2::ZERO
    }
    fn surface(&self, _: f32, _: f32) -> Surface {
        Surface::Cobble
    }
    fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
        None
    }
}

/// Half a second still, then off at `speed` until `long`; the last picture, back at the start.
fn dash(one: GamePerson, moves: std::sync::Arc<foreplay_motion::database::Database>, speed: f32, long: f32) -> Vec<DynDraw> {
    let under = one.attire().map(|a| a.well_under(&one.person).unwrap()).unwrap_or_default();
    let mut h = Hero::of_person(one, moves).unwrap();
    let (mut z, mut v) = (0.0f32, 0.0f32);
    let mut last = Vec::new();
    let (mut most, mut all, mut spent, n) = ((0, 0.0f32, 0.0f32), 0, 0.0, (long * 60.0) as usize);
    for i in 0..=n {
        let t = i as f32 / 60.0;
        v = if t < 0.5 { 0.0 } else { (v + 14.0 / 60.0).min(speed) };
        z += v / 60.0;
        let a = AnimState { mode: AvatarMode::Walk, pos: Vec3::Z * z, velocity: Vec3::Z * v, speed: v, grounded: true, action: -1.0, ..Default::default() };
        let from = std::time::Instant::now();
        last = h.pose(&a, &Flat, t);
        spent += from.elapsed().as_secs_f32();
        let (count, far) = h.person.as_ref().unwrap().body.attire().unwrap().bare(&under);
        all += count;
        if count > most.0 {
            most = (count, far, t);
        }
    }
    let share = 100.0 / under.len().max(1) as f32;
    println!("  bare skin: {:.2} % on the way, at most {:.1} % ({:.0} mm out) at {:.2} s; {:.2} ms a frame", all as f32 * share / (n + 1) as f32, most.0 as f32 * share, most.1 * 1000.0, most.2, spent / (n + 1) as f32 * 1000.0);
    let back = Mat4::from_translation(Vec3::Z * -z);
    last.iter_mut().for_each(|d| d.model = back * d.model);
    last
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, or: &str| args.get(i).cloned().unwrap_or(or.into());
    let how = arg(2, "walk");
    let names: Vec<String> = match arg(3, "all").as_str() {
        "all" => [PLAYER].iter().chain(&TOWN).map(|n| (*n).into()).collect(),
        some => some.split(',').map(Into::into).collect(),
    };
    let long: f32 = arg(4, "1.5").parse().unwrap();
    let way: f32 = arg(5, "20").parse().unwrap();
    let w: usize = arg(6, "1600").parse().unwrap();
    if arg(7, "") == "dark" {
        wardrobe::choose(foreplay_showcase::settings::Clothes::Dark);
    }
    let (mut at, mut tri, mut col, mut worn) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let moves = std::sync::Arc::new(foreplay_motion::own::database(&foreplay_motion::own::Style::confident()));
    let wide = 0.95;
    let mid = (names.len() - 1) as f32 * 0.5;
    for (k, name) in names.iter().enumerate() {
        let mut one = GamePerson::named_in(name, 6_000, |o| wardrobe::painted(name, o)).expect("in the cast");
        let from = std::time::Instant::now();
        if how != "painted" {
            one.change_into(wardrobe::clothes(name, name, &one.fitting(), &|| true).expect("clothes"));
        }
        println!("{name}: dressed in {:.1?}", from.elapsed());
        if let Some(speed) = how.strip_prefix("dash") {
            let last = dash(one, moves.clone(), speed.parse().unwrap_or(7.0), long);
            let place = Mat4::from_translation(Vec3::X * (k as f32 - mid) * wide) * Mat4::from_rotation_y(way.to_radians());
            add(&last, place, &mut at, &mut tri, &mut col, &mut worn);
            continue;
        }
        let skull = (0..one.person.anatomy.bones().len()).find(|i| one.person.anatomy.bone_name(*i) == Some("skull")).unwrap();
        let mut last = Vec::new();
        let mut spent = 0.0;
        let steps = (long * 60.0) as usize;
        for i in 0..=steps {
            let t = i as f32 / 60.0;
            let a = &one.person.anatomy;
            let mut pose: PoseSpec = match how.as_str() {
                "walk" => Motion::Walk.pose(a, t),
                "run" => Motion::Run.pose(a, t),
                _ => Motion::Idle.pose(a, t),
            };
            if how == "sit" {
                let s = (t / 0.8).min(1.0);
                pose.rotate_sym("femur", [1.0, 0.0, 0.0], -83.0 * s);
                pose.rotate_sym("tibia", [1.0, 0.0, 0.0], 83.0 * s);
            }
            let mats = one.person.bone_matrices(&pose).unwrap();
            let m = &mats[skull];
            let turn = Mat4::from_cols_array_2d(&[m[0], m[1], m[2], [0.0, 0.0, 0.0, 1.0]]).transpose();
            let h = a.bones()[skull].head;
            let laid = one.lay(&pose, turn.transform_point3(Vec3::new(h[0], h[1], h[2])), Quat::from_mat4(&turn)).unwrap();
            let from = std::time::Instant::now();
            last = one.wears(laid, t, Mat4::IDENTITY);
            spent += from.elapsed().as_secs_f32();
        }
        println!("  {:.2} ms a picture, {} points", spent / (steps + 1) as f32 * 1000.0, last.iter().map(|d| d.mesh.vertices.len()).sum::<usize>());
        let place = Mat4::from_translation(Vec3::X * (k as f32 - mid) * wide) * Mat4::from_rotation_y(way.to_radians());
        add(&last, place, &mut at, &mut tri, &mut col, &mut worn);
    }
    let across = names.len() as f32 * wide;
    let h = (w as f32 * 2.05 / across) as usize;
    let far = 14.0;
    // CLOSE=height,metres: only so much, that far up
    let close: Vec<f32> = std::env::var("CLOSE").map(|c| c.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
    let (mid, half, h) = if let [y, tall] = close[..] { (y, tall * 0.5, (w as f32 * tall / across) as usize) } else { (0.92, 1.03, h) };
    let view = View { eye: Vec3::new(0.0, 1.5, far), target: Vec3::Y * mid, fov_y: 2.0 * (half / far).atan() };
    let mut rgb = vec![0u8; w * h * 3];
    // cloth as the game's shader has it
    let ask = |of: usize, b: [f32; 3], n: Vec3, px: f32| {
        let t = tri[of].map(|i| i as usize);
        let (Some(p), Some(q), Some(r)) = (worn[t[0]], worn[t[1]], worn[t[2]]) else { return None };
        let uv = p.1 * b[0] + q.1 * b[1] + r.1 * b[2];
        let dye = (0..3).map(|k| Vec3::from(col[t[k]]) * b[k]).sum::<Vec3>();
        let l = cloth::look(p.0, uv, px, cloth::printed(p.2, uv, px, dye));
        // which way the threads run in the room
        let (a, c) = (Vec3::from(at[t[1]]) - Vec3::from(at[t[0]]), Vec3::from(at[t[2]]) - Vec3::from(at[t[0]]));
        let (d, e) = (q.1 - p.1, r.1 - p.1);
        let det = d.perp_dot(e);
        let lies = |v: Vec3| (v - n * v.dot(n)).normalize_or_zero();
        let normal = if det.abs() < 1e-12 { n } else { (n - lies((a * e.y - c * d.y) / det) * l.slope.x - lies((c * d.x - a * e.x) / det) * l.slope.y).normalize_or(n) };
        Some(Matter { albedo: l.albedo, normal, open: l.open.clamp(0.3, 1.1), shine: [0.02 + 0.30 * l.gloss, 8.0 + 40.0 * l.gloss], sheen: l.sheen })
    };
    render_with(&mut rgb, w, h, &view, &Actor { positions: &at, triangles: &tri, colors: &col }, &[], &ask);
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.extend(rgb);
    std::fs::write(arg(1, "/tmp/clothes.ppm"), out).unwrap();
}
