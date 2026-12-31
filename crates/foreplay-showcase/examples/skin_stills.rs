//! Living skin as the game draws it: close stills of people on the island.
//!
//! `cargo run --release -p foreplay-showcase --example skin_stills -- OUT_DIR JOB...`
//!
//! A JOB is `NAME:key=value,...`:
//! * who: `who=NAME` from the cast (the player if left out)
//! * pose: `elbow`, `knee`, `hip`, `bow`, `turn`, `twist`, `wrist`, `raise`, `fore` in degrees
//! * state: `run=MIN` at `speed=M/S`, `rest=MIN`, `cold=MIN` at `air=C`
//! * face: `age=YEARS`, `smile`, `frown`, `brows` 0..1, `lines=0` without wrinkles
//! * camera: `at=BONE`, `yaw`, `pitch`, `tall=METRES`, `up`, `side`, `size=W`, `ratio`, `sun=DEGREES` round the person
//! * `old=1` draws plain fabric, as before living skin
//! * injuries: `hurt=BlackEye/2+BrokenWrist/3/treated`, each a `Wound` and how many days ago; on the left
//! * a dial per reaction: `slide`, `wrinkles`, `flush`, `sweat`, `veins`, `goose`

use bevy_math::{Mat3, Mat4, Quat, Vec3};
use foreplay_eris::living::life::{DAY, Time};
use foreplay_eris::living::wounds::{Care, Injury, Wound};
use foreplay_people::basis::Basis;
use foreplay_people::{FaceMuscles, Legs, Motion, Outfit, PoseSpec, Region, Side, Sleeves};
use foreplay_persona::scalp_hair::scalp_weight;
use foreplay_showcase::layout::Layout;
use foreplay_showcase::mesh::{mat, Content, Mesh, Vertex};
use foreplay_showcase::play::marks;
use foreplay_showcase::play::people::{GamePerson, HAIR, PLAYER};
use foreplay_showcase::play::skin::GameSkin;
use foreplay_showcase::play::{DynDraw, PlayFrame};
use foreplay_showcase::render::{Env, Renderer, View};
use foreplay_showcase::scene::Scene;
use foreplay_skin::{Drive, Surroundings};
use std::sync::Arc;

const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let out = std::path::Path::new(&a[0]);
    std::fs::create_dir_all(out).expect("out dir");
    let layout = Layout::new();
    let at = foreplay_showcase::play::game::spawn_point(&layout, "plaza").expect("plaza").0;
    let scene = Scene { atlas: foreplay_showcase::vegetation::foliage_atlas(), layout, content: Content::default(), roads: Mesh::new(), inland_water: Mesh::new() };
    let mut r = Renderer::new(&scene).expect("renderer");
    for job in &a[1..] {
        let (name, keys) = job.split_once(':').expect("NAME:key=value");
        let keys: Vec<_> = keys.split(',').filter_map(|kv| kv.split_once('=')).collect();
        still(&mut r, out, name, &keys, at);
    }
}

fn still(r: &mut Renderer, out: &std::path::Path, name: &str, keys: &[(&str, &str)], ground: Vec3) {
    let text = |k: &str| keys.iter().find(|p| p.0 == k).map(|p| p.1);
    let num = |k: &str, or: f32| text(k).map_or(or, |v| v.parse().expect("number"));
    let name_of = text("who").unwrap_or(PLAYER);
    let dress = |o: &mut Outfit| (o.sleeves, o.legs, o.barefoot) = (Sleeves::Short, Legs::Shorts, true);
    let mut who = match text("age") {
        Some(_) => GamePerson::named_at(name_of, num("age", 30.0), HAIR, dress),
        None => GamePerson::named_in(name_of, HAIR, dress),
    }
    .expect("someone in the cast");
    if num("lines", 1.0) > 0.0 {
        who.wrinkle(1);
    }
    let both = |k: &str| [num(k, 0.0); 2];
    who.live(&FaceMuscles { zygomaticus_major: both("smile"), cheek_raiser: both("smile"), corrugator: both("frown"), frontalis_inner: both("brows"), frontalis_outer: both("brows"), ..FaceMuscles::default() }, 0.0);
    let hurt = text("hurt").unwrap_or_default().split('+').filter(|h| !h.is_empty()).flat_map(|h| {
        let mut parts = h.split('/');
        let name = parts.next().unwrap();
        let what = *Wound::ALL.iter().find(|w| format!("{w:?}") == name).expect("a wound");
        let mut i = Injury::new(what, true, 0, 0);
        let days: f32 = parts.next().map_or(1.0, |d| d.parse().expect("days"));
        if parts.next() == Some("treated") {
            i.care = Care::Treated;
        }
        marks::seen(&i, (days * DAY as f32) as Time)
    });
    who.marked(&hurt.collect::<Vec<_>>());
    who.waits_for_wounds();
    let mut skin = GameSkin::new(&who.person);
    skin.in_step = true;
    let c = &mut skin.controls;
    for (k, v) in [("slide", &mut c.slide), ("wrinkles", &mut c.wrinkles), ("flush", &mut c.flush), ("sweat", &mut c.sweat), ("veins", &mut c.veins), ("goose", &mut c.goosebumps)] {
        *v = num(k, *v);
    }
    let person = &who.person;
    let mut pose = Motion::Idle.pose(&person.anatomy, 0.0);
    bend(&mut pose, &|k| num(k, 0.0));
    let mats = person.bone_matrices(&pose).expect("pose");
    let mut body = person.skin(&mats);
    let (warm, chill) = (Surroundings::at(num("air", 27.0)), Surroundings::at(num("air", 5.0)));
    for (minutes, drive, around) in [(2.0, Drive::REST, warm), (num("run", 0.0), Drive::run(num("speed", 3.3)), warm), (num("rest", 0.0), Drive::REST, warm), (num("cold", 0.0), Drive::REST, chill)] {
        (skin.drive, skin.around) = (drive, around);
        skin.live(&body, 60.0 * minutes);
    }
    for _ in 0..8 {
        skin.live(&body, 0.0);
    }
    skin.lay(&mut body, 0.0);
    let bone = |n: &str| (0..person.anatomy.bones().len()).find(|&i| person.anatomy.bone_name(i) == Some(n)).expect("bone name");
    let place = |i: usize| {
        let (m, h) = (&mats[i], person.anatomy.bones()[i].head);
        Vec3::from([0, 1, 2].map(|k| m[k][0] * h[0] + m[k][1] * h[1] + m[k][2] * h[2] + m[k][3]))
    };
    let skull = bone("skull");
    let m = &mats[skull];
    let turn = Quat::from_mat3(&Mat3::from_cols_array_2d(&[0, 1, 2].map(|c| [0, 1, 2].map(|r| m[r][c]))));
    let target = place(bone(text("at").unwrap_or("skull")));
    let skull = place(skull);
    // The person turns under a sun that stands still.
    let env = Env::default();
    let sun = env.sun_dir.x.atan2(env.sun_dir.z) - num("sun", 40.0).to_radians();
    let model = Mat4::from_rotation_translation(Quat::from_rotation_y(sun), ground);
    let veins = Some(skin.veins.clone());
    let bpm = skin.vitals().heart_bpm;
    who.skin = Some(skin);
    let quickest = |f: &dyn Fn()| (0..10).map(|_| {
        let t0 = std::time::Instant::now();
        f();
        t0.elapsed().as_secs_f32() * 1000.0
    }).fold(f32::MAX, f32::min);
    let ms = quickest(&|| drop(who.draws(&body, skull, turn, model)));
    let mesh_ms = quickest(&|| drop(who.person.mesh(&body)));
    let mut draws = who.draws(&body, skull, turn, model).to_vec();
    if num("old", 0.0) > 0.0 {
        let mut m = who.person.mesh(&body);
        let p = &who.person;
        for (c, &v) in m.colors.iter_mut().zip(&m.source).filter(|(_, v)| p.regions()[**v as usize] == Region::Hair) {
            let w = 0.85 * scalp_weight(Vec3::from(Basis::builtin().base[v as usize]) * 100.0);
            *c = [0, 1, 2].map(|k| p.skin_albedo()[k] * (1.0 - w) + p.outfit.hair_color[k] * w);
        }
        let vertices = (0..m.positions.len()).map(|i| Vertex { pos: m.positions[i], normal: m.normals[i], uv: m.uvs[i], color: [m.colors[i][0], m.colors[i][1], m.colors[i][2], 1.0], mat: mat::FABRIC, aux: 0.0, wind: 0.0, ao: 1.0 }).collect();
        draws[0] = DynDraw { skin: None, mesh: Arc::new(Mesh { vertices, indices: m.indices }), model };
    }
    let (yaw, pitch) = (num("yaw", 0.0).to_radians(), num("pitch", 5.0).to_radians());
    let dir = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos());
    let target = target + Vec3::Y * num("up", 0.0) + Vec3::Y.cross(dir).normalize() * num("side", 0.0);
    let tall = num("tall", 0.4);
    let far = (tall * 3.0).max(0.45);
    let (eye, target) = (model.transform_point3(target + dir * far), model.transform_point3(target));
    let width = num("size", 900.0) as u32;
    let height = (width as f32 * num("ratio", 1.0)) as u32;
    let view = View { name: name.into(), eye, target, fov_deg: 2.0 * (0.5 * tall / far).atan().to_degrees(), time: 15.5, shadow_center: target, shadow_radius: num("shade", 1.2), exposure: num("exposure", 0.62) };
    let frame = PlayFrame { view, draws, hud: Vec::new(), rects: Vec::new(), marks: Vec::new(), numbers: Default::default(), textured: Vec::new(), trample: Vec::new(), env, ground_stamps: Vec::new(), veins, wrinkles: who.wrinkles.iter().cloned().collect() };
    let _ = r.render_play_image(&frame, &mut [], width, height, 2.0);
    let t0 = std::time::Instant::now();
    r.render_play_image(&frame, &mut [], width, height, 2.0).save(out.join(format!("{name}.png"))).expect("write picture");
    println!("{name}.png pulse={bpm:.0} vertices={} draw_ms={ms:.1} (mesh {mesh_ms:.1}) picture_s={:.1}", frame.draws[0].mesh.vertices.len(), t0.elapsed().as_secs_f32());
}

/// Adds joint angles by name on top of a standing pose.
fn bend(p: &mut PoseSpec, num: &dyn Fn(&str) -> f32) {
    let s = Side::Left;
    for b in ["ulna", "radius"] {
        p.rotate_side(b, s, Y, -num("elbow"));
    }
    p.rotate_side("humerus", s, Z, num("raise"));
    p.rotate_side("humerus", s, X, -num("fore"));
    p.rotate_side("radius", s, X, num("twist"));
    p.rotate_side("carpal_proximal", s, Z, num("wrist"));
    p.rotate_side("femur", s, X, -num("hip"));
    p.rotate_side("tibia", s, X, num("knee"));
    for b in ["lumbar_5", "lumbar_4", "lumbar_3", "lumbar_2", "lumbar_1", "thoracic_12", "thoracic_10", "thoracic_8"] {
        p.rotate(b, X, num("bow") / 8.0);
        p.rotate(b, Y, num("turn") / 8.0);
    }
}
