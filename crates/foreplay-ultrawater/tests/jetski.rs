//! Parity of the jet ski / floater systems with node (worker uw2-jetski).
//! Fixtures: `ULTRA_WATER_SRC=<abs> node tools/rec/jetski.mjs tests/fixtures/uw2-jetski`.
use foreplay_ultrawater::scene::floater_meshes::{get_floater_template, FLOATER_KINDS};
use std::collections::HashMap;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/uw2-jetski/");

fn manifest() -> HashMap<String, String> {
    std::fs::read_to_string(format!("{DIR}manifest.txt"))
        .unwrap()
        .lines()
        .filter_map(|l| l.split_once(" = ").map(|(k, v)| (k.to_string(), v.to_string())))
        .collect()
}
fn f32s(name: &str) -> Vec<f32> {
    bytemuck::pod_collect_to_vec(&std::fs::read(format!("{DIR}{name}")).unwrap())
}
fn f64s(name: &str) -> Vec<f64> {
    bytemuck::pod_collect_to_vec(&std::fs::read(format!("{DIR}{name}")).unwrap())
}
fn nums(s: &str) -> Vec<f64> {
    s.split_whitespace().map(|v| v.parse().unwrap()).collect()
}
fn fnv(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

#[test]
fn srgb_decode_matches_v8() {
    let want = f64s("srgb.f64");
    for (i, w) in want.iter().enumerate() {
        let got = foreplay_ultrawater::scene::js_math::srgb_to_lin(i as f64 / 255.0);
        // V8's pow differs from glibc / fdlibm in the last f64 bit for a few
        // inputs; every consumer stores f32, which must match exactly.
        assert!((got - w).abs() <= 2.0 * f64::EPSILON * w, "srgb {i}: {got} vs {w}");
        assert_eq!((got as f32).to_bits(), (*w as f32).to_bits(), "srgb {i} as f32");
    }
}

#[test]
fn floater_meshes_bit_identical() {
    let m = manifest();
    for kind in FLOATER_KINDS {
        let t = get_floater_template(kind);
        let k = kind.name();
        for (attr, data) in [("positions", &t.mesh.positions), ("normals", &t.mesh.normals), ("colors", &t.mesh.colors)] {
            let key = format!("mesh.{k}.{attr}");
            assert_eq!(data.len().to_string(), m[&format!("{key}.len")], "{key} length");
            let stride: usize = m[&format!("{key}.stride")].parse().unwrap();
            let want = f32s(&format!("{key}.f32"));
            let mut bad = 0;
            for (s, w) in want.iter().enumerate() {
                let g = data[s * stride];
                if g.to_bits() != w.to_bits() {
                    if bad < 5 { eprintln!("{key}[{}] = {g} vs {w}", s * stride); }
                    bad += 1;
                }
            }
            assert_eq!(bad, 0, "{key}: {bad} strided samples differ");
            assert_eq!(fnv(bytemuck::cast_slice(data)), m[&format!("{key}.fnv")], "{key} hash");
        }
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs().max(1.0);
        assert!(close(t.volume, m[&format!("mesh.{k}.volume")].parse().unwrap()), "{k} volume {}", t.volume);
        assert_eq!(t.density.to_string(), m[&format!("mesh.{k}.density")]);
        assert_eq!(t.size.to_vec(), nums(&m[&format!("mesh.{k}.size")]), "{k} size");
        assert_eq!(t.center.to_vec(), nums(&m[&format!("mesh.{k}.center")]), "{k} center");
        assert_eq!(t.samples.concat(), nums(&m[&format!("mesh.{k}.samples")]), "{k} samples");
        assert_eq!(t.cell_height, m[&format!("mesh.{k}.cellHeight")].parse::<f64>().unwrap());
    }
    let j = get_floater_template(foreplay_ultrawater::scene::floater_meshes::FloaterKind::JetSki);
    assert_eq!(j.mesh.rider_vertex.to_string(), m["mesh.jetski.riderVertex"]);
    assert_eq!(j.mesh.helmet_vertex.to_string(), m["mesh.jetski.helmetVertex"]);
}


use foreplay_ultrawater::scene::floater_meshes::FloaterKind;
use foreplay_ultrawater::scene::floaters::{Floaters, QueryResult};
use foreplay_ultrawater::scene::island_height::island_height;
use foreplay_ultrawater::scene::js_math::{cos, sin};
use foreplay_ultrawater::scene::navigation::{NavEvent, NavKey, Navigation, PilotSlot};
use foreplay_ultrawater::scene::routes::{self, JetPilot, OrbitControls, PilotKey, WaterlineState};

/// The scripted water of `tools/rec/jetski.mjs` (`wave(x, z, t)`).
fn wave(x: f64, z: f64, t: f64) -> [f64; 3] {
    [
        0.35 * sin(0.21 * x + 1.3 * t) + 0.2 * cos(0.17 * z - 0.9 * t),
        0.08 * sin(0.13 * z + 0.7 * t),
        0.06 * cos(0.11 * x - 0.5 * t),
    ]
}

struct Staged {
    pts: Vec<f32>,
    count: usize,
    tag: i64,
    time: f64,
}

struct Check {
    name: String,
    max: f64,
    n: usize,
}
impl Check {
    fn new(name: &str) -> Self {
        Self { name: name.into(), max: 0.0, n: 0 }
    }
    fn eq(&mut self, i: usize, got: f64, want: f32) {
        let want = want as f64;
        if want.is_nan() {
            assert!(got.is_nan(), "{}[{i}] = {got}, want NaN", self.name);
            return;
        }
        let d = (got as f32 as f64 - want).abs();
        assert!(d <= 1e-4 + 1e-6 * want.abs(), "{}[{i}] = {got} vs upstream {want}", self.name);
        self.max = self.max.max(d);
        self.n += 1;
    }
}
impl Drop for Check {
    fn drop(&mut self) {
        eprintln!("{}: {} values, max |diff| {:e}", self.name, self.n, self.max);
    }
}

fn run(name: &str, frames: usize, setup: impl FnOnce(&mut Floaters), mut script: impl FnMut(usize, &mut Floaters), dt_of: impl Fn(usize) -> f64) {
    let rows = f32s(&format!("run.{name}.f32"));
    let poses = std::fs::read(format!("{DIR}run.{name}.poses.f32")).ok().map(|b| bytemuck::pod_collect_to_vec::<u8, f32>(&b));
    let mut floaters = Floaters::new(Box::new(island_height));
    floaters.clear(None);
    setup(&mut floaters);
    let mut result = vec![0f32; 2048];
    let (mut count, mut tag, mut time) = (0usize, -1i64, 0.0);
    let mut staged: Option<Staged> = None;
    let mut elapsed = 0.0;
    let mut check = Check::new(&format!("run.{name}"));
    let mut pcheck = Check::new(&format!("run.{name}.poses"));
    let (mut r, mut q) = (0, 0);
    for f in 0..frames {
        let dt = dt_of(f);
        elapsed += dt;
        script(f, &mut floaters);
        if let Some(s) = &staged {
            for k in 0..s.count {
                let [h, dx, dz] = wave(s.pts[2 * k] as f64, s.pts[2 * k + 1] as f64, s.time);
                result[4 * k..4 * k + 4].copy_from_slice(&[h as f32, dx as f32, dz as f32, 1.0]);
            }
            count = s.count;
            tag = s.tag;
            time = s.time;
        }
        floaters.ingest(QueryResult { result: &result, count, tag, time }, 1);
        floaters.step(dt);
        let pts = floaters.collect_points(&[[0.0, 9.0, 0.0]]).to_vec();
        staged = Some(Staged { count: floaters.count, pts, tag: floaters.layout, time: elapsed });
        if f % 2 == 1 {
            continue;
        }
        for b in &floaters.bodies {
            for v in b.pos.iter().chain(&b.quat).chain(&b.vel).chain(&b.ang_vel) {
                check.eq(r, *v, rows[r]);
                r += 1;
            }
        }
        if let Some(body) = floaters.pilot_body() {
            let p = body.pilot.as_deref().unwrap();
            for v in [p.speed, p.yaw, p.pitch, p.roll, p.heave, p.vy, p.contact, p.water_speed, p.throttle, p.angle] {
                check.eq(r, v, rows[r]);
                r += 1;
            }
            let poses = poses.as_ref().unwrap();
            for track in ["Jet ski chase", "Surf run"] {
                for aspect in [16.0 / 9.0, 0.5] {
                    let pose = routes::track_pose(track, elapsed, Some((p, body)), aspect).unwrap();
                    for v in pose.eye.iter().chain(&pose.target) {
                        pcheck.eq(q, *v, poses[q]);
                        q += 1;
                    }
                }
                let b = routes::track_bounds(track, Some(p), 0.6).unwrap_or([f64::NAN; 4]);
                for v in b {
                    pcheck.eq(q, v, poses[q]);
                    q += 1;
                }
            }
        }
        if f == frames - 2 {
            let want = &manifest()[&format!("run.{name}.impacts")];
            let want: Vec<Vec<f64>> = want.split(" ; ").filter(|s| !s.is_empty()).map(nums).collect();
            assert_eq!(want.len(), floaters.impacts.len(), "{name} impacts");
            for (e, w) in floaters.impacts.iter().zip(&want) {
                for (g, w) in [e.x, e.z, e.t, e.amp, e.size].iter().zip(w) {
                    assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0), "{name} impact {g} vs {w}");
                }
            }
        }
    }
    assert_eq!(r, rows.len(), "{name}: row count");
}

#[test]
fn jet_pilot_chase_matches_node() {
    run("chase", 1200, |fl| {
        JetPilot::spawn(fl, false);
    }, |_, _| {}, |_| 1.0 / 60.0);
}

#[test]
fn jet_pilot_manual_surf_matches_node() {
    run("surf", 900, |fl| {
        JetPilot::spawn(fl, true);
        routes::cove_props(fl);
    }, |f, fl| {
        let ev = match f {
            60 => Some((PilotKey::W, true)),
            120 => Some((PilotKey::A, true)),
            200 => Some((PilotKey::A, false)),
            260 => Some((PilotKey::D, true)),
            330 => Some((PilotKey::D, false)),
            400 => Some((PilotKey::S, true)),
            500 => Some((PilotKey::S, false)),
            520 => Some((PilotKey::A, true)),
            700 => Some((PilotKey::A, false)),
            720 => Some((PilotKey::W, false)),
            _ => None,
        };
        if let Some((k, down)) = ev {
            fl.pilot_mut().unwrap().steer(k, down);
        }
    }, |f| if f % 7 == 0 { 1.0 / 30.0 } else { 1.0 / 60.0 });
}

#[test]
fn floaters_flotsam_matches_node() {
    run("flotsam", 600, |fl| fl.spawn([0.0, 9.0, 300.0], [1.0, -0.2, 0.3]), |_, _| {}, |_| 1.0 / 60.0);
}

#[test]
fn tracks_waterline_and_surf_eye_match_node() {
    let want = f64s("tracks.f64");
    let mut k = 0;
    for name in ["Falls sweep", "Beach walk", "Pier dive"] {
        let mut t = 0.0;
        while t < 80.0 {
            let p = routes::track_pose(name, t, None, 16.0 / 9.0).unwrap();
            for v in p.eye.iter().chain(&p.target) {
                assert!((v - want[k]).abs() <= 1e-12 * want[k].abs().max(1.0), "{name} t={t}: {v} vs {}", want[k]);
                k += 1;
            }
            t += 0.37;
        }
        let b = routes::track_bounds(name, None, 16.0 / 9.0).unwrap_or([f64::NAN; 4]);
        for v in b {
            assert!(v == want[k] || (v.is_nan() && want[k].is_nan()), "{name} bounds");
            k += 1;
        }
    }
    assert_eq!(k, want.len());
    let wl = f64s("waterline.f64");
    let mut s = WaterlineState::default();
    for i in 0..400 {
        let delta = 0.9 * sin(i as f64 * 0.05) - 0.1;
        s = routes::waterline_state(s, delta, 1.0 / 60.0);
        assert_eq!(s.submerged as i32 as f64, wl[2 * i]);
        assert!((s.droplets - wl[2 * i + 1]).abs() < 1e-12);
    }
    let eye = routes::surf_rock_eye(foreplay_ultrawater::scene::island_height::hero_rock());
    let want = nums(&manifest()["surfRockEye"]);
    for i in 0..3 {
        assert!((eye[i] - want[i]).abs() < 1e-9, "surf rock eye {eye:?} vs {want:?}");
    }
}

#[test]
fn navigation_matches_node() {
    let rows = f64s("nav.f64");
    let mut fl = Floaters::new(Box::new(island_height));
    JetPilot::spawn(&mut fl, false);
    let mut controls = OrbitControls { target: [1.0, 2.0, 3.0], desired_target: [1.0, 2.0, 3.0], yaw: 0.7, pitch: 0.4, distance: 20.0, ..Default::default() };
    let mut nav = Navigation::new();
    let mut tracking = true;
    let mut log: Vec<NavEvent> = vec![];
    enum Op { Down(NavKey, bool), Up(NavKey), Step(f64), Track(bool) }
    use NavKey::*;
    use Op::*;
    let script = [
        Down(W, false), Down(A, false), Step(1.0 / 60.0), Up(W), Step(1.0 / 60.0),
        Up(A), Track(false), Down(D, true), Step(1.0 / 60.0), Step(1.0 / 30.0), Down(W, true),
        Step(1.0 / 60.0), Up(D), Step(0.1), Up(W), Step(1.0 / 60.0), Step(0.5), Track(true),
        Down(S, false), Step(1.0 / 60.0), Up(S), Step(1.0 / 60.0),
    ];
    let mut k = 0;
    for op in script {
        let mut slot = PilotSlot { pilot: fl.pilot_mut(), tracking };
        match op {
            Down(key, shift) => nav.key_down(Some(key), shift, false, &mut slot, &mut log),
            Up(key) => nav.key_up(Some(key), false, &mut slot, &mut log),
            Step(dt) => nav.step(dt, &mut controls, false, &mut slot, &mut log),
            Track(t) => tracking = t,
        }
        let p = fl.pilot_mut().unwrap();
        let got = [
            (p.keys & PilotKey::W as u8 != 0) as i32 as f64, (p.keys & PilotKey::A as u8 != 0) as i32 as f64,
            (p.keys & PilotKey::S as u8 != 0) as i32 as f64, (p.keys & PilotKey::D as u8 != 0) as i32 as f64,
            p.manual as i32 as f64, controls.target[0], controls.target[1], controls.target[2],
            controls.desired_target[0], controls.desired_target[1], controls.desired_target[2], log.len() as f64,
        ];
        for g in got {
            assert!((g - rows[k]).abs() <= 1e-12 * rows[k].abs().max(1.0), "nav row {}: {g} vs {}", k / 12, rows[k]);
            k += 1;
        }
    }
    let names: Vec<&str> = log.iter().map(|e| if *e == NavEvent::FreeCamera { "free" } else { "stop" }).collect();
    assert_eq!(names.join(" "), manifest()["nav.log"]);
    let _ = FloaterKind::Crate;
}
