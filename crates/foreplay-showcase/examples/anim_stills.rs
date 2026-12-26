//! Close-up animation captures of the imported characters on the real island
//! (development aid; needs the local SupraSurfer assets).
//!
//!   cargo run --release -p foreplay-showcase --example anim_stills -- OUT_DIR [filter]
//!
//! Shots (filter by substring):
//! - `feet_road_before` / `feet_road`: Andreas standing on the asphalt
//!   ribbon without / with the motion stack's foot planting;
//! - `feet_sand`, `feet_slope`: standing on beach sand, on a hillside;
//! - `idle_NN`: the hero's idle over 12 s (weight shift, glances, fidgets);
//! - `turn_NN`: turning in place (shuffle steps instead of sliding);
//! - `stop_NN`: walk -> run -> stop, 0.1 s apart around the stop;
//! - `npcs_idle`, `npc_talk_NN`: townsfolk stances, a talking townsperson.
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};
use foreplay_showcase::layout::RoadKind;
use foreplay_showcase::play::hero::anim::Gait;
use foreplay_showcase::play::hero::build::Preset;
use foreplay_showcase::play::hero::ground::{island_roads, FootGround};
use foreplay_showcase::play::hero::idle::{IdleStyle, Stance};
use foreplay_showcase::play::hero::Hero;
use foreplay_showcase::play::models;
use foreplay_showcase::play::world::IslandWorld;
use foreplay_showcase::play::{PlayFrame, TexturedDraw};
use foreplay_showcase::render::{Renderer, View};
use foreplay_showcase::scene::Scene;

struct Frame {
    name: String,
    tex: Vec<TexturedDraw>,
    focus: Vec3,
    eye: Vec3,
    fov: f32,
}

/// Simulated character: speed / turn rate as functions of time.
struct Drive<'a> {
    speed: &'a dyn Fn(f32) -> f32,
    turn: &'a dyn Fn(f32) -> f32,
}

/// Run `hero` at 60 fps from `start` (yaw `yaw0`) and call `shot` at the given times.
fn run(hero: &mut Hero, world: &dyn WorldQuery, start: Vec3, yaw0: f32, d: &Drive, until: f32, times: &[f32], mut shot: impl FnMut(usize, &Hero, &AnimState)) {
    let dt = 1.0 / 60.0;
    let mut a = AnimState { mode: AvatarMode::Walk, pos: start, yaw: yaw0, grounded: true, action: -1.0, ..Default::default() };
    a.pos.y = world.height(start.x, start.z);
    let mut next = 0;
    let n = (until / dt).ceil() as u32;
    for f in 0..=n {
        let t = f as f32 * dt;
        let v = (d.speed)(t);
        a.yaw += (d.turn)(t) * dt;
        let fwd = Vec3::new(a.yaw.sin(), 0.0, a.yaw.cos());
        a.velocity = fwd * v;
        a.speed = v;
        a.mode = if v > 4.0 { AvatarMode::Sprint } else { AvatarMode::Walk };
        a.pos += fwd * v * dt;
        a.pos.y = world.height(a.pos.x, a.pos.z);
        a.mode_time = t;
        hero.pose(&a, world, t);
        while next < times.len() && t + 1e-4 >= times[next] {
            shot(next, hero, &a);
            next += 1;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).cloned().unwrap_or("/tmp/anim_stills".into()));
    let filter = args.get(2).cloned().unwrap_or_default();
    std::fs::create_dir_all(&dir).unwrap();
    let Some(hero_asset) = models::hero_asset() else {
        eprintln!("[anim] no SupraSurfer assets");
        return;
    };
    let scene = Scene::build();
    let lay = &scene.layout;
    let iw = IslandWorld::new(lay);
    let roads = island_roads(lay);
    let world = FootGround { world: &iw, roads };
    let pre = Preset::andreas();
    let want = |n: &str| filter.is_empty() || n.contains(filter.as_str());
    let mut frames: Vec<Frame> = Vec::new();
    let still = |_: f32| 0.0;
    let new_hero = || Hero::from_model(hero_asset.clone(), pre.prop, Gait::BRAWLER, pre.prop.height);
    // side-on, low camera at the feet
    let feet_cam = |a: &AnimState| {
        let side = Vec3::new(a.yaw.cos(), 0.0, -a.yaw.sin());
        let fwd = Vec3::new(a.yaw.sin(), 0.0, a.yaw.cos());
        (a.pos + Vec3::Y * 0.25, a.pos + side * 1.5 + fwd * 0.5 + Vec3::Y * 0.32)
    };
    let body_cam = |a: &AnimState, dist: f32, ang: f32| {
        let fwd = Vec3::new((a.yaw + ang).sin(), 0.0, (a.yaw + ang).cos());
        (a.pos + Vec3::Y * 0.95, a.pos + fwd * dist + Vec3::Y * 1.3)
    };

    // ---- feet on the asphalt ribbon: before / after
    let road_pt = lay.roads.iter().filter(|r| r.kind == RoadKind::Asphalt).flat_map(|r| r.pts.iter()).find(|p| {
        let g = iw.ground_below(**p + Vec3::Y * 0.4);
        let top = p.y + 0.1;
        top - g > 0.12 && top - g < 0.35 && roads.top(p.x, p.z).is_some()
    });
    if let Some(p) = road_pt.copied() {
        for (name, planted) in [("feet_road_before", false), ("feet_road", true)] {
            if !want(name) {
                continue;
            }
            let mut h = new_hero();
            let w: &dyn WorldQuery = if planted { &world } else { &iw };
            if !planted {
                h.body_model.as_mut().unwrap().grounding.enabled = false;
            }
            run(&mut h, w, p, 0.4, &Drive { speed: &still, turn: &still }, 2.0, &[2.0], |_, h, a| {
                let (f, e) = feet_cam(a);
                frames.push(Frame { name: name.into(), tex: h.textured(), focus: f, eye: e, fov: 34.0 });
            });
        }
    }
    // ---- sand, hillside
    let sand = foreplay_showcase::play::game::spawn_point(lay, "surf_beach").map(|s| s.0);
    let slope = {
        let c = lay.town.plaza;
        let mut best = None;
        'o: for r in (20..140).step_by(4) {
            for k in 0..48 {
                let a = k as f32 / 48.0 * std::f32::consts::TAU;
                let p = c + Vec3::new(a.cos(), 0.0, a.sin()) * r as f32;
                let n = iw.normal(p.x, p.z);
                let m = lay.masks(p.x, p.z);
                if n.y < 0.975 && n.y > 0.94 && m.road < 0.1 && m.paved < 0.1 && !iw.blocked(Vec3::new(p.x, lay.h(p.x, p.z), p.z), 1.0) && lay.h(p.x, p.z) > 1.0 {
                    best = Some((p, n));
                    break 'o;
                }
            }
        }
        best
    };
    for (name, at, yaw) in [("feet_sand", sand, 0.9), ("feet_slope", slope.map(|s| s.0), slope.map(|s| Vec2::new(s.1.x, s.1.z)).map(|n| n.y.atan2(n.x)).unwrap_or(0.0))] {
        let Some(p) = at else { continue };
        if !want(name) {
            continue;
        }
        let mut h = new_hero();
        run(&mut h, &world, p, yaw, &Drive { speed: &still, turn: &still }, 2.0, &[2.0], |_, h, a| {
            let (f, e) = feet_cam(a);
            frames.push(Frame { name: name.into(), tex: h.textured(), focus: f, eye: e, fov: 38.0 });
        });
    }
    // ---- the hero's idle over time
    let plaza = foreplay_showcase::play::game::spawn_point(lay, "plaza").map(|s| s.0).unwrap_or(lay.town.plaza);
    if want("idle_") {
        let mut h = new_hero();
        let times: Vec<f32> = (0..8).map(|k| 2.0 + k as f32 * 1.6).collect();
        run(&mut h, &world, plaza, 0.5, &Drive { speed: &still, turn: &still }, 14.0, &times, |k, h, a| {
            let (f, e) = body_cam(a, 3.0, 0.35);
            frames.push(Frame { name: format!("idle_{k:02}"), tex: h.textured(), focus: f, eye: e, fov: 40.0 });
        });
    }
    // ---- turning in place
    if want("turn_") {
        let mut h = new_hero();
        let turn = |t: f32| if (1.5..3.5).contains(&t) { 1.4 } else { 0.0 };
        let times: Vec<f32> = (0..10).map(|k| 1.4 + k as f32 * 0.25).collect();
        let mut fixed: Option<(Vec3, Vec3)> = None;
        run(&mut h, &world, plaza, 0.5, &Drive { speed: &still, turn: &turn }, 4.0, &times, |k, h, a| {
            // a fixed camera (the body turns in front of it)
            let (f, e) = *fixed.get_or_insert_with(|| {
                let (f, e) = body_cam(a, 3.6, 0.9);
                (f - Vec3::Y * 0.1, e - Vec3::Y * 0.2)
            });
            frames.push(Frame { name: format!("turn_{k:02}"), tex: h.textured(), focus: f, eye: e, fov: 38.0 });
        });
    }
    // ---- walk -> run -> stop
    if want("stop_") {
        let mut h = new_hero();
        let speed = |t: f32| {
            if t < 1.0 {
                1.4 * t
            } else if t < 2.5 {
                1.4
            } else if t < 3.5 {
                1.4 + 3.4 * (t - 2.5)
            } else if t < 4.5 {
                4.8
            } else {
                (4.8 - 9.0 * (t - 4.5)).max(0.0)
            }
        };
        let times: Vec<f32> = (0..12).map(|k| 4.4 + k as f32 * 0.1).collect();
        let mut cam: Option<(Vec3, Vec3)> = None;
        // run from the street into the open plaza
        let back = (plaza - lay.town.plaza).normalize_or(Vec3::Z);
        let start = lay.town.plaza + Vec3::new(back.x, 0.0, back.z) * 17.0;
        let yaw = (-back.x).atan2(-back.z);
        run(&mut h, &world, start, yaw, &Drive { speed: &speed, turn: &still }, 5.6, &times, |k, h, a| {
            let (f, e) = *cam.get_or_insert_with(|| {
                let fwd = Vec3::new(a.yaw.sin(), 0.0, a.yaw.cos());
                let side = Vec3::new(fwd.z, 0.0, -fwd.x);
                let stop_at = a.pos + fwd * 1.3;
                (stop_at + Vec3::Y * 0.8, stop_at + side * 4.2 + fwd * 0.5 + Vec3::Y * 1.0)
            });
            frames.push(Frame { name: format!("stop_{k:02}"), tex: h.textured(), focus: f, eye: e, fov: 40.0 });
        });
    }
    // ---- townsfolk stances, a talking townsperson
    if want("npcs_idle") || want("npc_talk") {
        let stances = [Stance::HandsOnHips, Stance::ArmsCrossed, Stance::HandsBehind, Stance::Contrapposto, Stance::Relaxed, Stance::ArmsCrossed];
        let files = [models::NPC_FILES[0], models::NPC_FILES[9], models::NPC_FILES[7], models::NPC_FILES[2], models::NPC_FILES[4], models::NPC_FILES[5]];
        let fwd = Vec3::new(0.5f32.sin(), 0.0, 0.5f32.cos());
        let side = Vec3::new(fwd.z, 0.0, -fwd.x);
        let mut tex = Vec::new();
        for (k, (file, st)) in files.iter().zip(stances).enumerate() {
            let Some(a) = models::npc_asset(file) else { continue };
            let mut h = Hero::from_model(a, pre.prop, Gait::NEUTRAL, 1.75);
            h.set_idle_style(IdleStyle::townsfolk(st, k as u32 + 3));
            let p = plaza + side * (k as f32 - 2.5) * 1.0;
            let talker = k == 3;
            if want("npcs_idle") {
                run(&mut h, &world, p, 0.5, &Drive { speed: &still, turn: &still }, 6.0, &[6.0], |_, h, _| tex.extend(h.textured()));
            }
            if talker && want("npc_talk") {
                let mut h = Hero::from_model(models::npc_asset(file).unwrap(), pre.prop, Gait::NEUTRAL, 1.75);
                h.set_idle_style(IdleStyle::townsfolk(st, 9));
                h.set_talk(0.85);
                let listener = p + fwd * 1.6 + Vec3::Y * 1.68 + side * 0.3;
                h.set_look_at(Some(listener));
                let times: Vec<f32> = (0..6).map(|k| 3.0 + k as f32 * 0.4).collect();
                run(&mut h, &world, p, 0.5, &Drive { speed: &still, turn: &still }, 5.5, &times, |k, h, a| {
                    let (f, e) = body_cam(a, 2.6, -0.5);
                    frames.push(Frame { name: format!("npc_talk_{k:02}"), tex: h.textured(), focus: f + Vec3::Y * 0.2, eye: e, fov: 38.0 });
                });
            }
        }
        if !tex.is_empty() {
            frames.push(Frame { name: "npcs_idle".into(), tex, focus: plaza + Vec3::Y * 0.95, eye: plaza + fwd * 6.5 + Vec3::Y * 1.5, fov: 46.0 });
        }
    }

    let mut r = Renderer::new(&scene).expect("renderer");
    r.live_ocean = false;
    for f in frames {
        let view = View { name: f.name.clone(), eye: f.eye, target: f.focus, fov_deg: f.fov, time: 15.5, shadow_center: f.focus, shadow_radius: 10.0, exposure: 0.78 };
        let frame = PlayFrame { view, draws: Vec::new(), hud: Vec::new(), rects: Vec::new(), marks: Vec::new(), numbers: Default::default(), textured: f.tex, trample: Vec::new(), env: Default::default(), ground_stamps: Vec::new(), veins: None, wrinkles: Vec::new() };
        let _ = r.render_play_image(&frame, &mut [], 960, 540, 1.0);
        let img = r.render_play_image(&frame, &mut [], 960, 540, 1.0);
        let p = dir.join(format!("{}.png", f.name));
        img.save(&p).unwrap();
        eprintln!("[anim] {}", p.display());
    }
}
