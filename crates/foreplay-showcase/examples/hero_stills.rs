//! Headless stills of the procedural characters (development aid).
//!
//!   cargo run --release -p foreplay-showcase --example hero_stills -- OUT_DIR [filter]
//!
//! Builds Andreas once, poses him in every avatar mode on the town plaza and
//! renders each pose with the island renderer (meshes merged into a temporary
//! static scene).
use bevy_math::{Mat4, Vec2, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode};
use foreplay_showcase::layout::Layout;
use foreplay_showcase::mesh::{Content, Mesh};
use foreplay_showcase::play::hero::anim::Held;
use foreplay_showcase::play::hero::build::{Detail, Preset};
use foreplay_showcase::play::hero::Hero;
use foreplay_showcase::play::world::IslandWorld;
use foreplay_showcase::render::{Renderer, View};
use foreplay_showcase::scene::Scene;
use std::sync::Arc;

struct Shot {
    name: &'static str,
    mode: AvatarMode,
    speed: f32,
    vel: Vec3,
    lean: Vec2,
    action: (f32, u8),
    held: Held,
    aim: f32,
    lift: f32,
}

fn shot(name: &'static str, mode: AvatarMode, speed: f32) -> Shot {
    Shot { name, mode, speed, vel: Vec3::new(0.0, 0.0, speed), lean: Vec2::ZERO, action: (-1.0, 0), held: Held::None, aim: 0.0, lift: 0.0 }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).cloned().unwrap_or("/tmp/hero".into()));
    let filter = args.get(2).cloned().unwrap_or_default();
    let close = std::env::var_os("HERO_CLOSE").is_some();
    std::fs::create_dir_all(&dir).unwrap();
    let t0 = std::time::Instant::now();
    let mut pre = Preset::andreas();
    if std::env::var_os("HERO_NAKED").is_some() {
        pre.look.top = foreplay_showcase::play::hero::look::Top::None;
        pre.look.bottom = foreplay_showcase::play::hero::look::Bottom::SwimShorts;
    }
    let ch = Arc::new(Hero::build(&pre, Detail::Hero));
    eprintln!("[stills] andreas {} tris, {} verts in {:?}", ch.triangle_count(), ch.mesh.verts.len(), t0.elapsed());
    let layout = Layout::new();
    let world = IslandWorld::new(&layout);
    let mut shots = vec![
        shot("idle", AvatarMode::Walk, 0.0),
        shot("walk", AvatarMode::Walk, 1.5),
        shot("jog", AvatarMode::Walk, 3.6),
        shot("sprint", AvatarMode::Sprint, 7.5),
        shot("crouch", AvatarMode::Crouch, 1.0),
        shot("slide", AvatarMode::Slide, 6.0),
        Shot { vel: Vec3::new(0.0, 3.0, 4.0), lift: 0.8, ..shot("jump", AvatarMode::Air, 4.0) },
        Shot { vel: Vec3::new(0.0, 0.0, 40.0), lift: 1.0, ..shot("wingsuit", AvatarMode::Wingsuit, 40.0) },
        Shot { lift: 0.5, ..shot("parachute", AvatarMode::Parachute, 8.0) },
        shot("climb", AvatarMode::Climb, 0.6),
        Shot { lift: 1.0, ..shot("swim", AvatarMode::Swim, 1.4) },
        Shot { lift: 1.0, ..shot("paddle", AvatarMode::Paddle, 1.5) },
        Shot { lean: Vec2::new(0.4, 0.0), ..shot("surf", AvatarMode::Surf, 6.0) },
        Shot { lift: 0.55, ..shot("driving", AvatarMode::Driving, 0.0) },
        Shot { held: Held::Rifle, aim: 0.1, action: (0.1, 4), ..shot("aim", AvatarMode::Walk, 0.0) },
        Shot { action: (0.5, 2), ..shot("heavy", AvatarMode::Walk, 0.0) },
    ];
    if !filter.is_empty() {
        shots.retain(|s| s.name.contains(filter.as_str()));
    }
    let base = layout.town.plaza + Vec3::new(-6.0, 0.0, 6.0);
    let mut content = Content::default();
    let mut placed = Vec::new();
    for (k, s) in shots.iter().enumerate() {
        let mut hero = Hero::from_character(ch.clone(), foreplay_showcase::play::hero::anim::Gait::BRAWLER);
        hero.set_held(s.held);
        hero.set_board_tier(1);
        let at = base + Vec3::new((k % 4) as f32 * 3.2, 0.0, (k / 4) as f32 * 3.2);
        let at = Vec3::new(at.x, layout.h(at.x, at.z) + s.lift, at.z);
        let mut st = AnimState {
            mode: s.mode,
            pos: at,
            yaw: 0.35,
            velocity: s.vel,
            speed: s.speed,
            grounded: !matches!(s.mode, AvatarMode::Air | AvatarMode::Wingsuit | AvatarMode::Parachute),
            lean: s.lean,
            aim_pitch: s.aim,
            action: s.action.0,
            action_id: s.action.1,
            ..Default::default()
        };
        // run the animator for a while so smoothing and phases settle
        let mut draws = Vec::new();
        for f in 0..90 {
            let t = f as f32 / 60.0;
            st.mode_time = t;
            if s.action.1 == 0 {
                st.action = -1.0;
            }
            draws = hero.pose(&st, &world, t);
        }
        for d in &draws {
            content.opaque.append(&d.mesh, d.model);
        }
        placed.push((s.name, at, hero.head_pos()));
    }
    eprintln!("[stills] posed {} shots", placed.len());
    let scene = Scene { atlas: foreplay_showcase::vegetation::foliage_atlas(), layout, content, roads: Mesh::new(), inland_water: Mesh::new() };
    let mut r = Renderer::new(&scene).expect("renderer");
    for (name, at, head) in &placed {
        let fwd = Vec3::new(0.35f32.sin(), 0.0, 0.35f32.cos());
        let side = Vec3::new(fwd.z, 0.0, -fwd.x);
        let (eye, tgt, fov) = if close {
            (*head + fwd * 0.6 + side * 0.25 + Vec3::Y * 0.03, *head - Vec3::Y * 0.03, 30.0)
        } else {
            (*at + fwd * 3.4 + side * 1.4 + Vec3::Y * 1.35, *at + Vec3::Y * 0.95, 42.0)
        };
        let v = View { name: name.to_string(), eye, target: tgt, fov_deg: fov, time: 15.5, shadow_center: *at, shadow_radius: 8.0, exposure: 0.78 };
        let img = r.render(&v, 720, 720, 1.5);
        let p = dir.join(format!("{name}.png"));
        img.save(&p).unwrap();
        eprintln!("[stills] {}", p.display());
    }
    let _ = Mat4::IDENTITY;
}
