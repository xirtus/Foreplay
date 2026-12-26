//! Headless stills of the imported SupraSurfer characters (development aid;
//! needs the local asset folder, see `play::asset_root`).
//!
//!   cargo run --release -p foreplay-showcase --example model_stills -- OUT_DIR [compare|hero|npcs] [filter]
//!
//! - `compare`: both Andreas files (`andreas_xirtus_mixamo_all.glb` and
//!   `andreas-xirtus.glb`) side by side, full body and face, same clip;
//! - `hero`: Andreas in every avatar mode (clips + retargeted procedural poses);
//! - `npcs`: the 14 townsfolk models in a row, walking and chatting.
//!
//! Everything is drawn through `PlayFrame.textured` on the town plaza.
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode};
use foreplay_showcase::layout::Layout;
use foreplay_showcase::mesh::{Content, Mesh};
use foreplay_showcase::play::hero::anim::{Gait, Held};
use foreplay_showcase::play::hero::build::Preset;
use foreplay_showcase::play::hero::Hero;
use foreplay_showcase::play::models::{self, CharacterAsset};
use foreplay_showcase::play::world::IslandWorld;
use foreplay_showcase::play::{DynDraw, PlayFrame, TexturedDraw};
use foreplay_showcase::render::{Renderer, View};
use foreplay_showcase::scene::Scene;
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Shot {
    name: &'static str,
    mode: AvatarMode,
    speed: f32,
    lean: Vec2,
    action: (f32, u8),
    held: Held,
    lift: f32,
    grounded: bool,
}

fn shot(name: &'static str, mode: AvatarMode, speed: f32) -> Shot {
    Shot { name, mode, speed, lean: Vec2::ZERO, action: (-1.0, 0), held: Held::None, lift: 0.0, grounded: !matches!(mode, AvatarMode::Air | AvatarMode::Wingsuit | AvatarMode::Parachute) }
}

/// Pose `hero` in `s` at `at` for 1.5 s of animation time; returns its draws.
fn pose(hero: &mut Hero, s: &Shot, at: Vec3, yaw: f32, world: &IslandWorld, frames: u32) -> (Vec<DynDraw>, Vec<TexturedDraw>) {
    hero.set_held(s.held);
    let mut st = AnimState {
        mode: s.mode,
        pos: at,
        yaw,
        velocity: Vec3::new(yaw.sin(), 0.0, yaw.cos()) * s.speed,
        speed: s.speed,
        grounded: s.grounded,
        lean: s.lean,
        action: -1.0,
        ..Default::default()
    };
    let mut d = Vec::new();
    for f in 0..frames {
        let t = f as f32 / 60.0;
        st.mode_time = t;
        st.action = if s.action.1 == 0 { -1.0 } else { (s.action.0 * t / (frames as f32 / 60.0)).min(s.action.0) };
        st.action_id = s.action.1;
        d = hero.pose(&st, world, t);
    }
    (d, hero.textured())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).cloned().unwrap_or("/tmp/model_stills".into()));
    let what = args.get(2).cloned().unwrap_or("hero".into());
    let filter = args.get(3).cloned().unwrap_or_default();
    std::fs::create_dir_all(&dir).unwrap();
    if foreplay_showcase::play::asset_root().is_none() {
        eprintln!("[stills] no SupraSurfer assets (set FP_SUPRASURFER_ASSETS)");
        return;
    }
    let layout = Layout::new();
    let world = IslandWorld::new(&layout);
    let base = layout.town.plaza + Vec3::new(-6.0, 0.0, 6.0);
    let ground = |p: Vec3| Vec3::new(p.x, layout.h(p.x, p.z), p.z);
    let pre = Preset::andreas();
    // (name, draws, textured, focus, camera eye)
    let mut frames: Vec<(String, Vec<DynDraw>, Vec<TexturedDraw>, Vec3, Vec3, f32)> = Vec::new();
    match what.as_str() {
        "compare" => {
            let mut lineup = Vec::new();
            for (k, file) in [models::HERO_FILE, models::HERO_ALT_FILE].iter().enumerate() {
                let mut a = CharacterAsset::load(file, 2048).expect(file);
                models::bake_standard(&mut a, true);
                eprintln!("[stills] {file}: {} tris, {} parts, {} clips, height {:.2}", a.model.triangle_count(), a.model.parts.len(), a.clips.len(), a.height);
                let mut h = Hero::from_model(Arc::new(a), pre.prop, Gait::BRAWLER, pre.prop.height);
                let at = ground(base + Vec3::new(k as f32 * 1.4, 0.0, 0.0));
                lineup.push((h_pose(&mut h, &shot("idle", AvatarMode::Walk, 0.0), at, &world), at));
                let at2 = ground(base + Vec3::new(k as f32 * 1.4, 0.0, 4.0));
                lineup.push((h_pose(&mut h, &shot("walk", AvatarMode::Walk, 1.5), at2, &world), at2));
                let mut tex = Vec::new();
                let _ = pose(&mut h, &shot("idle", AvatarMode::Walk, 0.0), at, 0.0, &world, 30);
                let head = h.head_pos();
                tex.extend(h.textured());
                frames.push((format!("face_{k}"), Vec::new(), tex, head - Vec3::Y * 0.05, head + Vec3::new(0.0, 0.02, 0.75), 30.0));
            }
            let tex: Vec<TexturedDraw> = lineup.iter().flat_map(|((_, t), _)| t.clone()).collect();
            let c = ground(base + Vec3::new(0.7, 0.0, 2.0));
            frames.push(("compare_full".into(), Vec::new(), tex, c + Vec3::Y * 0.9, c + Vec3::new(0.0, 1.5, 7.5), 42.0));
        }
        "hero" => {
            let a = models::hero_asset().expect("hero model");
            let shots = [
                shot("idle", AvatarMode::Walk, 0.0),
                shot("walk", AvatarMode::Walk, 1.5),
                shot("run", AvatarMode::Walk, 4.0),
                shot("sprint", AvatarMode::Sprint, 7.5),
                shot("crouch", AvatarMode::Crouch, 1.0),
                Shot { lift: 0.8, ..shot("jump", AvatarMode::Air, 4.0) },
                Shot { lift: 1.0, ..shot("wingsuit", AvatarMode::Wingsuit, 40.0) },
                Shot { lift: 0.5, ..shot("parachute", AvatarMode::Parachute, 8.0) },
                shot("climb", AvatarMode::Climb, 0.6),
                Shot { lift: 1.0, ..shot("swim", AvatarMode::Swim, 1.4) },
                Shot { lift: 1.0, ..shot("paddle", AvatarMode::Paddle, 1.5) },
                shot("surf_trim", AvatarMode::Surf, 6.0),
                Shot { lean: Vec2::new(0.5, 0.0), ..shot("surf_carve", AvatarMode::Surf, 6.0) },
                Shot { grounded: false, ..shot("surf_air", AvatarMode::Surf, 6.0) },
                shot("wipeout", AvatarMode::Wipeout, 3.0),
                Shot { lift: 0.55, ..shot("driving", AvatarMode::Driving, 0.0) },
                Shot { held: Held::Rifle, action: (0.1, 4), ..shot("aim", AvatarMode::Walk, 0.0) },
                Shot { held: Held::Machete, action: (0.45, 1), ..shot("slash", AvatarMode::Walk, 0.0) },
                Shot { held: Held::Machete, action: (0.5, 2), ..shot("heavy", AvatarMode::Walk, 0.0) },
            ];
            for (k, s) in shots.iter().enumerate() {
                if !filter.is_empty() && !s.name.contains(filter.as_str()) {
                    continue;
                }
                let mut h = Hero::from_model(a.clone(), pre.prop, Gait::BRAWLER, pre.prop.height);
                h.set_board_tier(1);
                let at = ground(base + Vec3::new((k % 4) as f32 * 0.0, 0.0, 0.0));
                let at = at + Vec3::Y * s.lift;
                let (d, t) = pose(&mut h, s, at, 0.35, &world, 90);
                let fwd = Vec3::new(0.35f32.sin(), 0.0, 0.35f32.cos());
                let side = Vec3::new(fwd.z, 0.0, -fwd.x);
                let eye = if std::env::var_os("STILLS_SIDE").is_some() { at + side * 4.0 + Vec3::Y * 1.0 } else { at + fwd * 3.4 + side * 1.6 + Vec3::Y * 1.35 };
                frames.push((s.name.to_string(), d, t, at + Vec3::Y * 0.85, eye, 42.0));
            }
        }
        _ => {
            let mut tex = Vec::new();
            let mut tex2 = Vec::new();
            for (k, file) in models::NPC_FILES.iter().enumerate() {
                let a = models::npc_asset(file).expect(file);
                eprintln!("[stills] {file}: {} tris, height {:.2}", a.model.triangle_count(), a.height);
                let mut h = Hero::from_model(a, pre.prop, Gait::NEUTRAL, 1.75);
                let at = ground(base + Vec3::new(k as f32 * 0.9 - 6.0, 0.0, 0.0));
                let _ = pose(&mut h, &shot("idle", AvatarMode::Walk, 0.0), at, 0.0, &world, 60);
                tex.extend(h.textured());
                h.set_idle_clip(Some(["surf/wave", "surf/joyful", "surf/fistpump", "surf/dance"][k % 4]));
                let at2 = ground(base + Vec3::new(k as f32 * 0.9 - 6.0, 0.0, -4.0));
                let _ = pose(&mut h, &shot("walk", AvatarMode::Walk, if k % 2 == 0 { 1.4 } else { 0.0 }), at2, 0.0, &world, 75);
                tex2.extend(h.textured());
            }
            let c = ground(base);
            frames.push(("npcs_idle".into(), Vec::new(), tex, c + Vec3::Y * 0.9, c + Vec3::new(0.0, 1.6, 9.0), 46.0));
            let c2 = ground(base + Vec3::new(0.0, 0.0, -4.0));
            frames.push(("npcs_walk_chat".into(), Vec::new(), tex2, c2 + Vec3::Y * 0.9, c2 + Vec3::new(0.0, 1.6, 9.0), 46.0));
        }
    }
    let scene = Scene { atlas: foreplay_showcase::vegetation::foliage_atlas(), layout, content: Content::default(), roads: Mesh::new(), inland_water: Mesh::new() };
    let mut r = Renderer::new(&scene).expect("renderer");
    r.live_ocean = false;
    for (name, draws, textured, focus, eye, fov) in frames {
        let view = View { name: name.clone(), eye, target: focus, fov_deg: fov, time: 15.5, shadow_center: focus, shadow_radius: 12.0, exposure: 0.78 };
        let frame = PlayFrame { view, draws, hud: Vec::new(), rects: Vec::new(), marks: Vec::new(), numbers: Default::default(), textured, trample: Vec::new(), env: Default::default(), ground_stamps: Vec::new(), veins: None, wrinkles: Vec::new() };
        // two frames: the first streams the meshes, the second is the still
        let _ = r.render_play_image(&frame, &mut [], 960, 720, 1.0);
        let img = r.render_play_image(&frame, &mut [], 960, 720, 1.0);
        let p = dir.join(format!("{name}.png"));
        img.save(&p).unwrap();
        eprintln!("[stills] {}", p.display());
    }
}

fn h_pose(h: &mut Hero, s: &Shot, at: Vec3, world: &IslandWorld) -> (Vec<DynDraw>, Vec<TexturedDraw>) {
    pose(h, s, at, 0.0, world, 75)
}
