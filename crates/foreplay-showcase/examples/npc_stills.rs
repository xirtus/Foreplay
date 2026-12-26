//! Headless stills of the townsfolk (development aid).
//!
//!   cargo run --release -p foreplay-showcase --example npc_stills -- OUT_DIR [filter]
//!
//! 1. `lineup`: every townsperson side by side on the plaza.
//! 2. `town_*`: the live town simulation at mid-morning, seen at the plaza,
//!    harbour and surf beach.
//! 3. `talk_*`: Andreas talking to Eleni, through the conversation camera.
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};
use foreplay_showcase::layout::Layout;
use foreplay_showcase::mesh::{Content, Mesh};
use foreplay_showcase::play::hero::build::{Detail, Preset};
use foreplay_showcase::play::hero::Hero;
use foreplay_showcase::play::rpg::{content, Rpg, RpgConfig};
use foreplay_showcase::play::screen::Screen;
use foreplay_showcase::play::world::IslandWorld;
use foreplay_showcase::play::{DynDraw, PlayInput};
use foreplay_showcase::render::{Renderer, View};
use foreplay_showcase::scene::Scene;
use std::sync::Arc;

fn render(draws: &[DynDraw], views: &[View], dir: &std::path::Path) {
    let layout = Layout::new();
    let mut c = Content::default();
    for d in draws {
        c.opaque.append(&d.mesh, d.model);
    }
    let scene = Scene { atlas: foreplay_showcase::vegetation::foliage_atlas(), layout, content: c, roads: Mesh::new(), inland_water: Mesh::new() };
    let mut r = Renderer::new(&scene).expect("renderer");
    for v in views {
        let img = r.render(v, 960, 640, 1.5);
        let p = dir.join(format!("{}.png", v.name));
        img.save(&p).unwrap();
        eprintln!("[npc] {}", p.display());
    }
}

fn view(name: &str, eye: Vec3, target: Vec3, fov: f32, at: Vec3, r: f32) -> View {
    View { name: name.into(), eye, target, fov_deg: fov, time: 15.5, shadow_center: at, shadow_radius: r, exposure: 0.78 }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).cloned().unwrap_or("/tmp/npc".into()));
    let filter = args.get(2).cloned().unwrap_or_default();
    std::fs::create_dir_all(&dir).unwrap();
    let layout = Layout::new();
    let roster = content::roster();

    if filter.is_empty() || filter == "lineup" {
        let t0 = std::time::Instant::now();
        let base = layout.town.plaza + Vec3::new(-8.0, 0.0, 4.0);
        let world = IslandWorld::new(&layout);
        let mut draws = Vec::new();
        let mut heads = Vec::new();
        for (k, d) in roster.iter().enumerate() {
            let t1 = std::time::Instant::now();
            let ch = Arc::new(Hero::build(&d.preset, Detail::Npc));
            eprintln!("[npc] {} {} tris in {:?}", d.name, ch.triangle_count(), t1.elapsed());
            let mut h = Hero::from_character(ch, d.gait);
            let at = base + Vec3::new(k as f32 * 1.15, 0.0, 0.0);
            let st = AnimState { mode: AvatarMode::Walk, pos: Vec3::new(at.x, world.height(at.x, at.z), at.z), yaw: 0.0, grounded: true, action: -1.0, ..Default::default() };
            let mut out = Vec::new();
            for f in 0..60 {
                out = h.pose(&st, &world, f as f32 / 60.0);
            }
            heads.push(h.head_pos());
            draws.extend(out);
        }
        eprintln!("[npc] lineup built in {:?}", t0.elapsed());
        let mid = base + Vec3::new(roster.len() as f32 * 0.575, 0.0, 0.0);
        let mid = Vec3::new(mid.x, layout.h(mid.x, mid.z), mid.z);
        let views = vec![
            view("lineup", mid + Vec3::new(0.0, 1.3, 13.5), mid + Vec3::Y * 0.95, 50.0, mid, 12.0),
            view("lineup_a", base + Vec3::new(2.3, 1.45, 4.6), base + Vec3::new(2.3, 1.2, 0.0), 40.0, base, 8.0),
            view("lineup_b", base + Vec3::new(7.5, 1.45, 4.6), base + Vec3::new(7.5, 1.2, 0.0), 40.0, base, 8.0),
            view("lineup_c", base + Vec3::new(12.6, 1.45, 4.6), base + Vec3::new(12.6, 1.2, 0.0), 40.0, base, 8.0),
        ];
        let mut views = views;
        for k in [0usize, 1, 2, 5, 7, 11] {
            let h = heads[k];
            views.push(view(&format!("face_{}", roster[k].key), h + Vec3::new(0.18, 0.02, 0.62), h - Vec3::Y * 0.04, 30.0, h, 4.0));
        }
        render(&draws, &views, &dir);
    }

    if filter.is_empty() || filter.starts_with("town") || filter.starts_with("talk") {
        let andreas = Arc::new(Hero::build(&Preset::andreas(), Detail::Hero));
        let mut rpg = Rpg::with_config(&layout, RpgConfig { detail: Some(Detail::Npc), start_hour: 10.0, day_minutes: 48.0 });
        while rpg.meshes_ready() < rpg.npc_count() {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        let world = IslandWorld::new(&layout);
        let mut player = AnimState { mode: AvatarMode::Walk, grounded: true, action: -1.0, ..Default::default() };
        let mut t = 0.0f32;
        let step = |rpg: &mut Rpg, player: &AnimState, input: PlayInput, n: usize, t: &mut f32| {
            for _ in 0..n {
                *t += 1.0 / 120.0;
                rpg.step_120hz(&input, player, &world, *t);
            }
        };
        // settle routines with the player in the plaza
        let pz = layout.town.plaza;
        player.pos = Vec3::new(pz.x, layout.h(pz.x, pz.z), pz.z);
        step(&mut rpg, &player, PlayInput::default(), 120 * 20, &mut t);
        for i in 0..rpg.npc_count() {
            let (name, p, vis) = rpg.npc(i);
            let s = rpg.npc_state(i);
            eprintln!("[npc] {name:16} at {:7.1} {:6.1} {:7.1} vis {vis} walking {} goal dist {:.1}", p.x, p.y, p.z, s.walking(), (Vec2::new(p.x, p.z) - s.goal()).length());
        }
        let mut hero = Hero::from_character(andreas, foreplay_showcase::play::hero::anim::Gait::BRAWLER);
        let pose_hero = |hero: &mut Hero, st: &AnimState, t: f32| {
            let mut out = Vec::new();
            for f in 0..30 {
                out = hero.pose(st, &world, t - 0.5 + f as f32 / 60.0);
            }
            out
        };
        if filter.is_empty() || filter.starts_with("town") {
            // frame each cluster of townsfolk (plaza, harbour, beach)
            let groups: [(&str, Vec<&str>); 3] = [
                ("town_plaza", vec!["yannis", "ilias", "lefteris", "maria", "anna", "despina"]),
                ("town_harbour", vec!["stavros", "marco", "sofia", "petros"]),
                ("town_beach", vec!["eleni", "thanos"]),
            ];
            for (name, keys) in groups {
                let ps: Vec<Vec3> = keys.iter().filter_map(|k| rpg.npc_index(k)).map(|i| rpg.npc(i).1).collect();
                let c = ps.iter().copied().sum::<Vec3>() / ps.len() as f32;
                let spread = ps.iter().map(|p| (*p - c).length()).fold(2.0f32, f32::max);
                let off = Vec3::new(0.62, 0.0, 0.78) * (spread * 1.3 + 4.0);
                let eye = c + off + Vec3::Y * (1.6 + spread * 0.12);
                let eye = Vec3::new(eye.x, eye.y.max(world.height(eye.x, eye.z) + 1.5), eye.z);
                // stand Andreas near the group (townsfolk LOD follows the player)
                let pp = c + off * 0.45;
                player.pos = Vec3::new(pp.x, world.height(pp.x, pp.z), pp.z);
                player.yaw = (c.x - pp.x).atan2(c.z - pp.z);
                step(&mut rpg, &player, PlayInput::default(), 4, &mut t);
                let mut draws = rpg.draws(t);
                draws.extend(pose_hero(&mut hero, &player, t));
                render(&draws, &[view(name, eye, c + Vec3::Y * 1.0, 50.0, c, spread + 10.0)], &dir);
            }
        }
        if filter.is_empty() || filter.starts_with("talk") {
            let i = rpg.npc_index("eleni").unwrap();
            let n = rpg.npc(i).1;
            let off = Vec3::new(1.3, 0.0, 0.4);
            player.pos = Vec3::new(n.x + off.x, world.height(n.x + off.x, n.z + off.z), n.z + off.z);
            player.yaw = (n.x - player.pos.x).atan2(n.z - player.pos.z);
            step(&mut rpg, &player, PlayInput::default(), 240, &mut t);
            assert!(rpg.start_talk(i, t));
            let mut shots = Vec::new();
            // line playing (speaker over-the-shoulder), then read (cut to the player)
            for (name, n_steps, input) in [("talk_line", 120usize, PlayInput::default()), ("talk_reply", 2, PlayInput { interact: true, ..Default::default() })] {
                step(&mut rpg, &player, input, n_steps, &mut t);
                step(&mut rpg, &player, PlayInput::default(), 2, &mut t);
                let (eye, tgt, fov) = rpg.camera_override().unwrap();
                let mut draws = rpg.draws(t);
                draws.extend(pose_hero(&mut hero, &player, t));
                shots.push((view(name, eye, tgt, fov.to_degrees(), n, 6.0), draws));
                let mut s = Screen::default();
                rpg.show(&mut s);
                s.words().for_each(|w| eprintln!("[hud] {w}"));
            }
            // a close-up line further in
            step(&mut rpg, &player, PlayInput { choice: 1, ..Default::default() }, 1, &mut t);
            step(&mut rpg, &player, PlayInput::default(), 60, &mut t);
            let (eye, tgt, fov) = rpg.camera_override().unwrap();
            let mut draws = rpg.draws(t);
            draws.extend(pose_hero(&mut hero, &player, t));
            shots.push((view("talk_closeup", eye, tgt, fov.to_degrees(), n, 6.0), draws));
            for (v, d) in shots {
                render(&d, &[v], &dir);
            }
        }
    }
}
