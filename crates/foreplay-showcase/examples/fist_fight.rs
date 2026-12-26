//! Two people with bare hands, each a raider with a mind of its own to whom the
//! other is the enemy, on the island's plaza through the game's renderer.
//!
//!   cargo run --release -p foreplay-showcase --example fist_fight -- OUT_DIR HER HIM [SECONDS] [WIDTH] [FPS]
//!
//! She is looking about when he comes running. `feels.txt` beside the frames says
//! what she feels in each, for `foreplay-persona`'s `persona_face_sweep
//! --feels`. A width of 0 draws nothing and only prints what happens.
use bevy_math::Vec3;
use foreplay_motion::combat::Arms;
use foreplay_showcase::play::PlayFrame;
use foreplay_showcase::play::combat::enemies::{Behaviour, Enemy, EnemyAct, EnemyKind, Minds, PlayerView};
use foreplay_showcase::play::combat::melee::in_arc;
use foreplay_showcase::play::combat::people::Raiders;
use foreplay_showcase::play::people::{GamePerson, HAIR};
use foreplay_showcase::play::world::IslandWorld;
use foreplay_showcase::render::{Renderer, View};
use foreplay_showcase::scene::Scene;

const DT: f32 = 1.0 / 120.0;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).cloned().unwrap_or("/tmp/fight".into()));
    let name = |i: usize, d: &str| args.get(i).cloned().unwrap_or(d.into());
    let num = |i: usize, d: f32| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (seconds, w, fps) = (num(4, 10.0), num(5, 960.0) as u32, num(6, 24.0));
    std::fs::create_dir_all(&dir).unwrap();

    let scene = Scene::build();
    let layout = &scene.layout;
    let world = IslandWorld::new(layout);
    let on = |x: f32, z: f32| {
        let p = layout.town.plaza + Vec3::new(x, 0.0, z);
        Vec3::new(p.x, layout.h(p.x, p.z), p.z)
    };
    // In front of the fountain, clear of the benches.
    let mut two = [Enemy::new(EnemyKind::Raider, on(0.5, 9.0), 7), Enemy::new(EnemyKind::Raider, on(12.5, 9.0), 8)];
    for (e, yaw) in two.iter_mut().zip([1.9, -std::f32::consts::FRAC_PI_2]) {
        (e.yaw, e.arms, e.gunned) = (yaw, Arms::Fists, false);
    }
    two[1].alert = 8.0;
    let mut minds = [Minds::default(), Minds::default()];
    let mut people = Raiders::of([name(2, "Selene"), name(3, "Viggo")].iter().map(|n| GamePerson::named_in_clothes(n, HAIR).expect("in the cast")).collect());
    let mut renderer = (w > 0).then(|| Renderer::new(&scene).expect("renderer"));
    if let Some(r) = &mut renderer {
        r.live_ocean = false;
    }

    let (mut felt, mut draws, mut seen, mut stands) = (String::new(), Vec::new(), None::<Vec3>, Vec3::ZERO);
    let mut n = 0;
    for i in 0..(seconds * 120.0) as usize {
        let t = i as f32 * DT;
        for k in 0..2 {
            let o = &two[1 - k];
            let you = PlayerView { feet: o.pos, chest: o.pos + Vec3::Y * 1.3, vel: o.vel, alive: o.alive(), noise_radius: 0.0, look: o.forward() };
            minds[k].think(std::slice::from_mut(&mut two[k]), &world, &you, t);
            for act in two[k].step(k, &world, &you, t) {
                if let EnemyAct::Strike { from, facing, reach, .. } = act {
                    let hit = in_arc(from, facing, you.chest, reach, 70.0, 0.35);
                    println!("{t:5.2}s {} strikes{}", ["she", "he"][k], if hit { "" } else { " and misses" });
                    if hit {
                        let o = &mut two[1 - k];
                        o.take_hit([14.0, 34.0][k], 30.0, facing);
                        o.reel(facing, 1.5, 0.6);
                    }
                }
            }
        }
        if i % 2 == 0 {
            draws.clear();
            for (k, e) in two.iter_mut().enumerate() {
                people.draw(k, e, e.pos, &world, t, &mut draws);
            }
        }
        if t * fps < n as f32 {
            continue;
        }
        felt += &two[0].feels.all().map(|f| format!("{f:.3}")).join(" ");
        felt.push('\n');
        if n % 6 == 0 {
            let [a, b] = &two;
            println!("{t:5.2}s {:.1} m apart, hp {:.0} {:.0}  {:?} / {:?}  feels {:.2?}  {}", a.pos.distance(b.pos), a.duel.hp, b.duel.hp, a.behaviour, b.behaviour, a.feels.all(), minds[0].thought(0).unwrap_or_default());
        }
        n += 1;
        let Some(r) = &mut renderer else { continue };
        // From the side of both. The camera follows without hurry, and only
        // turns after her when she runs.
        let near = 1.0 - ((two[0].pos.distance(two[1].pos) - 4.0) / 5.0).clamp(0.0, 1.0);
        let mid = two[0].pos.lerp(two[1].pos, 0.45 * near) + Vec3::Y * 1.05;
        let focus = seen.map_or(mid, |s| s.lerp(mid, 1.0 - (-2.5 / fps).exp()));
        seen = Some(focus);
        if two[0].behaviour != Behaviour::Retreat {
            stands = focus + Vec3::new(0.6, 0.35, 5.2);
        }
        let view = View { name: "fight".into(), eye: stands, target: focus, fov_deg: 33.0, time: 15.5, shadow_center: focus, shadow_radius: 10.0, exposure: 0.78 };
        let frame = PlayFrame { view, draws: draws.clone(), hud: vec![], rects: vec![], marks: vec![], numbers: Default::default(), textured: vec![], trample: vec![], env: Default::default(), ground_stamps: vec![], veins: None, wrinkles: vec![] };
        if n == 1 {
            let _ = r.render_play_image(&frame, &mut [], w, w * 9 / 16, 1.0);
        }
        r.render_play_image(&frame, &mut [], w, w * 9 / 16, 1.0).save(dir.join(format!("f{:05}.png", n - 1))).unwrap();
    }
    std::fs::write(dir.join("feels.txt"), felt).unwrap();
}
