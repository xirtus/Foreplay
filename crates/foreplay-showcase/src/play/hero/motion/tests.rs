//! Foot-slide and sole-height measurements of the imported hero on flat,
//! sloped and stepped ground (skipped without the local SupraSurfer assets).

use crate::play::hero::Hero;
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode, Surface, WaterSample, WorldQuery};

/// Analytic test grounds.
struct Ground {
    slope: Vec2,
    /// Stair riser height (0 = no stairs), treads 0.3 m along +z.
    riser: f32,
}

impl WorldQuery for Ground {
    fn height(&self, x: f32, z: f32) -> f32 {
        let s = self.slope.x * x + self.slope.y * z;
        if self.riser > 0.0 { s + (z / 0.3).floor() * self.riser } else { s }
    }
    fn blocked(&self, _: Vec3, _: f32) -> bool {
        false
    }
    fn push_out(&self, _: Vec3, _: f32) -> Vec2 {
        Vec2::ZERO
    }
    fn surface(&self, _: f32, _: f32) -> Surface {
        Surface::Cobble
    }
    fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
        None
    }
}

#[derive(Default, Debug)]
struct Run {
    frames: u32,
    /// Planted feet: |sole - ground| after and before (authored) the solve, m.
    sole: f32,
    sole_max: f32,
    sole_anim: f32,
    planted_n: u32,
    /// Planted-foot world drift per frame, m (mean / max), after and before.
    slide: f32,
    slide_max: f32,
    slide_anim: f32,
    slide_n: u32,
    steps: u32,
}

/// Drive the hero for `secs` at 60 fps: `speed` m/s along the facing, the
/// facing turning at `turn` rad/s. Stats are taken after `settle` seconds.
fn drive(world: &Ground, speed: f32, turn: f32, secs: f32, settle: f32, start: Vec3) -> Run {
    drive_hero(Hero::andreas(), world, speed, 0.0, turn, secs, settle, start)
}

/// The same for `hero`, going `way` radians to the left of the facing.
#[allow(clippy::too_many_arguments)]
fn drive_hero(mut hero: Hero, world: &Ground, speed: f32, way: f32, turn: f32, secs: f32, settle: f32, start: Vec3) -> Run {
    assert!(hero.body_model.is_some());
    let dt = 1.0 / 60.0;
    let mut a = AnimState { mode: AvatarMode::Walk, pos: Vec3::new(start.x, world.height(start.x, start.z), start.z), grounded: true, action: -1.0, ..Default::default() };
    let mut r = Run::default();
    let mut prev: Option<([Vec3; 2], [Vec3; 2], [f32; 2])> = None;
    let mut ball = [Vec3::ZERO; 2];
    let n = (secs / dt) as u32;
    for f in 0..n {
        let t = f as f32 * dt;
        // ease in to the speed over 0.5 s (as the simulation accelerates)
        let v = speed * (t / 0.5).min(1.0);
        a.yaw += turn * dt;
        let fwd = Vec3::new((a.yaw + way).sin(), 0.0, (a.yaw + way).cos());
        a.velocity = fwd * v;
        a.speed = v;
        a.mode = if v > 4.0 { AvatarMode::Sprint } else { AvatarMode::Walk };
        a.pos += fwd * v * dt;
        a.pos.y = world.height(a.pos.x, a.pos.z);
        a.mode_time = t;
        hero.pose(&a, world, t);
        let st = hero.body_model.as_ref().unwrap().grounding.stats;
        if t >= settle {
            r.frames += 1;
            for i in 0..2 {
                if st.planted[i] > 0.95 {
                    r.planted_n += 1;
                    r.sole += st.sole_err[i].abs();
                    r.sole_max = r.sole_max.max(st.sole_err[i].abs());
                    r.sole_anim += st.sole_err_anim[i].abs();
                }
                if let Some((pa, pb, pw)) = prev {
                    if st.planted[i] > 0.95 && pw[i] > 0.95 {
                        let mut d = Vec2::new(st.ankle[i].x - pa[i].x, st.ankle[i].z - pa[i].z).length();
                        if hero.anim.learned_on {
                            // It rolls over the heel, then the ball of the foot.
                            d = d.min(st.ball[i].distance(ball[i]));
                        }
                        let d0 = Vec2::new(st.ankle_anim[i].x - pb[i].x, st.ankle_anim[i].z - pb[i].z).length();
                        r.slide += d;
                        r.slide_max = r.slide_max.max(d);
                        r.slide_anim += d0;
                        r.slide_n += 1;
                    }
                }
            }
        }
        r.steps = st.steps;
        ball = st.ball;
        prev = Some((st.ankle, st.ankle_anim, st.planted));
    }
    let k = r.planted_n.max(1) as f32;
    r.sole /= k;
    r.sole_anim /= k;
    let k = r.slide_n.max(1) as f32;
    r.slide /= k;
    r.slide_anim /= k;
    r
}

fn report(name: &str, r: &Run) {
    eprintln!(
        "[motion] {name:<14} sole |err| mean {:5.1} mm (max {:5.1}, authored {:5.1})  planted slide {:5.2} mm/frame (max {:5.2}, authored {:5.2})  steps {}",
        r.sole * 1e3,
        r.sole_max * 1e3,
        r.sole_anim * 1e3,
        r.slide * 1e3,
        r.slide_max * 1e3,
        r.slide_anim * 1e3,
        r.steps
    );
}

#[test]
fn feet_stay_planted_on_flat_sloped_and_stepped_ground() {
    if crate::play::asset_root().is_none() || crate::play::models::hero_asset().is_none() {
        return;
    }
    // the sole offset: the model's own ankle height over its sole vs the procedural rig's
    let hero = Hero::andreas();
    let b = hero.body_model.as_ref().unwrap();
    let rig_ankle = hero.ch.sk.bind[crate::play::hero::rig::L_FOOT].y;
    for f in b.grounding.feet.iter().flatten() {
        eprintln!("[motion] sole: model ankle {:.3} m over its sole (bind, scaled), procedural rig ankle {:.3} m", f.ankle_height * b.scale, rig_ankle);
    }
    let flat = Ground { slope: Vec2::ZERO, riser: 0.0 };
    let slope = Ground { slope: Vec2::new(0.12, 0.22), riser: 0.0 };
    let stairs = Ground { slope: Vec2::ZERO, riser: 0.17 };
    let cases = [
        ("idle flat", drive(&flat, 0.0, 0.0, 4.0, 1.0, Vec3::ZERO)),
        ("walk flat", drive(&flat, 1.4, 0.0, 4.0, 1.5, Vec3::ZERO)),
        ("run flat", drive(&flat, 4.5, 0.0, 4.0, 1.5, Vec3::ZERO)),
        ("turn in place", drive(&flat, 0.0, 1.6, 4.0, 1.0, Vec3::ZERO)),
        ("idle slope", drive(&slope, 0.0, 0.0, 3.0, 1.0, Vec3::ZERO)),
        ("walk slope", drive(&slope, 1.4, 0.0, 4.0, 1.5, Vec3::ZERO)),
        ("idle stairs", drive(&stairs, 0.0, 0.0, 3.0, 1.0, Vec3::new(0.0, 0.0, 0.16))),
    ];
    for (n, r) in &cases {
        report(n, r);
    }
    let get = |n: &str| &cases.iter().find(|c| c.0 == n).unwrap().1;
    for n in ["idle flat", "idle slope", "walk flat", "walk slope", "run flat"] {
        let r = get(n);
        assert!(r.planted_n > 30, "{n}: feet never planted");
        assert!(r.sole < 0.012, "{n}: planted soles {:.1} mm off the ground", r.sole * 1e3);
    }
    for n in ["idle flat", "walk flat", "walk slope", "turn in place"] {
        let r = get(n);
        assert!(r.slide < 0.002, "{n}: planted feet slide {:.2} mm/frame", r.slide * 1e3);
    }
    assert!(get("turn in place").steps >= 4, "turning in place must shuffle the feet");
    assert!(get("idle flat").steps <= 1, "standing still must not shuffle");
}

#[test]
fn the_learned_motion_keeps_the_imported_hero_planted() {
    use crate::play::hero::learned::Learned;
    use foreplay_motion::own::{database, Style};
    if crate::play::asset_root().is_none() || crate::play::models::hero_asset().is_none() {
        return;
    }
    let db = std::sync::Arc::new(database(&Style::confident()));
    let flat = Ground { slope: Vec2::ZERO, riser: 0.0 };
    let slope = Ground { slope: Vec2::new(0.12, 0.22), riser: 0.0 };
    let side = std::f32::consts::FRAC_PI_2;
    for (name, world, speed, way, turn) in [
        ("stand", &flat, 0.0, 0.0, 0.0),
        ("walk", &flat, 1.4, 0.0, 0.0),
        ("walk slope", &slope, 1.4, 0.0, 0.0),
        ("run", &flat, 4.5, 0.0, 0.0),
        ("side steps", &flat, 1.4, side, 0.0),
        ("backing up", &flat, 1.4, 2.0 * side, 0.0),
        ("turn in place", &flat, 0.0, 0.0, 1.6),
    ] {
        let mut hero = Hero::andreas();
        hero.anim.learned = Learned::new(db.clone(), &hero.ch.sk);
        assert!(hero.anim.learned.is_some());
        let r = drive_hero(hero, world, speed, way, turn, 4.0, 1.5, Vec3::ZERO);
        report(name, &r);
        assert!(r.planted_n > 10, "{name}: feet never planted");
        assert!(r.sole < 0.005, "{name}: planted soles {:.1} mm off the ground", r.sole * 1e3);
        assert!(r.slide < 0.002, "{name}: planted feet slide {:.2} mm/frame", r.slide * 1e3);
    }
}
