//! Deterministic 120 Hz skate tests on a flat test world and on the island.

use super::*;
use crate::play::world::{skate_spot, test_layout, IslandWorld, SkateSpot};
use foreplay_gameplay::testworld::TestWorld;
use foreplay_physics::skate_v2::GrindRail;
use std::sync::Arc;

/// The floors of a test world that lives as long as the tests.
fn floors_of(w: &'static (dyn WorldQuery + Sync)) -> Floors {
    Arc::new(move |p| w.ground_below(p))
}

fn keep(w: TestWorld) -> &'static TestWorld {
    Box::leak(Box::new(w))
}

fn flat_spot(rails: Vec<GrindRail>) -> Arc<SkateSpot> {
    let n = rails.len();
    Arc::new(SkateSpot {
        stands: bevy_math::Mat4::IDENTITY,
        center: Vec3::ZERO,
        run: Vec2::Y,
        ledges: Vec::new(),
        kickers: Vec::new(),
        rails,
        rail_names: vec!["test"; n],
        mesh: Arc::new(crate::mesh::Mesh::new()),
    })
}

struct Run {
    s: SkateSession,
    w: &'static (dyn WorldQuery + Sync),
    spot: Arc<SkateSpot>,
    t: f32,
    log: Vec<SkateEvent>,
    modes: Vec<AvatarMode>,
}

impl Run {
    fn new(w: &'static (dyn WorldQuery + Sync), spot: &Arc<SkateSpot>, feet: Vec3, yaw: f32, speed: f32) -> Self {
        let fwd = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        Self { s: SkateSession::new(feet, yaw, fwd * speed, spot, floors_of(w)), w, spot: spot.clone(), t: 0.0, log: Vec::new(), modes: Vec::new() }
    }
    fn go(&mut self, secs: f32, c: SkateControls) {
        for _ in 0..(secs * 120.0).round() as u32 {
            self.t += DT;
            self.s.step(&c, self.w, &self.spot, self.t);
            self.log.extend(self.s.events.iter().copied());
            self.modes.push(self.s.mode());
        }
    }
    /// Run until `f` holds (at most `secs`).
    fn until(&mut self, secs: f32, c: SkateControls, f: impl Fn(&SkateSession) -> bool) -> bool {
        for _ in 0..(secs * 120.0).round() as u32 {
            if f(&self.s) {
                return true;
            }
            self.go(1.0 / 120.0, c);
        }
        f(&self.s)
    }
    fn popped(&self) -> Vec<SkateTrick> {
        self.log.iter().filter_map(|e| if let SkateEvent::Popped(t) = e { Some(*t) } else { None }).collect()
    }
    fn landed(&self) -> Vec<SkateTrick> {
        self.log.iter().filter_map(|e| if let SkateEvent::Landed(t) = e { Some(*t) } else { None }).collect()
    }
    fn bailed(&self) -> bool {
        self.log.contains(&SkateEvent::Bailed)
    }
}

const PUSH: SkateControls = SkateControls { mv: Vec2::new(0.0, 1.0), pop: false, powerslide: false, manual: false, revert: false, grab: false, mouse_stick: false, look: Vec2::ZERO };
const COAST: SkateControls = SkateControls { mv: Vec2::ZERO, ..PUSH };

fn with(mv: Vec2, pop: bool) -> SkateControls {
    SkateControls { mv, pop, ..COAST }
}

/// Load the tail for `load` s, release with `dir` held, then ride it out.
fn pop(r: &mut Run, load: f32, dir: Vec2) {
    r.go(load, with(Vec2::ZERO, true));
    r.go(1.0 / 120.0, with(dir, false));
    r.go(0.05, with(dir, false));
}

#[test]
fn pushes_up_to_speed_deterministically() {
    let w = keep(TestWorld::flat());
    let spot = flat_spot(Vec::new());
    let play = || {
        let mut r = Run::new(w, &spot, Vec3::ZERO, 0.0, 0.0);
        r.go(1.0, PUSH);
        let v1 = r.s.speed();
        r.go(3.0, PUSH);
        (v1, r.s.speed(), r.s.rig.state_digest(), r.s.feet())
    };
    let (v1, v4, d1, p) = play();
    let (_, _, d2, _) = play();
    println!("push: {v1:.2} m/s after 1 s, {v4:.2} m/s after 4 s, at {p}");
    assert!(v1 > 2.0 && v1 < 9.0, "1 s of pushing: {v1}");
    assert!(v4 > 8.5 && v4 <= 14.5, "4 s of pushing: {v4}");
    assert!(p.z > 20.0 && p.x.abs() < 0.1, "rolls straight along +Z: {p}");
    assert_eq!(d1, d2, "same inputs, same rig state");
    // carving turns the heading; S brakes to a stop
    let mut r = Run::new(w, &spot, Vec3::ZERO, 0.0, 6.0);
    r.go(1.0, with(Vec2::new(1.0, 0.0), false));
    assert!(r.s.rig.rider_yaw < -0.5, "D carves right (yaw {})", r.s.rig.rider_yaw);
    r.go(2.5, with(Vec2::new(0.0, -1.0), false));
    assert!(r.s.speed() < 0.3, "S brakes: {}", r.s.speed());
}

#[test]
fn ollie_height_and_landing() {
    let w = keep(TestWorld::flat());
    let spot = flat_spot(Vec::new());
    let mut r = Run::new(w, &spot, Vec3::ZERO, 0.0, 5.0);
    r.go(0.3, COAST);
    pop(&mut r, 0.25, Vec2::ZERO);
    assert!(r.until(2.0, COAST, |s| s.grounded()));
    let h = r.s.last_air_height;
    println!("ollie: {h:.2} m, events {:?}", r.log);
    assert_eq!(r.popped(), vec![SkateTrick::Ollie]);
    assert_eq!(r.landed(), vec![SkateTrick::Ollie]);
    assert!(h > 0.6 && h < 2.6, "ollie height {h}");
    // a longer crouch-load pops higher
    let mut r2 = Run::new(w, &spot, Vec3::ZERO, 0.0, 5.0);
    r2.go(0.3, COAST);
    pop(&mut r2, 0.45, Vec2::ZERO);
    assert!(r2.until(2.0, COAST, |s| s.grounded()));
    assert!(r2.s.last_air_height > h + 0.1, "loaded pop {} vs quick {h}", r2.s.last_air_height);
}

#[test]
fn flip_tricks_land_clean() {
    let w = keep(TestWorld::flat());
    let spot = flat_spot(Vec::new());
    for (dir, want) in [
        (Vec2::new(-1.0, 0.0), SkateTrick::Kickflip),
        (Vec2::new(1.0, 0.0), SkateTrick::Heelflip),
        (Vec2::new(0.0, -1.0), SkateTrick::PopShuvit),
        (Vec2::new(-1.0, -1.0), SkateTrick::Treflip),
    ] {
        let mut r = Run::new(w, &spot, Vec3::ZERO, 0.0, 5.0);
        r.go(0.2, COAST);
        pop(&mut r, 0.3, dir);
        let mut flipped = false;
        for _ in 0..240 {
            r.go(1.0 / 120.0, COAST);
            flipped |= !r.s.rig.board.board_caught;
            if r.s.grounded() {
                break;
            }
        }
        println!("{want:?}: popped {:?} landed {:?} bail {}", r.popped(), r.landed(), r.bailed());
        assert_eq!(r.popped(), vec![want]);
        assert!(flipped, "{want:?}: the board spins free under the feet");
        assert_eq!(r.landed(), vec![want], "{want:?} lands");
        assert!(!r.bailed());
        let line = r.s.hud_line().expect("trick line").0;
        assert!(line.contains(trick_name(want)), "{line}");
    }
}

#[test]
fn grinds_a_rail_for_over_a_second() {
    let w = keep(TestWorld::flat());
    let rail = GrindRail::polyline(vec![Vec3::new(0.0, 0.5, 6.0), Vec3::new(0.0, 0.5, 40.0)], 0.04, 0.45);
    let spot = flat_spot(vec![rail]);
    let mut r = Run::new(w, &spot, Vec3::new(0.0, 0.0, -4.0), 0.0, 0.0);
    r.until(3.0, PUSH, |s| s.speed() > 6.0);
    r.until(3.0, COAST, |s| s.feet().z > 3.2);
    pop(&mut r, 0.2, Vec2::ZERO);
    let mut started = None;
    r.until(3.0, COAST, |s| s.mode() == AvatarMode::Grind);
    if r.s.mode() == AvatarMode::Grind {
        started = Some(r.t);
    }
    r.until(6.0, COAST, |s| s.mode() != AvatarMode::Grind);
    println!("grind: {:.2} s, events {:?}, line {:?}", r.s.grind_secs, r.log, r.s.hud_line());
    assert!(started.is_some(), "landed on the rail");
    assert!(r.log.contains(&SkateEvent::GrindStart(SkateTrick::FiftyFiftyGrind)));
    assert!(r.s.grind_secs > 1.0, "grind lasted {} s", r.s.grind_secs);
    assert!(!r.bailed(), "kept the balance");
    let (line, pts, _) = r.s.hud_line().expect("line");
    assert!(line.starts_with("OLLIE to 50-50 GRIND"), "{line}");
    assert!(pts > 300);
}

#[test]
fn powerslide_scrubs_speed() {
    let w = keep(TestWorld::flat());
    let spot = flat_spot(Vec::new());
    let mut coast = Run::new(w, &spot, Vec3::ZERO, 0.0, 9.0);
    coast.go(1.0, COAST);
    let mut slide = Run::new(w, &spot, Vec3::ZERO, 0.0, 9.0);
    slide.go(1.0, SkateControls { powerslide: true, ..COAST });
    println!("1 s: coast {:.2} m/s, powerslide {:.2} m/s", coast.s.speed(), slide.s.speed());
    assert!(coast.s.speed() > 7.0);
    assert!(slide.s.speed() < coast.s.speed() - 3.0, "slide {} coast {}", slide.s.speed(), coast.s.speed());
    assert!(slide.s.anim(0.0).board.expect("board").slide > 0.5, "the deck swings across");
}

#[test]
fn a_wall_at_speed_bails_then_gets_up() {
    let mut w = TestWorld::flat();
    w.boxes.push(foreplay_gameplay::testworld::SolidBox { min: Vec3::new(-5.0, -1.0, 13.0), max: Vec3::new(5.0, 3.0, 14.0) });
    let w = keep(w);
    let spot = flat_spot(Vec::new());
    let mut r = Run::new(w, &spot, Vec3::ZERO, 0.0, 9.0);
    pop(&mut r, 0.25, Vec2::ZERO);
    r.until(2.0, COAST, |s| s.is_bailed());
    println!("bail: events {:?}", r.log);
    assert!(r.bailed(), "a wall at 9 m/s bails");
    assert!(r.s.rider(1.0).is_none(), "the tumble has its own body");
    assert!(r.s.anim(0.0).board.expect("board").bail >= 0.0);
    let (line, _, state) = r.s.hud_line().expect("lost line");
    assert_eq!(state, -1, "{line}");
    r.until(3.0, COAST, |s| !s.is_bailed());
    assert!(r.log.contains(&SkateEvent::GotUp));
    assert_eq!(r.s.rig.state, SkateState::Rolling);
    r.s.rig.reset_from_bail(Vec3::ZERO, std::f32::consts::PI);
    r.go(1.0, PUSH);
    assert!(r.s.speed() > 2.0, "back on the board");
}

#[test]
fn a_low_box_stops_the_board_and_the_player_runs_on() {
    for speed in [4.4, 9.0] {
        let mut w = TestWorld::flat();
        w.boxes.push(foreplay_gameplay::testworld::SolidBox { min: Vec3::new(-5.0, -1.0, 5.0), max: Vec3::new(5.0, 0.35, 30.0) });
        let w = keep(w);
        let spot = flat_spot(Vec::new());
        let mut r = Run::new(w, &spot, Vec3::ZERO, 0.0, speed);
        assert!(r.until(2.0, COAST, |s| s.is_bailed()), "{speed} m/s: {:?}", r.log);
        let mut was = r.s.feet();
        for _ in 0..600 {
            r.go(1.0 / 120.0, COAST);
            let rider = r.s.rider(1.0).expect("legs, not a tumble");
            let feet = r.s.feet();
            assert!(rider.pose().pos.iter().all(|p| p.is_finite()));
            assert!((feet - was).with_y(0.0).length() < speed * 1.2 / 120.0, "moved {was} to {feet}");
            was = feet;
            if r.log.contains(&SkateEvent::OnFoot) {
                break;
            }
        }
        println!("{speed} m/s: stands at {was} facing {:.2}, board at {}", r.s.yaw(), r.s.rig.board.position);
        assert!(r.log.contains(&SkateEvent::OnFoot), "{:?}", r.log);
        assert!((was.y - 0.35).abs() < 0.02 && was.z > 6.0, "on the box: {was}");
        assert!(r.s.rig.board.position.z < 5.3, "the board stays at the edge");
    }
}

/// Up the end wall of the park with W held, a grab and a turn in the air, and back down.
#[test]
fn the_park_throws_the_player_into_the_air_and_catches_them() {
    let lay = test_layout();
    let w: &'static IslandWorld = Box::leak(Box::new(IslandWorld::new(lay)));
    let spot = skate_spot(lay);
    let park = lay.skatepark.as_ref().unwrap();
    // across the bottom of the deep bowl, straight at its wall
    let (c, radius) = park.park.shape.circles[0];
    let from = c + Vec2::new(0.0, radius * 0.2) + Vec2::new(park.origin.x, park.origin.z);
    let feet = Vec3::new(from.x, lay.ground(from.x, from.y), from.y);
    let mut r = Run::new(w, &spot, feet, 0.0, 9.5);
    let lip = park.origin.y;
    let (mut top, mut air, mut grabbed, mut worst) = (0.0f32, 0, 0, 0.0f32);
    let person = foreplay_people::Person::new(&foreplay_people::PersonRecipe::man(4, 1.80, 74.0)).unwrap();
    let mut body = foreplay_skate::SkaterBody::new(&person).unwrap();
    let clock = std::time::Instant::now();
    for _ in 0..480 {
        let up = r.s.rig.state == SkateState::Airborne;
        r.go(1.0 / 120.0, SkateControls { mv: Vec2::new(if up { 1.0 } else { 0.0 }, 0.0), pop: up, ..COAST });
        if up {
            air += 1;
            top = top.max(r.s.feet().y - lip);
            grabbed += u32::from(r.s.rig.grab == Some(SkateGrab::Indy));
        }
        if let Some(b) = r.s.rider(1.0) {
            body.bones(&b);
            for a in body.ankles() {
                assert!(a.is_human(), "{a:?}");
                worst = worst.max(a.up.abs()).max(a.roll.abs()).max(a.twist.abs());
            }
        }
        if air > 0 && !up && r.s.rig.since_landing_s > 0.5 {
            break;
        }
    }
    println!("air {air} ticks, {top:.2} m over the lip, grab {grabbed}, ankles {:.0}°, {:.2} ms a tick, {:?}", worst.to_degrees(), clock.elapsed().as_secs_f32() * 1000.0 / r.modes.len() as f32, r.log);
    assert!(!r.bailed());
    assert!(air > 50 && top > 0.5, "{air} ticks, {top} m");
    assert!(grabbed > 25);
    assert!(r.s.grounded());
}

#[test]
fn manual_holds_and_scores() {
    let w = keep(TestWorld::flat());
    let spot = flat_spot(Vec::new());
    let mut r = Run::new(w, &spot, Vec3::ZERO, 0.0, 6.0);
    r.go(1.2, SkateControls { manual: true, ..COAST });
    assert_eq!(r.s.rig.state, SkateState::Manual);
    assert!(r.s.anim(0.0).board.expect("b").pitch > 0.15, "nose up");
    r.go(0.2, COAST);
    let line = r.s.hud_line().expect("line").0;
    assert!(line.starts_with("MANUAL 1."), "{line}");
}

#[test]
fn grass_slows_the_board() {
    let w = keep(TestWorld::flat());
    let mut g = TestWorld::flat();
    g.surface = Surface::Grass;
    let g = keep(g);
    let spot = flat_spot(Vec::new());
    let mut paved = Run::new(w, &spot, Vec3::ZERO, 0.0, 8.0);
    paved.go(1.5, COAST);
    let mut grass = Run::new(g, &spot, Vec3::ZERO, 0.0, 8.0);
    grass.go(1.5, COAST);
    println!("1.5 s coast: paved {:.2}, grass {:.2}", paved.s.speed(), grass.s.speed());
    assert!(grass.s.speed() < paved.s.speed() * 0.2);
}

// ------------------------------------------------------------------ island

#[test]
fn island_has_rails_and_a_spot() {
    let lay = test_layout();
    let spot = skate_spot(lay);
    let count = |n: &str| spot.rail_names.iter().filter(|k| **k == n).count();
    println!(
        "rails {}: bridge {} boardwalk railing {} boardwalk bench {} plaza bench {} fountain {} spot {}",
        spot.rails.len(),
        count("bridge parapet"),
        count("boardwalk railing"),
        count("boardwalk bench"),
        count("plaza bench"),
        count("fountain rim"),
        count("spot ledge") + count("spot flat bar")
    );
    assert!(count("bridge parapet") >= 2 && count("boardwalk railing") >= 2 && count("plaza bench") >= 1);
    assert_eq!(count("fountain rim"), 1);
    assert_eq!(count("spot ledge") + count("spot flat bar"), 3);
    assert!(spot.rails.iter().all(|r| r.points.len() >= 2 && r.points.iter().all(|p| p.is_finite())));
    // the spot sits on the plaza floor and is reachable
    let w: &'static IslandWorld = Box::leak(Box::new(IslandWorld::new(lay)));
    let c = spot.center;
    assert!((c.y - w.height(c.x, c.z)).abs() < 0.3, "spot on the ground {c}");
    assert!(!w.blocked(c + Vec3::Y * 0.1, 0.3), "spot not inside a building");
}

#[test]
fn island_kicker_launches_and_lands() {
    let lay = test_layout();
    let w: &'static IslandWorld = Box::leak(Box::new(IslandWorld::new(lay)));
    let spot = skate_spot(lay);
    let run = spot.run;
    let k = spot.kickers[0];
    let start = k.origin - Vec3::new(run.x, 0.0, run.y) * 4.0;
    let feet = Vec3::new(start.x, w.height(start.x, start.z), start.z);
    let mut r = Run::new(w, &spot, feet, run.x.atan2(run.y), 7.0);
    let mut air = 0;
    let mut peak = f32::MIN;
    for _ in 0..360 {
        r.go(1.0 / 120.0, COAST);
        if r.s.rig.state == SkateState::Airborne {
            air += 1;
            peak = peak.max(r.s.rig.board.position.y - k.origin.y);
        }
    }
    println!("kicker: {air} airborne ticks, peak {peak:.2} m, events {:?}, {:.1?}", r.log, r.s.speed());
    assert!(air > 20, "the lip throws the board into the air");
    assert!(!r.bailed());
    assert!(r.s.grounded());
}

#[test]
fn island_grinds_a_bridge_parapet() {
    let lay = test_layout();
    let w: &'static IslandWorld = Box::leak(Box::new(IslandWorld::new(lay)));
    let spot = skate_spot(lay);
    let (c, yaw, _span) = lay.bridges[0];
    let along = bevy_math::Quat::from_rotation_y(yaw) * Vec3::Z;
    let side = Vec3::new(along.z, 0.0, -along.x);
    // on the deck as close to the parapet as the body fits, rolling along the bridge
    let p = c + side * 3.58 - along * 12.0;
    let feet = Vec3::new(p.x, w.ground_below(p + Vec3::Y * 2.0), p.z);
    assert!((feet.y - c.y).abs() < 0.2, "on the deck ({} vs {})", feet.y, c.y);
    let mut r = Run::new(w, &spot, feet, along.x.atan2(along.z), 7.0);
    r.go(0.3, COAST);
    pop(&mut r, 0.35, Vec2::ZERO);
    r.until(2.0, COAST, |s| s.mode() == AvatarMode::Grind);
    r.until(6.0, COAST, |s| s.mode() != AvatarMode::Grind);
    println!("parapet grind {:.2} s, events {:?}", r.s.grind_secs, r.log);
    assert!(r.s.grind_secs > 1.0, "grind {} s", r.s.grind_secs);
    assert!(!r.bailed());
}
