use super::*;
use crate::testworld::{Pool, SolidBox, TestWorld};
use crate::waves::{SurfSet, SurfWaveParams};

fn run(a: &mut Avatar, w: &TestWorld, secs: f32, t0: &mut f32, mut f: impl FnMut(&Avatar, f32) -> AvatarInput) {
    let n = (secs * 120.0).round() as usize;
    for _ in 0..n {
        let inp = f(a, *t0);
        a.step_120hz(&inp, w, *t0);
        *t0 += SIM_DT;
    }
}

fn fwd(mv: Vec2) -> AvatarInput {
    AvatarInput { mv, ..Default::default() }
}

#[test]
fn walks_up_a_22_degree_slope_and_follows_the_ground() {
    let w = TestWorld::with_ground(|_, z| 0.4 * z.max(0.0));
    let mut a = Avatar::new(Vec3::new(0.0, 0.0, -2.0), 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 6.0, &mut t, |_, _| fwd(Vec2::Y));
    assert!(a.pos.z > 15.0, "z {}", a.pos.z);
    assert!((a.pos.y - 0.4 * a.pos.z).abs() < 0.05, "glued to slope {:?}", a.pos);
    assert!(a.grounded);
}

#[test]
fn cannot_walk_up_a_cliff() {
    let w = TestWorld::with_ground(|_, z| 2.5 * (z - 3.0).max(0.0));
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 4.0, &mut t, |_, _| AvatarInput { mv: Vec2::Y, sprint: true, ..Default::default() });
    assert!(a.pos.z < 3.6 && a.pos.y < 1.5, "climbed a 68 degree cliff: {:?}", a.pos);
}

#[test]
fn cannot_walk_through_a_house_but_slides_along_it() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox { min: Vec3::new(-6.0, 0.0, 5.0), max: Vec3::new(6.0, 7.0, 15.0) });
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 4.0, &mut t, |_, _| fwd(Vec2::Y));
    assert!(a.pos.z < 5.0 - 0.3 && a.pos.z > 4.0, "{:?}", a.pos);
    // diagonal input slides along the wall
    run(&mut a, &w, 3.0, &mut t, |_, _| fwd(Vec2::new(1.0, 1.0).normalize()));
    assert!(a.pos.x > 6.0, "slid along the facade {:?}", a.pos);
    assert!(!w.blocked(a.pos, a.tuning.radius * 0.95));
}

#[test]
fn jump_and_double_jump_heights() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 0.2, &mut t, |_, _| AvatarInput::default());
    run(&mut a, &w, 1.2, &mut t, |_, _| AvatarInput { jump: true, ..Default::default() });
    let single = a.peak_height();
    assert!((0.95..1.15).contains(&single), "single jump apex {single}");
    assert!(a.grounded, "landed");
    // jump, release, press again near the apex
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 0.1, &mut t, |_, _| AvatarInput::default());
    run(&mut a, &w, 2.0, &mut t, |a, _| {
        let k = a.mode_time;
        let jump = a.mode == AvatarMode::Walk || (a.mode == AvatarMode::Air && (k < 0.25 || k > 0.3));
        AvatarInput { jump, ..Default::default() }
    });
    let double = a.peak_height();
    assert!(double > 2.2 && double < 3.0, "double jump apex {double}");
}

#[test]
fn vaults_a_waist_high_wall_at_a_run() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox { min: Vec3::new(-5.0, 0.0, 6.0), max: Vec3::new(5.0, 1.0, 6.6) });
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    let mut vaulted = false;
    run(&mut a, &w, 4.0, &mut t, |a, _| {
        vaulted |= a.events().contains(&AvatarEvent::Vaulted);
        AvatarInput { mv: Vec2::Y, sprint: true, ..Default::default() }
    });
    assert!(vaulted);
    assert!(a.pos.z > 8.0, "over the wall {:?}", a.pos);
}

#[test]
fn climbs_a_wall_and_mantles_onto_the_roof() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox { min: Vec3::new(-5.0, 0.0, 3.0), max: Vec3::new(5.0, 4.0, 12.0) });
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    let mut climbed = false;
    let mut on_roof = false;
    run(&mut a, &w, 6.0, &mut t, |a, _| {
        climbed |= a.mode == AvatarMode::Climb;
        on_roof |= a.grounded && (a.pos.y - 4.0).abs() < 0.05 && a.pos.z > 3.0;
        if on_roof {
            return AvatarInput::default();
        }
        AvatarInput { mv: Vec2::Y, jump: a.mode != AvatarMode::Climb && a.pos.z > 2.0 && a.pos.y < 1.0, ..Default::default() }
    });
    assert!(climbed);
    assert!((a.pos.y - 4.0).abs() < 0.05 && a.pos.z > 3.0, "on the roof {:?} {:?}", a.pos, a.mode);
}

#[test]
fn wingsuit_glides_about_2_5_to_1() {
    let w = TestWorld::with_ground(|_, _| -5000.0);
    let mut a = Avatar::new(Vec3::new(0.0, 2000.0, 0.0), 0.0);
    a.mode = AvatarMode::Air;
    a.grounded = false;
    a.vel = Vec3::new(0.0, -5.0, 15.0);
    let mut t = 0.0;
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput { wingsuit: true, ..Default::default() });
    assert_eq!(a.mode, AvatarMode::Wingsuit);
    run(&mut a, &w, 15.0, &mut t, |_, _| AvatarInput::default());
    let p0 = a.pos;
    run(&mut a, &w, 10.0, &mut t, |_, _| AvatarInput::default());
    let d = a.pos - p0;
    let ratio = Vec2::new(d.x, d.z).length() / -d.y;
    assert!((2.3..2.75).contains(&ratio), "glide ratio {ratio}");
    let sp = a.vel.length();
    assert!((18.0..32.0).contains(&sp), "airspeed {sp}");
    // bank right with the stick -> turn right (towards -X when heading +Z)
    run(&mut a, &w, 3.0, &mut t, |_, _| AvatarInput { mv: Vec2::new(-1.0, 0.0), ..Default::default() });
    assert!(a.vel.x < -5.0, "banked turn {:?}", a.vel);
}

/// Launch off a tower top onto a hill and land with a flare.
#[test]
fn wingsuit_launch_flare_and_land() {
    let w = TestWorld::with_ground(|_, z| -0.28 * z.max(0.0));
    let mut w = w;
    w.boxes.push(SolidBox { min: Vec3::new(-2.0, -1.0, -4.0), max: Vec3::new(2.0, 18.0, 0.0) });
    let mut a = Avatar::new(Vec3::new(0.0, 18.0, -2.0), 0.0);
    let mut t = 0.0;
    let mut events = Vec::new();
    run(&mut a, &w, 25.0, &mut t, |a, _| {
        events.extend_from_slice(a.events());
        let agl = a.pos.y - (-0.28 * a.pos.z.max(0.0));
        match a.mode {
            AvatarMode::Walk | AvatarMode::Sprint if a.pos.z < 0.5 => AvatarInput { mv: Vec2::Y, sprint: true, jump: a.pos.z > -0.9, ..Default::default() },
            AvatarMode::Air => AvatarInput { mv: Vec2::Y, wingsuit: a.mode_time > 0.25, ..Default::default() },
            AvatarMode::Wingsuit => AvatarInput { jump: agl < 6.0, ..Default::default() },
            _ => AvatarInput::default(),
        }
    });
    assert!(events.contains(&AvatarEvent::WingsuitOpen), "{events:?}");
    assert!(events.contains(&AvatarEvent::Flare));
    assert!(events.iter().any(|e| matches!(e, AvatarEvent::Landed { .. })), "{events:?}");
    assert!(!events.iter().any(|e| matches!(e, AvatarEvent::Crashed { .. })), "{events:?}");
    assert!(a.pos.z > 60.0, "flew a long way {:?}", a.pos);
    assert!(matches!(a.mode, AvatarMode::Walk | AvatarMode::Crouch | AvatarMode::Slide));
}

#[test]
fn wingsuit_into_the_ground_without_flare_crashes() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::new(0.0, 60.0, 0.0), 0.0);
    a.mode = AvatarMode::Air;
    a.grounded = false;
    a.vel = Vec3::new(0.0, -10.0, 10.0);
    let mut t = 0.0;
    let mut crashed = false;
    run(&mut a, &w, 20.0, &mut t, |a, _| {
        crashed |= a.events().iter().any(|e| matches!(e, AvatarEvent::Crashed { .. }));
        AvatarInput { wingsuit: a.mode == AvatarMode::Air, mv: if a.mode == AvatarMode::Wingsuit { Vec2::Y * 0.6 } else { Vec2::ZERO }, ..Default::default() }
    });
    assert!(crashed);
}

#[test]
fn parachute_pull_and_soft_landing() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::new(0.0, 300.0, 0.0), 0.0);
    a.mode = AvatarMode::Air;
    a.grounded = false;
    a.vel = Vec3::new(0.0, -5.0, 15.0);
    let mut t = 0.0;
    let mut opened = false;
    let mut landed = false;
    run(&mut a, &w, 90.0, &mut t, |a, _| {
        opened |= a.events().contains(&AvatarEvent::ParachuteOpen);
        landed |= a.events().iter().any(|e| matches!(e, AvatarEvent::Landed { .. }));
        let agl = a.pos.y;
        match a.mode {
            AvatarMode::Air => AvatarInput { wingsuit: true, ..Default::default() },
            AvatarMode::Wingsuit => AvatarInput { wingsuit: a.mode_time > 3.0, ..Default::default() },
            AvatarMode::Parachute => AvatarInput { jump: agl < 6.0, ..Default::default() },
            _ => AvatarInput::default(),
        }
    });
    assert!(opened && landed);
    assert!(a.health > 99.0, "health {}", a.health);
}

#[test]
fn swimmer_floats_with_head_out_and_rides_the_current() {
    let mut w = TestWorld::with_ground(|_, _| -4.0);
    w.pools.push(Pool { min: Vec2::splat(-100.0), max: Vec2::splat(100.0), level: 0.0, flow: Vec2::new(0.8, 0.0) });
    let mut a = Avatar::new(Vec3::new(0.0, 3.0, 0.0), 0.0);
    a.mode = AvatarMode::Air;
    a.grounded = false;
    let mut t = 0.0;
    run(&mut a, &w, 5.0, &mut t, |_, _| AvatarInput::default());
    assert_eq!(a.mode, AvatarMode::Swim);
    let head = a.pos.y + a.tuning.height;
    assert!(head > 0.2 && head < 0.6, "head {head}");
    assert!(a.pos.x > 2.0, "drifted with the flow {:?}", a.pos);
    // dive, hold breath, come back up
    let b0 = a.breath;
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput { crouch: true, ..Default::default() });
    run(&mut a, &w, 2.0, &mut t, |_, _| AvatarInput { crouch: true, ..Default::default() });
    assert_eq!(a.mode, AvatarMode::Dive);
    assert!(a.pos.y < -2.0 && a.breath < b0 - 1.5, "{:?} breath {}", a.pos, a.breath);
    run(&mut a, &w, 6.0, &mut t, |_, _| AvatarInput { jump: true, ..Default::default() });
    assert_eq!(a.mode, AvatarMode::Swim);
}

#[test]
fn wades_out_of_the_water_onto_a_beach() {
    let mut w = TestWorld::with_ground(|_, z| -3.0 + 0.15 * z);
    w.sea = true;
    let mut a = Avatar::new(Vec3::new(0.0, -1.4, 0.0), 0.0);
    a.mode = AvatarMode::Swim;
    let mut t = 0.0;
    run(&mut a, &w, 25.0, &mut t, |_, _| fwd(Vec2::Y));
    assert!(matches!(a.mode, AvatarMode::Walk | AvatarMode::Sprint), "{:?} {:?}", a.mode, a.pos);
    assert!(a.pos.y > 0.0);
}

fn surf_world() -> TestWorld {
    let mut w = TestWorld::with_ground(|_, z| 0.035 * z);
    w.sea = true;
    let p = SurfWaveParams { beach: Vec2::ZERO, dir: Vec2::new(0.0, -1.0), ..Default::default() };
    w.surf = Some(SurfSet::new(p, |s| s * 0.035));
    w
}

#[test]
fn surfer_catches_pops_up_and_rides_more_than_5_s() {
    let w = surf_world();
    let set = w.surf.clone().unwrap();
    let p = set.params;
    // sit outside the break, a little down the line from the peak
    let l = p.peak + 15.0;
    let s = set.break_line(l) + 10.0;
    let start = p.beach + p.dir * s + Vec2::new(-p.dir.y, p.dir.x) * l;
    let mut a = Avatar::new(Vec3::new(start.x, -1.4, start.y), 0.0);
    a.mode = AvatarMode::Swim;
    let mut t = 3.0;
    run(&mut a, &w, 0.1, &mut t, |_, _| AvatarInput { surf: true, ..Default::default() });
    assert_eq!(a.mode, AvatarMode::Paddle);
    let shore = -p.dir;
    let line = Vec2::new(-p.dir.y, p.dir.x);
    let mut best = 0.0f32;
    let mut cur = 0.0f32;
    let mut popped = false;
    let mut t_paddle = 0.0;
    let mut top_speed = 0.0f32;
    run(&mut a, &w, 40.0, &mut t, |a, t| {
        if a.mode == AvatarMode::Surf {
            top_speed = top_speed.max(a.board.as_ref().map_or(0.0, |b| b.speed()));
            cur += SIM_DT;
            best = best.max(cur);
        } else {
            cur = 0.0;
        }
        popped |= a.events().contains(&AvatarEvent::PopUp);
        let b = a.board.as_ref();
        match a.mode {
            AvatarMode::Paddle => {
                // wait for a crest ~10 m outside, then paddle hard for the beach
                let (bs, _) = set.local(a.pos.x, a.pos.z);
                let crest = set.next_crest_s(bs, t);
                let go = crest - bs < 14.0 || t_paddle > 0.0;
                if go {
                    t_paddle += SIM_DT;
                }
                let caught = b.is_some_and(|b| b.caught());
                AvatarInput { mv: if go { shore } else { Vec2::ZERO }, surf: caught && a.mode_time > 0.5, ..Default::default() }
            }
            AvatarMode::Surf => {
                // trim: run down the line, drop towards the beach when the face flattens
                let ws = w.water_at(a.pos, t).unwrap();
                let down = Vec2::new(ws.normal.x, ws.normal.z);
                let k = if down.dot(shore) > 0.12 { 0.35 } else { 1.6 };
                AvatarInput { mv: (shore * k + line).normalize(), pump: ((t * 2.2) as i32) % 2 == 0, ..Default::default() }
            }
            _ => AvatarInput::default(),
        }
    });
    assert!(popped, "never popped up");
    assert!(best > 5.0, "longest ride {best} s");
    assert!(top_speed > 7.0, "planing speed on the face {top_speed}");
}

#[test]
fn avatar_sim_is_deterministic() {
    let go = || {
        let mut w = TestWorld::with_ground(|x, z| 0.1 * x + 0.05 * (z * 0.3).sin());
        w.boxes.push(SolidBox { min: Vec3::new(3.0, -5.0, 6.0), max: Vec3::new(8.0, 3.0, 9.0) });
        let mut a = Avatar::new(Vec3::new(0.0, 0.0, 0.0), 0.0);
        let mut t = 0.0;
        run(&mut a, &w, 8.0, &mut t, |a, t| AvatarInput {
            mv: Vec2::new((t * 0.7).sin(), 1.0).normalize(),
            sprint: t > 2.0,
            jump: ((t * 3.0) as i32) % 4 == 0,
            crouch: a.mode == AvatarMode::Sprint && t > 5.0,
            ..Default::default()
        });
        a.digest()
    };
    assert_eq!(go(), go());
}

#[test]
fn jetpack_lights_hovers_climbs_and_lands() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    // tap J then hold jump: climb
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput { jetpack: true, ..Default::default() });
    assert_eq!(a.mode, AvatarMode::Jetpack);
    run(&mut a, &w, 2.0, &mut t, |_, _| AvatarInput { jump: true, ..Default::default() });
    assert!(a.pos.y > 8.0, "climbed {:?}", a.pos);
    // hands off: hover holds height within a metre over 2 s
    run(&mut a, &w, 1.0, &mut t, |_, _| AvatarInput::default());
    let y0 = a.pos.y;
    run(&mut a, &w, 2.0, &mut t, |_, _| AvatarInput::default());
    assert!((a.pos.y - y0).abs() < 1.0, "hover drift {} -> {}", y0, a.pos.y);
    // strafe forward with boost: cruise speed is capped by drag
    run(&mut a, &w, 3.0, &mut t, |_, _| AvatarInput { mv: Vec2::Y, sprint: true, ..Default::default() });
    let sp = flat(a.vel).length();
    assert!(sp > 12.0 && sp < 32.0, "boost cruise {sp}");
    // crouch: sink and touch down softly, back on foot
    run(&mut a, &w, 12.0, &mut t, |a, _| AvatarInput { crouch: a.mode == AvatarMode::Jetpack, ..Default::default() });
    assert!(a.grounded && a.mode != AvatarMode::Jetpack, "landed {:?} {:?}", a.mode, a.pos);
    assert!(a.pos.y.abs() < 0.05);
}

#[test]
fn jetpack_flames_out_and_refuels_on_the_ground() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput { jetpack: true, ..Default::default() });
    let mut empty = false;
    for _ in 0..(20 * 120) {
        a.step_120hz(&AvatarInput { jump: true, ..Default::default() }, &w, t);
        t += SIM_DT;
        empty |= a.events().contains(&AvatarEvent::JetpackEmpty);
        if empty { break; }
    }
    assert!(empty, "never ran dry, fuel {}", a.jetpack.fuel);
    assert_eq!(a.mode, AvatarMode::Air);
    // fall, land, wait: tank refills
    run(&mut a, &w, 20.0, &mut t, |_, _| AvatarInput::default());
    assert!(a.grounded);
    assert!(a.jetpack.fuel > 0.99, "fuel {}", a.jetpack.fuel);
}

#[test]
fn jetpack_press_again_cuts_the_engine() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput { jetpack: true, ..Default::default() });
    run(&mut a, &w, 1.5, &mut t, |_, _| AvatarInput { jump: true, ..Default::default() });
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput::default());
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput { jetpack: true, ..Default::default() });
    assert_eq!(a.mode, AvatarMode::Air);
}
