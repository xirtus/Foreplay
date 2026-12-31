use super::*;
use crate::testworld::{Pool, SolidBox, TestWorld};
use crate::waves::{SurfSet, SurfWaveParams};

fn run(
    a: &mut Avatar,
    w: &TestWorld,
    secs: f32,
    t0: &mut f32,
    mut f: impl FnMut(&Avatar, f32) -> AvatarInput,
) {
    let n = (secs * 120.0).round() as usize;
    for _ in 0..n {
        let inp = f(a, *t0);
        a.step_120hz(&inp, w, *t0);
        *t0 += SIM_DT;
    }
}

fn fwd(mv: Vec2) -> AvatarInput {
    AvatarInput {
        mv,
        ..Default::default()
    }
}

#[test]
fn walks_up_a_22_degree_slope_and_follows_the_ground() {
    let w = TestWorld::with_ground(|_, z| 0.4 * z.max(0.0));
    let mut a = Avatar::new(Vec3::new(0.0, 0.0, -2.0), 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 6.0, &mut t, |_, _| fwd(Vec2::Y));
    assert!(a.pos.z > 15.0, "z {}", a.pos.z);
    assert!(
        (a.pos.y - 0.4 * a.pos.z).abs() < 0.05,
        "glued to slope {:?}",
        a.pos
    );
    assert!(a.grounded);
}

#[test]
fn cannot_walk_up_a_cliff() {
    let w = TestWorld::with_ground(|_, z| 2.5 * (z - 3.0).max(0.0));
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 4.0, &mut t, |_, _| AvatarInput {
        mv: Vec2::Y,
        sprint: true,
        ..Default::default()
    });
    assert!(
        a.pos.z < 3.6 && a.pos.y < 1.5,
        "climbed a 68 degree cliff: {:?}",
        a.pos
    );
}

#[test]
fn cannot_walk_through_a_house_but_slides_along_it() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox {
        min: Vec3::new(-6.0, 0.0, 5.0),
        max: Vec3::new(6.0, 7.0, 15.0),
    });
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 4.0, &mut t, |_, _| fwd(Vec2::Y));
    assert!(a.pos.z < 5.0 - 0.3 && a.pos.z > 4.0, "{:?}", a.pos);
    // diagonal input slides along the wall
    run(&mut a, &w, 3.0, &mut t, |_, _| {
        fwd(Vec2::new(1.0, 1.0).normalize())
    });
    assert!(a.pos.x > 6.0, "slid along the facade {:?}", a.pos);
    assert!(!w.blocked(a.pos, a.tuning.radius * 0.95));
}

#[test]
fn jump_and_double_jump_heights() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 0.2, &mut t, |_, _| AvatarInput::default());
    run(&mut a, &w, 1.2, &mut t, |_, _| AvatarInput {
        jump: true,
        ..Default::default()
    });
    let single = a.peak_height();
    assert!((0.95..1.15).contains(&single), "single jump apex {single}");
    assert!(a.grounded, "landed");
    // jump, release, press again near the apex
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 0.1, &mut t, |_, _| AvatarInput::default());
    run(&mut a, &w, 2.0, &mut t, |a, _| {
        let k = a.mode_time;
        let jump =
            a.mode == AvatarMode::Walk || (a.mode == AvatarMode::Air && !(0.25..=0.3).contains(&k));
        AvatarInput {
            jump,
            ..Default::default()
        }
    });
    let double = a.peak_height();
    assert!(double > 2.2 && double < 3.0, "double jump apex {double}");
}

#[test]
fn vaults_a_waist_high_wall_at_a_run() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox {
        min: Vec3::new(-5.0, 0.0, 6.0),
        max: Vec3::new(5.0, 1.0, 6.6),
    });
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    let mut vaulted = false;
    run(&mut a, &w, 4.0, &mut t, |a, _| {
        vaulted |= a.events().contains(&AvatarEvent::Vaulted);
        AvatarInput {
            mv: Vec2::Y,
            sprint: true,
            ..Default::default()
        }
    });
    assert!(vaulted);
    assert!(a.pos.z > 8.0, "over the wall {:?}", a.pos);
}

#[test]
fn climbs_a_wall_and_mantles_onto_the_roof() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox {
        min: Vec3::new(-5.0, 0.0, 3.0),
        max: Vec3::new(5.0, 4.0, 12.0),
    });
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
        AvatarInput {
            mv: Vec2::Y,
            jump: a.mode != AvatarMode::Climb && a.pos.z > 2.0 && a.pos.y < 1.0,
            ..Default::default()
        }
    });
    assert!(climbed);
    assert!(
        (a.pos.y - 4.0).abs() < 0.05 && a.pos.z > 3.0,
        "on the roof {:?} {:?}",
        a.pos,
        a.mode
    );
}

#[test]
fn wingsuit_glides_about_2_5_to_1() {
    let w = TestWorld::with_ground(|_, _| -5000.0);
    let mut a = Avatar::new(Vec3::new(0.0, 2000.0, 0.0), 0.0);
    a.mode = AvatarMode::Air;
    a.grounded = false;
    a.vel = Vec3::new(0.0, -5.0, 15.0);
    let mut t = 0.0;
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput {
        wingsuit: true,
        ..Default::default()
    });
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
    run(&mut a, &w, 3.0, &mut t, |_, _| AvatarInput {
        mv: Vec2::new(-1.0, 0.0),
        ..Default::default()
    });
    assert!(a.vel.x < -5.0, "banked turn {:?}", a.vel);
}

/// Launch off a tower top onto a hill and land with a flare.
#[test]
fn wingsuit_launch_flare_and_land() {
    let w = TestWorld::with_ground(|_, z| -0.28 * z.max(0.0));
    let mut w = w;
    w.boxes.push(SolidBox {
        min: Vec3::new(-2.0, -1.0, -4.0),
        max: Vec3::new(2.0, 18.0, 0.0),
    });
    let mut a = Avatar::new(Vec3::new(0.0, 18.0, -2.0), 0.0);
    let mut t = 0.0;
    let mut events = Vec::new();
    run(&mut a, &w, 25.0, &mut t, |a, _| {
        events.extend_from_slice(a.events());
        let agl = a.pos.y - (-0.28 * a.pos.z.max(0.0));
        match a.mode {
            AvatarMode::Walk | AvatarMode::Sprint if a.pos.z < 0.5 => AvatarInput {
                mv: Vec2::Y,
                sprint: true,
                jump: a.pos.z > -0.9,
                ..Default::default()
            },
            AvatarMode::Air => AvatarInput {
                mv: Vec2::Y,
                wingsuit: a.mode_time > 0.25,
                ..Default::default()
            },
            AvatarMode::Wingsuit => AvatarInput {
                jump: agl < 6.0,
                ..Default::default()
            },
            _ => AvatarInput::default(),
        }
    });
    assert!(events.contains(&AvatarEvent::WingsuitOpen), "{events:?}");
    assert!(events.contains(&AvatarEvent::Flare));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AvatarEvent::Landed { .. })),
        "{events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, AvatarEvent::Crashed { .. })),
        "{events:?}"
    );
    assert!(a.pos.z > 60.0, "flew a long way {:?}", a.pos);
    assert!(matches!(
        a.mode,
        AvatarMode::Walk | AvatarMode::Crouch | AvatarMode::Slide
    ));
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
        crashed |= a
            .events()
            .iter()
            .any(|e| matches!(e, AvatarEvent::Crashed { .. }));
        AvatarInput {
            wingsuit: a.mode == AvatarMode::Air,
            mv: if a.mode == AvatarMode::Wingsuit {
                Vec2::Y * 0.6
            } else {
                Vec2::ZERO
            },
            ..Default::default()
        }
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
        landed |= a
            .events()
            .iter()
            .any(|e| matches!(e, AvatarEvent::Landed { .. }));
        let agl = a.pos.y;
        match a.mode {
            AvatarMode::Air => AvatarInput {
                wingsuit: true,
                ..Default::default()
            },
            AvatarMode::Wingsuit => AvatarInput {
                wingsuit: a.mode_time > 3.0,
                ..Default::default()
            },
            AvatarMode::Parachute => AvatarInput {
                jump: agl < 6.0,
                ..Default::default()
            },
            _ => AvatarInput::default(),
        }
    });
    assert!(opened && landed);
    assert!(a.health > 99.0, "health {}", a.health);
}

/// A canopy touchdown at running pace is taken with a roll and the jumper
/// comes up on their feet.
#[test]
fn parachute_touchdown_rolls_onto_the_feet() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::new(0.0, 120.0, 0.0), 0.0);
    a.mode = AvatarMode::Air;
    a.grounded = false;
    a.vel = Vec3::new(0.0, -5.0, 15.0);
    let mut t = 0.0;
    let mut events = Vec::new();
    let mut max_action = 0.0f32;
    run(&mut a, &w, 60.0, &mut t, |a, _| {
        events.extend_from_slice(a.events());
        let an = a.anim();
        if an.action_id == 6 {
            max_action = max_action.max(an.action);
        }
        match a.mode {
            AvatarMode::Air => AvatarInput {
                wingsuit: true,
                ..Default::default()
            },
            AvatarMode::Wingsuit => AvatarInput {
                wingsuit: a.mode_time > 3.0,
                ..Default::default()
            },
            _ => AvatarInput::default(),
        }
    });
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AvatarEvent::LandingRoll { .. })),
        "{events:?}"
    );
    assert!(max_action > 0.9, "the roll plays through: {max_action}");
    assert!(
        a.roll.is_none() && matches!(a.mode, AvatarMode::Walk) && a.health > 99.0,
        "{:?} {}",
        a.mode,
        a.health
    );
}

#[test]
fn swimmer_floats_with_head_out_and_rides_the_current() {
    let mut w = TestWorld::with_ground(|_, _| -4.0);
    w.pools.push(Pool {
        min: Vec2::splat(-100.0),
        max: Vec2::splat(100.0),
        level: 0.0,
        flow: Vec2::new(0.8, 0.0),
    });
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
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput {
        crouch: true,
        ..Default::default()
    });
    run(&mut a, &w, 2.0, &mut t, |_, _| AvatarInput {
        crouch: true,
        ..Default::default()
    });
    assert_eq!(a.mode, AvatarMode::Dive);
    assert!(
        a.pos.y < -2.0 && a.breath < b0 - 1.5,
        "{:?} breath {}",
        a.pos,
        a.breath
    );
    run(&mut a, &w, 6.0, &mut t, |_, _| AvatarInput {
        jump: true,
        ..Default::default()
    });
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
    assert!(
        matches!(a.mode, AvatarMode::Walk | AvatarMode::Sprint),
        "{:?} {:?}",
        a.mode,
        a.pos
    );
    assert!(a.pos.y > 0.0);
}

fn surf_world() -> TestWorld {
    let mut w = TestWorld::with_ground(|_, z| 0.035 * z);
    w.sea = true;
    let p = SurfWaveParams {
        beach: Vec2::ZERO,
        dir: Vec2::new(0.0, -1.0),
        ..Default::default()
    };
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
    run(&mut a, &w, 0.1, &mut t, |_, _| AvatarInput {
        surf: true,
        ..Default::default()
    });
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
                AvatarInput {
                    mv: if go { shore } else { Vec2::ZERO },
                    surf: caught && a.mode_time > 0.5,
                    ..Default::default()
                }
            }
            AvatarMode::Surf => {
                // trim: run down the line, drop towards the beach when the face flattens
                let ws = w.water_at(a.pos, t).unwrap();
                let down = Vec2::new(ws.normal.x, ws.normal.z);
                let k = if down.dot(shore) > 0.12 { 0.35 } else { 1.6 };
                AvatarInput {
                    mv: (shore * k + line).normalize(),
                    pump: ((t * 2.2) as i32) % 2 == 0,
                    ..Default::default()
                }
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
        w.boxes.push(SolidBox {
            min: Vec3::new(3.0, -5.0, 6.0),
            max: Vec3::new(8.0, 3.0, 9.0),
        });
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

/// Glide in hands-off over flat ground: the pilot flares on their own near
/// the ground, touches down and rolls out of it onto the feet.
#[test]
fn wingsuit_auto_flares_and_rolls_out_of_a_hands_off_landing() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::new(0.0, 80.0, 0.0), 0.0);
    a.mode = AvatarMode::Air;
    a.grounded = false;
    a.vel = Vec3::new(0.0, -5.0, 15.0);
    let mut t = 0.0;
    let mut events = Vec::new();
    let mut rolled_action = false;
    let mut max_flare = 0.0f32;
    let mut slid = false;
    run(&mut a, &w, 30.0, &mut t, |a, _| {
        events.extend_from_slice(a.events());
        max_flare = max_flare.max(a.wing.flare);
        let an = a.anim();
        rolled_action |= an.action_id == 6 && an.action > 0.3;
        slid |= a.mode == AvatarMode::Slide;
        AvatarInput {
            wingsuit: a.mode == AvatarMode::Air,
            ..Default::default()
        }
    });
    eprintln!("{events:?}");
    assert!(events.contains(&AvatarEvent::Flare), "{events:?}");
    assert!(max_flare > 0.6);
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, AvatarEvent::Crashed { .. })),
        "{events:?}"
    );
    // from a full-speed glide it is a belly skid; slower, a roll
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AvatarEvent::LandingRoll { .. }))
            || slid,
        "{events:?}"
    );
    if events
        .iter()
        .any(|e| matches!(e, AvatarEvent::LandingRoll { .. }))
    {
        assert!(rolled_action);
        assert!(
            matches!(a.mode, AvatarMode::Walk | AvatarMode::Sprint)
                && a.roll.is_none()
                && a.health > 99.0
        );
    }
}

#[test]
fn jetpack_lights_hovers_climbs_and_lands() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    // tap J then hold jump: climb
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput {
        jetpack: true,
        ..Default::default()
    });
    assert_eq!(a.mode, AvatarMode::Jetpack);
    run(&mut a, &w, 2.0, &mut t, |_, _| AvatarInput {
        jump: true,
        ..Default::default()
    });
    assert!(a.pos.y > 8.0, "climbed {:?}", a.pos);
    // hands off: hover holds height within a metre over 2 s
    run(&mut a, &w, 1.0, &mut t, |_, _| AvatarInput::default());
    let y0 = a.pos.y;
    run(&mut a, &w, 2.0, &mut t, |_, _| AvatarInput::default());
    assert!(
        (a.pos.y - y0).abs() < 1.0,
        "hover drift {} -> {}",
        y0,
        a.pos.y
    );
    // strafe forward with boost: cruise speed is capped by drag
    run(&mut a, &w, 3.0, &mut t, |_, _| AvatarInput {
        mv: Vec2::Y,
        sprint: true,
        ..Default::default()
    });
    let sp = flat(a.vel).length();
    assert!(sp > 12.0 && sp < 32.0, "boost cruise {sp}");
    // crouch: sink and touch down softly, back on foot
    run(&mut a, &w, 12.0, &mut t, |a, _| AvatarInput {
        crouch: a.mode == AvatarMode::Jetpack,
        ..Default::default()
    });
    assert!(
        a.grounded && a.mode != AvatarMode::Jetpack,
        "landed {:?} {:?}",
        a.mode,
        a.pos
    );
    assert!(a.pos.y.abs() < 0.05);
}

#[test]
fn jetpack_flames_out_and_refuels_on_the_ground() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput {
        jetpack: true,
        ..Default::default()
    });
    let mut empty = false;
    for _ in 0..(20 * 120) {
        a.step_120hz(
            &AvatarInput {
                jump: true,
                ..Default::default()
            },
            &w,
            t,
        );
        t += SIM_DT;
        empty |= a.events().contains(&AvatarEvent::JetpackEmpty);
        if empty {
            break;
        }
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
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput {
        jetpack: true,
        ..Default::default()
    });
    run(&mut a, &w, 1.5, &mut t, |_, _| AvatarInput {
        jump: true,
        ..Default::default()
    });
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput::default());
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput {
        jetpack: true,
        ..Default::default()
    });
    assert_eq!(a.mode, AvatarMode::Air);
}

// ---- Hyper / Voyager moves --------------------------------------------------

fn settle(a: &mut Avatar, w: &TestWorld, t: &mut f32) {
    run(a, w, 0.2, t, |_, _| AvatarInput::default());
}

#[test]
fn dodge_roll_covers_hyper_distance_and_stops_on_a_wall() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    settle(&mut a, &w, &mut t);
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput {
        dodge: true,
        ..Default::default()
    });
    assert_eq!(a.mode, AvatarMode::Roll);
    assert!(a.events().is_empty() || a.anim().action_id == 6);
    run(&mut a, &w, 1.0, &mut t, |_, _| AvatarInput::default());
    assert_eq!(a.mode, AvatarMode::Walk);
    let d = a.pos.z;
    assert!(
        (d - moves::DODGE_DISTANCE).abs() < 0.25,
        "dodge distance {d} (Hyper 3.17 m)"
    );
    // stick sideways: rolls to the side; a wall stops it short
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox {
        min: Vec3::new(1.5, 0.0, -5.0),
        max: Vec3::new(2.5, 4.0, 5.0),
    });
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    settle(&mut a, &w, &mut t);
    let mut first = true;
    run(&mut a, &w, 1.0, &mut t, |a, _| {
        let dodge = std::mem::take(&mut first);
        AvatarInput {
            dodge,
            mv: if dodge || a.mode == AvatarMode::Roll {
                Vec2::X
            } else {
                Vec2::ZERO
            },
            ..Default::default()
        }
    });
    assert!(
        a.pos.x > 0.8 && a.pos.x < 1.5 - a.tuning.radius + 0.05,
        "stopped at the wall {:?}",
        a.pos
    );
    assert!(a.pos.z.abs() < 0.3, "rolled sideways {:?}", a.pos);
    assert_ne!(a.mode, AvatarMode::Roll);
}

#[test]
fn dodge_into_a_low_wall_vaults_it_instead() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox {
        min: Vec3::new(-5.0, 0.0, 0.7),
        max: Vec3::new(5.0, 0.9, 1.1),
    });
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    settle(&mut a, &w, &mut t);
    a.step_120hz(
        &AvatarInput {
            dodge: true,
            mv: Vec2::Y,
            ..Default::default()
        },
        &w,
        t,
    );
    assert!(
        a.events().contains(&AvatarEvent::Vaulted),
        "{:?}",
        a.events()
    );
}

#[test]
fn falling_next_to_a_ledge_with_jump_held_catches_it() {
    let mut w = TestWorld::flat();
    // a 3 m block; the hero drops past its edge from above
    w.boxes.push(SolidBox {
        min: Vec3::new(-5.0, 0.0, 0.6),
        max: Vec3::new(5.0, 3.0, 4.0),
    });
    let mut a = Avatar::new(Vec3::new(0.0, 3.6, 0.0), 0.0);
    a.mode = AvatarMode::Air;
    a.grounded = false;
    a.air_jumps = 0; // double jump already spent
    let mut t = 0.0;
    let mut caught = false;
    run(&mut a, &w, 1.5, &mut t, |a, _| {
        caught |= a.events().contains(&AvatarEvent::LedgeCatch);
        AvatarInput {
            jump: true,
            mv: Vec2::Y,
            ..Default::default()
        }
    });
    assert!(caught, "no ledge catch");
    assert!(
        (a.pos.y - 3.0).abs() < 0.05 && a.pos.z > 0.6,
        "on top of the ledge {:?}",
        a.pos
    );
    // without jump held it just falls past
    let mut a = Avatar::new(Vec3::new(0.0, 3.6, 0.0), 0.0);
    a.mode = AvatarMode::Air;
    a.grounded = false;
    run(&mut a, &w, 1.5, &mut t, |_, _| AvatarInput::default());
    assert!(a.pos.y < 0.05, "fell to the ground {:?}", a.pos);
}

#[test]
fn timed_crouch_rolls_off_a_big_fall_with_no_damage() {
    let w = TestWorld::flat();
    let drop = |tap: bool| {
        let mut a = Avatar::new(Vec3::new(0.0, 6.0, 0.0), 0.0);
        a.mode = AvatarMode::Air;
        a.grounded = false;
        a.vel = Vec3::new(0.0, 0.0, 5.0);
        let mut t = 0.0;
        let mut rolled = false;
        let mut hard = false;
        run(&mut a, &w, 1.6, &mut t, |a, _| {
            rolled |= a
                .events()
                .iter()
                .any(|e| matches!(e, AvatarEvent::LandingRoll { .. }));
            hard |= a
                .events()
                .iter()
                .any(|e| matches!(e, AvatarEvent::HardLanding { .. }));
            // tap crouch when 1 m off the ground
            let crouch = tap && a.mode == AvatarMode::Air && a.pos.y < 1.2 && a.pos.y > 0.5;
            AvatarInput {
                crouch,
                mv: Vec2::Y,
                ..Default::default()
            }
        });
        (a, rolled, hard)
    };
    // 6 m fall at 19 m/s² hits the ground at ~15 m/s: a hard landing untimed
    let (a, rolled, hard) = drop(false);
    assert!(
        !rolled && hard && a.health < 100.0,
        "untimed: hard landing, health {}",
        a.health
    );
    let (a, rolled, hard) = drop(true);
    assert!(
        rolled && !hard && a.health == 100.0,
        "timed roll: no damage, health {}",
        a.health
    );
    assert!(a.pos.z > 4.5, "kept its speed through the roll {:?}", a.pos);
}

#[test]
fn wall_run_along_a_facade_and_kick_off() {
    let mut w = TestWorld::flat();
    // long wall on the right (-X side... the hero's right is -X when facing +Z)
    w.boxes.push(SolidBox {
        min: Vec3::new(-3.0, 0.0, 2.0),
        max: Vec3::new(-0.6, 6.0, 30.0),
    });
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    settle(&mut a, &w, &mut t);
    let mut ran = false;
    let mut kicked = false;
    let mut max_wr = 0.0f32;
    let mut start_z = 0.0;
    run(&mut a, &w, 2.2, &mut t, |a, _| {
        if a.events().contains(&AvatarEvent::WallRunStart) {
            ran = true;
            start_z = a.pos.z;
        }
        kicked |= a.events().contains(&AvatarEvent::WallKick);
        if a.mode == AvatarMode::WallRun {
            max_wr = max_wr.max(a.mode_time);
        }
        // sprint, jump at z ~ 2, kick off after 0.6 s on the wall
        let jump = (a.mode == AvatarMode::Sprint && a.pos.z > 1.5)
            || (a.mode == AvatarMode::Air && a.vel.y > 0.0 && !ran)
            || (a.mode == AvatarMode::WallRun && a.mode_time > 0.6);
        AvatarInput {
            mv: Vec2::Y,
            sprint: true,
            jump,
            ..Default::default()
        }
    });
    assert!(ran, "never started a wall run");
    assert!(max_wr > 0.55, "wall run too short {max_wr}");
    assert!(kicked, "no wall kick");
    assert!(a.pos.x > 0.5, "kicked away from the wall {:?}", a.pos);
}

#[test]
fn stays_crouched_under_a_low_ceiling() {
    let mut w = TestWorld::flat();
    // a 1.4 m crawl space from z = 1 to 6
    w.boxes.push(SolidBox {
        min: Vec3::new(-5.0, 1.4, 1.0),
        max: Vec3::new(5.0, 3.0, 6.0),
    });
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    settle(&mut a, &w, &mut t);
    run(&mut a, &w, 1.5, &mut t, |_, _| AvatarInput {
        crouch: true,
        mv: Vec2::Y,
        ..Default::default()
    });
    assert!(a.pos.z > 2.0 && a.pos.z < 5.0, "{:?}", a.pos);
    // let go of crouch inside: still crouched, still slow
    run(&mut a, &w, 0.2, &mut t, |_, _| fwd(Vec2::Y));
    assert_eq!(a.mode, AvatarMode::Crouch, "stood up into the ceiling");
    run(&mut a, &w, 3.0, &mut t, |_, _| fwd(Vec2::Y));
    assert!(
        a.pos.z > 6.5 && a.mode == AvatarMode::Walk,
        "out the other side and standing {:?} {:?}",
        a.pos,
        a.mode
    );
}

#[test]
fn coil_tuck_clears_an_edge_a_straight_jump_clips() {
    let mut w = TestWorld::flat();
    // box top at 1.35 m: a 1.05 m jump apex misses it, tucked legs make it
    w.boxes.push(SolidBox {
        min: Vec3::new(-5.0, 0.0, 2.2),
        max: Vec3::new(5.0, 1.35, 20.0),
    });
    let go = |tuck: bool| {
        let mut a = Avatar::new(Vec3::ZERO, 0.0);
        let mut t = 0.0;
        run(&mut a, &w, 0.1, &mut t, |_, _| AvatarInput::default());
        run(&mut a, &w, 2.0, &mut t, |a, _| AvatarInput {
            mv: Vec2::Y,
            // full-height jump: hold it on the way up, let go on the way down
            jump: a.pos.z > 0.6 && a.vel.y >= 0.0 && (a.mode != AvatarMode::Walk || a.pos.z < 1.0),
            crouch: tuck && a.mode == AvatarMode::Air,
            ..Default::default()
        });
        a
    };
    let plain = go(false);
    let tucked = go(true);
    assert!(
        plain.pos.y < 0.1,
        "plain jump should not make it {:?}",
        plain.pos
    );
    assert!(
        (tucked.pos.y - 1.35).abs() < 0.05,
        "tucked jump lands on top {:?}",
        tucked.pos
    );
}

#[test]
fn slide_costs_hyper_stamina_and_jump_costs_ten_percent() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    let mut t = 0.0;
    run(&mut a, &w, 1.0, &mut t, |_, _| AvatarInput {
        mv: Vec2::Y,
        sprint: true,
        ..Default::default()
    });
    let s0 = a.stamina;
    run(&mut a, &w, 0.05, &mut t, |_, _| AvatarInput {
        mv: Vec2::Y,
        crouch: true,
        ..Default::default()
    });
    assert_eq!(a.mode, AvatarMode::Slide);
    assert!((s0 - a.stamina) > 0.045, "slide cost {}", s0 - a.stamina);
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    settle(&mut a, &w, &mut t);
    a.step_120hz(
        &AvatarInput {
            jump: true,
            ..Default::default()
        },
        &w,
        t,
    );
    assert!(
        (a.stamina - 0.9).abs() < 1e-3,
        "jump cost {}",
        1.0 - a.stamina
    );
}

#[test]
fn hyper_tuning_jumps_like_hyper() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::ZERO, 0.0);
    a.tuning = AvatarTuning::hyper();
    let mut t = 0.0;
    settle(&mut a, &w, &mut t);
    run(&mut a, &w, 1.5, &mut t, |_, _| AvatarInput {
        jump: true,
        ..Default::default()
    });
    // v²/2g = 49 / 34.3 = 1.43 m
    assert!(
        (a.peak_height() - 1.43).abs() < 0.06,
        "Hyper jump apex {}",
        a.peak_height()
    );
}

#[test]
fn hyper_catch_on_a_high_ledge_goes_into_the_shared_hang() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox {
        min: Vec3::new(-5.0, 0.0, 0.6),
        max: Vec3::new(5.0, 3.0, 4.0),
    });
    let mut a = Avatar::new(Vec3::new(0.0, 1.0, 0.0), 0.0);
    a.mode = AvatarMode::Air;
    a.grounded = false;
    a.air_jumps = 0;
    let mut t = 0.0;
    // jumped at a 3 m wall, now falling with jump held, no stick: hang
    run(&mut a, &w, 1.2, &mut t, |_, _| AvatarInput {
        jump: true,
        ..Default::default()
    });
    assert!(a.hanging(), "{:?} {:?}", a.mode, a.pos);
    assert!(a.pos.y < 1.0, "hangs below the edge {:?}", a.pos);
    // shimmy right along the edge
    let x0 = a.pos.x;
    run(&mut a, &w, 1.0, &mut t, |_, _| AvatarInput {
        mv: Vec2::X,
        ..Default::default()
    });
    assert!(a.hanging());
    assert!((a.pos.x - x0).abs() > 0.9, "shimmied {:?}", a.pos);
    // jump: pull up onto the top
    let mut first = true;
    run(&mut a, &w, 1.2, &mut t, |_, _| AvatarInput {
        jump: std::mem::take(&mut first),
        ..Default::default()
    });
    assert!(
        (a.pos.y - 3.0).abs() < 0.05 && a.pos.z > 0.6,
        "pulled up {:?}",
        a.pos
    );
    // and from a fresh hang, crouch drops
    let mut a = Avatar::new(Vec3::new(0.0, 1.0, 0.0), 0.0);
    a.mode = AvatarMode::Air;
    a.grounded = false;
    a.air_jumps = 0;
    run(&mut a, &w, 1.2, &mut t, |_, _| AvatarInput {
        jump: true,
        ..Default::default()
    });
    run(&mut a, &w, 1.0, &mut t, |_, _| AvatarInput {
        crouch: true,
        ..Default::default()
    });
    assert!(a.pos.y < 0.05 && a.grounded, "dropped {:?}", a.pos);
}

#[test]
fn wingsuit_vertical_dive_clamps_asin_and_keeps_pitch_and_lean_finite() {
    let w = TestWorld::flat();
    let mut a = Avatar::new(Vec3::new(0.0, 200.0, 0.0), 0.0);
    a.grounded = false;
    a.mode = AvatarMode::Air;
    // Pure vertical dive where vel.y / vel.length() can round to -1.0000001 in f32.
    a.vel = Vec3::new(0.0, -55.0, 0.0);
    a.open_wingsuit();
    assert!(a.wing.pitch.is_finite(), "open_wingsuit pitch must be finite: {}", a.wing.pitch);
    assert!(a.lean.is_finite(), "open_wingsuit lean must be finite: {:?}", a.lean);

    // Step with pure vertical dive velocity and a NaN roll injected to verify finite guards.
    a.vel = Vec3::new(0.0, -60.0, 0.0);
    a.wing.roll = f32::NAN;
    let mut t = 0.0;
    for _ in 0..30 {
        a.step_120hz(&AvatarInput { mv: Vec2::new(0.0, 1.0), ..Default::default() }, &w, t);
        t += SIM_DT;
        assert!(a.wing.pitch.is_finite() && a.wing.roll.is_finite() && a.lean.is_finite());
        assert!(a.pos.is_finite() && a.vel.is_finite());
    }
}
