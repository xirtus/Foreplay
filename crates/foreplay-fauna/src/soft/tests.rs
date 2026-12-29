use super::*;
use crate::{Intent, Walker};

#[test]
fn a_sow_walks_and_her_fat_comes_after() {
    walks(&Plan::pig(1));
}

#[test]
fn a_cow_walks_and_her_udder_comes_after() {
    walks(&Plan::cow(1));
}

#[test]
fn udder_quarters_follow_the_pelvis_between_the_hind_legs() {
    let plan = Plan::cow(1);
    let body = plan.grow(0.03);
    let soft = Soft::new(&plan, &body);
    for quarter in ["fore udder", "hind udder"] {
        let pads: Vec<_> = soft.swings.iter().filter(|s| s.pad.name == quarter).collect();
        assert_eq!(pads.len(), 2);
        for s in pads {
            // Each quarter reaches the midline. Its strongest influence must
            // be on skin carried by the pelvis or loin, never a leg.
            assert!(s.pad.centre.x.abs() < s.pad.half.z);
            let &(i, _, _) = s.skin.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            let v = &body.vertices[i as usize];
            assert!(s.pad.bones.contains(&usize::from(v.bones[0])), "{quarter} pulls on bone {}", v.bones[0]);
        }
    }
}

#[test]
fn a_bull_walks_and_his_dewlap_comes_after() {
    walks(&Plan::bull(1, crate::Breed::Holstein));
}

#[test]
fn a_tiger_walks_and_his_belly_comes_after() {
    walks(&Plan::tiger(1));
}

#[test]
fn a_lioness_walks_and_her_throat_comes_after() {
    walks(&Plan::lioness(1));
}

#[test]
fn a_lion_walks_and_his_mane_comes_after() {
    walks(&Plan::lion(1));
}

#[test]
fn a_leopard_and_a_mountain_lion_walk() {
    walks(&Plan::leopard(1));
    walks(&Plan::puma(1));
}

#[test]
fn wolves_walk_and_their_ruffs_come_after() {
    walks(&Plan::wolf(1));
    walks(&Plan::wolf_male(1));
}

#[test]
fn lean_wolves_walk() {
    walks(&Plan::wolf_lean(1, false));
    walks(&Plan::wolf_lean(1, true));
}

/// What hangs on the left leg has its twin on the right one.
#[test]
fn each_thigh_carries_its_own_pad() {
    let plan = Plan::wolf(1);
    let soft = Soft::new(&plan, &plan.grow(0.03));
    let pads: Vec<_> = soft.swings.iter().filter(|s| s.pad.name == "breeches").collect();
    let thighs: Vec<_> = pads.iter().map(|s| s.pad.bones[0]).collect();
    assert_eq!(thighs, [plan.legs[2].upper, plan.legs[3].upper]);
    for s in pads {
        assert!(plan.bones[s.pad.bones[0]].head.x * s.pad.centre.x > 0.0);
    }
}

/// It stands, walks and stops: its soft parts swing, by no more than their
/// depth, they do not shake, and they come to rest again.
fn walks(plan: &Plan) {
    let body = plan.grow(0.012);
    // From its first step on.
    let walk = 1.0..6.0;
    for fps in [30.0, 60.0, 120.0] {
        let mut soft = Soft::new(plan, &body);
        assert!(!soft.swings.is_empty());
        let mut sow = Walker::new(plan, Vec3::ZERO, 0.0);
        let dt = 1.0 / fps;
        let count = soft.swings.len();
        let mut most = vec![0.0f32; count];
        let mut swell = vec![(f32::MAX, f32::MIN); count];
        let mut shakes = vec![0.0f32; count];
        let mut seen: Vec<Vec<Vec3>> = Vec::new();
        let mut far = 0.0f32;
        let mut holds = (1.0f32, 0.0f32);
        let mut hair = (0.0f32, 0.0f32);
        for f in 0..(8.0 * fps) as usize {
            let t = f as f32 * dt;
            let speed = if (1.0..6.0).contains(&t) { 0.8 } else { 0.0 };
            sow.step(dt, &Intent::go(speed), |_| 0.0);
            let all = soft.posed(&body, &sow.pose(), sow.standing(), dt);
            if walk.contains(&t) {
                let mut pose = sow.pose();
                (pose.effort.hold, pose.effort.swing) = (soft.hold, soft.swing);
                let from = body.posed(&pose).into_iter().zip(&all).zip(&body.vertices);
                // A tail swings further than skin does.
                let from = from.map(|((a, b), v)| a.0.distance(b.0) * if usize::from(v.bones[0]) == bone::TAIL { 0.4 } else { 1.0 });
                let from = from.fold(0.0, f32::max);
                far = far.max(from);
            }
            if walk.contains(&t) {
                hair = soft.hair.ends().fold(hair, |h, (long, off)| (h.0.max(off.length()), h.1.max(off.length() / long)));
            }
            assert!(all.iter().all(|v| v.0.is_finite() && v.1.is_finite()));
            let now: Vec<Vec3> = soft.offsets().map(|o| o.1).collect();
            if walk.contains(&t) {
                for i in 0..count {
                    most[i] = most[i].max(now[i].length());
                    let s = soft.swings[i].swells;
                    swell[i] = (swell[i].0.min(s), swell[i].1.max(s));
                    if let [.., a, b] = &seen[..] {
                        let (p, q) = (b[i] - a[i], now[i] - b[i]);
                        if p.dot(q) < 0.0 {
                            shakes[i] = shakes[i].max(p.length().min(q.length()));
                        }
                    }
                }
                holds = soft.holds().iter().fold(holds, |h, &x| (h.0.min(x), h.1.max(x)));
            }
            seen.push(now);
        }
        eprintln!("{} hair swings up to {:.1} mm, {:.0} % of its length", plan.name, hair.0 * 1e3, hair.1 * 1e2);
        eprintln!("{fps} fps: legs work {:.2} to {:.2}, skin moves up to {:.1} mm", holds.0, holds.1, far * 1e3);
        for (i, s) in soft.swings.iter().enumerate() {
            let hz = s.stiff.sqrt() / std::f32::consts::TAU;
            eprintln!(
                "  {:14} {:4.1} Hz, swings {:4.1} mm of {:3.0}, swells {:5.1} to {:4.1}, turns round {:.1}, {} points, {} faces",
                s.pad.name, hz, most[i] * 1e3, s.pad.deep * 1e3, swell[i].0 * 1e3, swell[i].1 * 1e3, shakes[i] * 1e3, s.skin.len(), s.faces.len()
            );
        }
        for (i, s) in soft.swings.iter().enumerate() {
            assert!(!s.skin.is_empty(), "{} is not on the skin", s.pad.name);
            assert!(most[i] <= REACH * s.pad.deep + 1e-5, "{} swings {}", s.pad.name, most[i]);
            // At 30 frames a second a real swing turns round within a few of them.
            assert!(fps < 60.0 || shakes[i] < 0.003, "{} shakes {}", s.pad.name, shakes[i]);
            let [.., a, b] = &seen[..] else { panic!() };
            // A wolf's tail sways as it stands.
            assert!(a[i].distance(b[i]) < if s.pad.name == "tail" { 1e-3 } else { 2e-4 }, "{} never rests", s.pad.name);
        }
        // Hair bends, but no lock is torn out straight at a walk.
        assert!(hair.1 <= 0.601, "hair bends by {} of its length", hair.1);
        if matches!(plan.name, "tiger" | "lion") {
            assert!(hair.0 > 0.008, "its long hair only bends {}", hair.0);
        }
        assert!(far < 0.03, "{far}");
        assert!(most.iter().any(|m| *m > 0.004), "nothing swings: {most:?}");
        assert!(holds.0 < 0.05 && holds.1 > 0.3, "{holds:?}");
    }
}

/// The locks of a furred lion bend with his mane, from the root on, and come to
/// rest when he does.
#[test]
fn the_locks_of_a_mane_swing() {
    let plan = Plan::lion(1);
    let bare = plan.grow(0.03);
    let body = bare.furred(4000);
    let mut soft = Soft::new(&plan, &body);
    let mut lion = Walker::new(&plan, Vec3::ZERO, 0.0);
    let dt = 1.0 / 60.0;
    let mut most = 0.0f32;
    // Locks that grow on a pad move with it as well.
    let mut soft_skin = vec![false; body.vertices.len()];
    soft.swings.iter().flat_map(|s| &s.skin).for_each(|v| soft_skin[v.0 as usize] = true);
    for f in 0..600 {
        lion.step(dt, &Intent::go(if f < 240 { 1.0 } else { 0.0 }), |_| 0.0);
        let moved = soft.posed(&body, &lion.pose(), lion.standing(), dt);
        soft.amount = 0.0;
        let held = soft.posed(&body, &lion.pose(), lion.standing(), 0.0);
        soft.amount = 1.0;
        let off = |i: usize| moved[i].0.distance(held[i].0);
        let firsts = body.locks.iter().flat_map(|l| l.clone().step_by(7)).map(|i| i as usize);
        for (first, (on, _)) in firsts.zip(&body.roots) {
            if on.iter().all(|&i| !soft_skin[i as usize]) {
                assert!(off(first) < 1e-4, "a root moves by {}", off(first));
                most = most.max(off(first + 6));
            }
        }
    }
    assert!((0.01..0.12).contains(&most), "ends swing {most}");
    let now: Vec<_> = soft.hair.ends().collect();
    soft.posed(&body, &lion.pose(), lion.standing(), dt);
    let moves = soft.hair.ends().zip(&now).map(|(a, b)| a.1.distance(b.1)).fold(0.0, f32::max);
    // He still breathes and looks about.
    assert!(moves < 1e-3, "it stands, and an end moves by {moves}");
}

#[test]
fn extrapolated_lay_stays_within_reach() {
    let plan = Plan::cow(1);
    let body = plan.grow(0.03);
    let mut soft = Soft::new(&plan, &body);
    let pose = Walker::new(&plan, Vec3::ZERO, 0.0).pose();
    let base = body.posed(&pose);
    let s = soft.swings.iter_mut().find(|s| s.pad.name == "hind udder").unwrap();
    let reach = REACH * s.pad.deep;
    let &(i, rides, _) = s.skin.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
    s.off = Vec3::X * reach;
    s.vel = Vec3::X * 20.0;
    s.swells = 0.0;
    soft.left = TICK * 0.9;
    let mut moved = base.clone();
    soft.lay(&body, &mut moved);
    let disp = moved[i as usize].0.distance(base[i as usize].0);
    assert!(disp <= reach * rides + 1e-5, "lay extrapolated {disp} past {}", reach * rides);
}
