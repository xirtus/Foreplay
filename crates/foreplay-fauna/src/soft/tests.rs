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
fn a_bull_walks_and_his_dewlap_comes_after() {
    walks(&Plan::bull(1, crate::Breed::Holstein));
}

/// It stands, walks and stops: its soft parts swing, by no more than their
/// depth, they do not shake, and they come to rest again.
fn walks(plan: &Plan) {
    let body = plan.grow(0.012);
    // At an even walk. The first strides are the walker's own: a cow sinks by
    // 7 cm in hers and comes up at once, and all that hangs on her swings after.
    let walk = 3.0..6.0;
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
        for f in 0..(8.0 * fps) as usize {
            let t = f as f32 * dt;
            let speed = if (1.0..6.0).contains(&t) { 0.8 } else { 0.0 };
            sow.step(dt, &Intent::go(speed), |_| 0.0);
            let all = soft.posed(&body, &sow.pose(), sow.standing(), dt);
            if walk.contains(&t) {
                let mut pose = sow.pose();
                (pose.effort.hold, pose.effort.swing) = (soft.hold, soft.swing);
                let from = body.posed(&pose).into_iter().zip(&all).map(|(a, b)| a.0.distance(b.0)).fold(0.0, f32::max);
                far = far.max(from);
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
            assert!(a[i].distance(b[i]) < 2e-4, "{} never rests", s.pad.name);
        }
        assert!(far < 0.03, "{far}");
        assert!(most.iter().any(|m| *m > 0.004), "nothing swings: {most:?}");
        assert!(holds.0 < 0.05 && holds.1 > 0.3, "{holds:?}");
    }
}
