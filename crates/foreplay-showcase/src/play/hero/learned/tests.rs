use super::*;
use crate::play::hero::anim::{Animator, Gait};
use crate::play::hero::rig::Proportions;
use bevy_math::Vec2;
use foreplay_gameplay::{Surface, WaterSample, WorldQuery};

/// Ground rising this many metres per metre along the way.
struct Slope(f32);

impl WorldQuery for Slope {
    fn height(&self, _: f32, z: f32) -> f32 {
        self.0 * z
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

/// Drive the animator the way the avatar does: 60 Hz, 30 m/s² acceleration.
/// Returns (planted-foot slide cm/s, worst joint turn per frame rad).
fn drive(world: &dyn WorldQuery, way: f32, speeds: &[(f32, f32)]) -> (f32, f32) {
    let sk = Skeleton::new(Proportions::andreas());
    let mut an = Animator::new(Gait::BRAWLER);
    an.learned = Learned::new(Arc::new(own::database(&Style::confident())), &sk);
    assert!(an.learned.is_some());
    let dt = 1.0 / 60.0;
    let dir = Quat::from_rotation_y(way) * Vec3::Z;
    let (mut z, mut v, mut t) = (0.0f32, 0.0f32, 0.0f32);
    let (mut slide, mut planted, mut worst) = (0.0f32, 0.0f32, 0.0f32);
    let mut last: Option<([[Vec3; 2]; 2], Pose, [bool; 2])> = None;
    for &(want, seconds) in speeds {
        let from = t;
        while t < from + seconds {
            t += dt;
            v += (want - v).clamp(-30.0 * dt, 30.0 * dt);
            z += v * dt;
            let y = world.ground_below(dir * z + Vec3::Y * 100.0);
            let a = AnimState { mode: AvatarMode::Walk, pos: Vec3::new(dir.x * z, y, dir.z * z), velocity: dir * v, speed: v, grounded: true, action: -1.0, ..Default::default() };
            let (pose, model) = an.evaluate(&sk, &a, world, t);
            let g = Globals::solve(&sk, &pose);
            let chest = g.rot[rig::CHEST] * Vec3::Z;
            assert!(chest.x.atan2(chest.z).abs() < 0.5, "looks {:.2} rad away from the aim at {t:.2} s", chest.x.atan2(chest.z));
            let feet = [(rig::L_FOOT, rig::L_TOE), (rig::R_FOOT, rig::R_TOE)].map(|(f, b)| [f, b].map(|j| model.transform_point3(g.pos[j])));
            for f in &feet {
                assert!(f.iter().all(|p| p.is_finite()));
                let floor = world.ground_below(f[1] + Vec3::Y * 5.0);
                assert!(f[1].y > floor - 0.03, "toes {:.3} under the ground at {t:.2} s", floor - f[1].y);
            }
            // Steady stretches only: the first half second is acceleration.
            let stands = an.learned.as_ref().map(|l| l.stands()).unwrap_or_default();
            if let Some((lf, lp, ls)) = &last {
                if t > from + 0.6 {
                    for k in 0..2 {
                        if stands[k] && ls[k] {
                            slide += feet[k][0].distance(lf[k][0]).min(feet[k][1].distance(lf[k][1]));
                            planted += dt;
                        }
                    }
                }
                for j in 0..NJ {
                    worst = worst.max(pose.rot[j].angle_between(lp.rot[j]));
                }
            }
            last = Some((feet, pose, stands));
        }
    }
    (slide / planted.max(1e-3) * 100.0, worst)
}

const ROUND: &[(f32, f32)] = &[(0.0, 1.0), (1.4, 3.0), (4.2, 3.0), (7.4, 3.0), (0.0, 2.0)];

/// How much the step of a knee changes from one frame at 60 Hz to the next
/// at a steady speed, metres: the most, and the root of the mean square.
fn stutter(speed: f32) -> (f32, f32) {
    let sk = Skeleton::new(Proportions::andreas());
    let mut an = Animator::new(Gait::BRAWLER);
    an.learned = Learned::new(Arc::new(own::database(&Style::confident())), &sk);
    let (world, dt) = (Slope(0.0), 1.0 / 60.0);
    let mut last: [Vec<Vec3>; 2] = Default::default();
    let (mut most, mut sum, mut n) = (0.0f32, 0.0f32, 0u32);
    for i in 0..420 {
        let t = i as f32 * dt;
        let a = AnimState { mode: AvatarMode::Walk, pos: Vec3::Z * speed * t, velocity: Vec3::Z * speed, speed, grounded: true, action: -1.0, ..Default::default() };
        let (pose, model) = an.evaluate(&sk, &a, &world, t);
        let g = Globals::solve(&sk, &pose);
        let now = vec![model.transform_point3(g.pos[rig::L_SHIN]), model.transform_point3(g.pos[rig::R_SHIN])];
        if i > 120 {
            for ((c, b), a) in now.iter().zip(&last[1]).zip(&last[0]) {
                let jump = (*c - 2.0 * *b + *a).length();
                most = most.max(jump);
                sum += jump * jump;
                n += 1;
            }
        }
        last = [std::mem::take(&mut last[1]), now];
    }
    (most, (sum / n as f32).sqrt())
}

#[test]
fn the_hero_moves_on_from_frame_to_frame_without_a_stutter() {
    for (speed, limit) in [(1.4, 0.045), (5.0, 0.032), (7.4, 0.045)] {
        let (most, mean) = stutter(speed);
        eprintln!("{speed} m/s: a knee's step changes by {:.1} mm, at most {:.1}", mean * 1000.0, most * 1000.0);
        assert!(most < limit, "a knee jerks by {most:.3} m at {speed} m/s");
    }
}

#[test]
fn the_hero_keeps_his_feet_planted_at_every_speed() {
    let world = Slope(0.0);
    let (after, pa) = drive(&world, 0.0, ROUND);
    eprintln!("slide {after:.1} cm/s, fastest turn {pa:.2} rad/frame");
    assert!(after < 12.0, "planted feet slide {after:.1} cm/s");
    assert!(pa < 0.6, "a joint jumps {pa:.2} rad in a frame");
}

#[test]
fn the_hero_walks_up_and_down_hills() {
    for slope in [0.2, -0.2] {
        let (slide, _) = drive(&Slope(slope), 0.0, &[(0.0, 0.5), (1.4, 3.0), (4.2, 3.0)]);
        eprintln!("slope {slope}: slide {slide:.1} cm/s");
        assert!(slide < 20.0, "planted feet slide {slide:.1} cm/s on a slope");
    }
}

#[test]
fn the_hero_steps_sideways_and_backs_up_facing_ahead() {
    for way in [45.0f32, 90.0, 180.0, -90.0, -135.0] {
        let (slide, worst) = drive(&Slope(0.0), way.to_radians(), &[(0.0, 0.5), (1.4, 2.5), (4.2, 2.5), (0.0, 1.0)]);
        eprintln!("way {way}: slide {slide:.1} cm/s, fastest turn {worst:.2} rad/frame");
        assert!(slide < 12.0, "planted feet slide {slide:.1} cm/s going {way} degrees");
        assert!(worst < 0.5, "a joint jumps {worst:.2} rad in a frame going {way} degrees");
    }
}

#[test]
fn the_hero_jumps_and_lands_on_his_feet() {
    let sk = Skeleton::new(Proportions::andreas());
    let db = Arc::new(own::database(&Style::confident()));
    let world = Slope(0.0);
    let dt = 1.0 / 60.0;
    for speed in [0.0f32, 1.4, 4.2, 7.0] {
        let mut an = Animator::new(Gait::BRAWLER);
        an.learned = Learned::new(db.clone(), &sk);
        let (mut pos, mut vy, mut up) = (Vec3::ZERO, 0.0f32, false);
        let (mut slide, mut planted, mut worst, mut deepest) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut landed = 0.0f32;
        let mut last: Option<([[Vec3; 2]; 2], Pose, [bool; 2])> = None;
        for f in 0..180 {
            let t = f as f32 * dt;
            if f == 60 {
                (vy, up) = (6.35, true);
            }
            // The avatar picks up speed at 30 m/s^2.
            let v = speed.min(30.0 * t);
            pos.z += v * dt;
            if up {
                vy -= 19.0 * dt;
                pos.y += vy * dt;
                if pos.y <= 0.0 {
                    (pos.y, vy, up, landed) = (0.0, 0.0, false, t);
                }
            }
            let mode = if up { AvatarMode::Air } else { AvatarMode::Walk };
            let a = AnimState { mode, pos, velocity: Vec3::new(0.0, vy, v), speed: v, grounded: !up, action: -1.0, ..Default::default() };
            let (pose, model) = an.evaluate(&sk, &a, &world, t);
            let g = Globals::solve(&sk, &pose);
            let feet = [(rig::L_FOOT, rig::L_TOE), (rig::R_FOOT, rig::R_TOE)].map(|(f, b)| [f, b].map(|j| model.transform_point3(g.pos[j])));
            for p in feet.iter() {
                assert!(p[1].y > -0.03, "toes {:.3} under the ground at {t:.2} s, {speed} m/s", -p[1].y);
            }
            let stands = an.learned.as_ref().map(|l| l.stands()).unwrap_or_default();
            if let Some((lf, lp, ls)) = &last {
                // On from where the cross-fade out of the air is over.
                if landed > 0.0 && t > landed + 0.13 {
                    for k in (0..2).filter(|&k| stands[k] && ls[k]) {
                        slide += feet[k][0].distance(lf[k][0]).min(feet[k][1].distance(lf[k][1]));
                        planted += dt;
                    }
                    deepest = deepest.min(pose.hips.y);
                }
                for j in 0..NJ {
                    worst = worst.max(pose.rot[j].angle_between(lp.rot[j]));
                }
            }
            last = Some((feet, pose, stands));
        }
        let slide = slide / planted.max(1e-3) * 100.0;
        eprintln!("jump at {speed}: slide {slide:.1} cm/s after landing, fastest turn {worst:.2} rad/frame, gives {deepest:.2} m");
        assert!(slide < 15.0, "feet slide {slide:.1} cm/s after a jump at {speed} m/s");
        assert!(worst < 0.6, "a joint jumps {worst:.2} rad in a frame, jump at {speed} m/s");
    }
}

#[test]
fn the_hero_steps_round_on_the_spot() {
    let sk = Skeleton::new(Proportions::andreas());
    let db = Arc::new(own::database(&Style::confident()));
    for (angle, seconds) in [(1.57f32, 0.2f32), (-3.0, 0.4), (3.2, 2.0)] {
        let mut an = Animator::new(Gait::BRAWLER);
        an.learned = Learned::new(db.clone(), &sk);
        let (mut slide, mut planted, mut off) = (0.0f32, 0.0f32, 0.0f32);
        let mut last: Option<([[Vec3; 2]; 2], [bool; 2])> = None;
        for f in 0..240 {
            let t = f as f32 / 60.0;
            let yaw = angle * ((t - 0.5) / seconds).clamp(0.0, 1.0);
            let a = AnimState { mode: AvatarMode::Walk, yaw, grounded: true, action: -1.0, ..Default::default() };
            let (pose, model) = an.evaluate(&sk, &a, &Slope(0.0), t);
            let g = Globals::solve(&sk, &pose);
            let feet = [(rig::L_FOOT, rig::L_TOE), (rig::R_FOOT, rig::R_TOE)].map(|(f, b)| [f, b].map(|j| model.transform_point3(g.pos[j])));
            let stands = an.learned.as_ref().map(|l| l.stands()).unwrap_or_default();
            if let Some((lf, ls)) = &last {
                for k in (0..2).filter(|&k| stands[k] && ls[k]) {
                    slide += feet[k][0].distance(lf[k][0]).min(feet[k][1].distance(lf[k][1]));
                    planted += 1.0 / 60.0;
                }
            }
            last = Some((feet, stands));
            // Half a second after the turn he has come round.
            if t > 1.0 + seconds {
                let hips = g.rot[rig::HIPS] * Vec3::Z;
                off = off.max(hips.x.atan2(hips.z).abs());
            }
        }
        let slide = slide / planted.max(1e-3) * 100.0;
        eprintln!("round by {angle}: slide {slide:.1} cm/s, {off:.2} rad off at most afterwards");
        assert!(slide < 6.0, "feet slide {slide:.1} cm/s turning on the spot");
        assert!(off < 0.35, "still {off:.2} rad off half a second after the turn");
    }
}

/// A kerb across the way, four metres on.
struct Kerb(f32);

impl WorldQuery for Kerb {
    fn height(&self, _: f32, z: f32) -> f32 {
        if z > 4.0 { self.0 } else { 0.0 }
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

#[test]
fn the_hero_minds_a_kerb_or_trips_over_it() {
    let sk = Skeleton::new(Proportions::andreas());
    let db = Arc::new(own::database(&Style::confident()));
    let dt = 1.0 / 60.0;
    let mut trips = 0;
    for (high, back) in [(0.14f32, 0.0f32), (-0.14, 0.0), (0.14, 0.4), (-0.14, 0.4), (0.14, 0.8), (-0.14, 0.8)] {
        for elsewhere in [0.0f32, 10.0] {
            let mut an = Animator::new(Gait::BRAWLER);
            an.learned = Learned::new(db.clone(), &sk);
            (an.elsewhere, an.talk) = (elsewhere, elsewhere);
            let world = Kerb(high);
            let (mut hits, mut worst, mut deepest) = (0, 0.0f32, 0.0f32);
            let (mut z, mut y) = (-back, 0.0f32);
            let mut last: Option<Pose> = None;
            for f in 0..420 {
                let t = f as f32 * dt;
                let v = 1.4f32.min(30.0 * t);
                z += v * dt;
                // The avatar glides over the edge.
                y += (world.height(0.0, z) - y) * 0.2;
                let a = AnimState { mode: AvatarMode::Walk, pos: Vec3::new(0.0, y, z), velocity: Vec3::Z * v, speed: v, grounded: true, action: -1.0, ..Default::default() };
                let (pose, model) = an.evaluate(&sk, &a, &world, t);
                let l = an.learned.as_ref().unwrap();
                hits += usize::from(l.startle().is_some());
                let g = Globals::solve(&sk, &pose);
                for (k, toe) in [rig::L_TOE, rig::R_TOE].into_iter().enumerate() {
                    let p = model.transform_point3(g.pos[toe]);
                    if l.stands()[k] {
                        deepest = deepest.max(world.height(p.x, p.z) - p.y);
                    }
                }
                if let Some(was) = &last {
                    worst = (0..NJ).map(|j| pose.rot[j].angle_between(was.rot[j])).fold(worst, f32::max);
                }
                last = Some(pose);
            }
            let what = format!("kerb {high}, mind elsewhere {elsewhere}");
            eprintln!("{what}: {hits} hits, fastest turn {worst:.2} rad/frame, toes {deepest:.3} m under");
            trips += hits;
            // Most of a mind elsewhere is not all of it.
            assert!(if elsewhere == 0.0 { hits == 0 } else { hits <= 1 }, "{what}: {hits}");
            assert!(worst < 0.6, "{what}: a joint jumps {worst:.2} rad in a frame");
            assert!(deepest < 0.04, "{what}: toes {deepest:.3} m under the ground");
        }
    }
    assert!(trips > 1, "nobody ever trips");
}

/// Looking where you go sees the kerb; looking aside while running costs a
/// good part of the mind, standing still or looking ahead none of it.
#[test]
fn looking_aside_takes_the_mind_off_the_feet() {
    let mut an = Animator::new(Gait::BRAWLER);
    let run = AnimState { mode: AvatarMode::Walk, velocity: Vec3::Z * 1.4, speed: 1.4, grounded: true, ..Default::default() };
    assert_eq!(an.wits(&run).attention, 1.0);
    an.gaze = Some(Vec3::Z);
    assert_eq!(an.wits(&run).attention, 1.0);
    an.gaze = Some(Vec3::X);
    assert!(an.wits(&run).attention < 0.7);
}
