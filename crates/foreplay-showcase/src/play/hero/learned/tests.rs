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
