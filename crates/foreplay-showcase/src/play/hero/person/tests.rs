use super::*;
use crate::play::hero::Hero;
use crate::play::people::{GamePerson, HAIR, PLAYER, TOWN};
use foreplay_gameplay::{AnimState, AvatarMode, Surface, WaterSample, WorldQuery};
use foreplay_motion::own::Style;

/// A hill rising this much per metre ahead.
struct Hill(f32);
impl WorldQuery for Hill {
    fn height(&self, _: f32, z: f32) -> f32 {
        z * self.0
    }
    fn blocked(&self, _: Vec3, _: f32) -> bool {
        false
    }
    fn push_out(&self, _: Vec3, _: f32) -> bevy_math::Vec2 {
        bevy_math::Vec2::ZERO
    }
    fn surface(&self, _: f32, _: f32) -> Surface {
        Surface::Cobble
    }
    fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
        None
    }
}

fn player() -> Hero {
    let mut h = Hero::from_character(std::sync::Arc::new(crate::play::hero::skin::Character { sk: Skeleton::new(Proportions::andreas()), mesh: Default::default() }), crate::play::hero::anim::Gait::BRAWLER);
    h.use_person(PLAYER);
    h.use_learned_motion(Style::confident());
    let still = AnimState { grounded: true, action: -1.0, ..Default::default() };
    for _ in 0..2_000 {
        h.pose(&still, &Hill(0.0), 0.0);
        if h.person.is_some() && h.anim.learned.is_some() {
            return h;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    panic!("the player never got built");
}

#[test]
fn everyone_in_town_is_in_the_cast() {
    for name in TOWN.iter().chain([&PLAYER]) {
        assert!(foreplay_persona::face_cast::cast_member(name).is_some(), "{name}");
    }
}

#[test]
fn the_rig_has_the_persons_measures() {
    for name in [PLAYER, "Mei"] {
        let (body, sk) = PersonBody::new(GamePerson::named(name, HAIR).unwrap()).unwrap();
        let ratio = body.driver.leg_ratio;
        assert!((ratio - 1.0).abs() < 0.01, "{name}'s legs are {ratio:.3} of the rig's");
        assert!((sk.prop.height - body.body.person.height_m).abs() < 1e-3);
    }
}

#[test]
fn the_player_is_a_person_whose_feet_and_hands_follow_the_rig() {
    let mut h = player();
    h.set_held(crate::play::hero::anim::Held::Rifle);
    let dt = 1.0 / 60.0;
    for (speed, slope) in [(0.0f32, 0.0f32), (1.4, 0.0), (4.2, 0.0), (7.0, 0.0), (1.4, 0.2), (1.4, -0.2)] {
        let world = Hill(slope);
        let (mut slide, mut planted, mut low, mut high, mut hands) = (0.0f32, 0.0f32, f32::INFINITY, f32::NEG_INFINITY, 0.0f32);
        let mut last: Option<([[Vec3; 2]; 2], [bool; 2])> = None;
        for f in 0..200 {
            let t = f as f32 * dt;
            let z = speed * t;
            let a = AnimState { mode: AvatarMode::Walk, pos: Vec3::new(0.0, z * slope, z), velocity: Vec3::new(0.0, speed * slope, speed), speed, grounded: true, action: -1.0, ..Default::default() };
            let draws = h.pose(&a, &world, t);
            if f < 60 {
                continue;
            }
            let body = &draws[0];
            assert!(body.mesh.vertices.len() > 18_000);
            let mut sole = f32::INFINITY;
            for v in &body.mesh.vertices {
                let p = body.model.transform_point3(v.pos.into());
                assert!(p.is_finite());
                sole = sole.min(p.y - p.z * slope);
            }
            low = low.min(sole);
            let p = h.person.as_ref().unwrap();
            for j in [rig::L_HAND, rig::R_HAND] {
                hands = hands.max(p.joint(j).unwrap().distance(h.globals().pos[j]));
            }
            let feet = [[rig::L_FOOT, rig::L_TOE], [rig::R_FOOT, rig::R_TOE]].map(|f| f.map(|j| h.model().transform_point3(p.joint(j).unwrap())));
            let stands = h.anim.learned.as_ref().unwrap().stands();
            if stands.contains(&true) {
                high = high.max(sole);
            }
            if let Some((lf, ls)) = last {
                for k in (0..2).filter(|&k| stands[k] && ls[k]) {
                    // Flat it rests on both, then it rolls over the ball.
                    slide += feet[k][0].distance(lf[k][0]).min(feet[k][1].distance(lf[k][1]));
                    planted += dt;
                }
            }
            last = Some((feet, stands));
        }
        let slide = slide / planted.max(1e-3) * 100.0;
        eprintln!("{speed} m/s, slope {slope}: slide {slide:.1} cm/s, soles {:.0} to {:.0} mm over the ground, hands off by {:.0} mm", low * 1000.0, high * 1000.0, hands * 1000.0);
        assert!(slide < 17.0, "feet slide {slide:.1} cm/s at {speed} m/s on {slope}");
        assert!(low > -0.05, "skin {:.0} mm under the ground at {speed} m/s on {slope}", -low * 1000.0);
        assert!(high < 0.04, "standing feet {:.0} mm over the ground at {speed} m/s on {slope}", high * 1000.0);
        assert!(hands < 0.02, "hands {:.0} mm off the rig's at {speed} m/s", hands * 1000.0);
    }
}

#[test]
fn eyes_and_hair_ride_on_the_head() {
    let mut h = player();
    let a = AnimState { mode: AvatarMode::Walk, pos: Vec3::new(3.0, 0.0, -2.0), yaw: 1.0, grounded: true, action: -1.0, ..Default::default() };
    let draws = h.pose(&a, &Hill(0.0), 1.0);
    let eye = h.head_pos();
    assert!((1.55..1.75).contains(&eye.y), "eyes at {:.2} m", eye.y);
    let near = |d: &DynDraw| d.mesh.vertices.iter().map(|v| d.model.transform_point3(v.pos.into()).distance(eye)).fold(f32::INFINITY, f32::min);
    assert!(near(&draws[0]) < 0.04, "face {:.3} m from the eyes", near(&draws[0]));
    assert!(near(&draws[1]) < 0.04, "eyes {:.3} m from the eyes", near(&draws[1]));
}
