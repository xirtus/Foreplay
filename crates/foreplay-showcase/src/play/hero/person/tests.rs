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
    let latest = foreplay_persona::face_cast::latest_cast();
    assert!(
        latest.iter().any(|m| m.name == PLAYER),
        "PLAYER `{PLAYER}` must belong to latest_cast()"
    );
    for name in TOWN.iter().chain([&PLAYER]) {
        assert!(foreplay_persona::face_cast::cast_member(name).is_some(), "{name}");
    }
    for name in TOWN {
        assert!(latest.iter().any(|m| m.name == name), "TOWN member `{name}` must belong to latest_cast()");
    }
}

#[test]
fn the_rig_has_the_persons_measures() {
    for name in [PLAYER, "Elowen"] {
        let (body, sk) = PersonBody::new(GamePerson::named(name, HAIR).unwrap()).unwrap();
        let ratio = body.driver.leg_ratio;
        assert!((ratio - 1.0).abs() < 0.01, "{name}'s legs are {ratio:.3} of the rig's");
        assert!((sk.prop.height - body.body.person.height_m).abs() < 1e-3);
    }
}

#[test]
fn the_player_is_a_person_whose_feet_follow_the_rig() {
    let mut h = player();
    let dt = 1.0 / 60.0;
    for (speed, slope) in [(0.0f32, 0.0f32), (1.4, 0.0), (4.2, 0.0), (7.0, 0.0), (1.4, 0.2), (1.4, -0.2)] {
        let world = Hill(slope);
        let (mut slide, mut planted, mut low, mut high) = (0.0f32, 0.0f32, f32::INFINITY, f32::NEG_INFINITY);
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
        eprintln!("{speed} m/s, slope {slope}: slide {slide:.1} cm/s, soles {:.0} to {:.0} mm over the ground", low * 1000.0, high * 1000.0);
        assert!(slide < 17.0, "feet slide {slide:.1} cm/s at {speed} m/s on {slope}");
        assert!(low > -0.05, "skin {:.0} mm under the ground at {speed} m/s on {slope}", -low * 1000.0);
        assert!(high < 0.04, "standing feet {:.0} mm over the ground at {speed} m/s on {slope}", high * 1000.0);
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

/// Skin of each hand, left then right, by part: the palm, the thumb and the
/// four fingers, as places in the drawn body.
fn hand_skin(p: &Person) -> [[Vec<usize>; 6]; 2] {
    let mesh = p.mesh(&p.body.rest_positions);
    let used: std::collections::HashSet<u32> = mesh.indices.iter().copied().collect();
    let mut out: [[Vec<usize>; 6]; 2] = Default::default();
    for (i, &s) in mesh.source.iter().enumerate().filter(|(i, _)| used.contains(&(*i as u32))) {
        let name = p.anatomy.bone_name(p.body.bones[s as usize][0] as usize).unwrap_or_default();
        let Some((stem, side)) = name.rsplit_once('.') else { continue };
        let part = if stem == "metacarpal_1" {
            1
        } else if stem.starts_with("finger_") {
            stem[stem.len() - 1..].parse().unwrap()
        } else if stem.starts_with("metacarpal") || stem.starts_with("carpal") {
            0
        } else {
            continue;
        };
        out[usize::from(side == "R")][part].push(i);
    }
    out
}

/// Whatever is held, in every frame the palm and all fingers are on it.
#[test]
fn nothing_floats_outside_the_hands() {
    use crate::play::combat::fight::Cue;
    use crate::play::hero::anim::Held;
    use foreplay_motion::combat::{Arms, Blow, Move, Target};
    let mut h = player();
    let skin = hand_skin(&h.person.as_ref().unwrap().body.person);
    let mut t = 10.0f32;
    let mut serial = 0;
    let check = |h: &mut Hero, held: Held, a: &AnimState, t: f32, what: &str| {
        let draws = h.pose(a, &Hill(0.0), t);
        let (at, turn) = h.person.as_ref().unwrap().thing().expect("something is held");
        let both = h.both_hands(a);
        for (k, handle) in crate::play::hero::props::handles(held, both).into_iter().enumerate() {
            let Some(handle) = handle else { continue };
            let (at, along) = (at + turn * handle.at, turn * handle.along);
            let room = |part: &[usize]| {
                part.iter().map(|&i| (Vec3::from(draws[0].mesh.vertices[i].pos) - at).reject_from_normalized(along).length() - handle.radius).fold(f32::INFINITY, f32::min)
            };
            let gaps = [0, 1, 2, 3, 4, 5].map(|p| room(&skin[k][p]));
            assert!(gaps[0] < 0.004 && gaps[1..].iter().all(|g| *g < 0.002), "{what}, hand {k}, {t:.2} s: {gaps:.3?} m off the handle");
            assert!(gaps.iter().all(|g| *g > -0.006), "{what}, hand {k}, {t:.2} s: {gaps:.3?} m into the handle");
        }
        if let Some(handle) = crate::play::hero::props::off_handle(held) {
            let (at, turn) = h.person.as_ref().unwrap().off_thing().expect("off-hand weapon is held");
            let (at, along) = (at + turn * handle.at, turn * handle.along);
            let room = |part: &[usize]| {
                part.iter().map(|&i| (Vec3::from(draws[0].mesh.vertices[i].pos) - at).reject_from_normalized(along).length() - handle.radius).fold(f32::INFINITY, f32::min)
            };
            let gaps = [0, 1, 2, 3, 4, 5].map(|p| room(&skin[0][p]));
            assert!(gaps[0] < 0.004 && gaps[1..].iter().all(|g| *g < 0.002), "{what}, off-hand, {t:.2} s: {gaps:.3?} m off the handle");
            assert!(gaps.iter().all(|g| *g > -0.006), "{what}, off-hand, {t:.2} s: {gaps:.3?} m into the handle");
        }
    };
    for held in [Held::Rifle, Held::Pistol, Held::Machete, Held::Great, Held::Dual, Held::Staff, Held::Spear, Held::Dagger, Held::Hatchet] {
        h.set_held(held);
        // A gun comes up to the shoulder first.
        for _ in 0..12 {
            t += 1.0 / 30.0;
            h.pose(&AnimState { grounded: true, action: -1.0, ..Default::default() }, &Hill(0.0), t);
        }
        for speed in [0.0f32, 1.4, 4.2] {
            for aim in [-0.6f32, 0.0, 0.7] {
                for _ in 0..12 {
                    t += 1.0 / 30.0;
                    let a = AnimState { mode: AvatarMode::Walk, pos: Vec3::Z * speed * t, velocity: Vec3::Z * speed, speed, grounded: true, action: -1.0, aim_pitch: aim, ..Default::default() };
                    check(&mut h, held, &a, t, &format!("{held:?} at {speed} m/s, aim {aim}"));
                }
            }
        }
        let arms = match held {
            Held::Machete => Arms::Blade,
            Held::Great => Arms::Great,
            Held::Dual => Arms::Dual,
            Held::Staff => Arms::Staff,
            Held::Spear => Arms::Spear,
            Held::Dagger => Arms::Dagger,
            Held::Hatchet => Arms::Hatchet,
            _ => continue,
        };
        for angle in [-135.0f32, -45.0, 0.0, 45.0, 90.0, 180.0] {
            let play = std::sync::Arc::new(Move::new(Blow::Cut { angle }, arms, Target::at(1.1, 1.3), true, None));
            serial += 1;
            let start = Vec3::Z * 3.0;
            for f in 0..(play.end * 30.0) as usize {
                t += 1.0 / 30.0;
                let cue = Cue { play: play.clone(), time: f as f32 / 30.0, pos: start, yaw: 0.0, serial, alive: t, guard: false };
                h.set_fight(Some(&cue));
                let a = AnimState { mode: AvatarMode::Walk, pos: start, grounded: true, action: -1.0, ..Default::default() };
                check(&mut h, held, &a, t, &format!("{held:?} cut {angle}, {:.2} s in", cue.time));
            }
            h.set_fight(None);
        }
    }
}

#[test]
fn the_face_blinks_and_looks_around_and_the_lashes_go_along() {
    let mut p = GamePerson::named(PLAYER, 200).unwrap();
    let skin = p.person.pose(&foreplay_people::PoseSpec::rest()).unwrap();
    let rest = p.person.resting;
    let mut face = |t: f32| {
        p.live(&foreplay_people::FaceMuscles::default(), t);
        p.draws(&skin, Vec3::ZERO, Quat::IDENTITY, Mat4::IDENTITY)[1].mesh.clone()
    };
    let open = face(0.0);
    let times = || (0..1200).map(|i| i as f32 * 0.02);
    let shut = times().find(|&t| rest.at(t).blink[0] > 0.98).expect("a blink in 24 s");
    let aside = times().find(|&t| rest.at(t).look_side[0].abs() > 0.1).expect("a glance in 24 s");
    let most = |m: &crate::mesh::Mesh, f: &dyn Fn(&crate::mesh::Vertex, &crate::mesh::Vertex) -> f32| m.vertices.iter().zip(&open.vertices).map(|(a, b)| f(a, b)).fold(0.0, f32::max);
    let moved = most(&face(shut), &|a, b| Vec3::from(a.pos).distance(b.pos.into()));
    assert!((0.004..0.02).contains(&moved), "the lashes move {:.1} mm in a blink", moved * 1000.0);
    let changed = most(&face(aside), &|a, b| (a.color[1] - b.color[1]).abs());
    assert!(changed > 0.1, "the iris stays where it was: {changed}");
    assert_eq!(face(0.0).vertices.iter().map(|v| v.pos).collect::<Vec<_>>(), open.vertices.iter().map(|v| v.pos).collect::<Vec<_>>());
}

/// Seen from behind, the player is posed beside the game: every picture shows a new pose, the one
/// of the picture before at the place of this one, with the weapon in the hand.
#[test]
fn the_player_posed_aside_is_one_picture_late() {
    let walk = |aside: bool| {
        let mut h = player();
        h.person.as_mut().unwrap().steady = true;
        let mut seen = Vec::new();
        for i in 0..90u8 {
            let t = f32::from(i) / 60.0;
            // off it and on again, as when the view changes
            h.person.as_mut().unwrap().aside = aside && !(40..50).contains(&i);
            let yaw = 0.01 * f32::from(i);
            let a = AnimState { grounded: true, action: -1.0, speed: 1.4, velocity: Vec3::Z * 1.4, yaw, pos: Vec3::Z * 1.4 * t, ..Default::default() };
            let draws = h.pose(&a, &Hill(0.0), t);
            let hips = h.model().transform_point3(h.person.as_ref().unwrap().joint(HIPS).unwrap());
            let skin = draws.iter().max_by_key(|d| d.mesh.vertices.len()).unwrap();
            let points: Vec<Vec3> = skin.mesh.vertices.iter().step_by(97).map(|v| skin.model.transform_point3(v.pos.into()) - hips).collect();
            seen.push(points);
        }
        seen
    };
    let (now, late) = (walk(false), walk(true));
    let apart = |a: &[Vec3], b: &[Vec3]| a.iter().zip(b).map(|(a, b)| a.distance(*b)).sum::<f32>() / a.len() as f32;
    let (mut same, mut before) = (0.0f32, 0.0f32);
    for i in 1..90 {
        assert_eq!(now[i].len(), late[i].len(), "{i}");
        // the first one after a change is made at once
        if (40..=50).contains(&i) {
            same = same.max(apart(&now[i], &late[i]));
        } else {
            before = before.max(apart(&now[i - 1], &late[i]));
        }
    }
    println!("off by {:.2} mm at once, {:.2} mm from the pose before", same * 1e3, before * 1e3);
    assert!(same < 1.5e-3 && before < 1.5e-3);
}
