use super::*;
use crate::play::people::{GamePerson, PLAYER};
use crate::play::hero::Hero;
use foreplay_gameplay::{Surface, WaterSample, WorldQuery};
use foreplay_motion::own::Style;

struct Flat;
impl WorldQuery for Flat {
    fn height(&self, _: f32, _: f32) -> f32 {
        0.0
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
    let still = AnimState { grounded: true, action: -1.0, ..Default::default() };
    let mut h = Hero::andreas();
    h.use_person(PLAYER);
    h.use_learned_motion(Style::confident());
    for _ in 0..2_000 {
        h.pose(&still, &Flat, 0.0);
        if h.person.is_some() && h.moves_learned() {
            h.person.as_mut().unwrap().body.flesh.as_mut().unwrap().in_step = true;
            return h;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    panic!("the player never got built");
}

fn flesh(h: &Hero) -> &GameFlesh {
    h.person.as_ref().unwrap().body.flesh.as_ref().unwrap()
}

/// How far the flesh of the thighs is from the bones, metres.
fn thighs(h: &Hero) -> f32 {
    let p: &GamePerson = &h.person.as_ref().unwrap().body;
    let rest = &p.person.body.rest_positions;
    let k = p.person.rest_height();
    let of: Vec<f32> = (0..rest.len()).filter(|&i| (0.32..0.45).contains(&(rest[i][1] / k)) && rest[i][0].abs() < 0.2).map(|i| flesh(h).now[i].length()).collect();
    of.iter().sum::<f32>() / of.len() as f32
}

/// The player of the island stands, runs, jumps and lands: the flesh moves
/// with it, by no more than flesh does, and does not shake.
#[test]
fn the_player_has_flesh_that_runs_and_lands() {
    let mut h = player();
    let dt = 1.0 / 60.0;
    let (mut z, mut y, mut fall) = (0.0f32, 0.0f32, 0.0f32);
    let mut before: Vec<Vec<Vec3>> = Vec::new();
    let (mut stood, mut ran, mut landed, mut shakes, mut worst) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for f in 1..330 {
        let t = f as f32 * dt;
        let speed = if t < 1.0 { 0.0 } else { 5.0 };
        z += speed * dt;
        // Up off the ground at 3.5 s, and down again.
        if f == 210 {
            fall = 4.5;
        }
        let air = y > 0.0 || fall > 0.0;
        if air {
            y += fall * dt;
            fall -= 9.81 * dt;
            if y <= 0.0 {
                (y, fall) = (0.0, 0.0);
            }
        }
        let a = AnimState { mode: if air { AvatarMode::Air } else { AvatarMode::Walk }, pos: Vec3::new(0.0, y, z), velocity: Vec3::new(0.0, fall, speed), speed, grounded: !air, action: -1.0, ..Default::default() };
        h.pose(&a, &Flat, t);
        let now = flesh(&h).now.clone();
        assert_eq!(now.len(), h.person.as_ref().unwrap().body.person.body.rest_positions.len());
        assert!(now.iter().all(|m| m.is_finite() && m.length() < 0.06), "{t:.2} s: {:.3} m", now.iter().map(|m| m.length()).fold(0.0, f32::max));
        let much = thighs(&h);
        match t {
            t if (0.5..1.0).contains(&t) => stood = stood.max(much),
            t if (1.5..3.5).contains(&t) => ran = ran.max(much),
            t if (4.35..5.0).contains(&t) => landed = landed.max(much),
            _ => {}
        }
        if let [.., a, b] = &before[..] {
            for i in (0..now.len()).step_by(5) {
                let (p, q) = (b[i] - a[i], now[i] - b[i]);
                if p.dot(q) < 0.0 {
                    let turn = p.length().min(q.length());
                    if (1.1..3.5).contains(&t) {
                        shakes = shakes.max(turn);
                    }
                    worst = worst.max(turn);
                }
            }
        }
        before.push(now);
    }
    eprintln!("thighs: standing {:.1} mm, running {:.1}, landing {:.1}; turns round {:.1} mm in a frame of the run, {:.1} at worst", stood * 1e3, ran * 1e3, landed * 1e3, shakes * 1e3, worst * 1e3);
    assert!(ran > 2.0 * stood && ran > 0.001, "{stood} {ran}");
    assert!(landed > stood, "{stood} {landed}");
    assert!(shakes < 0.005, "flesh shakes {:.1} mm", shakes * 1e3);
    // At take-off the game changes both pose and speed within one frame.
    assert!(worst < 0.015, "flesh snaps {:.1} mm", worst * 1e3);
}

/// A slow computer needs several pictures for one step of the flesh. The breath
/// goes on through them.
#[test]
fn breath_goes_on_while_the_thread_is_busy() {
    let who = Person::new(&foreplay_people::PersonRecipe::default()).unwrap();
    let mut flesh = GameFlesh::new(&who);
    let calm = Vitals::new(foreplay_skin::Physique::default());
    flesh.busy = true;
    for f in 0..=60 {
        flesh.lay(&mut Laid::default(), Mat4::IDENTITY, Some(&calm), f as f32 / 60.0);
    }
    let breaths = calm.breaths_per_min() / 60.0;
    assert!((flesh.breath - breaths).abs() < 1e-3, "{} of a breath in a second, not {breaths}", flesh.breath);
}
