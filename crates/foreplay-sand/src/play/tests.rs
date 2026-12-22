//! The beach without a picture: every scene to its end, every tool, and the game.
use super::*;
use crate::play::{tools::Bucket, tour};

const STEP: f32 = 1.0 / 60.0;

fn sound(p: &Play, what: &str) {
    let c = &p.st.c;
    let fine = c.eye.is_finite() && c.turn.is_finite() && c.fov.is_finite();
    assert!(fine, "{what}: the camera is lost");
    assert!(p.body.pos.is_finite(), "{what}: the body is lost");
    let above = c.eye.y - p.st.surf(c.eye);
    assert!(above > 0.0, "{what}: the camera is {above} m from the sand");
}
/// Watch scene `act` to its end.
fn watch(id: &str) {
    let act = ACTS.iter().position(|a| a.id == id).unwrap_or(usize::MAX);
    let mut b = Beach::new();
    b.watch(act);
    let mut most = 0.0f64;
    for n in 0..60 * 120 {
        b.frame(STEP, &Input::default());
        if b.act != act {
            println!(
                "{id}: {:.1} s, at most {:.0} g unaccounted for",
                n as f32 * STEP,
                most * 1e3
            );
            assert!(n > 60 * 10, "{id} is over after {n} frames");
            assert_eq!(b.act, (act + 1) % ACTS.len());
            return;
        }
        let p = b.play();
        sound(&p, id);
        if n % 30 == 0 {
            most = most.max(p.missing().abs());
        }
        assert!(p.st.c.seen().count() < 400, "{id} leaves things behind");
    }
    panic!("{id} never ends");
}
macro_rules! scenes { ($($name:ident)*) => { $(#[test] fn $name() { watch(stringify!($name)); })* } }
scenes!(walk swash hands hole three castle drip tide);

#[test]
fn every_tool_works_and_no_sand_goes_missing() {
    let mut b = Beach::new();
    b.begin(false);
    let mut i = Input::default();
    let (mut spade, mut bucket, mut behind) = (0.0f32, 0.0f32, 0.0f32);
    let mut tower = false;
    let mut laid = 0.0f32;
    let (mut ball, mut built) = (0.0f32, 0.0f32);
    for n in 0..=tour::LAST {
        tour::cue(n, &mut b.play_mut(), &mut i);
        b.frame(STEP, &i);
        let p = b.play();
        sound(&p, "the tour");
        spade = spade.max(p.spade.kg);
        bucket = bucket.max(p.bucket.kg);
        tower |= p.st.s.built() > 5.0;
        ball = ball.max(p.rolling.r.kg);
        if n == 1820 {
            built = p.st.s.built();
        }
        if p.camera == Camera::Third {
            behind = behind.max((p.st.c.eye - p.eye.0).length());
        }
        match n {
            190 => assert!(p.arms.kg > 0.1, "nothing was scooped"),
            262 => assert!(!p.arms.has(), "the ball is still in the hand"),
            2385 => assert!(p.digger.s.kg > 5.0, "shovel: {} kg", p.digger.s.kg),
            2460 => assert!(p.digger.s.kg == 0.0, "the load is still on the shovel"),
            2539 => laid = p.st.s.built(),
            2600 => assert!(p.st.s.built() - laid > 5.0, "no block was laid"),
            2870 => assert!(
                p.fort.g.as_ref().is_some_and(|g| g.placed > 5),
                "no wall goes up"
            ),
            1120 => assert!(p.arms.wet > 0.9, "no soaked sand: {}", p.arms.wet),
            _ => {}
        }
        if n % 30 == 0 {
            let m = p.missing();
            assert!(m.abs() < 0.12, "frame {n}: {m} kg missing");
            // nothing hangs in the air: what rests, rests on sand
            for l in &p.st.s.d.l {
                let up = (l.x.y - p.st.s.surf(l.x.x, l.x.z)).min(p.st.world_sd(g3(l.x)));
                assert!(
                    l.rest < 0.5 || up < l.r * 2.0 + 0.05,
                    "frame {n}: a lump rests {up} m up"
                );
            }
        }
    }
    assert!(
        spade > 3.0 && bucket > 5.0 && tower,
        "{spade} {bucket} {tower}"
    );
    // the big ball grew on damp sand, and both balls of the sand man went in as built sand
    let p = b.play();
    let gain = laid - built;
    assert!(p.fort.g.as_ref().is_some_and(|g| g.done()), "the fort");
    assert!(
        ball > 5.0 && gain > ball * 1.5,
        "ball {ball} kg, built {gain} kg more"
    );
    // drips stand on the beach by now, and still the camera finds its place behind you
    assert!(behind > 2.0, "{behind}");
}
#[test]
fn the_tide_takes_a_lone_tower() {
    let mut b = Beach::new();
    b.begin(true);
    {
        let mut p = b.play_mut();
        p.ready();
        assert_eq!(
            p.game.phase,
            game::Phase::Build,
            "there is nothing to put the flag on"
        );
        let at = p.body.pos + p.you.fwd() * 1.2;
        let at = p.st.down(at);
        tools::turn_out(&mut p.st, at, 0.0, Bucket::full(), 0.5);
        p.st.s.ledger_source(Bucket::full());
        p.ready();
        assert_eq!(p.game.phase, game::Phase::Tide);
    }
    for n in 0..60 * 200 {
        b.frame(STEP, &Input::default());
        if b.play().game.over {
            println!("the flag stood {:.0} s", b.play().game.held);
            break;
        }
        sound(&b.play(), "the game");
        assert!(n < 60 * 199, "the game never ends");
    }
    let g = b.play().game;
    assert!(g.held > 20.0 && (g.won || g.held < 180.0), "{g:?}");
}
