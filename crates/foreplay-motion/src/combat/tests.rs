use super::*;

const DT: f32 = 1.0 / 120.0;

fn every() -> Vec<(Blow, Arms, Target, bool)> {
    let mut v = Vec::new();
    for arms in [Arms::Fists, Arms::Blade, Arms::Great] {
        for (blow, h) in repertoire(arms) {
            for left in [true, false] {
                for height in [h[0], 0.5 * (h[0] + h[1]), h[1]] {
                    for step in [-0.05, 0.12, 0.35] {
                        v.push((blow, arms, Target::at(reach(blow, arms) + step, height), left));
                    }
                }
            }
        }
    }
    v
}

struct Seen {
    slide: f32,
    under: f32,
    pop: f32,
    speed: f32,
    at: (f32, String),
    /// Furthest wrist bend and forearm roll, degrees.
    wrist: f32,
    roll: f32,
    /// Second hand off the grip, metres.
    off: f32,
}

fn play(m: &Move) -> Seen {
    let (sk, rig) = body();
    let mut f = Frame::default();
    let mut s = Seen { slide: 0.0, under: 0.0, pop: 0.0, speed: 0.0, at: (0.0, String::new()), wrist: 0.0, roll: 0.0, off: 0.0 };
    let mut last: Option<(Frame, Vec<Vec3>)> = None;
    let steps = (m.end / DT) as usize;
    for i in 0..=steps {
        let t = i as f32 * DT;
        m.at(t, 0.0, &sk, &rig, &mut f);
        assert!(f.rot.iter().all(|q| q.is_finite()), "{:?} at {t}", m.blow);
        if m.arms == Arms::Great {
            let at = |n: &str| f.globals.pos[sk.find(&[n]).unwrap()];
            s.off = s.off.max((at("RightHand").distance(at("LeftHand")) - 0.15).abs());
        }
        for side in ["Left", "Right"] {
            let [a, e, h] = ["Arm", "ForeArm", "Hand"].map(|j| sk.find(&[&format!("{side}{j}")]).unwrap());
            s.wrist = s.wrist.max((f.rot[h] * Vec3::X).angle_between(Vec3::X).to_degrees());
            let _ = (a, e);
            s.roll = s.roll.max(2.0 * twist_about(f.rot[h], Vec3::X).to_degrees().abs());
        }
        for (k, l) in rig.legs.iter().enumerate() {
            s.under = s.under.max(0.0 - f.globals.pos[l.toe].y.min(f.globals.pos[l.ankle].y - 0.02));
            if let Some((p, _)) = &last
                && p.contact[k]
                && f.contact[k]
            {
                let d = f.globals.pos[l.toe] - p.globals.pos[l.toe];
                s.slide = s.slide.max(d.length() / DT);
            }
        }
        if let Some((p, v0)) = &last {
            let v: Vec<Vec3> = f.globals.pos.iter().zip(&p.globals.pos).map(|(a, b)| (*a - *b) / DT).collect();
            if !v0.is_empty() {
                for (j, (a, b)) in v.iter().zip(v0).enumerate() {
                    let a = (*a - *b).length() / DT;
                    if a > s.pop {
                        s.pop = a;
                        s.at = (t / m.hit, sk.names[j].clone());
                    }
                }
            }
            s.speed = s.speed.max((f.striker - p.striker).length() / DT);
            last = Some((f.clone(), v));
        } else {
            last = Some((f.clone(), vec![]));
        }
    }
    s
}

fn nearest(m: &Move, to: Target) -> f32 {
    let (sk, rig) = body();
    let mut f = Frame::default();
    let p = Vec3::new(to.left, to.height, to.ahead);
    (0..=20)
        .map(|i| {
            m.at(m.hit * 0.8 + (m.through - m.hit * 0.8) * i as f32 / 20.0, 0.0, &sk, &rig, &mut f);
            f.blade.map_or(f.striker.distance(p), |(a, q)| {
                let d = q * Vec3::Z;
                (a + d * (p - a).dot(d).clamp(0.1, 1.0)).distance(p)
            })
        })
        .fold(f32::INFINITY, f32::min)
}

#[test]
fn every_blow_lands_with_planted_feet_and_whole_joints() {
    for (blow, arms, to, left) in every() {
        let m = Move::new(blow, arms, to, left, None);
        let s = play(&m);
        let what = format!("{blow:?} {arms:?} {to:?} left {left}, worst {:?}", s.at);
        let miss = nearest(&m, to);
        // Backhand cuts at someone too close are the hardest.
        assert!(miss < 0.15, "misses by {miss}: {what}");
        assert!(s.slide < 0.03, "a standing foot slides {} m/s: {what}", s.slide);
        assert!(s.under < 0.005, "a foot {} m under the floor: {what}", s.under);
        assert!(s.pop < 2600.0, "a joint jumps, {} m/s2: {what}", s.pop);
        assert!(s.wrist < 105.0 && s.roll < 135.0, "wrist {} forearm {}: {what}", s.wrist, s.roll);
        assert!(s.off < 0.12, "second hand {} m off the grip: {what}", s.off);
    }
}

#[test]
fn blows_are_as_fast_as_in_good_fights() {
    // Knuckles, feet and blade, metres a second (measured: punches 9 to 15,
    // kicks up to 26, blades well over 15).
    for (blow, arms, h, least) in [
        (Blow::Straight { lead: true }, Arms::Fists, 1.55, 9.0),
        (Blow::Straight { lead: false }, Arms::Fists, 1.55, 9.0),
        (Blow::RoundKick, Arms::Fists, 1.4, 12.0),
        (Blow::Cut { angle: -45.0 }, Arms::Blade, 1.3, 15.0),
        (Blow::Cut { angle: -90.0 }, Arms::Great, 1.3, 15.0),
    ] {
        let m = Move::new(blow, arms, Target::at(reach(blow, arms) + 0.1, h), true, None);
        let v = play(&m).speed;
        assert!(v > least, "{blow:?} {arms:?}: {v} m/s");
    }
}

#[test]
fn power_comes_from_the_ground_up() {
    let (sk, rig) = body();
    let m = Move::new(Blow::Straight { lead: false }, Arms::Fists, Target::at(0.95, 1.55), true, None);
    let mut f = Frame::default();
    let fastest = |j: &str, hand: bool| {
        let j = sk.find(&[j]).unwrap();
        let mut f0 = Frame::default();
        let mut best = (0.0, 0.0);
        for i in 1..(m.hit * 240.0) as usize + 8 {
            let t = i as f32 / 240.0;
            m.at(t - 1.0 / 240.0, 0.0, &sk, &rig, &mut f0);
            let mut f1 = Frame::default();
            m.at(t, 0.0, &sk, &rig, &mut f1);
            let v = if hand { f1.globals.pos[j].distance(f0.globals.pos[j]) } else { f1.globals.rot[j].angle_between(f0.globals.rot[j]) };
            if v > best.1 {
                best = (t, v);
            }
        }
        best.0
    };
    let (hips, chest, hand) = (fastest("Hips", false), fastest("Chest", false), fastest("RightHand", true));
    assert!(hips < chest && chest < hand, "hips {hips}, chest {chest}, hand {hand}");
    m.at(0.0, 0.0, &sk, &rig, &mut f);
}

#[test]
fn moves_start_and_end_in_the_guard() {
    let (sk, rig) = body();
    let (mut a, mut b) = (Frame::default(), Frame::default());
    let all = every().into_iter().step_by(7).chain([Arms::Fists, Arms::Blade, Arms::Great].into_iter().flat_map(|arms| {
        [Blow::Block, Blow::Slip { left: true }, Blow::Slip { left: false }, Blow::Duck, Blow::Dodge { left: 0.6, ahead: -0.6 }, Blow::Hurt { left: 0.4, ahead: -0.9, power: 1.0 }]
            .into_iter()
            .flat_map(move |blow| [true, false].map(|left| (blow, arms, Target::at(0.0, 1.5), left)))
    }));
    for (blow, arms, to, left) in all {
        let m = Move::new(blow, arms, to, left, None);
        for (t, left) in [(0.0, left), (m.end, m.ends_left)] {
            m.at(t, 0.0, &sk, &rig, &mut a);
            Move::guard(arms, left).at(0.0, 0.0, &sk, &rig, &mut b);
            for (j, (p, q)) in a.globals.pos.iter().zip(&b.globals.pos).enumerate() {
                let off = (*p - a.place).distance(*q);
                assert!(off < 0.03, "{blow:?} {arms:?} at {t}: {} is {off} m off the guard", sk.names[j]);
            }
        }
    }
}

#[test]
fn getting_hit_and_getting_away_keep_the_feet_honest() {
    for arms in [Arms::Fists, Arms::Blade, Arms::Great] {
        for k in 0..8 {
            let (left, ahead) = (k as f32 / 8.0 * std::f32::consts::TAU).sin_cos();
            for left_leads in [true, false] {
                for blow in [Blow::Dodge { left: left * 0.9, ahead: ahead * 0.9 }, Blow::Hurt { left, ahead, power: 0.3 }, Blow::Hurt { left, ahead, power: 1.0 }] {
                    for height in [1.1, 1.6] {
                        let m = Move::new(blow, arms, Target::at(0.0, height), left_leads, None);
                        let s = play(&m);
                        assert!(s.slide < 0.03 && s.under < 0.005 && s.pop < 2600.0, "{blow:?} {arms:?}: slide {} under {} pop {} {:?}", s.slide, s.under, s.pop, s.at);
                    }
                }
            }
        }
    }
}

#[test]
fn a_move_can_start_from_feet_anywhere() {
    let feet = [Stand { ball: Vec3::new(0.10, 0.025, 0.10), yaw: 5.0 }, Stand { ball: Vec3::new(-0.10, 0.025, 0.05), yaw: -5.0 }];
    let (sk, rig) = body();
    for (blow, arms, to, left) in every().into_iter().step_by(5) {
        let m = Move::new(blow, arms, to, left, Some(feet));
        let mut f = Frame::default();
        m.at(0.0, 0.0, &sk, &rig, &mut f);
        for (l, s) in rig.legs.iter().zip(feet) {
            let off = f.globals.pos[l.toe].distance(s.ball);
            assert!(off < 0.02, "{blow:?}: a foot starts {off} m away");
        }
        let s = play(&m);
        assert!(s.slide < 0.03 && nearest(&m, to) < 0.16, "{blow:?} {arms:?} {to:?}: slide {} miss {}", s.slide, nearest(&m, to));
    }
}

#[test]
#[ignore = "prints the table"]
fn table() {
    for (blow, arms, to, left) in every() {
        let m = Move::new(blow, arms, to, left, None);
        let s = play(&m);
        println!("{blow:?} {arms:?} h{:.2} d{:.2} left {left} miss {:.3} slide {:.2} under {:.3} acc {:.0} v {:.1} wrist {:.0} roll {:.0} off {:.2} at {:.2} {}", to.height, to.ahead, nearest(&m, to), s.slide, s.under, s.pop, s.speed, s.wrist, s.roll, s.off, s.at.0, s.at.1);
    }
}

