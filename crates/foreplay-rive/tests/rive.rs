//! Layers break as the real ones do.

use bevy_math::{Vec3, vec3};
use foreplay_rive::{Blood, Hold, Rive, Sheet, Stuff};

const FREE: fn(usize, u32, Vec3) -> (f32, Vec3) = |_, _, _| (1.0, Vec3::Y);

fn flat(stuff: Stuff, high: f32, radius: f32) -> Sheet {
    Sheet::patch(
        stuff,
        [Vec3::Y * high, Vec3::Y, Vec3::X],
        radius,
        0.008,
        |p| Some((p, Vec3::Y)),
    )
}

/// Two hands take a patch at both sides of a cut in its middle and draw it apart by `far` each.
fn drawn_apart(stuff: Stuff, far: f32) -> (usize, Rive) {
    let mut s = flat(stuff, 0.0, 0.10);
    s.fast.iter_mut().for_each(|f| *f = false);
    let hands: Vec<(u32, Vec3)> = (0..s.at.len())
        .filter(|&i| s.at[i].x.abs() > 0.05)
        .map(|i| (i as u32, s.at[i]))
        .collect();
    let mut r = Rive::new(vec![s]);
    r.yields = 1.0;
    let cut = r.shear(0, vec3(0.0, 0.0, -0.02), vec3(0.0, 0.0, 0.02));
    assert!(cut >= 3, "{cut} points came apart");
    r.broke();
    for step in 1..=90 {
        let t = (step as f32 / 60.0).min(1.0);
        let holds: Vec<Hold> = hands
            .iter()
            .map(|&(point, at)| Hold {
                sheet: 0,
                point,
                to: at + Vec3::X * at.x.signum() * far * t,
            })
            .collect();
        r.step(1.0 / 60.0, Vec3::ZERO, &holds, &FREE);
    }
    (r.broke().iter().filter(|b| !b.web).count(), r)
}

#[test]
fn a_cut_in_skin_gapes_but_does_not_run() {
    let (broke, r) = drawn_apart(Stuff::HIDE, 0.009);
    assert_eq!(broke, 0, "skin ripped");
    let s = &r.sheets[0];
    let lips: Vec<Vec3> = s
        .open()
        .iter()
        .flatten()
        .map(|&i| s.at[i as usize])
        .filter(|p| p.length() < 0.03)
        .collect();
    let wide =
        lips.iter().map(|p| p.x).fold(0.0, f32::max) - lips.iter().map(|p| p.x).fold(0.0, f32::min);
    assert!(wide > 0.01, "the cut is only {wide} m wide");
}

#[test]
fn a_cut_in_muscle_runs_on() {
    let (broke, r) = drawn_apart(Stuff::WALL, 0.030);
    assert!(broke > 8, "only {broke} points broke");
    let s = &r.sheets[0];
    let long = s
        .open()
        .iter()
        .flatten()
        .map(|&i| s.at[i as usize])
        .filter(|p| p.x.abs() < 0.03)
        .map(|p| p.z.abs())
        .fold(0.0, f32::max);
    assert!(long > 0.05, "the tear ends {long} m from the middle");
}

#[test]
fn a_flap_of_skin_peels_off_the_flesh() {
    let mut r = Rive::new(vec![
        flat(Stuff::HIDE, 0.006, 0.12),
        flat(Stuff::WALL, 0.0, 0.12),
    ]);
    // Three snips free a tongue of skin at three sides.
    for [a, b] in [
        [[-0.03, -0.04], [-0.03, 0.04]],
        [[-0.03, 0.04], [0.05, 0.04]],
        [[-0.03, -0.04], [0.05, -0.04]],
    ] {
        r.shear(0, vec3(a[0], 0.0, a[1]), vec3(b[0], 0.0, b[1]));
    }
    for _ in 0..12 {
        r.step(1.0 / 60.0, Vec3::NEG_Y * 9.81, &[], &FREE);
    }
    let webs = |r: &mut Rive| r.broke().iter().filter(|b| b.web).count();
    let before = webs(&mut r);
    // Teeth take its tip, and nothing of the skin on the other side of the cut.
    let s = &r.sheets[0];
    let held: Vec<(u32, Vec3)> = s
        .grip(vec3(-0.03, 0.003, 0.0), Vec3::X, 0.014)
        .into_iter()
        .map(|i| (i, s.at[i as usize]))
        .collect();
    assert!(
        held.iter().map(|h| h.1.x + 0.03).sum::<f32>() > 0.0015 * held.len() as f32,
        "it bit both lips"
    );
    assert!(held.len() > 3);
    for step in 1..=90 {
        let t = step as f32 / 90.0;
        let holds: Vec<Hold> = held
            .iter()
            .map(|&(point, at)| Hold {
                sheet: 0,
                point,
                to: at + vec3(0.05, 0.10, 0.0) * t,
            })
            .collect();
        r.step(1.0 / 60.0, Vec3::NEG_Y * 9.81, &holds, &FREE);
    }
    let news = r.broke();
    let peeled = news.iter().filter(|b| b.web && b.sheet == 0).count();
    assert!(peeled > 25, "only {peeled} webs gave way, {before} before");
    assert!(
        news.iter().all(|b| b.web || b.sheet == 1),
        "the skin itself ripped"
    );
    assert!(
        r.sheets
            .iter()
            .flat_map(|s| &s.at)
            .all(|p| p.is_finite() && p.length() < 0.3)
    );
}

#[test]
fn it_lies_still_when_nothing_pulls() {
    let mut r = Rive::new(vec![
        flat(Stuff::HIDE, 0.006, 0.10),
        flat(Stuff::WALL, 0.0, 0.10),
    ]);
    for _ in 0..60 {
        r.step(1.0 / 60.0, Vec3::NEG_Y * 9.81, &[], &FREE);
    }
    assert!(r.broke().is_empty());
    for s in &r.sheets {
        for (p, rest) in s.at.iter().zip(&s.rest) {
            assert!(p.distance(rest.0) < 0.012, "{} went to {p}", rest.0);
        }
    }
}

#[test]
fn blood_runs_down_and_none_is_lost() {
    // A wall, leaning back a little.
    let n = vec3(1.0, 0.3, 0.0).normalize();
    let s = Sheet::patch(Stuff::HIDE, [Vec3::Y, n, Vec3::Z], 0.12, 0.008, |p| {
        Some((p, n))
    });
    let mut r = Rive::new(vec![s]);
    let mut b = Blood::new(1.0);
    r.shear(0, vec3(0.0, 1.0, -0.02), vec3(0.0, 1.0, 0.02));
    b.from(&r.broke());
    for _ in 0..240 {
        r.step(1.0 / 60.0, Vec3::NEG_Y * 9.81, &[], &FREE);
        b.step(1.0 / 60.0, &[&r.sheets[0]], Vec3::NEG_Y, &|_| 0.0);
    }
    assert!(b.lost > 1.0e-6, "{} cubic metres", b.lost);
    let s = &r.sheets[0];
    let high = |m: &foreplay_rive::Mark| {
        let t = s.faces[m.face as usize].map(|i| s.at[i as usize]);
        (t[0] * m.on.x + t[1] * m.on.y + t[2] * m.on.z).y
    };
    let (low, top) = b
        .marks
        .iter()
        .map(high)
        .fold((9.0f32, 0.0f32), |a, y| (a.0.min(y), a.1.max(y)));
    assert!(low < 0.93, "it runs only down to {low}");
    assert!(top < 1.02, "it ran up to {top}");
    assert!(
        b.drops.iter().any(|d| d.fell),
        "nothing drips to the ground"
    );
    let gone: f32 = b.drops.iter().map(|d| d.much).sum();
    assert!(gone < b.lost, "{gone} fell, {} came out", b.lost);
}

#[test]
fn a_piece_comes_off_and_is_eaten() {
    let mut r = Rive::new(vec![flat(Stuff::HIDE, 0.0, 0.10)]);
    let tip = r.sheets[0].nearest(Vec3::ZERO);
    assert!(!r.eat(0, tip), "it ate what still belongs to the body");
    assert!(r.sever(0, |on| on.length() < 0.03) > 6);
    let own = r.sheets[0].whole(tip).iter().filter(|o| **o).count();
    assert!((20..90).contains(&own), "{own} points came off");
    assert!(r.eat(0, tip));
    r.step(0.1, Vec3::NEG_Y * 9.81, &[], &FREE);
    let s = &r.sheets[0];
    let area = |t: &[u32; 3]| {
        (s.at[t[1] as usize] - s.at[t[0] as usize])
            .cross(s.at[t[2] as usize] - s.at[t[0] as usize])
            .length()
            * 0.5
    };
    let inner: f32 = s
        .faces
        .iter()
        .filter(|t| {
            t.iter()
                .all(|&i| s.rest[s.root[i as usize] as usize].2.length() < 0.02)
        })
        .map(area)
        .sum();
    assert_eq!(inner, 0.0);
}

#[test]
fn a_piece_that_falls_comes_to_lie() {
    let mut r = Rive::new(vec![flat(Stuff::HIDE, 0.10, 0.08)]);
    r.sever(0, |on| on.length() < 0.04);
    r.yields = 1.0;
    let ground = |_: usize, _: u32, p: Vec3| (p.y, vec3(0.2, 1.0, 0.0).normalize());
    r.step(1.0, Vec3::NEG_Y * 9.81, &[], &ground);
    let tip = r.sheets[0].nearest(Vec3::ZERO) as usize;
    let was = r.sheets[0].at[tip];
    assert!(was.y.abs() < 0.01, "it lies at {was}");
    r.step(0.1, Vec3::NEG_Y * 9.81, &[], &ground);
    assert!(r.sheets[0].at[tip].distance(was) < 0.002, "it slides on");
}

#[test]
fn skin_ends_where_one_part_hides_another() {
    // A step of 20 cm at x = 0.05: a belly, and a thigh behind it.
    let step = |p: Vec3| Some((vec3(p.x, if p.x > 0.05 { -0.2 } else { 0.0 }, p.z), Vec3::Y));
    let sheet = Sheet::patch(
        Stuff::HIDE,
        [Vec3::ZERO, Vec3::Y, Vec3::X],
        0.1,
        0.006,
        step,
    );
    assert!(sheet.at.len() > 300 && sheet.at.iter().all(|p| p.y == 0.0 && p.x <= 0.05));
}

/// Teeth hold skin over the middle of flesh and move it by `way`; how far the flesh right
/// under them goes along.
fn goes_along(way: Vec3) -> f32 {
    let mut r = Rive::new(vec![
        flat(Stuff::HIDE, 0.006, 0.08),
        flat(Stuff::WALL, 0.0, 0.08),
    ]);
    r.yields = 1.0;
    let held: Vec<(u32, Vec3)> = (0..r.sheets[0].at.len())
        .map(|i| (i as u32, r.sheets[0].at[i]))
        .filter(|(_, p)| vec3(p.x, 0.0, p.z).length() < 0.06)
        .collect();
    let under = r.sheets[1].nearest(Vec3::ZERO) as usize;
    let before = r.sheets[1].at[under];
    for step in 1..=30 {
        let t = (step as f32 / 20.0).min(1.0);
        let holds: Vec<Hold> = held
            .iter()
            .map(|&(point, at)| Hold {
                sheet: 0,
                point,
                to: at + way * t,
            })
            .collect();
        r.step(1.0 / 60.0, Vec3::ZERO, &holds, &FREE);
    }
    (r.sheets[1].at[under] - before).dot(way.normalize())
}

#[test]
fn held_skin_takes_the_flesh_along() {
    let up = goes_along(Vec3::Y * 0.003);
    assert!(up > 0.0025, "the flesh came up only {up} m");
    let down = goes_along(Vec3::NEG_Y * 0.010);
    assert!(down > 0.009, "the flesh gave way only {down} m");
}

#[test]
fn a_cut_that_opens_nothing_does_not_bleed() {
    let mut r = Rive::new(vec![flat(Stuff::HIDE, 0.0, 0.08)]);
    assert_eq!(r.shear(0, Vec3::ZERO, Vec3::ZERO), 0);
    assert!(r.broke().is_empty());
}
