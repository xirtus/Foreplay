use super::*;

fn region(lips: f32, lids: f32, cheeks: f32) -> RegionSample {
    RegionSample { lips, lids, cheeks, face: 1.0 - lips, ..RegionSample::default() }
}

fn look(makeup: Makeup, melanin: f32) -> SkinLook {
    SkinLook { melanin, makeup, seed: 5, ..SkinLook::default() }
}

/// Lip, lid over the eye, cheek, and the back of the neck.
fn places() -> [(Vec3, RegionSample); 4] {
    [
        (Vec3::new(0.4, 155.2, 13.5), region(1.0, 0.0, 0.0)),
        (Vec3::new(3.3, 162.95, 11.5), region(0.0, 1.0, 0.0)),
        (Vec3::new(4.4, 159.2, 11.0), region(0.0, 0.0, 1.0)),
        (Vec3::new(1.0, 152.0, -4.0), RegionSample::default()),
    ]
}

fn seen(m: Makeup, melanin: f32) -> [Vec3; 4] {
    places().map(|(p, r)| skin_albedo(p, &r, &look(m, melanin)))
}

fn light(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

#[test]
fn a_bare_face_is_as_it_was() {
    let none = Makeup::default();
    // Its dials do nothing either.
    let dials = Makeup { strength: 1.4, worn: 0.8, on_lips: 1.5, ..none };
    assert_eq!(seen(none, 0.3), seen(dials, 0.3));
    let (p, r) = places()[2];
    let f = dials.finish(p, &r, &look(dials, 0.3), 0.4);
    assert_eq!((f.rough, f.pearl, f.filled), (0.4, Vec3::ZERO, 0.0));
    let b = BrowShape { height: 0.5, arch: 0.5, drop: 0.5, thickness: 0.5, density: 0.5 };
    assert_eq!(dials.brow(b), b);
}

#[test]
fn every_style_shows_and_stays_on_the_face() {
    for s in &STYLES {
        for melanin in [0.05, 0.45, 0.9] {
            let (bare, on) = (seen(Makeup::default(), melanin), seen(s.on(melanin), melanin));
            let moved: f32 = bare.iter().zip(on).map(|(a, b)| a.distance(b) / light(*a)).sum();
            // "Tidied" is meant to go unnoticed; it still does something.
            assert!(moved > 0.02, "{} cannot be seen on {melanin}: {moved}", s.name);
            assert_eq!(bare[3], on[3], "{} on the neck", s.name);
            assert!(on.iter().all(|c| c.min_element() >= 0.0 && c.max_element() <= 1.0), "{}", s.name);
        }
        assert_eq!(STYLES.iter().filter(|o| o.name.eq_ignore_ascii_case(s.name)).count(), 1);
        assert_eq!(Style::named(&s.name.to_lowercase()).map(|o| o.name), Some(s.name));
        assert!(!s.about.is_empty());
    }
}

#[test]
fn no_two_styles_look_alike() {
    let all: Vec<_> = STYLES.iter().map(|s| (s.name, seen(s.on(0.2), 0.2))).collect();
    for (i, (a, x)) in all.iter().enumerate() {
        for (b, y) in &all[..i] {
            let apart: f32 = x.iter().zip(y).map(|(p, q)| (light(*p).sqrt() - light(*q).sqrt()).abs() + p.normalize().distance(q.normalize())).sum();
            assert!(apart > 0.03, "{a} and {b}: {apart}");
        }
    }
}

#[test]
fn base_does_not_turn_deep_skin_grey() {
    for s in &STYLES {
        let (bare, on) = (seen(Makeup::default(), 0.85)[2], seen(s.on(0.85), 0.85)[2]);
        let warm = |c: Vec3| c.x / c.z;
        assert!(warm(on) > 0.6 * warm(bare), "{}: {bare} {on}", s.name);
        assert!(light(on) < 1.6 * light(bare), "{}: {bare} {on}", s.name);
    }
}

#[test]
fn it_comes_off_during_the_day_and_with_its_dial() {
    let m = Style::named("Classic red").unwrap().on(0.1);
    let bare = seen(Makeup::default(), 0.1)[0];
    let far = |m: Makeup| seen(m, 0.1)[0].distance(bare);
    let (fresh, noon, late) = (far(m), far(Makeup { worn: 0.5, ..m }), far(Makeup { worn: 1.0, ..m }));
    assert!(fresh > noon && noon > late && late > 0.0, "{fresh} {noon} {late}");
    assert!(far(Makeup { on_lips: 0.0, ..m }) < 0.02 * fresh);
    assert!(far(Makeup { strength: 0.5, ..m }) < fresh);
}

#[test]
fn the_wing_runs_up_past_the_corner() {
    let m = Style::named("Pin-up").unwrap().on(0.1);
    let at = |x: f32, y: f32| m.eye_zones(x, y, 0, 5).map_or(0.0, |z| z.liner);
    assert!(at(4.95, 162.45) > 0.8, "{}", at(4.95, 162.45));
    assert!(at(4.95, 161.8) < 0.05 && at(6.0, 163.3) < 0.05);
    // Both sides are drawn by the same hand, not by a mirror.
    let right = |x: f32, y: f32| m.eye_zones(x, y, 1, 5).map_or(0.0, |z| z.liner);
    let apart = (0..40).map(|i| 4.6 + 0.02 * i as f32).any(|x| (at(x, 162.1 + 0.8 * (x - 4.5)) - right(x, 162.1 + 0.8 * (x - 4.5))).abs() > 0.02);
    assert!(apart);
}

#[test]
fn eris_and_this_name_the_same_looks() {
    use foreplay_eris::living::makeup::LOOKS;
    assert!(LOOKS.into_iter().eq(STYLES.iter().map(|s| s.name)), "{LOOKS:?}");
}

/// Lashes in order along a lid: straight, forward and up, a third of a
/// millimetre apart.
fn lid_of_lashes() -> Vec<HairStrand> {
    (0..40)
        .map(|k| {
            let root = Vec3::new(0.02 + 0.0003 * k as f32, 1.62, 0.1);
            let points = (0..9).map(|s| root + Vec3::new(0.0, 0.0006, 0.0008) * s as f32).collect();
            HairStrand { points, root_width: 0.0001, tip_width: 0.00001 }
        })
        .collect()
}

#[test]
fn mascara_joins_lashes_in_small_groups() {
    let gaps = |m: Makeup| -> Vec<f32> {
        let on = m.lashes(lid_of_lashes(), Vec3::splat(0.02), 7);
        assert_eq!(on.len(), 40);
        on.windows(2).map(|w| (w[0].0.points[8] - w[1].0.points[8]).length()).collect()
    };
    let bare = gaps(Makeup::default());
    assert!(bare.iter().all(|g| (g - 0.0003).abs() < 1e-5));
    let made_up = gaps(Style::named("Smoky").unwrap().on(0.3));
    let joined = made_up.iter().filter(|g| **g < 0.0002).count();
    // Mostly closer to a neighbour, yet never one single clump.
    assert!((18..36).contains(&joined), "{joined} of 39 stick together");
    assert!(made_up.iter().any(|g| *g > 0.0004));
}

#[test]
fn the_line_of_the_lashes_stops_at_the_corner() {
    let on = |x: f32, y: f32| lash_line(Vec3::new(x, y, 11.0), 1.0).x;
    assert!(on(3.41, 162.74) < 0.6);
    assert!(on(-3.41, 162.74) < 0.6);
    assert_eq!(on(4.62, 162.0), 1.0);
    assert_eq!(on(3.3, 162.95), 1.0);
    assert_eq!(lash_line(Vec3::new(3.41, 162.74, 11.0), 0.0), Vec3::ONE);
}
