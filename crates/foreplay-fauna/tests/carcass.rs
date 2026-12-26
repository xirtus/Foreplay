//! Animals opened up: what is inside them stays the right size and in its place.

use bevy_math::Vec3;
use foreplay_fauna::unlace::{Guts, Bite, Layer, Opening, Place, Stuff};
use foreplay_fauna::{Plan, bone};

/// The zebra on its right side, opened behind the last rib.
fn opening(age: f32) -> Opening {
    Opening {
        bites: vec![Bite {
            at: Place::Trunk([18.0, 1.0, 0.4]),
            half: [0.26, 0.27, 0.34],
            deep: 0.14,
        }],
        gone: vec!["liver"],
        dragged: vec![],
        down: Vec3::NEG_X,
        scraps: 0.012,
        ribs: 0.0,
        just: false,
        age,
        cell: 0.014,
    }
}

fn litres(l: &Layer) -> f32 {
    let sum: f32 = l
        .faces
        .chunks(3)
        .map(|t| {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| l.points[i as usize].pos);
            a.dot(b.cross(c)) / 6.0
        })
        .sum();
    sum.abs() * 1000.0
}

#[test]
fn bones_lie_under_the_skin() {
    for plan in [Plan::zebra(5), Plan::horse(5)] {
        let layers = plan.bare_bones(0.008);
        let all: Vec<Vec3> = layers
            .iter()
            .flat_map(|l| &l.points)
            .map(|p| p.pos)
            .collect();
        assert!(all.len() > 20_000, "{} points", all.len());
        let out = all.iter().filter(|p| plan.outside(**p) > 0.006).count();
        assert!(
            (out as f32) < 0.02 * all.len() as f32,
            "{}: {out} of {} points stick out of the skin",
            plan.name,
            all.len()
        );
        assert!(
            layers
                .iter()
                .any(|l| l.stuff == Stuff::Tooth && !l.faces.is_empty())
        );
    }
}

#[test]
fn an_opened_zebra_holds_what_it_should() {
    let plan = Plan::zebra(5);
    let floor = plan.bones[bone::LOIN].head.x - 0.30;
    let above = |p: Vec3| p.x - floor;
    let whole = plan.grow_traced(0.014).indices.len();
    let c = plan.unlaced(&opening(0.0), &above);
    assert!(c.hide.indices.len() < whole && c.hide.indices.len() > whole / 2);
    for l in &c.layers {
        assert!(
            l.points
                .iter()
                .all(|p| p.pos.is_finite() && p.normal.is_finite() && p.colour.is_finite()),
            "{:?}",
            l.stuff
        );
        assert!(
            l.faces.iter().all(|&i| (i as usize) < l.points.len()),
            "{:?}",
            l.stuff
        );
    }
    // Plains zebras carry 174 kg of filled gut to the ton, stomach included.
    let gut: f32 = c
        .layers
        .iter()
        .filter(|l| matches!(l.stuff, Stuff::Gut | Stuff::Colon))
        .map(litres)
        .sum();
    let share = gut / plan.mass;
    assert!(
        (0.10..0.19).contains(&share),
        "guts of {gut} litres in {} kg",
        plan.mass
    );
    // They fall, and the ground holds them.
    let low = c
        .layers
        .iter()
        .filter(|l| matches!(l.stuff, Stuff::Gut | Stuff::Colon))
        .flat_map(|l| &l.points)
        .map(|p| above(p.pos))
        .fold(9.0, f32::min);
    assert!(low > -0.02, "a gut is {} m under the ground", -low);
}

#[test]
fn an_old_one_is_bones_and_leather() {
    let plan = Plan::zebra(5);
    let mut how = opening(1.0);
    how.gone = vec!["everything"];
    let c = plan.unlaced(&how, &|p: Vec3| p.y);
    assert!(
        !c.layers
            .iter()
            .any(|l| matches!(l.stuff, Stuff::Gut | Stuff::Colon | Stuff::Organ))
    );
    let bone = c
        .layers
        .iter()
        .find(|l| l.stuff == Stuff::Bone)
        .expect("bones");
    // No fresh red left on them.
    let redness = bone
        .points
        .iter()
        .map(|p| p.colour.x / p.colour.z)
        .sum::<f32>()
        / bone.points.len() as f32;
    assert!(redness < 2.5, "{redness}");
}

#[test]
fn the_guts_of_a_deer_fall_out_and_lie_down() {
    let plan = Plan::deer(3);
    let how = Opening {
        gone: vec!["liver", "heart"],
        ..opening(0.0)
    };
    // It lies on its right side.
    let ground = -0.16 * plan.hip;
    let c = plan.unlaced(&how, &|p: Vec3| p.x - ground);
    let guts: Vec<&Layer> = c.layers.iter().filter(|l| l.stuff == Stuff::Gut).collect();
    assert_eq!(guts.len(), 3, "small gut, caecum and colon");
    for p in guts.iter().flat_map(|l| &l.points) {
        assert!(p.pos.is_finite());
        assert!(p.pos.x > ground - 0.02, "{} is in the ground", p.pos);
        assert!(p.pos.x < 0.45 * plan.hip, "{} hangs in the air", p.pos);
    }
}

/// Guts pressed against a leg once climbed it, and stood up like a tower.
#[test]
fn the_colon_of_a_zebra_does_not_stand_up() {
    let plan = Plan::zebra(5);
    let hip = plan.hip;
    let ground = -0.16 * hip;
    let belly = Vec3::new(ground + 0.12 * hip, 0.42 * hip, 0.0);
    let how = Opening {
        dragged: vec![("great colon", 0.51, belly)],
        ..opening(0.0)
    };
    // A thigh lies across the way out.
    let (a, b) = (
        Vec3::new(ground + 0.1 * hip, 0.60 * hip, -0.45 * hip),
        Vec3::new(ground + 0.1 * hip, 0.10 * hip, -0.25 * hip),
    );
    let c = plan.unlaced(&how, &|p: Vec3| {
        let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
        (p.x - ground).min(p.distance(a.lerp(b, t)) - 0.10 * hip)
    });
    for p in c
        .layers
        .iter()
        .filter(|l| l.stuff == Stuff::Colon)
        .flat_map(|l| &l.points)
    {
        assert!(p.pos.x < 0.45 * hip, "{} stands in the air", p.pos);
    }
}

#[test]
fn guts_wait_inside_when_it_is_opened_only_now() {
    let plan = Plan::zebra(5);
    let how = Opening { just: true, ..opening(0.0) };
    let c = plan.unlaced(&how, &|p| p.x + 0.4);
    let guts: Vec<Vec3> = c.layers.iter().filter(|l| matches!(l.stuff, Stuff::Gut | Stuff::Colon)).flat_map(|l| &l.points).map(|p| p.pos).collect();
    assert!(guts.len() > 1000);
    let out = guts.iter().filter(|p| plan.outside(**p) > 0.0).count();
    assert!(out * 100 < guts.len(), "{out} of {} points hang out of it", guts.len());
}

#[test]
fn guts_stay_in_a_whole_belly_and_come_out_where_they_are_pulled() {
    let plan = Plan::zebra(5);
    // The ground lies under the whole of it.
    let floor = -0.24 * plan.hip;
    let above = |p: Vec3| p.x - floor;
    let mut guts = plan.guts(Vec3::NEG_X).expect("a zebra has guts");
    let out = |g: &Guts| g.points().filter(|p| plan.outside(*p) > 0.0).count();
    let most = |a: &[Vec3], g: &Guts| a.iter().zip(g.points()).map(|(a, b)| a.distance(b)).fold(0.0, f32::max);
    let first: Vec<Vec3> = guts.points().collect();
    for _ in 0..24 {
        guts.step(1.0 / 24.0, &[], &|_| -1.0, &above);
    }
    assert_eq!(out(&guts), 0);
    assert!(most(&first, &guts) < 1e-6, "nothing moves in a dead belly");
    // A round hole in the flank that lies up, and what is under it hauled out.
    let hole = Vec3::new(0.27, 0.72, -0.25);
    let gone = move |p: Vec3| (0.10 - (p - hole).with_x(0.0).length()).min(0.12 - (p.x - hole.x).abs());
    let hold = guts.grip(hole - Vec3::X * 0.05, 0.2).expect("something lies under it");
    let from = guts.at(hold);
    let to = from + Vec3::new(0.35, -0.25, 0.0);
    for i in 1..=36 {
        guts.step(1.0 / 24.0, &[(hold, from.lerp(to, i as f32 / 36.0))], &gone, &above);
    }
    assert!(guts.at(hold).distance(to) < 0.02 && out(&guts) > 10);
    // Let go, it sinks and then lies still, outside.
    let mut last: Vec<Vec3> = guts.points().collect();
    for _ in 0..144 {
        guts.step(1.0 / 24.0, &[], &gone, &above);
        last = guts.points().collect();
    }
    assert!(guts.at(hold).x < to.x - 0.03, "it hangs in the air");
    assert!(out(&guts) > 10, "it does not crawl back");
    guts.step(1.0 / 24.0, &[], &gone, &above);
    assert!(most(&last, &guts) < 0.004, "it trembles: {} m", most(&last, &guts));
}
