//! Thick flesh comes off in strips along its fibres.

use bevy_math::{Vec3, vec3};
use foreplay_rive::{Bit, Grain, Meat};

const FREE: fn(usize, u32, Vec3) -> (f32, Vec3) = |_, _, _| (1.0, Vec3::Y);

/// A block, fast at its two ends `fast` says, its fibres along x.
fn block(fast: impl Fn(Vec3) -> bool) -> Meat {
    Meat::fill(
        Grain::MUSCLE,
        (vec3(-0.10, -0.03, -0.03), vec3(0.10, 0.03, 0.03)),
        0.01,
        |p| {
            Some(Bit {
                at: p,
                fibre: Vec3::X,
                muscle: 0,
                bone: 1.0,
                fast: fast(p),
            })
        },
    )
}

/// How far, as a share of its length, a block is drawn along `way` before most of it gives way.
fn breaks_at(way: Vec3) -> f32 {
    let size = if way.x > 0.5 { 0.10 } else { 0.03 };
    let mut m = block(|p| p.dot(way) < -size + 0.012);
    let hands: Vec<(u32, Vec3)> = (0..m.at.len())
        .filter(|&i| m.at[i].dot(way) > size - 0.012)
        .map(|i| (i as u32, m.at[i]))
        .collect();
    let long = 2.0 * size - 0.024;
    let mut broke = 0;
    for step in 0..600 {
        let far = step as f32 / 600.0 * 1.2 * long;
        let holds: Vec<(u32, Vec3)> = hands.iter().map(|&(i, p)| (i, p + way * far)).collect();
        m.step(1.0 / 240.0, Vec3::ZERO, &holds, &FREE);
        broke += m.broke().len();
        if broke > 400 {
            return far / long;
        }
    }
    f32::MAX
}

#[test]
fn it_stretches_far_along_and_splits_across() {
    let (along, across) = (breaks_at(Vec3::X), breaks_at(Vec3::Z));
    println!("BREAKS along {along}, across {across}");
    assert!((0.40..0.95).contains(&along), "{along}");
    assert!((0.08..0.25).contains(&across), "{across}");
}

#[test]
fn a_strip_comes_off_where_teeth_sheared_its_end() {
    let mut m = block(|p| p.y < -0.018 || p.x.abs() > 0.088);
    // Whole, nothing of it shows but its outside.
    let skin = |p: Vec3| 0.03 - p.y;
    let bone = |_: Vec3| 1.0;
    let whole = m.raw(0.004, &skin, &bone);
    println!(
        "TORN {} of {}",
        whole.torn.iter().filter(|t| **t > 0.01).count(),
        whole.torn.len()
    );
    assert!(
        whole.torn.iter().filter(|t| **t > 0.01).count() < 15,
        "it is torn before it was bitten"
    );
    let cut = m.shear(vec3(0.03, 0.03, 0.0), Vec3::X, Vec3::Z, [0.02, 0.02]);
    assert!(cut > 10, "{cut}");
    let own: Vec<(u32, Vec3)> = m
        .grip(vec3(0.015, 0.027, 0.0), 0.014)
        .into_iter()
        .map(|i| (i, m.at[i as usize]))
        .collect();
    assert!(own.len() > 4, "{}", own.len());
    for step in 0..480 {
        let t = step as f32 / 240.0;
        let holds: Vec<_> = own
            .iter()
            .map(|&(i, p)| (i, p + vec3(-0.05, 0.10, 0.0) * t))
            .collect();
        m.step(1.0 / 240.0, Vec3::NEG_Y * 9.81, &holds, &FREE);
    }
    let strip = m.whole(own[0].0);
    let (low, high) = (0..strip.len())
        .filter(|&i| strip[i])
        .fold((Vec3::MAX, Vec3::MIN), |(a, b), i| {
            (a.min(m.rest[i].at), b.max(m.rest[i].at))
        });
    println!(
        "STRIP {} places, {:.3}",
        strip.iter().filter(|s| **s).count(),
        high - low
    );
    assert!(m.loose(own[0].0), "it still holds on");
    assert!(
        high.x - low.x > 1.2 * (high.z - low.z),
        "not along the fibres: {}",
        high - low
    );
    m.crumbs(30, &[own[0].0]);
    let raw = m.raw(0.004, &skin, &bone);
    assert!(raw.torn.iter().filter(|t| **t > 0.5).count() > 100);
    assert!(raw.at.iter().all(|p| p.is_finite() && p.length() < 0.6));
    assert!(m.eat(own[0].0));
}

#[test]
fn off_the_bone_it_is_never_drawn_longer_than_it_stretches() {
    let sides = |p: Vec3| p.x.abs() > 0.088;
    let mut m = Meat::fill(
        Grain::MUSCLE,
        (vec3(-0.10, -0.03, -0.03), vec3(0.10, 0.03, 0.03)),
        0.01,
        |p| {
            Some(Bit {
                at: p,
                fibre: Vec3::X,
                muscle: 0,
                bone: p.y + 0.031,
                fast: sides(p),
            })
        },
    );
    // Teeth close right down on the bone.
    let own: Vec<(u32, Vec3)> = m
        .grip(vec3(0.0, -0.02, 0.0), 0.022)
        .into_iter()
        .map(|i| (i, m.at[i as usize]))
        .collect();
    let v = m.voxels(0.004, &|p| 0.03 - p.y, &|p| p.y + 0.031);
    for step in 0..360 {
        let t = step as f32 / 360.0;
        let holds: Vec<_> = own
            .iter()
            .map(|&(i, p)| (i, p + Vec3::Y * 0.25 * t))
            .collect();
        m.step(1.0 / 240.0, Vec3::ZERO, &holds, &FREE);
        if step % 60 == 59 {
            let raw = m.raw_from(&v);
            let long = raw
                .faces
                .iter()
                .flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]])
                .map(|[a, b]| raw.at[a as usize].distance(raw.at[b as usize]))
                .fold(0.0, f32::max);
            println!("LONGEST {step} {long:.3}, ties {:.2}", m.longest());
            assert!(long < 0.055, "a strand of {long} m");
        }
    }
    assert!(m.loose(own[0].0), "it still holds on to the bone");
}
