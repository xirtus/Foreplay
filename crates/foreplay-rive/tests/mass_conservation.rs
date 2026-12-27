//! Mass conservation, idempotency, bounds safety, and tear scaling invariants.

use bevy_math::{Vec3, vec3};
use foreplay_rive::{Bit, Grain, Meat, Rive, Sheet, Stuff};

fn block(grain: Grain) -> Meat {
    Meat::fill(
        grain,
        (vec3(-0.04, -0.02, -0.02), vec3(0.04, 0.02, 0.02)),
        0.01,
        |p| {
            Some(Bit {
                at: p,
                fibre: Vec3::X,
                muscle: 0,
                bone: 1.0,
                fast: p.x < -0.028,
            })
        },
    )
}

fn flat_patch(radius: f32) -> Sheet {
    Sheet::patch(
        Stuff::HIDE,
        [Vec3::ZERO, Vec3::Y, Vec3::X],
        radius,
        0.008,
        |p| Some((p, Vec3::Y)),
    )
}

#[test]
fn meat_eat_is_idempotent_and_bounds_safe() {
    let mut m = block(Grain::MUSCLE);
    let initial = m.remaining_kg();
    let oob = m.at.len() as u32 + 5;

    assert_eq!(m.eat_kg(oob), 0.0);
    assert!(!m.eat(oob));
    assert!(!m.loose(oob));
    assert!(m.whole(oob).iter().all(|&b| !b));

    // Sever a detached piece on the positive-x side.
    let severed = m.sever(|p| p.x > 0.015);
    assert!(severed > 0);
    let tip = (0..m.at.len() as u32)
        .find(|&i| m.rest[i as usize].at.x > 0.02)
        .expect("piece vertex");
    let mask = m.whole(tip);
    let expected = m.mass_of(&mask);
    assert!(expected > 0.0);

    let first = m.eat_kg(tip);
    assert!((first - expected).abs() < 1e-6, "{first} vs {expected}");
    assert_eq!(m.mass_of(&mask), 0.0);

    // Eating the same cell again must be a no-op.
    assert_eq!(m.eat_kg(tip), 0.0);
    assert!(!m.eat(tip));
    assert!(
        (m.remaining_kg() + first - initial).abs() < 1e-5,
        "mass not conserved: {} + {} vs {}",
        m.remaining_kg(),
        first,
        initial
    );
}

#[test]
fn meat_eat_and_crumbs_conserve_total_mass() {
    let mut m = block(Grain::MUSCLE);
    let initial = m.remaining_kg();
    let cell_kg = m.cell_mass_kg();
    assert!(cell_kg > 0.0);
    assert!((initial - m.at.len() as f32 * cell_kg).abs() < 1e-6);

    // Carve two separate detached pieces: one big enough to keep, one small enough for crumbs.
    m.sever(|p| p.x > 0.02);
    m.sever(|p| p.x > 0.005 && p.x < 0.018 && p.y > 0.008 && p.z > 0.008);

    let big = (0..m.at.len() as u32)
        .find(|&i| m.rest[i as usize].at.x > 0.022)
        .expect("big piece");
    let small_count = (0..m.at.len() as u32)
        .find(|&i| {
            let p = m.rest[i as usize].at;
            p.x > 0.006 && p.x < 0.017 && p.y > 0.009 && p.z > 0.009
        })
        .map(|i| m.whole(i).iter().filter(|&&b| b).count())
        .expect("small piece");

    let (crumb_kg, pieces) = m.crumbs_kg(small_count + 1, &[big]);
    assert_eq!(pieces, 1, "expected exactly 1 crumb piece");
    assert!(
        (crumb_kg - small_count as f32 * cell_kg).abs() < 1e-6,
        "crumb_kg={crumb_kg}"
    );

    // Calling crumbs_kg again should remove nothing.
    assert_eq!(m.crumbs_kg(small_count + 1, &[big]), (0.0, 0));

    let eaten_kg = m.eat_kg(big);
    assert!(eaten_kg > 0.0);
    assert_eq!(m.eat_kg(big), 0.0);

    let total = m.remaining_kg() + crumb_kg + eaten_kg;
    assert!(
        (total - initial).abs() < 1e-5,
        "mass drift: {total} vs {initial}"
    );
}

#[test]
fn grain_with_tear_scale_scales_fields_and_clamps() {
    let base = Grain::MUSCLE;
    let scaled = base.with_tear_scale(0.5);
    assert!((scaled.runs - base.runs * 0.5).abs() < 1e-7);
    assert!((scaled.splits - base.splits * 0.5).abs() < 1e-7);
    assert!((scaled.bone - base.bone * 0.5).abs() < 1e-7);
    assert_eq!(scaled.dense, base.dense);
    assert_eq!(scaled.along, base.along);
    assert_eq!(scaled.across, base.across);
    assert_eq!(scaled.seam, base.seam);

    let floored = base.with_tear_scale(-3.0);
    assert!((floored.runs - base.runs * 0.05).abs() < 1e-7);
    assert!((floored.splits - base.splits * 0.05).abs() < 1e-7);
    assert!((floored.bone - base.bone * 0.05).abs() < 1e-7);

    let nan_safe = base.with_tear_scale(f32::NAN);
    assert_eq!(nan_safe.runs, base.runs);
    assert_eq!(nan_safe.splits, base.splits);
    assert_eq!(nan_safe.bone, base.bone);

    let m = block(scaled);
    assert!((m.grain.runs - scaled.runs).abs() < 1e-7);
    assert!((m.grain.splits - scaled.splits).abs() < 1e-7);
    assert!((m.grain.bone - scaled.bone).abs() < 1e-7);
}

#[test]
fn rive_eat_and_crumbs_are_idempotent_and_conserve_movable_mass() {
    let mut r = Rive::new(vec![flat_patch(0.08)]);
    let initial = r.sheets[0].remaining_kg();
    assert!(initial > 0.0);

    // Out-of-bounds sheet and vertex checks.
    assert_eq!(r.eat_kg(9, 0), 0.0);
    let oob = r.sheets[0].at.len() as u32 + 3;
    assert_eq!(r.eat_kg(0, oob), 0.0);
    assert_eq!(r.sheets[0].vertex_mass_kg(oob), 0.0);

    // Attached center vertex cannot be eaten.
    let tip = r.sheets[0].nearest(Vec3::ZERO);
    assert_eq!(r.eat_kg(0, tip), 0.0);

    // Sever center circle; verify eat_kg matches summed vertex_mass_kg and is idempotent.
    assert!(r.sever(0, |on| on.length() < 0.025) > 0);
    let after_sever = r.sheets[0].remaining_kg();
    assert!(
        (after_sever - initial).abs() < 1e-5,
        "sever changed mass: {after_sever} vs {initial}"
    );

    let own = r.sheets[0].whole(tip);
    let expected: f32 = own
        .iter()
        .enumerate()
        .filter(|&(_, &o)| o)
        .map(|(i, _)| r.sheets[0].vertex_mass_kg(i as u32))
        .sum();
    assert!(expected > 0.0);

    let eaten = r.eat_kg(0, tip);
    assert!((eaten - expected).abs() < 1e-6, "{eaten} vs {expected}");
    assert_eq!(r.eat_kg(0, tip), 0.0);
    assert!(!r.eat(0, tip));

    let (crumb_kg, _) = r.crumbs_kg(1000);
    let total = r.sheets[0].remaining_kg() + eaten + crumb_kg;
    assert!(
        (total - initial).abs() < 1e-5,
        "sheet mass drift: {total} vs {initial}"
    );
}
