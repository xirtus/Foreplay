use crate::{mat3::*, util::*};

#[test]
fn svd_rebuilds() {
    let f = [1.1, 0.2, -0.1, 0.05, 0.9, 0.15, 0.02, -0.2, 1.05];
    let (u, s, v) = svd(&f);
    for r in 0..3 {
        for c in 0..3 {
            let q: f32 = (0..3).map(|k| u[r * 3 + k] * s[k] * v[c * 3 + k]).sum();
            assert!((q - f[r * 3 + c]).abs() < 1e-4);
        }
    }
    assert!(det(&u) > 0.99 && det(&v) > 0.99);
}

#[test]
fn polar_finds_the_rotation() {
    let (c, s) = (0.3f32.dcos(), 0.3f32.dsin());
    let r = [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0];
    let f = mm(&r, &[1.03, 0.01, 0.0, 0.01, 0.98, 0.0, 0.0, 0.0, 1.0]);
    let p = polar(&f);
    let rtr = mm(&mt(&p), &p);
    for i in 0..9 {
        assert!((rtr[i] - I3[i]).abs() < 1e-3, "{rtr:?}");
    }
}

#[test]
fn weights_make_one() {
    for i in 0..=10 {
        let t = 0.5 + i as f32 / 10.0;
        let w = weights(v3(t, t, t));
        assert!((w[0].x + w[1].x + w[2].x - 1.0).abs() < 1e-6);
    }
}

#[test]
fn contact_stops_and_rubs() {
    let n = v3(0.0, 1.0, 0.0);
    // into the wall, little sideways: friction holds it
    assert_eq!(
        slide(v3(0.1, -1.0, 0.0), V3::default(), n, 0.5, 0.0),
        V3::default()
    );
    // leaving the wall: untouched
    let away = v3(0.3, 1.0, 0.0);
    assert_eq!(slide(away, V3::default(), n, 0.5, 0.0), away);
    // fast sideways: slows by mu times the normal speed
    let r = slide(v3(2.0, -1.0, 0.0), V3::default(), n, 0.5, 0.0);
    assert!((r.x - 1.5).abs() < 1e-6 && r.y == 0.0);
}

/// The fast noise blends its corners in another order: within a few bits of the plain one, never
/// further. Each crate keeps the one its browser version used.
#[test]
fn fast_noise_is_near_the_plain_noise() {
    let mut r = Rng(7);
    let mut worst = 0.0f32;
    for _ in 0..20000 {
        let p = v3(r.s() * 300.0, r.s() * 300.0, r.s() * 300.0);
        worst = worst.max((vn3(p) - plain::vn3(p)).abs());
    }
    assert!(worst < 1e-6, "{worst}");
}

#[test]
fn turn_takes_a_to_b() {
    let (a, b) = (v3(1.0, 0.0, 0.0), v3(0.0, 0.6, 0.8));
    let r = qrot(turn(a, b), a);
    assert!((r - b).len() < 1e-5);
}
