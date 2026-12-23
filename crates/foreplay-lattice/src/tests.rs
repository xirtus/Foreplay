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

/// The smallest material: an elastic jelly, its stress from how far F is from a rotation.
struct Jelly;
impl crate::mpm::Material for Jelly {
    type State = ();
    const FRICTION: f32 = 0.5;
    const STIFF: f32 = 1.2;
    fn fresh(&self, _: f32) {}
    fn stress(&self, p: &crate::mpm::Particle<()>, sound: f32) -> (f32, M3) {
        let r = polar(&p.f);
        let mut d = [0.0; 9];
        for i in 0..9 {
            d[i] = p.f[i] - r[i];
        }
        (p.kg / p.vol * sound * sound, mm(&d, &mt(&p.f)))
    }
    fn plastic(&self, p: &mut crate::mpm::Particle<()>, t: &M3, _dt: f32) {
        p.f = mm(t, &p.f);
    }
}

#[test]
fn a_bubble_drops_a_block_onto_the_ground_and_keeps_its_mass() {
    let mut b = crate::mpm::Bubble::new([32, 32, 32], 4000, 1.0, false, Jelly);
    let c = v3(0.0, 0.5, 0.0);
    b.wake(c, 0.03);
    for i in 0..8 {
        for j in 0..8 {
            for k in 0..8 {
                let x = c + v3(i as f32, j as f32 + 4.0, k as f32) * 0.012;
                assert!(b.add(x, V3::default(), 0.001, 1000.0, 0.0));
            }
        }
    }
    let m0 = b.mass();
    let ground = 0.42;
    b.sample_ground(|_, _| (ground, v3(0.0, 1.0, 0.0)));
    let h = b.dt_max();
    for _ in 0..(0.6 / h) as usize {
        b.step(h, &[], |_| 1.0, |_| v3(0.0, 1.0, 0.0), false);
    }
    let low = b.p.iter().map(|p| p.x.y).fold(9.0, f32::min);
    assert_eq!(b.mass(), m0);
    assert!(low < ground + 0.03 && low > ground - 0.04, "{low}");
    // a jelly still wobbles: under 0.1 m/s on average
    assert!(b.energy() < 0.5 * m0 * 0.01, "{}", b.energy());
}

/// A bubble that has just handed back its last grain still gets the frame's remaining steps.
#[test]
fn an_empty_bubble_steps_without_harm() {
    use crate::mpm::*;
    #[derive(Debug)]
    struct Loose;
    impl Material for Loose {
        type State = ();
        const FRICTION: f32 = 0.5;
        const STIFF: f32 = 1.0;
        fn fresh(&self, _init: f32) {}
        fn stress(&self, _p: &Particle<()>, _sound: f32) -> (f32, M3) {
            (0.0, I3)
        }
        fn plastic(&self, _p: &mut Particle<()>, _t: &M3, _dt: f32) {}
    }
    for parallel in [false, true] {
        let mut b = Bubble::new([16; 3], 8, 1.0, parallel, Loose);
        b.wake(v3(0.0, 0.0, 0.0), 0.05);
        let step =
            |b: &mut Bubble<Loose>| b.step(0.001, &[], |_| 1.0, |_| v3(0.0, 1.0, 0.0), false);
        step(&mut b);
        assert!(b.add(v3(0.0, 0.0, 0.0), v3(0.0, 0.0, 0.0), 0.1, 300.0, 0.0));
        step(&mut b);
        b.p.clear();
        step(&mut b);
        assert!((b.age - 0.003).abs() < 1e-6);
        assert!(b.add(v3(0.0, 0.0, 0.0), v3(0.0, 0.0, 0.0), 0.1, 300.0, 0.0));
        step(&mut b);
        assert!(b.p[0].v.y < 0.0 && b.p[0].x.len() < 0.01);
    }
}
