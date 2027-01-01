use crate::{field::*, mpm, mpm::Temper, snow::*, util::*, volume::*};
use std::time::Instant;
const BOTH: [Detail; 2] = [Detail::BROWSER, Detail::FINE];
fn fresh(q: Detail, t: f32) -> Snow {
    let mut s = Snow::new(q);
    s.reset(t);
    s
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}, off by {}", a - b);
}
#[test]
fn ground_operators_conserve_mass() {
    for (q, t) in [(BOTH[0], -18.0), (BOTH[0], 2.0), (BOTH[1], -2.0)] {
        let mut s = fresh(q, t);
        let m0 = s.f.mass();
        for i in 0..40 {
            let a = i as f32 * 0.31;
            s.f.stamp_foot(a * 0.4 - 3.0, a.sin() * 2.0 + 4.0, a, 0.31, 0.115, 45.0, i);
            s.f.plough(a * 0.3, 3.0, a * 0.3 + 0.1, 3.05, 0.12, 0.1, 0.5, 0.0);
            s.f.apply_contact(&foreplay_ground::GroundContact {
                flat: 0.7,
                ..foreplay_ground::GroundContact::paw([a - 5.0, -3.0], 0.0, 0.2, 60.0)
            });
        }
        for _ in 0..200 {
            s.f.relax(400);
        }
        close(s.f.mass(), m0, m0 * 2e-6);
    }
}
#[test]
fn apply_contact_supports_foot_paw_tyre_and_ignores_empty() {
    let mut s = fresh(BOTH[0], -6.0);
    let dry = foreplay_ground::GroundContact::paw([0.0, -3.0], 0.0, 0.2, 0.0);
    let tiny = foreplay_ground::GroundContact::foot([0.0, -3.0], 0.0, [0.0, 0.05], 60.0);
    assert_eq!(s.f.apply_contact(&dry), 0.0);
    assert_eq!(s.f.apply_contact(&tiny), 0.0);

    let tyre = foreplay_ground::GroundContact::tyre(
        [-4.0, 9.0],
        std::f32::consts::FRAC_PI_2,
        [0.30, 0.06],
        60.0,
    );
    let before_along = s.f.density(-4.0, 9.22);
    let before_across = s.f.density(-3.78, 9.0);
    assert!(s.f.apply_contact(&tyre) > 0.0);
    assert!(s.f.density(-4.0, 9.22) > before_along, "rotated tyre compacts long axis (+z)");
    assert_eq!(s.f.density(-3.78, 9.0), before_across, "narrow axis (+x) stays untouched");

    let foot = foreplay_ground::GroundContact::foot([3.0, -3.0], 0.0, [0.14, 0.06], 60.0);
    assert!(s.f.apply_contact(&foot) > 0.0);
    let paw = foreplay_ground::GroundContact::paw([-3.0, -3.0], 0.0, 0.12, 60.0);
    assert!(s.f.apply_contact(&paw) > 0.0);
}
#[test]
fn footprint_is_deep_and_has_a_rim() {
    for q in BOTH {
        let mut s = fresh(q, -6.0);
        let (x, z) = (-4.0, 9.0);
        let before = s.f.surf(x, z);
        let r = s.f.stamp_foot(x, z, 0.0, 0.31, 0.115, 45.0, 1);
        let rim = s.f.surf(x + 0.115, z) - before;
        println!(
            "depth {:.3} sink {:.3} rim {:.3} density in print {:.0}",
            r.depth,
            r.sink,
            rim,
            s.f.density(x, z)
        );
        assert!(r.sink > 0.15 && rim > 0.004);
    }
}
#[test]
fn loose_snow_rests_at_its_repose_angle() {
    for t in [-18.0, -10.0, -5.0] {
        let mut s = fresh(BOTH[0], t);
        let (n, cell) = (s.f.g.gn, s.f.g.cell);
        for v in s.f.h.iter_mut() {
            *v = 0.3
        }
        for v in s.f.ground.iter_mut() {
            *v = 0.0
        }
        s.f.deposit(0.0, 4.0, 40.0, 0.12, 0.12, 0.0, 200.0, 1.0, 0.0);
        for v in s.f.loose.iter_mut() {
            *v = 1.0
        }
        for _ in 0..4000 {
            if s.f.relax(4096) == 0 {
                break;
            }
        }
        let mut worst = 0.0f32;
        for i in 0..60 {
            let a = s.f.h[(n / 2 + 200) * n + n / 2 + i] - s.f.h[(n / 2 + 200) * n + n / 2 + i + 1];
            worst = worst.max(a / cell);
        }
        println!(
            "T {t}: slope {:.1} deg, repose {:.1}",
            worst.atan().to_degrees(),
            props(t).repose_tan.atan().to_degrees()
        );
        assert!(worst < props(t).repose_tan * 1.10 * 1.12); // 1.10: the cell-to-cell scatter in the limit
    }
}
#[test]
fn svd_rebuilds() {
    let f = [1.1, 0.2, -0.1, 0.05, 0.9, 0.15, 0.02, -0.2, 1.05];
    let (u, s, v) = mpm::svd(&f);
    for r in 0..3 {
        for c in 0..3 {
            let q: f32 = (0..3).map(|k| u[r * 3 + k] * s[k] * v[c * 3 + k]).sum();
            assert!((q - f[r * 3 + c]).abs() < 1e-4);
        }
    }
}
#[test]
fn full_loop_keeps_the_books() {
    for q in BOTH {
        let mut s = fresh(q, -3.0);
        s.detail.substeps = 12;
        let m0 = s.total();
        let t0 = Instant::now();
        let b = 0;
        s.b[b].wake(v3(2.0, s.f.surf(2.0, 5.0), 5.0), 0.05 * q.flow);
        let bb = s.snapshot(2.0, 5.0, 0.5);
        let y = s.f.surf(2.0, 5.0);
        let kg = s.f.carve(2.0, y + 0.02, 5.0, 0.35, 0.3, 0.35, 0.0, 0.7);
        let left = s.wake_diff(b, bb, kg, v3(1.5, 3.0, 0.0), 0.2);
        s.settle(2.0, 5.0, left, 0.2);
        println!("scooped {kg:.2} kg into {} particles", s.b[0].p.len());
        let n0 = s.b[0].p.len();
        let mut worst = 0.0f32;
        for i in 0..600 {
            let t = Instant::now();
            s.step(1.0 / 60.0);
            if i < 60 {
                worst = worst.max(t.elapsed().as_secs_f32())
            }
            if i % 60 == 0 {
                println!(
                    "t {:.1} mpm {} ke {:.3} sub {} lumps {} grains {}",
                    i as f32 / 60.0,
                    s.b[0].p.len(),
                    s.b[0].energy(),
                    s.b[0].substeps,
                    s.d.l.len(),
                    s.d.g.len()
                )
            }
        }
        println!(
            "600 frames {:?}, worst early frame {:.2} ms with {n0} particles",
            t0.elapsed(),
            worst * 1e3
        );
        close(s.total(), m0, m0 * 1e-5);
        assert!(!s.b[0].awake);
    }
}
#[test]
fn burst_sizes_follow_temperature() {
    for (q, t) in [(BOTH[0], -18.0), (BOTH[0], -2.0), (BOTH[1], -2.0)] {
        let mut s = fresh(q, t);
        let c = props(t).cohesion;
        let m0 = s.total();
        let y = s.f.surf(0.0, 6.0) + 1.5;
        let kg = 0.4;
        let left = s.d.burst(
            v3(0.0, y, 6.0),
            v3(0.0, -4.0, 6.0),
            kg,
            0.06,
            1.5,
            c,
            380.0,
            v3(0.0, 0.0, -1.0),
        );
        let l: f32 = s.d.l.iter().map(|l| l.kg).sum();
        println!(
            "T {t} coh {c:.2}: {} lumps hold {:.0}%, biggest {:.1} cm, {} grains",
            s.d.l.len(),
            l / kg * 100.0,
            s.d.l.iter().map(|l| l.r).fold(0.0, f32::max) * 200.0,
            s.d.g.len()
        );
        assert!((s.d.mass() + left - kg).abs() < 1e-4);
        for _ in 0..3600 {
            s.step(1.0 / 60.0)
        }
        println!(
            "  after a minute {} lumps, {} grains, {} breaks",
            s.d.l.len(),
            s.d.g.len(),
            s.d.breaks
        );
        close(s.total(), m0 + kg as f64, 0.05);
    }
}
#[test]
fn ball_grows_and_rounds() {
    let mut b = Ball::new(0.006);
    let mut last = 0.0;
    for i in 0..6 {
        let a = i as f32 * 2.1;
        let bl = Blob {
            c: v3(a.cos(), a.sin() * 0.7, (a * 1.3).sin()) * (b.r * 0.8),
            r: v3(0.036, 0.026, 0.032),
            q: [0.0, 0.0, 0.0, 1.0],
            rough: 0.8,
            facets: 0.3,
            seed: i as f32,
        };
        b.add(&bl, 0.014, 0.05);
        assert!(b.r > last);
        last = b.r;
        for k in 0..6 {
            let c = k as f32;
            b.pat(v3(c.cos(), c.sin(), 0.3).norm(), 0.6, 0.2)
        }
        last = last.min(b.r);
    }
    let mut sc = vec![];
    let t = Instant::now();
    b.remesh(None, &mut sc);
    println!(
        "ball r {:.1} cm, {} tris, mesh {:?}",
        b.r * 100.0,
        b.mesh.i.len() / 3,
        t.elapsed()
    );
    let (mut lo, mut hi) = (9.0f32, 0.0f32);
    for v in b.mesh.v.chunks(8) {
        let l = v3(v[0], v[1], v[2]).len();
        lo = lo.min(l);
        hi = hi.max(l)
    }
    println!("radius range {:.1}..{:.1} cm", lo * 100.0, hi * 100.0);
    assert!(hi / lo < 1.7);
    for k in 0..24 {
        let c = k as f32 * 2.4;
        b.pat(
            v3(c.cos(), (k as f32 / 12.0 - 1.0) * 0.9, c.sin()).norm(),
            0.6,
            0.2,
        )
    }
    b.remesh(None, &mut sc);
    let (mut lo, mut hi) = (9.0f32, 0.0f32);
    for v in b.mesh.v.chunks(8) {
        let l = v3(v[0], v[1], v[2]).len();
        lo = lo.min(l);
        hi = hi.max(l)
    }
    println!("after 24 pats {:.1}..{:.1} cm", lo * 100.0, hi * 100.0);
    assert!(hi / lo < 1.25);
}
#[test]
fn wall_stands_and_falls() {
    let mut s = fresh(BOTH[0], -2.0);
    let y = s.f.surf(0.0, 0.0);
    for j in 0..5 {
        for i in 0..6 {
            s.w.add(
                &Blob {
                    c: v3(i as f32 * 0.25, y + j as f32 * 0.22, 0.0),
                    r: v3(0.2, 0.18, 0.18),
                    q: [0.0, 0.0, 0.0, 1.0],
                    rough: 0.3,
                    facets: 0.0,
                    seed: (i + j * 7) as f32,
                },
                0.08,
            );
        }
    }
    let v = s.w.volume();
    let f = &s.f;
    assert_eq!(
        s.w.detach(v3(0.6, y + 0.5, 0.0), 2.0, |x, z| f.surf(x, z))
            .len(),
        0,
        "a standing wall is supported"
    );
    // undercut it
    for i in 0..9 {
        s.w.sub(
            &Blob {
                c: v3(i as f32 * 0.2 - 0.2, y + 0.35, 0.0),
                r: v3(0.22, 0.16, 0.5),
                q: [0.0, 0.0, 0.0, 1.0],
                rough: 0.0,
                facets: 0.0,
                seed: 0.0,
            },
            0.02,
        );
    }
    let f = &s.f;
    let c = s.w.detach(v3(0.6, y + 0.5, 0.0), 2.0, |x, z| f.surf(x, z));
    println!(
        "wall {:.3} m3, {} chunks fell, {:.1} kg",
        v,
        c.len(),
        c.iter().map(|c| c.2).sum::<f32>()
    );
    assert!(c.len() > 3);
    let mut n = 0;
    let mut tr = 0;
    let t = Instant::now();
    while s.w.next_mesh() >= 0 {
        n += 1;
        tr += s.w.mesh.i.len() / 3
    }
    println!("{n} bricks, {tr} tris, {:?}", t.elapsed());
}

#[test]
fn mpm_is_stable_at_the_shipping_step() {
    for (q, dx) in [
        (BOTH[0], 0.05f32),
        (BOTH[0], 0.028),
        (BOTH[1], 0.035),
        (BOTH[1], 0.0196),
    ] {
        for cfl in [0.55f32, 0.8, 1.1] {
            let mut b = mpm::Bubble::new(
                q.grid,
                q.particles,
                q.flow,
                q.parallel,
                mpm::SnowPack::default(),
            );
            b.material(-2.0);
            b.wake(v3(0.0, 0.5, 0.0), dx);
            b.cfl = cfl;
            b.sample_ground(|_, _| (0.0, v3(0.0, 1.0, 0.0)));
            let s = dx * 0.5;
            for k in 0..16 {
                for j in 0..16 {
                    for i in 0..16 {
                        b.add(
                            v3(
                                (i as f32 - 8.0) * s,
                                0.1 + j as f32 * s,
                                (k as f32 - 8.0) * s,
                            ),
                            v3(2.0, -4.0, 0.0),
                            300.0 * s * s * s,
                            300.0,
                            1.0,
                        );
                    }
                }
            }
            let e0 = b.energy() + b.mass() * 9.81 * (0.1 + 8.0 * s);
            let dt = b.dt_max();
            let (mut mx, t) = (0.0f32, Instant::now());
            let n = (1.5 / dt) as usize;
            for _ in 0..n {
                b.step(dt, &[], |_| 1.0, |_| v3(0.0, 1.0, 0.0), false);
                mx = mx.max(b.energy())
            }
            println!(
                "dx {dx} cfl {cfl}: dt {:.2} ms = {:.1} substeps, peak/initial energy {:.2}, end {:.4}, {:.2} us/particle/step",
                dt * 1e3,
                1.0 / 60.0 / dt,
                mx / e0,
                b.energy() / e0,
                t.elapsed().as_secs_f32() * 1e6 / (n * b.p.len()) as f32
            );
            if cfl == 0.8 {
                assert!(mx < e0 * 1.05 && b.energy() < 0.02 * e0)
            }
        }
    }
}

/// A scene change restores only the tiles that were touched; the result must equal a field made from scratch.
#[test]
fn reset_restores_everything() {
    let g = Grid::new(2048, 0.02);
    let (mut a, mut b) = (Field::new(g), Field::new(g));
    a.reset(-8.0);
    for i in 0..60 {
        let q = i as f32 * 0.31 - 9.0;
        a.deposit(q, -q * 0.7, 6.0, 0.2, 0.2, 0.3, 240.0, 1.0, 1.0);
        a.stamp_foot(q * 0.5, q, 0.4, 0.3, 0.11, 40.0, i);
        a.relax(64);
        if i % 7 == 0 {
            for t in 0..g.nt * g.nt {
                if a.dirty[t] != 0 {
                    a.pack_tile(t)
                }
            }
        }
    }
    a.reset(-3.0);
    b.reset(-3.0);
    assert!(a.h == b.h && a.ground == b.ground && a.rho == b.rho && a.loose == b.loose);
}

/// The same play-through on one core and on four, bit for bit.
#[cfg(feature = "parallel")]
#[test]
fn cores_do_not_change_the_result() {
    let run = || {
        let mut s = fresh(Detail::FINE, -3.0);
        let mut sum = 0u64;
        let y = s.f.surf(2.0, 5.0);
        let b = s.mpm_wake(v3(2.0, y, 5.0), 0.04);
        s.mpm_scoop(
            b,
            v3(2.0, y, 5.0),
            v3(0.3, 0.25, 0.3),
            0.2,
            v3(1.0, 3.0, 0.4),
        );
        s.burst(
            v3(1.0, y + 1.0, 5.0),
            v3(2.0, 1.0, 0.0),
            0.6,
            0.1,
            1.5,
            350.0,
            v3(0.0, 1.0, 0.0),
        );
        for i in 0..90 {
            s.stamp_foot(-4.0 + i as f32 * 0.05, 3.0, 0.3, 0.31, 0.115, 45.0, i);
            s.step(1.0 / 60.0);
        }
        let mut eat = |x: f32| {
            sum = (sum ^ x.to_bits() as u64)
                .wrapping_mul(0x100000001b3)
                .rotate_left(7)
        };
        s.f.h
            .iter()
            .chain(&s.f.rho)
            .chain(&s.f.loose)
            .for_each(|x| eat(*x));
        s.b[0]
            .p
            .iter()
            .for_each(|p| (eat(p.x.x), eat(p.x.y), eat(p.v.z)).2);
        s.d.g.iter().for_each(|p| (eat(p.x.x), eat(p.v.y)).1);
        s.d.l.iter().for_each(|p| (eat(p.x.x), eat(p.v.y)).1);
        (sum, s.b[0].p.len(), s.d.g.len(), s.d.l.len())
    };
    let on = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("thread pool")
            .install(run)
    };
    let (a, b) = (on(1), on(4));
    println!("{a:?}");
    assert_eq!(a, b);
}

/// Finer snow must never mean bigger pieces: over many bursts the heaviest and the typical piece of the
/// fine setting stay at or below the browser version's.
#[test]
fn fine_pieces_are_never_bigger() {
    for t in [-3.0, -10.0] {
        let sizes = BOTH.map(|q| {
            let mut s = Snow::new(Detail { cells: 64, ..q });
            let (mut most, mut each, mut grain, mut n) = (vec![], vec![], 0.0, 0);
            for k in 0..300u32 {
                s.d.celsius = t;
                s.d.rng = Rng(k * 7919 + 1);
                s.d.l.clear();
                s.d.g.clear();
                s.d.burst(v3(0.0, 1.0, 0.0), v3(0.0, -4.0, 6.0), 0.2, 0.055, 1.5, props(t).cohesion, 330.0, v3(0.0, 0.0, -1.0));
                most.push(s.d.l.iter().map(|l| l.r).fold(0.0, f32::max));
                each.extend(s.d.l.iter().map(|l| l.r));
                for g in s.d.g.iter().filter(|g| !g.mist) {
                    grain += g.r;
                    n += 1;
                }
            }
            each.sort_by(f32::total_cmp);
            let r = [most.iter().sum::<f32>() / 300.0, most.iter().copied().fold(0.0, f32::max), each[each.len() / 2], each[each.len() * 9 / 10], grain / n as f32];
            println!("{t} C, millimetres: biggest of a burst {:.1}, ever {:.1}; half below {:.1}, nine in ten below {:.1}; grains {:.2}; {} pieces and {} grains a burst", r[0] * 1e3, r[1] * 1e3, r[2] * 1e3, r[3] * 1e3, r[4] * 1e3, each.len() / 300, n / 300);
            r
        });
        for (a, b) in sizes[0].iter().zip(sizes[1]) {
            assert!(b <= a * 0.85, "{b} against {a}");
        }
    }
}

/// The same fall: powder snow goes to powder, a slab to flat pieces, wet snow to rounded clumps, and
/// every one of them leaves pieces of very different sizes that come to rest.
#[test]
fn powder_slabs_and_wet_snow_break_differently() {
    let fall = |t: f32, rho: f32, plate: f32| {
        let mut s = fresh(Detail::FINE, t);
        let kg = 4.18879 * 0.1f32.powi(3) * plate * rho;
        let y = s.f.surf(0.0, 6.0) + 1.2;
        s.lump(v3(0.0, y, 6.0), v3(0.0, 0.0, 0.0), 0.1, kg, 1.0, plate);
        let before = s.total();
        for _ in 0..240 {
            s.step(1.0 / 60.0);
        }
        close(s.total(), before, 0.01);
        let l = &s.d.l;
        let share = |f: &dyn Fn(&crate::debris::Lump) -> bool| {
            l.iter().filter(|l| f(l)).map(|l| l.kg).sum::<f32>() / kg
        };
        let big = l.iter().map(|l| l.kg).fold(0.0, f32::max) / kg;
        let small = l.iter().map(|l| l.kg).fold(1.0, f32::min) / kg;
        let still = l.iter().filter(|l| l.rest > 0.0).count() as f32 / l.len() as f32;
        let solid = share(&|_| true);
        let flat = share(&|l| l.plate < 0.7);
        println!("{t} C: solid {solid:.2}, largest {big:.3}, flat {flat:.2}, still {still:.2}");
        assert!(big > small * 50.0, "big and small from one blow");
        assert!(still > 0.95);
        (solid, flat, share(&|l| l.shape < 3))
    };
    let (powder, slab, wet) = (
        fall(-12.0, 90.0, 1.0),
        fall(-8.0, 300.0, 0.25),
        fall(1.0, 400.0, 1.0),
    );
    assert!(powder.0 < 0.3 && slab.0 > 0.6 && wet.0 > 0.6);
    assert!(slab.1 > 0.2 && wet.1 == 0.0);
    assert!(
        slab.2 < 0.5 && wet.2 > 0.6,
        "blocks {}, clumps {}",
        slab.2,
        wet.2
    );
}

// ---- water ----
/// `secs` seconds of weather at `t` degrees.
fn weather(s: &mut Snow, t: f32, secs: f32) {
    s.f.thaw = 1.0;
    s.set_temp(t);
    for _ in 0..(secs * 10.0) as usize {
        s.melt(0.1);
        s.f.relax(400);
    }
}
#[test]
fn thaw_drains_and_books_every_gram() {
    let mut s = fresh(BOTH[0], -3.0);
    let (m0, d0) = (s.total(), s.f.depth(1.0, 3.0));
    weather(&mut s, 4.0, 60.0);
    let l = s.ledger();
    let share = |s: &Snow, over: f32| {
        s.f.liq.iter().filter(|&&l| l > over).count() as f32 / s.f.liq.len() as f32
    };
    println!(
        "drained {:.0} of {m0:.0} kg, drift {:.4}, depth {d0:.3} -> {:.3}, damp {:.3} slush {:.3}",
        l.drained,
        l.drift,
        s.f.depth(1.0, 3.0),
        share(&s, 0.01),
        share(&s, 0.25)
    );
    assert!(l.drained > m0 * 0.02 && l.drained < m0 * 0.5);
    close(s.total(), m0, m0 * 1e-6);
    assert!(s.f.depth(1.0, 3.0) < d0 - 0.02);
    assert!(share(&s, 0.01) > 0.9);
    let slushy = share(&s, 0.25);
    assert!(
        slushy > 0.002 && slushy < 0.4,
        "slush only in hollows: {slushy}"
    );
    assert!(
        s.f.h
            .iter()
            .chain(&s.f.rho)
            .chain(&s.f.liq)
            .all(|v| v.is_finite() && *v >= 0.0)
    );
}
#[test]
fn frost_after_a_thaw_leaves_a_crust() {
    let mut s = fresh(BOTH[0], -6.0);
    let (x, z) = (-4.0, 9.0);
    let step = |s: &mut Snow, x: f32, kpa: f32| s.f.stamp_foot(x, z, 0.0, 0.31, 0.115, kpa, 1);
    let dry = s.f.props_at(x, z).cohesion;
    weather(&mut s, 3.0, 50.0);
    s.set_temp(-6.0);
    assert!(
        s.f.props_at(x, z).cohesion > dry,
        "damp snow packs in the cold too"
    );
    weather(&mut s, -6.0, 90.0);
    assert!(s.f.liquid(x, z) < 1e-3 && s.f.glaze(x, z) > 0.8);
    let soft = step(&mut s, x, 40.0);
    let hard = step(&mut s, x + 0.6, 90.0);
    println!(
        "soft step {:.3}, hard step {:.3} broke {:.2}",
        soft.sink, hard.sink, hard.broke
    );
    assert!(soft.sink < 0.06 && hard.sink > soft.sink * 2.0 && hard.broke > 0.5);
    // once all has frozen the weather costs nothing more
    weather(&mut s, -6.0, 60.0);
    assert!(s.f.dried);
}
#[test]
fn a_wall_melts_thin_and_keeps_its_footing() {
    let mut s = fresh(BOTH[0], -3.0);
    let y = s.f.surf(2.0, 3.0);
    for i in 0..8 {
        for j in 0..4 {
            let c = v3(1.0 + i as f32 * 0.24, y + 0.02 + j as f32 * 0.2, 3.0);
            let b = Blob {
                c,
                r: v3(0.19, 0.155, 0.17),
                q: [0.0, 0.0, 0.0, 1.0],
                rough: 0.28,
                facets: 0.0,
                seed: i as f32,
            };
            s.world_add(&b, 0.09, None);
        }
    }
    let (v0, m0) = (s.w.volume(), s.total());
    let mut seen = vec![];
    for _ in 0..6 {
        weather(&mut s, 4.0, 20.0);
        let foot = s.w.sample(v3(1.9, s.f.surf(1.9, 3.0) + 0.03, 3.0));
        seen.push((s.w.volume() / v0, foot));
    }
    println!("volume left, foot: {seen:.3?}, drift {:.4}", s.total() - m0);
    assert!(seen.windows(2).all(|w| w[1].0 < w[0].0));
    assert!(
        seen[1].0 > 0.4 && seen[1].1 < 0.0,
        "still standing on the ground after 40 s"
    );
    assert!(seen[5].0 < 0.35);
    close(s.total(), m0, 0.02);
}
#[test]
fn slush_lies_flat_and_will_not_pack() {
    let mut s = fresh(BOTH[0], -3.0);
    weather(&mut s, 1.0, 1.0);
    let packs = |s: &Snow, l: f32| {
        let mut f = Field::new(s.f.g);
        f.temp = -8.0;
        f.liq = vec![l; f.h.len()];
        f.props_at(0.0, 0.0)
    };
    let (dry, damp, slush) = (packs(&s, 0.0), packs(&s, 0.03), packs(&s, 0.45));
    assert!(damp.cohesion > dry.cohesion && slush.cohesion < 0.3);
    assert!(slush.repose_tan < 0.5 * dry.repose_tan);
}
#[test]
fn melting_does_not_depend_on_the_cores() {
    let run = |parallel: bool| {
        let mut s = fresh(BOTH[0], -3.0);
        s.f.parallel = parallel;
        weather(&mut s, 5.0, 25.0);
        s.f
    };
    let (a, b) = (run(false), run(true));
    assert!(a.h == b.h && a.rho == b.rho && a.liq == b.liq && a.drained == b.drained);
}

#[test]
fn melt_water_goes_into_the_soil_where_the_snow_stood() {
    use foreplay_soil::{Soil, map::SoilMap};
    let mut s = fresh(BOTH[0], -3.0);
    let mut soil = Soil::forest(100, 0.02, 5, false);
    let mut shared = SoilMap::new(&soil);
    let dry = soil.water();
    let mut seen = shared.map.version();
    let mut poured = [0.0f64; 2]; // into the soil, beside it
    for _ in 0..6 {
        weather(&mut s, 4.0, 5.0);
        s.f.take_meltwater(|x, z, kg| poured[!soil.pour(x, z, kg) as usize] += kg as f64);
    }
    println!("drained {:.1} kg: {:.1} into the soil, {:.1} beside it", s.f.drained, poured[0], poured[1]);
    close(poured[0] + poured[1], s.f.drained, s.f.drained * 1e-3);
    assert!(poured[0] > 0.0);
    close(soil.water() - dry, poured[0] * 1e-3, poured[0] * 1e-6);
    let mut again = 0.0;
    s.f.take_meltwater(|_, _, kg| again += kg);
    assert_eq!(again, 0.0, "handed over once");
    // the soil takes it in, and everybody who reads the shared ground sees it
    let sat = |m: &SoilMap| m.map.cells().iter().map(|c| c.sat).sum::<f32>() / m.map.cells().len() as f32;
    let before = sat(&shared);
    soil.step(1.0, 0.0);
    shared.update(&soil);
    println!("the ground's surface went from {before:.3} to {:.3} full of water", sat(&shared));
    assert!(sat(&shared) > before + 0.02);
    assert!(!shared.map.changed_since(&mut seen).is_empty());
}

fn decode_f16(bits: u16) -> f32 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as f32;
    if exp == 0 {
        sign * frac * 2.0f32.powi(-24)
    } else if exp == 31 {
        if frac == 0.0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + frac / 1024.0) * 2.0f32.powi(exp - 15)
    }
}

#[test]
fn signed_half_preserves_refrozen_ice_and_nonneg_bits() {
    let old_nonneg_half = |x: f32| -> u16 {
        let b = x.max(0.0).to_bits();
        let e = (b >> 23) as i32 - 112;
        if e <= 0 {
            0
        } else {
            ((e as u32) << 10 | (b >> 13) & 0x3ff).min(0x7bff) as u16 + ((b >> 12) & 1) as u16
        }
    };
    for x in [
        0.0f32,
        1e-8,
        5e-5,
        6.103_515_6e-5,
        0.001,
        0.05,
        0.1,
        0.2,
        0.35,
        0.5,
        0.6,
        0.75,
        0.9,
        1.0,
        1.5,
        4.0,
        100.0,
        65504.0,
        65519.0,
    ] {
        assert_eq!(half(x), old_nonneg_half(x), "non-negative mismatch at {x}");
    }
    assert_eq!(half(-0.0), 0);
    assert_eq!(half(f32::NAN), 0);
    assert_eq!(half(65520.0), 0x7bff);
    assert_eq!(half(-65520.0), 0xfbff);
    assert_eq!(half(f32::INFINITY), 0x7bff);
    assert_eq!(half(f32::NEG_INFINITY), 0xfbff);

    let mut f = Field::new(Grid::new(32, 0.02));
    assert_eq!(f.wet_channel(0), 0.0);
    f.liq = vec![0.0; f.h.len()];
    f.ice = vec![0.0; f.h.len()];
    f.ice[7] = 0.75;
    let w_ice = decode_f16(half(f.wet_channel(7)));
    assert!(
        w_ice < -0.74 && w_ice > -0.76,
        "negative -ice must round-trip through half(): got {w_ice}"
    );
    let crusted = smooth(0.2, 0.9, -w_ice);
    assert!(crusted > 0.7, "surface.wgsl crusted must activate: {crusted}");

    f.liq[7] = 0.25;
    let w_liq = decode_f16(half(f.wet_channel(7)));
    assert!(w_liq > 0.24 && w_liq < 0.26, "liquid wins over ice: {w_liq}");
    assert_eq!(smooth(0.2, 0.9, -w_liq), 0.0);

    for ice in [0.05f32, 0.2, 0.5, 0.6, 0.8, 0.95, 1.0] {
        let got = decode_f16(half(-ice));
        assert!(
            got < 0.0 && (got + ice).abs() <= 1e-3,
            "negative -{ice} decode mismatch: {got}"
        );
    }
}

#[test]
fn snowfall_wind_shelters_lee_and_conserves_total_mass() {
    let make = || {
        let mut s = Snow::new(Detail {
            cells: 128,
            ..Detail::BROWSER
        });
        let Grid { gn, cell, half: hf, .. } = s.f.g;
        let rho = props(-6.0).fresh_rho;
        s.f.temp = -6.0;
        for j in 0..gn {
            for i in 0..gn {
                let k = j * gn + i;
                let x = i as f32 * cell - hf;
                let dx = x - 0.55;
                s.f.ground[k] = 0.0;
                s.f.h[k] = 0.40 + 0.20 * (-dx * dx / 0.12).dexp();
                s.f.rho[k] = rho;
                s.f.loose[k] = 0.0;
            }
        }
        s.f.stamp_foot(-0.45, 0.0, 0.0, 0.31, 0.115, 60.0, 1);
        s.start_mass = s.f.mass();
        s
    };
    let avg_dh = |before: &[f32], s: &Snow, x0: f32, x1: f32, z0: f32, z1: f32| -> f32 {
        let Grid { gn, cell, half: hf, .. } = s.f.g;
        let (mut sum, mut n) = (0.0f64, 0usize);
        for j in 0..gn {
            let z = j as f32 * cell - hf;
            if z < z0 || z > z1 {
                continue;
            }
            for i in 0..gn {
                let x = i as f32 * cell - hf;
                if x < x0 || x > x1 {
                    continue;
                }
                let k = j * gn + i;
                sum += (s.f.h[k] - before[k]) as f64;
                n += 1;
            }
        }
        assert!(n > 0);
        (sum / n as f64) as f32
    };

    let mut s = make();
    let before = s.f.h.clone();
    let m0 = s.total();
    let mut rng = Rng(42);
    let kg_m2 = 2.0;
    let field_area = (s.f.g.gn * s.f.g.gn) as f64 * s.f.g.area as f64;
    let expected_kg = kg_m2 as f64 * field_area;
    let added = s.snowfall_wind(kg_m2, &mut rng, 16, [6.0, 0.0]);
    close(added, expected_kg, expected_kg * 1e-5);
    close(s.total() - m0, expected_kg, expected_kg * 1e-5);
    close(s.ledger().drift, 0.0, expected_kg * 1e-6);

    let lee = avg_dh(&before, &s, -0.48, -0.42, -0.06, 0.06);
    let ridge = avg_dh(&before, &s, 0.51, 0.59, -0.06, 0.06);
    let flat = avg_dh(&before, &s, -0.96, -0.84, 0.54, 0.66);
    let ratio = lee / ridge;
    assert!(
        ratio > 2.0 && lee > flat * 2.0,
        "expected lee fill >2x ridge & flat under wind: lee={lee:.5} ridge={ridge:.5} flat={flat:.5} ratio={ratio:.2}x"
    );

    // Zero wind keeps uniform noise pattern while conserving total mass (including partial tile sweep).
    let mut z = make();
    let z_before = z.f.h.clone();
    let zm0 = z.total();
    let z_added = z.snowfall_wind(kg_m2, &mut Rng(42), 16, [0.0, 0.0]);
    close(z_added, expected_kg, expected_kg * 1e-5);
    close(z.total() - zm0, expected_kg, expected_kg * 1e-5);
    close(z.ledger().drift, 0.0, expected_kg * 1e-6);
    let z_lee = avg_dh(&z_before, &z, -0.48, -0.42, -0.06, 0.06);
    let z_ridge = avg_dh(&z_before, &z, 0.51, 0.59, -0.06, 0.06);
    assert!(
        z_lee / z_ridge < 1.5,
        "zero wind must not show strong lee bias: {z_lee:.5} vs {z_ridge:.5}"
    );

    let p_m0 = z.total();
    let p_exp = 1.0 * field_area;
    let p_added = z.snowfall_wind(1.0, &mut Rng(7), 4, [6.0, -3.0]);
    close(p_added, p_exp, p_exp * 1e-5);
    close(z.total() - p_m0, p_exp, p_exp * 1e-5);
    close(z.ledger().drift, 0.0, p_exp * 1e-5);

    // Non-positive / NaN / zero-tile calls are no-ops.
    let before_noop = z.total();
    assert_eq!(z.snowfall_wind(0.0, &mut Rng(1), 4, [6.0, 0.0]), 0.0);
    assert_eq!(z.snowfall_wind(-1.0, &mut Rng(1), 4, [6.0, 0.0]), 0.0);
    assert_eq!(z.snowfall_wind(f32::NAN, &mut Rng(1), 4, [6.0, 0.0]), 0.0);
    assert_eq!(z.snowfall_wind(1.0, &mut Rng(1), 0, [6.0, 0.0]), 0.0);
    assert_eq!(z.total(), before_noop);
}

#[cfg(not(feature = "render"))]
#[test]
fn shaders_translate_for_a_mac_default_features() {
    use naga::{back::msl, front::wgsl, proc::BoundsCheckPolicies, valid};
    let shaders = |fine: bool| {
        let common = include_str!("render/shaders/common.wgsl").replace(
            "//HEIGHT",
            if fine {
                "fn height(x: vec2f) -> f32 { return textureSampleLevel(height_t, lin_s, huv(x), 0.).r; }"
            } else {
                "fn height(x: vec2f) -> f32 { let q = clamp((x + g.ground.z) / g.ground.y, vec2f(0.), vec2f(g.ground.x - 1.001)); let i = vec2i(q); let f = fract(q);
                    return mix(mix(textureLoad(height_t, i, 0).r, textureLoad(height_t, i + vec2i(1, 0), 0).r, f.x), mix(textureLoad(height_t, i + vec2i(0, 1), 0).r, textureLoad(height_t, i + vec2i(1, 1), 0).r, f.x), f.y); }"
            },
        );
        let light = include_str!("render/shaders/light.wgsl");
        let lit = |s: &str| [&common, light, s].concat();
        [
            ("snow surfaces", [&common, light, include_str!("render/shaders/surface.wgsl"), include_str!("render/shaders/machine.wgsl")].concat()),
            ("snow powder", lit(include_str!("render/shaders/powder.wgsl"))),
            ("snow shadows", [&common, include_str!("render/shaders/needle_depth.wgsl")].concat()),
            ("snow finishing", include_str!("render/shaders/post.wgsl").into()),
            ("snow distance", include_str!("render/shaders/resolve.wgsl").into()),
            ("snow light glow", include_str!("render/shaders/light_glow.wgsl").into()),
        ]
    };
    for (name, s) in [true, false].into_iter().flat_map(shaders) {
        let m = wgsl::parse_str(&s).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&s)));
        let info =
            valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let o = msl::Options {
            lang_version: (2, 4),
            fake_missing_bindings: true,
            bounds_check_policies: BoundsCheckPolicies::default(),
            ..Default::default()
        };
        let (out, info) = msl::write_string(&m, &info, &o, &msl::PipelineOptions::default())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(out.contains("metal_stdlib"));
        for (e, r) in m.entry_points.iter().zip(info.entry_point_names) {
            assert!(r.is_ok(), "{name}, {}: {r:?}", e.name);
        }
    }
}

/// CPU mirror of `render/shaders/light_glow.wgsl` (`cs_light_glow`) for dirty-rect parity checks.
fn light_glow_texel_ref(
    heights: &[f32],
    gn: usize,
    cell: f32,
    half_w: f32,
    sun: [f32; 3],
    reach: f32,
    ix: usize,
    iy: usize,
) -> [u8; 4] {
    let ss = |a: f32, b: f32, x: f32| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let h_at = |x: f32, z: f32| {
        let max_f = gn as f32 - 1.001;
        let qx = ((x + half_w) / cell).clamp(0.0, max_f);
        let qz = ((z + half_w) / cell).clamp(0.0, max_f);
        let (i, j) = (qx.floor() as usize, qz.floor() as usize);
        let (fx, fz) = (qx - i as f32, qz - j as f32);
        let i1 = (i + 1).min(gn - 1);
        let j1 = (j + 1).min(gn - 1);
        let a = heights[j * gn + i] * (1.0 - fx) + heights[j * gn + i1] * fx;
        let b = heights[j1 * gn + i] * (1.0 - fx) + heights[j1 * gn + i1] * fx;
        a * (1.0 - fz) + b * fz
    };
    let xz = [ix as f32 * cell - half_w, iy as f32 * cell - half_w];
    let y0 = heights[iy * gn + ix];
    let (mut sh, mut rim, mut t) = (1.0f32, 0.0f32, 0.0155f32);
    let py = y0 + 0.003;
    for _ in 0..16 {
        let x = xz[0] + sun[0] * t;
        let z = xz[1] + sun[2] * t;
        if x.abs().max(z.abs()) > half_w - 0.05 {
            break;
        }
        let dh = h_at(x, z) - (py + sun[1] * t);
        sh = sh.min(1.0 - ss(-0.13 * t - 0.004, 0.07 * t + 0.006, dh));
        if t <= 0.25 {
            rim = rim.max(dh * (-t * 8.0).exp());
        }
        t = t * 1.36 + 0.004;
        if t > reach || sh <= 0.01 {
            break;
        }
    }
    let (mut o, mut a) = (0.0f32, 0.0f32);
    for i in 0..10 {
        let r = if i < 5 { 0.055 } else { 0.19 };
        if i == 5 {
            a += 0.6;
        }
        a += 1.2566;
        let scale = r * (0.7 + 0.6 * (i as f32 * 0.618).fract());
        let (qx, qz) = (a.cos() * scale, a.sin() * scale);
        let len = (qx * qx + qz * qz).sqrt();
        let e = ((h_at(xz[0] + qx, xz[1] + qz) - y0) / len).clamp(0.0, 3.0);
        o += e / (1.0 + e);
    }
    let ao = (1.0 - o / 10.0 * 1.45).clamp(0.0, 1.0).max(1e-5).powf(1.15);
    let glow = (ss(0.008, 0.11, rim) * (1.0 - sh) * ao).clamp(0.0, 1.0);
    let q8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    [q8(sh), q8(ao), q8(glow), 255]
}

#[test]
fn light_glow_dirty_rect_matches_full_recompute_and_glows_rims() {
    let gn = 192usize;
    let cell = 0.02f32;
    let half_w = gn as f32 * cell * 0.5;
    let reach = 1.9f32;
    // Golden-hour sun azimuth -62 deg, elevation 23 deg.
    let (az, el) = (-62.0f32.to_radians(), 23.0f32.to_radians());
    let sun = [el.cos() * az.sin(), el.sin(), el.cos() * az.cos()];

    let mut heights = vec![0.40f32; gn * gn];
    let recompute = |h: &[f32], out: &mut [[u8; 4]], rects: &[DirtyRect]| {
        for r in rects {
            for y in r.y0..r.y1 {
                for x in r.x0..r.x1 {
                    out[y as usize * gn + x as usize] =
                        light_glow_texel_ref(h, gn, cell, half_w, sun, reach, x as usize, y as usize);
                }
            }
        }
    };
    let full_rect = [DirtyRect {
        x0: 0,
        y0: 0,
        x1: gn as u32,
        y1: gn as u32,
    }];
    let mut dirty_buf = vec![[0u8; 4]; gn * gn];
    recompute(&heights, &mut dirty_buf, &full_rect);
    // Flat snowfield: fully lit, open sky, zero glow.
    let mid = gn / 2 * gn + gn / 2;
    assert_eq!(dirty_buf[mid], [255, 255, 0, 255]);

    // Carve a boot-sized print with a raised rim on a single tile run.
    let (tx, tz, tw, th) = (96usize, 96usize, 12usize, 12usize);
    for y in tz..tz + th {
        for x in tx..tx + tw {
            let dx = x as f32 - (tx as f32 + 5.5);
            let dy = y as f32 - (tz as f32 + 5.5);
            let d = (dx * dx + dy * dy).sqrt();
            if d < 3.5 {
                heights[y * gn + x] = 0.24;
            } else if d < 5.5 {
                heights[y * gn + x] = 0.46;
            }
        }
    }
    let rects = expand_light_rects(&[[tx as u32, tz as u32, tw as u32, th as u32]], gn, cell, sun, reach);
    assert_eq!(rects.len(), 1);
    let updated_texels = (rects[0].width() * rects[0].height()) as usize;
    assert!(updated_texels < gn * gn, "dirty rect must be smaller than full grid");
    recompute(&heights, &mut dirty_buf, &rects);

    let mut full_buf = vec![[0u8; 4]; gn * gn];
    recompute(&heights, &mut full_buf, &full_rect);
    assert_eq!(dirty_buf, full_buf, "dirty-rect light+glow must match full recompute bit-for-bit");

    // Verify shadow, AO cavity darkening, and backlit SSS glow all activate inside the carved print.
    let (mut min_sh, mut min_ao, mut max_glow) = (255u8, 255u8, 0u8);
    for px in &full_buf {
        min_sh = min_sh.min(px[0]);
        min_ao = min_ao.min(px[1]);
        max_glow = max_glow.max(px[2]);
    }
    assert!(min_sh < 80, "expected crisp self-shadow in carved print: min_sh={min_sh}");
    assert!(min_ao < 180, "expected cavity AO in carved print: min_ao={min_ao}");
    assert!(max_glow > 20, "expected backlit SSS glow behind sunlit rim: max_glow={max_glow}");

    // Scattered non-overlapping runs stay separate; > MAX_LG_RECTS collapses safely to 1 bounding rect.
    let far_runs = [[4u32, 4, 8, 8], [180, 180, 8, 8]];
    let sep = expand_light_rects(&far_runs, gn, cell, sun, reach);
    assert_eq!(sep.len(), 2, "far-apart runs should not merge unnecessarily");
    let many: Vec<[u32; 4]> = (0..=MAX_LG_RECTS)
        .map(|k| [((k * 16) % gn) as u32, ((k * 32) % gn) as u32, 1, 1])
        .collect();
    assert!(expand_light_rects(&many, 512, cell, sun, 0.2).len() <= MAX_LG_RECTS);
    assert!(expand_light_rects(&[], gn, cell, sun, reach).is_empty());
    assert!(expand_light_rects(&far_runs, 0, cell, sun, reach).is_empty());
}

#[test]
fn snow_pack_and_cover_and_wind_parity() {
    use crate::cover::{Cover, Column, Plank};
    use foreplay_lattice::mat3::{I3, mm, mt, polar};

    // 1. SnowPack::stress + plastic vs foreplay_lattice reference polar/svd.
    let sp = mpm::SnowPack::default();
    let mut rng = Rng(0x5a5a_1234);
    for case in 0..64 {
        let f = if case == 0 {
            I3
        } else {
            [
                1.0 + rng.s() * 0.08, rng.s() * 0.06, rng.s() * 0.06,
                rng.s() * 0.06, 1.0 + rng.s() * 0.08, rng.s() * 0.06,
                rng.s() * 0.06, rng.s() * 0.06, 1.0 + rng.s() * 0.08,
            ]
        };
        let tmat = [
            1.0 + rng.s() * 0.02, rng.s() * 0.01, rng.s() * 0.01,
            rng.s() * 0.01, 1.0 + rng.s() * 0.02, rng.s() * 0.01,
            rng.s() * 0.01, rng.s() * 0.01, 1.0 + rng.s() * 0.02,
        ];
        let p0 = mpm::Particle {
            x: v3(0.0, 0.0, 0.0), v: v3(0.0, 0.0, 0.0), c: [0.0; 9],
            f, kg: 0.0012, vol: 3.5e-6, m: 0.9 + (case % 12) as f32 * 0.025,
            weak: 0.8, still: 0.0, dens: 300.0,
        };
        let (_, st_fast) = mpm::Material::stress(&sp, &p0, 30.0);
        let rho = p0.kg / p0.vol;
        let hard = (sp.xi * (1.0 - p0.m)).min(1.0).dexp() * (0.55 + 0.45 * p0.weak);
        let e = rho * 30.0 * 30.0 * hard;
        let (mu, la) = (e / (2.0 * 1.2), e * 0.2 / (1.2 * 0.6));
        let r = polar(&p0.f);
        let mut df = [0.0f32; 9];
        for i in 0..9 { df[i] = p0.f[i] - r[i]; }
        let pf = mm(&df, &mt(&p0.f));
        let mut st_ref = [0.0f32; 9];
        for i in 0..9 { st_ref[i] = 2.0 * mu * pf[i]; }
        let j = mpm::det(&p0.f);
        let pj = la * (j - 1.0) * j;
        st_ref[0] += pj; st_ref[4] += pj; st_ref[8] += pj;
        for i in 0..9 {
            let tol = 1e-3 * st_ref[i].abs().max(1.0);
            assert!((st_fast[i] - st_ref[i]).abs() <= tol, "case {case} st[{i}]: {} vs {}", st_fast[i], st_ref[i]);
        }

        let mut p_fast = p0;
        let mut p_ref = p0;
        mpm::Material::plastic(&sp, &mut p_fast, &tmat, 0.003);
        let f_new = mm(&tmat, &p_ref.f);
        let (u, s, vv) = mpm::svd(&f_new);
        let (lo, hi) = (1.0 - sp.theta_c * (0.6 + 0.4 * p_ref.weak), 1.0 + sp.theta_s * p_ref.weak);
        let n = [clamp(s[0], lo, hi), clamp(s[1], lo, hi), clamp(s[2], lo, hi)];
        p_ref.m = clamp(p_ref.m * (s[0] * s[1] * s[2]) / (n[0] * n[1] * n[2]), 0.6, 1.6);
        if p_ref.m > 1.12 {
            p_ref.f = I3;
        } else {
            let us = [
                u[0] * n[0], u[1] * n[1], u[2] * n[2],
                u[3] * n[0], u[4] * n[1], u[5] * n[2],
                u[6] * n[0], u[7] * n[1], u[8] * n[2],
            ];
            p_ref.f = mm(&us, &mt(&vv));
        }
        assert!((p_fast.m - p_ref.m).abs() < 1e-5, "case {case} m: {} vs {}", p_fast.m, p_ref.m);
        for i in 0..9 {
            assert!((p_fast.f[i] - p_ref.f[i]).abs() < 1e-5, "case {case} f[{i}]: {} vs {}", p_fast.f[i], p_ref.f[i]);
        }
    }

    // 2. Cover::settle() preserves mass and handles tile seams + pouring.
    for pours in [false, true] {
        let land = |x: f32, z: f32| Column {
            bed: if x > 3.15 { -1.2 } else { 0.0 } - 0.1 * z,
            depth: 1.0,
            rho: 120.0,
            loose: 0.0,
        };
        let mut cov = Cover::new(0.05);
        cov.pours = pours;
        // Straddle the x = 3.2 m (64 * 0.05) tile seam!
        let p = Plank { x: 3.18, z: 3.18, along: (0.0, 1.0), half: 0.4, wide: 0.25 };
        cov.lay(&land, &p, 180.0, 200.0);
        let before = cov.mass(&land);
        let laid = before.0 - before.1;
        for _ in 0..10 {
            cov.settle(&land);
        }
        let after = cov.mass(&land);
        // `before.1` is untouched ground under the created tiles; compare total mass including `laid`.
        assert!((((after.0 - after.1) / laid) - 1.0).abs() < 2e-3, "pours={pours}: {before:?} -> {after:?} (laid={laid})");
        if pours {
            assert!(!cov.falls.is_empty(), "expected loose snow to pour across drop seam");
        }
    }

    // 3. Full-field parallel snowfall_wind matches serial bit-for-bit.
    let seed = |parallel: bool| {
        let mut f = Field::new(Grid::new(128, 0.02));
        f.temp = -6.0;
        f.parallel = parallel;
        for j in 0..f.g.gn {
            for i in 0..f.g.gn {
                let k = j * f.g.gn + i;
                f.ground[k] = 0.2 * (i as f32 * 0.05).sin();
                f.h[k] = 0.35 + 0.15 * (j as f32 * 0.07).cos();
                f.rho[k] = 180.0;
            }
        }
        f
    };
    let (mut fa, mut fb) = (seed(false), seed(true));
    let aa = fa.snowfall_wind(1.5, &mut Rng(99), 64, [5.0, -2.0]);
    let ab = fb.snowfall_wind(1.5, &mut Rng(99), 64, [5.0, -2.0]);
    assert_eq!(aa.to_bits(), ab.to_bits());
    assert_eq!(fa.h, fb.h);
    assert_eq!(fa.rho, fb.rho);
    assert_eq!(fa.dirty, fb.dirty);
}

fn stir_mask_b0<const W: usize>(sf: &[f32], q: usize, n: usize, steep: f32, lone: f32) -> u32 {
    let (s, l, r, u) = (
        &sf[q..q + n],
        &sf[q - 1..q - 1 + n],
        &sf[q + 1..q + 1 + n],
        &sf[q - W..q - W + n],
    );
    let (d, dr, dl) = (
        &sf[q + W..q + W + n],
        &sf[q + W + 1..q + W + 1 + n],
        &sf[q + W - 1..q + W - 1 + n],
    );
    let diag = steep * 1.414;
    let mut mask = 0u32;
    for i in 0..n {
        let c = s[i];
        let a = ((c - r[i]).abs() >= steep) as u32
            | ((c - d[i]).abs() >= steep) as u32
            | ((c - dr[i]).abs() >= diag) as u32
            | ((c - dl[i]).abs() >= diag) as u32;
        let b = (c - l[i] > lone) as u32
            & (c - r[i] > lone) as u32
            & (c - u[i] > lone) as u32
            & (c - d[i] > lone) as u32;
        mask |= (a | b) << i;
    }
    mask
}

fn detach_b0<G: Fn(f32, f32) -> f32>(
    w: &mut World,
    c: V3,
    r: f32,
    ground: G,
) -> Vec<(V3, f32, f32)> {
    let g = |a: f32| (a / VOX).floor() as i32;
    let l = [g(c.x - r), g(c.y - r), g(c.z - r)];
    let n = ((2.0 * r / VOX).ceil() as usize + 1).min(128);
    let mut st = vec![0u8; n * n * n];
    let mut sol: Vec<u32> = vec![];
    for br in &w.bricks {
        let o = [
            br.key.0 * B as i32 - l[0],
            br.key.1 * B as i32 - l[1],
            br.key.2 * B as i32 - l[2],
        ];
        if o.iter().any(|&q| q >= n as i32 || q + B as i32 <= 0) {
            continue;
        }
        for (a, p) in br.phi.iter().enumerate() {
            if *p < 0.0 {
                let (x, y, z) = (
                    o[0] + (a % B) as i32,
                    o[1] + ((a / B) % B) as i32,
                    o[2] + (a / B / B) as i32,
                );
                if x >= 0 && y >= 0 && z >= 0 && x < n as i32 && y < n as i32 && z < n as i32 {
                    let q = (z as usize * n + y as usize) * n + x as usize;
                    st[q] = 1;
                    sol.push(q as u32);
                }
            }
        }
    }
    if sol.is_empty() {
        return vec![];
    }
    let mut stack: Vec<u32> = vec![];
    let mut gy = vec![f32::NAN; n * n];
    for &a in &sol {
        let a = a as usize;
        let (x, y, z) = (a % n, (a / n) % n, a / n / n);
        let q = &mut gy[z * n + x];
        if q.is_nan() {
            *q = ground(
                (l[0] + x as i32) as f32 * VOX,
                (l[2] + z as i32) as f32 * VOX,
            );
        }
        let edge = x == 0 || z == 0 || y == 0 || x == n - 1 || z == n - 1 || y == n - 1;
        if edge || (l[1] + y as i32) as f32 * VOX < *q + VOX * 1.5 {
            st[a] = 2;
            stack.push(a as u32);
        }
    }
    let mut out = vec![];
    while let Some(a) = stack.pop() {
        let a = a as usize;
        let (x, y, z) = (a % n, (a / n) % n, a / n / n);
        let mut go = |q: usize| {
            if st[q] == 1 {
                st[q] = 2;
                stack.push(q as u32);
            }
        };
        if x > 0 { go(a - 1) }
        if x < n - 1 { go(a + 1) }
        if y > 0 { go(a - n) }
        if y < n - 1 { go(a + n) }
        if z > 0 { go(a - n * n) }
        if z < n - 1 { go(a + n * n) }
    }
    let mut cells: Keys<(V3, f32)> = Keys::default();
    let mut kill = vec![];
    for &a in &sol {
        let a = a as usize;
        if st[a] != 1 {
            continue;
        }
        let (x, y, z) = (
            l[0] + (a % n) as i32,
            l[1] + ((a / n) % n) as i32,
            l[2] + (a / n / n) as i32,
        );
        let p = v3(x as f32, y as f32, z as f32);
        let ww = p + v3(
            vn3(p * 0.21),
            vn3(p * 0.21 + v3(9.0, 0.0, 0.0)),
            vn3(p * 0.21 + v3(0.0, 9.0, 0.0)),
        ) * 2.6;
        let key = (
            (ww.x / 5.5).floor() as i32,
            (ww.y / 5.0).floor() as i32,
            (ww.z / 5.5).floor() as i32,
        );
        let e = cells.entry(key).or_insert((v3(0.0, 0.0, 0.0), 0.0));
        e.0 += p * VOX;
        e.1 += 1.0;
        kill.push((x, y, z));
    }
    if kill.is_empty() {
        return out;
    }
    let v = VOX.powi(3);
    let mut ks: Vec<_> = cells.into_iter().collect();
    ks.sort_by_key(|a| a.0);
    for (_, (s, ww)) in ks {
        out.push((s * (1.0 / ww), (ww * v * 0.2387).dcbrt(), ww * v * w.rho));
    }
    let b = B as i32;
    for (x, y, z) in kill {
        for (dx, dy, dz) in [
            (0, 0, 0),
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ] {
            let (nx, ny, nz) = (x + dx, y + dy, z + dz);
            let key = (nx.div_euclid(b), ny.div_euclid(b), nz.div_euclid(b));
            if let Some(&i) = w.map.get(&key) {
                let a = (nz.rem_euclid(b) as usize * B + ny.rem_euclid(b) as usize) * B
                    + nx.rem_euclid(b) as usize;
                let br = &mut w.bricks[i];
                if (dx == 0 && dy == 0 && dz == 0) || br.phi[a] > 0.0 {
                    br.phi[a] = FAR;
                    br.dirty = true;
                }
            }
        }
    }
    out
}

fn melt_b0(w: &mut World, share: usize) -> Vec<(V3, f32)> {
    const STEP: f32 = 0.0008;
    const D: usize = B + 2;
    let mut out = vec![];
    let n = w.bricks.len();
    if n == 0 {
        return out;
    }
    let b = B as i32;
    let mut cursor = 0usize;
    for _ in 0..n {
        if out.len() >= share {
            break;
        }
        cursor = (cursor + 1) % n;
        let id = cursor;
        let due = w.melted - w.bricks[id].melted;
        if due < STEP {
            continue;
        }
        let due = due.min(VOX * 0.5);
        w.bricks[id].melted += due;
        if w.bricks[id].phi.iter().all(|&p| p >= FAR) {
            continue;
        }
        let (bx, by, bz) = w.bricks[id].key;
        let mut a = vec![FAR; D * D * D];
        for z in 0..D {
            for y in 0..D {
                let inner = z > 0 && z <= B && y > 0 && y <= B;
                let row = (z * D + y) * D;
                if inner {
                    let from = ((z - 1) * B + y - 1) * B;
                    a[row + 1..=row + B].copy_from_slice(&w.bricks[id].phi[from..from + B]);
                }
                for x in 0..D {
                    if inner && x > 0 && x <= B {
                        continue;
                    }
                    a[row + x] = w.get(
                        bx * b + x as i32 - 1,
                        by * b + y as i32 - 1,
                        bz * b + z as i32 - 1,
                    );
                }
            }
        }
        let mut dv = 0.0;
        for k in 0..B {
            for j in 0..B {
                for i in 0..B {
                    let q = ((k + 1) * D + j + 1) * D + i + 1;
                    let o = a[q];
                    let g = |s: usize| (a[q - s].max(a[q + s]) - o).max(0.0);
                    let (gx, gy, gz) = (g(1), g(D), g(D * D));
                    let g2 = gx * gx + gy * gy + gz * gz;
                    if g2 <= 0.0 {
                        continue;
                    }
                    let p = v3(
                        (bx * b + i as i32) as f32,
                        (by * b + j as i32) as f32,
                        (bz * b + k as i32) as f32,
                    ) * VOX;
                    let cup = 1.0 + 0.4 * vn3(p * 6.0);
                    let v = (o + due * cup * g2.sqrt() / VOX).min(FAR);
                    dv += clamp(0.5 - o / VOX, 0.0, 1.0) - clamp(0.5 - v / VOX, 0.0, 1.0);
                    w.bricks[id].phi[(k * B + j) * B + i] = v;
                }
            }
        }
        for q in 0..27 {
            let key = (bx + q % 3 - 1, by + (q / 3) % 3 - 1, bz + q / 9 - 1);
            if let Some(&q) = w.map.get(&key) {
                w.bricks[q].dirty = true;
            }
        }
        let half = B as f32 * VOX * 0.5;
        let mid = v3(bx as f32, by as f32, bz as f32) * (B as f32 * VOX);
        out.push((mid + v3(half, half, half), dv * VOX.powi(3) * w.rho));
    }
    out
}

#[test]
fn stir_mask_bit_exact_parity_and_edge_cases() {
    const W: usize = TILE + 2;
    let steep = 0.02 * 0.72 * 0.98;
    let lone = 0.02 * 0.22;
    let mut rng = Rng(0x2027_0101);
    let mut sf = [0.0f32; W * W];
    for case in 0..128 {
        for v in &mut sf {
            *v = match case % 4 {
                0 => 0.4 + rng.s() * 0.002,              // flat
                1 => 0.4 + rng.s() * 0.04,               // steep mixed
                2 => if rng.u().is_multiple_of(17) { 0.8 } else { 0.3 }, // lone spikes
                _ => if rng.u().is_multiple_of(31) { f32::NAN } else { -0.5 + rng.s() * 0.05 }, // NaN & negative
            };
        }
        for n in [0usize, 1, 7, 15, 19, 31, 32] {
            for row in 1..=TILE {
                let q = row * W + 1;
                let got = stir_mask::<W>(&sf, q, n, steep, lone);
                let exp = stir_mask_b0::<W>(&sf, q, n, steep, lone);
                assert_eq!(got, exp, "case={case} n={n} row={row}");
            }
        }
    }
}

#[test]
fn world_detach_bit_exact_parity_and_scratch_reuse() {
    let ground = |x: f32, z: f32| 0.05 * (x * 1.3 + z * 0.7).sin();

    // 1. Degenerate empty world & zero radius
    let mut empty = World::new();
    assert!(empty.detach(v3(0.0, 0.0, 0.0), 1.9, ground).is_empty());
    assert!(empty.detach(v3(0.0, 0.0, 0.0), 0.0, ground).is_empty());

    // 2. Multi-call scratch reuse across varying radii (n = 35 -> 128 -> 61 -> 128)
    let build = || {
        let mut w = World::new();
        for j in 0..4 {
            w.add(
                &Blob {
                    c: v3(-0.45, 0.1 + j as f32 * 0.18, 0.0),
                    r: v3(0.18, 0.16, 0.18),
                    q: [0.0, 0.0, 0.0, 1.0],
                    rough: 0.25,
                    facets: 0.0,
                    seed: j as f32,
                },
                0.06,
            );
        }
        for i in 0..3 {
            w.add(
                &Blob {
                    c: v3(0.20 + i as f32 * 0.16, 1.15, 0.0),
                    r: v3(0.15, 0.14, 0.15),
                    q: [0.0, 0.0, 0.0, 1.0],
                    rough: 0.25,
                    facets: 0.0,
                    seed: (i + 30) as f32,
                },
                0.05,
            );
        }
        w
    };
    let mut w_opt = build();
    let saved_phi: Vec<Vec<f32>> = w_opt.bricks.iter().map(|b| b.phi.clone()).collect();
    let mut w_ref = build();

    for (c, r) in [
        (v3(-0.45, 0.2, 0.0), 0.5),  // all grounded (no detach), smaller box
        (v3(0.0, 0.7, 0.0), 1.9),    // n = 128 full detach
        (v3(0.35, 1.15, 0.0), 0.9),  // n = 61 detach after n = 128
        (v3(0.0, 0.7, 0.0), 1.9),    // n = 128 repeat verifying zero stale bits/gy
    ] {
        for (b, s) in w_opt.bricks.iter_mut().zip(&saved_phi) {
            b.phi.copy_from_slice(s);
            b.dirty = false;
        }
        for (b, s) in w_ref.bricks.iter_mut().zip(&saved_phi) {
            b.phi.copy_from_slice(s);
            b.dirty = false;
        }
        let got = w_opt.detach(c, r, ground);
        let exp = detach_b0(&mut w_ref, c, r, ground);
        assert_eq!(got.len(), exp.len());
        for (a, b) in got.iter().zip(&exp) {
            assert_eq!(a.0.x.to_bits(), b.0.x.to_bits());
            assert_eq!(a.0.y.to_bits(), b.0.y.to_bits());
            assert_eq!(a.0.z.to_bits(), b.0.z.to_bits());
            assert_eq!(a.1.to_bits(), b.1.to_bits());
            assert_eq!(a.2.to_bits(), b.2.to_bits());
        }
        for (ba, bb) in w_opt.bricks.iter().zip(&w_ref.bricks) {
            assert_eq!(ba.phi, bb.phi);
            assert_eq!(ba.dirty, bb.dirty);
        }
    }
}

#[test]
fn world_melt_bit_exact_parity_and_edge_cases() {
    // 1. Degenerate empty world & share = 0
    let mut empty = World::new();
    empty.melted = 0.01;
    assert!(empty.melt(4).is_empty());
    assert!(empty.melt(0).is_empty());

    // 2. Multi-brick wall bit-exact parity for share=4 and full wall
    let build = || {
        let mut w = World::new();
        for i in 0..6 {
            for j in 0..3 {
                w.add(
                    &Blob {
                        c: v3(i as f32 * 0.24, 0.1 + j as f32 * 0.20, 0.0),
                        r: v3(0.19, 0.16, 0.18),
                        q: [0.0, 0.0, 0.0, 1.0],
                        rough: 0.28,
                        facets: 0.0,
                        seed: (i * 7 + j) as f32,
                    },
                    0.08,
                );
            }
        }
        w
    };
    for share in [4usize, 100usize] {
        let mut w_opt = build();
        let mut w_ref = build();
        w_opt.melted = 0.005;
        w_ref.melted = 0.005;
        let got = w_opt.melt(share);
        let exp = melt_b0(&mut w_ref, share);
        assert_eq!(got.len(), exp.len());
        assert!(!got.is_empty());
        for (a, b) in got.iter().zip(&exp) {
            assert_eq!(a.0.x.to_bits(), b.0.x.to_bits());
            assert_eq!(a.0.y.to_bits(), b.0.y.to_bits());
            assert_eq!(a.0.z.to_bits(), b.0.z.to_bits());
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }
        for (ba, bb) in w_opt.bricks.iter().zip(&w_ref.bricks) {
            assert_eq!(ba.phi, bb.phi);
            assert_eq!(ba.dirty, bb.dirty);
            assert_eq!(ba.melted.to_bits(), bb.melted.to_bits());
        }
    }
}

#[test]
#[ignore]
fn bench_w12b_snow_core() {
    use std::hint::black_box;

    // --- 1. stir_mask: B0 vs ST5 (final champion) ---
    {
        const W: usize = TILE + 2;
        #[inline(never)]
        fn run_b0(sf: &[f32], q: usize, n: usize, steep: f32, lone: f32) -> u32 {
            stir_mask_b0::<W>(sf, q, n, steep, lone)
        }
        #[inline(never)]
        fn run_opt(sf: &[f32], q: usize, n: usize, steep: f32, lone: f32) -> u32 {
            stir_mask::<W>(sf, q, n, steep, lone)
        }

        let mut sf_flat = [0.4f32; W * W];
        for j in 0..W {
            for i in 0..W {
                sf_flat[j * W + i] = 0.4 + 0.0005 * (i as f32) + 0.0003 * (j as f32);
            }
        }
        let mut sf_steep = sf_flat;
        for j in 1..=TILE {
            for i in 1..=TILE {
                if ((i * 7 + j * 13) % 11) == 0 {
                    sf_steep[j * W + i] += 0.06;
                }
            }
        }
        let steep = 0.02 * 0.72 * 0.98;
        let lone = 0.02 * 0.22;

        let iters = 20_000usize;
        let bench_fn = |f: fn(&[f32], usize, usize, f32, f32) -> u32| -> (f64, f64, u64) {
            let mut acc = 0u64;
            for _ in 0..500 {
                for r in 1..=TILE {
                    acc ^= f(black_box(&sf_flat), r * W + 1, 32, steep, lone) as u64;
                }
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                for r in 1..=TILE {
                    acc = acc.wrapping_add(f(black_box(&sf_flat), r * W + 1, 32, steep, lone) as u64);
                }
            }
            let dt_flat = t0.elapsed().as_nanos() as f64 / (iters * TILE) as f64;
            let t0 = Instant::now();
            for _ in 0..iters {
                for r in 1..=TILE {
                    acc = acc.wrapping_add(f(black_box(&sf_steep), r * W + 1, 32, steep, lone) as u64);
                }
            }
            let dt_steep = t0.elapsed().as_nanos() as f64 / (iters * TILE) as f64;
            black_box(acc);
            (dt_flat, dt_steep, acc)
        };
        let (f0, s0, a0) = bench_fn(run_b0);
        let (f1, s1, a1) = bench_fn(run_opt);
        assert_eq!(a0, a1);
        println!(
            "[FINAL stir_mask] flat: B0={f0:.2} ns -> ST5={f1:.2} ns ({:.2}x) | steep: B0={s0:.2} ns -> ST5={s1:.2} ns ({:.2}x)",
            f0 / f1,
            s0 / s1
        );
    }

    // --- 2. World::detach: B0 vs SN2 (bit-packed + cached vn3 + cached set_far) ---
    {
        let mut w = World::new();
        for j in 0..4 {
            w.add(
                &Blob {
                    c: v3(-0.45, 0.1 + j as f32 * 0.18, 0.0),
                    r: v3(0.18, 0.16, 0.18),
                    q: [0.0, 0.0, 0.0, 1.0],
                    rough: 0.25,
                    facets: 0.0,
                    seed: j as f32,
                },
                0.06,
            );
        }
        for i in 0..3 {
            w.add(
                &Blob {
                    c: v3(0.20 + i as f32 * 0.16, 1.15, 0.0),
                    r: v3(0.15, 0.14, 0.15),
                    q: [0.0, 0.0, 0.0, 1.0],
                    rough: 0.25,
                    facets: 0.0,
                    seed: (i + 30) as f32,
                },
                0.05,
            );
        }
        let saved_phi: Vec<Vec<f32>> = w.bricks.iter().map(|b| b.phi.clone()).collect();
        let ground = |_: f32, _: f32| 0.0f32;
        let restore = |w: &mut World| {
            for (b, s) in w.bricks.iter_mut().zip(&saved_phi) {
                b.phi.copy_from_slice(s);
                b.dirty = false;
            }
        };

        // Warmup
        restore(&mut w);
        let chunks = w.detach(v3(0.0, 0.7, 0.0), 1.9, ground).len();

        let iters = 40usize;
        let mut t_b0_128 = 0.0f64;
        let mut t_sn_128 = 0.0f64;
        for _ in 0..iters {
            restore(&mut w);
            let t0 = Instant::now();
            black_box(detach_b0(&mut w, black_box(v3(0.0, 0.7, 0.0)), black_box(1.9), ground));
            t_b0_128 += t0.elapsed().as_secs_f64() * 1e6;
        }
        for _ in 0..iters {
            restore(&mut w);
            let t0 = Instant::now();
            black_box(w.detach(black_box(v3(0.0, 0.7, 0.0)), black_box(1.9), ground));
            t_sn_128 += t0.elapsed().as_secs_f64() * 1e6;
        }
        let mut t_b0_61 = 0.0f64;
        let mut t_sn_61 = 0.0f64;
        for _ in 0..iters {
            restore(&mut w);
            let t0 = Instant::now();
            black_box(detach_b0(&mut w, black_box(v3(0.35, 1.15, 0.0)), black_box(0.9), ground));
            t_b0_61 += t0.elapsed().as_secs_f64() * 1e6;
        }
        for _ in 0..iters {
            restore(&mut w);
            let t0 = Instant::now();
            black_box(w.detach(black_box(v3(0.35, 1.15, 0.0)), black_box(0.9), ground));
            t_sn_61 += t0.elapsed().as_secs_f64() * 1e6;
        }
        println!(
            "[FINAL World::detach] bricks={} chunks={chunks} | n128: B0={:.2} us -> SN2={:.2} us ({:.2}x) | n61: B0={:.2} us -> SN2={:.2} us ({:.2}x)",
            w.bricks.len(),
            t_b0_128 / iters as f64,
            t_sn_128 / iters as f64,
            t_b0_128 / t_sn_128,
            t_b0_61 / iters as f64,
            t_sn_61 / iters as f64,
            t_b0_61 / t_sn_61,
        );
    }

    // --- 3. World::melt: B0 vs SN1+ (6-neighbor halo + row-SIMD + cached vn3) ---
    {
        let mut w = World::new();
        for i in 0..8 {
            for j in 0..4 {
                w.add(
                    &Blob {
                        c: v3(i as f32 * 0.24, 0.1 + j as f32 * 0.20, 0.0),
                        r: v3(0.19, 0.16, 0.18),
                        q: [0.0, 0.0, 0.0, 1.0],
                        rough: 0.28,
                        facets: 0.0,
                        seed: (i * 7 + j) as f32,
                    },
                    0.08,
                );
            }
        }
        let n_bricks = w.bricks.len();
        let saved_phi: Vec<Vec<f32>> = w.bricks.iter().map(|b| b.phi.clone()).collect();
        let reset = |w: &mut World| {
            for (b, s) in w.bricks.iter_mut().zip(&saved_phi) {
                b.phi.copy_from_slice(s);
                b.melted = 0.0;
                b.dirty = false;
            }
            w.melted = 0.005;
            w.set_cursor(0);
        };
        let iters = 60usize;
        for &share in &[4usize, 16, n_bricks] {
            let mut dt_b0 = 0.0f64;
            for _ in 0..iters {
                reset(&mut w);
                let t0 = Instant::now();
                black_box(melt_b0(&mut w, black_box(share)));
                dt_b0 += t0.elapsed().as_secs_f64() * 1e6;
            }
            let mut dt_sn = 0.0f64;
            for _ in 0..iters {
                reset(&mut w);
                let t0 = Instant::now();
                black_box(w.melt(black_box(share)));
                dt_sn += t0.elapsed().as_secs_f64() * 1e6;
            }
            println!(
                "[FINAL World::melt share={share}] B0={:.2} us -> SN1+={:.2} us ({:.2}x)",
                dt_b0 / iters as f64,
                dt_sn / iters as f64,
                dt_b0 / dt_sn,
            );
        }
    }
}
