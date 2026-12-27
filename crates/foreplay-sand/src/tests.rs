use crate::{field::*, mpm::*, util::*, volume::*, water::*, *};
use std::time::Instant;
fn fresh() -> Box<Shore> {
    let mut s = Box::new(Shore::new());
    s.reset();
    s
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}, off by {}", a - b);
}
fn still(s: &mut Shore) {
    for w in s.sea.swell.iter_mut() {
        w.amp = 0.0;
    }
}
#[test]
fn ground_operators_conserve_mass() {
    let mut s = fresh();
    let m0 = s.f.mass();
    for i in 0..60 {
        let a = i as f32 * 0.31;
        s.f.stamp_foot(a * 0.4 - 3.0, a.dsin() * 2.0, a, 0.26, 1.0, 80.0, i);
        s.f.plough(
            a * 0.3,
            3.0,
            a * 0.3 + 0.1,
            3.05,
            0.12,
            s.f.surf(a * 0.3, 3.0) - 0.05,
            0.5,
            0.0,
        );
        s.f.apply_contact(&foreplay_ground::GroundContact {
            flat: 0.4,
            ..foreplay_ground::GroundContact::paw([a - 5.0, 6.0], 0.0, 0.2, 0.7 * 80.0)
        });
        let kg = s.f.carve(a - 8.0, 0.4, 1.0, 0.1, 0.1, 0.1, 0.0, 0.5);
        s.f.deposit(a - 8.0, 2.0, kg, 0.05, 0.05, 0.0, 0.5, 0.8, 0.5);
    }
    for _ in 0..200 {
        s.f.relax(400);
    }
    close(s.f.mass() + s.f.lost, m0, 0.5);
}
#[test]
fn apply_contact_supports_foot_paw_tyre_and_ignores_empty() {
    let mut s = fresh();
    let dry = foreplay_ground::GroundContact::paw([0.0, 6.0], 0.0, 0.2, 0.0);
    let tiny = foreplay_ground::GroundContact::foot([0.0, 6.0], 0.0, [0.0, 0.05], 80.0);
    assert_eq!(s.f.apply_contact(&dry), 0.0);
    assert_eq!(s.f.apply_contact(&tiny), 0.0);

    let tyre = foreplay_ground::GroundContact {
        flat: 0.0,
        ..foreplay_ground::GroundContact::tyre(
            [0.0, 6.0],
            std::f32::consts::FRAC_PI_2,
            [0.30, 0.06],
            80.0,
        )
    };
    let before_along = s.f.surf(0.0, 6.22);
    let before_across = s.f.surf(0.22, 6.0);
    assert!(s.f.apply_contact(&tyre) > 0.0);
    assert!(s.f.surf(0.0, 6.22) < before_along, "rotated tyre compresses long axis (+z)");
    assert_eq!(s.f.surf(0.22, 6.0), before_across, "narrow axis (+x) stays untouched");

    let foot = foreplay_ground::GroundContact::foot([3.0, 6.0], 0.0, [0.14, 0.06], 80.0);
    assert!(s.f.apply_contact(&foot) > 0.0);
    let paw = foreplay_ground::GroundContact::paw([-3.0, 6.0], 0.0, 0.12, 60.0);
    assert!(s.f.apply_contact(&paw) > 0.0);
}
/// Steepest slope left after a pile of the given moisture has settled.
fn pile(sat: f32) -> f32 {
    let mut s = fresh();
    // hold every height at the same moisture
    s.f.lut.fill(sat);
    s.f.damp.table.fill(-1.0);
    for v in s.f.ground.iter_mut() {
        *v = 0.0;
    }
    s.f.deposit(0.0, 6.0, 90.0, 0.10, 0.10, 0.0, sat, 1.0, 0.0);
    for _ in 0..6000 {
        if s.f.relax(4096) == 0 {
            break;
        }
    }
    let row = ((6.0 + HALF) / CELL) as usize * N + N / 2;
    let (h, mut w) = (s.f.h[row] - BASE, 0);
    while s.f.h[row + w] - BASE > h * 0.15 {
        w += 1;
    }
    (h * 0.85 / (w as f32 * CELL)).atan().to_degrees()
}
#[test]
fn moisture_sets_the_slope() {
    let (dry, damp, full) = (pile(0.0), pile(0.4), pile(1.0));
    println!("pile: dry {dry:.1} deg, damp {damp:.1}, drowned {full:.1}");
    assert!((26.0..36.0).contains(&dry) && damp > 42.0 && full < 26.0);
}
/// How tall a vertical damp cut stands.
#[test]
fn damp_cut_stands_dry_cut_runs() {
    for (sat, table, lo, hi) in [(0.03f32, -3.0, 0.0, 0.17), (0.4, BASE - 0.5, 0.27, 0.31)] {
        let mut s = fresh();
        s.f.damp.table.fill(table);
        s.f.damp.skin.fill(0.0);
        for v in s.f.ground.iter_mut() {
            *v = 0.0;
        }
        s.f.loose.fill(0.0);
        s.f.carve_quad(0.0, 6.0, 0.0, 0.5, 0.5, BASE - 0.30, 0.0);
        for _ in 0..1500 {
            if s.f.relax(4096) == 0 {
                break;
            }
        }
        // drop over 8 cm at the old edge
        let d = s.f.surf(0.54, 6.0) - s.f.surf(0.46, 6.0);
        println!("cut at S {sat}: {:.0} cm face left", d * 100.0);
        assert!(d >= lo && d <= hi);
    }
}
#[test]
fn footprints_follow_the_sand() {
    let s = fresh();
    for (n, x, z) in [
        ("dry back beach", 0.0f32, 9.0f32),
        ("damp face", 0.0, 1.0),
        ("soaked edge", 0.0, -3.2),
    ] {
        let mut f = Shore::new();
        f.reset();
        let r = f.f.stamp_foot(x, z, 0.0, 0.26, 1.0, 80.0, 1);
        println!("{n}: S {:.2}, sink {:.0} mm", r.wet, r.sink * 1000.0);
        let (lo, hi) = if z > 5.0 {
            (0.030, 0.05)
        } else {
            (0.005, 0.03)
        };
        assert!(r.sink > lo && r.sink < hi);
    }
    drop(s);
}
#[test]
fn halo_pales_then_returns() {
    let mut s = fresh();
    still(&mut s);
    let (x, z) = (1.0, -3.3);
    let k = (((z + HALF) / CELL) as usize) * N + ((x + 0.11 + HALF) / CELL) as usize;
    let a = s.f.sat(k);
    s.f.load_foot(x, z, 0.0, 0.26, 1.0);
    let b = s.f.sat(k);
    let mut t = 0.0;
    while s.f.sat(k) < 0.95 * a && t < 30.0 {
        s.f.soak(1.0 / 60.0, 0, 1);
        t += 1.0 / 60.0;
    }
    println!("halo: S {a:.2} -> {b:.2}, back after {t:.1} s");
    assert!(a > 0.9 && b < 0.6 && t > 1.5 && t < 12.0);
}
#[test]
fn sea_at_rest_stays_at_rest() {
    let mut s = fresh();
    still(&mut s);
    let v0 = s.sea.volume();
    for _ in 0..2000 {
        s.sea.substep(0.0095);
    }
    let m = s
        .sea
        .u
        .iter()
        .chain(s.sea.v.iter())
        .fold(0.0f32, |a, b| a.max(b.abs()));
    println!(
        "still sea: fastest {:.2e} m/s, volume {:.4} -> {:.4} m3",
        m,
        v0,
        s.sea.volume()
    );
    assert!(m < 2e-3);
    close(s.sea.volume(), v0, v0 * 2e-4);
}
#[test]
fn sea_cost() {
    let mut s = fresh();
    s.sea_step(0.1);
    let t = Instant::now();
    for _ in 0..200 {
        s.sea.substep(0.008);
    }
    let a = t.elapsed().as_secs_f64() * 5.0;
    let t = Instant::now();
    for _ in 0..200 {
        s.sea.frame(0.016, &mut s.f.damp);
    }
    let b = t.elapsed().as_secs_f64() * 5.0;
    let t = Instant::now();
    for _ in 0..200 {
        s.sea.export(&s.f.damp);
    }
    println!(
        "substep {a:.2} ms, frame {b:.2} ms, export {:.2} ms",
        t.elapsed().as_secs_f64() * 5.0
    );
}
#[test]
fn waves_run_up_the_beach() {
    let mut s = fresh();
    for _ in 0..60 * 20 {
        s.sea_step(1.0 / 60.0);
    }
    let (mut lo, mut hi, mut vm, mut dm) = (9.0f32, -9.0f32, 0.0f32, 0.0f32);
    let mut c = 0;
    let mut last = s.sea.runup;
    let mut up = false;
    let t0 = Instant::now();
    for _ in 0..60 * 60 {
        s.sea_step(1.0 / 60.0);
        let r = s.sea.runup;
        lo = lo.min(r);
        hi = hi.max(r);
        if r > last + 0.01 {
            if !up {
                c += 1;
            }
            up = true;
        } else if r < last - 0.01 {
            up = false;
        }
        last = r;
        let k = Water::cell(0.0, -3.4);
        vm = vm.max(s.sea.v[k]);
        dm = dm.max(s.sea.h[k]);
        assert!(s.sea.h.iter().all(|h| h.is_finite() && *h < 5.0));
    }
    println!(
        "swash between z {lo:.1} and {hi:.1} (up {:.2} m), {c} uprushes a minute, front {vm:.2} m/s, {:.0} mm deep; {:.2} ms a frame; clamped {:.4} m3",
        profile(hi),
        dm * 1000.0,
        t0.elapsed().as_secs_f64() * 1000.0 / 3600.0,
        s.sea.lost
    );
    assert!(hi > -1.0 && hi < 5.0 && lo < -3.0 && vm > 0.8 && vm < 4.0);
}
#[test]
fn waves_erase_prints_and_keep_the_books() {
    let mut s = fresh();
    for _ in 0..60 * 10 {
        s.sea_step(1.0 / 60.0);
    }
    let m0 = s.total();
    let (x, z) = (0.0, -2.4);
    s.f.stamp_foot(x, z, 0.3, 0.26, 1.0, 80.0, 3);
    let print = |s: &Shore| {
        let mut m = 0.0f32;
        for j in 0..20 {
            for i in 0..20 {
                let k = (((z - 0.2 + HALF) / CELL) as usize + j) * N
                    + ((x - 0.2 + HALF) / CELL) as usize
                    + i;
                m = m.max((s.f.h[k] - BASE).abs());
            }
        }
        m
    };
    let d0 = print(&s);
    let mut half = 0.0;
    for i in 0..60 * 40 {
        s.step(1.0 / 60.0, 4);
        if half == 0.0 && print(&s) < d0 * 0.3 {
            half = i as f32 / 60.0;
        }
    }
    println!(
        "print {:.1} mm deep, mostly gone after {half:.0} s, {:.1} mm left at 40 s; ledger off {:.4} kg",
        d0 * 1000.0,
        print(&s) * 1000.0,
        s.total() - m0
    );
    assert!(print(&s) < d0 * 0.35 && half >= 0.4);
    close(s.total(), m0, 0.6);
}
#[test]
fn a_hole_fills_to_the_table() {
    let mut s = fresh();
    still(&mut s);
    let (x, z) = (0.0, -2.2);
    let y = s.f.surf(x, z);
    s.f.carve(x, y - 0.12, z, 0.24, 0.30, 0.24, 0.0, 0.1);
    let mut t = 0.0;
    for i in 0..60 * 60 {
        s.step(1.0 / 60.0, 4);
        if t == 0.0 && s.sea.h[Water::cell(x, z)] > 0.025 {
            t = i as f32 / 60.0;
        }
    }
    sea_check(&s, x, z, y, t);
}
fn sea_check(s: &Shore, x: f32, z: f32, y: f32, t: f32) {
    let k = Water::cell(x, z);
    let (zt, tb) = (s.sea.bed[k] + s.sea.h[k], s.f.damp.table[k]);
    println!(
        "hole: ground was {y:.2}, bottom {:.2}, water at {zt:.3}, table {tb:.3}, 25 mm after {t:.0} s",
        s.sea.bed[k]
    );
    assert!(t > 0.0 && s.sea.h[k] > 0.02 && zt < y && (zt - tb).abs() < 0.05);
}
#[test]
fn a_castle_falls_to_the_tide_and_keeps_the_books() {
    let mut s = fresh();
    for _ in 0..60 * 8 {
        s.sea_step(1.0 / 60.0);
    }
    let (x, z) = (0.0, -1.6);
    s.solid = Solid {
        kind: 0,
        c: v3(x, s.f.surf(x, z) - 0.02, z),
        yaw: 0.0,
        a: 0.125,
        b: 0.095,
        h: 0.22,
        detail: 8.0,
        rough: 0.002,
        seed: 1.0,
    };
    let b = s.solid;
    let used = s.w.add_solid(&b, 0.01, 0.4);
    s.obst_dirty = true;
    let m0 = s.total();
    let (mut t_half, mut fell) = (0.0, 0.0);
    let mut ms = 0.0f64;
    let mut n = 0;
    for i in 0..60 * 90 {
        let q = Instant::now();
        s.step(1.0 / 60.0, 4);
        ms = ms.max(q.elapsed().as_secs_f64() * 1000.0);
        fell += s.fell;
        s.fell = 0.0;
        n = i;
        if i % 300 == 0 {
            println!(
                "  {:.0} s: {:.1} kg stands, {:.1} fell",
                i as f32 / 60.0,
                s.built(),
                fell
            );
        }
        if s.built() < used * 0.5 {
            t_half = i as f32 / 60.0;
            break;
        }
    }
    println!(
        "tower {used:.1} kg: half gone after {t_half:.0} s (frame {n}), {fell:.1} kg fell in lumps, worst frame {ms:.1} ms; ledger off {:.4} kg",
        s.total() - m0
    );
    assert!(t_half > 4.0 && t_half < 80.0);
    close(s.total(), m0, 0.6);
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
/// Let a cube of sand go on flat ground; returns final height over width, and energy at the end.
fn column(sat: f32, dt_scale: f32) -> (f32, f32) {
    let mut b = bubble();
    let dx = 0.03;
    b.wake(v3(0.0, 0.3, 0.0), dx);
    b.sample_ground(|_, _| (0.0, v3(0.0, 1.0, 0.0)));
    let s = dx * 0.5;
    for k in 0..16 {
        for j in 0..18 {
            for i in 0..16 {
                b.add(
                    v3(
                        (i as f32 - 7.5) * s,
                        (j as f32 + 0.5) * s,
                        (k as f32 - 7.5) * s,
                    ),
                    v3(0.0, 0.0, 0.0),
                    1600.0 * s * s * s,
                    1600.0,
                    sat,
                );
            }
        }
    }
    let dt = b.dt_max() * dt_scale;
    for _ in 0..(1.6 / dt) as usize {
        b.step(dt, &[], |_| 1.0, |_| v3(0.0, 1.0, 0.0), false);
    }
    let mut y: Vec<f32> = b.p.iter().map(|p| p.x.y).collect();
    y.sort_by(|a, b| a.total_cmp(b));
    let r =
        (b.p.iter()
            .map(|p| p.x.x * p.x.x + p.x.z * p.x.z)
            .sum::<f32>()
            / b.p.len() as f32)
            .sqrt();
    (y[y.len() * 95 / 100] / (2.0 * r), b.energy() / b.mass())
}
#[test]
fn mpm_columns_stand_or_run() {
    let (a, b, c) = (column(0.0, 1.0), column(0.4, 1.0), column(1.0, 1.0));
    println!(
        "column height/width after 1.6 s: dry {:.2}, damp {:.2}, drowned {:.2} (start 1.4); energy {:.1e} {:.1e} {:.1e}",
        a.0, b.0, c.0, a.1, b.1, c.1
    );
    assert!(b.0 > a.0 * 1.6 && c.0 < a.0 && a.0 < 0.75);
}
#[test]
fn mpm_is_stable_at_the_shipping_step() {
    for k in [1.0, 1.15] {
        for sat in [0.0, 0.4, 1.0] {
            let (h, e) = column(sat, k);
            assert!(h.is_finite() && e < 0.05, "scale {k} S {sat}: {h} {e}");
        }
    }
}
#[test]
fn digging_keeps_the_books_and_the_frame() {
    let mut s = fresh();
    let m0 = s.total();
    let (x, z) = (0.5, 0.5);
    let mut worst = 0.0f64;
    let mut sum = 0.0;
    for i in 0..600 {
        if i % 50 == 0 && i < 400 {
            let y = s.f.surf(x, z);
            let bb = s.snapshot(x, z, 0.2);
            let kg = s.f.carve(x, y - 0.02, z, 0.12, 0.10, 0.12, 0.0, 0.6);
            s.b[0].wake(v3(x, y, z), 0.028);
            let left = s.wake_diff(0, bb, kg, v3(1.0, 2.0, 0.3), 0.2);
            s.settle(x, z, left, 0.1, 0.5);
        }
        let q = Instant::now();
        s.step(1.0 / 60.0, 5);
        let d = q.elapsed().as_secs_f64() * 1000.0;
        worst = worst.max(d);
        sum += d;
    }
    println!(
        "whole step {:.2} ms average, {worst:.2} worst; ledger off {:.4} kg",
        sum / 600.0,
        s.total() - m0
    );
    close(s.total(), m0, 0.6);
}
#[test]
fn unsupported_sand_falls() {
    let mut w = World::new(VOX);
    // a slab on one narrow post: only what is within reach of the post stays
    let post = Solid {
        kind: 1,
        c: v3(0.0, -0.02, 0.0),
        yaw: 0.0,
        a: 0.04,
        b: 0.04,
        h: 0.2,
        detail: 0.0,
        rough: 0.0,
        seed: 0.0,
    };
    let top = Solid {
        c: v3(0.0, 0.16, 0.0),
        a: 0.24,
        b: 0.05,
        h: 0.08,
        ..post
    };
    w.add_solid(&post, 0.005, 0.4);
    w.add_solid(&top, 0.005, 0.4);
    let v0 = w.volume();
    let c = w.detach(v3(0.0, 0.2, 0.0), 0.5, 8, false, |_, _| 0.0);
    println!(
        "{} clods fell, {:.0}% of the slab post left",
        c.len(),
        w.volume() / v0 * 100.0
    );
    assert!(c.len() > 3 && w.volume() < v0 * 0.75 && w.sample(v3(0.0, 0.2, 0.0)) < 0.0);
}

/// Slurry let fall from a hand held above one spot: it has to climb into a spire, not a heap.
#[test]
fn drips_climb() {
    let mut s = fresh();
    let m0 = s.total();
    let (x, z) = (0.3, 2.0);
    let y0 = s.f.surf(x, z);
    let (mut kg, mut ms) = (0.0, 0.0f64);
    let mut n = 0;
    while kg < 0.7 {
        let m = 0.0018 + 0.0022 * s.d.rng.f();
        let (a, b) = (s.d.rng.s() * 0.007, s.d.rng.s() * 0.007);
        let t = Instant::now();
        s.splat(x + a, y0 + 0.40, z + b, m);
        ms += t.elapsed().as_secs_f64() * 1000.0;
        kg += m;
        n += 1;
    }
    let (mut top, mut wide) = (0.0f32, 0.0f32);
    s.dw.columns(|a, b, y| {
        top = top.max(y - y0);
        wide = wide.max(((a - x).powi(2) + (b - z).powi(2)).sqrt());
    });
    let t = Instant::now();
    let mut k = 0;
    while s.dw.next_mesh() >= 0 {
        k += 1;
    }
    println!(
        "spire: {n} splats, {kg:.2} kg, {:.0} mm tall, {:.0} mm across the foot; {:.2} ms a splat, {:.2} ms a brick to mesh ({k}); set {:.2} kg, ledger off {:.4}",
        top * 1000.0,
        wide * 2000.0,
        ms / n as f64,
        t.elapsed().as_secs_f64() * 1000.0 / k as f64,
        s.built(),
        s.total() - m0 - kg as f64
    );
    assert!(top > wide * 1.2 && top > 0.10);
    close(s.total(), m0 + kg as f64, 0.01);
}

/// The snow's big rolled ball works on the beach too: on damp sand it grows, is set down as built
/// sand, and a second goes on top, with the books kept.
#[cfg(feature = "play")]
#[test]
fn a_sand_ball_rolls_grows_and_stacks() {
    use foreplay_lattice::kit::Roller;
    let mut s = fresh();
    still(&mut s);
    // the dampest sand that packs best, above the water
    let mut best = (-1.0f32, 0.0f32, 0.0f32);
    for i in 0..40 {
        for j in 0..40 {
            let (x, z) = (-6.0 + i as f32 * 0.3, -6.0 + j as f32 * 0.3);
            use foreplay_lattice::ground::Ground;
            let p =
                s.packs(x, z) - 3.0 * s.water_depth(x, z) - 0.5 * (0.15 - s.f.depth(x, z)).max(0.0);
            if p > best.0 {
                best = (p, x, z);
            }
        }
    }
    let (_, x, z) = best;
    println!(
        "rolling at {x} {z}: wetness {:.2} depth {:.2}",
        s.f.wetness(x, z),
        s.f.depth(x, z)
    );
    let m0 = s.ledger().total;
    let built0 = s.built();
    let mut r = Roller::new(1800.0);
    r.start(&mut *s, x, z, 0.08);
    let kg0 = r.kg;
    for _ in 0..90 {
        r.roll(&mut *s, 0.0, 0.02, 1.0 / 60.0);
    }
    println!("ball {:.3} m {:.2} kg, started {:.2} kg", r.r, r.kg, kg0);
    assert!(
        r.kg > kg0 * 1.3,
        "it grows on damp sand: {} -> {}",
        kg0,
        r.kg
    );
    let top_kg = r.set(&mut *s, 0.02);
    assert!(
        top_kg > 0.0 && s.built() > built0,
        "set down, it is built sand"
    );
    let base = r.p;
    let mut r2 = Roller::new(1800.0);
    r2.start(&mut *s, x, z - 0.8, 0.07);
    for _ in 0..30 {
        r2.roll(&mut *s, 0.0, -0.02, 1.0 / 60.0);
    }
    let top = bevy_math::Vec3::new(base.x, base.y + r.r.max(0.05), base.z);
    r2.stack(&mut *s, top, 0.02);
    let drift = s.ledger().total - m0;
    println!("books drift {drift:.4} kg");
    assert!(drift.abs() < 0.05, "{drift}");
}

#[cfg(feature = "play")]
#[test]
fn the_shared_shovel_digs_heaves_and_lays_sand() {
    use bevy_math::Vec3;
    use foreplay_lattice::ground::Ground;
    use foreplay_lattice::kit::Shovel;
    let mut s = fresh();
    still(&mut s);
    // the deepest damp sand above the water
    let mut best = (-1.0f32, 0.0f32, 0.0f32);
    for i in 0..40 {
        for j in 0..40 {
            let (x, z) = (-6.0 + i as f32 * 0.3, -6.0 + j as f32 * 0.3);
            let p = s.packs(x, z) - 3.0 * s.water_depth(x, z) + s.f.depth(x, z).min(0.4);
            if p > best.0 {
                best = (p, x, z);
            }
        }
    }
    let (_, x, z) = best;
    let m0 = s.ledger().total;
    let mut sh = Shovel::new(&mut *s, crate::field::RHO_LOOSE);
    sh.out = true;
    let f = Vec3::Z;
    let at = Vec3::new(x, s.surf(x, z), z);
    let eye = at - f * 1.05 + Vec3::Y * 1.6;
    let mut sounds = vec![];
    let dt = 1.0 / 60.0;
    let mut frame = |s: &mut Shore, sh: &mut Shovel, fire: bool, lay: bool, to: Vec3| {
        sh.work(
            s,
            dt,
            fire,
            lay,
            eye,
            f,
            |_| Some((to, false)),
            f,
            Vec3::ZERO,
            &mut sounds,
        );
    };
    // cut a load
    frame(&mut s, &mut sh, true, false, at);
    for _ in 0..50 {
        frame(&mut s, &mut sh, false, false, at);
    }
    let got = sh.kg;
    println!("cut {got:.2} kg at {x} {z}, depth {:.2}", s.f.depth(x, z));
    assert!(got > 1.0, "a spade of sand is kilograms: {got}");
    // lay it down as a block a step ahead
    let built0 = s.built();
    let to = Vec3::new(x + 0.6, s.surf(x + 0.6, z + 0.4), z + 0.4);
    frame(&mut s, &mut sh, false, true, to);
    for _ in 0..40 {
        frame(&mut s, &mut sh, false, false, to);
    }
    assert!(sh.kg == 0.0 && s.built() > built0, "laid as built sand");
    // cut again and throw it
    frame(&mut s, &mut sh, true, false, at);
    for _ in 0..50 {
        frame(&mut s, &mut sh, false, false, at);
    }
    let again = sh.kg;
    assert!(again > 0.4, "{again}");
    frame(&mut s, &mut sh, true, false, at);
    for _ in 0..30 {
        frame(&mut s, &mut sh, false, false, at);
        s.step(dt, 4);
    }
    assert!(sh.kg == 0.0, "heaved");
    for _ in 0..240 {
        s.step(dt, 4);
    }
    let drift = s.ledger().total - m0;
    println!("books drift {drift:.4} kg");
    assert!(drift.abs() < 0.05, "{drift}");
}

#[cfg(feature = "play")]
#[test]
fn the_shared_igloo_rises_as_a_sand_fort() {
    use bevy_math::Vec3;
    use foreplay_lattice::kit::Igloo;
    let mut s = fresh();
    still(&mut s);
    let (x, z) = (-6.0, 1.5);
    let m0 = s.ledger().total;
    let mut g = Igloo::new(&mut *s, x, z, 0.0);
    let drift = s.ledger().total - m0;
    println!(
        "{} blocks, floor cleared, books drift {drift:.4} kg",
        g.blocks.len()
    );
    assert!(g.blocks.len() > 30, "a full dome is planned");
    // grams of rounding on all that is moved: the same bound as the sand tour
    assert!(
        drift.abs() < 0.12,
        "the floor is heaped round, not lost: {drift}"
    );
    let (eye, f) = (Vec3::new(x, g.c.y + 1.6, z - 3.0), Vec3::Z);
    let mut frames = 0;
    while !g.done() && frames < 20000 {
        g.carry(1.0 / 60.0, frames % 2 == 0, eye, f);
        frames += 1;
    }
    assert!(g.done(), "every block seated in {frames} frames");
    assert!(!g.seated_mesh().i.is_empty());
}

/// Every edge of a clod's mesh belongs to two triangles: no holes to look into.
#[test]
fn clods_are_closed() {
    let mut s = Shore::new();
    for seed in 0..12 {
        let wide = |i: u32| 0.74 + 0.46 * ((seed * 5 + i * 7) % 12) as f32 / 11.0;
        for (n, rough) in [(15, 0.30), (15, 0.48), (10, 0.48), (6, 0.48)] {
            let facets = if rough > 0.4 { 0.9 } else { 0.0 };
            s.lump_mesh(n, seed as f32 * 3.7 + 1.0, facets, rough, wide(0), wide(1), wide(2));
            let mut edges = std::collections::HashMap::new();
            for t in s.grid_mesh.i.chunks(3) {
                for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                }
            }
            assert!(!edges.is_empty());
            let open = edges.values().filter(|&&c| c % 2 == 1).count();
            assert_eq!(open, 0, "seed {seed}, {n} cells, rough {rough}");
        }
    }
}
