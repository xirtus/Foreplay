// SPDX-License-Identifier: MPL-2.0
use super::*;

fn heap(n: usize, cell: f32, tall: f32, wide: f32) -> Dunes {
    let mut d = Dunes::new(n, cell);
    let mid = n as f32 * cell * 0.5;
    for i in 0..n * n {
        let (x, z) = (((i % n) as f32 + 0.5) * cell - mid * 0.6, ((i / n) as f32 + 0.5) * cell - mid);
        d.sand[i] = tall * (-(x * x + z * z) / (wide * wide)).exp();
        if d.sand[i] < 0.01 {
            d.sand[i] = 0.0;
        }
    }
    d
}

/// Middle of the sand along X and Z, metres.
fn middle(d: &Dunes) -> [f32; 2] {
    let n = d.side();
    let (mut m, mut x, mut z) = (0.0f64, 0.0f64, 0.0f64);
    for (i, &s) in d.sand.iter().enumerate() {
        m += f64::from(s);
        x += f64::from(s) * (i % n) as f64;
        z += f64::from(s) * (i / n) as f64;
    }
    [(x / m) as f32 * d.cell(), (z / m) as f32 * d.cell()]
}

#[test]
fn no_sand_is_lost_whatever_the_wind() {
    let mut d = heap(64, 2.0, 7.0, 22.0);
    for r in d.rock.iter_mut().skip(64 * 20).take(200) {
        *r = 3.0;
    }
    let before = d.volume();
    for k in 0..90 {
        let w = Blow { toward: k as f32 * 0.7, speed: 0.3 + 0.01 * k as f32 };
        d.blow(w, d.longest_step(w) * 1.7);
    }
    let after = d.volume();
    assert!(((after - before) / before).abs() < 2e-5, "{before} {after}");
    assert!(d.sand.iter().all(|s| *s >= 0.0 && s.is_finite()));
}

#[test]
fn a_heap_becomes_a_crescent_that_walks_downwind() {
    let mut d = heap(128, 1.5, 7.0, 20.0);
    let w = Blow::default();
    let start = middle(&d);
    let dt = d.longest_step(w);
    for _ in 0..500 {
        d.blow(w, dt);
    }
    let end = middle(&d);
    assert!(end[0] > start[0] + 6.0, "{start:?} {end:?}");
    assert!((end[1] - start[1]).abs() < 0.6, "it keeps its line: {start:?} {end:?}");
    // the steep side is the lee side, at the slope sand stands at
    let n = d.side();
    let row = n / 2 * n;
    let (mut up, mut down) = (0.0f32, 0.0f32);
    for x in 0..n - 1 {
        let s = (d.sand[row + x + 1] - d.sand[row + x]) / d.cell();
        // a flank is longer than one cell: six metres of it
        up = up.max((d.sand[row + (x + 4) % n] - d.sand[row + x]) / (4.0 * d.cell()));
        down = down.max(-s);
    }
    assert!(down > 0.5 && down < 0.75, "slip face {down}");
    assert!(up < 0.42 && up > 0.08, "windward flank {up}");
    // the horns run ahead of the middle
    let front = |z: usize| (0..n).rev().find(|x| d.sand[z * n + x] > 0.25);
    let mid = front(n / 2).unwrap();
    let horn = (0..n).filter_map(front).max().unwrap();
    assert!(horn >= mid + 4, "horns {horn} middle {mid}");
}

#[test]
fn small_dunes_overtake_big_ones() {
    let run = |tall: f32, wide: f32| {
        let mut d = heap(256, 1.5, tall, wide);
        let w = Blow::default();
        let dt = d.longest_step(w);
        for _ in 0..60 {
            d.blow(w, dt);
        }
        let a = middle(&d)[0];
        for _ in 0..60 {
            d.blow(w, dt);
        }
        // the field closes on itself, so a fast dune comes back in on the near side
        (middle(&d)[0] - a).rem_euclid(d.side() as f32 * d.cell())
    };
    let (small, big) = (run(4.0, 14.0), run(8.0, 26.0));
    assert!(small > big * 1.3, "small {small} big {big}");
}

#[test]
fn an_obstacle_keeps_a_drift_behind_it() {
    let mut d = Dunes::new(128, 0.25);
    for z in 56..72 {
        for x in 40..52 {
            d.rock[z * 128 + x] = 1.8;
        }
    }
    d.sand.fill(0.12);
    let w = Blow { toward: 0.0, speed: 0.6 };
    for _ in 0..400 {
        d.blow(w, d.longest_step(w));
    }
    let mean = |x: std::ops::Range<usize>, z: std::ops::Range<usize>| {
        let c = x.len() * z.len();
        z.map(|z| x.clone().map(|x| d.sand[z * 128 + x]).sum::<f32>()).sum::<f32>() / c as f32
    };
    let (lee, open) = (mean(53..70, 58..70), mean(53..70, 4..20));
    assert!(lee > 2.0 * open, "lee {lee} open {open}");
}

#[test]
fn sand_never_stands_too_steep_for_long() {
    let mut d = heap(64, 1.0, 20.0, 9.0);
    d.slide(1500);
    assert!(d.steepest() < REPOSE * 1.05, "{}", d.steepest());
}

/// `cargo test --release -p foreplay-sand dunes::tests::speed -- --ignored --nocapture`
#[test]
#[ignore = "a stopwatch"]
fn speed() {
    for n in [512, 1024] {
        let mut d = heap(n, 1.0, 9.0, 60.0);
        let w = Blow::default();
        let dt = d.longest_step(w);
        let t = std::time::Instant::now();
        for _ in 0..20 {
            d.blow(w, dt);
        }
        println!("{n} x {n}: {:.1} ms a step", t.elapsed().as_secs_f64() * 50.0);
    }
}

#[test]
fn transposed_push_matches_row_major() {
    let n = 64;
    for toward in [0.0f32, 0.5, -0.5, 2.7, -2.7] {
        let mut a = heap(n, 1.5, 7.0, 18.0);
        let w = Blow { toward, speed: 0.45 };
        a.find_pockets(w);
        a.find_push_from(w, false);

        let mut b = a.clone();
        transpose_f32(n, &b.pocket, &mut b.scratch.t_pocket);
        b.find_push_from(w, true);
        transpose_c64(n, &b.scratch.t_push, &mut b.push);

        let mut max_diff = 0.0f32;
        for (pa, pb) in a.push.iter().zip(&b.push) {
            max_diff = max_diff.max((pa[0] - pb[0]).abs()).max((pa[1] - pb[1]).abs());
        }
        assert!(max_diff < 1e-5, "toward={toward}: max push diff {max_diff}");
    }
}

#[test]
fn slide_team_matches_serial_and_handles_pace() {
    for with_pace in [false, true] {
        let mut parallel = heap(64, 1.0, 20.0, 9.0);
        parallel.slid[100] = -0.5;
        parallel.slid[200] = 0.8;
        if with_pace {
            parallel.steady_round(20.0, 32.0, 10.0, 24.0, 0.1);
        }
        let mut serial = parallel.clone();
        fill_ground(&mut parallel.scratch.ground, &parallel.rock, &parallel.sand);
        fill_ground(&mut serial.scratch.ground, &serial.rock, &serial.sand);

        slide_team(
            parallel.n, parallel.cell, &parallel.rock, &mut parallel.sand,
            &mut parallel.scratch.ground, &mut parallel.slid, &parallel.pace,
            &mut parallel.scratch.change, 2, 6, Some(REPOSE * 1.12),
        );
        // Single-band reference matching the same iteration count via serial loop.
        let (near, far) = (REPOSE * serial.cell, REPOSE * serial.cell * std::f32::consts::SQRT_2);
        let n = serial.n;
        let has_pace = !serial.pace.is_empty();
        let mut ch = vec![0.0f32; n * n];
        for iter in 0..12 {
            if iter % 6 == 0 {
                serial.slid.iter_mut().filter(|s| **s > 0.0).for_each(|s| *s *= 0.97);
            }
            for z in 0..n {
                let (up, here, dn) = (if z == 0 { n - 1 } else { z - 1 } * n, z * n, if z + 1 == n { 0 } else { z + 1 } * n);
                if has_pace {
                    slide_row_with_pace(
                        n, near, far,
                        &serial.scratch.ground[up..up + n], &serial.scratch.ground[here..here + n], &serial.scratch.ground[dn..dn + n],
                        &serial.sand[up..up + n], &serial.sand[here..here + n], &serial.sand[dn..dn + n],
                        &serial.pace[up..up + n], &serial.pace[here..here + n], &serial.pace[dn..dn + n],
                        &mut ch[here..here + n],
                    );
                } else {
                    slide_row_no_pace(
                        n, near, far,
                        &serial.scratch.ground[up..up + n], &serial.scratch.ground[here..here + n], &serial.scratch.ground[dn..dn + n],
                        &serial.sand[up..up + n], &serial.sand[here..here + n], &serial.sand[dn..dn + n],
                        &mut ch[here..here + n],
                    );
                }
            }
            for (((s, g), r), (c, sl)) in serial.sand.iter_mut().zip(serial.scratch.ground.iter_mut()).zip(&serial.rock).zip(ch.iter().zip(&mut serial.slid)) {
                let ns = (*s + c).max(0.0);
                *s = ns;
                *g = r + ns;
                *sl = if *sl < 0.0 { (*sl + 4.0 * c.abs()).min(0.0) } else { *sl + c.abs() };
            }
            if iter % 6 == 5 && serial.steepest() < REPOSE * 1.12 {
                break;
            }
        }
        assert_eq!(parallel.sand, serial.sand, "with_pace={with_pace} sand mismatch");
        assert_eq!(parallel.slid, serial.slid, "with_pace={with_pace} slid mismatch");
    }
}

#[test]
fn a_sand_sea_has_no_flat_floor() {
    let sea = Sea { size: 1024.0, ..Default::default() };
    let d = sea.grow(0);
    let n = d.side();
    let (lo, hi) = (0..n * n).fold((f32::MAX, f32::MIN), |(a, b), i| (a.min(d.ground(i)), b.max(d.ground(i))));
    assert!(hi - lo > 70.0, "the great dune is {} m high", hi - lo);
    let bare = d.sand.iter().filter(|s| **s < 0.05).count();
    let flat = (0..1024).filter(|k| {
        let (x, z) = ((k % 32) as f32 * 32.0, (k / 32) as f32 * 32.0);
        (d.height(x + 8.0, z) - d.height(x - 8.0, z)).hypot(d.height(x, z + 8.0) - d.height(x, z - 8.0)) < 0.56
    });
    let flat = flat.count();
    assert!(bare * 100 < n * n, "{bare} bare cells of {}", n * n);
    assert!(flat < 1024 / 12, "{flat} of 1024 places are flat");
}

#[test]
fn feet_break_a_sharp_edge_and_the_sand_stays() {
    // a straight ridge, gentle on one side and steep on the other
    let mut d = Dunes::new(64, 1.0);
    for i in 0..64 * 64 {
        let x = (i % 64) as f32 - 32.0;
        d.sand[i] = 20.0 + if x < 0.0 { 0.25 * x } else { -0.62 * x }.max(-12.0);
    }
    let line: Vec<[f32; 2]> = (0..30).map(|k| [32.5, 17.0 + k as f32]).collect();
    let mut e = Edge::sharpen(&d, &line, [19.7, 19.2], 512, 0.05);
    let top = |e: &Edge| e.along(&line[10..20])[5];
    let [x, z] = top(&e);
    assert!(e.height(x, z) > d.smooth_height(x, z) + 0.05, "the edge is no sharper than the grid");
    let sum = |e: &Edge| e.dunes.sand.iter().map(|&s| f64::from(s)).sum::<f64>() * 0.0025;
    let (before, high) = (sum(&e), e.height(x + 0.1, z));
    e.tread(&[Tread { at: [x + 0.1, z], toward: [0.0, 1.0], deep: 0.12 }]);
    assert!(e.height(x + 0.1, z) < high - 0.04, "the foot left no mark");
    // what the foot packs down is the only sand that goes
    assert!((sum(&e) - before).abs() < 0.03, "{} m3 changed", sum(&e) - before);
}

#[test]
fn hills_wander_far_off_while_the_ground_at_your_feet_stays() {
    let mut d = Sea { size: 1024.0, ..Default::default() }.grow(0);
    let (x, z) = (300.0, 700.0);
    d.steady_round(x, z, 60.0, 120.0, 0.0);
    let (old, sand) = (d.clone(), d.volume());
    let w = Blow { toward: 0.3, speed: 0.6 };
    for _ in 0..80 {
        d.blow(w, d.longest_step(w));
    }
    let change = |from: f32, to: f32| {
        let v = (0..d.side() * d.side()).filter_map(|i| {
            let at = |k: usize| (k as f32 + 0.5) * d.cell();
            let r = (at(i % d.side()) - x).hypot(at(i / d.side()) - z);
            (from..to).contains(&r).then(|| (d.ground(i) - old.ground(i)).abs())
        });
        v.fold(0.0, f32::max)
    };
    assert!(change(0.0, 55.0) < 1e-3, "the ground moved {} m underfoot", change(0.0, 55.0));
    assert!(change(130.0, 400.0) > 4.0, "the hills moved only {} m", change(130.0, 400.0));
    assert!((d.volume() / sand - 1.0).abs() < 1e-4, "sand went from {sand} to {}", d.volume());
}

#[test]
fn packed_sand_carries_and_loose_sand_swallows_to_the_hips() {
    let rest = |loose: f32| Bed { loose, deep: 1.5 }.rest();
    assert!(rest(0.0) < 0.03, "{} m on packed sand", rest(0.0));
    assert!((0.08..0.35).contains(&rest(0.5)), "{} m half loose", rest(0.5));
    assert!((0.84..1.05).contains(&rest(1.0)), "{} m at the loosest", rest(1.0));
    let b = Bed { loose: 0.7, deep: 0.4 };
    for load in [100.0, 700.0, 3000.0] {
        assert!((b.bears(b.sinks(load, 0.025), 0.025) / load - 1.0).abs() < 1e-3);
    }
    // a foot out of the ankle-deep takes little, a leg out of the knee-deep takes both hands
    assert!(b.grips(0.1, 0.025) < 80.0 && b.grips(0.5, 0.025) > 200.0);
    // a thin loose bed ends on firm ground
    assert!(Bed { loose: 1.0, deep: 0.3 }.rest() < 0.34);
}

#[test]
fn the_windward_side_is_firm_and_the_lee_is_soft_in_places() {
    let d = Sea { size: 1024.0, ..Default::default() }.grow(0);
    let (mut lee, mut soft, mut wind, mut firm) = (0, 0, 0, 0);
    for k in 0..200 * 200 {
        let (x, z) = ((k % 200) as f32 * 5.12, (k / 200) as f32 * 5.12);
        let r = d.bed(x, z).rest();
        if d.sample(x, z, |i| d.pocket[i] - d.ground(i)) > 3.0 {
            lee += 1;
            soft += usize::from(r > 0.3);
        } else if d.sample(x, z, |i| (d.pocket[i] - d.ground(i)) + d.slid[i].max(0.0)) < 0.01 {
            wind += 1;
            firm += usize::from(r < 0.06);
        }
    }
    let (soft, firm) = (soft as f32 / lee as f32, firm as f32 / wind as f32);
    assert!(firm > 0.97, "only {firm} of the windward side carries");
    assert!((0.15..0.85).contains(&soft), "{soft} of the lee swallows a knee");
}

#[test]
fn who_walks_on_stays_up_and_who_stops_sinks() {
    let mut d = Dunes::new(64, 1.0);
    d.sand.fill(5.0);
    d.pocket.fill(9.0);
    d.slid.fill(1.0);
    // the loosest place there is
    let spot = (0..64 * 64).map(|k| [(k % 64) as f32, (k / 64) as f32]).max_by(|a, b| d.bed(a[0], a[1]).loose.total_cmp(&d.bed(b[0], b[1]).loose)).unwrap();
    let mut still = Wader::new(spot);
    for _ in 0..600 {
        still.walk(&d, [0.0; 2], 1.0 / 60.0);
    }
    assert!(still.down > 0.8, "stands {} m deep", still.down);
    let mut goes = Wader::new(spot);
    let mut deepest = 0.0f32;
    for _ in 0..600 {
        goes.walk(&d, [1.4, 0.0], 1.0 / 60.0);
        deepest = deepest.max(goes.down);
    }
    assert!((0.08..0.6).contains(&deepest), "went {deepest} m deep walking");
    // and gets out again
    let mut far = 0.0;
    for _ in 0..1200 {
        let was = still.at;
        still.walk(&d, [1.4, 0.0], 1.0 / 60.0);
        far += (still.at[0] - was[0]).hypot(still.at[1] - was[1]);
    }
    assert!(far > 4.0, "stuck after {far} m");
}

#[test]
fn wading_parts_the_sand_and_the_wind_closes_it() {
    let mut d = Dunes::new(256, 0.06);
    d.sand.fill(1.0);
    let all = d.volume();
    let at = |k: usize| [4.0 + k as f32 * 0.05, 7.7];
    for k in 0..130 {
        d.part(at(k), at(k + 1), 0.8);
        d.slide(3);
    }
    let end = at(130);
    let (furrow, bow) = (d.height(end[0] - 1.5, end[1]), d.height(end[0] + 0.35, end[1]));
    assert!(furrow < 0.92, "no furrow: {furrow}");
    assert!(bow > 1.04, "no sand piles up in front: {bow}");
    assert!((d.volume() / all - 1.0).abs() < 1e-3);
    let gale = Blow { toward: 0.0, speed: 0.8 };
    d.rub_out(gale, 60.0);
    let after = d.height(end[0] - 1.5, end[1]);
    assert!(1.0 - after < 0.6 * (1.0 - furrow), "the wind left it at {after} from {furrow}");
    assert!((d.volume() / all - 1.0).abs() < 1e-3);
}

#[test]
fn there_is_a_way_along_the_rims() {
    let d = Sea { size: 1024.0, ..Default::default() }.grow(0);
    let top = (0..256 * 256).max_by(|&a, &b| d.ground(a).total_cmp(&d.ground(b))).unwrap();
    let mut w = Wader::new([(top % 256) as f32 * 4.0, (top / 256) as f32 * 4.0]);
    let (mut deep, mut run) = (0, 0.0);
    for _ in 0..60 * 120 {
        let way = d.firm_way(w.at, w.facing);
        let was = w.at;
        w.walk(&d, [way.cos() * 1.35, way.sin() * 1.35], 1.0 / 60.0);
        run += (w.at[0] - was[0]).hypot(w.at[1] - was[1]);
        deep += usize::from(w.down > 0.25);
    }
    assert!(run > 100.0, "two minutes took them {run} m");
    assert!(deep < 60 * 12, "{} s knee-deep", deep / 60);
}

#[test]
fn a_foot_on_a_slope_leaves_a_print_that_can_stand() {
    let mut d = Dunes::new(128, 0.05);
    d.sand.fill(1.0);
    let grade = [0.25, 0.1];
    d.stamp(&Tread { at: [3.2, 3.2], toward: [0.0, 1.0], deep: 0.14 }, grade);
    let all = d.volume();
    d.slide_near([3.2, 3.2], 1.0, grade, 40);
    assert!((d.volume() / all - 1.0).abs() < 1e-4);
    assert!(d.height(3.2, 3.2) < 0.93, "no print left");
    let (mut worst, n) = (0.0f32, 128);
    for z in 48..80 {
        for x in 48..80 {
            let i = z * n + x;
            worst = worst.max(((d.sand[i + 1] - d.sand[i]) / 0.05 + grade[0]).abs()).max(((d.sand[i + n] - d.sand[i]) / 0.05 + grade[1]).abs());
        }
    }
    assert!(worst < super::REPOSE * 1.25, "stands at {worst}");
}
