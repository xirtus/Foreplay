// SPDX-License-Identifier: MPL-2.0
use std::collections::HashMap;

use bevy_math::Vec3;

use crate::{
    ColdForm, ColdSpec, Coral, CoralSpec, Form, Piece, ReefSpec, SettleSpec, cold_rock, coral,
    reef_rock, settle, settle_where,
};

fn small(form: Form, seed: u64) -> ReefSpec {
    let size = match form {
        Form::Block => Vec3::new(3.0, 2.2, 2.6),
        Form::Ledge => Vec3::new(5.0, 3.0, 2.4),
        Form::Arch => Vec3::new(4.0, 3.0, 2.0),
        Form::Rubble => Vec3::new(1.8, 0.35, 1.5),
    };
    let mut s = ReefSpec::new(form, size, seed);
    s.cells = 96;
    s.triangles = [12_000, 4_000, 1_000, 200];
    s
}

fn sound(p: &Piece, name: &str) {
    assert!(p.lods.len() >= 3, "{name}: {} levels", p.lods.len());
    for (k, l) in p.lods.iter().enumerate() {
        if k > 0 {
            assert!(
                l.indices.len() < p.lods[k - 1].indices.len(),
                "{name} level {k}"
            );
        }
        let mut edge: HashMap<(u32, u32), i32> = HashMap::new();
        for t in l.indices.chunks_exact(3) {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *edge.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
        }
        assert!(edge.values().all(|n| *n == 0), "{name} level {k} is open");
        for v in &l.vertices {
            let n = Vec3::from(v.normal).length();
            assert!((n - 1.0).abs() < 1e-3, "{name} normal {n}");
            assert!(v.pos.iter().all(|x| x.is_finite()));
            assert!((0.0..=1.0).contains(&v.uv[0]) && (0.0..=1.0).contains(&v.uv[1]));
            assert!((0.0..=1.0).contains(&v.aux));
        }
    }
}

#[test]
fn every_form_cooks_closed_with_falling_levels() {
    for form in Form::ALL {
        for seed in [1, 2] {
            let s = small(form, seed);
            let p = reef_rock(&s).unwrap();
            sound(&p, &format!("{form:?} {seed}"));
            let top = p.top.values.iter().fold(0.0f32, |a, b| a.max(*b));
            assert!(
                top > 0.4 * s.size.y && top < 1.5 * s.size.y + 0.1,
                "{form:?} {seed}: {top}"
            );
        }
    }
}

#[test]
fn an_arch_lets_a_swimmer_through() {
    for seed in 0..4 {
        let s = small(Form::Arch, seed);
        let p = reef_rock(&s).unwrap();
        let (c, r) = s.way_through();
        for i in 0..=40 {
            let z = (i as f32 / 20.0 - 1.0) * s.size.z;
            for (x, y) in [(0.0, 0.0), (0.6, 0.0), (-0.6, 0.0), (0.0, 0.6)] {
                let q = c + Vec3::new(x * r.x, y * r.y, z);
                assert!(p.solid.sample(q) > 0.0, "seed {seed}: blocked at {q}");
            }
        }
        // but not through its feet
        assert!(p.footprint.values.iter().any(|d| *d < -0.1));
    }
}

#[test]
fn the_shade_under_a_ledge_is_known() {
    let p = reef_rock(&small(Form::Ledge, 5)).unwrap();
    let mean = |up: bool| {
        let v: Vec<f32> = p.lods[0]
            .vertices
            .iter()
            .filter(|v| {
                if up {
                    v.normal[1] > 0.8
                } else {
                    v.normal[1] < -0.5
                }
            })
            .map(|v| v.uv[1])
            .collect();
        v.iter().sum::<f32>() / v.len() as f32
    };
    assert!(
        mean(true) > 0.5 && mean(false) < 0.2,
        "{} {}",
        mean(true),
        mean(false)
    );
}

#[test]
fn a_seed_gives_the_same_reef_and_another_seed_does_not() {
    let a = reef_rock(&small(Form::Block, 3)).unwrap();
    let b = reef_rock(&small(Form::Block, 3)).unwrap();
    let c = reef_rock(&small(Form::Block, 4)).unwrap();
    assert_eq!(a.lods, b.lods);
    assert_ne!(a.lods[0], c.lods[0]);
}

#[test]
fn bad_specs_are_refused() {
    let mut s = small(Form::Block, 1);
    s.size.x = f32::NAN;
    assert!(reef_rock(&s).is_err());
    let mut s = small(Form::Block, 1);
    s.triangles = [100, 200, 300, 400];
    assert!(reef_rock(&s).is_err());
}

#[test]
fn the_look_compiles_and_binds_nothing() {
    let src = format!(
        "{}\n{}",
        foreplay_quarry::ROCK_LOOK_WGSL,
        crate::REEF_LOOK_WGSL
    );
    let m = naga::front::wgsl::parse_str(&src).unwrap();
    assert!(m.global_variables.iter().all(|(_, v)| v.binding.is_none()));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
}

fn young(kind: Coral, seed: u64) -> CoralSpec {
    let mut s = CoralSpec::new(kind, kind.usual_size(), seed);
    s.cells = s.cells.min(112);
    s.triangles = [9_000, 3_000, 900, 200];
    s
}

#[test]
fn every_coral_grows_closed_with_falling_levels() {
    std::thread::scope(|t| {
        for kind in Coral::ALL {
            t.spawn(move || {
                for seed in [1, 2] {
                    let s = young(kind, seed);
                    let p = coral(&s).unwrap();
                    let name = format!("{kind:?} {seed}");
                    sound(&p, &name);
                    assert_eq!(p.lods.len(), 4, "{name}");
                    assert_eq!(p.kind, kind as u32);
                    for (l, most) in p.lods.iter().zip(s.triangles) {
                        assert!(l.indices.len() / 3 <= most + most / 10, "{name}");
                    }
                    // it fills the size asked for, without leaving it by much
                    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
                    for v in &p.lods[0].vertices {
                        lo = lo.min(v.pos.into());
                        hi = hi.max(v.pos.into());
                    }
                    let part = (hi - lo) / s.size;
                    assert!(
                        part.x > 0.5 && part.y > 0.6 && part.x < 1.35 && part.y < 1.35,
                        "{name}: {part}"
                    );
                    assert!(lo.y < 0.02, "{name} floats at {}", lo.y);
                }
            });
        }
    });
}

#[test]
fn a_swaying_coral_is_held_at_its_root() {
    for kind in Coral::ALL.into_iter().filter(|c| c.sways()) {
        let s = young(kind, 5);
        for l in coral(&s).unwrap().lods {
            let far = l.vertices.iter().map(|v| v.uv[0]).fold(0.0, f32::max);
            assert!(far > 0.8, "{kind:?}: {far}");
            for v in l.vertices.iter().filter(|v| v.pos[1] < 0.02 * s.size.y) {
                assert!(v.uv[0] < 0.25, "{kind:?} root moves by {}", v.uv[0]);
            }
        }
    }
}

#[test]
fn a_coral_grows_the_same_way_from_the_same_seed() {
    let s = young(Coral::Staghorn, 9);
    let (a, b) = (coral(&s).unwrap(), coral(&s).unwrap());
    assert_eq!(a.lods[1].vertices, b.lods[1].vertices);
    let c = coral(&young(Coral::Staghorn, 10)).unwrap();
    assert_ne!(a.lods[1].vertices, c.lods[1].vertices);
    let mut bad = s;
    bad.size.x = f32::NAN;
    assert!(coral(&bad).is_err());
}

#[test]
fn cold_rocks_cook_closed_with_falling_levels() {
    std::thread::scope(|t| {
        for form in ColdForm::ALL {
            t.spawn(move || {
                let size = match form {
                    ColdForm::Pinnacle => Vec3::new(2.0, 5.0, 2.0),
                    _ => Vec3::new(2.4, 1.4, 2.0),
                };
                let mut s = ColdSpec::new(form, size, 3);
                s.cells = 96;
                s.triangles = [12_000, 4_000, 1_000, 200];
                let p = cold_rock(&s).unwrap();
                let name = format!("{form:?}");
                sound(&p, &name);
                assert_eq!(p.kind, 2);
                let top = p.top.values.iter().fold(0.0f32, |a, b| a.max(*b));
                assert!(top > 0.7 * size.y && top < 1.15 * size.y, "{name}: {top}");
                s.size.y = 100.0;
                assert!(cold_rock(&s).is_err());
            });
        }
    });
}

#[test]
fn corals_settle_on_the_rock_in_the_light_with_room() {
    let rock = reef_rock(&small(Form::Block, 4)).unwrap();
    let spec = SettleSpec::default();
    let all = settle(&rock, &spec);
    assert_eq!(all, settle(&rock, &spec));
    assert!(all.len() > 20, "only {}", all.len());
    let kinds: std::collections::HashSet<_> = all.iter().map(|c| c.coral).collect();
    assert!(kinds.len() >= 5, "only {kinds:?}");
    for c in &all {
        // its foot is in the rock and its crown in open water
        let up = c.turn * Vec3::Y;
        let tall = c.coral.usual_size().y * c.scale;
        assert!(rock.solid.sample(c.at) < 0.03, "{c:?} floats");
        assert!(
            rock.solid.sample(c.at + up * tall) > 0.0,
            "{c:?} is walled in"
        );
        assert!(c.at.y > -0.3 && up.y > -0.3 && c.scale <= spec.largest);
        assert!((c.turn.length() - 1.0).abs() < 1e-3);
    }
    // a small rock has room above it as well
    let mut s = ReefSpec::new(Form::Block, Vec3::new(1.3, 0.8, 1.2), 9);
    s.cells = 96;
    let few = SettleSpec {
        thick: 5.0,
        largest: 0.5,
        ..spec
    };
    assert!(settle(&reef_rock(&s).unwrap(), &few).len() > 4);
    let none = SettleSpec { thick: 0.0, ..spec };
    assert!(settle(&rock, &none).is_empty());
}

#[test]
fn a_thicker_reef_adds_corals_and_moves_none() {
    let rock = reef_rock(&small(Form::Block, 4)).unwrap();
    let at = |thick| {
        let s = SettleSpec {
            thick,
            ..SettleSpec::default()
        };
        settle(&rock, &s)
    };
    let (few, some, many) = (at(1.0), at(3.0), at(8.0));
    println!("{} {} {}", few.len(), some.len(), many.len());
    assert!(few.len() < some.len() && some.len() < many.len());
    assert!(few.iter().all(|c| some.contains(c)));
    assert!(some.iter().all(|c| many.contains(c)));
    // a half left bare changes nothing on the other
    let s = SettleSpec::default();
    let half = settle_where(&rock, &s, &|p| f32::from(p.x > 0.0));
    let same = some.iter().filter(|c| c.at.x > 0.8).count();
    assert!(
        half.iter()
            .filter(|c| c.at.x > 0.8 && some.contains(c))
            .count()
            * 10
            >= same * 9
    );
    // only what was asked for
    let mut kinds = [0.0; 10];
    kinds[2] = 1.0;
    let s = SettleSpec {
        kinds,
        ..SettleSpec::default()
    };
    assert!(settle(&rock, &s).iter().all(|c| c.coral == Coral::Brain));
}

#[test]
fn no_coral_settles_in_the_way_through_an_arch() {
    let s = small(Form::Arch, 2);
    let rock = reef_rock(&s).unwrap();
    let (c, r) = s.way_through();
    for t in settle(&rock, &SettleSpec::default()) {
        let e = (t.at - c) / Vec3::new(r.x, r.y, 1.0);
        assert!(e.x.hypot(e.y) > 0.8, "{t:?}");
    }
}

#[test]
fn distances_matches_reference_bit_for_bit() {
    let mut g = foreplay_quarry::grid::Grid::new(Vec3::splat(-1.2), Vec3::splat(1.2), 0.12);
    g.update(|p, _, _| p.length() - 0.8);
    let got = crate::piece::distances(&g);
    let [nx, ny, nz] = g.n;
    let far = 1.0e6;
    let mut d: Vec<f32> = g.v.iter().map(|v| if v.abs() < g.h { v.abs() } else { far }).collect();
    let near: Vec<([isize; 3], f32)> = (0..27)
        .map(|k| [k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1])
        .filter(|c| c[0] + 3 * c[1] + 9 * c[2] < 0)
        .map(|c| (c, g.h * ((c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) as f32).sqrt()))
        .collect();
    for back in [false, true] {
        for i in 0..d.len() {
            let i = if back { d.len() - 1 - i } else { i };
            let c = [i % nx, i / nx % ny, i / (nx * ny)].map(|v| v as isize);
            for (o, w) in &near {
                let s = if back { -1 } else { 1 };
                let q = [c[0] + s * o[0], c[1] + s * o[1], c[2] + s * o[2]];
                if q[0] < 0 || q[1] < 0 || q[2] < 0 || q[0] >= nx as isize || q[1] >= ny as isize || q[2] >= nz as isize {
                    continue;
                }
                let k = q[0] as usize + nx * (q[1] as usize + ny * q[2] as usize);
                d[i] = d[i].min(d[k] + w);
            }
        }
    }
    let expected: Vec<f32> = d.iter().zip(&g.v).map(|(d, v)| if *v < 0.0 { -d } else { *d }).collect();
    assert_eq!(got.v.len(), expected.len());
    for (a, b) in got.v.iter().zip(&expected) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
#[ignore]
fn bench_reef_hot_paths() {
    use std::hint::black_box;
    use std::time::Instant;

    fn measure(name: &str, rounds: usize, mut f: impl FnMut() -> usize) {
        black_box(f());
        let mut ms = Vec::with_capacity(rounds);
        let mut chk = 0;
        for _ in 0..rounds {
            let t0 = Instant::now();
            chk = f();
            ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        println!(
            "BENCH {name}: min={:.2} p50={:.2} p99={:.2} ms chk={chk}",
            ms[0],
            ms[ms.len() / 2],
            ms[(ms.len() * 99 / 100).min(ms.len() - 1)]
        );
    }

    let chk_piece = |p: &Piece| {
        p.lods
            .iter()
            .map(|l| l.vertices.len() * 7 + l.indices.len())
            .sum::<usize>()
    };
    let mut blk = ReefSpec::new(Form::Block, Vec3::new(3.2, 2.6, 2.8), 11);
    blk.cells = 144;
    let mut arch = ReefSpec::new(Form::Arch, Vec3::new(4.2, 3.0, 2.8), 7);
    arch.cells = 144;
    let mut rub = ReefSpec::new(Form::Rubble, Vec3::new(2.4, 0.8, 2.4), 5);
    rub.cells = 144;
    let mut table = CoralSpec::new(Coral::Table, Coral::Table.usual_size(), 3);
    table.cells = 160;
    let mut brain = CoralSpec::new(Coral::Brain, Coral::Brain.usual_size(), 4);
    brain.cells = 144;

    measure("rock_block_144", 3, || chk_piece(&reef_rock(black_box(&blk)).unwrap()));
    measure("rock_arch_144", 2, || chk_piece(&reef_rock(black_box(&arch)).unwrap()));
    measure("rock_rubble_144", 3, || chk_piece(&reef_rock(black_box(&rub)).unwrap()));
    measure("coral_table_160", 2, || chk_piece(&coral(black_box(&table)).unwrap()));
    measure("coral_brain_144", 3, || chk_piece(&coral(black_box(&brain)).unwrap()));

    let rock = reef_rock(&blk).unwrap();
    let d_in = rock.solid.clone();
    measure("distances_solid", 5, || {
        let d = crate::piece::distances(black_box(&d_in));
        (d.v.len() as u64 ^ d.v[d.v.len() / 2].to_bits() as u64) as usize
    });
    let s_spec = SettleSpec {
        thick: 6.0,
        ..SettleSpec::default()
    };
    measure("settle_block", 5, || settle(black_box(&rock), black_box(&s_spec)).len());
}
