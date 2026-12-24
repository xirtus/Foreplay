// SPDX-License-Identifier: MPL-2.0
use std::collections::HashMap;

use bevy_math::Vec3;

use crate::{Form, Piece, ReefSpec, reef_rock};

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
