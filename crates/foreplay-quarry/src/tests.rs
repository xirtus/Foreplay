use std::collections::HashMap;

use super::*;

fn small(l: Lithology, seed: u64) -> StoneSpec {
    StoneSpec {
        cells: 48,
        ..StoneSpec::new(l, Vec3::new(0.6, 0.4, 0.5), seed)
    }
}

#[test]
fn every_level_of_every_rock_is_closed() {
    for l in Lithology::ALL {
        for seed in 0..3 {
            let r = quarry(&small(l, seed)).unwrap();
            assert!(r.lods.len() >= 2, "{l:?} {seed}");
            for (k, lod) in r.lods.iter().enumerate() {
                // each edge is walked as often one way as the other
                let mut walk: HashMap<(u32, u32), i32> = HashMap::new();
                for t in lod.indices.chunks_exact(3) {
                    for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                        *walk.entry((a.min(b), a.max(b))).or_default() +=
                            if a < b { 1 } else { -1 };
                    }
                }
                assert!(
                    walk.values().all(|w| *w == 0),
                    "{l:?} {seed} level {k} is open"
                );
                assert!(lod.vertices.iter().all(|v| {
                    let n = Vec3::from(v.normal);
                    Vec3::from(v.pos).is_finite()
                        && (n.length() - 1.0).abs() < 1e-3
                        && (0.0..=1.0).contains(&v.uv[0])
                        && (0.0..=1.0).contains(&v.uv[1])
                        && (0.0..=1.0).contains(&v.aux)
                }));
            }
            assert!(r.volume > 0.0, "{l:?} {seed} is inside out");
        }
    }
}

#[test]
fn coarser_levels_keep_the_rock() {
    let vol = |l: &Lod| {
        mesh::Soup {
            p: l.vertices.iter().map(|v| v.pos.into()).collect(),
            i: l.indices.clone(),
        }
        .volume()
    };
    for l in Lithology::ALL {
        for seed in 3..6 {
            let r = quarry(&small(l, seed)).unwrap();
            let v: Vec<_> = r
                .lods
                .iter()
                .map(|l| (l.indices.len() / 3, vol(l)))
                .collect();
            assert!(v.len() >= 3 && v[v.len() - 1].0 < 700, "{l:?} {seed} {v:?}");
            for w in v.windows(2) {
                assert!(w[1].0 * 2 < w[0].0, "{l:?} {seed} {v:?}");
                assert!((w[1].1 / v[0].1 - 1.0).abs() < 0.05, "{l:?} {seed} {v:?}");
            }
        }
    }
}

#[test]
fn it_has_the_size_asked_for_and_sits_in_the_ground() {
    let s = small(Lithology::Limestone, 8);
    let r = quarry(&s).unwrap();
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for v in &r.lods[0].vertices {
        lo = lo.min(v.pos.into());
        hi = hi.max(v.pos.into());
    }
    assert!(
        ((hi - lo).max_element() / 0.6 - 1.0).abs() < 0.05,
        "{}",
        hi - lo
    );
    let under = -lo.y / (hi.y - lo.y);
    assert!(
        (under - s.buried).abs() < 0.05,
        "{under} buried, asked {}",
        s.buried
    );
}

#[test]
fn the_footprint_is_a_distance_and_covers_the_rock_at_the_ground() {
    let r = quarry(&small(Lithology::Basalt, 2)).unwrap();
    let f = &r.footprint;
    assert_eq!(f.width, f.depth);
    assert_eq!(f.values.len(), f.width * f.depth);
    assert_eq!(f.values.len(), r.top.values.len());
    for z in 0..f.depth {
        for x in 1..f.width {
            let step = f.values[x + z * f.width] - f.values[x - 1 + z * f.width];
            assert!(step.abs() <= f.cell * 1.51, "jumps by {step}");
        }
    }
    // everything standing in the lowest five centimetres is inside
    for v in r.lods[0]
        .vertices
        .iter()
        .filter(|v| (0.0..0.045).contains(&v.pos[1]))
    {
        let d = f.at(v.pos[0], v.pos[2]);
        assert!(d < f.cell * 1.5, "{:?} is {d} outside", v.pos);
    }
    // well outside, the way to the rock grows with the way walked
    let far = f.at(3.0, 0.0);
    assert!((f.at(4.0, 0.0) - far - 1.0).abs() < 0.02);
}

#[test]
fn a_seed_is_a_rock() {
    let a = quarry(&small(Lithology::Slate, 5)).unwrap();
    let b = quarry(&small(Lithology::Slate, 5)).unwrap();
    let c = quarry(&small(Lithology::Slate, 6)).unwrap();
    assert_eq!(a.lods, b.lods);
    assert_eq!(a.footprint, b.footprint);
    assert_ne!(a.lods[0], c.lods[0]);
}

#[test]
fn wear_rounds_the_corners() {
    // a ball holds the most for its skin
    let round = |wear: f32| {
        let s = StoneSpec {
            wear,
            chips: 0,
            cracks: 0,
            steps: 0,
            relief: 0.3,
            ..small(Lithology::Granite, 3)
        };
        let r = quarry(&s).unwrap();
        let l = &r.lods[1];
        let p = |i: u32| Vec3::from(l.vertices[i as usize].pos);
        let area: f32 = l
            .indices
            .chunks_exact(3)
            .map(|t| (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length() * 0.5)
            .sum();
        36.0 * std::f32::consts::PI * r.volume * r.volume / area.powi(3)
    };
    let (new, field, cobble) = (round(0.0), round(0.5), round(1.0));
    assert!(new < field && field < cobble, "{new} {field} {cobble}");
}

#[test]
fn bad_numbers_are_turned_down() {
    let good = small(Lithology::Gneiss, 1);
    for bad in [
        StoneSpec {
            size: Vec3::new(0.0, 1.0, 1.0),
            ..good.clone()
        },
        StoneSpec {
            size: Vec3::new(f32::NAN, 1.0, 1.0),
            ..good.clone()
        },
        StoneSpec {
            size: Vec3::new(40.0, 1.0, 1.0),
            ..good.clone()
        },
        StoneSpec {
            wear: 1.5,
            ..good.clone()
        },
        StoneSpec {
            buried: -0.1,
            ..good.clone()
        },
        StoneSpec {
            cells: 4000,
            ..good.clone()
        },
    ] {
        assert!(quarry(&bad).is_err());
    }
}

#[test]
fn the_shaders_are_valid() {
    let shot = include_str!("../shaders/rockshot.wgsl");
    for src in [
        ROCK_LOOK_WGSL.to_string(),
        format!("{ROCK_LOOK_WGSL}\n{shot}"),
    ] {
        let m = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&m)
        .unwrap();
    }
}
