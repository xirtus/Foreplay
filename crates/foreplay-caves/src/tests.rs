// SPDX-License-Identifier: MPL-2.0
use super::*;
use bevy_math::Vec2;

fn hall(kind: CaveKind, seed: u64) -> CaveSpec {
    let mut s = CaveSpec::new(kind, seed);
    s.cell = 0.16;
    s.routes.push(vec![
        Stop::new(Vec3::new(-7.0, 0.3, -6.0), 1.1, 2.6),
        Stop::new(Vec3::new(-2.0, 0.0, -1.0), 1.5, 3.2),
        Stop::new(Vec3::new(1.0, 0.1, 6.0), 1.2, 2.8),
    ]);
    if matches!(kind, CaveKind::Karst | CaveKind::LavaTube) {
        s.rooms.push(Room {
            at: Vec3::new(-1.0, 0.0, 0.0),
            size: Vec3::new(9.0, 5.0, 8.0),
            pool: Some(Pool {
                offset: Vec2::new(2.6, -0.6),
                radius: 2.4,
                depth: 1.0,
                terraces: 3,
            }),
        });
    }
    s
}

const ALL: [CaveKind; 4] = [
    CaveKind::Karst,
    CaveKind::LavaTube,
    CaveKind::Slot,
    CaveKind::Hewn,
];

#[test]
fn every_kind_lets_the_walker_through() {
    for kind in ALL {
        for seed in 1..4 {
            let s = hall(kind, seed);
            let c = carve(&s, None).unwrap();
            assert!(c.walk.ok(&s.walker), "{kind:?} {seed}: {:?}", c.walk);
        }
    }
}

#[test]
fn nothing_grows_or_lies_in_the_way() {
    let mut s = hall(CaveKind::Karst, 5);
    s.drip = 1.0;
    s.rubble = 1.0;
    let c = carve(&s, None).unwrap();
    assert_eq!(c.formations.len(), c.dripstone.len());
    assert!(c.formations.len() > 60, "{}", c.formations.len());
    let line: Vec<Vec3> = space::curve(&s.routes[0]).iter().map(|s| s.at).collect();
    let hit = |p: Vec3| {
        line.iter().any(|q| {
            Vec2::new(p.x - q.x, p.z - q.z).length() < 0.40 && p.y > q.y + 0.25 && p.y < q.y + 1.85
        })
    };
    for v in c.dripstone.iter().flatten().flat_map(|p| &p.vertices) {
        assert!(!hit(Vec3::from(v.pos)), "dripstone at {:?}", v.pos);
    }
    for l in c.stones.iter().filter(|l| l.scale > 0.05) {
        assert!(!hit(l.at + Vec3::Y * 0.3), "stone at {:?}", l.at);
    }
}

#[test]
fn stalactites_hang_from_rock_and_stalagmites_stand_on_it() {
    let c = carve(&hall(CaveKind::Karst, 9), None).unwrap();
    for f in &c.formations {
        if matches!(f.kind, Growth::Stalactite | Growth::Stalagmite) {
            assert!(c.grid.sample(f.at) < 0.2, "{f:?}");
        }
        assert!(f.length > 0.0 && f.radius > 0.0);
    }
}

#[test]
fn no_floor_is_flat() {
    for kind in ALL {
        let s = hall(kind, 2);
        let c = carve(&s, None).unwrap();
        assert!(c.walk.ok(&s.walker), "{kind:?}: {:?}", c.walk);
        // height of the ground over the planned line, all along the route
        let line = space::curve(&s.routes[0]);
        let high: Vec<f32> = line
            .iter()
            .filter_map(|p| {
                let mut y = 1.0;
                while y > -1.0 && c.grid.sample(p.at + Vec3::Y * y) > 0.0 {
                    y -= 0.02;
                }
                (y > -1.0).then_some(y)
            })
            .collect();
        let lo = high.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = high.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(high.len() * 10 > line.len() * 9);
        assert!(hi - lo > s.swell * 0.6, "{kind:?}: {lo} to {hi}");
    }
}

#[test]
fn growths_are_bundles_not_cones() {
    let job = shaft::Job {
        kind: Growth::Stalactite,
        at: Vec3::ZERO,
        len: 1.0,
        radius: 0.09,
        seed: 3,
    };
    let l = shaft::levels(&job, 1.0);
    assert_eq!(l.len(), 3);
    let count: Vec<usize> = l.iter().map(|p| p.indices.len() / 3).collect();
    assert!(
        count[1] * 3 < count[0] && count[2] * 3 < count[1],
        "{count:?}"
    );
    // around a level cut the outline is far from round
    let cut: Vec<Vec3> = l[0]
        .vertices
        .iter()
        .map(|v| Vec3::from(v.pos))
        .filter(|p| (p.y + 0.4).abs() < 0.02)
        .collect();
    let mid = cut.iter().sum::<Vec3>() / cut.len() as f32;
    let r: Vec<f32> = cut
        .iter()
        .map(|p| Vec2::new(p.x - mid.x, p.z - mid.z).length())
        .collect();
    let (lo, hi) = r
        .iter()
        .fold((9.0f32, 0.0f32), |a, r| (a.0.min(*r), a.1.max(*r)));
    assert!(hi > lo * 1.25, "{lo} {hi}");
    // closed, faces outward
    let mut volume = 0.0;
    for t in l[0].indices.chunks_exact(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|k| Vec3::from(l[0].vertices[k as usize].pos));
        volume += a.dot(b.cross(c)) / 6.0;
    }
    assert!(volume > 0.003, "{volume}");
}

#[test]
fn same_spec_same_cave() {
    let s = hall(CaveKind::Karst, 3);
    let (a, b) = (carve(&s, None).unwrap(), carve(&s, None).unwrap());
    assert_eq!(a.grid.v, b.grid.v);
    assert_eq!(a.dripstone, b.dripstone);
    assert_eq!(a.stones, b.stones);
    let mut t = s.clone();
    t.seed = 4;
    assert_ne!(a.grid.v, carve(&t, None).unwrap().grid.v);
}

/// Edges used by one triangle only, over the whole cave.
fn loose_edges(c: &Cave, level: impl Fn(usize) -> usize) -> usize {
    let mut e = std::collections::HashMap::new();
    for (k, t) in c.tiles.iter().enumerate() {
        let p = &t.levels[level(k).min(t.levels.len() - 1)];
        for t in p.indices.chunks_exact(3) {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let v = |i: u32| p.vertices[i as usize].pos.map(f32::to_bits);
                let (a, b) = (v(a), v(b));
                *e.entry(if a < b { (a, b) } else { (b, a) }).or_insert(0) += 1;
            }
        }
    }
    e.values().filter(|n| **n == 1).count()
}

#[test]
fn tiles_meet_without_cracks_at_mixed_levels() {
    let c = carve(&hall(CaveKind::Karst, 2), None).unwrap();
    assert!(c.tiles.len() > 3);
    assert_eq!(loose_edges(&c, |_| 0), 0);
    assert_eq!(loose_edges(&c, |k| k % 3), 0);
    let count = |l: usize| -> usize {
        c.tiles
            .iter()
            .map(|t| t.levels[l.min(t.levels.len() - 1)].indices.len() / 3)
            .sum()
    };
    assert!(count(1) * 3 < count(0), "{} {}", count(1), count(0));
}

#[test]
fn mouth_opens_to_the_hillside() {
    let s = {
        let mut s = CaveSpec::new(CaveKind::Karst, 11);
        s.cell = 0.16;
        s.routes.push(vec![
            Stop::new(Vec3::new(0.0, 0.0, -8.0), 1.4, 2.8),
            Stop::new(Vec3::new(0.0, 0.0, 6.0), 1.2, 2.6),
        ]);
        s
    };
    let hill = |_x: f32, z: f32| if z < -4.0 { 0.0 } else { (z + 4.0) * 3.0 };
    let c = carve(&s, Some(&hill)).unwrap();
    assert!(c.walk.ok(&s.walker), "{:?}", c.walk);
    // open at the mouth, closed over the deep end
    assert!(c.hole.at(0.0, -3.4));
    assert!(!c.hole.at(0.0, 5.0));
    assert!(c.grid.sample(Vec3::new(0.0, 1.2, -5.0)) > 0.0);
    // no ground drawn twice
    for t in &c.tiles {
        for v in &t.levels[0].vertices {
            let up = over(&hill, Vec3::from(v.pos));
            assert!(up < 0.17, "{:?}", v.pos);
        }
    }
}

#[test]
fn pools_hold_water_over_their_beds() {
    let c = carve(&hall(CaveKind::Karst, 6), None).unwrap();
    assert!(!c.water.indices.is_empty());
    let deep = c
        .water
        .vertices
        .iter()
        .filter(|v| c.grid.sample(Vec3::from(v.pos) - Vec3::Y * 0.3) > 0.0)
        .count();
    assert!(deep > 20, "{deep}");
}

#[test]
fn miners_leave_room_to_walk() {
    for seed in 1..4 {
        let mut s = hall(CaveKind::Hewn, seed);
        s.works.drain = 0.16;
        // cut with picks, changing on the way, blasted
        s.blasted = [0.0, 0.5, 1.0][seed as usize - 1];
        let c = carve(&s, None).unwrap();
        let line = space::curve(&s.routes[0]);
        assert!(c.walk.ok(&s.walker), "{:?}", c.walk);
        let count = |part| c.works.iter().filter(|w| w[0].part == part).count();
        assert!(count(Part::Timber) > 8, "{}", count(Part::Timber));
        assert!(count(Part::Iron) >= 6, "{}", count(Part::Iron));
        for w in &c.works {
            assert_eq!(w.len(), 3);
            assert!(w[2].indices.len() * 4 < w[0].indices.len());
            for p in w {
                // closed, and facing out: the volume under its triangles is positive
                let at = |k: u32| Vec3::from(p.vertices[k as usize].pos);
                let o = at(0);
                let volume: f32 = p
                    .indices
                    .chunks_exact(3)
                    .map(|t| (at(t[0]) - o).dot((at(t[1]) - o).cross(at(t[2]) - o)) / 6.0)
                    .sum();
                assert!(volume > 1.0e-4, "{:?} {volume}", p.part);
                for v in &p.vertices {
                    assert!((Vec3::from(v.normal).length() - 1.0).abs() < 1.0e-3);
                }
            }
            for v in &w[0].vertices {
                let q = Vec3::from(v.pos);
                let near = line
                    .iter()
                    .min_by(|a, b| {
                        let d = |s: &Stop| Vec2::new(s.at.x - q.x, s.at.z - q.z).length_squared();
                        d(a).total_cmp(&d(b))
                    })
                    .unwrap();
                let side = Vec2::new(near.at.x - q.x, near.at.z - q.z).length();
                let up = q.y - near.at.y;
                // over the rails and under the caps nothing is in the way
                assert!(
                    side > s.walker.half_width || up < 0.36 || up > s.walker.height,
                    "{q} is {side} from the middle, {up} up"
                );
            }
        }
        assert!(!c.water.indices.is_empty(), "the drain is dry");
    }
    let mut s = hall(CaveKind::Hewn, 1);
    s.works = Works {
        sets: 0.0,
        gauge: 0.0,
        drain: 0.0,
    };
    let c = carve(&s, None).unwrap();
    assert!(c.works.is_empty() && c.water.indices.is_empty());
}

#[test]
fn a_tunnel_changes_from_picked_to_blasted() {
    let mut s = CaveSpec::blasted(5);
    s.cell = 0.16;
    s.blasted = 0.5;
    s.routes.push(vec![
        Stop::new(Vec3::new(0.0, 0.0, -20.0), 1.3, 2.6),
        Stop::new(Vec3::new(1.0, 0.0, 20.0), 1.3, 2.6),
    ]);
    let share = |s: &CaveSpec| {
        let c = carve(s, None).unwrap();
        let all: Vec<f32> = c
            .tiles
            .iter()
            .flat_map(|t| &t.levels[0].vertices)
            .map(|v| v.calcite)
            .collect();
        all.iter().sum::<f32>() / all.len() as f32
    };
    let half = share(&s);
    assert!((0.2..0.8).contains(&half), "{half}");
    s.blasted = 0.0;
    assert_eq!(share(&s), 0.0);
    s.blasted = 1.0;
    assert_eq!(share(&s), 1.0);
}

#[test]
fn bad_specs_are_refused() {
    let mut s = hall(CaveKind::Hewn, 1);
    s.works.sets = 0.1;
    assert!(carve(&s, None).is_err());
    let s = CaveSpec::new(CaveKind::Karst, 1);
    assert!(carve(&s, None).is_err());
    let mut s = hall(CaveKind::Karst, 1);
    s.drip = f32::NAN;
    assert!(carve(&s, None).is_err());
    let mut s = hall(CaveKind::Karst, 1);
    s.cell = 0.01;
    assert!(carve(&s, None).unwrap_err().contains("cells"));
}

#[test]
fn look_compiles() {
    let src = format!("{}\n{}", foreplay_quarry::ROCK_LOOK_WGSL, CAVE_LOOK_WGSL);
    let m =
        naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
}

#[test]
fn walls_show_the_layers_of_the_land() {
    let mut s = hall(CaveKind::Karst, 4);
    s.bed_up = Vec3::Y;
    let layer = |base, hard| Layer { base, hard };
    s.layers = vec![layer(-20.0, 0.0), layer(1.2, 1.0), layer(2.0, 0.0)];
    let (lo, hi) = bounds(&s, None);
    let space = Space::new(&s, Vec3::ZERO, lo, hi);
    let b = rock::Blocks::new(&s, &space, lo, hi);
    for (y, hard) in [
        (-3.0, 0.0),
        (1.1, 0.0),
        (1.3, 1.0),
        (1.9, 1.0),
        (2.1, 0.0),
        (6.0, 0.0),
    ] {
        assert_eq!(b.bed(Vec3::new(0.3, y, 0.2)).0, hard, "at {y}");
    }
    s.layers[2].base = 1.0;
    assert!(s.check().is_err());
}

#[test]
fn light_falls_off_from_the_mouth_and_the_lamp() {
    let mut s = CaveSpec::new(CaveKind::Karst, 11);
    s.cell = 0.16;
    s.routes.push(vec![
        Stop::new(Vec3::new(0.0, 0.0, -8.0), 1.4, 2.8),
        Stop::new(Vec3::new(0.0, 0.0, 12.0), 1.2, 2.6),
    ]);
    let hill = |_x: f32, z: f32| if z < -4.0 { 0.0 } else { (z + 4.0) * 3.0 };
    let c = carve(&s, Some(&hill)).unwrap();
    let lamp = light::Lamp {
        at: Vec3::new(0.0, 1.8, 9.0),
        power: 4.0,
    };
    let l = light::Light::bake(&c.grid, &[lamp], 0.3);
    let up = |z: f32| l.at(Vec3::new(0.0, 0.3, z), Vec3::Y);
    let (out, mid, deep) = (up(-6.0), up(1.0), up(9.0));
    assert!(out.sky > 0.3 && mid.sky < out.sky * 0.5 && deep.sky < 0.05);
    assert!(
        deep.lamp > 0.8 && deep.lamp > 10.0 * out.lamp,
        "{deep:?} {out:?}"
    );
}

#[test]
#[ignore]
fn bench_caves_hot_paths() {
    use std::hint::black_box;
    use std::time::Instant;

    for (name, kind, seed) in [
        ("karst", CaveKind::Karst, 2),
        ("lavatube", CaveKind::LavaTube, 2),
        ("slot", CaveKind::Slot, 2),
        ("hewn_blasted", CaveKind::Hewn, 3),
    ] {
        let mut s = hall(kind, seed);
        if kind == CaveKind::Hewn {
            s.works.drain = 0.16;
            s.blasted = 1.0;
        }
        let mut ms = Vec::new();
        let mut chk = 0usize;
        for _ in 0..3 {
            let t0 = Instant::now();
            let c = carve(black_box(&s), None).unwrap();
            ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            chk = c.tiles.iter().map(|t| t.levels[0].indices.len()).sum::<usize>()
                + c.formations.len()
                + c.stones.len();
        }
        ms.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH {name}: min={:.1} p50={:.1} p99={:.1} ms chk={chk}",
            ms[0],
            ms[ms.len() / 2],
            ms[ms.len() - 1]
        );
    }
}
