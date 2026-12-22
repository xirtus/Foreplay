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
fn bad_specs_are_refused() {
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
