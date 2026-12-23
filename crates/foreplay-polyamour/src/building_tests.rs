// SPDX-License-Identifier: MPL-2.0
//! Tests of roofs, openings and whole buildings.
//!
//! Licensed under `MPL-2.0`.

use crate::building_mesh::{PartMesh, triangulate_region};
use crate::building_openings::{OpeningHead, OpeningSpec, opening_outline};
use crate::building_roof::*;
use crate::building_shell::*;
use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GroupDomain};
use crate::offset_events::{OffsetError, signed_area, tests::Rng};
use bevy_math::{DVec2, DVec3, Vec3};
use std::collections::{BTreeMap, BTreeSet};

fn rect(w: f64, d: f64) -> Vec<[f64; 2]> {
    vec![[0.0, 0.0], [w, 0.0], [w, d], [0.0, d]]
}

fn vecs(p: &[[f64; 2]]) -> Vec<DVec2> {
    p.iter().map(|c| DVec2::from_array(*c)).collect()
}

/// Footprint of 4 to 24 corners, 30 % with a courtyard: a third star shaped, a third with
/// square corners (a stepped outline), a third regular with small shifts.
fn footprint(seed: u64) -> (Vec<[f64; 2]>, Vec<Vec<[f64; 2]>>) {
    let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    for _ in 0..8 {
        r.f();
    }
    let n = 4 + (r.f() * 21.0) as usize;
    let mut p: Vec<[f64; 2]> = match seed % 3 {
        0 | 2 => (0..n)
            .map(|i| {
                let wild = if seed % 3 == 0 { 0.6 } else { 0.15 };
                let a = (i as f64 + wild * r.f()) / n as f64 * std::f64::consts::TAU;
                let d = 14.0 * (1.0 - wild * r.f());
                [d * a.cos(), d * a.sin()]
            })
            .collect(),
        _ => {
            // steps up on the right, then across the top
            let k = (n / 2 - 1).max(1);
            let mut p = vec![[-10.0, -10.0]];
            let (mut x, mut y) = (4.0 + 6.0 * r.f() + k as f64, -10.0);
            for _ in 0..k {
                p.push([x, y]);
                y += 14.0 + 3.0 * r.f() - 13.0 * (k > 1) as u8 as f64;
                p.push([x, y]);
                x -= 1.0 + r.f() * 0.9;
            }
            p.push([-10.0, y]);
            p
        }
    };
    if seed % 2 == 0 {
        p.reverse();
    }
    let holes = if r.f() < 0.3 && seed % 3 != 1 {
        let (c, s) = (r.f() * 6.0).sin_cos();
        let q = 1.8 + 0.8 * r.f();
        vec![vec![
            [c * q, s * q],
            [-s * q, c * q],
            [-c * q, -s * q],
            [s * q, -c * q],
        ]]
    } else {
        vec![]
    };
    (p, holes)
}

fn shapes() -> [RoofShape; 8] {
    [
        RoofShape::Hip { deg: 35.0 },
        RoofShape::Gable { deg: 42.0 },
        RoofShape::HalfHip {
            deg: 45.0,
            cut: 0.5,
        },
        RoofShape::Gambrel {
            low_deg: 62.0,
            high_deg: 28.0,
            break_height: 1.8,
        },
        RoofShape::Mansard {
            low_deg: 70.0,
            high_deg: 20.0,
            break_height: 2.2,
        },
        RoofShape::Shed { deg: 12.0 },
        RoofShape::Flat { parapet: 0.9 },
        RoofShape::Flat { parapet: 0.0 },
    ]
}

fn volume(m: &PartMesh) -> f64 {
    let sum: DVec3 = m.points.iter().copied().sum();
    let o = sum / m.points.len() as f64;
    (0..m.face_count())
        .map(|f| (m.points[m.face(f)[0] as usize] - o).dot(m.area_vector(f)) / 6.0)
        .sum()
}

fn classes(s: &RoofSurface) -> BTreeMap<RoofEdgeClass, usize> {
    let mut c = BTreeMap::new();
    for e in s.classed_edges() {
        *c.entry(e.class).or_insert(0) += 1;
    }
    c
}

fn plan(p: &[[f64; 2]], roof: &BuildingRoof) -> RoofSurface {
    plan_roof(&[vecs(p)], roof, 0).unwrap().unwrap().surface
}

#[test]
fn region_with_holes_is_covered_exactly() {
    let ring = |c: DVec2, r: f64, n: usize, s: f64| -> Vec<DVec2> {
        (0..n)
            .map(|i| c + DVec2::from_angle(s * i as f64 / n as f64 * std::f64::consts::TAU) * r)
            .collect()
    };
    let loops = vec![
        ring(DVec2::ZERO, 10.0, 24, 1.0),
        ring(DVec2::new(4.0, 0.0), 2.0, 7, -1.0),
        ring(DVec2::new(-4.0, 1.0), 2.5, 5, -1.0),
        ring(DVec2::new(0.0, -5.0), 1.5, 4, -1.0),
    ];
    let tris = triangulate_region(&loops);
    let p: Vec<DVec2> = loops.iter().flatten().copied().collect();
    let want: f64 = loops.iter().map(|l| signed_area(l)).sum();
    let areas: Vec<f64> = tris
        .iter()
        .map(|t| signed_area(&t.map(|i| p[i as usize])))
        .collect();
    assert!(areas.iter().all(|a| *a > 0.0));
    assert!((areas.iter().sum::<f64>() - want).abs() < 1e-9);
    assert_eq!(tris.len(), p.len() + 2 * 3 - 2);
}

#[test]
fn plain_roofs_have_the_right_edges_and_heights() {
    let r = rect(12.0, 8.0);
    let with = |shape| BuildingRoof {
        shape,
        ..Default::default()
    };
    // hip: ridge as long as the walls differ, 4 hips, half the width times the slope
    let hip = plan(&r, &with(RoofShape::Hip { deg: 35.0 }));
    let c = classes(&hip);
    assert_eq!(
        (
            c[&RoofEdgeClass::Ridge],
            c[&RoofEdgeClass::Hip],
            c[&RoofEdgeClass::Eave]
        ),
        (1, 4, 4)
    );
    assert!((hip.top() - 4.0 * 35f64.to_radians().tan()).abs() < 1e-9);
    // gable: one ridge, no hips, four rakes on the narrow ends
    let gable = plan(&r, &with(RoofShape::Gable { deg: 45.0 }));
    let c = classes(&gable);
    assert_eq!(
        (
            c[&RoofEdgeClass::Ridge],
            c.get(&RoofEdgeClass::Hip),
            c[&RoofEdgeClass::Rake]
        ),
        (1, None, 4)
    );
    assert!((gable.top() - 4.0).abs() < 1e-9);
    // the overhang is 0.4 at the eaves and 0.25 at the gables
    let lo = gable.points.iter().fold(DVec3::MAX, |a, p| a.min(*p));
    assert!((lo - DVec3::new(-0.25, -0.4, -0.4)).length() < 1e-9, "{lo}");
    // gambrel: steep to 2.4 m, then the flat part
    let gambrel = plan(
        &r,
        &with(RoofShape::Gambrel {
            low_deg: 62.0,
            high_deg: 28.0,
            break_height: 2.4,
        }),
    );
    let c = classes(&gambrel);
    assert_eq!(
        (
            c[&RoofEdgeClass::Break],
            c[&RoofEdgeClass::Ridge],
            c[&RoofEdgeClass::Rake]
        ),
        (2, 1, 8)
    );
    let inset = 2.4 / 62f64.to_radians().tan();
    assert!((gambrel.top() - 2.4 - (4.0 - inset) * 28f64.to_radians().tan()).abs() < 1e-9);
    // mansard: break all round, 8 hips
    let mansard = plan(
        &r,
        &with(RoofShape::Mansard {
            low_deg: 70.0,
            high_deg: 18.0,
            break_height: 2.5,
        }),
    );
    let c = classes(&mansard);
    assert_eq!((c[&RoofEdgeClass::Break], c[&RoofEdgeClass::Hip]), (4, 8));
    // half-hip: two small hips over cut gables
    let half = plan(
        &r,
        &with(RoofShape::HalfHip {
            deg: 45.0,
            cut: 0.5,
        }),
    );
    let c = classes(&half);
    assert_eq!(
        (
            c[&RoofEdgeClass::Hip],
            c[&RoofEdgeClass::Rake],
            c[&RoofEdgeClass::Eave]
        ),
        (4, 4, 4)
    );
    // shed: rises over the depth
    let shed = plan(&r, &with(RoofShape::Shed { deg: 12.0 }));
    assert!((shed.top() - 8.4 * 12f64.to_radians().tan()).abs() < 1e-9);
    // an L gives one valley; gables on both wing ends leave two ridges
    let l = [
        [0.0, 0.0],
        [12.0, 0.0],
        [12.0, 6.0],
        [6.0, 6.0],
        [6.0, 14.0],
        [0.0, 14.0],
    ];
    let c = classes(&plan(&l, &with(RoofShape::Hip { deg: 40.0 })));
    assert_eq!(
        (c[&RoofEdgeClass::Valley], c[&RoofEdgeClass::Ridge]),
        (1, 2)
    );
    let c = classes(&plan(&l, &with(RoofShape::Gable { deg: 40.0 })));
    assert_eq!(
        (
            c[&RoofEdgeClass::Valley],
            c[&RoofEdgeClass::Ridge],
            c[&RoofEdgeClass::Rake]
        ),
        (1, 2, 4)
    );
}

#[test]
fn walls_can_be_mixed_one_by_one() {
    // slope, gable, two slopes and half-hip on one rectangle
    let roof = BuildingRoof {
        shape: RoofShape::Hip { deg: 35.0 },
        edges: vec![
            (0, 1, RoofEdge::Gable),
            (
                0,
                2,
                RoofEdge::TwoSlopes {
                    low_deg: 65.0,
                    high_deg: 25.0,
                },
            ),
            (0, 3, RoofEdge::HalfHip { deg: 50.0 }),
        ],
        ..Default::default()
    };
    let s = plan(&rect(12.0, 8.0), &roof);
    let by_wall: BTreeSet<(usize, i64)> = s
        .faces
        .iter()
        .filter_map(|f| f.wall.map(|w| (w, f.slope_deg.round() as i64)))
        .collect();
    assert_eq!(
        by_wall,
        BTreeSet::from([(0, 35), (2, 65), (2, 25), (3, 50)])
    );
    let spec = BuildingSpec {
        roof,
        ..Default::default()
    };
    // edge numbers are the caller's, also when the outline winds the other way
    let mut back = rect(12.0, 8.0);
    back.reverse();
    let a = build_building(&rect(12.0, 8.0), &[], &spec).unwrap();
    assert_eq!(a.mesh.open_edges(), 0);
    let b = build_building(&back, &[], &spec).unwrap();
    assert_eq!(b.mesh.open_edges(), 0);
    let gables = |m: &PartMesh| -> BTreeSet<i32> {
        m.tags
            .iter()
            .filter(|t| t.part == "gable")
            .map(|t| t.wall)
            .collect()
    };
    assert_eq!(gables(&a.mesh), BTreeSet::from([1, 3]));
    assert_eq!(gables(&b.mesh), BTreeSet::from([1, 3]));
}

/// 1000 footprints times the 8 shapes in turn: closed, exact slopes, full cover.
#[test]
fn thousand_footprints_are_watertight_with_exact_slopes() {
    let (mut courtyards, mut changed, mut small, mut faces) = (0, 0, 0, 0);
    let mut worst = 0.0f64;
    for seed in 0..1000u64 {
        let (p, h) = footprint(seed);
        courtyards += h.len();
        let mut spec = BuildingSpec::preset(BuildingStyle::ALL[(seed / 8 % 9) as usize]);
        spec.storeys = spec.storeys.min(2);
        spec.roof.shape = shapes()[(seed % 8) as usize];
        let b = build_building(&p, &h, &spec).unwrap_or_else(|e| panic!("{seed}: {e}"));
        assert_eq!(b.mesh.open_edges(), 0, "seed {seed}");
        assert!(b.mesh.points.iter().all(|q| q.is_finite()), "seed {seed}");
        assert!(volume(&b.mesh) > 0.0);
        changed += usize::from(b.notes.iter().any(|n| n.contains("roof")));
        let mut loops = vec![vecs(&p)];
        if signed_area(&loops[0]) < 0.0 {
            loops[0].reverse();
        }
        for q in &h {
            let mut q = vecs(q);
            if signed_area(&q) > 0.0 {
                q.reverse();
            }
            loops.push(q);
        }
        let Ok(Some(plan)) = plan_roof(&loops, &spec.roof, 0) else {
            continue;
        };
        let s = &plan.surface;
        for (f, face) in s.faces.iter().enumerate() {
            let ring: Vec<DVec3> = face.ring.iter().map(|&i| s.points[i as usize]).collect();
            let flat: Vec<DVec2> = ring.iter().map(|p| p.truncate()).collect();
            let area = signed_area(&flat) / s.normal(f).z;
            faces += 1;
            small += usize::from(area < 0.01);
            if area > 0.01 {
                worst = worst.max((s.normal(f).z.acos().to_degrees() - face.slope_deg).abs());
            }
        }
    }
    println!(
        "courtyards {courtyards}, roofs changed {changed}, faces {faces}, under 0.01 m2 {small}, worst slope error {worst:.2e} deg"
    );
    assert!(courtyards > 150);
    assert!(worst < 0.5, "{worst}");
    assert!(changed < 20, "{changed}");
}

#[test]
fn ten_thousand_windows_are_cut_without_overlap() {
    let heads = [
        OpeningHead::Flat,
        OpeningHead::Segmental { rise: 0.15 },
        OpeningHead::Round,
        OpeningHead::Pointed { rise: 0.9 },
    ];
    let mut total = 0;
    for k in 0..16u32 {
        let mut spec = BuildingSpec::preset(BuildingStyle::OfficeBlock);
        spec.storeys = 20;
        let o = OpeningSpec {
            head: heads[k as usize % 4],
            ..OpeningSpec::window(1.0 + 0.1 * f64::from(k), 1.9, 0.7)
        };
        spec.upper = Some(o);
        spec.wall_thickness = 0.3;
        let b = build_building(&rect(30.0 + f64::from(k), 22.0), &[], &spec).unwrap();
        assert_eq!(b.mesh.open_edges(), 0);
        total += b.openings;
        // hole outlines from the reveal faces: inside their own storey and apart along the wall
        let m = &b.mesh;
        let mut boxes: BTreeMap<i32, [f64; 4]> = BTreeMap::new();
        let mut walls: BTreeMap<i32, i32> = BTreeMap::new();
        let along = |wall: i32, p: DVec3| if wall % 2 == 0 { p.x } else { p.y };
        let mut frame_front: BTreeMap<i32, f64> = BTreeMap::new();
        let depth = |wall: i32, p: DVec3| match wall {
            0 => p.y,
            1 => 30.0 + f64::from(k) - p.x,
            2 => 22.0 - p.y,
            _ => p.x,
        };
        for f in 0..m.face_count() {
            let t = m.tags[f];
            for &c in m.face(f) {
                let p = m.points[c as usize];
                if t.part == "reveal" {
                    let u = along(t.wall, p);
                    let e = boxes.entry(t.opening).or_insert([u, u, p.z, p.z]);
                    *e = [e[0].min(u), e[1].max(u), e[2].min(p.z), e[3].max(p.z)];
                    walls.insert(t.opening, t.wall);
                }
                if t.part == "frame" {
                    let d = frame_front.entry(t.opening).or_insert(f64::MAX);
                    *d = d.min(depth(t.wall, p));
                }
            }
        }
        assert_eq!(boxes.len(), b.openings);
        assert!(frame_front.values().all(|d| (d - 0.12).abs() < 1e-3));
        for wall in 0..4 {
            let list: Vec<[f64; 4]> = boxes
                .iter()
                .filter(|b| walls[b.0] == wall)
                .map(|b| *b.1)
                .collect();
            for (i, a) in list.iter().enumerate() {
                for c in &list[i + 1..] {
                    let apart = a[1] <= c[0] || c[1] <= a[0] || a[3] <= c[2] || c[3] <= a[2];
                    assert!(apart, "{a:?} {c:?}");
                }
            }
        }
    }
    println!("{total} openings");
    assert!(total >= 10_000, "{total}");
}

#[test]
fn arched_outlines_are_convex_and_keep_their_size() {
    for head in [
        OpeningHead::Flat,
        OpeningHead::Segmental { rise: 0.15 },
        OpeningHead::Round,
        OpeningHead::Pointed { rise: 0.87 },
        OpeningHead::Pointed { rise: 1.4 },
    ] {
        for (w, h) in [(1.0, 2.0), (0.6, 3.0), (2.4, 1.3)] {
            let p = opening_outline(5.0, 1.0, w, h, head, 12);
            let n = p.len();
            for i in 0..n {
                let (a, b, c) = (p[i], p[(i + 1) % n], p[(i + 2) % n]);
                assert!(
                    (b - a).perp_dot(c - b) > -1e-9,
                    "{head:?} {w} {h} corner {i} {p:?}"
                );
            }
            let (lo, hi) = p
                .iter()
                .fold((DVec2::MAX, DVec2::MIN), |(l, g), q| (l.min(*q), g.max(*q)));
            assert!(
                (hi - lo - DVec2::new(w, h)).length() < 1e-9,
                "{head:?} {w} {h} {}",
                hi - lo
            );
        }
    }
}

#[test]
fn every_preset_builds_closed_parts_on_many_plans() {
    let l = vec![
        [0.0, 0.0],
        [16.0, 0.0],
        [16.0, 7.0],
        [7.0, 7.0],
        [7.0, 15.0],
        [0.0, 15.0],
    ];
    let yard = vec![vec![[8.0, 8.0], [16.0, 8.0], [16.0, 16.0], [8.0, 16.0]]];
    for style in BuildingStyle::ALL {
        assert_eq!(BuildingStyle::from_name(style.name()), Some(style));
        let spec = BuildingSpec::preset(style);
        for (p, h) in [
            (rect(12.0, 8.0), vec![]),
            (l.clone(), vec![]),
            (rect(24.0, 24.0), yard.clone()),
            (rect(1.2, 0.9), vec![]),
        ] {
            let b = build_building(&p, &h, &spec).unwrap();
            assert_eq!(b.mesh.open_edges(), 0, "{style:?}");
            if p[1][0] > 2.0 {
                assert!(b.openings > 3, "{style:?}");
                assert!(
                    b.mesh.tags.iter().any(|t| t.part == "door_leaf"),
                    "{style:?}"
                );
            }
        }
    }
}

#[test]
fn ids_stay_when_storeys_are_added_and_uvs_are_metres() {
    let mut spec = BuildingSpec::preset(BuildingStyle::Townhouse);
    let ids = |b: &Building| -> BTreeMap<i32, Vec<u64>> {
        let mut out: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
        for f in 0..b.mesh.face_count() {
            if b.mesh.tags[f].part == "reveal" {
                let e = out.entry(b.mesh.tags[f].opening).or_default();
                e.extend(
                    b.mesh
                        .face(f)
                        .iter()
                        .map(|&c| b.mesh.points[c as usize].z.to_bits()),
                );
            }
        }
        out
    };
    let a = build_building(&rect(12.0, 9.0), &[], &spec).unwrap();
    spec.storeys += 2;
    let b = build_building(&rect(12.0, 9.0), &[], &spec).unwrap();
    let (ia, ib) = (ids(&a), ids(&b));
    assert!(ib.len() > ia.len());
    for (id, z) in &ia {
        assert_eq!(ib.get(id), Some(z));
    }
    // texture area equals surface area on every face
    for f in 0..a.mesh.face_count() {
        let uv: Vec<DVec2> = (a.mesh.starts[f]..a.mesh.starts[f + 1])
            .map(|k| {
                DVec2::new(
                    a.mesh.uvs[k as usize][0].into(),
                    a.mesh.uvs[k as usize][1].into(),
                )
            })
            .collect();
        let (s, t) = (a.mesh.area_vector(f).length() * 0.5, signed_area(&uv));
        assert!(
            (s - t).abs() < 1e-3 * s.max(1.0),
            "{:?}: {s} {t}",
            a.mesh.tags[f]
        );
    }
}

fn ground_polygons(rings: &[(Vec<[f64; 2]>, f32)]) -> GeoDetail {
    let mut g = GeoDetail::new();
    for (r, y) in rings {
        let ids: Vec<u32> = r
            .iter()
            .map(|c| g.add_point(Vec3::new(c[0] as f32, *y, -c[1] as f32)))
            .collect();
        g.add_polygon(&ids, &[], None, 0, false);
    }
    g.rebuild_edge_table();
    g
}

#[test]
fn graph_operator_reads_attributes_and_carries_them() {
    let shift = |x: f64, p: Vec<[f64; 2]>| -> Vec<[f64; 2]> {
        p.iter().map(|c| [c[0] + x, c[1]]).collect()
    };
    let mut g = ground_polygons(&[
        (rect(20.0, 18.0), 2.0),
        (
            vec![[7.0, 6.0], [13.0, 6.0], [13.0, 12.0], [7.0, 12.0]],
            2.0,
        ),
        (shift(1000.0, rect(10.0, 8.0)), 0.0),
    ]);
    for (name, kind) in [
        ("style", AttrType::InternedStr),
        ("storeys", AttrType::I32),
        ("owner", AttrType::I32),
    ] {
        g.ensure_attr(
            AttrDomain::Primitive,
            name,
            kind,
            AttrInterpRule::CopyParent,
        );
    }
    let barn = g.interner.intern("barn");
    if let Some(AttrColumn::InternedStr(c)) = g.prim_attrs.get_mut("style") {
        c.set(2, barn);
    }
    if let Some(AttrColumn::I32(c)) = g.prim_attrs.get_mut("storeys") {
        c.set(0, 3);
    }
    if let Some(AttrColumn::I32(c)) = g.prim_attrs.get_mut("owner") {
        c.set(0, 7);
        c.set(2, 9);
    }
    g.set_group_member(GroupDomain::Prim, "saved", 2, true);
    let params = BuildingShellParams {
        spec: BuildingSpec::preset(BuildingStyle::Villa),
        read_attributes: true,
    };
    let out = building_shell(&g, &params).unwrap();
    assert_eq!(out, building_shell(&g, &params).unwrap());
    let i32s = |n: &str| match &out.prim_attrs[n] {
        AttrColumn::I32(c) => c.to_vec(),
        _ => panic!(),
    };
    let (building, owner, storey) = (i32s("building_id"), i32s("owner"), i32s("storey"));
    assert_eq!(
        building.iter().copied().collect::<BTreeSet<_>>(),
        BTreeSet::from([0, 1])
    );
    for (f, b) in building.iter().enumerate() {
        assert_eq!(owner[f], if *b == 0 { 7 } else { 9 });
        assert_eq!(out.prim_groups["saved"].contains(f), *b == 1);
    }
    assert_eq!(
        storey
            .iter()
            .zip(&building)
            .filter(|x| *x.1 == 0)
            .map(|x| *x.0)
            .max(),
        Some(3)
    );
    // courtyard walls belong to loop 1
    assert!(i32s("wall_id").iter().any(|w| *w >= 1024));
    assert!(out.prim_groups["glass"].count_ones() > 0);
    let (lo, _) = out.bounding_box();
    assert!((lo.y + 0.5).abs() < 1e-4, "{lo}");
    // facing: the summed volume is positive in Y-up space
    let mut v = 0.0f64;
    let poly = out.to_polymesh();
    for f in &poly.faces {
        let p: Vec<DVec3> = f
            .verts
            .iter()
            .map(|&i| poly.positions[i as usize].as_dvec3())
            .collect();
        for w in p[1..].windows(2) {
            v += p[0].dot(w[0].cross(w[1])) / 6.0;
        }
    }
    assert!(v > 0.0);
}

#[test]
fn bad_input_gives_errors_that_name_the_fix() {
    let spec = BuildingSpec::default();
    let e = build_building(
        &[[0.0, 0.0], [5.0, 5.0], [5.0, 0.0], [0.0, 5.0]],
        &[],
        &spec,
    );
    assert!(
        matches!(
            e,
            Err(BuildingError::Outline(
                OffsetError::ZeroArea(_) | OffsetError::SelfIntersection { .. }
            ))
        ),
        "{e:?}"
    );
    assert!(build_building(&[], &[], &spec).is_err());
    assert!(build_building(&[[0.0, 0.0], [f64::NAN, 1.0], [2.0, 2.0]], &[], &spec).is_err());
    let e = build_building(
        &rect(9.0, 9.0),
        &[],
        &BuildingSpec {
            storeys: 0,
            ..spec.clone()
        },
    )
    .unwrap_err();
    assert!(e.to_string().contains("1 to 127"));
    let e = build_building(
        &rect(9.0, 9.0),
        &[],
        &BuildingSpec {
            reveal: f64::NAN,
            ..spec.clone()
        },
    );
    assert!(e.is_err());
    let e = build_building(
        &rect(9.0, 9.0),
        &[rect(1.0, 1.0).iter().map(|c| [c[0] + 50.0, c[1]]).collect()],
        &spec,
    );
    assert!(matches!(
        e,
        Err(BuildingError::Outline(OffsetError::HoleOutside(0)))
    ));
    let p = BuildingShellParams::default();
    assert_eq!(building_shell(&GeoDetail::new(), &p).unwrap().prim_count, 0);
    let mut wall = GeoDetail::new();
    let ids: Vec<u32> = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
        .iter()
        .map(|c: &[f32; 2]| wall.add_point(Vec3::new(c[0], c[1], 0.0)))
        .collect();
    wall.add_polygon(&ids, &[], None, 0, false);
    assert_eq!(building_shell(&wall, &p), Err(BuildingError::NoFootprint));
}

#[test]
fn city_parcels_become_shells() {
    use foreplay_core::city_blocks::Parcel;
    use foreplay_core::city_facade::{Detail, Style};
    let p = Parcel {
        id: 1,
        street: 0,
        footprint: [[0.0, 0.0], [12.0, 0.0], [12.0, 10.0], [0.0, 10.0]],
        entrance: Vec3::new(6.0, 0.0, 10.0),
        floors: 5,
        style: Style::Brick,
        detail: Detail::Near,
        seed: 1,
    };
    let (outline, spec) = BuildingSpec::from_parcel(&p);
    assert_eq!((spec.storeys, spec.entry_edge), (5, Some(2)));
    let b = build_building(&outline, &[], &spec).unwrap();
    assert_eq!(b.mesh.open_edges(), 0);
    let door: BTreeSet<i32> = b
        .mesh
        .tags
        .iter()
        .filter(|t| t.part == "door_leaf")
        .map(|t| t.wall)
        .collect();
    assert_eq!(door, BTreeSet::from([2]));
}

/// Speed: `cargo test --release -- --ignored building_speed --nocapture`.
#[test]
#[ignore = "timing"]
fn building_speed() {
    let mut times: Vec<f64> = Vec::new();
    for seed in 0..1000u64 {
        let (p, h) = footprint(seed);
        let mut loops = vec![vecs(&p)];
        loops.extend(h.iter().map(|q| vecs(q)));
        for (i, l) in loops.iter_mut().enumerate() {
            if (signed_area(l) > 0.0) != (i == 0) {
                l.reverse();
            }
        }
        let roof = BuildingRoof {
            shape: shapes()[(seed % 8) as usize],
            ..Default::default()
        };
        let t = std::time::Instant::now();
        let r = plan_roof(&loops, &roof, 0);
        if let Ok(Some(r)) = &r {
            let mut m = PartMesh::new();
            r.surface.add_covering(&mut m, 0.16, 0.16, &|w| w as i32);
            r.surface.add_trims(&mut m, 0.16, 0.16);
        }
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "roof with trims: median {:.3} ms, p95 {:.3} ms, max {:.3} ms",
        times[500], times[950], times[999]
    );
    let mut spec = BuildingSpec::preset(BuildingStyle::OfficeBlock);
    spec.storeys = 20;
    for _ in 0..3 {
        let t = std::time::Instant::now();
        let b = build_building(&rect(30.0, 22.0), &[], &spec).unwrap();
        println!(
            "20 floors, {} openings, {} faces: {:.2} ms",
            b.openings,
            b.mesh.face_count(),
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    let g = ground_polygons(&[(rect(30.0, 22.0), 0.0)]);
    let p = BuildingShellParams {
        spec,
        read_attributes: false,
    };
    let t = std::time::Instant::now();
    let out = building_shell(&g, &p).unwrap();
    println!(
        "same as graph operator, {} faces: {:.2} ms",
        out.prim_count,
        t.elapsed().as_secs_f64() * 1e3
    );
}

/// Picture of one building of each kind: set `BUILDING_PICTURE` to the output file (PPM).
#[test]
#[ignore = "writes a picture"]
fn building_picture() {
    use crate::pathtracer::*;
    let Ok(path) = std::env::var("BUILDING_PICTURE") else {
        return;
    };
    let num = |k: &str, d: f32| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let l_plan = vec![
        [0.0, 0.0],
        [13.0, 0.0],
        [13.0, 11.0],
        [7.0, 11.0],
        [7.0, 7.0],
        [0.0, 7.0],
    ];
    let front = |spec: BuildingSpec| BuildingSpec {
        entry_edge: Some(0),
        ..spec
    };
    let get = |s| front(BuildingSpec::preset(s));
    let mut office = get(BuildingStyle::OfficeBlock);
    office.storeys = 5;
    let rows: Vec<(Vec<[f64; 2]>, BuildingSpec, [f32; 3])> = vec![
        (
            rect(9.0, 14.0),
            get(BuildingStyle::Chapel),
            [0.62, 0.58, 0.50],
        ),
        (
            rect(10.0, 7.5),
            get(BuildingStyle::Cottage),
            [0.82, 0.78, 0.68],
        ),
        (
            rect(9.5, 10.0),
            get(BuildingStyle::Townhouse),
            [0.52, 0.25, 0.18],
        ),
        (
            rect(12.0, 10.0),
            get(BuildingStyle::CornerShop),
            [0.70, 0.55, 0.36],
        ),
        (rect(16.0, 12.0), office, [0.66, 0.68, 0.70]),
        (l_plan, get(BuildingStyle::Villa), [0.85, 0.66, 0.48]),
        (
            rect(11.0, 8.0),
            get(BuildingStyle::Farmhouse),
            [0.74, 0.72, 0.66],
        ),
        (
            rect(9.0, 13.0),
            get(BuildingStyle::Barn),
            [0.45, 0.13, 0.09],
        ),
        (
            rect(13.0, 9.0),
            get(BuildingStyle::Workshop),
            [0.50, 0.56, 0.58],
        ),
    ];
    let (from, to) = (num("FROM", 0.0) as usize, num("TO", 99.0) as usize);
    let mut mesh = crate::mesh::TriangulatedMesh::default();
    let mut materials: Vec<PathTracerPbrMaterial> = Vec::new();
    let mut x = 0.0f64;
    for (i, (p, spec, wall)) in rows.iter().enumerate() {
        if !(from..to).contains(&i) {
            continue;
        }
        let b = build_building(p, &[], spec).unwrap();
        println!(
            "{i}: {} faces, {} openings, {:?}",
            b.mesh.face_count(),
            b.openings,
            b.notes
        );
        let geo = crate::building_mesh::to_geo(&[(b.mesh, [x, 0.0, 0.0])]);
        x += p.iter().fold(0.0, |a: f64, c| a.max(c[0])) + 3.5;
        let t = geo.to_triangulated_mesh();
        let base = mesh.positions.len() as u32;
        let slot = materials.len() as u16;
        mesh.positions.extend(&t.positions);
        mesh.normals.extend(&t.normals);
        mesh.uvs.extend(&t.uvs);
        mesh.indices.extend(t.indices.iter().map(|k| k + base));
        mesh.material_slots
            .extend(t.material_slots.iter().map(|s| s + slot));
        let roof = [
            [0.20, 0.21, 0.24],
            [0.42, 0.17, 0.10],
            [0.17, 0.18, 0.21],
            [0.25, 0.25, 0.25],
            [0.3, 0.3, 0.3],
            [0.50, 0.22, 0.12],
            [0.33, 0.20, 0.13],
            [0.22, 0.22, 0.23],
            [0.32, 0.36, 0.38],
        ][i];
        let door = [
            [0.24, 0.12, 0.06],
            [0.10, 0.26, 0.22],
            [0.06, 0.10, 0.22],
            [0.10, 0.22, 0.14],
            [0.12, 0.12, 0.13],
            [0.16, 0.30, 0.22],
            [0.32, 0.10, 0.08],
            [0.70, 0.66, 0.58],
            [0.16, 0.24, 0.34],
        ][i];
        for c in [
            *wall,
            [0.7, 0.68, 0.64],
            [0.36, 0.34, 0.32],
            [0.80, 0.77, 0.70],
            [0.86, 0.85, 0.82],
            [0.05, 0.08, 0.10],
            door,
            roof,
            roof.map(|v| v * 0.8),
            [0.24, 0.25, 0.26],
            [0.42, 0.32, 0.22],
            [0.42, 0.26, 0.20],
            [0.13, 0.33, 0.24],
            [0.5, 0.5, 0.52],
        ] {
            materials.push(PathTracerPbrMaterial {
                base_color: Vec3::from_array(c),
                roughness: if c == [0.05, 0.08, 0.10] { 0.08 } else { 0.75 },
                ..Default::default()
            });
        }
    }
    // ground
    let base = mesh.positions.len() as u32;
    let w = x as f32;
    for (px, pz) in [
        (-400.0, 300.0),
        (w + 400.0, 300.0),
        (w + 400.0, -500.0),
        (-400.0, -500.0),
    ] {
        mesh.positions.push(Vec3::new(px, 0.0, pz));
        mesh.normals.push(Vec3::Y);
        mesh.uvs.push([0.0; 2]);
    }
    mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|k| k + base));
    mesh.material_slots.extend([materials.len() as u16; 4]);
    materials.push(PathTracerPbrMaterial {
        base_color: Vec3::new(0.30, 0.33, 0.24),
        roughness: 0.95,
        ..Default::default()
    });
    // sun, sky light and shadows by casting rays, four per pixel
    let bvh = SahBvh::build(&mesh);
    let sun = Vec3::new(-0.62, 0.72, 0.55).normalize();
    let (width, height) = (num("W", 1600.0) as usize, num("H", 520.0) as usize);
    let mid = w * 0.5 - 1.75;
    let eye = Vec3::new(mid + num("EX", 0.0), num("EY", 14.0), num("EZ", 60.0));
    let target = Vec3::new(mid + num("TX", 0.0), num("TY", 4.0), num("TZ", -5.0));
    let ahead = (target - eye).normalize();
    let right = ahead.cross(Vec3::Y).normalize();
    let up = right.cross(ahead);
    let zoom = (num("FOV", 22.0).to_radians() * 0.5).tan() / height as f32 * 2.0;
    let sky = |d: Vec3| {
        Vec3::new(0.62, 0.74, 0.88).lerp(Vec3::new(0.30, 0.48, 0.76), d.y.max(0.0).powf(0.6))
    };
    let shade = |o: Vec3, d: Vec3| -> Vec3 {
        let Some(h) = bvh.ray_closest(o, d, 1e-3, 1e5) else {
            return sky(d);
        };
        let t = h.triangle as usize;
        let p = [0, 1, 2].map(|k| mesh.positions[mesh.indices[t * 3 + k] as usize]);
        let mut n = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
        if n.dot(d) > 0.0 {
            n = -n;
        }
        let at = o + d * h.t + n * 2e-3;
        let base = materials[mesh.material_slots[mesh.indices[t * 3] as usize] as usize].base_color;
        let lit = n.dot(sun).max(0.0);
        let lit = if lit > 0.0 && bvh.ray_closest(at, sun, 1e-3, 1e4).is_none() {
            lit
        } else {
            0.0
        };
        let mut c = base
            * (Vec3::new(1.25, 1.15, 0.98) * lit
                + Vec3::new(0.34, 0.40, 0.50) * (0.75 + 0.25 * n.y));
        if materials[mesh.material_slots[mesh.indices[t * 3] as usize] as usize].roughness < 0.1 {
            let r = d - n * (2.0 * d.dot(n));
            c += sky(r) * (0.12 + 0.5 * (1.0 + d.dot(n)).powi(4));
        }
        c
    };
    use rayon::prelude::*;
    let px: Vec<u8> = (0..width * height)
        .into_par_iter()
        .flat_map_iter(|i| {
            let mut c = Vec3::ZERO;
            for (dx, dy) in [
                (0.125, 0.375),
                (0.375, 0.875),
                (0.625, 0.125),
                (0.875, 0.625),
            ] {
                let x = ((i % width) as f32 + dx - width as f32 * 0.5) * zoom;
                let y = (height as f32 * 0.5 - (i / width) as f32 - dy) * zoom;
                c += shade(eye, (ahead + right * x + up * y).normalize()) * 0.25;
            }
            c.to_array()
                .map(|v| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8)
        })
        .collect();
    let mut data = format!("P6 {width} {height} 255\n").into_bytes();
    data.extend(px);
    std::fs::write(path, data).unwrap();
}

/// Openings at chosen places: overlapping columns on two storeys, both winding directions, a
/// stair hole in the upper floor and a gable that stops flush against a neighbour.
#[test]
fn placed_openings_stair_hole_and_flush_gable() {
    use crate::building_openings::OpeningSpec;
    use crate::building_shell::PlacedOpening;
    let put = |edge, storey, along, spec| PlacedOpening {
        wall: (0, edge),
        storey,
        along,
        spec,
    };
    let win = OpeningSpec::window;
    let mut spec = BuildingSpec {
        storeys: 2,
        placed: vec![
            put(0, 0, 3.0, win(2.4, 1.4, 0.8)),
            put(0, 1, 2.0, win(0.9, 1.4, 0.8)),
            put(0, 1, 3.6, win(0.9, 1.4, 0.8)),
            put(0, 0, 6.5, OpeningSpec::door(1.0, 2.1)),
            put(1, 1, 2.5, win(0.9, 1.4, 0.8)),
            // meets the first one and is refused
            put(0, 0, 3.5, win(0.9, 1.4, 0.8)),
        ],
        floor_holes: vec![(1, vec![[4.0, 2.0], [5.0, 2.0], [5.0, 5.0], [4.0, 5.0]])],
        ..BuildingSpec::preset(BuildingStyle::Cottage)
    };
    let ccw = [[0.0, 0.0], [9.0, 0.0], [9.0, 6.0], [0.0, 6.0]];
    let plain = build_building(&ccw, &[], &spec).unwrap();
    assert_eq!(plain.mesh.open_edges(), 0);
    assert_eq!(plain.notes.len(), 1, "{:?}", plain.notes);
    let floor_area = |b: &Building| -> f64 {
        (0..b.mesh.face_count())
            .filter(|&f| b.mesh.tags[f].part == "floor" && b.mesh.tags[f].storey == 1)
            .map(|f| b.mesh.area_vector(f).z.max(0.0) * 0.5)
            .sum()
    };
    let t = 2.0 * plain.wall_thickness;
    assert!((floor_area(&plain) - ((9.0 - t) * (6.0 - t) - 3.0)).abs() < 1e-6);
    // the same edge given the other way round puts its openings in the same places
    let cw = [[9.0, 0.0], [0.0, 0.0], [0.0, 6.0], [9.0, 6.0]];
    for p in &mut spec.placed {
        if p.wall.1 == 0 {
            p.along = 9.0 - p.along;
        }
    }
    spec.placed.retain(|p| p.wall.1 == 0);
    let other = build_building(&cw, &[], &spec).unwrap();
    assert_eq!(other.mesh.open_edges(), 0);
    let panes = |b: &Building| -> Vec<[i64; 3]> {
        let mut v: Vec<[i64; 3]> = (0..b.mesh.face_count())
            .filter(|&f| b.mesh.tags[f].part == "pane" && b.mesh.area_vector(f).y < -0.1)
            .map(|f| {
                let r = b.mesh.face(f);
                let c =
                    r.iter().map(|&i| b.mesh.points[i as usize]).sum::<DVec3>() / r.len() as f64;
                [c.x, c.y, c.z].map(|x| (x * 1e4).round() as i64)
            })
            .collect();
        v.sort_unstable();
        v
    };
    assert_eq!(panes(&plain), panes(&other));
    // flush gable
    spec.roof.flush = vec![(0, 3)];
    let flush = build_building(&ccw, &[], &spec).unwrap();
    let west = |b: &Building| {
        (0..b.mesh.face_count())
            .filter(|&f| b.mesh.tags[f].part == "roof_top")
            .flat_map(|f| b.mesh.face(f).to_vec())
            .map(|i| b.mesh.points[i as usize].x)
            .fold(f64::MAX, f64::min)
    };
    assert!(west(&flush).abs() < 1e-9);
    assert!(west(&plain) < -0.2);
}

#[test]
fn mouldings_are_cut_into_stones_with_one_round_each_corner() {
    use crate::building_trim::stone_paths;
    let p = |x: f64, z: f64| DVec3::new(x, 0.0, z);
    let path = [p(0.0, -8.0), p(0.0, 0.0), p(7.3, 0.0), p(7.3, -8.0)];
    let stones = stone_paths(&path, 0.9, 0.004);
    let len = |s: &Vec<DVec3>| s.windows(2).map(|w| w[0].distance(w[1])).sum::<f64>();
    assert_eq!(stones.iter().filter(|s| s.len() == 3).count(), 2);
    assert!(stones.iter().all(|s| (0.6..1.2).contains(&len(s))));
    // they cover the path but for the joints, in order
    let total: f64 = stones.iter().map(len).sum();
    assert!((total + 0.004 * (stones.len() - 1) as f64 - 23.3).abs() < 1e-9);
    for w in stones.windows(2) {
        assert!((w[0].last().unwrap().distance(w[1][0]) - 0.004).abs() < 1e-9);
    }
}

#[test]
fn cutting_a_sheet_to_cells_keeps_its_area() {
    use crate::building_pieces::PieceMesh;
    use crate::building_trim::{cut_to_cells, soft_box};
    let area = |m: &PieceMesh| -> f64 {
        let at = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
        m.indices
            .chunks_exact(3)
            .map(|t| (at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0])).length() * 0.5)
            .sum()
    };
    let sheet = soft_box(
        DVec3::new(-1.0, 0.5, 0.0),
        DVec3::new(2.5, 3.1, 0.02),
        0.002,
    );
    let cell = DVec3::new(0.6, 0.45, 0.6);
    let panels = cut_to_cells(&sheet, cell);
    assert_eq!(panels.len(), 6 * 6);
    assert!((panels.iter().map(area).sum::<f64>() - area(&sheet)).abs() < 1e-3);
    for p in &panels {
        for k in 0..3 {
            let v = p.vertices.iter().map(|v| f64::from(v.pos[k]));
            let (lo, hi) = (
                v.clone().fold(f64::MAX, f64::min),
                v.fold(f64::MIN, f64::max),
            );
            assert!(hi - lo < cell[k] + 1e-5);
        }
    }
}
