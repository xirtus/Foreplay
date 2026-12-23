use foreplay_anatomy::pelvic_system::{PelvicSex, with_pelvic_system};
use foreplay_anatomy::{AnatomyDna, generate_anatomy};

#[test]
fn pelvic_slice_appends_validated_tissue_and_is_deterministic() {
    let a = generate_anatomy(&AnatomyDna::default()).unwrap();
    for (sex, tets, verts, skin, tris, n_groups) in [
        (
            PelvicSex::Female,
            1440usize,
            656usize,
            72usize,
            112usize,
            19usize,
        ),
        (PelvicSex::Male, 1032, 460, 32, 48, 21),
    ] {
        let (p, s) = with_pelvic_system(&a, sex).expect("pelvic slice validates");
        assert_eq!(s.group_base as usize, a.tissue_group_names().len());
        assert_eq!(s.new_tets, tets);
        assert_eq!(s.new_tet_vertices, verts);
        assert_eq!(s.new_skin_vertices, skin);
        assert_eq!(s.new_skin_triangles, tris);
        assert_eq!(p.tetrahedra().len(), a.tetrahedra().len() + tets);
        assert_eq!(p.tet_positions().len(), a.tet_positions().len() + verts);
        assert_eq!(p.rest_positions().len(), a.rest_positions().len() + skin);
        assert_eq!(
            p.tissue_group_names().len(),
            a.tissue_group_names().len() + n_groups
        );
        assert_eq!(p.tissue_group_names().len(), 17 + n_groups);
        // New tets use only the appended group ids.
        let n0 = a.tetrahedra().len();
        assert!(
            p.tet_groups()[n0..]
                .iter()
                .all(|g| *g >= s.group_base && *g < (17 + n_groups) as u32)
        );
        assert!(p.tet_groups()[..n0].iter().all(|g| *g < s.group_base));
        // Determinism: the second build is canonically identical.
        let (q, _) = with_pelvic_system(&a, sex).unwrap();
        assert_eq!(p.serialize(), q.serialize());
        // The base asset is untouched and its counts unchanged.
        assert_eq!(a.tetrahedra().len(), 1096);
        assert_eq!(a.tissue_group_names().len(), 17);
        if sex == PelvicSex::Female {
            // A real open tube, not a capped dimple: the lumen wall has two
            // open boundary loops (introitus + apex) and inner triangles.
            let mut edges = std::collections::HashMap::new();
            let sv = a.rest_positions().len();
            for t in &p.skin_triangles()[a.skin_triangles().len()..] {
                for k in 0..3 {
                    let (x, y) = (t[k] - sv as u32, t[(k + 1) % 3] - sv as u32);
                    *edges
                        .entry(if x < y { (x, y) } else { (y, x) })
                        .or_insert(0u32) += 1;
                }
            }
            assert_eq!(
                edges.values().filter(|c| **c == 1).count(),
                32,
                "four 8-edge open rims (canal + anal)"
            );
            assert!(edges.values().all(|c| *c <= 2));
            // Every appended skin vertex is embedded in a new tet by a
            // unit barycentric (proved by validate() too).
            for (i, b) in p.skin_bindings()[a.skin_bindings().len()..]
                .iter()
                .enumerate()
            {
                assert!((b.bary.iter().sum::<f32>() - 1.0).abs() < 1e-4, "skin {i}");
                assert!(b.tet as usize >= n0, "lumen skin binds to appended tets");
            }
        } else {
            assert_eq!(p.rest_positions().len(), a.rest_positions().len() + 32);
        }
    }
}

fn tet_svol(p: [[f32; 3]; 4]) -> f32 {
    let e = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let (a, b, c) = (e(p[1], p[0]), e(p[2], p[0]), e(p[3], p[0]));
    (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]))
        / 6.0
}

#[test]
fn male_shaft_distributed_bend_is_anchored_finite_and_moves() {
    use foreplay_anatomy::pelvic_system::{SHAFT_MAX_BEND_RADIANS, shaft_control};
    let a = generate_anatomy(&AnatomyDna::default()).unwrap();
    let (p, _) = with_pelvic_system(&a, PelvicSex::Male).unwrap();
    let ctrl = shaft_control(&p).expect("male shaft control");
    assert!(ctrl.vertices.len() > 100);
    assert!(ctrl.length > 0.05);
    let rest: Vec<[f32; 3]> = p
        .tet_positions()
        .iter()
        .map(|v| [v[0], v[1], v[2]])
        .collect();

    let mut id = rest.clone();
    ctrl.bend(&mut id, 0.0);
    assert_eq!(id, rest, "control 0 must be identity");

    for c in [-1.0f32, 0.5, 1.0] {
        let mut pos = rest.clone();
        ctrl.bend(&mut pos, c);
        assert!(pos.iter().all(|q| q.iter().all(|v| v.is_finite())));
        // Anchored root: vertices at t=0 do not move.
        let root_move = ctrl
            .vertices
            .iter()
            .filter(|(_, t)| *t < 1e-6)
            .map(|&(v, _)| {
                let a = rest[v as usize];
                let b = pos[v as usize];
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
            })
            .fold(0.0f32, f32::max);
        assert!(
            root_move < 1e-6,
            "root ring moved {root_move} at control {c}"
        );
        // Distal end definitely moves.
        let g0 = ctrl.glans_center(&rest).unwrap();
        let g1 = ctrl.glans_center(&pos).unwrap();
        let gd =
            ((g0[0] - g1[0]).powi(2) + (g0[1] - g1[1]).powi(2) + (g0[2] - g1[2]).powi(2)).sqrt();
        assert!(gd > 0.01, "glans moved only {gd} at control {c}");
        // Progressive: mean displacement grows with distance along the shaft.
        let mut bins = [0.0f32; 5];
        let mut bn = [0u32; 5];
        for &(v, t) in &ctrl.vertices {
            let b = ((t * 5.0) as usize).min(4);
            let a = rest[v as usize];
            let q = pos[v as usize];
            bins[b] +=
                ((a[0] - q[0]).powi(2) + (a[1] - q[1]).powi(2) + (a[2] - q[2]).powi(2)).sqrt();
            bn[b] += 1;
        }
        for b in 0..5 {
            if bn[b] > 0 {
                bins[b] /= bn[b] as f32;
            }
        }
        for b in 1..5 {
            assert!(
                bins[b] >= bins[b - 1] - 1e-6,
                "bend not progressive: bins {bins:?} at control {c}"
            );
        }
        // No glans flip: positive signed tet volumes everywhere, and the glans
        // direction from the pivot rotated by at most the max bend angle.
        for t in p.tetrahedra() {
            let q = t.map(|i| pos[i as usize]);
            assert!(tet_svol(q) > 0.0, "tet inverted after bend {c}");
        }
        let d = [
            g1[0] - ctrl.pivot[0],
            g1[1] - ctrl.pivot[1],
            g1[2] - ctrl.pivot[2],
        ];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let cosang = (d[0] * ctrl.axis[0] + d[1] * ctrl.axis[1] + d[2] * ctrl.axis[2]) / l;
        let angle = cosang.clamp(-1.0, 1.0).acos();
        assert!(
            angle <= SHAFT_MAX_BEND_RADIANS.abs() * 1.05,
            "glans direction flipped or over-bent: angle {angle} at {c}"
        );
    }
}

#[test]
fn canonical_pelvic_muscle_lofts_are_appended_with_attachments_and_pins() {
    let a = generate_anatomy(&AnatomyDna::default()).unwrap();
    for sex in [PelvicSex::Female, PelvicSex::Male] {
        let (p, _) = with_pelvic_system(&a, sex).unwrap();
        assert_eq!(p.muscle_pair_names().len(), a.muscle_pair_names().len() + 4);
        assert_eq!(p.muscle_groups().len(), a.muscle_groups().len() + 8);
        assert_eq!(p.muscle_groups().len(), p.muscle_pair_names().len() * 2);
        assert_eq!(
            p.muscle_vertices().len(),
            a.muscle_vertices().len() + 8 * 26
        );
        assert_eq!(
            p.muscle_triangles().len(),
            a.muscle_triangles().len() + 8 * 48
        );
        assert_eq!(p.attachments().len(), a.attachments().len() + 8 * 2);
        assert_eq!(p.pins().len(), a.pins().len() + 8 * 2);
        let guides = if matches!(sex, PelvicSex::Female) {
            208
        } else {
            120
        };
        assert_eq!(
            p.muscle_fibers().len(),
            a.muscle_fibers().len() + guides + 8
        );
        // Names are the four expected bilateral pairs, new groups last.
        let new_names: Vec<String> = p.muscle_pair_names()[a.muscle_pair_names().len()..]
            .iter()
            .map(|n| {
                let end = n.iter().position(|b| *b == 0).unwrap_or(32);
                String::from_utf8(n[..end].to_vec()).unwrap()
            })
            .collect();
        assert_eq!(
            new_names,
            [
                "bulbospongiosus",
                "ischiocavernosus",
                "levator_ani",
                "transverse_perineal"
            ]
        );
        for (i, g) in p.muscle_groups()[a.muscle_groups().len()..]
            .iter()
            .enumerate()
        {
            assert!(g.rest_volume_m3 > 0.0);
            assert_eq!(g.pair as usize, a.muscle_pair_names().len() + i / 2);
            assert_eq!(g.side, (i % 2) as u32);
            assert!(g.fiber_count >= 1);
            // Attachment kinds and pin linkage.
            let ao = &p.attachments()[g.origin_attachment as usize];
            let ai = &p.attachments()[g.insertion_attachment as usize];
            assert_eq!(ao.kind, 0);
            assert_eq!(ai.kind, 1);
            assert_eq!(ao.muscle_group as usize, a.muscle_groups().len() + i);
            assert_eq!(ai.muscle_group as usize, a.muscle_groups().len() + i);
            let op = p
                .pins()
                .iter()
                .find(|q| q.muscle_group == g.pair * 2 + g.side && q.kind == 0);
            assert!(op.is_some());
        }
        // Every new pinned muscle vertex is an origin/insertion cap centre.
        let new_mv = &p.muscle_vertices()[a.muscle_vertices().len()..];
        let pinned = new_mv.iter().filter(|v| v.flags & 1 != 0).count();
        assert_eq!(pinned, 16);
    }
    // deterministic
    let (q1, _) = with_pelvic_system(&a, PelvicSex::Female).unwrap();
    let (q2, _) = with_pelvic_system(&a, PelvicSex::Female).unwrap();
    assert_eq!(q1.serialize(), q2.serialize());
}

#[test]
fn canonical_muscle_rows_map_to_solver_tet_groups_where_they_exist() {
    use foreplay_anatomy::pelvic_system::{
        pelvic_group_named, pelvic_muscle_solver_activation_map,
    };
    let a = generate_anatomy(&AnatomyDna::default()).unwrap();
    let (f, sf) = with_pelvic_system(&a, PelvicSex::Female).unwrap();
    let map = pelvic_muscle_solver_activation_map(&f);
    assert_eq!(
        map.len(),
        4,
        "female: bulbospongiosus L/R + levator_ani L/R"
    );
    for &(mi, tg) in &map {
        let g = f.muscle_groups()[mi as usize];
        assert!(g.pair as usize >= a.muscle_pair_names().len());
        let nm =
            foreplay_anatomy::soa::fixed_name_str(&f.muscle_pair_names()[g.pair as usize]).unwrap();
        let want = match (nm, g.side) {
            ("bulbospongiosus", 0) => "pelvic_bulbospongiosus_l",
            ("bulbospongiosus", 1) => "pelvic_bulbospongiosus_r",
            ("levator_ani", 0) => "pelvic_levator_l",
            ("levator_ani", 1) => "pelvic_levator_r",
            _ => unreachable!(),
        };
        assert_eq!(pelvic_group_named(&f, want), Some(tg));
        let _ = sf;
    }
    // named targets exist and actually own tets
    assert!(pelvic_group_named(&f, "pelvic_bulbospongiosus_l").is_some());
    assert!(pelvic_group_named(&f, "pelvic_levator_r").is_some());
    assert!((0..f.tetrahedra().len()).any(|i| f.tet_groups()[i] == map[0].1));
    // male canonical rows are not mapped (no male sleeve tet group yet)
    let (m, _) = with_pelvic_system(&a, PelvicSex::Male).unwrap();
    assert!(pelvic_muscle_solver_activation_map(&m).is_empty());
    assert!(pelvic_group_named(&m, "pelvic_foreskin").is_some());
    assert!(pelvic_group_named(&m, "pelvic_glans").is_some());
}
