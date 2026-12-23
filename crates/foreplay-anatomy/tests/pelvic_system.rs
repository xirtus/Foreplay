use foreplay_anatomy::pelvic_system::{PelvicSex, with_pelvic_system};
use foreplay_anatomy::{AnatomyDna, generate_anatomy};

#[test]
fn pelvic_slice_appends_validated_tissue_and_is_deterministic() {
    let a = generate_anatomy(&AnatomyDna::default()).unwrap();
    for (sex, tets, verts, skin, tris, n_groups) in [
        (
            PelvicSex::Female,
            552usize,
            244usize,
            72usize,
            112usize,
            7usize,
        ),
        (PelvicSex::Male, 456, 196, 32, 48, 13),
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
