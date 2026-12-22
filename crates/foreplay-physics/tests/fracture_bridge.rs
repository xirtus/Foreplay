// SPDX-License-Identifier: MPL-2.0
//! Authored fracture levels and clusters drive the run-time hierarchy.

use bevy_math::Vec3;
use foreplay_core::destruction_support::SupportHierarchyDesc;
use foreplay_physics::chaos_fracture::{
    BlastSolverReport, BlastStressSettings, BlastSupportHierarchy,
};
use foreplay_polyamour::fracture_asset::{FractureMaterial, FractureRecipe, box_geo};
use foreplay_polyamour::fracture_levels::{ClusterSpec, FractureLevel, FractureTree};

fn wall(levels: Vec<FractureLevel>, clusters: Option<ClusterSpec>) -> SupportHierarchyDesc {
    let recipe = FractureRecipe {
        levels,
        clusters,
        ..FractureRecipe::new(3, FractureMaterial::concrete(), 1)
    };
    let geo = box_geo(Vec3::new(0.0, 0.0, -0.15), Vec3::new(2.0, 2.0, 0.15));
    FractureTree::build(&geo, &recipe)
        .unwrap()
        .support_desc(Some(0.001))
}

/// The same leaves and bonds directly under the whole object.
fn flat(desc: &SupportHierarchyDesc) -> SupportHierarchyDesc {
    let mut out = desc.clone();
    let inner: std::collections::BTreeSet<u32> =
        desc.chunks.iter().filter_map(|c| c.parent).collect();
    out.chunks.retain(|c| c.id == 0 || !inner.contains(&c.id));
    for c in &mut out.chunks[1..] {
        c.parent = Some(0);
    }
    out
}

/// Raise a push on the leaf nearest to `at` until the first bond breaks.
fn first_hit(desc: &SupportHierarchyDesc, at: Vec3) -> (BlastSupportHierarchy, BlastSolverReport) {
    let start =
        BlastSupportHierarchy::from_support_desc(desc, BlastStressSettings::default()).unwrap();
    assert_eq!(start.active_count(), 1);
    let target = start
        .nodes
        .values()
        .filter(|n| n.children.is_empty())
        .min_by(|a, b| a.centroid.distance(at).total_cmp(&b.centroid.distance(at)))
        .unwrap()
        .id;
    let mut force = 1.0e3;
    while force < 1.0e10 {
        let mut b = start.clone();
        b.add_external_force(target, Vec3::new(0.0, 0.0, -force));
        let r = b.solve_stress_and_fracture();
        if !r.broken_bonds.is_empty() {
            return (b, r);
        }
        force *= 1.1;
    }
    panic!("nothing ever broke");
}

#[test]
fn first_hit_opens_only_the_coarse_level() {
    let desc = wall(
        (0..3)
            .map(|seed| FractureLevel {
                sites: 5,
                ratio: 1.0,
                seed,
            })
            .collect(),
        None,
    );
    for at in [Vec3::new(1.0, 1.0, 0.15), Vec3::new(0.3, 1.7, 0.15)] {
        let (tree, report) = first_hit(&desc, at);
        let (plain, _) = first_hit(&flat(&desc), at);
        eprintln!(
            "active: {} against {} flat, {} promotions",
            tree.active_count(),
            plain.active_count(),
            report.promotions.len()
        );
        assert_eq!(plain.active_count(), 125);
        assert!(tree.active_count() > 1 && tree.active_count() * 5 <= plain.active_count());
        // Active chunks hold the whole mass exactly once.
        let mass: f32 = tree
            .nodes
            .values()
            .filter(|n| n.active_chunk)
            .map(|n| n.mass_kg)
            .sum();
        assert!((mass / 2880.0 - 1.0).abs() < 1e-4, "{mass}");
    }
}

#[test]
fn clusters_make_the_parent_layer() {
    let level = FractureLevel {
        sites: 300,
        ratio: 1.0,
        seed: 1,
    };
    let desc = wall(
        vec![level],
        Some(ClusterSpec {
            size: 0.8,
            detach: 0.05,
            ..ClusterSpec::default()
        }),
    );
    let (tree, _) = first_hit(&desc, Vec3::new(1.0, 1.0, 0.15));
    eprintln!("active: {} of 300 pieces", tree.active_count());
    assert!(tree.active_count() > 1 && tree.active_count() * 5 <= 300);
}

#[test]
fn quiet_wall_stays_whole_and_bad_documents_are_refused() {
    let desc = wall(vec![FractureLevel::default(); 2], None);
    let mut h =
        BlastSupportHierarchy::from_support_desc(&desc, BlastStressSettings::default()).unwrap();
    let r = h.solve_stress_and_fracture();
    assert!(r.broken_bonds.is_empty() && r.detached_islands.is_empty());
    assert_eq!(h.active_count(), 1);
    let mut bad = desc;
    bad.bonds[0].b = 9999;
    assert!(
        BlastSupportHierarchy::from_support_desc(&bad, BlastStressSettings::default()).is_err()
    );
}
