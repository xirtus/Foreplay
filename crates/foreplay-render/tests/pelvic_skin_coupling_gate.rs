// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! GPU gate: the foreplay-people external pelvic layer (PelvicAnatomy) is
//! embedded, via `GennyCharacter::embed_mesh`, into a sliced anatomy asset
//! (with_pelvic_system) and receives that tet tissue's correction. Activating
//! the canal-wall group must move those external vertices and contract the
//! introitus aperture. Skips when no wgpu adapter exists.

use foreplay_anatomy::pelvic_system::{PelvicSex, with_pelvic_system};
use foreplay_people::{Person, PersonRecipe};
use foreplay_render::anatomy::{GennyCharacter, GennyConfig, PelvicSkinCoupling};

fn main_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pelvic skin coupling gate"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .ok()?;
    Some((device, queue))
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[test]
fn activation_moves_the_foreplay_people_external_pelvic_layer() {
    let Some((device, queue)) = main_device() else {
        eprintln!("skipping pelvic skin coupling gate: no wgpu adapter");
        return;
    };
    let mut person = Person::new(&PersonRecipe::woman(3, 1.66, 60.0)).unwrap();
    let (asset, summary) = with_pelvic_system(&person.anatomy, PelvicSex::Female).unwrap();
    let group_count = asset.tissue_group_names().len();
    let old_tet_verts = person.anatomy.tet_positions().len();
    // opt-in: the person's anatomy now owns the pelvic tissue slice.
    person.anatomy = asset.clone();
    let mut genny = GennyCharacter::with_config(&device, asset, &GennyConfig::pelvic()).unwrap();
    genny.settle(&device, &queue, 1.0).unwrap();

    let layer = person.pelvic.place(&person.rest_skin()).0;
    let coupling = PelvicSkinCoupling::embed(&genny, &layer, 0.05);
    let emb = coupling.embedding();
    let new_bound = emb
        .cage_vertices
        .iter()
        .filter(|t| t.iter().any(|v| *v as usize >= old_tet_verts))
        .count();
    eprintln!(
        "external layer {} vertices; embedded into new pelvic tets: {}",
        layer.len(),
        new_bound
    );
    let cage = genny.read_cage(&device, &queue).unwrap();
    let base = coupling.corrected_layer(&genny, &cage, &layer);

    let mut act = vec![0.0f32; group_count];
    act[summary.group_base as usize] = 1.0; // canal wall (contractile)
    for g in summary.group_base + 2..summary.group_base + 6 {
        act[g as usize] = 1.0;
    }
    for _ in 0..60 {
        genny
            .step(
                &device,
                &queue,
                &foreplay_anatomy::pose::PoseSpec::rest(),
                &act,
                1.0 / 60.0,
            )
            .unwrap();
    }
    let cage = genny.read_cage(&device, &queue).unwrap();
    let after = coupling.corrected_layer(&genny, &cage, &layer);
    // End-to-end through the product API: the normal Person render mesh with
    // its external pelvic layer corrected and normals recomputed.
    let visible = coupling.corrected_mesh(&genny, &cage, &person, &person.rest_skin());
    let start = visible.positions.len() - layer.len();
    for i in 0..layer.len() {
        let (a, b) = (visible.positions[start + i], after[i]);
        assert!(
            (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs() < 1e-6,
            "corrected_mesh / corrected_layer drift at {i}"
        );
    }
    assert!(visible.normals[start..].iter().all(|n| {
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        n.iter().all(|v| v.is_finite()) && (l - 1.0).abs() < 1e-3
    }));
    assert!(
        visible
            .indices
            .iter()
            .all(|i| (*i as usize) < visible.positions.len())
    );

    let disp: Vec<f32> = after.iter().zip(&base).map(|(a, b)| dist(*a, *b)).collect();
    let max = disp.iter().cloned().fold(0.0f32, f32::max);
    let mean = disp.iter().sum::<f32>() / disp.len() as f32;
    eprintln!("external layer displacement after activation: max {max:.5} m mean {mean:.6} m");

    // Introitus aperture: lateral spread of the external vertices around the
    // introitus centre (derived from the Genny pubis height, same landmark
    // the pelvic layer uses).
    let h = person.rest_height();
    let mut y0 = 0.0f32;
    let mut n = 0.0f32;
    for name in ["pubis.L", "pubis.R"] {
        if let Some(i) = foreplay_anatomy::pose::bone_index(&person.anatomy, name) {
            y0 += person.anatomy.bones()[i].tail[1];
            n += 1.0;
        }
    }
    let y_int = y0 / n - 0.0205 * h;
    let band =
        |q: [f32; 3]| q[1] > y_int - 0.004 * h && q[1] < y_int + 0.004 * h && q[0].abs() < 0.01 * h;
    let spread = |ps: &[[f32; 3]]| -> f32 {
        let mut xs: Vec<f32> = ps.iter().filter(|q| band(**q)).map(|q| q[0]).collect();
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        xs.last().copied().unwrap_or(0.0) - xs.first().copied().unwrap_or(0.0)
    };
    let s0 = spread(&base);
    let s1 = spread(&after);
    let band_idx: Vec<usize> = base
        .iter()
        .enumerate()
        .filter(|(_, q)| band(**q))
        .map(|(i, _)| i)
        .collect();
    // Fixed-band, outlier-robust aperture metric: mean |x| of the external
    // vertices around the introitus. (Raw max-min x-span is outlier-sensitive.)
    let mean_abs = |ps: &[[f32; 3]]| -> f32 {
        band_idx.iter().map(|&i| ps[i][0].abs()).sum::<f32>() / band_idx.len() as f32
    };
    let a0 = mean_abs(&base);
    let a1 = mean_abs(&after);
    let mut bdisp: Vec<f32> = band_idx.iter().map(|&i| disp[i]).collect();
    bdisp.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!(
        "band verts {}; |x| mean rest {:.5} -> active {:.5}; band disp median {:.5} max {:.5}; band new-tet emb {}",
        band_idx.len(),
        a0,
        a1,
        bdisp[bdisp.len() / 2],
        bdisp.last().copied().unwrap_or(0.0),
        band_idx
            .iter()
            .filter(|&&i| emb.cage_vertices[i]
                .iter()
                .any(|v| *v as usize >= old_tet_verts))
            .count()
    );
    eprintln!("introitus raw x-span: rest {s0:.5} -> active {s1:.5} (outlier-sensitive)");
    eprintln!(
        "introitus mean |x| aperture: rest {a0:.5} -> active {a1:.5} (ratio {:.4})",
        a1 / a0
    );

    assert!(max > 5e-4, "external layer did not move enough: {max} m");
    assert!(s0 > 0.002, "introitus band not found ({s0})");
    // After the real cut (pass 2) the fixed band also contains the throat
    // lining fan, which dilutes the mean-|x| shift; the rim itself still
    // couples (opening gate ring ratios). 4% is the recalibrated floor.
    assert!(
        a1 < a0 * 0.96,
        "introitus aperture did not shrink by 4%: {a0} -> {a1}"
    );
}
