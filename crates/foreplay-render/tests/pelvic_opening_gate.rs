// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! GPU gate for the optional pelvic tissue slice: activating the canal-wall
//! group through the ordinary GennyCharacter VBD path must contract the
//! lumen ring radii by at least 5 % (measured on the skin bound to the new
//! tets). Skips cleanly when no wgpu adapter exists (e.g. CI without GPU).

use foreplay_anatomy::pelvic_system::{PelvicSex, with_pelvic_system};
use foreplay_anatomy::{AnatomyDna, generate_anatomy};
use foreplay_render::anatomy::{GennyCharacter, GennyConfig};

fn ring_radius(skin: &[[f32; 3]], base: usize, k: usize, ns: usize) -> f32 {
    let ring = &skin[base + k * ns..base + (k + 1) * ns];
    let n = ring.len() as f32;
    let c = ring.iter().fold([0.0f32; 3], |a, p| {
        [a[0] + p[0] / n, a[1] + p[1] / n, a[2] + p[2] / n]
    });
    ring.iter()
        .map(|p| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt())
        .sum::<f32>()
        / n
}

#[test]
fn pelvic_canal_contracts_more_than_five_percent_under_activation() {
    let instance = wgpu::Instance::default();
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    })) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipping pelvic gate: no wgpu adapter ({e:?})");
            return;
        }
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pelvic gate"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("device");
    let base = generate_anatomy(&AnatomyDna::default()).unwrap();
    let old_skin = base.rest_positions().len();
    let (asset, summary) = with_pelvic_system(&base, PelvicSex::Female).unwrap();
    let group_count = asset.tissue_group_names().len();
    let mut genny = GennyCharacter::with_config(&device, asset, &GennyConfig::pelvic()).unwrap();
    genny.settle(&device, &queue, 1.0).unwrap();
    let skin = genny.read_skin(&device, &queue).unwrap();
    let rest: Vec<f32> = (0..5).map(|k| ring_radius(&skin, old_skin, k, 8)).collect();
    assert!(rest.iter().all(|r| *r > 0.005 && r.is_finite()));
    let mut act = vec![0.0f32; group_count];
    act[summary.group_base as usize] = 1.0; // canal wall
    for g in summary.group_base + 2..summary.group_base + 6 {
        act[g as usize] = 1.0; // sleeve groups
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
    let after = genny.read_skin(&device, &queue).unwrap();
    let ratio: Vec<f32> = (0..5)
        .map(|k| ring_radius(&after, old_skin, k, 8) / rest[k])
        .collect();
    eprintln!("ring ratios under activation: {ratio:?}");
    assert!(ratio.iter().all(|r| r.is_finite()));
    let best = ratio.iter().cloned().fold(f32::MAX, f32::min);
    assert!(best < 0.95, "lumen contraction below 5%: best ratio {best}");
}

#[test]
fn pelvic_anal_canal_contracts_under_its_own_group_activation() {
    let instance = wgpu::Instance::default();
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    })) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipping anal gate: no wgpu adapter ({e:?})");
            return;
        }
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pelvic anal gate"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("device");
    let base = generate_anatomy(&AnatomyDna::default()).unwrap();
    let old_skin = base.rest_positions().len();
    let (asset, summary) = with_pelvic_system(&base, PelvicSex::Female).unwrap();
    let group_count = asset.tissue_group_names().len();
    let mut genny = GennyCharacter::with_config(&device, asset, &GennyConfig::pelvic()).unwrap();
    genny.settle(&device, &queue, 1.0).unwrap();
    let skin = genny.read_skin(&device, &queue).unwrap();
    // Canal lumen skin is the first 40 appended verts (5 rings x 8); the anal
    // canal lumen skin is the next 32 (4 rings x 8).
    let anal_base = old_skin + 40;
    let rest: Vec<f32> = (0..4)
        .map(|k| ring_radius(&skin, anal_base, k, 8))
        .collect();
    assert!(rest.iter().all(|r| *r > 0.002 && r.is_finite()));
    let mut act = vec![0.0f32; group_count];
    act[(summary.group_base + 6) as usize] = 1.0; // anal canal wall only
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
    let after = genny.read_skin(&device, &queue).unwrap();
    let ratio: Vec<f32> = (0..4)
        .map(|k| ring_radius(&after, anal_base, k, 8) / rest[k])
        .collect();
    eprintln!("anal ring ratios under activation: {ratio:?}");
    assert!(ratio.iter().all(|r| r.is_finite()));
    let best = ratio.iter().cloned().fold(f32::MAX, f32::min);
    assert!(best < 0.95, "anal contraction below 5%: best ratio {best}");
}

#[test]
fn male_foreskin_ring_contracts_under_its_own_group_activation() {
    use foreplay_anatomy::pelvic_system::{pelvic_group_named, shaft_control};
    let instance = wgpu::Instance::default();
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    })) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipping foreskin gate: no wgpu adapter ({e:?})");
            return;
        }
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pelvic foreskin gate"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("device");
    let base = generate_anatomy(&AnatomyDna::default()).unwrap();
    let (asset, summary) = with_pelvic_system(&base, PelvicSex::Male).unwrap();
    let fg = pelvic_group_named(&asset, "pelvic_foreskin").expect("foreskin group");
    let ctrl = shaft_control(&asset).expect("shaft control");
    let tets = asset.tetrahedra();
    let groups = asset.tet_groups();
    let mut vids: Vec<u32> = (0..tets.len())
        .filter(|&i| groups[i] == fg)
        .flat_map(|i| tets[i].iter().copied())
        .collect();
    vids.sort_unstable();
    vids.dedup();
    assert!(vids.len() > 20, "foreskin must own tet vertices");
    let radial = |pos: &[[f32; 3]]| -> f32 {
        let mut s = 0.0f32;
        for &v in &vids {
            let d = [
                pos[v as usize][0] - ctrl.pivot[0],
                pos[v as usize][1] - ctrl.pivot[1],
                pos[v as usize][2] - ctrl.pivot[2],
            ];
            let along = d[0] * ctrl.axis[0] + d[1] * ctrl.axis[1] + d[2] * ctrl.axis[2];
            let rd = [
                d[0] - ctrl.axis[0] * along,
                d[1] - ctrl.axis[1] * along,
                d[2] - ctrl.axis[2] * along,
            ];
            s += (rd[0] * rd[0] + rd[1] * rd[1] + rd[2] * rd[2]).sqrt();
        }
        s / vids.len() as f32
    };
    let group_count = asset.tissue_group_names().len();
    let mut genny = GennyCharacter::with_config(&device, asset, &GennyConfig::pelvic()).unwrap();
    genny.settle(&device, &queue, 1.0).unwrap();
    let cage = genny.read_cage(&device, &queue).unwrap();
    let rest = radial(&cage);
    assert!(rest > 0.005 && rest.is_finite());
    let mut act = vec![0.0f32; group_count];
    act[fg as usize] = 1.0; // only the foreskin group
    for _ in 0..240 {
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
    let after = genny.read_cage(&device, &queue).unwrap();
    let r1 = radial(&after);
    let ratio = r1 / rest;
    eprintln!("foreskin mean radial: {rest:.5} -> {r1:.5} (ratio {ratio:.4})");
    // per station ring (sort by axial coordinate; 16 verts per ring = 8 sectors x inner/outer)
    let mut order: Vec<u32> = vids.clone();
    order.sort_by(|&a, &b| {
        let pa = cage[a as usize];
        let pb = cage[b as usize];
        let da = (pa[0] - ctrl.pivot[0]) * ctrl.axis[0]
            + (pa[1] - ctrl.pivot[1]) * ctrl.axis[1]
            + (pa[2] - ctrl.pivot[2]) * ctrl.axis[2];
        let db = (pb[0] - ctrl.pivot[0]) * ctrl.axis[0]
            + (pb[1] - ctrl.pivot[1]) * ctrl.axis[1]
            + (pb[2] - ctrl.pivot[2]) * ctrl.axis[2];
        da.partial_cmp(&db).unwrap()
    });
    let mut ring_ratios = Vec::new();
    for chunk in order.chunks(16) {
        let rad = |pos: &[[f32; 3]]| -> f32 {
            let mut ssum = 0.0f32;
            for &v in chunk {
                let d = [
                    pos[v as usize][0] - ctrl.pivot[0],
                    pos[v as usize][1] - ctrl.pivot[1],
                    pos[v as usize][2] - ctrl.pivot[2],
                ];
                let along = d[0] * ctrl.axis[0] + d[1] * ctrl.axis[1] + d[2] * ctrl.axis[2];
                let rd = [
                    d[0] - ctrl.axis[0] * along,
                    d[1] - ctrl.axis[1] * along,
                    d[2] - ctrl.axis[2] * along,
                ];
                ssum += (rd[0] * rd[0] + rd[1] * rd[1] + rd[2] * rd[2]).sqrt();
            }
            ssum / chunk.len() as f32
        };
        ring_ratios.push(rad(&after) / rad(&cage));
    }
    eprintln!("foreskin ring ratios {ring_ratios:?}");
    let best = ring_ratios.iter().cloned().fold(f32::MAX, f32::min);
    assert!(
        best < 0.97,
        "foreskin contraction too small: best ring ratio {best}"
    );
    let _ = summary;
}

#[test]
fn male_scrotum_wall_contracts_under_its_own_group_activation() {
    use foreplay_anatomy::pelvic_system::pelvic_group_named;
    let instance = wgpu::Instance::default();
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    })) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipping scrotum gate: no wgpu adapter ({e:?})");
            return;
        }
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pelvic scrotum gate"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("device");
    let base = generate_anatomy(&AnatomyDna::default()).unwrap();
    let (asset, _summary) = with_pelvic_system(&base, PelvicSex::Male).unwrap();
    let sg = pelvic_group_named(&asset, "pelvic_scrotum").expect("scrotum group");
    let tg = pelvic_group_named(&asset, "pelvic_testis_l").expect("testis group");
    let tets = asset.tetrahedra();
    let groups = asset.tet_groups();
    let mut vids: Vec<u32> = (0..tets.len())
        .filter(|&i| groups[i] == sg)
        .flat_map(|i| tets[i].iter().copied())
        .collect();
    vids.sort_unstable();
    vids.dedup();
    assert!(vids.len() > 20);
    assert!((0..tets.len()).any(|i| groups[i] == tg));
    let group_count = asset.tissue_group_names().len();
    let mut genny = GennyCharacter::with_config(&device, asset, &GennyConfig::pelvic()).unwrap();
    genny.settle(&device, &queue, 1.0).unwrap();
    let cage = genny.read_cage(&device, &queue).unwrap();
    let radial = |pos: &[[f32; 3]]| -> f32 {
        let mut cx = 0.0f32;
        let mut cz = 0.0f32;
        for &v in &vids {
            cx += pos[v as usize][0];
            cz += pos[v as usize][2];
        }
        cx /= vids.len() as f32;
        cz /= vids.len() as f32;
        let mut s = 0.0f32;
        for &v in &vids {
            let dx = pos[v as usize][0] - cx;
            let dz = pos[v as usize][2] - cz;
            s += (dx * dx + dz * dz).sqrt();
        }
        s / vids.len() as f32
    };
    let rest = radial(&cage);
    assert!(rest > 0.005 && rest.is_finite());
    let mut act = vec![0.0f32; group_count];
    act[sg as usize] = 1.0;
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
    let after = genny.read_cage(&device, &queue).unwrap();
    let r1 = radial(&after);
    let ratio = r1 / rest;
    eprintln!("scrotum mean radial: {rest:.5} -> {r1:.5} (ratio {ratio:.4})");
    assert!(ratio < 0.96, "scrotum contraction too small: ratio {ratio}");
}

#[test]
fn anus_quadrant_ring_contracts_when_all_four_quadrants_activate() {
    use foreplay_anatomy::pelvic_system::pelvic_group_named;
    let instance = wgpu::Instance::default();
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    })) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipping anus-quadrant gate: no wgpu adapter ({e:?})");
            return;
        }
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pelvic anus quadrant gate"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .expect("device");
    let base = generate_anatomy(&AnatomyDna::default()).unwrap();
    let (asset, _summary) = with_pelvic_system(&base, PelvicSex::Female).unwrap();
    let qnames = [
        "pelvic_anus_quadrant_ant",
        "pelvic_anus_quadrant_right",
        "pelvic_anus_quadrant_post",
        "pelvic_anus_quadrant_left",
    ];
    let qg: Vec<u32> = qnames
        .iter()
        .map(|n| pelvic_group_named(&asset, n).expect("anus quadrant group"))
        .collect();
    let tets = asset.tetrahedra();
    let groups = asset.tet_groups();
    let mut vids: Vec<u32> = (0..tets.len())
        .filter(|&i| qg.contains(&groups[i]))
        .flat_map(|i| tets[i].iter().copied())
        .collect();
    vids.sort_unstable();
    vids.dedup();
    assert!(vids.len() > 30);
    let group_count = asset.tissue_group_names().len();
    let mut genny = GennyCharacter::with_config(&device, asset, &GennyConfig::pelvic()).unwrap();
    genny.settle(&device, &queue, 1.0).unwrap();
    let cage = genny.read_cage(&device, &queue).unwrap();
    let radial = |pos: &[[f32; 3]]| -> f32 {
        let mut c = [0.0f32; 3];
        for &v in &vids {
            for a in 0..3 {
                c[a] += pos[v as usize][a];
            }
        }
        for a in 0..3 {
            c[a] /= vids.len() as f32;
        }
        let mut s = 0.0f32;
        for &v in &vids {
            let d = [
                pos[v as usize][0] - c[0],
                pos[v as usize][1] - c[1],
                pos[v as usize][2] - c[2],
            ];
            s += (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        }
        s / vids.len() as f32
    };
    let rest = radial(&cage);
    let mut act = vec![0.0f32; group_count];
    for &g in &qg {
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
    let after = genny.read_cage(&device, &queue).unwrap();
    let ratio = radial(&after) / rest;
    eprintln!(
        "anus quadrant mean radial: {rest:.5} -> {:.5} (ratio {ratio:.4})",
        radial(&after)
    );
    assert!(
        ratio < 0.99,
        "anus quadrant contraction too small: ratio {ratio}"
    );
}
