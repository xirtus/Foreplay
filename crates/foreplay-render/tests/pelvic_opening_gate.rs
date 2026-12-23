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
