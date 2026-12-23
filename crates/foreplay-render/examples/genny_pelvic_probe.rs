// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! GPU gate probe for the optional pelvic tissue slice: canonical asset →
//! `with_pelvic_system` → `AnatomyBridge` → `GennyCharacter` (existing VBD
//! path) → settle → activate the canal-wall group (+ perineal sleeve groups)
//! → measure the lumen ring radii from the bound lumen-wall skin.
//!
//! The first version of this probe revealed: activation reached the groups
//! and the sleeve tets moved, but the canal ring did not change because the
//! wall and muscle sleeve were separate tet tubes with no shared vertices,
//! and the default soft tether weight (0.01) held the wall. Activating the
//! canal wall tube itself plus `GennyConfig::pelvic()` (tether 0.002) gives
//! a >5 % lumen-radius contraction. Run:
//!
//! `cargo run --release -p foreplay-render --example genny_pelvic_probe`

use foreplay_anatomy::pelvic_system::{PelvicSex, with_pelvic_system};
use foreplay_anatomy::{AnatomyDna, generate_anatomy};
use foreplay_render::anatomy::{GennyCharacter, GennyConfig};

fn create_device() -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("no hardware adapter: {e:?}"))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("genny_pelvic_probe"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .map_err(|e| format!("request_device failed: {e:?}"))?;
    Ok((adapter, device, queue))
}

fn ring_radius(skin: &[[f32; 3]], old_skin: usize, k: usize, ns: usize) -> f32 {
    let ring = &skin[old_skin + k * ns..old_skin + (k + 1) * ns];
    let n = ring.len() as f32;
    let c = ring.iter().fold([0.0f32; 3], |a, p| {
        [a[0] + p[0] / n, a[1] + p[1] / n, a[2] + p[2] / n]
    });
    let s: f32 = ring
        .iter()
        .map(|p| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt())
        .sum();
    s / n
}

fn main() {
    let (adapter, device, queue) = match create_device() {
        Ok(d) => d,
        Err(e) => {
            println!("SKIP no GPU adapter: {e}");
            return;
        }
    };
    println!("adapter: {:?}", adapter.get_info().name);
    let base = generate_anatomy(&AnatomyDna::default()).unwrap();
    let old_skin = base.rest_positions().len();
    let (asset, summary) = with_pelvic_system(&base, PelvicSex::Female).unwrap();
    let group_count = asset.tissue_group_names().len();
    println!("pelvic slice: {summary:?}");
    let mut genny = GennyCharacter::with_config(&device, asset, &GennyConfig::pelvic()).unwrap();
    genny.settle(&device, &queue, 1.0).unwrap();
    let skin = genny.read_skin(&device, &queue).unwrap();
    let ns = 8usize;
    let rest: Vec<f32> = (0..5)
        .map(|k| ring_radius(&skin, old_skin, k, ns))
        .collect();
    let mut act = vec![0.0f32; group_count];
    act[summary.group_base as usize] = 1.0; // canal wall (contractile smooth-muscle sleeve)
    for g in summary.group_base + 2..summary.group_base + 6 {
        act[g as usize] = 1.0; // perineal / levator sleeve groups
    }
    let mut current = rest.clone();
    for i in 0..60 {
        genny
            .step(
                &device,
                &queue,
                &foreplay_anatomy::pose::PoseSpec::rest(),
                &act,
                1.0 / 60.0,
            )
            .unwrap();
        if i == 59 {
            let s = genny.read_skin(&device, &queue).unwrap();
            current = (0..5).map(|k| ring_radius(&s, old_skin, k, ns)).collect();
        }
    }
    let ratio: Vec<f32> = rest.iter().zip(&current).map(|(a, b)| b / a).collect();
    println!("ring radii rest:   {rest:.5?}");
    println!("ring radii active: {current:.5?}");
    println!("radius ratios:     {ratio:.5?}");
    let best = ratio.iter().cloned().fold(f32::MAX, f32::min);
    println!("max contraction: {:.2}%", (1.0 - best) * 100.0);
    assert!(ratio.iter().all(|r| r.is_finite()), "non-finite radii");
    assert!(best < 0.95, "lumen did not contract by 5%: {best}");
    println!("PASS lumen contraction gate (>=5%)");
    let _ = old_skin;
}
