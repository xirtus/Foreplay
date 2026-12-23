// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Small GPU probe for the optional pelvic tissue slice: builds the canonical
//! asset with `with_pelvic_system`, runs it through the ordinary
//! `GennyCharacter` VBD path, contracts the pelvic muscle groups and reports
//! the lumen ring radius that follows. No new solver, no special path.

use foreplay_anatomy::pelvic_system::{PelvicSex, with_pelvic_system};
use foreplay_anatomy::{AnatomyDna, generate_anatomy};
use foreplay_render::anatomy::GennyCharacter;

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
    let mut genny = GennyCharacter::from_asset(&device, asset).unwrap();
    genny.settle(&device, &queue, 1.0).unwrap();
    let cage0 = genny.read_cage(&device, &queue).unwrap();
    let skin = genny.read_skin(&device, &queue).unwrap();
    let ns = 8usize;
    let rest: Vec<f32> = (0..5)
        .map(|k| ring_radius(&skin, old_skin, k, ns))
        .collect();
    println!("rest ring radii: {:?}", rest);
    let mut act = vec![0.0f32; group_count];
    for g in summary.group_base + 2..summary.group_base + 6 {
        act[g as usize] = 1.0;
    }
    let mut current = rest.clone();
    for i in 0..120 {
        genny
            .step(
                &device,
                &queue,
                &foreplay_anatomy::pose::PoseSpec::rest(),
                &act,
                1.0 / 60.0,
            )
            .unwrap();
        if i == 59 || i == 119 {
            let s = genny.read_skin(&device, &queue).unwrap();
            current = (0..5).map(|k| ring_radius(&s, old_skin, k, ns)).collect();
            println!("after {} frames active: ring radii: {:?}", i + 1, current);
            let cage = genny.read_cage(&device, &queue).unwrap();
            let dvals: Vec<f32> = cage
                .iter()
                .zip(&cage0)
                .map(|(a, b)| {
                    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
                })
                .collect();
            let md = dvals.iter().cloned().fold(0.0f32, f32::max);
            let old_md = dvals[..599].iter().cloned().fold(0.0f32, f32::max);
            let new_md = dvals[599..].iter().cloned().fold(0.0f32, f32::max);
            println!("   old cage max move {old_md:.6}; new pelvic verts max {new_md:.6}");
            let cage_ring = |k: usize| -> f32 {
                let ids: Vec<usize> = (0..8).map(|j| 599 + (k * 8 + j) * 2).collect();
                let n = 8.0f32;
                let c = ids.iter().fold([0.0f32; 3], |a, &i| {
                    [
                        a[0] + cage[i][0] / n,
                        a[1] + cage[i][1] / n,
                        a[2] + cage[i][2] / n,
                    ]
                });
                ids.iter()
                    .map(|&i| {
                        ((cage[i][0] - c[0]).powi(2)
                            + (cage[i][1] - c[1]).powi(2)
                            + (cage[i][2] - c[2]).powi(2))
                        .sqrt()
                    })
                    .sum::<f32>()
                    / n
            };
            println!(
                "   cage ring radii: {:?}",
                (0..5).map(cage_ring).collect::<Vec<f32>>()
            );
            let gs = genny.solver().read_groups(&device, &queue).unwrap();
            println!("   max cage move {md:.6}; groups: ");
            for (gi, g) in gs.iter().enumerate() {
                if gi >= 17 {
                    println!(
                        "      g{gi} target {} strain {} flags {}",
                        g.activation_target, g.active_strain, g.flags
                    );
                }
            }
        }
    }
    let ratio: Vec<f32> = rest.iter().zip(&current).map(|(a, b)| b / a).collect();
    println!("radius ratios active/rest: {:?}", ratio);
    println!("finite: {}", current.iter().all(|v| v.is_finite()));
}
