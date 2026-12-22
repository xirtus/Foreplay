// SPDX-License-Identifier: MPL-2.0
//! Temporary development probe for the native Metal command-buffer timing hook (G4i).
#![cfg(target_os = "macos")]

use bevy_math::{Mat4, Vec3};
use foreplay_render::gi_probes::{GiEnvironment, PmremCubemap};
use foreplay_render::gpu_particles_advanced::{
    AdvancedGpuParticle, AdvancedParticleSimInput, RibbonTrailMesh,
};
use foreplay_render::{
    ClusteredLight3D, HardwareDrawItem3D, PerspectiveCamera3D, UnifiedPipelineConfig,
    UnifiedRenderFrameInput, UnifiedSceneRenderer, WgpuRenderDevice,
};
use foreplay_player::continuum_metal_timing as mt;
use std::time::Duration;

const DT_SECONDS: f32 = 1.0 / 60.0;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(state: &mut u64) -> f32 {
    ((splitmix64(state) >> 40) as f32) / ((1u64 << 24) as f32)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn build_scale_seed(n: usize, seed: u64) -> AdvancedParticleSimInput {
    let mut state = seed;
    let mut particles = Vec::with_capacity(n);
    for i in 0..n {
        if i % 10 == 0 {
            particles.push(AdvancedGpuParticle::dead());
            continue;
        }
        let x = lerp(-1.45, 1.45, unit(&mut state));
        let y = lerp(-0.15, 1.35, unit(&mut state));
        let z = lerp(-0.45, 0.55, unit(&mut state));
        let vx = (unit(&mut state) - 0.5) * 0.5;
        let vy = 0.08 + (unit(&mut state) - 0.5) * 0.35;
        let vz = (unit(&mut state) - 0.5) * 0.3;
        let lifetime = lerp(0.05, 1.95, unit(&mut state));
        let radius = lerp(0.012, 0.028, unit(&mut state));
        let brightness = lerp(0.55, 1.25, unit(&mut state));
        let color = [0.34 * brightness, 0.145 * brightness, 0.045 * brightness];
        let particle_seed = (splitmix64(&mut state) & 0xffff_ffff) as u32;
        particles.push(AdvancedGpuParticle::new(
            Vec3::new(x, y, z),
            Vec3::new(vx, vy, vz),
            lifetime,
            color,
            radius,
            particle_seed,
            i % 8 == 0,
        ));
    }

    let mut sim = AdvancedParticleSimInput::new(particles, 2);
    sim.dt = DT_SECONDS;
    sim.gravity = Vec3::new(0.0, -0.35, 0.0);
    sim.damping = 0.08;
    sim.camera_pos = Vec3::new(0.0, 0.55, 3.6);
    sim.ribbon_mesh = RibbonTrailMesh {
        size: 0.05,
        sections: 1,
        taper_tail: true,
    };
    sim.resident_state = true;
    sim.render_radius_scale = 0.16;
    sim
}

fn camera() -> PerspectiveCamera3D {
    let mut camera = PerspectiveCamera3D::new(Vec3::new(0.0, 0.55, 3.6), 45.0, 1.0);
    camera.look_at(Vec3::new(0.0, 0.2, 0.0), Vec3::Y);
    camera
}

fn minimal_dark_config() -> UnifiedPipelineConfig {
    let mut cfg = UnifiedPipelineConfig::default();
    cfg.scene.gi = GiEnvironment::minimal_ambient([0.0, 0.0, 0.0], 0.0);
    cfg.scene.gi.sky_pmrem = PmremCubemap::from_box_room([[0.0; 3]; 6], 16, 5);
    cfg.scene.clear_color = [0.0, 0.0, 0.0, 1.0];
    cfg.scene.shadow.layer_resolution = 512;
    cfg.enable_ssgi = false;
    cfg.enable_ssr = false;
    cfg.enable_sss = false;
    cfg.enable_volumetric_fog = false;
    cfg.enable_decals = false;
    cfg.enable_taa = false;
    cfg
}

fn frame_input(camera: PerspectiveCamera3D, size: u32) -> UnifiedRenderFrameInput {
    let mut input = UnifiedRenderFrameInput::new(size, size, camera);
    input.config = minimal_dark_config();
    input.draw_items.push(HardwareDrawItem3D::new_cube(
        2.6,
        Mat4::from_translation(Vec3::new(0.0, -1.15, 0.0))
            * Mat4::from_scale(Vec3::new(1.0, 0.12, 1.0)),
        [0.20, 0.22, 0.26, 1.0],
        0.7,
        0.0,
    ));
    input.lights.push(ClusteredLight3D::directional(
        [-0.4, -1.0, -0.35],
        [0.9, 0.95, 1.0],
        1.6,
        false,
    ));
    input
}

fn print_records(tag: &str, boundary: u64, device: &wgpu::Device) {
    let settled = mt::wait_complete_since(device, boundary, Duration::from_millis(2000));
    let recs = mt::take_since(boundary);
    eprintln!("=== {tag}: settled={settled} records={} ===", recs.len());
    for r in &recs {
        eprintln!(
            "seq={} label={:?} start={:.9} end={:.9} dur_ms={:.6} kernel_start={:.9} kernel_end={:.9} kernel_ms={:.6} status={:?}",
            r.seq, r.label, r.gpu_start_s, r.gpu_end_s, r.gpu_duration_ms(),
            r.kernel_start_s, r.kernel_end_s, r.kernel_duration_ms(), r.final_status
        );
    }
}

fn main() {
    let gpu = WgpuRenderDevice::new_or_fallback();
    let device = gpu.device().expect("device").clone();
    let queue = gpu.queue().expect("queue").clone();
    eprintln!("adapter: {:?}", gpu.adapter().map(|a| a.get_info()));

    let adapters = pollster::block_on(gpu.instance().enumerate_adapters(wgpu::Backends::all()));
    eprintln!("enumerated adapters: {}", adapters.len());
    for (i, a) in adapters.iter().enumerate() {
        eprintln!("  adapter[{i}]: {:?}", a.get_info());
    }

    eprintln!(
        "enabled_backend_features={:?}",
        wgpu::Instance::enabled_backend_features()
    );
    {
        let vi = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let va = pollster::block_on(vi.enumerate_adapters(wgpu::Backends::VULKAN));
        eprintln!("explicit vulkan adapters: {}", va.len());
        for a in &va {
            eprintln!("  vulkan adapter: {:?}", a.get_info());
        }
        let r = pollster::block_on(vi.request_adapter(&wgpu::RequestAdapterOptions::default()));
        eprintln!(
            "explicit vulkan request_adapter: {:?}",
            r.as_ref().map(|a| a.get_info()).map_err(|e| e.to_string())
        );
    }

    let info = mt::install_metal_command_buffer_timing(&queue).expect("install hook");
    eprintln!("installed: {info:?}");

    // ---- off ----
    let off_input = frame_input(camera(), 64);
    let mut off_renderer = UnifiedSceneRenderer::new(Some(&gpu));
    for i in 0..2 {
        let boundary = mt::mark();
        let _ = off_renderer
            .capture_frame_with_blocking_readback(Some(&gpu), &off_input)
            .expect("off frame");
        print_records(&format!("off frame {i}"), boundary, &device);
    }

    // ---- on (1k particles) ----
    let mut on_input = frame_input(camera(), 64);
    on_input.particles = Some(build_scale_seed(1000, 20261221));
    let mut on_renderer = UnifiedSceneRenderer::new(Some(&gpu));
    for i in 0..3 {
        let boundary = mt::mark();
        let _ = on_renderer
            .capture_frame_with_blocking_readback(Some(&gpu), &on_input)
            .expect("on frame");
        print_records(&format!("on frame {i}"), boundary, &device);
        let rb = on_renderer
            .particle_compaction_readback(Some(&gpu))
            .expect("runner")
            .expect("readback");
        eprintln!("alive={} args_consistent={}", rb.alive_count(), rb.args_consistent());
        // drain the readback command buffers
        let _ = mt::take_since(0);
    }
}
