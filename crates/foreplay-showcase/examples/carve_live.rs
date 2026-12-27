//! Live GPU parity bench for `#1053` — the `carve` scene (slope, sun, sky, and camera)
//! without skiers, measured on `wgpu` at `1920x1080` against a deterministic CPU reference.
//!
//! Parameters match `ski_stills.rs` (`"carve"`):
//! - Slope: `foreplay_powder::slope::Slope::groomed(20.0)` (`depth = 0.6 m`, `rho = 560 kg/m^3`)
//! - Sun: `SUN = -52.0 deg` round from `(eye - target).xz`, `HIGH = 0.65`, radiance `[4.6, 4.1, 3.5]`
//! - Sky: horizon `[0.62, 0.74, 0.92]`, zenith `[0.10, 0.24, 0.62]`
//! - Camera: `way = 150.0 deg`, distance `5.0 m`, height `+0.3 m` (slope-compensated),
//!   target offset `-0.15 m`, `fov = 0.50 rad`
//!
//! Run:
//! ```sh
//! cargo run --release -p foreplay-showcase --example carve_live -- /tmp/carve_live.png /tmp/carve_ref.png
//! ```

use std::time::Instant;

use bevy_math::{Quat, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_snow::cover::Land;
use foreplay_powder::slope::Slope;

const REF_W: u32 = 1280;
const REF_H: u32 = 720;
const LIVE_W: u32 = 1920;
const LIVE_H: u32 = 1080;
const TIMED_FRAMES: usize = 60;
const WARMUP_FRAMES: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CarveUniforms {
    eye: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    fwd: [f32; 4],
    sun_dir: [f32; 4],
    sun_rad: [f32; 4],
    sky_horizon: [f32; 4],
    sky_zenith: [f32; 4],
    /// `[width, height, fall_tan, fov_half_tan]`
    params: [f32; 4],
}

const CARVE_WGSL: &str = r#"
struct CarveUniforms {
    eye: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    fwd: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_rad: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_zenith: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CarveUniforms;
@group(0) @binding(1) var<storage, read_write> out_rgba: array<u32>;

fn hash2(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let a = hash2(i);
    let b = hash2(i + vec2<f32>(1.0, 0.0));
    let c = hash2(i + vec2<f32>(0.0, 1.0));
    let d = hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn corduroy_height(x: f32, z: f32, dist: f32) -> f32 {
    // Groomed piste corduroy (~0.10 m ridge spacing, ~0.018 m peak-to-peak)
    // fading cleanly outside the groomed corridor (|x| > 9 m) and with pixel-footprint Nyquist fade.
    let edge = 1.0 - smoothstep(7.4, 9.0, abs(x));
    let nyquist = exp(-dist * 0.085);
    let ridge = sin(x * 62.831853) * 0.009 * edge * nyquist;
    let drift = (value_noise(vec2<f32>(x * 0.33, z * 0.33)) - 0.5) * 0.08 * (1.0 - edge);
    return -u.params.z * z + ridge + drift;
}

fn slope_normal(x: f32, z: f32, dist: f32) -> vec3<f32> {
    let eps = max(0.012, dist * 0.0012);
    let hx0 = corduroy_height(x - eps, z, dist);
    let hx1 = corduroy_height(x + eps, z, dist);
    let hz0 = corduroy_height(x, z - eps, dist);
    let hz1 = corduroy_height(x, z + eps, dist);
    return normalize(vec3<f32>(hx0 - hx1, 2.0 * eps, hz0 - hz1));
}

fn sky_color(d: vec3<f32>) -> vec3<f32> {
    let t = clamp(d.y, 0.0, 1.0);
    let grad = mix(u.sky_horizon.rgb, u.sky_zenith.rgb, pow(t, 0.65));
    let sun_dot = max(dot(d, u.sun_dir.xyz), 0.0);
    let halo = pow(sun_dot, 128.0) * 1.4 + pow(sun_dot, 1024.0) * 8.0;
    return grad + u.sun_rad.rgb * halo * 0.12;
}

fn shade_snow(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, dist: f32) -> vec3<f32> {
    let sun = u.sun_dir.xyz;
    let ndl = max(dot(n, sun), 0.0);
    let ndv = max(dot(n, v), 0.001);
    let h = normalize(sun + v);
    let ndh = max(dot(n, h), 0.0);

    // High-albedo cold packed snow with blue-tinted subsurface fill approximation.
    let albedo = vec3<f32>(0.86, 0.89, 0.94);
    let sss_wrap = clamp((dot(n, sun) + 0.35) / 1.35, 0.0, 1.0);
    let sss_tint = vec3<f32>(0.52, 0.68, 0.96) * sss_wrap * 0.14;

    // Micro-glint sparkle proxy gated by distance.
    let glint_cell = floor(p.xz * 28.0);
    let sparkle = step(0.9965, hash2(glint_cell)) * max(dot(n, h), 0.0) * exp(-dist * 0.06);

    // GGX-style packed snow sheen + Fresnel grazing rim.
    let rough = 0.38;
    let a = rough * rough;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (3.14159265 * denom * denom + 1e-5);
    let fres = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
    let spec = min(d_ggx * fres * ndl * 0.32, 3.0) + sparkle * 1.1;

    // Hemisphere ambient sky fill (cold zenith + bounced snow ground).
    let hemi = 0.5 + 0.5 * n.y;
    let ambient = mix(u.sky_horizon.rgb * 0.55, u.sky_zenith.rgb * 0.95 + u.sky_horizon.rgb * 0.55, hemi);
    let direct = u.sun_rad.rgb * (ndl * 0.31831 + sss_tint * 0.25);

    let lit = albedo * (direct + ambient * 0.62) + u.sun_rad.rgb * spec * 0.22;
    let fog = 1.0 - exp(-dist / 420.0);
    return mix(lit, u.sky_horizon.rgb, fog);
}

fn tonemap_srgb(c: vec3<f32>) -> vec3<f32> {
    let exposed = c * 0.48;
    let mapped = exposed / (vec3<f32>(1.0) + exposed);
    return pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(u.params.x);
    let h = u32(u.params.y);
    if gid.x >= w || gid.y >= h {
        return;
    }

    let aspect = f32(w) / f32(h);
    let uv_x = ((f32(gid.x) + 0.5) / f32(w) * 2.0 - 1.0) * aspect * u.params.w;
    let uv_y = (1.0 - (f32(gid.y) + 0.5) / f32(h) * 2.0) * u.params.w;
    let ray_dir = normalize(u.fwd.xyz + u.right.xyz * uv_x + u.up.xyz * uv_y);

    // Analytic intersection with the tilted 20-degree base plane, refined on corduroy height.
    let slope_n = normalize(vec3<f32>(0.0, 1.0, u.params.z));
    let denom = dot(ray_dir, slope_n);
    var rgb: vec3<f32>;
    if denom < -1e-4 {
        let t_plane = -dot(u.eye.xyz, slope_n) / denom;
        if t_plane > 0.0 && t_plane < 600.0 {
            var t = t_plane;
            // 3 secant/newton refinement steps onto the corduroy + edge-drift surface.
            for (var s = 0; s < 3; s++) {
                let p = u.eye.xyz + ray_dir * t;
                let err = p.y - corduroy_height(p.x, p.z, max(t, 0.01));
                t -= err / denom;
            }
            let p = u.eye.xyz + ray_dir * max(t, 0.01);
            let n = slope_normal(p.x, p.z, max(t, 0.01));
            rgb = shade_snow(p, n, -ray_dir, max(t, 0.01));
        } else {
            rgb = sky_color(ray_dir);
        }
    } else {
        rgb = sky_color(ray_dir);
    }

    let srgb = tonemap_srgb(rgb);
    let r = u32(round(srgb.r * 255.0));
    let g = u32(round(srgb.g * 255.0));
    let b = u32(round(srgb.b * 255.0));
    out_rgba[gid.y * w + gid.x] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
"#;

fn build_carve_uniforms(width: u32, height: u32) -> CarveUniforms {
    let slope = Slope::groomed(20.0);
    let target_x = 0.0_f32;
    let target_z = 0.0_f32;
    let target_y = slope.column(target_x, target_z).top() - 0.15;
    let target = Vec3::new(target_x, target_y, target_z);

    let way = 150.0_f32.to_radians();
    let out = Vec3::new(way.sin(), 0.0, way.cos());
    let mut eye = target + out * 5.0 + Vec3::Y * 0.3;
    eye.y += slope.column(eye.x, eye.z).top() - slope.column(target.x, target.z).top();
    eye.y = eye.y.max(slope.column(eye.x, eye.z).top() + 0.25);

    let fwd = (target - eye).normalize();
    let right = fwd.cross(Vec3::Y).normalize();
    let up = right.cross(fwd).normalize();

    let sun_base = (eye - target).with_y(0.0).normalize();
    let sun_dir = (Quat::from_rotation_y((-52.0_f32).to_radians()) * sun_base + Vec3::Y * 0.65)
        .normalize();

    let fov = 0.50_f32;
    CarveUniforms {
        eye: [eye.x, eye.y, eye.z, 1.0],
        right: [right.x, right.y, right.z, 0.0],
        up: [up.x, up.y, up.z, 0.0],
        fwd: [fwd.x, fwd.y, fwd.z, 0.0],
        sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
        sun_rad: [4.6, 4.1, 3.5, 0.0],
        sky_horizon: [0.62, 0.74, 0.92, 0.0],
        sky_zenith: [0.10, 0.24, 0.62, 0.0],
        params: [width as f32, height as f32, slope.fall, (fov * 0.5).tan()],
    }
}

fn cpu_reference(u: &CarveUniforms, w: u32, h: u32) -> (Vec<u8>, f64) {
    let t0 = Instant::now();
    let eye = Vec3::new(u.eye[0], u.eye[1], u.eye[2]);
    let right = Vec3::new(u.right[0], u.right[1], u.right[2]);
    let up = Vec3::new(u.up[0], u.up[1], u.up[2]);
    let fwd = Vec3::new(u.fwd[0], u.fwd[1], u.fwd[2]);
    let sun = Vec3::new(u.sun_dir[0], u.sun_dir[1], u.sun_dir[2]);
    let sun_rad = Vec3::new(u.sun_rad[0], u.sun_rad[1], u.sun_rad[2]);
    let sky_h = Vec3::new(u.sky_horizon[0], u.sky_horizon[1], u.sky_horizon[2]);
    let sky_z = Vec3::new(u.sky_zenith[0], u.sky_zenith[1], u.sky_zenith[2]);
    let fall = u.params[2];
    let half_tan = u.params[3];
    let aspect = w as f32 / h as f32;
    let slope_n = Vec3::new(0.0, 1.0, fall).normalize();

    let hash2 = |x: f32, y: f32| -> f32 {
        let h = x * 127.1 + y * 311.7;
        (h.sin() * 43_758.545_312_3).fract()
    };
    let smoothstep = |a: f32, b: f32, v: f32| -> f32 {
        let t = ((v - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let vnoise = |x: f32, y: f32| -> f32 {
        let (ix, iy) = (x.floor(), y.floor());
        let (fx, fy) = (x - ix, y - iy);
        let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
        let a = hash2(ix, iy);
        let b = hash2(ix + 1.0, iy);
        let c = hash2(ix, iy + 1.0);
        let d = hash2(ix + 1.0, iy + 1.0);
        (a * (1.0 - sx) + b * sx) * (1.0 - sy) + (c * (1.0 - sx) + d * sx) * sy
    };
    let ch = |x: f32, z: f32, dist: f32| -> f32 {
        let edge = 1.0 - smoothstep(7.4, 9.0, x.abs());
        let nyquist = (-dist * 0.085).exp();
        let ridge = (x * 62.831_853).sin() * 0.009 * edge * nyquist;
        let drift = (vnoise(x * 0.33, z * 0.33) - 0.5) * 0.08 * (1.0 - edge);
        -fall * z + ridge + drift
    };

    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        let uv_y = (1.0 - (y as f32 + 0.5) / h as f32 * 2.0) * half_tan;
        for x in 0..w {
            let uv_x = ((x as f32 + 0.5) / w as f32 * 2.0 - 1.0) * aspect * half_tan;
            let d = (fwd + right * uv_x + up * uv_y).normalize();
            let denom = d.dot(slope_n);
            let rgb = if denom < -1e-4 {
                let mut t = -eye.dot(slope_n) / denom;
                if t > 0.0 && t < 600.0 {
                    for _ in 0..3 {
                        let p = eye + d * t;
                        t -= (p.y - ch(p.x, p.z, t.max(0.01))) / denom;
                    }
                    let t = t.max(0.01);
                    let p = eye + d * t;
                    let eps = (0.012_f32).max(t * 0.0012);
                    let n = Vec3::new(
                        ch(p.x - eps, p.z, t) - ch(p.x + eps, p.z, t),
                        2.0 * eps,
                        ch(p.x, p.z - eps, t) - ch(p.x, p.z + eps, t),
                    )
                    .normalize();
                    let v = -d;
                    let ndl = n.dot(sun).max(0.0);
                    let ndv = n.dot(v).max(0.001);
                    let hvec = (sun + v).normalize();
                    let ndh = n.dot(hvec).max(0.0);
                    let albedo = Vec3::new(0.86, 0.89, 0.94);
                    let sss_wrap = ((n.dot(sun) + 0.35) / 1.35).clamp(0.0, 1.0);
                    let sss_tint = Vec3::new(0.52, 0.68, 0.96) * sss_wrap * 0.14;
                    let sparkle = if hash2((p.x * 28.0).floor(), (p.z * 28.0).floor()) >= 0.9965 {
                        ndh * (-t * 0.06).exp()
                    } else {
                        0.0
                    };
                    let a2 = (0.38_f32 * 0.38).powi(2);
                    let den = ndh * ndh * (a2 - 1.0) + 1.0;
                    let d_ggx = a2 / (std::f32::consts::PI * den * den + 1e-5);
                    let fres = 0.04 + 0.96 * (1.0 - ndv).powi(5);
                    let spec = (d_ggx * fres * ndl * 0.32).min(3.0) + sparkle * 1.1;
                    let hemi = 0.5 + 0.5 * n.y;
                    let ambient = (sky_h * 0.55).lerp(sky_z * 0.95 + sky_h * 0.55, hemi);
                    let direct = sun_rad * (ndl * 0.31831 + sss_tint * 0.25);
                    let lit = albedo * (direct + ambient * 0.62) + sun_rad * spec * 0.22;
                    let fog = 1.0 - (-t / 420.0).exp();
                    lit.lerp(sky_h, fog)
                } else {
                    let grad = sky_h.lerp(sky_z, d.y.clamp(0.0, 1.0).powf(0.65));
                    let sd = d.dot(sun).max(0.0);
                    grad + sun_rad * (sd.powf(128.0) * 1.4 + sd.powf(1024.0) * 8.0) * 0.12
                }
            } else {
                let grad = sky_h.lerp(sky_z, d.y.clamp(0.0, 1.0).powf(0.65));
                let sd = d.dot(sun).max(0.0);
                grad + sun_rad * (sd.powf(128.0) * 1.4 + sd.powf(1024.0) * 8.0) * 0.12
            };
            let idx = ((y * w + x) * 4) as usize;
            let enc = |c: f32| -> u8 {
                let e = c * 0.48;
                let m = (e / (1.0 + e)).clamp(0.0, 1.0).powf(1.0 / 2.2);
                (m * 255.0).round() as u8
            };
            rgba[idx] = enc(rgb.x);
            rgba[idx + 1] = enc(rgb.y);
            rgba[idx + 2] = enc(rgb.z);
            rgba[idx + 3] = 255;
        }
    }
    (rgba, t0.elapsed().as_secs_f64() * 1000.0)
}

fn mean_luma(rgba: &[u8]) -> f64 {
    let mut sum = 0.0_f64;
    let px = (rgba.len() / 4).max(1);
    for c in rgba.chunks_exact(4) {
        sum += 0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64;
    }
    sum / px as f64
}

fn rgba_rmse(a: &[u8], b: &[u8]) -> f64 {
    let mut sq = 0.0_f64;
    let mut n = 0usize;
    for (ca, cb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for ch in 0..3 {
            let d = (ca[ch] as f64 - cb[ch] as f64) / 255.0;
            sq += d * d;
            n += 1;
        }
    }
    (sq / n.max(1) as f64).sqrt()
}

fn render_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    u: &CarveUniforms,
    w: u32,
    h: u32,
    frames: usize,
) -> (Vec<u8>, f64, f64) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("carve_live"),
        source: wgpu::ShaderSource::Wgsl(CARVE_WGSL.into()),
    });
    let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("carve_uniforms"),
        size: std::mem::size_of::<CarveUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&ubuf, 0, bytemuck::bytes_of(u));

    let out_bytes = (w as u64) * (h as u64) * 4;
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("carve_out"),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("carve_read"),
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("carve_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("carve_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("carve_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("carve_pipe"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let gx = w.div_ceil(8);
    let gy = h.div_ceil(8);
    let dispatch_sync = || {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("carve_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("carve_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        let idx = queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: Some(idx),
            timeout: None,
        });
    };

    for _ in 0..WARMUP_FRAMES {
        dispatch_sync();
    }
    let mut times = Vec::with_capacity(frames);
    for _ in 0..frames {
        let t0 = Instant::now();
        dispatch_sync();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    let p50 = times[times.len() / 2];
    let p99 = times[(times.len() * 99) / 100];

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("carve_copy"),
    });
    enc.copy_buffer_to_buffer(&out_buf, 0, &read_buf, 0, out_bytes);
    queue.submit(Some(enc.finish()));
    let slice = read_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().expect("map channel").expect("map read");
    let data = slice.get_mapped_range().expect("map range").to_vec();
    read_buf.unmap();
    (data, p50, p99)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let live_out = args.first().map_or("/tmp/carve_live.png", String::as_str);
    let ref_out = args.get(1).map_or("/tmp/carve_ref.png", String::as_str);

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("wgpu adapter");
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("carve_live_device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        trace: wgpu::Trace::Off,
    }))
    .expect("wgpu device");

    println!("=== #1053 carve_live ===");
    println!("adapter: {} ({:?})", info.name, info.backend);

    // 1. Parity check at 1280x720 vs deterministic CPU reference.
    let u_ref = build_carve_uniforms(REF_W, REF_H);
    let (cpu_rgba, cpu_ms) = cpu_reference(&u_ref, REF_W, REF_H);
    let (gpu_720, p50_720, p99_720) = render_gpu(&device, &queue, &u_ref, REF_W, REF_H, 20);
    let luma_cpu = mean_luma(&cpu_rgba);
    let luma_gpu = mean_luma(&gpu_720);
    let luma_pct = ((luma_gpu - luma_cpu) / luma_cpu.max(1e-6)) * 100.0;
    let rmse = rgba_rmse(&cpu_rgba, &gpu_720);
    println!(
        "1280x720 parity: cpu={cpu_ms:.1}ms gpu p50={p50_720:.3}ms p99={p99_720:.3}ms | luma cpu={luma_cpu:.2} gpu={luma_gpu:.2} delta={luma_pct:+.3}% | RMSE={rmse:.5}"
    );

    // 2. Live 1920x1080 timing (60 fps budget = 16.67 ms).
    let u_1080 = build_carve_uniforms(LIVE_W, LIVE_H);
    let (gpu_1080, p50_1080, p99_1080) =
        render_gpu(&device, &queue, &u_1080, LIVE_W, LIVE_H, TIMED_FRAMES);
    println!(
        "1920x1080 live ({TIMED_FRAMES} synced frames): p50={p50_1080:.3}ms p99={p99_1080:.3}ms (budget 16.67ms)"
    );

    image::save_buffer(live_out, &gpu_1080, LIVE_W, LIVE_H, image::ColorType::Rgba8)
        .expect("save live png");
    image::save_buffer(ref_out, &cpu_rgba, REF_W, REF_H, image::ColorType::Rgba8)
        .expect("save ref png");
    println!("saved: live={live_out} ref={ref_out}");
    println!("three largest gaps vs ski_stills.rs slow path tracer:");
    println!("  1. Analytic single-bounce SSS tint instead of multi-bounce volumetric snow transport");
    println!("  2. No side-slope forest/trees (`beside(&slope)`), crags, or distant ridge self-shadowing");
    println!("  3. Deterministic hash corduroy/drift instead of full `matsynth::snow::look` grain & micro-BRDF");
}
