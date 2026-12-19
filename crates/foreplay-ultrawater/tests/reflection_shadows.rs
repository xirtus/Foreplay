//! PlanarReflection, ShadowMaps, frustum and mat4 against the upstream JS
#![allow(clippy::excessive_precision, clippy::approx_constant, clippy::needless_range_loop)]
//! (numbers printed by `node tools/rec/post.mjs`).
mod common;
use common::*;
use foreplay_ultrawater::engine::frustum::{aabb_in_frustum, dist_sq_point_to_aabb_xz, extract_frustum_planes_rz};
use foreplay_ultrawater::engine::mat4;
use foreplay_ultrawater::engine::planar_reflection::{PlanarReflection, ReflectionCamera};
use foreplay_ultrawater::gpu::{headless, mipgen::MipGenerator};
use foreplay_ultrawater::scene::floater_shadow::{FloaterBody, ShadowMaps};

const SUN: [f32; 3] = [0.3, 0.8, 0.52];
const SUN_MATRIX_JS: [f64; 16] = [0.0015467599732801318, -0.0007137464708648622, -0.000060108221077825874, 0.0, 0.0, 0.0010718093253672123, -0.00016028857498895377, 0.0, -0.0008923615096136928, -0.001237160642631352, -0.0001041875802911818, 0.0, 0.0, 0.0, 0.39887773990631104, 1.0];
const FLOAT_MATRIX_JS: [f64; 16] = [0.43309280276298523, -0.19984900951385498, -0.00009994669380830601, 0.0, 0.0, 0.30010661482810974, -0.0002665244974195957, 0.0, -0.2498612254858017, -0.3464049696922302, -0.0001732409291435033, 0.0, 0.06662966310977936, 0.8926589488983154, 0.007445562165230513, 1.0];
const FLOAT_BIAS_JS: f64 = 0.00000999666777740753;
const SUN_BIAS_JS: f64 = 0.000010020040080160322;
const TEXTURE_MATRIX_JS: [f64; 16] = [-0.6031425595283508, 0.0, 0.0, 0.0, 0.22360679507255554, 1.182659387588501, -0.0000027951023184868973, 0.4472135901451111, -0.4472135901451111, 0.03231272101402283, 0.0000055902046369737945, -0.8944271802902222, 5.590169906616211, 5.590169906616211, 0.4999332129955292, 11.180339813232422];
const REFL_VIEW_PROJ_JS: [f64; 16] = [-1.2062851190567017, 0.0, 0.0, 0.0, 0.0, -1.9181052446365356, -0.7098866105079651, 0.4472135901451111, 0.0, -0.9590526223182678, -0.8944271802902222, -0.8944271802902222, 0.0, 0.0, 11.180339813232422, 11.180339813232422];

#[test]
fn frustum_culls_like_upstream() {
    let proj = mat4::perspective_reversed_z(std::f64::consts::FRAC_PI_2, 1.0, 0.5, 1000.0);
    let view = mat4::look_at([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]);
    let planes = extract_frustum_planes_rz(&mat4::multiply(&proj, &view));
    assert!(aabb_in_frustum(&planes, -1.0, -1.0, -11.0, 1.0, 1.0, -9.0), "box ahead");
    assert!(!aabb_in_frustum(&planes, -1.0, -1.0, 9.0, 1.0, 1.0, 11.0), "box behind");
    assert!(!aabb_in_frustum(&planes, -1.0, -1.0, -2000.0, 1.0, 1.0, -1500.0), "box past far");
    assert!(!aabb_in_frustum(&planes, 30.0, -1.0, -11.0, 32.0, 1.0, -9.0), "box off to the right");
    assert_eq!(dist_sq_point_to_aabb_xz(0.0, 0.0, 3.0, -1.0, 5.0, 4.0), 9.0);
    // mat4 round trip
    let m = mat4::multiply(&proj, &view);
    let i = mat4::multiply(&m, &mat4::invert(&m));
    for k in 0..16 {
        assert!((i[k] - if k % 5 == 0 { 1.0 } else { 0.0 }).abs() < 1e-5);
    }
}

#[test]
fn shadow_matrices_match_upstream() {
    let Some((device, queue)) = gpu() else { return };
    let mut sh = ShadowMaps::new(&device, &queue, 4096, 1024);
    assert!((sh.sun_bias as f64 - SUN_BIAS_JS).abs() < 1e-12);
    let mut enc = device.create_command_encoder(&Default::default());
    let mut drew = 0;
    sh.encode_sun_shadow(&mut enc, SUN, |_, _| drew += 1, false);
    // First frame with no bodies clears the floater map once.
    assert!(!sh.encode_floater_shadow(&mut enc, &[], SUN, |_, _| panic!("nothing to draw")));
    assert!(sh.encode_floater_shadow(&mut enc, &[FloaterBody { pos: [1.0, 0.0, 2.0], radius: 2.0 }], SUN, |_, _| drew += 1));
    queue.submit([enc.finish()]);
    assert_eq!(drew, 2);
    // JS used f64 0.3/0.8/0.52; ours are f32, so allow f32-level differences.
    assert_mat("sunMatrix", &sh.sun_matrix, &SUN_MATRIX_JS, 1e-6);
    assert_mat("floatMatrix", &sh.float_matrix, &FLOAT_MATRIX_JS, 1e-6);
    assert!((sh.float_bias as f64 - FLOAT_BIAS_JS).abs() < 1e-11);
    let mut enc = device.create_command_encoder(&Default::default());
    assert!(!sh.encode_floater_shadow(&mut enc, &[], SUN, |_, _| {}));
    assert_eq!(sh.float_bias, 0.0);
    queue.submit([enc.finish()]);
}

#[test]
fn planar_reflection_matches_upstream_and_mips() {
    let Some((device, queue)) = gpu() else { return };
    let mut mips = MipGenerator::new(&device, &queue);
    let mut refl = PlanarReflection::new(&device, &queue, 0.5);
    refl.set_size(1280, 720, &mut mips);
    assert_eq!((refl.width, refl.height, refl.mip_count), (640, 360, 7));

    // A constant-colour full-screen triangle stands in for the terrain draw.
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fill"),
        source: wgpu::ShaderSource::Wgsl(
            "@vertex fn vs(@builtin(vertex_index) v: u32) -> @builtin(position) vec4f {
               let p = vec2f(f32((v << 1u) & 2u), f32(v & 2u)) * 2.0 - 1.0; return vec4f(p, 0.5, 1.0); }
             @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0, 0.5, 0.25, 1.0); }".into(),
        ),
    });
    let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("fill"),
        layout: None,
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::Rgba16Float.into())] }),
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Greater), stencil: Default::default(), bias: Default::default() }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    let cam = ReflectionCamera { eye: [0.0, 5.0, 10.0], target: [0.0; 3], up: Some([0.0, 1.0, 0.0]), aspect: Some(16.0 / 9.0), fov_y: Some(50f32.to_radians()), near: Some(0.5), far: Some(80000.0) };
    let mut enc = device.create_command_encoder(&Default::default());
    // Below the water: skipped.
    let under = ReflectionCamera { eye: [0.0, -1.0, 0.0], ..cam };
    assert!(!refl.encode_render(&mut enc, &under, true, |_, _, _, _, _| panic!("submerged"), None));
    // Culled by the visibility callback.
    let none: &dyn Fn(&[f32; 24]) -> bool = &|_| false;
    assert!(!refl.encode_render(&mut enc, &cam, true, |_, _, _, _, _| panic!("culled"), Some(none)));
    assert!(!refl.active && refl.active_view == refl.empty_view);
    let mut clip = None;
    let all: &dyn Fn(&[f32; 24]) -> bool = &|_| true;
    assert!(refl.encode_render(&mut enc, &cam, true, |pass, _buf, _vp, sea_clip, _ob| {
        clip = Some(sea_clip);
        pass.set_pipeline(&pipe);
        pass.draw(0..3, 0..1);
    }, Some(all)));
    assert_eq!(clip, Some(true), "oblique plane should be installed for this view");
    assert!(refl.needs_mips());
    {
        let mut cp = enc.begin_compute_pass(&Default::default());
        refl.encode_mips(&mut cp);
    }
    queue.submit([enc.finish()]);
    assert!(!refl.needs_mips());
    assert_mat("textureMatrix", &refl.texture_matrix, &TEXTURE_MATRIX_JS, 1e-6);
    assert_mat("reflViewProj", &refl.refl_view_proj, &REFL_VIEW_PROJ_JS, 1e-6);
    assert_eq!(refl.refl_eye, [0.0, -5.0, 10.0]);

    let tex = refl.color_tex.as_ref().unwrap();
    for mip in [0, 3, 6] {
        let (w, h, px) = headless::read_rgba16f(&device, &queue, tex, 0, mip);
        let c = px[(h / 2 * w + w / 2) as usize];
        eprintln!("reflection mip {mip} ({w}x{h}) centre {c:?}");
        assert!((c[0] - 1.0).abs() < 1e-2 && (c[1] - 0.5).abs() < 1e-2 && (c[2] - 0.25).abs() < 1e-2, "mip {mip}: {c:?}");
    }
}
