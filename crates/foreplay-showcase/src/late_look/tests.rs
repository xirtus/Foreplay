use super::*;
use bevy_math::Mat4;

const W: u32 = 320;
const H: u32 = 180;
const FOV: f32 = 70.0;
const EYE: Vec3 = Vec3::new(1.0, 2.0, 3.0);

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    pollster::block_on(adapter.request_device(&Default::default())).ok()
}

/// A room the shader and the CPU can both draw: a checkered shell at 30 m and,
/// in front, a red post at `POST` (the orbit camera's hero).
const POST: Vec3 = Vec3::new(1.0, 2.0, -1.0);
const SCENE: &str = "
struct U { m: mat4x4<f32>, eye: vec4<f32>, post: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;
struct O { @location(0) c: vec4<f32>, @builtin(frag_depth) d: f32 };
struct V { @builtin(position) pos: vec4<f32>, @location(0) ndc: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    let q = vec2(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return V(vec4(q, 0.0, 1.0), q);
}
@fragment fn fs(v: V) -> O {
    // m: columns are right*tx, up*ty, fwd
    let ray = (u.m * vec4(v.ndc, 1.0, 0.0)).xyz;
    let dir = normalize(ray);
    let o = u.eye.xyz - u.post.xyz;
    let b = dot(o, dir); let c = dot(o, o) - 0.25; let k = b * b - c;
    if (k > 0.0) { let t = -b - sqrt(k); return O(vec4(1.0, 0.0, 0.0, 1.0), 0.25 / (t / length(ray))); }
    let bs = dot(u.eye.xyz, dir); let ks = bs * bs - dot(u.eye.xyz, u.eye.xyz) + 900.0;
    let t = -bs + sqrt(ks);
    let n = normalize(u.eye.xyz + dir * t);
    let s = 0.5 + 0.5 * sin(atan2(n.x, -n.z) * 12.0) * cos(n.y * 9.0);
    return O(vec4(0.0, s, 1.0 - s, 1.0), 0.25 / (t / length(ray)));
}";

struct Rig {
    device: wgpu::Device,
    queue: wgpu::Queue,
    late: LateLook,
    scene: wgpu::RenderPipeline,
}

impl Rig {
    fn new() -> Option<Self> {
        let (device, queue) = device()?;
        let late = LateLook::new(&device)?;
        let m = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SCENE.into()) });
        let scene = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState { module: &m, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &m, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())] }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        Some(Self { device, queue, late, scene })
    }

    fn texture(&self, format: wgpu::TextureFormat) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    fn draw(&self, enc: &mut wgpu::CommandEncoder, eye: Vec3, b: Mat3, fov: f32, color: &wgpu::TextureView, depth: &wgpu::TextureView) {
        use wgpu::util::DeviceExt;
        let ty = (fov.to_radians() * 0.5).tan();
        let tx = ty * W as f32 / H as f32;
        let m = Mat4::from_cols((b.x_axis * tx).extend(0.0), (b.y_axis * ty).extend(0.0), b.z_axis.extend(0.0), bevy_math::Vec4::W);
        let mut u = m.to_cols_array().to_vec();
        u.extend(eye.extend(0.0).to_array());
        u.extend(POST.extend(0.0).to_array());
        let ub = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&u), usage: wgpu::BufferUsages::UNIFORM });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.scene.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }] });
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: color, depth_slice: None, resolve_target: None, ops: Default::default() })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
            ..Default::default()
        });
        rp.set_pipeline(&self.scene);
        rp.set_bind_group(0, &bg, &[]);
        rp.draw(0..3, 0..1);
    }

    fn pixels(&self, mut enc: wgpu::CommandEncoder, t: &wgpu::Texture, queued: impl FnOnce()) -> Vec<u8> {
        let row = (W * 4).next_multiple_of(256);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * H) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        enc.copy_texture_to_buffer(
            t.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } },
            t.size(),
        );
        self.queue.submit([enc.finish()]);
        queued();
        buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let d = buf.slice(..).get_mapped_range().expect("range");
        (0..H).flat_map(|y| d[(y * row) as usize..(y * row + W * 4) as usize].to_vec()).collect()
    }

    /// Draws at (`yaw`, `pitch`), late-looks by `counts` at 0.002 rad each, and
    /// returns that and the scene drawn from the turned camera itself.
    fn run(&mut self, orbit: bool, yaw: f32, pitch: f32, counts: (i16, i16)) -> (Vec<u8>, Vec<u8>, Taken) {
        let rgba = wgpu::TextureFormat::Rgba8Unorm;
        let sens = 0.002;
        let camera = |y: f32, p: f32| {
            let b = basis(y, p);
            (if orbit { POST - b.z_axis * 4.0 } else { EYE }, b)
        };
        let (eye, b) = camera(yaw, pitch);
        let (dt, out, truth) = (self.texture(wgpu::TextureFormat::Depth32Float), self.texture(rgba), self.texture(rgba));
        let v = |t: &wgpu::Texture| t.create_view(&Default::default());
        let (dv, ov, tv) = (v(&dt), v(&out), v(&truth));
        let color = self.late.color(&self.device, W, H, rgba);
        let base = Vec2::new(100.0, 50.0);
        self.late.put(100 + counts.0, 50 + counts.1, 0x1_2345_6789);
        self.late.view = Some((LateView { pivot: if orbit { POST } else { eye }, yaw, pitch, pitch_min: -1.25, pitch_max: 1.2 }, LateMouse { base, owed: Vec2::ZERO, sensitivity: sens }));
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.draw(&mut enc, eye, b, widened(FOV), &color, &dv);
        let shot = Shot { eye, target: eye + b.z_axis, fov_deg: FOV, aspect: W as f32 / H as f32, near: 0.25, depth: &dv, out: &ov, format: rgba };
        self.late.encode(&self.device, &self.queue, &mut enc, &shot);
        let got = self.pixels(enc, &out, || ());
        let taken = self.late.taken(self.late.frame()).expect("record");
        let (eye, b) = camera(yaw + counts.0 as f32 * sens, pitch - counts.1 as f32 * sens);
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.draw(&mut enc, eye, b, FOV, &tv, &dv);
        (got, self.pixels(enc, &truth, || ()), taken)
    }
}

/// Share of pixels, `edge` away from the sides, that differ by more than 24 levels.
fn wrong(a: &[u8], b: &[u8], edge: u32) -> f32 {
    let (mut bad, mut n) = (0u32, 0u32);
    for y in edge..H - edge {
        for x in edge..W - edge {
            let i = ((y * W + x) * 4) as usize;
            n += 1;
            bad += (0..3).any(|c| a[i + c].abs_diff(b[i + c]) > 24) as u32;
        }
    }
    bad as f32 / n as f32
}

#[test]
fn basis_matches_the_games_axes() {
    for yaw in [-2.0f32, 0.0, 0.7, 3.0] {
        let (f, r) = crate::play::game::yaw_axes(yaw);
        let b = basis(yaw, 0.0);
        assert!((b.z_axis - f).length() < 1e-6 && (b.x_axis - r).length() < 1e-6);
        assert!((b.y_axis - Vec3::Y).length() < 1e-6);
    }
    assert!(basis(0.3, 0.5).z_axis.y > 0.0, "pitch up looks up");
}

#[test]
fn turned_frame_is_the_frame_the_new_camera_would_draw() {
    let Some(mut rig) = Rig::new() else {
        eprintln!("skipped: no Vulkan device");
        return;
    };
    // (orbit, counts, pixels from the edge the margin cannot cover, wrong share allowed)
    for (orbit, counts, edge, allowed) in [(false, (0, 0), 0, 0.005), (false, (15, -10), 0, 0.01), (true, (0, 0), 0, 0.005), (true, (15, 10), 0, 0.02), (false, (60, 20), 24, 0.01), (true, (-60, 20), 24, 0.04)] {
        let (got, want, taken) = rig.run(orbit, 0.4, -0.1, counts);
        let bad = wrong(&got, &want, edge);
        println!("orbit={orbit} counts={counts:?} wrong={:.3}%", bad * 100.0);
        assert!(bad <= allowed, "orbit={orbit} counts={counts:?}: {:.2}% wrong", bad * 100.0);
        assert_eq!(taken.tsc, 0x1_2345_6789);
        assert!((taken.motion - Vec2::new(counts.0 as f32, -counts.1 as f32) * 0.002).length() < 1e-5);
    }
}

#[test]
fn far_motion_and_the_pitch_limit_hold() {
    let Some(mut rig) = Rig::new() else { return };
    let (_, _, taken) = rig.run(false, 0.0, 0.0, (5000, 0));
    assert!((taken.motion.x - 0.6).abs() < 1e-6);
    // looking up at the limit already: a further push leaves the picture as it is
    let (got, _, _) = rig.run(false, 0.0, 1.2, (0, -40));
    let (still, _, _) = rig.run(false, 0.0, 1.2, (0, 0));
    assert!(wrong(&got, &still, 0) < 0.005);
}

#[test]
fn no_sample_shows_the_frame_as_drawn() {
    let Some(rig) = Rig::new() else { return };
    assert_eq!(rig.late.taken(0), None);
    assert_eq!(rig.late.taken(1), None);
}
