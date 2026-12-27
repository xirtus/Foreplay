//! Late look: the mouse turns a frame that is already queued.
//!
//! A frame takes as long to show as the CPU and GPU need for it, and until now
//! it kept the mouse position from its very start. With late look the frame is
//! drawn as before, a little wider than the window; then, as its last work, the
//! GPU reads the newest mouse sample from memory the host is still writing and
//! redraws the finished picture from the camera the mouse asks for by now
//! (`shaders/late_look.wgsl`, depth-aware, so an orbit camera keeps the hero in
//! place while the background turns). The HUD goes on top, unmoved. The next
//! tick applies the same motion to the real camera, so nothing drifts.
//!
//! The memory has the layout of the SexOS late-input page
//! (`crates/sex-pdx/src/late_input.rs` there), so a SexOS program only attaches
//! [`LateLook::page`] to its driver. Other hosts call [`LateLook::put`]. Vulkan
//! only: wgpu has no buffer the CPU may write while the GPU uses it, so this one
//! is made through `wgpu::hal`.

use bevy_math::{Mat3, Vec2, Vec3};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{fence, AtomicU32, Ordering};

/// The input page (4 KiB) and our records of what each frame took.
const PAGE_WORDS: usize = 1024;
const RECORDS: u32 = 8;
const BYTES: u64 = (PAGE_WORDS as u64 + RECORDS as u64 * 8) * 4;
const SAMPLES: u32 = 64;

/// How much wider than the window a frame is drawn, so a turn finds picture
/// beyond the old edge (tan of the half angle).
pub const MARGIN: f32 = 1.05;

/// The camera of a frame whose view follows the mouse.
#[derive(Clone, Copy, Debug)]
pub struct LateView {
    /// What the camera turns around (its own eye in first person).
    pub pivot: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub pitch_min: f32,
    pub pitch_max: f32,
}

/// The mouse as the frame's own simulation knew it.
#[derive(Clone, Copy, Debug, Default)]
pub struct LateMouse {
    /// Pointer position (window pixels) of the last motion the game was given.
    pub base: Vec2,
    /// Motion the game was given but has not stepped yet (radians).
    pub owed: Vec2,
    pub sensitivity: f32,
}

/// What a frame's GPU work took, see [`LateLook::taken`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Taken {
    pub frame: u32,
    /// Sample number, 0 = there was none.
    pub seq: u32,
    /// The sample's time stamp (the host's clock).
    pub tsc: u64,
    /// Yaw and pitch it added (radians).
    pub motion: Vec2,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    eye0: [f32; 4],
    right0: [f32; 4],
    up0: [f32; 4],
    fwd0: [f32; 4],
    pivot: [f32; 4],
    look: [f32; 4],
    base: [f32; 4],
    shown: [f32; 4],
    slot: [u32; 4],
}

/// The frame about to be shown: what [`LateLook::encode`] needs of it.
#[derive(Debug)]
pub struct Shot<'a> {
    pub eye: Vec3,
    pub target: Vec3,
    /// Vertical field of view of the window (degrees); the frame itself was
    /// drawn with [`widened`].
    pub fov_deg: f32,
    pub aspect: f32,
    pub near: f32,
    pub depth: &'a wgpu::TextureView,
    pub out: &'a wgpu::TextureView,
    pub format: wgpu::TextureFormat,
}

/// Field of view to draw with so [`MARGIN`] is left on every side (degrees).
pub fn widened(fov_deg: f32) -> f32 {
    ((fov_deg.to_radians() * 0.5).tan() * MARGIN).atan().to_degrees() * 2.0
}

/// Camera basis (right, up, forward) of a look direction, as the game's
/// `yaw_axes`. The shader's `basis`.
pub fn basis(yaw: f32, pitch: f32) -> Mat3 {
    let (s, c) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let right = Vec3::new(c, 0.0, s);
    let fwd = Vec3::new(s * cp, sp, -c * cp);
    Mat3::from_cols(right, right.cross(fwd), fwd)
}

/// The records of what frames took, for another thread than the renderer's.
#[derive(Clone, Copy, Debug)]
pub struct Records(NonNull<AtomicU32>);

// SAFETY: as for `LateLook`: mapped for the life of the process and only used atomically.
unsafe impl Send for Records {}

impl Records {
    /// As [`LateLook::taken`].
    pub fn taken(&self, frame: u32) -> Option<Taken> {
        let r = PAGE_WORDS + (frame % RECORDS) as usize * 8;
        // SAFETY: `r + i` is below `BYTES / 4`, inside the mapping, and aligned.
        let w = |i: usize| unsafe { &*self.0.as_ptr().add(r + i) }.load(Ordering::Acquire);
        (frame != 0 && w(0) == frame).then(|| Taken {
            frame,
            seq: w(1),
            tsc: w(2) as u64 | (w(3) as u64) << 32,
            motion: Vec2::new(f32::from_bits(w(4)), f32::from_bits(w(5))),
        })
    }
}

/// The renderer's late-look state.
#[derive(Debug)]
pub struct LateLook {
    /// The mapping of `page_buf`.
    page: NonNull<AtomicU32>,
    params: wgpu::Buffer,
    camera: wgpu::Buffer,
    sampler: wgpu::Sampler,
    module: wgpu::ShaderModule,
    latch: wgpu::ComputePipeline,
    latch_bgl: wgpu::BindGroupLayout,
    page_buf: wgpu::Buffer,
    warp_bgl: wgpu::BindGroupLayout,
    warps: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    /// The graded frame before the turn, by size and format, plus its cached latch bind group.
    color: Option<(u32, u32, wgpu::TextureFormat, wgpu::TextureView, wgpu::BindGroup)>,
    /// Cached warp bind group keyed by `(color_view, depth_view)`.
    warp_bg: Option<(wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup)>,
    frame: u32,
    /// This frame's camera and mouse; `None` shows the frame as drawn.
    pub view: Option<(LateView, LateMouse)>,
}

// SAFETY: `page` points at device memory that stays mapped for the life of the
// process, and every access through it is atomic.
unsafe impl Send for LateLook {}
// SAFETY: as above.
unsafe impl Sync for LateLook {}

impl LateLook {
    /// `None` where the CPU cannot write memory a queued frame reads (not Vulkan).
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        let (page_buf, page) = shared::buffer(device, BYTES)?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("late look"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/late_look.wgsl").into()),
        });
        let buf = |label, size: u64, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let params = buf("late params", std::mem::size_of::<Params>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let camera = buf("late camera", 64, wgpu::BufferUsages::STORAGE);
        let latch = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("late latch"),
            layout: None,
            module: &module,
            entry_point: Some("latch"),
            compilation_options: Default::default(),
            cache: None,
        });
        let latch_bgl = latch.get_bind_group_layout(0);
        let frag = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
        let tex = |sample_type| wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let whole = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let warp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("late warp"),
            entries: &[
                frag(0, whole(wgpu::BufferBindingType::Uniform)),
                frag(3, whole(wgpu::BufferBindingType::Storage { read_only: true })),
                frag(4, tex(wgpu::TextureSampleType::Float { filterable: true })),
                frag(5, tex(wgpu::TextureSampleType::Depth)),
                frag(6, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        Some(Self { page, params, camera, sampler, module, latch, latch_bgl, page_buf, warp_bgl, warps: HashMap::new(), color: None, warp_bg: None, frame: 0, view: None })
    }

    /// The 4 KiB input page, for a host whose system or driver fills it. It stays
    /// mapped for the life of the process.
    pub fn page(&self) -> *mut u8 {
        self.page.as_ptr().cast()
    }

    fn word(&self, i: usize) -> &AtomicU32 {
        assert!(i < BYTES as usize / 4);
        // SAFETY: inside the mapping, aligned, and only ever used atomically here.
        unsafe { &*self.page.as_ptr().add(i) }
    }

    /// Write the newest pointer position (window pixels) with the host's time
    /// stamp. Callable any time, from one thread, also while frames are queued.
    pub fn put(&self, x: i16, y: i16, tsc: u64) {
        let seq = self.word(2).load(Ordering::Relaxed).wrapping_add(1).max(1);
        let at = 16 + ((seq - 1) % SAMPLES) as usize * 8;
        self.word(at).store(0, Ordering::Relaxed);
        fence(Ordering::Release);
        self.word(at + 5).store(x as u16 as u32 | (y as u16 as u32) << 16, Ordering::Relaxed);
        self.word(at + 6).store(tsc as u32, Ordering::Relaxed);
        self.word(at + 7).store((tsc >> 32) as u32, Ordering::Relaxed);
        self.word(at).store(seq, Ordering::Release);
        self.word(2).store(seq, Ordering::Release);
    }

    /// Number of the last frame encoded (from 1).
    pub fn frame(&self) -> u32 {
        self.frame
    }

    /// What `frame` took, once its GPU work is done and for a few frames after.
    pub fn taken(&self, frame: u32) -> Option<Taken> {
        self.records().taken(frame)
    }

    pub fn records(&self) -> Records {
        Records(self.page)
    }

    /// Where to grade the frame that [`Self::encode`] will turn.
    pub fn color(&mut self, device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat) -> wgpu::TextureView {
        if let Some((cw, ch, cf, v, _)) = &self.color
            && (*cw, *ch, *cf) == (w, h, format)
        {
            return v.clone();
        }
        let t = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("late color"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let v = t.create_view(&Default::default());
        // `color` is bound so the latch waits for the picture: without that nothing
        // orders it after the scene, and a GPU may read the mouse early.
        let latch_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("late latch"),
            layout: &self.latch_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.page_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.camera.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&v) },
            ],
        });
        self.warp_bg = None;
        self.color = Some((w, h, format, v.clone(), latch_bg));
        v
    }

    /// The frame's last scene work: take the newest mouse sample and draw the
    /// frame in [`Self::color`] from the camera it asks for.
    pub fn encode(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, shot: &Shot<'_>) {
        let (Some((view, mouse)), Some((_, _, _, color, latch_bg))) = (self.view, &self.color) else { return };
        self.frame = self.frame.wrapping_add(1).max(1);
        let fwd = (shot.target - shot.eye).normalize_or(Vec3::NEG_Z);
        let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(fwd);
        let ty = (shot.fov_deg.to_radians() * 0.5).tan();
        let tx = ty * shot.aspect;
        let params = Params {
            eye0: shot.eye.extend(0.0).to_array(),
            right0: right.extend(tx * MARGIN).to_array(),
            up0: up.extend(ty * MARGIN).to_array(),
            fwd0: fwd.extend(shot.near).to_array(),
            pivot: view.pivot.extend(view.pivot.distance(shot.eye)).to_array(),
            look: [view.yaw, view.pitch, mouse.sensitivity, 1.0],
            base: [mouse.base.x, mouse.base.y, mouse.owed.x, mouse.owed.y],
            shown: [tx, ty, view.pitch_min, view.pitch_max],
            slot: [self.frame % RECORDS, self.frame, 0, 0],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("late latch"), timestamp_writes: None });
            cp.set_pipeline(&self.latch);
            cp.set_bind_group(0, latch_bg, &[]);
            cp.dispatch_workgroups(1, 1, 1);
        }
        let bg = match &self.warp_bg {
            Some((c, d, bg)) if c == color && d == shot.depth => bg.clone(),
            _ => {
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("late warp"),
                    layout: &self.warp_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: self.camera.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(color) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(shot.depth) },
                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    ],
                });
                self.warp_bg = Some((color.clone(), shot.depth.clone(), bg.clone()));
                bg
            }
        };
        let pipe = self.warps.entry(shot.format).or_insert_with(|| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("late warp"), bind_group_layouts: &[Some(&self.warp_bgl)], immediate_size: 0 });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("late warp"),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &self.module, entry_point: Some("vs_warp"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &self.module,
                    entry_point: Some("fs_warp"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: shot.format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        });
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("late warp"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: shot.out,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        });
        rp.set_pipeline(pipe);
        rp.set_bind_group(0, &bg, &[]);
        rp.draw(0..3, 0..1);
    }
}

/// A buffer the CPU keeps mapped while the GPU uses it.
#[cfg(any(target_os = "windows", target_os = "linux", target_os = "android", target_os = "freebsd", target_os = "hermit"))]
mod shared {
    use super::{AtomicU32, NonNull};
    use ash::vk;
    use wgpu::hal::api::Vulkan;

    pub fn buffer(device: &wgpu::Device, bytes: u64) -> Option<(wgpu::Buffer, NonNull<AtomicU32>)> {
        // SAFETY: the handles are only used here, while `device` lives.
        let hal = unsafe { device.as_hal::<Vulkan>() }?;
        let raw = hal.raw_device();
        let desc = wgpu::BufferDescriptor { label: Some("late page"), size: bytes, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false };
        // SAFETY: plain Vulkan object creation on a live device, every result checked.
        // The memory is never freed or unmapped: the page may be written by the
        // host's driver at any time until the process ends.
        unsafe {
            let info = vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::STORAGE_BUFFER);
            let buf = raw.create_buffer(&info, None).ok()?;
            let need = raw.get_buffer_memory_requirements(buf);
            let types = hal.shared_instance().raw_instance().get_physical_device_memory_properties(hal.raw_physical_device());
            let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            // System memory first: the GPU reads this once a frame, the CPU writes it often.
            let pick = |avoid: vk::MemoryPropertyFlags| {
                (0..types.memory_type_count).find(|&i| {
                    let f = types.memory_types[i as usize].property_flags;
                    need.memory_type_bits & (1 << i) != 0 && f.contains(want) && !f.intersects(avoid)
                })
            };
            let kind = pick(vk::MemoryPropertyFlags::DEVICE_LOCAL).or_else(|| pick(vk::MemoryPropertyFlags::empty()));
            let ptr = kind.and_then(|kind| {
                let memory = raw.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(kind), None).ok()?;
                let ptr = raw.bind_buffer_memory(buf, memory, 0).and_then(|()| raw.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()));
                match ptr {
                    Ok(p) => NonNull::new(p.cast::<AtomicU32>()),
                    Err(_) => {
                        raw.free_memory(memory, None);
                        None
                    }
                }
            });
            let Some(ptr) = ptr else {
                raw.destroy_buffer(buf, None);
                return None;
            };
            std::ptr::write_bytes(ptr.as_ptr().cast::<u8>(), 0, bytes as usize);
            drop(hal);
            Some((device.create_buffer_from_hal::<Vulkan>(wgpu::hal::vulkan::Buffer::from_raw(buf), &desc), ptr))
        }
    }
}

#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "android", target_os = "freebsd", target_os = "hermit")))]
mod shared {
    pub fn buffer(_: &wgpu::Device, _: u64) -> Option<(wgpu::Buffer, super::NonNull<super::AtomicU32>)> {
        None
    }
}

#[cfg(test)]
mod tests;
