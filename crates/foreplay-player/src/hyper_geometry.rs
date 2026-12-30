// SPDX-License-Identifier: MPL-2.0
//! Draw local, editor-source LOD0 geometry. Mirrors UStaticMesh::GetMaterial
//! (Engine/Private/StaticMesh.cpp) and UMeshComponent::GetMaterial
//! (Engine/Private/Components/MeshComponent.cpp) for slot / instance selection.
//! All UE decoding stays in the optional offline process. This module accepts
//! only bounded arrays, numeric material IDs and raw RGBA thumbnails.
#[path = "hyper_geometry/basic.rs"]
mod basic;
mod cells;
pub(crate) mod field;
type InstanceRow = ([f32; 28], Bounds, usize);
mod detail;
pub(crate) mod outliner;
#[path = "hyper_geometry/visibility.rs"]
pub(crate) mod visibility;
use bevy_math::{Mat4, Vec3};
use foreplay_player::hyper::Draw;
// Up to 256 placements. A bent fence uses several models per placement.
const BUILD_LIMIT: usize = 256 * 12;
const PROP_LIMIT: usize = 32;
const EXTRA: usize = BUILD_LIMIT + PROP_LIMIT;
use std::cell::{Cell, RefCell};
use std::sync::{Condvar, Mutex};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    path::Path,
};
use visibility::{Bounds, Frustum};
use wgpu::{util::DeviceExt, *};

// Store a per-instance linear albedo in the unused fourth components
// of the three normal columns. RGB includes black, so offset the first
// channel to distinguish it from an unmodified material.
fn packed_normals(row: &mut [f32; 28], normal: Mat4) {
    for (col, axis) in [normal.x_axis, normal.y_axis, normal.z_axis]
        .into_iter()
        .enumerate()
    {
        row[16 + col * 4..20 + col * 4].copy_from_slice(&axis.truncate().extend(0.).to_array());
    }
}
pub(crate) fn bytes(path: &Path, limit: u64) -> Result<Vec<u8>, String> {
    let meta = path
        .symlink_metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() || meta.len() > limit {
        return Err("invalid mounted file".into());
    }
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    if data.len() as u64 != meta.len() {
        return Err("mount changed during read".into());
    }
    Ok(data)
}

/// Byte-budgeted parallel ordered loader: up to `workers` threads read & decode
/// items ahead of `consume`, capping reserved in-flight bytes at `byte_budget`.
/// Always admits `idx == consume` so a single asset larger than `byte_budget`
/// streams solo without deadlocking.
struct WindowState<T> {
    next: usize,
    consume: usize,
    in_flight: usize,
    active_workers: usize,
    ready: BTreeMap<usize, Result<(usize, T), String>>,
    aborted: bool,
}

struct BudgetWindow<T> {
    budget: usize,
    state: Mutex<WindowState<T>>,
    cv: Condvar,
}

/// RAII reservation that returns `bytes` to the window on drop even on error or unwind.
struct Reservation<'a, T> {
    window: &'a BudgetWindow<T>,
    bytes: usize,
}

impl<T> Reservation<'_, T> {
    fn defuse(mut self) -> usize {
        let b = self.bytes;
        self.bytes = 0;
        b
    }
}

impl<T> Drop for Reservation<'_, T> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let mut s = self.window.state.lock().unwrap_or_else(|e| e.into_inner());
            s.in_flight = s.in_flight.saturating_sub(self.bytes);
            self.window.cv.notify_all();
        }
    }
}

struct WorkerGuard<'a, T>(&'a BudgetWindow<T>);
impl<T> Drop for WorkerGuard<'_, T> {
    fn drop(&mut self) {
        let mut s = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        s.active_workers = s.active_workers.saturating_sub(1);
        self.0.cv.notify_all();
    }
}

/// Ensures blocked workers wake and exit before `std::thread::scope` joins on
/// early return or consumer panic.
struct ScopeAbort<'a, T>(&'a BudgetWindow<T>);
impl<T> Drop for ScopeAbort<'_, T> {
    fn drop(&mut self) {
        let mut s = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        s.aborted = true;
        self.0.cv.notify_all();
    }
}

impl<T> BudgetWindow<T> {
    fn new(budget: usize, active_workers: usize) -> Self {
        Self {
            budget,
            state: Mutex::new(WindowState {
                next: 0,
                consume: 0,
                in_flight: 0,
                active_workers,
                ready: BTreeMap::new(),
                aborted: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn reserve(&self, idx: usize, bytes: usize) -> Option<Reservation<'_, T>> {
        let mut s = self.state.lock().unwrap();
        loop {
            if s.aborted {
                return None;
            }
            if idx == s.consume || s.in_flight.saturating_add(bytes) <= self.budget {
                s.in_flight = s.in_flight.saturating_add(bytes);
                return Some(Reservation {
                    window: self,
                    bytes,
                });
            }
            s = self.cv.wait(s).unwrap();
        }
    }

    fn release(&self, bytes: usize) {
        if bytes > 0 {
            let mut s = self.state.lock().unwrap();
            s.in_flight = s.in_flight.saturating_sub(bytes);
            self.cv.notify_all();
        }
    }
}

fn stream_bounded<T, F>(
    count: usize,
    byte_budget: usize,
    produce: F,
    mut consume_item: impl FnMut(usize, T) -> Result<(), String>,
) -> Result<(), String>
where
    T: Send,
    F: Fn(usize, &BudgetWindow<T>) -> Result<Option<(usize, T)>, String> + Sync,
{
    if count == 0 {
        return Ok(());
    }
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 6)
        .min(count);
    let win = BudgetWindow::new(byte_budget, workers);
    if workers == 1 {
        for idx in 0..count {
            if let Some((reserved, item)) = produce(idx, &win)? {
                let _res = Reservation {
                    window: &win,
                    bytes: reserved,
                };
                consume_item(idx, item)?;
            }
            win.state.lock().unwrap().consume = idx + 1;
        }
        return Ok(());
    }
    std::thread::scope(|scope| {
        let _abort = ScopeAbort(&win);
        for _ in 0..workers {
            let win = &win;
            let produce = &produce;
            scope.spawn(move || {
                let _guard = WorkerGuard(win);
                loop {
                    let idx = {
                        let mut s = win.state.lock().unwrap();
                        if s.aborted || s.next >= count {
                            return;
                        }
                        let i = s.next;
                        s.next += 1;
                        i
                    };
                    match produce(idx, win) {
                        Ok(Some((reserved, item))) => {
                            let mut s = win.state.lock().unwrap();
                            s.ready.insert(idx, Ok((reserved, item)));
                            win.cv.notify_all();
                        }
                        Ok(None) => return,
                        Err(e) => {
                            let mut s = win.state.lock().unwrap();
                            s.ready.insert(idx, Err(e));
                            s.aborted = true;
                            win.cv.notify_all();
                            return;
                        }
                    }
                }
            });
        }
        let mut first_err: Option<String> = None;
        for idx in 0..count {
            let entry = {
                let mut s = win.state.lock().unwrap();
                loop {
                    if let Some(r) = s.ready.remove(&idx) {
                        break Some(r);
                    }
                    if s.active_workers == 0 {
                        break None;
                    }
                    s = win.cv.wait(s).unwrap();
                }
            };
            match entry {
                Some(Ok((reserved, item))) => {
                    let _res = Reservation {
                        window: &win,
                        bytes: reserved,
                    };
                    if first_err.is_none() {
                        if let Err(e) = consume_item(idx, item) {
                            first_err = Some(e);
                            let mut s = win.state.lock().unwrap();
                            s.aborted = true;
                            win.cv.notify_all();
                        }
                    }
                }
                Some(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                None => {}
            }
            let mut s = win.state.lock().unwrap();
            s.consume = idx + 1;
            win.cv.notify_all();
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })
}

enum ReadStatus {
    Missing,
    Aborted,
    Data(usize, Vec<u8>),
}

/// Reads a mounted file with symlink safety and byte-budget reservation before allocation.
fn read_reserved<T>(path: &Path, limit: u64, idx: usize, win: &BudgetWindow<T>) -> Result<ReadStatus, String> {
    let meta = match path.symlink_metadata() {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(ReadStatus::Missing),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    if !meta.is_file() || meta.len() > limit {
        return Err("invalid mounted file".into());
    }
    let Some(res) = win.reserve(idx, meta.len() as usize) else {
        return Ok(ReadStatus::Aborted);
    };
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    if data.len() as u64 != meta.len() {
        return Err("mount changed during read".into());
    }
    Ok(ReadStatus::Data(res.defuse(), data))
}

fn word(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(data[at..at + 4].try_into().unwrap())
}

fn picture_view(data: &[u8]) -> Result<(u32, u32, &[u8]), String> {
    if data.len() < 16 || &data[..8] != b"FPUETEX1" {
        return Err("texture magic".into());
    }
    let (w, h) = (word(data, 8), word(data, 12));
    if !(1..=512).contains(&w) || !(1..=512).contains(&h) || data.len() != 16 + (w * h * 4) as usize
    {
        return Err("texture dimensions".into());
    }
    Ok((w, h, &data[16..]))
}

pub(crate) fn picture(data: &[u8]) -> Result<image::RgbaImage, String> {
    let (w, h, pixels) = picture_view(data)?;
    image::RgbaImage::from_raw(w, h, pixels.to_vec()).ok_or_else(|| "texture extent".into())
}

/// Bitwise-exact match for `image::imageops::thumbnail` on power-of-2 / even / 1xN / Nx1 steps.
/// Writes directly into `dst[..nw*nh*4]` without allocating per mip level.
/// Returns `false` when odd dimensions require falling back to `image::imageops::thumbnail`.
fn downsample_thumbnail_exact(src: &[u8], w: u32, h: u32, dst: &mut [u8]) -> bool {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    if w >= 2 && h >= 2 && w & 1 == 0 && h & 1 == 0 {
        let src_stride = (w * 4) as usize;
        let dst_stride = (nw * 4) as usize;
        for y in 0..nh as usize {
            let r0 = (y * 2) * src_stride;
            let r1 = r0 + src_stride;
            let drow = y * dst_stride;
            for x in 0..nw as usize {
                let s0 = r0 + x * 8;
                let s1 = s0 + 4;
                let s2 = r1 + x * 8;
                let s3 = s2 + 4;
                let d = drow + x * 4;
                let p0 = [src[s0], src[s0 + 1], src[s0 + 2], src[s0 + 3]];
                let p1 = [src[s1], src[s1 + 1], src[s1 + 2], src[s1 + 3]];
                let p2 = [src[s2], src[s2 + 1], src[s2 + 2], src[s2 + 3]];
                let p3 = [src[s3], src[s3 + 1], src[s3 + 2], src[s3 + 3]];
                for c in 0..4 {
                    dst[d + c] = ((u16::from(p0[c])
                        + u16::from(p1[c])
                        + u16::from(p2[c])
                        + u16::from(p3[c])
                        + 2)
                        >> 2) as u8;
                }
            }
        }
        true
    } else if w == 1 && h >= 2 && h & 1 == 0 {
        for y in 0..nh as usize {
            let s0 = y * 8;
            let s1 = s0 + 4;
            let d = y * 4;
            let p0 = [src[s0], src[s0 + 1], src[s0 + 2], src[s0 + 3]];
            let p1 = [src[s1], src[s1 + 1], src[s1 + 2], src[s1 + 3]];
            for c in 0..4 {
                dst[d + c] = ((u16::from(p0[c]) + u16::from(p1[c]) + 1) >> 1) as u8;
            }
        }
        true
    } else if h == 1 && w >= 2 && w & 1 == 0 {
        for x in 0..nw as usize {
            let s0 = x * 8;
            let s1 = s0 + 4;
            let d = x * 4;
            let p0 = [src[s0], src[s0 + 1], src[s0 + 2], src[s0 + 3]];
            let p1 = [src[s1], src[s1 + 1], src[s1 + 2], src[s1 + 3]];
            for c in 0..4 {
                dst[d + c] = ((u16::from(p0[c]) + u16::from(p1[c]) + 1) >> 1) as u8;
            }
        }
        true
    } else {
        false
    }
}

/// In-place version for mip >= 1 where `src` and `dst` share the single reused scratch buffer.
/// Safe because destination offset `(y * nw + x) * 4` never overtakes source offset `(2*y * w + 2*x) * 4`.
fn downsample_thumbnail_in_place(buf: &mut [u8], w: u32, h: u32) -> bool {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    if w >= 2 && h >= 2 && w & 1 == 0 && h & 1 == 0 {
        let src_stride = (w * 4) as usize;
        let dst_stride = (nw * 4) as usize;
        for y in 0..nh as usize {
            let r0 = (y * 2) * src_stride;
            let r1 = r0 + src_stride;
            let drow = y * dst_stride;
            for x in 0..nw as usize {
                let s0 = r0 + x * 8;
                let s1 = s0 + 4;
                let s2 = r1 + x * 8;
                let s3 = s2 + 4;
                let d = drow + x * 4;
                let p0 = [buf[s0], buf[s0 + 1], buf[s0 + 2], buf[s0 + 3]];
                let p1 = [buf[s1], buf[s1 + 1], buf[s1 + 2], buf[s1 + 3]];
                let p2 = [buf[s2], buf[s2 + 1], buf[s2 + 2], buf[s2 + 3]];
                let p3 = [buf[s3], buf[s3 + 1], buf[s3 + 2], buf[s3 + 3]];
                for c in 0..4 {
                    buf[d + c] = ((u16::from(p0[c])
                        + u16::from(p1[c])
                        + u16::from(p2[c])
                        + u16::from(p3[c])
                        + 2)
                        >> 2) as u8;
                }
            }
        }
        true
    } else if w == 1 && h >= 2 && h & 1 == 0 {
        for y in 0..nh as usize {
            let s0 = y * 8;
            let s1 = s0 + 4;
            let d = y * 4;
            let p0 = [buf[s0], buf[s0 + 1], buf[s0 + 2], buf[s0 + 3]];
            let p1 = [buf[s1], buf[s1 + 1], buf[s1 + 2], buf[s1 + 3]];
            for c in 0..4 {
                buf[d + c] = ((u16::from(p0[c]) + u16::from(p1[c]) + 1) >> 1) as u8;
            }
        }
        true
    } else if h == 1 && w >= 2 && w & 1 == 0 {
        for x in 0..nw as usize {
            let s0 = x * 8;
            let s1 = s0 + 4;
            let d = x * 4;
            let p0 = [buf[s0], buf[s0 + 1], buf[s0 + 2], buf[s0 + 3]];
            let p1 = [buf[s1], buf[s1 + 1], buf[s1 + 2], buf[s1 + 3]];
            for c in 0..4 {
                buf[d + c] = ((u16::from(p0[c]) + u16::from(p1[c]) + 1) >> 1) as u8;
            }
        }
        true
    } else {
        false
    }
}

fn upload(device: &Device, queue: &Queue, img: image::RgbaImage, normal: bool) -> TextureView {
    let (w, h) = img.dimensions();
    let mut scratch = Vec::new();
    upload_with_scratch(device, queue, w, h, img.as_raw(), normal, &mut scratch)
}

fn upload_with_scratch(
    device: &Device,
    queue: &Queue,
    w: u32,
    h: u32,
    level0: &[u8],
    normal: bool,
    scratch: &mut Vec<u8>,
) -> TextureView {
    let levels = w.max(h).ilog2() + 1;
    let tex = device.create_texture(&TextureDescriptor {
        label: Some("Mounted albedo"),
        size: Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: if normal {
            TextureFormat::Rgba8Unorm
        } else {
            TextureFormat::Rgba8UnormSrgb
        },
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut width = w;
    let mut height = h;
    let mut fallback: Option<image::RgbaImage> = None;
    for mip_level in 0..levels {
        let data: &[u8] = if mip_level == 0 {
            level0
        } else if let Some(img) = fallback.as_ref() {
            img.as_raw()
        } else {
            &scratch[..(width * height * 4) as usize]
        };
        queue.write_texture(
            TexelCopyTextureInfo {
                mip_level,
                ..tex.as_image_copy()
            },
            data,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: Some(height),
            },
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        if mip_level + 1 < levels {
            let nw = (width / 2).max(1);
            let nh = (height / 2).max(1);
            let needed = (nw * nh * 4) as usize;
            if mip_level == 0 {
                if scratch.len() < needed {
                    scratch.resize(needed, 0);
                }
                if !downsample_thumbnail_exact(level0, width, height, &mut scratch[..needed]) {
                    let img = image::RgbaImage::from_raw(width, height, level0.to_vec())
                        .expect("validated texture extent");
                    fallback = Some(image::imageops::thumbnail(&img, nw, nh));
                }
            } else if let Some(img) = fallback.take() {
                let next = image::imageops::thumbnail(&img, nw, nh);
                fallback = Some(next);
            } else if !downsample_thumbnail_in_place(scratch, width, height) {
                let img = image::RgbaImage::from_raw(
                    width,
                    height,
                    scratch[..(width * height * 4) as usize].to_vec(),
                )
                .expect("validated mip extent");
                fallback = Some(image::imageops::thumbnail(&img, nw, nh));
            }
            width = nw;
            height = nh;
        }
    }
    tex.create_view(&Default::default())
}

#[derive(Default, serde::Deserialize)]
pub(crate) struct Material {
    pub(crate) texture: Option<u32>,
    normal: Option<u32>,
    pub(crate) tint: Option<[f32; 3]>,
    pub(crate) roughness: Option<f32>,
    pub(crate) metallic: Option<f32>,
    pub(crate) masked: Option<bool>,
    unlit: Option<bool>,
}

pub(crate) struct HyperSurface(BTreeMap<u32, (BindGroup, bool)>);
impl HyperSurface {
    pub(crate) fn layout(device: &Device) -> BindGroupLayout {
        let e = |binding, ty| BindGroupLayoutEntry {
            binding,
            ty,
            visibility: ShaderStages::FRAGMENT,
            count: None,
        };
        device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Mounted paint"),
            entries: &[
                e(
                    0,
                    BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: BufferSize::new(48),
                    },
                ),
                e(
                    1,
                    BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                e(2, BindingType::Sampler(SamplerBindingType::Filtering)),
                e(
                    3,
                    BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
            ],
        })
    }

    pub(crate) fn new(
        device: &Device,
        queue: &Queue,
        layout: &BindGroupLayout,
        meshes: &Path,
        ids: impl Iterator<Item = u32>,
    ) -> Result<Self, String> {
        let materials: BTreeMap<u32, Material> =
            serde_json::from_slice(&bytes(&meshes.join("materials.json"), 4 << 20)?)
                .map_err(|e| format!("mounted materials: {e}"))?;
        let filter = device.create_sampler(&SamplerDescriptor {
            label: Some("Tileable paint"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });
        let fallback = Material::default();
        let unique_ids: Vec<u32> = ids.chain([0]).collect::<BTreeSet<_>>().into_iter().collect();
        let mut tex_roles: BTreeMap<u32, (bool, bool)> = BTreeMap::new();
        for &id in &unique_ids {
            let m = materials.get(&id).unwrap_or(&fallback);
            let t = m.texture.unwrap_or_default();
            if t != 0 {
                tex_roles.entry(t).or_default().0 = true;
            }
            let n = m.normal.unwrap_or_default();
            if n != 0 {
                tex_roles.entry(n).or_default().1 = true;
            }
        }
        let tex_jobs: Vec<(u32, bool, bool)> = tex_roles
            .into_iter()
            .map(|(key, (need_albedo, need_normal))| (key, need_albedo, need_normal))
            .collect();

        let mut views: BTreeMap<(u32, bool), TextureView> = BTreeMap::new();
        let mut mip_scratch: Vec<u8> = Vec::new();
        let white_view = upload_with_scratch(device, queue, 1, 1, &[255; 4], false, &mut mip_scratch);
        let flat_normal_view =
            upload_with_scratch(device, queue, 1, 1, &[128, 128, 255, 255], true, &mut mip_scratch);
        views.insert((0, false), white_view);
        views.insert((0, true), flat_normal_view);

        const MAX_FPT_INFLIGHT_BYTES: usize = 24 << 20;
        stream_bounded(
            tex_jobs.len(),
            MAX_FPT_INFLIGHT_BYTES,
            |idx, win| {
                let (key, need_albedo, need_normal) = tex_jobs[idx];
                let path = meshes.join(format!("{key}.fpt"));
                let (reserved, data) = match read_reserved(&path, (1 << 20) + 16, idx, win)? {
                    ReadStatus::Data(reserved, data) => (reserved, data),
                    ReadStatus::Missing => {
                        return Err(format!("{}: not found", path.display()));
                    }
                    ReadStatus::Aborted => return Ok(None),
                };
                if let Err(e) = picture_view(&data) {
                    win.release(reserved);
                    return Err(e);
                }
                Ok(Some((reserved, (key, need_albedo, need_normal, data))))
            },
            |_idx, (key, need_albedo, need_normal, data)| {
                let (w, h, pixels) = picture_view(&data)?;
                if need_albedo {
                    views.insert(
                        (key, false),
                        upload_with_scratch(device, queue, w, h, pixels, false, &mut mip_scratch),
                    );
                }
                if need_normal {
                    views.insert(
                        (key, true),
                        upload_with_scratch(device, queue, w, h, pixels, true, &mut mip_scratch),
                    );
                }
                Ok(())
            },
        )?;

        let mut groups = BTreeMap::new();
        for id in unique_ids {
            let m = materials.get(&id).unwrap_or(&fallback);
            let t = m.texture.unwrap_or_default();
            let n = m.normal.unwrap_or_default();
            let view = views
                .get(&(t, false))
                .ok_or_else(|| format!("missing mounted albedo {t}"))?;
            let normal = views
                .get(&(n, true))
                .ok_or_else(|| format!("missing mounted normal {n}"))?;
            let [r, g, b] = m
                .tint
                .unwrap_or(if t == 0 { [0.53, 0.55, 0.58] } else { [1.; 3] });
            let [layer, spacing, relief, edge] = detail::finish(id, m);
            let masked = m.masked.unwrap_or(false);
            let params = [
                r,
                g,
                b,
                if m.normal.is_some() { 1. } else { 0. },
                m.roughness.unwrap_or(0.62),
                m.metallic.unwrap_or(0.),
                if masked { 0.33 } else { 0. },
                f32::from(m.unlit.unwrap_or(false)),
                layer,
                spacing,
                relief,
                edge,
            ];
            if params
                .iter()
                .any(|v| !v.is_finite() || !(0.0..=16.).contains(v))
            {
                return Err("material range".into());
            }
            let factors = device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("Mounted paint parameters"),
                contents: bytemuck::cast_slice(&params),
                usage: BufferUsages::UNIFORM,
            });
            groups.insert(
                id,
                (
                    device.create_bind_group(&BindGroupDescriptor {
                        label: Some("Mounted paint"),
                        layout,
                        entries: &[
                            BindGroupEntry {
                                binding: 0,
                                resource: factors.as_entire_binding(),
                            },
                            BindGroupEntry {
                                binding: 1,
                                resource: BindingResource::TextureView(view),
                            },
                            BindGroupEntry {
                                binding: 2,
                                resource: BindingResource::Sampler(&filter),
                            },
                            BindGroupEntry {
                                binding: 3,
                                resource: BindingResource::TextureView(normal),
                            },
                        ],
                    }),
                    masked,
                ),
            );
        }
        Ok(Self(groups))
    }

    pub(crate) fn get(&self, id: u32) -> &BindGroup {
        self.entry(id).0
    }

    pub(crate) fn entry(&self, id: u32) -> (&BindGroup, bool) {
        let (group, masked) = self.0.get(&id).unwrap_or(&self.0[&0]);
        (group, *masked)
    }
}

pub(crate) use foreplay_player::hyper::ground::mesh::{Section, decode};
struct Mesh {
    bounds: Bounds,
    vertex: Buffer,
    index: Buffer,
    sections: Vec<Section>,
}
#[path = "hyper_geometry/sun.rs"]
mod sun;
struct Batch {
    mesh: usize,
    transforms: Range<u32>,
    visible: Cell<(u32, u32)>,
    overrides: Vec<u32>,
}
pub(crate) struct HyperGeometry {
    pub(crate) detail: detail::Detail,
    casters: sun::Casters,
    pipeline: RenderPipeline,
    camera: Buffer,
    frame: BindGroup,
    surfaces: HyperSurface,
    meshes: Vec<Mesh>,
    models: Buffer,
    placements: Vec<InstanceRow>,
    cells: cells::Index,
    hidden: Vec<Cell<bool>>,
    compact: RefCell<Vec<[f32; 28]>>,
    batches: Vec<Batch>,
    catalog: BTreeMap<(u32, Vec<u32>), usize>,
    base_batches: usize,
    by_index: Vec<Option<(usize, usize)>>,
    dynamic: Vec<Draw>,
    pub(crate) triangles: u64,
    pub(crate) loaded: usize,
    pub(crate) missing: usize,
}

impl HyperGeometry {
    #[cfg(test)]
    fn new(
        device: &Device,
        queue: &Queue,
        format: TextureFormat,
        samples: u32,
        meshes: &Path,
        instances: &[Draw],
    ) -> Result<Self, String> {
        Self::mounted(device, queue, format, samples, meshes, instances, &[])
    }
    pub(crate) fn mounted(
        device: &Device,
        queue: &Queue,
        format: TextureFormat,
        samples: u32,
        meshes: &Path,
        instances: &[Draw],
        dynamic_assets: &[(u32, Vec<u32>)],
    ) -> Result<Self, String> {
        let mut ordered = BTreeMap::new();
        let mut missing = 0;
        for (index, (id, model, overrides)) in instances.iter().enumerate() {
            let normal = model.inverse().transpose();
            if !model.is_finite() || !normal.is_finite() {
                missing += 1;
                continue;
            }
            let mut row = [0f32; 28];
            row[..16].copy_from_slice(&model.to_cols_array());
            packed_normals(&mut row, normal);
            ordered
                .entry((*id, overrides.clone()))
                .or_insert_with(Vec::new)
                .push((index, row));
        }
        let mut by_index = vec![None; instances.len()];
        let mut catalog = BTreeMap::new();
        for key in dynamic_assets {
            ordered.entry(key.clone()).or_default();
        }
        let dynamic_set: BTreeSet<&(u32, Vec<u32>)> = dynamic_assets.iter().collect();
        let unique_mesh_ids: Vec<u32> = ordered
            .keys()
            .map(|(id, _)| *id)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut mesh_slots: BTreeMap<u32, usize> = BTreeMap::new();
        let mut uploaded = Vec::with_capacity(unique_mesh_ids.len());
        let mut batches = Vec::new();
        let mut loaded = 0;
        let mut triangles = 0;
        let mut transforms = Vec::new();
        let mut ids = BTreeSet::new();
        let buffer = |contents: &[u8], usage| {
            device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("Mounted geometry"),
                contents,
                usage,
            })
        };
        let max_buffer_size = device.limits().max_buffer_size;
        struct PreparedMesh {
            id: u32,
            data: Vec<u8>,
            bounds: Bounds,
            sections: Vec<Section>,
            vertex_range: Range<usize>,
            index_range: Range<usize>,
        }
        const MAX_FPM_INFLIGHT_BYTES: usize = 48 << 20;
        stream_bounded(
            unique_mesh_ids.len(),
            MAX_FPM_INFLIGHT_BYTES,
            |idx, win| {
                let id = unique_mesh_ids[idx];
                let (reserved, data) = if let Some(raw) = basic::shape(id).or_else(|| field::shape(id)) {
                    let Some(res) = win.reserve(idx, raw.len()) else {
                        return Ok(None);
                    };
                    (res.defuse(), raw)
                } else {
                    let path = meshes.join(format!("{id}.fpm"));
                    let (reserved, data) = match read_reserved(&path, 512 << 20, idx, win)? {
                        ReadStatus::Data(reserved, data) => (reserved, data),
                        ReadStatus::Missing => return Ok(Some((0, None))),
                        ReadStatus::Aborted => return Ok(None),
                    };
                    (reserved, data)
                };
                let parsed = match decode(&data) {
                    Ok(source) => {
                        if source.vertices.len() as u64 > max_buffer_size
                            || source.indices.len() as u64 > max_buffer_size
                        {
                            win.release(reserved);
                            return Err(format!("mesh {id} exceeds single GPU buffer limit"));
                        }
                        let v_start = source.vertices.as_ptr() as usize - data.as_ptr() as usize;
                        let v_end = v_start + source.vertices.len();
                        let i_start = source.indices.as_ptr() as usize - data.as_ptr() as usize;
                        let i_end = i_start + source.indices.len();
                        let bounds = Bounds::from_source(source.vertices);
                        PreparedMesh {
                            id,
                            bounds,
                            sections: source.sections,
                            vertex_range: v_start..v_end,
                            index_range: i_start..i_end,
                            data,
                        }
                    }
                    Err(e) => {
                        win.release(reserved);
                        return Err(format!("mesh {id}: {e}"));
                    }
                };
                Ok(Some((reserved, Some(parsed))))
            },
            |_idx, maybe_mesh| {
                if let Some(m) = maybe_mesh {
                    mesh_slots.insert(m.id, uploaded.len());
                    uploaded.push(Mesh {
                        bounds: m.bounds,
                        vertex: buffer(&m.data[m.vertex_range], BufferUsages::VERTEX),
                        index: buffer(&m.data[m.index_range], BufferUsages::INDEX),
                        sections: m.sections,
                    });
                }
                Ok(())
            },
        )?;
        for ((id, overrides), models) in ordered {
            let Some(&mesh) = mesh_slots.get(&id) else {
                missing += models.len();
                continue;
            };
            for section in &uploaded[mesh].sections {
                ids.insert(section.resolve(&overrides));
                triangles += (section.range.len() / 3) as u64 * models.len() as u64;
            }
            let key = (id, overrides.clone());
            if dynamic_set.contains(&key) {
                catalog.insert(key, mesh);
            }
            if models.is_empty() {
                continue;
            }
            loaded += models.len();
            batches.push(Batch {
                mesh,
                visible: Cell::new((0, 0)),
                transforms: transforms.len() as u32..loaded as u32,
                overrides,
            });
            for (index, row) in models {
                let model = Mat4::from_cols_array(row[..16].try_into().unwrap());
                by_index[index] = Some((transforms.len(), mesh));
                transforms.push((row, uploaded[mesh].bounds.world(model), index));
            }
        }
        let models = device.create_buffer(&BufferDescriptor {
            label: Some("Visible instances"),
            size: (loaded + EXTRA) as u64 * 112,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera = buffer(&[0; 96], BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let camera_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Mounted camera"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: BufferSize::new(96),
                },
                count: None,
            }],
        });
        let frame = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &camera_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            }],
        });
        let paint = HyperSurface::layout(device);
        let surfaces = HyperSurface::new(device, queue, &paint, meshes, ids.into_iter())?;
        let guard = device.push_error_scope(ErrorFilter::Validation);
        let detail = detail::Detail::new(device);
        let source = concat!(
            include_str!("hyper_geometry/surface.wgsl"),
            "\n",
            include_str!("hyper_geometry/finish.wgsl")
        );
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Mounted project and finishing layers"),
            source: ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&camera_layout), Some(&paint), Some(&detail.layout)],
            immediate_size: 0,
        });
        let pipeline=device.create_render_pipeline(&RenderPipelineDescriptor{
            label:Some("Mounted Hyper static instances"),layout:Some(&layout),
            vertex:VertexState{
                module:&shader,entry_point:Some("vs"),compilation_options:Default::default(),
                buffers:&[
                    Some(VertexBufferLayout{array_stride:32,step_mode:VertexStepMode::Vertex,
                        attributes:&vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2]}),
                    Some(VertexBufferLayout{array_stride:112,step_mode:VertexStepMode::Instance,
                        attributes:&vertex_attr_array![3=>Float32x4,4=>Float32x4,5=>Float32x4,6=>Float32x4,7=>Float32x4,8=>Float32x4,9=>Float32x4]}),
                ],
            },
            fragment:Some(FragmentState{
                module:&shader,entry_point:Some("golden"),targets:&[Some(format.into())],
                compilation_options:PipelineCompilationOptions{constants:&[("srgb",if format.is_srgb(){1.}else{0.})],..Default::default()}
            }),
            primitive:PrimitiveState::default(),
            depth_stencil:Some(DepthStencilState{format:TextureFormat::Depth32Float,depth_write_enabled:Some(true),
                depth_compare:Some(CompareFunction::LessEqual),stencil:Default::default(),bias:Default::default()}),
            multisample:MultisampleState{count:samples,..Default::default()},multiview_mask:None,cache:None,
        });
        let casters = sun::Casters::new(device, &camera_layout, &paint, loaded + EXTRA);
        if let Some(err) = pollster::block_on(guard.pop()) {
            return Err(err.to_string());
        }
        Ok(Self {
            detail,
            pipeline,
            camera,
            frame,
            surfaces,
            casters,
            meshes: uploaded,
            models,
            cells: cells::Index::default(),
            placements: transforms,
            by_index,
            hidden: vec![Cell::new(false); instances.len() + EXTRA],
            catalog,
            base_batches: batches.len(),
            dynamic: Vec::new(),
            compact: RefCell::new(Vec::with_capacity(loaded)),
            batches,
            triangles,
            loaded,
            missing,
        })
    }

    /// One indexed update feeds both shadow and main visibility tests. Source
    /// indices remain stable when sorting meshes or hiding nearby pickups.
    pub(crate) fn place(&mut self, index: usize, model: Mat4) -> Result<(), String> {
        let (at, asset) = self
            .by_index
            .get(index)
            .copied()
            .flatten()
            .ok_or("Missing dynamic component")?;
        let (row, bounds, _) = &mut self.placements[at];
        let packed = model.to_cols_array();
        if row[..16] == packed {
            return Ok(());
        }
        let normal = model.inverse().transpose();
        if !(model.is_finite() && normal.is_finite()) {
            return Err("Invalid fixture transform".into());
        }
        row[..16].copy_from_slice(&packed);
        packed_normals(row, normal);
        *bounds = self.meshes[asset].bounds.world(model);
        self.cells.update(at, *bounds);
        Ok(())
    }
    /// Replace the construction layer as one snapshot. Instances use the same
    /// decoded mesh, material and shadow pass as static structures. Validate
    /// every row before dropping the previous snapshot (also used on load).
    #[cfg(test)]
    pub(crate) fn sync(&mut self, draws: Vec<Draw>) -> Result<(), String> {
        self.sync_props(draws, Vec::new())
    }
    pub(crate) fn sync_props(
        &mut self,
        mut draws: Vec<Draw>,
        props: Vec<Draw>,
    ) -> Result<(), String> {
        if props.len() > PROP_LIMIT {
            return Err("Too many carried or traversal objects".into());
        }
        if draws.len() > BUILD_LIMIT {
            return Err("Too many built structures".into());
        }
        draws.extend(props);
        draws.sort_by(|a, b| a.0.cmp(&b.0).then(a.2.cmp(&b.2)));
        if self.dynamic == draws {
            return Ok(());
        }
        let mut models = Vec::with_capacity(draws.len());
        let mut batches: Vec<Batch> = Vec::new();
        for (i, (asset, model, overrides)) in draws.iter().enumerate() {
            let normal = model.inverse().transpose();
            if !model.is_finite() || !normal.is_finite() {
                return Err("Invalid structure transform".into());
            }
            let mesh = *self
                .catalog
                .get(&(*asset, overrides.clone()))
                .ok_or_else(|| format!("Missing construction mesh {asset}"))?;
            let mut row = [0.; 28];
            row[..16].copy_from_slice(&model.to_cols_array());
            packed_normals(&mut row, normal);
            models.push((
                row,
                self.meshes[mesh].bounds.world(*model),
                self.hidden.len() - EXTRA + i,
            ));
            if let Some(prev) = batches
                .last_mut()
                .filter(|b| b.mesh == mesh && b.overrides == *overrides)
            {
                prev.transforms.end += 1;
            } else {
                let begin = (self.loaded + i) as u32;
                batches.push(Batch {
                    mesh,
                    overrides: overrides.clone(),
                    transforms: begin..begin + 1,
                    visible: Cell::new((0, 0)),
                });
            }
        }
        self.placements.truncate(self.loaded);
        self.placements.extend(models);
        self.batches.truncate(self.base_batches);
        self.batches.extend(batches);
        self.dynamic = draws;
        Ok(())
    }
    /// Original scene index, before filtering and sorting by material.
    /// Takes effect on the next prepare, including off-camera pickups.
    pub(crate) fn hide(&self, index: usize) {
        self.set_hidden(index, true);
    }
    /// Reset even a zero offset on reload. A filtered mesh has no GPU
    /// transform, but its logical pickup may still participate in play.
    pub(crate) fn move_pickup(&mut self, index: usize, model: Mat4) -> Result<(), String> {
        if self
            .by_index
            .get(index)
            .ok_or("Invalid pickup part")?
            .is_some()
        {
            self.place(index, model)?;
        }
        Ok(())
    }

    pub(crate) fn tint(&mut self, index: usize, color: [f32; 3]) -> Result<(), String> {
        let (at, _) = self
            .by_index
            .get(index)
            .copied()
            .flatten()
            .ok_or("Missing color box")?;
        if color.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err("Nonlinear box color".into());
        }
        let row = &mut self.placements[at].0;
        row[19] = 1. + color[0];
        row[23] = color[1];
        row[27] = color[2];
        Ok(())
    }
    pub(crate) fn set_hidden(&self, index: usize, hidden: bool) {
        if let Some(flag) = self.hidden.get(index) {
            flag.set(hidden);
        }
    }

    pub(crate) fn prepare(&self, queue: &Queue, clip: Mat4, eye: Vec3, sun: Vec3) {
        let frustum = Frustum::new(clip);
        let mut compact = self.compact.borrow_mut();
        compact.clear();
        let mask = self.cells.test(&frustum);
        for batch in &self.batches {
            let start = compact.len() as u32;
            mask.copy(
                batch.transforms.clone(),
                &self.placements,
                &self.hidden,
                &mut compact,
            );
            batch.visible.set((start, compact.len() as u32));
        }
        if !compact.is_empty() {
            queue.write_buffer(&self.models, 0, bytemuck::cast_slice(&compact));
        }
        let mut view = [0f32; 24];
        view[..16].copy_from_slice(&clip.to_cols_array());
        view[16..20].copy_from_slice(&eye.extend(f32::from(self.detail.enabled)).to_array());
        view[20..].copy_from_slice(&sun.extend(self.detail.wetness).to_array());
        queue.write_buffer(&self.camera, 0, bytemuck::cast_slice(&view));
    }

    pub(crate) fn visible(&self) -> usize {
        self.compact.borrow().len()
    }

    pub(crate) fn draw(&self, pass: &mut RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.frame, &[]);
        pass.set_bind_group(2, &self.detail.group, &[]);
        pass.set_vertex_buffer(1, self.models.slice(..));
        for batch in &self.batches {
            let (start, end) = batch.visible.get();
            let visible = start..end;
            if visible.is_empty() {
                continue;
            }
            let mesh = &self.meshes[batch.mesh];
            pass.set_vertex_buffer(0, mesh.vertex.slice(..));
            pass.set_index_buffer(mesh.index.slice(..), IndexFormat::Uint32);
            for section in &mesh.sections {
                pass.set_bind_group(1, self.surfaces.get(section.resolve(&batch.overrides)), &[]);
                pass.draw_indexed(section.range.clone(), 0, visible.clone());
            }
        }
    }
}

#[cfg(test)]
#[path = "hyper_geometry/tests.rs"]
mod tests;
