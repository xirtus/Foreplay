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

fn word(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(data[at..at + 4].try_into().unwrap())
}

pub(crate) fn picture(data: &[u8]) -> Result<image::RgbaImage, String> {
    if data.len() < 16 || &data[..8] != b"FPUETEX1" {
        return Err("texture magic".into());
    }
    let (w, h) = (word(data, 8), word(data, 12));
    if !(1..=512).contains(&w) || !(1..=512).contains(&h) || data.len() != 16 + (w * h * 4) as usize
    {
        return Err("texture dimensions".into());
    }
    image::RgbaImage::from_raw(w, h, data[16..].to_vec()).ok_or_else(|| "texture extent".into())
}

fn upload(device: &Device, queue: &Queue, mut img: image::RgbaImage, normal: bool) -> TextureView {
    let (w, h) = img.dimensions();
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
    for mip_level in 0..levels {
        let (width, height) = img.dimensions();
        queue.write_texture(
            TexelCopyTextureInfo {
                mip_level,
                ..tex.as_image_copy()
            },
            img.as_raw(),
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
            img = image::imageops::thumbnail(&img, (width / 2).max(1), (height / 2).max(1));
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
        let mut views = BTreeMap::new();
        let mut groups = BTreeMap::new();
        let fallback = Material::default();
        for id in ids.chain([0]).collect::<BTreeSet<_>>() {
            let m = materials.get(&id).unwrap_or(&fallback);
            let t = m.texture.unwrap_or_default();
            let mut sample = |key: u32, normal: bool| -> Result<TextureView, String> {
                let view = match views.entry((key, normal)) {
                    std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        let pixels = if key == 0 {
                            image::RgbaImage::from_pixel(
                                1,
                                1,
                                image::Rgba(if normal {
                                    [128, 128, 255, 255]
                                } else {
                                    [255; 4]
                                }),
                            )
                        } else {
                            picture(&bytes(&meshes.join(format!("{key}.fpt")), (1 << 20) + 16)?)?
                        };
                        e.insert(upload(device, queue, pixels, normal))
                    }
                };
                Ok(view.clone())
            };
            let view = sample(t, false)?;
            let normal = sample(m.normal.unwrap_or_default(), true)?;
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
                                resource: BindingResource::TextureView(&view),
                            },
                            BindGroupEntry {
                                binding: 2,
                                resource: BindingResource::Sampler(&filter),
                            },
                            BindGroupEntry {
                                binding: 3,
                                resource: BindingResource::TextureView(&normal),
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
        let mut uploaded = Vec::new();
        let mut batches = Vec::new();
        let mut loaded = 0;
        let mut triangles = 0;
        let mut transforms = Vec::new();
        let mut ids = BTreeSet::new();
        let mut previous = None;
        let buffer = |contents: &[u8], usage| {
            device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("Mounted geometry"),
                contents,
                usage,
            })
        };
        for ((id, overrides), models) in ordered {
            if previous != Some(id) {
                let path = meshes.join(format!("{id}.fpm"));
                let data = if let Some(raw) = basic::shape(id).or_else(|| field::shape(id)) {
                    raw
                } else if path.try_exists().map_err(|e| e.to_string())? {
                    bytes(&path, 512 << 20)?
                } else {
                    missing += models.len();
                    continue;
                };
                let source = decode(&data).map_err(|e| format!("mesh {id}: {e}"))?;
                if source.vertices.len() as u64 > device.limits().max_buffer_size
                    || source.indices.len() as u64 > device.limits().max_buffer_size
                {
                    return Err(format!("mesh {id} exceeds single GPU buffer limit"));
                }
                uploaded.push(Mesh {
                    bounds: Bounds::from_source(source.vertices),
                    vertex: buffer(source.vertices, BufferUsages::VERTEX),
                    index: buffer(source.indices, BufferUsages::INDEX),
                    sections: source.sections,
                });
                previous = Some(id);
            }
            let mesh = uploaded.len() - 1;
            for section in &uploaded[mesh].sections {
                ids.insert(section.resolve(&overrides));
                triangles += (section.range.len() / 3) as u64 * models.len() as u64;
            }
            if dynamic_assets.contains(&(id, overrides.clone())) {
                catalog.insert((id, overrides.clone()), mesh);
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
