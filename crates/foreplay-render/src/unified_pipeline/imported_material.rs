//! Source-textured draw materials for the unified raster viewport.

use std::{borrow::Cow, collections::BTreeMap, sync::Arc};

use wgpu::util::DeviceExt;

use crate::gpu_scratch::{
    bgl_buffer, bgl_sampler, bgl_texture, create_texture_2d, write_texture_2d,
};

#[derive(Debug, Clone)]
struct ImportedAnisotropy {
    strength: f32,
    rotation: [f32; 2],
    direction: Option<ImportedImage>,
}

/// An immutable and tightly packed RGBA8 texture.
#[derive(Debug, Clone)]
pub struct ImportedImage {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    /// Optional mip levels 1..N; level 0 is always `rgba`.
    mip_levels: Vec<Vec<u8>>,
    packed_metallic_roughness: bool,
    blended_albedo: Option<bool>,
    anisotropy: Option<Box<ImportedAnisotropy>>,
    source_uv_sampler: Option<wgpu::SamplerDescriptor<'static>>,
}

impl ImportedImage {
    /// Accept a complete texture payload with valid dimensions.
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Option<Self> {
        (width > 0
            && height > 0
            && u64::from(width) * u64::from(height) == rgba.len() as u64 / 4
            && rgba.len() % 4 == 0)
            .then_some(Self {
                width,
                height,
                rgba,
                mip_levels: Vec::new(),
                packed_metallic_roughness: false,
                blended_albedo: None,
                anisotropy: None,
                source_uv_sampler: None,
            })
    }

    /// Mark a full RGBA8 mip chain, levels `1..N` (base level is `rgba`).
    ///
    /// Each level must be tightly packed RGBA8 at `max(1, width >> level) ×
    /// max(1, height >> level)`. Returns `None` for a mismatched payload rather
    /// than letting wgpu validation catch it later. The sampler used by the
    /// imported-material path is trilinear when levels are present.
    pub fn with_mip_levels(mut self, mip_levels: Vec<Vec<u8>>) -> Option<Self> {
        for (index, level) in mip_levels.iter().enumerate() {
            let shift = (index + 1) as u32;
            let mw = (self.width >> shift).max(1);
            let mh = (self.height >> shift).max(1);
            if level.len() as u64 != u64::from(mw) * u64::from(mh) * 4 {
                return None;
            }
        }
        self.mip_levels = mip_levels;
        Some(self)
    }

    /// Number of texture mip levels including the base level.
    pub const fn mip_level_count(&self) -> u32 {
        1 + self.mip_levels.len() as u32
    }

    /// Read glTF roughness from G and metalness from B with linear sampling.
    /// Width, height and the base level's RGBA8 bytes, for an in-place edit
    /// such as a baked overlay. Any stored mip chain is dropped because it
    /// would no longer match the edited base level.
    pub fn edit_base_level(&mut self) -> (u32, u32, &mut [u8]) {
        self.mip_levels.clear();
        (self.width, self.height, &mut self.rgba)
    }

    pub fn with_packed_metallic_roughness(mut self) -> Self {
        self.packed_metallic_roughness = true;
        self
    }

    /// Attach the original clamping and filtering for a direction texture.
    pub fn with_uv_sampler(mut self, sampler: wgpu::SamplerDescriptor<'static>) -> Self {
        self.source_uv_sampler = Some(sampler);
        self
    }
}

/// Optional glTF material maps sampled using a draw's primary UV coordinates.
#[derive(Debug, Clone, Default)]
pub struct ImportedPbrTextures {
    /// sRGB color and linear alpha.
    pub albedo: Option<ImportedImage>,
    /// Linear tangent-space normals.
    pub normal: Option<ImportedImage>,
    /// Linear roughness in G and, for a packed glTF image, metalness in B.
    /// Each channel multiplies its draw factor. Roughness-only maps retain the metalness factor.
    pub roughness: Option<ImportedImage>,
    /// Optional linear ambient occlusion in R (all channels are sampled; R is used).
    /// It attenuates the indirect lighting terms only (baseline ambient, GI probes and
    /// reflection IBL) through the G-buffer surface AO slot; direct lights are untouched.
    /// `None` keeps the unoccluded default (1.0).
    pub ambient_occlusion: Option<ImportedImage>,
    /// Optional sampler for the material's albedo/normal/roughness maps. `None` keeps the
    /// imported-material default (repeat, linear, trilinear mips). Use this for region
    /// textures that must clamp on an unwrapped axis instead of crossing into a neighbour.
    pub uv_sampler: Option<wgpu::SamplerDescriptor<'static>>,
}

impl ImportedPbrTextures {
    /// Use straight-alpha source blending, retaining the source's culling mode.
    /// A draw with only factor or vertex alpha samples a neutral albedo texture.
    pub fn with_alpha_blend(mut self, double_sided: bool) -> Self {
        let albedo = self.albedo.get_or_insert_with(|| ImportedImage {
            width: 1,
            height: 1,
            rgba: vec![255; 4],
            mip_levels: Vec::new(),
            packed_metallic_roughness: false,
            blended_albedo: None,
            anisotropy: None,
            source_uv_sampler: None,
        });
        albedo.blended_albedo = Some(double_sided);
        self
    }

    /// Add glTF anisotropy to a blended raster surface. The optional linear
    /// texture supplies a tangent-space direction in RG and strength in B.
    pub fn with_blended_anisotropy(
        mut self,
        strength: f32,
        rotation_radians: f32,
        direction: Option<ImportedImage>,
    ) -> Self {
        if let Some(albedo) = &mut self.albedo
            && albedo.blended_albedo.is_some()
            && strength.is_finite()
            && strength > 0.0
            && rotation_radians.is_finite()
        {
            let (sin, cos) = rotation_radians.sin_cos();
            albedo.anisotropy = Some(Box::new(ImportedAnisotropy {
                strength: strength.min(1.0),
                rotation: [cos, sin],
                direction,
            }));
        }
        self
    }

    /// Return the culling mode for a source-alpha blended draw.
    pub(crate) fn alpha_blend_double_sided(&self) -> Option<bool> {
        self.albedo.as_ref()?.blended_albedo
    }
}

#[derive(Debug)]
pub(super) struct ImportedMaterialLayout {
    pub(super) layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    white: wgpu::TextureView,
    flat: wgpu::TextureView,
    neutral_anisotropy: wgpu::Buffer,
    pub(super) neutral: wgpu::BindGroup,
}

impl ImportedMaterialLayout {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let fs = wgpu::ShaderStages::FRAGMENT;
        let texture = |binding| {
            bgl_texture(
                binding,
                fs,
                wgpu::TextureSampleType::Float { filterable: true },
                wgpu::TextureViewDimension::D2,
            )
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("unified_imported_material_bgl"),
            entries: &[
                bgl_sampler(0, fs, wgpu::SamplerBindingType::Filtering),
                texture(1),
                texture(2),
                texture(3),
                texture(4),
                bgl_buffer(5, fs, wgpu::BufferBindingType::Uniform),
                bgl_sampler(6, fs, wgpu::SamplerBindingType::Filtering),
                texture(7),
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("unified_imported_material_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let white = upload(
            device,
            queue,
            1,
            1,
            &[255; 4],
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let flat = upload(
            device,
            queue,
            1,
            1,
            &[128, 128, 255, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let neutral_anisotropy = anisotropy_uniform(device, [0.0; 4]);
        let neutral = bind(
            device,
            &layout,
            &sampler,
            &sampler,
            [&white, &flat, &white, &white, &white],
            &neutral_anisotropy,
        );
        Self {
            layout,
            sampler,
            white,
            flat,
            neutral_anisotropy,
            neutral,
        }
    }

    fn material(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        maps: &ImportedPbrTextures,
    ) -> wgpu::BindGroup {
        let make = |image: &ImportedImage, format| {
            (image.width.max(image.height) <= device.limits().max_texture_dimension_2d).then(|| {
                upload_with_mips(
                    device,
                    queue,
                    image.width,
                    image.height,
                    &image.rgba,
                    &image.mip_levels,
                    format,
                )
            })
        };
        let albedo = maps
            .albedo
            .as_ref()
            .and_then(|map| make(map, wgpu::TextureFormat::Rgba8UnormSrgb));
        let normal = maps
            .normal
            .as_ref()
            .and_then(|map| make(map, wgpu::TextureFormat::Rgba8Unorm));
        let roughness = maps
            .roughness
            .as_ref()
            .filter(|map| map.width.max(map.height) <= device.limits().max_texture_dimension_2d)
            .map(|map| {
                // Legacy roughness-only maps had no defined metalness channel.
                let blue_is_clean = map.packed_metallic_roughness
                    || map.rgba.iter().skip(2).step_by(4).all(|&blue| blue == 255);
                let rgba = if blue_is_clean {
                    Cow::Borrowed(map.rgba.as_slice())
                } else {
                    let mut rgba = map.rgba.clone();
                    rgba.iter_mut()
                        .skip(2)
                        .step_by(4)
                        .for_each(|blue| *blue = 255);
                    Cow::Owned(rgba)
                };
                let mip_levels = if blue_is_clean {
                    map.mip_levels.clone()
                } else {
                    map.mip_levels
                        .iter()
                        .map(|level| {
                            let mut rgba = level.clone();
                            rgba.iter_mut()
                                .skip(2)
                                .step_by(4)
                                .for_each(|blue| *blue = 255);
                            rgba
                        })
                        .collect()
                };
                upload_with_mips(
                    device,
                    queue,
                    map.width,
                    map.height,
                    &rgba,
                    &mip_levels,
                    wgpu::TextureFormat::Rgba8Unorm,
                )
            });
        let ambient_occlusion = maps
            .ambient_occlusion
            .as_ref()
            .and_then(|map| make(map, wgpu::TextureFormat::Rgba8Unorm));
        let anisotropy = maps
            .albedo
            .as_ref()
            .and_then(|map| map.anisotropy.as_deref());
        let direction = anisotropy
            .and_then(|aniso| aniso.direction.as_ref())
            .and_then(|map| make(map, wgpu::TextureFormat::Rgba8Unorm));
        let direction_sampler = anisotropy
            .and_then(|aniso| aniso.direction.as_ref()?.source_uv_sampler.as_ref())
            .map(|sampler| device.create_sampler(sampler));
        let uv_sampler = maps
            .uv_sampler
            .as_ref()
            .map(|sampler| device.create_sampler(sampler));
        let anisotropy_params = anisotropy
            .filter(|aniso| aniso.direction.is_none() || direction.is_some())
            .map(|aniso| {
                anisotropy_uniform(
                    device,
                    [
                        aniso.rotation[0],
                        aniso.rotation[1],
                        aniso.strength,
                        if direction.is_some() { 1.0 } else { 0.0 },
                    ],
                )
            });
        bind(
            device,
            &self.layout,
            uv_sampler.as_ref().unwrap_or(&self.sampler),
            direction_sampler
                .as_ref()
                .unwrap_or_else(|| uv_sampler.as_ref().unwrap_or(&self.sampler)),
            [
                albedo.as_ref().unwrap_or(&self.white),
                normal.as_ref().unwrap_or(&self.flat),
                roughness.as_ref().unwrap_or(&self.white),
                direction.as_ref().unwrap_or(&self.white),
                ambient_occlusion.as_ref().unwrap_or(&self.white),
            ],
            anisotropy_params
                .as_ref()
                .unwrap_or(&self.neutral_anisotropy),
        )
    }
}

/// Keep only the textures used by the current frame. Holding their Arc also
/// prevents a freed material address from matching an unrelated GPU allocation.
#[derive(Debug, Default)]
pub(super) struct ImportedMaterialCache(
    BTreeMap<usize, (Arc<ImportedPbrTextures>, wgpu::BindGroup)>,
);

impl ImportedMaterialCache {
    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &ImportedMaterialLayout,
        materials: impl Iterator<Item = Arc<ImportedPbrTextures>>,
    ) {
        let mut current = BTreeMap::new();
        for maps in materials {
            let key = Arc::as_ptr(&maps) as usize;
            current.entry(key).or_insert_with(|| {
                self.0.remove(&key).unwrap_or_else(|| {
                    let bind = layout.material(device, queue, &maps);
                    (maps, bind)
                })
            });
        }
        self.0 = current;
    }

    pub(super) fn get<'a>(
        &'a self,
        layout: &'a ImportedMaterialLayout,
        material: Option<&Arc<ImportedPbrTextures>>,
    ) -> &'a wgpu::BindGroup {
        material
            .and_then(|maps| self.0.get(&(Arc::as_ptr(maps) as usize)))
            .map_or(&layout.neutral, |(_, group)| group)
    }
}

fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    rgba: &[u8],
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    upload_with_mips(device, queue, width, height, rgba, &[], format)
}

fn upload_with_mips(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    rgba: &[u8],
    mip_levels: &[Vec<u8>],
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    let levels = 1 + mip_levels.len() as u32;
    let texture = create_texture_2d(
        device,
        "unified_imported_material",
        width,
        height,
        1,
        levels,
        format,
        wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    write_texture_2d(queue, &texture, 0, 0, width, height, width * 4, rgba);
    for (index, level) in mip_levels.iter().enumerate() {
        let level_index = (index + 1) as u32;
        let mw = (width >> level_index).max(1);
        let mh = (height >> level_index).max(1);
        write_texture_2d(queue, &texture, level_index, 0, mw, mh, mw * 4, level);
    }
    texture.create_view(&Default::default())
}

fn anisotropy_uniform(device: &wgpu::Device, params: [f32; 4]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("imported_anisotropy"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    direction_sampler: &wgpu::Sampler,
    maps: [&wgpu::TextureView; 5],
    anisotropy: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("unified_imported_material_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(maps[0]),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(maps[1]),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(maps[2]),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(maps[3]),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: anisotropy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(direction_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(maps[4]),
            },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imported_image_mip_chain_validates_level_dimensions() {
        let width = 8;
        let height = 4;
        let base = vec![0_u8; (width * height * 4) as usize];
        let levels = vec![
            vec![0_u8; (4 * 2 * 4) as usize],
            vec![0_u8; (2 * 1 * 4) as usize],
            vec![0_u8; (1 * 1 * 4) as usize],
        ];
        let image = ImportedImage::new(width, height, base)
            .expect("valid base image")
            .with_mip_levels(levels)
            .expect("valid mip chain");
        assert_eq!(image.mip_level_count(), 4);
    }

    #[test]
    fn imported_image_mip_chain_rejects_wrong_payload_size() {
        let base = vec![0_u8; 8 * 4 * 4];
        let image = ImportedImage::new(8, 4, base).expect("valid base image");
        assert!(image.with_mip_levels(vec![vec![0_u8; 17]]).is_none());
    }
}
