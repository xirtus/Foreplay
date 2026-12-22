// SPDX-License-Identifier: MPL-2.0
//! Optional finishing materials for the local GDS palette. These use the
//! same four CC0 surfaces as Coastal Trials. No extra editor data or UV
//! streams required. Never overwrite authored texture or cutout bindings.
use super::*;

pub(crate) struct Detail {
    pub layout: BindGroupLayout,
    pub group: BindGroup,
    resident: bool,
    pub enabled: bool,
    pub wetness: f32,
}
impl HyperGeometry {
    pub(crate) fn detail_layout(d: &Device) -> BindGroupLayout {
        let entry = |binding, ty| BindGroupLayoutEntry {
            binding,
            ty,
            visibility: ShaderStages::FRAGMENT,
            count: None,
        };
        let tex = BindingType::Texture {
            view_dimension: TextureViewDimension::D2Array,
            sample_type: TextureSampleType::Float { filterable: true },
            multisampled: false,
        };
        d.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Shared terrain and architecture finishes"),
            entries: &[
                entry(0, tex),
                entry(1, tex),
                entry(2, BindingType::Sampler(SamplerBindingType::Filtering)),
            ],
        })
    }
}
impl Detail {
    pub(super) fn new(d: &Device) -> Self {
        let layout = HyperGeometry::detail_layout(d);
        let empty = d
            .create_texture(&TextureDescriptor {
                label: Some("Unloaded finish"),
                size: Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 4,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&TextureViewDescriptor {
                dimension: Some(TextureViewDimension::D2Array),
                ..Default::default()
            });
        let group = Self::bind(d, &layout, [empty.clone(), empty]);
        Self {
            layout,
            group,
            resident: false,
            enabled: false,
            wetness: 0.,
        }
    }
    fn bind(d: &Device, layout: &BindGroupLayout, [color, normal]: [TextureView; 2]) -> BindGroup {
        let sampler = d.create_sampler(&SamplerDescriptor {
            label: Some("Terrain anisotropic filter"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        });
        d.create_bind_group(&BindGroupDescriptor {
            label: Some("Golden finish library"),
            layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&color),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&normal),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(&sampler),
                },
            ],
        })
    }
    pub(crate) fn configure(
        &mut self,
        d: &Device,
        q: &Queue,
        enabled: bool,
        wetness: f32,
    ) -> Result<(), String> {
        if enabled && !self.resident {
            self.group = Self::bind(d, &self.layout, crate::showcase_coast::materials(d, q)?);
            self.resident = true;
        }
        self.enabled = enabled;
        self.wetness = wetness;
        Ok(())
    }
}

/// Frozen source IDs from the supplied project's material-index.json.
/// [material family, repeat interval in metres, relief, bevel radius in m].
/// Unrecognized materials, images, signage and all icons stay untouched.
pub(super) fn finish(id: u32, m: &Material) -> [f32; 4] {
    if m.texture.is_some()
        || m.normal.is_some()
        || m.unlit.unwrap_or(false)
        || m.masked.unwrap_or(false)
    {
        return [0.; 4];
    }
    match id {
        // stone, stone courses, wood, metal, earth, foliage
        7109 | 7111 | 7118 | 7130 | 9492 => [2., 3.4, 0.84, 0.018],
        7089 | 7090 | 7093 | 7304 | 7305 => [2., 1.65, 0.92, 0.008],
        7103 | 7104 | 7092 | 7364 | 7370 | 7409 | 7430 => [4., 0.88, 0.13, 0.009],
        7105..=7108 | 7110 | 7112..=7117 | 7119..=7129 => [1., 1.51, 0.42, 0.016],
        7425..=7427 | 7354 | 7373 | 7417 | 1693 => [1., 2.6, 0.90, 0.],
        7292 => [3., 1.43, 0.88, 0.],
        1696 | 7319 | 7433..=7435 | 7527 | 9491 => [3., 1.86, 0.47, 0.008],
        1692 | 1694 | 9455 => [5., 2.1, 0.96, 0.],
        7322..=7326 | 7357 | 7361 | 7374 | 7380..=7381 | 7403..=7404 => [6., 2., 0.52, 0.],
        _ => [0.; 4],
    }
}

#[test]
fn keep_authored_finishes_and_signs() {
    let mut paint = Material::default();
    assert_eq!(finish(7111, &paint)[0], 2.);
    assert_eq!(finish(7157, &paint), [0.; 4]);
    paint.normal = Some(42);
    assert_eq!(finish(7111, &paint), [0.; 4]);
    paint.normal = None;
    paint.unlit = Some(true);
    assert_eq!(finish(7103, &paint), [0.; 4]);
}
