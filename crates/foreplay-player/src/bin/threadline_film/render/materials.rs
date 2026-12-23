// SPDX-License-Identifier: MPL-2.0
//! Poly Haven CC0 scans, see templates/coastal-materials/attribution.json.
//! A mipmapped pair per surface: albedo + roughness, OpenGL tangent normal.
use foreplay_render::textures::{MipFilter, TextureAssetLoader};
use wgpu::{Device, Queue, TextureView};

macro_rules! scan {
    ($asset:literal, $map:literal) => {
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../templates/coastal-materials/",
            $asset,
            "_",
            $map,
            "_1k.jpg"
        )) as &[u8]
    };
}

pub fn upload(gpu: &Device, queue: &Queue) -> Result<TextureView, String> {
    let texture = gpu.create_texture(&wgpu::TextureDescriptor {
        label: Some("Threadline coastal scan array"),
        size: wgpu::Extent3d {
            width: 1024,
            height: 1024,
            depth_or_array_layers: 8,
        },
        mip_level_count: 11,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        view_formats: &[],
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    });
    let decode = |bytes| {
        TextureAssetLoader::load_from_memory(bytes, false, MipFilter::Box)
            .map_err(|e| e.to_string())
    };
    for (slot, [color, normal, rough]) in [
        [
            scan!("forrest_ground_01", "diff"),
            scan!("forrest_ground_01", "nor_gl"),
            scan!("forrest_ground_01", "rough"),
        ],
        [
            scan!("bark_willow", "diff"),
            scan!("bark_willow", "nor_gl"),
            scan!("bark_willow", "rough"),
        ],
        [
            scan!("rock_face_04", "diff"),
            scan!("rock_face_04", "nor_gl"),
            scan!("rock_face_04", "rough"),
        ],
        [
            scan!("brown_mud_leaves_01", "diff"),
            scan!("brown_mud_leaves_01", "nor_gl"),
            scan!("brown_mud_leaves_01", "rough"),
        ],
    ]
    .into_iter()
    .enumerate()
    {
        let mut color = decode(color)?;
        let normal = decode(normal)?;
        let rough = decode(rough)?;
        for map in [&color, &normal, &rough] {
            if (map.width, map.height) != (1024, 1024) {
                return Err("unexpected material dimensions".into());
            }
        }
        for (c, r) in color.mip_levels[0]
            .chunks_exact_mut(4)
            .zip(rough.base_rgba8().chunks_exact(4))
        {
            c[3] = r[0];
        }
        for (plane, map) in [color, normal].into_iter().enumerate() {
            for (mip, bytes) in
                TextureAssetLoader::generate_mipmaps(map.base_rgba8(), 1024, 1024, MipFilter::Box)
                    .iter()
                    .enumerate()
            {
                let size = 1024 >> mip;
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: mip as u32,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: (slot * 2 + plane) as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(size * 4),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: size,
                        height: size,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
    }
    Ok(texture.create_view(&Default::default()))
}

/// Preserve the donor's original UV atlas. Hardware linearizes sRGB samples
/// before lighting. This upload is shared by both cameras for the entire course.
pub fn rider_atlas(
    gpu: &Device,
    queue: &Queue,
    image: &image::RgbaImage,
) -> Result<TextureView, String> {
    let (width, height) = image.dimensions();
    if width.min(height) == 0 || width.max(height) > gpu.limits().max_texture_dimension_2d {
        return Err(format!(
            "unsupported rider albedo dimensions {width}x{height}"
        ));
    }
    let data = foreplay_render::textures::DecodedTexture {
        width,
        height,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        mip_levels: TextureAssetLoader::generate_mipmaps(
            image.as_raw(),
            width,
            height,
            MipFilter::Box,
        ),
        has_alpha: false,
    };
    let atlas =
        TextureAssetLoader::upload_to_wgpu(gpu, queue, &data, Some("Andreas original GLB albedo"));
    eprintln!(
        "Andreas albedo: {}x{} sRGB, {} mip levels, GLB UV0",
        width, height, atlas.mip_level_count
    );
    Ok(atlas.view)
}
