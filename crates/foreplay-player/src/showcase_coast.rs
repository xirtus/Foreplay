// SPDX-License-Identifier: MPL-2.0
//! Coast rendering. Keep the full landscape resident until a course changes.
//! Instanced skinned actors, flexible indicators and the HUD stay independent.
use crate::showcase_draw::foliage::{Tiles, soften_earth};
use crate::{showcase_draw::Vertex, showcase_grove, showcase_landmarks};
use bevy_math::Vec3;
use foreplay_player::showcase::{
    Game,
    api::{Item, LabView, Shape},
    terrain,
};
use wgpu::{util::DeviceExt, *};

pub(crate) struct Landscape {
    pub(crate) game: Game,
    pub(crate) moan: bool,
    pub(crate) waterfront: Option<crate::showcase_district::Waterfront>,
    tiles: Option<Tiles>,
    buffer: Buffer,
    count: u32,
}

impl Landscape {
    pub(crate) fn new(
        device: &Device,
        game: Game,
        view: &LabView,
        moan: bool,
    ) -> Result<Self, String> {
        let mut points = Vec::with_capacity(if moan { 90_000 } else { 560_000 });
        terrain::emit(game, |tri, color| Vertex::face(&mut points, tri, color));
        if !moan {
            soften_earth(&mut points);
        }
        if game == Game::Driving {
            crate::showcase_draw::harbor::street(&mut |p, c| Vertex::face(&mut points, p, c));
        }
        if !moan {
            crate::showcase_headlands::emit(game, |tri, color| {
                Vertex::face(&mut points, tri, color)
            });
            // The grove operates in local ground coordinates.
            // Transform the roots to the exact contact mesh. Keep the sea
            // stacks and architecture level above their footings.
            showcase_grove::emit(game, view, |tri, color| {
                let p = if game == Game::Skating {
                    tri
                } else {
                    tri.map(|p| {
                        let y = terrain::offset(game, p.x, p.z);
                        let original = if game == Game::Driving { -0.2 } else { 0. };
                        p + Vec3::Y * (y - original)
                    })
                };
                Vertex::face(&mut points, p, color);
            });
            showcase_grove::margins(game, |p, c| Vertex::face(&mut points, p, c));
            showcase_grove::understory(game, |p, c| Vertex::face(&mut points, p, c));
            crate::showcase_biome::emit(game, |p, c| Vertex::face(&mut points, p, c));
            showcase_landmarks::emit(game, view, |tri, color| {
                let p = tri.map(|p| {
                    let d = match game {
                        Game::Adventure if p.z > -17.5 => terrain::offset(game, p.x, p.z),
                        Game::Driving => terrain::offset(game, p.x.clamp(-11.99, 11.99), p.z),
                        Game::Flying if p.y < 0.28 => terrain::offset(game, p.x, p.z),
                        Game::Skating if p.x.abs() < 6.5 => {
                            terrain::offset(game, p.x.clamp(-6., 6.), p.z)
                        }
                        _ => 0.,
                    };
                    p + Vec3::Y * d
                });
                Vertex::face(&mut points, p, color);
            });
        }
        for original in &view.items {
            if let Some(item) = detail(game, moan, original) {
                if is_mark(game, &item) {
                    road_mark(game, &item, &mut points);
                }
            }
        }
        let waterfront = if moan {
            None
        } else {
            crate::showcase_district::Waterfront::new(device, game, |p, c| {
                Vertex::face(&mut points, p, c)
            })?
        };
        let tiles = (!moan).then(|| {
            Tiles::pack(
                &mut points,
                match game {
                    Game::Adventure => 6.,
                    Game::Flying => 32.,
                    Game::Driving => 16.,
                    _ => 12.,
                },
            )
        });
        let count = points.len() as u32;
        let buffer = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Coastal terrain and scenery"),
            contents: bytemuck::cast_slice(&points),
            usage: BufferUsages::VERTEX,
        });
        println!(
            "{} • {} fixed triangles, {} KiB resident mesh",
            game.title(),
            count / 3,
            buffer.size() / 1024
        );
        Ok(Self {
            game,
            moan,
            buffer,
            count,
            waterfront,
            tiles,
        })
    }
    pub(crate) fn resident_mesh(&self) -> (u32, u64) {
        let (extra, bytes) = self
            .waterfront
            .as_ref()
            .map_or((0, 0), |w| (w.triangles, w.bytes()));
        (self.count / 3 + extra, self.buffer.size() + bytes)
    }
    pub(crate) fn draw(&self, pass: &mut RenderPass<'_>, clip: [[f32; 4]; 4]) {
        pass.set_vertex_buffer(0, self.buffer.slice(..));
        if let Some(tiles) = &self.tiles {
            tiles.ranges(clip, |r| pass.draw(r, 0..1));
        } else {
            pass.draw(0..self.count, 0..1);
        }
    }
}

/// The simulated surfaces are already in the static mesh. Conform decals,
/// linework and other grounded props in the local frame of those surfaces.
pub(crate) fn detail(game: Game, moan: bool, original: &Item) -> Option<Item> {
    use Shape::*;
    let mut item = *original;
    let c = item.color;
    let (x, z) = (item.position.x, item.position.z);
    if item.shape == Tree {
        if !moan {
            return None;
        }
        item.position.y += terrain::offset(game, x, z.clamp(-500., 12.)).max(-0.8);
    }
    if item.shape == Box {
        match game {
            Game::Hyper if c == 0x31695a => return None,
            Game::Adventure if matches!(c, 0x31695a | 0x809d88 | 0x749784) => return None,
            Game::Driving if matches!(c, 0x37415a | 0x4c8969) || (!moan && c == 0x306584) => {
                return None;
            }
            Game::Flying if matches!(c, 0x558e70 | 0x36455c) => return None,
            Game::Skating
                if c == 0x718399 || (!moan && matches!(c, 0x137b93 | 0x5bc6c9 | 0x496b80)) =>
            {
                return None;
            }
            _ => {}
        }
    }
    match game {
        Game::Adventure if item.shape == Crystal && x.abs() >= 7. => {
            item.position.y += terrain::offset(game, x, z);
        }
        Game::Driving if item.shape == Box && item.size.y > 0.4 => {
            item.position.y += terrain::offset(game, x, z);
        }
        Game::Skating
            if item.shape == Box
                && matches!(
                    c,
                    0xffce65 | 0x6dffde | 0x233149 | 0xfff6d4 | 0x29384b | 0xff8262
                ) =>
        {
            item.position.y += terrain::offset(game, x.clamp(-6., 6.), z);
        }
        _ => {}
    }
    if !moan {
        let tag = match item.shape {
            Crystal | Ring => 6,
            Box if matches!(c, 0xff914d | 0x82f6dc | 0x263c54 | 0x253654 | 0x29384b) => 5,
            Box if c == 0x306584 => 15,
            Box if matches!(c, 0x48d881 | 0xffbe23 | 0x69e4fc | 0x6dffde) => 6,
            Box if c == 0x264054 => 3,
            Box => 10,
            _ => 0,
        };
        item.color |= tag << 24;
    }
    Some(item)
}

/// Project long paint strips and shallow grip patches onto the same
/// triangulated height field as the tires. A single four-corner quad can
/// disappear into a banked road, so tessellate at sub-metre intervals.
pub(crate) fn is_mark(game: Game, item: &Item) -> bool {
    matches!(game, Game::Driving | Game::Flying)
        && item.shape == Shape::Box
        && item.size.y <= 0.20
        && item.position.y <= 0.12
}
fn road_mark(game: Game, item: &Item, out: &mut Vec<Vertex>) {
    let nx = (item.size.x / 0.7).ceil().max(1.) as u32;
    let nz = (item.size.z / 0.7).ceil().max(1.) as u32;
    let at = |i: u32, j: u32| {
        let x = item.position.x + item.size.x * (i as f32 / nx as f32 - 0.5);
        let z = item.position.z + item.size.z * (j as f32 / nz as f32 - 0.5);
        let mark = if (item.color & 0xffffff) == 0x306584 {
            0.008
        } else {
            0.018
        };
        Vec3::new(x, terrain::offset(game, x, z) + mark, z)
    };
    for j in 0..nz {
        for i in 0..nx {
            let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
            Vertex::face(out, [a, d, c], item.color);
            Vertex::face(out, [a, c, b], item.color);
        }
    }
}

macro_rules! tile {
    ($name:literal) => {
        include_bytes!(concat!(
            "../../../templates/coastal-materials/",
            $name,
            "_1k.jpg"
        ))
        .as_slice()
    };
}
const SURFACES: [[&[u8]; 3]; 4] = [
    [
        tile!("forrest_ground_01_diff"),
        tile!("forrest_ground_01_nor_gl"),
        tile!("forrest_ground_01_rough"),
    ],
    [
        tile!("rock_07_diff"),
        tile!("rock_07_nor_gl"),
        tile!("rock_07_arm"),
    ],
    [
        tile!("bark_willow_diff"),
        tile!("bark_willow_nor_gl"),
        tile!("bark_willow_rough"),
    ],
    [
        tile!("sandstone_blocks_04_diff"),
        tile!("sandstone_blocks_04_nor_gl"),
        tile!("sandstone_blocks_04_rough"),
    ],
];

/// Two filtered four-layer arrays. Pack roughness into the normal alpha.
/// Build mip levels once at initialization, including when the window resizes.
pub(crate) fn materials(device: &Device, queue: &Queue) -> Result<[TextureView; 2], String> {
    const SIZE: u32 = 1024;
    const LEVELS: u32 = SIZE.ilog2() + 1;
    let allocate = |format| {
        device.create_texture(&TextureDescriptor {
            label: Some("Coast PBR surface library"),
            size: Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 4,
            },
            mip_level_count: LEVELS,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        })
    };
    let pair = [
        allocate(TextureFormat::Rgba8UnormSrgb),
        allocate(TextureFormat::Rgba8Unorm),
    ];
    for (layer, [rgb, normal, roughness]) in SURFACES.iter().enumerate() {
        let decode = |bytes: &[u8]| -> Result<image::RgbaImage, String> {
            let img = image::load_from_memory(bytes)
                .map_err(|e| e.to_string())?
                .into_rgba8();
            if img.dimensions() != (SIZE, SIZE) {
                return Err(format!("Invalid dimensions for surface {layer}"));
            }
            Ok(img)
        };
        let mut packed = decode(normal)?;
        let rough = decode(roughness)?;
        for (p, r) in packed.pixels_mut().zip(rough.pixels()) {
            p[3] = r[usize::from(layer == 1)];
        }
        for (texture, mut pixels) in pair.iter().zip([decode(rgb)?, packed]) {
            for mip in 0..LEVELS {
                let width = SIZE >> mip;
                queue.write_texture(
                    TexelCopyTextureInfo {
                        mip_level: mip,
                        origin: Origin3d {
                            x: 0,
                            y: 0,
                            z: layer as u32,
                        },
                        ..texture.as_image_copy()
                    },
                    pixels.as_raw(),
                    TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width * 4),
                        rows_per_image: Some(width),
                    },
                    Extent3d {
                        width,
                        height: width,
                        depth_or_array_layers: 1,
                    },
                );
                if width > 1 {
                    pixels = image::imageops::thumbnail(&pixels, width / 2, width / 2);
                }
            }
        }
    }
    Ok(pair.map(|tex| {
        tex.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        })
    }))
}
