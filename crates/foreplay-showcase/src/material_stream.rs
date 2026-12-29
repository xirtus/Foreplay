// SPDX-License-Identifier: GPL-3.0-only
//! Stream the six original island texture arrays in renderer order. Cold
//! cooking overlaps the world build. Only the bundled recipe is persisted:
//! projects with fitted rock or film materials always read their own files.
use crate::{cave::file, cooked, groundtex, layout::Layout, rocktex, walltex};
use image::RgbaImage;
use std::path::Path;
use std::sync::mpsc::{self, Receiver};
use wgpu::util::DeviceExt;

type Layers = (Vec<RgbaImage>, Vec<RgbaImage>);

#[derive(Clone, Copy)]
struct Recipe {
    name: &'static str,
    size: u32,
    layers: u32,
}

const ROCK: Recipe = Recipe {
    name: "island-material-rock-",
    size: rocktex::SIZE,
    layers: rocktex::LAYERS,
};
const GROUND: Recipe = Recipe {
    name: "island-material-ground-",
    size: groundtex::SIZE,
    layers: groundtex::LAYERS,
};
const WALL: Recipe = Recipe {
    name: "island-material-wall-",
    size: walltex::SIZE,
    layers: walltex::LAYERS,
};

struct Atlas {
    size: u32,
    layers: u32,
    bytes: Vec<u8>,
}

impl Recipe {
    fn bytes(self) -> usize {
        let level = |n| ((self.size >> n) as usize).pow(2);
        (0..self.size.ilog2() + 1).map(level).sum::<usize>() * self.layers as usize * 4 * 2
    }

    fn cook(self, dir: Option<&Path>, make: impl FnOnce() -> Layers) -> Atlas {
        let key = file::hash(1, env!("FP_MATERIAL_COOK_ID").as_bytes());
        let len = self.bytes();
        if let Some(dir) = dir
            && let Some(bytes) = cooked::load(dir, self.name, key, len)
            && bytes.len() == len
        {
            return Atlas {
                size: self.size,
                layers: self.layers,
                bytes,
            };
        }
        let atlas = Atlas::pack(make());
        assert_eq!(
            (atlas.size, atlas.layers, atlas.bytes.len()),
            (self.size, self.layers, len)
        );
        if let Some(dir) = dir
            && let Err(e) = cooked::store(dir, self.name, key, &atlas.bytes)
        {
            eprintln!("[materials] {} cache write skipped: {e}", self.name);
        }
        atlas
    }
}

impl Atlas {
    fn pack((albedo, data): Layers) -> Self {
        let size = albedo[0].width();
        let layers = albedo.len() as u32;
        let mut bytes = Vec::with_capacity(
            Recipe {
                name: "",
                size,
                layers,
            }
            .bytes(),
        );
        assert_eq!(albedo.len(), data.len());
        for (images, srgb) in [(albedo, true), (data, false)] {
            for image in images {
                assert_eq!(image.dimensions(), (size, size));
                for mip in rocktex::mips(&image, srgb) {
                    bytes.extend_from_slice(mip.as_raw());
                }
            }
        }
        Self {
            size,
            layers,
            bytes,
        }
    }

    fn upload(
        self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        labels: [&str; 2],
    ) -> [wgpu::Texture; 2] {
        let (albedo, data) = self.bytes.split_at(self.bytes.len() / 2);
        let upload = |label, format, bytes: &[u8]| {
            device.create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: self.size,
                        height: self.size,
                        depth_or_array_layers: self.layers,
                    },
                    mip_level_count: self.size.ilog2() + 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                bytes,
            )
        };
        [
            upload(labels[0], wgpu::TextureFormat::Rgba8UnormSrgb, albedo),
            upload(labels[1], wgpu::TextureFormat::Rgba8Unorm, data),
        ]
    }
}

/// Starts independently of the terrain. A bounded channel avoids holding
/// every atlas in the renderer. Dropping the consumer cancels pending cooks.
pub(crate) struct Materials(Receiver<Result<Atlas, String>>);

impl Materials {
    pub(crate) fn bundled() -> Self {
        Self::begin(None, None)
    }

    pub(crate) fn for_layout(lay: &Layout, early: Option<Self>) -> Self {
        match (&lay.fitted_rock, &lay.film_materials) {
            (None, None) => early.unwrap_or_else(Self::bundled),
            (rock, film) => Self::begin(rock.clone(), film.clone()),
        }
    }

    fn begin(rock: Option<std::path::PathBuf>, film: Option<std::path::PathBuf>) -> Self {
        let (tx, rx) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("island-materials".into())
            .spawn(move || {
                let dir = file::folder()
                    .filter(|_| !cfg!(test))
                    .filter(|_| rock.is_none() && film.is_none());
                let cache = dir.as_deref();
                let rocks = match rock {
                    Some(dir) => {
                        rocktex::build_from_fit(&dir).map(|r| Atlas::pack((r.albedo, r.data)))
                    }
                    None => Ok(ROCK.cook(cache, || {
                        let r = rocktex::build();
                        (r.albedo, r.data)
                    })),
                };
                let done = rocks.is_err();
                if tx.send(rocks).is_err() || done {
                    return;
                }
                let land = match film {
                    Some(dir) => {
                        let mut g = groundtex::build();
                        groundtex::append_film_materials(&mut g, &dir)
                            .map(|()| Atlas::pack((g.albedo, g.data)))
                    }
                    None => Ok(GROUND.cook(cache, || {
                        let g = groundtex::build();
                        (g.albedo, g.data)
                    })),
                };
                let done = land.is_err();
                if tx.send(land).is_err() || done {
                    return;
                }
                let _ = tx.send(Ok(WALL.cook(cache, || {
                    let w = walltex::build();
                    (w.albedo, w.data)
                })));
            })
            .expect("material worker");
        Self(rx)
    }

    pub(crate) fn upload(
        self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<[[wgpu::Texture; 2]; 3], String> {
        let next = |labels| -> Result<_, String> {
            let atlas = self
                .0
                .recv()
                .map_err(|_| "island material worker stopped")??;
            Ok(atlas.upload(device, queue, labels))
        };
        Ok([
            next(["rock albedo", "rock data"])?,
            next(["ground albedo", "ground data"])?,
            next(["wall albedo", "wall data"])?,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_srgb_and_linear_mip_survives_cooking_and_reload() {
        let recipe = Recipe {
            name: "test-",
            size: 4,
            layers: 2,
        };
        let dir = std::env::temp_dir().join(format!(
            "fp-mip-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir(&dir).unwrap();
        let layers = |n| {
            (0..2)
                .map(|l| {
                    RgbaImage::from_fn(4, 4, |x, y| {
                        image::Rgba([n, (x * 53) as u8, (y * 60) as u8, (l * 250) as u8])
                    })
                })
                .collect::<Vec<_>>()
        };
        let mut expected = Vec::new();
        for (images, srgb) in [(layers(15), true), (layers(40), false)] {
            for image in images {
                for level in rocktex::mips(&image, srgb) {
                    expected.extend_from_slice(level.as_raw());
                }
            }
        }
        let cold = recipe.cook(Some(&dir), || (layers(15), layers(40)));
        let warm = recipe.cook(Some(&dir), || panic!("hit must not regenerate"));
        assert_eq!(cold.bytes, expected);
        assert_eq!(warm.bytes, expected);
        let path = std::fs::read_dir(&dir)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        std::fs::write(path, b"interrupted").unwrap();
        let fixed = recipe.cook(Some(&dir), || (layers(15), layers(40)));
        assert_eq!(fixed.bytes, expected);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
