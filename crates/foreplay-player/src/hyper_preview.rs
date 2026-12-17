// SPDX-License-Identifier: MPL-2.0
//! Mirrors RequestSaveScreenshot (HyperSaveScreenshot.cpp). Capture only
//! the next world pass. Its bounded PNG is optional and never part of a
//! gameplay restore. SaveSlot supplies atomic publication and two generations.
use super::*;
use image::{
    ImageDecoder, ImageEncoder,
    codecs::png::{PngDecoder, PngEncoder},
};
use std::{cell::OnceCell, io::Cursor, time::Duration};
use wgpu::{Extent3d, TextureDescriptor, TextureDimension, TextureUsages};

const EDGE: u32 = 320;
const LIMIT: usize = EDGE as usize * EDGE as usize * 4 + 65536;
type Key = (u64, u64);

fn size(w: u32, h: u32) -> [u32; 2] {
    let scale = (EDGE as f32 / w.max(h) as f32).min(1.);
    [w, h].map(|n| ((n as f32 * scale).round() as u32).max(1))
}

fn header((revision, fingerprint): Key) -> [u8; 20] {
    let mut bytes = [0u8; 20];
    bytes[..4].copy_from_slice(b"HPT1");
    bytes[4..12].copy_from_slice(&revision.to_le_bytes());
    bytes[12..].copy_from_slice(&fingerprint.to_le_bytes());
    bytes
}

fn encode(key: Key, w: u32, h: u32, mut pixels: Vec<u8>, bgra: bool) -> Result<Vec<u8>, String> {
    if !(1..=EDGE).contains(&w) || !(1..=EDGE).contains(&h) || pixels.len() != (w * h * 4) as usize
    {
        return Err("Invalid preview dimensions".into());
    }
    for p in pixels.chunks_exact_mut(4) {
        if bgra {
            p.swap(0, 2);
        }
        p[3] = 255;
    }
    let mut bytes = header(key).to_vec();
    PngEncoder::new(&mut bytes)
        .write_image(&pixels, w, h, image::ExtendedColorType::Rgba8)
        .map_err(|e| e.to_string())?;
    Ok(bytes)
}

fn decode(key: Key, bytes: &[u8]) -> Option<egui::ColorImage> {
    if bytes.len() > LIMIT || !bytes.starts_with(&header(key)) {
        return None;
    }
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(EDGE);
    limits.max_image_height = Some(EDGE);
    limits.max_alloc = Some(4 * 1024 * 1024);
    let png = PngDecoder::with_limits(Cursor::new(&bytes[20..]), limits).ok()?;
    let (w, h) = png.dimensions();
    if png.color_type() != image::ColorType::Rgba8 || w.max(h) > EDGE || w.min(h) == 0 {
        return None;
    }
    let mut rgba = vec![0; (w * h * 4) as usize];
    png.read_image(&mut rgba).ok()?;
    Some(egui::ColorImage::from_rgba_unmultiplied(
        [w as usize, h as usize],
        &rgba,
    ))
}

pub(super) struct Photo {
    image: egui::ColorImage,
    handle: OnceCell<egui::TextureHandle>,
}
impl Photo {
    pub(super) fn paint(&self, ui: &egui::Ui, y: f32) {
        let image = self.handle.get_or_init(|| {
            ui.ctx().load_texture(
                "Local save preview",
                self.image.clone(),
                egui::TextureOptions::LINEAR,
            )
        });
        let wh = image.size_vec2();
        let scale = (120. / wh.x).min(68. / wh.y);
        ui.painter().image(
            image.id(),
            Rect::from_center_size(pos2(184., y + 44.), wh * scale),
            Rect::from_min_max(pos2(0., 0.), pos2(1., 1.)),
            Color32::WHITE,
        );
    }
}
pub(super) struct Request {
    at: Instant,
    slot: SaveSlot,
    key: Key,
    index: usize,
    map: u32,
}
impl Slots {
    fn key(&self, i: usize) -> Option<Key> {
        Some(self.entries[i].as_ref().ok()?.as_ref()?.preview_key)
    }
    pub(super) fn read_photo(&self, map: u32, i: usize) -> Option<Photo> {
        let key = self.key(i)?;
        let slot = self.named_slot(map, i, "-preview").ok()?;
        let data = slot.candidates().ok()?;
        let image = data.iter().find_map(|v| decode(key, &v.payload))?;
        Some(Photo {
            image,
            handle: OnceCell::new(),
        })
    }
    pub(super) fn request(&mut self, map: u32, index: usize, revision: u64) {
        self.photos[index] = None;
        self.pending = None;
        if let Some(key) = self.key(index)
            && key.0 == revision
            && let Ok(slot) = self.named_slot(map, index, "-preview")
        {
            self.pending = Some(Request {
                at: Instant::now(),
                slot,
                key,
                index,
                map,
            });
        }
    }
    pub(in crate::hyper_view) fn capture_target(
        &mut self,
        d: &Device,
        t: &Texture,
        map: u32,
    ) -> Option<Texture> {
        let r = self.pending.as_ref()?;
        if r.map != map
            || self.key(r.index) != Some(r.key)
            || r.at.elapsed() > Duration::from_secs(10)
            || !matches!(
                t.format(),
                TextureFormat::Rgba8Unorm
                    | TextureFormat::Rgba8UnormSrgb
                    | TextureFormat::Bgra8Unorm
                    | TextureFormat::Bgra8UnormSrgb
            )
        {
            self.pending = None;
            return None;
        }
        let [width, height] = size(t.width(), t.height());
        Some(d.create_texture(&TextureDescriptor {
            label: Some("Save preview without interface"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: t.format(),
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        }))
    }
    pub(in crate::hyper_view) fn finish_capture(
        &mut self,
        d: &Device,
        q: &Queue,
        t: Texture,
    ) -> Result<(), String> {
        let Some(r) = self.pending.take() else {
            return Ok(());
        };
        let previous = r.slot.candidates().map_err(|e| e.to_string())?;
        let head = previous.first().map_or(0, |v| v.revision);
        let bgra = matches!(
            t.format(),
            TextureFormat::Bgra8Unorm | TextureFormat::Bgra8UnormSrgb
        );
        let pixels = hyper_draw::preview_pixels(d, q, &t)?;
        let bytes = encode(r.key, t.width(), t.height(), pixels, bgra)?;
        // A different window may have published a newer game during capture.
        if self
            .slot(r.map, r.index)?
            .candidates()
            .map_err(|e| e.to_string())?
            .first()
            .map(|v| v.revision)
            != Some(r.key.0)
        {
            return Ok(());
        }
        r.slot.publish(head, &bytes).map_err(|e| e.to_string())?;
        self.photos[r.index] = self.read_photo(r.map, r.index);
        Ok(())
    }
    pub(in crate::hyper_view) fn has_preview(&self, i: usize) -> bool {
        self.photos[i].is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn save_preview_fits_legacy_and_rejects_stale_images() -> Result<(), String> {
        assert_eq!(size(1920, 1080), [320, 180]);
        assert_eq!(size(777, 1600), [155, 320]);
        assert_eq!(size(10, 19), [10, 19]);
        assert_eq!(size(1, 1200), [1, 320]);
        let key = (2, 777);
        let data = encode(key, 2, 1, vec![1, 2, 3, 0, 4, 5, 6, 10], true)?;
        let pixels = decode(key, &data).unwrap();
        assert_eq!(pixels.size, [2, 1]);
        assert_eq!(pixels.pixels[0], Color32::from_rgb(3, 2, 1));
        assert!(decode((1, 777), &data).is_none());
        assert!(decode((2, 778), &data).is_none());
        assert!(decode(key, &data[..33]).is_none());
        assert!(decode(key, &vec![1; LIMIT + 1]).is_none());
        assert!(encode(key, 321, 1, vec![0; 1284], false).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires private Hyper mount and render device"]
    fn mounted_save_preview_walk_and_overwrite() -> Result<(), String> {
        use winit::keyboard::KeyCode::*;
        let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
        let d = gpu.device().ok_or("GPU required")?;
        let q = gpu.queue().ok_or("Queue required")?;
        let options = Options::parse(&[
            "--hyper".into(),
            "LI_Replication".into(),
            "--mute".into(),
            "--gallery".into(),
        ])?;
        let mut v = View::new(d, q, TextureFormat::Rgba8Unorm, options)?;
        let dir = std::env::temp_dir().join(format!(
            "fp-slot-preview-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        v.slots.local = Some(dir);
        let target = hyper_draw::target(d, 640, 360);
        let initial = v.game.player.position;
        v.input(KeyW, true)?;
        for _ in 0..48 {
            v.simulate(1. / 120.)?;
        }
        v.input(KeyW, false)?;
        assert!(initial.distance(v.game.player.position) > 0.1);
        let tap = |v: &mut View, key| -> Result<(), String> {
            v.input(key, true)?;
            v.input(key, false)
        };
        tap(&mut v, F5)?;
        assert!(v.slots.pending.is_some());
        v.paint(d, q, &target)?;
        v.slots.read(&v.game);
        let photo = &v.slots.photos[0].as_ref().ok_or("Missing F5 image")?.image;
        assert_eq!(photo.size, [320, 180]);
        let original = photo.pixels.clone();
        let key = v.slots.key(0);
        v.input(KeyA, true)?;
        for _ in 0..60 {
            v.simulate(1. / 120.)?;
        }
        v.input(KeyA, false)?;
        let state = v.game.digest();
        tap(&mut v, F5)?;
        assert!(v.slots.key(0) != key && !v.slots.has_preview(0));
        v.paint(d, q, &target)?;
        v.slots.read(&v.game);
        let image = &v.slots.photos[0]
            .as_ref()
            .ok_or("Missing overwritten photo")?
            .image;
        assert!(image.pixels != original);
        // An independent malformed preview generation cannot corrupt the game.
        let slot = v.slots.named_slot(v.game.map, 0, "-preview")?;
        let head = slot.candidates().unwrap()[0].revision;
        slot.publish(head, b"damaged").unwrap();
        slot.publish(head + 1, b"also damaged").unwrap();
        tap(&mut v, F9)?;
        assert_eq!(v.game.digest(), state);
        assert!(!v.slots.has_preview(0));
        Ok(())
    }
}
