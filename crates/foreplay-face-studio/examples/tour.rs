// SPDX-License-Identifier: GPL-3.0-only
//! Clicks through the real window and keeps pictures of it, without a screen:
//! `cargo run --release -p foreplay-face-studio --example tour -- DIR [STOP…]`

use std::path::Path;
use std::time::{Duration, Instant};

#[allow(dead_code)]
#[path = "../tests/hand/mod.rs"]
mod hand;
use hand::Hand;

struct Screen {
    dev: wgpu::Device,
    queue: wgpu::Queue,
    out: wgpu::Texture,
    paint: egui_wgpu::Renderer,
    size: [u32; 2],
}

const POINTS: [f32; 2] = [1440.0, 900.0];

impl Screen {
    fn new() -> Self {
        let size = POINTS.map(|v| v as u32);
        let instance = wgpu::Instance::default();
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .expect("graphics");
        let (dev, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("graphics");
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let out = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("tour"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let paint = egui_wgpu::Renderer::new(&dev, format, egui_wgpu::RendererOptions::default());
        Self {
            dev,
            queue,
            out,
            paint,
            size,
        }
    }

    fn draw(&mut self, h: &mut Hand, full: egui::FullOutput, path: &Path) {
        for t in h.brought.drain(..) {
            for (id, set) in &t.set {
                for one in set {
                    self.paint.update_texture(&self.dev, &self.queue, *id, one);
                }
            }
            for id in &t.free {
                self.paint.free_texture(id);
            }
        }
        let ctx = &h.ctx;
        let shapes = ctx.tessellate(full.shapes, full.pixels_per_point);
        let what = egui_wgpu::ScreenDescriptor {
            size_in_pixels: self.size,
            pixels_per_point: full.pixels_per_point,
        };
        let mut enc = self.dev.create_command_encoder(&Default::default());
        self.paint
            .update_buffers(&self.dev, &self.queue, &mut enc, &shapes, &what);
        let view = self.out.create_view(&Default::default());
        {
            let pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            self.paint
                .render(&mut pass.forget_lifetime(), &shapes, &what);
        }
        let row = (self.size[0] * 4).next_multiple_of(256);
        let b = self.dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * self.size[1]),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_texture_to_buffer(
            self.out.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &b,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            self.out.size(),
        );
        self.queue.submit([enc.finish()]);
        b.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("read the picture"));
        let _ = self.dev.poll(wgpu::PollType::wait_indefinitely());
        let v = b.slice(..).get_mapped_range().expect("read the picture");
        let px: Vec<u8> = v
            .chunks(row as usize)
            .flat_map(|r| {
                r[..self.size[0] as usize * 4]
                    .chunks(4)
                    .flat_map(|p| [p[0], p[1], p[2]])
            })
            .collect();
        image::save_buffer(
            path,
            &px,
            self.size[0],
            self.size[1],
            image::ColorType::Rgb8,
        )
        .expect("write the picture");
        println!("{}", path.display());
    }
}

/// Waits for the finished person.
fn settle(h: &mut Hand, name: &str) {
    // The mouse goes away, so that nothing is lit up.
    let away = egui::pos2(POINTS[0] * 0.4, 3.0);
    let t = Instant::now();
    loop {
        h.frame(vec![egui::Event::PointerMoved(away)]);
        if h.panel.finished().is_some() && h.panel.cards_ready() {
            break;
        }
        assert!(
            t.elapsed() < Duration::from_secs(400),
            "{name} was never finished"
        );
        std::thread::sleep(Duration::from_millis(25));
    }
}

/// Waits for the finished person and keeps the window.
fn keep(h: &mut Hand, s: &mut Screen, dir: &Path, name: &str) {
    settle(h, name);
    h.frame(Vec::new());
    let full = h.frame(Vec::new());
    s.draw(h, full, &dir.join(format!("{name}.png")));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = Path::new(args.first().map_or("tour", String::as_str));
    std::fs::create_dir_all(dir).expect("make the folder");
    let mut s = Screen::new();
    let stops: [(&str, &[&str]); 20] = [
        ("people", &[]),
        (
            "mix",
            &[
                "person Noor",
                "page Mix",
                "person Selene",
                "person Imani",
                "person Hana",
                "pad 0.2 -0.22",
            ],
        ),
        ("surprise", &["person Paloma", "page Surprise me"]),
        ("nose", &["area Face", "page Nose", "take Imani"]),
        (
            "eyes",
            &[
                "person Thalia",
                "area Eyes",
                "page Colour",
                "eye 2 Sea green",
            ],
        ),
        (
            "teeth",
            &["person Mateo", "area Mouth", "page Teeth", "teeth Gap"],
        ),
        ("skin", &["person Signe", "area Skin"]),
        (
            "hair",
            &[
                "person Vesna",
                "area Hair",
                "hair pixie",
                "page Hair colour",
                "hair colour Copper",
            ],
        ),
        (
            "by hand",
            &[
                "person Selene",
                "area Hair",
                "page By hand",
                "brush 0.25 0.72 0.8 0.72",
                "tool Dye",
                "brush 0.27 0.36 0.25 0.60",
            ],
        ),
        ("body", &["person Zuri", "area Body"]),
        ("sizes", &["person Soren", "area Body", "page Sizes"]),
        (
            "age",
            &[
                "person Leander",
                "area Age",
                "age 70",
                "aged outdoor worker",
            ],
        ),
        (
            "signs",
            &[
                "person Selene",
                "area Age",
                "age 60",
                "page Lines and sagging",
            ],
        ),
        (
            "feelings",
            &["person Hana", "area Feelings", "feeling big_smile"],
        ),
        (
            "outfits",
            &["person Mateo", "area Clothes", "outfit hawaii"],
        ),
        (
            "pieces",
            &[
                "person Imani",
                "area Clothes",
                "page Pieces",
                "piece nordic sweater",
                "rack Bottoms",
                "piece jeans",
                "rack Shoes",
                "piece runners",
                "view Whole body",
            ],
        ),
        (
            "tailor",
            &[
                "person Selene",
                "area Clothes",
                "page Pieces",
                "rack Dresses",
                "piece sun dress",
                "rack Shoes",
                "piece canvas high tops",
                "page Colour and cut",
                "worn sun dress",
                "dye 9",
                "print hibiscus",
                "view Whole body",
            ],
        ),
        (
            "pattern",
            &[
                "person Mateo",
                "area Clothes",
                "occasion Work",
                "outfit office",
                "page Pattern",
                "worn dress shirt",
                "pattern fitted dress shirt",
            ],
        ),
        (
            "seams",
            &[
                "person Mateo",
                "area Clothes",
                "occasion Work",
                "outfit office",
                "page Pattern",
                "worn dress shirt",
                "pattern fitted dress shirt",
                "table Sew",
            ],
        ),
        (
            "trouser pattern",
            &[
                "person Mateo",
                "area Clothes",
                "occasion Work",
                "outfit office",
                "page Pattern",
                "worn dress pants",
                "pattern fitted dress pants",
            ],
        ),
    ];
    for (name, clicks) in stops {
        if args.len() > 1 && !args[1..].iter().any(|a| a == name) {
            continue;
        }
        let mut h = Hand::new(POINTS);
        s.paint = egui_wgpu::Renderer::new(
            &s.dev,
            wgpu::TextureFormat::Rgba8Unorm,
            egui_wgpu::RendererOptions::default(),
        );
        for c in clicks {
            let w: Vec<&str> = c.split(' ').collect();
            match w[..] {
                ["pad", x, y] => {
                    let r = h.reach("mix pad");
                    let by = egui::vec2(x.parse().expect("number"), y.parse().expect("number"))
                        * r.width();
                    h.drag(r.center(), r.center() + by);
                }
                ["brush", x, y, to_x, to_y] => {
                    settle(&mut h, c);
                    let r = h.reach("stage");
                    let at = |x: &str, y: &str| {
                        let v = |s: &str| s.parse::<f32>().expect("number");
                        r.min + egui::vec2(v(x), v(y)) * r.size()
                    };
                    h.drag(at(x, y), at(to_x, to_y));
                }
                ["dial", id, a, b] => h.turn(
                    &format!("dial {id}"),
                    a.parse().expect("number"),
                    b.parse().expect("number"),
                ),
                _ => h.press(c),
            }
        }
        keep(&mut h, &mut s, dir, name);
    }
}
