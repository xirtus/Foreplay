//! GPU HUD: filled rectangles and text drawn on top of the graded frame.
//!
//! The font is our own: every printable ASCII glyph is a handful of strokes
//! (polylines and elliptical arcs) on a 10 x 16 unit grid, written out in
//! [`GLYPHS`] below. At start the strokes are rasterised into a signed
//! distance atlas, so the same 39 KB texture draws crisp text at any size,
//! with any weight, and gives the drop shadow for free. No third-party font
//! The shapes of `play/screen.rs` (bars, dials, strokes) are drawn here too, each as one quad
//! whose edge the shader works out.
//!
//! No third-party font
//! data is involved (licence-clean, part of this GPL-3.0 crate).

use super::screen::{Align, Mark, Shape};
use super::{HudRect, HudText};
use bevy_math::Vec2;

// ------------------------------------------------------------------ font data

/// Stroke font, ASCII 33..=126 in order. Grid: x 0..10, y 0..15 with y up,
/// descender at 0, baseline 3, x-height 11, cap height 15. Tokens separated
/// by spaces; coordinates are single lowercase hex digits.
/// - `x0y0x1y1...`: polyline through the points.
/// - `Acxcyrxrya0a1`: elliptical arc, centre (cx, cy), radii (rx, ry), from
///   angle a0 to a1, angles in steps of 45 degrees offset by 4 (4 = 0 deg = +x,
///   6 = 90 deg = up, 2 = -90 deg, 0 = -180 deg, c = 360 deg); a1 < a0 runs clockwise.
const GLYPHS: [&str; 94 + MORE.len()] = [
    "5f57 5354",                                  // !
    "3f3c 7f7c",                                  // "
    "3f33 7f73 1b9b 1797",                        // #
    "A5c435a A563461 5e50",                       // $
    "139f A3c2208 A762208",                       // %
    "932b2d4f6d6b17153363 98",                    // &
    "5f5c",                                       // '
    "A995879",                                    // (
    "A195835",                                    // )
    "5f59 2d8b 8d2b",                             // *
    "5c56 2989",                                  // +
    "5441",                                       // ,
    "2898",                                       // -
    "5354",                                       // .
    "228f",                                       // /
    "A59460c 7c36",                               // 0
    "3d5f53 3373",                                // 1
    "A5c4373 8a1393",                             // 2
    "A5c4372 A564361",                            // 3
    "737f1797",                                   // 4
    "9f2f2a A574471",                             // 5
    "A57440c A776886",                            // 6
    "1f9f43",                                     // 7
    "A5c3308 A564308",                            // 8
    "A5b440c A3b6842",                            // 9
    "5354 5a5b",                                  // :
    "5a5b 5441",                                  // ;
    "8c2884",                                     // <
    "2a9a 2696",                                  // =
    "2c8824",                                     // >
    "A5c4372 5957 5354",                          // ?
    "A57220c 7a75 A59460b",                       // @
    "135f93 2787",                                // A
    "131f 1f6f A6c3362 1969 A663362 1363",        // B
    "A59465b",                                    // C
    "131f 1f4f 1343 A495662",                     // D
    "9f1f1393 1878",                              // E
    "9f1f13 1878",                                // F
    "A59465c 5999",                               // G
    "131f 939f 1999",                             // H
    "3f7f 5f53 3373",                             // I
    "8f86 A563340",                               // J
    "131f 9f17 4a93",                             // K
    "1f1393",                                     // L
    "131f589f93",                                 // M
    "131f939f",                                   // N
    "A59460c",                                    // O
    "131f 1f6f A6c3362 1969",                     // P
    "A59460c 6692",                               // Q
    "131f 1f6f A6c3362 1969 5993",                // R
    "A5c435a A563461",                            // S
    "1f9f 5f53",                                  // T
    "1f17 A57448c 979f",                          // U
    "1f539f",                                     // V
    "1f335a739f",                                 // W
    "1f93 9f13",                                  // X
    "1f599f 5953",                                // Y
    "1f9f1393",                                   // Z
    "6f3f3363",                                   // [
    "2f83",                                       // backslash
    "4f7f7343",                                   // ]
    "2c5f8c",                                     // ^
    "1090",                                       // _
    "4f6d",                                       // `
    "A57440c 9b93",                               // a
    "1f13 A57440c",                               // b
    "A57445b",                                    // c
    "A57440c 9f93",                               // d
    "1797 A57444b",                               // e
    "434c A6c2385 1b7b",                          // f
    "A57440c 9b92 A524241",                       // g
    "1f13 A574484 9793",                          // h
    "5b53 5d5e",                                  // i
    "6b62 A422241 6d6e",                          // j
    "1f13 8b15 4893",                             // k
    "3f4f4363",                                   // l
    "1b13 A392284 5953 A792284 9993",             // m
    "1b13 A574484 9793",                          // n
    "A57440c",                                    // o
    "1b10 A57440c",                               // p
    "A57440c 9b90",                               // q
    "1b13 A574485",                               // r
    "A59425a A554261",                            // s
    "4e45 A65228b 1b7b",                          // t
    "1b17 A57448c 9b93",                          // u
    "1b539b",                                     // v
    "1b3358739b",                                 // w
    "1b93 9b13",                                  // x
    "1b54 9b30",                                  // y
    "1b9b1393",                                   // z
    "7f5f5b39575373",                             // {
    "5f51",                                       // |
    "3f5f5b79575333",                             // }
    "2a4b6a8b",                                   // ~
    "5959",                                       // ·
    "5858 4857 5767 6758",                        // •
    "2b85 8b25",                                  // ×
    "17449e",                                     // ✓
    "08a8",                                       // —
    "1898",                                       // –
    "7f5c",                                       // ’
    "A5d2208",                                    // °
];

/// What we write besides ASCII, in the order of the glyphs after `~`.
const MORE: [char; 8] = ['·', '•', '×', '✓', '—', '–', '’', '°'];

/// Place of `c` in [`GLYPHS`], if we have it.
fn glyph_index(c: char) -> Option<usize> {
    let code = c as usize;
    if (33..=126).contains(&code) {
        return Some(code - 33);
    }
    MORE.iter().position(|m| *m == c).map(|k| 94 + k)
}

/// Font units per em (the line box: descender 0 to cap 15 plus a unit of leading).
const EM: f32 = 16.0;
/// Advance of a space and of unknown glyphs, in units.
const SPACE_ADV: f32 = 5.0;
/// Gap added after a glyph's ink, in units.
const TRACKING: f32 = 2.6;
/// Atlas raster: pixels per font unit, cell margin (px), distance range (px).
const PX_PER_UNIT: f32 = 3.0;
const MARGIN: f32 = 8.0;
const DIST_RANGE: f32 = 12.0;
const CELL_W: u32 = 40;
const CELL_H: u32 = 64;
const COLS: u32 = 16;
const ROWS: u32 = 7;

fn hex(c: u8) -> f32 {
    (c as char).to_digit(16).unwrap_or(0) as f32
}

/// Line segments of glyph `c` in font units (y up), or `None` for a space or
/// a character we have no strokes for.
pub fn glyph_segments(c: char) -> Option<Vec<[Vec2; 2]>> {
    let mut segs = Vec::new();
    for tok in GLYPHS[glyph_index(c)?].split_whitespace() {
        let b = tok.as_bytes();
        let pts: Vec<Vec2> = if b[0] == b'A' {
            let (cx, cy, rx, ry) = (hex(b[1]), hex(b[2]), hex(b[3]), hex(b[4]));
            let a0 = (hex(b[5]) - 4.0) * std::f32::consts::FRAC_PI_4;
            let a1 = (hex(b[6]) - 4.0) * std::f32::consts::FRAC_PI_4;
            let n = (((a1 - a0).abs() / std::f32::consts::TAU) * 28.0).ceil().max(2.0) as usize;
            (0..=n).map(|k| {
                let a = a0 + (a1 - a0) * k as f32 / n as f32;
                Vec2::new(cx + rx * a.cos(), cy + ry * a.sin())
            }).collect()
        } else {
            b.chunks_exact(2).map(|p| Vec2::new(hex(p[0]), hex(p[1]))).collect()
        };
        if pts.len() == 1 {
            segs.push([pts[0], pts[0]]);
        }
        for w in pts.windows(2) {
            segs.push([w[0], w[1]]);
        }
    }
    Some(segs)
}

/// Ink extent in x (units) of a glyph.
fn ink_x(segs: &[[Vec2; 2]]) -> (f32, f32) {
    segs.iter().flatten().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p.x), hi.max(p.x)))
}

/// Narrow glyphs (i, l, punctuation) get at least this advance, ink centred.
const MIN_ADV: f32 = 4.6;

/// Advance of `c` and the left bearing of its ink, in font units.
pub fn glyph_metrics(c: char) -> (f32, f32) {
    match glyph_segments(c) {
        Some(s) => {
            let (lo, hi) = ink_x(&s);
            let adv = hi - lo + TRACKING;
            (adv.max(MIN_ADV), (MIN_ADV - adv).max(0.0) * 0.5)
        }
        None => (SPACE_ADV, 0.0),
    }
}

/// Advance of `c` in font units.
pub fn advance_units(c: char) -> f32 {
    glyph_metrics(c).0
}

/// Width in pixels of the widest line of `text` at `size_px` (the line height).
pub fn text_width(text: &str, size_px: f32) -> f32 {
    text.lines().map(|l| l.chars().map(advance_units).sum::<f32>() * size_px / EM).fold(0.0, f32::max)
}

fn seg_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = if ab.length_squared() < 1e-9 { 0.0 } else { ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0) };
    (p - (a + ab * t)).length()
}

/// Atlas cell of a glyph (its x origin is the ink's left edge) and advance.
struct GlyphInfo {
    /// Atlas cell index.
    cell: u32,
    adv: f32,
    /// Left bearing (units) of narrow glyphs.
    lsb: f32,
}

/// The distance atlas (R8: 1 at the stroke centre line, 0 at `DIST_RANGE` px away).
pub fn build_atlas() -> (Vec<u8>, u32, u32) {
    let (w, h) = (CELL_W * COLS, CELL_H * ROWS);
    let mut px = vec![0u8; (w * h) as usize];
    for (cell, c) in (0u32..).zip(('!'..='~').chain(MORE)) {
        let segs = glyph_segments(c).unwrap_or_default();
        let (x0, _) = ink_x(&segs);
        let (ox, oy) = ((cell % COLS) * CELL_W, (cell / COLS) * CELL_H);
        for j in 0..CELL_H {
            for i in 0..CELL_W {
                // pixel centre -> font units (cell y down; font y up, top = EM)
                let u = Vec2::new((i as f32 + 0.5 - MARGIN) / PX_PER_UNIT + x0, EM - (j as f32 + 0.5 - MARGIN) / PX_PER_UNIT);
                let d = segs.iter().map(|s| seg_dist(u, s[0], s[1])).fold(f32::MAX, f32::min) * PX_PER_UNIT;
                px[((oy + j) * w + ox + i) as usize] = ((1.0 - d / DIST_RANGE).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    (px, w, h)
}

// ------------------------------------------------------------------ GPU side

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HudVertex {
    /// Clip-space position.
    pos: [f32; 2],
    /// Atlas uv (glyphs); unused for rects.
    uv: [f32; 2],
    color: [f32; 4],
    /// x: 0 = solid rect, 1 = glyph; y: stroke half width (units); z: extra softness (units).
    /// Shapes measure in pixels from their middle (`uv`): 2 = box (half size, rounding),
    /// 3 = bow (radius, half width), 4 = stroke (to x, to y, half width).
    params: [f32; 4],
    /// Shapes: box (edge width, 0, softness), bow (middle angle, half angle, softness), stroke (0, 0, softness).
    more: [f32; 4],
}

const HUD_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4];

type Quad<'a> = dyn FnMut(f32, f32, f32, f32, [f32; 2], [f32; 2], [f32; 4], [f32; 4], [f32; 4]) + 'a;

/// Extent (pixels from its place) and shader numbers of a shape that is not text.
fn shape_params(s: &Shape, pt: f32) -> (Vec2, Vec2, [f32; 4], [f32; 2]) {
    match *s {
        Shape::Box { half, round, line } => {
            let h = half * pt;
            (-h, h, [2.0, h.x, h.y, (round * pt).min(h.min_element())], [line * pt * 0.5, 0.0])
        }
        Shape::Arc { radius, width, from, to } => {
            // no thinner than a pixel, or it breaks up
            let (r, w) = (radius * pt, (width * pt * 0.5).max(0.5));
            let e = Vec2::splat(r + w);
            (-e, e, [3.0, r, w, 0.0], [(from + to) * 0.5, (to - from) * 0.5])
        }
        Shape::Line { by, width } => {
            let (b, w) = (by * pt, (width * pt * 0.5).max(0.5));
            (b.min(Vec2::ZERO) - Vec2::splat(w), b.max(Vec2::ZERO) + Vec2::splat(w), [4.0, b.x, b.y, w], [0.0; 2])
        }
        Shape::Text { .. } => (Vec2::ZERO, Vec2::ZERO, [0.0; 4], [0.0; 2]),
    }
}

/// Draws [`HudRect`]s and [`HudText`] on a colour target.
pub struct HudRenderer {
    module: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    pipelines: std::collections::HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    bind_group: wgpu::BindGroup,
    vb: Option<(wgpu::Buffer, u64)>,
    glyphs: Vec<GlyphInfo>,
    atlas_size: (f32, f32),
}

impl HudRenderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        use wgpu::util::DeviceExt;
        let (px, w, h) = build_atlas();
        let tex = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("hud font sdf"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &px,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hud bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hud bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("hud"), source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/hud.wgsl").into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hud"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let glyphs = (0u32..)
            .zip(('!'..='~').chain(MORE))
            .map(|(cell, c)| {
                let (adv, lsb) = glyph_metrics(c);
                GlyphInfo { cell, adv, lsb }
            })
            .collect();
        Self { module, layout, pipelines: Default::default(), bind_group, vb: None, glyphs, atlas_size: (w as f32, h as f32) }
    }

    /// Prepare the font atlas and the window's first pipeline together.
    /// Vertex data still comes exclusively from the current frame.
    pub(crate) fn for_view(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let mut hud = Self::new(device, queue);
        hud.pipeline(device, format);
        hud
    }

    fn pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) -> &wgpu::RenderPipeline {
        self.pipelines.entry(format).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("hud"),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState {
                    module: &self.module,
                    entry_point: Some("vs_hud"),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<HudVertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &HUD_ATTRS })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.module,
                    entry_point: Some("fs_hud"),
                    targets: &[Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        })
    }

    /// Build the triangle list for the rects, then each text's shadow and fill.
    fn build(&self, w: u32, h: u32, srgb_target: bool, rects: &[HudRect], texts: &[HudText], marks: &[Mark]) -> Vec<HudVertex> {
        let (wf, hf) = (w as f32, h as f32);
        // HUD colours are display (sRGB) values; an sRGB target re-encodes, so feed it linear
        let col = |c: [f32; 4]| {
            if srgb_target {
                let l = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
                [l(c[0]), l(c[1]), l(c[2]), c[3]]
            } else {
                c
            }
        };
        let clip = |x: f32, y: f32| [x / wf * 2.0 - 1.0, 1.0 - y / hf * 2.0];
        let mut v = Vec::new();
        let mut quad = |x0: f32, y0: f32, x1: f32, y1: f32, uv0: [f32; 2], uv1: [f32; 2], color: [f32; 4], params: [f32; 4], more: [f32; 4]| {
            let c = [
                (clip(x0, y0), [uv0[0], uv0[1]]),
                (clip(x1, y0), [uv1[0], uv0[1]]),
                (clip(x1, y1), [uv1[0], uv1[1]]),
                (clip(x0, y1), [uv0[0], uv1[1]]),
            ];
            for k in [0, 1, 2, 0, 2, 3] {
                v.push(HudVertex { pos: c[k].0, uv: c[k].1, color, params, more });
            }
        };
        for r in rects {
            let (x0, y0) = (r.pos.x * wf, r.pos.y * hf);
            quad(x0, y0, x0 + r.size.x * wf, y0 + r.size.y * hf, [0.0; 2], [0.0; 2], col(r.rgba), [0.0; 4], [0.0; 4]);
        }
        let (aw, ah) = self.atlas_size;
        let write = |quad: &mut Quad, x: f32, y: f32, size_px: f32, rgba: [f32; 4], shade: f32, text: &str| {
            let u = size_px / EM; // screen px per font unit
            let s = u / PX_PER_UNIT; // screen px per atlas px
            let shadow_off = (size_px * 0.06).max(1.0);
            // weight: bolder when small so thin strokes survive
            let hw = if size_px < 18.0 { 0.95 } else { 0.8 };
            for pass in 0..2 {
                let (off, color, params) = if pass == 0 {
                    (shadow_off, [0.0, 0.0, 0.0, rgba[3] * shade], [1.0, hw + 0.55, 0.9, 0.0])
                } else {
                    (0.0, col(rgba), [1.0, hw, 0.0, 0.0])
                };
                let mut pen_y = y + off;
                for line in text.lines() {
                    let mut pen_x = x + off;
                    for ch in line.chars() {
                        let Some(k) = glyph_index(ch) else {
                            pen_x += SPACE_ADV * u;
                            continue;
                        };
                        let g = &self.glyphs[k];
                        let (cx, cy) = ((g.cell % COLS) * CELL_W, (g.cell / COLS) * CELL_H);
                        let x0 = pen_x + g.lsb * u - MARGIN * s;
                        let y0 = pen_y - MARGIN * s;
                        let uv0 = [cx as f32 / aw, cy as f32 / ah];
                        let uv1 = [(cx + CELL_W) as f32 / aw, (cy + CELL_H) as f32 / ah];
                        quad(x0, y0, x0 + CELL_W as f32 * s, y0 + CELL_H as f32 * s, uv0, uv1, color, params, [0.0; 4]);
                        pen_x += g.adv * u;
                    }
                    pen_y += size_px * 1.2;
                }
            }
        };
        // these were laid out on a screen 900 high
        for t in texts {
            write(&mut quad, t.pos.x * wf, t.pos.y * hf, t.size_px * hf / 900.0, t.rgba, 0.75, &t.text);
        }
        let pt = hf / 1080.0;
        for m in marks {
            let at = m.anchor * Vec2::new(wf, hf) + m.at * pt;
            if let Shape::Text { text, size, align } = &m.shape {
                let size = size * pt;
                let back = match align {
                    Align::Left => 0.0,
                    Align::Centre => 0.5,
                    Align::Right => 1.0,
                };
                // the last letter's gap is no part of its ink
                let w = text_width(text, size) - TRACKING * size / EM;
                write(&mut quad, at.x - w * back, at.y - size * 7.0 / EM, size, m.rgba, m.shade, text);
                continue;
            }
            let (lo, hi, params, more) = shape_params(&m.shape, pt);
            for (soft, rgba) in [(3.5 * pt, [0.0, 0.0, 0.0, m.rgba[3] * m.shade]), (0.0, col(m.rgba))] {
                if rgba[3] <= 0.0 {
                    continue;
                }
                let (lo, hi) = (lo - Vec2::splat(1.5 + soft), hi + Vec2::splat(1.5 + soft));
                quad(at.x + lo.x, at.y + lo.y, at.x + hi.x, at.y + hi.y, lo.into(), hi.into(), rgba, params, [more[0], more[1], soft, 0.0]);
            }
        }
        v
    }

    /// Draw `rects`, `texts`, then `marks` onto `target` (`w` x `h`, loaded, alpha blended).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, format: wgpu::TextureFormat, w: u32, h: u32, rects: &[HudRect], texts: &[HudText], marks: &[Mark]) {
        let verts = self.build(w, h, format.is_srgb(), rects, texts, marks);
        if verts.is_empty() {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(&verts);
        if self.vb.as_ref().is_none_or(|(_, cap)| *cap < bytes.len() as u64) {
            let cap = (bytes.len() as u64).next_power_of_two().max(16384);
            self.vb = Some((device.create_buffer(&wgpu::BufferDescriptor { label: Some("hud vb"), size: cap, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), cap));
        }
        let Some((vb, _)) = &self.vb else { return };
        queue.write_buffer(vb, 0, bytes);
        self.pipeline(device, format);
        let pipe = &self.pipelines[&format];
        let Some((vb, _)) = &self.vb else { return };
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("hud"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
            ..Default::default()
        });
        rp.set_pipeline(pipe);
        rp.set_bind_group(0, &self.bind_group, &[]);
        rp.set_vertex_buffer(0, vb.slice(..bytes.len() as u64));
        rp.draw(0..verts.len() as u32, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_printable_glyph_parses_inside_the_grid() {
        for code in 33u32..=126 {
            let c = char::from_u32(code).unwrap();
            let segs = glyph_segments(c).expect("glyph");
            assert!(!segs.is_empty(), "{c} has no strokes");
            for p in segs.iter().flatten() {
                assert!(p.x > -1.0 && p.x < 11.0 && p.y > -1.0 && p.y < 16.0, "{c} point {p} off grid");
            }
            // ink plus the stroke must fit the atlas cell
            let (lo, hi) = ink_x(&segs);
            assert!((hi - lo) * PX_PER_UNIT + 2.0 * MARGIN <= CELL_W as f32 + 0.01, "{c} too wide");
        }
        assert!(glyph_segments(' ').is_none());
    }

    #[test]
    fn atlas_has_ink_on_stroke_lines() {
        let (px, w, _) = build_atlas();
        // 'I' (cell 'I' - 33): its stem runs at x = 5 units, which is the ink's
        // centre; sample the middle of the cell at the stem
        let cell = 'I' as u32 - 33;
        let (ox, oy) = ((cell % COLS) * CELL_W, (cell / COLS) * CELL_H);
        let segs = glyph_segments('I').unwrap();
        let x0 = ink_x(&segs).0;
        let i = (MARGIN + (5.0 - x0) * PX_PER_UNIT) as u32;
        let j = (MARGIN + (EM - 9.0) * PX_PER_UNIT) as u32;
        assert!(px[((oy + j) * w + ox + i) as usize] > 230);
        assert_eq!(px[(oy * w + ox) as usize], 0);
    }

    #[test]
    fn proportional_widths() {
        assert!(text_width("i", 16.0) < text_width("m", 16.0));
        assert!((text_width("ab\nabcd", 16.0) - text_width("abcd", 16.0)).abs() < 1e-4);
        assert_eq!(text_width("", 16.0), 0.0);
    }
}
