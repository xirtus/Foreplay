// SPDX-License-Identifier: MPL-2.0
//! Every stone with the year it was laid and the year it was taken away. The card looks at both, so
//! a slider over five thousand years moves nothing but one number.

use bevy_math::{Quat, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_sand::dunes::render::{Desert, Pass};

/// Years are kept in eighths from 4000 BC on.
const ZERO: f32 = -4000.0;

/// What a stone is of, and how it is worked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// Rough blocks of yellow local limestone.
    Core = 0,
    /// Smooth white limestone from Tura.
    Casing = 1,
    /// Red granite from Aswan.
    Granite = 2,
    /// The flat top of a pyramid while it grows, or once its tip is gone.
    Floor = 3,
    /// Dressed grey-yellow stone of tombs and temples.
    Wall = 4,
}

/// One block as the card reads it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct Stone {
    pub at: [f32; 3],
    /// Half its size along the wall, up, and out of the wall, half floats; then how far its outer face
    /// leans back for each metre up.
    pub half: [u16; 4],
    pub turn: [i8; 4],
    years: [u16; 2],
    /// Kind, flags (1: the near end leans like the face, 2: the far end does, 4: many blocks drawn as one),
    /// and a number of its own.
    pub look: [u8; 4],
}

fn half(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let (e, m) = (((b >> 23) & 0xff) as i32 - 112, (b >> 13) & 0x3ff);
    if e <= 0 {
        0
    } else if e > 30 {
        sign | 0x7bff
    } else {
        sign | (((e as u32) << 10) | m) as u16
    }
}

fn whole(h: u16) -> f32 {
    if h & 0x7c00 == 0 { 0.0 } else { f32::from_bits(((u32::from(h) & 0x8000) << 16) | (((u32::from(h) & 0x7fff) << 13) + (112 << 23))) }
}

impl Stone {
    #[allow(clippy::too_many_arguments)]
    pub fn new(at: Vec3, half_size: Vec3, lean: f32, turn: Quat, years: [f32; 2], kind: Kind, flags: u8, seed: u16) -> Self {
        let s = seed.to_le_bytes();
        Self {
            at: at.to_array(),
            half: [half(half_size.x), half(half_size.y), half(half_size.z), half(lean)],
            turn: turn.to_array().map(|v| (v * 127.0).round() as i8),
            years: years.map(|y| ((y - ZERO) * 8.0).round().clamp(0.0, 65535.0) as u16),
            look: [kind as u8, flags, s[0], s[1]],
        }
    }
    pub fn size(&self) -> Vec3 {
        Vec3::new(whole(self.half[0]), whole(self.half[1]), whole(self.half[2]))
    }
    pub fn years(&self) -> [f32; 2] {
        self.years.map(|y| f32::from(y) / 8.0 + ZERO)
    }
    pub fn top(&self) -> f32 {
        self.at[1] + whole(self.half[1])
    }
}

/// Stones that lie together: drawn one by one from nearby, as a few long ones from afar.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct Clump {
    pub middle: [f32; 3],
    pub radius: f32,
    /// The way its wall looks; nothing for a clump that is seen from all round.
    pub faces: [f32; 3],
    /// First and last year in which any of it stands.
    pub years: [f32; 2],
    /// First stone and how many, near and far.
    pub near: [u32; 2],
    pub far: [u32; 2],
}

/// All of the masonry.
#[derive(Clone, Debug, Default)]
pub struct Masonry {
    pub stones: Vec<Stone>,
    pub clumps: Vec<Clump>,
}

impl Masonry {
    /// Adds a clump; its middle and years follow from its stones.
    pub fn add(&mut self, near: &[Stone], far: &[Stone], faces: Vec3) {
        if near.is_empty() && far.is_empty() {
            return;
        }
        let (mut lo, mut hi, mut years) = (Vec3::MAX, Vec3::MIN, [f32::MAX, f32::MIN]);
        for s in if near.is_empty() { far } else { near } {
            let (at, r) = (Vec3::from(s.at), s.size().length());
            (lo, hi) = (lo.min(at - r), hi.max(at + r));
            let y = s.years();
            years = [years[0].min(y[0]), years[1].max(y[1])];
        }
        let mut put = |a: &[Stone]| {
            let from = self.stones.len() as u32;
            self.stones.extend_from_slice(a);
            [from, a.len() as u32]
        };
        let (near, far) = (put(near), put(far));
        self.clumps.push(Clump { middle: ((lo + hi) * 0.5).to_array(), radius: (hi - lo).length() * 0.5, faces: faces.to_array(), years, near, far });
    }
}

/// How finely stones are drawn: only the three sides that can be seen, or the whole body with its
/// corners worn round.
const PLAIN: u32 = 18;
const WORN: u32 = 6 * 6 * 5 * 5;

/// The stones on the card.
#[derive(Debug)]
pub struct Quarry {
    buffer: wgpu::Buffer,
    clumps: Vec<Clump>,
    pipes: [wgpu::RenderPipeline; 4],
    /// What to draw this time: vertices for each, first stone, how many; whether it can throw a shadow nearby.
    list: Vec<([u32; 3], bool)>,
}

impl Quarry {
    pub fn new(device: &wgpu::Device, desert: &Desert, all: &Masonry) -> Self {
        use wgpu::util::DeviceExt;
        let v = wgpu::VertexBufferLayout {
            array_stride: size_of::<Stone>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float16x4, 2 => Snorm8x4, 3 => Unorm16x2, 4 => Uint8x4],
        };
        let src = include_str!("stones.wgsl");
        let pipe = |vs, fs, pass| desert.pipeline(device, src, vs, fs, std::slice::from_ref(&v), pass);
        Self {
            buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("stones"), contents: bytemuck::cast_slice(&all.stones), usage: wgpu::BufferUsages::VERTEX }),
            clumps: all.clumps.clone(),
            pipes: [pipe("vs_plain", Some("fs_stone"), Pass::Scene), pipe("vs_worn", Some("fs_stone"), Pass::Scene), pipe("vs_sun", None, Pass::Sun), pipe("vs_dome", None, Pass::Dome)],
            list: Vec::new(),
        }
    }

    /// Chooses what is drawn from `eye`; `pixel` is the size of one at one metre. `planes` bound what
    /// the eye sees; shadows are kept within `reach` of `middle`.
    pub fn choose(&mut self, eye: Vec3, planes: &[[f32; 4]], pixel: f32, year: f32, middle: Vec3, reach: f32) {
        self.list.clear();
        // a pyramid is drawn finely or coarsely as a whole, or the border would show on its face
        let whole = |c: &Clump| {
            let [x, _, z] = c.middle;
            crate::valley::TOMBS[..3].iter().find(|t| c.faces != [0.0; 3] && (x - t.0[0]).abs().max((z - t.0[2]).abs()) < t.1 + 3.0).map(|t| (Vec3::from(t.0).distance(eye) - t.1).max(0.5))
        };
        for c in &self.clumps {
            if year < c.years[0] || year >= c.years[1] {
                continue;
            }
            let at = Vec3::from(c.middle);
            let to = eye - at;
            let far = (to.length() - c.radius).max(0.5);
            let seen = planes.iter().all(|p| at.dot(Vec3::new(p[0], p[1], p[2])) + p[3] > -c.radius);
            let front = c.faces == [0.0; 3] || to.normalize_or_zero().dot(Vec3::from(c.faces)) > -0.75 - c.radius / far;
            let shades = (at - middle).length() < c.radius + reach;
            if !(shades || seen && front) {
                continue;
            }
            // one stone is about 1.2 m
            let px = 1.2 / (far * pixel);
            let afar = whole(c).map_or(px, |d| 1.2 / (d * pixel));
            let ([from, n], each) = if c.far[1] > 0 && afar < 2.0 { (c.far, PLAIN) } else if px > 34.0 { (c.near, WORN) } else { (c.near, PLAIN) };
            if seen && front {
                self.list.push(([each, from, n], shades));
            } else {
                self.list.push(([0, from, n], true));
            }
        }
    }

    pub fn count(&self) -> [u32; 2] {
        self.list.iter().fold([0, 0], |a, ([v, _, n], _)| [a[0] + n, a[1] + n * v / 3])
    }

    pub fn scene(&self, p: &mut wgpu::RenderPass<'_>) {
        p.set_vertex_buffer(0, self.buffer.slice(..));
        for (k, each) in [(0, PLAIN), (1, WORN)] {
            p.set_pipeline(&self.pipes[k]);
            for ([v, from, n], _) in &self.list {
                if *v == each {
                    p.draw(0..each, *from..from + n);
                }
            }
        }
    }

    pub fn shadow(&self, p: &mut wgpu::RenderPass<'_>, dome: bool) {
        p.set_vertex_buffer(0, self.buffer.slice(..));
        p.set_pipeline(&self.pipes[if dome { 3 } else { 2 }]);
        for ([_, from, n], near) in &self.list {
            if *near {
                p.draw(0..36, *from..from + n);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stone_keeps_its_measures() {
        let s = Stone::new(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.6, 0.35, 1.2), 0.7857, Quat::from_rotation_y(1.0), [-2571.5, 1340.25], Kind::Casing, 1, 777);
        assert_eq!(size_of::<Stone>(), 32);
        assert!((s.size() - Vec3::new(0.6, 0.35, 1.2)).length() < 2e-3 && s.years() == [-2571.5, 1340.25]);
        assert!((s.top() - 2.35).abs() < 1e-3);
    }

    #[test]
    fn half_clamps_overflow_without_sign_corruption() {
        assert_eq!(half(1e5), 0x7bff);
        assert_eq!(half(-1e5), 0xfbff);
        assert_eq!(half(2e5), 0x7bff);
        assert_eq!(half(-2e5), 0xfbff);
        assert_eq!(half(f32::INFINITY), 0x7bff);
        assert_eq!(half(65504.0), 0x7bff);
        assert_eq!(whole(half(1e5)), 65504.0);
        assert_eq!(half(0.0), 0);
    }
}
