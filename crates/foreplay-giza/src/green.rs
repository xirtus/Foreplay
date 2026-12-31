// SPDX-License-Identifier: MPL-2.0
//! Date palms on the silt and boats on the river. Where the ground lies in a year is known to the
//! card, so they stand on it in every year, and are gone where the water has taken it.

use crate::WIDE;
use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use foreplay_sand::dunes::render::{Desert, Pass};

/// A corner: place in metres (a palm is 1 high up to its crown, whose fronds are in metres), what it
/// belongs to, and how it lies on it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Corner {
    at: [f32; 3],
    /// 0 trunk, 1 frond, 2 hull, 3 sail, 4 mast.
    kind: f32,
    normal: [f32; 3],
    uv: [f32; 2],
}

/// Where one stands, what turn and height, and a number of its own.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct One {
    at: [f32; 2],
    turn: f32,
    tall: f32,
    seed: f32,
}

#[derive(Default)]
struct Mesh {
    v: Vec<Corner>,
    i: Vec<u32>,
}

impl Mesh {
    /// A sheet of `n` by `m` cells.
    fn sheet(&mut self, n: usize, m: usize, kind: f32, f: impl Fn(f32, f32) -> Vec3) {
        let base = self.v.len() as u32;
        for j in 0..=m {
            for i in 0..=n {
                let (u, v) = (i as f32 / n as f32, j as f32 / m as f32);
                let e = 1e-2;
                let (a, b) = (f(u + e, v) - f(u - e, v), f(u, v + e) - f(u, v - e));
                self.v.push(Corner { at: f(u, v).to_array(), kind, normal: a.cross(b).normalize_or(Vec3::Y).to_array(), uv: [u, v] });
            }
        }
        for j in 0..m as u32 {
            for i in 0..n as u32 {
                let a = base + j * (n as u32 + 1) + i;
                let c = a + n as u32 + 1;
                self.i.extend([a, a + 1, c, c, a + 1, c + 1]);
            }
        }
    }
}

fn dice(a: u32, b: u32) -> f32 {
    let mut h = a.wrapping_mul(0x9e37_79b1) ^ b.wrapping_mul(0x85eb_ca77);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    ((h ^ (h >> 15)) & 0xffff) as f32 / 65535.0
}

fn palm(fronds: u32, along: usize, round: usize) -> Mesh {
    use std::f32::consts::TAU;
    let mut m = Mesh::default();
    // the trunk leans a little and swells at its foot and under the crown
    m.sheet(round, if round > 4 { 8 } else { 2 }, 0.0, |u, v| {
        let r = 0.17 + 0.10 * (-v * 14.0).exp() + 0.07 * (-(1.0 - v) * 16.0).exp();
        let a = -u * TAU;
        Vec3::new(a.cos() * r + 0.6 * v * v, v, a.sin() * r)
    });
    for k in 0..fronds {
        let t = (k as f32 + 0.5) / fronds as f32;
        // young ones stand up in the middle, old ones hang
        let up = 1.35 - 2.0 * t.powf(0.9);
        let a = k as f32 * 2.399 + dice(k, 1) * 0.4;
        let long = (3.7 + 0.7 * dice(k, 2)) * (0.75 + 0.35 * (t * 3.1).sin());
        let bend = 0.95 + 0.5 * dice(k, 3);
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        let side = Vec3::new(-a.sin(), 0.0, a.cos());
        let few = 1.0 + 0.5 * f32::from(fronds < 20);
        m.sheet(along, 2, 1.0, |u, v| {
            let s = u * long;
            let q = up - bend * u * u;
            let rib = Vec3::Y + Vec3::X * 0.6 + out * (s * ((up + q) * 0.5).cos()) + Vec3::Y * (s * ((up + q) * 0.5).sin() - 1.0);
            let w = (v * 2.0 - 1.0) * 0.52 * few * ((u * 1.02 + 0.10).min(1.0) * std::f32::consts::PI).sin().max(0.0).powf(0.55);
            // the two halves fold up from the rib
            rib + Vec3::Y * 1.0 + side * w + Vec3::Y * (w.abs() * 0.45 - 0.25 * w.abs() * u)
        });
    }
    m
}

fn boat() -> Mesh {
    let mut m = Mesh::default();
    // the hull: ends that curve up out of the water, as painted in the tombs
    m.sheet(16, 6, 2.0, |u, v| {
        let x = u * 2.0 - 1.0;
        let a = v * std::f32::consts::PI;
        let wide = 1.7 * (1.0 - x.abs().powf(2.4)).max(0.0) + 0.05;
        let keel = -0.75 * (1.0 - x * x) + 2.1 * x.abs().powf(3.2);
        let rim = 0.75 + 1.6 * x.abs().powf(3.0);
        Vec3::new(x * 8.0, rim + (keel - rim) * a.sin(), a.cos() * wide)
    });
    m.sheet(10, 2, 2.0, |u, v| {
        let x = (u * 2.0 - 1.0) * 0.82;
        Vec3::new(x * 8.0, 0.35 + 1.1 * x.abs().powf(3.0), (0.5 - v) * 3.2 * (1.0 - x.abs().powf(2.4)))
    });
    m.sheet(6, 1, 4.0, |u, v| {
        let a = -u * std::f32::consts::TAU;
        Vec3::new(1.2 + a.cos() * 0.09, 0.2 + v * 9.8, a.sin() * 0.09)
    });
    // a square sail, full of the north wind
    m.sheet(8, 10, 3.0, |u, v| {
        let (x, y) = (u * 2.0 - 1.0, v);
        Vec3::new(1.4 + 1.3 * (1.0 - x * x) * (y * 2.9).sin().max(0.0), 2.4 + 7.2 * y, x * (3.5 - 0.5 * y))
    });
    m
}

/// Palms and boats on the card.
#[derive(Debug)]
pub struct Green {
    meshes: [(wgpu::Buffer, wgpu::Buffer, u32); 3],
    pipes: [wgpu::RenderPipeline; 3],
    ones: wgpu::Buffer,
    palms: Vec<One>,
    /// Middle of the arm of the Nile, row by row of the wide land.
    arm: Vec<[f32; 2]>,
    /// First and how many: near palms, far palms, boats.
    parts: [[u32; 2]; 3],
    near: Vec<One>,
    far: Vec<One>,
    all: Vec<One>,
}

const BOATS: usize = 14;

impl Green {
    pub fn new(device: &wgpu::Device, desert: &Desert, wide: &[[f32; 2]]) -> Self {
        use wgpu::util::DeviceExt;
        let (n, cell) = WIDE;
        let half = n as f32 * cell * 0.5;
        let arm: Vec<[f32; 2]> = (0..n)
            .map(|j| {
                let row = &wide[j * n..(j + 1) * n];
                let i = (1..n).rev().find(|&i| row[i - 1][1] < 0.0 && row[i][1] >= 0.0).unwrap_or(n / 2);
                [(i as f32 - 0.5 + row[i - 1][1] / (row[i - 1][1] - row[i][1]).min(-1e-3)) * cell - half + cell * 0.5, (j as f32 + 0.5) * cell - half]
            })
            .collect();
        let mut palms = Vec::new();
        // groves: along the arm, at the edge of the desert, on the banks of canals
        for g in 0..620u32 {
            let r = |k: u32| dice(g, k);
            let z = -3600.0 + 7600.0 * r(0);
            let j = (((z + half) / cell) as usize).min(n - 1);
            let bank = arm[j][0];
            let x = match g % 5 {
                0 | 1 => bank - 125.0 - 90.0 * r(1) * r(1),
                2 | 3 => bank + 125.0 + 130.0 * r(1) * r(1),
                _ => bank + 200.0 + 3000.0 * r(1) * r(1),
            };
            let many = 3 + (r(2) * r(2) * 20.0) as u32;
            for k in 0..many {
                let q = |i: u32| dice(g * 64 + k, 40 + i);
                let (a, d) = (q(0) * std::f32::consts::TAU, 34.0 * q(1).sqrt());
                palms.push(One { at: [x + a.cos() * d * 0.6, z + a.sin() * d * 1.7], turn: q(2) * std::f32::consts::TAU, tall: 6.5 + 8.0 * q(3), seed: q(4) });
            }
        }
        let v = [
            wgpu::VertexBufferLayout { array_stride: size_of::<Corner>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x3, 2 => Float32x2] },
            wgpu::VertexBufferLayout { array_stride: size_of::<One>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![3 => Float32x2, 4 => Float32x3] },
        ];
        let src = include_str!("green.wgsl");
        let buffer = |bytes: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("green"), contents: bytes, usage });
        let mesh = |m: Mesh| (buffer(bytemuck::cast_slice(&m.v), wgpu::BufferUsages::VERTEX), buffer(bytemuck::cast_slice(&m.i), wgpu::BufferUsages::INDEX), m.i.len() as u32);
        let cap = palms.len() + BOATS;
        Self {
            meshes: [mesh(palm(38, 7, 7)), mesh(palm(13, 3, 3)), mesh(boat())],
            pipes: [desert.pipeline(device, src, "vs_green", Some("fs_green"), &v, Pass::Scene), desert.pipeline(device, src, "vs_sun", Some("fs_cut"), &v, Pass::Sun), desert.pipeline(device, src, "vs_dome", Some("fs_cut"), &v, Pass::Dome)],
            ones: device.create_buffer(&wgpu::BufferDescriptor { label: Some("groves"), size: (cap * size_of::<One>()) as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
            palms,
            arm,
            parts: [[0; 2]; 3],
            near: Vec::with_capacity(64),
            far: Vec::with_capacity(cap),
            all: Vec::with_capacity(cap),
        }
    }

    /// Chooses what is drawn from `eye`: whole palms nearby, lighter ones farther off.
    pub fn choose(&mut self, queue: &wgpu::Queue, eye: Vec3, planes: &[[f32; 4]], time: f32, sails: bool) {
        const NEAR_SQ: f32 = 260.0 * 260.0;
        self.near.clear();
        self.far.clear();
        for p in &self.palms {
            let at = Vec3::new(p.at[0], -35.0, p.at[1]);
            if planes.iter().all(|pl| at.dot(Vec3::new(pl[0], pl[1], pl[2])) + pl[3] > -40.0) {
                if (at - eye).length_squared() < NEAR_SQ {
                    self.near.push(*p);
                } else {
                    self.far.push(*p);
                }
            }
        }
        self.all.clear();
        self.parts[0] = [0, self.near.len() as u32];
        self.all.extend_from_slice(&self.near);
        let far_from = self.all.len() as u32;
        self.parts[1] = [far_from, self.far.len() as u32];
        self.all.extend_from_slice(&self.far);
        let boat_from = self.all.len() as u32;
        if sails {
            let (n, cell) = WIDE;
            let half = n as f32 * cell * 0.5;
            for k in 0..BOATS as u32 {
                let r = |i: u32| dice(k, 200 + i);
                // up the river before the wind, down it with the stream
                let way = if k % 2 == 0 { 1.0 } else { -1.0 };
                let z = (r(0) * 6000.0 + way * time * (1.2 + r(1))).rem_euclid(6000.0) - 2600.0;
                let f = (z + half) / cell - 0.5;
                let j = (f as usize).min(n - 2);
                let (a, b) = (self.arm[j], self.arm[j + 1]);
                let x = a[0] + (b[0] - a[0]) * (f - j as f32) + way * 32.0 + 20.0 * (r(2) - 0.5);
                self.all.push(One { at: [x, z], turn: ((b[1] - a[1]) * way).atan2((b[0] - a[0]) * way) + 0.05 * (r(3) - 0.5), tall: 0.9 + 0.35 * r(4), seed: -1.0 - r(5) });
            }
        }
        self.parts[2] = [boat_from, self.all.len() as u32 - boat_from];
        if !self.all.is_empty() {
            queue.write_buffer(&self.ones, 0, bytemuck::cast_slice(&self.all));
        }
    }

    pub fn draw(&self, p: &mut wgpu::RenderPass<'_>, pipe: usize) {
        p.set_pipeline(&self.pipes[pipe]);
        p.set_vertex_buffer(1, self.ones.slice(..));
        for ((v, i, n), [from, many]) in self.meshes.iter().zip(self.parts) {
            if many > 0 {
                p.set_vertex_buffer(0, v.slice(..));
                p.set_index_buffer(i.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..*n, 0, from..from + many);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_palm_is_light_enough_for_a_grove() {
        let (near, far) = (palm(38, 7, 7), palm(13, 3, 3));
        assert!(near.i.len() / 3 < 1300 && far.i.len() / 3 < 180, "{} {}", near.i.len() / 3, far.i.len() / 3);
        assert!(near.v.iter().chain(&boat().v).all(|c| c.at.iter().chain(&c.normal).all(|v| v.is_finite())));
    }
}
