// SPDX-License-Identifier: MPL-2.0
//! Value decoder shared between the optional export study and its GPU verifier.
//! The two variants have identical payload lengths, quantizers and addressing.
use foreplay_core::console_symbolic_math::{ChebyshevKanMaterial as Material, f16_bits_to_f32};

pub const AXES: [[f32; 4]; 8] = [
    [1., 0., 0., 0.],
    [0., 1., 0., 0.],
    [0., 0., 1., 0.],
    [0., 0., 0., 1.],
    [0.5, 0., 0.5, 0.],
    [0., 0.5, 0., 0.5],
    [0.5, 0., 0., 0.5],
    [0., 0.5, 0.5, 0.],
];
pub const LANES: [usize; 9] = [1, 2, 3, 8, 9, 10, 11, 0, 7];
pub const MODES: [&str; 6] = [
    "linear",
    "kan",
    "linear-fixed",
    "kan-fixed",
    "kan-global",
    "linear-global",
];
pub const MAGIC: &[u8; 4] = b"CRS1";
pub const BYTES: usize = 1520;
pub const DETAIL: usize = 624;
pub const FINE: [usize; 5] = [0, 3, 4, 6, 7];
pub const COARSE: [usize; 4] = [1, 2, 5, 8];

pub fn uv(p: usize, width: usize) -> f32 {
    let t = (p as f32 + 0.5) / width as f32;
    if width == 64 {
        0.5 + 0.75 * (t - 0.5)
    } else {
        t
    }
}
pub fn neighbors(x: usize, y: usize, side: usize, width: usize) -> [(usize, f32); 4] {
    let axis = |v: usize| {
        let q = ((v as f32 + 0.5) * (side as f32 / width as f32) - 0.5).clamp(0., side as f32 - 1.);
        let a = q as usize;
        (a, (a + 1).min(side - 1), q.fract())
    };
    let (a, b, u) = axis(x);
    let (c, d, v) = axis(y);
    [
        (a + c * side, (1. - u) * (1. - v)),
        (b + c * side, u * (1. - v)),
        (a + d * side, (1. - u) * v),
        (b + d * side, u * v),
    ]
}
pub fn coefficient(k: usize, i: usize) -> usize {
    let offset = 240 + 40 * LANES[k];
    if i == 0 {
        offset
    } else {
        offset + (i - 1) / 4 * 5 + 1 + (i - 1) % 4
    }
}
pub struct Tile<'a> {
    data: &'a [u8],
    pub width: usize,
    model: Option<Material>,
    scales: [f32; 9],
    base_scales: [f32; 9],
}
impl<'a> Tile<'a> {
    pub fn new(data: &'a [u8]) -> Option<Self> {
        if data.len() != BYTES
            || &data[..4] != MAGIC
            || data[4] > 1
            || !matches!(data[5], 6 | 10)
            || data[6..12] != [16, 8, 9, 1, 0, 0]
        {
            return None;
        }
        let pair = |off| u16::from_le_bytes([data[off], data[off + 1]]);
        let half = |off| f16_bits_to_f32(pair(off));
        let scales = std::array::from_fn(|k| half(606 + 2 * k));
        let mut base_scales = [0.; 9];
        let model = if data[4] == 1 {
            let mut hidden = [[[0.; 5]; 6]; 8];
            for (node, axis) in hidden.iter_mut().zip(AXES) {
                for (edge, c) in node.iter_mut().zip(axis) {
                    edge[1] = c;
                }
            }
            let mut words = Material::from_layers(&hidden, &[[[0.; 5]; 8]; 13])?.packed_words();
            for i in 0..297 {
                let j = coefficient(i / 33, i % 33);
                words[j / 2] |= u32::from(pair(12 + i * 2)) << (j % 2 * 16);
            }
            Some(Material::from_packed_words(&words)?)
        } else {
            base_scales = std::array::from_fn(|k| half(12 + 2 * k));
            None
        };
        if !scales
            .iter()
            .chain(&base_scales)
            .all(|&s| (0.0..=4.).contains(&s))
        {
            return None;
        }
        Some(Self {
            width: 1 << data[5],
            data,
            model,
            scales,
            base_scales,
        })
    }
    pub fn base(&self, x: usize, y: usize) -> [f32; 9] {
        if let Some(model) = &self.model {
            let v = model.sample(uv(x, self.width), uv(y, self.width), 0., 0.);
            return LANES.map(|k| v.0[k].x);
        }
        let mut p = [0.; 9];
        for (i, w) in neighbors(x, y, 8, self.width) {
            for (k, v) in p.iter_mut().enumerate() {
                *v += w * (self.data[30 + i * 9 + k] as i32 - 128) as f32 * self.base_scales[k];
            }
        }
        p
    }
    pub fn sample(&self, x: usize, y: usize) -> [f32; 9] {
        let mut p = self.base(x, y);
        let mut d = [0.; 9];
        for (i, w) in neighbors(x, y, 16, self.width) {
            let off = DETAIL + 3 * i;
            d[0] += w * (self.data[off] as f32 - 128.);
            for (j, &k) in FINE[1..].iter().enumerate() {
                d[k] += w * (f32::from((self.data[off + 1 + j / 2] >> (4 * (j % 2))) & 15) - 8.);
            }
        }
        for (i, w) in neighbors(x, y, 8, self.width) {
            for (j, k) in COARSE.into_iter().enumerate() {
                d[k] += w
                    * (f32::from((self.data[DETAIL + 768 + 2 * i + j / 2] >> (4 * (j % 2))) & 15)
                        - 8.);
            }
        }
        for (v, s) in d.iter_mut().zip(self.scales) {
            *v *= s;
        }
        // Green carries the achromatic residual. Red/blue store differences.
        p[0] += d[0] + d[1];
        p[1] += d[0];
        p[2] += d[0] + d[2];
        for k in 3..9 {
            p[k] += d[k];
        }
        p
    }
}
