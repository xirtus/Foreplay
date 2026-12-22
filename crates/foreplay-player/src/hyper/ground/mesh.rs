// SPDX-License-Identifier: MPL-2.0
//! The mounted FPUE5MSH format is shared by contact geometry and rendering.
//! Mirrors the published vertex and section stream in scripts/ue_surface_nodes.py.
use std::ops::Range;

fn word(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(data[at..at + 4].try_into().unwrap())
}

#[derive(Debug)]
pub struct Section {
    slot: usize,
    pub material: u32,
    pub range: Range<u32>,
}
impl Section {
    pub fn resolve(&self, overrides: &[u32]) -> u32 {
        overrides
            .get(self.slot)
            .copied()
            .filter(|&i| i != 0)
            .unwrap_or(self.material)
    }
}
#[derive(Debug)]
pub struct Source<'a> {
    pub sections: Vec<Section>,
    pub vertices: &'a [u8],
    pub indices: &'a [u8],
}
pub fn decode(data: &[u8]) -> Result<Source<'_>, String> {
    if data.len() < 20 || &data[..8] != b"FPUE5MSH" {
        return Err("mesh magic".into());
    }
    let (v, i, s) = (word(data, 8), word(data, 12), word(data, 16));
    if !(1..=10_000_000).contains(&v) || !(3..=30_000_000).contains(&i) || !(1..=65536).contains(&s)
    {
        return Err("mesh counts".into());
    }
    let start = (20 + 12 * s) as usize;
    let end = start + 32 * v as usize;
    if data.len() != end + 4 * i as usize {
        return Err("mesh length".into());
    }
    let mut sections = Vec::with_capacity(s as usize);
    let mut offset = 0;
    for chunk in data[20..start].chunks_exact(12) {
        let n = word(chunk, 8);
        if n == 0 || n % 3 != 0 || n > i - offset {
            return Err("section indices".into());
        }
        sections.push(Section {
            slot: word(chunk, 0) as usize,
            material: word(chunk, 4),
            range: offset..offset + n,
        });
        offset += n;
    }
    let vertices = &data[start..end];
    let indices = &data[end..];
    if offset != i
        || indices.chunks_exact(4).any(|p| word(p, 0) >= v)
        || vertices
            .chunks_exact(4)
            .any(|p| !f32::from_bits(word(p, 0)).is_finite())
    {
        return Err("invalid vertex or index".into());
    }
    Ok(Source {
        sections,
        vertices,
        indices,
    })
}

impl Source<'_> {
    pub fn faces(&self) -> impl Iterator<Item = [bevy_math::Vec3; 3]> + '_ {
        self.indices.chunks_exact(12).map(|face| {
            std::array::from_fn(|i| {
                let v = 32 * word(face, i * 4) as usize;
                bevy_math::Vec3::from_array(std::array::from_fn(|j| {
                    f32::from_bits(word(self.vertices, v + j * 4))
                }))
            })
        })
    }
}
