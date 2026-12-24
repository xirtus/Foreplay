// SPDX-License-Identifier: MPL-2.0
//! What the valley starts from, in two files: what is drawn, and the sand with what it lies on.

use crate::stones::{Clump, Masonry, Stone};
use crate::{FIELD, WIDE};
use bevy_math::Vec3;
use bytemuck::{AnyBitPattern, NoUninit, Pod, Zeroable};
use foreplay_sand::dunes::ripples::Ripples;

/// A corner of the statue: place (1/400 m from its middle), kind of stone, normal.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct Mark {
    at: [i16; 3],
    kind: i16,
    normal: [i8; 4],
}

impl Mark {
    pub fn new(at: Vec3, normal: Vec3, kind: f32) -> Self {
        Self { at: (at * 400.0).round().to_array().map(|v| v as i16), kind: kind.round() as i16, normal: (normal * 127.0).extend(0.0).to_array().map(|v| v as i8) }
    }
    pub fn place(&self) -> Vec3 {
        Vec3::from(self.at.map(f32::from)) / 400.0
    }
    pub fn way(&self) -> Vec3 {
        Vec3::new(self.normal[0].into(), self.normal[1].into(), self.normal[2].into()) / 127.0
    }
    pub fn what(&self) -> f32 {
        self.kind.into()
    }
}

/// How the sand lay in one year: metres of it on every cell.
#[derive(Clone, Debug, Default)]
pub struct Age {
    pub year: f32,
    pub sand: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Pack {
    /// Height and metres from the middle of the arm of the Nile.
    pub wide: Vec<[f32; 2]>,
    pub ripples: Ripples,
    pub stones: Masonry,
    /// The Sphinx when new and as it is today.
    pub statues: [(Vec<Mark>, Vec<u32>); 2],
}

#[derive(Clone, Debug)]
pub struct Ages {
    /// Bare ground of the field, and what stands on it.
    pub land: Vec<f32>,
    pub tops: Vec<f32>,
    pub sands: Vec<Age>,
}

fn put(o: &mut Vec<u8>, a: &[impl NoUninit]) {
    let b: &[u8] = bytemuck::cast_slice(a);
    o.extend((b.len() as u32).to_le_bytes());
    o.extend(b);
}

/// Numbers in steps of `step`, each as the difference to the one before it: neighbours are much alike,
/// so the file packs well.
fn squeeze(o: &mut Vec<u8>, a: impl Iterator<Item = f32>, step: f32) {
    o.extend(step.to_le_bytes());
    let mut last = 0i16;
    let d: Vec<i16> = a
        .map(|v| {
            let q = (v / step).round().clamp(-32000.0, 32000.0) as i16;
            q.wrapping_sub(std::mem::replace(&mut last, q))
        })
        .collect();
    // low bytes and high bytes apart
    let two: Vec<u8> = d.iter().map(|v| v.to_le_bytes()[0]).chain(d.iter().map(|v| v.to_le_bytes()[1])).collect();
    put(o, &two);
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn four(&mut self) -> Option<[u8; 4]> {
        let (a, b) = self.0.split_first_chunk::<4>()?;
        self.0 = b;
        Some(*a)
    }
    fn number(&mut self) -> Option<f32> {
        self.four().map(f32::from_le_bytes)
    }
    fn list<T: AnyBitPattern>(&mut self) -> Option<Vec<T>> {
        let n = u32::from_le_bytes(self.four()?) as usize;
        let (a, b) = self.0.split_at_checked(n)?;
        self.0 = b;
        a.len().is_multiple_of(size_of::<T>()).then(|| a.chunks_exact(size_of::<T>()).map(bytemuck::pod_read_unaligned).collect())
    }
    fn spread(&mut self) -> Option<Vec<f32>> {
        let step = self.number()?;
        let two: Vec<u8> = self.list()?;
        let (lo, hi) = two.split_at(two.len() / 2);
        let mut last = 0i16;
        Some(
            lo.iter()
                .zip(hi)
                .map(|(a, b)| {
                    last = last.wrapping_add(i16::from_le_bytes([*a, *b]));
                    f32::from(last) * step
                })
                .collect(),
        )
    }
}

impl Pack {
    pub fn bytes(&self) -> Vec<u8> {
        let mut o = Vec::new();
        for k in 0..2 {
            squeeze(&mut o, self.wide.iter().map(|w| w[k]), [0.02, 0.5][k]);
        }
        o.extend(self.ripples.size.to_le_bytes());
        squeeze(&mut o, self.ripples.height.iter().copied(), 5e-7);
        // the bytes of all stones side by side: the first of each, then the second, and so on
        let raw: &[u8] = bytemuck::cast_slice(&self.stones.stones);
        let each = size_of::<Stone>();
        put(&mut o, &(0..each).flat_map(|k| raw.iter().skip(k).step_by(each).copied()).collect::<Vec<u8>>());
        put(&mut o, &self.stones.clumps);
        for (v, i) in &self.statues {
            put(&mut o, v);
            put(&mut o, i);
        }
        o
    }

    /// `None` if the file is not whole.
    pub fn read(file: &[u8]) -> Option<Self> {
        let mut r = Reader(file);
        let (h, d) = (r.spread()?, r.spread()?);
        let wide: Vec<[f32; 2]> = h.into_iter().zip(d).map(|(a, b)| [a, b]).collect();
        let size = r.number()?;
        let height = r.spread()?;
        let n = height.len().isqrt();
        let apart: Vec<u8> = r.list()?;
        let each = size_of::<Stone>();
        let many = apart.len() / each;
        let mut raw = vec![0u8; many * each];
        for (k, a) in apart.chunks_exact(many.max(1)).enumerate() {
            for (to, v) in raw.iter_mut().skip(k).step_by(each).zip(a) {
                *to = *v;
            }
        }
        let stones = Masonry { stones: raw.chunks_exact(each).map(bytemuck::pod_read_unaligned).collect(), clumps: r.list::<Clump>()? };
        let mut statue = || Some((r.list::<Mark>()?, r.list::<u32>()?));
        let statues = [statue()?, statue()?];
        let whole = wide.len() == WIDE.0 * WIDE.0 && n * n == height.len() && apart.len() == many * each;
        let last = stones.stones.len() as u32;
        let fits = stones.clumps.iter().flat_map(|c| [c.near, c.far]).all(|[a, b]| a.checked_add(b).is_some_and(|e| e <= last)) && statues.iter().all(|(v, i)| i.iter().all(|&i| (i as usize) < v.len()));
        (whole && fits).then_some(Self { wide, ripples: Ripples { n, size, height }, stones, statues })
    }
}

impl Ages {
    pub fn bytes(&self) -> Vec<u8> {
        let mut o = Vec::new();
        squeeze(&mut o, self.land.iter().copied(), 0.01);
        squeeze(&mut o, self.tops.iter().copied(), 0.01);
        put(&mut o, &[self.sands.len() as u32]);
        for a in &self.sands {
            o.extend(a.year.to_le_bytes());
            squeeze(&mut o, a.sand.iter().copied(), 0.01);
        }
        o
    }

    /// `None` if the file is not whole.
    pub fn read(file: &[u8]) -> Option<Self> {
        let mut r = Reader(file);
        let (land, tops) = (r.spread()?, r.spread()?);
        let ages = *r.list::<u32>()?.first()?;
        let sands = (0..ages).map(|_| Some(Age { year: r.number()?, sand: r.spread()? })).collect::<Option<Vec<_>>>()?;
        let all = FIELD.0 * FIELD.0;
        let whole = land.len() == all && tops.len() == all && !sands.is_empty() && sands.iter().all(|a| a.sand.len() == all);
        whole.then_some(Self { land, tops, sands })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_written_reads_back() {
        let all = FIELD.0 * FIELD.0;
        let a = Ages { land: (0..all).map(|i| (i % 77) as f32 * 0.1 - 3.0).collect(), tops: vec![0.0; all], sands: vec![Age { year: 5.0, sand: vec![1.5; all] }] };
        let b = a.bytes();
        let c = Ages::read(&b).unwrap();
        assert!(a.land.iter().zip(&c.land).all(|(p, q)| (p - q).abs() < 0.006) && c.sands[0].year == 5.0 && (c.sands[0].sand[9] - 1.5).abs() < 0.006);
        assert!(Ages::read(&b[..b.len() - 3]).is_none());
    }
}
