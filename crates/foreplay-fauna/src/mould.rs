//! Flesh that is asked about many times: which cones are near a place is
//! known beforehand. For the big bare-skinned animals, whose bodies are grown
//! from flesh and a head of their own.

use crate::flesh::field;
use crate::plan::Flesh;
use bevy_math::{Vec3, vec3};

#[derive(Debug)]
pub(crate) struct Mould {
    low: Vec3,
    block: f32,
    size: [usize; 3],
    near: Vec<Vec<Flesh>>,
}

impl Mould {
    pub(crate) fn new(flesh: &[Flesh], block: f32) -> Self {
        let (mut low, mut high) = (Vec3::MAX, Vec3::MIN);
        for f in flesh {
            let r = Vec3::splat(f.ra.max(f.rb) * f.wide.max(1.0) + 2.0 * block);
            low = low.min(f.a.min(f.b) - r);
            high = high.max(f.a.max(f.b) + r);
        }
        let size = ((high - low) / block)
            .to_array()
            .map(|n| n.ceil() as usize + 1);
        let near = crate::flesh::each(size[0] * size[1] * size[2], |i| {
            let at = vec3(
                (i % size[0]) as f32,
                (i / size[0] % size[1]) as f32,
                (i / size[0] / size[1]) as f32,
            );
            let middle = low + (at + 0.5) * block;
            let least = flesh
                .iter()
                .map(|f| f.distance(middle))
                .fold(f32::MAX, f32::min);
            // Half across a block, twice, and as far as two things blend.
            flesh
                .iter()
                .filter(|f| f.distance(middle) < least + 1.8 * block + 2.0 * f.soft)
                .copied()
                .collect()
        });
        Self {
            low,
            block,
            size,
            near,
        }
    }

    /// How far a place is from the skin over all of it.
    pub(crate) fn far(&self, p: Vec3) -> f32 {
        let q = ((p - self.low) / self.block).floor();
        let top = Vec3::from_array(self.size.map(|n| n as f32 - 1.0));
        let held = q.clamp(Vec3::ZERO, top);
        let i = held.x as usize + self.size[0] * (held.y as usize + self.size[1] * held.z as usize);
        let away = (q - held).length() * self.block;
        let d = field(&self.near[i], p);
        if away > 0.0 { d.max(0.8 * away) } else { d }
    }
}
