// SPDX-License-Identifier: MPL-2.0
//! Flesh as a distance field: bones, muscles, folds and hollows melted into one another.

use bevy_math::Vec3;

/// What a surface is covered with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Hide {
    #[default]
    Skin,
    /// Claws, spines, teeth.
    Horn,
    Eye,
    /// The wet lining of the mouth and gills.
    Mouth,
    /// Gills that make their own light.
    Glow,
    /// Sheets between fin rays, thin enough for the sun to come through.
    Fin,
}

/// A muscle or bone from `a` to `b`, thicker by `belly` in the middle. `flat` squeezes it: its
/// thickness along that direction is multiplied by the vector's length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lump {
    pub joint: usize,
    pub a: Vec3,
    pub b: Vec3,
    pub ra: f32,
    pub rb: f32,
    pub belly: f32,
    pub flat: Option<Vec3>,
    /// How far it melts into its neighbours, metres.
    pub melt: f32,
    /// Cut away instead of added.
    pub hollow: bool,
}

impl Lump {
    #[must_use]
    pub fn new(joint: usize, a: Vec3, b: Vec3, ra: f32, rb: f32) -> Self {
        Self { joint, a, b, ra, rb, belly: 0.0, flat: None, melt: 1.5, hollow: false }
    }

    #[must_use]
    pub fn ball(joint: usize, at: Vec3, r: f32) -> Self {
        Self::new(joint, at, at, r, r)
    }

    #[must_use]
    pub fn belly(self, belly: f32) -> Self {
        Self { belly, ..self }
    }

    #[must_use]
    pub fn flat(self, way: Vec3) -> Self {
        Self { flat: Some(way), ..self }
    }

    #[must_use]
    pub fn melt(self, melt: f32) -> Self {
        Self { melt, ..self }
    }

    #[must_use]
    pub fn cut(self) -> Self {
        Self { hollow: true, ..self }
    }

    /// Distance to its surface, below zero inside. Never more than the true distance by much.
    #[must_use]
    pub fn distance(&self, p: Vec3) -> f32 {
        let d = self.b - self.a;
        let l2 = d.length_squared();
        let t = if l2 > 0.0 { ((p - self.a).dot(d) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let mut off = p - self.a - d * t;
        let r = self.ra + (self.rb - self.ra) * t + self.belly * (4.0 * t * (1.0 - t)).powf(0.8);
        let Some(f) = self.flat else { return off.length() - r };
        let thin = f.length().max(1e-3);
        let n = f / thin;
        off += n * off.dot(n) * (1.0 / thin - 1.0);
        // the length grew by stretching; give back a step that is safe on both axes
        let k0 = off.length();
        let across = off - n * off.dot(n) * (1.0 - 1.0 / thin);
        let k1 = across.length();
        if k1 > 1e-4 && k0 > 1e-4 { k0 * (k0 - r) / k1 } else { (k0 - r) * thin.min(1.0) }
    }

    /// A ball that holds it.
    #[must_use]
    pub fn bound(&self) -> (Vec3, f32) {
        let wide = self.flat.map_or(1.0, |f| f.length().max(1.0));
        ((self.a + self.b) * 0.5, (self.b - self.a).length() * 0.5 + (self.ra.max(self.rb) + self.belly.max(0.0)) * wide)
    }
}

/// The smaller of two distances with a round seam `k` wide.
#[must_use]
pub fn melt(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k.max(1e-4);
    a.min(b) - h * h * k * 0.25
}

/// Distance to the whole body.
#[must_use]
pub fn body<'a>(lumps: impl Iterator<Item = &'a Lump>, p: Vec3) -> f32 {
    let (mut d, mut cut) = (f32::MAX, Vec::new());
    for l in lumps {
        if l.hollow {
            cut.push(l);
        } else {
            let own = l.distance(p);
            d = if d == f32::MAX { own } else { melt(d, own, l.melt) };
        }
    }
    for l in cut {
        d = -melt(-d, l.distance(p), l.melt);
    }
    d
}

fn hash(p: [i32; 3], s: u32) -> f32 {
    let h = (p[0] as u32).wrapping_mul(0x8da6_b343) ^ (p[1] as u32).wrapping_mul(0xd816_3841) ^ (p[2] as u32).wrapping_mul(0xcb1a_b31f) ^ s.wrapping_mul(0x9e37_79b9);
    let h = (h ^ (h >> 13)).wrapping_mul(0x5bd1_e995);
    ((h ^ (h >> 15)) & 0xffff) as f32 / 65535.0
}

/// Smooth noise, 0 to 1, one hill a metre.
#[must_use]
pub fn noise(p: Vec3) -> f32 {
    let c = p.floor();
    let f = p - c;
    let f = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let i = [c.x as i32, c.y as i32, c.z as i32];
    let at = |x: i32, y: i32, z: i32| hash([i[0] + x, i[1] + y, i[2] + z], 7);
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let row = |y, z| l(at(0, y, z), at(1, y, z), f.x);
    l(l(row(0, 0), row(1, 0), f.y), l(row(0, 1), row(1, 1), f.y), f.z)
}

/// Cells one metre wide: distance to the nearest middle, and to the seam with the next cell.
#[must_use]
pub fn cells(p: Vec3) -> (f32, f32) {
    let c = p.floor();
    let i = [c.x as i32, c.y as i32, c.z as i32];
    let (mut d1, mut d2) = (9.0f32, 9.0f32);
    for k in 0..27 {
        let g = [i[0] + k % 3 - 1, i[1] + k / 3 % 3 - 1, i[2] + k / 9 - 1];
        let q = Vec3::new(g[0] as f32 + hash(g, 1), g[1] as f32 + hash(g, 2), g[2] as f32 + hash(g, 3));
        let d = (q - p).length();
        if d < d1 {
            (d1, d2) = (d, d1);
        } else {
            d2 = d2.min(d);
        }
    }
    (d1, (d2 - d1) * 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_hold_on_the_axes() {
        let l = Lump::new(0, Vec3::ZERO, Vec3::X * 10.0, 2.0, 1.0);
        assert!((l.distance(Vec3::new(0.0, 5.0, 0.0)) - 3.0).abs() < 1e-4);
        let f = l.flat(Vec3::Y * 0.5);
        assert!(f.distance(Vec3::new(0.0, 1.0, 0.0)).abs() < 1e-3, "half as thick upwards");
        assert!(f.distance(Vec3::new(0.0, 0.0, 2.0)).abs() < 1e-3, "as thick as before sideways");
        assert!(f.distance(Vec3::new(5.0, 0.0, 0.0)) < 0.0);
    }

    #[test]
    fn a_hollow_takes_flesh_away() {
        let b = [Lump::ball(0, Vec3::ZERO, 3.0), Lump::ball(0, Vec3::X * 3.0, 1.0).melt(0.1).cut()];
        assert!(body(b.iter(), Vec3::X * 2.5) > 0.0);
        assert!(body(b.iter(), Vec3::ZERO) < 0.0);
    }
}
