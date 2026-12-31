// SPDX-License-Identifier: MPL-2.0
//! Finds what is still ruler-straight.

use bevy_math::DVec3;

type PlaneKey = ([i32; 4], [i32; 3], u32);

#[inline]
fn hash_plane_key(k: PlaneKey) -> usize {
    let a = (k.0[0] as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (k.0[1] as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (k.0[2] as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ (k.0[3] as u64).wrapping_mul(0xd6e8_feb8_6659_fd93);
    let b = (k.1[0] as u64).wrapping_mul(0xa076_1d64_78bd_642f)
        ^ (k.1[1] as u64).wrapping_mul(0xe703_7ed1_a0b4_28db)
        ^ (k.1[2] as u64).wrapping_mul(0x8ebc_6af0_9c88_c6e3)
        ^ u64::from(k.2).wrapping_mul(0x5899_65cc_7537_4cc3);
    crate::mix(a ^ b) as usize
}

/// Tiles of surface are compared within squares of this size, in metres.
const TILE: f64 = 12.0;
/// Smaller patches than this, about three metres square, do not count as a sheet.
pub const SHEET: f64 = 10.0;

/// Adds up surface that lies in exactly the same plane.
#[derive(Clone, Debug, Default)]
pub struct Meter {
    entries: Vec<(PlaneKey, Spot)>,
    table: Vec<u32>,
    area: f64,
}

#[derive(Clone, Copy, Debug)]
struct Spot {
    area: f64,
    lo: DVec3,
    hi: DVec3,
    normal: DVec3,
}

/// Surface that a ruler would lie flush on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sheet {
    /// Square metres of surface in this plane.
    pub area: f64,
    pub lo: DVec3,
    pub hi: DVec3,
    pub normal: DVec3,
    /// The number the caller gave for what it is made of.
    pub stuff: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    /// All surface, in square metres.
    pub area: f64,
    /// Part of the surface, 0 to 1, that lies in a dead flat sheet of [`SHEET`] square metres or more.
    pub flat: f64,
    /// Such sheets, largest first.
    pub sheets: Vec<Sheet>,
}

impl Meter {
    /// Adds one triangle of something made of `stuff`.
    pub fn add(&mut self, t: [DVec3; 3], stuff: u32) {
        let n = (t[1] - t[0]).cross(t[2] - t[0]);
        let area = n.length() * 0.5;
        if area < 1.0e-9 {
            return;
        }
        let n = n / (area * 2.0);
        self.area += area;
        // carving, not wall
        if area < 0.002 {
            return;
        }
        let mid = (t[0] + t[1] + t[2]) / 3.0;
        // within about a twentieth of a degree and 2 mm; odd offsets keep round numbers off the borders
        let q = |x: f64| (x / 0.0016 + 0.371).floor() as i32;
        let key: PlaneKey = ([q(n.x), q(n.y), q(n.z), (n.dot(t[0]) / 0.002 + 0.371).floor() as i32], (mid / TILE).floor().as_ivec3().to_array(), stuff);
        if self.table.is_empty() || self.entries.len() * 2 >= self.table.len() {
            let new_cap = (self.table.len() * 2).max(64);
            let new_mask = new_cap - 1;
            let mut grown = vec![u32::MAX; new_cap];
            for (i, &(k, _)) in self.entries.iter().enumerate() {
                let mut gs = hash_plane_key(k) & new_mask;
                while grown[gs] != u32::MAX {
                    gs = (gs + 1) & new_mask;
                }
                grown[gs] = i as u32;
            }
            self.table = grown;
        }
        let mask = self.table.len() - 1;
        let mut slot = hash_plane_key(key) & mask;
        let idx = loop {
            let entry = self.table[slot];
            if entry == u32::MAX {
                let i = self.entries.len() as u32;
                self.table[slot] = i;
                self.entries.push((key, Spot { area: 0.0, lo: DVec3::MAX, hi: DVec3::MIN, normal: n }));
                break i as usize;
            }
            if self.entries[entry as usize].0 == key {
                break entry as usize;
            }
            slot = (slot + 1) & mask;
        };
        let s = &mut self.entries[idx].1;
        s.area += area;
        for p in t {
            (s.lo, s.hi) = (s.lo.min(p), s.hi.max(p));
        }
    }

    pub fn read(&self) -> Reading {
        let mut sheets: Vec<Sheet> = self
            .entries
            .iter()
            .filter(|(_, s)| s.area >= SHEET)
            .map(|(k, s)| Sheet { area: s.area, lo: s.lo, hi: s.hi, normal: s.normal, stuff: k.2 })
            .collect();
        sheets.sort_by(|a, b| b.area.total_cmp(&a.area).then(a.lo.x.total_cmp(&b.lo.x)).then(a.lo.y.total_cmp(&b.lo.y)).then(a.lo.z.total_cmp(&b.lo.z)));
        Reading { area: self.area, flat: sheets.iter().fold(0.0, |a, s| a + s.area) / self.area.max(1.0e-9), sheets }
    }
}

impl Reading {
    /// What is wrong, in plain words; empty when nothing is. `name` turns a stuff number into a word.
    pub fn faults(&self, name: impl Fn(u32) -> String) -> Vec<String> {
        if self.flat < 0.02 {
            return vec![];
        }
        let mut out = vec![format!("{:.0}% of the surface is ruler-flat", self.flat * 100.0)];
        out.extend(self.sheets.iter().take(4).map(|s| {
            let way = if s.normal.y > 0.7 {
                "top"
            } else if s.normal.y < -0.7 {
                "underside"
            } else {
                "wall"
            };
            let d = s.hi - s.lo;
            let mut sides = d.to_array();
            sides.sort_by(|a, b| b.total_cmp(a));
            format!("{way} of {}: {:.0} m2 in one plane, {:.1} x {:.1} m, {:.1} m above the ground", name(s.stuff), s.area, sides[0], sides[1], s.lo.y)
        }));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Mesh, Rumple};
    use bevy_math::DVec2;

    #[test]
    fn the_meter_finds_a_flat_wall_and_lets_a_bent_one_pass() {
        let at = vec![DVec3::ZERO, DVec3::new(9.0, 0.0, 0.0), DVec3::new(9.0, 6.0, 0.0), DVec3::new(0.0, 6.0, 0.0)];
        let mut m = Mesh { normal: vec![DVec3::Z; 4], uv: vec![DVec2::ZERO; 4], more: vec![0.0; 4], at, tris: vec![[0, 1, 2], [0, 2, 3]] };
        let read = |m: &Mesh| {
            let mut meter = Meter::default();
            for t in &m.tris {
                meter.add(t.map(|i| m.at[i as usize]), 1);
            }
            meter.read()
        };
        let was = read(&m).faults(|_| "Brick".into());
        assert!(was[1].starts_with("wall of Brick: 54 m2 in one plane, 9.0 x 6.0 m"), "{was:?}");
        m.bend(&Rumple::new(1, 12.0, 1.0), 0.5, 10_000);
        assert!(read(&m).faults(|_| String::new()).is_empty(), "{:?}", read(&m));
    }

    #[test]
    fn flat_meter_grows_across_many_distinct_planes_and_accumulates_area() {
        let mut meter = Meter::default();
        // 120 distinct parallel planes force multiple table resizes past initial capacity 64.
        for i in 0..120u32 {
            let y = f64::from(i) * 0.5;
            let a = DVec3::new(0.0, y, 0.0);
            let b = DVec3::new(4.0, y, 0.0);
            let c = DVec3::new(4.0, y, 4.0);
            let d = DVec3::new(0.0, y, 4.0);
            meter.add([a, c, b], i);
            meter.add([a, d, c], i);
        }
        let r = meter.read();
        assert_eq!(r.sheets.len(), 120);
        assert!((r.area - 120.0 * 16.0).abs() < 1e-9);
        assert!((r.flat - 1.0).abs() < 1e-9);
    }
}
