// SPDX-License-Identifier: MPL-2.0
//! Puts one mesh in the field.

use crate::Rumple;
use bevy_math::{DVec2, DVec3};

/// A triangle mesh, corners in metres. `more` holds whatever else a corner carries (texture place,
/// wear); a new corner gets the mean of its two neighbours.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub at: Vec<DVec3>,
    pub normal: Vec<DVec3>,
    pub uv: Vec<DVec2>,
    pub more: Vec<f64>,
    pub tris: Vec<[u32; 3]>,
}

/// How near corners may be that are meant as one point, metres. A drawing with very fine bevels
/// takes the first, one put together from loose faces may need the last.
const WELD: [f64; 4] = [1.0e-5, 3.0e-5, 6.0e-5, 1.5e-4];

#[inline]
fn mix64(mut h: u64) -> u64 {
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[inline]
fn hash_i64_3(k: [i64; 3]) -> usize {
    let h = (k[0] as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (k[1] as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (k[2] as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    mix64(h) as usize
}

#[inline]
fn hash_u64_3(k: [u64; 3]) -> usize {
    // Rotate IEEE-754 sign/exponent/top-mantissa bits low before multiplying so dyadic floats
    // (whose low 40+ bits are zero) never collapse to slot 0.
    let h = k[0].rotate_right(32).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ k[1].rotate_right(32).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ k[2].rotate_right(32).wrapping_mul(0x94d0_49bb_1331_11eb);
    mix64(h) as usize
}

#[inline]
fn hash_u64(k: u64) -> usize {
    // Mix high/low lanes asymmetrically so consecutive (a, a+1) edges never collide.
    let h = (k >> 32).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (k as u32 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mix64(h) as usize
}

/// Packed cell slot keeps key and FIFO list endpoints in one 32-byte cache line.
#[derive(Clone, Copy)]
struct Cell {
    key: [i64; 3],
    head: u32,
    tail: u32,
}

/// Gives points nearer to each other than `reach` the very same place, preserving FIFO order
/// inside each cell via a flat open-addressed spatial hash and intrusive linked lists.
fn welded(at: &[DVec3], reach: f64) -> Vec<DVec3> {
    let n = at.len();
    if n == 0 {
        return Vec::new();
    }
    let cell = reach * 8.0;
    let inv_cell = 1.0 / cell;
    let r2 = reach * reach;
    // Odd cell-phase shift keeps axis-aligned coordinates off cell borders (avg_span ~1 vs 3.16).
    let of = |q: DVec3| (q * inv_cell + 0.371).floor().to_array().map(|x| x as i64);
    let cap = (n.saturating_mul(2)).max(16).next_power_of_two();
    let mask = cap - 1;
    let mut table = vec![u32::MAX; cap];
    let mut cells: Vec<Cell> = Vec::with_capacity(n);
    let mut vert_next = vec![u32::MAX; n];
    let mut out = Vec::with_capacity(n);

    for (vi, &p) in at.iter().enumerate() {
        let home = of(p);
        let a = of(p - reach);
        let b = of(p + reach);
        let mut found = None;
        let mut home_slot = usize::MAX;
        let mut home_ci = u32::MAX;

        if a == b {
            let mut slot = hash_i64_3(home) & mask;
            loop {
                let ci = table[slot];
                if ci == u32::MAX {
                    home_slot = slot;
                    break;
                }
                let cell_entry = cells[ci as usize];
                if cell_entry.key == home {
                    home_slot = slot;
                    home_ci = ci;
                    let mut idx = cell_entry.head;
                    while idx != u32::MAX {
                        let q = at[idx as usize];
                        if q.distance_squared(p) < r2 {
                            found = Some(q);
                            break;
                        }
                        idx = vert_next[idx as usize];
                    }
                    break;
                }
                slot = (slot + 1) & mask;
            }
        } else {
            'search: for x in a[0]..=b[0] {
                for y in a[1]..=b[1] {
                    for z in a[2]..=b[2] {
                        let c = [x, y, z];
                        let is_home = c == home;
                        let mut slot = hash_i64_3(c) & mask;
                        loop {
                            let ci = table[slot];
                            if ci == u32::MAX {
                                if is_home {
                                    home_slot = slot;
                                }
                                break;
                            }
                            let cell_entry = cells[ci as usize];
                            if cell_entry.key == c {
                                if is_home {
                                    home_slot = slot;
                                    home_ci = ci;
                                }
                                let mut idx = cell_entry.head;
                                while idx != u32::MAX {
                                    let q = at[idx as usize];
                                    if q.distance_squared(p) < r2 {
                                        found = Some(q);
                                        break 'search;
                                    }
                                    idx = vert_next[idx as usize];
                                }
                                break;
                            }
                            slot = (slot + 1) & mask;
                        }
                    }
                }
            }
        }

        if let Some(q) = found {
            out.push(q);
        } else {
            if home_ci != u32::MAX {
                let tail = cells[home_ci as usize].tail as usize;
                vert_next[tail] = vi as u32;
                cells[home_ci as usize].tail = vi as u32;
            } else {
                if home_slot == usize::MAX {
                    let mut slot = hash_i64_3(home) & mask;
                    loop {
                        let ci = table[slot];
                        if ci == u32::MAX {
                            home_slot = slot;
                            break;
                        }
                        if cells[ci as usize].key == home {
                            home_ci = ci;
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                }
                if home_ci != u32::MAX {
                    let tail = cells[home_ci as usize].tail as usize;
                    vert_next[tail] = vi as u32;
                    cells[home_ci as usize].tail = vi as u32;
                } else {
                    table[home_slot] = cells.len() as u32;
                    cells.push(Cell { key: home, head: vi as u32, tail: vi as u32 });
                }
            }
            out.push(p);
        }
    }
    out
}

/// Flat open-addressed `(u64 -> u32)` midpoint cache reused across subdivision passes.
struct EdgeMap {
    table: Vec<(u64, u32)>,
    used: usize,
    mask: usize,
}

impl EdgeMap {
    fn with_capacity(cap_hint: usize) -> Self {
        let cap = cap_hint.saturating_mul(2).max(32).next_power_of_two();
        Self { table: vec![(u64::MAX, 0); cap], used: 0, mask: cap - 1 }
    }

    fn clear(&mut self) {
        if self.used > 0 {
            self.table.fill((u64::MAX, 0));
            self.used = 0;
        }
    }

    #[inline]
    fn get_or_insert_with(&mut self, key: u64, make: impl FnOnce() -> u32) -> u32 {
        let mut slot = hash_u64(key) & self.mask;
        loop {
            let (k, v) = self.table[slot];
            if k == key {
                return v;
            }
            if k == u64::MAX {
                let val = make();
                self.used += 1;
                if self.used * 3 >= self.table.len() * 2 {
                    let new_cap = self.table.len() * 2;
                    let new_mask = new_cap - 1;
                    let mut grown = vec![(u64::MAX, 0u32); new_cap];
                    for &(gk, gv) in &self.table {
                        if gk != u64::MAX {
                            let mut gs = hash_u64(gk) & new_mask;
                            while grown[gs].0 != u64::MAX {
                                gs = (gs + 1) & new_mask;
                            }
                            grown[gs] = (gk, gv);
                        }
                    }
                    self.table = grown;
                    self.mask = new_mask;
                    slot = hash_u64(key) & new_mask;
                    while self.table[slot].0 != u64::MAX {
                        slot = (slot + 1) & new_mask;
                    }
                }
                self.table[slot] = (key, val);
                return val;
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

impl Mesh {
    /// Edges that have a triangle on one side only, for corners standing at `at`.
    fn open(&self, at: &[DVec3]) -> usize {
        if self.tris.is_empty() {
            return 0;
        }
        let n = at.len();
        let id_cap = n.saturating_mul(2).max(16).next_power_of_two();
        let id_mask = id_cap - 1;
        let mut id_table = vec![u32::MAX; id_cap];
        let mut id_keys: Vec<[u64; 3]> = Vec::with_capacity(n);
        let mut id = Vec::with_capacity(n);
        for p in at {
            let key = p.to_array().map(f64::to_bits);
            let mut slot = hash_u64_3(key) & id_mask;
            let found = loop {
                let entry = id_table[slot];
                if entry == u32::MAX {
                    let cur = id_keys.len() as u32;
                    id_table[slot] = cur;
                    id_keys.push(key);
                    break cur;
                }
                if id_keys[entry as usize] == key {
                    break entry;
                }
                slot = (slot + 1) & id_mask;
            };
            id.push(found);
        }

        let mut e_cap = (self.tris.len().saturating_mul(3)).max(16).next_power_of_two();
        let mut e_mask = e_cap - 1;
        let mut sides = vec![(u64::MAX, 0i32); e_cap];
        let mut used = 0usize;
        let mut nonzero = 0usize;
        for t in &self.tris {
            let a0 = id[t[0] as usize];
            let a1 = id[t[1] as usize];
            let a2 = id[t[2] as usize];
            for (a, b) in [(a0, a1), (a1, a2), (a2, a0)] {
                if a == b {
                    continue;
                }
                let (key, sign) = if a < b {
                    ((u64::from(a) << 32) | u64::from(b), 1i32)
                } else {
                    ((u64::from(b) << 32) | u64::from(a), -1i32)
                };
                let mut slot = hash_u64(key) & e_mask;
                loop {
                    let (k, cnt) = sides[slot];
                    if k == key {
                        let next = cnt + sign;
                        if cnt == 0 && next != 0 {
                            nonzero += 1;
                        } else if cnt != 0 && next == 0 {
                            nonzero -= 1;
                        }
                        sides[slot].1 = next;
                        break;
                    }
                    if k == u64::MAX {
                        used += 1;
                        if used * 4 >= e_cap * 3 {
                            e_cap *= 2;
                            e_mask = e_cap - 1;
                            let mut grown = vec![(u64::MAX, 0i32); e_cap];
                            for &(gk, gc) in &sides {
                                if gk != u64::MAX {
                                    let mut gs = hash_u64(gk) & e_mask;
                                    while grown[gs].0 != u64::MAX {
                                        gs = (gs + 1) & e_mask;
                                    }
                                    grown[gs] = (gk, gc);
                                }
                            }
                            sides = grown;
                            slot = hash_u64(key) & e_mask;
                            while sides[slot].0 != u64::MAX {
                                slot = (slot + 1) & e_mask;
                            }
                        }
                        sides[slot] = (key, sign);
                        nonzero += 1;
                        break;
                    }
                    slot = (slot + 1) & e_mask;
                }
            }
        }
        nonzero
    }

    /// Corners that are one point but stand apart in the lists get the very same place: they must
    /// split and move alike, or the mesh opens. [`Mesh::refine`] does it by itself; a mesh that was
    /// closed by rounding to tenths of a millimetre needs it before it is turned.
    pub fn weld(&mut self) {
        let mut best: Option<(usize, Vec<DVec3>)> = None;
        let ways = WELD.into_iter().map(Some).chain([None]);
        for reach in ways {
            let at = match reach {
                Some(r) => welded(&self.at, r),
                None => {
                    let n = self.at.len();
                    let cap = n.saturating_mul(2).max(16).next_power_of_two();
                    let mask = cap - 1;
                    let mut table = vec![u32::MAX; cap];
                    let mut keys: Vec<[i64; 3]> = Vec::with_capacity(n);
                    let mut vals: Vec<DVec3> = Vec::with_capacity(n);
                    let mut out = Vec::with_capacity(n);
                    for &p in &self.at {
                        let key = p.to_array().map(|x| (x * 1.0e4).round() as i64);
                        let mut slot = hash_i64_3(key) & mask;
                        let val = loop {
                            let entry = table[slot];
                            if entry == u32::MAX {
                                let cur = keys.len() as u32;
                                table[slot] = cur;
                                keys.push(key);
                                vals.push(p);
                                break p;
                            }
                            if keys[entry as usize] == key {
                                break vals[entry as usize];
                            }
                            slot = (slot + 1) & mask;
                        };
                        out.push(val);
                    }
                    out
                }
            };
            let open = self.open(&at);
            if best.as_ref().is_none_or(|b| open < b.0) {
                best = Some((open, at));
            }
            if open == 0 {
                break;
            }
        }
        if let Some((_, at)) = best {
            self.at = at;
        }
    }

    /// Halves every edge longer than `longest`, until none is left or there are more than `most`
    /// triangles. The shape stays the same and closed meshes stay closed.
    pub fn refine(&mut self, longest: f64, most: usize) {
        self.weld();
        let longest_sq = longest * longest;
        let mut half: Option<EdgeMap> = None;
        for _ in 0..12 {
            if self.tris.len() > most {
                return;
            }
            if let Some(map) = &mut half {
                map.clear();
            }
            let prev = std::mem::take(&mut self.tris);
            let prev_len = prev.len();
            let mut out = Vec::with_capacity(prev_len);
            let mut split_any = false;
            for t in prev {
                let mut cut = [None; 3];
                for (k, slot) in cut.iter_mut().enumerate() {
                    let u = t[k];
                    let v = t[(k + 1) % 3];
                    let (a, b) = if u < v { (u, v) } else { (v, u) };
                    let (i, j) = (a as usize, b as usize);
                    if self.at[i].distance_squared(self.at[j]) > longest_sq {
                        if !split_any {
                            split_any = true;
                            let hint = prev_len / 2;
                            self.at.reserve(hint);
                            self.normal.reserve(hint);
                            self.uv.reserve(hint);
                            self.more.reserve(hint);
                            out.reserve(prev_len);
                        }
                        let key = (u64::from(a) << 32) | u64::from(b);
                        let map = half.get_or_insert_with(|| EdgeMap::with_capacity(prev_len.max(64)));
                        let mid = map.get_or_insert_with(key, || {
                            self.at.push((self.at[i] + self.at[j]) * 0.5);
                            self.normal.push((self.normal[i] + self.normal[j]).normalize_or(self.normal[i]));
                            self.uv.push((self.uv[i] + self.uv[j]) * 0.5);
                            self.more.push((self.more[i] + self.more[j]) * 0.5);
                            self.at.len() as u32 - 1
                        });
                        *slot = Some(mid);
                    }
                }
                match cut {
                    [None, None, None] => out.push(t),
                    [Some(x), Some(y), Some(z)] => out.extend([[t[0], x, z], [x, t[1], y], [z, y, t[2]], [x, y, z]]),
                    _ => {
                        // turned so that the first edge is cut and the last is not
                        let k = (0..3).find(|k| cut[*k].is_some() && cut[(k + 2) % 3].is_none()).unwrap_or(0);
                        let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                        match (cut[k], cut[(k + 1) % 3]) {
                            (Some(x), Some(y)) => out.extend([[x, b, y], [a, x, y], [a, y, c]]),
                            (Some(x), None) => out.extend([[a, x, c], [x, b, c]]),
                            _ => out.push(t),
                        }
                    }
                }
            }
            self.tris = out;
            if !split_any {
                return;
            }
        }
    }

    /// About how many triangles [`Mesh::refine`] would leave.
    pub fn count_at(&self, longest: f64) -> f64 {
        self.tris
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| self.at[i as usize]);
                let round = a.distance(b) + b.distance(c) + c.distance(a);
                1.0 + ((b - a).cross(c - a).length() * 3.5 / longest + round) / longest * f64::from(u8::from(round > 2.0 * longest))
            })
            .sum()
    }

    /// Moves the mesh with the field, and gives edges longer than `longest` more corners to follow
    /// it. A third of [`Rumple::shortest`] is as fine as it is worth.
    pub fn bend(&mut self, field: &Rumple, longest: f64, most: usize) {
        self.refine(longest, most);
        for (p, n) in self.at.iter_mut().zip(&mut self.normal) {
            (*n, *p) = field.bend_one(*p, *n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slab() -> Mesh {
        let at: Vec<DVec3> = (0..8).map(|i| DVec3::new(f64::from(i & 1) * 8.0, f64::from(i >> 1 & 1) * 0.2, f64::from(i >> 2) * 5.0)).collect();
        let tris = vec![[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]];
        Mesh { normal: vec![DVec3::Y; 8], uv: vec![DVec2::ZERO; 8], more: vec![0.0; 8], at, tris }
    }

    fn volume(m: &Mesh) -> f64 {
        m.tris.iter().map(|t| { let [a, b, c] = t.map(|i| m.at[i as usize]); a.dot(b.cross(c)) / 6.0 }).sum()
    }

    #[test]
    fn a_slab_bends_stays_closed_and_keeps_its_size() {
        let (flat, mut m) = (slab(), slab());
        m.bend(&Rumple::new(3, 20.0, 1.0), 0.4, 100_000);
        let mut sides: std::collections::HashMap<(u32, u32), i32> = std::collections::HashMap::new();
        for t in &m.tris {
            for k in 0..3 {
                *sides.entry((t[k], t[(k + 1) % 3])).or_default() += 1;
            }
        }
        assert!(sides.iter().all(|((a, b), n)| *n == 1 && sides.contains_key(&(*b, *a))), "open");
        assert!((volume(&m) / volume(&flat) - 1.0).abs() < 0.02);
        let top: Vec<f64> = m.at.iter().filter(|p| p.y > 0.1).map(|p| p.y).collect();
        let (lo, hi) = top.iter().fold((9.0f64, -9.0f64), |a, y| (a.0.min(*y), a.1.max(*y)));
        assert!(hi - lo > 0.002, "{}", hi - lo);
    }

    #[test]
    fn flat_weld_edge_map_and_fused_bend_handle_edges_and_match_scalar() {
        let mut empty = Mesh::default();
        empty.weld();
        assert_eq!(empty.open(&empty.at), 0);
        empty.bend(&Rumple::new(1, 10.0, 1.0).ground(0.0), 0.5, 100);
        assert!(empty.tris.is_empty());

        // Dyadic coordinates + cell-border straddle + FIFO ordering inside welded().
        let pts = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0e-5 * 0.5, 0.0, 0.0),
            DVec3::new(8.0, 0.25, 4.0),
            DVec3::new(8.0, 0.25, 4.0),
            DVec3::new(0.125, 0.0, 0.5),
            DVec3::new(0.125 + 8.0e-5, 0.0, 0.5), // straddles cell boundary (cell = 8e-5)
        ];
        let w = welded(&pts, 1.0e-5);
        assert_eq!(w[1], pts[0]);
        assert_eq!(w[3], pts[2]);
        assert_ne!(w[5], pts[4]);

        // Unwelded box closed only by 1e-4 rounding fallback exercises all 4 radii + fallback.
        let mut m = slab();
        let mut soup_at = Vec::new();
        let mut soup_tris = Vec::new();
        for (ti, t) in m.tris.iter().enumerate() {
            let base = soup_at.len() as u32;
            for (ci, &idx) in t.iter().enumerate() {
                let mut p = m.at[idx as usize];
                if (ti + ci) & 1 == 0 {
                    p.x += 4.0e-5;
                }
                soup_at.push(p);
            }
            soup_tris.push([base, base + 1, base + 2]);
        }
        let n = soup_at.len();
        let mut soup = Mesh { normal: vec![DVec3::Y; n], uv: vec![DVec2::ZERO; n], more: vec![0.0; n], at: soup_at, tris: soup_tris };
        soup.weld();
        assert_eq!(soup.open(&soup.at), 0);

        // Fused bend_one matches separate turn() + at() within 1e-13 across grounded field.
        let field = Rumple::new(7, 24.0, 1.1).ground(0.0);
        m.refine(0.8, 10_000);
        let orig_at = m.at.clone();
        let orig_n = m.normal.clone();
        m.bend(&field, 100.0, 10_000);
        for i in 0..m.at.len() {
            let expected_n = field.turn(orig_at[i], orig_n[i]);
            let expected_p = field.at(orig_at[i]);
            assert!((m.at[i] - expected_p).length() < 1e-13);
            assert!((m.normal[i] - expected_n).length() < 1e-13);
        }
    }
}
