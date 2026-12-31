// SPDX-License-Identifier: MPL-2.0
//! Fire. Air is a grid of half-metre cells that carry heat, smoke and oxygen; walls, closed doors
//! and glass stop them, and stop stopping them once they are gone. Every part warms up in the air
//! it touches. What is behind sheetrock stays cool until the sheetrock lets go. Wood chars from
//! outside in and gets weaker, steel gets soft, and the [`Wreck`] does the rest.
//!
//! Numbers are round ones of our own in the range of common fire tables: wood catches near 350 C,
//! chars about 0.6 mm a minute, and steel is at half strength near 580 C.

use crate::assembly::Material;
use crate::parts::{GROUND, PartKind};
use crate::wreck::Wreck;
use bevy_math::{IVec3, Vec3};

const CELL: f32 = 0.5;
const AIR: f32 = 20.0;
/// Steps between two looks at the fire.
const EVERY: u32 = 4;
const FACES: [IVec3; 6] = [IVec3::NEG_X, IVec3::X, IVec3::NEG_Y, IVec3::Y, IVec3::NEG_Z, IVec3::Z];

#[derive(Clone, Copy, Debug)]
struct Cell {
    heat: f32,
    smoke: f32,
    oxygen: f32,
}

const FRESH: Cell = Cell { heat: AIR, smoke: 0.0, oxygen: 1.0 };

/// A place where something burns now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flame {
    pub at: Vec3,
    pub part: u32,
    /// Heat it gives off, kW.
    pub power: f32,
}

/// The fire in one [`Wreck`].
#[derive(Debug)]
pub struct Fire {
    lo: Vec3,
    n: IVec3,
    cells: Vec<Cell>,
    source: Vec<Cell>,
    dirty_sources: Vec<u32>,
    source_seen: Vec<bool>,
    /// Parts in the way of each cell's -X, -Y and -Z face.
    walls: Vec<u16>,
    /// Faces each part is in the way of.
    blocks: Vec<Vec<u32>>,
    /// Sheets in front of each part, and how many there were.
    covers: Vec<Vec<u32>>,
    /// Surface temperature, C.
    pub heat: Vec<f32>,
    /// Share of the part that is char or ash, 0 to 1.
    pub burn: Vec<f32>,
    /// Parts alight.
    lit: Vec<bool>,
    pub flames: Vec<Flame>,
    /// How many seconds of burning pass in one second.
    pub haste: f32,
    step: u32,
    pub ms: f32,
}

/// Boards, panes and slabs: what stops air.
pub(crate) fn is_sheet(k: PartKind) -> bool {
    matches!(
        k,
        PartKind::Drywall | PartKind::Ceiling | PartKind::Sheathing | PartKind::Glass | PartKind::DoorLeaf | PartKind::Deck | PartKind::Slab | PartKind::RoofSheet | PartKind::Masonry | PartKind::CoreWall | PartKind::FloorFinish
    )
}

impl Fire {
    #[must_use]
    pub fn new(w: &Wreck) -> Self {
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for p in &w.parts {
            lo = lo.min(p.center - p.reach());
            hi = hi.max(p.center + p.reach());
        }
        // room around it for flames out of the windows and off the roof
        lo -= Vec3::new(1.5, 1.5, 0.0);
        hi += Vec3::new(1.5, 1.5, 2.5);
        lo.z = -0.5;
        let n = ((hi - lo) / CELL).ceil().as_ivec3() + IVec3::ONE;
        let size = (n.x * n.y * n.z) as usize;
        let count = w.parts.len();
        let mut me = Self {
            lo,
            n,
            cells: vec![FRESH; size],
            source: vec![Cell { heat: 0.0, smoke: 0.0, oxygen: 0.0 }; size],
            dirty_sources: Vec::new(),
            source_seen: vec![false; size],
            walls: vec![0; size * 3],
            blocks: vec![Vec::new(); count],
            covers: vec![Vec::new(); count],
            heat: vec![AIR; count],
            burn: vec![0.0; count],
            lit: vec![false; count],
            flames: Vec::new(),
            haste: 30.0,
            step: 0,
            ms: 0.0,
        };
        for i in 0..count {
            me.raise(w, i);
        }
        for j in w.joints() {
            if j.b == GROUND {
                continue;
            }
            for (a, b) in [(j.a, j.b), (j.b, j.a)] {
                let (p, q) = (&w.parts[a as usize], &w.parts[b as usize]);
                let skin = matches!(p.kind, PartKind::Siding) && q.kind == PartKind::Sheathing;
                let shields = matches!(q.kind, PartKind::Drywall | PartKind::Ceiling | PartKind::Sheathing | PartKind::Deck | PartKind::Masonry | PartKind::RoofSheet);
                let inner = matches!(p.kind, PartKind::Stud | PartKind::Plate | PartKind::Header | PartKind::Joist | PartKind::Rafter | PartKind::Beam | PartKind::Column | PartKind::Insulation | PartKind::Wire | PartKind::Pipe | PartKind::Wrap | PartKind::Sheathing);
                if (skin || shields && inner) && p.kind != q.kind && !me.covers[a as usize].contains(&b) {
                    me.covers[a as usize].push(b);
                }
            }
        }
        // what is fixed to the back of the studs is behind the sheetrock on their front
        let front = me.covers.clone();
        for j in w.joints() {
            if j.b == GROUND {
                continue;
            }
            for (a, b) in [(j.a, j.b), (j.b, j.a)] {
                if matches!(w.parts[a as usize].kind, PartKind::Sheathing | PartKind::Deck | PartKind::RoofSheet | PartKind::Siding | PartKind::Wrap) {
                    for &c in &front[b as usize] {
                        if matches!(w.parts[c as usize].kind, PartKind::Drywall | PartKind::Ceiling | PartKind::Sheathing) && c != a && !me.covers[a as usize].contains(&c) {
                            me.covers[a as usize].push(c);
                        }
                    }
                }
            }
        }
        me
    }

    fn number(&self, c: IVec3) -> Option<usize> {
        let inside = c.cmpge(IVec3::ZERO).all() && c.cmplt(self.n).all();
        inside.then(|| (c.x + self.n.x * (c.y + self.n.y * c.z)) as usize)
    }

    fn at(&self, p: Vec3) -> Option<usize> {
        self.number(((p - self.lo) / CELL).floor().as_ivec3())
    }

    /// Marks the cell faces that a sheet stands across.
    fn raise(&mut self, w: &Wreck, i: usize) {
        let p = &w.parts[i];
        if !is_sheet(p.kind) || w.gone[i] || p.half.max_element() < 0.15 {
            return;
        }
        let (a, b) = (p.center - p.reach() - Vec3::splat(CELL), p.center + p.reach() + Vec3::splat(CELL));
        let (a, b) = (((a - self.lo) / CELL).floor().as_ivec3(), ((b - self.lo) / CELL).ceil().as_ivec3());
        let inv = p.rotation.inverse();
        let half = p.half + Vec3::splat(0.004);
        for z in a.z..=b.z {
            for y in a.y..=b.y {
                for x in a.x..=b.x {
                    let c = IVec3::new(x, y, z);
                    let Some(k) = self.number(c) else { continue };
                    let mid = self.lo + (c.as_vec3() + Vec3::splat(0.5)) * CELL;
                    for axis in 0..3 {
                        let mut to = mid;
                        to[axis] -= CELL;
                        // does the way from cell to cell go through the board?
                        let (u, v) = (inv * (mid - p.center), inv * (to - p.center));
                        let d = v - u;
                        let (mut t0, mut t1) = (0.0f32, 1.0f32);
                        for m in 0..3 {
                            if d[m].abs() < 1e-6 {
                                if u[m].abs() > half[m] {
                                    t1 = -1.0;
                                }
                                continue;
                            }
                            let (s, e) = ((-half[m] - u[m]) / d[m], (half[m] - u[m]) / d[m]);
                            t0 = t0.max(s.min(e));
                            t1 = t1.min(s.max(e));
                        }
                        if t0 <= t1 {
                            self.walls[k * 3 + axis] += 1;
                            self.blocks[i].push((k * 3 + axis) as u32);
                        }
                    }
                }
            }
        }
    }

    fn lower(&mut self, i: usize) {
        for f in std::mem::take(&mut self.blocks[i]) {
            self.walls[f as usize] -= 1;
        }
    }

    /// Tells the fire which parts have moved or gone.
    pub fn moved(&mut self, w: &Wreck, changed: &[u32]) {
        for &i in changed {
            if !self.blocks[i as usize].is_empty() && (w.gone[i as usize] || !w.stands(i)) {
                self.lower(i as usize);
            }
        }
    }

    /// Sets everything that can burn within `radius` of a place alight.
    pub fn light(&mut self, w: &Wreck, at: Vec3, radius: f32) {
        for (i, p) in w.parts.iter().enumerate() {
            let way = p.rotation.inverse() * (at - p.center);
            let near = way.clamp(-p.half, p.half).distance(way);
            if near < radius && !w.gone[i] && self.covers[i].is_empty() && p.material.properties().ignition.is_finite() {
                self.lit[i] = true;
                self.heat[i] = 600.0;
            }
        }
    }

    /// Glow of a part's surface, 0 to 1.
    #[must_use]
    pub fn glow(&self, i: usize) -> f32 {
        let char = (self.burn[i] * 3.0).min(1.0);
        if self.lit[i] { 0.10 + 0.25 * char } else { ((self.heat[i] - 560.0) / 600.0).clamp(0.0, 1.0) * 0.5 }
    }

    /// Whether a part is in flames.
    #[must_use]
    pub fn burning(&self, i: usize) -> bool {
        self.lit[i]
    }

    /// How black a part looks, 0 to 1: the outside chars long before the inside.
    #[must_use]
    pub fn char(&self, i: usize) -> f32 {
        if self.lit[i] {
            (0.35 + self.burn[i] * 5.0).min(1.0)
        } else {
            // what cannot burn is blackened by the smoke
            (self.burn[i] * 5.0).min(1.0).max(((self.heat[i] - 90.0) / 350.0).clamp(0.0, 0.5))
        }
    }

    /// Parts whose look has changed since they were whole.
    pub fn touched(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.burn.len()).filter(|&i| self.lit[i] || self.burn[i] > 0.0 || self.heat[i] > 90.0).map(|i| i as u32)
    }

    /// Air temperature at a place, C.
    #[must_use]
    pub fn air(&self, p: Vec3) -> f32 {
        self.at(p).map_or(AIR, |k| self.cells[k].heat)
    }

    /// Smoke at a place, 0 to 1.
    #[must_use]
    pub fn smoke(&self, p: Vec3) -> f32 {
        self.at(p).map_or(0.0, |k| self.cells[k].smoke.min(1.0))
    }

    /// Whether nothing stands between a place and the sky above it.
    #[must_use]
    pub fn open_above(&self, p: Vec3) -> bool {
        let mut c = ((p - self.lo) / CELL).floor().as_ivec3();
        loop {
            c.z += 1;
            match self.number(c) {
                None => return true,
                Some(k) if self.walls[k * 3 + 2] > 0 => return false,
                Some(_) => {}
            }
        }
    }

    /// Burns on for `dt` seconds of the world's time and weakens what it reaches.
    pub fn step(&mut self, w: &mut Wreck, dt: f32) -> bool {
        self.step += 1;
        if self.step % EVERY != 0 {
            return false;
        }
        let clock = std::time::Instant::now();
        let dt = dt * self.haste * EVERY as f32;
        for c in self.dirty_sources.drain(..) {
            let cu = c as usize;
            self.source[cu] = Cell { heat: 0.0, smoke: 0.0, oxygen: 0.0 };
            self.source_seen[cu] = false;
        }
        self.flames.clear();
        let (mut ash, mut fall) = (Vec::new(), Vec::new());
        for i in 0..w.parts.len() {
            if w.gone[i] {
                continue;
            }
            let p = &w.parts[i];
            let m = p.material.properties();
            // the air it touches: along its length, on both of its flat sides
            let h = p.half;
            let long = (0..3).fold(0, |a, k| if h[k] > h[a] { k } else { a });
            let thin = (0..3).fold(0, |a, k| if h[k] < h[a] { k } else { a });
            // a skin on a wall feels only the air in front of it
            let outside = match self.covers[i].first() {
                Some(&c) if matches!(p.kind, PartKind::Siding | PartKind::RoofSheet | PartKind::Sheathing) => {
                    let c = &w.parts[c as usize];
                    (p.rotation.inverse() * (p.center - c.center))[thin].signum()
                }
                _ => 0.0,
            };
            let (mut air, mut warmest, mut spot) = (0.0, f32::MIN, None);
            let mut spots = [None; 6];
            let mut seen = 0.0;
            for (k, (along, side)) in [(-0.7, -1.0), (0.0, -1.0), (0.7, -1.0), (-0.7, 1.0), (0.0, 1.0), (0.7, 1.0)].into_iter().enumerate() {
                if side * outside < 0.0 {
                    continue;
                }
                let mut v = Vec3::ZERO;
                v[long] = h[long] * along;
                v[thin] = side * (h[thin] + if outside == 0.0 { 0.06 } else { 0.2 });
                let Some(c) = self.at(p.center + p.rotation * v) else { continue };
                spots[k] = Some(c);
                let t = self.cells[c].heat;
                air += t;
                seen += 1.0;
                if t > warmest {
                    (warmest, spot) = (t, Some(c));
                }
            }
            let Some(spot) = spot else { continue };
            let air = 0.4 * air / seen + 0.6 * warmest;
            let t = self.heat[i];
            if air < 60.0 && t < 60.0 && !self.lit[i] {
                continue;
            }
            // sheets in front of it take the heat first
            let (mut shield, mut behind) = (0.0f32, 0.0f32);
            for &c in &self.covers[i] {
                if !w.gone[c as usize] && w.stands(c) && self.burn[c as usize] < 0.95 {
                    shield += 1.0;
                    behind += self.heat[c as usize];
                }
            }
            let bare = if self.covers[i].is_empty() || outside != 0.0 { 1.0 } else { 1.0 - shield / self.covers[i].len() as f32 };
            let radiant = 5.7e-8 * 0.8 * ((air + 273.0) + (t + 273.0)) * ((air + 273.0).powi(2) + (t + 273.0).powi(2));
            let skin = h[thin].min(0.006) * m.density * m.capacity;
            let into = (25.0 + radiant) * bare;
            let slow = if shield > 0.0 { 2.0 } else { 0.0 };
            let goal = if into + slow > 0.0 { (into * air + slow * behind / shield.max(1.0)) / (into + slow) } else { t };
            let own = if self.lit[i] { 260.0 } else { 0.0 };
            let mut now = t + (goal + own - t) * (1.0 - (-(into + slow) * dt / skin).exp());
            // plaster holds water, which has to boil off before it gets hotter
            if matches!(p.material, Material::Drywall | Material::CeilingTile) && self.burn[i] < 0.5 {
                now = now.min(110.0);
                if air > 180.0 {
                    self.burn[i] += dt * (air - 100.0) / 900.0 / (h[thin] * 2.0 * 45_000.0);
                }
            } else if matches!(p.material, Material::Drywall | Material::CeilingTile) {
                self.burn[i] = (self.burn[i] + dt * (air - 100.0).max(0.0) / 900.0 / (h[thin] * 2.0 * 60_000.0)).min(1.0);
                if self.burn[i] >= 1.0 {
                    fall.push(i as u32);
                }
            }
            self.heat[i] = now;
            let can = m.ignition.is_finite();
            if can && !self.lit[i] && now > m.ignition && self.burn[i] < 0.98 && bare > 0.0 {
                self.lit[i] = true;
            }
            if self.lit[i] {
                let oxygen = self.cells[spot].oxygen;
                if oxygen < 0.08 && now < m.ignition + 150.0 {
                    self.lit[i] = false;
                    continue;
                }
                let area = 8.0 * (h.x * h.y + h.y * h.z + h.z * h.x) * bare.max(0.15);
                // kg a second from each square metre; what is light goes quickly, thick wood slowly
                let depth = h[thin].max(0.0015);
                let flux = (0.011 + 0.018 * ((now - 300.0) / 700.0).clamp(0.0, 1.0)) * oxygen.sqrt();
                let rate = flux / m.density;
                self.burn[i] = (self.burn[i] + dt * rate / depth).min(1.0);
                let power = (area * flux * m.heat * 1000.0).min(500.0) * (1.0 - 0.7 * self.burn[i]);
                let n = spots.iter().flatten().count() as f32;
                for &c in spots.iter().flatten() {
                    if !self.source_seen[c] {
                        self.source_seen[c] = true;
                        self.dirty_sources.push(c as u32);
                    }
                    let s = &mut self.source[c];
                    s.heat += power / n;
                    s.oxygen += power / n;
                    s.smoke += power / n * if m.heat > 19.0 { 3.0 } else { 1.0 };
                }
                if power > 0.4 {
                    let k = (self.step as usize / EVERY as usize + i) % 6;
                    let along = [-0.8, -0.4, 0.0, 0.4, 0.8, 0.2][k];
                    let mut v = Vec3::ZERO;
                    v[long] = h[long] * along;
                    self.flames.push(Flame { at: p.center + p.rotation * v, part: i as u32, power });
                }
                if self.burn[i] >= 1.0 {
                    ash.push(i as u32);
                }
            }
            // what is left to carry with
            let left = if can {
                (1.0 - 1.15 * self.burn[i]).max(0.0).powf(1.6)
            } else if m.softens < 1.0e4 {
                1.0 / (1.0 + ((now / m.softens).powi(6)))
            } else {
                1.0
            };
            if left < 0.97 {
                w.weaken(i as u32, left);
                if left < 0.12 {
                    fall.push(i as u32);
                }
            }
        }
        for i in fall {
            w.drop_part(i);
        }
        for i in ash {
            self.lit[i as usize] = false;
            w.burn_away(i);
        }
        for _ in 0..3 {
            self.flow();
        }
        self.ms = clock.elapsed().as_secs_f32() * 1000.0;
        true
    }

    /// Hot air rises, spreads under ceilings and draws fresh air in below.
    fn flow(&mut self) {
        let nx = self.n.x as usize;
        let ny = self.n.y as usize;
        let nz = self.n.z as usize;
        let sy = nx;
        let sz = nx * ny;
        let step = [1usize, sy, sz];
        let mix = |a: f32, b: f32| a + (b - a) * 0.6;
        let is_fresh = |c: Cell| c.heat == AIR && c.smoke == 0.0 && c.oxygen == 1.0;

        for z in 0..nz {
            let z_edge = z == 0 || z == nz - 1;
            let z_off = z * sz;
            for y in 0..ny {
                let y_edge = y == 0 || y == ny - 1;
                let yz_off = z_off + y * sy;
                if !z_edge && !y_edge && nx > 2 {
                    // Boundary x = 0 and x = nx - 1 use the general branch; interior skips bounds checks.
                    self.flow_cell(IVec3::new(0, y as i32, z as i32), yz_off, &step);
                    for x in 1..(nx - 1) {
                        let k = yz_off + x;
                        let own = self.cells[k];
                        let s = self.source[k];
                        let (c_xm, c_xp) = (self.cells[k - 1], self.cells[k + 1]);
                        let (c_ym, c_yp) = (self.cells[k - sy], self.cells[k + sy]);
                        let (c_zm, c_zp) = (self.cells[k - sz], self.cells[k + sz]);
                        if s.heat == 0.0
                            && s.smoke == 0.0
                            && s.oxygen == 0.0
                            && is_fresh(own)
                            && is_fresh(c_xm)
                            && is_fresh(c_xp)
                            && is_fresh(c_ym)
                            && is_fresh(c_yp)
                            && is_fresh(c_zm)
                            && is_fresh(c_zp)
                            && (self.walls[k * 3] == 0
                                || self.walls[(k + 1) * 3] == 0
                                || self.walls[k * 3 + 1] == 0
                                || self.walls[(k + sy) * 3 + 1] == 0
                                || self.walls[k * 3 + 2] == 0
                                || self.walls[(k + sz) * 3 + 2] == 0)
                        {
                            continue;
                        }
                        let (mut sum, mut t, mut m, mut o, mut closed) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for (other, w_idx, g_kind) in [
                            (c_xm, k * 3, 0u8),
                            (c_xp, (k + 1) * 3, 0),
                            (c_ym, k * 3 + 1, 0),
                            (c_yp, (k + sy) * 3 + 1, 0),
                            (c_zm, k * 3 + 2, 1),
                            (c_zp, (k + sz) * 3 + 2, 2),
                        ] {
                            if self.walls[w_idx] != 0 {
                                closed += 1.0;
                                continue;
                            }
                            let g = match g_kind {
                                1 => 0.05 + 0.012 * (other.heat - own.heat).max(0.0).sqrt(),
                                2 => 0.015,
                                _ => 0.045,
                            };
                            sum += g;
                            t += g * other.heat;
                            m += g * other.smoke;
                            o += g * other.oxygen;
                        }
                        let loss = 0.0005 + 0.0025 * closed + 0.02 * ((own.heat - 500.0) / 500.0).clamp(0.0, 3.0);
                        let to = Cell {
                            heat: ((t + loss * AIR + s.heat) / (sum + loss)).min(1250.0),
                            smoke: ((m + s.smoke * 0.004) / (sum + 0.004)).min(3.0),
                            oxygen: if sum > 0.0 { ((o - s.oxygen * 0.00035) / sum).clamp(0.0, 1.0) } else { own.oxygen * 0.98 },
                        };
                        self.cells[k] = Cell { heat: mix(own.heat, to.heat), smoke: mix(own.smoke, to.smoke), oxygen: mix(own.oxygen, to.oxygen) };
                    }
                    self.flow_cell(IVec3::new((nx - 1) as i32, y as i32, z as i32), yz_off + nx - 1, &step);
                } else {
                    for x in 0..nx {
                        self.flow_cell(IVec3::new(x as i32, y as i32, z as i32), yz_off + x, &step);
                    }
                }
            }
        }
    }

    #[inline]
    fn flow_cell(&mut self, c: IVec3, k: usize, step: &[usize; 3]) {
        let own = self.cells[k];
        let s = self.source[k];
        let (mut sum, mut t, mut m, mut o) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut closed = 0.0;
        for (f, d) in FACES.into_iter().enumerate() {
            let axis = f / 2;
            let edge = if f % 2 == 0 { c[axis] == 0 } else { c[axis] == self.n[axis] - 1 };
            let (other, open) = if edge {
                (FRESH, d != IVec3::NEG_Z)
            } else {
                let j = if f % 2 == 0 { k - step[axis] } else { k + step[axis] };
                (self.cells[j], self.walls[k.max(j) * 3 + axis] == 0)
            };
            if !open {
                closed += 1.0;
                continue;
            }
            let g = match d {
                IVec3::NEG_Z => 0.05 + 0.012 * (other.heat - own.heat).max(0.0).sqrt(),
                IVec3::Z => 0.015,
                _ => 0.045,
            };
            sum += g;
            t += g * other.heat;
            m += g * other.smoke;
            o += g * other.oxygen;
        }
        let loss = 0.0005 + 0.0025 * closed + 0.02 * ((own.heat - 500.0) / 500.0).clamp(0.0, 3.0);
        let to = Cell {
            heat: ((t + loss * AIR + s.heat) / (sum + loss)).min(1250.0),
            smoke: ((m + s.smoke * 0.004) / (sum + 0.004)).min(3.0),
            oxygen: if sum > 0.0 { ((o - s.oxygen * 0.00035) / sum).clamp(0.0, 1.0) } else { own.oxygen * 0.98 },
        };
        let mix = |a: f32, b: f32| a + (b - a) * 0.6;
        self.cells[k] = Cell { heat: mix(own.heat, to.heat), smoke: mix(own.smoke, to.smoke), oxygen: mix(own.oxygen, to.oxygen) };
    }

    /// Mean air temperature under the ceiling of a box, C.
    #[must_use]
    pub fn room(&self, lo: Vec3, hi: Vec3) -> f32 {
        let mid = (lo + hi) * 0.5;
        let z = hi.z - 0.3;
        let at = |x: f32, y: f32| self.air(Vec3::new(mid.x + (hi.x - lo.x) * 0.25 * x, mid.y + (hi.y - lo.y) * 0.25 * y, z));
        (at(-1.0, -1.0) + at(1.0, -1.0) + at(-1.0, 1.0) + at(1.0, 1.0)) * 0.25
    }
}
