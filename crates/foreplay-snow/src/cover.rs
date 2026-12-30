//! Snow over a whole mountain. [`crate::field::Field`] holds every cell of one square; this holds only
//! the tiles that somebody has been to, and asks the land for the rest. The laws are the same: a column
//! of depth and density, pressed until it carries, and no kilogram without an owner.
use crate::util::*;
use std::collections::{BTreeMap, BTreeSet};

/// Cells along the side of a tile.
pub const SIDE: usize = 64;
/// No skier or boot packs snow harder than this; what is left behaves as ground.
const HARDEST: f32 = 620.0;
/// Loose snow stands no steeper than this (tangent of 40 degrees, what fresh piles settle to).
const REPOSE: f32 = 0.84;

/// Snow as it lies over one point: height of what is under it, depth, density, and how freshly broken.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Column {
    pub bed: f32,
    pub depth: f32,
    /// kg/m3
    pub rho: f32,
    /// 0 bonded, 1 just broken
    pub loose: f32,
}

impl Column {
    /// Height of the snow over sea level.
    #[must_use]
    pub fn top(&self) -> f32 {
        self.bed + self.depth
    }
    /// How high the snow still stands under a pressure (kPa): it packs until it is dense enough to carry it.
    #[must_use]
    pub fn under(&self, kpa: f32) -> f32 {
        if !kpa.is_finite() || kpa <= 0.0 {
            return self.top();
        }
        let need = packs_to(kpa);
        self.bed + self.depth * (self.rho / need).min(1.0)
    }
    /// The pressure (kPa) with which it pushes back on something at height `y`. The inverse of [`Column::under`].
    #[must_use]
    pub fn push(&self, y: f32) -> f32 {
        if y >= self.top() {
            return 0.0;
        }
        if self.depth < 1e-3 {
            return (self.bed - y).max(0.0) * 5e4;
        }
        let left = (y - self.bed).max(1e-4);
        let rho = self.rho * self.depth / left;
        // Below the bed there is rock.
        strength(rho) + (rho - HARDEST).max(0.0) * 2.0 + (self.bed - y).max(0.0) * 5e4
    }
}

/// Pressure (kPa) that snow of a density carries. From 180 kg/m3 up it is the same law as
/// [`crate::field::rho_for_pressure`]. That one is drawn through snow that has lain for a while and makes a
/// fresh fall too strong: below 180 this one is steeper, fitted by eye so that somebody who stands still on
/// wide skis in 2 m of 75 kg/m3 sinks to the knee.
#[must_use]
pub fn strength(rho: f32) -> f32 {
    if !rho.is_finite() {
        return 0.0;
    }
    26.0 * (rho.clamp(0.0, HARDEST) / 180.0).dpowf(if rho < 180.0 { 3.8 } else { 3.2 })
}

/// The density that carries a pressure: the inverse of [`strength`].
#[must_use]
pub fn packs_to(kpa: f32) -> f32 {
    if !kpa.is_finite() {
        return if kpa.is_infinite() && kpa.is_sign_positive() {
            HARDEST
        } else {
            packs_to(0.02)
        };
    }
    let p = kpa.max(0.02) / 26.0;
    (180.0 * p.dpowf(if p < 1.0 { 1.0 / 3.8 } else { 1.0 / 3.2 })).min(HARDEST)
}

/// Pressure (kPa) at which snow of a density tears. Jamieson and Johnston (Journal of Glaciology, 1990), new and
/// rounded grains, as given by Schweizer and Jamieson, Snow stability measurements (2004).
#[must_use]
pub fn tears(rho: f32) -> f32 {
    79.7 * (rho.min(HARDEST) / 917.0).dpowf(2.39)
}

/// Pressure (kPa) at which it shears off. Jamieson and Johnston (Annals of Glaciology, 2001), the same grains.
#[must_use]
pub fn shears(rho: f32) -> f32 {
    14.5 * (rho.min(HARDEST) / 917.0).dpowf(1.73)
}

/// Pressure (kPa) at which a roof of this mean density shears off. It lies in layers: at the bottom what fell weeks ago and
/// has settled, on top what fell last. A guess: 300 and 75 kg/m3, common densities of the two.
#[must_use]
pub fn roof_shears(rho: f32) -> f32 {
    const LAYERS: [f32; 2] = [75.0, 300.0];
    let old = (rho - LAYERS[0]) / (LAYERS[1] - LAYERS[0]);
    if (0.0..=1.0).contains(&old) { lerp(shears(LAYERS[0]), shears(LAYERS[1]), old) } else { shears(rho) }
}

/// How far (metres) a roof of snow reaches over a hollow before its own weight tears it: held on both sides, as a beam
/// built in at both ends, and held on one side. Snow shears off along the walls long before it bends through, however thick
/// it lies: at 180 kg/m3 it bridges a gap of 1.2 m and not more.
#[must_use]
pub fn reaches(depth: f32, rho: f32) -> (f32, f32) {
    // Bending: w L2 / 12 and w L2 / 2 over D2 / 6, with w = rho g D.
    let by = tears(rho) * 1e3 * depth / (rho.max(1.0) * 9.81);
    let slips = roof_shears(rho) * 1e3 / (rho.max(1.0) * 9.81);
    ((2.0 * by).sqrt().min(2.0 * slips), (by / 3.0).sqrt().min(slips))
}

/// The mountain as nobody has touched it yet.
pub trait Land: Sync {
    fn column(&self, x: f32, z: f32) -> Column;
    /// Where snow hangs over a hollow, [`Land::column`] is that roof, its `bed` the underside, and this is the ground of
    /// the hollow with the snow that has blown in.
    fn hollow(&self, _x: f32, _z: f32) -> Option<Column> {
        None
    }
}

/// Snow that has lost its hold and falls: hand it to whatever flies.
#[derive(Clone, Copy, Debug)]
pub struct Fall {
    pub x: f32,
    pub z: f32,
    /// Heights between which it hung.
    pub from: f32,
    pub to: f32,
    pub kg: f32,
    pub rho: f32,
}

impl<F: Fn(f32, f32) -> Column + Sync> Land for F {
    fn column(&self, x: f32, z: f32) -> Column {
        self(x, z)
    }
}

/// One square of touched snow.
#[derive(Clone, Debug)]
pub struct Tile {
    pub bed: Vec<f32>,
    pub depth: Vec<f32>,
    pub rho: Vec<f32>,
    pub loose: Vec<f32>,
    /// The ground of hollows that still have their roof; empty where there are none.
    under: Vec<Option<Column>>,
    /// Counts up with every change, so a picture only sends what is new to the graphics card.
    pub version: u32,
    /// Something in it may still slide.
    awake: bool,
}

/// All snow that somebody has touched.
#[derive(Clone, Debug)]
pub struct Cover {
    cell: f32,
    tiles: BTreeMap<(i32, i32), Tile>,
    /// Tiles whose `awake` flag is true, kept in deterministic `BTreeMap` order.
    awake: BTreeSet<(i32, i32)>,
    settle_list: Vec<(i32, i32)>,
    settle_moves: Vec<(i32, i32, i32, i32, f32, f32)>,
    under_buf: Vec<(i32, i32, f32, f32)>,
    /// Whether loose snow falls over edges higher than [`DROPS`], through [`Cover::falls`], and does not slide down them
    /// at once. Whoever turns it on has to take the falls and let them fly.
    pub pours: bool,
    /// What has come loose since somebody last took it.
    pub falls: Vec<Fall>,
}

/// From this height on loose snow falls and does not slide.
const DROPS: f32 = 0.6;
/// Nothing further than this many cells from a hole in a roof can have lost its hold.
const FAR: i32 = 80;

/// A long flat thing on the snow: middle, unit vector along it (x, z), half its length and width.
#[derive(Clone, Copy, Debug)]
pub struct Plank {
    pub x: f32,
    pub z: f32,
    pub along: (f32, f32),
    pub half: f32,
    pub wide: f32,
}

impl Cover {
    #[must_use]
    pub fn new(cell: f32) -> Self {
        Self {
            cell,
            tiles: BTreeMap::new(),
            awake: BTreeSet::new(),
            settle_list: Vec::new(),
            settle_moves: Vec::new(),
            under_buf: Vec::new(),
            pours: false,
            falls: vec![],
        }
    }
    #[must_use]
    pub fn cell(&self) -> f32 {
        self.cell
    }
    pub fn tiles(&self) -> impl Iterator<Item = (&(i32, i32), &Tile)> {
        self.tiles.iter()
    }
    /// Metres along the side of a tile.
    #[must_use]
    pub fn span(&self) -> f32 {
        self.cell * SIDE as f32
    }
    /// Memory the touched snow takes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.tiles.len() * (SIDE * SIDE * 16 + size_of::<Tile>())
    }

    fn split(i: i32) -> (i32, usize) {
        (
            i.div_euclid(SIDE as i32),
            i.rem_euclid(SIDE as i32) as usize,
        )
    }

    fn cell_at(&self, land: &impl Land, i: i32, j: i32) -> Column {
        let ((a, u), (b, v)) = (Self::split(i), Self::split(j));
        match self.tiles.get(&(a, b)) {
            Some(t) => {
                let k = v * SIDE + u;
                Column {
                    bed: t.bed[k],
                    depth: t.depth[k],
                    rho: t.rho[k],
                    loose: t.loose[k],
                }
            }
            None => land.column(i as f32 * self.cell, j as f32 * self.cell),
        }
    }

    /// The snow over a point, between the cells around it.
    pub fn column(&self, land: &impl Land, x: f32, z: f32) -> Column {
        if !(x.is_finite() && z.is_finite() && self.cell > 0.0 && self.cell.is_finite()) {
            return land.column(x, z);
        }
        let (gx, gz) = (x / self.cell, z / self.cell);
        let (i, j) = (gx.floor(), gz.floor());
        let (ii, jj) = (i as i32, j as i32);
        let ((a, u0), (b, v0)) = (Self::split(ii), Self::split(jj));
        let (u, v) = (gx - i, gz - j);
        let mix = |a: Column, b: Column, t: f32| {
            // Weigh the density with the depth, so that a thin hard cell does not count as a deep one.
            let mass = lerp(a.depth * a.rho, b.depth * b.rho, t);
            let depth = lerp(a.depth, b.depth, t);
            Column {
                bed: lerp(a.bed, b.bed, t),
                depth,
                rho: if depth > 1e-4 {
                    mass / depth
                } else {
                    lerp(a.rho, b.rho, t)
                },
                loose: lerp(a.loose, b.loose, t),
            }
        };
        if u0 + 1 < SIDE && v0 + 1 < SIDE {
            let Some(t) = self.tiles.get(&(a, b)) else {
                return land.column(x, z);
            };
            let col = |k: usize| Column {
                bed: t.bed[k],
                depth: t.depth[k],
                rho: t.rho[k],
                loose: t.loose[k],
            };
            let k = v0 * SIDE + u0;
            return mix(mix(col(k), col(k + 1), u), mix(col(k + SIDE), col(k + SIDE + 1), u), v);
        }
        let (c, _) = Self::split(ii + 1);
        let (d, _) = Self::split(jj + 1);
        if ![(a, b), (c, b), (a, d), (c, d)]
            .iter()
            .any(|k| self.tiles.contains_key(k))
        {
            return land.column(x, z);
        }
        let at = |p: i32, q: i32| self.cell_at(land, ii + p, jj + q);
        mix(mix(at(0, 0), at(1, 0), u), mix(at(0, 1), at(1, 1), u), v)
    }
    pub fn top(&self, land: &impl Land, x: f32, z: f32) -> f32 {
        self.column(land, x, z).top()
    }

    /// The ground of a hollow, where its roof still stands.
    pub fn hollow(&self, land: &impl Land, x: f32, z: f32) -> Option<Column> {
        let (i, j) = ((x / self.cell).round() as i32, (z / self.cell).round() as i32);
        let ((a, u), (b, v)) = (Self::split(i), Self::split(j));
        match self.tiles.get(&(a, b)) {
            Some(t) => t.under.get(v * SIDE + u).copied().flatten(),
            None => land.hollow(x, z),
        }
    }

    /// The snow that something at a height meets: in a hollow that is its ground, and not the roof over it.
    pub fn below(&self, land: &impl Land, x: f32, y: f32, z: f32) -> Column {
        let c = self.column(land, x, z);
        // A roof is no rock: what has gone through half of it is under it.
        match self.hollow(land, x, z) {
            Some(low) if y < c.bed => low,
            _ => c,
        }
    }

    fn tile(&mut self, land: &impl Land, a: i32, b: i32) -> &mut Tile {
        let cell = self.cell;
        self.tiles.entry((a, b)).or_insert_with(|| {
            let n = SIDE * SIDE;
            let mut t = Tile {
                bed: Vec::with_capacity(n),
                depth: Vec::with_capacity(n),
                rho: Vec::with_capacity(n),
                loose: Vec::with_capacity(n),
                under: vec![],
                version: 0,
                awake: false,
            };
            for v in 0..SIDE as i32 {
                for u in 0..SIDE as i32 {
                    let (x, z) = ((a * SIDE as i32 + u) as f32 * cell, (b * SIDE as i32 + v) as f32 * cell);
                    let c = land.column(x, z);
                    if let Some(low) = land.hollow(x, z) {
                        t.under.resize(n, None);
                        t.under[t.bed.len()] = Some(low);
                    }
                    t.bed.push(c.bed);
                    t.depth.push(c.depth);
                    t.rho.push(c.rho);
                    t.loose.push(c.loose);
                }
            }
            t
        })
    }

    fn edit(&mut self, land: &impl Land, i: i32, j: i32, f: impl FnOnce(&mut Column)) {
        let ((a, u), (b, v)) = (Self::split(i), Self::split(j));
        let k = v * SIDE + u;
        let wake = {
            let t = self.tile(land, a, b);
            let mut c = Column {
                bed: t.bed[k],
                depth: t.depth[k],
                rho: t.rho[k],
                loose: t.loose[k],
            };
            let was = c;
            f(&mut c);
            if c != was {
                (t.depth[k], t.rho[k], t.loose[k]) = (c.depth, c.rho, c.loose);
                t.version = t.version.wrapping_add(1);
                if c.loose > 0.05 && !t.awake {
                    t.awake = true;
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        if wake {
            self.awake.insert((a, b));
        }
    }

    /// Cells a plank lies on, written into a reusable buffer with coverage and signed lateral offset.
    fn fill_under(cell: f32, p: &Plank, out: &mut Vec<(i32, i32, f32, f32)>) {
        out.clear();
        if !(cell.is_finite()
            && cell > 0.0
            && p.x.is_finite()
            && p.z.is_finite()
            && p.along.0.is_finite()
            && p.along.1.is_finite()
            && p.half.is_finite()
            && p.half >= 0.0
            && p.wide.is_finite()
            && p.wide >= 0.0)
        {
            return;
        }
        let r = p.half + p.wide + cell;
        let range = |m: f32| {
            (
                ((m - r) / cell).floor() as i32,
                ((m + r) / cell).ceil() as i32,
            )
        };
        let ((i0, i1), (j0, j1)) = (range(p.x), range(p.z));
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (dx, dz) = (i as f32 * cell - p.x, j as f32 * cell - p.z);
                let a = dx * p.along.0 + dz * p.along.1;
                // left of +z is +x
                let b = dx * p.along.1 - dz * p.along.0;
                let far = (a.abs() - p.half).max(b.abs() - p.wide);
                let share = clamp(0.5 - far / cell, 0.0, 1.0);
                if share > 0.0 {
                    out.push((i, j, share, b));
                }
            }
        }
    }

    fn is_roof(&self, land: &impl Land, i: i32, j: i32) -> bool {
        let ((a, u), (b, v)) = (Self::split(i), Self::split(j));
        match self.tiles.get(&(a, b)) {
            Some(t) => t.under.get(v * SIDE + u).is_some_and(Option::is_some),
            None => land.hollow(i as f32 * self.cell, j as f32 * self.cell).is_some(),
        }
    }

    /// The roof there comes down.
    fn drop_roof(&mut self, land: &impl Land, i: i32, j: i32) {
        let ((a, u), (b, v)) = (Self::split(i), Self::split(j));
        let k = v * SIDE + u;
        let (cell, area) = (self.cell, self.cell * self.cell);
        let t = self.tile(land, a, b);
        let Some(low) = t.under.get_mut(k).and_then(Option::take) else { return };
        let (bed, depth, rho) = (t.bed[k], t.depth[k], t.rho[k]);
        (t.bed[k], t.depth[k], t.rho[k], t.loose[k]) = (low.bed, low.depth, low.rho, low.loose);
        t.version = t.version.wrapping_add(1);
        self.falls.push(Fall { x: i as f32 * cell, z: j as f32 * cell, from: bed, to: bed + depth, kg: depth * rho * area, rho });
    }

    /// A weight on a roof of snow: the block under it shears out if its rim does not hold it, or all of the roof there from
    /// wall to wall, and then whatever cannot carry itself any more comes down too. Gives back how many cells fell.
    /// [`Cover::press`] asks this by itself; call it for a body as a whole, with all that the snow does to stop it.
    pub fn bears(&mut self, land: &impl Land, p: &Plank, kpa: f32) -> usize {
        if !kpa.is_finite() {
            return 0;
        }
        let area = self.cell * self.cell;
        let mut on_buf = std::mem::take(&mut self.under_buf);
        Self::fill_under(self.cell, p, &mut on_buf);
        let on: Vec<(i32, i32)> = on_buf
            .iter()
            .filter(|c| c.2 > 0.3 && self.is_roof(land, c.0, c.1))
            .map(|c| (c.0, c.1))
            .collect();
        self.under_buf = on_buf;
        let weighs = kpa * area * on.len() as f32;
        if on.is_empty() {
            return 0;
        }
        // The block alone, or with all that lies between it and the walls one way or the other.
        let mut blocks = vec![on.clone()];
        for (p, q) in [(1, 0), (0, 1)] {
            let mut all: std::collections::BTreeSet<(i32, i32)> = on.iter().copied().collect();
            let mut open = false;
            for (i, j) in &on {
                for s in [1, -1] {
                    let far = (1..FAR).find(|k| {
                        let at = (i + s * p * k, j + s * q * k);
                        !all.contains(&at) && (!self.is_roof(land, at.0, at.1) || !all.insert(at))
                    });
                    open |= far.is_none();
                }
            }
            if !open {
                blocks.push(all.into_iter().collect());
            }
        }
        let Some(on) = blocks.into_iter().rfind(|block| {
            let has: std::collections::BTreeSet<_> = block.iter().collect();
            let (mut load, mut holds) = (weighs, 0.0);
            for &(i, j) in block {
                let c = self.cell_at(land, i, j);
                load += c.rho * c.depth * 9.81e-3 * area;
                let rim = [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().filter(|d| {
                    let at = (i + d.0, j + d.1);
                    // Snow is brittle. The roof further along has enough to do with itself, so only the walls count.
                    !has.contains(&at) && (block.len() == on.len() || !self.is_roof(land, at.0, at.1))
                });
                let rim = rim.count();
                holds += roof_shears(c.rho) * c.depth * self.cell * rim as f32;
            }
            load > holds
        }) else {
            return 0;
        };
        for &(i, j) in &on {
            self.drop_roof(land, i, j);
        }
        on.len() + self.sag(land, &on)
    }

    /// Roof near `from` that reaches too far for its strength comes down, and what hung on it.
    fn sag(&mut self, land: &impl Land, from: &[(i32, i32)]) -> usize {
        let mut fell = 0;
        let mut edge: Vec<(i32, i32)> = from.to_vec();
        while !edge.is_empty() {
            let mut ask = std::collections::BTreeSet::new();
            for (i, j) in &edge {
                for (p, q) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    for k in 1..FAR {
                        let at = (i + p * k, j + q * k);
                        if !self.is_roof(land, at.0, at.1) {
                            break;
                        }
                        ask.insert(at);
                    }
                }
            }
            edge = ask.into_iter().filter(|&(i, j)| !self.hangs(land, i, j)).collect();
            for &(i, j) in &edge {
                self.drop_roof(land, i, j);
            }
            fell += edge.len();
        }
        fell
    }

    /// Whether the roof at a cell can carry itself, along x or along z.
    fn hangs(&self, land: &impl Land, i: i32, j: i32) -> bool {
        let c = self.cell_at(land, i, j);
        let (both, one) = reaches(c.depth, c.rho);
        let most = (both / self.cell) as i32 + 1;
        // How far to the end of the roof, and whether something holds it there.
        let end = |p: i32, q: i32| {
            let k = (1..=most).find(|k| !self.is_roof(land, i + p * k, j + q * k)).unwrap_or(most + 1);
            (k, k <= most && self.cell_at(land, i + p * k, j + q * k).top() > c.bed + 0.3 * c.depth)
        };
        [(1, 0), (0, 1)].iter().any(|&(p, q)| {
            let ((a, left), (b, right)) = (end(p, q), end(-p, -q));
            let long = (a + b - 1) as f32 * self.cell;
            match (left, right) {
                (true, true) => long <= both,
                (false, false) => false,
                _ => long <= one,
            }
        })
    }

    /// Press a shared [`foreplay_ground::GroundContact`] event into the snow cover.
    ///
    /// Preserves rounded foot/paw and rectangular tyre footprints via
    /// [`foreplay_ground::GroundContact::weight_at`], while checking roof collapse over
    /// the contact's bounding plank. Ignores zero-load or degenerate-footprint contacts.
    pub fn apply_contact(&mut self, land: &impl Land, contact: &foreplay_ground::GroundContact) {
        let [ax, az] = contact.half;
        if !(ax.is_finite()
            && ax > 0.0
            && az.is_finite()
            && az > 0.0
            && contact.kpa.is_finite()
            && contact.kpa > 0.0
            && contact.at[0].is_finite()
            && contact.at[1].is_finite()
            && contact.heading.is_finite())
        {
            return;
        }
        let plank = Plank {
            x: contact.at[0],
            z: contact.at[1],
            along: (contact.heading.cos(), contact.heading.sin()),
            half: ax,
            wide: az,
        };
        if self.bears(land, &plank, contact.kpa) > 0 {
            self.loosen(land, &Plank { half: plank.half + 0.35, wide: plank.wide + 0.35, ..plank }, 1.0);
            return;
        }
        let cell = self.cell;
        let reach = contact.reach() + cell;
        let range = |m: f32| {
            (
                ((m - reach) / cell).floor() as i32,
                ((m + reach) / cell).ceil() as i32,
            )
        };
        let ((i0, i1), (j0, j1)) = (range(contact.at[0]), range(contact.at[1]));
        for j in j0..=j1 {
            for i in i0..=i1 {
                let share = contact.weight_at(i as f32 * cell, j as f32 * cell);
                if share <= 0.0 {
                    continue;
                }
                self.edit(land, i, j, |c| {
                    let to = lerp(c.top(), c.under(contact.kpa), share) - c.bed;
                    if to < c.depth - 1e-5 && to > 1e-4 {
                        c.rho *= c.depth / to;
                        c.depth = to;
                        c.loose *= 1.0 - 0.7 * share;
                    }
                });
            }
        }
    }

    /// Press a plank into the snow with a pressure (kPa). Packs, never removes. A roof over a hollow may break under it.
    pub fn press(&mut self, land: &impl Land, p: &Plank, kpa: f32) {
        if !kpa.is_finite() || kpa <= 0.0 {
            return;
        }
        if self.bears(land, p, kpa) > 0 {
            self.loosen(land, &Plank { half: p.half + 0.35, wide: p.wide + 0.35, ..*p }, 1.0);
            return;
        }
        let mut buf = std::mem::take(&mut self.under_buf);
        Self::fill_under(self.cell, p, &mut buf);
        for &(i, j, share, _) in &buf {
            self.edit(land, i, j, |c| {
                let to = lerp(c.top(), c.under(kpa), share) - c.bed;
                if to.is_finite() && to < c.depth - 1e-5 && to > 1e-4 {
                    c.rho *= c.depth / to;
                    c.depth = to;
                    c.loose *= 1.0 - 0.7 * share;
                }
            });
        }
        self.under_buf = buf;
    }

    /// Treads the snow under a plank down to a plane: how high it is at the plank's middle, and how much it
    /// rises for each metre of x and of z. Where the snow lies lower already it stays.
    pub fn tread(&mut self, land: &impl Land, p: &Plank, high: f32, (rx, rz): (f32, f32)) {
        if !(high.is_finite() && rx.is_finite() && rz.is_finite()) {
            return;
        }
        let cell = self.cell;
        let mut buf = std::mem::take(&mut self.under_buf);
        Self::fill_under(cell, p, &mut buf);
        for &(i, j, share, _) in &buf {
            let plane = high + rx * (i as f32 * cell - p.x) + rz * (j as f32 * cell - p.z);
            self.edit(land, i, j, |c| {
                // Nobody treads snow harder than old firn.
                let least = c.bed + c.depth * (c.rho / 550.0).min(1.0);
                let to = lerp(c.top(), plane.max(least).min(c.top()), share) - c.bed;
                if to.is_finite() && to < c.depth - 1e-5 && to > 1e-4 {
                    c.rho *= c.depth / to;
                    c.depth = to;
                    c.loose *= 1.0 - 0.7 * share;
                }
            });
        }
        self.under_buf = buf;
    }

    /// Scrape `deep` metres off under a plank that slides sideways, to its left if `left` is above 0. Of the
    /// snow that comes off, `thrown` is given back in kg for the caller to let fly, and the rest is heaped
    /// up beside the plank.
    pub fn scrape(
        &mut self,
        land: &impl Land,
        p: &Plank,
        deep: f32,
        left: f32,
        thrown: f32,
    ) -> f32 {
        if !(deep.is_finite() && deep > 0.0 && left.is_finite() && thrown.is_finite()) {
            return 0.0;
        }
        let area = self.cell * self.cell;
        let mut off = 0.0;
        let mut buf = std::mem::take(&mut self.under_buf);
        Self::fill_under(self.cell, p, &mut buf);
        for &(i, j, share, _) in &buf {
            self.edit(land, i, j, |c| {
                let cut = (deep * share).min(c.depth);
                off += cut * c.rho * area;
                c.depth -= cut;
                c.loose = c.loose.max(0.3 * share);
            });
        }
        self.under_buf = buf;
        let away = left.signum() * (p.wide + 1.6 * self.cell);
        let heap = Plank {
            x: p.x + p.along.1 * away,
            z: p.z - p.along.0 * away,
            wide: 1.2 * self.cell,
            ..*p
        };
        self.lay(land, &heap, off * (1.0 - thrown), 260.0);
        off * thrown
    }

    /// Take the topmost `deep(x, z)` metres off between two corners, as a slab that breaks away does: what stays is as it
    /// was, with a clean edge. Gives back how many kg that were.
    pub fn lift(&mut self, land: &impl Land, from: (f32, f32), to: (f32, f32), deep: impl Fn(f32, f32) -> f32) -> f32 {
        if !(from.0.is_finite() && from.1.is_finite() && to.0.is_finite() && to.1.is_finite()) {
            return 0.0;
        }
        let (cell, mut kg) = (self.cell, 0.0);
        for j in (from.1 / cell).ceil() as i32..=(to.1 / cell).floor() as i32 {
            for i in (from.0 / cell).ceil() as i32..=(to.0 / cell).floor() as i32 {
                let off = deep(i as f32 * cell, j as f32 * cell);
                if off.is_finite() && off > 0.0 {
                    self.edit(land, i, j, |c| {
                        let off = off.min(c.depth);
                        kg += off * c.rho * cell * cell;
                        c.depth -= off;
                    });
                }
            }
        }
        kg
    }

    /// Lay `kg` of loose snow of a density down over a plank's outline.
    pub fn lay(&mut self, land: &impl Land, p: &Plank, kg: f32, rho: f32) {
        if !(kg.is_finite() && kg > 0.0 && rho.is_finite() && rho > 0.0) {
            return;
        }
        let mut buf = std::mem::take(&mut self.under_buf);
        Self::fill_under(self.cell, p, &mut buf);
        let whole: f32 = buf.iter().map(|c| c.2).sum();
        if whole <= 0.0 || !whole.is_finite() {
            self.under_buf = buf;
            return;
        }
        let area = self.cell * self.cell;
        for &(i, j, share, _) in &buf {
            let mass = kg * share / whole / area;
            self.edit(land, i, j, |c| {
                let deep = mass / rho;
                let all = c.depth * c.rho + mass;
                c.depth += deep;
                c.rho = all / c.depth.max(1e-6);
                c.loose = c.loose.max(clamp(deep / 0.02, 0.0, 1.0));
            });
        }
        self.under_buf = buf;
    }

    /// The same for snow that comes to rest at a height: in a hollow it lands on its ground.
    pub fn lay_at(&mut self, land: &impl Land, p: &Plank, kg: f32, rho: f32, y: f32) {
        if !(kg.is_finite() && kg > 0.0 && rho.is_finite() && rho > 0.0 && y.is_finite() && p.x.is_finite() && p.z.is_finite()) {
            return;
        }
        let (i, j) = ((p.x / self.cell).round() as i32, (p.z / self.cell).round() as i32);
        if !self.is_roof(land, i, j) || y > self.cell_at(land, i, j).bed {
            return self.lay(land, p, kg, rho);
        }
        let ((a, u), (b, v)) = (Self::split(i), Self::split(j));
        let deep = kg / rho / (self.cell * self.cell);
        if let Some(Some(c)) = self.tile(land, a, b).under.get_mut(v * SIDE + u) {
            let all = c.depth * c.rho + deep * rho;
            c.depth += deep;
            c.rho = all / c.depth.max(1e-6);
            c.loose = 1.0;
        }
    }

    /// Break the snow round a plank's outline, so that it can slide: `much` from 0 to 1, less in some places
    /// than in others.
    pub fn loosen(&mut self, land: &impl Land, p: &Plank, much: f32) {
        if !much.is_finite() || much <= 0.0 {
            return;
        }
        let mut buf = std::mem::take(&mut self.under_buf);
        Self::fill_under(self.cell, p, &mut buf);
        for &(i, j, share, _) in &buf {
            let uneven = 0.5 + 0.5 * ((i as f32 * 0.61 + j as f32 * 0.37).sin() * (i as f32 * 0.23 - j as f32 * 0.71).cos());
            self.edit(land, i, j, |c| c.loose = c.loose.max(share * much * uneven));
        }
        self.under_buf = buf;
    }

    /// Let loose snow that stands too steep slide, one sweep. Gives back how many tiles still move.
    pub fn settle(&mut self, land: &impl Land) -> usize {
        if self.awake.is_empty() {
            return 0;
        }
        let mut list = std::mem::take(&mut self.settle_list);
        list.clear();
        list.extend(self.awake.iter().copied());
        let mut moves = std::mem::take(&mut self.settle_moves);
        let cell = self.cell;
        let step = REPOSE * cell;
        let side_i = SIDE as i32;
        let mut moving = 0;
        let pours = self.pours;

        for &key in &list {
            moves.clear();
            let (tx, ty) = key;
            let base_i = tx * side_i;
            let base_j = ty * side_i;
            let t = &self.tiles[&key];
            // Pre-fetch the 4 adjacent tiles once so the inner loop performs zero BTreeMap lookups.
            let west = self.tiles.get(&(tx - 1, ty));
            let east = self.tiles.get(&(tx + 1, ty));
            let south = self.tiles.get(&(tx, ty - 1));
            let north = self.tiles.get(&(tx, ty + 1));

            for v in 0..SIDE {
                let row = v * SIDE;
                let j = base_j + v as i32;
                let interior_v = v > 0 && v + 1 < SIDE;
                for u in 0..SIDE {
                    let k = row + u;
                    let (loose, depth) = (t.loose[k], t.depth[k]);
                    if loose < 0.05 || depth < 1e-3 {
                        continue;
                    }
                    let i = base_i + u as i32;
                    let top = t.bed[k] + depth;
                    let mut low: Option<(i32, i32, f32)> = None;
                    let mut consider = |ni: i32, nj: i32, ntop: f32| {
                        let fall = top - ntop;
                        if fall > low.map_or(step, |l| l.2) {
                            low = Some((ni, nj, fall));
                        }
                    };
                    if interior_v && u > 0 && u + 1 < SIDE {
                        consider(i + 1, j, t.bed[k + 1] + t.depth[k + 1]);
                        consider(i - 1, j, t.bed[k - 1] + t.depth[k - 1]);
                        consider(i, j + 1, t.bed[k + SIDE] + t.depth[k + SIDE]);
                        consider(i, j - 1, t.bed[k - SIDE] + t.depth[k - SIDE]);
                    } else {
                        let e_top = if u + 1 < SIDE {
                            t.bed[k + 1] + t.depth[k + 1]
                        } else if let Some(nt) = east {
                            let nk = row;
                            nt.bed[nk] + nt.depth[nk]
                        } else {
                            land.column((i + 1) as f32 * cell, j as f32 * cell).top()
                        };
                        consider(i + 1, j, e_top);

                        let w_top = if u > 0 {
                            t.bed[k - 1] + t.depth[k - 1]
                        } else if let Some(nt) = west {
                            let nk = row + SIDE - 1;
                            nt.bed[nk] + nt.depth[nk]
                        } else {
                            land.column((i - 1) as f32 * cell, j as f32 * cell).top()
                        };
                        consider(i - 1, j, w_top);

                        let n_top = if v + 1 < SIDE {
                            t.bed[k + SIDE] + t.depth[k + SIDE]
                        } else if let Some(nt) = north {
                            nt.bed[u] + nt.depth[u]
                        } else {
                            land.column(i as f32 * cell, (j + 1) as f32 * cell).top()
                        };
                        consider(i, j + 1, n_top);

                        let s_top = if v > 0 {
                            t.bed[k - SIDE] + t.depth[k - SIDE]
                        } else if let Some(nt) = south {
                            let nk = (SIDE - 1) * SIDE + u;
                            nt.bed[nk] + nt.depth[nk]
                        } else {
                            land.column(i as f32 * cell, (j - 1) as f32 * cell).top()
                        };
                        consider(i, j - 1, s_top);
                    }
                    if let Some((a, b, fall)) = low {
                        let go = (0.35 * (fall - step)).min(0.5 * depth) * loose;
                        if go > 2e-4 {
                            moves.push((i, j, a, b, go, t.rho[k]));
                        }
                    }
                }
            }
            let still_awake = !moves.is_empty();
            if let Some(t) = self.tiles.get_mut(&key) {
                t.awake = still_awake;
            }
            if !still_awake {
                self.awake.remove(&key);
                continue;
            }
            moving += 1;
            // Apply moves in exact recorded order; consecutive interior moves reuse one BTreeMap lookup.
            let mut idx = 0;
            while idx < moves.len() {
                if let Some(t) = self.tiles.get_mut(&key) {
                    while idx < moves.len() {
                        let (i, j, a, b, go, rho) = moves[idx];
                        let du = a - base_i;
                        let dv = b - base_j;
                        if du < 0 || du >= side_i || dv < 0 || dv >= side_i {
                            break;
                        }
                        let sk = (j - base_j) as usize * SIDE + (i - base_i) as usize;
                        let dk = dv as usize * SIDE + du as usize;
                        let old_d = t.depth[sk];
                        let new_d = old_d - go;
                        if new_d != old_d {
                            t.depth[sk] = new_d;
                            t.version = t.version.wrapping_add(1);
                        }
                        let from = t.bed[sk] + t.depth[sk];
                        let to = t.bed[dk] + t.depth[dk];
                        if pours && from - to > DROPS {
                            self.falls.push(Fall {
                                x: 0.3 * i as f32 * cell + 0.7 * a as f32 * cell,
                                z: 0.3 * j as f32 * cell + 0.7 * b as f32 * cell,
                                from,
                                to: from + go,
                                kg: go * rho * cell * cell,
                                rho,
                            });
                        } else {
                            let d0 = t.depth[dk];
                            let r0 = t.rho[dk];
                            let l0 = t.loose[dk];
                            let d1 = d0 + go;
                            if d1 > 0.0 && d1.is_finite() {
                                let all = d0 * r0 + go * rho;
                                let r1 = all / d1;
                                let l1 = l0.max(0.5);
                                if d1 != d0 || r1 != r0 || l1 != l0 {
                                    t.depth[dk] = d1;
                                    t.rho[dk] = r1;
                                    t.loose[dk] = l1;
                                    t.version = t.version.wrapping_add(1);
                                }
                            }
                        }
                        idx += 1;
                    }
                }
                if idx < moves.len() {
                    let (i, j, a, b, go, rho) = moves[idx];
                    self.edit(land, i, j, |c| c.depth -= go);
                    let (from, to) = (
                        self.cell_at(land, i, j).top(),
                        self.cell_at(land, a, b).top(),
                    );
                    if pours && from - to > DROPS {
                        self.falls.push(Fall {
                            x: 0.3 * i as f32 * cell + 0.7 * a as f32 * cell,
                            z: 0.3 * j as f32 * cell + 0.7 * b as f32 * cell,
                            from,
                            to: from + go,
                            kg: go * rho * cell * cell,
                            rho,
                        });
                    } else {
                        self.edit(land, a, b, |c| {
                            let all = c.depth * c.rho + go * rho;
                            let d1 = c.depth + go;
                            if d1 > 0.0 && d1.is_finite() {
                                c.depth = d1;
                                c.rho = all / d1;
                                c.loose = c.loose.max(0.5);
                            }
                        });
                    }
                    idx += 1;
                }
            }
        }
        self.settle_list = list;
        self.settle_moves = moves;
        moving
    }

    /// kg of snow in all touched tiles, and what lay there before anybody came.
    /// Roofs and the ground of their hollows both count, and so does what has come loose and nobody has taken yet.
    pub fn mass(&self, land: &impl Land) -> (f64, f64) {
        let area = f64::from(self.cell * self.cell);
        let (mut now, mut was) = (self.falls.iter().map(|f| f64::from(f.kg)).sum::<f64>(), 0.0);
        for ((a, b), t) in &self.tiles {
            for k in 0..SIDE * SIDE {
                let kg = |c: Column| f64::from(c.depth * c.rho) * area;
                now += f64::from(t.depth[k] * t.rho[k]) * area + t.under.get(k).copied().flatten().map_or(0.0, kg);
                let (u, v) = ((k % SIDE) as i32, (k / SIDE) as i32);
                let (x, z) = ((a * SIDE as i32 + u) as f32 * self.cell, (b * SIDE as i32 + v) as f32 * self.cell);
                was += kg(land.column(x, z)) + land.hollow(x, z).map_or(0.0, kg);
            }
        }
        (now, was)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn powder(_: f32, z: f32) -> Column {
        Column {
            bed: -0.5 * z,
            depth: 1.5,
            rho: 80.0,
            loose: 0.0,
        }
    }

    #[test]
    fn snow_pushes_back_as_hard_as_it_was_pressed() {
        let c = powder(0.0, 0.0);
        for kpa in [2.0, 5.0, 28.0, 200.0] {
            let y = c.under(kpa);
            assert!(
                (c.push(y) / kpa - 1.0).abs() < 0.02,
                "{kpa} kPa: {} at {y}",
                c.push(y)
            );
        }
        assert!(c.under(28.0) < c.under(2.6) && c.push(c.top()) == 0.0);
    }

    #[test]
    fn tracks_keep_every_kilogram() {
        let mut s = Cover::new(0.05);
        let mut flown = 0.0f64;
        for n in 0..400 {
            let z = n as f32 * 0.1;
            let p = Plank {
                x: 3.0 * (z * 0.4).sin(),
                z,
                along: (0.0, 1.0),
                half: 0.85,
                wide: 0.055,
            };
            s.press(&powder, &p, 3.0);
            flown += f64::from(s.scrape(&powder, &p, 0.01, 1.0, 0.4));
            s.settle(&powder);
        }
        let (now, was) = s.mass(&powder);
        assert!(
            ((now + flown) / was - 1.0).abs() < 1e-4,
            "{now} + {flown} of {was}"
        );
        assert!(flown > 5.0);
    }

    #[test]
    fn a_second_pass_sinks_less_and_nobody_else_is_touched() {
        let mut s = Cover::new(0.05);
        let p = Plank {
            x: 0.0,
            z: 0.0,
            along: (0.0, 1.0),
            half: 0.85,
            wide: 0.06,
        };
        let new = s.top(&powder, 0.0, 0.0);
        s.press(&powder, &p, 3.0);
        let once = s.top(&powder, 0.0, 0.0);
        s.press(&powder, &p, 3.0);
        let twice = s.top(&powder, 0.0, 0.0);
        assert!(
            new - once > 0.15 && (once - twice).abs() < 0.01,
            "{new} {once} {twice}"
        );
        assert_eq!(s.top(&powder, 40.0, 12.0), powder(40.0, 12.0).top());
    }

    #[test]
    fn a_heap_slides_down_to_its_own_angle() {
        let flat = |_: f32, _: f32| Column {
            bed: 0.0,
            depth: 0.2,
            rho: 300.0,
            loose: 0.0,
        };
        let mut s = Cover::new(0.05);
        s.lay(
            &flat,
            &Plank {
                x: 1.6,
                z: 1.6,
                along: (0.0, 1.0),
                half: 0.1,
                wide: 0.1,
            },
            40.0,
            250.0,
        );
        let high = s.top(&flat, 1.6, 1.6);
        let mut n = 0;
        while s.settle(&flat) > 0 && n < 5000 {
            n += 1;
        }
        let low = s.top(&flat, 1.6, 1.6);
        let steep = (0..60)
            .map(|k| {
                (s.top(&flat, 1.6 + 0.05 * k as f32, 1.6)
                    - s.top(&flat, 1.65 + 0.05 * k as f32, 1.6))
                    / 0.05
            })
            .fold(0.0, f32::max);
        assert!(
            n < 5000 && low < 0.6 * high && steep < 1.05,
            "{high} to {low} in {n}, {steep}"
        );
    }

    /// A crack between two rocks, `wide` metres, five metres deep, under a metre of snow.
    struct Crack(f32);
    impl Land for Crack {
        fn column(&self, _: f32, _: f32) -> Column {
            Column { bed: 0.0, depth: 1.0, rho: 150.0, loose: 0.0 }
        }
        fn hollow(&self, x: f32, _: f32) -> Option<Column> {
            (x.abs() < 0.5 * self.0).then_some(Column { bed: -5.0, depth: 0.4, rho: 90.0, loose: 0.0 })
        }
    }

    #[test]
    fn a_roof_holds_a_hare_and_drops_a_skier() {
        let ski = |half: f32, wide: f32| Plank { x: 0.0, z: 0.0, along: (0.0, 1.0), half, wide };
        let crack = Crack(0.8);
        // 3 kg on four paws.
        let mut s = Cover::new(0.05);
        s.press(&crack, &ski(0.2, 0.08), 0.5);
        assert!(s.falls.is_empty() && s.hollow(&crack, 0.0, 0.0).is_some());
        // Somebody of 85 kg who comes down on it at three times their weight.
        s.pours = true;
        s.press(&crack, &ski(0.9, 0.14), 5.0);
        let kg: f32 = s.falls.iter().map(|f| f.kg).sum();
        println!("{} cells fall, {kg:.0} kg; reaches {:.2?}", s.falls.len(), reaches(1.0, 150.0));
        assert!(kg > 60.0 && s.top(&crack, 0.0, 0.0) < -4.0);
        // Rock carries what lies beside it, and further along the roof still stands.
        assert!(s.top(&crack, 0.8, 0.0) > 0.5 && s.hollow(&crack, 0.0, 3.0).is_some());
        // The rim runs in after it, and no kilogram is lost.
        for _ in 0..200 {
            s.settle(&crack);
        }
        let more: f32 = s.falls.iter().map(|f| f.kg).sum();
        let (now, was) = s.mass(&crack);
        println!("then {more:.0} kg; {now:.1} of {was:.1}");
        assert!(more > 1.1 * kg && (now / was - 1.0).abs() < 1e-3);
    }

    #[test]
    fn cover_apply_contact_compacts_and_ignores_empty() {
        let mut s = Cover::new(0.05);
        let before = s.top(&powder, 0.0, 0.0);
        s.apply_contact(&powder, &foreplay_ground::GroundContact::foot([0.0, 0.0], 0.0, [0.14, 0.05], 0.0));
        s.apply_contact(&powder, &foreplay_ground::GroundContact::foot([0.0, 0.0], 0.0, [0.0, 0.05], 40.0));
        assert_eq!(s.top(&powder, 0.0, 0.0), before);
        s.apply_contact(&powder, &foreplay_ground::GroundContact::foot([0.0, 0.0], 0.4, [0.14, 0.05], 20.0));
        assert!(s.top(&powder, 0.0, 0.0) < before);
    }

    #[test]
    fn cover_apply_contact_preserves_rounded_footprints() {
        let mut s = Cover::new(0.01);
        let center_before = s.cell_at(&powder, 0, 0).top();
        let paw_corner_before = s.cell_at(&powder, 8, 8).top();
        s.apply_contact(&powder, &foreplay_ground::GroundContact::paw([0.0, 0.0], 0.0, 0.1, 20.0));
        assert!(s.cell_at(&powder, 0, 0).top() < center_before);
        // Cell (8, 8) = (0.08, 0.08): u^2 + v^2 = 1.28 >= 1.0, outside the rounded paw outline.
        // Compare against its own baseline because `powder` slopes along z (`bed = -0.5 * z`).
        assert_eq!(s.cell_at(&powder, 8, 8).top(), paw_corner_before);

        let mut foot = Cover::new(0.01);
        let foot_corner_before = foot.cell_at(&powder, 12, 4).top();
        foot.apply_contact(&powder, &foreplay_ground::GroundContact::foot([0.0, 0.0], 0.0, [0.14, 0.05], 20.0));
        assert!(foot.cell_at(&powder, 0, 0).top() < center_before);
        // Cell (12, 4) = (0.12, 0.04): inside bounding rectangle, outside the tapered sole outline.
        assert_eq!(foot.cell_at(&powder, 12, 4).top(), foot_corner_before);
    }

    #[test]
    fn ten_kilometres_of_tracks_fit() {
        let mut s = Cover::new(0.05);
        for n in 0..1000 {
            let z = n as f32;
            for x in [-0.15f32, 0.15] {
                s.press(
                    &powder,
                    &Plank {
                        x: x + 6.0 * (z * 0.2).sin(),
                        z,
                        along: (0.0, 1.0),
                        half: 0.85,
                        wide: 0.055,
                    },
                    3.0,
                );
            }
        }
        let ten = s.bytes() as f64 * 10.0 / 1e6;
        println!("10 km of turns: {ten:.0} MB");
        assert!(ten < 500.0, "{ten}");
    }

    #[test]
    fn bench_cover_settle() {
        use std::time::Instant;
        let flat = |_: f32, _: f32| Column {
            bed: 0.0,
            depth: 0.25,
            rho: 280.0,
            loose: 0.0,
        };
        // Large mountain: 400 touched tiles, 0 awake (quiescent).
        let mut s_big = Cover::new(0.05);
        let p = Plank {
            x: 0.0,
            z: 0.0,
            along: (0.0, 1.0),
            half: 0.3,
            wide: 0.1,
        };
        for ty in 0..20 {
            for tx in 0..20 {
                let q = Plank {
                    x: tx as f32 * 3.2 + 1.0,
                    z: ty as f32 * 3.2 + 1.0,
                    ..p
                };
                s_big.press(&flat, &q, 5.0);
            }
        }
        let t0 = Instant::now();
        let mut moving = 0usize;
        for _ in 0..2000 {
            moving += s_big.settle(&flat);
        }
        let quiescent_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(moving, 0);

        // Active avalanche heap on a 400-tile mountain (1 awake tile initially).
        s_big.lay(
            &flat,
            &Plank {
                x: 1.6,
                z: 1.6,
                along: (0.0, 1.0),
                half: 0.25,
                wide: 0.25,
            },
            80.0,
            250.0,
        );
        let t1 = Instant::now();
        let mut steps = 0usize;
        for _ in 0..250 {
            steps += s_big.settle(&flat);
        }
        let active_ms = t1.elapsed().as_secs_f64() * 1e3;
        assert!(steps > 0);
        println!(
            "[BENCH cover] quiescent_400t_2000={quiescent_ms:.3}ms active_400t_250={active_ms:.3}ms (tile_steps={steps})"
        );
    }

    #[test]
    fn cover_settle_awake_frontier_parity_and_nonfinite_guards() {
        let flat = |_: f32, _: f32| Column {
            bed: 0.0,
            depth: 0.25,
            rho: 260.0,
            loose: 0.0,
        };
        // Deposit across a 4-tile corner so border-crossing moves wake adjacent tiles cleanly.
        let mut s = Cover::new(0.05);
        s.lay(
            &flat,
            &Plank {
                x: 3.2,
                z: 3.2,
                along: (0.0, 1.0),
                half: 0.25,
                wide: 0.25,
            },
            100.0,
            250.0,
        );
        let m0 = s.mass(&flat).0;
        for _ in 0..80 {
            let awake_flag_count = s.tiles.values().filter(|t| t.awake).count();
            assert_eq!(s.awake.len(), awake_flag_count);
            s.settle(&flat);
        }
        let m1 = s.mass(&flat).0;
        assert!((m1 / m0 - 1.0).abs() < 1e-4, "{m0} vs {m1}");

        // Non-finite inputs are clean no-ops and preserve finite columns.
        let before = s.mass(&flat).0;
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let p_bad = Plank {
                x: bad,
                z: 0.0,
                along: (0.0, 1.0),
                half: 0.2,
                wide: 0.1,
            };
            let p_ok = Plank {
                x: 3.2,
                z: 3.2,
                along: (0.0, 1.0),
                half: 0.2,
                wide: 0.1,
            };
            s.press(&flat, &p_bad, 10.0);
            s.press(&flat, &p_ok, bad);
            s.tread(&flat, &p_ok, bad, (0.0, 0.0));
            assert_eq!(s.scrape(&flat, &p_ok, bad, 1.0, 0.5), 0.0);
            assert_eq!(s.lift(&flat, (bad, 0.0), (1.0, 1.0), |_, _| 0.1), 0.0);
            s.lay(&flat, &p_ok, bad, 200.0);
            s.lay_at(&flat, &p_ok, 1.0, bad, 0.0);
            s.loosen(&flat, &p_ok, bad);
            assert!(strength(bad).is_finite());
            assert!(packs_to(bad).is_finite());
            assert!(s.column(&flat, bad, 0.0).top().is_finite());
        }
        assert_eq!(s.mass(&flat).0, before);
        assert!(s.tiles.values().all(|t| {
            t.depth
                .iter()
                .chain(&t.rho)
                .chain(&t.loose)
                .all(|v| v.is_finite())
        }));
    }
}
