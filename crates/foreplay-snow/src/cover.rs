//! Snow over a whole mountain. [`crate::field::Field`] holds every cell of one square; this holds only
//! the tiles that somebody has been to, and asks the land for the rest. The laws are the same: a column
//! of depth and density, pressed until it carries, and no kilogram without an owner.
use crate::util::*;
use std::collections::BTreeMap;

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
        if kpa <= 0.0 {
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
    26.0 * (rho.min(HARDEST) / 180.0).dpowf(if rho < 180.0 { 3.8 } else { 3.2 })
}

/// The density that carries a pressure: the inverse of [`strength`].
#[must_use]
pub fn packs_to(kpa: f32) -> f32 {
    let p = kpa.max(0.02) / 26.0;
    (180.0 * p.dpowf(if p < 1.0 { 1.0 / 3.8 } else { 1.0 / 3.2 })).min(HARDEST)
}

/// The mountain as nobody has touched it yet.
pub trait Land: Sync {
    fn column(&self, x: f32, z: f32) -> Column;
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
}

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
        let (gx, gz) = (x / self.cell, z / self.cell);
        let (i, j) = (gx.floor(), gz.floor());
        let ((a, _), (b, _)) = (Self::split(i as i32), Self::split(j as i32));
        let (c, _) = Self::split(i as i32 + 1);
        let (d, _) = Self::split(j as i32 + 1);
        if ![(a, b), (c, b), (a, d), (c, d)]
            .iter()
            .any(|k| self.tiles.contains_key(k))
        {
            return land.column(x, z);
        }
        let (u, v) = (gx - i, gz - j);
        let at = |p: i32, q: i32| self.cell_at(land, i as i32 + p, j as i32 + q);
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
        mix(mix(at(0, 0), at(1, 0), u), mix(at(0, 1), at(1, 1), u), v)
    }
    pub fn top(&self, land: &impl Land, x: f32, z: f32) -> f32 {
        self.column(land, x, z).top()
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
                version: 0,
                awake: false,
            };
            for v in 0..SIDE as i32 {
                for u in 0..SIDE as i32 {
                    let c = land.column(
                        (a * SIDE as i32 + u) as f32 * cell,
                        (b * SIDE as i32 + v) as f32 * cell,
                    );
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
            t.awake |= c.loose > 0.05;
        }
    }

    /// Cells a plank lies on, with how much of each it covers and how far to the left of its middle it is.
    fn under(&self, p: &Plank) -> Vec<(i32, i32, f32, f32)> {
        let r = p.half + p.wide + self.cell;
        let range = |m: f32| {
            (
                ((m - r) / self.cell).floor() as i32,
                ((m + r) / self.cell).ceil() as i32,
            )
        };
        let ((i0, i1), (j0, j1)) = (range(p.x), range(p.z));
        let mut out = vec![];
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (dx, dz) = (i as f32 * self.cell - p.x, j as f32 * self.cell - p.z);
                let a = dx * p.along.0 + dz * p.along.1;
                // left of +z is +x
                let b = dx * p.along.1 - dz * p.along.0;
                let far = (a.abs() - p.half).max(b.abs() - p.wide);
                let share = clamp(0.5 - far / self.cell, 0.0, 1.0);
                if share > 0.0 {
                    out.push((i, j, share, b));
                }
            }
        }
        out
    }

    /// Press a plank into the snow with a pressure (kPa). Packs, never removes.
    pub fn press(&mut self, land: &impl Land, p: &Plank, kpa: f32) {
        for (i, j, share, _) in self.under(p) {
            self.edit(land, i, j, |c| {
                let to = lerp(c.top(), c.under(kpa), share) - c.bed;
                if to < c.depth - 1e-5 && to > 1e-4 {
                    c.rho *= c.depth / to;
                    c.depth = to;
                    c.loose *= 1.0 - 0.7 * share;
                }
            });
        }
    }

    /// Treads the snow under a plank down to a plane: how high it is at the plank's middle, and how much it
    /// rises for each metre of x and of z. Where the snow lies lower already it stays.
    pub fn tread(&mut self, land: &impl Land, p: &Plank, high: f32, (rx, rz): (f32, f32)) {
        let cell = self.cell;
        for (i, j, share, _) in self.under(p) {
            let plane = high + rx * (i as f32 * cell - p.x) + rz * (j as f32 * cell - p.z);
            self.edit(land, i, j, |c| {
                // Nobody treads snow harder than old firn.
                let least = c.bed + c.depth * (c.rho / 550.0).min(1.0);
                let to = lerp(c.top(), plane.max(least).min(c.top()), share) - c.bed;
                if to < c.depth - 1e-5 && to > 1e-4 {
                    c.rho *= c.depth / to;
                    c.depth = to;
                    c.loose *= 1.0 - 0.7 * share;
                }
            });
        }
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
        let area = self.cell * self.cell;
        let mut off = 0.0;
        for (i, j, share, _) in self.under(p) {
            self.edit(land, i, j, |c| {
                let cut = (deep * share).min(c.depth);
                off += cut * c.rho * area;
                c.depth -= cut;
                c.loose = c.loose.max(0.3 * share);
            });
        }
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

    /// Lay `kg` of loose snow of a density down over a plank's outline.
    pub fn lay(&mut self, land: &impl Land, p: &Plank, kg: f32, rho: f32) {
        if kg <= 0.0 {
            return;
        }
        let on = self.under(p);
        let whole: f32 = on.iter().map(|c| c.2).sum();
        if whole <= 0.0 {
            return;
        }
        let area = self.cell * self.cell;
        for (i, j, share, _) in on {
            let mass = kg * share / whole / area;
            self.edit(land, i, j, |c| {
                let deep = mass / rho;
                let all = c.depth * c.rho + mass;
                c.depth += deep;
                c.rho = all / c.depth.max(1e-6);
                c.loose = c.loose.max(clamp(deep / 0.02, 0.0, 1.0));
            });
        }
    }

    /// Break the snow round a plank's outline, so that it can slide: `much` from 0 to 1, less in some places
    /// than in others.
    pub fn loosen(&mut self, land: &impl Land, p: &Plank, much: f32) {
        for (i, j, share, _) in self.under(p) {
            let uneven = 0.5 + 0.5 * ((i as f32 * 0.61 + j as f32 * 0.37).sin() * (i as f32 * 0.23 - j as f32 * 0.71).cos());
            self.edit(land, i, j, |c| c.loose = c.loose.max(share * much * uneven));
        }
    }

    /// Let loose snow that stands too steep slide, one sweep. Gives back how many tiles still move.
    pub fn settle(&mut self, land: &impl Land) -> usize {
        let list: Vec<(i32, i32)> = self
            .tiles
            .iter()
            .filter(|(_, t)| t.awake)
            .map(|(k, _)| *k)
            .collect();
        let step = REPOSE * self.cell;
        let mut moving = 0;
        for key in list {
            let mut moves: Vec<(i32, i32, i32, i32, f32, f32)> = vec![];
            for v in 0..SIDE as i32 {
                for u in 0..SIDE as i32 {
                    let (i, j) = (key.0 * SIDE as i32 + u, key.1 * SIDE as i32 + v);
                    let t = &self.tiles[&key];
                    let k = v as usize * SIDE + u as usize;
                    let (loose, depth) = (t.loose[k], t.depth[k]);
                    if loose < 0.05 || depth < 1e-3 {
                        continue;
                    }
                    let top = t.bed[k] + depth;
                    // The steepest of the four ways down.
                    let mut low: Option<(i32, i32, f32)> = None;
                    for (p, q) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                        let fall = top - self.cell_at(land, i + p, j + q).top();
                        if fall > low.map_or(step, |l| l.2) {
                            low = Some((i + p, j + q, fall));
                        }
                    }
                    if let Some((a, b, fall)) = low {
                        let go = (0.35 * (fall - step)).min(0.5 * depth) * loose;
                        if go > 2e-4 {
                            moves.push((i, j, a, b, go, t.rho[k]));
                        }
                    }
                }
            }
            if let Some(t) = self.tiles.get_mut(&key) {
                t.awake = !moves.is_empty();
            }
            moving += usize::from(!moves.is_empty());
            for (i, j, a, b, go, rho) in moves {
                self.edit(land, i, j, |c| c.depth -= go);
                self.edit(land, a, b, |c| {
                    let all = c.depth * c.rho + go * rho;
                    c.depth += go;
                    c.rho = all / c.depth;
                    c.loose = c.loose.max(0.5);
                });
            }
        }
        moving
    }

    /// kg of snow in all touched tiles, and what lay there before anybody came.
    pub fn mass(&self, land: &impl Land) -> (f64, f64) {
        let area = f64::from(self.cell * self.cell);
        let (mut now, mut was) = (0.0, 0.0);
        for ((a, b), t) in &self.tiles {
            for k in 0..SIDE * SIDE {
                now += f64::from(t.depth[k] * t.rho[k]) * area;
                let (u, v) = ((k % SIDE) as i32, (k / SIDE) as i32);
                let c = land.column(
                    (a * SIDE as i32 + u) as f32 * self.cell,
                    (b * SIDE as i32 + v) as f32 * self.cell,
                );
                was += f64::from(c.depth * c.rho) * area;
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
}
