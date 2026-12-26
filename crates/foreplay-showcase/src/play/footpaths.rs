//! Ways through the town on foot, between any two places: round houses, walls, pots and tables,
//! through gates and gardens only where that is the only way. The [`NavGraph`] knows the lines
//! of the streets; this knows every half metre between the walls.

use super::rpg::nav::NavGraph;
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::WorldQuery;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Width of a cell, metres.
const CELL: f32 = 0.5;
/// Room a walker needs to each side, metres.
const ROOM: f32 = 0.35;
/// The highest step from one cell to the next, metres.
const STEP: f32 = 0.45;
/// What a metre costs: in the street, close to a wall, and off the street.
const STREET: u8 = 10;
const TIGHT: u8 = 14;
const GARDEN: u8 = 24;

pub struct Footpaths {
    min: Vec2,
    n: usize,
    /// What a metre costs in each cell; 0 = nobody gets through.
    cost: Vec<u8>,
    high: Vec<f32>,
}

impl Footpaths {
    /// All ground within `reach` of `mid`. `square` is open ground that counts as street, `taken`
    /// are things that stand about, each with how wide it is.
    pub fn new(mid: Vec2, reach: f32, square: (Vec2, f32), nav: &NavGraph, world: &dyn WorldQuery, taken: &[(Vec2, f32)]) -> Self {
        let n = (2.0 * reach / CELL).ceil() as usize;
        let mut s = Self { min: mid - Vec2::splat(reach), n, cost: vec![0; n * n], high: vec![0.0; n * n] };
        for i in 0..n * n {
            let p = s.middle(i);
            s.high[i] = nav.stand_height(world, p);
            if world.blocked(Vec3::new(p.x, s.high[i], p.y), ROOM) || taken.iter().any(|(q, r)| q.distance(p) < *r) {
                continue;
            }
            let street = p.distance(square.0) < square.1 || nav.nearest(p, 4.0).is_some();
            s.cost[i] = if street { STREET } else { GARDEN };
        }
        // Only what can be reached from the square: no yard with walls all round.
        let mut open = Vec::from_iter(s.free(square.0 + Vec2::X * 0.4 * square.1));
        let mut reached = vec![false; n * n];
        while let Some(i) = open.pop() {
            if !std::mem::replace(&mut reached[i], true) {
                open.extend((0..8).step_by(2).filter_map(|k| s.next(i, k)).filter(|j| !reached[*j] && s.cost[*j] > 0 && (s.high[*j] - s.high[i]).abs() < STEP));
            }
        }
        for i in (0..n * n).filter(|i| !reached[*i]) {
            s.cost[i] = 0;
        }
        // Nobody brushes along a wall when there is room.
        let tight: Vec<usize> = (0..n * n).filter(|i| s.cost[*i] == STREET && (0..8).any(|k| s.next(*i, k).is_none_or(|j| s.cost[j] == 0))).collect();
        for i in tight {
            s.cost[i] = TIGHT;
        }
        s
    }

    fn middle(&self, i: usize) -> Vec2 {
        self.min + (Vec2::new((i % self.n) as f32, (i / self.n) as f32) + 0.5) * CELL
    }

    fn cell(&self, p: Vec2) -> Option<usize> {
        let q = (p - self.min) / CELL;
        let inside = q.min_element() >= 0.0 && q.max_element() < self.n as f32;
        inside.then(|| q.y as usize * self.n + q.x as usize)
    }

    /// The neighbour of cell `i` in direction `k` of 8; odd ones are diagonal.
    fn next(&self, i: usize, k: usize) -> Option<usize> {
        const WAY: [(i32, i32); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
        let (x, y) = ((i % self.n) as i32 + WAY[k].0, (i / self.n) as i32 + WAY[k].1);
        let n = self.n as i32;
        ((0..n).contains(&x) && (0..n).contains(&y)).then(|| (y * n + x) as usize)
    }

    /// The free cell closest to `p`, at most 3 m off.
    fn free(&self, p: Vec2) -> Option<usize> {
        let mid = self.cell(p)?;
        let (x, y) = ((mid % self.n) as i32, (mid / self.n) as i32);
        let around = (-6..=6).flat_map(|dy| (-6..=6).map(move |dx| (x + dx, y + dy)));
        let n = self.n as i32;
        let cells = around.filter(|(x, y)| (0..n).contains(x) && (0..n).contains(y)).map(|(x, y)| (y * n + x) as usize);
        cells.filter(|i| self.cost[*i] > 0).min_by(|a, b| self.middle(*a).distance_squared(p).total_cmp(&self.middle(*b).distance_squared(p)))
    }

    /// Whether one can go from `a` straight to `b` over ground that costs at most `most`.
    fn straight(&self, a: Vec2, b: Vec2, most: u8) -> bool {
        let steps = (a.distance(b) / 0.2).ceil().max(1.0) as usize;
        let mut last = None;
        (0..=steps).all(|k| {
            let Some(i) = self.cell(a.lerp(b, k as f32 / steps as f32)) else { return false };
            let level = last.is_none_or(|j: usize| (self.high[i] - self.high[j]).abs() < STEP);
            last = Some(i);
            level && (1..=most).contains(&self.cost[i])
        })
    }

    /// Whether nothing stands between `a` and `b`.
    pub fn clear(&self, a: Vec2, b: Vec2) -> bool {
        self.straight(a, b, u8::MAX)
    }

    /// The way from `from` to `to`, both included; `None` when there is none, or one of them is
    /// not on this map.
    pub fn route(&self, from: Vec2, to: Vec2) -> Option<Vec<Vec2>> {
        let (s, e) = (self.free(from)?, self.free(to)?);
        let goal = self.middle(e);
        let least = |i: usize| (self.middle(i).distance(goal) * f32::from(STREET) * 100.0) as u32;
        let mut far = vec![u32::MAX; self.cost.len()];
        let mut came = vec![u32::MAX; self.cost.len()];
        let mut open = BinaryHeap::from([(Reverse(least(s)), s)]);
        far[s] = 0;
        while let Some((Reverse(f), i)) = open.pop() {
            if i == e {
                break;
            }
            if f > far[i].saturating_add(least(i)) {
                continue;
            }
            for k in 0..8 {
                let Some(j) = self.next(i, k).filter(|j| self.cost[*j] > 0 && (self.high[*j] - self.high[i]).abs() < STEP) else { continue };
                // Not round a corner through the wall.
                if k % 2 == 1 && [k - 1, (k + 1) % 8].iter().any(|k| self.next(i, *k).is_none_or(|c| self.cost[c] == 0)) {
                    continue;
                }
                let long = if k % 2 == 1 { std::f32::consts::SQRT_2 * CELL } else { CELL };
                let g = far[i] + (long * 50.0 * (f32::from(self.cost[i]) + f32::from(self.cost[j]))) as u32;
                if g < far[j] {
                    (far[j], came[j]) = (g, i as u32);
                    open.push((Reverse(g + least(j)), j));
                }
            }
        }
        if far[e] == u32::MAX {
            return None;
        }
        let mut cells = vec![e];
        while let Some(&i) = cells.last().filter(|i| **i != s) {
            cells.push(came[i] as usize);
        }
        cells.reverse();
        // As straight as people walk: as far ahead as the ground is no worse than where they are.
        let mut out = vec![from];
        let mut i = 0;
        while i + 1 < cells.len() {
            let a = self.middle(cells[i]);
            let mut j = i + 1;
            let mut worst = self.cost[cells[i]].max(self.cost[cells[j]]);
            for (k, c) in cells.iter().enumerate().skip(i + 2) {
                worst = worst.max(self.cost[*c]);
                if self.middle(*c).distance(a) > 25.0 {
                    break;
                }
                if self.straight(a, self.middle(*c), worst) {
                    j = k;
                }
            }
            out.push(self.middle(cells[j]));
            i = j;
        }
        out.push(to);
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::world::{test_layout, IslandWorld};
    use bevy_math::Vec3Swizzles;

    /// From every front door near the plaza to every tenth other one, and never through a wall.
    #[test]
    fn every_door_is_reached_on_foot() {
        let lay = test_layout();
        let (world, nav) = (IslandWorld::new(lay), NavGraph::build(lay));
        let plaza = lay.town.plaza.xz();
        let t = std::time::Instant::now();
        let paths = Footpaths::new(plaza, 70.0, (plaza, lay.town.plaza_radius), &nav, &world, &[]);
        println!("the map takes {:?}", t.elapsed());
        let step = |d: crate::town::FrontDoor| d.at.xz() + d.out * 0.5;
        let doors: Vec<Vec2> = crate::town::front_doors(lay).into_iter().map(step).filter(|d| d.distance(plaza) < 60.0).collect();
        let (mut ways, mut lost, mut long) = (0, 0, std::time::Duration::ZERO);
        for a in &doors {
            for b in doors.iter().step_by(10) {
                let t = std::time::Instant::now();
                let way = paths.route(*a, *b);
                long = long.max(t.elapsed());
                ways += 1;
                let Some(way) = way else {
                    lost += 1;
                    continue;
                };
                for w in way.windows(2).skip(1).rev().skip(1) {
                    assert!(paths.clear(w[0], w[1]), "{a} to {b}: {w:?}");
                    for k in 0..=20 {
                        let p = w[0].lerp(w[1], k as f32 / 20.0);
                        assert!(!world.blocked(Vec3::new(p.x, nav.stand_height(&world, p), p.y), 0.1), "{a} to {b}: a wall at {p}");
                    }
                }
            }
        }
        println!("{} doors, {ways} ways, {lost} not found, the slowest took {long:?}", doors.len());
        // A few doors open on a yard with walls all round.
        assert!(doors.len() > 60 && lost * 20 < ways);
    }
}
