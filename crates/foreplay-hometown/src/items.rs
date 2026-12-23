// SPDX-License-Identifier: MPL-2.0
//! Every item as the few solid pieces it breaks into.

use crate::assembly::Material as M;
use crate::model::{Item, ItemKind as I, mix};
use crate::parts::{BARE, Board, Part, PartKind, Shape};
use bevy_math::{Quat, Vec3};

struct Piece {
    out: Vec<Part>,
    item: Item,
    /// Size of the item.
    w: f32,
    d: f32,
    h: f32,
}

type C = [f32; 3];
const WHITE: C = [0.80, 0.80, 0.78];
const BLACK: C = [0.022, 0.022, 0.025];
const DARK: C = [0.07, 0.07, 0.08];
const GREY: C = [0.42, 0.43, 0.44];
const WOOD: C = [0.36, 0.21, 0.11];
const PALE: C = [0.62, 0.47, 0.30];
const LEAF: C = [0.07, 0.20, 0.05];

impl Piece {
    /// Box from corner to corner; the item's floor point is the origin, front towards -Y.
    fn add(&mut self, m: M, s: Shape, c: C, lo: [f32; 3], hi: [f32; 3]) {
        let (lo, hi) = (Vec3::from(lo), Vec3::from(hi));
        let half = (hi - lo).abs() / 2.0;
        if half.min_element() < 4e-4 {
            return;
        }
        let q = Quat::from_rotation_z(self.item.yaw as f32);
        let o = Vec3::new(self.item.position[0] as f32, self.item.position[1] as f32, self.item.position[2] as f32);
        let seed = (mix(self.item.variant ^ self.out.len() as u64) >> 32) as u32;
        self.out.push(Part {
            kind: PartKind::Item,
            shape: s,
            material: m,
            center: o + q * ((lo + hi) / 2.0),
            rotation: q,
            half,
            board: Board { size: half * 2.0, offset: Vec3::ZERO, seed },
            paint: c,
            ..Default::default()
        });
    }
    fn b(&mut self, m: M, c: C, lo: [f32; 3], hi: [f32; 3]) {
        self.add(m, Shape::Box, c, lo, hi);
    }
    /// Four legs of side `t` up to height `h`.
    fn legs(&mut self, m: M, c: C, t: f32, h: f32, inset: f32) {
        let (x, y) = (self.w / 2.0 - inset, self.d / 2.0 - inset);
        for (a, b) in [(-x, -y), (x - t, -y), (-x, y - t), (x - t, y - t)] {
            self.b(m, c, [a, b, 0.0], [a + t, b + t, h]);
        }
    }
    /// Open cabinet: two sides, back, top, bottom and `n` shelves.
    fn shelves(&mut self, m: M, c: C, n: usize, back: bool) {
        let (x, y, h, t) = (self.w / 2.0, self.d / 2.0, self.h, 0.02);
        self.b(m, c, [-x, -y, 0.0], [-x + t, y, h]);
        self.b(m, c, [x - t, -y, 0.0], [x, y, h]);
        if back {
            self.b(m, c, [-x + t, y - 0.008, 0.0], [x - t, y, h]);
        }
        for i in 0..=n {
            let z = 0.06 + (h - 0.06 - t) * i as f32 / n as f32;
            self.b(m, c, [-x + t, -y, z], [x - t, y - 0.009, z + t]);
        }
    }
    /// Closed carcass with `n` fronts side by side or stacked.
    fn carcass(&mut self, m: M, c: C, front: C, n: usize, stacked: bool, top: f32) {
        let (x, y, h, t) = (self.w / 2.0, self.d / 2.0, top, 0.018);
        let f = -y + 0.02;
        self.b(m, c, [-x, f, 0.0], [-x + t, y, h]);
        self.b(m, c, [x - t, f, 0.0], [x, y, h]);
        self.b(m, c, [-x + t, f, h - t], [x - t, y, h]);
        self.b(m, c, [-x + t, f, 0.05], [x - t, y, 0.05 + t]);
        self.b(m, c, [-x + t, y - 0.006, 0.05 + t], [x - t, y, h - t]);
        for i in 0..n {
            let (a, b) = (i as f32 / n as f32, (i + 1) as f32 / n as f32);
            if stacked {
                self.b(m, front, [-x, -y, 0.06 + (h - 0.06) * a + 0.003], [x, f - 0.001, 0.06 + (h - 0.06) * b]);
                let z = 0.06 + (h - 0.06) * (a + b) / 2.0;
                self.b(M::Steel, GREY, [-0.07, -y - 0.02, z], [0.07, -y - 0.001, z + 0.012]);
            } else {
                self.b(m, front, [-x + self.w * a + 0.002, -y, 0.06], [-x + self.w * b - 0.002, f - 0.001, h]);
                let k = -x + self.w * if i % 2 == 0 && n > 1 { b - 0.05 / self.w } else { a + 0.05 / self.w };
                self.b(M::Steel, GREY, [k - 0.006, -y - 0.02, h * 0.5 - 0.07], [k + 0.006, -y - 0.001, h * 0.5 + 0.07]);
            }
        }
    }
}

/// Splits an item into parts. The item's height must already be above the ground outside.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn item_parts(item: &Item) -> Vec<Part> {
    let mut p = Piece {
        out: Vec::new(),
        item: *item,
        w: item.size[0] as f32,
        d: item.size[1] as f32,
        h: item.size[2] as f32,
    };
    let (w, d, h) = (p.w, p.d, p.h);
    let (x, y) = (w / 2.0, d / 2.0);
    let r = |k: u64| (mix(item.variant ^ (k << 17)) >> 40) as f32 / (1u64 << 24) as f32;
    let wood = if r(1) < 0.5 { WOOD } else { PALE };
    let cloth: C = [[0.10, 0.16, 0.24], [0.33, 0.30, 0.27], [0.36, 0.12, 0.08], [0.15, 0.22, 0.17], [0.45, 0.40, 0.33]][(r(2) * 4.99) as usize];
    use Shape::{Ball, Cushion, Cylinder, Foliage};
    match item.kind {
        I::Box => p.b(M::Paper, [0.45, 0.31, 0.18], [-x, -y, 0.0], [x, y, h]),
        I::Desk | I::DiningTable | I::MeetingTable | I::CoffeeTable | I::WorkBench => {
            let top = if item.kind == I::Desk { 0.028 } else { 0.036 };
            p.b(M::Laminate, wood, [-x, -y, h - top], [0.0, y, h]);
            p.b(M::Laminate, wood, [0.0, -y, h - top], [x, y, h]);
            // same sheet, two halves
            let (seed, size) = (p.out[0].board.seed, Vec3::new(w, d, top));
            for (i, o) in p.out.iter_mut().enumerate() {
                o.board = Board { size, offset: Vec3::new(x * (i as f32 - 0.5), 0.0, 0.0), seed };
            }
            if item.kind == I::Desk {
                p.legs(M::Steel, DARK, 0.045, h - top, 0.02);
                p.b(M::Laminate, wood, [-x + 0.07, y - 0.05, h * 0.45], [x - 0.07, y - 0.035, h - top]);
            } else {
                p.legs(M::Oak, wood, 0.07, h - top, 0.05);
            }
        }
        I::OfficeChair => {
            p.add(M::Fabric, Cushion, DARK, [-x * 0.8, -y * 0.8, 0.44], [x * 0.8, y * 0.7, 0.53]);
            p.add(M::Fabric, Cushion, DARK, [-x * 0.72, y * 0.62, 0.55], [x * 0.72, y * 0.82, h]);
            p.b(M::Plastic, BLACK, [-0.04, y * 0.62, 0.40], [0.04, y * 0.82, 0.55]);
            p.add(M::Steel, Cylinder, GREY, [-0.03, -0.03, 0.10], [0.03, 0.03, 0.44]);
            p.b(M::Plastic, BLACK, [-x, -0.03, 0.05], [x, 0.03, 0.10]);
            p.b(M::Plastic, BLACK, [-0.03, -y, 0.04], [0.03, y, 0.05]);
        }
        I::Chair => {
            p.b(M::Oak, wood, [-x, -y, 0.43], [x, y, 0.46]);
            p.b(M::Oak, wood, [-x, y - 0.03, 0.62], [x, y, h]);
            p.legs(M::Oak, wood, 0.035, 0.43, 0.0);
            p.b(M::Oak, wood, [-x, y - 0.03, 0.46], [-x + 0.035, y, 0.62]);
            p.b(M::Oak, wood, [x - 0.035, y - 0.03, 0.46], [x, y, 0.62]);
        }
        I::Monitor | I::Television => {
            let foot = if item.kind == I::Monitor { 0.10 } else { 0.06 };
            p.b(M::Screen, BLACK, [-x, -0.02, foot], [x, 0.02, h]);
            p.b(M::Plastic, DARK, [-0.03, 0.021, 0.012], [0.03, 0.04, foot + 0.1]);
            p.b(M::Plastic, DARK, [-w * 0.2, -y, 0.0], [w * 0.2, y, 0.012]);
        }
        I::Keyboard => p.b(M::Plastic, DARK, [-x, -y, 0.0], [x, y, h]),
        I::ComputerTower => p.b(M::PaintedMetal, BLACK, [-x, -y, 0.0], [x, y, h]),
        I::Laptop => {
            p.b(M::Aluminium, GREY, [-x, -y, 0.0], [x, y, 0.016]);
            p.b(M::Screen, BLACK, [-x, y - 0.01, 0.016], [x, y, h]);
        }
        I::Bookcase => {
            p.shelves(M::Laminate, wood, 5, true);
            for i in 0..5 {
                let z = 0.06 + (h - 0.08) * i as f32 / 5.0 + 0.021;
                let mut a = -x + 0.03;
                for k in 0..3 {
                    let bw = 0.10 + 0.18 * r(20 + i * 3 + k);
                    if a + bw > x - 0.04 {
                        break;
                    }
                    let c = [0.10 + 0.5 * r(50 + i * 3 + k), 0.08 + 0.3 * r(80 + i * 3 + k), 0.08 + 0.3 * r(110 + i * 3 + k)];
                    p.b(M::Paper, c, [a, -y + 0.06, z], [a + bw, y - 0.05, z + 0.21 + 0.06 * r(140 + i + k)]);
                    a += bw + 0.02;
                }
            }
        }
        I::Shelving => {
            p.shelves(M::PaintedMetal, GREY, 4, false);
            for i in 0..4 {
                let z = 0.06 + (h - 0.08) * i as f32 / 4.0 + 0.021;
                for k in 0..2 {
                    let a = -x + 0.05 + k as f32 * w * 0.48;
                    let c = [0.25 + 0.4 * r(20 + i * 2 + k), 0.2 + 0.35 * r(40 + i * 2 + k), 0.12 + 0.3 * r(60 + i * 2 + k)];
                    p.b(M::Paper, c, [a, -y + 0.04, z], [a + w * 0.40, y - 0.04, z + 0.16 + 0.12 * r(70 + i * 2 + k)]);
                }
            }
        }
        I::FilingCabinet => p.carcass(M::PaintedMetal, GREY, GREY, 4, true, h),
        I::Dresser => p.carcass(M::Laminate, wood, wood, 3, true, h),
        I::Nightstand => p.carcass(M::Laminate, wood, wood, 2, true, h),
        I::MediaUnit => p.carcass(M::Laminate, wood, wood, 3, false, h),
        I::Wardrobe => {
            p.carcass(M::Laminate, wood, wood, 2, false, h);
            p.add(M::Fabric, Cushion, cloth, [-x + 0.1, -y + 0.12, 0.7], [x - 0.1, y - 0.1, h - 0.019]);
        }
        I::Whiteboard => p.b(M::PaintedMetal, WHITE, [-x, -y, 0.0], [x, y, h]),
        I::Sofa | I::Armchair => {
            let a = 0.17;
            p.b(M::Timber, cloth, [-x, -y + 0.05, 0.08], [x, y, 0.27]);
            p.legs(M::Oak, WOOD, 0.05, 0.08, 0.05);
            p.add(M::Fabric, Cushion, cloth, [-x, -y + 0.02, 0.10], [-x + a, y, 0.62]);
            p.add(M::Fabric, Cushion, cloth, [x - a, -y + 0.02, 0.10], [x, y, 0.62]);
            let n = if item.kind == I::Sofa { 2 } else { 1 };
            for i in 0..n {
                let s = (w - 2.0 * a) / n as f32;
                let u = -x + a + s * i as f32;
                p.add(M::Fabric, Cushion, cloth, [u + 0.005, -y, 0.27], [u + s - 0.005, y - 0.24, 0.46]);
                p.add(M::Fabric, Cushion, cloth, [u + 0.005, y - 0.24, 0.27], [u + s - 0.005, y, h]);
            }
        }
        I::Bed => {
            p.b(M::Oak, wood, [-x, -y + 0.02, 0.12], [x, y - 0.05, 0.28]);
            p.b(M::Oak, wood, [-x, y - 0.05, 0.0], [x, y, h + 0.45]);
            p.legs(M::Oak, wood, 0.06, 0.12, 0.05);
            p.add(M::Fabric, Cushion, WHITE, [-x + 0.02, -y, 0.28], [x - 0.02, y - 0.06, 0.52]);
            p.add(M::Fabric, Cushion, cloth, [-x - 0.02, -y - 0.03, 0.44], [x + 0.02, y - 0.65, 0.58]);
            let n = if w > 1.3 { 2 } else { 1 };
            for i in 0..n {
                let s = (w - 0.1) / n as f32;
                let u = -x + 0.05 + s * i as f32;
                p.add(M::Fabric, Cushion, WHITE, [u + 0.02, y - 0.55, 0.52], [u + s - 0.02, y - 0.12, 0.68]);
            }
        }
        I::Lamp => {
            let c = h * 0.72;
            p.add(M::Ceramic, Cylinder, cloth, [-0.06, -0.06, 0.0], [0.06, 0.06, if h > 1.0 { 0.03 } else { c * 0.6 }]);
            p.add(M::Steel, Cylinder, GREY, [-0.01, -0.01, if h > 1.0 { 0.03 } else { c * 0.6 }], [0.01, 0.01, c]);
            p.add(M::Fabric, Cylinder, [0.85, 0.78, 0.62], [-x, -y, c], [x, y, h]);
        }
        I::BaseCabinet => {
            p.carcass(M::Laminate, WHITE, [0.55, 0.60, 0.58], 1, false, h - 0.035);
            p.b(M::Concrete, [0.24, 0.23, 0.22], [-x, -y - 0.02, h - 0.035], [x, y, h]);
        }
        I::WallCabinet => p.carcass(M::Laminate, WHITE, [0.55, 0.60, 0.58], 1, false, h),
        I::Sink => {
            p.b(M::Steel, [0.55, 0.56, 0.57], [-x, -y, 0.0], [x, y, 0.012]);
            p.add(M::Steel, Cylinder, GREY, [-0.015, y - 0.06, 0.012], [0.015, y - 0.03, h]);
            p.add(M::Steel, Cylinder, GREY, [-0.012, y - 0.2, h - 0.02], [0.012, y - 0.061, h]);
        }
        I::Stove => {
            p.b(M::PaintedMetal, GREY, [-x, -y + 0.02, 0.0], [x, y, h - 0.01]);
            p.b(M::Glass, BLACK, [-x + 0.04, -y, 0.2], [x - 0.04, -y + 0.019, h * 0.7]);
            p.b(M::Glass, BLACK, [-x, -y + 0.02, h - 0.01], [x, y, h]);
            p.b(M::Steel, GREY, [-x + 0.06, -y - 0.03, h * 0.66], [x - 0.06, -y - 0.001, h * 0.66 + 0.02]);
        }
        I::Fridge => {
            let c = [0.52, 0.53, 0.54];
            p.b(M::PaintedMetal, c, [-x, -y + 0.05, 0.0], [x, y, h]);
            p.b(M::PaintedMetal, c, [-x, -y, 0.04], [x, -y + 0.049, h * 0.36]);
            p.b(M::PaintedMetal, c, [-x, -y, h * 0.365], [x, -y + 0.049, h]);
            p.b(M::Steel, GREY, [x - 0.07, -y - 0.03, h * 0.45], [x - 0.05, -y - 0.001, h * 0.8]);
        }
        I::Microwave => {
            p.b(M::PaintedMetal, GREY, [-x, -y + 0.02, 0.0], [x, y, h]);
            p.b(M::Glass, BLACK, [-x, -y, 0.01], [x * 0.55, -y + 0.019, h - 0.01]);
        }
        I::Toilet => {
            p.add(M::Ceramic, Cushion, WHITE, [-x * 0.62, -y * 0.35, 0.0], [x * 0.62, y * 0.45, 0.30]);
            p.add(M::Ceramic, Cushion, WHITE, [-x * 0.95, -y, 0.24], [x * 0.95, y * 0.42, 0.40]);
            p.add(M::Plastic, Cylinder, WHITE, [-x * 0.97, -y, 0.40], [x * 0.97, y * 0.42, 0.43]);
            p.b(M::Ceramic, WHITE, [-x * 0.95, y * 0.42, 0.30], [x * 0.95, y, h - 0.03]);
            p.b(M::Ceramic, WHITE, [-x, y * 0.40, h - 0.03], [x, y, h]);
        }
        I::Basin => {
            p.carcass(M::Laminate, WHITE, [0.40, 0.45, 0.46], 2, false, h - 0.06);
            p.add(M::Ceramic, Cushion, WHITE, [-x, -y - 0.01, h - 0.06], [x, y, h]);
            p.add(M::Steel, Cylinder, GREY, [-0.014, y - 0.08, h], [0.014, y - 0.05, h + 0.14]);
        }
        I::Shower => {
            p.b(M::Ceramic, WHITE, [-x, -y, 0.0], [x, y, 0.06]);
            p.b(M::Glass, BARE, [-x, -y, 0.06], [x, -y + 0.008, h - 0.1]);
            p.b(M::Glass, BARE, [x - 0.008, -y + 0.008, 0.06], [x, y, h - 0.1]);
            p.add(M::Steel, Cylinder, GREY, [-0.012, y - 0.04, 0.06], [0.012, y - 0.016, h]);
        }
        I::Bathtub => {
            let t = 0.07;
            p.b(M::Ceramic, WHITE, [-x, -y, 0.0], [x, y, 0.12]);
            p.b(M::Ceramic, WHITE, [-x, -y, 0.12], [x, -y + t, h]);
            p.b(M::Ceramic, WHITE, [-x, y - t, 0.12], [x, y, h]);
            p.b(M::Ceramic, WHITE, [-x, -y + t, 0.12], [-x + t, y - t, h]);
            p.b(M::Ceramic, WHITE, [x - t, -y + t, 0.12], [x, y - t, h]);
        }
        I::ToiletStall => {
            let c = [0.34, 0.40, 0.42];
            p.b(M::Laminate, c, [-x, -y, 0.15], [-x + 0.02, y, h]);
            p.b(M::Laminate, c, [x - 0.02, -y, 0.15], [x, y, h]);
            p.b(M::Laminate, c, [-x + 0.02, -y, 0.15], [x - 0.02, -y + 0.02, h]);
            for a in [-x, x - 0.03] {
                p.b(M::Steel, GREY, [a, -y, 0.0], [a + 0.03, -y + 0.03, 0.15]);
                p.b(M::Steel, GREY, [a, y - 0.03, 0.0], [a + 0.03, y, 0.15]);
            }
        }
        I::Washer => {
            p.b(M::PaintedMetal, WHITE, [-x, -y + 0.02, 0.0], [x, y, h]);
            p.b(M::Glass, BLACK, [-0.17, -y, h * 0.32], [0.17, -y + 0.019, h * 0.32 + 0.34]);
        }
        I::Dishwasher => {
            p.b(M::PaintedMetal, GREY, [-x, -y + 0.02, 0.0], [x, y, h - 0.03]);
            p.b(M::Steel, GREY, [-x, -y, 0.1], [x, -y + 0.019, h - 0.03]);
            p.b(M::Ceramic, [0.6, 0.58, 0.55], [-x, -y, h - 0.03], [x, y, h]);
        }
        I::RangeHood => {
            p.b(M::Steel, GREY, [-x, -y, 0.0], [x, y, 0.07]);
            p.b(M::Steel, GREY, [-0.14, y - 0.26, 0.07], [0.14, y, h]);
        }
        I::KitchenIsland => {
            p.b(M::Laminate, WHITE, [-x + 0.03, -y + 0.28, 0.0], [x - 0.03, y - 0.03, h - 0.03]);
            p.b(M::Ceramic, [0.6, 0.58, 0.55], [-x, -y, h - 0.03], [x, y, h]);
        }
        I::Stool => {
            p.legs(M::Oak, wood, 0.03, h - 0.04, 0.01);
            p.b(M::Oak, wood, [-x, -y, h - 0.04], [x, y, h]);
        }
        I::Fireplace => {
            let brick = [0.33, 0.12, 0.08];
            for a in [-x, 0.45] {
                p.b(M::Brick, brick, [a, -y, 0.0], [a + x - 0.45, y, 0.85]);
            }
            p.b(M::Brick, BLACK, [-0.45, y - 0.10, 0.0], [0.45, y, 0.85]);
            p.b(M::Brick, brick, [-x, -y, 0.85], [x, y, 1.6]);
            p.b(M::Brick, brick, [-x, -y, 1.6], [x, y, h]);
            p.b(M::Oak, wood, [-x - 0.05, -y - 0.16, 1.22], [x + 0.05, -y, 1.28]);
        }
        I::WaterHeater => p.add(M::PaintedMetal, Cylinder, WHITE, [-x, -y, 0.0], [x, y, h]),
        I::ReceptionDesk | I::CashDesk => {
            p.b(M::Laminate, wood, [-x, -y, 0.0], [x, -y + 0.04, h - 0.04]);
            p.b(M::Laminate, wood, [-x, -y + 0.04, 0.0], [-x + 0.04, y, h - 0.04]);
            p.b(M::Laminate, wood, [x - 0.04, -y + 0.04, 0.0], [x, y, h - 0.04]);
            p.b(M::Concrete, [0.6, 0.58, 0.55], [-x, -y, h - 0.04], [x, y, h]);
        }
        I::Plant => {
            let pot = (h * 0.28).min(0.38);
            p.add(M::Ceramic, Cylinder, [0.50, 0.47, 0.43], [-x * 0.62, -y * 0.62, 0.0], [x * 0.62, y * 0.62, pot]);
            p.add(M::Leaf, Foliage, LEAF, [-x, -y, pot], [x, y, h]);
        }
        I::ServerRack => {
            p.b(M::PaintedMetal, BLACK, [-x, -y + 0.03, 0.0], [x, y, h]);
            for i in 0..6 {
                let z = 0.12 + i as f32 * (h - 0.2) / 6.0;
                p.b(M::PaintedMetal, if i % 3 == 2 { GREY } else { DARK }, [-x + 0.03, -y, z], [x - 0.03, -y + 0.029, z + 0.24]);
            }
        }
        I::Books => p.b(M::Paper, [0.15 + 0.4 * r(3), 0.12 + 0.2 * r(4), 0.12 + 0.2 * r(5)], [-x, -y, 0.0], [x, y, h]),
        I::Mug => p.add(M::Ceramic, Cylinder, [0.2 + 0.6 * r(3), 0.2 + 0.5 * r(4), 0.2 + 0.5 * r(5)], [-x, -y, 0.0], [x, y, h]),
        I::Plate => p.add(M::Ceramic, Cylinder, WHITE, [-x, -y, 0.0], [x, y, h]),
        I::Papers => p.b(M::Paper, [0.82, 0.82, 0.80], [-x, -y, 0.0], [x, y, h]),
        I::Rug => p.b(M::Carpet, cloth, [-x, -y, 0.0], [x, y, h]),
        I::Picture => {
            p.b(M::Oak, DARK, [-x, -y, 0.0], [x, y, h]);
            let c = [0.2 + 0.5 * r(3), 0.2 + 0.4 * r(4), 0.25 + 0.4 * r(5)];
            p.b(M::Paper, c, [-x + 0.03, -y - 0.003, 0.03], [x - 0.03, -y - 0.0001, h - 0.03]);
        }
        I::CeilingLight => p.b(M::Plastic, [6.0, 5.8, 5.4], [-x, -y, 0.0], [x, y, h]),
        I::Car => {
            let c = [[0.35, 0.03, 0.03], [0.05, 0.10, 0.25], [0.5, 0.5, 0.5]][(r(3) * 2.99) as usize];
            p.add(M::PaintedMetal, Cushion, c, [-x, -y, 0.25], [x, y, 0.85]);
            p.add(M::Glass, Cushion, BLACK, [-x * 0.86, -y * 0.4, 0.80], [x * 0.86, y * 0.62, h]);
            for (a, b) in [(-x, -y * 0.68), (x - 0.22, -y * 0.68), (-x, y * 0.55), (x - 0.22, y * 0.55)] {
                p.add(M::Plastic, Ball, BLACK, [a, b, 0.0], [a + 0.22, b + 0.62, 0.62]);
            }
        }
    }
    p.out
}
