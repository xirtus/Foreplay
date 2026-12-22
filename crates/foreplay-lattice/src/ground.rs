// SPDX-License-Identifier: MPL-2.0
//! What a tool needs of the ground it works on. Snow and sand both implement it, so a tool written
//! once (a big rolled ball, a shovel, a block builder) works on either.
use crate::util::{Q, Rng, V3};
use crate::volume::Ball;

/// A heightfield of loose stuff over bedrock, with built volumes on it and balls held or rolled.
/// Masses are kilograms and every call keeps the ground's own books.
pub trait Ground {
    /// Height of the top at (x, z).
    fn surf(&self, x: f32, z: f32) -> f32;
    /// Loose stuff above bedrock at (x, z).
    fn depth(&self, x: f32, z: f32) -> f32;
    /// How well it packs into a ball at (x, z), 0 (powder, dry sand) to 1 (packing snow, damp sand).
    fn packs(&self, x: f32, z: f32) -> f32;
    /// Take an ellipsoid of radii (rx, ry, rz) centred at (x, y, z), turned by `yaw`; returns kg.
    fn carve(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        rx: f32,
        ry: f32,
        rz: f32,
        yaw: f32,
        rough: f32,
    ) -> f32;
    /// Take a strip `hw` either side and `hl` along `yaw`, down to `ybot`; returns kg.
    fn carve_strip(
        &mut self,
        x: f32,
        z: f32,
        yaw: f32,
        hw: f32,
        hl: f32,
        ybot: f32,
        wander: f32,
    ) -> f32;
    /// Let `kg` fall loose over sx by sz around (x, z).
    fn spill(&mut self, x: f32, z: f32, kg: f32, sx: f32, sz: f32);
    /// Press a disc of radius `r` with `kpa` of load, flattening by `flat` 0..1; returns how far it sank.
    fn press(&mut self, x: f32, z: f32, r: f32, kpa: f32, flat: f32) -> f32;
    /// Push stuff aside along a-b, as a blade or a ball's shoulder; returns kg moved.
    fn plough(
        &mut self,
        a: (f32, f32),
        b: (f32, f32),
        r: f32,
        ybot: f32,
        ahead: f32,
        spray: f32,
        up: f32,
        dt: f32,
    ) -> f32;
    /// Ball slot `i` (hands, rolled balls, a shovel's load).
    fn ball(&self, i: usize) -> &Ball;
    fn ball_mut(&mut self, i: usize) -> &mut Ball;
    /// Mesh ball `i` again after it changed.
    fn ball_mesh(&mut self, i: usize);
    /// Leave ball `i` as built stuff at `p`, turned by `q`; returns the kg that went in.
    fn build_ball(&mut self, i: usize, p: V3, q: Q, k: f32) -> f32;
    /// The ground's own random source, so a run is the same every time.
    fn rng(&mut self) -> &mut Rng;
}
