// SPDX-License-Identifier: MPL-2.0
//! Faceted geometry helpers used by the village and the harbor.
use crate::mesh;
use bevy_math::{Quat, Vec3, vec3};
use foreplay_player::showcase::api::{Item, Shape};
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct Vertex {
    p: [f32; 3],
    n: [i8; 4],
    c: u32,
}
pub(crate) type Batch = Vec<Vertex>;
pub(crate) fn seed(i: u32) -> f32 {
    let mut h = i.wrapping_mul(0x6c8e9cf5);
    h = (h ^ (h >> 13)).wrapping_mul(0x85ebca6b);
    (h ^ (h >> 16)) as f32 / u32::MAX as f32
}
pub(crate) fn face(b: &mut Batch, p: [Vec3; 3], c: u32) {
    let c = match c {
        WOOD | OAK | 0xc8935a => c | 0x06000000,
        CREAM => c | 0x07000000,
        0x867167 | 0x776454 | 0x967963 | 0x648472 => c | 0x08000000,
        0xffc057 => c | 0x09000000,
        _ => c,
    };
    let n = (p[1] - p[0])
        .cross(p[2] - p[0])
        .normalize_or_zero()
        .extend(0.)
        .to_array()
        .map(|a| (127. * a) as i8);
    b.extend(p.map(|v| Vertex {
        p: v.to_array(),
        n,
        c,
    }));
}
pub(crate) fn item(b: &mut Batch, item: Item) {
    mesh::emit(&item, 0., 0., |p, c| face(b, p, c))
}
pub(crate) fn block(b: &mut Batch, p: Vec3, size: Vec3, c: u32) {
    item(b, Item::new(Shape::Box, p, size, c))
}
pub(crate) fn orb(b: &mut Batch, p: Vec3, size: Vec3, c: u32) {
    item(b, Item::new(Shape::Sphere, p, size, c))
}
pub(crate) fn beam(b: &mut Batch, a: Vec3, end: Vec3, w: f32, c: u32) {
    let v = end - a;
    item(
        b,
        Item::new(Shape::Box, (a + end) * 0.5, vec3(w, v.length(), w), c)
            .rotated(Quat::from_rotation_arc(Vec3::Y, v.normalize())),
    )
}
pub(crate) const WOOD: u32 = 0x704034;
pub(crate) const OAK: u32 = 0xb47244;
pub(crate) const CREAM: u32 = 0xffe3ad;
pub(crate) const TEAL: u32 = 0x22606b;
pub(crate) const TILE: u32 = 0xb94432;
pub(crate) const GOLD: u32 = 0xffb62d;
