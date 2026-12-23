// SPDX-License-Identifier: MPL-2.0
//! A worked-out car as bytes, so that only the first start has to work it out.

use super::{Bend, Body, Corner, Door, Frame, Joint, Load, Part, Pattern, Pivot, Skin, Strut};
use crate::kit::{Finish, Trim};
use bevy_math::{Mat3, Vec3};
use std::ops::Range;

/// All that a pattern depends on, besides the car's own file.
const CODE: &[&str] = &[
    include_str!("../live.rs"),
    include_str!("keep.rs"),
    include_str!("balance.rs"),
    include_str!("doors.rs"),
    include_str!("../rig.rs"),
    include_str!("../coarse.rs"),
    include_str!("../kit.rs"),
    include_str!("../shape.rs"),
    include_str!("../works.rs"),
    include_str!("../wedge.rs"),
    include_str!("../outfit.rs"),
    include_str!("../tailor.rs"),
    include_str!("../chassis.rs"),
    include_str!("../running.rs"),
    include_str!("../hardtop.rs"),
    include_str!("../farm.rs"),
    include_str!("../heavy.rs"),
    include_str!("../family.rs"),
    include_str!("../saloon.rs"),
    include_str!("../ranch.rs"),
    include_str!("../vehicle.rs"),
    include_str!("../solver.rs"),
    include_str!("../deck.rs"),
];

fn hash(seed: u64, bytes: &[u8]) -> u64 {
    bytes.chunks(8).fold(seed ^ bytes.len() as u64, |h, c| {
        let w = c.iter().fold(0u64, |w, b| w << 8 | u64::from(*b));
        (h ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29)
    })
}

/// Changes with any code that has a say in what a pattern looks like: put it in the name of a file.
#[must_use]
pub fn key() -> u64 {
    CODE.iter().chain(crate::SOURCES).chain(crate::cycles::SOURCES).fold(1, |h, c| hash(h, c.as_bytes()))
}

trait Kept: Sized {
    fn put(&self, to: &mut Vec<u8>);
    fn take(from: &mut &[u8]) -> Option<Self>;
}

macro_rules! numbers {
    ($($t:ty),*) => {$(impl Kept for $t {
        fn put(&self, to: &mut Vec<u8>) {
            to.extend(self.to_le_bytes());
        }
        fn take(from: &mut &[u8]) -> Option<Self> {
            let (b, rest) = from.split_first_chunk()?;
            *from = rest;
            Some(Self::from_le_bytes(*b))
        }
    })*};
}
numbers!(u8, u32, f32);

macro_rules! fields {
    ($($t:ident { $($f:ident),* })*) => {$(impl Kept for $t {
        fn put(&self, to: &mut Vec<u8>) {
            $(self.$f.put(to);)*
        }
        fn take(from: &mut &[u8]) -> Option<Self> {
            Some(Self { $($f: Kept::take(from)?),* })
        }
    })*};
}
fields! {
    Trim { paint, second, metal, seats, carpet }
    Part { name, finish, mass, body, points, tris, wheel, load }
    Load { middle, spread, held }
    Corner { hub, tyre, wide, rim }
    Pivot { wheel, member, to, at }
    Skin { points, normals, tris, hang }
    Body { from, to, frame, mass, rolls, middle }
    Strut { a, b, long, pull, push }
    Bend { a, b, mid, high, force }
    Joint { a, b, from, to }
    Pattern { name, trim, parts, skin, hubs, tyre, mass, middle, bounds, wheel_body, bodies, nodes, weight, body_of, struts, bends, joints, apart, ring, square, out, core, core_body, doors, corners, pivots, plain }
    Door { name, bodies, pivot, swing, clear, along }
}

impl<T: Kept> Kept for Vec<T> {
    fn put(&self, to: &mut Vec<u8>) {
        (self.len() as u32).put(to);
        self.iter().for_each(|x| x.put(to));
    }
    fn take(from: &mut &[u8]) -> Option<Self> {
        let n = u32::take(from)? as usize;
        // a broken file must not ask for all the memory there is
        let mut v = Self::with_capacity(n.min(from.len()));
        for _ in 0..n {
            v.push(T::take(from)?);
        }
        Some(v)
    }
}

impl<T: Kept, const N: usize> Kept for [T; N] {
    fn put(&self, to: &mut Vec<u8>) {
        self.iter().for_each(|x| x.put(to));
    }
    fn take(from: &mut &[u8]) -> Option<Self> {
        let v: Option<Vec<T>> = (0..N).map(|_| T::take(from)).collect();
        v?.try_into().ok()
    }
}

impl<A: Kept, B: Kept> Kept for (A, B) {
    fn put(&self, to: &mut Vec<u8>) {
        self.0.put(to);
        self.1.put(to);
    }
    fn take(from: &mut &[u8]) -> Option<Self> {
        Some((A::take(from)?, B::take(from)?))
    }
}

impl<A: Kept, B: Kept, C: Kept> Kept for (A, B, C) {
    fn put(&self, to: &mut Vec<u8>) {
        self.0.put(to);
        self.1.put(to);
        self.2.put(to);
    }
    fn take(from: &mut &[u8]) -> Option<Self> {
        Some((A::take(from)?, B::take(from)?, C::take(from)?))
    }
}

impl Kept for Range<u32> {
    fn put(&self, to: &mut Vec<u8>) {
        (self.start, self.end).put(to);
    }
    fn take(from: &mut &[u8]) -> Option<Self> {
        let (a, b) = Kept::take(from)?;
        Some(a..b)
    }
}

impl Kept for Vec3 {
    fn put(&self, to: &mut Vec<u8>) {
        self.to_array().put(to);
    }
    fn take(from: &mut &[u8]) -> Option<Self> {
        <[f32; 3]>::take(from).map(Self::from)
    }
}

impl Kept for Mat3 {
    fn put(&self, to: &mut Vec<u8>) {
        self.to_cols_array().put(to);
    }
    fn take(from: &mut &[u8]) -> Option<Self> {
        <[f32; 9]>::take(from).map(|m| Self::from_cols_array(&m))
    }
}

impl Kept for bool {
    fn put(&self, to: &mut Vec<u8>) {
        u8::from(*self).put(to);
    }
    fn take(from: &mut &[u8]) -> Option<Self> {
        u8::take(from).map(|b| b != 0)
    }
}

impl Kept for Option<u8> {
    fn put(&self, to: &mut Vec<u8>) {
        self.unwrap_or(u8::MAX).put(to);
    }
    fn take(from: &mut &[u8]) -> Option<Self> {
        u8::take(from).map(|b| (b != u8::MAX).then_some(b))
    }
}

impl Kept for String {
    fn put(&self, to: &mut Vec<u8>) {
        self.as_bytes().to_vec().put(to);
    }
    fn take(from: &mut &[u8]) -> Option<Self> {
        Self::from_utf8(Vec::take(from)?).ok()
    }
}

impl Kept for &'static str {
    fn put(&self, to: &mut Vec<u8>) {
        (*self).to_owned().put(to);
    }
    fn take(from: &mut &[u8]) -> Option<Self> {
        let n = String::take(from)?;
        crate::CARS.iter().map(|c| c.name).find(|c| *c == n)
    }
}

impl Kept for Finish {
    fn put(&self, to: &mut Vec<u8>) {
        (*self as u8).put(to);
    }
    fn take(from: &mut &[u8]) -> Option<Self> {
        let k = u8::take(from)?;
        Self::ALL.into_iter().find(|f| *f as u8 == k)
    }
}

impl Kept for Frame {
    fn put(&self, to: &mut Vec<u8>) {
        (*self as u8).put(to);
    }
    fn take(from: &mut &[u8]) -> Option<Self> {
        let k = u8::take(from)?;
        [Self::Sheet, Self::Solid, Self::Glass].into_iter().find(|f| *f as u8 == k)
    }
}

/// Made again when it is wanted, so nothing is written down.
impl Kept for std::sync::OnceLock<Vec<Vec3>> {
    fn put(&self, _: &mut Vec<u8>) {}
    fn take(_: &mut &[u8]) -> Option<Self> {
        Some(Self::new())
    }
}

impl Pattern {
    /// Everything, to be written to a file. See [`key`].
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![];
        self.put(&mut out);
        hash(0, &out).to_le_bytes().into_iter().chain(out).collect()
    }

    /// What [`Pattern::to_bytes`] wrote, or nothing when it is not whole.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let (sum, mut rest) = bytes.split_first_chunk()?;
        if hash(0, rest) != u64::from_le_bytes(*sum) {
            return None;
        }
        let p = Self::take(&mut rest)?;
        rest.is_empty().then_some(p)
    }
}
