// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Lists of cells, found by where they are. Clouds of snow ask them millions of times a step, so the numbers are mixed
//! as cheaply as will do, and in the same way each time: the same run comes out twice.

use std::hash::{BuildHasherDefault, Hasher};

pub type Cells<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<Mix>>;
pub type Marks<K> = std::collections::HashSet<K, BuildHasherDefault<Mix>>;

#[derive(Clone, Copy, Debug, Default)]
pub struct Mix(u64);

impl Hasher for Mix {
    fn finish(&self) -> u64 {
        // The table takes both ends of it.
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes.chunks(4) {
            let mut word = [0; 4];
            word[..b.len()].copy_from_slice(b);
            self.write_u32(u32::from_le_bytes(word));
        }
    }
    fn write_u32(&mut self, n: u32) {
        self.0 = (self.0.rotate_left(23) ^ u64::from(n)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    fn write_i32(&mut self, n: i32) {
        self.write_u32(n as u32);
    }
    fn write_usize(&mut self, _: usize) {
        // Only the length of a fixed array: always the same.
    }
}
