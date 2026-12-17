// SPDX-License-Identifier: GPL-3.0-only
//! Integer reference for a cardinal-input slice of TempleWalk::step
//! (foreplay-player/src/hydration/temple.rs). Kept independent of std so that
//! the same Rust file can be compiled for other CPU architectures.
//!
//! Lengths are millimetres. Header = X/Y/Z, distance per tick, stride,
//! support tolerance, eye height, box count. Each solid occupies seven
//! words (min XYZ, max XYZ, timber flag). The last 1000 words are buttons.
//! Axis-aligned inputs give an exact segment vs AABB overlap test.
//! The course is flat. A height change is a step, not a sloped surface.

pub const TICKS: usize = 1000;
pub const KEYS: usize = 2048 - TICKS;
pub const BOX_LIMIT: usize = (KEYS - 8) / 7;

pub fn replay(input: &[i32; 2048], output: &mut [i32; 8000]) {
    let (mut x, mut y, mut z) = (input[0], input[1], input[2]);
    let distance = input[3];
    let mut stride = 0;
    let (mut wood, mut stone, mut walls, mut drops) = (0, 0, 0, 0);
    let count = (input[7] as usize).min(BOX_LIMIT);
    for tick in 0..TICKS {
        let key = input[KEYS + tick];
        let nx = x + match key {
            2 => -distance,
            4 => distance,
            _ => 0,
        };
        let nz = z + match key {
            1 => -distance,
            3 => distance,
            _ => 0,
        };
        let mut wall = false;
        let mut floor = None;
        let mut timber = false;
        let eye = y + input[6];
        for b in 0..count {
            let i = 8 + b * 7;
            let (x0, y0, z0) = (input[i], input[i + 1], input[i + 2]);
            let (x1, y1, z1) = (input[i + 3], input[i + 4], input[i + 5]);
            wall |= eye >= y0
                && eye <= y1
                && x.max(nx) >= x0
                && x.min(nx) <= x1
                && z.max(nz) >= z0
                && z.min(nz) <= z1;
            if nx >= x0
                && nx <= x1
                && nz >= z0
                && nz <= z1
                && y1 >= y - input[5]
                && y1 <= y + input[5]
                && floor.is_none_or(|h| y1 > h)
            {
                floor = Some(y1);
                timber = input[i + 6] != 0;
            }
        }
        if wall {
            walls += 1;
        } else if let Some(height) = floor {
            if nx != x || nz != z {
                stride += distance;
            }
            (x, y, z) = (nx, height, nz);
            if stride >= input[4] {
                stride -= input[4];
                if timber {
                    wood += 1;
                } else {
                    stone += 1;
                }
            }
        } else {
            drops += 1;
        }
        let j = tick * 8;
        output[j] = x;
        output[j + 1] = y;
        output[j + 2] = z;
        output[j + 3] = stride;
        output[j + 4] = wood;
        output[j + 5] = stone;
        output[j + 6] = walls;
        output[j + 7] = drops;
    }
}
