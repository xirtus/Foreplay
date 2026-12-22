// SPDX-License-Identifier: MPL-2.0
//! Bounded binary worker for scripts/ue_cook_motion.py. One package at a time.
//! Inputs: kind (1 = pose, 2 = scalar, 0 = end), two u32 LE lengths, index,
//! editor package. Output: u32 LE length and bytes, only after parity checks.

use bevy_math::Mat4;
use foreplay_core::mounted_motion::{MountedCurves, MountedMotion};
use std::io::{self, Read, Write};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn pose(index: &[u8], raw: &[u8]) -> Result<Vec<u8>> {
    let out = MountedMotion::cook(index, raw)?;
    for looping in [false, true] {
        let mut a = MountedMotion::load(index, raw, looping)?;
        let mut b = MountedMotion::from_cooked(index, &out, looping)?;
        if a.parents != b.parents
            || a.rest != b.rest
            || a.joint_names != b.joint_names
            || a.duration != b.duration
        {
            return Err("skeleton mismatch".into());
        }
        let mut first = vec![Mat4::IDENTITY; a.parents.len()];
        let mut second = first.clone();
        for phase in [0., 0.097, 0.251, 0.493, 0.755, 0.997, 1., 2.333] {
            for lock in [false, true] {
                a.sample_world(phase * a.duration, lock, &mut first)?;
                b.sample_world(phase * b.duration, lock, &mut second)?;
                if first != second || !second.iter().all(|m| m.is_finite()) {
                    return Err("sample mismatch".into());
                }
            }
        }
    }
    Ok(out)
}

fn curves(index: &[u8], raw: &[u8]) -> Result<Vec<u8>> {
    let out = MountedCurves::cook(index, raw)?;
    let a = MountedCurves::load(index, raw)?;
    let b = MountedCurves::from_cooked(index, &out)?;
    if !a.names().eq(b.names()) || a != b {
        return Err("scalar key mismatch".into());
    }
    Ok(out)
}

fn length(r: &mut impl Read, max: usize) -> io::Result<usize> {
    let mut word = [0; 4];
    r.read_exact(&mut word)?;
    let n = u32::from_le_bytes(word) as usize;
    if !(1..=max).contains(&n) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid length",
        ));
    }
    Ok(n)
}

fn worker(input: &mut impl Read, output: &mut impl Write) -> Result<()> {
    loop {
        let mut kind = [0];
        input.read_exact(&mut kind)?;
        let cook = match kind[0] {
            0 => break,
            1 => pose,
            2 => curves,
            _ => return Err("unknown operation".into()),
        };
        let mut index = vec![0; length(input, 4 << 20)?];
        let mut raw = vec![0; length(input, 128 << 20)?];
        input.read_exact(&mut index)?;
        input.read_exact(&mut raw)?;
        let result = cook(&index, &raw)?;
        output.write_all(&u32::try_from(result.len())?.to_le_bytes())?;
        output.write_all(&result)?;
        output.flush()?;
    }
    Ok(())
}

fn main() -> Result<()> {
    worker(&mut io::stdin().lock(), &mut io::stdout().lock())
}

#[test]
fn protocol_is_framed() {
    let mut out = Vec::new();
    worker(&mut [0].as_slice(), &mut out).unwrap();
    for bytes in [
        vec![],
        vec![1],
        vec![3],
        vec![2, 255, 255, 255, 255],
        vec![1, 1, 0, 0, 0, 1, 0, 0, 0, 1],
    ] {
        assert!(worker(&mut bytes.as_slice(), &mut out).is_err());
    }
    assert!(out.is_empty());
}
