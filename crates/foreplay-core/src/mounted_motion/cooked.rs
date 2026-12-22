// SPDX-License-Identifier: MPL-2.0
//! Native clip packets for local builds. The source reader converts axes,
//! scale and Euler rotations once. Store the resulting joint-local floats
//! without quantization. A shared tick interval and a constant channel each
//! take one record. Reconstruct the ordinary validated SparseClip at runtime.
use super::*;

const MAGIC: &[u8; 8] = b"FPPOSE01";
const CURVES: &[u8; 8] = b"FPCTRL01";
const LIMIT: usize = 64 << 20;
const UNIFORM: u8 = 4;
const REPEAT: u8 = 8;
fn word(out: &mut Vec<u8>, v: usize) -> Result<()> {
    out.extend(
        u32::try_from(v)
            .map_err(|_| MountError::Index)?
            .to_le_bytes(),
    );
    Ok(())
}
fn floats<const N: usize>(out: &mut Vec<u8>, v: [f32; N]) {
    for x in v {
        out.extend(x.to_le_bytes());
    }
}
fn label(out: &mut Vec<u8>, s: &str) -> Result<()> {
    word(out, s.len())?;
    out.extend(s.as_bytes());
    Ok(())
}
fn name(r: &mut Input<'_>) -> Result<String> {
    let n = r.u()? as usize;
    if !(1..=65535).contains(&n) {
        return Err(MountError::Index);
    }
    Ok(std::str::from_utf8(r.take(n)?)
        .map_err(|_| MountError::Index)?
        .to_owned())
}
fn wrap(magic: &[u8; 8], index: &[u8], mut packet: Vec<u8>) -> Result<Vec<u8>> {
    if packet.len() > LIMIT {
        return Err(MountError::Index);
    }
    let sum = crc32(&packet[16..]);
    packet[..8].copy_from_slice(magic);
    packet[8..12].copy_from_slice(&crc32(index).to_le_bytes());
    packet[12..16].copy_from_slice(&sum.to_le_bytes());
    Ok(packet)
}
fn open<'a>(magic: &[u8; 8], index: &[u8], data: &'a [u8]) -> Result<Input<'a>> {
    let mut r = Input(data);
    if data.len() > LIMIT
        || r.take(8)? != magic.as_slice()
        || r.u()? != crc32(index)
        || r.u()? != crc32(r.0)
    {
        return Err(MountError::Source);
    }
    Ok(r)
}
fn encode<T: Copy, const N: usize>(
    out: &mut Vec<u8>,
    kind: u8,
    j: usize,
    rate: Rate,
    keys: &[Key<T>],
    array: impl Fn(T) -> [f32; N],
) -> Result<()> {
    let (start, v) = keys
        .first()
        .and_then(Key::linear_parts)
        .ok_or(MountError::Channel)?;
    let first = array(v);
    let stride = if keys.len() >= 2 {
        keys[1]
            .linear_parts()
            .ok_or(MountError::Channel)?
            .0
            .checked_sub(start)
            .ok_or(MountError::Channel)?
    } else {
        0
    };
    let mut uniform = keys.len() >= 3;
    let mut repeat = keys.len() > 1;
    for (i, k) in keys.iter().enumerate() {
        let (t, v) = k.linear_parts().ok_or(MountError::Channel)?;
        uniform &= stride
            .checked_mul(i as u32)
            .and_then(|v| start.checked_add(v))
            == Some(t);
        repeat &= first.map(f32::to_bits) == array(v).map(f32::to_bits);
    }
    out.push(kind | (UNIFORM * u8::from(uniform)) | (REPEAT * u8::from(repeat)));
    word(out, j)?;
    let (num, den) = rate.parts();
    out.extend(num.to_le_bytes());
    out.extend(den.to_le_bytes());
    word(out, keys.len())?;
    if uniform {
        out.extend(start.to_le_bytes());
        out.extend(stride.to_le_bytes());
    }
    for (i, k) in keys.iter().enumerate() {
        let (t, v) = k.linear_parts().ok_or(MountError::Channel)?;
        if !uniform {
            out.extend(t.to_le_bytes());
        }
        if !repeat || i == 0 {
            floats(out, array(v));
        }
    }
    Ok(())
}
fn quat(r: &mut Input<'_>) -> Result<Quat> {
    Ok(Quat::from_xyzw(r.f()?, r.f()?, r.f()?, r.f()?))
}
fn decode<T: Copy>(
    r: &mut Input<'_>,
    flags: u8,
    n: usize,
    read: impl Fn(&mut Input<'_>) -> Result<T>,
) -> Result<Vec<Key<T>>> {
    let grid = if flags & UNIFORM != 0 {
        let start = r.u()?;
        let step = r.u()?;
        if step == 0 {
            return Err(MountError::Channel);
        }
        Some((start, step))
    } else {
        None
    };
    let mut keys = Vec::with_capacity(n.min(2048));
    let mut prev = None;
    for i in 0..n {
        let t = match grid {
            Some((offset, step)) => step
                .checked_mul(i as u32)
                .and_then(|v| offset.checked_add(v))
                .ok_or(MountError::Channel)?,
            None => r.u()?,
        };
        let v = match prev {
            Some(v) if flags & REPEAT != 0 => v,
            _ => read(r)?,
        };
        keys.push(Key::linear(t, v));
        prev = Some(v);
    }
    Ok(keys)
}

impl MountedMotion {
    /// Validate a local package against its index and bake a native
    /// little-endian clip. No editor objects or source path are included.
    pub fn cook(index: &[u8], source: &[u8]) -> Result<Vec<u8>> {
        let imported = Self::read_channels(index, source)?;
        let mut out = vec![0; 16];
        out.extend(imported.duration.to_le_bytes());
        word(&mut out, imported.parents.len())?;
        for ((parent, joint), s) in imported
            .parents
            .iter()
            .zip(&imported.rest.joints)
            .zip(&imported.joint_names)
        {
            out.extend(parent.to_le_bytes());
            floats(&mut out, joint.rotation.to_array());
            floats(&mut out, joint.translation.to_array());
            floats(&mut out, joint.scale.to_array());
            label(&mut out, s)?;
        }
        word(&mut out, imported.tracks.len())?;
        for track in &imported.tracks {
            match track {
                Track::Translation(j, rate, k) => {
                    encode(&mut out, 0, *j, *rate, k, |v| v.to_array())?
                }
                Track::Rotation(j, rate, k) => encode(&mut out, 1, *j, *rate, k, |v| v.to_array())?,
                Track::Scale(j, rate, k) => encode(&mut out, 2, *j, *rate, k, |v| v.to_array())?,
            }
        }
        imported.finish(false)?;
        wrap(MAGIC, index, out)
    }
    /// Open a private native clip bound to the matching small index. The
    /// caller supplies the looping policy, exactly as in Self::load.
    pub fn from_cooked(index: &[u8], packet: &[u8], looping: bool) -> Result<Self> {
        let mut r = open(MAGIC, index, packet)?;
        let duration = f64::from_le_bytes(r.take(8)?.try_into().unwrap());
        let n = r.u()? as usize;
        if !(1..=4096).contains(&n) || !(0.0..=36000.001).contains(&duration) || duration == 0. {
            return Err(MountError::Index);
        }
        let mut parents = Vec::with_capacity(n);
        let mut joint_names = Vec::with_capacity(n);
        let mut bind = Vec::with_capacity(n);
        for i in 0..n {
            let id = r.u()? as i32;
            let rotation = quat(&mut r)?;
            if id >= i as i32 || id < if i == 0 { -1 } else { 0 } || !rotation.is_normalized() {
                return Err(MountError::Index);
            }
            parents.push(id);
            bind.push(JointTrs {
                rotation,
                translation: r.vec()?,
                scale: r.vec()?,
            });
            joint_names.push(name(&mut r)?);
        }
        let channels = r.u()? as usize;
        if channels > n * 3 {
            return Err(MountError::Channel);
        }
        let mut tracks = Vec::with_capacity(channels);
        let mut budget = 2_000_000usize;
        for _ in 0..channels {
            let kind = r.take(1)?[0];
            let j = r.u()? as usize;
            let rate = Rate::new(r.u()?, r.u()?)?;
            let count = r.u()? as usize;
            if kind > 15 || j >= n || count == 0 || count > budget {
                return Err(MountError::Channel);
            }
            budget -= count;
            tracks.push(match kind & 3 {
                0 => Track::Translation(j, rate, decode(&mut r, kind, count, |r| r.vec())?),
                1 => Track::Rotation(j, rate, decode(&mut r, kind, count, quat)?),
                2 => Track::Scale(j, rate, decode(&mut r, kind, count, |r| r.vec())?),
                _ => return Err(MountError::Channel),
            });
        }
        if !r.0.is_empty() {
            return Err(MountError::Index);
        }
        Imported {
            parents,
            joint_names,
            rest: HumanoidPoseTrs::new(bind),
            duration,
            tracks,
        }
        .finish(looping)
    }
}

impl MountedCurves {
    /// Bake scalar controls with the runtime's seconds-based tangents.
    pub fn cook(index: &[u8], source: &[u8]) -> Result<Vec<u8>> {
        let curves = Self::load(index, source)?;
        let mut out = vec![0; 16];
        word(&mut out, curves.tracks.len())?;
        for (s, keys) in curves.tracks {
            label(&mut out, &s)?;
            word(&mut out, keys.len())?;
            for key in keys {
                out.extend(key.time.to_le_bytes());
                floats(&mut out, [key.value, key.arrive, key.leave]);
                out.push(key.mode);
            }
        }
        wrap(CURVES, index, out)
    }
    pub fn from_cooked(index: &[u8], packet: &[u8]) -> Result<Self> {
        let mut r = open(CURVES, index, packet)?;
        let tracks = r.u()?;
        if !(1..=16384).contains(&tracks) {
            return Err(MountError::Index);
        }
        let mut bank = Vec::new();
        let mut budget = 2_000_000;
        for _ in 0..tracks {
            let s = name(&mut r)?;
            let n = r.u()?;
            if !(1..=budget).contains(&n) {
                return Err(MountError::Channel);
            }
            budget -= n;
            let mut data = Vec::new();
            let mut prev = f64::NEG_INFINITY;
            for _ in 0..n {
                let time = f64::from_le_bytes(r.take(8)?.try_into().unwrap());
                let value = r.f()?;
                let arrive = r.f()?;
                let leave = r.f()?;
                let mode = r.take(1)?[0];
                if mode > 2
                    || !time.is_finite()
                    || time < prev
                    || ![value, arrive, leave].iter().all(|x| x.is_finite())
                {
                    return Err(MountError::Channel);
                }
                prev = time;
                data.push(ControlKey {
                    time,
                    value,
                    arrive,
                    leave,
                    mode,
                });
            }
            bank.push((s, data));
        }
        if !r.0.is_empty() {
            return Err(MountError::Index);
        }
        Ok(Self { tracks: bank })
    }
}
