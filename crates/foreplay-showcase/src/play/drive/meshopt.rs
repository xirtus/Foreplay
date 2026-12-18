//! Decoders for `EXT_meshopt_compression` buffer views.
//!
//! Clean-room implementation of the meshoptimizer bitstream as specified by
//! the glTF extension (KhronosGroup/glTF `extensions/2.0/Vendor/
//! EXT_meshopt_compression/README.md`): vertex codec version 0 (byte groups
//! of 0/2/4/8 bits, zigzag deltas per byte), index codec versions 0 and 1
//! (edge / vertex FIFOs), the index-sequence codec and the octahedral,
//! quaternion and exponential filters.

const BLOCK_BYTES: usize = 8192;
const BLOCK_MAX: usize = 256;
const GROUP: usize = 16;

fn block_size(stride: usize) -> usize {
    ((BLOCK_BYTES / stride) & !(GROUP - 1)).min(BLOCK_MAX)
}

/// Decode an `ATTRIBUTES` view into `dst` (`count * stride` bytes).
pub fn decode_vertex_buffer(dst: &mut [u8], count: usize, stride: usize, src: &[u8]) -> Result<(), String> {
    if stride == 0 || stride > 256 || stride % 4 != 0 {
        return Err(format!("meshopt: bad vertex stride {stride}"));
    }
    if src.len() < 1 + stride {
        return Err("meshopt: vertex buffer too short".into());
    }
    let header = src[0];
    if header & 0xF0 != 0xA0 {
        return Err(format!("meshopt: bad vertex header {header:#x}"));
    }
    if header & 0x0F != 0 {
        return Err(format!("meshopt: vertex codec version {} not supported", header & 0x0F));
    }
    let tail_pad = stride.max(32);
    if src.len() < 1 + tail_pad {
        return Err("meshopt: vertex tail missing".into());
    }
    let end = src.len() - tail_pad;
    let mut last = [0u8; 256];
    last[..stride].copy_from_slice(&src[src.len() - stride..]);
    let bs = block_size(stride);
    let mut pos = 1usize;
    let mut buf = [0u8; BLOCK_MAX];
    let mut off = 0;
    while off < count {
        let n = bs.min(count - off);
        let aligned = (n + GROUP - 1) & !(GROUP - 1);
        for k in 0..stride {
            pos = decode_bytes(src, pos, end, &mut buf[..aligned])?;
            let mut p = last[k];
            for i in 0..n {
                let v = buf[i];
                let d = (v >> 1) ^ (v & 1).wrapping_neg();
                p = p.wrapping_add(d);
                dst[(off + i) * stride + k] = p;
            }
            last[k] = p;
        }
        off += n;
    }
    if pos != end {
        return Err(format!("meshopt: vertex stream size mismatch ({pos} vs {end})"));
    }
    Ok(())
}

fn decode_bytes(src: &[u8], mut pos: usize, end: usize, out: &mut [u8]) -> Result<usize, String> {
    let groups = out.len() / GROUP;
    let header_size = groups.div_ceil(4);
    if pos + header_size > end {
        return Err("meshopt: byte group header out of range".into());
    }
    let header = pos;
    pos += header_size;
    for g in 0..groups {
        let bits = (src[header + g / 4] >> ((g % 4) * 2)) & 3;
        let o = &mut out[g * GROUP..(g + 1) * GROUP];
        match bits {
            0 => o.fill(0),
            1 | 2 => {
                let w = if bits == 1 { 2usize } else { 4 };
                let sel_bytes = GROUP * w / 8;
                if pos + sel_bytes > end {
                    return Err("meshopt: group out of range".into());
                }
                let sel = pos;
                let mut var = pos + sel_bytes;
                let per = 8 / w;
                let mask = (1u8 << w) - 1;
                for (i, slot) in o.iter_mut().enumerate() {
                    let byte = src[sel + i / per];
                    let shift = 8 - w * (i % per + 1);
                    let v = (byte >> shift) & mask;
                    if v == mask {
                        *slot = *src.get(var).ok_or("meshopt: group data out of range")?;
                        var += 1;
                    } else {
                        *slot = v;
                    }
                }
                if var > end {
                    return Err("meshopt: group overflow".into());
                }
                pos = var;
            }
            _ => {
                if pos + GROUP > end {
                    return Err("meshopt: raw group out of range".into());
                }
                o.copy_from_slice(&src[pos..pos + GROUP]);
                pos += GROUP;
            }
        }
    }
    Ok(pos)
}

fn write_index(dst: &mut [u8], stride: usize, i: usize, v: u32) {
    if stride == 2 {
        dst[i * 2..i * 2 + 2].copy_from_slice(&(v as u16).to_le_bytes());
    } else {
        dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
}

fn vbyte(src: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut r = 0u32;
    for s in 0..5 {
        let b = *src.get(*pos).ok_or("meshopt: vbyte out of range")?;
        *pos += 1;
        r |= u32::from(b & 127) << (7 * s);
        if b < 128 {
            break;
        }
    }
    Ok(r)
}

fn decode_index(src: &[u8], pos: &mut usize, last: u32) -> Result<u32, String> {
    let v = vbyte(src, pos)?;
    let d = (v >> 1) ^ (v & 1).wrapping_neg();
    Ok(last.wrapping_add(d))
}

/// Decode a `TRIANGLES` view (index codec v0 / v1).
pub fn decode_index_buffer(dst: &mut [u8], count: usize, stride: usize, src: &[u8]) -> Result<(), String> {
    if count % 3 != 0 || (stride != 2 && stride != 4) {
        return Err("meshopt: bad index buffer".into());
    }
    if src.len() < 1 + count / 3 + 16 {
        return Err("meshopt: index buffer too short".into());
    }
    let header = src[0];
    if header & 0xF0 != 0xE0 || header & 0x0F > 1 {
        return Err(format!("meshopt: bad index header {header:#x}"));
    }
    let version = header & 0x0F;
    let fecmax: u32 = if version >= 1 { 13 } else { 15 };
    let mut edge = [[u32::MAX; 2]; 16];
    let mut vf = [u32::MAX; 16];
    let (mut eo, mut vo) = (0usize, 0usize);
    let (mut next, mut last) = (0u32, 0u32);
    let mut code = 1usize;
    let mut data = 1 + count / 3;
    let aux = src.len() - 16;
    let push_v = |vf: &mut [u32; 16], vo: &mut usize, v: u32, cond: bool| {
        vf[*vo] = v;
        *vo = (*vo + usize::from(cond)) & 15;
    };
    let push_e = |edge: &mut [[u32; 2]; 16], eo: &mut usize, a: u32, b: u32| {
        edge[*eo] = [a, b];
        *eo = (*eo + 1) & 15;
    };
    let mut i = 0;
    while i < count {
        let codetri = src[code];
        code += 1;
        let (a, b, c);
        if codetri < 0xF0 {
            let fe = (codetri >> 4) as usize;
            let e = edge[(eo.wrapping_sub(1 + fe)) & 15];
            a = e[0];
            b = e[1];
            let fec = u32::from(codetri & 15);
            if fec < fecmax {
                let cf = vf[vo.wrapping_sub(1 + fec as usize) & 15];
                c = if fec == 0 { next } else { cf };
                let f0 = fec == 0;
                next += u32::from(f0);
                push_v(&mut vf, &mut vo, c, f0);
            } else {
                c = if fec != 15 { last.wrapping_add(fec.wrapping_sub(fec ^ 3)) } else { decode_index(src, &mut data, last)? };
                last = c;
                push_v(&mut vf, &mut vo, c, true);
            }
            push_e(&mut edge, &mut eo, c, b);
            push_e(&mut edge, &mut eo, a, c);
        } else if codetri < 0xFE {
            let ca = src[aux + (codetri & 15) as usize];
            let feb = (ca >> 4) as usize;
            let fec = (ca & 15) as usize;
            a = next;
            next += 1;
            let bf = vf[vo.wrapping_sub(feb) & 15];
            b = if feb == 0 { next } else { bf };
            next += u32::from(feb == 0);
            let cf = vf[vo.wrapping_sub(fec) & 15];
            c = if fec == 0 { next } else { cf };
            next += u32::from(fec == 0);
            push_v(&mut vf, &mut vo, a, true);
            push_v(&mut vf, &mut vo, b, feb == 0);
            push_v(&mut vf, &mut vo, c, fec == 0);
            push_e(&mut edge, &mut eo, b, a);
            push_e(&mut edge, &mut eo, c, b);
            push_e(&mut edge, &mut eo, a, c);
        } else {
            let ca = *src.get(data).ok_or("meshopt: index data out of range")?;
            data += 1;
            let fea = if codetri == 0xFE { 0 } else { 15 };
            let feb = (ca >> 4) as usize;
            let fec = (ca & 15) as usize;
            if ca == 0 {
                next = 0;
            }
            let mut aa = if fea == 0 {
                next += 1;
                next - 1
            } else {
                0
            };
            let mut bb = if feb == 0 {
                next += 1;
                next - 1
            } else {
                vf[vo.wrapping_sub(feb) & 15]
            };
            let mut cc = if fec == 0 {
                next += 1;
                next - 1
            } else {
                vf[vo.wrapping_sub(fec) & 15]
            };
            if fea == 15 {
                aa = decode_index(src, &mut data, last)?;
                last = aa;
            }
            if feb == 15 {
                bb = decode_index(src, &mut data, last)?;
                last = bb;
            }
            if fec == 15 {
                cc = decode_index(src, &mut data, last)?;
                last = cc;
            }
            a = aa;
            b = bb;
            c = cc;
            push_v(&mut vf, &mut vo, a, true);
            push_v(&mut vf, &mut vo, b, feb == 0 || feb == 15);
            push_v(&mut vf, &mut vo, c, fec == 0 || fec == 15);
            push_e(&mut edge, &mut eo, b, a);
            push_e(&mut edge, &mut eo, c, b);
            push_e(&mut edge, &mut eo, a, c);
        }
        write_index(dst, stride, i, a);
        write_index(dst, stride, i + 1, b);
        write_index(dst, stride, i + 2, c);
        i += 3;
        if data > aux {
            return Err("meshopt: index stream overflow".into());
        }
    }
    if data != aux {
        return Err(format!("meshopt: index stream size mismatch ({data} vs {aux})"));
    }
    Ok(())
}

/// Decode an `INDICES` view (index sequence codec).
pub fn decode_index_sequence(dst: &mut [u8], count: usize, stride: usize, src: &[u8]) -> Result<(), String> {
    if src.is_empty() || src[0] & 0xF0 != 0xD0 {
        return Err("meshopt: bad index sequence header".into());
    }
    let mut pos = 1;
    let mut last = [0u32; 2];
    for i in 0..count {
        let v = vbyte(src, &mut pos)?;
        let cur = (v & 1) as usize;
        let v = v >> 1;
        let d = (v >> 1) ^ (v & 1).wrapping_neg();
        let idx = last[cur].wrapping_add(d);
        last[cur] = idx;
        write_index(dst, stride, i, idx);
    }
    Ok(())
}

fn rd_i(dst: &[u8], o: usize, w: usize) -> f32 {
    if w == 1 { f32::from(dst[o] as i8) } else { f32::from(i16::from_le_bytes([dst[o], dst[o + 1]])) }
}

fn wr_i(dst: &mut [u8], o: usize, w: usize, v: i32) {
    if w == 1 {
        dst[o] = v as i8 as u8;
    } else {
        dst[o..o + 2].copy_from_slice(&(v as i16).to_le_bytes());
    }
}

fn round(x: f32) -> i32 {
    (x + if x >= 0.0 { 0.5 } else { -0.5 }) as i32
}

/// Octahedral normal / tangent filter (4 x i8 or 4 x i16).
pub fn filter_oct(dst: &mut [u8], count: usize, stride: usize) {
    let w = stride / 4;
    let max = ((1i32 << (w * 8 - 1)) - 1) as f32;
    for i in 0..count {
        let o = i * stride;
        let mut x = rd_i(dst, o, w);
        let mut y = rd_i(dst, o + w, w);
        let z = rd_i(dst, o + 2 * w, w) - x.abs() - y.abs();
        let t = z.min(0.0);
        x += if x >= 0.0 { t } else { -t };
        y += if y >= 0.0 { t } else { -t };
        let l = (x * x + y * y + z * z).sqrt().max(1e-12);
        let s = max / l;
        wr_i(dst, o, w, round(x * s));
        wr_i(dst, o + w, w, round(y * s));
        wr_i(dst, o + 2 * w, w, round(z * s));
    }
}

/// Quaternion filter (4 x i16, the largest component dropped).
pub fn filter_quat(dst: &mut [u8], count: usize, stride: usize) {
    let scale = std::f32::consts::FRAC_1_SQRT_2;
    for i in 0..count {
        let o = i * stride;
        let c3 = i16::from_le_bytes([dst[o + 6], dst[o + 7]]);
        let sf = i32::from(c3) | 3;
        let ss = scale / sf as f32;
        let x = rd_i(dst, o, 2) * ss;
        let y = rd_i(dst, o + 2, 2) * ss;
        let z = rd_i(dst, o + 4, 2) * ss;
        let ww = 1.0 - x * x - y * y - z * z;
        let wv = ww.max(0.0).sqrt();
        let qc = (c3 & 3) as usize;
        let q = [round(x * 32767.0), round(y * 32767.0), round(z * 32767.0), round(wv * 32767.0)];
        wr_i(dst, o + ((qc + 1) & 3) * 2, 2, q[0]);
        wr_i(dst, o + ((qc + 2) & 3) * 2, 2, q[1]);
        wr_i(dst, o + ((qc + 3) & 3) * 2, 2, q[2]);
        wr_i(dst, o + (qc & 3) * 2, 2, q[3]);
    }
}

/// Exponential filter (i32 = 8-bit exponent, 24-bit mantissa) to f32.
pub fn filter_exp(dst: &mut [u8], count: usize, stride: usize) {
    for k in 0..count * stride / 4 {
        let o = k * 4;
        let v = i32::from_le_bytes([dst[o], dst[o + 1], dst[o + 2], dst[o + 3]]);
        let e = v >> 24;
        let m = (v << 8) >> 8;
        let r = m as f32 * 2f32.powi(e);
        dst[o..o + 4].copy_from_slice(&r.to_le_bytes());
    }
}
