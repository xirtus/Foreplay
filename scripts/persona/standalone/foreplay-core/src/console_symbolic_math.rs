//! f16 helpers copied from foreplay-core::console_symbolic_math.
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs_bits = bits & 0x7FFF_FFFF;

    if abs_bits >= 0x7F80_0000 {
        // Inf or NaN
        let nan_payload = if abs_bits > 0x7F80_0000 { 0x0200 } else { 0 };
        return sign | 0x7C00 | nan_payload;
    }

    if abs_bits >= 0x477F_F000 {
        // Round to infinity from the midpoint between 65504 and 65536.
        return sign | 0x7C00;
    }

    if abs_bits < 0x3880_0000 {
        // Subnormal or underflow to zero
        if abs_bits < 0x3300_0000 {
            return sign;
        }
        let exp = (abs_bits >> 23) as i32;
        let mant = (abs_bits & 0x007F_FFFF) | 0x0080_0000;
        let shift = (126 - exp) as u32;
        // At shift 24 the leading bit itself is the rounding bit.
        let round_bit = 1u32 << (shift - 1);
        let sticky_mask = round_bit - 1;
        let mut sub = mant >> shift;
        let rem = mant & (round_bit | sticky_mask);
        if rem > round_bit || (rem == round_bit && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    let exp = ((abs_bits >> 23) as i32) - 127 + 15;
    let mant = abs_bits & 0x007F_FFFF;
    let round_bit = 0x0000_1000u32;
    let mut rounded = ((exp as u32) << 10) | (mant >> 13);
    let rem = mant & 0x0000_1FFF;
    if rem > round_bit || (rem == round_bit && (rounded & 1) != 0) {
        rounded += 1;
    }
    sign | (rounded as u16)
}

/// Decodes an IEEE-754 binary16 (`u16`) back into `f32`.
#[inline]
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Normalize subnormal
            let shift = mant.leading_zeros() - 21;
            let norm_mant = (mant << shift) & 0x03FF;
            let norm_exp = (127 - 14 - shift) << 23;
            sign | norm_exp | (norm_mant << 13)
        }
    } else if exp == 31 {
        let nan_bits = if mant != 0 { 0x0040_0000 | (mant << 13) } else { 0 };
        sign | 0x7F80_0000 | nan_bits
    } else {
        let out_exp = (exp + (127 - 15)) << 23;
        sign | out_exp | (mant << 13)
    };

    f32::from_bits(out_bits)
}
