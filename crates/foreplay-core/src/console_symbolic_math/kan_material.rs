//! TMEM-Zero M-008 runtime decoder. The offline fitter supplies degree-four
//! Chebyshev coefficients in layer, destination, source, polynomial order.

use super::{TAU, Vec3, f16_bits_to_f32, f32_to_f16_bits};

const INPUTS: usize = 6;
const HIDDEN: usize = 8;
const CHANNELS: usize = 13;
const TERMS: usize = 5;
const COEFFS: usize = (INPUTS + CHANNELS) * HIDDEN * TERMS;

/// Packed PBR network with 152 edges and five binary16 coefficients per edge.
/// Only the coefficient payload is stored here, without any container header.
#[derive(Clone, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct ChebyshevKanMaterial([u16; COEFFS]);

const _: () = assert!(size_of::<ChebyshevKanMaterial>() == 1520);

/// Unclamped channels in the same order as the 13-channel FNTC decoder.
/// Each vector contains (value, derivative with respect to u, derivative with respect to v).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KanMaterialSample(pub [Vec3; CHANNELS]);

impl KanMaterialSample {
    /// Reconstruct a tangent-space normal using the FNTC displacement channel.
    #[must_use]
    pub fn surface_normal(&self, height_scale: f32) -> Vec3 {
        let displacement = self.0[4];
        Vec3::new(
            -height_scale * displacement.y,
            -height_scale * displacement.z,
            1.0,
        )
        .normalize()
    }
}

impl ChebyshevKanMaterial {
    /// Quantize the hidden and output layers. Each edge stores c0 through c4.
    /// Reject coefficients that cannot be represented by finite binary16 values.
    #[must_use]
    pub fn from_layers(
        hidden: &[[[f32; TERMS]; INPUTS]; HIDDEN],
        output: &[[[f32; TERMS]; HIDDEN]; CHANNELS],
    ) -> Option<Self> {
        let mut bits = [0; COEFFS];
        let edges = hidden.iter().flatten().chain(output.iter().flatten());
        for (dst, &value) in bits.iter_mut().zip(edges.flatten()) {
            *dst = f32_to_f16_bits(value);
        }
        Self::checked(bits)
    }

    fn checked(bits: [u16; COEFFS]) -> Option<Self> {
        bits.iter()
            .all(|v| v & 0x7c00 != 0x7c00)
            .then_some(Self(bits))
    }

    /// Load an exact-length buffer of WGSL unpack2x16float pairs, low half first.
    #[must_use]
    pub fn from_packed_words(words: &[u32]) -> Option<Self> {
        if words.len() != COEFFS / 2 {
            return None;
        }
        Self::checked(std::array::from_fn(|i| {
            (words[i / 2] >> (16 * (i % 2))) as u16
        }))
    }

    /// Generate the shader payload, including pairs that span edge boundaries.
    #[must_use]
    pub fn packed_words(&self) -> [u32; COEFFS / 2] {
        std::array::from_fn(|i| u32::from(self.0[2 * i]) | (u32::from(self.0[2 * i + 1]) << 16))
    }

    /// Evaluate periodic UVs and normalized LOD and wear inputs in [-1, 1].
    /// Hidden outputs are plain sums of edge polynomials, with no activation.
    #[must_use]
    pub fn sample(&self, u: f32, v: f32, lod: f32, wear: f32) -> KanMaterialSample {
        let (su, cu) = (TAU * u.rem_euclid(1.0)).sin_cos();
        let (sv, cv) = (TAU * v.rem_euclid(1.0)).sin_cos();
        let inputs = [
            Vec3::new(su, TAU * cu, 0.0),
            Vec3::new(cu, -TAU * su, 0.0),
            Vec3::new(sv, 0.0, TAU * cv),
            Vec3::new(cv, 0.0, -TAU * sv),
            Vec3::new(lod.clamp(-1.0, 1.0), 0.0, 0.0),
            Vec3::new(wear.clamp(-1.0, 1.0), 0.0, 0.0),
        ];
        let (inner, outer) = self.0.split_at(INPUTS * HIDDEN * TERMS);
        let hidden: [Vec3; HIDDEN] = layer(inner, &inputs);
        KanMaterialSample(layer(outer, &hidden))
    }
}

fn layer<const N: usize, const M: usize>(coeffs: &[u16], inputs: &[Vec3; N]) -> [Vec3; M] {
    let mut edges = coeffs.chunks_exact(TERMS);
    std::array::from_fn(|_| {
        let mut sum = Vec3::ZERO;
        for input in inputs {
            let edge = edges.next().expect("fixed layer dimensions");
            // Differentiate Clenshaw's recurrence alongside the values.
            let x = input.x;
            let (mut b, mut prev) = (f16_bits_to_f32(edge[4]), 0.0);
            let (mut db, mut dprev) = (0.0, 0.0);
            for &c in edge[1..4].iter().rev() {
                (db, dprev) = ((2.0 * x).mul_add(db, 2.0 * b - dprev), db);
                (b, prev) = ((2.0 * x).mul_add(b, f16_bits_to_f32(c) - prev), b);
            }
            let value = x.mul_add(b, f16_bits_to_f32(edge[0]) - prev);
            let slope = x.mul_add(db, b - dprev);
            sum += Vec3::new(value, slope * input.y, slope * input.z);
        }
        sum
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_material_layout_and_rejection() {
        let mut hidden = [[[0.0; TERMS]; INPUTS]; HIDDEN];
        let mut output = [[[0.0; TERMS]; HIDDEN]; CHANNELS];
        hidden[0][0] = [1.0, -1.0, 0.0, 0.0, 0.5];
        hidden[0][1][0] = 2.0;
        output[12][7][4] = 1.0;
        let material = ChebyshevKanMaterial::from_layers(&hidden, &output).unwrap();
        let mut words = material.packed_words();
        assert_eq!(words[0], 0xbc00_3c00);
        assert_eq!(words[2], 0x4000_3800);
        assert_eq!(words[379], 0x3c00_0000);
        assert_eq!(
            ChebyshevKanMaterial::from_packed_words(&words),
            Some(material)
        );
        assert!(ChebyshevKanMaterial::from_packed_words(&words[1..]).is_none());
        words[379] = 0x7e00_0000;
        assert!(ChebyshevKanMaterial::from_packed_words(&words).is_none());
        hidden[0][0][0] = 65520.0;
        assert!(ChebyshevKanMaterial::from_layers(&hidden, &output).is_none());
    }

    #[test]
    fn two_layer_chain_rule_preserves_periodic_displacement_and_all_channels() {
        let mut hidden = [[[0.0; TERMS]; INPUTS]; HIDDEN];
        let mut output = [[[0.0; TERMS]; HIDDEN]; CHANNELS];
        hidden[0][0][4] = 0.25;
        hidden[0][3][2] = -0.5;
        hidden[7][4][1] = 0.5;
        hidden[7][5][1] = 0.25;
        for (i, row) in output.iter_mut().enumerate() {
            row[0][3] = (i + 1) as f32 / 16.0;
            row[7][1] = 1.0;
        }
        let network = ChebyshevKanMaterial::from_layers(&hidden, &output).unwrap();
        let sample = |u, v| network.sample(u, v, 0.5, -0.25);
        assert_eq!(sample(0.0, -0.25), sample(1.0, 0.75));
        assert_eq!(sample(0.25, 0.0), sample(-0.75, 1.0));
        // T4(sin a) = cos(4a), T2(cos b) = cos(2b), T3(z) = 4z³ - 3z.
        for i in 0..64 {
            let u = i as f32 / 64.0;
            let v = 0.125 + u * 0.5;
            let a = 4.0 * TAU * u;
            let b = 2.0 * TAU * v;
            let z = 0.25 * a.cos() - 0.5 * b.cos();
            let slope = 12.0 * z * z - 3.0;
            let reference = Vec3::new(
                4.0 * z * z * z - 3.0 * z,
                -TAU * a.sin() * slope,
                TAU * b.sin() * slope,
            );
            let result = sample(u, v);
            for (channel, &actual) in result.0.iter().enumerate() {
                let expected = reference * ((channel + 1) as f32 / 16.0) + Vec3::X * 0.1875;
                assert!(
                    actual.abs_diff_eq(expected, 0.00005),
                    "{actual:?} vs {expected:?}"
                );
            }
            let normal = Vec3::new(-reference.y, -reference.z, 1.0).normalize();
            assert!(
                result
                    .surface_normal(16.0 / 5.0)
                    .abs_diff_eq(normal, 0.00005)
            );
        }
    }
}
