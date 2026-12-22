// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! GNM's semantic sampler: a small network that turns a random vector and a
//! label into plausible identity or expression coefficients
//! (`semantic_sampler.py`).

use crate::{GnmError, Npz, bad};

/// Labels of the expression decoder, in its own order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum FaceExpression {
    Surprise,
    Disgust,
    Suck,
    CompressFace,
    StretchFace,
    Happy,
    Squint,
    Platysma,
    Blow,
    Funneler,
    SmileWide,
    CornersDown,
    Pucker,
    WinkLeft,
    WinkRight,
    MouthLeft,
    MouthRight,
    LipsRollIn,
    Snarl,
    TongueCenter,
}

#[derive(Clone, Debug)]
struct Layer {
    inputs: usize,
    /// `kernel[input * outputs + output]`
    kernel: Vec<f32>,
    bias: Vec<f32>,
    relu: bool,
}

/// An identity or expression decoder.
#[derive(Clone, Debug)]
pub struct Decoder {
    pub latent_dim: usize,
    pub condition_dim: usize,
    layers: Vec<Layer>,
}

impl Decoder {
    /// Reads `identity_decoder_model.npz` or `expression_decoder_model.npz`.
    ///
    /// # Errors
    /// When the bytes do not hold a consistent network.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GnmError> {
        let z = Npz::from_bytes(bytes, |_| true)?;
        let dim = |k: &str| -> Result<usize, GnmError> {
            let v = z.ints(k)?.1.first().copied().unwrap_or(0);
            let v = usize::try_from(v).ok().filter(|&v| v > 0);
            v.ok_or_else(|| bad(k, "must be positive"))
        };
        let (latent_dim, condition_dim) = (dim("latent_dim")?, dim("condition_dim")?);
        let mut inputs = latent_dim + condition_dim;
        let mut layers = Vec::new();
        for (i, a) in z.strings("activations")?.iter().enumerate() {
            let relu = match a.as_str() {
                "relu" => true,
                "linear" => false,
                _ => return Err(bad("activations", format!("unknown activation `{a}`"))),
            };
            let bias = z.floats(&format!("bias_{i}"))?.1.to_vec();
            let key = format!("kernel_{i}");
            let (s, k) = z.floats(&key)?;
            if bias.is_empty() || s != [inputs, bias.len()] {
                return Err(bad(&key, format!("unexpected shape {s:?}")));
            }
            let next = bias.len();
            layers.push(Layer {
                inputs,
                kernel: k.to_vec(),
                bias,
                relu,
            });
            inputs = next;
        }
        if layers.is_empty() {
            return Err(bad("activations", "no layers"));
        }
        Ok(Self {
            latent_dim,
            condition_dim,
            layers,
        })
    }

    /// Coefficients for a latent vector (standard normal numbers) and label
    /// weights. The weights may blend several labels.
    ///
    /// # Errors
    /// When either input has the wrong length.
    pub fn decode(&self, latent: &[f32], condition: &[f32]) -> Result<Vec<f32>, GnmError> {
        for (what, expected, got) in [
            ("latent values", self.latent_dim, latent.len()),
            ("label weights", self.condition_dim, condition.len()),
        ] {
            if expected != got {
                return Err(GnmError::Length {
                    what,
                    expected,
                    got,
                });
            }
        }
        let mut x = [latent, condition].concat();
        for l in &self.layers {
            debug_assert_eq!(x.len(), l.inputs);
            let mut y = l.bias.clone();
            for (x, row) in x.iter().zip(l.kernel.chunks_exact(l.bias.len())) {
                for (y, k) in y.iter_mut().zip(row) {
                    *y += x * k;
                }
            }
            if l.relu {
                for y in &mut y {
                    *y = y.max(0.0);
                }
            }
            x = y;
        }
        Ok(x)
    }

    /// Label weights for one expression.
    #[must_use]
    pub fn label(&self, e: FaceExpression) -> Vec<f32> {
        let mut c = vec![0.0; self.condition_dim];
        if let Some(c) = c.get_mut(e as usize) {
            *c = 1.0;
        }
        c
    }
}
