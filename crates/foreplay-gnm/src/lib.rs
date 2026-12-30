// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Google's GNM (Generative aNthropometric Model) in Rust.
//!
//! GNM is a statistical model of the human head and body learned from 3D
//! scans: a template mesh plus linear identity and expression shapes and a
//! small skeleton. This crate reads the published `.npz` files
//! (`gnm_head.npz`, `gnm_body.npz`) and evaluates them without Python.
//!
//! The math follows `gnm/shape/gnm_common.py`, `gnm_xnp.py`,
//! `gnm_deformation_rig.py` and `semantic_sampler.py` from
//! <https://github.com/google/GNM> (Copyright Google LLC, Apache-2.0; see
//! `LICENSE-GNM.txt`). `tests/reference.rs` checks it against numbers
//! written by Google's own NumPy code.
//!
//! No model weights ship in this crate.

mod model;
mod npz;
mod sampler;

pub use model::{BakedIdentity, GnmModel, GnmScratch, Pose, SparseShape};
pub use npz::{Array, Npz};
pub use sampler::{Decoder, FaceExpression};

/// Why a GNM file could not be used.
#[derive(Debug, thiserror::Error)]
pub enum GnmError {
    #[error("could not read the GNM file: {0}")]
    Io(#[from] std::io::Error),
    #[error("not a valid .npz archive: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("array `{0}` is missing")]
    Missing(String),
    #[error("array `{name}`: {why}")]
    Array { name: String, why: String },
    #[error("expected {expected} {what}, got {got}")]
    Length {
        what: &'static str,
        expected: usize,
        got: usize,
    },
}

pub(crate) fn bad(name: &str, why: impl Into<String>) -> GnmError {
    GnmError::Array {
        name: name.into(),
        why: why.into(),
    }
}
