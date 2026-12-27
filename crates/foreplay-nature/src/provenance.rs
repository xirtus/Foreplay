// SPDX-License-Identifier: MPL-2.0
//! Explicit provenance tracking so guesses can never pass as measurements.

/// Whether a number comes from a real measurement or is a named placeholder guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provenance {
    /// Measured in a cited study, scan, or in-house clip.
    Measured {
        source: &'static str,
        note: &'static str,
    },
    /// No usable measurement found yet; must be named in the scene report.
    Guess { reason: &'static str },
}

impl Provenance {
    #[must_use]
    pub const fn is_measured(self) -> bool {
        matches!(self, Self::Measured { .. })
    }

    #[must_use]
    pub const fn is_guess(self) -> bool {
        matches!(self, Self::Guess { .. })
    }
}

/// A typed value paired with its [`Provenance`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quantity<T> {
    pub value: T,
    pub provenance: Provenance,
}

impl<T> Quantity<T> {
    #[must_use]
    pub const fn measured(value: T, source: &'static str, note: &'static str) -> Self {
        Self {
            value,
            provenance: Provenance::Measured { source, note },
        }
    }

    #[must_use]
    pub const fn guess(value: T, reason: &'static str) -> Self {
        Self {
            value,
            provenance: Provenance::Guess { reason },
        }
    }

    #[must_use]
    pub const fn is_measured(&self) -> bool {
        self.provenance.is_measured()
    }

    #[must_use]
    pub const fn is_guess(&self) -> bool {
        self.provenance.is_guess()
    }
}
