// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! MHR v1.2.2 skeleton-limit policy, including the **opt-in** shoulder-width
//! reach extension.
//!
//! The release `rig.npz` `limit_min/limit_max` entry for `scale_shoulder_width`
//! (`parameter_names[141]`) is **−0.2 .. +0.2**. The identity parity probe
//! ([`docs/persona/research/mhr-identity-parity-probe.json`]) found that the
//! City Crowds Female/UnderWeight reference needs ≈ −0.3838 to reach its
//! shoulder-joint span target; a counterfactual fit with that one bound widened
//! to ±0.6 gave max residual 0.0001 cm. This module keeps the release numbers
//! as the **default** and makes that single extension an explicit, documented
//! opt-in:
//!
//! ```
//! use foreplay_persona::mhr_skeleton_limits::{
//!     MhrSkeletonLimitPolicy, SHOULDER_WIDTH_RELEASE_MIN,
//! };
//! assert_eq!(MhrSkeletonLimitPolicy::default(), MhrSkeletonLimitPolicy::ReleaseV122);
//! assert_eq!(MhrSkeletonLimitPolicy::default().shoulder_width_limit(), (-0.2, 0.2));
//! assert_eq!(SHOULDER_WIDTH_RELEASE_MIN, -0.2);
//! ```
//!
//! No existing range (`body_controls`, `BodyControlSpecs`) is changed by this
//! module. The extension is a separate, evidence-gated data policy: callers
//! that don't ask for it get the release limits. The probe's own gate still
//! reports 5/6 (Female/UnderWeight fails at the release limit).
//!
//! Trigger for review: the extension is only supported by the City Crowds
//! outfit-shell measurement vector (an existence/reach fit, not a validated
//! body-type claim). Remove it or replace it if a held-out ANSUR II validation
//! says a smaller shoulder span is not supported, or if the MHR release limits
//! change.

#![forbid(unsafe_code)]

/// `model_parameters[141]` is `scale_shoulder_width` in the MHR v1.2.2 rig.
pub const SCALE_SHOULDER_WIDTH_MODEL_PARAMETER_INDEX: usize = 141;
/// Its index inside the 68-parameter skeleton slice (`model_parameters[136..204]`).
pub const SCALE_SHOULDER_WIDTH_SKELETON_INDEX: usize = 5;

/// Release `limit_min` for `scale_shoulder_width` (unchanged).
pub const SHOULDER_WIDTH_RELEASE_MIN: f32 = -0.2;
/// Release `limit_max` for `scale_shoulder_width` (unchanged).
pub const SHOULDER_WIDTH_RELEASE_MAX: f32 = 0.2;

/// Evidence-gated extension lower bound. It is −0.39, rounded outward from the
/// −0.3838 the parity probe's relaxed fit used, and it only exists inside the
/// opt-in policy below.
pub const SHOULDER_WIDTH_EXTENSION_MIN: f32 = -0.39;
/// Extension policy keeps the release upper bound: upper span was not the
/// limiting failure (Male/OverWeight stayed within 2 cm at +0.2).
pub const SHOULDER_WIDTH_EXTENSION_MAX: f32 = 0.2;

/// Where the extension comes from; the receipt is the authoritative record.
pub const SHOULDER_WIDTH_EXTENSION_EVIDENCE: &str = "docs/persona/research/mhr-identity-parity-probe.json fit.failure_analysis: Female/UnderWeight shoulder_joint_span residual +3.6746 cm at the release limit -0.2; relaxed bounds (-0.6,0.6) fit scale_shoulder_width=-0.3838 with max residual 0.0001 cm.";

/// Which skeleton parameter limit policy to apply. `Default` is the release.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MhrSkeletonLimitPolicy {
    /// MHR v1.2.2 `rig.npz` limits, unchanged.
    #[default]
    ReleaseV122,
    /// The release limits plus the evidence-gated `scale_shoulder_width`
    /// lower bound −0.39. Every other limit is unchanged.
    ReleaseV122WithShoulderReachExtension,
}

impl MhrSkeletonLimitPolicy {
    /// Effective `(min, max)` for `scale_shoulder_width` under this policy.
    #[must_use]
    pub const fn shoulder_width_limit(self) -> (f32, f32) {
        match self {
            Self::ReleaseV122 => (SHOULDER_WIDTH_RELEASE_MIN, SHOULDER_WIDTH_RELEASE_MAX),
            Self::ReleaseV122WithShoulderReachExtension => {
                (SHOULDER_WIDTH_EXTENSION_MIN, SHOULDER_WIDTH_EXTENSION_MAX)
            }
        }
    }

    /// Whether `scale_shoulder_width` value is allowed under this policy.
    #[must_use]
    pub fn allows_shoulder_width(self, value: f32) -> bool {
        let (lo, hi) = self.shoulder_width_limit();
        value.is_finite() && value >= lo && value <= hi
    }

    /// Whether this policy is the opt-in extension (vs. the release default).
    #[must_use]
    pub const fn is_extension(self) -> bool {
        matches!(self, Self::ReleaseV122WithShoulderReachExtension)
    }

    /// Evidence for the extension; `None` for the untouched release policy.
    #[must_use]
    pub const fn evidence(self) -> Option<&'static str> {
        match self {
            Self::ReleaseV122 => None,
            Self::ReleaseV122WithShoulderReachExtension => Some(SHOULDER_WIDTH_EXTENSION_EVIDENCE),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_is_default_and_untouched() {
        let p = MhrSkeletonLimitPolicy::default();
        assert_eq!(p, MhrSkeletonLimitPolicy::ReleaseV122);
        assert_eq!(p.shoulder_width_limit(), (-0.2, 0.2));
        assert_eq!(SHOULDER_WIDTH_RELEASE_MIN, -0.2);
        assert_eq!(SHOULDER_WIDTH_RELEASE_MAX, 0.2);
        assert!(!p.is_extension());
        assert!(p.evidence().is_none());
        assert!(p.allows_shoulder_width(-0.2));
        assert!(p.allows_shoulder_width(0.2));
        assert!(!p.allows_shoulder_width(-0.2001));
        assert!(!p.allows_shoulder_width(0.2001));
    }

    #[test]
    fn shoulder_extension_is_opt_in_and_evidence_backed() {
        let ext = MhrSkeletonLimitPolicy::ReleaseV122WithShoulderReachExtension;
        assert!(ext.is_extension());
        assert_eq!(ext.shoulder_width_limit(), (-0.39, 0.2));
        assert!(
            ext.evidence()
                .unwrap()
                .contains("scale_shoulder_width=-0.3838")
        );
        assert!(ext.allows_shoulder_width(-0.3838));
        assert!(ext.allows_shoulder_width(-0.39));
        assert!(!ext.allows_shoulder_width(-0.3901));
        assert!(!ext.allows_shoulder_width(0.2001));
        // It did not silently become the default or widen the other side.
        assert_eq!(
            MhrSkeletonLimitPolicy::default().shoulder_width_limit(),
            (-0.2, 0.2)
        );
        assert_eq!(ext.shoulder_width_limit().1, SHOULDER_WIDTH_RELEASE_MAX);
    }

    #[test]
    fn extension_is_exactly_the_failure_evidence_from_the_parity_probe() {
        let probe: serde_json::Value = serde_json::from_str(include_str!(
            "../../../docs/persona/research/mhr-identity-parity-probe.json"
        ))
        .unwrap();
        let failure = &probe["fit"]["failure_analysis"];
        assert_eq!(failure["binding_param"], "scale_shoulder_width");
        assert_eq!(failure["binding_bound"], "min");
        assert_eq!(
            failure["binding_value"].as_f64().unwrap() as f32,
            SHOULDER_WIDTH_RELEASE_MIN
        );
        assert_eq!(failure["residual_measure"], "shoulder_joint_span");
        let required = failure["relaxed_shoulder_width_fit"]["scale_shoulder_width"]
            .as_f64()
            .unwrap() as f32;
        assert!(required < SHOULDER_WIDTH_RELEASE_MIN);
        assert!(required >= SHOULDER_WIDTH_EXTENSION_MIN);
        assert!(
            MhrSkeletonLimitPolicy::ReleaseV122WithShoulderReachExtension
                .allows_shoulder_width(required)
        );
        assert!(!MhrSkeletonLimitPolicy::ReleaseV122.allows_shoulder_width(required));
        assert!(
            failure["relaxed_shoulder_width_fit"]["max_abs_residual_cm"]
                .as_f64()
                .unwrap()
                < 0.01
        );
    }
}
