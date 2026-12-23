// SPDX-License-Identifier: GPL-3.0-only
//! Byte-constrained selection across measured encoding candidates (TMEM-Zero M-114).

use std::collections::BTreeMap;
use std::ops::Bound::{Excluded, Unbounded};

use foreplay_player::{
    FPCK_V2_ALIGNMENT, FPCK_V2_HEADER_BYTES, FPCK_V2_TOC_ENTRY_BYTES, FpckV2Error, FpckV2SlabInput,
    FpckV2SlabKind, encode_fpck_v2_aligned,
};

/// Cost of one encoded representation of an asset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RateDistortionCandidate {
    /// Encoded size, including any overhead that varies by candidate.
    pub bytes: u64,
    /// Nonnegative, fixed-point distortion on a common scale. Lower is better.
    pub distortion: u64,
}

/// Minimum-distortion selection among the supplied candidates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RateDistortionSelection {
    /// One index into the candidate slice for each asset, in input order.
    pub candidate_indices: Vec<usize>,
    /// Combined encoded size, including fixed overhead.
    pub total_bytes: u64,
    /// Sum of the per-candidate distortion scores.
    pub total_distortion: u128,
}

/// A measured candidate set could not be optimized within the given limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RateDistortionError {
    #[error("asset {asset_index} has no encoding candidates")]
    NoCandidates { asset_index: usize },
    #[error("the smallest complete encoding exceeds the {budget} B budget")]
    BudgetExceeded { budget: u64 },
    #[error(
        "exact rate-distortion search exceeded its {state_limit}-state limit at asset {asset_index}"
    )]
    StateLimit {
        state_limit: usize,
        asset_index: usize,
    },
}

/// A pre-encoded candidate for one archive slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RateDistortionSlab<'a> {
    pub kind: FpckV2SlabKind,
    pub payload: &'a [u8],
    /// Fixed-point distortion on the same scale as the other assets.
    pub distortion: u64,
}

/// A size-constrained archive and its measured encoding choices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RateDistortionArchive {
    pub bytes: Vec<u8>,
    pub selection: RateDistortionSelection,
}

/// Failure to select or encode a size-constrained archive.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RateDistortionPackError {
    #[error(transparent)]
    Selection(#[from] RateDistortionError),
    #[error(transparent)]
    Archive(#[from] FpckV2Error),
    #[error("estimated archive size {estimated} B differs from the encoded size {actual} B")]
    SizeMismatch { estimated: u64, actual: u64 },
}

use super::ImpossiblePortTargetProfile;

/// Causal artifact families wired into rate-distortion `.fpck-v2` tier exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum CausalBundleArtifactKind {
    FhdaRecipe,
    CompactWorldSeed,
    FntcV2Material,
    ExtFpCausalField,
    MicroCartridgeScene,
}

impl CausalBundleArtifactKind {
    /// Canonical `.fpck-v2` slab kind for this causal bundle artifact.
    #[must_use]
    pub const fn slab_kind(self) -> FpckV2SlabKind {
        match self {
            Self::FntcV2Material => FpckV2SlabKind::FntcMaterialWeights,
            Self::MicroCartridgeScene => FpckV2SlabKind::MicroCartridgeScene,
            Self::FhdaRecipe | Self::CompactWorldSeed | Self::ExtFpCausalField => {
                FpckV2SlabKind::Custom
            }
        }
    }
}

/// Named multi-candidate artifact passed to [`pack_causal_tier_bundle`].
#[derive(Clone, Debug)]
pub struct CausalBundleAssetOptions<'a> {
    pub kind: CausalBundleArtifactKind,
    pub label: &'a str,
    pub candidates: Vec<RateDistortionSlab<'a>>,
}

/// Summary of one selected artifact inside [`CausalRateDistortionBundle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CausalSelectedArtifact {
    pub kind: CausalBundleArtifactKind,
    pub label: String,
    pub slab_id: u32,
    pub candidate_index: usize,
    pub payload_bytes: usize,
    pub distortion: u64,
}

/// Rate-distortion-packed `.fpck-v2` archive containing `.fhda`, `CompactWorldSeed`,
/// `.fntc-v2`, and `EXT_fp_causal_field` slabs within a target profile's byte budget.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CausalRateDistortionBundle {
    pub archive: RateDistortionArchive,
    pub selected: Vec<CausalSelectedArtifact>,
}

/// Select optimal representations across `.fhda`, `CompactWorldSeed`, `.fntc-v2`, and
/// `EXT_fp_causal_field` candidates and package them into a `.fpck-v2` archive fitting `target`.
pub fn pack_causal_tier_bundle(
    assets: &[CausalBundleAssetOptions<'_>],
    target: ImpossiblePortTargetProfile,
    state_limit: usize,
) -> Result<CausalRateDistortionBundle, RateDistortionPackError> {
    let slices: Vec<&[RateDistortionSlab<'_>]> =
        assets.iter().map(|a| a.candidates.as_slice()).collect();
    let archive = pack(&slices, target.budget().max_disk_bytes, state_limit)?;
    let selected = assets
        .iter()
        .zip(&archive.selection.candidate_indices)
        .enumerate()
        .map(|(slab_id, (asset, &choice))| {
            let slab = asset.candidates[choice];
            CausalSelectedArtifact {
                kind: asset.kind,
                label: asset.label.to_string(),
                slab_id: slab_id as u32,
                candidate_index: choice,
                payload_bytes: slab.payload.len(),
                distortion: slab.distortion,
            }
        })
        .collect();
    Ok(CausalRateDistortionBundle { archive, selected })
}

pub(super) fn pack(
    assets: &[&[RateDistortionSlab<'_>]],
    budget: u64,
    state_limit: usize,
) -> Result<RateDistortionArchive, RateDistortionPackError> {
    u32::try_from(assets.len()).map_err(|_| FpckV2Error::OffsetOverflow)?;
    let fixed_bytes =
        (FPCK_V2_TOC_ENTRY_BYTES as u64) * (assets.len() as u64) + FPCK_V2_HEADER_BYTES as u64;
    let rates: Vec<Vec<_>> = assets
        .iter()
        .map(|candidates| {
            candidates
                .iter()
                .map(|slab| {
                    let bytes = slab
                        .payload
                        .len()
                        .checked_next_multiple_of(FPCK_V2_ALIGNMENT)
                        .ok_or(FpckV2Error::OffsetOverflow)?;
                    Ok(RateDistortionCandidate {
                        bytes: bytes as u64,
                        distortion: slab.distortion,
                    })
                })
                .collect::<Result<Vec<_>, FpckV2Error>>()
        })
        .collect::<Result<_, _>>()?;
    let rate_slices: Vec<_> = rates.iter().map(Vec::as_slice).collect();
    let selection = select(&rate_slices, budget, fixed_bytes, state_limit)?;
    let slabs: Vec<_> = assets
        .iter()
        .zip(&selection.candidate_indices)
        .enumerate()
        .map(|(asset_index, (candidates, &choice))| {
            let slab = candidates[choice];
            FpckV2SlabInput::new(slab.kind, asset_index as u32, slab.payload)
        })
        .collect();
    let bytes = encode_fpck_v2_aligned(&slabs, 0)?;
    let actual = bytes.len() as u64;
    if actual != selection.total_bytes {
        return Err(RateDistortionPackError::SizeMismatch {
            estimated: selection.total_bytes,
            actual,
        });
    }
    Ok(RateDistortionArchive { bytes, selection })
}

#[derive(Clone, Copy)]
struct State {
    distortion: u128,
    previous: Option<usize>,
    candidate: usize,
}

pub(super) fn select(
    assets: &[&[RateDistortionCandidate]],
    budget: u64,
    fixed_bytes: u64,
    state_limit: usize,
) -> Result<RateDistortionSelection, RateDistortionError> {
    let minimum_bytes: Vec<u64> = assets
        .iter()
        .enumerate()
        .map(|(asset_index, candidates)| {
            candidates
                .iter()
                .map(|candidate| candidate.bytes)
                .min()
                .ok_or(RateDistortionError::NoCandidates { asset_index })
        })
        .collect::<Result<_, _>>()?;
    let mut reserved = minimum_bytes
        .iter()
        .try_fold(fixed_bytes, |sum, &bytes| sum.checked_add(bytes))
        .filter(|&bytes| bytes <= budget)
        .ok_or(RateDistortionError::BudgetExceeded { budget })?
        - fixed_bytes;

    // A state can only improve on a cheaper state by having lower distortion.
    // Keeping only this frontier remains exact even for discrete candidates that
    // cannot win for any Lagrange multiplier. Trace indices survive pruning.
    let mut trace = Vec::<State>::new();
    let mut frontier = BTreeMap::from([(fixed_bytes, (0_u128, None))]);
    for (asset_index, candidates) in assets.iter().enumerate() {
        reserved -= minimum_bytes[asset_index];
        let byte_limit = budget - reserved;
        let mut next = BTreeMap::<u64, State>::new();
        for (previous_bytes, (previous_distortion, previous)) in frontier {
            for (candidate, encoding) in candidates.iter().enumerate() {
                if encoding.bytes > byte_limit - previous_bytes {
                    continue;
                }
                let bytes = previous_bytes + encoding.bytes;
                let distortion = previous_distortion + u128::from(encoding.distortion);
                if next
                    .range(..=bytes)
                    .next_back()
                    .is_some_and(|(_, state)| state.distortion <= distortion)
                {
                    continue;
                }
                while let Some((&cost, state)) = next.range((Excluded(bytes), Unbounded)).next()
                    && state.distortion >= distortion
                {
                    next.remove(&cost);
                }
                next.insert(
                    bytes,
                    State {
                        distortion,
                        previous,
                        candidate,
                    },
                );
                if next.len() > state_limit - trace.len() {
                    return Err(RateDistortionError::StateLimit {
                        state_limit,
                        asset_index,
                    });
                }
            }
        }
        frontier = next
            .into_iter()
            .map(|(bytes, state)| {
                let trace_index = trace.len();
                trace.push(state);
                (bytes, (state.distortion, Some(trace_index)))
            })
            .collect();
    }

    // Distortion strictly decreases as bytes increase along the frontier.
    let (total_bytes, (total_distortion, mut previous)) = frontier
        .pop_last()
        .expect("the cheapest complete encoding fits the budget");
    let mut candidate_indices = Vec::with_capacity(assets.len());
    while let Some(index) = previous {
        let state = trace[index];
        candidate_indices.push(state.candidate);
        previous = state.previous;
    }
    candidate_indices.reverse();
    Ok(RateDistortionSelection {
        candidate_indices,
        total_bytes,
        total_distortion,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ImpossiblePortTargetProfile, ImpossiblePortTranscoder};

    fn candidate(bytes: u64, distortion: u64) -> RateDistortionCandidate {
        RateDistortionCandidate { bytes, distortion }
    }

    #[test]
    fn pack_budget_accounts_for_padding_and_mounts_selected_slabs() {
        use foreplay_player::FpckV2ZeroCopyView;

        let larger = [8; 65];
        let smaller = [9; 61];
        let ballast = vec![42; 65_280];
        let options = [
            RateDistortionSlab {
                kind: FpckV2SlabKind::Custom,
                payload: &larger,
                distortion: 0,
            },
            RateDistortionSlab {
                kind: FpckV2SlabKind::Custom,
                payload: &smaller,
                distortion: 1,
            },
        ];
        let fixed = [RateDistortionSlab {
            kind: FpckV2SlabKind::Custom,
            payload: &ballast,
            distortion: 0,
        }];
        let archive = ImpossiblePortTranscoder::pack_asset_encodings(
            &[&options, &fixed],
            ImpossiblePortTargetProfile::MicroDemo_64KiB,
            32,
        )
        .unwrap();
        assert_eq!(archive.selection.candidate_indices, [1, 0]);
        assert_eq!(archive.bytes.len(), 65_536);
        let view = FpckV2ZeroCopyView::mount_borrowed(&archive.bytes).unwrap();
        assert_eq!(
            view.slab_bytes_verified(FpckV2SlabKind::Custom, 0).unwrap(),
            smaller
        );
        assert_eq!(
            view.slab_bytes_verified(FpckV2SlabKind::Custom, 1).unwrap(),
            ballast
        );
    }

    #[test]
    fn micro_profile_keeps_a_discrete_candidate_that_lambda_sweeps_miss() {
        let asset = [candidate(0, 10), candidate(3, 8), candidate(4, 0)];
        let scene = [candidate(13, 0)];
        let result = ImpossiblePortTranscoder::select_asset_encodings(
            &[&asset, &scene],
            ImpossiblePortTargetProfile::MicroDemo_64KiB,
            65_520,
            32,
        )
        .unwrap();
        assert_eq!(result.candidate_indices, [1, 0]);
        assert_eq!(result.total_bytes, 65_536);
        assert_eq!(result.total_distortion, 8);
    }

    #[test]
    fn frontier_matches_exhaustive_search_across_budgets() {
        let a = [candidate(0, 20), candidate(4, 9), candidate(9, 0)];
        let b = [
            candidate(2, 10),
            candidate(5, 2),
            candidate(8, 1),
            candidate(9, 2),
        ];
        let c = [candidate(3, 15), candidate(6, 4), candidate(10, 0)];
        for budget in 6..=33 {
            let mut expected = None;
            for left in a {
                for middle in b {
                    for right in c {
                        let bytes = 2 + left.bytes + middle.bytes + right.bytes;
                        let distortion =
                            u128::from(left.distortion + middle.distortion + right.distortion);
                        if bytes <= budget && expected.is_none_or(|best| (distortion, bytes) < best)
                        {
                            expected = Some((distortion, bytes));
                        }
                    }
                }
            }
            let result = select(&[&a, &b, &c], budget, 2, 128);
            assert_eq!(
                result
                    .as_ref()
                    .ok()
                    .map(|r| (r.total_distortion, r.total_bytes)),
                expected
            );
            if let Ok(result) = result {
                let selected = [
                    a[result.candidate_indices[0]],
                    b[result.candidate_indices[1]],
                    c[result.candidate_indices[2]],
                ];
                assert_eq!(
                    2 + selected.iter().map(|encoding| encoding.bytes).sum::<u64>(),
                    result.total_bytes
                );
                assert_eq!(
                    selected
                        .iter()
                        .map(|encoding| u128::from(encoding.distortion))
                        .sum::<u128>(),
                    result.total_distortion
                );
            }
        }
    }

    #[test]
    fn handles_ties_overflows_and_state_limits() {
        let zero = [candidate(0, u64::MAX), candidate(0, u64::MAX)];
        let wide = select(&[&zero, &zero], u64::MAX, u64::MAX, 2).unwrap();
        assert_eq!(wide.candidate_indices, [0, 0]);
        assert_eq!(wide.total_distortion, u128::from(u64::MAX) * 2);
        assert_eq!(
            select(&[&[candidate(1, 0)]], u64::MAX, u64::MAX, 32),
            Err(RateDistortionError::BudgetExceeded { budget: u64::MAX })
        );
        assert_eq!(
            select(&[&[]], 0, 0, 32),
            Err(RateDistortionError::NoCandidates { asset_index: 0 })
        );
        assert_eq!(
            select(&[&zero, &zero], 1, 0, 1),
            Err(RateDistortionError::StateLimit {
                state_limit: 1,
                asset_index: 1
            })
        );
    }
}
