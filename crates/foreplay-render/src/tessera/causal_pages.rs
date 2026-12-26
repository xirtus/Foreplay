// SPDX-License-Identifier: MPL-2.0
//! Camera-independent response demand over versioned WorldField snapshots.

use std::collections::BTreeMap;

use crate::rays_house::sasos_world_slab::{
    DemandPagedRayFaultRing, RayFaultReason, RayFaultToken32,
};
use bevy_math::Vec3;
use foreplay_core::causal_field::{
    FIELD_CHUNK_X, FIELD_CHUNK_Y, FIELD_CHUNK_Z, FieldCellCoord, FieldChunkCoord, WorldField,
    WorldFieldCell32,
};
use thiserror::Error;

const MAX_PAGES_PER_FOOTPRINT: u128 = 256;

/// Stable physical surface and WorldField chunk ID. Vertically stacked surfaces keep distinct IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CausalResponsePageKey {
    pub surface_id: u64,
    pub chunk: FieldChunkCoord,
}

/// A request key independent of view visibility, culling, and GPU residency.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CausalActorPageRequest {
    pub actor_id: u64,
    pub page: CausalResponsePageKey,
}

/// Identity of the authoritative snapshot and calibrated query domain.
/// Advance the revision when source state or ownership changes. Use a separate domain for
/// different environmental or contact assumptions that affect the certified response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CausalResponseScope {
    pub revision: u64,
    pub domain_id: u64,
}

/// Conservative bound supplied by the response evaluator for one complete fine cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalFineGripBound {
    pub surface_id: u64,
    pub min_mu: f32,
    pub max_mu: f32,
}

/// Opaque summary of the cells that were actually checked against the authoritative snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalGripCertificate {
    page: CausalResponsePageKey,
    scope: CausalResponseScope,
    cell_size_m: f32,
    coverage: CellRange,
    card_id: u16,
    min_mu: f32,
    max_mu: f32,
}

/// A footprint moving from `start` to `end`. Extents are world-axis envelopes over the sweep.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalSweptFootprint {
    pub actor_id: u64,
    pub surface_id: u64,
    pub start: Vec3,
    pub end: Vec3,
    pub half_extent_m: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalGripQuery {
    pub threshold_mu: f32,
    /// Maximum acceptable width of the total certified friction interval for this query.
    pub max_span_mu: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CausalGripDecision {
    BelowThreshold,
    AtOrAboveThreshold,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CausalFootprintPlan {
    Coarse {
        card_id: u16,
        min_mu: f32,
        max_mu: f32,
        decision: CausalGripDecision,
    },
    /// Read from the authoritative fine field. Requests are ordered by stable page key.
    Fine {
        requests: Vec<CausalActorPageRequest>,
    },
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum CausalPageError {
    #[error("invalid causal footprint coordinates, extents, grid scale or grip query")]
    InvalidInput,
    #[error("causal footprint exceeds the page request budget")]
    TooManyPages,
}

/// Build a certificate covering every cell in the inclusive bounds, within a single page.
/// Absent cells, mixed response cards, missing evaluator bounds, and mixed surface ownership
/// leave the page uncertified. Bounds must include the evaluator's full declared query domain.
pub fn build_causal_grip_certificate(
    field: &WorldField,
    page: CausalResponsePageKey,
    scope: CausalResponseScope,
    bounds: [FieldCellCoord; 2],
    mut bound: impl FnMut(FieldCellCoord, &WorldFieldCell32) -> Option<CausalFineGripBound>,
) -> Option<CausalGripCertificate> {
    let [min, max] = bounds;
    let coverage = CellRange { min, max };
    if !field.cell_size_m.is_finite()
        || field.cell_size_m <= 0.0
        || !within(min, max)
        || min.to_chunk_and_local().0 != page.chunk
        || max.to_chunk_and_local().0 != page.chunk
    {
        return None;
    }
    let card_id = field.get_cell(min)?.response_palette_id();
    let mut min_mu = f32::INFINITY;
    let mut max_mu = 0.0_f32;
    for x in min.x..=max.x {
        for y in min.y..=max.y {
            for z in min.z..=max.z {
                let coord = FieldCellCoord { x, y, z };
                let cell = field.get_cell(coord)?;
                let value = bound(coord, cell)?;
                if cell.response_palette_id() != card_id
                    || value.surface_id != page.surface_id
                    || !nonnegative_finite(value.min_mu)
                    || !nonnegative_finite(value.max_mu)
                    || value.min_mu > value.max_mu
                {
                    return None;
                }
                min_mu = min_mu.min(value.min_mu);
                max_mu = max_mu.max(value.max_mu);
            }
        }
    }
    Some(CausalGripCertificate {
        page,
        scope,
        cell_size_m: field.cell_size_m,
        coverage,
        card_id,
        min_mu,
        max_mu,
    })
}

/// Evaluate the swept footprint against coarse summaries or demand fine authoritative cells.
/// The swept AABB deliberately includes every potentially touched cell. A result spanning the
/// requested threshold, the allowed interval width, or a material seam demands fine data.
pub fn plan_causal_grip_footprint(
    field: &WorldField,
    certificates: &BTreeMap<CausalResponsePageKey, CausalGripCertificate>,
    scope: CausalResponseScope,
    footprint: CausalSweptFootprint,
    query: CausalGripQuery,
) -> Result<CausalFootprintPlan, CausalPageError> {
    if !footprint.start.is_finite()
        || !footprint.end.is_finite()
        || !footprint.half_extent_m.is_finite()
        || footprint.half_extent_m.min_element() < 0.0
        || !nonnegative_finite(query.threshold_mu)
        || !nonnegative_finite(query.max_span_mu)
        || !field.cell_size_m.is_finite()
        || field.cell_size_m <= 0.0
    {
        return Err(CausalPageError::InvalidInput);
    }
    let to_cell = |pos: Vec3| {
        let scaled = pos * field.cell_size_m.recip();
        if scaled.is_finite()
            && scaled.min_element() >= i32::MIN as f32
            && scaled.max_element() < i32::MAX as f32
        {
            Ok(field.world_to_cell(pos))
        } else {
            Err(CausalPageError::InvalidInput)
        }
    };
    let min = to_cell(footprint.start.min(footprint.end) - footprint.half_extent_m)?;
    let max = to_cell(footprint.start.max(footprint.end) + footprint.half_extent_m)?;
    let demand = CellRange { min, max };
    let min_chunk = min.to_chunk_and_local().0;
    let max_chunk = max.to_chunk_and_local().0;
    let count = (i64::from(max_chunk.x) - i64::from(min_chunk.x) + 1) as u128
        * (i64::from(max_chunk.y) - i64::from(min_chunk.y) + 1) as u128
        * (i64::from(max_chunk.z) - i64::from(min_chunk.z) + 1) as u128;
    if count > MAX_PAGES_PER_FOOTPRINT {
        return Err(CausalPageError::TooManyPages);
    }
    let mut requests = Vec::with_capacity(count as usize);
    for x in min_chunk.x..=max_chunk.x {
        for y in min_chunk.y..=max_chunk.y {
            for z in min_chunk.z..=max_chunk.z {
                requests.push(CausalActorPageRequest {
                    actor_id: footprint.actor_id,
                    page: CausalResponsePageKey {
                        surface_id: footprint.surface_id,
                        chunk: FieldChunkCoord { x, y, z },
                    },
                });
            }
        }
    }

    if let Some(coarse) = combine_certificates(field, certificates, scope, demand, query, &requests)
    {
        return Ok(coarse);
    }
    Ok(CausalFootprintPlan::Fine { requests })
}

fn combine_certificates(
    field: &WorldField,
    certificates: &BTreeMap<CausalResponsePageKey, CausalGripCertificate>,
    scope: CausalResponseScope,
    demand: CellRange,
    query: CausalGripQuery,
    requests: &[CausalActorPageRequest],
) -> Option<CausalFootprintPlan> {
    let card_id = certificates.get(&requests.first()?.page)?.card_id;
    let mut min_mu = f32::INFINITY;
    let mut max_mu = 0.0_f32;
    for request in requests {
        let certificate = certificates.get(&request.page)?;
        if certificate.scope != scope
            || certificate.page != request.page
            || certificate.cell_size_m != field.cell_size_m
            || certificate.card_id != card_id
            || !certificate
                .coverage
                .contains(intersect_page(demand, request.page.chunk))
        {
            return None;
        }
        min_mu = min_mu.min(certificate.min_mu);
        max_mu = max_mu.max(certificate.max_mu);
    }
    if max_mu - min_mu > query.max_span_mu {
        return None;
    }
    let decision = if min_mu >= query.threshold_mu {
        CausalGripDecision::AtOrAboveThreshold
    } else if max_mu < query.threshold_mu {
        CausalGripDecision::BelowThreshold
    } else {
        return None;
    };
    Some(CausalFootprintPlan::Coarse {
        card_id,
        min_mu,
        max_mu,
        decision,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CellRange {
    min: FieldCellCoord,
    max: FieldCellCoord,
}

impl CellRange {
    fn contains(self, other: Self) -> bool {
        within(self.min, other.min) && within(other.max, self.max)
    }
}

fn within(a: FieldCellCoord, b: FieldCellCoord) -> bool {
    a.x <= b.x && a.y <= b.y && a.z <= b.z
}

fn intersect_page(demand: CellRange, chunk: FieldChunkCoord) -> CellRange {
    let [x_dim, y_dim, z_dim] = [
        FIELD_CHUNK_X as i32,
        FIELD_CHUNK_Y as i32,
        FIELD_CHUNK_Z as i32,
    ];
    let x0 = chunk.x * x_dim;
    let y0 = chunk.y * y_dim;
    let z0 = chunk.z * z_dim;
    CellRange {
        min: FieldCellCoord {
            x: demand.min.x.max(x0),
            y: demand.min.y.max(y0),
            z: demand.min.z.max(z0),
        },
        max: FieldCellCoord {
            x: demand.max.x.min(x0 + (x_dim - 1)),
            y: demand.max.y.min(y0 + (y_dim - 1)),
            z: demand.max.z.min(z0 + (z_dim - 1)),
        },
    }
}

/// A `DgfBlock128` causal-page invalidation descriptor routed into [`DemandPagedRayFaultRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DgfCausalPageFault {
    pub page: CausalResponsePageKey,
    pub dgf_block_index: u32,
    pub epoch: u32,
    pub nvme_lba_start: u64,
    pub byte_len: u32,
}

/// Deterministic 64-bit fault page ID combining a [`CausalResponsePageKey`] and `dgf_block_index`.
#[inline]
#[must_use]
pub fn causal_dgf_fault_page_id(page: CausalResponsePageKey, dgf_block_index: u32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for word in [
        page.surface_id,
        page.chunk.x as u32 as u64,
        page.chunk.y as u32 as u64,
        page.chunk.z as u32 as u64,
        dgf_block_index as u64,
    ] {
        h ^= word;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Invalidate a single `DgfBlock128` causal page in `certificates` and emit a non-blocking
/// [`RayFaultToken32`] (`RayFaultReason::DgfBlockInvalidated`) into `fault_ring`.
///
/// Unrelated page certificates remain untouched and frame pacing never stalls.
/// Returns `Ok(true)` if an existing certificate was removed, `Ok(false)` if the page was
/// already uncertified (a dirty fault token is still emitted).
pub fn invalidate_dgf_block_page(
    certificates: &mut BTreeMap<CausalResponsePageKey, CausalGripCertificate>,
    fault_ring: &mut DemandPagedRayFaultRing,
    fault: DgfCausalPageFault,
) -> Result<bool, CausalPageError> {
    if fault.byte_len == 0 {
        return Err(CausalPageError::InvalidInput);
    }
    let removed = certificates.remove(&fault.page).is_some();
    let page_id = causal_dgf_fault_page_id(fault.page, fault.dgf_block_index);
    let token = RayFaultToken32::new(
        page_id,
        fault.nvme_lba_start,
        fault.byte_len,
        RayFaultReason::DgfBlockInvalidated,
        fault.epoch,
        100,
    );
    if !fault_ring.push_fault(token) {
        return Err(CausalPageError::TooManyPages);
    }
    Ok(removed)
}

fn nonnegative_finite(value: f32) -> bool {
    value.is_finite() && value >= 0.0
}

#[cfg(test)]
mod tests {
    use foreplay_core::causal_field::{ResponseCardId, ResponseEnv, ResponsePalette};

    use super::*;

    const ROAD: u64 = 11;
    const BRIDGE: u64 = 12;
    const SCOPE: CausalResponseScope = CausalResponseScope {
        revision: 8,
        domain_id: 3,
    };
    const QUERY: CausalGripQuery = CausalGripQuery {
        threshold_mu: 0.5,
        max_span_mu: 0.10,
    };

    fn road() -> WorldField {
        let mut field = WorldField::new(0.125);
        let dry = WorldFieldCell32::with_card(ResponseCardId::Granite, 12.0);
        for x in -8..8 {
            for z in 0..8 {
                field.set_cell(FieldCellCoord { x, y: 0, z }, dry);
            }
        }
        field
    }

    fn page(x: i32, surface_id: u64) -> CausalResponsePageKey {
        CausalResponsePageKey {
            surface_id,
            chunk: FieldChunkCoord { x, y: 0, z: 0 },
        }
    }

    fn bounds(page: CausalResponsePageKey, y: i32) -> [FieldCellCoord; 2] {
        let x = page.chunk.x * FIELD_CHUNK_X as i32;
        [
            FieldCellCoord { x, y, z: 0 },
            FieldCellCoord { x: x + 7, y, z: 7 },
        ]
    }

    fn actor() -> CausalSweptFootprint {
        CausalSweptFootprint {
            actor_id: 42,
            surface_id: ROAD,
            start: Vec3::new(-0.2, 0.05, 0.3),
            end: Vec3::new(0.2, 0.05, 0.3),
            half_extent_m: Vec3::new(0.03, 0.0, 0.07),
        }
    }

    fn dry_certificates(
        field: &WorldField,
    ) -> BTreeMap<CausalResponsePageKey, CausalGripCertificate> {
        let palette = ResponsePalette::curated_default();
        let env = ResponseEnv::default();
        [-1, 0]
            .into_iter()
            .map(|x| {
                let key = page(x, ROAD);
                let cert =
                    build_causal_grip_certificate(field, key, SCOPE, bounds(key, 0), |_, cell| {
                        let grip = palette
                            .get(cell.response_palette_id())
                            .evaluate(cell, &env)
                            .friction_mu;
                        Some(CausalFineGripBound {
                            surface_id: ROAD,
                            min_mu: grip,
                            max_mu: grip,
                        })
                    })
                    .expect("complete dry road");
                (key, cert)
            })
            .collect()
    }

    #[test]
    fn tessera_causal_demand_certifies_dry_road_across_negative_chunk_seam() {
        let field = road();
        let certs = dry_certificates(&field);
        let original = plan_causal_grip_footprint(&field, &certs, SCOPE, actor(), QUERY).unwrap();
        assert!(matches!(original, CausalFootprintPlan::Coarse {
            decision: CausalGripDecision::AtOrAboveThreshold, card_id, min_mu, max_mu,
        } if card_id == ResponseCardId::Granite.as_u16() && min_mu == max_mu && min_mu > 0.5));

        let stale = CausalResponseScope {
            revision: SCOPE.revision + 1,
            ..SCOPE
        };
        let fine = CausalFootprintPlan::Fine {
            requests: [-1, 0]
                .map(|x| CausalActorPageRequest {
                    actor_id: actor().actor_id,
                    page: page(x, ROAD),
                })
                .to_vec(),
        };
        assert_eq!(
            plan_causal_grip_footprint(&field, &certs, stale, actor(), QUERY).unwrap(),
            fine
        );
        let reverse = CausalSweptFootprint {
            start: actor().end,
            end: actor().start,
            ..actor()
        };
        assert_eq!(
            plan_causal_grip_footprint(&field, &certs, stale, reverse, QUERY).unwrap(),
            fine
        );
        let outside_domain = CausalResponseScope {
            domain_id: SCOPE.domain_id + 1,
            ..SCOPE
        };
        assert_eq!(
            plan_causal_grip_footprint(&field, &certs, outside_domain, actor(), QUERY).unwrap(),
            fine
        );
    }

    #[test]
    fn tessera_causal_demand_keeps_thin_stripes_and_stacked_surfaces_fine() {
        let mut field = road();
        let key = page(0, ROAD);
        // A one-cell-wide strip carries low calibrated grip within the same material card.
        let stripe = |coord: FieldCellCoord, _cell: &WorldFieldCell32| {
            let mu = if coord.x == 0 { 0.2 } else { 0.8 };
            Some(CausalFineGripBound {
                surface_id: ROAD,
                min_mu: mu,
                max_mu: mu,
            })
        };
        let strip_cert =
            build_causal_grip_certificate(&field, key, SCOPE, bounds(key, 0), stripe).unwrap();
        let mut certs = dry_certificates(&field);
        certs.insert(key, strip_cert);
        let query = CausalGripQuery {
            max_span_mu: 1.0,
            ..QUERY
        };
        assert!(
            matches!(plan_causal_grip_footprint(&field, &certs, SCOPE, actor(), query).unwrap(),
            CausalFootprintPlan::Fine { requests } if requests.len() == 2)
        );

        let ice = WorldFieldCell32::with_card(ResponseCardId::WetSlush, -4.0);
        for z in 0..8 {
            field.set_cell(FieldCellCoord { x: 0, y: 0, z }, ice);
        }
        assert!(
            build_causal_grip_certificate(&field, key, SCOPE, bounds(key, 0), stripe).is_none()
        );

        let bridge_key = page(0, BRIDGE);
        let bridge = CausalSweptFootprint {
            surface_id: BRIDGE,
            start: Vec3::new(0.2, 0.18, 0.3),
            end: Vec3::new(0.3, 0.18, 0.3),
            ..actor()
        };
        assert!(
            build_causal_grip_certificate(&field, bridge_key, SCOPE, bounds(bridge_key, 1), stripe)
                .is_none()
        );
        assert_eq!(
            plan_causal_grip_footprint(&field, &certs, SCOPE, bridge, query).unwrap(),
            CausalFootprintPlan::Fine {
                requests: vec![CausalActorPageRequest {
                    actor_id: bridge.actor_id,
                    page: bridge_key
                }]
            }
        );
    }

    #[test]
    fn tessera_causal_demand_rejects_missing_bounds_and_unbounded_requests() {
        let field = road();
        let certs = dry_certificates(&field);
        let too_far = CausalSweptFootprint {
            end: Vec3::new(300.0, 0.05, 0.3),
            ..actor()
        };
        let invalid = CausalSweptFootprint {
            half_extent_m: Vec3::splat(f32::INFINITY),
            ..actor()
        };
        assert_eq!(
            plan_causal_grip_footprint(&field, &certs, SCOPE, too_far, QUERY),
            Err(CausalPageError::TooManyPages)
        );
        assert_eq!(
            plan_causal_grip_footprint(&field, &certs, SCOPE, invalid, QUERY),
            Err(CausalPageError::InvalidInput)
        );

        let above = CausalSweptFootprint {
            half_extent_m: Vec3::new(0.03, 0.08, 0.07),
            ..actor()
        };
        assert!(
            matches!(plan_causal_grip_footprint(&field, &certs, SCOPE, above, QUERY).unwrap(),
            CausalFootprintPlan::Fine { requests } if requests.len() == 4)
        );
    }

    #[test]
    fn tessera_dgf_invalidation_emits_fault_token_without_touching_unrelated_pages() {
        let field = road();
        let mut certs = dry_certificates(&field);
        let mut fault_ring = DemandPagedRayFaultRing::default();

        let dirty_page = page(0, ROAD);
        let clean_page = page(-1, ROAD);
        assert!(certs.contains_key(&dirty_page));
        assert!(certs.contains_key(&clean_page));

        let removed = invalidate_dgf_block_page(
            &mut certs,
            &mut fault_ring,
            DgfCausalPageFault {
                page: dirty_page,
                dgf_block_index: 17,
                epoch: 9,
                nvme_lba_start: 4096,
                byte_len: 16 * 1024,
            },
        )
        .unwrap();
        assert!(removed);
        assert!(!certs.contains_key(&dirty_page));
        assert!(certs.contains_key(&clean_page));
        assert_eq!(fault_ring.len(), 1);

        // Query touching ONLY the unrelated clean page stays Coarse.
        let clean_actor = CausalSweptFootprint {
            actor_id: 9,
            surface_id: ROAD,
            start: Vec3::new(-0.5, 0.05, 0.3),
            end: Vec3::new(-0.2, 0.05, 0.3),
            half_extent_m: Vec3::new(0.02, 0.0, 0.02),
        };
        assert!(matches!(
            plan_causal_grip_footprint(&field, &certs, SCOPE, clean_actor, QUERY).unwrap(),
            CausalFootprintPlan::Coarse { .. }
        ));

        // Query touching the invalidated page falls back to Fine.
        let dirty_actor = CausalSweptFootprint {
            actor_id: 10,
            surface_id: ROAD,
            start: Vec3::new(0.2, 0.05, 0.3),
            end: Vec3::new(0.5, 0.05, 0.3),
            half_extent_m: Vec3::new(0.02, 0.0, 0.02),
        };
        assert!(matches!(
            plan_causal_grip_footprint(&field, &certs, SCOPE, dirty_actor, QUERY).unwrap(),
            CausalFootprintPlan::Fine { requests } if requests.len() == 1 && requests[0].page == dirty_page
        ));

        // Pumping the fault ring publishes the invalidated DGF block inside the < 2 ms budget.
        let receipt = fault_ring.pump_frame(1, true);
        assert_eq!(receipt.pages_published, 1);
        assert_eq!(receipt.cpu_bounce_bytes, 0);
        assert!(receipt.elapsed_us < 2_000);
        let page_id = causal_dgf_fault_page_id(dirty_page, 17);
        assert!(fault_ring.page_record(page_id).is_some());
    }
}
