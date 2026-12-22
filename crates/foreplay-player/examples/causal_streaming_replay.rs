// SPDX-License-Identifier: MPL-2.0
//! Headless causal field replication and actor-driven Tessera residency replay.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use bevy_math::Vec3;
use foreplay_core::causal_field::{
    ActiveTier, FieldCellCoord, FieldChunk3D, FieldChunkCoord, GaussianWaterDeposit,
    ResponseCardId, ResponseEnv, ResponsePalette, WorldField, WorldFieldCell32,
    WorldFieldCompactDiffPacket,
};
use foreplay_gameplay::surface::{ContactPatch, SurfaceResponse};
use foreplay_render::nanite_virtual_stream::{ResidentClusterPool, VramPoolBudget};
use foreplay_render::tessera::{
    CausalActorPageRequest, CausalFineGripBound, CausalFootprintPlan, CausalGripCertificate,
    CausalGripDecision, CausalGripQuery, CausalResponsePageKey, CausalResponseScope,
    CausalSweptFootprint, build_causal_grip_certificate, plan_causal_grip_footprint,
};

const CELL_M: f32 = 0.125;
const ROAD: u64 = 17;
const PAGE_BYTES: u64 = 8_192;
const MAX_ENCODED_PAGE_BYTES: u64 = 16_384;
const QUERY: CausalGripQuery = CausalGripQuery {
    threshold_mu: 0.70,
    max_span_mu: 0.08,
};

fn page(x: i32) -> CausalResponsePageKey {
    CausalResponsePageKey {
        surface_id: ROAD,
        chunk: FieldChunkCoord { x, y: 0, z: 0 },
    }
}

fn footprint() -> CausalSweptFootprint {
    CausalSweptFootprint {
        actor_id: 9,
        surface_id: ROAD,
        start: Vec3::new(-0.28, 0.06, 0.42),
        end: Vec3::new(0.30, 0.06, 0.42),
        half_extent_m: Vec3::new(0.08, 0.0, 0.07),
    }
}

fn dry_field() -> WorldField {
    let mut field = WorldField::new(CELL_M);
    let mut asphalt = WorldFieldCell32::with_card(ResponseCardId::Granite, 12.0);
    asphalt.set_moisture(0.0);
    asphalt.set_active_tier(ActiveTier::Dormant);
    for x in -8..16 {
        for z in 0..8 {
            field.set_cell(FieldCellCoord { x, y: 0, z }, asphalt);
        }
    }
    field
}

fn grip(cell: &WorldFieldCell32, palette: &ResponsePalette) -> f32 {
    let mut patch = ContactPatch::tire(Vec3::ZERO, 3500.0, 0.055);
    patch.velocity = Vec3::Z * 24.0;
    SurfaceResponse::evaluate_from_causal_cell(cell, palette, &patch).mu_static
}

fn scope(field: &WorldField) -> CausalResponseScope {
    // The replay advances one epoch per recorded edit and stays inside the epoch wrap window.
    CausalResponseScope {
        revision: u64::from(field.epoch),
        domain_id: 1,
    }
}

fn certificates(
    field: &WorldField,
    palette: &ResponsePalette,
) -> BTreeMap<CausalResponsePageKey, CausalGripCertificate> {
    (-1..=1)
        .filter_map(|x| {
            let page = page(x);
            let bounds = [
                FieldCellCoord {
                    x: x * 8,
                    y: 0,
                    z: 0,
                },
                FieldCellCoord {
                    x: x * 8 + 7,
                    y: 0,
                    z: 7,
                },
            ];
            let certificate =
                build_causal_grip_certificate(field, page, scope(field), bounds, |_, cell| {
                    let mu = grip(cell, palette);
                    Some(CausalFineGripBound {
                        surface_id: ROAD,
                        min_mu: mu,
                        max_mu: mu,
                    })
                })?;
            Some((page, certificate))
        })
        .collect()
}

fn page_path(directory: &Path, field: &WorldField, key: CausalResponsePageKey) -> PathBuf {
    directory.join(format!(
        "surface-{}-chunk-{}-{}-{}-epoch-{}.fpwd",
        key.surface_id, key.chunk.x, key.chunk.y, key.chunk.z, field.epoch
    ))
}

fn write_fixture_pages(directory: &Path, field: &WorldField) -> Result<(), Box<dyn Error>> {
    for x in -1..=1 {
        let key = page(x);
        let chunk = field
            .chunks
            .get(&key.chunk)
            .ok_or("fixture page is absent")?;
        let empty = WorldField::new(field.cell_size_m);
        let mut one_page = WorldField::new(field.cell_size_m);
        one_page.epoch = field.epoch;
        one_page.chunks.insert(key.chunk, chunk.clone());
        let packet = one_page.extract_diff_packet(&empty).encode_bytes();
        if packet.len() as u64 > MAX_ENCODED_PAGE_BYTES {
            return Err("fixture page exceeds the encoded page budget".into());
        }
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(page_path(directory, field, key))?
            .write_all(&packet)?;
    }
    Ok(())
}

fn read_fixture_page(
    directory: &Path,
    field: &WorldField,
    key: CausalResponsePageKey,
) -> Result<FieldChunk3D, Box<dyn Error>> {
    let mut bytes = Vec::new();
    fs::File::open(page_path(directory, field, key))?
        .take(MAX_ENCODED_PAGE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_ENCODED_PAGE_BYTES {
        return Err("fixture page exceeds the encoded page budget".into());
    }
    let packet = WorldFieldCompactDiffPacket::decode_bytes(&bytes)?;
    if packet.target_epoch != field.epoch
        || packet.cell_size_m != field.cell_size_m
        || packet
            .diffs
            .iter()
            .any(|diff| diff.word_mask != u8::MAX || diff.coord.to_chunk_and_local().0 != key.chunk)
        || packet.encode_bytes() != bytes
    {
        return Err("fixture page metadata does not match the requested snapshot".into());
    }
    let mut decoded = WorldField::new(field.cell_size_m);
    decoded.apply_compact_diff(&packet)?;
    decoded
        .chunks
        .remove(&key.chunk)
        .ok_or_else(|| "fixture page is empty".into())
}

/// Fixture-local derived payloads follow the existing residency pool's slots and eviction receipts.
/// The authority lives in WorldField. A new revision makes older cached payloads unreadable.
struct ResponseCache<'a> {
    slots: ResidentClusterPool,
    payloads: BTreeMap<u32, (u64, FieldChunk3D)>,
    page_store: Option<&'a Path>,
}

impl<'a> ResponseCache<'a> {
    fn new(slot_count: u64, page_store: Option<&'a Path>) -> Self {
        Self {
            slots: ResidentClusterPool::new(VramPoolBudget::new(
                slot_count * PAGE_BYTES,
                PAGE_BYTES,
                3 * PAGE_BYTES,
            )),
            payloads: BTreeMap::new(),
            page_store,
        }
    }

    fn page_id(key: CausalResponsePageKey) -> Option<u32> {
        let x = key.chunk.x;
        ((-1..=1).contains(&x) && key == page(x)).then(|| (x + 1) as u32)
    }

    fn chunk(&self, key: CausalResponsePageKey, revision: u64) -> Option<&FieldChunk3D> {
        let page = Self::page_id(key)?;
        self.slots.resident_slot(page)?;
        let (cached_revision, chunk) = self.payloads.get(&page)?;
        (*cached_revision == revision).then_some(chunk)
    }

    fn fetch(
        &mut self,
        field: &WorldField,
        key: CausalResponsePageKey,
    ) -> Result<(), Box<dyn Error>> {
        let virtual_id = Self::page_id(key).ok_or("unknown fixture page")?;
        let chunk = if let Some(directory) = self.page_store {
            read_fixture_page(directory, field, key)?
        } else {
            field
                .chunks
                .get(&key.chunk)
                .ok_or("fine page absent from authoritative field")?
                .clone()
        };
        let (_, evicted) = self
            .slots
            .stream_in_page(virtual_id)
            .ok_or("no available fixture slot")?;
        if let Some(evicted) = evicted {
            self.payloads.remove(&evicted);
        }
        self.payloads
            .insert(virtual_id, (scope(field).revision, chunk));
        Ok(())
    }

    fn fine_grip(
        &self,
        field: &WorldField,
        actor: CausalSweptFootprint,
        requests: &[CausalActorPageRequest],
        palette: &ResponsePalette,
    ) -> Option<f32> {
        let revision = scope(field).revision;
        if requests
            .iter()
            .any(|request| self.chunk(request.page, revision).is_none())
        {
            return None;
        }
        let min = field.world_to_cell(actor.start.min(actor.end) - actor.half_extent_m);
        let max = field.world_to_cell(actor.start.max(actor.end) + actor.half_extent_m);
        let mut minimum = f32::INFINITY;
        for x in min.x..=max.x {
            for y in min.y..=max.y {
                for z in min.z..=max.z {
                    let (chunk, [lx, ly, lz]) = FieldCellCoord { x, y, z }.to_chunk_and_local();
                    let source = self.chunk(
                        CausalResponsePageKey {
                            surface_id: actor.surface_id,
                            chunk,
                        },
                        revision,
                    )?;
                    let cell_index = FieldChunk3D::local_index(lx, ly, lz);
                    if !source.is_populated(cell_index) {
                        return None;
                    }
                    minimum = minimum.min(grip(&source.cells[cell_index], palette));
                }
            }
        }
        Some(minimum)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Row {
    stage: &'static str,
    min_mu: Option<f32>,
    wait_frames: u32,
    stream_ins: u64,
    evictions: u64,
    digest: u64,
}

fn resolve_fine(
    stage: &'static str,
    field: &WorldField,
    actor: CausalSweptFootprint,
    cache: &mut ResponseCache<'_>,
    requests: &[CausalActorPageRequest],
    palette: &ResponsePalette,
) -> Result<Row, Box<dyn Error>> {
    let mut row = Row {
        stage,
        min_mu: None,
        wait_frames: 0,
        stream_ins: 0,
        evictions: 0,
        digest: field.digest_fnv1a(),
    };
    if requests.len() > cache.slots.budget().max_resident_slots() {
        return Ok(row);
    }
    let initial = (
        cache.slots.total_stream_ins(),
        cache.slots.total_evictions(),
    );
    // Service at most one actor request per frame, keeping the gameplay snapshot pinned.
    for _ in 0..=requests.len() {
        row.min_mu = cache.fine_grip(field, actor, requests, palette);
        if row.min_mu.is_some() {
            break;
        }
        let Some(missing) = requests
            .iter()
            .find(|req| cache.chunk(req.page, scope(field).revision).is_none())
        else {
            break;
        };
        cache.slots.begin_frame();
        for request in requests {
            if cache.chunk(request.page, scope(field).revision).is_some()
                && let Some(id) = ResponseCache::page_id(request.page)
            {
                cache.slots.touch_page(id);
            }
        }
        cache.fetch(field, missing.page)?;
        row.wait_frames += 1;
    }
    row.stream_ins = cache.slots.total_stream_ins() - initial.0;
    row.evictions = cache.slots.total_evictions() - initial.1;
    Ok(row)
}

fn run(page_store: Option<&Path>) -> Result<(usize, usize, Vec<Row>), Box<dyn Error>> {
    let palette = ResponsePalette::curated_default();
    let dry = dry_field();
    let actor = footprint();
    let dry_certs = certificates(&dry, &palette);
    let CausalFootprintPlan::Coarse {
        min_mu,
        decision: CausalGripDecision::AtOrAboveThreshold,
        ..
    } = plan_causal_grip_footprint(&dry, &dry_certs, scope(&dry), actor, QUERY)?
    else {
        return Err("dry road could not certify the seam".into());
    };
    let mut rows = vec![Row {
        stage: "dry-coarse",
        min_mu: Some(min_mu),
        wait_frames: 0,
        stream_ins: 0,
        evictions: 0,
        digest: dry.digest_fnv1a(),
    }];

    let mut replica = WorldField::new(CELL_M);
    let checkpoint = dry.extract_diff_packet(&replica).encode_bytes();
    replica.apply_compact_diff(&WorldFieldCompactDiffPacket::decode_bytes(&checkpoint)?)?;
    if let Some(directory) = page_store {
        fs::create_dir_all(directory)?;
        write_fixture_pages(directory, &dry)?;
    }
    let mut warm = ResponseCache::new(2, page_store);
    warm.fetch(&replica, page(-1))?;
    warm.fetch(&replica, page(0))?;

    let mut wet = dry.clone();
    wet.step(1.0 / 30.0, &palette, &ResponseEnv::default());
    let receivers: Vec<_> = (2..=6).map(|z| FieldCellCoord { x: 0, y: 0, z }).collect();
    let deposit = wet
        .deposit_gaussian_water(
            GaussianWaterDeposit {
                center: wet.cell_center(FieldCellCoord { x: 0, y: 0, z: 3 }),
                sigma_m: Vec3::new(0.04, 0.05, 0.18),
                yaw_rad: 0.0,
                volume_m3: 0.003,
                max_depth_m: 0.065,
            },
            &receivers,
        )
        .ok_or("invalid wet stripe deposit")?;
    if deposit.changed_cells == 0 {
        return Err("no water deposited in fixture".into());
    }
    if let Some(directory) = page_store {
        write_fixture_pages(directory, &wet)?;
    }
    let packet = wet.extract_diff_packet(&replica).encode_bytes();
    let parsed = WorldFieldCompactDiffPacket::decode_bytes(&packet)?;
    replica.apply_compact_diff(&parsed)?;
    if replica.digest_fnv1a() != wet.digest_fnv1a() || replica.apply_compact_diff(&parsed).is_ok() {
        return Err("wetness replica diverged or accepted a duplicate epoch".into());
    }

    let wet_certs = certificates(&wet, &palette);
    let demand = plan_causal_grip_footprint(&wet, &wet_certs, scope(&wet), actor, QUERY)?;
    let stale_demand =
        plan_causal_grip_footprint(&replica, &dry_certs, scope(&replica), actor, QUERY)?;
    if stale_demand != demand {
        return Err("stale parents changed authoritative fine-page demand".into());
    }
    let CausalFootprintPlan::Fine { requests } = demand else {
        return Err("wet stripe lost in coarse summary".into());
    };
    if warm
        .fine_grip(&replica, actor, &requests, &palette)
        .is_some()
    {
        return Err("stale cached fine data leaked into the wet tick".into());
    }
    rows.push(resolve_fine(
        "wet-refresh",
        &replica,
        actor,
        &mut warm,
        &requests,
        &palette,
    )?);
    rows.push(resolve_fine(
        "wet-hot", &replica, actor, &mut warm, &requests, &palette,
    )?);

    let mut cold = ResponseCache::new(2, page_store);
    cold.fetch(&wet, page(1))?;
    rows.push(resolve_fine(
        "wet-cold", &wet, actor, &mut cold, &requests, &palette,
    )?);
    cold.fetch(&wet, page(1))?;
    rows.push(resolve_fine(
        "wet-revisit",
        &wet,
        actor,
        &mut cold,
        &requests,
        &palette,
    )?);

    let mut underbudget = ResponseCache::new(1, page_store);
    rows.push(resolve_fine(
        "wet-underbudget",
        &wet,
        actor,
        &mut underbudget,
        &requests,
        &palette,
    )?);
    Ok((checkpoint.len(), packet.len(), rows))
}

fn main() -> Result<(), Box<dyn Error>> {
    let page_store = match std::env::args_os().skip(1).collect::<Vec<_>>().as_slice() {
        [] => None,
        [flag, path] if flag == "--page-store" => Some(PathBuf::from(path)),
        _ => return Err("usage: causal_streaming_replay [--page-store EMPTY_DIRECTORY]".into()),
    };
    let (checkpoint_bytes, delta_bytes, rows) = run(page_store.as_deref())?;
    eprintln!(
        "checkpoint {checkpoint_bytes} bytes, wetness delta {delta_bytes} bytes, 8192 bytes per residency slot"
    );
    println!("stage,min_mu_at_24_mps,decision,wait_frames,stream_ins,evictions,world_digest");
    for row in rows {
        let (mu, decision) = match row.min_mu {
            Some(mu) if mu >= QUERY.threshold_mu => (format!("{mu:.6}"), "at-or-above-threshold"),
            Some(mu) => (format!("{mu:.6}"), "below-threshold"),
            None => (String::new(), "pending-fine-pages"),
        };
        println!(
            "{},{mu},{decision},{},{},{},{:016x}",
            row.stage, row.wait_frames, row.stream_ins, row.evictions, row.digest
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_replay_replicates_and_preserves_tire_outcomes_across_residency_orders() {
        let (base, delta, rows) = run(None).unwrap();
        assert!(base > delta && delta > 0);
        assert!(rows[0].min_mu.unwrap() > QUERY.threshold_mu);
        let wet = rows[1].min_mu.unwrap();
        assert!(wet < QUERY.threshold_mu);
        for row in &rows[1..5] {
            assert_eq!(row.min_mu, Some(wet));
            assert_eq!(row.digest, rows[1].digest);
        }
        assert_eq!((rows[1].wait_frames, rows[1].stream_ins), (2, 0));
        assert_eq!((rows[2].wait_frames, rows[2].stream_ins), (0, 0));
        assert_eq!(
            (rows[3].wait_frames, rows[3].stream_ins, rows[3].evictions),
            (2, 2, 1)
        );
        assert_eq!(
            (rows[4].wait_frames, rows[4].stream_ins, rows[4].evictions),
            (1, 1, 1)
        );
        assert_eq!(rows[5].min_mu, None);
        assert_eq!((rows[5].wait_frames, rows[5].stream_ins), (0, 0));
        assert_eq!(rows[5].digest, rows[1].digest);
        assert_eq!(run(None).unwrap(), (base, delta, rows));
    }
}
