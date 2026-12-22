// SPDX-License-Identifier: MPL-2.0
//! Durable, opt-in replay checkpoints for the shore hearth.
//!
//! Generation 4 appends a bounded serde snapshot of the persistent sand
//! contact field and the stranded foam residue. Generations 2 and 3 remain
//! readable (their memory state is rebuilt by the deterministic replay).

use std::io;

use foreplay_platform::save_slot::SaveSlot;
use foreplay_terrain::shore_contact::{ShoreContactField, ShoreFoamField, ShoreMemorySnapshot};

use super::rocky_shore_sim::calm_sea;
use super::shore_camps::CampId;

const SLOT: &str = "fernbank-shore-hearth";
const CALM_SLOT: &str = "fernbank-shore-hearth-calm";
const PREFIX: &[u8; 4] = b"FSH\x03";
const LEGACY_PREFIX: &[u8; 4] = b"FSH\x02";
const SNAPSHOT_PREFIX: &[u8; 4] = b"FSH\x04";
// The shore study restores by replaying its fixed ticks from a known start.
pub(super) const MAX_REPLAY_TICK: u32 = 36_000;
pub(super) const MAX_FUEL_CHANGES: usize = 512;
/// Serialized contact snapshot ceiling (the 120 × 80 slice is roughly 0.4 MiB).
pub(super) const MAX_SNAPSHOT_BYTES: usize = 2 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Checkpoint {
    pub tick: u32,
    pub fuel: bool,
    pub camp: CampId,
    pub changes: Vec<u32>,
    /// `None` for legacy generation 2/3 payloads; those replay from the start.
    pub memory: Option<ShoreMemorySnapshot>,
}

/// Each change is the first simulation tick at which the new state applies.
/// Fuel starts lit before the first change.
pub(super) fn save(
    tick: u32,
    fuel: bool,
    camp: CampId,
    changes: &[u32],
    memory: &ShoreMemorySnapshot,
) -> Result<(), String> {
    save_to(&slot()?, tick, fuel, camp, changes, memory)
        .map_err(|err| format!("Could not save the hearth checkpoint. {err}"))
}

pub(super) fn load() -> Result<Option<Checkpoint>, String> {
    load_from(&slot()?).map_err(|err| format!("Could not load the hearth checkpoint. {err}"))
}

fn slot() -> Result<SaveSlot, String> {
    // A checkpoint replays its waves, so each sea keeps its own.
    let name = if calm_sea() { CALM_SLOT } else { SLOT };
    match std::env::var_os("FOREPLAY_SHORE_SAVE_DIR") {
        Some(directory) => SaveSlot::in_directory(directory, name),
        None => SaveSlot::user("Foreplay", name),
    }
    .map_err(|err| format!("Could not resolve the hearth save directory. {err}"))
}

fn save_to(
    slot: &SaveSlot,
    tick: u32,
    fuel: bool,
    camp: CampId,
    changes: &[u32],
    memory: &ShoreMemorySnapshot,
) -> io::Result<()> {
    validate_history(tick, fuel, changes)
        .map_err(|reason| io::Error::new(io::ErrorKind::InvalidInput, reason))?;
    let memory = serde_json::to_vec(memory)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))?;
    if memory.len() > MAX_SNAPSHOT_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the shore contact snapshot exceeds the 2 MiB checkpoint bound",
        ));
    }
    let mut payload = Vec::with_capacity(14 + memory.len() + 4 * changes.len());
    payload.extend_from_slice(SNAPSHOT_PREFIX);
    payload.extend_from_slice(&tick.to_le_bytes());
    payload.push(u8::from(fuel));
    payload.push(camp as u8);
    payload.extend_from_slice(&(memory.len() as u32).to_le_bytes());
    payload.extend_from_slice(&memory);
    for change in changes {
        payload.extend_from_slice(&change.to_le_bytes());
    }

    for _ in 0..3 {
        let revision = slot
            .candidates()?
            .first()
            .map_or(0, |candidate| candidate.revision);
        match slot.publish(revision, &payload) {
            Ok(_) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::WouldBlock,
        "another shore session is writing the checkpoint",
    ))
}

fn load_from(slot: &SaveSlot) -> io::Result<Option<Checkpoint>> {
    let candidates = slot.candidates()?;
    if candidates.is_empty() {
        return Ok(None);
    }
    candidates
        .iter()
        .find_map(|candidate| decode(&candidate.payload))
        .map(Some)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "no compatible shore checkpoint generation",
            )
        })
}

fn parse_changes(history: &[u8]) -> Option<Vec<u32>> {
    if history.len() > MAX_FUEL_CHANGES * 4 || !history.len().is_multiple_of(4) {
        return None;
    }
    Some(
        history
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect(),
    )
}

fn decode(payload: &[u8]) -> Option<Checkpoint> {
    if let Some(data) = payload.strip_prefix(SNAPSHOT_PREFIX) {
        return decode_generation_4(data);
    }
    let updated = payload.strip_prefix(PREFIX);
    let data = updated.or_else(|| payload.strip_prefix(LEGACY_PREFIX))?;
    let &[a, b, c, d, fuel, ref remaining @ ..] = data else {
        return None;
    };
    let (camp, history) = if updated.is_some() {
        let (camp, history) = remaining.split_first()?;
        (CampId::from_code(*camp)?, history)
    } else {
        (CampId::HarborHearth, remaining)
    };
    let tick = u32::from_le_bytes([a, b, c, d]);
    if fuel > 1 {
        return None;
    }
    let changes = parse_changes(history)?;
    let fuel = fuel == 1;
    validate_history(tick, fuel, &changes).ok()?;
    Some(Checkpoint {
        tick,
        fuel,
        camp,
        changes,
        memory: None,
    })
}

fn decode_generation_4(data: &[u8]) -> Option<Checkpoint> {
    let header = data.get(..10)?;
    let tick = u32::from_le_bytes(header[0..4].try_into().ok()?);
    let fuel = header[4];
    if fuel > 1 {
        return None;
    }
    let camp = CampId::from_code(header[5])?;
    let memory_len = u32::from_le_bytes(header[6..10].try_into().ok()?) as usize;
    if memory_len > MAX_SNAPSHOT_BYTES {
        return None;
    }
    let rest = &data[10..];
    let (memory_bytes, history) = rest.split_at_checked(memory_len)?;
    let changes = parse_changes(history)?;
    let memory: ShoreMemorySnapshot = serde_json::from_slice(memory_bytes).ok()?;
    // Validate the serialized field and residue before accepting the payload;
    // a corrupt snapshot must not replace a valid earlier generation.
    ShoreContactField::restore(memory.contact.clone()).ok()?;
    ShoreFoamField::restore(memory.foam.clone()).ok()?;
    let fuel = fuel == 1;
    validate_history(tick, fuel, &changes).ok()?;
    Some(Checkpoint {
        tick,
        fuel,
        camp,
        changes,
        memory: Some(memory),
    })
}

fn validate_history(tick: u32, fuel: bool, changes: &[u32]) -> Result<(), &'static str> {
    if tick > MAX_REPLAY_TICK {
        return Err("the shore replay exceeds the 36,000-tick checkpoint limit");
    }
    if changes.len() > MAX_FUEL_CHANGES {
        return Err("the shore checkpoint exceeds the 512-change fuel limit");
    }
    if changes.last().is_some_and(|&change| change > tick) || !changes.is_sorted_by(|a, b| a < b) {
        return Err("fuel changes must increase strictly and fit within the saved tick");
    }
    if fuel != changes.len().is_multiple_of(2) {
        return Err("the final fuel state disagrees with the change history");
    }
    Ok(())
}

#[cfg(all(
    test,
    any(target_os = "macos", target_os = "linux", target_os = "windows")
))]
mod tests {
    use super::*;
    use foreplay_terrain::shore_contact::{
        ShoreContactConfig, ShoreFoamConfig, ShoreFoamField, WetForcing,
    };
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn sample_memory() -> ShoreMemorySnapshot {
        let mut config = ShoreContactConfig::default();
        config.width = 2;
        config.height = 2;
        let mut contact = ShoreContactField::new(config, &[0.0; 4]).unwrap();
        for _ in 0..30 {
            contact
                .step(1.0 / 60.0, |_| WetForcing {
                    depth_m: 0.1,
                    speed_mps: 0.5,
                    blocked: false,
                })
                .unwrap();
        }
        let mut foam = ShoreFoamField::new(2, 2, ShoreFoamConfig::default()).unwrap();
        foam.apply(0, 1.0 / 60.0, false, 0.3).unwrap();
        ShoreMemorySnapshot {
            contact: contact.snapshot(),
            foam: foam.snapshot(),
        }
    }

    #[test]
    fn checkpoint_round_trip_rejects_invalid_state_and_recovers_previous_generation() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = Scratch(std::env::temp_dir().join(format!(
            "foreplay-shore-checkpoint-{}-{stamp}",
            std::process::id()
        )));
        let slot = SaveSlot::in_directory(&directory.0, SLOT).unwrap();
        let memory = sample_memory();
        assert_eq!(load_from(&slot).unwrap(), None);
        assert!(!directory.0.exists());
        assert_eq!(
            save_to(
                &slot,
                MAX_REPLAY_TICK + 1,
                true,
                CampId::HarborHearth,
                &[],
                &memory
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidInput
        );
        for changes in [&[901, 900, 901][..], &[800, 800, 901], &[902], &[100, 200]] {
            assert_eq!(
                save_to(&slot, 901, false, CampId::HarborHearth, changes, &memory)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidInput
            );
        }
        let too_many_changes: Vec<u32> = (0..=512).collect();
        assert_eq!(
            save_to(
                &slot,
                901,
                false,
                CampId::HarborHearth,
                &too_many_changes,
                &memory
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidInput
        );
        assert!(!directory.0.exists());

        // Legacy generation 2 still decodes without a snapshot.
        assert_eq!(
            decode(b"FSH\x02\x01\x00\x00\x00\x01"),
            Some(Checkpoint {
                tick: 1,
                fuel: true,
                camp: CampId::HarborHearth,
                changes: vec![],
                memory: None,
            })
        );
        // Legacy generation 3 still decodes without a snapshot.
        assert_eq!(
            decode(b"FSH\x03\x96\x00\x00\x00\x00\x02\x00\x00\x00\x00"),
            Some(Checkpoint {
                tick: 150,
                fuel: false,
                camp: CampId::Windbreak,
                changes: vec![0],
                memory: None,
            })
        );

        save_to(
            &slot,
            901,
            false,
            CampId::Windbreak,
            &[0, 150, 901],
            &memory,
        )
        .unwrap();
        let loaded = load_from(&slot).unwrap().unwrap();
        assert_eq!(loaded.tick, 901);
        assert!(!loaded.fuel);
        assert_eq!(loaded.camp, CampId::Windbreak);
        assert_eq!(loaded.changes, vec![0, 150, 901]);
        assert_eq!(loaded.memory.as_ref(), Some(&memory));
        // A generation-3 payload also round-trips through the slot decoder.
        let old_payload = b"FSH\x03\xe9\x00\x00\x00\x01\x01".to_vec();
        let old = decode(&old_payload).unwrap();
        assert_eq!(old.tick, 233);
        assert!(old.fuel);
        assert!(old.changes.is_empty());
        assert!(old.memory.is_none());
        // Valid journal envelope, but the fuel flag contradicts empty history.
        slot.publish(1, b"FSH\x02\xe9\x00\x00\x00\x00").unwrap();
        let loaded = load_from(&slot).unwrap().unwrap();
        assert_eq!(
            (loaded.tick, loaded.fuel, loaded.camp, loaded.changes),
            (901, false, CampId::Windbreak, vec![0, 150, 901])
        );
        assert!(loaded.memory.is_some());
        let changes: Vec<u32> = (0..MAX_FUEL_CHANGES as u32).collect();
        save_to(
            &slot,
            MAX_REPLAY_TICK,
            true,
            CampId::TideWatch,
            &changes,
            &memory,
        )
        .unwrap();
        let loaded = load_from(&slot).unwrap().unwrap();
        assert_eq!(loaded.tick, MAX_REPLAY_TICK);
        assert_eq!(loaded.changes, changes);
        assert!(loaded.fuel);
        assert_eq!(loaded.camp, CampId::TideWatch);
        assert_eq!(loaded.memory, Some(memory));

        // A corrupt generation-4 snapshot is skipped in favor of the earlier
        // valid generation instead of being partially accepted.
        let mut corrupt = b"FSH\x04\x00\x00\x00\x00\x01\x00\x00\x00\x00".to_vec();
        corrupt.extend_from_slice(&5_u32.to_le_bytes());
        corrupt.extend_from_slice(b"nope!");
        let latest = slot
            .candidates()
            .unwrap()
            .first()
            .map_or(0, |candidate| candidate.revision);
        slot.publish(latest, &corrupt).unwrap();
        assert!(load_from(&slot).unwrap().is_some());

        std::fs::write(directory.0.join(format!("{SLOT}.a")), b"torn write").unwrap();
        assert_eq!(
            load_from(&slot).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
