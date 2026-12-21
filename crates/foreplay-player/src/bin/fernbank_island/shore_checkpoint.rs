// SPDX-License-Identifier: MPL-2.0
//! Durable, opt-in replay checkpoints for the shore hearth.

use std::io;

use foreplay_platform::save_slot::SaveSlot;

use super::shore_camps::CampId;

const SLOT: &str = "fernbank-shore-hearth";
const PREFIX: &[u8; 4] = b"FSH\x03";
const LEGACY_PREFIX: &[u8; 4] = b"FSH\x02";
// The shore study restores by replaying its fixed ticks from a known start.
pub(super) const MAX_REPLAY_TICK: u32 = 36_000;
pub(super) const MAX_FUEL_CHANGES: usize = 512;

pub(super) type Checkpoint = (u32, bool, CampId, Vec<u32>);

/// Each change is the first simulation tick at which the new state applies.
/// Fuel starts lit before the first change.
pub(super) fn save(tick: u32, fuel: bool, camp: CampId, changes: &[u32]) -> Result<(), String> {
    save_to(&slot()?, tick, fuel, camp, changes)
        .map_err(|err| format!("Could not save the hearth checkpoint. {err}"))
}

pub(super) fn load() -> Result<Option<Checkpoint>, String> {
    load_from(&slot()?).map_err(|err| format!("Could not load the hearth checkpoint. {err}"))
}

fn slot() -> Result<SaveSlot, String> {
    match std::env::var_os("FOREPLAY_SHORE_SAVE_DIR") {
        Some(directory) => SaveSlot::in_directory(directory, SLOT),
        None => SaveSlot::user("Foreplay", SLOT),
    }
    .map_err(|err| format!("Could not resolve the hearth save directory. {err}"))
}

fn save_to(
    slot: &SaveSlot,
    tick: u32,
    fuel: bool,
    camp: CampId,
    changes: &[u32],
) -> io::Result<()> {
    validate_history(tick, fuel, changes)
        .map_err(|reason| io::Error::new(io::ErrorKind::InvalidInput, reason))?;
    let mut payload = Vec::with_capacity(10 + 4 * changes.len());
    payload.extend_from_slice(PREFIX);
    payload.extend_from_slice(&tick.to_le_bytes());
    payload.push(u8::from(fuel));
    payload.push(camp as u8);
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

fn decode(payload: &[u8]) -> Option<Checkpoint> {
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
    if fuel > 1 || history.len() > MAX_FUEL_CHANGES * 4 || !history.len().is_multiple_of(4) {
        return None;
    }
    let changes: Vec<u32> = history
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let fuel = fuel == 1;
    validate_history(tick, fuel, &changes).ok()?;
    Some((tick, fuel, camp, changes))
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
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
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
        assert_eq!(load_from(&slot).unwrap(), None);
        assert!(!directory.0.exists());
        assert_eq!(
            save_to(&slot, MAX_REPLAY_TICK + 1, true, CampId::HarborHearth, &[])
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        for changes in [&[901, 900, 901][..], &[800, 800, 901], &[902], &[100, 200]] {
            assert_eq!(
                save_to(&slot, 901, false, CampId::HarborHearth, changes)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidInput
            );
        }
        let too_many_changes: Vec<u32> = (0..=512).collect();
        assert_eq!(
            save_to(&slot, 901, false, CampId::HarborHearth, &too_many_changes)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert!(!directory.0.exists());

        assert_eq!(
            decode(b"FSH\x02\x01\x00\x00\x00\x01"),
            Some((1, true, CampId::HarborHearth, vec![]))
        );
        save_to(&slot, 901, false, CampId::Windbreak, &[0, 150, 901]).unwrap();
        assert_eq!(
            load_from(&slot).unwrap(),
            Some((901, false, CampId::Windbreak, vec![0, 150, 901]))
        );
        // Valid journal envelope, but the fuel flag contradicts empty history.
        slot.publish(1, b"FSH\x02\xe9\x00\x00\x00\x00").unwrap();
        assert_eq!(
            load_from(&slot).unwrap(),
            Some((901, false, CampId::Windbreak, vec![0, 150, 901]))
        );
        let changes: Vec<u32> = (0..MAX_FUEL_CHANGES as u32).collect();
        save_to(&slot, MAX_REPLAY_TICK, true, CampId::TideWatch, &changes).unwrap();
        assert_eq!(
            load_from(&slot).unwrap(),
            Some((MAX_REPLAY_TICK, true, CampId::TideWatch, changes))
        );
        std::fs::write(directory.0.join(format!("{SLOT}.a")), b"torn write").unwrap();
        assert_eq!(
            load_from(&slot).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
