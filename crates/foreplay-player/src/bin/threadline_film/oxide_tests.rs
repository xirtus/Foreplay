// SPDX-License-Identifier: MPL-2.0
//! Exercise the actual play session and disk checkpoint without a display.
use super::ride::RideSession;
use foreplay_physics::bmx::BmxInput;
use foreplay_sim::{MstWorld, MstWorldSaveEnvelope};
use std::{env, fs, process};

#[test]
fn oxide_save_restarts_bike_but_preserves_survival_and_half_step() -> Result<(), String> {
    let dir = env::temp_dir().join(format!("threadline-oxide-test-{}", process::id()));
    fs::create_dir(&dir).map_err(|e| e.to_string())?;
    let path = dir.join("rider.json");
    let mut ride = RideSession::new();
    let start = ride.bike;
    ride.enable_oxide()?;
    for _ in 0..121 {
        ride.step(BmxInput {
            pedal: 1.0,
            ..Default::default()
        });
    }
    let (ticks, stamina, position) = ride.oxide_status().ok_or("missing rider")?;
    assert_eq!(ticks, 60);
    assert_eq!(position, ride.bike.position);
    assert_ne!(position, start.position);
    assert!((stamina - 85.0).abs() < 0.001);
    ride.save_oxide(&path)?;

    // The saved game is also readable through Oxide's native loader.
    let save: MstWorldSaveEnvelope = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let world = MstWorld::from_save_envelope(&save).map_err(|e| e.to_string())?;
    assert_eq!(world.map_name(), "threadline/rainslot-ravine");
    assert_eq!(save.players.len(), 1);
    let player = save.players.values().next().unwrap();
    assert_eq!(world.player_pos(player.id), Some(position));
    assert_eq!(world.player_inventory(player.id), Some(&player.inventory));

    let mut next = RideSession::new();
    next.load_oxide(&path)?;
    fs::remove_file(path).unwrap();
    fs::remove_dir(dir).unwrap();
    assert_eq!(next.ticks, 0);
    assert_eq!(next.bike, start);
    assert_eq!(next.oxide_status(), Some((ticks, stamina, start.position)));
    next.step(BmxInput::default());
    assert_eq!(
        next.oxide_status(),
        Some((ticks + 1, stamina, next.bike.position))
    );
    Ok(())
}
