// SPDX-License-Identifier: MPL-2.0
//! AC_PS_LevelManager::Initialization (1910). The authority checks owner
//! PlayerState -> GetPlayerController -> IsValid on BeginPlay. The caller
//! explicitly supplies local-player presence. No actor is inferred from map ID.
use super::*;

impl Campaign {
    /// Enable the human authority's timed advancement before recording inputs.
    /// Legacy callers retain immediate settlement until they opt in.
    pub fn enable_player_level_clock(&mut self) -> Result<(), String> {
        if self.tick != 0 || !self.network.is_empty() || !self.play.hero().xp.is_empty() {
            return Err("Player level timing requires a fresh campaign".into());
        }
        self.play.enable_player_level_clock();
        Ok(())
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn player_level_clock_marker_checkpoint_and_old_tape() -> Result<(), String> {
    use crate::hyper_play::navigation::progression_tour;
    use std::time::{SystemTime, UNIX_EPOCH};
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&root)?;
    let level = p.resolve("LI_Levels")?.to_string();
    let open = || Campaign::open(&root, &p, p.showcase, Some(&level));
    let mut old = open()?;
    progression_tour(&mut old, |_, _| {})?;
    let raw = old.export_replay()?;
    assert!(
        serde_json::from_slice::<serde_json::Value>(&raw)
            .unwrap()
            .get("level_clock_v1")
            .is_none()
    );
    let mut run = open()?;
    run.enable_player_level_clock()?;
    let verify = run.verify_replay(&raw)?;
    assert_eq!(old.digest(), verify.digest());
    assert!(!verify.play.player_level_clock());
    let mut pick = 0;
    let tape = progression_tour(&mut run, |g, label| {
        if label == "experience" {
            pick = g.tick as usize
        }
    })?;
    assert!(pick > 0 && tape.len() >= old.tick as usize + 50);
    assert!(run.enable_player_level_clock().is_err());
    let timed = run.export_replay()?;
    let v = old.verify_replay(&timed)?;
    assert!(v.play.player_level_clock());
    assert_eq!(run.digest(), v.digest());
    let mut bad: Snapshot = serde_json::from_slice(&timed).unwrap();
    bad.level_clock_v1 = false;
    assert!(
        run.verify_replay(&serde_json::to_vec(&bad).unwrap())
            .is_err()
    );
    let mut active = open()?;
    active.enable_player_level_clock()?;
    for &input in &tape[..pick + 50] {
        active.step(input)?;
    }
    let b = active.play.level_transition().unwrap();
    assert_eq!((b.xp, b.level, b.goal_level), (50., 1, 2));
    assert_eq!(active.play.available_points(), [0; 3]);
    assert_eq!(active.play.character_level(), 1);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let slot = SaveSlot::in_directory(
        std::env::temp_dir().join(format!("fp-xp-{stamp}")),
        "player",
    )
    .unwrap();
    active.save(&slot)?;
    let (mut resumed, _) = open()?.load(&slot)?;
    assert_eq!(resumed.digest(), active.digest());
    assert_eq!(resumed.play.available_points(), [0; 3]);
    for (i, &input) in tape[pick + 50..].iter().enumerate() {
        resumed.step(input)?;
        if i == 0 {
            assert_eq!(resumed.play.available_points(), [1; 3]);
            assert_eq!(resumed.play.character_level(), 2);
        }
    }
    assert_eq!(resumed.digest(), run.digest());
    eprintln!(
        "LI_Levels timed {} ticks {:016x}, legacy {} ticks {:016x}",
        run.tick,
        run.digest(),
        old.tick,
        old.digest()
    );
    Ok(())
}
