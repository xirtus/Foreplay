// SPDX-License-Identifier: MPL-2.0
//! Per-scene input checkpoints. Mirrors the lifecycle contracts of
//! FHyperSaveStoreTransactions (HyperSaveStoreTests.cpp). Persist exact f32
//! controls and all manual takeover inputs. Rebuild in isolation before swapping
//! a live session. File revision, scene schema and restored state are separate
//! checks. Same simulation build and floating-point target are required.

use super::{Game, LabInput, Session, adventure, beacon, mobility, skating};
use foreplay_core::checkpoint::{Book, FORMAT, Image, ObjectKey, Participant};
use foreplay_ir::IrScene;
use foreplay_platform::save_slot::SaveSlot;
use serde::{Deserialize, Serialize};

// Bounded even if a corrupt file claims billions of repeated neutral samples.
const TICK_LIMIT: u64 = 120 * 60 * 60;
const RUN_LIMIT: usize = 65_536;
const GAME_SCHEMA: u64 = 1;

#[derive(Debug, Clone, Default)]
pub(super) struct Tape {
    runs: Vec<[u32; 5]>,
    stopped: bool,
}
impl Tape {
    pub(super) fn record(&mut self, v: LabInput) {
        if self.stopped {
            return;
        }
        let flags = (v.primary as u32)
            | ((v.secondary as u32) << 1)
            | ((v.modifier as u32) << 2)
            | ((v.interact as u32) << 3)
            | ((v.buttons as u32) << 4);
        let run = [
            1,
            v.forward.to_bits(),
            v.right.to_bits(),
            v.lift.to_bits(),
            flags,
        ];
        if let Some(last) = self.runs.last_mut()
            && last[1..] == run[1..]
            && last[0] < u32::MAX
        {
            last[0] += 1;
        } else if self.runs.len() >= RUN_LIMIT {
            self.stopped = true;
        } else {
            self.runs.push(run);
        }
    }
}

fn input(run: &[u32; 5]) -> Result<LabInput, String> {
    let [n, x, y, z, f] = *run;
    let [forward, right, lift] = [x, y, z].map(f32::from_bits);
    if n == 0
        || f >> 20 != 0
        || [forward, right, lift]
            .iter()
            .any(|x| !x.is_finite() || x.abs() > 1.0001)
    {
        return Err("Invalid control sample".into());
    }
    Ok(LabInput {
        forward,
        right,
        lift,
        primary: f & 1 != 0,
        secondary: f & 2 != 0,
        modifier: f & 4 != 0,
        interact: f & 8 != 0,
        buttons: (f >> 4) as u16,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum Data {
    State {
        game: String,
        tick: u64,
        elapsed: u64,
        replay: bool,
        digest: u64,
    },
    Controls(Vec<[u32; 5]>),
}

fn ids(game: Game) -> Result<(u64, ObjectKey, ObjectKey), String> {
    let (source, actor) = match game {
        Game::Hyper => (beacon::SCENE, "hero"),
        Game::Adventure => (adventure::SCENE, "hero"),
        Game::Skating => (skating::PARK, "skaters"),
        Game::Driving => (mobility::ROAD, "start"),
        Game::Flying => (mobility::SKY, "start"),
    };
    let scene = IrScene::from_fscn_str(source).map_err(|e| e.to_string())?;
    let schema = source
        .bytes()
        .fold(0xcbf29ce484222325u64 ^ GAME_SCHEMA, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
    let node = scene
        .nodes
        .values()
        .find(|n| n.groups.iter().any(|g| g == actor))
        .ok_or("Missing authored participant")?;
    let parent = node.parent.ok_or("Missing world owner")?;
    if !scene.nodes.contains_key(&parent) {
        return Err("Broken world owner".into());
    }
    Ok((
        schema,
        ObjectKey {
            cell: schema,
            node: parent,
        },
        ObjectKey {
            cell: schema,
            node: node.id,
        },
    ))
}

fn check_runs(runs: &[[u32; 5]], expected: u64) -> Result<(), String> {
    if runs.len() > RUN_LIMIT || expected > TICK_LIMIT {
        return Err("Checkpoint exceeds replay budget".into());
    }
    let mut count = 0u64;
    for run in runs {
        input(run)?;
        count += u64::from(run[0]);
    }
    if count != expected {
        return Err("Checkpoint duration mismatch".into());
    }
    Ok(())
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

impl Session {
    pub fn save_slot(game: Game) -> Result<SaveSlot, String> {
        SaveSlot::user("Foreplay", game.id()).map_err(text)
    }

    /// F5 is the only operation that writes a checkpoint. A fresh run can
    /// replace its same-game slot. A restored run refuses an intervening write.
    pub fn save_to(&mut self, slot: &SaveSlot) -> Result<u64, String> {
        if self.tape.stopped {
            return Err("Input history is too long to save".into());
        }
        check_runs(&self.tape.runs, self.elapsed)?;
        let current = slot
            .candidates()
            .map_err(text)?
            .first()
            .map_or(0, |g| g.revision);
        if self.saved_at.is_some_and(|r| r != current) {
            return Err("Another run updated this slot. Load it before saving.".into());
        }
        let (schema, root, hero) = ids(self.game)?;
        let image = Image {
            version: FORMAT,
            schema,
            revision: current,
            records: vec![],
        };
        let book = Book::open(schema, image, |_, _| true).map_err(text)?;
        let mut batch = book.capture([hero, root]).map_err(text)?;
        batch
            .put(
                hero,
                Participant {
                    parent: Some(root),
                    links: vec![],
                    value: Data::Controls(self.tape.runs.clone()),
                },
            )
            .map_err(text)?;
        batch
            .put(
                root,
                Participant {
                    parent: None,
                    links: vec![hero],
                    value: Data::State {
                        game: self.game.id().into(),
                        tick: self.tick,
                        elapsed: self.elapsed,
                        replay: self.replay,
                        digest: self.state_hash(),
                    },
                },
            )
            .map_err(text)?;
        let prepared = batch
            .prepare(&book, |key, v| {
                matches!(v, Data::State { .. }) == (key == root)
            })
            .map_err(text)?;
        let payload = serde_json::to_vec(prepared.image()).map_err(text)?;
        let rev = slot.publish(current, &payload).map_err(text)?;
        self.saved_at = Some(rev);
        Ok(rev)
    }

    fn reconstruct(game: Game, revision: u64, bytes: &[u8]) -> Result<Self, String> {
        let (schema, root, hero) = ids(game)?;
        let image: Image<Data> = serde_json::from_slice(bytes).map_err(text)?;
        if image.revision != revision || image.records.len() != 2 {
            return Err("Wrong save generation or participant count".into());
        }
        let book = Book::open(schema, image, |key, v| match v {
            Data::State { .. } => key == root,
            Data::Controls(_) => key == hero,
        })
        .map_err(text)?;
        let plan = book.plan(&[schema].into());
        let [(_, a), (_, b)] = plan.allocate.as_slice() else {
            return Err("Missing player or scene".into());
        };
        let (
            Data::State {
                game: id,
                tick,
                elapsed,
                replay,
                digest,
            },
            Data::Controls(runs),
        ) = (&a.value, &b.value)
        else {
            return Err("Bad checkpoint roles".into());
        };
        if id != game.id()
            || a.parent.is_some()
            || b.parent != Some(root)
            || plan.bind != [(root, hero)]
            || !plan.deferred.is_empty()
            || tick < elapsed
            || (*replay && *tick > game.replay_ticks())
            || *tick > u64::MAX - TICK_LIMIT
        {
            return Err("Invalid scene or clock".into());
        }
        check_runs(runs, *elapsed)?;
        let mut next = Session::new(game, false)?;
        for run in runs {
            let sample = input(run)?;
            for _ in 0..run[0] {
                next.step(sample);
            }
        }
        if next.elapsed != *elapsed
            || next.state_hash() != *digest
            || (*tick != *elapsed && !next.trial.finished())
        {
            return Err("Restored simulation disagrees with save".into());
        }
        next.tick = *tick;
        next.replay = *replay;
        Ok(next)
    }

    /// Return a replacement only after scene, graph and state validation.
    pub fn load_from(game: Game, slot: &SaveSlot) -> Result<Self, String> {
        let files = slot.candidates().map_err(text)?;
        let revision = files.first().ok_or("No checkpoint for this game")?.revision;
        let mut message = String::new();
        for f in files {
            match Self::reconstruct(game, f.revision, &f.payload) {
                Ok(mut run) => {
                    run.saved_at = Some(revision);
                    let label = if f.revision == revision {
                        "Checkpoint restored"
                    } else {
                        "Previous checkpoint recovered"
                    };
                    run.announce(label);
                    return Ok(run);
                }
                Err(reason) => message = reason,
            }
        }
        Err(message)
    }

    pub fn announce(&mut self, label: impl Into<String>) {
        self.notice = Some((std::time::Instant::now(), label.into()));
    }
    pub fn announcement(&self) -> Option<&str> {
        self.notice
            .as_ref()
            .filter(|(time, _)| time.elapsed().as_secs_f32() < 3.25)
            .map(|(_, label)| label.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Temporary(std::path::PathBuf);
    impl Temporary {
        fn new() -> Self {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "foreplay-checkpoint-{}-{}",
                std::process::id(),
                id
            ));
            std::fs::create_dir(&p).unwrap();
            Self(p)
        }
        fn slot(&self, name: &str) -> SaveSlot {
            SaveSlot::in_directory(&self.0, name).unwrap()
        }
    }
    impl Drop for Temporary {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    #[test]
    fn every_scene_restores_mid_replay_and_terminal_clock() {
        let dir = Temporary::new();
        for game in Game::ALL {
            let file = dir.slot(game.id());
            let mut left = Session::new(game, true).unwrap();
            for _ in 0..game.replay_ticks() / 3 {
                left.step(Default::default());
            }
            assert_eq!(left.save_to(&file), Ok(1));
            let mut right = Session::load_from(game, &file).unwrap();
            assert!(right.is_replay());
            for _ in right.tick()..game.replay_ticks() {
                left.step(Default::default());
                right.step(Default::default());
                assert_eq!(right.state_hash(), left.state_hash());
            }
            assert!(right.view().completed);
            assert_eq!(right.save_to(&file), Ok(2));
            let finished = Session::load_from(game, &file).unwrap();
            assert_eq!(finished.tick(), game.replay_ticks());
            assert_eq!(finished.elapsed_ticks(), right.elapsed_ticks());
            assert_eq!(finished.state_hash(), right.state_hash());
        }
    }
    #[test]
    fn takeover_recovery_and_conflict_preserve_manual_state() {
        let tmp = Temporary::new();
        let slot = tmp.slot("run");
        let mut a = Session::new(Game::Hyper, true).unwrap();
        for _ in 0..912 {
            a.step(Default::default());
        }
        a.take_control();
        a.step(LabInput {
            buttons: beacon::keys::PACK | beacon::keys::CAMERA,
            ..Default::default()
        });
        for _ in 0..128 {
            a.step(LabInput {
                forward: 0.375,
                right: -0.25,
                buttons: beacon::keys::LEFT,
                ..Default::default()
            });
        }
        a.save_to(&slot).unwrap();
        let mut b = Session::load_from(Game::Hyper, &slot).unwrap();
        assert!(!b.is_replay());
        assert_eq!(b.journal(), a.journal());
        assert!(b.journal().is_some());
        assert_eq!(a.state_hash(), b.state_hash());
        assert!(Session::load_from(Game::Flying, &slot).is_err());
        assert_eq!(slot.publish(1, b"damaged snapshot").unwrap(), 2);
        let mut c = Session::load_from(Game::Hyper, &slot).unwrap();
        assert_eq!(c.announcement(), Some("Previous checkpoint recovered"));
        assert!(b.save_to(&slot).is_err());
        assert_eq!(c.save_to(&slot), Ok(3));
        assert_eq!(c.state_hash(), a.state_hash());
        assert_eq!(
            Session::load_from(Game::Hyper, &slot).unwrap().state_hash(),
            c.state_hash()
        );
    }
    #[test]
    fn reject_invalid_replay_controls_before_starting_simulation() {
        assert!(check_runs(&[[1, 0, 0, 0, 1 << 20]], 1).is_err());
        assert!(check_runs(&[[0, 0, 0, 0, 0]], 0).is_err());
        assert!(check_runs(&[[1, f32::NAN.to_bits(), 0, 0, 0]], 1).is_err());
        assert!(check_runs(&[[u32::MAX, 0, 0, 0, 0]], 0).is_err());
        assert!(check_runs(&[], TICK_LIMIT + 1).is_err());
    }
}
