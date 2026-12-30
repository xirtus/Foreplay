// SPDX-License-Identifier: MPL-2.0
//! Direct state saves and legacy bounded replay verification. Only mutable
//! campaign state crosses the persistence boundary. Asset paths, object tables,
//! collision geometry and materials come from a newly verified local mount.
use super::*;
use crate::hyper_play::PlaySnapshot;
use foreplay_platform::save_slot::MAX_PAYLOAD;
use std::time::{SystemTime, UNIX_EPOCH};

const VERSION: u32 = 3;

/// Slot picker metadata. Compatibility checks the source and map, without
/// running simulation or instantiating a scene. Only load verifies all fields.
/// V2 replays have no timestamp, level, XP or title. These default to zero/empty.
#[derive(Clone, Debug, PartialEq)]
pub struct SaveInfo {
    /// Selected generation and payload fingerprint for optional local media.
    /// The CAS revision may instead refer to a newer, unreadable head.
    pub preview_key: (u64, u64),
    pub revision: u64,
    pub unix_seconds: u64,
    pub version: u32,
    pub map: u32,
    pub tick: u32,
    pub level: u32,
    pub xp: f64,
    pub scene: String,
    pub compatible: bool,
}

#[derive(Deserialize)]
struct Preview {
    version: u32,
    source: String,
    map: u32,
    tick: u32,
    #[serde(default)]
    unix_seconds: u64,
    #[serde(default)]
    level: u32,
    #[serde(default)]
    xp: f64,
    #[serde(default)]
    scene: String,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    first: usize,
    current: usize,
    player: Expedition,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ride: Option<Ride>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    steed: Option<Steed>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wheel: Option<starwheel::Run>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    gate: Option<gates::Run>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sliding: Option<(u64, sliding::State)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    roll: Option<(u64, roll::Active)>,
    yaw: f32,
    side: f32,
    jet: bool,
    rear: bool,
    command: Command,
    play: PlaySnapshot,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    residents: Option<roam::Snapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    outline: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    distance: Option<distance::Snapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    village: Option<(u64, u8)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    exhibits: Option<(u64, exhibits::State)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    paint: Option<paint::Journal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    replication: Option<(u64, ReplicaTracker)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    focus: Option<focus::State>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    palette: Option<palette::State>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pooling: Option<pooling::Snapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    visits: Option<transfer::Visits>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    version: u32,
    source: String,
    map: u32,
    tick: u32,
    unix_seconds: u64,
    level: u32,
    xp: f64,
    scene: String,
    digest: u64,
    state: State,
    check: u64,
}
impl Checkpoint {
    fn checksum(&self) -> Result<u64, String> {
        // Covers all private movement fields and dormant gameplay timers, even
        // those absent from the compatibility digest used by the delivery.
        let bytes = serde_json::to_vec(&(
            self.version,
            &self.source,
            self.map,
            self.tick,
            self.unix_seconds,
            self.level,
            self.xp,
            &self.scene,
            self.digest,
            &self.state,
        ))
        .map_err(|e| e.to_string())?;
        Ok(super::super::fingerprint(0xcbf29ce484222325, &bytes))
    }
}
impl Campaign {
    pub fn latest(&self, slot: &SaveSlot) -> Result<Option<SaveInfo>, String> {
        let candidates = slot.candidates().map_err(|e| e.to_string())?;
        let Some(head) = candidates.first() else {
            return Ok(None);
        };
        let mut first = None;
        for candidate in candidates.iter() {
            let Ok(v) = serde_json::from_slice::<Preview>(&candidate.payload) else {
                continue;
            };
            if v.scene.len() > 4096 || !v.xp.is_finite() || v.xp < 0. {
                continue;
            }
            let compatible =
                v.source == self.source && v.map == self.map && matches!(v.version, 2 | VERSION);
            let info = SaveInfo {
                preview_key: (
                    candidate.revision,
                    super::super::fingerprint(0xcbf29ce484222325, &candidate.payload),
                ),
                revision: head.revision,
                version: v.version,
                map: v.map,
                tick: v.tick,
                level: v.level,
                xp: v.xp,
                scene: v.scene,
                unix_seconds: v.unix_seconds,
                compatible,
            };
            if compatible {
                return Ok(Some(info));
            }
            first.get_or_insert(info);
        }
        first
            .map(Some)
            .ok_or_else(|| "Unreadable save header".to_owned())
    }
    pub(super) fn validate_player(&self) -> Result<(), String> {
        if !self.player.valid_checkpoint()
            || !self.valid_ride()
            || !self.valid_slide()
            || !self.valid_roll()
            || !self.yaw.is_finite()
            || self.yaw.abs() > 1e6
            || self.side.abs() != 1.
            || self.jet && !self.tuning.jet_enabled
            || self.first >= self.arrivals.len()
            || self.current >= self.arrivals.len()
            || !self.last_command.valid()
            || !self.valid_variant(self.last_command)
            || !self
                .play
                .valid_pressure((self.last_command.buttons >> PLATE_SHIFT) as u8)
            || self
                .last_command
                .arrival
                .is_some_and(|i| i as usize >= self.arrivals.len())
        {
            return Err("Invalid saved traversal or station".into());
        }
        Ok(())
    }
    /// Compare and publish a complete state, independent of recording length.
    /// None expects an empty slot. Existing slots require their exact head.
    pub fn save_to(
        &mut self,
        slot: &SaveSlot,
        expected_revision: Option<u64>,
    ) -> Result<u64, String> {
        if self.visiting() {
            return Err("Return through the gate before saving".into());
        }
        self.validate_player()?;
        if !self.steed_valid() {
            return Err("Invalid trail steed".into());
        }
        let play = self.play.snapshot();
        let mut snapshot = Checkpoint {
            version: VERSION,
            source: self.source.clone(),
            map: self.map,
            tick: self.tick,
            unix_seconds: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            level: play.character_level(),
            xp: play.total_xp(),
            scene: self.arrival().title.clone(),
            digest: self.digest(),
            state: State {
                first: self.first,
                current: self.current,
                player: self.player,
                ride: self.ride,
                steed: self.steed_state(),
                wheel: self.wheel,
                gate: self.gates.as_ref().and_then(gates::Gates::state),
                sliding: self.slide.record(),
                roll: self.roll.record(),
                yaw: self.yaw,
                side: self.side,
                jet: self.jet,
                rear: self.rear,
                command: self.last_command,
                residents: Some(self.residents.snapshot()),
                outline: self.outliner.as_ref().map(|o| o.state),
                distance: self.distance_snapshot(),
                village: self.village_snapshot(),
                exhibits: self.exhibit_snapshot(),
                paint: self.paint_snapshot(),
                replication: self.replica_snapshot(),
                focus: self.focus_snapshot(),
                palette: self.palette_snapshot(),
                pooling: self.pooling_snapshot(),
                visits: self.visits(),
                play,
            },
            check: 0,
        };
        if !snapshot.xp.is_finite() || snapshot.xp < 0. || snapshot.scene.len() > 4096 {
            return Err("Invalid save metadata".into());
        }
        snapshot.check = snapshot.checksum()?;
        let body = serde_json::to_vec(&snapshot).map_err(|e| e.to_string())?;
        let revision = slot
            .publish(expected_revision.unwrap_or(0), &body)
            .map_err(|e| e.to_string())?;
        self.revision = Some(revision);
        Ok(revision)
    }
    /// Original single-slot caller. The slot picker should pass an observed
    /// revision explicitly to save_to when changing slots.
    pub fn save(&mut self, slot: &SaveSlot) -> Result<u64, String> {
        let head = slot
            .candidates()
            .map_err(|e| e.to_string())?
            .first()
            .map_or(0, |g| g.revision);
        if self.revision.is_some_and(|n| n != head) {
            return Err("The save changed in a different window".into());
        }
        self.save_to(slot, Some(head))
    }
    fn load_checkpoint(&self, project: &Project, payload: &[u8]) -> Result<Self, String> {
        let save: Checkpoint = serde_json::from_slice(payload).map_err(|e| e.to_string())?;
        if save.version != VERSION
            || save.source != self.source
            || save.map != self.map
            || save.checksum()? != save.check
        {
            return Err("Incompatible checkpoint".into());
        }
        let mut game = Self::open(&self.dir, project, self.map, None)?;
        self.reapply_variant(&mut game, project)?;
        if game.source != save.source {
            return Err("Mounted project changed".into());
        }
        let s = save.state;
        game.first = s.first;
        game.current = s.current;
        game.tick = save.tick;
        if let Some(s) = &mut game.survey {
            s.sync(game.tick, &mut game.floor);
        }
        game.player = s.player;
        game.ride = s.ride;
        game.slide.restore(s.sliding)?;
        game.roll.restore(s.roll)?;
        game.yaw = s.yaw;
        game.side = s.side;
        game.jet = s.jet;
        game.rear = s.rear;
        game.last_command = s.command;
        game.restore_village(s.village)?;
        game.restore_exhibits(s.exhibits)?;
        game.restore_paint(s.paint)?;
        game.restore_replication(s.replication)?;
        game.restore_pools(s.pooling)?;
        game.restore_visits(s.visits)?;
        game.validate_player()?;
        game.play.restore(s.play)?;
        game.restore_focus(s.focus)?;
        if let Some(state) = s.outline {
            if (state >> 4).count_ones() > 1 {
                return Err("Conflicting outline sensors".into());
            }
            game.outliner.as_mut().ok_or("Missing outliner")?.state = state;
        }
        game.restore_distances(s.distance)?;
        if let Some(actors) = s.residents {
            game.residents.hydrate(actors, game.tick)?;
        }
        game.play.social_focus(game.player.position);
        game.play.camera_focus(game.player.position);
        game.floor.sync(&game.play);
        game.districts
            .advance(game.player.position, game.tick, true);
        game.restore_steed(s.steed)?;
        game.restore_wheel(s.wheel)?;
        game.restore_gate(s.gate)?;
        game.restore_palette(s.palette)?;
        game.validate_leader()?;
        game.play
            .build_focus(game.player.position, game.player.forward(), &game.floor);
        if !game.valid_roll()
            || save.scene != game.arrival().title
            || save.level != game.play.character_level()
            || save.xp != game.play.hero().xp.values().sum::<f64>()
            || game.digest() != save.digest
        {
            return Err("Saved gameplay state did not reconcile".into());
        }
        // A direct checkpoint has no preceding input stream to export.
        game.overflow = true;
        Ok(game)
    }
    pub fn load(&self, slot: &SaveSlot) -> Result<(Self, bool), String> {
        let candidates = slot.candidates().map_err(|e| e.to_string())?;
        let latest = candidates
            .first()
            .ok_or("No saved game in this level")?
            .revision;
        let project = Project::mount(&self.dir)?;
        for candidate in candidates {
            let Ok(header) = serde_json::from_slice::<Preview>(&candidate.payload) else {
                continue;
            };
            let run = match header.version {
                VERSION => self.load_checkpoint(&project, &candidate.payload),
                2 => self.run_replay(&project, &candidate.payload),
                _ => continue,
            };
            if let Ok(mut run) = run {
                run.revision = Some(latest);
                return Ok((run, candidate.revision != latest));
            }
        }
        Err("No compatible verified save".into())
    }
    /// Export the optional v2 audit stream. A full recorder never stops
    /// gameplay, checkpoint creation or authorized network events.
    pub fn export_replay(&self) -> Result<Vec<u8>, String> {
        if self.overflow
            || self.history.iter().map(|x| u64::from(x.0)).sum::<u64>() != u64::from(self.tick)
        {
            return Err("Complete replay unavailable".into());
        }
        let replay = Snapshot {
            level_clock_v1: self.play.player_level_clock(),
            version: 2,
            pooling_v1: self
                .pooling
                .as_ref()
                .map(|v| (v.revision, self.pooling_from)),
            replication_v1: self
                .replication
                .as_ref()
                .map(|v| (v.revision, self.replication_from)),
            paint_v1: self.paint_revision().map(|id| (id, self.paint_from)),
            exhibits_v1: self.exhibit_snapshot().map(|s| (s.0, self.exhibits_from)),
            village_v1: self.village_snapshot().map(|s| (s.0, self.village_from)),
            perspective_v1: Some(self.perspective_from),
            world_line_v1: Some(self.world_line_from),
            palette_v1: self.play.wayfarer_enabled().then_some(self.palette.from),
            queue_v1: Some(self.queue_from),
            batch_delivery_v1: Some(self.batch_delivery_from),
            cinema_v1: Some((self.play.cinema_source(), self.cinema_from)),
            roster_v1: Some((self.play.roster_source(), self.roster_from)),
            food_v1: Some((self.play.aging_source(), self.food_from)),
            market_v1: Some((self.play.market_source(), self.market_from)),
            fuel_v1: Some((self.play.fuel_source(), self.fuel_from)),
            recovery_v1: Some((self.play.recovery_source(), self.recovery_from)),
            pack_v1: Some((self.play.pack_source(), self.pack_from)),
            roll_v1: (self.roll.signature != 0).then_some((self.roll.signature, self.roll.from)),
            catch_v1: self.catch.as_ref().map(|p| (p.signature, p.from)),
            sliding_v1: (self.slide.signature != 0)
                .then_some((self.slide.signature, self.slide.from)),
            source: self.source.clone(),
            map: self.map,
            start: self.first as u32,
            tick: self.tick,
            digest: self.digest(),
            runs: self.history.clone(),
            network: self.network.clone(),
        };
        let bytes = serde_json::to_vec(&replay).map_err(|e| e.to_string())?;
        if bytes.len() > MAX_PAYLOAD {
            return Err("Replay size limit".into());
        }
        Ok(bytes)
    }
    /// Reconstruct the old command stream independently from any checkpoint.
    pub fn verify_replay(&self, payload: &[u8]) -> Result<Self, String> {
        self.run_replay(&Project::mount(&self.dir)?, payload)
    }
    fn run_replay(&self, project: &Project, payload: &[u8]) -> Result<Self, String> {
        if payload.len() > MAX_PAYLOAD {
            return Err("Replay size limit".into());
        }
        let save: Snapshot = serde_json::from_slice(payload).map_err(|e| e.to_string())?;
        if save.version != 2
            || save.source != self.source
            || save.map != self.map
            || save.tick > LIMIT
            || save.network.len() > MAX_REMOTE
            || save.network.windows(2).any(|w| w[0].0 > w[1].0)
            || save.network.last().is_some_and(|e| e.0 > save.tick)
            || save.runs.len() > SEGMENTS
            || save.runs.iter().any(|(n, c)| *n == 0 || !c.valid())
            || save.runs.iter().map(|x| u64::from(x.0)).sum::<u64>() != u64::from(save.tick)
        {
            return Err("Incompatible replay".into());
        }
        let mut run = Self::open(&self.dir, project, self.map, None)?;
        self.reapply_variant(&mut run, project)?;
        if run.source != save.source {
            return Err("Mounted project changed".into());
        }
        run.arrive(save.start as usize)?;
        if save.level_clock_v1 {
            run.enable_player_level_clock()?;
        }
        run.first = save.start as usize;
        // V2 recordings made before food aging verify under their original
        // rules. Preserve the activation tick if the player continues the tape.
        run.food_from = match save.food_v1 {
            Some((source, first)) if source == run.play.aging_source() && first <= save.tick => {
                first
            }
            None => save.tick,
            _ => return Err("Incompatible replay aging revision".into()),
        };
        // Preserve historical prices, including an old base-price archive
        // upgraded after recording. New play adopts the mounted quote policy.
        match (&mut run.catch, save.catch_v1) {
            (Some(p), Some((source, tick))) if p.signature == source && tick <= save.tick => {
                p.from = tick
            }
            (Some(p), None) => p.from = save.tick,
            (None, None) => (),
            _ => return Err("Incompatible catch revision".into()),
        }
        run.roll.from = match save.roll_v1 {
            Some((source, first)) if source == run.roll.signature && first <= save.tick => first,
            None => save.tick,
            _ => return Err("Incompatible replay roll revision".into()),
        };
        run.slide.from = match save.sliding_v1 {
            Some((source, first)) if source == run.slide.signature && first <= save.tick => first,
            None => save.tick,
            _ => return Err("Incompatible replay slide revision".into()),
        };
        run.fuel_from = match save.fuel_v1 {
            Some((source, first)) if source == run.play.fuel_source() && first <= save.tick => {
                first
            }
            None => save.tick,
            Some((0, first)) if first <= save.tick => save.tick,
            _ => return Err("Incompatible replay fuel revision".into()),
        };
        run.recovery_from = match save.recovery_v1 {
            Some((source, first)) if source == run.play.recovery_source() && first <= save.tick => {
                first
            }
            None => save.tick,
            Some((0, first)) if first <= save.tick => save.tick,
            _ => return Err("Incompatible replay recovery revision".into()),
        };
        run.pack_from = match save.pack_v1 {
            Some((source, first)) if source == run.play.pack_source() && first <= save.tick => {
                first
            }
            None => save.tick,
            Some((0, first)) if first <= save.tick => save.tick,
            _ => return Err("Incompatible replay pack revision".into()),
        };
        run.market_from = match save.market_v1 {
            Some((source, first)) if source == run.play.market_source() && first <= save.tick => {
                first
            }
            None => save.tick,
            Some((0, first)) if first <= save.tick => save.tick,
            _ => return Err("Incompatible replay market revision".into()),
        };
        run.roster_from = match save.roster_v1 {
            Some((source, first)) if source == run.play.roster_source() && first <= save.tick => {
                first
            }
            None => save.tick,
            _ => return Err("Incompatible replay manager revision".into()),
        };
        run.cinema_from = match save.cinema_v1 {
            Some((source, first)) if source == run.play.cinema_source() && first <= save.tick => {
                first
            }
            None => save.tick,
            _ => return Err("Incompatible replay camera revision".into()),
        };
        run.pooling_from = match save.pooling_v1 {
            Some((id, tick))
                if tick <= save.tick && run.pooling.as_ref().is_some_and(|v| v.revision == id) =>
            {
                tick
            }
            None => save.tick,
            _ => return Err("Incompatible object pools".into()),
        };
        run.replication_from = match save.replication_v1 {
            Some((id, tick))
                if tick <= save.tick
                    && run.replication.as_ref().is_some_and(|v| v.revision == id) =>
            {
                tick
            }
            None => save.tick,
            _ => return Err("Incompatible replication triggers".into()),
        };
        run.paint_from = match save.paint_v1 {
            Some((id, tick)) if tick <= save.tick && run.paint_revision() == Some(id) => tick,
            None => save.tick,
            _ => return Err("Incompatible color controls".into()),
        };
        run.exhibits_from = match save.exhibits_v1 {
            Some((id, tick))
                if tick <= save.tick && run.exhibit_snapshot().is_some_and(|s| s.0 == id) =>
            {
                tick
            }
            None => save.tick,
            _ => return Err("Incompatible preview controls".into()),
        };
        run.village_from = match save.village_v1 {
            Some((id, tick)) if tick <= save.tick && run.village_snapshot() == Some((id, 0)) => {
                tick
            }
            None => save.tick,
            _ => return Err("Incompatible instance controls".into()),
        };
        run.palette.from = save.palette_v1.unwrap_or(save.tick);
        if run.palette.from > save.tick
            || (save.palette_v1.is_some() && !run.play.wayfarer_enabled())
        {
            return Err("Invalid light-paint replay boundary".into());
        }
        run.world_line_from = save.world_line_v1.unwrap_or(save.tick);
        if run.world_line_from > save.tick {
            return Err("Invalid world dialogue activation".into());
        }
        run.perspective_from = save.perspective_v1.unwrap_or(save.tick);
        if run.perspective_from > save.tick {
            return Err("Incompatible replay perspective revision".into());
        }
        run.batch_delivery_from = save.batch_delivery_v1.unwrap_or(save.tick);
        if run.batch_delivery_from > save.tick {
            return Err("Incompatible station delivery revision".into());
        }
        run.queue_from = save.queue_v1.unwrap_or(save.tick);
        if run.queue_from > save.tick {
            return Err("Incompatible replay queue revision".into());
        }
        let mut events = save.network.as_slice();
        for (n, c) in save.runs {
            for _ in 0..n {
                run.replay_network(&mut events)?;
                run.step(c)?;
            }
        }
        run.replay_network(&mut events)?;
        if !events.is_empty()
            || run.network.len() != save.network.len()
            || run.digest() != save.digest
        {
            return Err("Replay state mismatch".into());
        }
        run.play.suspend_market(false);
        run.play.suspend_fuel(false);
        run.play.suspend_recovery(false);
        run.play.suspend_pack(false);
        Ok(run)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    fn mounted() -> Result<Campaign, String> {
        let root = PathBuf::from(env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?);
        let project = Project::mount(&root)?;
        Campaign::open(&root, &project, project.showcase, None)
    }
    fn temporary_slot(label: &str) -> SaveSlot {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        SaveSlot::in_directory(
            env::temp_dir().join(format!("fp-direct-{}-{stamp}", std::process::id())),
            label,
        )
        .unwrap()
    }

    #[test]
    #[ignore = "requires local Hyper mount"]
    fn mounted_recovery_legacy_and_resumed_tape() -> Result<(), String> {
        use crate::hyper_play::navigation::infirmary_tour;
        let root = PathBuf::from(env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?);
        let p = Project::mount(&root)?;
        let open = || Campaign::open(&root, &p, p.showcase, Some("136"));
        let mut run = open()?;
        let mut stop = 0;
        let commands = infirmary_tour(&mut run, |c, label| {
            if label == "bleeding" {
                stop = c.tick;
            }
        })?;
        let mut old = open()?;
        old.recovery_from = u32::MAX;
        for &cmd in &commands[..stop as usize] {
            old.step(cmd)?;
        }
        let row = |c: &Campaign| {
            c.play
                .conditions()
                .into_iter()
                .find(|v| v.label == "Bleeding")
        };
        assert_eq!(row(&old).unwrap().remaining, None);
        let mut tape: Snapshot = serde_json::from_slice(&old.export_replay()?).unwrap();
        tape.recovery_v1 = None;
        let mut restored = old.verify_replay(&serde_json::to_vec(&tape).unwrap())?;
        assert_eq!(restored.recovery_from, stop);
        assert_eq!(row(&restored), row(&old));
        restored.step(Command::default())?;
        let next = restored.verify_replay(&restored.export_replay()?)?;
        assert_eq!(next.digest(), restored.digest());
        assert_eq!(row(&next).unwrap().remaining, None);
        tape.recovery_v1 = Some((old.play.recovery_source(), stop + 1));
        assert!(
            old.verify_replay(&serde_json::to_vec(&tape).unwrap())
                .is_err()
        );
        assert_eq!(
            run.verify_replay(&run.export_replay()?)?.digest(),
            run.digest()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local Hyper mount"]
    fn mounted_fuel_legacy_and_powered_workshop_tapes() -> Result<(), String> {
        use crate::hyper_play::navigation::workshop_tour;
        let root = PathBuf::from(env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?);
        let p = Project::mount(&root)?;
        let open = || Campaign::open(&root, &p, p.showcase, Some("1867"));
        let mut c = open()?;
        c.fuel_from = u32::MAX;
        c.play.suspend_fuel(true);
        workshop_tour(&mut c, |_, _| {})?;
        let mut tape: Snapshot = serde_json::from_slice(&c.export_replay()?).unwrap();
        tape.fuel_v1 = None;
        let mut old = c.verify_replay(&serde_json::to_vec(&tape).unwrap())?;
        assert_eq!(old.digest(), c.digest());
        assert_eq!(old.fuel_from, c.tick);
        old.step(Command::default())?;
        assert_eq!(
            old.verify_replay(&old.export_replay()?)?.digest(),
            old.digest()
        );
        tape.fuel_v1 = Some((c.play.fuel_source(), c.tick + 1));
        assert!(
            c.verify_replay(&serde_json::to_vec(&tape).unwrap())
                .is_err()
        );
        let mut current = open()?;
        let mut smelt = None;
        workshop_tour(&mut current, |game, label| {
            if label == "smelt" {
                smelt = game.play.station_fuel();
            }
        })?;
        assert!(matches!(smelt, Some((true, fraction, _)) if fraction > 0. && fraction < 1.));
        assert_eq!(current.play.lit_stations().count(), 0);
        assert_eq!(
            current.verify_replay(&current.export_replay()?)?.digest(),
            current.digest()
        );
        println!("Workshop {} ticks, {:016x}", current.tick, current.digest());
        Ok(())
    }

    #[test]
    #[ignore = "requires local Hyper mount"]
    fn mounted_market_migrates_at_exact_replay_boundary() -> Result<(), String> {
        use crate::hyper_play::navigation::barter_tour;
        let root = PathBuf::from(env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?);
        let p = Project::mount(&root)?;
        let open = || Campaign::open(&root, &p, p.showcase, Some("1873"));
        let mut c = open()?;
        assert!(c.play.market_active());
        c.market_from = u32::MAX;
        barter_tour(&mut c, |_, _| {})?;
        let mut tape: Snapshot = serde_json::from_slice(&c.export_replay()?).unwrap();
        tape.market_v1 = None;
        let mut upgraded = c.verify_replay(&serde_json::to_vec(&tape).unwrap())?;
        assert_eq!(upgraded.digest(), c.digest());
        assert_eq!(upgraded.market_from, c.tick);
        assert!(upgraded.play.market_active());
        upgraded.step(Command::default())?;
        let resumed = upgraded.verify_replay(&upgraded.export_replay()?)?;
        assert_eq!(resumed.digest(), upgraded.digest());
        assert_eq!(resumed.market_from, c.tick);
        tape.market_v1 = Some((c.play.market_source(), c.tick + 1));
        assert!(
            c.verify_replay(&serde_json::to_vec(&tape).unwrap())
                .is_err()
        );
        tape.market_v1 = Some((c.play.market_source() ^ 1, 0));
        assert!(
            c.verify_replay(&serde_json::to_vec(&tape).unwrap())
                .is_err()
        );
        let mut current = open()?;
        barter_tour(&mut current, |_, _| {})?;
        assert_ne!(current.play.hero().bag, c.play.hero().bag);
        assert_eq!(
            current.verify_replay(&current.export_replay()?)?.digest(),
            current.digest()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local Hyper mount"]
    fn mounted_market_and_expedition_replay_and_resume() -> Result<(), String> {
        use crate::hyper_play::navigation::{expedition_tour, quest_tour};
        let root = PathBuf::from(env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?);
        let p = Project::mount(&root)?;
        for (map, stop) in [("LI_Quests", "order-two"), ("LI_GDS-C", "shipment-paid")] {
            let level = p.resolve(map)?.to_string();
            let open = || Campaign::open(&root, &p, p.showcase, Some(&level));
            let mut c = open()?;
            let mut cut = None;
            let mut inspect = |c: &Campaign, label: &str| {
                if label == stop {
                    cut = Some((c.tick, c.digest()));
                }
            };
            let tape = if map == "LI_Quests" {
                quest_tour(&mut c, &mut inspect)?
            } else {
                expedition_tour(&mut c, &mut inspect)?
            };
            let (tick, digest) = cut.ok_or("missing campaign cut")?;
            let slot = temporary_slot("market");
            let mut replay = open()?;
            for cmd in tape {
                replay.step(cmd)?;
                if replay.tick == tick {
                    assert_eq!(replay.digest(), digest);
                    replay.save(&slot)?;
                    let (restored, backup) = replay.load(&slot)?;
                    assert!(!backup);
                    assert_eq!(restored.digest(), digest);
                    replay = restored;
                }
            }
            assert_eq!(replay.digest(), c.digest());
            assert_eq!(c.verify_replay(&c.export_replay()?)?.digest(), c.digest());
            println!("{map} {} ticks, cut {tick}, {:016x}", c.tick, c.digest());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Hyper mount"]
    fn mounted_food_migrates_v2_and_v3_without_rewriting_history() -> Result<(), String> {
        let root = PathBuf::from(env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?);
        let p = Project::mount(&root)?;
        let mut c = Campaign::open(&root, &p, p.showcase, Some("1867"))?;
        c.food_from = u32::MAX;
        crate::hyper_play::navigation::walk_to_food(&mut c)?;
        let food = |game: &Campaign| {
            serde_json::to_value(game.play.snapshot())
                .unwrap()
                .get("food")
                .is_some()
        };
        assert!(!food(&c));
        let mut tape: Snapshot = serde_json::from_slice(&c.export_replay()?).unwrap();
        tape.perspective_v1 = None;
        tape.queue_v1 = None;
        tape.cinema_v1 = None;
        tape.roster_v1 = None;
        tape.food_v1 = None;
        let legacy = serde_json::to_vec(&tape).unwrap();
        let mut migrated = c.verify_replay(&legacy)?;
        assert_eq!(migrated.food_from, c.tick);
        let slot = temporary_slot("food");
        c.save(&slot)?;
        let (mut direct, backup) = c.load(&slot)?;
        assert!(!backup);
        assert_eq!(direct.digest(), migrated.digest());
        migrated.step(Command::default())?;
        direct.step(Command::default())?;
        assert!(food(&direct));
        assert_eq!(direct.digest(), migrated.digest());
        let current = migrated.export_replay()?;
        assert_eq!(
            migrated.verify_replay(&current)?.digest(),
            migrated.digest()
        );
        direct.save(&slot)?;
        assert_eq!(direct.load(&slot)?.0.digest(), direct.digest());
        tape.food_v1 = Some((c.play.aging_source(), c.tick + 1));
        assert!(
            c.verify_replay(&serde_json::to_vec(&tape).unwrap())
                .is_err()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local Hyper mount"]
    fn mounted_roster_migrates_mid_pad_without_double_score() -> Result<(), String> {
        let root = PathBuf::from(env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?);
        let p = Project::mount(&root)?;
        let start = || Campaign::open(&root, &p, 5661, None);
        let mut current = start()?;
        let mut stop = 0;
        let tape = crate::hyper_play::navigation::roster_tour(&mut current, |game, label| {
            if label == "team-point" {
                stop = game.tick;
            }
        })?;
        assert_ne!(stop, 0);
        let mut old = start()?;
        old.roster_from = u32::MAX;
        for &cmd in &tape[..stop as usize] {
            old.step(cmd)?;
        }
        let mut snap: Snapshot = serde_json::from_slice(&old.export_replay()?).unwrap();
        snap.roster_v1 = None;
        let mut resumed = old.verify_replay(&serde_json::to_vec(&snap).unwrap())?;
        assert_eq!(resumed.roster_from, stop);
        for &cmd in &tape[stop as usize..stop as usize + 60] {
            resumed.step(cmd)?;
        }
        assert!(resumed.play.action().contains("1 pts"));
        let verified = resumed.verify_replay(&resumed.export_replay()?)?;
        assert_eq!(verified.digest(), resumed.digest());
        Ok(())
    }

    #[test]
    #[ignore = "requires local Hyper mount"]
    fn legacy_station_batches_keep_original_clock() -> Result<(), String> {
        let root = PathBuf::from(env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?);
        let project = Project::mount(&root)?;
        let open = || Campaign::open(&root, &project, project.showcase, Some("1867"));
        let mut stop = 0;
        let mut tape =
            crate::hyper_play::navigation::production_tour(&mut open()?, |game, label| {
                if label == "workshop" {
                    stop = game.tick;
                }
            })?;
        assert_ne!(stop, 0);
        tape.truncate(stop as usize);
        tape.push(Command {
            buttons: SPRINT | CONFIRM,
            ..Default::default()
        });
        tape.push(Command {
            slot: 4,
            ..Default::default()
        });
        let mut old = open()?;
        let mut now = open()?;
        old.batch_delivery_from = u32::MAX;
        for cmd in tape {
            old.step(cmd)?;
            now.step(cmd)?;
        }
        let original = now.play.hero().xp.clone();
        for _ in 0..600 {
            old.step(Command::default())?;
            now.step(Command::default())?;
        }
        assert_eq!(old.play.hero().xp, original);
        assert_ne!(now.play.hero().xp, original);
        let mut snap: Snapshot = serde_json::from_slice(&old.export_replay()?).unwrap();
        assert!(old.verify_replay(&old.export_replay()?).is_err());
        snap.batch_delivery_v1 = None;
        let mut legacy = old.verify_replay(&serde_json::to_vec(&snap).unwrap())?;
        assert_eq!(legacy.batch_delivery_from, old.tick);
        assert_eq!(legacy.digest(), old.digest());
        for _ in 0..2399 {
            legacy.step(Command::default())?;
            now.step(Command::default())?;
        }
        assert_eq!(legacy.play.hero().xp, original);
        legacy.step(Command::default())?;
        now.step(Command::default())?;
        assert_eq!(legacy.play.hero().xp, now.play.hero().xp);
        assert_eq!(
            legacy.verify_replay(&legacy.export_replay()?)?.digest(),
            legacy.digest()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local Hyper mount"]
    fn mounted_legacy_queue_replays_before_enabling_panel() -> Result<(), String> {
        let root = PathBuf::from(env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?);
        let p = Project::mount(&root)?;
        let start = || Campaign::open(&root, &p, p.showcase, Some("1867"));
        let mut old = start()?;
        let mut stop = 0;
        let tape = crate::hyper_play::navigation::queue_tour(&mut start()?, |game, label| {
            if label == "six-orders" {
                stop = game.tick;
            }
        })?;
        assert_ne!(stop, 0);
        old.queue_from = u32::MAX;
        for &cmd in &tape[..stop as usize] {
            old.step(cmd)?;
        }
        assert_ne!(old.play.rows()[0].0, "Crafting queue");
        let mut snap: Snapshot = serde_json::from_slice(&old.export_replay()?).unwrap();
        snap.queue_v1 = None;
        let mut resumed = old.verify_replay(&serde_json::to_vec(&snap).unwrap())?;
        assert_eq!(resumed.queue_from, stop);
        resumed.step(Command {
            buttons: SPRINT | ALTERNATE,
            ..Default::default()
        })?;
        let rows = resumed.play.rows();
        assert_eq!(rows[0].0, "Crafting queue");
        assert_eq!(rows.len(), 2);
        let verified = resumed.verify_replay(&resumed.export_replay()?)?;
        assert_eq!(verified.digest(), resumed.digest());
        Ok(())
    }

    #[test]
    fn v2_header_does_not_need_full_command_stream() {
        let h: Preview =
            serde_json::from_str(r#"{"version":2,"source":"demo","map":19,"tick":111,"runs":[]}"#)
                .unwrap();
        assert_eq!((h.version, h.tick, h.unix_seconds), (2, 111, 0));
    }

    #[test]
    #[ignore = "needs mounted Hyper project"]
    fn mounted_v2_migration_multiple_slots_and_invalid_generation() -> Result<(), String> {
        let a = temporary_slot("a");
        let b = temporary_slot("b");
        let mut game = mounted()?;
        assert!(game.latest(&a)?.is_none());
        for i in 0..16 {
            game.step(Command {
                movement: [0.1, 0., 0.02],
                look: [0.01, 0.],
                buttons: if i == 1 { JUMP } else { 0 },
                ..Default::default()
            })?;
        }
        let audit = game.export_replay()?;
        let rev = a.publish(0, &audit).unwrap();
        assert_eq!(game.latest(&a)?.unwrap().version, 2);
        let (mut old, fallback) = game.load(&a)?;
        assert!(!fallback);
        assert_eq!(old.player, game.player);
        assert_eq!(old.digest(), game.digest());
        let migrated = old.save_to(&a, Some(rev))?;
        assert!(game.save_to(&a, None).is_err());
        assert!(game.save_to(&a, Some(rev)).is_err());
        let first = game.save_to(&b, None)?;
        let header = game.latest(&a)?.unwrap();
        assert!(header.compatible && header.unix_seconds > 0);
        assert_eq!(header.scene, game.arrival().title);
        assert_eq!(
            (header.version, header.revision, header.tick),
            (VERSION, migrated, game.tick)
        );
        assert_eq!(header.level, game.play.character_level());
        assert_eq!(header.xp, game.play.hero().xp.values().sum::<f64>());
        assert_eq!(game.latest(&b)?.unwrap().revision, first);
        let bytes = &a.candidates().unwrap()[0].payload;
        let mut bad: Checkpoint = serde_json::from_slice(bytes).unwrap();
        bad.state.player.oxygen = -1.;
        bad.check = bad.checksum()?;
        let invalid = a
            .publish(migrated, &serde_json::to_vec(&bad).unwrap())
            .unwrap();
        let (mut recovered, used_backup) = game.load(&a)?;
        assert!(used_backup);
        assert_eq!(recovered.player, game.player);
        assert_eq!(recovered.last_command, game.last_command);
        assert!(recovered.export_replay().is_err());
        recovered.save_to(&a, Some(invalid))?;
        for tick in 0..240 {
            let cmd = Command {
                movement: [0., 0., if tick < 48 { 0.25 } else { 0. }],
                ..Default::default()
            };
            game.step(cmd)?;
            recovered.step(cmd)?;
            assert_eq!(game.player, recovered.player);
        }
        assert_eq!(game.digest(), recovered.digest());
        Ok(())
    }

    #[test]
    #[ignore = "requires mounted Hyper yard"]
    fn mounted_training_crosses_blocks_and_resumes_cable() -> Result<(), String> {
        let root = PathBuf::from(env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?);
        let project = Project::mount(&root)?;
        let open = || Campaign::open(&root, &project, project.showcase, Some("5434"));
        let mut route = open()?;
        let mut seen = Vec::new();
        let tape = training_tour(&mut route, |c, s| {
            seen.push((c.tick, s.to_owned(), c.digest()))
        })?;
        assert!(tape.iter().all(|x| x.arrival.is_none()));
        assert_eq!(
            seen.iter().map(|(_, s, _)| s.as_str()).collect::<Vec<_>>(),
            [
                "yard", "climb", "drop", "vault", "mantle", "landing", "cable", "ride", "summit"
            ]
        );
        let mut game = open()?;
        let mut saves = 0;
        for step in &tape {
            game.step(*step)?;
            if let Some((_, stage, digest)) = seen.iter().find(|p| p.0 == game.tick) {
                assert_eq!(game.digest(), *digest);
                if matches!(stage.as_str(), "climb" | "mantle" | "ride") {
                    let slot = temporary_slot(stage);
                    game.save_to(&slot, None)?;
                    let (copy, recovered) = game.load(&slot)?;
                    assert!(!recovered);
                    assert_eq!(copy.player, game.player);
                    game = copy;
                    saves += 1;
                }
            }
        }
        assert_eq!(saves, 3);
        assert_eq!(game.digest(), route.digest());
        assert_eq!(
            route.verify_replay(&route.export_replay()?)?.digest(),
            game.digest()
        );
        assert_eq!(game.zip_prompt(), Some("Ride cable down"));
        game.step(Command {
            buttons: INTERACT,
            ..Default::default()
        })?;
        assert!(game.riding());
        for _ in 1..270 {
            game.step(Command::default())?;
        }
        assert_eq!(game.zip_prompt(), Some("Ride cable up"));
        eprintln!(
            "training {} ticks, three restores plus return ride",
            tape.len()
        );
        Ok(())
    }
    #[test]
    #[ignore = "steps over an hour on the mounted Hyper project"]
    fn mounted_past_the_replay_budget() -> Result<(), String> {
        let slot = temporary_slot("long");
        let mut game = mounted()?;
        for i in 0..LIMIT + 120 {
            // Frequently changing input also exhausts the segment budget.
            let cmd = Command {
                look: [if i % 2 == 0 { 0.001 } else { -0.001 }, 0.],
                ..Default::default()
            };
            game.step(cmd)?;
        }
        assert_eq!(game.tick, LIMIT + 120);
        assert!(game.overflow && game.history.is_empty() && game.export_replay().is_err());
        let host = game.player.position;
        game.join_near(host, game.yaw)?;
        game.save_to(&slot, None)?;
        let preview = game.latest(&slot)?.unwrap();
        let payload = &slot.candidates().unwrap()[0].payload;
        eprintln!("{} ticks, {} checkpoint bytes", preview.tick, payload.len());
        assert_eq!(preview.tick, game.tick);
        assert!(payload.len() < MAX_PAYLOAD);
        let (mut copy, used_backup) = game.load(&slot)?;
        assert!(!used_backup);
        assert_eq!(copy.digest(), game.digest());
        for _ in 0..120 {
            game.step(Command::default())?;
            copy.step(Command::default())?;
        }
        assert_eq!(copy.player, game.player);
        assert_eq!(copy.digest(), game.digest());
        Ok(())
    }
}

#[test]
#[ignore = "requires Hyper world dialogue"]
fn mounted_world_line_preserves_legacy_stream() -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = Project::mount(&dir)?;
    let open = || Campaign::open(&dir, &project, project.showcase, Some("1061"));
    let mut fresh = open()?;
    let mut stops = Vec::new();
    let tape = crate::hyper_play::navigation::world_tour(&mut fresh, |c, label| {
        if matches!(label, "discover" | "rediscover") {
            stops.push(c.tick as usize);
        }
    })?;
    assert_eq!(
        fresh.verify_replay(&fresh.export_replay()?)?.digest(),
        fresh.digest()
    );
    let mut old = open()?;
    old.world_line_from = u32::MAX;
    for &cmd in &tape[..stops[0]] {
        old.step(cmd)?;
    }
    assert!(old.play.walking());
    let mut bytes: Snapshot = serde_json::from_slice(&old.export_replay()?).unwrap();
    assert!(
        old.verify_replay(&serde_json::to_vec(&bytes).unwrap())
            .is_err()
    );
    bytes.world_line_v1 = None;
    let mut migrated = old.verify_replay(&serde_json::to_vec(&bytes).unwrap())?;
    assert_eq!(migrated.world_line_from, old.tick);
    assert_eq!(migrated.digest(), old.digest());
    for &cmd in &tape[stops[0]..stops[1]] {
        migrated.step(cmd)?;
    }
    assert!(migrated.play.narrative_line().is_some());
    let again = migrated.verify_replay(&migrated.export_replay()?)?;
    assert_eq!(again.world_line_from, old.tick);
    assert_eq!(again.play.narrative_line(), migrated.play.narrative_line());
    assert_eq!(again.digest(), migrated.digest());
    Ok(())
}
