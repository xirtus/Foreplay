// SPDX-License-Identifier: MPL-2.0
//! Playable, fixed-step trials built from original Foreplay IR scenes.
//! Interactive play and the scripted acceptance runs share each controller.
mod adventure;
pub mod api;
pub mod beacon;
pub mod harbor;
mod mobility;
mod progress;
mod skating;
pub mod terrain;
pub mod village;

use adventure::Adventure;
use api::{LabInput, LabView, Trial};
use mobility::{Driving, Flying};
use skating::Skating;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Game {
    Adventure,
    Driving,
    Skating,
    Flying,
    Hyper,
}

impl Game {
    pub const ALL: [Self; 5] = [
        Self::Adventure,
        Self::Driving,
        Self::Skating,
        Self::Flying,
        Self::Hyper,
    ];
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|g| g.id() == name)
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::Adventure => "adventure",
            Self::Hyper => "beacon",
            Self::Driving => "drive",
            Self::Skating => "skate",
            Self::Flying => "fly",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Adventure => "Ember Garden",
            Self::Hyper => "The Last Beacon",
            Self::Driving => "Windward Circuit",
            Self::Skating => "Tidepark",
            Self::Flying => "Sky Gates",
        }
    }

    pub fn controls(self) -> &'static str {
        match self {
            Self::Adventure => Adventure::CONTROLS,
            Self::Hyper => beacon::Beacon::CONTROLS,
            Self::Driving => Driving::CONTROLS,
            Self::Skating => Skating::CONTROLS,
            Self::Flying => Flying::CONTROLS,
        }
    }

    pub fn replay_ticks(self) -> u64 {
        match self {
            Self::Adventure => Adventure::TICKS,
            Self::Hyper => beacon::Beacon::TICKS,
            Self::Driving => Driving::TICKS,
            Self::Skating => Skating::TICKS,
            Self::Flying => Flying::TICKS,
        }
    }

    /// The mounted asset belongs to the same IR actor as the controls.
    /// Only a single resource name may be resolved inside the model root.
    pub fn model_binding(self, alternate: bool) -> Result<(api::Shape, String), String> {
        use api::Shape;
        use foreplay_ir::{IrScene, IrValue};
        let (source, group, shape) = match self {
            Self::Adventure => (adventure::SCENE, "hero", Shape::Hero),
            Self::Hyper => (beacon::SCENE, "hero", Shape::Hero),
            Self::Driving => (mobility::ROAD, "start", Shape::Car),
            Self::Skating => (skating::PARK, "skaters", Shape::Skater),
            Self::Flying => (mobility::SKY, "start", Shape::Glider),
        };
        let scene = IrScene::from_fscn_str(source).map_err(|e| e.to_string())?;
        let binding = scene
            .nodes
            .values()
            .find(|n| n.groups.iter().any(|g| g == group))
            .and_then(|n| {
                n.properties.get(if alternate && self == Self::Driving {
                    "alternate_model"
                } else {
                    "model"
                })
            });
        let Some(IrValue::String(uri)) = binding else {
            return Err(format!("{} missing actor model", self.title()));
        };
        let name = uri
            .strip_prefix("res://models/")
            .ok_or("Invalid model root")?;
        if !name.ends_with(".glb")
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        {
            return Err(format!("Invalid model file name {name}"));
        }
        Ok((shape, name.to_owned()))
    }

    fn load(self) -> Result<Box<dyn Trial>, String> {
        Ok(match self {
            Self::Adventure => Box::new(Adventure::new()?),
            Self::Hyper => Box::new(beacon::Beacon::new()?),
            Self::Driving => Box::new(Driving::new()?),
            Self::Skating => Box::new(Skating::new()?),
            Self::Flying => Box::new(Flying::new()?),
        })
    }
}

pub struct Session {
    trial: Box<dyn Trial>,
    harbor: Option<harbor::Street>,
    game: Game,
    tick: u64,
    elapsed: u64,
    replay: bool,
    tape: progress::Tape,
    saved_at: Option<u64>,
    pub notice: Option<(std::time::Instant, String)>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("game", &self.game)
            .field("tick", &self.tick)
            .field("replay", &self.replay)
            .finish_non_exhaustive()
    }
}

impl Session {
    pub fn new(game: Game, replay: bool) -> Result<Self, String> {
        Ok(Self {
            trial: game.load()?,
            harbor: (game == Game::Driving)
                .then(harbor::Street::new)
                .transpose()?,
            game,
            tick: 0,
            elapsed: 0,
            tape: progress::Tape::default(),
            saved_at: None,
            notice: None,
            replay,
        })
    }

    pub fn journal(&self) -> Option<Vec<(String, String)>> {
        self.trial.journal()
    }
    pub fn bearing(&self) -> Option<f32> {
        self.trial.bearing()
    }

    pub fn game(&self) -> Game {
        self.game
    }
    pub fn tick(&self) -> u64 {
        self.tick
    }
    /// Play time freezes on completion or failure, including in longer replays.
    pub fn elapsed_ticks(&self) -> u64 {
        self.elapsed
    }
    pub fn is_replay(&self) -> bool {
        self.replay
    }
    pub fn view(&self) -> LabView {
        self.trial.view()
    }
    pub fn state_hash(&self) -> u64 {
        self.trial.state_hash()
    }
    /// Background traffic is determined by the elapsed clock. It never feeds
    /// back into the trial input digest or the checkpoint format.
    pub fn harbor(&self) -> Option<&harbor::Street> {
        self.harbor.as_ref()
    }

    pub fn step(&mut self, input: LabInput) {
        let input = if self.replay {
            if self.tick >= self.game.replay_ticks() {
                return;
            }
            self.trial.script(self.tick)
        } else {
            input
        };
        if !self.trial.finished() {
            self.tape.record(input);
            self.trial.step(input);
            if let Some(street) = &mut self.harbor {
                street.step(self.elapsed, input.primary || input.modifier);
            }
            self.elapsed += 1;
        }
        self.tick += 1;
    }

    /// Switch to manual input without discarding progress.
    pub fn take_control(&mut self) {
        self.replay = false;
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct TrialResult {
    pub game: &'static str,
    pub ticks: u64,
    pub completion_tick: u64,
    pub frame_checks: u64,
    pub final_state: String,
    pub trace_hash: String,
    pub outcome: String,
}

fn check_view(view: &LabView) -> Result<(), String> {
    if !view.focus.is_finite()
        || !view.forward.is_finite()
        || view.forward.length_squared() < 0.01
        || !view.distance.is_finite()
        || view.distance <= 0.0
        || view.items.is_empty()
        || view.items.iter().any(|i| {
            !i.position.is_finite()
                || !i.rotation.is_normalized()
                || !i.size.is_finite()
                || i.size.min_element() <= 0.0
        })
        || view.bars.iter().any(|(_, v)| !(0.0..=1.0).contains(v))
        || view.objective.is_empty()
        || view.status.is_empty()
        || (view.failed && view.completed)
    {
        return Err("invalid camera, display geometry, or HUD".into());
    }
    Ok(())
}

/// Compare the recorded run against a second, manually driven session at
/// every tick. A third, idle session must fail to achieve the objective.
pub fn verify_game(game: Game) -> Result<TrialResult, String> {
    let mut replay = Session::new(game, true)?;
    let mut manual = Session::new(game, false)?;
    let mut idle = Session::new(game, false)?;
    let mut trace = 0xcbf29ce484222325u64;
    let mut completion = None;
    let mut frames = 0;
    for tick in 0..game.replay_ticks() {
        let input = replay.trial.script(tick);
        manual.step(input);
        replay.step(LabInput::default());
        idle.step(LabInput::default());
        let state = replay.state_hash();
        if state != manual.state_hash() {
            return Err(format!("{} diverged at tick {}", game.title(), tick + 1));
        }
        for b in state.to_le_bytes() {
            trace = (trace ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
        let view = replay.view();
        check_view(&view).map_err(|e| format!("{} tick {}: {e}", game.title(), tick + 1))?;
        frames += 1;
        if view.completed {
            completion.get_or_insert(tick + 1);
        }
    }
    let end = replay.view();
    if !end.completed
        || end.failed
        || idle.view().completed
        || idle.state_hash() == replay.state_hash()
    {
        return Err(format!(
            "{} objective or idle control failed: {}",
            game.title(),
            end.status
        ));
    }
    let outcome = replay.trial.verify()?;
    if outcome != manual.trial.verify()? || idle.trial.verify().is_ok() {
        return Err(format!(
            "{} accepted idle input or inconsistent outcomes",
            game.title()
        ));
    }
    Ok(TrialResult {
        game: game.title(),
        ticks: replay.tick,
        completion_tick: completion.ok_or("objective never completed")?,
        frame_checks: frames,
        final_state: format!("{:016x}", replay.state_hash()),
        trace_hash: format!("{trace:016x}"),
        outcome,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_trial_replays_from_player_inputs() {
        for game in Game::ALL {
            let result = verify_game(game).unwrap();
            eprintln!("{result:?}");
            assert_eq!(result.frame_checks, game.replay_ticks());
            assert_eq!(Game::parse(game.id()), Some(game));
        }
    }

    #[test]
    fn terminal_display_freezes_while_the_recording_runs_out() {
        for game in Game::ALL {
            let mut session = Session::new(game, true).unwrap();
            while session.tick() < game.replay_ticks() && !session.trial.finished() {
                session.step(LabInput::default());
            }
            let end = session.tick();
            let hash = session.state_hash();
            assert!(session.view().completed);
            for _ in end..game.replay_ticks() {
                session.step(LabInput::default());
            }
            assert_eq!(session.elapsed_ticks(), end);
            assert_eq!(session.tick(), game.replay_ticks());
            assert_eq!(session.state_hash(), hash);
        }
    }

    #[test]
    fn manual_takeover_preserves_the_active_run() {
        for game in Game::ALL {
            let mut session = Session::new(game, true).unwrap();
            for _ in 0..60 {
                session.step(LabInput::default());
            }
            let before = session.state_hash();
            session.take_control();
            assert!(!session.is_replay());
            assert_eq!(before, session.state_hash());
            session.step(LabInput::default());
            assert_eq!(session.tick(), 61);
        }
    }
}
