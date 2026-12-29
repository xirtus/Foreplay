// SPDX-License-Identifier: MPL-2.0
//! Keyboard control, timing and offscreen replay for the coastal trials.
use crate::showcase_draw::Graphics;
use bevy_math::Vec3;
use foreplay_player::{
    PlayerRuntime,
    showcase::{Game, Session, TrialResult, api::LabInput, verify_game},
};
use std::{collections::HashSet, path::Path, time::Instant};
use winit::keyboard::KeyCode;

#[derive(Debug)]
struct Controls {
    session: Session,
    held: HashSet<KeyCode>,
    // A press released before the next 120 Hz tick still gets one sample.
    taps: HashSet<KeyCode>,
    paused: bool,
    accumulator: f64,
}

impl Controls {
    fn new(game: Game, replay: bool) -> Result<Self, String> {
        Ok(Self {
            session: Session::new(game, replay)?,
            held: HashSet::new(),
            taps: HashSet::new(),
            paused: false,
            accumulator: 0.0,
        })
    }

    fn restart(&mut self, game: Game, replay: bool) -> Result<(), String> {
        use KeyCode::*;
        self.session = Session::new(game, replay)?;
        self.paused = false;
        self.accumulator = 0.;
        self.taps.clear();
        // winit filters repeated key-down events. Keep directional holds
        // through a retry, but never carry a trick or cast into a new run.
        self.held
            .retain(|k| !replay && matches!(k, KeyW | KeyA | KeyS | KeyD | KeyE | KeyQ));
        Ok(())
    }

    fn clear_taps(&mut self) {
        self.taps.clear();
        // A held key awaiting its first tick must not steal a paused replay.
        if self.session.is_replay() {
            self.held.clear();
        }
    }

    fn focus_lost(&mut self) {
        self.held.clear();
        self.taps.clear();
        if !self.session.is_replay() {
            self.paused = true;
        }
    }

    fn key(&mut self, code: KeyCode, pressed: bool) -> Result<(), String> {
        use KeyCode::*;
        if !pressed {
            self.held.remove(&code);
            return Ok(());
        }
        let game = self.session.game();
        match code {
            KeyP => {
                self.paused = !self.paused;
                self.clear_taps();
            }
            KeyR | KeyT => return self.restart(game, code == KeyT),
            Digit1 => return self.restart(Game::Adventure, false),
            Digit2 => return self.restart(Game::Driving, false),
            Digit3 => return self.restart(Game::Skating, false),
            Digit4 => return self.restart(Game::Flying, false),
            Digit5 => return self.restart(Game::Hyper, false),
            KeyB | F5 => {
                let label =
                    match Session::save_slot(game).and_then(|slot| self.session.save_to(&slot)) {
                        Ok(n) => format!("Checkpoint {n} saved"),
                        Err(e) => format!("Save failed   {e}"),
                    };
                self.session.announce(label);
            }
            KeyL | F9 => {
                match Session::save_slot(game).and_then(|slot| Session::load_from(game, &slot)) {
                    Ok(restored) => {
                        self.session = restored;
                        self.held.clear();
                        self.taps.clear();
                        self.paused = false;
                        self.accumulator = 0.;
                    }
                    Err(e) => self.session.announce(format!("Load failed   {e}")),
                }
            }
            _ if self.paused => {}
            _ => {
                // A key with no function in this game must not take over a replay.
                let active = match code {
                    KeyW | KeyA | KeyD | Space => true,
                    KeyS | ShiftLeft | ShiftRight => game != Game::Flying,
                    KeyF => matches!(game, Game::Adventure | Game::Skating | Game::Hyper),
                    KeyE | KeyQ => matches!(game, Game::Flying | Game::Hyper),
                    KeyG => matches!(game, Game::Adventure | Game::Hyper),
                    KeyZ | KeyN | KeyC | KeyY | KeyV | KeyX | KeyI | KeyJ | KeyK | KeyH | KeyO
                    | ArrowLeft | ArrowRight | ArrowUp | ArrowDown | Digit6 => game == Game::Hyper,
                    _ => false,
                };
                if active && self.held.insert(code) {
                    self.taps.insert(code);
                }
            }
        }
        Ok(())
    }

    fn step(&mut self, seconds: f64) {
        use KeyCode::*;
        if self.paused {
            return;
        }
        self.accumulator += 120.0 * seconds.clamp(0.0, 0.1);
        while self.accumulator >= 1.0 {
            // Commit takeover when the press actually reaches the simulation.
            // A focus change or pause before this tick can cancel a short tap.
            if self.session.is_replay() && !self.taps.is_empty() {
                self.session.take_control();
            }
            let down = |k| self.held.contains(&k) || self.taps.contains(&k);
            let axis = |a, b| f32::from(u8::from(down(a))) - f32::from(u8::from(down(b)));
            use foreplay_player::showcase::beacon::keys::*;
            let expedition = self.session.game() == Game::Hyper;
            let pulse = |k| self.taps.contains(&k);
            let buttons = if expedition {
                [
                    (KeyC, JUMP),
                    (KeyY, VAULT),
                    (KeyN, MOUNT),
                    (KeyV, CAMERA),
                    (KeyX, CLASS),
                    (KeyH, CHART),
                    (KeyI, PACK),
                    (KeyJ, JOURNAL),
                    (KeyK, SKILL),
                    (Digit6, TONIC),
                    (KeyO, CALL),
                ]
                .into_iter()
                .filter(|(key, _)| pulse(*key))
                .map(|(_, action)| action)
                .chain(
                    [
                        (ArrowLeft, LEFT),
                        (ArrowRight, RIGHT),
                        (ArrowUp, UP),
                        (ArrowDown, DOWN),
                        (KeyZ, SPRINT),
                    ]
                    .into_iter()
                    .filter(|(key, _)| down(*key))
                    .map(|(_, action)| action),
                )
                .fold(0, |a, b| a | b)
            } else {
                0
            };
            self.session.step(LabInput {
                buttons,
                forward: axis(KeyW, KeyS),
                right: axis(KeyD, KeyA),
                lift: if expedition {
                    f32::from(u8::from(pulse(KeyE))) - f32::from(u8::from(pulse(KeyQ)))
                } else {
                    axis(KeyE, KeyQ)
                },
                primary: down(Space),
                secondary: down(KeyF),
                modifier: down(ShiftLeft) || down(ShiftRight),
                interact: if expedition { pulse(KeyG) } else { down(KeyG) },
            });
            self.taps.clear();
            self.accumulator -= 1.;
        }
    }
}

/// The chooser previews a separate frozen replay. Browsing cannot consume
/// a tick, a keypress or a retry from the player's current run.
struct Chooser {
    scene: Session,
    time: f32,
}
impl Chooser {
    fn new(game: Game) -> Result<Self, String> {
        let mut scene = Session::new(game, true)?;
        let tick = match game {
            Game::Hyper => 72,
            Game::Adventure => 68,
            Game::Driving => 330,
            Game::Skating => 170,
            Game::Flying => 882,
        };
        for _ in 0..tick {
            scene.step(LabInput::default());
        }
        Ok(Self { scene, time: 0. })
    }
    fn select(&mut self, key: KeyCode) -> Result<(), String> {
        use KeyCode::*;
        let i = Game::ALL
            .iter()
            .position(|g| *g == self.scene.game())
            .unwrap();
        let next = match key {
            ArrowLeft | ArrowUp => (i + Game::ALL.len() - 1) % Game::ALL.len(),
            ArrowRight | ArrowDown => (i + 1) % Game::ALL.len(),
            Digit1 => 0,
            Digit2 => 1,
            Digit3 => 2,
            Digit4 => 3,
            Digit5 => 4,
            _ => i,
        };
        if i != next {
            *self = Self::new(Game::ALL[next])?;
        }
        Ok(())
    }
}

pub(crate) struct ShowcaseView {
    chooser: Option<Chooser>,
    audio: crate::showcase_audio::TrialSound,
    controls: Controls,
    graphics: Graphics,
    last: Instant,
    last_focus: Vec3,
    movement: f32,
}

impl ShowcaseView {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        game: Game,
        replay: bool,
        chooser: bool,
        mute: bool,
    ) -> Result<Self, String> {
        let controls = Controls::new(game, replay)?;
        let last_focus = controls.session.view().focus;
        let mut graphics = Graphics::new(device, queue, format)?;
        graphics.muted = mute;
        Ok(Self {
            audio: crate::showcase_audio::TrialSound::new(),
            chooser: if chooser {
                Some(Chooser::new(game)?)
            } else {
                None
            },
            graphics,
            controls,
            last: Instant::now(),
            last_focus,
            movement: 0.,
        })
    }
    pub fn key(&mut self, code: KeyCode, pressed: bool) -> Result<(), String> {
        if pressed && code == KeyCode::Tab {
            self.chooser = if self.chooser.is_some() {
                None
            } else {
                Some(Chooser::new(self.controls.session.game())?)
            };
            self.controls.held.clear();
            self.controls.taps.clear();
            self.last = Instant::now();
            return Ok(());
        }
        if pressed && code == KeyCode::KeyU {
            self.graphics.muted = !self.graphics.muted;
            self.audio = crate::showcase_audio::TrialSound::new();
            return Ok(());
        }
        let hud = if self.controls.session.game() == Game::Hyper {
            KeyCode::F1
        } else {
            KeyCode::KeyH
        };
        if pressed && code == hud && self.chooser.is_none() {
            self.graphics.hidden = !self.graphics.hidden;
            return Ok(());
        }
        if code == KeyCode::KeyM {
            if pressed {
                self.graphics.switch_style();
            }
            return Ok(());
        }
        let selected = self
            .chooser
            .as_ref()
            .map_or(self.controls.session.game(), |m| m.scene.game());
        if code == KeyCode::KeyV && selected == Game::Driving {
            if pressed {
                self.graphics.switch_vehicle();
            }
            return Ok(());
        }
        if let Some(m) = &mut self.chooser {
            if !pressed {
                return Ok(());
            }
            if matches!(
                code,
                KeyCode::Enter | KeyCode::NumpadEnter | KeyCode::KeyT | KeyCode::Space
            ) {
                self.controls.restart(selected, code == KeyCode::KeyT)?;
                self.audio = crate::showcase_audio::TrialSound::new();
                self.chooser = None;
                self.last_focus = self.controls.session.view().focus;
                self.movement = 0.;
                self.last = Instant::now();
            } else {
                m.select(code)?;
            }
            return Ok(());
        }
        self.controls.key(code, pressed)?;
        if pressed
            && matches!(
                code,
                KeyCode::KeyR
                    | KeyCode::KeyT
                    | KeyCode::Digit1
                    | KeyCode::Digit2
                    | KeyCode::Digit3
                    | KeyCode::Digit4
                    | KeyCode::Digit5
                    | KeyCode::F9
                    | KeyCode::KeyL
                    | KeyCode::F5
                    | KeyCode::KeyB
            )
        {
            self.audio = crate::showcase_audio::TrialSound::new();
            self.last_focus = self.controls.session.view().focus;
            self.movement = 0.;
            self.last = Instant::now();
        } else if pressed && code == KeyCode::KeyP {
            self.last = Instant::now();
        }
        Ok(())
    }
    pub fn focus_lost(&mut self) {
        self.controls.focus_lost();
    }
    pub fn draw(&mut self, runtime: &PlayerRuntime, target: &wgpu::Texture) -> Result<(), String> {
        let now = Instant::now();
        let dt = now.duration_since(self.last).as_secs_f64().min(0.1);
        self.last = now;
        let live = self.chooser.is_none() && !self.controls.paused && !runtime.is_paused();
        let before = self.controls.session.tick();
        if let Some(m) = &mut self.chooser {
            m.time += dt as f32;
        } else if live {
            self.controls.step(dt);
        } else {
            self.controls.clear_taps();
        }
        let session = self
            .chooser
            .as_ref()
            .map_or(&self.controls.session, |m| &m.scene);
        let view = session.view();
        if live {
            let ticks = session.tick().saturating_sub(before);
            if ticks > 0 {
                let speed = view.focus.distance(self.last_focus) * 120. / ticks as f32;
                let motion = (speed / 3.5).min(1.);
                self.movement += (motion - self.movement) * (ticks as f32 * 14. / 120.).min(1.);
                self.last_focus = view.focus;
                if !self.graphics.muted {
                    self.audio
                        .push(&runtime.audio_driver, session, &view, speed);
                }
            } else if view.completed || view.failed {
                self.movement = 0.;
            }
        }
        let device = runtime
            .render_device
            .device()
            .ok_or("missing trial device")?;
        let queue = runtime.render_device.queue().ok_or("missing trial queue")?;
        self.graphics.selecting = self.chooser.as_ref().map(|m| m.time);
        self.graphics.draw(
            device,
            queue,
            target,
            crate::showcase_draw::Frame {
                session,
                view: &view,
                paused: self.controls.paused || runtime.is_paused(),
                motion: if self.chooser.is_some() {
                    0.
                } else {
                    self.movement
                },
            },
        )
    }
}

pub(crate) fn verify(directory: Option<&Path>) -> Result<(), String> {
    let results = Game::ALL
        .into_iter()
        .map(verify_game)
        .collect::<Result<Vec<TrialResult>, _>>()?;
    for result in &results {
        println!(
            "{} at tick {} · {} · trace {}",
            result.game, result.completion_tick, result.outcome, result.trace_hash
        );
    }
    if let Some(dir) = directory {
        if dir.exists() {
            return Err(format!(
                "Choose a new gallery directory. {} already exists",
                dir.display()
            ));
        }
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
        crate::showcase_draw::report_adapter(&gpu);
        let device = gpu.device().ok_or("no GPU available for trial gallery")?;
        let queue = gpu.queue().ok_or("no GPU queue")?;
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut graphics = Graphics::new(device, queue, format)?;
        for (game, tick) in [
            (Game::Adventure, 205),
            (Game::Driving, 430),
            (Game::Skating, 216),
            (Game::Flying, 1110),
            (Game::Hyper, 92),
        ] {
            if game == Game::Adventure {
                graphics.selecting = Some(0.);
                crate::showcase_draw::capture(
                    &mut graphics,
                    device,
                    queue,
                    &Chooser::new(game)?.scene,
                    &dir.join("trials.png"),
                )?;
                graphics.selecting = None;
            }
            let mut session = Session::new(game, true)?;
            for _ in 0..tick {
                session.step(LabInput::default());
            }
            let mut frame = |session: &Session, suffix: &str| -> Result<(), String> {
                crate::showcase_draw::capture(
                    &mut graphics,
                    device,
                    queue,
                    session,
                    &dir.join(format!("{}{suffix}.png", game.id())),
                )
            };
            frame(&session, "")?;
            for _ in session.tick()..game.replay_ticks() {
                session.step(LabInput::default());
            }
            frame(&session, "-finish")?;
        }
        let json = serde_json::to_string_pretty(&results).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("results.json"), json + "\n").map_err(|e| e.to_string())?;
        println!(
            "Saved the chooser, 10 GPU frames and replay results to {}",
            dir.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use KeyCode::*;

    fn tap(c: &mut Controls, k: KeyCode) {
        c.key(k, true).unwrap();
        c.key(k, false).unwrap();
    }

    // Advance a keyboard run in 60 Hz display frames. Events arrive through
    // the same key handler as the window, without consulting trial scripts.
    fn frames(c: &mut Controls, n: u32) {
        for _ in 0..n {
            c.step(1. / 60.);
        }
    }

    fn won(c: &Controls) {
        let view = c.session.view();
        assert!(!c.session.is_replay());
        assert!(
            view.completed && !view.failed,
            "{}: {}",
            view.objective,
            view.status
        );
    }

    #[test]
    fn released_between_draws_consumes_exactly_one_tick() {
        let mut tap_run = Controls::new(Game::Adventure, false).unwrap();
        let mut one_tick = Controls::new(Game::Adventure, false).unwrap();
        tap(&mut tap_run, KeyW);
        tap_run.step(1. / 240.);
        assert_eq!(tap_run.session.tick(), 0);
        tap_run.step(11. / 240.);
        one_tick.key(KeyW, true).unwrap();
        one_tick.step(1. / 120.);
        one_tick.key(KeyW, false).unwrap();
        one_tick.step(5. / 120.);
        assert_eq!(tap_run.session.tick(), 6);
        assert_eq!(tap_run.session.state_hash(), one_tick.session.state_hash());
        let mut idle = Controls::new(Game::Adventure, false).unwrap();
        frames(&mut idle, 3);
        assert_ne!(tap_run.session.state_hash(), idle.session.state_hash());
    }

    #[test]
    fn retry_and_hot_switch_preserve_movement_without_stale_actions() {
        let mut c = Controls::new(Game::Adventure, false).unwrap();
        c.key(KeyW, true).unwrap();
        for (k, game) in [Digit1, Digit2, Digit3, Digit4, Digit5]
            .into_iter()
            .zip(Game::ALL)
        {
            for key in [k, KeyR] {
                c.key(Space, true).unwrap();
                tap(&mut c, KeyA);
                tap(&mut c, key);
                assert!(!c.held.contains(&Space));
                c.key(Space, false).unwrap();
                assert_eq!(c.session.game(), game);
                assert_eq!(c.session.tick(), 0);
                let mut fresh = Controls::new(game, false).unwrap();
                fresh.key(KeyW, true).unwrap();
                frames(&mut c, 30);
                frames(&mut fresh, 30);
                assert_eq!(c.session.state_hash(), fresh.session.state_hash());
            }
        }
    }

    #[test]
    fn replay_ignores_old_holds_inactive_keys_and_paused_taps() {
        let mut c = Controls::new(Game::Flying, false).unwrap();
        c.key(KeyW, true).unwrap();
        tap(&mut c, KeyT);
        let mut clean = Controls::new(Game::Flying, true).unwrap();
        frames(&mut c, 2);
        assert!(c.session.is_replay());
        c.key(KeyW, false).unwrap();
        tap(&mut c, KeyG);
        frames(&mut c, 1);
        assert!(c.session.is_replay());
        tap(&mut c, KeyA);
        c.key(KeyW, true).unwrap();
        tap(&mut c, KeyP);
        tap(&mut c, KeyD);
        c.step(0.1);
        assert_eq!(c.session.tick(), 6);
        tap(&mut c, KeyP);
        frames(&mut c, 1);
        assert!(c.session.is_replay());
        c.key(KeyW, false).unwrap();
        tap(&mut c, KeyE);
        c.focus_lost();
        frames(&mut c, 2);
        clean.step(0.1);
        assert!(c.session.is_replay());
        assert_eq!(c.session.tick(), 12);
        assert_eq!(c.session.state_hash(), clean.session.state_hash());
        tap(&mut c, KeyQ);
        frames(&mut c, 1);
        assert!(!c.session.is_replay());
        assert_eq!(c.session.tick(), 14);
        c.key(KeyW, true).unwrap();
        c.focus_lost();
        c.step(0.1);
        assert!(c.paused && c.held.is_empty() && c.taps.is_empty());
        assert_eq!(c.session.tick(), 14);
    }

    #[test]
    fn keyboard_cast_pulse_collect_and_plant() {
        let mut c = Controls::new(Game::Adventure, false).unwrap();
        tap(&mut c, KeyF);
        frames(&mut c, 1);
        assert!(c.session.view().status.contains("Mana 15"));
        c.key(Space, true).unwrap();
        c.key(KeyG, true).unwrap();
        // Approach each wisp down the garden path, staying in reach while
        // Pulse recharges. Walk over the drops before moving to the well.
        for (steps, seeds) in [(55, 1), (100, 2)] {
            c.key(KeyW, true).unwrap();
            frames(&mut c, steps);
            c.key(KeyW, false).unwrap();
            frames(&mut c, 130);
            let v = c.session.view();
            assert!(
                v.status.contains(&format!("Seeds {seeds}/2")),
                "{}",
                v.status
            );
        }
        c.key(Space, false).unwrap();
        c.key(KeyW, true).unwrap();
        frames(&mut c, 80);
        won(&c);
    }

    #[test]
    fn keyboard_skate_taps_bank_both_flips() {
        let mut c = Controls::new(Game::Skating, false).unwrap();
        c.key(KeyW, true).unwrap();
        frames(&mut c, 45);
        tap(&mut c, Space);
        frames(&mut c, 60);
        tap(&mut c, KeyF);
        frames(&mut c, 105);
        tap(&mut c, KeyF);
        frames(&mut c, 170);
        won(&c);
        assert!(c.session.view().status.contains("1960"));
    }

    #[test]
    fn keyboard_steer_and_park() {
        let mut c = Controls::new(Game::Driving, false).unwrap();
        c.key(KeyW, true).unwrap();
        // Right around the barrier, left and right between the gates.
        for (straight, key, turn) in [(83, KeyD, 42), (20, KeyA, 85), (30, KeyD, 50)] {
            frames(&mut c, straight);
            c.key(key, true).unwrap();
            frames(&mut c, turn);
            c.key(key, false).unwrap();
        }
        frames(&mut c, 115);
        c.key(KeyW, false).unwrap();
        c.key(Space, true).unwrap();
        frames(&mut c, 150);
        won(&c);
    }

    #[test]
    fn keyboard_takeoff_bank_descend_and_brake() {
        let mut c = Controls::new(Game::Flying, false).unwrap();
        c.key(KeyW, true).unwrap();
        c.key(KeyE, true).unwrap();
        frames(&mut c, 310);
        c.key(KeyD, true).unwrap();
        frames(&mut c, 65);
        c.key(KeyD, false).unwrap();
        frames(&mut c, 40);
        c.key(KeyA, true).unwrap();
        frames(&mut c, 5);
        c.key(KeyE, false).unwrap();
        frames(&mut c, 84);
        c.key(KeyA, false).unwrap();
        frames(&mut c, 126);
        c.key(KeyQ, true).unwrap();
        frames(&mut c, 210);
        c.key(KeyQ, false).unwrap();
        frames(&mut c, 60);
        c.key(KeyW, false).unwrap();
        c.key(Space, true).unwrap();
        frames(&mut c, 300);
        won(&c);
    }
}

#[test]
fn choosing_courses_does_not_advance_an_existing_session() {
    let mut c = Controls::new(Game::Adventure, true).unwrap();
    c.step(0.067);
    let expected = (c.session.tick(), c.session.state_hash());
    let mut menu = Chooser::new(c.session.game()).unwrap();
    for (k, game) in [
        (KeyCode::ArrowUp, Game::Hyper),
        (KeyCode::ArrowRight, Game::Adventure),
        (KeyCode::Digit2, Game::Driving),
        (KeyCode::Digit3, Game::Skating),
        (KeyCode::Digit4, Game::Flying),
    ] {
        menu.select(k).unwrap();
        assert_eq!(menu.scene.game(), game);
        assert!(menu.scene.is_replay());
        assert!(menu.scene.elapsed_ticks() > 0);
        assert!(!menu.scene.view().failed);
        assert_eq!(expected, (c.session.tick(), c.session.state_hash()));
    }
}
