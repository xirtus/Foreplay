// SPDX-License-Identifier: MPL-2.0
//! Mirrors the four directed BP_PlayerStart_TransferPlayerToLevel links
//! (LI_Save, Map_Save_Cave_Blockout and Map_Save_WorldPartition).
//! Only Campaign owns inventory, journal and transfer validation. A live
//! visit holds the old world, HUD and audio stay on the same device.
use super::*;
use foreplay_player::hyper::session::{ALTERNATE, BACK, CONFIRM, Transfer};
use foreplay_player::hyper_play::navigation::{color_leg, transfer_leg};

#[derive(Default)]
pub(super) struct Passage {
    pub(super) confirm: Option<Transfer>,
    home: Option<Box<(Campaign, Renderer)>>,
    pub(super) elapsed: Option<u32>,
}

impl View {
    pub(super) fn walk_tick(&self) -> u32 {
        self.passage.elapsed.unwrap_or(self.game.tick)
    }
    /// Exercise live keyboard paths independently of the recorded crossing
    /// commands. Use the gallery's isolated slot directory, never user saves.
    pub(super) fn verify_live_gates(&mut self) -> Result<(), String> {
        use KeyCode::*;
        if self.slots.local.is_none()
            || self.game.visiting()
            || self.passage.home.is_some()
            || self.tour.is_some()
        {
            return Err("Live gate test requires an isolated completed walk".into());
        }
        let key = |v: &mut Self, k| -> Result<(), String> {
            v.input(k, true)?;
            v.input(k, false)
        };
        self.simulate(1. / 120.)?;
        if self.game.tick != self.walk_tick() {
            return Err("Walk clock did not release".into());
        }
        let first = self.game.digest();
        key(self, F5)?;
        for map in [8872, 8873] {
            transfer_leg(&mut self.game, map, |_, _| {})?;
            let gate = (self.game.tick, self.game.digest());
            key(self, KeyE)?;
            if self.passage.confirm.is_none() {
                return Err("Missing door prompt".into());
            }
            for k in [KeyW, KeyM, F5, F9, Tab] {
                key(self, k)?;
                self.simulate(0.1)?;
            }
            key(self, Escape)?;
            if self.passage.confirm.is_some()
                || (self.game.tick, self.game.digest()) != gate
                || self.page != Page::Game
            {
                return Err("Live cancel advanced the gate".into());
            }
            key(self, KeyE)?;
            key(self, Enter)?;
            if self.game.map != map || !self.game.visiting() || self.passage.home.is_none() {
                return Err("Live door did not deliver player".into());
            }
            let away = self.game.digest();
            for k in [KeyM, F5, F9, F8, F2] {
                key(self, k)?;
            }
            if away != self.game.digest()
                || self.page != Page::Game
                || self.passage.return_hint(&self.game).is_none()
            {
                return Err("Visit allowed a competing transition".into());
            }
            transfer_leg(&mut self.game, 8875, |_, _| {})?;
            key(self, KeyE)?;
            key(self, NumpadEnter)?;
            if self.game.map != self.project.showcase
                || self.game.tick != gate.0
                || self.game.visiting()
                || self.passage.home.is_some()
            {
                return Err("Live crossing did not restore the island".into());
            }
        }
        key(self, F9)?;
        if self.game.digest() != first
            || self.passage.elapsed.is_some()
            || self.game.tick != self.walk_tick()
        {
            return Err("Reload did not restore the post-walk island".into());
        }
        println!(
            "Verified live cancellation, modal input, both return doors and F5/F9 save restoration"
        );
        Ok(())
    }
    fn confirm_gate(&mut self) -> Result<(), String> {
        let gate = self.passage.confirm.take().ok_or("No transfer selected")?;
        if self.renderer.link.connected() || self.game.transfer_target() != Some(gate) {
            return Err("The door is no longer in reach".into());
        }
        if let Some(home) = self.passage.home.as_mut() {
            // Both tickets and all carried quantities must validate before
            // the original world or its renderer can be exchanged.
            home.0.return_transfer(&self.game)?;
            let mut parked = self.passage.home.take().unwrap();
            self.renderer.swap_interface(&mut parked.1);
            self.game = parked.0;
            self.renderer = ViewSlot::new(parked.1);
        } else {
            let game = self.game.open_transfer(&self.project)?;
            let (d, q, fmt) = &self.scene_device;
            let mut next =
                Renderer::new(d, q, *fmt, &self.config.archive, &self.config.root, &game)?;
            next.sky
                .configure(&self.config.time, self.config.weather.as_deref())?;
            self.renderer.swap_interface(&mut next);
            self.passage.home = Some(Box::new((
                std::mem::replace(&mut self.game, game),
                std::mem::replace(&mut self.renderer, ViewSlot::new(next)).into_inner(),
            )));
        }
        self.notice = None;
        self.renderer.follow = None;
        self.renderer.link.ping_clear();
        self.keys.clear();
        self.right_drag = false;
        self.cursor = None;
        self.hit = None;
        self.body_request = None;
        self.sync_body(true);
        self.last = Instant::now();
        if let Some(sound) = &mut self.sound {
            sound.reset();
            sound.click()
        }
        Ok(())
    }
    fn ask_gate(&mut self, gate: Transfer) {
        self.keys.clear();
        self.right_drag = false;
        self.gestures.cancel();
        self.renderer.link.ping_cancel();
        self.passage.confirm = Some(gate);
        self.notice = None;
        if let Some(sound) = &mut self.sound {
            sound.click()
        }
    }
    // Modal key handling lives before the main gameplay bindings. Escape
    // cancels the request, without a simulated step in either world.
    pub(super) fn gate_input(&mut self, k: KeyCode) -> bool {
        use KeyCode::*;
        if self.page != Page::Game || self.renderer.link.connected() {
            return false;
        }
        if self.passage.confirm.is_some() {
            if matches!(k, Escape | Backspace | Enter | NumpadEnter) {
                self.take_control();
                if matches!(k, Enter | NumpadEnter) {
                    if let Err(e) = self.confirm_gate() {
                        self.tell(e);
                    }
                } else {
                    self.passage.confirm = None;
                }
                self.dt = 0.;
                self.last = Instant::now();
            }
            return true;
        }
        if k == KeyE
            && !self.inspect.active()
            && !self.gestures.active()
            && let Some(gate) = self.game.transfer_target()
        {
            self.take_control();
            self.ask_gate(gate);
            self.dt = 0.;
            return true;
        }
        if self.game.visiting() && matches!(k, KeyM | F5 | F9 | F8 | F2) {
            self.tell("Return through the door to save, load or travel");
            return true;
        }
        false
    }
    /// The input tape has one monotonic clock. Each mounted scene has a
    /// separate tick counter that stops while it is parked or in the dialog.
    pub(super) fn step_gate(&mut self, cmd: Command) -> Result<bool, String> {
        if !self.tour.as_ref().is_some_and(|t| t.mode == Walk::Portals) {
            self.passage.elapsed = None;
            return Ok(false);
        }
        *self.passage.elapsed.get_or_insert(0) += 1;
        if self.passage.confirm.is_some() {
            match cmd.buttons {
                CONFIRM => self.confirm_gate()?,
                BACK => self.passage.confirm = None,
                0 => {}
                _ => return Err("Unexpected command during confirmation".into()),
            }
            return Ok(true);
        }
        if cmd.buttons == ALTERNATE {
            self.ask_gate(self.game.transfer_target().ok_or("Missed transfer zone")?);
            return Ok(true);
        }
        Ok(false)
    }
}

impl Passage {
    pub(super) fn panel(&self, ui: &egui::Ui) {
        let Some(gate) = self.confirm else { return };
        let bounds = ui.max_rect();
        let mid = bounds.center();
        let s = (bounds.width() / 780.).min(bounds.height() / 400.).min(1.);
        let p = ui.painter();
        let bg = Color32::from_rgb(10, 22, 30);
        let cream = Color32::from_rgb(248, 246, 233);
        let soft = Color32::from_rgb(174, 196, 203);
        let gold = Color32::from_rgb(248, 202, 131);
        let draw = |y: f32, text: &str, n: f32, ink| {
            let face = if n > 23. { "Coast Display" } else { "Coast" };
            let font = FontId::new(n * s, FontFamily::Name(face.into()));
            p.text(
                mid + vec2(0., y * s),
                Align2::CENTER_CENTER,
                text,
                font,
                ink,
            );
        };
        p.rect_filled(bounds, 0., Color32::from_black_alpha(128));
        p.rect_filled(Rect::from_center_size(mid, vec2(575., 268.) * s), 15., bg);
        draw(-92., "T R A V E L", 13., gold);
        draw(-45., gate.label, 34., cream);
        draw(
            4.,
            if gate.destination == 8875 {
                "Bring your inventory back to the island."
            } else {
                "Your pack travels with you. Save after you return."
            },
            18.,
            soft,
        );
        p.line_segment(
            [mid + vec2(-249., 47.) * s, mid + vec2(249., 47.) * s],
            (1., Color32::from_white_alpha(45)),
        );
        draw(
            86.,
            "Enter    Travel             Esc    Stay here",
            17.,
            gold,
        );
    }
    pub(super) fn return_hint(&self, c: &Campaign) -> Option<String> {
        if self.home.is_none() {
            return None;
        }
        let gate = c.transfer_point(8875)?;
        let delta = gate - c.player.position;
        let d = delta.x.atan2(-delta.z) - c.player.yaw;
        let pointing = if d.cos() > 0.92 {
            "ahead"
        } else if d.cos() < -0.75 {
            "behind"
        } else if d.sin() > 0. {
            "right"
        } else {
            "left"
        };
        Some(format!(
            "Return door    {:.0} m   ·   {pointing}",
            delta.length()
        ))
    }
}

fn stage(t: &mut Tour, c: &Campaign, label: &str) {
    t.stages
        .push((t.tape.len() as u32, label.to_string(), c.digest()));
}
fn leg(t: &mut Tour, c: &mut Campaign, destination: Option<u32>) -> Result<(), String> {
    let base = c.tick;
    let offset = t.tape.len() as u32;
    let mark = |x: &Campaign, label: &str| {
        t.stages
            .push((offset + x.tick - base, label.to_owned(), x.digest()))
    };
    let part = if let Some(map) = destination {
        transfer_leg(c, map, mark)?
    } else {
        color_leg(c, mark)?
    };
    if part
        .iter()
        .any(|x| x.arrival.is_some() || x.buttons == ALTERNATE)
        || c.tick - base != part.len() as u32
    {
        return Err("Unexpected action in transfer leg".into());
    }
    t.tape.extend(part);
    Ok(())
}
fn button(t: &mut Tour, buttons: u32) {
    t.tape.push(Command {
        buttons,
        ..Default::default()
    })
}
fn wait_menu(t: &mut Tour, count: usize) {
    t.tape.resize(t.tape.len() + count, Command::default())
}
fn idle(t: &mut Tour, c: &mut Campaign, count: u32) -> Result<(), String> {
    for _ in 0..count {
        c.step(Command::default())?;
        button(t, 0);
    }
    Ok(())
}
pub(super) fn record(home: &mut Campaign, project: &Project) -> Result<Tour, String> {
    if home.arrival().level != 8875 || home.tick != 0 {
        return Err("Start at LI_Save".into());
    }
    let mut t = Tour {
        mode: Walk::Portals,
        tape: Vec::new(),
        stages: Vec::new(),
    };
    stage(&mut t, home, "portals-start");
    for (map, prefix) in [(8872, "cave"), (8873, "partition")] {
        leg(&mut t, home, Some(map))?;
        if map == 8872 {
            button(&mut t, ALTERNATE);
            stage(&mut t, home, "cave-request");
            wait_menu(&mut t, 104);
            button(&mut t, BACK);
            stage(&mut t, home, "stay");
            idle(&mut t, home, 65)?;
        }
        button(&mut t, ALTERNATE);
        stage(&mut t, home, &format!("{prefix}-confirm"));
        wait_menu(&mut t, 127);
        let mut away = home.open_transfer(project)?;
        button(&mut t, CONFIRM);
        stage(&mut t, &away, &format!("{prefix}-arrival"));
        leg(&mut t, &mut away, None)?;
        leg(&mut t, &mut away, Some(8875))?;
        button(&mut t, ALTERNATE);
        stage(&mut t, &away, &format!("{prefix}-leave"));
        wait_menu(&mut t, 106);
        home.return_transfer(&away)?;
        button(&mut t, CONFIRM);
        stage(&mut t, home, &format!("{prefix}-home"));
        idle(&mut t, home, 124)?;
    }
    let pad = (4 - t.tape.len() as u32 % 4) % 4;
    idle(&mut t, home, pad)?;
    stage(&mut t, home, "end");
    Ok(t)
}
