// SPDX-License-Identifier: MPL-2.0
//! Optional two-person Hyper presence sessions, confined to this machine.
//! No socket or second skinned actor is created by the solo path.
#[path = "hyper_link/chat.rs"]
mod chat;
#[path = "hyper_link/exhibit.rs"]
mod exhibit;
#[path = "hyper_link/ping.rs"]
mod ping;
#[path = "hyper_link/room.rs"]
mod room;
use crate::hyper_actor::{ActorMode, HyperActor};
use bevy_math::{Mat4, Vec3};
use foreplay_ir::NodeId;
use foreplay_physics::expedition::Mode;
use foreplay_player::hyper::provider::{Operation, SUMMARY};
use foreplay_player::hyper::session::{CONFIRM, Command, GUEST, MIRROR_CIRCUIT, PLATE_SHIFT};
use foreplay_player::hyper::session::{CROUCH, Campaign, INTERACT, Replica, ReplicaTracker};
use foreplay_player::hyper_play::RoomQuestAction;
use room::ledger::{LIMIT, Ledger, Verdict};
use room::{Phase, ROOMS, Room, State};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use wgpu::{Device, Queue, RenderPass, TextureFormat};
use winit::keyboard::KeyCode;

const ROLES: [ActorMode; 9] = [
    ActorMode::Ground,
    ActorMode::Crouch,
    ActorMode::Jump,
    ActorMode::Fall,
    ActorMode::Land,
    ActorMode::Swim,
    ActorMode::Jetpack,
    ActorMode::Interact,
    ActorMode::Dodge,
];

fn local(game: &Campaign) -> State {
    let p = &game.player;
    let role = match p.mode {
        _ if p.jetpack_active() => 6,
        Mode::Swimming => 5,
        Mode::Vaulting => 8,
        Mode::Recovering => 4,
        Mode::Airborne if p.velocity.y > 0. => 2,
        Mode::Airborne => 3,
        _ if game.last_command.buttons & INTERACT != 0 => 7,
        _ if game.last_command.buttons & CROUCH != 0 => 1,
        _ => 0,
    };
    State::player(
        game.tick,
        p.position.to_array(),
        game.yaw,
        p.velocity.to_array(),
        role,
        game.jet,
    )
}

pub(crate) struct Link {
    pins: ping::Survey,
    sun: Vec3,
    start: Instant,
    ledger: Ledger,
    quest_inside: Vec<NodeId>,
    partner: Option<u64>,
    tracker: ReplicaTracker,
    received: u64,
    format: TextureFormat,
    samples: u32,
    archive: PathBuf,
    source: PathBuf,
    room: Option<Room>,
    begin: Option<u32>,
    look: u16,
    action: u8,
    hit: Option<KeyCode>,
    guest: Option<HyperActor>,
    visible: bool,
    distance: Option<f32>,
    notice: Option<(Duration, String)>,
    dialog: Option<String>,
}
impl Link {
    pub(crate) fn sun(&mut self, direction: Vec3) {
        self.sun = direction
    }
    pub(crate) fn new(format: TextureFormat, samples: u32, archive: &Path, root: &Path) -> Self {
        Self {
            pins: ping::Survey::default(),
            start: Instant::now(),
            sun: crate::hyper_actor::DEFAULT_SUN,
            ledger: Ledger::default(),
            quest_inside: Vec::new(),
            partner: None,
            tracker: ReplicaTracker::default(),
            received: 0,
            format,
            samples,
            archive: archive.into(),
            source: root.into(),
            room: None,
            begin: None,
            look: 0,
            action: 0,
            hit: None,
            guest: None,
            visible: false,
            distance: None,
            notice: None,
            dialog: None,
        }
    }
    pub(crate) fn menu(&mut self, host: bool, game: &Campaign) {
        self.leave();
        if host {
            self.begin = Some(game.map);
            return;
        }
        match Room::open(Operation::Browse, game.map) {
            Ok(r) => self.room = Some(r),
            Err(e) => self.dialog = Some(e.to_string()),
        }
    }
    pub(crate) fn leave(&mut self) {
        self.ping_clear();
        self.tracker = ReplicaTracker::default();
        self.hit = None;
        self.room = None;
        self.received = 0;
        self.partner = None;
        self.ledger = Ledger::default();
        self.quest_inside.clear();
        self.begin = None;
        if let Some(g) = &mut self.guest {
            g.clear_replica();
        }
        self.guest = None;
        self.distance = None;
        self.notice = None;
        self.dialog = None;
        self.visible = false;
    }
    pub(crate) fn modal(&self) -> bool {
        self.dialog.is_some()
            || self.begin.is_some()
            || self
                .room
                .as_ref()
                .is_some_and(|r| matches!(r.phase, Phase::Browse | Phase::Joining))
    }
    pub(crate) fn cursor(&mut self, xy: [f32; 2], size: [u32; 2]) {
        self.hit = None;
        let scale = crate::hyper_draw::scale(size);
        let x = (xy[0] - size[0] as f32 * 0.5) / scale + 277.;
        let y = (xy[1] - size[1] as f32 * 0.5) / scale + 176.;
        if !(20.0..534.0).contains(&x) {
            return;
        }
        if (298.0..342.0).contains(&y) {
            self.hit = if self.dialog.is_some() || self.begin.is_some() && x < 219. {
                Some(KeyCode::Enter)
            } else if self.begin.is_some() && (225.0..412.0).contains(&x) {
                Some(KeyCode::Escape)
            } else if let Some(r) = &self.room {
                if r.phase == Phase::Joining || x > 380. {
                    Some(KeyCode::Escape)
                } else if x > 201. {
                    Some(KeyCode::Enter)
                } else {
                    None
                }
            } else {
                None
            };
        } else if let Some(r) = &mut self.room
            && r.phase == Phase::Browse
        {
            for i in 0..ROOMS {
                if (y - (139. + i as f32 * 42.)).abs() < 18. {
                    r.slot = i;
                    self.hit = Some(KeyCode::Enter);
                }
            }
        }
    }
    pub(crate) fn click(&mut self, right: bool, down: bool) {
        if down
            && let Some(key) = if right {
                Some(KeyCode::Escape)
            } else {
                self.hit
            }
        {
            self.key(key);
        }
    }
    pub(crate) fn key(&mut self, k: KeyCode) -> bool {
        if !self.modal() {
            return false;
        }
        use KeyCode::*;
        if k == Escape {
            self.leave();
            return true;
        }
        if self.dialog.is_some() {
            if matches!(k, Enter | NumpadEnter) {
                self.leave()
            }
            return true;
        }
        if self.begin.is_some() && self.room.is_some() {
            return true;
        }
        if let Some(map) = self.begin {
            if matches!(k, Enter | NumpadEnter) {
                self.begin = None;
                match Room::open(Operation::Host, map) {
                    Ok(r) => {
                        self.room = Some(r);
                        self.begin = Some(map)
                    }
                    Err(e) => self.dialog = Some(e.to_string()),
                }
            }
        } else if let Some(r) = &mut self.room
            && r.phase == Phase::Browse
        {
            match k {
                ArrowDown | KeyS | Tab => r.slot = (r.slot + 1) % ROOMS,
                ArrowUp | KeyW => r.slot = (r.slot + ROOMS - 1) % ROOMS,
                Enter | NumpadEnter => {
                    r.join(self.start.elapsed());
                }
                _ => (),
            }
        }
        true
    }
    fn fail(&mut self, error: String) {
        let modal = self.modal();
        self.leave();
        if modal {
            self.dialog = Some(error)
        } else {
            self.notice = Some((self.start.elapsed(), error))
        }
    }
    /// Guest commands remain in the replay journal. The GUEST bit disables
    /// local pickup payouts until a host decision is journaled separately.
    pub(crate) fn filter(&mut self, game: &Campaign, cmd: &mut Command) {
        if let Some(r) = &self.room
            && r.phase == Phase::Host
        {
            cmd.buttons |= MIRROR_CIRCUIT;
            if let Some((_, s)) = r.latest() {
                let bits = game.play.room_pressure(Vec3::from_array(s.frame.position));
                cmd.buttons |= u32::from(bits) << PLATE_SHIFT;
            }
        }
        if self.room.as_ref().is_none_or(|r| r.phase != Phase::Guest) {
            return;
        }
        cmd.buttons |= GUEST | MIRROR_CIRCUIT;
        use foreplay_player::hyper::session::{
            ALTERNATE, BACK, BUILD, CRAFT, INVENTORY, NEXT, PREVIOUS, PROFILE, QUESTS,
        };
        if (cmd.buttons & (INTERACT | CONFIRM | ALTERNATE) != 0 || (1..=9).contains(&cmd.slot))
            && cmd.buttons & (BACK | INVENTORY | QUESTS | CRAFT | BUILD | PROFILE) == 0
            && cmd.arrival.is_none()
            && let Some(target) = game.play.room_quest_selection(
                cmd.buttons & PREVIOUS != 0,
                cmd.buttons & NEXT != 0,
                cmd.slot,
            )
        {
            let action = if cmd.buttons & ALTERNATE != 0 {
                Verdict::QuestAbandon
            } else {
                Verdict::QuestStart
            };
            self.ledger.enqueue(target, action);
            return;
        }
        if cmd.buttons & (INTERACT | CONFIRM) != 0
            && cmd.buttons & (BACK | INVENTORY | QUESTS | CRAFT | BUILD | PROFILE) == 0
            && cmd.slot == 0
            && cmd.arrival.is_none()
            && game.play.walking()
        {
            if let Some(node) = game.play.pickup_claim(game.player.position) {
                self.ledger.request(node);
            } else if let Some((node, expected)) = game.play.room_control(game.player.position) {
                self.ledger.toggle(node, expected)
            } else if let Some(node) = game.play.room_quest_contact(game.player.position) {
                self.ledger.enqueue(node, Verdict::QuestContact);
            } else if game.play.room_restricted(game.player.position) {
                self.notice = Some((
                    self.start.elapsed(),
                    "Ask the host to operate this control".into(),
                ));
            }
        }
    }
    pub(crate) fn action(&mut self, code: u8) {
        self.action = if code <= 4 { code } else { 0 }
    }
    pub(crate) fn look(&mut self, code: u16) {
        self.look = if code < 486 { code } else { 0 }
    }
    pub(crate) fn poll(&mut self, game: &mut Campaign) -> bool {
        let Some(r) = &mut self.room else {
            let _ = game.room_quest_mode(false);
            game.room_replica(None, None);
            return false;
        };
        if r.phase != Phase::Guest {
            let _ = game.room_quest_mode(false);
        }
        if r.game == 0 {
            r.game = game.room_id();
        }
        if r.map != game.map || r.game != game.room_id() {
            self.fail("Map changed    /    Left local room".into());
            return false;
        }
        let now = self.start.elapsed();
        let prev = r.phase;
        let mut state = local(game);
        state.look = self.look;
        if state.mode == 0 {
            state.mode = self.action << 4;
        }
        if prev == Phase::Host {
            state.quests = match game.play.room_quest_image() {
                Ok(image) => image,
                Err(e) => {
                    self.fail(e);
                    return false;
                }
            };
            if game.replica_triggers().next().is_some() {
                state.replicas = Some([game.replica(), self.tracker.events]);
            }
            state.fixtures = match game.play.room_fixtures() {
                Ok(v) => v,
                Err(e) => {
                    self.fail(e);
                    return false;
                }
            };
            state.progress.taken = game.play.taken_nodes().take(LIMIT + 1).collect();
            if state.progress.taken.len() > LIMIT {
                self.fail("Shared pickup limit exceeded".to_owned());
                return false;
            }
        }
        state.progress.claim = self.ledger.send;
        if let Err(e) = r.poll(now, &state) {
            self.fail(e.to_string());
            return false;
        }
        if r.phase == Phase::Host && self.begin.take().is_some() {
            return true;
        }
        let joining = prev == Phase::Joining && r.phase == Phase::Guest;
        let journal = if r.phase == Phase::Guest
            && r.received() != self.received
            && let Some((_, s)) = r.latest()
        {
            match game
                .play
                .check_room(&s.fixtures, &s.progress.taken)
                .and_then(|_| game.play.decode_room_quests(&s.quests))
            {
                Ok(journal) => Some(journal),
                Err(e) => {
                    self.fail(e);
                    return false;
                }
            }
        } else {
            None
        };
        if joining {
            let result = r
                .sample(now)
                .ok_or_else(|| "Host spawn unavailable".to_owned())
                .and_then(|s| spawn(game, &s));
            if let Err(e) = result.and_then(|_| game.room_quest_mode(true)) {
                self.leave();
                self.dialog = Some(e);
                return false;
            }
        }
        if let Some((token, remote)) = r.latest() {
            if self.partner != Some(token) {
                self.partner = Some(token);
                self.tracker = ReplicaTracker::default();
                self.ledger = Ledger::default();
                self.quest_inside.clear();
            }
            let position = Vec3::from_array(remote.frame.position);
            if r.phase == Phase::Host {
                self.tracker.observe(game, position);
                game.room_replica(None, Some((position, self.tracker.events)));
            } else if r.phase == Phase::Guest
                && let Some([host, guest]) = remote.replicas
            {
                game.room_replica(Some(guest), Some((position, host)));
            }
            let progress = &remote.progress;
            match r.phase {
                Phase::Host => {
                    let overlaps: Vec<_> = game.play.room_quest_overlaps(position).collect();
                    for &node in &overlaps {
                        if !self.quest_inside.contains(&node) {
                            let _ = game.room_quest(position, node, RoomQuestAction::Overlap);
                        }
                    }
                    self.quest_inside = overlaps;
                    // World contacts are checked again against the host's own
                    // mounted objects and this peer's latest unfiltered feet.
                    self.ledger
                        .answer(progress.claim, |node, verdict| match verdict {
                            Verdict::Toggle(expected) => {
                                game.room_control(position, node, expected).is_ok()
                            }
                            Verdict::Request => game.room_quest_pickup(position, node).is_ok(),
                            Verdict::QuestContact => game
                                .room_quest(position, node, RoomQuestAction::Contact)
                                .is_ok(),
                            Verdict::QuestStart => game
                                .room_quest(position, node, RoomQuestAction::Start)
                                .is_ok(),
                            Verdict::QuestAbandon => game
                                .room_quest(position, node, RoomQuestAction::Abandon)
                                .is_ok(),
                            _ => false,
                        });
                }
                Phase::Guest => {
                    if let Some(journal) = journal {
                        game.play.show_room_quests(Some(journal));
                    }
                    if r.received() != self.received {
                        if let Err(e) = game.room_receive(&remote.fixtures) {
                            self.fail(e);
                            return false;
                        }
                        self.received = r.received();
                    }
                    if let Some(reply) = self.ledger.settle(progress.claim) {
                        if reply.verdict == Verdict::Granted {
                            if let Err(e) = game.shared_pickup(reply.node, true) {
                                self.fail(e);
                                return false;
                            }
                        } else if reply.verdict == Verdict::Denied {
                            self.notice = Some((now, "Interaction unavailable".into()));
                        }
                    }
                    for &node in &progress.taken {
                        if !game.play.taken(node)
                            && !self.ledger.send.is_some_and(|pending| pending.node == node)
                            && let Err(e) = game.shared_pickup(node, false)
                        {
                            self.fail(e);
                            return false;
                        }
                    }
                }
                _ => (),
            }
        } else {
            self.received = 0;
            self.partner = None;
            self.tracker = ReplicaTracker::default();
            self.quest_inside.clear();
            game.room_replica(None, None);
            self.ledger = Ledger::default();
        }
        joining
    }
    pub(crate) fn peer_replica(&self) -> Option<(Vec3, Replica)> {
        let room = self.room.as_ref()?;
        let (_, state) = room.latest()?;
        let events = match room.phase {
            Phase::Guest => state.replicas?[0],
            Phase::Host => self.tracker.events,
            _ => return None,
        };
        Some((Vec3::from_array(state.frame.position), events))
    }
    pub(crate) fn prepare(&mut self, d: &Device, q: &Queue, clip: Mat4, eye: Vec3, time: f64) {
        self.visible = false;
        self.distance = None;
        let Some(s) = self
            .room
            .as_ref()
            .and_then(|r| r.sample(self.start.elapsed()))
        else {
            self.guest = None;
            return;
        };
        let feet = Vec3::from_array(s.frame.position);
        let distance = eye.distance(feet);
        self.distance = Some(distance);
        if distance > 180. {
            return;
        }
        if self.guest.is_none() {
            match HyperActor::new(d, q, self.format, self.samples, &self.archive, &self.source) {
                Ok(g) => self.guest = Some(g),
                Err(e) => {
                    self.fail(format!("Remote actor unavailable    /    {e}"));
                    return;
                }
            }
        }
        let remote_cues = self.peer_replica();
        if let Some(g) = &mut self.guest {
            if let Err(e) = g.remote_look(d, q, s.look) {
                self.fail(e);
                return;
            }
            g.sun(self.sun);
            g.mode(ROLES[(s.mode & 15) as usize]);
            g.peer_action(s.mode >> 4);
            if let Some((_, events)) = remote_cues {
                g.replica(events);
            }
            g.equip_jetpack(s.pack);
            let speed = Vec3::from_array(s.frame.linear_velocity)
                .with_y(0.)
                .length();
            g.prepare(q, clip, eye, feet, s.yaw(), speed, time);
            self.visible = true
        }
    }
    pub(crate) fn replica_cube(&self) -> Option<Mat4> {
        if !self.peer_replica()?.1.spawned() {
            return None;
        }
        self.actor()?.head_socket()
    }
    fn actor(&self) -> Option<&HyperActor> {
        self.guest.as_ref().filter(|_| self.visible)
    }
    pub(crate) fn prepare_shadow(&self, q: &Queue, sun: Mat4) {
        if let Some(a) = self.actor() {
            a.prepare_shadow(q, sun)
        }
    }
    pub(crate) fn draw_shadow(&self, pass: &mut RenderPass<'_>) {
        if let Some(a) = self.actor() {
            a.draw_shadow(pass)
        }
    }
    pub(crate) fn draw(&self, pass: &mut RenderPass<'_>) {
        if let Some(a) = self.actor() {
            a.draw(pass)
        }
    }
    pub(crate) fn paint(&self, ui: &mut egui::Ui) {
        use egui::{Align2, Color32 as C, FontId, Rect, pos2, vec2};
        let rect = ui.max_rect();
        let p = ui.painter();
        let ink = C::from_rgb(249, 246, 230);
        let muted = C::from_rgb(171, 202, 209);
        let gold = C::from_rgb(255, 199, 114);
        let slate = C::from_rgba_unmultiplied(10, 22, 33, 245);
        if !self.modal() {
            self.chat_ui(ui);
            let msg = if let Some((when, s)) = &self.notice
                && self.start.elapsed().saturating_sub(*when) < Duration::from_secs(4)
            {
                s.chars().take(62).collect()
            } else if let Some(r) = &self.room {
                let role = if r.phase == Phase::Host {
                    "Host"
                } else {
                    "Guest"
                };
                let status = self.distance.map_or_else(
                    || "Waiting for guest".to_owned(),
                    |d| format!("2 / 2    ·    {d:.0} m"),
                );
                format!("{role}    /    Room {}    /    {status}", r.slot + 1)
            } else {
                return;
            };
            let at = pos2(rect.center().x, rect.top() + 28.);
            let text = p.layout_no_wrap(msg, FontId::proportional(14.), ink);
            p.rect_filled(
                Rect::from_center_size(at, text.size() + vec2(28., 14.)),
                6.,
                slate,
            );
            p.galley(at - text.size() / 2., text, ink);
            return;
        }
        p.rect_filled(rect, 0., C::from_black_alpha(186));
        let box_rect = Rect::from_center_size(rect.center(), vec2(554., 352.));
        p.rect_filled(box_rect, 12., slate);
        let label = |x: f32, y: f32, s: &str, size: f32, c: C| {
            p.text(
                box_rect.min + vec2(x, y),
                Align2::LEFT_CENTER,
                s,
                FontId::proportional(size),
                c,
            );
        };
        label(28., 31., "LOCAL PLAY     /     THIS COMPUTER", 14., gold);
        if let Some(error) = &self.dialog {
            label(28., 77., "Could not open room", 26., ink);
            label(
                28.,
                136.,
                &error.chars().take(61).collect::<String>(),
                15.,
                muted,
            );
            label(28., 318., "Enter    /    Return to Play", 16., gold);
        } else if self.begin.is_some() {
            label(28., 77., "Host a game", 26., ink);
            for (i, s) in [
                "Choose Browse Games in another window on this computer.",
                "Share doors, switches and pressure plates with one guest.",
                "Share the quest journal. First claim wins each pickup.",
                "Return to the main menu to close the room.",
                SUMMARY,
            ]
            .iter()
            .enumerate()
            {
                label(28., 131. + i as f32 * 34., s, 16., muted)
            }
            label(
                28.,
                318.,
                "Enter    /    Open room                 Esc    /    Cancel",
                16.,
                gold,
            );
        } else if let Some(r) = &self.room {
            label(28., 70., "Browse games", 26., ink);
            label(
                28.,
                101.,
                "Same map. Joining adopts the host’s doors, lights and switches.",
                15.,
                muted,
            );
            for i in 0..ROOMS {
                let y = 139. + i as f32 * 42.;
                let focus = i == r.slot;
                let (status, color) = match r.listing(i) {
                    Some(true) => ("Full    ·    2 / 2", muted),
                    Some(false) => ("Join    ·    1 / 2", gold),
                    None => ("No host", muted),
                };
                if focus {
                    p.rect_filled(
                        Rect::from_min_size(box_rect.min + vec2(20., y - 18.), vec2(514., 36.)),
                        5.,
                        C::from_rgb(37, 66, 79),
                    );
                }
                label(
                    34.,
                    y,
                    &format!("Room {}", i + 1),
                    17.,
                    if focus { ink } else { muted },
                );
                label(368., y, status, 16., color);
            }
            let controls = if r.phase == Phase::Joining {
                "Joining…                       Esc    /    Cancel"
            } else {
                "Up / Down    ·    Select         Enter    ·    Join         Esc    ·    Back"
            };
            label(28., 318., controls, 16., gold)
        }
    }
}
fn spawn(game: &mut Campaign, s: &State) -> Result<(), String> {
    game.room_join(Vec3::from_array(s.frame.position), s.yaw(), &s.fixtures)
}

#[cfg(test)]
#[path = "hyper_link/campaign_test.rs"]
mod campaign_test;

#[cfg(test)]
#[path = "hyper_link/replica_test.rs"]
mod replica_test;
