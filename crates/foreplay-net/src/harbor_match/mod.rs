// SPDX-License-Identifier: MPL-2.0
//! Harbor relay. An authoritative local game at 20 Hz with an in-process
//! transport and a deterministic, bounded snapshot codec. See
//! docs/ports/hyper-gamedev-suite/session.md for source contracts and limits.

use crate::{InviteRelayDirectory, LobbySession, LobbyState, MAX_PLAYERS, PlayerRole};
use foreplay_platform::{HostTarget, PacketSlot, PreallocatedPacketRing, ZeroCopyPacketRing};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};
mod wire;

pub const HZ: u32 = 20;
pub const BEACON: i8 = 10;
pub const WIN: u8 = 3;
const TIMEOUT: u64 = HZ as u64 * 60;
pub type Id = u16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Capacity,
    Invite,
    Name,
    Closed,
    Busy,
    Wire,
    Transport,
    Diverged,
}

/// No source ID on the wire. The input ring supplies the identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Ready(bool),
    Start,
    Step(i8),
    Say(String),
    Found(String),
    Invite(Id),
    Accept,
    LeaveGuild,
    Transfer(Id),
    Expel(Id),
    Kick(Id),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Waiting,
    Countdown(u32),
    Racing(u64),
    Finished(Id),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Player {
    pub id: Id,
    pub name: String,
    pub team: u8,
    pub online: bool,
    pub ready: bool,
    pub member: bool,
    pub invited: bool,
    pub position: i8,
    pub score: u8,
    pub denied: u32,
}
impl Player {
    pub fn goal(&self) -> i8 {
        if self.score.is_multiple_of(2) {
            BEACON
        } else {
            -BEACON
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Guild {
    pub name: String,
    pub leader: Id,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Snapshot {
    pub frame: u64,
    pub phase: Phase,
    pub host: Option<Id>,
    pub players: Vec<Player>,
    pub guild: Option<Guild>,
    /// The four most recent messages, oldest first. Names are captured at send time.
    pub messages: Vec<(String, String)>,
}

impl Snapshot {
    pub fn player(&self, id: Id) -> Option<&Player> {
        self.players.iter().find(|p| p.id == id)
    }
}

#[derive(Debug)]
struct Link {
    input: PreallocatedPacketRing,
    output: PreallocatedPacketRing,
    closed: bool,
}
type Channel = Arc<Mutex<Link>>;
fn link() -> Channel {
    let queue = || PreallocatedPacketRing::new(HostTarget::detect_current(), 8);
    Arc::new(Mutex::new(Link {
        input: queue(),
        output: queue(),
        closed: false,
    }))
}

/// Local endpoint. Retain the original disconnected endpoint to resume its
/// slot once. Its queues are isolated from the replacement.
#[derive(Debug)]
pub struct Client {
    id: Id,
    link: Channel,
}

impl Client {
    pub fn id(&self) -> Id {
        self.id
    }
    /// One command per actor is consumed on each tick. Full queues refuse input.
    pub fn send(&self, action: Action) -> Result<(), Error> {
        let bytes = action.encode()?;
        let mut link = self.link.lock().map_err(|_| Error::Transport)?;
        if link.closed {
            return Err(Error::Closed);
        }
        if !link.input.push_rx_loopback(self.id, &bytes) {
            return Err(Error::Busy);
        }
        Ok(())
    }

    /// Coalesce older state. Every snapshot is self contained.
    pub fn latest(&self) -> Result<Option<Snapshot>, Error> {
        let mut link = self.link.lock().map_err(|_| Error::Transport)?;
        if link.closed {
            return Err(Error::Closed);
        }
        let mut slot = PacketSlot::default();
        if !link.output.pop_rx(&mut slot) {
            return Ok(None);
        }
        while link.output.pop_rx(&mut slot) {}
        Snapshot::decode(slot.as_slice()).map(Some)
    }
}

#[derive(Debug)]
struct Seat {
    player: Player,
    // The relay reserves zero for the authoritative server.
    lobby_id: u8,
    link: Channel,
}

#[derive(Debug)]
pub struct Host {
    lobby: LobbySession,
    relay: InviteRelayDirectory,
    invite: String,
    capacity: u8,
    players: BTreeMap<Id, Seat>,
    leader: Option<Id>,
    guild: Option<Guild>,
    next: Id,
    frame: u64,
}

impl Host {
    /// Mirrors host/join roles of FHyperOnlineOssSessionsAdapter
    /// (HyperOnlineOssSessionsAdapter.cpp). The invite is a local locator.
    pub fn new(capacity: u8, seed: u64) -> Result<Self, Error> {
        if !(2..=MAX_PLAYERS).contains(&usize::from(capacity)) {
            return Err(Error::Capacity);
        }
        let mut relay = InviteRelayDirectory::new("loopback", u64::MAX);
        let session = relay
            .create_session("harbor", seed, usize::from(capacity) + 1, 0)
            .map_err(|_| Error::Transport)?;
        Ok(Self {
            lobby: LobbySession::new("Harbor".into(), HZ),
            relay,
            invite: session.invite_code,
            capacity,
            players: BTreeMap::new(),
            leader: None,
            guild: None,
            next: 0,
            frame: 0,
        })
    }
    pub fn invite(&self) -> &str {
        &self.invite
    }
    pub fn join(&mut self, invite: &str, name: &str) -> Result<Client, Error> {
        if self.invite != invite {
            return Err(Error::Invite);
        }
        if self.players.len() >= usize::from(self.capacity) {
            return Err(Error::Capacity);
        }
        if self.lobby.state() != LobbyState::WaitingForPlayers {
            return Err(Error::Closed);
        }
        if !wire::text_ok(name, 24)
            || self
                .players
                .values()
                .any(|s| s.player.name.eq_ignore_ascii_case(name))
        {
            return Err(Error::Name);
        }
        let id = self.next.checked_add(1).ok_or(Error::Capacity)?;
        let lobby_id = self
            .lobby
            .add_player(name.into(), PlayerRole::ActiveSkater)
            .map_err(|_| Error::Capacity)?;
        if self
            .relay
            .join_session(&self.invite, lobby_id + 1, self.frame)
            .is_err()
        {
            self.lobby.remove_player(lobby_id);
            return Err(Error::Transport);
        }
        let mut counts = [0u8; 2];
        for seat in self.players.values() {
            counts[seat.player.team as usize] += 1
        }
        let player = Player {
            id,
            name: name.into(),
            team: u8::from(counts[0] > counts[1]),
            online: true,
            ready: false,
            member: false,
            invited: false,
            position: 0,
            score: 0,
            denied: 0,
        };
        let link = link();
        self.players.insert(
            id,
            Seat {
                player,
                lobby_id,
                link: link.clone(),
            },
        );
        self.next = id;
        self.leader.get_or_insert(id);
        Ok(Client { id, link })
    }

    /// Preserve the roster, score and guild across transport loss. If no one
    /// is connected the authoritative process retains the game, paused.
    pub fn disconnect(&mut self, c: &Client) -> Result<(), Error> {
        let seat = self
            .players
            .get_mut(&c.id)
            .filter(|s| s.player.online && Arc::ptr_eq(&s.link, &c.link))
            .ok_or(Error::Closed)?;
        seat.link.lock().map_err(|_| Error::Transport)?.closed = true;
        seat.player.online = false;
        seat.player.ready = false;
        if self.leader == Some(c.id) {
            self.leader = self
                .players
                .values()
                .find(|s| s.player.online)
                .map(|s| s.player.id);
        }
        Ok(())
    }
    pub fn resume(&mut self, old: &Client) -> Result<Client, Error> {
        let seat = self
            .players
            .get_mut(&old.id)
            .filter(|s| !s.player.online && Arc::ptr_eq(&s.link, &old.link))
            .ok_or(Error::Closed)?;
        seat.link = link();
        seat.player.online = true;
        self.leader.get_or_insert(old.id);
        Ok(Client {
            id: old.id,
            link: seat.link.clone(),
        })
    }

    fn leave_guild(&mut self, id: Id) {
        if let Some(s) = self.players.get_mut(&id) {
            s.player.member = false;
            s.player.invited = false;
        }
        if self.guild.as_ref().is_some_and(|g| g.leader == id) {
            for s in self.players.values_mut() {
                s.player.invited = false
            }
            if let Some(next) = self.players.values().find(|s| s.player.member) {
                if let Some(g) = &mut self.guild {
                    g.leader = next.player.id
                }
            } else {
                self.guild = None
            }
        }
    }
    fn command(&mut self, id: Id, a: Action) -> Result<bool, Error> {
        let lobby_id = self.players[&id].lobby_id;
        let waiting = self.lobby.state() == LobbyState::WaitingForPlayers;
        let officer = self.guild.as_ref().is_some_and(|g| g.leader == id);
        match a {
            Action::Say(text) => {
                return Ok(self
                    .lobby
                    .send_chat(lobby_id, text, self.frame * 1000 / u64::from(HZ)));
            }
            Action::Ready(on) if waiting => self.players.get_mut(&id).unwrap().player.ready = on,
            Action::Start
                if waiting
                    && self.leader == Some(id)
                    && self.players.len() >= 2
                    && self
                        .players
                        .values()
                        .all(|s| s.player.online && s.player.ready) =>
            {
                self.lobby.tick()
            }
            Action::Found(name) if self.guild.is_none() => {
                self.guild = Some(Guild { name, leader: id });
                self.players.get_mut(&id).unwrap().player.member = true;
            }
            Action::Invite(to) if officer => {
                let Some(s) = self
                    .players
                    .get_mut(&to)
                    .filter(|s| !s.player.member && s.player.online)
                else {
                    return Ok(false);
                };
                s.player.invited = true;
            }
            Action::Accept if self.players[&id].player.invited && self.guild.is_some() => {
                let p = &mut self.players.get_mut(&id).unwrap().player;
                p.member = true;
                p.invited = false;
            }
            Action::LeaveGuild if self.players[&id].player.member => self.leave_guild(id),
            Action::Transfer(to)
                if officer
                    && self
                        .players
                        .get(&to)
                        .is_some_and(|s| s.player.member && s.player.online) =>
            {
                self.guild.as_mut().unwrap().leader = to;
                for s in self.players.values_mut() {
                    s.player.invited = false
                }
            }
            Action::Expel(to)
                if officer
                    && to != id
                    && self
                        .players
                        .get(&to)
                        .is_some_and(|s| s.player.member || s.player.invited) =>
            {
                self.leave_guild(to)
            }
            Action::Kick(to)
                if waiting
                    && self.leader == Some(id)
                    && to != id
                    && self.players.contains_key(&to) =>
            {
                self.leave_guild(to);
                let seat = self.players.remove(&to).unwrap();
                seat.link.lock().map_err(|_| Error::Transport)?.closed = true;
                self.lobby.remove_player(seat.lobby_id);
                self.relay
                    .leave_session(&self.invite, seat.lobby_id + 1)
                    .map_err(|_| Error::Transport)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn advance(&mut self, steps: BTreeMap<Id, i8>) {
        if self.players.values().filter(|s| s.player.online).count() < 2 {
            return;
        }
        match self.lobby.state() {
            LobbyState::WaitingForPlayers | LobbyState::MatchOver { .. } => return,
            LobbyState::Warmup { .. } => {}
            LobbyState::MatchInProgress { tick } => {
                for (id, step) in steps {
                    let Some(seat) = self.players.get_mut(&id) else {
                        continue;
                    };
                    let p = &mut seat.player;
                    p.position = (p.position + step).clamp(-BEACON, BEACON);
                    if p.position == p.goal() {
                        p.score += 1
                    }
                }
                // BTreeMap iterates in ID order. Lowest stable ID breaks score ties.
                let best = self
                    .players
                    .values()
                    .filter(|s| s.player.online)
                    .min_by_key(|s| (std::cmp::Reverse(s.player.score), s.player.id))
                    .unwrap();
                if best.player.score >= WIN || tick + 1 >= TIMEOUT {
                    self.lobby.finish_match(Some(best.lobby_id));
                    return;
                }
            }
        }
        self.lobby.tick();
    }

    /// One host tick. Input order is canonical by stable player ID. A single
    /// participant cannot move another player or request more than one step.
    pub fn tick(&mut self) -> Result<Snapshot, Error> {
        self.frame = self
            .frame
            .checked_add(1)
            .filter(|n| *n < u64::MAX / 1000)
            .ok_or(Error::Closed)?;
        let mut steps = BTreeMap::new();
        let before = self.lobby.state();
        let ids: Vec<_> = self.players.keys().copied().collect();
        for id in ids {
            let Some(s) = self.players.get(&id).filter(|s| s.player.online) else {
                continue;
            };
            let mut packet = PacketSlot::default();
            if !s
                .link
                .lock()
                .map_err(|_| Error::Transport)?
                .input
                .pop_rx(&mut packet)
            {
                continue;
            }
            let accepted = match Action::decode(packet.as_slice()) {
                Ok(Action::Step(dx)) if matches!(before, LobbyState::MatchInProgress { .. }) => {
                    steps.insert(id, dx);
                    true
                }
                Ok(a) => self.command(id, a)?,
                Err(Error::Wire) => false,
                Err(e) => return Err(e),
            };
            if !accepted && let Some(seat) = self.players.get_mut(&id) {
                seat.player.denied = seat.player.denied.saturating_add(1);
            }
        }
        if before != LobbyState::WaitingForPlayers {
            self.advance(steps)
        }
        let phase = match self.lobby.state() {
            LobbyState::WaitingForPlayers => Phase::Waiting,
            LobbyState::Warmup { ticks_remaining } => Phase::Countdown(ticks_remaining),
            LobbyState::MatchInProgress { tick } => Phase::Racing(tick),
            LobbyState::MatchOver { winner_peer_id } => Phase::Finished(
                self.players
                    .iter()
                    .find(|(_, s)| Some(s.lobby_id) == winner_peer_id)
                    .ok_or(Error::Diverged)?
                    .0
                    .to_owned(),
            ),
        };
        let snapshot = Snapshot {
            frame: self.frame,
            phase,
            host: self.leader,
            players: self.players.values().map(|s| s.player.clone()).collect(),
            guild: self.guild.clone(),
            messages: self
                .lobby
                .chat_messages()
                .iter()
                .rev()
                .take(4)
                .rev()
                .map(|m| (m.sender_name.clone(), m.text.clone()))
                .collect(),
        };
        let bytes = snapshot.encode()?;
        self.relay
            .relay_broadcast(&self.invite, 0, &bytes, self.frame)
            .map_err(|_| Error::Transport)?;
        for envelope in self.relay.drain_outbox() {
            if let Some(s) = self
                .players
                .values()
                .find(|s| s.player.online && s.lobby_id + 1 == envelope.to_peer)
            {
                let mut channel = s.link.lock().map_err(|_| Error::Transport)?;
                let q = &mut channel.output;
                if q.pending_rx() == q.capacity() {
                    q.pop_rx(&mut PacketSlot::default());
                }
                if !q.push_rx_loopback(0, &envelope.payload) {
                    return Err(Error::Transport);
                }
            }
        }
        Ok(snapshot)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Receipt {
    pub ticks: u64,
    pub deliveries: u64,
    pub winner: Id,
    pub host: Id,
    pub guild_leader: Id,
    pub scores: [u8; 2],
    /// FNV-1a over the encoded state after every tick. A regression checksum only.
    pub replay_hash: u64,
}

/// Exercise two independent client rings. The first runner leaves during the
/// second leg, then resumes without recovering lobby leadership.
pub fn benchmark() -> Result<Receipt, Error> {
    let mut host = Host::new(2, 57)?;
    let invite = host.invite().to_string();
    let mut a = host.join(&invite, "Fern")?;
    let b = host.join(&invite, "Robin")?;
    let mut hash = 0xcbf29ce484222325u64;
    let mut deliveries = 0;
    let mut sync = |h: &mut Host, clients: &[&Client]| -> Result<Snapshot, Error> {
        let snapshot = h.tick()?;
        for client in clients {
            if client.latest()?.as_ref() != Some(&snapshot) {
                return Err(Error::Diverged);
            }
            deliveries += 1;
        }
        for byte in snapshot.encode()? {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
        Ok(snapshot)
    };
    a.send(Action::Found("Sunrise".into()))?;
    b.send(Action::Say("On the pier".into()))?;
    sync(&mut host, &[&a, &b])?;
    a.send(Action::Invite(b.id()))?;
    b.send(Action::Accept)?;
    let formed = sync(&mut host, &[&a, &b])?;
    if !formed.players.iter().all(|p| p.member)
        || formed.messages != [("Robin".into(), "On the pier".into())]
    {
        return Err(Error::Diverged);
    }
    a.send(Action::Transfer(b.id()))?;
    b.send(Action::Start)?;
    if sync(&mut host, &[&a, &b])?.players[1].denied != 1 {
        return Err(Error::Diverged);
    }
    a.send(Action::Ready(true))?;
    b.send(Action::Ready(true))?;
    sync(&mut host, &[&a, &b])?;
    a.send(Action::Start)?;
    let mut state = sync(&mut host, &[&a, &b])?;
    for _ in 0..3 * HZ {
        state = sync(&mut host, &[&a, &b])?;
    }
    if state.phase != Phase::Racing(0) {
        return Err(Error::Diverged);
    }
    for step in 0..50 {
        if step == 15 {
            a.send(Action::Step(1))?;
            host.disconnect(&a)?;
            let paused = sync(&mut host, &[&b])?;
            if paused.host != Some(b.id())
                || paused.phase != state.phase
                || paused.players[0].online
            {
                return Err(Error::Diverged);
            }
            let fresh = host.resume(&a)?;
            if a.send(Action::Start) != Err(Error::Closed) || host.resume(&a).is_ok() {
                return Err(Error::Diverged);
            }
            a = fresh;
        }
        for (i, c) in [&a, &b].iter().enumerate() {
            let p = &state.players[i];
            if i == 0 || step % 3 != 0 {
                c.send(Action::Step((p.goal() - p.position).signum()))?
            }
        }
        state = sync(&mut host, &[&a, &b])?;
    }
    if state.phase != Phase::Finished(a.id())
        || state.host != Some(b.id())
        || state.guild.as_ref().map(|g| g.leader) != Some(b.id())
        || !state.players.iter().all(|p| p.member)
    {
        return Err(Error::Diverged);
    }
    Ok(Receipt {
        ticks: state.frame,
        deliveries,
        winner: a.id(),
        host: b.id(),
        guild_leader: b.id(),
        scores: [state.players[0].score, state.players[1].score],
        replay_hash: hash,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn race_replays() {
        let r = benchmark().unwrap();
        println!("{r:?}");
        assert_eq!(r, benchmark().unwrap());
        assert_eq!((r.ticks, r.deliveries, r.scores), (116, 231, [3, 2]));
    }

    #[test]
    fn disconnected_slots_and_permissions() {
        let mut h = Host::new(2, 1).unwrap();
        let code = h.invite().to_owned();
        assert!(matches!(h.join("", "A"), Err(Error::Invite)));
        let a = h.join(&code, "A").unwrap();
        let b = h.join(&code, "B").unwrap();
        b.send(Action::Kick(a.id())).unwrap();
        assert_eq!(h.tick().unwrap().players[1].denied, 1);
        h.disconnect(&b).unwrap();
        assert!(matches!(h.join(&code, "C"), Err(Error::Capacity)));
        let mut foreign = Host::new(2, 1).unwrap();
        let fake = foreign.join(&code, "A").unwrap();
        assert!(h.disconnect(&fake).is_err());
        a.send(Action::Kick(b.id())).unwrap();
        h.tick().unwrap();
        assert!(h.resume(&b).is_err());
        let c = h.join(&code, "C").unwrap();
        assert_ne!(c.id(), b.id());
        a.send(Action::Kick(b.id())).unwrap();
        let s = h.tick().unwrap();
        assert_eq!(s.players[0].denied, 1);
        assert!(s.player(c.id()).is_some());
    }

    #[test]
    fn guild_transfer_invites_and_departure() {
        let mut h = Host::new(3, 2).unwrap();
        let code = h.invite().to_owned();
        let a = h.join(&code, "A").unwrap();
        let b = h.join(&code, "B").unwrap();
        let c = h.join(&code, "C").unwrap();
        a.send(Action::Found("Rowers".into())).unwrap();
        b.send(Action::Accept).unwrap();
        assert_eq!(h.tick().unwrap().players[1].denied, 1);
        a.send(Action::Invite(b.id())).unwrap();
        b.send(Action::Accept).unwrap();
        h.tick().unwrap();
        a.send(Action::Invite(c.id())).unwrap();
        h.tick().unwrap();
        a.send(Action::Transfer(b.id())).unwrap();
        c.send(Action::Accept).unwrap();
        let s = h.tick().unwrap();
        assert!(!s.players[2].member && !s.players[2].invited);
        a.send(Action::Expel(b.id())).unwrap();
        assert_eq!(h.tick().unwrap().players[0].denied, 1);
        b.send(Action::LeaveGuild).unwrap();
        assert_eq!(h.tick().unwrap().guild.unwrap().leader, a.id());
        a.send(Action::LeaveGuild).unwrap();
        assert!(h.tick().unwrap().guild.is_none());
    }

    #[test]
    fn bounded_queues_and_wire() {
        let mut h = Host::new(8, 3).unwrap();
        let code = h.invite().to_owned();
        let clients: Vec<_> = (0..8)
            .map(|n| h.join(&code, &format!("{n:024}")).unwrap())
            .collect();
        let a = &clients[0];
        for _ in 0..8 {
            a.send(Action::Say("λ".repeat(64))).unwrap()
        }
        assert_eq!(a.send(Action::Ready(true)), Err(Error::Busy));
        assert_eq!(a.send(Action::Step(2)), Err(Error::Wire));
        assert_eq!(a.send(Action::Say("a\nb".into())), Err(Error::Wire));
        for _ in 0..10 {
            h.tick().unwrap();
        }
        let s = h.tick().unwrap();
        assert_eq!(a.latest().unwrap(), Some(s.clone()));
        assert!(a.latest().unwrap().is_none());
        let mut data = s.encode().unwrap();
        for n in 0..data.len() {
            assert_eq!(Snapshot::decode(&data[..n]), Err(Error::Wire));
        }
        data.push(0);
        assert_eq!(Snapshot::decode(&data), Err(Error::Wire));
        assert_eq!(Action::decode(&[1, 3, 2]), Err(Error::Wire));
        assert_eq!(Action::decode(&[1, 4, 1, 255]), Err(Error::Wire));
    }

    #[test]
    fn malformed_client_packet_is_denied_without_aborting_honest_clients() {
        let mut h = Host::new(2, 9).unwrap();
        let code = h.invite().to_owned();
        let a = h.join(&code, "Malory").unwrap();
        let b = h.join(&code, "Honest").unwrap();

        // Waiting phase: Malory injects raw garbage wire bytes; Honest sends chat.
        assert!(
            a.link
                .lock()
                .unwrap()
                .input
                .push_rx_loopback(a.id(), &[0xFF, 0x00, 0xDE, 0xAD])
        );
        b.send(Action::Say("still advancing".into())).unwrap();

        let s1 = h.tick().expect("malformed client packet must not abort host tick");
        assert_eq!(s1.player(a.id()).unwrap().denied, 1);
        assert_eq!(s1.player(b.id()).unwrap().denied, 0);
        assert_eq!(s1.messages, [("Honest".into(), "still advancing".into())]);
        assert_eq!(b.latest().unwrap(), Some(s1));

        // Transition into Racing phase.
        a.send(Action::Ready(true)).unwrap();
        b.send(Action::Ready(true)).unwrap();
        h.tick().unwrap();
        a.send(Action::Start).unwrap();
        for _ in 0..=3 * HZ {
            h.tick().unwrap();
        }
        let _ = b.latest().unwrap();

        // Racing phase: Malory sends invalid Step(2) wire bytes, Honest steps forward.
        assert!(
            a.link
                .lock()
                .unwrap()
                .input
                .push_rx_loopback(a.id(), &[1, 3, 2])
        );
        b.send(Action::Step(1)).unwrap();

        let s2 = h.tick().expect("malformed racing packet must not DoS match");
        assert_eq!(s2.player(a.id()).unwrap().denied, 2);
        assert_eq!(s2.player(a.id()).unwrap().position, 0);
        assert_eq!(s2.player(b.id()).unwrap().position, 1);
        assert_eq!(b.latest().unwrap(), Some(s2));
    }
}
