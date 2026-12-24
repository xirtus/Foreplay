// SPDX-License-Identifier: MPL-2.0
//! Local two-party presence. Neither the network nor a peer can submit a
//! gameplay command. Session and guest IDs reject delayed packets after rejoin.
//! They are correlation tokens, not authentication against other local users.
#[path = "beacons.rs"]
mod beacons;
#[path = "ledger.rs"]
pub(super) mod ledger;
use super::chat;
use foreplay_ir::NodeId;
use foreplay_net::{CompactReplayFrame as Frame, ReplayInterpolationBuffer};
use foreplay_player::hyper::provider::{Denied, Operation, ROOM_COUNT, Scope};
use foreplay_player::hyper::session::Replica;
use ledger::{CAP, Progress};
use std::{
    hash::{BuildHasher, RandomState},
    io::{self, ErrorKind},
    net::{Ipv4Addr, SocketAddr, UdpSocket},
    time::Duration,
};

pub(super) const PORT: u16 = if cfg!(test) { 43780 } else { 42370 };
pub(super) const ROOMS: u16 = ROOM_COUNT;
const EXPIRY: Duration = Duration::from_secs(5);
const SCAN: Duration = Duration::from_millis(500);
const HEADER: usize = 44;
const BASE: usize = HEADER + 62;
const MAX_CIRCUIT: usize = 513;
// Optional HYP5 extension: host-only monotonic observation counters for
// two avatars. No payload is added to unextended packets.
const EVENTS: u16 = 1 << 15;
const QUESTS: u16 = 1 << 14;
const QUEST_CAP: usize = foreplay_player::hyper_play::ROOM_QUEST_LIMIT;
const EVENT_BYTES: usize = 2 * 4 * 4;
const SIZE: usize = BASE + 2 + MAX_CIRCUIT + CAP + chat::CAP + EVENT_BYTES + 2 + QUEST_CAP;
const FIND: u8 = 1;
const OPEN: u8 = 2;
const FULL: u8 = 3;
const JOIN: u8 = 4;
const WELCOME: u8 = 5;
const MOVE: u8 = 6;
const BYE: u8 = 7;

fn bind(port: u16) -> io::Result<UdpSocket> {
    let s = UdpSocket::bind((Ipv4Addr::LOCALHOST, port))?;
    s.set_nonblocking(true)?;
    Ok(s)
}

#[derive(Clone, Debug)]
pub(super) struct State {
    pub frame: Frame,
    pub mode: u8,
    pub pack: bool,
    pub look: u16,
    chat: chat::Wire,
    pub progress: Progress,
    pub fixtures: Vec<u8>,
    pub replicas: Option<[Replica; 2]>,
    pub quests: Vec<u8>,
}

impl State {
    pub fn player(
        tick: u32,
        position: [f32; 3],
        yaw: f32,
        linear_velocity: [f32; 3],
        mode: u8,
        pack: bool,
    ) -> Self {
        let (s, c) = (yaw * 0.5).sin_cos();
        Self {
            frame: Frame {
                tick: tick.into(),
                entity: entity(),
                position,
                linear_velocity,
                rotation_quat: [0., s, 0., c],
            },
            mode,
            pack,
            look: 0,
            progress: Progress::default(),
            chat: chat::Wire::default(),
            fixtures: Vec::new(),
            replicas: None,
            quests: Vec::new(),
        }
    }
    pub fn yaw(&self) -> f32 {
        let [_, s, _, c] = self.frame.rotation_quat;
        2. * s.atan2(c)
    }
}

fn entity() -> NodeId {
    NodeId::new(1, 1).unwrap()
}

#[derive(Clone)]
struct Packet {
    game: u64,
    kind: u8,
    map: u32,
    host: u64,
    guest: u64,
    serial: u64,
    body: Option<State>,
}
impl Packet {
    fn send(&self, s: &UdpSocket, port: u16) -> io::Result<()> {
        let mut buf = [0; SIZE];
        buf[..4].copy_from_slice(b"HYP5");
        buf[4] = self.kind;
        buf[36..44].copy_from_slice(&self.game.to_le_bytes());
        buf[8..12].copy_from_slice(&self.map.to_le_bytes());
        buf[12..20].copy_from_slice(&self.host.to_le_bytes());
        buf[20..28].copy_from_slice(&self.guest.to_le_bytes());
        buf[28..36].copy_from_slice(&self.serial.to_le_bytes());
        let n = if let Some(body) = &self.body {
            buf[5] = body.mode;
            if body.look >= 486 {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "Unknown clothing selector",
                ));
            }
            let mut flags = body.look * 2 + u16::from(body.pack);
            if body.replicas.is_some() {
                flags |= EVENTS;
            }
            if !body.quests.is_empty() {
                flags |= QUESTS;
            }
            buf[6..8].copy_from_slice(&flags.to_le_bytes());
            buf[HEADER..BASE].copy_from_slice(&body.frame.encode_bytes());
            let n = body.fixtures.len();
            if n > MAX_CIRCUIT || n != 0 && n % 2 == 0 {
                return Err(io::Error::new(ErrorKind::InvalidData, "Room circuit size"));
            }
            buf[BASE..BASE + 2].copy_from_slice(&(n as u16).to_le_bytes());
            buf[BASE + 2..BASE + 2 + n].copy_from_slice(&body.fixtures);
            let mut cursor = BASE + 2 + n;
            if let Some(pair) = body.replicas {
                for counter in pair.into_iter().flat_map(Replica::counters) {
                    buf[cursor..cursor + 4].copy_from_slice(&counter.to_le_bytes());
                    cursor += 4;
                }
            }
            if flags & QUESTS != 0 {
                let len = body.quests.len();
                if len > QUEST_CAP {
                    return Err(io::Error::new(ErrorKind::InvalidData, "Room quest limit"));
                }
                buf[cursor..cursor + 2].copy_from_slice(&(len as u16).to_le_bytes());
                buf[cursor + 2..cursor + 2 + len].copy_from_slice(&body.quests);
                cursor += 2 + len;
            }
            cursor += body
                .chat
                .encode(&mut buf[cursor..])
                .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "Room text limit"))?;
            cursor
                + body
                    .progress
                    .encode(&mut buf[cursor..])
                    .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "Room pickup limit"))?
        } else {
            HEADER
        };
        match s.send_to(&buf[..n], (Ipv4Addr::LOCALHOST, port)) {
            Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(()),
            r => r.map(|_| ()),
        }
    }
    fn parse(b: &[u8]) -> Option<Self> {
        if b.len() < HEADER || &b[..4] != b"HYP5" {
            return None;
        }
        let kind = b[4];
        let flags = u16::from_le_bytes([b[6], b[7]]);
        let map = u32::from_le_bytes(b[8..12].try_into().ok()?);
        let host = u64::from_le_bytes(b[12..20].try_into().ok()?);
        let guest = u64::from_le_bytes(b[20..28].try_into().ok()?);
        let serial = u64::from_le_bytes(b[28..36].try_into().ok()?);
        if guest == 0 || (kind == FIND) != (host == 0) || serial == 0 {
            return None;
        }
        let body = match kind {
            WELCOME | MOVE
                if (BASE..=SIZE).contains(&b.len())
                    && matches!(b[5], 0..=8 | 16 | 32 | 48 | 64)
                    && flags & !(EVENTS | QUESTS) < 972 =>
            {
                let f = Frame::decode_bytes(&b[HEADER..BASE]).ok()?;
                let [x, y, z, w] = f.rotation_quat;
                if f.tick > u32::MAX as u64
                    || f.entity != entity()
                    || x != 0.
                    || z != 0.
                    || (y * y + w * w - 1.).abs() > 0.001
                    || f.position.iter().any(|v| v.abs() > 1_000_000.)
                    || f.linear_velocity.iter().any(|v| v.abs() > 1024.)
                {
                    return None;
                }
                let n = u16::from_le_bytes(b.get(BASE..BASE + 2)?.try_into().ok()?) as usize;
                if n > MAX_CIRCUIT || n != 0 && n % 2 == 0 {
                    return None;
                }
                let mut cursor = BASE + 2 + n;
                let replicas = if flags & EVENTS != 0 {
                    let mut pair = [Replica::default(); 2];
                    for v in &mut pair {
                        for dst in [&mut v.animation, &mut v.montage, &mut v.sound, &mut v.spawn] {
                            *dst = u32::from_le_bytes(b.get(cursor..cursor + 4)?.try_into().ok()?);
                            cursor += 4;
                        }
                    }
                    Some(pair)
                } else {
                    None
                };
                let quests = if flags & QUESTS != 0 {
                    let len =
                        u16::from_le_bytes(b.get(cursor..cursor + 2)?.try_into().ok()?) as usize;
                    if !(1..=QUEST_CAP).contains(&len) {
                        return None;
                    }
                    cursor += 2;
                    let quests = b.get(cursor..cursor + len)?.to_vec();
                    cursor += len;
                    quests
                } else {
                    Vec::new()
                };
                let (chat, bytes) = chat::Wire::parse(b.get(cursor..)?)?;
                if kind == WELCOME && chat != chat::Wire::default() {
                    return None;
                }
                Some(State {
                    chat,
                    frame: f,
                    mode: b[5],
                    pack: flags & 1 == 1,
                    look: (flags & !(EVENTS | QUESTS)) >> 1,
                    replicas,
                    quests,
                    fixtures: b.get(BASE + 2..BASE + 2 + n)?.to_vec(),
                    progress: Progress::parse(&b[cursor + bytes..])?,
                })
            }
            FIND | OPEN | FULL | JOIN | BYE if b.len() == HEADER && b[5] == 0 && flags == 0 => None,
            _ => return None,
        };
        Some(Self {
            game: u64::from_le_bytes(b[36..44].try_into().ok()?),
            kind,
            map,
            host,
            guest,
            serial,
            body,
        })
    }
}

#[derive(Clone, Copy)]
struct Listing {
    host: u64,
    full: bool,
    seen: Duration,
}
struct Peer {
    marks: beacons::Channel,
    chat: chat::Chat,
    port: u16,
    guest: u64,
    last: Duration,
    serial: u64,
    state: Option<State>,
    history: ReplayInterpolationBuffer,
}
impl Peer {
    fn new(port: u16, guest: u64, now: Duration) -> Self {
        Self {
            port,
            guest,
            last: now,
            marks: beacons::Channel::default(),
            chat: chat::Chat::default(),
            serial: 0,
            state: None,
            history: ReplayInterpolationBuffer::new(16),
        }
    }
    fn update(&mut self, new: State, now: Duration) {
        self.chat.receive(&new.chat, now);
        if let Some(prev) = &self.state {
            let delta = new.frame.tick.checked_sub(prev.frame.tick);
            let far = prev
                .frame
                .position
                .iter()
                .zip(new.frame.position)
                .any(|(a, b)| (*a - b).abs() > 4.);
            if far || !matches!(delta, Some(0..=30)) {
                self.history = ReplayInterpolationBuffer::new(16);
            }
        }
        if self
            .state
            .as_ref()
            .is_none_or(|p| p.frame.tick != new.frame.tick)
        {
            self.last = now
        }
        self.history.push_frame(new.frame.clone());
        self.state = Some(new)
    }
    fn sample(&self, now: Duration) -> Option<State> {
        let mut s = self.state.clone()?;
        let t = s.frame.tick as f64 - 5. + now.saturating_sub(self.last).as_secs_f64() * 120.;
        s.frame = self.history.sample_at_tick(entity(), t)?;
        Some(s)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    Browse,
    Joining,
    Host,
    Guest,
}

pub(super) struct Room {
    socket: UdpSocket,
    pub phase: Phase,
    pub map: u32,
    pub game: u64,
    pub slot: u16,
    base: u16,
    id: u64,
    host: u64,
    serial: u64,
    next: Duration,
    heard: Duration,
    listings: [Option<Listing>; ROOMS as usize],
    peer: Option<Peer>,
}
impl Room {
    pub fn open(op: Operation, map: u32) -> io::Result<Self> {
        Scope::ThisComputer
            .require(op)
            .map_err(|e| io::Error::new(ErrorKind::Unsupported, e))?;
        match op {
            Operation::Host => Self::at(true, map, PORT),
            Operation::Browse => Self::at(false, map, PORT),
            _ => Err(io::Error::new(
                ErrorKind::InvalidInput,
                Denied::InvalidState,
            )),
        }
    }
    pub(super) fn at(hosting: bool, map: u32, base: u16) -> io::Result<Self> {
        let id = RandomState::new().hash_one(map).max(1);
        let (socket, slot) = if hosting {
            let mut free = None;
            for i in 0..ROOMS {
                match bind(base + i) {
                    Ok(s) => {
                        free = Some((s, i));
                        break;
                    }
                    Err(e) if e.kind() == ErrorKind::AddrInUse => (),
                    Err(e) => return Err(e),
                }
            }
            free.ok_or(io::Error::new(
                ErrorKind::AddrInUse,
                "All four local rooms are occupied",
            ))?
        } else {
            (bind(0)?, 0)
        };
        Ok(Self {
            socket,
            slot,
            base,
            id,
            host: if hosting { id } else { 0 },
            serial: 0,
            game: 0,
            map,
            phase: if hosting { Phase::Host } else { Phase::Browse },
            next: Duration::ZERO,
            heard: Duration::ZERO,
            listings: [None; ROOMS as usize],
            peer: None,
        })
    }
    pub fn listing(&self, i: u16) -> Option<bool> {
        self.listings.get(i as usize)?.map(|l| l.full)
    }
    pub fn join(&mut self, now: Duration) -> bool {
        self.try_join(now).is_ok()
    }
    fn try_join(&mut self, now: Duration) -> Result<(), Denied> {
        Scope::ThisComputer.require(Operation::Join)?;
        if self.phase != Phase::Browse {
            return Err(Denied::InvalidState);
        }
        let listing = self
            .listings
            .get(self.slot as usize)
            .and_then(Option::as_ref)
            .ok_or(Denied::NoListing)?;
        if now.saturating_sub(listing.seen) > 3 * SCAN {
            return Err(Denied::Stale);
        }
        if listing.full {
            return Err(Denied::Full);
        }
        self.host = listing.host;
        self.phase = Phase::Joining;
        self.next = now;
        self.heard = now;
        self.peer = Some(Peer::new(self.base + self.slot, self.id, now));
        Ok(())
    }
    pub fn sample(&self, now: Duration) -> Option<State> {
        self.peer.as_ref()?.sample(now)
    }
    fn send(&mut self, kind: u8, port: u16, guest: u64, body: Option<State>) -> io::Result<()> {
        self.serial += 1;
        Packet {
            game: self.game,
            kind,
            map: self.map,
            guest,
            host: self.host,
            serial: self.serial,
            body,
        }
        .send(&self.socket, port)
    }
    pub fn received(&self) -> u64 {
        self.peer.as_ref().map_or(0, |p| p.serial)
    }
    pub fn latest(&self) -> Option<(u64, &State)> {
        let p = self.peer.as_ref()?;
        Some((p.guest, p.state.as_ref()?))
    }
    pub fn chat(&self) -> Option<&chat::Chat> {
        self.peer
            .as_ref()
            .filter(|peer| peer.state.is_some())
            .map(|peer| &peer.chat)
    }
    pub fn chat_mut(&mut self) -> Option<&mut chat::Chat> {
        self.peer
            .as_mut()
            .filter(|peer| peer.state.is_some())
            .map(|peer| &mut peer.chat)
    }
    pub fn close(&mut self) {
        if let Some(p) = self.peer.take() {
            let _ = self.send(BYE, p.port, p.guest, None);
        }
    }
    fn handle(&mut self, p: Packet, port: u16, now: Duration, local: &State) -> io::Result<()> {
        if p.map != self.map || p.game != self.game {
            return Ok(());
        }
        match self.phase {
            Phase::Browse => {
                if p.guest == self.id
                    && matches!(p.kind, OPEN | FULL)
                    && (self.base..self.base + ROOMS).contains(&port)
                {
                    self.listings[(port - self.base) as usize] = Some(Listing {
                        host: p.host,
                        full: p.kind == FULL,
                        seen: now,
                    });
                }
                return Ok(());
            }
            Phase::Host if p.kind == FIND => {
                return self.send(
                    if self.peer.is_some() { FULL } else { OPEN },
                    port,
                    p.guest,
                    None,
                );
            }
            Phase::Host if p.kind == JOIN && p.host == self.id => {
                if self
                    .peer
                    .as_ref()
                    .is_some_and(|x| x.port != port || x.guest != p.guest)
                {
                    return self.send(FULL, port, p.guest, None);
                }
                if self.peer.is_none() {
                    let mut joining = Peer::new(port, p.guest, now);
                    joining.chat.as_host();
                    self.peer = Some(joining);
                    self.heard = now
                }
                let mut initial = local.clone();
                initial.progress.claim = None;
                if let Some(pair) = &mut initial.replicas {
                    pair[1] = Replica::default();
                }
                return self.send(WELCOME, port, p.guest, Some(initial));
            }
            _ => (),
        }
        let Some(peer) = &mut self.peer else {
            return Ok(());
        };
        if peer.port != port
            || peer.guest != p.guest
            || p.host != self.host
            || p.serial <= peer.serial
        {
            return Ok(());
        }
        match (self.phase, p.kind) {
            (Phase::Host, BYE) => {
                self.peer = None;
                return Ok(());
            }
            (_, BYE) | (Phase::Joining, FULL) => {
                return Err(io::Error::new(
                    ErrorKind::ConnectionAborted,
                    "Room closed or occupied",
                ));
            }
            (Phase::Joining, WELCOME) => {
                if p.body
                    .as_ref()
                    .is_some_and(|b| b.progress.claim.is_some_and(|c| c.verdict.request()))
                {
                    return Ok(());
                }
                self.phase = Phase::Guest;
                self.next = now + Duration::from_millis(33);
            }
            (Phase::Host | Phase::Guest, MOVE) => (),
            _ => return Ok(()),
        }
        if let Some(body) = &p.body {
            let progress = &body.progress;
            let is_request = progress.claim.is_some_and(|c| c.verdict.request());
            if let Some(previous) = peer.state.as_ref().and_then(|s| s.replicas) {
                let Some(next) = body.replicas else {
                    return Ok(());
                };
                if previous
                    .into_iter()
                    .flat_map(Replica::counters)
                    .zip(next.into_iter().flat_map(Replica::counters))
                    .any(|(old, new)| new < old)
                {
                    return Ok(());
                }
            }
            if self.phase == Phase::Host
                && (body.replicas.is_some()
                    || !body.quests.is_empty()
                    || !body.fixtures.is_empty()
                    || !progress.taken.is_empty()
                    || (progress.claim.is_some() && !is_request))
                || self.phase == Phase::Guest && is_request
            {
                return Ok(());
            }
        }
        self.heard = now;
        peer.serial = p.serial;
        if let Some(body) = p.body {
            peer.update(body, now)
        }
        Ok(())
    }

    pub fn poll(&mut self, now: Duration, local: &State) -> io::Result<()> {
        let last_peer = self.peer.as_ref().map(|p| p.guest);
        let mut buf = [0; SIZE + 1];
        for _ in 0..32 {
            match self.socket.recv_from(&mut buf) {
                Ok((n, SocketAddr::V4(addr)))
                    if *addr.ip() == Ipv4Addr::LOCALHOST && addr.port() != 0 =>
                {
                    if buf[..n].starts_with(b"HPM1") {
                        self.receive_mark(&buf[..n], addr.port(), local);
                    } else if let Some(p) = Packet::parse(&buf[..n]) {
                        self.handle(p, addr.port(), now, local)?
                    }
                }
                Ok(_) => (),
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::ConnectionReset | ErrorKind::ConnectionRefused
                    ) =>
                {
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        for l in &mut self.listings {
            if l.is_some_and(|v| now.saturating_sub(v.seen) > 3 * SCAN) {
                *l = None
            }
        }
        self.send_mark(now, local.frame.tick as u32)?;
        if self.peer.is_some() && now.saturating_sub(self.heard) > EXPIRY {
            self.peer = None;
            if self.phase != Phase::Host {
                return Err(io::Error::new(ErrorKind::TimedOut, "Local host timed out"));
            }
        }
        if now < self.next {
            return Ok(());
        }
        self.next = now
            + match self.phase {
                Phase::Browse => {
                    for i in 0..ROOMS {
                        self.send(FIND, self.base + i, self.id, None)?
                    }
                    SCAN
                }
                Phase::Joining => {
                    self.send(JOIN, self.base + self.slot, self.id, None)?;
                    Duration::from_millis(200)
                }
                _ => {
                    if let Some(p) = &self.peer {
                        let mut state = local.clone();
                        state.chat = p.chat.wire.clone();
                        if Some(p.guest) != last_peer {
                            state.progress.claim = None;
                            if let Some(pair) = &mut state.replicas {
                                pair[1] = Replica::default();
                            }
                        }
                        self.send(MOVE, p.port, p.guest, Some(state))?;
                    }
                    Duration::from_millis(33)
                }
            };
        Ok(())
    }
}
impl Drop for Room {
    fn drop(&mut self) {
        self.close()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{process::Command, time::Instant};
    #[test]
    fn provider_rejects_unavailable_slots_without_transition() {
        assert!(Room::open(Operation::Join, 42).is_err());
        let mut room = Room::open(Operation::Browse, 42).unwrap();
        let now = Duration::from_secs(4);
        room.slot = ROOMS;
        assert_eq!(room.try_join(now), Err(Denied::NoListing));
        room.slot = 0;
        assert_eq!(room.try_join(now), Err(Denied::NoListing));
        room.listings[0] = Some(Listing {
            host: 3,
            full: true,
            seen: now,
        });
        assert_eq!(room.try_join(now), Err(Denied::Full));
        room.listings[0] = Some(Listing {
            host: 3,
            full: false,
            seen: Duration::ZERO,
        });
        assert_eq!(room.try_join(now), Err(Denied::Stale));
        assert_eq!(room.phase, Phase::Browse);
        assert!(room.peer.is_none());
        assert_eq!(room.host, 0);
    }

    fn state(t: u32, sign: f32) -> State {
        State::player(
            t,
            [sign * t as f32 / 120., 2., 0.],
            sign * 0.9,
            [sign, 0., 0.],
            1,
            false,
        )
    }
    #[test]
    fn stale_serial_wrong_endpoint_and_silent_disconnect() {
        let mut host = Room::at(true, 42, 43796).unwrap();
        let sender = bind(0).unwrap();
        let port = sender.local_addr().unwrap().port();
        host.peer = Some(Peer::new(port, 99, Duration::ZERO));
        let state0 = state(0, 1.);
        let mut packet = Packet {
            game: 0,
            kind: MOVE,
            map: 42,
            host: host.host,
            guest: 99,
            serial: 3,
            body: Some(state(24, 1.)),
        };
        let mut mismatch = packet.clone();
        mismatch.game = 1;
        host.handle(mismatch, port, Duration::ZERO, &state0)
            .unwrap();
        assert!(host.latest().is_none());
        let mut impersonation = packet.clone();
        impersonation.body.as_mut().unwrap().replicas = Some([Replica::default(); 2]);
        host.handle(impersonation, port, Duration::ZERO, &state0)
            .unwrap();
        assert!(host.latest().is_none());
        let mut forged = packet.clone();
        forged.body.as_mut().unwrap().fixtures = vec![0, 0, 4];
        host.handle(forged, port, Duration::ZERO, &state0).unwrap();
        assert!(host.latest().is_none());
        host.handle(packet.clone(), port, Duration::ZERO, &state0)
            .unwrap();
        packet.serial = 2;
        packet.body = Some(state(12, 1.));
        host.handle(packet.clone(), port, Duration::ZERO, &state0)
            .unwrap();
        packet.serial = 4;
        host.handle(
            packet.clone(),
            port.wrapping_add(1),
            Duration::ZERO,
            &state0,
        )
        .unwrap();
        packet.guest = 100;
        host.handle(packet, port, Duration::ZERO, &state0).unwrap();
        assert_eq!(host.latest().unwrap().1.frame.tick, 24);
        host.poll(EXPIRY + Duration::from_millis(1), &state0)
            .unwrap();
        assert!(host.latest().is_none());
    }
    #[test]
    fn replica_rejects_stale_downgrade_and_regression() {
        let mut guest = Room::at(false, 42, 43874).unwrap();
        guest.phase = Phase::Guest;
        guest.host = 19;
        guest.peer = Some(Peer::new(43874, guest.id, Duration::ZERO));
        let mut packet = Packet {
            game: 0,
            kind: MOVE,
            map: 42,
            host: guest.host,
            guest: guest.id,
            serial: 3,
            body: Some(state(24, 1.)),
        };
        let local = state(24, 1.);
        for (serial, spawn) in [(3, Some(3)), (2, Some(8)), (4, None), (5, Some(2))] {
            packet.serial = serial;
            packet.body.as_mut().unwrap().replicas = spawn.map(|spawn| {
                [
                    Replica {
                        spawn,
                        ..Replica::default()
                    },
                    Replica::default(),
                ]
            });
            guest
                .handle(packet.clone(), 43874, Duration::ZERO, &local)
                .unwrap();
            assert_eq!(guest.received(), 3);
            assert_eq!(guest.latest().unwrap().1.replicas.unwrap()[0].spawn, 3);
        }
    }
    #[test]
    fn ordered_sampling_resets_on_warp() {
        let mut p = Peer::new(1, 1, Duration::ZERO);
        p.update(state(2, 1.), Duration::ZERO);
        p.update(state(12, 1.), Duration::ZERO);
        let s = p.sample(Duration::ZERO).unwrap();
        assert!((s.frame.position[0] - 7. / 120.).abs() < 1e-6);
        assert!((s.yaw() - 0.9).abs() < 1e-6);
        p.update(state(900, 1.), Duration::ZERO);
        assert_eq!(p.sample(Duration::ZERO).unwrap().frame.position[0], 7.5);
    }
    #[test]
    fn exact_finite_player_packets_only() {
        const N: usize = BASE + 2 + 10 + 13;
        let mut bytes = [0; N + 1];
        bytes[..4].copy_from_slice(b"HYP5");
        bytes[4] = MOVE;
        bytes[12] = 1;
        bytes[20] = 1;
        bytes[28] = 1;
        bytes[HEADER..BASE].copy_from_slice(&state(1, 1.).frame.encode_bytes());
        assert!(Packet::parse(&bytes[..N]).is_some());
        assert!(Packet::parse(&bytes).is_none());
        for code in 0..=255u8 {
            bytes[5] = code;
            assert_eq!(
                Packet::parse(&bytes[..N]).is_some(),
                matches!(code, 0..=8 | 16 | 32 | 48 | 64)
            );
        }
        bytes[5] = 0;
        bytes[6..8].copy_from_slice(&971u16.to_le_bytes());
        let valid = Packet::parse(&bytes[..N]).unwrap().body.unwrap();
        assert!(valid.pack);
        assert_eq!(valid.look, 485);
        for flags in [972u16, 973, 65535] {
            bytes[6..8].copy_from_slice(&flags.to_le_bytes());
            assert!(Packet::parse(&bytes[..N]).is_none());
        }
        bytes[6..8].fill(0);
        for i in 0..N {
            assert!(Packet::parse(&bytes[..i]).is_none())
        }
        bytes[HEADER + 22..HEADER + 26].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Packet::parse(&bytes[..N]).is_none());
        bytes[HEADER + 22..HEADER + 26].copy_from_slice(&1e9f32.to_le_bytes());
        assert!(Packet::parse(&bytes[..N]).is_none());
    }
    #[test]
    fn guest_process() {
        let Some(info) = std::env::var_os("FOREPLAY_TEST_ROOM") else {
            return;
        };
        let slot: u16 = info.to_str().unwrap().parse().unwrap();
        let mut client = Room::at(false, 42, 43760).unwrap();
        client.slot = slot;
        let clock = Instant::now();
        let (mut sent, mut requested) = (false, false);
        while clock.elapsed() < Duration::from_secs(5) {
            let now = clock.elapsed();
            let tick = (now.as_secs_f64() * 120.) as u32;
            client.poll(now, &state(tick, -1.)).unwrap();
            if client.listing(slot) == Some(false) {
                client.join(now);
            }
            if let Some(s) = client.sample(now) {
                assert!(s.frame.position[0] >= 0.);
                let chat = client.chat_mut().unwrap();
                if !sent {
                    chat.send_line("/w arrived", now);
                    sent = true;
                }
                if !requested && chat.delivered("Coast · Outside · request") {
                    chat.send_line("/guild request", now);
                    requested = true;
                }
                if s.frame.tick >= 90
                    && chat.delivered("Peer   Welcome λ")
                    && chat.delivered("Coast · Member · leave")
                {
                    assert_eq!(client.phase, Phase::Guest);
                    client.close();
                    return;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("host did not advance")
    }
    #[test]
    fn two_process_join_roll_leave() {
        let mut host = Room::at(true, 42, 43760).unwrap();
        let mut child = Command::new(std::env::current_exe().unwrap())
            .arg("guest_process")
            .arg("--nocapture")
            .env("FOREPLAY_TEST_ROOM", host.slot.to_string())
            .spawn()
            .unwrap();
        let mut outsider = Room::at(false, 42, 43760).unwrap();
        outsider.slot = host.slot;
        let mut mismatch = Room::at(false, 43, 43760).unwrap();
        let clock = Instant::now();
        let (mut seen, mut full, mut left) = (0, false, false);
        let (mut sent, mut delivered) = (false, false);
        let (mut created, mut admitted) = (false, false);
        while clock.elapsed() < Duration::from_secs(6) {
            let now = clock.elapsed();
            let tick = (now.as_secs_f64() * 120.) as u32;
            host.poll(now, &state(tick, 1.)).unwrap();
            mismatch.poll(now, &state(tick, 1.)).unwrap();
            assert!(mismatch.listing(host.slot).is_none());
            if let Some(s) = host.sample(now) {
                let chat = host.chat_mut().unwrap();
                if !sent {
                    chat.send_line("Welcome λ", now);
                    sent = true;
                }
                delivered |= chat.delivered("Peer · whisper   arrived");
                if delivered && !created {
                    chat.send_line("/guild create Coast", now);
                    created = true;
                }
                if !admitted && chat.delivered("Coast · Owner · join request · accept / decline")
                {
                    chat.send_line("/guild accept", now);
                    admitted = true;
                }
                seen = seen.max(s.frame.tick);
                assert!(s.frame.position[0] <= 0.);
                outsider.poll(now, &state(tick, 1.)).unwrap();
                if outsider.listing(host.slot) == Some(true) {
                    full = true;
                    assert!(!outsider.join(now))
                }
            } else if seen > 0 {
                left = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(child.wait().unwrap().success());
        assert!(admitted && delivered && host.chat().is_none());
        assert!(
            seen >= 50 && full && left && clock.elapsed() < Duration::from_secs(4),
            "seen {seen}, full {full}, left {left}"
        );
    }
}
