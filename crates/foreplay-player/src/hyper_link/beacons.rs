// SPDX-License-Identifier: MPL-2.0
//! Optional standalone datagrams. Legacy HYP5 parsers ignore this signature.
//! Marker input has no gameplay authority and cannot keep a session alive.
use super::super::ping::Mark;
use super::*;
use bevy_math::Vec3;
const N: usize = 56;
#[derive(Default)]
pub(super) struct Channel {
    tx: u64,
    rx: u64,
    retries: u8,
    next: Duration,
    send: Option<Mark>,
    received: Option<Mark>,
}
impl Room {
    pub(in crate::hyper_link) fn queue_mark(&mut self, m: Mark) {
        if let Some(p) = self.peer.as_mut().filter(|p| p.state.is_some()) {
            p.marks.tx = p.marks.tx.saturating_add(1);
            p.marks.retries = 3;
            p.marks.next = Duration::ZERO;
            p.marks.send = Some(m);
        }
    }
    pub(in crate::hyper_link) fn clear_mark(&mut self) {
        if let Some(p) = &mut self.peer {
            p.marks.send = None;
            p.marks.received = None;
        }
    }
    pub(in crate::hyper_link) fn other_mark(&self) -> Option<Mark> {
        self.peer.as_ref()?.marks.received
    }
    pub(super) fn send_mark(&mut self, now: Duration, tick: u32) -> io::Result<()> {
        let Some(p) = &mut self.peer else {
            return Ok(());
        };
        let q = &mut p.marks;
        let Some(m) = q.send else { return Ok(()) };
        if !m.fresh(tick) || q.retries == 0 {
            q.send = None;
            return Ok(());
        }
        if now < q.next {
            return Ok(());
        }
        q.retries -= 1;
        q.next = now + Duration::from_millis(66);
        let mut b = [0u8; N];
        b[..4].copy_from_slice(b"HPM1");
        b[4..8].copy_from_slice(&self.map.to_le_bytes());
        b[8..16].copy_from_slice(&self.game.to_le_bytes());
        b[16..24].copy_from_slice(&self.host.to_le_bytes());
        b[24..32].copy_from_slice(&p.guest.to_le_bytes());
        b[32..40].copy_from_slice(&q.tx.to_le_bytes());
        for (part, v) in b[40..52].chunks_exact_mut(4).zip(m.point.to_array()) {
            part.copy_from_slice(&v.to_le_bytes());
        }
        b[52] = m.kind;
        b[53] = u8::from(m.attached);
        b[54..].copy_from_slice(&((tick - m.tick) as u16).to_le_bytes());
        match self.socket.send_to(&b, (Ipv4Addr::LOCALHOST, p.port)) {
            Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(()),
            r => r.map(|_| ()),
        }
    }
    pub(super) fn receive_mark(&mut self, b: &[u8], port: u16, local: &State) {
        let Some(p) = self
            .peer
            .as_mut()
            .filter(|p| p.port == port && p.state.is_some())
        else {
            return;
        };
        if b.len() != N
            || &b[..4] != b"HPM1"
            || !matches!(self.phase, Phase::Guest | Phase::Host)
            || b[4..8] != self.map.to_le_bytes()
            || b[8..16] != self.game.to_le_bytes()
            || b[16..24] != self.host.to_le_bytes()
            || b[24..32] != p.guest.to_le_bytes()
            || b[52] > 5
            || b[53] > 1
        {
            return;
        }
        let seq = u64::from_le_bytes(b[32..40].try_into().unwrap());
        if seq <= p.marks.rx {
            return;
        }
        let point = Vec3::from_array(std::array::from_fn(|i| {
            f32::from_le_bytes(b[40 + 4 * i..44 + 4 * i].try_into().unwrap())
        }));
        let age = u16::from_le_bytes([b[54], b[55]]) as u32;
        if age >= 600
            || !point.is_finite()
            || point.abs().max_element() > 100000.
            || point.distance(Vec3::from_array(p.state.as_ref().unwrap().frame.position)) > 1050.
        {
            return;
        }
        p.marks.received = Some(Mark {
            tick: (local.frame.tick as u32).saturating_sub(age),
            point,
            kind: b[52],
            attached: b[53] != 0,
        });
        p.marks.rx = seq;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn malformed_reordered_or_wrong_room_marker_does_not_touch_session() {
        let mut r = Room::at(true, 42, 43747).unwrap();
        let a = State::player(1, [0.; 3], 0., [0.; 3], 0, false);
        let mut peer = Peer::new(33100, 109, Duration::ZERO);
        peer.update(a.clone(), Duration::ZERO);
        r.peer = Some(peer);
        let mut b = [0u8; N];
        b[..4].copy_from_slice(b"HPM1");
        b[4..8].copy_from_slice(&42u32.to_le_bytes());
        b[16..24].copy_from_slice(&r.host.to_le_bytes());
        b[24..32].copy_from_slice(&109u64.to_le_bytes());
        b[32..40].copy_from_slice(&2u64.to_le_bytes());
        assert!(Packet::parse(&b).is_none());
        for len in 0..N {
            r.receive_mark(&b[..len], 33100, &a)
        }
        r.receive_mark(&b, 33101, &a);
        for index in [0, 4, 8, 16, 24, 52, 53, 55] {
            let mut corrupt = b;
            corrupt[index] ^= 0xff;
            r.receive_mark(&corrupt, 33100, &a);
        }
        for x in [f32::NAN, f32::INFINITY, -1800.] {
            let mut corrupt = b;
            corrupt[40..44].copy_from_slice(&x.to_le_bytes());
            r.receive_mark(&corrupt, 33100, &a);
        }
        assert!(r.other_mark().is_none());
        r.receive_mark(&b, 33100, &a);
        assert_eq!(r.other_mark().unwrap().kind, 0);
        b[52] = 3;
        r.receive_mark(&b, 33100, &a);
        b[32] = 1;
        r.receive_mark(&b, 33100, &a);
        assert_eq!(r.other_mark().unwrap().kind, 0);
        assert_eq!(r.received(), 0);
    }
}
