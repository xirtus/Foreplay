// SPDX-License-Identifier: MPL-2.0
use super::*;
use foreplay_platform::PACKET_RING_SLOT_BYTES;

pub(super) fn text_ok(t: &str, max: usize) -> bool {
    !t.is_empty() && t.len() <= max && t.trim() == t && !t.chars().any(char::is_control)
}
fn text(buf: &mut Vec<u8>, s: &str, max: usize) -> Result<(), Error> {
    if !text_ok(s, max) {
        return Err(Error::Wire);
    }
    buf.push(s.len() as u8);
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}
struct Cursor<'a>(&'a [u8]);
impl Cursor<'_> {
    fn get<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        let (v, tail) = self.0.split_at_checked(N).ok_or(Error::Wire)?;
        self.0 = tail;
        v.try_into().map_err(|_| Error::Wire)
    }
    fn byte(&mut self) -> Result<u8, Error> {
        Ok(self.get::<1>()?[0])
    }
    fn id(&mut self) -> Result<Id, Error> {
        Ok(Id::from_le_bytes(self.get()?))
    }
    fn string(&mut self, max: usize) -> Result<String, Error> {
        let n = self.byte()? as usize;
        let (v, tail) = self.0.split_at_checked(n).ok_or(Error::Wire)?;
        self.0 = tail;
        let s = std::str::from_utf8(v).map_err(|_| Error::Wire)?;
        if !text_ok(s, max) {
            return Err(Error::Wire);
        }
        Ok(s.to_owned())
    }
}

impl Action {
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        let mut b = vec![1];
        match self {
            Self::Ready(v) => b.push(u8::from(*v)),
            Self::Start => b.push(2),
            Self::Step(dx) if (-1..=1).contains(dx) => b.extend([3, *dx as u8]),
            Self::Say(s) => {
                b.push(4);
                text(&mut b, s, 128)?;
            }
            Self::Found(s) => {
                b.push(5);
                text(&mut b, s, 24)?;
            }
            Self::Accept => b.push(6),
            Self::LeaveGuild => b.push(7),
            Self::Invite(id) | Self::Transfer(id) | Self::Expel(id) | Self::Kick(id)
                if *id != 0 =>
            {
                b.push(match self {
                    Self::Invite(_) => 8,
                    Self::Transfer(_) => 9,
                    Self::Expel(_) => 10,
                    _ => 11,
                });
                b.extend(id.to_le_bytes());
            }
            _ => return Err(Error::Wire),
        }
        Ok(b)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        let mut r = Cursor(bytes);
        if r.byte()? != 1 {
            return Err(Error::Wire);
        }
        let a = match r.byte()? {
            0 => Self::Ready(false),
            1 => Self::Ready(true),
            2 => Self::Start,
            3 => Self::Step(r.byte()? as i8),
            4 => Self::Say(r.string(128)?),
            5 => Self::Found(r.string(24)?),
            6 => Self::Accept,
            7 => Self::LeaveGuild,
            8 => Self::Invite(r.id()?),
            9 => Self::Transfer(r.id()?),
            10 => Self::Expel(r.id()?),
            11 => Self::Kick(r.id()?),
            _ => return Err(Error::Wire),
        };
        if !r.0.is_empty() || a.encode()? != bytes {
            return Err(Error::Wire);
        }
        Ok(a)
    }
}

impl Snapshot {
    fn valid(&self) -> bool {
        let mut prev = 0;
        let mut active = false;
        for p in &self.players {
            if p.id <= prev
                || p.score > WIN
                || p.team > 1
                || !(-BEACON..=BEACON).contains(&p.position)
                || (p.member && p.invited)
                || (self.guild.is_none() && (p.member || p.invited))
                || (p.ready && !p.online)
            {
                return false;
            }
            active |= p.online;
            prev = p.id;
        }
        self.players.len() <= MAX_PLAYERS
            && self.messages.len() <= 4
            && self
                .host
                .map_or(!active, |id| self.player(id).is_some_and(|p| p.online))
            && self
                .guild
                .as_ref()
                .is_none_or(|g| self.player(g.leader).is_some_and(|p| p.member))
            && match self.phase {
                Phase::Waiting => true,
                Phase::Racing(t) => t < TIMEOUT,
                Phase::Countdown(t) => t > 0 && t <= 3 * HZ,
                Phase::Finished(w) => self.player(w).is_some(),
            }
    }
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        if !self.valid() {
            return Err(Error::Wire);
        }
        let mut b = b"HRB1".to_vec();
        b.extend(self.frame.to_le_bytes());
        match self.phase {
            Phase::Waiting => b.push(0),
            Phase::Countdown(t) => {
                b.push(1);
                b.extend(t.to_le_bytes());
            }
            Phase::Racing(t) => {
                b.push(2);
                b.extend(t.to_le_bytes());
            }
            Phase::Finished(id) => {
                b.push(3);
                b.extend(id.to_le_bytes());
            }
        }
        b.extend(self.host.unwrap_or(0).to_le_bytes());
        b.extend(self.guild.as_ref().map_or(0, |g| g.leader).to_le_bytes());
        if let Some(g) = &self.guild {
            text(&mut b, &g.name, 24)?;
        }
        b.push(self.players.len() as u8);
        for p in &self.players {
            b.extend(p.id.to_le_bytes());
            let flags = p.online as u8
                | (p.ready as u8) << 1
                | (p.member as u8) << 2
                | (p.invited as u8) << 3
                | p.team << 4;
            b.extend([flags, p.position as u8, p.score]);
            b.extend(p.denied.to_le_bytes());
            text(&mut b, &p.name, 24)?;
        }
        b.push(self.messages.len() as u8);
        for (sender, msg) in &self.messages {
            text(&mut b, sender, 24)?;
            text(&mut b, msg, 128)?;
        }
        if b.len() > PACKET_RING_SLOT_BYTES {
            return Err(Error::Wire);
        }
        Ok(b)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() > PACKET_RING_SLOT_BYTES {
            return Err(Error::Wire);
        }
        let mut r = Cursor(bytes);
        if &r.get::<4>()? != b"HRB1" {
            return Err(Error::Wire);
        }
        let frame = u64::from_le_bytes(r.get()?);
        let phase = match r.byte()? {
            0 => Phase::Waiting,
            1 => Phase::Countdown(u32::from_le_bytes(r.get()?)),
            2 => Phase::Racing(u64::from_le_bytes(r.get()?)),
            3 => Phase::Finished(r.id()?),
            _ => return Err(Error::Wire),
        };
        let host = r.id()?;
        let leader = r.id()?;
        let guild = if leader == 0 {
            None
        } else {
            Some(Guild {
                name: r.string(24)?,
                leader,
            })
        };
        let n = r.byte()? as usize;
        if n > MAX_PLAYERS {
            return Err(Error::Wire);
        }
        let mut players = Vec::with_capacity(n);
        for _ in 0..n {
            let id = r.id()?;
            let flags = r.byte()?;
            players.push(Player {
                id,
                online: flags & 1 != 0,
                ready: flags & 2 != 0,
                member: flags & 4 != 0,
                invited: flags & 8 != 0,
                team: flags >> 4,
                position: r.byte()? as i8,
                score: r.byte()?,
                denied: u32::from_le_bytes(r.get()?),
                name: r.string(24)?,
            });
        }
        let mut messages = Vec::new();
        let n = r.byte()?;
        if n > 4 {
            return Err(Error::Wire);
        }
        for _ in 0..n {
            messages.push((r.string(24)?, r.string(128)?));
        }
        let s = Self {
            frame,
            phase,
            host: (host != 0).then_some(host),
            guild,
            players,
            messages,
        };
        if !r.0.is_empty() || !s.valid() {
            return Err(Error::Wire);
        }
        Ok(s)
    }
}
