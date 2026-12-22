// SPDX-License-Identifier: MPL-2.0
//! Room representation for the mounted circuit. Mirrors the same bindings,
//! component transforms and trigger edges used by Circuit::tick in fixtures.rs.
//! Each U16 packs a bounded tick (10 bits), two flags and a one-based index
//! of the authored colour relay. Zero means no colour override. No object
//! identities, arbitrary colours, floats or event programs cross this wire.
use super::*;

impl Circuit {
    pub(super) fn inside(&self, i: usize, feet: Vec3) -> bool {
        let part = &self.parts[i];
        let Some(inv) = part.plate else { return false };
        let (offset, half) = self
            .relay
            .fixtures
            .get(&part.id)
            .and_then(|r| r.extent)
            .map_or((self.table.offset, self.table.extent), |h| ([0.; 3], h));
        let local = inv.transform_point3(feet) - Vec3::from_array(offset);
        local.x.abs() <= half[0]
            && local.y.abs() <= half[1]
            && local.z <= half[2]
            && local.z >= -half[2] - 90.
    }
    fn colors(&self, i: usize) -> impl Iterator<Item = [f32; 3]> + '_ {
        self.relay
            .fixtures
            .values()
            .filter_map(move |r| match r.actions.get(&self.parts[i].id) {
                Some(Op::Color(rgb)) => Some(*rgb),
                _ => None,
            })
    }
    fn times(&self) -> impl Iterator<Item = f32> + '_ {
        self.relay.fixtures.values().filter_map(|r| r.request)
    }
}

impl PlayState {
    /// Stable world format for peers with the same mounted game fingerprint.
    pub fn room_fixtures(&self) -> Result<Vec<u8>, String> {
        let c = &self.circuit;
        if c.parts.len() > 256 || c.parts.iter().filter(|p| p.plate.is_some()).count() > 8 {
            return Err("Mounted circuit exceeds local room capacity".into());
        }
        let mut bytes = Vec::with_capacity(1 + c.parts.len() * 2);
        let request = match c.request {
            None => 0,
            Some(t) => {
                u8::try_from(1 + c.times().position(|v| v == t).ok_or("Unknown time relay")?)
                    .map_err(|_| "Time relay limit")?
            }
        };
        bytes.push(request);
        for (i, v) in c.state.iter().enumerate() {
            let color = match v.color {
                None => 0,
                Some(rgb) => {
                    1 + c
                        .colors(i)
                        .position(|v| v == rgb)
                        .ok_or("Unknown color relay")?
                }
            };
            if color > 15 || span(c.row(i)) > 1023 || v.tick > 1023 {
                return Err("Room relay limit".into());
            }
            let word = v.tick as u16
                | ((v.active as u16) << 10)
                | ((v.locked as u16) << 11)
                | ((color as u16) << 12);
            bytes.extend(word.to_le_bytes());
        }
        Ok(bytes)
    }
    /// Validate the complete image before committing it. Reuse the save
    /// validator for key, timing and authored relay constraints.
    pub(crate) fn receive_fixtures(&mut self, bytes: &[u8]) -> Result<(), String> {
        let decoded = self.decode_room(bytes)?;
        self.circuit.restore(decoded)
    }
    /// Verify a join snapshot before changing the guest spawn or inventory.
    pub fn check_room(&self, bytes: &[u8], taken: &[NodeId]) -> Result<(), String> {
        let (state, time) = self.decode_room(bytes)?;
        self.circuit.validate(&state, time)?;
        for &id in taken {
            self.pickup_index(id)?;
        }
        Ok(())
    }
    fn decode_room(&self, bytes: &[u8]) -> Result<(Vec<State>, Option<f32>), String> {
        let c = &self.circuit;
        if bytes.len() != 1 + 2 * c.parts.len() || bytes.len() > 513 {
            return Err("Wrong circuit length".into());
        }
        let time = match bytes[0] {
            0 => None,
            n => Some(c.times().nth(n as usize - 1).ok_or("Unknown room time")?),
        };
        let mut state = Vec::with_capacity(c.parts.len());
        for (i, pair) in bytes[1..].chunks_exact(2).enumerate() {
            let word = u16::from_le_bytes([pair[0], pair[1]]);
            let color = match word >> 12 {
                0 => None,
                n => Some(
                    c.colors(i)
                        .nth(n as usize - 1)
                        .ok_or("Unknown room color")?,
                ),
            };
            state.push(State {
                tick: u32::from(word & 1023),
                active: word & 1024 != 0,
                locked: word & 2048 != 0,
                color,
            });
        }
        Ok((state, time))
    }
    /// The host evaluates actual mounted trigger shapes at received feet.
    /// Only the resulting occupancy mask enters the local command journal.
    pub fn room_pressure(&self, feet: Vec3) -> u8 {
        let c = &self.circuit;
        c.parts
            .iter()
            .enumerate()
            .filter(|(_, p)| p.plate.is_some())
            .take(8)
            .enumerate()
            .fold(0, |bits, (bit, (i, _))| {
                bits | ((c.inside(i, feet) as u8) << bit)
            })
    }
    pub(crate) fn valid_pressure(&self, bits: u8) -> bool {
        bits == 0
            || (u8::BITS - bits.leading_zeros()) as usize
                <= self
                    .circuit
                    .parts
                    .iter()
                    .filter(|p| p.plate.is_some())
                    .count()
    }
    /// Explain why a guest cannot use the nearest mounted fixture.
    pub fn room_restricted(&self, feet: Vec3) -> bool {
        self.nearest_room_object(feet)
            .is_some_and(|i| matches!(self.objects[i].kind, Kind::Fixture(_)))
            && self.room_control(feet).is_none()
    }
    /// Only offer ordinary non-quest, non-keyed switches, fires and doors
    /// when the fixture wins the same three-metre scene-order distance test.
    pub fn room_control(&self, feet: Vec3) -> Option<(NodeId, bool)> {
        let index = self.nearest_room_object(feet)?;
        let object = &self.objects[index];
        let Kind::Fixture(i) = object.kind else {
            return None;
        };
        let c = &self.circuit;
        let allowed = |i: usize| {
            let row = c.row(i);
            !row.locked && row.keys.is_empty() && row.unlock.is_empty() && !c.state[i].locked
        };
        if self.routes.contains_key(&index)
            || !allowed(i)
            || !c.parts[i].links.iter().all(|&(j, _)| allowed(j))
        {
            return None;
        }
        Some((object.node, c.state[i].active))
    }
    pub(crate) fn accept_control(
        &mut self,
        feet: Vec3,
        node: NodeId,
        expected: bool,
    ) -> Result<(), String> {
        if self.room_control(feet) != Some((node, expected)) {
            return Err("Unavailable or changed room switch".into());
        }
        let index = self.nearest_room_object(feet).ok_or("Missing switch")?;
        let Kind::Fixture(i) = self.objects[index].kind else {
            return Err("Invalid switch".into());
        };
        self.operate(index, i)
    }
}
