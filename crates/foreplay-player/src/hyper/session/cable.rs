// SPDX-License-Identifier: MPL-2.0
//! Local replacement for the missing BP_Zipline class. Only the owner,
//! component attachment graph and two pole transforms are authored.
use super::*;
use bevy_math::Mat4;

#[derive(Clone, Copy, Debug)]
pub(super) struct Cable {
    poles: [Vec3; 2],
    stops: [Vec3; 2],
}
#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
#[serde(deny_unknown_fields)]
pub(super) struct Ride {
    start: Vec3,
    reverse: bool,
    age: u16,
}
const END: u16 = 270;
impl Cable {
    pub(super) fn mount(
        world: &World,
        h: &Ground,
        m: Option<Movement>,
    ) -> Result<Option<Self>, String> {
        let Some(m) = m else { return Ok(None) };
        let Some(n) = world.scene.nodes.values().find(|n| {
            n.class_name == "BP_Zipline_C"
                && n.properties.get("package_id") == Some(&IrValue::I64(5434))
                && n.properties.get("export_id") == Some(&IrValue::I64(94))
                && n.properties.get("hidden") != Some(&IrValue::Bool(true))
        }) else {
            return Ok(None);
        };
        let Some(IrValue::Array(values)) = n.properties.get("world_cm") else {
            return Err("Cable transform".into());
        };
        if values.len() != 16 {
            return Err("Cable placement".into());
        }
        let mut a = [0.; 16];
        for (x, v) in a.iter_mut().zip(values) {
            let IrValue::F64(y) = v else {
                return Err("Pole axis".into());
            };
            *x = *y as f32;
        }
        let pose = super::super::basis() * Mat4::from_cols_array(&a);
        let poles = m.poles.map(|p| pose.transform_point3(p.into()));
        let [a, b] = poles;
        if !(5. ..=20.).contains(&a.distance(b)) || !(2. ..=8.).contains(&(b.y - a.y)) {
            return Err("Cable span".into());
        }
        // Pole A touches the edge of an approach plinth. Leave room for
        // the player radius and descend to supported floor at both ends.
        let mut stops = [a.lerp(b, 0.055), b];
        for p in &mut stops {
            let y = h.floor(p.x, p.z, p.y + 0.2);
            if (p.y - y).abs() > 2. || h.blocked(p.with_y(y), RADIUS) {
                return Ok(None);
            }
            p.y = y;
        }
        Ok(Some(Self { poles, stops }))
    }
    fn sample(self, r: Ride, t: u16) -> Vec3 {
        let [a, b] = self.poles;
        let mut handles = [a.lerp(b, 0.055), b];
        if r.reverse {
            handles.reverse()
        }
        let (p, q, f) = match t {
            0..=48 => (r.start, handles[0], f32::from(t) / 48.),
            49..=222 => (handles[0], handles[1], f32::from(t - 48) / 174.),
            _ => (
                handles[1],
                self.stops[usize::from(!r.reverse)],
                f32::from(t - 222) / 48.,
            ),
        };
        p.lerp(q, f * f * (3. - 2. * f))
    }
}

impl Campaign {
    /// Original, transformed foot-level pole origins, A then B.
    pub fn zipline(&self) -> Option<[Vec3; 2]> {
        Some(self.cable?.poles)
    }
    /// Blend toward the overhead grip during boarding and away on release.
    pub fn ride_grip(&self) -> Option<f32> {
        let age = self.ride?.age;
        let x = (f32::from(age.min(END - age)) / 48.).min(1.);
        Some(x * x * (3. - 2. * x))
    }
    pub fn riding(&self) -> bool {
        self.ride.is_some()
    }
    fn free(&self, p: Vec3) -> bool {
        !self.floor.blocked(p, RADIUS)
            && !self.play.building_blocked(p, RADIUS)
            && self.floor.floor(p.x, p.z, p.y + 0.35) <= p.y + 0.01
    }
    fn candidate(&self) -> Option<Ride> {
        let c = self.cable?;
        if self.riding()
            || self.player.mode != Mode::Grounded
            || self.player.mounted
            || !self.play.walking()
            || self.play.narrative_actor().is_some()
            || !self.play.action().is_empty()
        {
            return None;
        }
        let p = self.player.position;
        let i = c.stops.iter().position(|s| p.distance(*s) <= 1.5)?;
        let r = Ride {
            start: p,
            reverse: i == 1,
            age: 0,
        };
        (1..=48).all(|t| self.free(c.sample(r, t))).then_some(r)
    }
    pub fn zip_prompt(&self) -> Option<&'static str> {
        if self.riding() {
            return Some("Riding cable");
        }
        Some(if self.candidate()?.reverse {
            "Ride cable down"
        } else {
            "Ride cable up"
        })
    }
    pub(super) fn ride_tick(&mut self, c: Command) -> bool {
        let Some(line) = self.cable else { return false };
        if self.ride.is_none()
            && c.buttons & INTERACT != 0
            && c.buttons & !(INTERACT | GUEST | MIRROR_CIRCUIT | 0xff000000) == 0
        {
            self.ride = self.candidate();
        }
        let Some(mut r) = self.ride else { return false };
        r.age += 1;
        let from = self.player.position;
        let next = line.sample(r, r.age);
        let n = ((next - from).length() / 0.04).ceil().max(1.) as u32;
        if n > 8 || !(1..=n).all(|i| self.free(from.lerp(next, i as f32 / n as f32))) {
            self.ride = None;
            self.player.mode = Mode::Airborne;
            self.player.velocity = Vec3::ZERO;
            return true;
        }
        self.player.position = next;
        self.player.yaw = (self.player.yaw + c.look[0] + std::f32::consts::PI)
            .rem_euclid(std::f32::consts::TAU)
            - std::f32::consts::PI;
        self.player.pitch = (self.player.pitch + c.look[1]).clamp(-1.43, 1.43);
        self.player.mode = if r.age == END {
            Mode::Grounded
        } else {
            Mode::Airborne
        };
        self.player.velocity = if r.age == END {
            Vec3::ZERO
        } else {
            (next - from) * 120.
        };
        self.ride = (r.age < END).then_some(r);
        true
    }
    pub(super) fn valid_ride(&self) -> bool {
        let Some(r) = self.ride else { return true };
        let Some(line) = self.cable else { return false };
        (1..END).contains(&r.age)
            && r.start.is_finite()
            && r.start.distance(line.stops[usize::from(r.reverse)]) <= 1.5
            && self.player.mode == Mode::Airborne
            && !self.player.mounted
            && self.player.position.distance(line.sample(r, r.age)) < 0.001
            && self
                .player
                .velocity
                .distance((line.sample(r, r.age) - line.sample(r, r.age - 1)) * 120.)
                < 0.001
    }
    pub(super) fn ride_digest(&self, mut h: u64) -> u64 {
        if let Some(r) = self.ride {
            for v in r
                .start
                .to_array()
                .map(f32::to_bits)
                .into_iter()
                .chain([u32::from(r.reverse), u32::from(r.age)])
            {
                h = (h ^ u64::from(v)).wrapping_mul(0x100000001b3)
            }
        }
        h
    }
}
