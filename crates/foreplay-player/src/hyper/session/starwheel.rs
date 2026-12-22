// SPDX-License-Identifier: MPL-2.0
//! Optional Wayfarer training. Mirrors the timing roles of Generate Solution,
//! Engage Lock and Release in BP_LockPick_Medieval_01.uasset. The constellations,
//! heat, charge and four successive rounds are original. No inventory capability.
use super::*;

const CIRCLE: i32 = 24000;
const FULL: u16 = 240;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    source: String,
    rates: [f32; 3],
    reset: f32,
    levels: [[f32; 3]; 4],
}
#[derive(Debug)]
pub(super) struct Rules {
    signature: u64,
    phase_step: i32,
    charge: u16,
    release: u16,
    reset: u16,
    levels: [[u16; 3]; 4],
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Run {
    signature: u64,
    start: u32,
    phase: u16,
    light: u16,
    heat: u16,
    wait: u16,
    stage: u8,
    automatic: bool,
    held: bool,
}

/// Angles in turns clockwise from zenith. Widths are radii in turns.
#[derive(Debug, Clone, Copy)]
pub struct StarwheelView {
    pub phase: f32,
    pub target: f32,
    pub radius: f32,
    pub halo: f32,
    pub aligned: bool,
    pub charging: bool,
    pub charge: f32,
    pub heat: f32,
    pub cooldown: f32,
    pub complete: u8,
}
impl Rules {
    pub(super) fn load(dir: &Path, source: &str) -> Result<Option<Self>, String> {
        let path = dir.join("starwheel.json");
        if !path.try_exists().map_err(|e| e.to_string())? {
            return Ok(None);
        }
        let raw = super::super::bounded(&path, 2048)?;
        let r: Profile = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        if r.source != source
            || r.rates != [0.5, 1., 2.]
            || r.reset != 1.
            || r.levels
                != [
                    [0.1, 0.05, 1.],
                    [0.05, 0.025, 2.],
                    [0.033333, 0.015, 3.],
                    [0.025, 0.0125, 4.],
                ]
        {
            return Err("Incompatible starwheel training rules".into());
        }
        Ok(Some(Self {
            signature: super::super::fingerprint(0xcbf29ce484222325, &raw),
            phase_step: (r.rates[0] * CIRCLE as f32 / 120.).round() as i32,
            charge: (r.rates[1] * 2.) as u16,
            release: (r.rates[2] * 2.) as u16,
            reset: (r.reset * 120.) as u16,
            levels: r.levels.map(|[width, tolerance, drain]| {
                [
                    (width * CIRCLE as f32 * 0.5).round() as u16,
                    (tolerance * CIRCLE as f32).round() as u16,
                    drain as u16,
                ]
            }),
        }))
    }
    fn begin(&self, start: u32) -> Run {
        Run {
            signature: self.signature,
            start,
            phase: (CIRCLE / 2) as u16,
            stage: 0,
            light: 0,
            heat: 0,
            wait: 0,
            automatic: false,
            held: false,
        }
    }
    fn valid(&self, j: Run, tick: u32) -> bool {
        j.signature == self.signature
            && j.start <= tick
            && i32::from(j.phase) < CIRCLE
            && j.stage <= 4
            && j.light <= FULL
            && j.wait <= self.reset
            && (j.wait != 0) == (j.heat == FULL)
            && j.heat <= FULL
            && (j.wait == 0 || j.light == 0 && !j.automatic)
            && (j.stage == 4) == (j.light == FULL)
            && (j.stage != 4 || j.heat == 0 && !j.automatic)
    }
    fn target(j: Run) -> i32 {
        // Each subsequent constellation lies between a quarter and three
        // eighths of a turn from its predecessor, including at the seam.
        let stride = 6179 + (j.start % 2513) as i32;
        (CIRCLE / 2 + stride * (i32::from(j.stage.min(3)) + 1)) % CIRCLE
    }
    fn distance(j: Run) -> u16 {
        let d = (i32::from(j.phase) - Self::target(j)).abs();
        d.min(CIRCLE - d) as u16
    }
    fn view(&self, j: Run) -> StarwheelView {
        let [width, tolerance, _] = self.levels[usize::from(j.stage.min(3))];
        StarwheelView {
            phase: f32::from(j.phase) / CIRCLE as f32,
            target: Self::target(j) as f32 / CIRCLE as f32,
            radius: f32::from(width) / CIRCLE as f32,
            halo: f32::from(width + tolerance) / CIRCLE as f32,
            aligned: Self::distance(j) <= width,
            charging: j.automatic || j.held,
            charge: f32::from(j.light) / f32::from(FULL),
            heat: f32::from(j.heat) / f32::from(FULL),
            cooldown: f32::from(j.wait) / 120.,
            complete: j.stage,
        }
    }
    fn step(&self, j: &mut Run, c: Command) {
        if j.stage == 4 {
            return;
        }
        if j.wait > 0 {
            j.wait -= 1;
            if j.wait == 0 {
                j.heat = 0;
            }
            return;
        }
        let axis = if c.movement[0] != 0. {
            c.movement[0]
        } else {
            (c.look[0] / 0.019).clamp(-1., 1.)
        };
        j.phase = (i32::from(j.phase) + (axis * self.phase_step as f32).round() as i32)
            .rem_euclid(CIRCLE) as u16;
        if c.buttons & CONFIRM != 0 {
            j.automatic = !j.automatic;
        }
        j.held = c.buttons & LIFT != 0;
        if !j.held && !j.automatic {
            j.light = j.light.saturating_sub(self.release);
            j.heat = j.heat.saturating_sub(self.release);
            return;
        }
        let [width, tolerance, drain] = self.levels[usize::from(j.stage)];
        match Self::distance(*j) {
            d if d <= width => {
                j.heat = j.heat.saturating_sub(self.release);
                j.light += self.charge;
                if j.light >= FULL {
                    j.stage += 1;
                    j.heat = 0;
                    j.held = false;
                    j.automatic = false;
                    j.light = if j.stage == 4 { FULL } else { 0 };
                }
            }
            d if d <= width + tolerance => j.light = j.light.saturating_sub(1),
            _ => {
                j.light = j.light.saturating_sub(self.release);
                j.heat = (j.heat + self.charge * drain).min(FULL);
                if j.heat == FULL {
                    j.wait = self.reset;
                    j.light = 0;
                    j.automatic = false;
                    j.held = false;
                }
            }
        }
    }
}
impl Campaign {
    fn eligible_wheel(&self) -> bool {
        self.wheel_rules.is_some()
            && self.play.near_treasure()
            && self.play.walking()
            && self.play.wayfarer_enabled()
            && !self.player.mounted
            && self.player.mode == Mode::Grounded
            && self.ride.is_none()
            && !self.jet
            && !self.rolling()
            && !self.sliding()
            && self.play.respawn_seconds().is_none()
    }
    pub fn starwheel_ready(&self) -> bool {
        self.wheel.is_none() && self.eligible_wheel()
    }
    pub fn starwheel(&self) -> Option<StarwheelView> {
        Some(self.wheel_rules.as_ref()?.view(self.wheel?))
    }
    pub(super) fn wheel_input(&mut self, c: Command) -> Command {
        if c.arrival.is_some() || !self.eligible_wheel() {
            self.wheel = None;
            return c;
        }
        let Some(r) = &self.wheel_rules else {
            return c;
        };
        if c.buttons & BACK != 0 {
            if self.wheel.take().is_none() {
                return c;
            }
        } else if let Some(run) = &mut self.wheel {
            r.step(run, c);
        } else if c.buttons & (SPRINT | INTERACT) == SPRINT | INTERACT {
            self.player.velocity = Vec3::ZERO;
            self.wheel = Some(r.begin(self.tick));
        } else {
            return c;
        }
        Command::default()
    }
    pub(super) fn restore_wheel(&mut self, j: Option<Run>) -> Result<(), String> {
        if let Some(run) = j
            && (!self.eligible_wheel()
                || !self
                    .wheel_rules
                    .as_ref()
                    .is_some_and(|r| r.valid(run, self.tick)))
        {
            return Err("Invalid starwheel training session".into());
        }
        self.wheel = j;
        Ok(())
    }
    pub(super) fn wheel_digest(&self, mut h: u64) -> u64 {
        let Some(j) = self.wheel else { return h };
        for v in [
            j.signature,
            j.start as u64,
            j.phase as u64,
            j.light as u64,
            j.heat as u64,
            j.wait as u64,
            j.stage as u64,
            j.automatic as u64,
            j.held as u64,
        ] {
            h = (h ^ v).wrapping_mul(0x100000001b3);
        }
        h
    }
}
