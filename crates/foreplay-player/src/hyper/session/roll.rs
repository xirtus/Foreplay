// SPDX-License-Identifier: MPL-2.0
//! Mirrors Dodging, Initialize Dodge, Calculate Dodge Direction
//! (AC_CH_Extended_Mover) and Is Dodge Enabled (AC_CH_Extended_Movement_Shared).
//! A valid existing ledge traversal wins. Open ground uses the authored roll.
use super::*;
use foreplay_core::mounted_motion::MountedMotion;
use foreplay_physics::expedition::HZ;

#[derive(Deserialize)]
struct Clip {
    index: String,
    file_id: u32,
}
#[derive(Deserialize)]
struct Settings {
    version: u8,
    delay: f32,
    threshold: f32,
    clip: Clip,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Active {
    ticks: u16,
    yaw: f32,
}

#[derive(Default, Debug)]
pub(super) struct Roll {
    pub(super) signature: u64,
    pub(super) from: u32,
    pub(super) active: Option<Active>,
    delay: u16,
    threshold: f32,
    speed: Vec<f32>,
}
impl Roll {
    pub(super) fn load(dir: &Path) -> Result<Self, String> {
        let bank = dir.join("motion");
        let path = bank.join("roll.json");
        if !path.try_exists().map_err(|e| e.to_string())? {
            return Ok(Self::default());
        }
        let file = crate::hyper::bounded(&path, 32 << 10)?;
        let cfg: Settings = serde_json::from_slice(&file).map_err(|e| e.to_string())?;
        if cfg.version != 1
            || cfg.clip.file_id != 4015
            || cfg.clip.index != "4015.fpclip"
            || !(0.01..0.4).contains(&cfg.delay)
            || !(0.01..1.).contains(&cfg.threshold)
        {
            return Err("Invalid mounted roll configuration".into());
        }
        let index = crate::hyper::bounded(&bank.join(&cfg.clip.index), 4 << 20)?;
        let native = crate::hyper::bounded(&bank.join("native/4015.fpclip.fp"), 8 << 20)?;
        let mut motion =
            MountedMotion::from_cooked(&index, &native, false).map_err(|e| e.to_string())?;
        if !(0.35..=2.).contains(&motion.duration) {
            return Err("Invalid roll duration".into());
        }
        let samples = (motion.duration * f64::from(HZ)).round() as u16;
        let mut speed = Vec::with_capacity(samples as usize);
        let mut previous = None;
        for i in 0..=samples {
            let t = motion.duration * f64::from(i) / f64::from(samples);
            let root = motion
                .sample_local(t, false)
                .map_err(|e| e.to_string())?
                .joints[0]
                .translation;
            if let Some(before) = previous {
                let delta: Vec3 = root - before;
                // The clip advances along local X (UE Y). Keep capsule support
                // on the queried floor, accounting only for longitudinal motion.
                let s = delta.x * HZ as f32;
                if !(0.0..=8.).contains(&s) || delta.z.abs() > 0.002 || delta.y.abs() > 0.002 {
                    return Err(format!(
                        "Unexpected roll root motion at sample {i}: {delta:?}"
                    ));
                }
                speed.push(s);
            }
            previous = Some(root);
        }
        let signature = [file, index, native]
            .iter()
            .fold(0xcbf29ce484222325, |h, bytes| {
                crate::hyper::fingerprint(h, bytes)
            });
        Ok(Self {
            signature,
            delay: (cfg.delay * HZ as f32).round() as u16,
            threshold: cfg.threshold,
            speed,
            ..Default::default()
        })
    }
    fn end(&self) -> u16 {
        self.delay + self.speed.len() as u16
    }
    pub(super) fn record(&self) -> Option<(u64, Active)> {
        self.active.map(|a| (self.signature, a))
    }
    pub(super) fn restore(&mut self, saved: Option<(u64, Active)>) -> Result<(), String> {
        if let Some((key, a)) = saved {
            if key != self.signature
                || a.ticks == 0
                || a.ticks > self.end()
                || !(-std::f32::consts::PI..=std::f32::consts::PI).contains(&a.yaw)
            {
                return Err("Stale roll checkpoint".into());
            }
            self.active = Some(a)
        }
        Ok(())
    }
    pub(super) fn digest(&self, h: u64) -> u64 {
        self.active.map_or(h, |a| {
            (h ^ self.signature ^ (u64::from(a.ticks) << 32) ^ u64::from(a.yaw.to_bits()))
                .wrapping_mul(0x100000001b3)
        })
    }
}

impl Campaign {
    pub fn rolling(&self) -> bool {
        self.roll.active.is_some()
    }
    /// Progress after the source delay. The entry turn has no montage pose.
    pub fn roll_pose(&self) -> Option<f32> {
        let age = self.roll.active?.ticks.checked_sub(self.roll.delay)?;
        Some(f32::from(age) / self.roll.speed.len() as f32)
    }
    pub(super) fn valid_roll(&self) -> bool {
        self.roll
            .active
            .is_none_or(|a| self.can_roll() && u32::from(a.ticks) <= self.tick)
    }
    pub(super) fn can_roll(&self) -> bool {
        self.roll.signature != 0
            && self.tick >= self.roll.from
            && self.slide_eligible()
            && !self.player.first_person
            && !self.sliding()
            && self.last_command.buttons & CROUCH == 0
            && self.play.walking()
            && self.play.movement_scale() > 0.
    }
    /// Stage the direction change before movement. Do not publish it until
    /// the original controller confirms the step, including any vault.
    pub(super) fn roll_request(
        &self,
        movement: &mut Vec3,
        tuning: &mut MovementTuning,
    ) -> Option<Active> {
        if (self.roll.active.is_none() && self.last_command.buttons & VAULT == 0)
            || !self.can_roll()
        {
            return None;
        }
        if let Some(mut a) = self.roll.active {
            if a.ticks >= self.roll.end() {
                return None;
            }
            let speed = if a.ticks >= self.roll.delay {
                self.roll.speed[(a.ticks - self.roll.delay) as usize]
            } else {
                0.
            };
            *movement = Vec3::new(a.yaw.sin(), 0., -a.yaw.cos());
            *tuning = MovementTuning {
                walk: speed,
                sprint: speed,
                acceleration: 1000.,
            };
            a.ticks += 1;
            return Some(a);
        }
        let yaw = if movement.with_y(0.).length() > self.roll.threshold {
            movement.x.atan2(-movement.z)
        } else {
            self.yaw.sin().atan2(self.yaw.cos())
        };
        Some(Active { ticks: 1, yaw })
    }
    pub(super) fn finish_roll(&mut self, requested: Option<Active>, blocked: bool) {
        self.roll.active = requested.filter(|a| self.can_roll() && (a.ticks == 1 || !blocked));
        if let Some(a) = self.roll.active {
            self.yaw = a.yaw;
            if a.ticks == self.roll.end() {
                self.player.velocity = Vec3::ZERO;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mount() -> Result<Campaign, String> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let p = Project::mount(&dir)?;
        Campaign::open(&dir, &p, p.showcase, Some("5434"))
    }

    #[test]
    #[ignore = "requires mounted Hyper motion"]
    fn roll_replay_legacy_and_stale_phase() -> Result<(), String> {
        let mut c = mount()?;
        let mut record = None;
        roll_tour(&mut c, |g, tag| {
            if tag == "roll" {
                record = Some(g.export_replay())
            }
        })?;
        let bytes = record.ok_or("Missing midpoint")??;
        let mut live = c.verify_replay(&bytes)?;
        assert!(live.rolling());
        let (key, mut phase) = live.roll.record().unwrap();
        phase.ticks = u16::MAX;
        assert!(live.roll.restore(Some((key, phase))).is_err());
        let mut tape: Snapshot = serde_json::from_slice(&bytes).unwrap();
        tape.roll_v1 = Some((key ^ 1, 0));
        assert!(
            c.verify_replay(&serde_json::to_vec(&tape).unwrap())
                .is_err()
        );
        let mut before = mount()?;
        before.roll.from = u32::MAX;
        for (n, cmd) in &tape.runs {
            for _ in 0..*n {
                before.step(*cmd)?;
            }
        }
        assert!(!before.rolling());
        tape.roll_v1 = None;
        tape.digest = before.digest();
        let mut upgraded = c.verify_replay(&serde_json::to_vec(&tape).unwrap())?;
        assert_eq!(upgraded.roll.from, before.tick);
        upgraded.step(Command {
            buttons: VAULT,
            ..Default::default()
        })?;
        assert!(upgraded.rolling());
        assert_eq!(
            upgraded.verify_replay(&upgraded.export_replay()?)?.digest(),
            upgraded.digest()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires mounted Hyper movement yard"]
    fn roll_stops_against_mounted_block() -> Result<(), String> {
        let mut c = mount()?;
        let mut edge = None;
        catch_tour(&mut c, |g, tag| {
            if tag == "edge" {
                edge = Some(g.export_replay())
            }
        })?;
        let mut g = c.verify_replay(&edge.ok_or("Missing edge")??)?;
        let lip = g.player.position;
        for _ in 0..45 {
            g.step(Command {
                movement: [0., 0., -1.],
                ..Default::default()
            })?;
        }
        for _ in 0..45 {
            g.step(Command::default())?;
        }
        let start = g.player.position;
        let dir = (lip - start).normalize();
        g.step(Command {
            buttons: VAULT,
            movement: [0., 0., 1.],
            ..Default::default()
        })?;
        assert!(g.rolling());
        while g.rolling() {
            g.step(Command::default())?;
        }
        let travel = (g.player.position - start).dot(dir);
        let advance = (g.player.position - lip).dot(dir);
        eprintln!("roll stopped {travel:.3} m after start, {advance:.3} m past catch approach");
        assert!((0.5..2.95).contains(&travel) && (0.0..0.78).contains(&advance));
        assert_eq!(g.player.mode, Mode::Grounded);
        Ok(())
    }
}
