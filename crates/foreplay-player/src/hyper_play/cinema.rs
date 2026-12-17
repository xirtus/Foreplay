// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_InteractionPad_StartSequence::BeginOverlap Local and the
//! AC_PC_SequenceManager skip path. Core map overrides only. Camera transforms
//! are presentation data. The deterministic journal stores only time and IDs.
use super::*;
use bevy_math::Quat;

const DURATION: u32 = 600;
// 24,000 MovieScene ticks per second, 120 simulation steps per second.
// Key 6 precedes the exclusive end by one 30 fps frame.
const KEYS: [u32; 7] = [0, 20000, 40000, 60000, 80000, 100000, 119200];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cinematic {
    pub eye: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
    /// Horizontal field of view in radians.
    pub horizontal_fov: f32,
    pub elapsed: u32,
    pub duration: u32,
    pub skippable: bool,
    pub sequence: u32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Shot {
    export: u32,
    package: u32,
    skippable: bool,
    fov: f32,
    // Value and two unweighted derivatives per MovieScene tick.
    axes: [[[f64; 3]; 7]; 6],
}
impl Shot {
    fn sample(&self, elapsed: u32) -> Cinematic {
        let t = (elapsed * 200).min(KEYS[6]);
        let i = KEYS.partition_point(|&n| n <= t).min(6) - 1;
        let span = (KEYS[i + 1] - KEYS[i]) as f64;
        let u = (t - KEYS[i]) as f64 / span;
        let [x, y, z, roll, pitch, yaw] = std::array::from_fn(|axis| {
            let [a, _, leave] = self.axes[axis][i];
            let [b, arrive, _] = self.axes[axis][i + 1];
            // Cubic Hermite form of the unweighted channel handles.
            let v = 1. - u;
            (a * v * v * (1. + 2. * u)
                + b * u * u * (1. + 2. * v)
                + span * u * v * (leave * v - arrive * u)) as f32
        });
        let q = Quat::from_rotation_z(yaw.to_radians())
            * Quat::from_rotation_y(-pitch.to_radians())
            * Quat::from_rotation_x(-roll.to_radians());
        let dir = |axis| crate::hyper::world_position(q * axis).normalize();
        Cinematic {
            eye: crate::hyper::world_position(Vec3::new(x, y, z)),
            forward: dir(Vec3::X),
            up: dir(Vec3::Z),
            horizontal_fov: self.fov.to_radians(),
            elapsed,
            duration: DURATION,
            skippable: self.skippable,
            sequence: self.package,
        }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    version: u8,
    property_sha256: String,
    entries: [Shot; 2],
}

#[derive(Debug)]
struct Screen {
    shot: Shot,
    center: Vec3,
    radius: f32,
}
#[derive(Debug, Clone, Copy, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    source: u64,
    contact: Option<u32>,
    playing: Option<(u32, u32)>,
}

#[derive(Debug, Default)]
pub(super) struct Cinema {
    screens: Vec<Screen>,
    source: u64,
    contact: Option<u32>,
    playing: Option<(u32, u32)>,
    suspended: bool,
}
impl Cinema {
    pub(super) fn load(root: &Path, scene: &IrScene, properties: &str) -> Result<Self, String> {
        let mut r = Self::default();
        if scene.name != "Map_GDS-C_Showcase"
            || !root
                .join("scene-sequences.json")
                .try_exists()
                .map_err(|e| e.to_string())?
        {
            return Ok(r);
        }
        let raw = read(root, "scene-sequences.json")?;
        let f: File = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if f.version != 1 || f.property_sha256 != properties {
            return Err("Incompatible Core camera tracks".into());
        }
        for shot in f.entries {
            if !matches!(
                (shot.export, shot.package, shot.skippable),
                (31, 9459, true) | (32, 9458, false)
            ) || shot.fov != 90.
                || r.target(shot.export).is_some()
                || shot.axes.iter().flatten().any(|&[v, a, b]| {
                    !v.is_finite()
                        || v.abs() > 1e6
                        || !a.is_finite()
                        || !b.is_finite()
                        || a.abs() > 1.
                        || b.abs() > 1.
                })
            {
                return Err("Invalid Core camera".into());
            }
            let mut pads = scene.nodes.values().filter(|n| {
                n.class_name == "BP_InteractionPad_StartSequence_C"
                    && n.properties.get("package_id") == Some(&IrValue::I64(8882))
                    && n.properties.get("export_id") == Some(&IrValue::I64(shot.export.into()))
                    && n.properties.get("hidden") != Some(&IrValue::Bool(true))
            });
            let pad = pads.next().ok_or("Missing sequence pad")?;
            if pads.next().is_some() {
                return Err("Duplicate sequence pad".into());
            }
            let (center, radius) = social::sphere(&pad.properties, 110., 100.)?;
            r.screens.push(Screen {
                shot,
                center,
                radius,
            });
        }
        r.source = social::mix(0xcbf29ce484222325, raw.as_bytes());
        Ok(r)
    }
    pub(super) fn target(&self, id: u32) -> Option<Vec3> {
        self.screens
            .iter()
            .find(|s| s.shot.export == id)
            .map(|s| s.center)
    }
    fn shot(&self, package: u32) -> Option<&Shot> {
        self.screens
            .iter()
            .find(|s| s.shot.package == package)
            .map(|s| &s.shot)
    }
    pub(super) fn snapshot(&self) -> Option<Journal> {
        (self.playing.is_some() || self.contact.is_some()).then_some(Journal {
            source: self.source,
            playing: self.playing,
            contact: self.contact,
        })
    }
    pub(super) fn restore(&mut self, s: Option<Journal>) -> Result<(), String> {
        let Some(j) = s else {
            return Ok(());
        };
        if j.source != self.source
            || j.contact.is_none() && j.playing.is_none()
            || j.contact.is_some_and(|id| self.shot(id).is_none())
            || j.playing
                .is_some_and(|(id, t)| t >= DURATION || self.shot(id).is_none())
        {
            return Err("Invalid cinematic state".into());
        }
        self.contact = j.contact;
        self.playing = j.playing;
        Ok(())
    }
    pub(super) fn digest(&self, seed: u64) -> u64 {
        let Some(j) = self.snapshot() else {
            return seed;
        };
        let mut h = social::mix(seed, &j.source.to_le_bytes());
        let (id, t) = j.playing.unwrap_or_default();
        for n in [j.contact.unwrap_or_default(), id, t] {
            h = social::mix(h, &n.to_le_bytes());
        }
        h
    }
    pub(super) fn step(&mut self, feet: Vec3, confirm: bool, available: bool) -> bool {
        if self.suspended || self.screens.is_empty() {
            return false;
        }
        let hit = self
            .screens
            .iter()
            .find(|p| social::overlaps(feet, p.center, p.radius))
            .map(|s| s.shot.package);
        let entered = self.contact != hit;
        self.contact = hit;
        if let Some((id, t)) = self.playing {
            self.playing = (t + 1 < DURATION
                && !(confirm && self.shot(id).is_some_and(|s| s.skippable)))
            .then_some((id, t + 1));
            true
        } else if entered
            && available
            && let Some(id) = hit
        {
            self.playing = Some((id, 0));
            true
        } else {
            false
        }
    }
}
impl PlayState {
    pub fn cinematic(&self) -> Option<Cinematic> {
        let (id, t) = self.cinema.playing?;
        Some(self.cinema.shot(id)?.sample(t))
    }
    pub(crate) fn showing_sequence(&self) -> bool {
        self.cinema.playing.is_some()
    }
    pub(crate) fn cinema_source(&self) -> u64 {
        self.cinema.source
    }
    pub(crate) fn suspend_cinema(&mut self, v: bool) {
        self.cinema.suspended = v;
    }
    pub(crate) fn stop_cinema(&mut self) {
        self.cinema.playing = None;
        self.cinema.contact = None;
    }
}

#[test]
#[ignore = "requires local Hyper mount"]
fn mounted_cinema_channels_contacts_and_skip() -> Result<(), String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = crate::hyper::Project::mount(&root)?;
    let mut s = PlayState::load(&root, &p.instantiate(p.showcase)?.scene)?;
    for (k, id, skip) in [(32, 9458, false), (31, 9459, true)] {
        let center = s.cinema.target(k).ok_or("Missing pad")?;
        let mut prev = None;
        for t in 0..600 {
            s.step(center, PlayInput::default());
            let frame = s.cinematic().ok_or("No camera")?;
            assert_eq!(
                (frame.elapsed, frame.sequence, frame.skippable),
                (t, id, skip)
            );
            assert!(
                frame.eye.is_finite()
                    && frame.up.is_normalized()
                    && frame.forward.is_normalized()
                    && frame.up.dot(frame.forward).abs() < 0.00001
            );
            if let Some(v) = prev {
                assert!(frame.eye.distance(v) < 1.);
            }
            if t % 100 == 0 || t >= 596 {
                let shot = s.cinema.shot(id).unwrap();
                let i = if t >= 596 { 6 } else { t as usize / 100 };
                let pos =
                    Vec3::from_array(std::array::from_fn(|axis| shot.axes[axis][i][0] as f32));
                assert!(crate::hyper::world_position(pos).distance(frame.eye) < 0.0001);
            }
            prev = Some(frame.eye);
        }
        s.step(center, PlayInput::default());
        assert!(s.cinematic().is_none());
        s.step(center, PlayInput::default());
        assert!(s.cinematic().is_none());
        s.step(center + Vec3::Y * 10., PlayInput::default());
        s.step(center, PlayInput::default());
        s.step(
            center,
            PlayInput {
                confirm: true,
                ..Default::default()
            },
        );
        assert_eq!(s.cinematic().is_none(), skip);
        let mut bad = s.cinema.snapshot().unwrap();
        bad.playing = Some((id, 600));
        assert!(s.cinema.restore(Some(bad)).is_err());
        s.stop_cinema();
    }
    Ok(())
}
