// SPDX-License-Identifier: MPL-2.0
//! LI_Distance. Mirrors AC_CH_PlayerDistance_Checker::Tick Update,
//! AC_PlayerProximity::Proximity Update, and UInterpToMovementComponent::
//! UpdateControlPoints (Engine/Private/Components/InterpToMovementComponent.cpp).
//! Distance is tested against actor origins, at the placed component's cadence.
//! A label only changes after an edge, never on every render frame.
use super::*;
use crate::hyper::{basis, bounded, read_matrix};
use bevy_math::Mat4;

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Target {
    actor: i64,
    radius: f32,
}
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Exhibit {
    property_sha256: String,
    targets: [Target; 2],
    period: u32,
    duration: u32,
    points: Vec<[f32; 3]>,
    labels: [String; 2],
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Snapshot {
    identity: u64,
    // A bit in visited but not in active means the player has left it.
    visited: u8,
    active: u8,
}

#[derive(Debug)]
pub(super) struct Field {
    data: Exhibit,
    nodes: [NodeId; 2],
    positions: [Vec3; 2],
    path: Vec<(f32, Vec3)>,
    moving: Vec<(usize, Mat4)>,
    state: Snapshot,
}

#[derive(Debug, Clone, Copy)]
pub struct ProximityDisplay<'a> {
    pub actor: NodeId,
    pub center: Vec3,
    pub offset: Vec3,
    pub radius: f32,
    pub state: Option<bool>,
    pub labels: &'a [String; 2],
}

impl Field {
    pub(super) fn load(
        root: &Path,
        world: &World,
        placements: &[Placement],
        source: &str,
    ) -> Result<Option<Self>, String> {
        let file = root.join("scene/distance.json");
        if !file.try_exists().map_err(|e| e.to_string())? {
            return Ok(None);
        }
        if file.is_symlink() {
            return Err("Bad proximity layer".into());
        }
        let find = |id: i64| {
            world.scene.nodes.iter().find(|(_, n)| {
                n.properties.get("package_id") == Some(&IrValue::I64(5691))
                    && n.properties.get("export_id") == Some(&IrValue::I64(id))
                    && n.class_name == "BP_PlayerProximity_Example_C"
            })
        };
        let (fixed, orbit) = match (find(25), find(26)) {
            (None, None) => return Ok(None),
            (Some(a), Some(b)) => (a, b),
            _ => return Err("Incomplete proximity exhibit".into()),
        };
        let bytes = bounded(&file, 64 << 10)?;
        let data: Exhibit = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if data.property_sha256 != source
            || data.points.len() != 33
            || data.points[0] != [0.; 3]
            || data.points[32] != data.points[0]
            || data.period != 12
            || data.duration != 2880
            || data
                .labels
                .iter()
                .any(|s| s.is_empty() || s.len() > 96 || s.contains('\0'))
            || data
                .targets
                .iter()
                .enumerate()
                .any(|(i, x)| x.actor != 25 + i as i64 || x.radius != [9., 4.25][i])
        {
            return Err("Bad proximity contract".into());
        }
        let [a, b] = [fixed, orbit].map(|(_, n)| {
            read_matrix(
                n.properties
                    .get("world_cm")
                    .ok_or("No proximity placement")?,
            )
            .map(|m| basis() * m)
        });
        let (a, b) = (a?, b?);
        let positions = [a.w_axis.truncate(), b.w_axis.truncate()];
        let mut path = Vec::with_capacity(33);
        let mut prev = Vec3::ZERO;
        let mut arc = 0.;
        for (i, p) in data.points.iter().enumerate() {
            let v = b.transform_vector3(Vec3::from_array(*p));
            let len = prev.distance(v);
            // All 32 edges were authored as equal chords in centimetres.
            if !v.is_finite()
                || i > 0 && !(1.371..=1.374).contains(&len)
                || (positions[0].distance(positions[1] + v) - 7.).abs() > 0.002
            {
                return Err("Proximity arc mismatch".into());
            }
            arc += len;
            path.push((arc, v));
            prev = v;
        }
        // LI_Distance places an instanced trim around the moving cube.
        // Both are attached to its root. Neither has a blocking body.
        let mut moving = Vec::new();
        for (i, p) in placements.iter().enumerate() {
            if p.owner == *orbit.0 {
                if p.collision || !p.matrix.is_finite() {
                    return Err("Blocking proximity trim".into());
                }
                moving.push((i, p.matrix));
            }
        }
        if moving.len() != 33 {
            return Err(format!("Moving display pieces: {}", moving.len()));
        }
        let identity = crate::hyper::fingerprint(0xcbf29ce484222325, &bytes);
        Ok(Some(Self {
            data,
            nodes: [*fixed.0, *orbit.0],
            positions,
            path,
            moving,
            state: Snapshot {
                identity,
                active: 0,
                visited: 0,
            },
        }))
    }
    fn delta(&self, at: u32) -> Vec3 {
        let phase = (at % self.data.duration) as f32 / self.data.duration as f32;
        let s = self.path.last().unwrap().0 * phase;
        let j = self
            .path
            .partition_point(|(p, _)| *p <= s)
            .clamp(1, self.path.len() - 1);
        let (a, x) = self.path[j - 1];
        let (b, y) = self.path[j];
        x.lerp(y, (s - a) / (b - a))
    }
    fn contacts(&self, tick: u32, players: &[Vec3]) -> u8 {
        let targets = [self.positions[0], self.positions[1] + self.delta(tick)];
        let mut mask = 0;
        for (i, p) in targets.into_iter().enumerate() {
            let radius = self.data.targets[i].radius;
            if players
                .iter()
                .any(|v| v.distance_squared(p) <= radius * radius)
            {
                mask |= 1 << i
            }
        }
        mask
    }
    pub(super) fn sample(&mut self, tick: u32, players: &[Vec3]) {
        if tick.is_multiple_of(self.data.period) {
            let near = self.contacts(tick, players);
            self.state.visited |= near;
            self.state.active = near;
        }
    }
    fn display(&self, index: usize, tick: u32) -> ProximityDisplay<'_> {
        let offset = if index == 1 {
            self.delta(tick)
        } else {
            Vec3::ZERO
        };
        let mask = 1 << index;
        ProximityDisplay {
            actor: self.nodes[index],
            center: self.positions[index] + offset,
            offset,
            radius: self.data.targets[index].radius,
            state: (self.state.visited & mask != 0).then_some(self.state.active & mask != 0),
            labels: &self.data.labels,
        }
    }
}

impl Campaign {
    pub fn proximity_displays(&self) -> Option<[ProximityDisplay<'_>; 2]> {
        let field = self.distance.as_ref()?;
        Some([field.display(0, self.tick), field.display(1, self.tick)])
    }
    pub fn moving_display_parts(&self) -> impl Iterator<Item = (usize, Mat4)> + '_ {
        self.distance.iter().flat_map(|field| {
            let delta = Mat4::from_translation(field.delta(self.tick));
            field.moving.iter().map(move |&(i, m)| (i, delta * m))
        })
    }
    pub(super) fn distance_snapshot(&self) -> Option<Snapshot> {
        self.distance
            .as_ref()
            .map(|d| d.state)
            .filter(|s| s.visited > 0)
    }
    pub(super) fn restore_distances(&mut self, state: Option<Snapshot>) -> Result<(), String> {
        if let Some(s) = state {
            let Some(field) = &mut self.distance else {
                return Err("Distance sensor not mounted".into());
            };
            if s.identity != field.state.identity
                || s.visited == 0
                || s.visited > 3
                || s.active & !s.visited != 0
                || self.tick < field.data.period
            {
                return Err("Bad sensor state".into());
            }
            field.state = s;
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires supplied Hyper mount"]
fn mounted_orbit_and_first_enter_last_exit() -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let mut c = Campaign::open(&dir, &p, p.showcase, Some("5691"))?;
    let f = c.distance.as_mut().ok_or("Missing proximity")?;
    assert_eq!(f.delta(2880), Vec3::ZERO);
    assert!((f.delta(1440).length() - 14.).abs() < 0.002);
    let mut last = Vec3::ZERO;
    for tick in 1..=2880 {
        let d = f.delta(tick);
        assert!((d.distance(last) - 0.01525).abs() < 0.00005);
        last = d
    }
    let near = f.positions[0];
    let far = near + Vec3::Y * 20.;
    f.sample(11, &[near]);
    assert_eq!(f.state.visited, 0);
    f.sample(12, &[near, far]);
    assert_eq!(f.state.active, 1);
    f.sample(24, &[far, near]);
    assert_eq!(f.state.active, 1);
    f.sample(36, &[far, far]);
    assert_eq!(f.state.active, 0);
    assert_eq!(f.display(0, 36).state, Some(false));
    let mut bad = f.state;
    bad.active = 2;
    c.tick = 36;
    assert!(c.restore_distances(Some(bad)).is_err());
    bad.active = 0;
    bad.identity ^= 2;
    assert!(c.restore_distances(Some(bad)).is_err());
    Ok(())
}
