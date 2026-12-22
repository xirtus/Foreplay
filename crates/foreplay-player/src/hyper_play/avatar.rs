// SPDX-License-Identifier: MPL-2.0
//! Mirrors the overlap branches of BP_InteractPad_ChangeVisualOverride,
//! BP_Health_Example and BP_Example_AvatarReadout. See ue_hyper_avatar.py.
//! Only mutable exhibit state is journalled, separate from the indexed pickups.
use super::*;
use serde::Serialize;
use social::mix;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    property_sha256: String,
    bodies: BTreeMap<i64, bool>,
    health: BTreeMap<i64, [u16; 3]>,
    height: f32,
    radius: f32,
    contact: f32,
    extent: [f32; 3],
    offset: [f32; 3],
    follow: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    source: u64,
    inside: u8,
    body: Option<(u32, bool)>,
    hp: [u16; 4],
    following: bool,
    // Distance is sampled by RefreshReadout on a looping half-second timer.
    #[serde(default, skip_serializing_if = "is_zero")]
    until_refresh: u8,
}

fn is_zero(n: &u8) -> bool {
    *n == 0
}
const REFRESH: u8 = 60;

#[derive(Debug, Clone, Copy)]
enum Role {
    Body(bool),
    Counter(usize, [u16; 3]),
    Identity { half: Vec3, axis: Vec3, reach: f32 },
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Exhibit {
    pub(super) node: NodeId,
    pub(super) center: Vec3,
    radius: f32,
    role: Role,
}
impl Exhibit {
    fn touches(self, feet: Vec3) -> bool {
        if let Role::Identity { half, axis, .. } = self.role {
            return social::box_contact(feet, self.center, half, axis);
        }
        social::overlaps(feet, self.center, self.radius)
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct Exhibits {
    pub(super) pads: BTreeMap<u8, Exhibit>,
    initial: [u16; 4],
    source: u64,
    pub(super) state: Option<Journal>,
}

impl Exhibits {
    pub(super) fn load(root: &Path, scene: &IrScene, properties: &str) -> Result<Self, String> {
        match root.join("avatar.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "avatar.json")?;
        let f: File = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if f.property_sha256 != properties
            || f.bodies.len() != 3
            || f.health.len() != 4
            || !(1.0..=500.).contains(&f.height)
            || !(1.0..=5000.).contains(&f.follow)
        {
            return Err("Invalid avatar bindings".into());
        }
        let mut out = Self {
            source: mix(0xcbf29ce484222325, raw.as_bytes()),
            ..Self::default()
        };
        for (&node, n) in &scene.nodes {
            let p = &n.properties;
            if p.get("hidden") == Some(&IrValue::Bool(true)) {
                continue;
            }
            let (Some(IrValue::I64(i)), Some(IrValue::I64(j))) =
                (p.get("package_id"), p.get("export_id"))
            else {
                continue;
            };
            let (slot, (center, radius), role) = match (*i, *j, n.class_name.as_str()) {
                (5433, 26..=28, "BP_InteractPad_ChangeVisualOverride_C") => {
                    let &secondary = f.bodies.get(j).ok_or("Missing profile")?;
                    (
                        (*j - 26) as u8,
                        social::sphere(p, f.height, f.radius)?,
                        Role::Body(secondary),
                    )
                }
                (100, 31..=34, "BP_Health_Example_C") => {
                    let &vals = f.health.get(j).ok_or("Missing counter")?;
                    if vals.contains(&0) || vals[0] > vals[1] {
                        return Err("Invalid counter".into());
                    }
                    let index = (*j - 31) as usize;
                    out.initial[index] = vals[0];
                    (
                        3 + index as u8,
                        social::sphere(p, 0., f.contact)?,
                        Role::Counter(index, vals),
                    )
                }
                (141, 17, "BP_Example_AvatarReadout_C") => {
                    let m = social::matrix(p)?;
                    let center = m.transform_point3(Vec3::from_array(f.offset));
                    // Project onto the upright trigger's local horizontal axes.
                    let [x, y, z] = f.extent;
                    let axis = m.x_axis.truncate().normalize_or_zero();
                    let half = Vec3::new(
                        m.x_axis.length() * x,
                        m.z_axis.length() * z,
                        m.y_axis.length() * y,
                    );
                    if !center.is_finite()
                        || !half.is_finite()
                        || axis.y.abs() > 0.001
                        || m.z_axis.truncate().normalize_or_zero().y.abs() < 0.999
                        || half.min_element() <= 0.
                        || half.max_element() > 3.
                    {
                        return Err("Invalid readout box".into());
                    }
                    (
                        7,
                        (center, 0.),
                        Role::Identity {
                            half,
                            axis,
                            reach: f.follow * 0.01,
                        },
                    )
                }
                _ => continue,
            };
            if out
                .pads
                .insert(
                    slot,
                    Exhibit {
                        node,
                        center,
                        radius,
                        role,
                    },
                )
                .is_some()
            {
                return Err("Duplicate exhibit".into());
            }
        }
        Ok(out)
    }

    pub(super) fn restore(&mut self, state: Option<Journal>) -> Result<(), String> {
        if let Some(s) = &state {
            let mask = self.pads.keys().fold(0u8, |bits, &id| bits | (1 << id));
            if s.source != self.source
                || self.pads.is_empty()
                || s.inside & !mask != 0
                || (s.following && mask & 128 == 0)
                || s.until_refresh > REFRESH
                || (!s.following && s.until_refresh != 0)
                || s.body.is_some_and(|(v, b)| {
                    v == 0
                        || !self
                            .pads
                            .values()
                            .any(|p| matches!(p.role,Role::Body(body) if body==b))
                })
            {
                return Err("Avatar save binding".into());
            }
            for (i, &hp) in s.hp.iter().enumerate() {
                let Some(Exhibit {
                    role: Role::Counter(_, [start, _, cost]),
                    ..
                }) = self.pads.get(&(3 + i as u8))
                else {
                    if hp != 0 {
                        return Err("Missing counter".into());
                    }
                    continue;
                };
                if hp > *start || hp != 0 && !(start - hp).is_multiple_of(*cost) {
                    return Err("Invalid health save".into());
                }
            }
        }
        self.state = state;
        Ok(())
    }
    pub(super) fn digest(&self, seed: u64) -> u64 {
        let Some(s) = &self.state else { return seed };
        let mut h = mix(seed, &s.source.to_le_bytes());
        h = mix(h, &[s.inside, s.following as u8]);
        if s.until_refresh > 0 {
            h = mix(h, &[s.until_refresh]);
        }
        if let Some((epoch, b)) = s.body {
            h = mix(mix(h, &epoch.to_le_bytes()), &[b as u8])
        }
        for hp in s.hp {
            h = mix(h, &hp.to_le_bytes())
        }
        h
    }

    pub(super) fn step(&mut self, feet: Vec3) -> Option<String> {
        if !feet.is_finite() {
            return None;
        }
        let mut mask = 0u8;
        for (&id, &p) in &self.pads {
            if p.touches(feet) {
                mask |= 1 << id
            }
        }
        if mask == 0 && self.state.is_none() {
            return None;
        }
        let state = self.state.get_or_insert(Journal {
            source: self.source,
            inside: 0,
            body: None,
            hp: self.initial,
            following: false,
            until_refresh: 0,
        });
        let entered = mask & !state.inside;
        state.inside = mask;
        let mut msg = None;
        for (&id, p) in &self.pads {
            if let Role::Identity { reach, .. } = p.role
                && state.following
            {
                state.until_refresh = state.until_refresh.saturating_sub(1);
                if state.until_refresh == 0 {
                    state.following = p.center.distance_squared(feet) < reach * reach;
                    if state.following {
                        state.until_refresh = REFRESH
                    }
                }
            }
            if entered & (1 << id) == 0 {
                continue;
            }
            match p.role {
                Role::Body(secondary) => {
                    let epoch = state.body.map_or(1, |(v, _)| v.wrapping_add(1).max(1));
                    state.body = Some((epoch, secondary));
                    msg = Some(format!(
                        "Appearance / Profile {}",
                        if secondary { 2 } else { 1 }
                    ));
                }
                Role::Counter(i, [_, max, cost]) => {
                    state.hp[i] = state.hp[i].saturating_sub(cost);
                    msg = Some(format!("Display {} / HP {} of {max}", i + 1, state.hp[i]));
                }
                Role::Identity { .. } => {
                    // HandleExample calls RefreshReadout immediately, and
                    // binds the next check to a new timer even on re-entry.
                    state.following = true;
                    state.until_refresh = REFRESH;
                }
            }
        }
        msg
    }
}
impl PlayState {
    /// Monotone event revision and requested secondary profile. Consume only
    /// when the revision changes so a later manual wardrobe choice can stick.
    pub fn body_request(&self) -> Option<(u32, bool)> {
        self.avatar.state.as_ref()?.body
    }
    pub fn actor_health(&self, node: NodeId) -> Option<(u16, u16)> {
        let Role::Counter(i, [start, max, _]) =
            self.avatar.pads.values().find(|p| p.node == node)?.role
        else {
            return None;
        };
        Some((self.avatar.state.as_ref().map_or(start, |s| s.hp[i]), max))
    }
    /// Authored start, maximum, decrement. The renderer uses this bounded
    /// list to bake each possible numeric message once.
    pub fn health_screens(&self) -> impl Iterator<Item = (NodeId, [u16; 3])> + '_ {
        self.avatar.pads.values().filter_map(|p| match p.role {
            Role::Counter(_, triple) => Some((p.node, triple)),
            _ => None,
        })
    }
    pub fn avatar_screen(&self) -> Option<(NodeId, bool)> {
        self.avatar
            .pads
            .get(&7)
            .map(|p| (p.node, self.tracking_avatar()))
    }
    pub(super) fn tracking_avatar(&self) -> bool {
        self.avatar.state.as_ref().is_some_and(|s| s.following)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires private Hyper mount"]
    fn appearance_legacy_and_invalid_journals() -> Result<(), String> {
        use crate::hyper::{Project, session::Campaign};
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let project = Project::mount(&dir)?;
        let c = Campaign::open(&dir, &project, project.showcase, Some("5433"))?;
        let snapshot = serde_json::to_value(c.play.snapshot()).map_err(|e| e.to_string())?;
        assert!(snapshot.get("avatar").is_none());
        let mut exhibits = c.play.avatar.clone();
        exhibits.restore(None)?;
        assert_eq!(exhibits.digest(123), 123);
        let center = exhibits.pads[&3].center;
        exhibits.step(center);
        let mut invalid = exhibits.state.clone().unwrap();
        invalid.source ^= 1;
        assert!(exhibits.restore(Some(invalid)).is_err());
        let mut invalid = exhibits.state.clone().unwrap();
        invalid.hp[0] = 23;
        assert!(exhibits.restore(Some(invalid)).is_err());
        for _ in 0..2 {
            exhibits.step(center + Vec3::X * 5.);
            exhibits.step(center);
            assert_eq!(exhibits.state.as_ref().unwrap().hp[0], 0);
        }
        Ok(())
    }
}
