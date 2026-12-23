// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_InteractionPad_Memory, its checker and launch subclass,
//! AC_Actor_Identifier::Add Or Remove Own Affiliation and the Own
//! Affiliations intersection in BFL_Actor_Identifier::Are Actors Affiliated.
//! See scripts/ue_hyper_social.py. Social actors deliberately stay outside
//! the indexed shops, route and inventory object array used by older saves.
use super::*;
use bevy_math::Mat4;
use foreplay_physics::expedition::RADIUS;
use serde::Serialize;

#[derive(Debug, Deserialize, Copy, Clone, PartialEq, Eq)]
enum Event {
    Remember,
    Forget,
    Recall,
    Launch,
    Join,
    Leave,
    Query,
    Resident,
}
#[derive(Debug, Deserialize, Copy, Clone, PartialEq, Eq)]
enum Tag {
    Seen,
    Order,
    Chaos,
    Neutral,
}
impl Tag {
    fn bits(self) -> u8 {
        match self {
            Self::Order => 1,
            Self::Chaos => 2,
            Self::Seen => 4,
            Self::Neutral => 0,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Order => "Order",
            Self::Chaos => "Chaos",
            Self::Neutral => "Unaffiliated",
            Self::Seen => "Has seen player",
        }
    }
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    schema: String,
    property_sha256: String,
    radius: f32,
    height: f32,
    launch: f32,
    entries: BTreeMap<String, (Event, Tag)>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    source: u64,
    flags: u8,
    inside: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fall: Option<u16>,
}
#[derive(Debug)]
struct Pad {
    kind: Event,
    tag: Tag,
    center: Vec3,
    radius: f32,
}
#[derive(Debug, Default)]
pub(super) struct Social {
    source: u64,
    pads: Vec<Pad>,
    people: BTreeMap<NodeId, (Tag, Vec3)>,
    enabled: u8,
    launch: f32,
    pub(super) focus: Option<NodeId>,
    state: Option<Journal>,
    doe: Option<(NodeId, Vec3)>,
}
pub(super) fn mix(seed: u64, bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(seed, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3))
}
pub(super) fn matrix(p: &BTreeMap<String, IrValue>) -> Result<Mat4, String> {
    let Some(IrValue::Array(cols)) = p.get("world_cm") else {
        return Err("Missing pad matrix".into());
    };
    if cols.len() != 16 {
        return Err("Invalid social geometry".into());
    }
    let mut m = [0.; 16];
    for (v, source) in m.iter_mut().zip(cols) {
        let IrValue::F64(value) = source else {
            return Err("Pad transform".into());
        };
        *v = *value as f32;
    }
    let world = crate::hyper::basis() * Mat4::from_cols_array(&m);

    Ok(world)
}
pub(crate) fn sphere(
    p: &BTreeMap<String, IrValue>,
    height: f32,
    size: f32,
) -> Result<(Vec3, f32), String> {
    let world = matrix(p)?;
    let center = world.transform_point3(Vec3::Z * height);
    let radius = size
        * world
            .x_axis
            .truncate()
            .length()
            .min(world.y_axis.truncate().length())
            .min(world.z_axis.truncate().length());
    if !center.is_finite() || !(0.01..=5.).contains(&radius) {
        return Err("Pad bounds".into());
    }

    Ok((center, radius))
}
pub(crate) fn overlaps(feet: Vec3, center: Vec3, radius: f32) -> bool {
    let offset = center - feet;
    let nearest = offset.with_y(offset.y - offset.y.clamp(RADIUS, 1.80 - RADIUS));
    nearest.length_squared() <= (radius + RADIUS).powi(2)
}

pub(crate) fn box_contact(feet: Vec3, center: Vec3, half: Vec3, axis: Vec3) -> bool {
    let diff = feet - center;
    let delta = Vec3::new(diff.dot(axis), diff.y, diff.dot(axis.cross(Vec3::Y)));
    let point = delta.with_y(delta.y + (-delta.y).clamp(RADIUS, 1.8 - RADIUS));
    point.distance_squared(point.clamp(-half, half)) <= RADIUS * RADIUS
}
impl Social {
    pub(super) fn load(root: &Path, scene: &IrScene, properties: &str) -> Result<Self, String> {
        match root.join("social.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "social.json")?;
        let f: File = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if f.schema != "foreplay.hyper.social/1"
            || f.property_sha256 != properties
            || properties.len() != 64
            || !(0.1..=250.).contains(&f.radius)
            || !(0.0..=300.).contains(&f.height)
            || !(0.1..=15.).contains(&f.launch)
            || f.entries.len() != 13
        {
            return Err("Invalid social bindings".into());
        }
        let mut s = Self {
            source: mix(0xcbf29ce484222325, raw.as_bytes()),
            launch: f.launch,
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
            if (*i, *j) == (5722, 28)
                && n.class_name == "BP_ExampleRagdoll_C"
                && root
                    .join("motion/doe.json")
                    .try_exists()
                    .map_err(|e| e.to_string())?
            {
                let raw = read(&root.join("motion"), "doe.json")?;
                let manifest: serde_json::Value =
                    serde_json::from_str(&raw).map_err(|e| e.to_string())?;
                let Some(IrValue::Vec3(pos)) = p.get("position") else {
                    return Err("Ragdoll position".into());
                };
                if manifest["property_sha256"] != properties || s.doe.is_some() {
                    return Err("Ragdoll binding".into());
                }
                s.doe = Some((node, Vec3::from_array(*pos)));
            }
            if !matches!(i, 5549 | 8931) {
                continue;
            }
            let Some(&(kind, tag)) = f.entries.get(&format!("{i}/{j}")) else {
                continue;
            };
            let Some(IrValue::Vec3(pos)) = p.get("position") else {
                return Err("Social position".into());
            };
            let expected = match (kind, tag) {
                (Event::Remember | Event::Forget, Tag::Seen) => "BP_InteractionPad_Memory_C",
                (Event::Recall, Tag::Seen) => "BP_InteractionPad_Memory_Checker_C",
                (Event::Launch, Tag::Seen) => "BP_InteractionPad_Memory_Checker_Action_C",
                (Event::Join, Tag::Order | Tag::Chaos) => "BP_InteractionPad_AddAffiliation_C",
                (Event::Leave, Tag::Order | Tag::Chaos) => "BP_InteractionPad_RemoveAffiliation_C",
                (Event::Query, Tag::Order | Tag::Chaos) => "BP_InteractionPad_TeamAffilition_C",
                (Event::Resident, Tag::Order | Tag::Chaos | Tag::Neutral) => {
                    "BP_AI_Static_Affiliation_C"
                }
                _ => return Err("Social role".into()),
            };
            if n.class_name != expected {
                return Err("Social component class".into());
            }
            if kind == Event::Resident {
                s.people.insert(node, (tag, Vec3::from_array(*pos)));
                continue;
            }
            if s.pads.len() >= 16 {
                return Err("Invalid social geometry".into());
            }
            let (center, radius) = sphere(p, f.height, f.radius)?;
            if matches!(kind, Event::Join | Event::Remember) {
                s.enabled |= tag.bits()
            }
            s.pads.push(Pad {
                kind,
                tag,
                center,
                radius,
            });
        }
        Ok(s)
    }
    pub(super) fn snapshot(&self) -> Option<Journal> {
        self.state.clone()
    }
    pub(super) fn restore(&mut self, v: Option<Journal>) -> Result<(), String> {
        if v.as_ref().is_some_and(|x| {
            x.source != self.source
                || x.fall.is_some_and(|age| age > 360 || self.doe.is_none())
                || x.flags & !self.enabled != 0
                || u32::from(x.inside) >> self.pads.len() != 0
        }) {
            return Err("Invalid social save".into());
        }
        self.state = v;
        Ok(())
    }
    pub(super) fn digest(&self, seed: u64) -> u64 {
        if let Some(v) = &self.state {
            let h = mix(
                mix(mix(seed, &v.source.to_le_bytes()), &[v.flags]),
                &v.inside.to_le_bytes(),
            );
            v.fall.map_or(h, |age| mix(h, &age.to_le_bytes()))
        } else {
            seed
        }
    }
    pub(super) fn affiliation_label(&self) -> Option<&'static str> {
        self.people.get(&self.focus?).map(|(tag, _)| tag.name())
    }
    fn focus(&mut self, feet: Vec3) {
        self.focus = self
            .people
            .iter()
            .filter(|(_, (_, p))| p.distance_squared(feet) < 9.)
            .min_by(|(_, (_, a)), (_, (_, b))| {
                a.distance_squared(feet)
                    .total_cmp(&b.distance_squared(feet))
            })
            .map(|(&n, _)| n)
            .or_else(|| {
                self.doe
                    .filter(|(_, p)| p.distance_squared(feet) < 9.)
                    .map(|(id, _)| id)
            })
    }
    fn touch(&mut self, feet: Vec3) -> (Option<String>, Option<f32>) {
        let mut inside = 0;
        for (i, p) in self.pads.iter().enumerate() {
            if overlaps(feet, p.center, p.radius) {
                inside |= 1u16 << i;
            }
        }
        if inside == 0 && self.state.is_none() {
            return (None, None);
        }
        let s = self.state.get_or_insert(Journal {
            source: self.source,
            flags: 0,
            inside: 0,
            fall: None,
        });
        if let Some(age) = &mut s.fall {
            *age = (*age + 1).min(360)
        }
        let pressed = inside & !s.inside;
        s.inside = inside;
        let mut msg = None;
        let mut impulse = None;
        for (i, p) in self.pads.iter().enumerate() {
            if pressed & (1 << i) == 0 {
                continue;
            }
            let bit = p.tag.bits();
            let name = p.tag.name();
            let has = s.flags & bit != 0;
            msg = Some(match p.kind {
                Event::Remember => {
                    s.flags |= bit;
                    "Memory added · Has seen player".into()
                }
                Event::Forget => {
                    s.flags &= !bit;
                    "Memory removed · Has seen player".into()
                }
                Event::Launch => {
                    if has {
                        impulse = Some(self.launch);
                        "Memory found · Launch".into()
                    } else {
                        "Memory absent · Has seen player".into()
                    }
                }
                Event::Recall if !has => "Memory absent · Has seen player".into(),
                Event::Recall => "Memory found · Has seen player".into(),
                Event::Join => {
                    s.flags |= bit;
                    format!("Joined {name}")
                }
                Event::Leave => {
                    s.flags &= !bit;
                    format!("Left {name}")
                }
                Event::Query => format!(
                    "{name} · {}",
                    if has { "Affiliated" } else { "No affiliation" }
                ),
                Event::Resident => continue,
            })
        }
        (msg, impulse)
    }
}
impl PlayState {
    pub(crate) fn exhibit_doe(&self) -> Option<Vec3> {
        self.social.doe.map(|(_, p)| p)
    }
    pub(crate) fn social_id(&self) -> u64 {
        self.social.source
    }
    pub(super) fn memory_pads(&self) -> Option<[Vec3; 4]> {
        let find = |kind| {
            self.social
                .pads
                .iter()
                .find(|p| p.kind == kind && p.tag == Tag::Seen)
                .map(|p| p.center - Vec3::Y * 1.1)
        };
        Some([
            find(Event::Remember)?,
            find(Event::Forget)?,
            find(Event::Recall)?,
            find(Event::Launch)?,
        ])
    }
    pub(super) fn has_seen_player(&self) -> bool {
        self.social
            .state
            .as_ref()
            .is_some_and(|s| s.flags & Tag::Seen.bits() != 0)
    }
    pub fn memory_display(&self, feet: Vec3) -> Option<bool> {
        self.memory_pads()?
            .iter()
            .any(|&v| v.distance_squared(feet) < 11. * 11.)
            .then(|| self.has_seen_player())
    }
    pub(crate) fn social_focus(&mut self, feet: Vec3) {
        self.social.focus(feet)
    }
    pub(super) fn step_social(&mut self, feet: Vec3, input: PlayInput) -> Option<f32> {
        if !feet.is_finite() {
            return None;
        }
        self.social.focus(feet);
        let (msg, impulse) = self.social.touch(feet);
        if let Some(msg) = msg {
            self.message(msg)
        } else if self.menu == Menu::Walk
            && self.near.is_none()
            && !self.story.active()
            && (input.confirm || input.use_object)
            && let Some(node) = self.social.focus
        {
            if let Some((tag, _)) = self.social.people.get(&node) {
                let status = match self.resident_affinity(node) {
                    Some(true) => "Shared affiliation",
                    _ => "No shared affiliation",
                };
                self.message(format!("{} · {status}", tag.name()));
            } else if self.social.doe.is_some_and(|(id, _)| node == id) {
                let s = self.social.state.get_or_insert(Journal {
                    source: self.social.source,
                    flags: 0,
                    inside: 0,
                    fall: None,
                });
                let down = s.fall.is_none();
                s.fall = down.then_some(0);
                self.message(
                    if down {
                        "Ragdoll simulation"
                    } else {
                        "Standing"
                    }
                    .to_string(),
                );
            }
        }
        impulse
    }
    /// Elapsed simulation ticks for the placed LI_Ragdoll example.
    pub fn ragdoll_age(&self) -> Option<u16> {
        self.social.state.as_ref()?.fall
    }
    pub(super) fn ragdoll_focus(&self) -> bool {
        self.social
            .doe
            .is_some_and(|(id, _)| self.social.focus == Some(id))
    }
    /// Authored team affiliation displays. None means the actor has no
    /// mounted team demonstration. No arbitrary allegiance is inferred.
    pub fn resident_affinity(&self, node: NodeId) -> Option<bool> {
        let (tag, _) = self.social.people.get(&node)?;
        Some(
            self.social
                .state
                .as_ref()
                .is_some_and(|s| s.flags & tag.bits() != 0),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper::{
        Project,
        session::{Campaign, Command},
    };
    use foreplay_platform::save_slot::SaveSlot;
    use std::path::PathBuf;
    fn archive() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite")
    }
    fn scene(name: &str) -> PlayState {
        let path = archive();
        let project = Project::mount(&path).unwrap();
        let world = project.instantiate(project.resolve(name).unwrap()).unwrap();
        PlayState::load(&path, &world.scene).unwrap()
    }
    fn center(s: &PlayState, kind: Event, tag: Tag) -> Vec3 {
        s.social
            .pads
            .iter()
            .find(|p| p.kind == kind && p.tag == tag)
            .unwrap()
            .center
            - Vec3::Y
    }
    fn visit(s: &mut PlayState, kind: Event, tag: Tag) -> Option<f32> {
        let p = center(s, kind, tag);
        s.step(p + Vec3::Y * 6., PlayInput::default());
        s.step_room(p, PlayInput::default(), 0, false)
    }
    #[test]
    #[ignore = "requires mounted Hyper"]
    fn mounted_ragdoll_toggle_and_save() {
        let mut s = scene("LI_Ragdoll");
        let p = s.social.doe.unwrap().1;
        let activate = PlayInput {
            use_object: true,
            ..Default::default()
        };
        s.step_social(p + Vec3::X * 4., activate);
        assert_eq!(s.ragdoll_age(), None);
        s.step_social(p, activate);
        assert_eq!(s.ragdoll_age(), Some(0));
        for _ in 0..60 {
            s.step_social(p, PlayInput::default());
        }
        s = snapshot::roundtrip(&s, "LI_Ragdoll");
        assert_eq!(s.ragdoll_age(), Some(60));
        let mut bad = s.social.snapshot().unwrap();
        bad.fall = Some(361);
        assert!(s.social.restore(Some(bad)).is_err());
        for _ in 0..400 {
            s.step_social(p, PlayInput::default());
        }
        assert_eq!(s.ragdoll_age(), Some(360));
        s.step_social(p, activate);
        assert_eq!(s.ragdoll_age(), None);
    }
    #[test]
    #[ignore = "requires mounted Hyper"]
    fn mounted_membership_memory_and_legacy_save() {
        let mut s = scene("LI_TeamAffiliation");
        assert_eq!((s.social.pads.len(), s.social.people.len()), (6, 3));
        let original = s.digest();
        assert!(
            serde_json::to_value(s.snapshot())
                .unwrap()
                .get("social")
                .is_none()
        );
        s = snapshot::roundtrip(&s, "LI_TeamAffiliation");
        assert_eq!(original, s.digest());
        for tag in [Tag::Order, Tag::Chaos] {
            visit(&mut s, Event::Join, tag);
            assert_ne!(s.digest(), original);
            s = snapshot::roundtrip(&s, "LI_TeamAffiliation");
            for (&node, &(group, _)) in &s.social.people {
                assert_eq!(s.resident_affinity(node), Some(tag == group));
            }
            visit(&mut s, Event::Query, tag);
            assert!(s.status().contains("Affiliated"));
            visit(&mut s, Event::Leave, tag);
            assert!(
                s.social
                    .people
                    .keys()
                    .all(|&n| s.resident_affinity(n) == Some(false))
            );
        }
        let mut s = scene("LI_Memory");
        assert_eq!(s.social.pads.len(), 4);
        assert_eq!(visit(&mut s, Event::Launch, Tag::Seen), None);
        visit(&mut s, Event::Remember, Tag::Seen);
        visit(&mut s, Event::Recall, Tag::Seen);
        assert!(s.status().contains("Memory found"));
        assert_eq!(visit(&mut s, Event::Launch, Tag::Seen), Some(10.));
        s = snapshot::roundtrip(&s, "LI_Memory");
        assert_eq!(
            s.step_room(
                center(&s, Event::Launch, Tag::Seen),
                PlayInput::default(),
                0,
                false
            ),
            None
        );
        let state = s.social.snapshot().unwrap();
        for bad in [
            Journal { source: 0, ..state },
            Journal {
                flags: 255,
                ..state
            },
            Journal {
                inside: u16::MAX,
                ..state
            },
        ] {
            assert!(s.social.restore(Some(bad)).is_err());
            assert_eq!(s.social.snapshot(), Some(state.clone()));
        }
        visit(&mut s, Event::Forget, Tag::Seen);
        assert_eq!(visit(&mut s, Event::Launch, Tag::Seen), None);
    }

    #[test]
    #[ignore = "requires mounted Hyper"]
    fn mounted_pad_launch_journal_and_midair_restore() -> Result<(), String> {
        let root = archive();
        let project = Project::mount(&root)?;
        let mut c = Campaign::open(&root, &project, project.showcase, None)?;
        for kind in [Event::Remember, Event::Launch] {
            let feet = center(&c.play, kind, Tag::Seen);
            c.join_near(feet - Vec3::X * 1.35, 0.)?;
            c.step(Command::default())?;
            assert!(
                c.play
                    .social
                    .state
                    .as_ref()
                    .is_some_and(|s| s.flags & 4 != 0),
                "{kind:?} {feet:?} {:?}",
                c.player.position
            );
        }
        assert_eq!(c.player.velocity.y, 10.);
        let y = c.player.position.y;
        for _ in 0..20 {
            c.step(Command::default())?;
        }
        assert!(c.player.position.y > y + 1.);
        let dir = std::env::temp_dir().join(format!(
            "fp-social-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let slot = SaveSlot::in_directory(&dir, "midair").map_err(|e| e.to_string())?;
        c.save(&slot)?;
        let mut restored = c.load(&slot)?.0;
        assert_eq!(c.digest(), c.verify_replay(&c.export_replay()?)?.digest());
        for _ in 0..140 {
            c.step(Command::default())?;
            restored.step(Command::default())?;
            assert_eq!(c.digest(), restored.digest())
        }
        Ok(())
    }
}
