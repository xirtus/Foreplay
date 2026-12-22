// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_InteractionPad_InformationPrompt, its CustomWidget counterpart
//! and BP_Overlap_InformationPrompt. Only the mounted non-stacking mode is
//! emitted by scripts/ue_hyper_prompts.py. Each anchor owns one live timer.
use super::*;
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InformationPrompt<'a> {
    pub row: u8,
    pub column: u8,
    pub title: &'a str,
    pub body: &'a str,
    pub custom: bool,
    pub remaining: f32,
    pub duration: f32,
    pub interact: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    property_sha256: String,
    height: f32,
    radius: f32,
    extent: [f32; 3],
    entries: BTreeMap<i64, Entry>,
}
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Entry {
    slot: u8,
    title: String,
    body: String,
    duration: f32,
}
#[derive(Debug)]
struct Site {
    entry: Entry,
    center: Vec3,
    radius: f32,
    bounds: Option<(Vec3, Vec3)>,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    source: u64,
    inside: u16,
    live: [Option<(u8, u16)>; 9],
}
#[derive(Default, Debug)]
pub(super) struct Prompts {
    source: u64,
    sites: BTreeMap<u8, Site>,
    pub(super) state: Option<Journal>,
}
impl Prompts {
    pub(super) fn load(root: &Path, scene: &IrScene, properties: &str) -> Result<Self, String> {
        match root.join("prompts.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "prompts.json")?;
        let mut f: File = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if f.property_sha256 != properties
            || f.entries.len() != 11
            || !(1.0..=300.).contains(&f.height)
        {
            return Err("Prompt source".into());
        }
        let mut out = Self {
            source: social::mix(0xcbf29ce484222325, raw.as_bytes()),
            ..Self::default()
        };
        for n in scene.nodes.values() {
            let p = &n.properties;
            if p.get("hidden") == Some(&IrValue::Bool(true)) {
                continue;
            }
            if p.get("package_id") == Some(&IrValue::I64(1725))
                && p.get("export_id") == Some(&IrValue::I64(22))
                && n.class_name == "BP_TriggerBox_InputPrompt_C"
            {
                // LI_InputPrompt:22 references IA_TryInteract (-64) in IM_Interaction
                // (-65). Verify those imports against the indexed project before
                // accepting new versions. UE ATriggerBox::ATriggerBox uses 40
                // cm before component scaling (Engine/Private/TriggerActors.cpp).
                let Some(IrValue::String(raw)) = p.get("fields") else {
                    return Err("Input prompt fields".into());
                };
                let cfg: serde_json::Value =
                    serde_json::from_str(raw).map_err(|e| e.to_string())?;
                let info = &cfg["Input Prompt Info"];
                if info["InputAction"] != -64
                    || info["InputMapping"] != -65
                    || info["RemoveAfterTime"].as_f64() != Some(4.)
                    || cfg["Destroy On Beginoverlap"] != false
                    || cfg["Destroy On Endoverlap"] != false
                    || cfg["Remove On Endoverlap"] != false
                {
                    return Err("Input prompt contract".into());
                }
                let body = info["Text"][2]
                    .as_str()
                    .filter(|s| !s.is_empty() && s.len() < 512)
                    .ok_or("input prompt text")?;
                let m = social::matrix(p)?;
                let center = m.w_axis.truncate();
                let half = Vec3::new(m.x_axis.length(), m.z_axis.length(), m.y_axis.length()) * 40.;
                let axis = m.x_axis.truncate().normalize_or_zero();
                if !center.is_finite()
                    || !half.abs_diff_eq(Vec3::new(0.48, 0.4, 0.48), 0.001)
                    || axis.y.abs() > 0.001
                {
                    return Err("Invalid interaction trigger".into());
                }
                out.sites.insert(
                    51,
                    Site {
                        entry: Entry {
                            slot: 1,
                            title: "Interact".into(),
                            body: body.into(),
                            duration: 4.,
                        },
                        center,
                        radius: 0.,
                        bounds: Some((half, axis)),
                    },
                );
                continue;
            }
            if p.get("package_id") != Some(&IrValue::I64(1717)) {
                continue;
            }
            let Some(&IrValue::I64(id @ 40..=50)) = p.get("export_id") else {
                continue;
            };
            let entry = f.entries.remove(&id).ok_or("Missing prompt")?;
            let cls = match id {
                49 => "BP_InteractionPad_InformationPrompt_CustomWidget_C",
                50 => "BP_Overlap_InformationPrompt_C",
                _ => "BP_InteractionPad_InformationPrompt_C",
            };
            if n.class_name != cls
                || entry.slot > 8
                || entry.title.is_empty()
                || entry.body.is_empty()
                || entry.title.len() > 128
                || entry.body.len() > 1024
                || !(0.1..=60.).contains(&entry.duration)
            {
                return Err("Invalid prompt binding".into());
            }
            let (center, radius, bounds) = if id == 50 {
                let m = social::matrix(p)?;
                let [x, y, z] = f.extent;
                let axis = m.x_axis.truncate().normalize_or_zero();
                let half = Vec3::new(
                    m.x_axis.length() * x,
                    m.z_axis.length() * z,
                    m.y_axis.length() * y,
                );
                let center = m.w_axis.truncate();
                if !center.is_finite()
                    || !half.is_finite()
                    || half.min_element() <= 0.
                    || half.max_element() > 10.
                    || axis.y.abs() > 0.001
                {
                    return Err("Invalid prompt box".into());
                }
                (center, 0., Some((half, axis)))
            } else {
                let (c, r) = social::sphere(p, f.height, f.radius)?;
                (c, r, None)
            };
            out.sites.insert(
                id as u8,
                Site {
                    entry,
                    center,
                    radius,
                    bounds,
                },
            );
        }
        Ok(out)
    }
    pub(super) fn restore(&mut self, state: Option<Journal>) -> Result<(), String> {
        if let Some(s) = state {
            let mask = self.sites.keys().fold(0, |m, &k| m | 1 << (k - 40));
            if self.source != s.source
                || s.inside & !mask != 0
                || s.live.iter().enumerate().any(|(i, x)| {
                    x.is_some_and(|(id, t)| {
                        self.sites.get(&id).is_none_or(|p| {
                            usize::from(p.entry.slot) != i
                                || t == 0
                                || t > (120. * p.entry.duration).round() as u16
                        })
                    })
                })
            {
                return Err("Invalid prompt save".into());
            }
        }
        self.state = state;
        Ok(())
    }
    pub(super) fn digest(&self, seed: u64) -> u64 {
        let Some(s) = self.state else { return seed };
        let mut h = social::mix(
            social::mix(seed, &s.source.to_le_bytes()),
            &s.inside.to_le_bytes(),
        );
        for x in s.live {
            let (id, t) = x.unwrap_or_default();
            h = social::mix(social::mix(h, &[id]), &t.to_le_bytes());
        }
        h
    }
    pub(super) fn step(&mut self, feet: Vec3) {
        if !feet.is_finite() || self.sites.is_empty() {
            return;
        }
        let mut s = self.state.unwrap_or(Journal {
            source: self.source,
            inside: 0,
            live: [None; 9],
        });
        for x in &mut s.live {
            if let Some((_, t)) = x {
                *t -= 1;
                if *t == 0 {
                    *x = None
                }
            }
        }
        let mut mask = 0;
        for (&id, p) in &self.sites {
            let hit = match p.bounds {
                Some((half, axis)) => social::box_contact(feet, p.center, half, axis),
                None => social::overlaps(feet, p.center, p.radius),
            };
            if hit {
                let bit = 1 << (id - 40);
                mask |= bit;
                if s.inside & bit == 0 {
                    s.live[usize::from(p.entry.slot)] =
                        Some((id, (120. * p.entry.duration).round() as u16));
                }
            }
        }
        s.inside = mask;
        self.state = (mask != 0 || s.live.iter().any(Option::is_some)).then_some(s);
    }
}
impl PlayState {
    /// Screen-space anchor, zero based from the top left. Suppress overlays
    /// during dialogue, journal review, arena countdown or another menu.
    pub fn information_prompts(&self) -> impl Iterator<Item = InformationPrompt<'_>> {
        self.prompts
            .state
            .iter()
            .filter(|_| self.walking() && self.respawn_seconds().is_none())
            .flat_map(|v| v.live.iter().flatten())
            .map(|&(id, t)| {
                let p = &self.prompts.sites[&id].entry;
                InformationPrompt {
                    row: p.slot / 3,
                    column: p.slot % 3,
                    title: &p.title,
                    body: &p.body,
                    custom: id == 49,
                    remaining: f32::from(t) / 120.,
                    duration: p.duration,
                    interact: id == 51,
                }
            })
    }
}

#[test]
#[ignore = "requires private Hyper mount"]
fn prompt_expiration_and_menu_visibility() -> Result<(), String> {
    use crate::hyper::Project;
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = Project::mount(&root)?;
    let scene = project.instantiate(project.showcase)?.scene;
    let mut s = PlayState::load(&root, &scene)?;
    let center = s.prompts.sites[&49].center - Vec3::Y;
    s.step(center, PlayInput::default());
    assert!(
        s.information_prompts()
            .any(|v| v.custom && v.remaining == 3.)
    );
    s.step(
        center,
        PlayInput {
            inventory: true,
            ..Default::default()
        },
    );
    assert!(s.information_prompts().next().is_none());
    let mut r = PlayState::load(&root, &scene)?;
    r.restore(s.snapshot())?;
    assert_eq!(s.digest(), r.digest());
    r.step(
        center,
        PlayInput {
            back: true,
            ..Default::default()
        },
    );
    assert!(r.information_prompts().any(|v| v.custom));
    for _ in 0..358 {
        r.step(center, PlayInput::default());
    }
    assert!(r.information_prompts().next().is_none());
    Ok(())
}
