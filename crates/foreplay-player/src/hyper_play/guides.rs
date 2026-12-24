// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_Example_GuideButton::BeginOverlap Server, BP_TriggerOverlap_Guide
//! and AC_PC_Guide::{Can Guide be executed,Can guide be retriggered} (LI_Guide).
//! One clock per guide ID, including the welcome guide shared by two actors.
use super::*;
use serde::Serialize;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Guide {
    page: String,
    confirm: bool,
    interval: i32,
    ticks: u32,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Notice {
    title: String,
    body: String,
    seconds: f32,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    property_sha256: String,
    entries: [Guide; 9],
    denial: Notice,
    extent: [f32; 3],
    pad_radius: f32,
    pad_height: f32,
    chest_radius: f32,
}
#[derive(Debug)]
struct Exhibit {
    book: File,
    source: u64,
    buttons: [(Vec3, f32); 9],
    welcome: (Vec3, Vec3, Vec3),
    chest: (Vec3, f32),
}
const WELCOME: u8 = 9;
const CHEST: u8 = 10;
const FOREVER: u32 = u32::MAX;
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    source: u64,
    inside: u16,
    cooldown: [u32; 9],
    prompt: Option<(u8, u32)>,
}
#[derive(Debug, Default)]
pub(super) struct Guides {
    level: Option<Exhibit>,
    pub(super) state: Option<Journal>,
}
#[derive(Debug)]
pub struct GuidePrompt<'a> {
    pub title: &'a str,
    pub body: &'a str,
    pub remaining: f32,
    pub duration: f32,
    pub denied: bool,
}
impl Guide {
    fn delay(&self) -> u32 {
        match self.interval {
            -1 => FOREVER,
            0 => 0,
            // K2 uses strictly greater than elapsed time, not >=.
            n => n as u32 + 1,
        }
    }
}
impl Exhibit {
    fn overlap(&self, feet: Vec3) -> u16 {
        let mut bits = 0;
        for (i, &(center, radius)) in self.buttons.iter().enumerate() {
            if social::overlaps(feet, center, radius) {
                bits |= 1 << i
            }
        }
        let (center, half, axis) = self.welcome;
        if social::box_contact(feet, center, half, axis) {
            bits |= 1 << WELCOME
        }
        if social::overlaps(feet, self.chest.0, self.chest.1) {
            bits |= 1 << CHEST
        }
        bits
    }
    fn duration(&self, id: u8) -> Option<u32> {
        if id == CHEST {
            return Some((self.book.denial.seconds * 120.).round() as u32);
        }
        self.book
            .entries
            .get(id as usize)
            .filter(|g| !g.confirm)
            .map(|g| g.ticks)
    }
}
impl Guides {
    pub(super) fn load(
        root: &Path,
        scene: &IrScene,
        properties: &str,
        story: &narrative::Story,
    ) -> Result<Self, String> {
        let mut sites = BTreeMap::new();
        for n in scene.nodes.values() {
            let p = &n.properties;
            if p.get("package_id") != Some(&IrValue::I64(1708))
                || p.get("hidden") == Some(&IrValue::Bool(true))
            {
                continue;
            }
            let Some(&IrValue::I64(id)) = p.get("export_id") else {
                continue;
            };
            let class = match id {
                71..=79 => "BP_Example_GuideButton_C",
                91 => "BP_Lootchest_RPG_Locked_C",
                97 => "BP_TriggerOverlap_Guide_C",
                _ => continue,
            };
            if n.class_name != class || sites.insert(id, p).is_some() {
                return Err("Duplicate or invalid guide site".into());
            }
        }
        if sites.is_empty() {
            return Ok(Self::default());
        }
        match root.join("guide-controls.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "guide-controls.json")?;
        let book: File = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if book.property_sha256 != properties
            || sites.len() != 11
            || book.denial.seconds != 3.
            || book.denial.title.trim().is_empty()
            || book.denial.body.trim().is_empty()
            || book.denial.body.len() > 512
            || book.denial.title.len() > 128
            || !(0.0..=300.).contains(&book.pad_height)
            || book.extent.iter().any(|v| !(1.0..=500.).contains(v))
        {
            return Err("Guide control metadata".into());
        }
        let mut buttons = [(Vec3::ZERO, 0.); 9];
        for (i, entry) in book.entries.iter().enumerate() {
            let id = 71 + i as i64;
            if !story.is_guide(id, &entry.page)
                || !(1..=72000).contains(&entry.ticks)
                || !(-1..=86400 * 120).contains(&entry.interval)
            {
                return Err(format!("Guide binding {id}"));
            }
            buttons[i] = social::sphere(sites[&id], book.pad_height, book.pad_radius)?;
        }
        if !story.is_guide(97, &book.entries[0].page) {
            return Err("Welcome guide binding".into());
        }
        let chest = social::sphere(sites[&91], 0., book.chest_radius)?;
        let m = social::matrix(sites[&97])?;
        let center = m.w_axis.truncate();
        let half = Vec3::new(
            m.x_axis.length() * book.extent[0],
            m.z_axis.length() * book.extent[2],
            m.y_axis.length() * book.extent[1],
        );
        let axis = m.x_axis.truncate().normalize_or_zero();
        if !center.is_finite()
            || !half.is_finite()
            || half.min_element() < 0.01
            || half.max_element() > 20.
            || !axis.is_normalized()
            || axis.y.abs() > 0.001
            || m.z_axis.truncate().normalize_or_zero().y.abs() < 0.999
        {
            return Err("Guide volume transform".into());
        }
        let source = social::mix(0xcbf29ce484222325, raw.as_bytes());
        Ok(Self {
            level: Some(Exhibit {
                book,
                source,
                buttons,
                welcome: (center, half, axis),
                chest,
            }),
            state: None,
        })
    }
    pub(super) fn restore(&mut self, state: Option<Journal>) -> Result<(), String> {
        if let Some(j) = state {
            let Some(level) = &self.level else {
                return Err("Guide journal has no level".into());
            };
            if level.source != j.source
                || j.inside >= 1 << (CHEST + 1)
                || j.cooldown.iter().zip(&level.book.entries).any(|(&n, g)| {
                    let limit = g.delay();
                    if limit == FOREVER {
                        n != 0 && n != FOREVER
                    } else {
                        n > limit
                    }
                })
                || j.prompt
                    .is_some_and(|(i, t)| level.duration(i).is_none_or(|max| t == 0 || t > max))
                || (j.inside == 0 && j.cooldown == [0; 9] && j.prompt.is_none())
            {
                return Err("Invalid guide journal".into());
            }
        }
        self.state = state;
        Ok(())
    }
    pub(super) fn digest(&self, mut h: u64) -> u64 {
        if let Some(j) = self.state {
            h = social::mix(h, &j.source.to_le_bytes());
            h = social::mix(h, &j.inside.to_le_bytes());
            for t in j.cooldown {
                h = social::mix(h, &t.to_le_bytes());
            }
            let (id, t) = j.prompt.unwrap_or((u8::MAX, 0));
            h = social::mix(social::mix(h, &[id]), &t.to_le_bytes());
        }
        h
    }
    pub(super) fn step(
        &mut self,
        feet: Vec3,
        walking: bool,
        input: PlayInput,
        story: &mut narrative::Story,
    ) -> bool {
        let Some(level) = &self.level else {
            return false;
        };
        let mut j = self.state.unwrap_or(Journal {
            source: level.source,
            ..Default::default()
        });
        for n in &mut j.cooldown {
            if *n != FOREVER {
                *n = n.saturating_sub(1)
            }
        }
        j.prompt = j.prompt.and_then(|(id, t)| (t > 1).then(|| (id, t - 1)));
        let inside = level.overlap(feet);
        let entered = inside & !j.inside;
        j.inside = inside;
        let mut handled = false;
        if walking && !input.guest && !input.back {
            if inside & (1 << CHEST) != 0 && input.use_object {
                // Mirrors AC_Lock::Create Fail Message. The checked project has
                // neither a matching item nor the referenced loot row.
                j.prompt = Some((CHEST, level.duration(CHEST).unwrap()));
                handled = true;
            } else if !input.alternate
                && !input.use_object
                && !input.inventory
                && !input.quests
                && !input.profile
                && !input.confirm
                && !input.build
                && !input.craft
            {
                for id in 0..=WELCOME {
                    if entered & (1 << id) == 0 {
                        continue;
                    }
                    let (index, site) = if id == WELCOME {
                        (0, 97)
                    } else {
                        (id as usize, 71 + id as i64)
                    };
                    if j.cooldown[index] != 0 {
                        continue;
                    }
                    let g = &level.book.entries[index];
                    j.cooldown[index] = g.delay();
                    story.guide(site, &g.page, g.confirm);
                    if g.confirm {
                        j.prompt = None;
                        handled = true;
                    } else {
                        j.prompt = Some((id, g.ticks))
                    }
                    break;
                }
            }
        }
        self.state = (j.inside != 0 || j.cooldown != [0; 9] || j.prompt.is_some()).then_some(j);
        handled
    }
}
impl PlayState {
    pub fn near_treasure(&self) -> bool {
        self.guides
            .state
            .is_some_and(|j| j.inside & (1 << CHEST) != 0)
    }
    pub fn guide_prompt(&self) -> Option<GuidePrompt<'_>> {
        let (id, ticks) = self.guides.state?.prompt?;
        let level = self.guides.level.as_ref()?;
        let (title, body) = if id == CHEST {
            let msg = &level.book.denial;
            (msg.title.as_str(), msg.body.as_str())
        } else {
            self.story.guide_text(&level.book.entries[id as usize].page)
        };
        Some(GuidePrompt {
            title,
            body,
            remaining: ticks as f32 / 120.,
            duration: level.duration(id)? as f32 / 120.,
            denied: id == CHEST,
        })
    }
}
