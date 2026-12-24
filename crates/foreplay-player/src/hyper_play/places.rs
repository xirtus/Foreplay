// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_Map_Element_Passive_Discoverable::EnsureDiscoverySpheres
//! and Set Discovery State on LI_MapAndTravel. No travel or reward grants.
use super::*;
use serde::Serialize;

#[derive(Debug, Clone, Copy)]
pub struct DiscoveredPlace<'a> {
    pub position: Vec3,
    /// None shows a question mark until the inner sphere is reached.
    pub label: Option<&'a str>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Site {
    label: String,
    inner: f32,
    outer: f32,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    property_sha256: String,
    sites: BTreeMap<i64, Site>,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    source: u64,
    seen: u8,
    named: u8,
}
#[derive(Default, Debug)]
pub(super) struct Places {
    source: u64,
    sites: BTreeMap<i64, (Vec3, Site)>,
    pub(super) state: Option<Journal>,
}
impl Places {
    pub(super) fn load(root: &Path, scene: &IrScene, properties: &str) -> Result<Self, String> {
        match root.join("places.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "places.json")?;
        let mut file: File = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if file.property_sha256 != properties || file.sites.len() != 3 {
            return Err("POI source".into());
        }
        let mut out = Self {
            source: social::mix(0xcbf29ce484222325, raw.as_bytes()),
            ..Self::default()
        };
        for n in scene.nodes.values() {
            let p = &n.properties;
            if p.get("hidden") == Some(&IrValue::Bool(true))
                || p.get("package_id") != Some(&IrValue::I64(5534))
                || n.class_name != "BP_POI_Discoverable_C"
            {
                continue;
            }
            let (Some(&IrValue::I64(i @ 192..=194)), Some(&IrValue::Vec3(pos))) =
                (p.get("export_id"), p.get("position"))
            else {
                return Err("POI node".into());
            };
            let site = file.sites.remove(&i).ok_or("missing POI")?;
            let position = Vec3::from_array(pos);
            if site.label.trim().is_empty()
                || site.label.len() > 128
                || !(site.inner > 0. && site.inner < site.outer && site.outer <= 100.)
                || !position.is_finite()
            {
                return Err("invalid POI".into());
            }
            out.sites.insert(i, (position, site));
        }
        if !out.sites.is_empty() && !file.sites.is_empty() {
            return Err("partial POI level".into());
        }
        Ok(out)
    }
    pub(super) fn restore(&mut self, state: Option<Journal>) -> Result<(), String> {
        if let Some(s) = state
            && (s.source != self.source
                || s.seen == 0
                || s.named & !s.seen != 0
                || (s.seen >> self.sites.len()) != 0)
        {
            return Err("invalid POI journal".into());
        }
        self.state = state;
        Ok(())
    }
    pub(super) fn digest(&self, h: u64) -> u64 {
        self.state.map_or(h, |s| {
            social::mix(social::mix(h, &s.source.to_le_bytes()), &[s.seen, s.named])
        })
    }
    pub(super) fn step(&mut self, feet: Vec3) -> Option<String> {
        let mut notice = None;
        for (i, (pos, site)) in self.sites.values().enumerate() {
            let bit = 1u8 << i;
            if self.state.is_some_and(|s| s.named & bit != 0)
                || !social::overlaps(feet, *pos, site.outer)
            {
                continue;
            }
            let j = self.state.get_or_insert(Journal {
                source: self.source,
                seen: 0,
                named: 0,
            });
            if j.seen & bit == 0 && notice.is_none() {
                notice = Some("New landmark nearby · check the Atlas".into());
            }
            j.seen |= bit;
            if social::overlaps(feet, *pos, site.inner) {
                j.named |= bit;
                notice = Some(format!("Discovered {}", site.label));
            }
        }
        notice
    }
}
impl PlayState {
    pub fn discovered_places(&self) -> impl Iterator<Item = DiscoveredPlace<'_>> {
        self.places
            .sites
            .values()
            .enumerate()
            .filter_map(|(i, (position, site))| {
                let j = self.places.state?;
                let bit = 1u8 << i;
                (j.seen & bit != 0).then_some(DiscoveredPlace {
                    position: *position,
                    label: (j.named & bit != 0).then_some(site.label.as_str()),
                })
            })
    }
}

#[test]
fn only_inner_contact_reveals_name_and_reject_invalid_saved_membership() {
    let mut places = Places {
        source: 71,
        sites: BTreeMap::from([(
            192,
            (
                Vec3::Y,
                Site {
                    label: "Garden".into(),
                    inner: 2.,
                    outer: 4.5,
                },
            ),
        )]),
        state: None,
    };
    assert!(places.step(Vec3::X * 7.).is_none());
    assert!(places.state.is_none());
    assert!(places.step(Vec3::X * 3.).is_some());
    let outer = places.state.unwrap();
    assert_eq!((outer.seen, outer.named), (1, 0));
    assert!(places.step(Vec3::X * 3.).is_none());
    assert!(places.step(Vec3::ZERO).unwrap().contains("Garden"));
    assert!(places.step(Vec3::X * 3.).is_none());
    assert_eq!(places.state.unwrap().named, 1);
    assert!(
        places
            .restore(Some(Journal {
                source: 70,
                ..outer
            }))
            .is_err()
    );
    assert!(places.restore(Some(Journal { seen: 2, ..outer })).is_err());
    assert!(places.restore(Some(Journal { named: 2, ..outer })).is_err());
}
