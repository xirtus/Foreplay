// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_InformationPoint::HandleNearbyBegin / HandleNearbyEnd and
//! BP_Initialize_WorldDialogue_Overlap::OnComponentBeginOverlap.
//! The authored overlap has no memory preconditions or memory mutations.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InformationBeacon<'a> {
    pub position: Vec3,
    pub title: &'a str,
    pub distance: f32,
    pub in_range: bool,
}

#[derive(Debug)]
struct Trigger {
    site: usize,
    center: Vec3,
    axis: Vec3,
    half: Vec3,
}
impl Trigger {
    fn contains(&self, p: Vec3) -> bool {
        social::box_contact(p, self.center, self.half, self.axis)
    }
}

#[derive(Debug, Default)]
pub(super) struct Displays {
    boards: Vec<usize>,
    pads: Vec<(usize, Vec3, f32)>,
    discover: Option<Trigger>,
}
impl Displays {
    pub(super) fn load(scene: &IrScene, sites: &[Site], book: &Book) -> Result<Self, String> {
        let mut displays = Self::default();
        for (site, s) in sites.iter().enumerate() {
            let n = &scene.nodes[&s.node];
            let p = &n.properties;
            let role = book.bindings[&s.id][0].role.as_str();
            match s.id.as_str() {
                "7156/22" | "7156/23"
                    if n.class_name == "BP_InformationPoint_C" && role == "information" =>
                {
                    displays.boards.push(site);
                }
                id if id.starts_with("1061/")
                    && n.class_name == "BP_Pad_Play_PreDefined_WorldDialogue_C"
                    && role == "world" =>
                {
                    // BP 1020 binds the inherited sphere (7176, export 191).
                    // The qualified site join above omits an unresolved row.
                    let (center, radius) = social::sphere(p, 110., 100.)?;
                    displays.pads.push((site, center, radius));
                }
                "1061/125"
                    if n.class_name == "BP_Initialize_WorldDialogue_Overlap_C"
                        && role == "world" =>
                {
                    // BP 1018's 200 cm half-extents are scaled by 0.5 on
                    // LI_WorldDialogue export 106, offset in the local XY plane.
                    let m = social::matrix(p)?;
                    let axis = m.x_axis.truncate().normalize_or_zero();
                    let half =
                        Vec3::new(m.x_axis.length(), m.z_axis.length(), m.y_axis.length()) * 100.;
                    let center = m.transform_point3(Vec3::new(10., -30., 0.));
                    if displays.discover.is_some()
                        || !center.is_finite()
                        || !half.abs_diff_eq(Vec3::ONE, 0.001)
                        || axis.y.abs() > 0.001
                    {
                        return Err("Invalid world dialogue trigger transform".into());
                    }
                    displays.discover = Some(Trigger {
                        site,
                        center,
                        axis,
                        half,
                    });
                }
                _ => (),
            }
        }
        Ok(displays)
    }
}
impl PlayState {
    pub fn information_beacons(&self, feet: Vec3) -> impl Iterator<Item = InformationBeacon<'_>> {
        self.story.displays.boards.iter().filter_map(move |&i| {
            let site = &self.story.sites[i];
            // LI_InformationBubbles exports 85 and 86 both have 1800 cm
            // spheres as root, with an actor origin at their actual center.
            if !self.walking()
                || self.showing_sequence()
                || self.respawn_seconds().is_some()
                || !social::overlaps(feet, site.pos, 18.)
            {
                return None;
            }
            let link = &self.story.book.bindings[&site.id][0];
            let distance = feet.distance(site.pos);
            Some(InformationBeacon {
                position: site.pos + Vec3::Y * 2.2,
                title: &self.story.book.pages[&link.start].title,
                distance,
                in_range: distance < 3. && self.near.is_none(),
            })
        })
    }
    pub(crate) fn world_crossing(&mut self, from: Vec3, to: Vec3) {
        if from == to
            || !self.walking()
            || self.respawn_seconds().is_some()
            || self.showing_sequence()
        {
            return;
        }
        let group = &self.story.displays;
        let Some(i) = group
            .discover
            .as_ref()
            .filter(|trigger| trigger.contains(to) && !trigger.contains(from))
            .map(|v| v.site)
            .or_else(|| {
                group.pads.iter().find_map(|&(site, center, radius)| {
                    (social::overlaps(to, center, radius)
                        && !social::overlaps(from, center, radius))
                    .then_some(site)
                })
            })
        else {
            return;
        };
        let site = &self.story.sites[i];
        let link = &self.story.book.bindings[&site.id][0];
        if link.gate.allows(self, site.node) {
            self.story.show(i, link.start.clone());
        }
    }
}
