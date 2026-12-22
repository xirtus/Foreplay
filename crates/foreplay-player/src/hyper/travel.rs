// SPDX-License-Identifier: MPL-2.0
//! Mirrors F_Map_Element_FastTravel (F_Map_Element_FastTravel.uasset) and
//! BP_Teleport_Location (BP_Teleport_Location.uasset). Route by package,
//! export and actor GUID. Never infer a destination by its nearest point.
use super::{
    Arrival, BTreeMap, BTreeSet, Deserialize, Path, Vec3, World, bounded, num, read_matrix, text,
    world_position,
};

#[derive(Debug, Deserialize)]
pub struct Waypoint {
    pub id: String,
    pub name: String,
    pub detail: String,
    pub icon: u32,
    owner: u32,
    preset: u32,
    export: u32,
    guid: String,
    #[serde(skip)]
    pub arrival: usize,
}
#[derive(Debug, Deserialize)]
pub struct Atlas {
    schema: String,
    map: u32,
    pub bounds: [[f32; 2]; 2],
    pub chart: u32,
    pub items: Vec<Waypoint>,
}
impl Atlas {
    pub(super) fn mount(
        dir: &Path,
        map: u32,
        world: &World,
        arrivals: &mut Vec<Arrival>,
    ) -> Result<Self, String> {
        let bytes = bounded(&dir.join("scene/travel/atlas.json"), 1 << 20)?;
        let mut atlas: Self =
            serde_json::from_slice(&bytes).map_err(|e| format!("Map data {e}"))?;
        let [lo, hi] = atlas.bounds;
        if atlas.schema != "foreplay.hyper_travel/1"
            || atlas.map != map
            || atlas.chart == 0
            || !(1..=128).contains(&atlas.items.len())
            || !(0..2).all(|i| {
                lo[i].is_finite() && hi[i].is_finite() && (1.0..=100000.).contains(&(hi[i] - lo[i]))
            })
        {
            return Err("World chart has invalid bounds or identity".into());
        }
        let mut targets = BTreeMap::new();
        let mut markers = BTreeSet::new();
        for n in world.scene.nodes.values() {
            match n.class_name.as_str() {
                "BP_Teleport_Location_C" if num(n, "map_id")? == map => {
                    if targets
                        .insert((num(n, "package_id")?, num(n, "export_id")?), n)
                        .is_some()
                    {
                        return Err("Ambiguous arrival".into());
                    }
                }
                "BP_FastTravel_Preset_C" if num(n, "map_id")? == map => {
                    markers.insert(num(n, "package_id")?);
                }
                _ => {}
            }
        }
        let mut ids = BTreeSet::new();
        for item in &mut atlas.items {
            if item.name.is_empty()
                || item.name.len() > 160
                || item.detail.len() > 512
                || item.icon == 0
                || item.id.len() != 32
                || !item.id.bytes().all(|n| n.is_ascii_hexdigit())
                || !ids.insert(item.id.clone())
                || !markers.remove(&item.preset)
            {
                return Err("Invalid travel marker".into());
            }
            let node = targets
                .remove(&(item.owner, item.export))
                .ok_or("No matching teleport destination")?;
            if text(node, "guid") != Some(&item.guid) {
                return Err("Teleport target GUID changed".into());
            }
            let transform = read_matrix(
                node.properties
                    .get("world_cm")
                    .ok_or("Missing travel matrix")?,
            )?;
            let tangent = transform.transform_vector3(Vec3::X);
            let point = world_position(transform.w_axis.truncate());
            if !point.is_finite()
                || !tangent.is_finite()
                || tangent.x.hypot(tangent.y) < 1e-7
                || !((lo[0]..=hi[0]).contains(&point.x) && (lo[1]..=hi[1]).contains(&point.z))
            {
                return Err("Travel marker outside chart".into());
            }
            item.arrival = arrivals.len();
            arrivals.push(Arrival {
                node: node.id,
                level: map,
                title: item.name.clone(),
                tag: item.id.clone(),
                position: point,
                yaw: tangent.y.atan2(tangent.x),
            });
        }
        if !markers.is_empty() {
            return Err("Unresolved world map markers".into());
        }
        Ok(atlas)
    }
    pub fn uv(&self, p: Vec3) -> [f32; 2] {
        let [a, b] = self.bounds;
        [(p.x - a[0]) / (b[0] - a[0]), (p.z - a[1]) / (b[1] - a[1])]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper::{
        Project,
        session::{Campaign, Command},
    };
    #[test]
    #[ignore = "needs a local Hyper project"]
    fn fast_travel_resolves_all_numbered_actor_imports_without_moving_start_points() {
        let dir = std::env::var_os("FOREPLAY_HYPER_ARCHIVE").unwrap();
        let root = Path::new(&dir);
        let p = Project::mount(root).unwrap();
        let mut game = Campaign::open(root, &p, p.showcase, None).unwrap();
        let entries = game
            .atlas
            .as_ref()
            .unwrap()
            .items
            .iter()
            .map(|q| q.arrival)
            .collect::<Vec<_>>();
        assert_eq!(entries.len(), 13);
        assert_eq!(game.world.counts.starts, 52);
        let mut visited = BTreeSet::new();
        for i in entries {
            assert!(i >= 52);
            let reference = game.arrivals[i].clone();
            assert!(visited.insert(reference.node));
            game.step(Command {
                arrival: Some(i as u32),
                ..Default::default()
            })
            .unwrap();
            let actual = game.player.position;
            let uv = game.atlas.as_ref().unwrap().uv(actual);
            assert!(uv.iter().all(|p| (0. ..=1.).contains(p)));
            assert_eq!(game.arrival().node, reference.node);
            assert!(!game.floor.blocked(actual, 0.32), "{}", reference.title);
            assert!(
                actual.distance(reference.position) < 4.,
                "{}",
                reference.title
            );
            assert!((game.player.yaw - reference.yaw).sin().abs() < 0.001);
        }
        let previous = game.digest();
        assert!(
            game.step(Command {
                arrival: Some(u32::MAX),
                ..Default::default()
            })
            .is_err()
        );
        assert_eq!(previous, game.digest());
    }
}
