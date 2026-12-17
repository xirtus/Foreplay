// SPDX-License-Identifier: MPL-2.0
//! Read-only Survival spawn selector. Mirrors AC_GM_Respawn_OpenWorld::
//! Save Spawn Locations and Get Random Zone Spawn Location (8826), checked
//! against the mounted component overrides by scripts/ue_hyper_modes.py.
//! Selection is on demand only. No mutation of arrival, body, slot or clock.
use super::*;
use crate::hyper::{read_matrix, world_position};

/// Zone choices are shared. Direct public locations require their own live ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpawnChoice {
    Forest,
    Beach,
    Public(NodeId),
}
/// A loaded location with an unblocked landing, in metres and radians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpenSpawn {
    pub choice: SpawnChoice,
    pub label: &'static str,
    pub node: NodeId,
    pub feet: Vec3,
    pub yaw: f32,
}

impl Campaign {
    /// Resolve only the two checked Survival mode handlers. The editor
    /// label of external actor 13429/5 says public, but its component lacks
    /// Accessible By All Players. Never infer permission from its name.
    pub fn open_spawns(&self) -> Vec<OpenSpawn> {
        let scene = &self.world.scene;
        let mode = match self.map {
            9444..=9446 => 9440,
            8843 => 8841,
            _ => return Vec::new(),
        };
        if !scene.nodes.values().any(|n| {
            n.properties.get("map_id") == Some(&IrValue::I64(self.map.into()))
                && n.properties.get("mode_id") == Some(&IrValue::I64(mode))
        }) {
            return Vec::new();
        }
        let mut out = Vec::new();
        for n in scene.nodes.values() {
            if n.class_name != "BP_Respawn_Location_OpenWorld_C" {
                continue;
            }
            let p = &n.properties;
            if p.get("class_id") != Some(&IrValue::I64(8833))
                || p.get("hidden") != Some(&IrValue::Bool(false))
            {
                continue;
            }
            let (Some(IrValue::I64(pkg)), Some(IrValue::I64(export)), Some(matrix)) =
                (p.get("package_id"), p.get("export_id"), p.get("world_cm"))
            else {
                continue;
            };
            let (choice, label) = match (*pkg, *export) {
                (8843, 110 | 112) => (SpawnChoice::Beach, "Beach"),
                (8843, 111 | 113) => (SpawnChoice::Forest, "Forest"),
                (8843, 114) => (SpawnChoice::Public(n.id), "Sleeping bag"),
                (8843, 115) => (SpawnChoice::Public(n.id), "Single Bed"),
                (9444, 98) => (SpawnChoice::Public(n.id), "Fernbank Arrival"),
                _ => continue,
            };
            let Ok(transform) = read_matrix(matrix) else {
                continue;
            };
            let pos = world_position(transform.w_axis.truncate());
            let dir = transform.transform_vector3(Vec3::X);
            if !pos.is_finite() || !dir.is_finite() || dir.with_z(0.).length_squared() < 1e-8 {
                continue;
            }
            let Some(feet) = self.safe_position(pos, true) else {
                continue;
            };
            if (pos.y - feet.y).abs() > 1.6
                || self.water_surface_at(feet).is_some_and(|h| h >= feet.y)
            {
                continue;
            }
            out.push(OpenSpawn {
                choice,
                label,
                node: n.id,
                feet,
                yaw: dir.y.atan2(dir.x),
            });
        }
        out.sort_unstable_by_key(|x| x.node);
        out
    }
    /// Recheck current occupancy before choosing. Callers supply the draw
    /// so a preview never advances campaign RNG. This build has two anchors
    /// per zone. The low bit selects one; no draw is needed at public sites.
    pub fn open_spawn(&self, choice: SpawnChoice, draw: u32) -> Option<OpenSpawn> {
        let mut sites = self.open_spawns();
        sites.retain(|s| s.choice == choice);
        match sites.as_slice() {
            [one] => Some(*one),
            [a, b] if !matches!(choice, SpawnChoice::Public(_)) => {
                Some(if draw & 1 == 0 { *a } else { *b })
            }
            _ => None,
        }
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn open_spawn_selects_only_accessible_live_sites() -> Result<(), String> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&root)?;
    let mut c = Campaign::open(&root, &p, p.showcase, Some("8843"))?;
    let before = c.digest();
    let choices = c.open_spawns();
    assert_eq!(choices.len(), 7, "{choices:?}");
    for zone in [SpawnChoice::Beach, SpawnChoice::Forest] {
        let a = c.open_spawn(zone, 0).unwrap();
        let b = c.open_spawn(zone, 1).unwrap();
        assert_ne!(a.node, b.node);
        assert_eq!(c.open_spawn(zone, u32::MAX), Some(b));
        assert_eq!(c.open_spawn(SpawnChoice::Public(a.node), 0), None);
    }
    for s in &choices {
        assert!(s.yaw.is_finite() && !c.floor.blocked(s.feet, 0.33));
        if let SpawnChoice::Public(_) = s.choice {
            assert_eq!(c.open_spawn(s.choice, 1), Some(*s));
        }
    }
    let excluded = c
        .world
        .scene
        .nodes
        .values()
        .find(|n| {
            n.properties.get("package_id") == Some(&IrValue::I64(13429))
                && n.properties.get("export_id") == Some(&IrValue::I64(5))
        })
        .ok_or("Missing central point")?;
    assert_eq!(c.open_spawn(SpawnChoice::Public(excluded.id), 0), None);
    assert_eq!(before, c.digest());
    let hidden = choices[0].node;
    c.world
        .scene
        .nodes
        .get_mut(&hidden)
        .unwrap()
        .properties
        .insert("hidden".into(), IrValue::Bool(true));
    assert_eq!(c.open_spawns().len(), 6);
    c.map = 0;
    assert!(c.open_spawns().is_empty());
    Ok(())
}
