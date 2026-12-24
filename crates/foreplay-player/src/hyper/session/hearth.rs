// SPDX-License-Identifier: MPL-2.0
//! Mirrors Particle Spawn Point_GEN_VARIABLE (BP_Interact_Location_Child_*).
//! Placed instances and player-built stations share the same authored sockets.
use super::Campaign;
use crate::hyper::{basis, read_matrix};
use bevy_math::Vec3;

fn offset(class: &str) -> Option<Vec3> {
    Some(match class.strip_prefix("BP_Interact_Location_Child_")? {
        "Forge_C" => Vec3::new(-25.0466, -0.000061, 41.97237),
        "Smelter_C" => Vec3::new(-36.57129, 0., 57.982956),
        "Campfire_C" => Vec3::new(-6.774048, -6.1003456, 21.503506),
        // The pot has no spawn override. Align the glow to its stone ring.
        "Cooking_Pot_C" => Vec3::new(8.648709, 0., 21.503506),
        _ => return None,
    })
}

// The ceramic bars in the supplied smelter occupy X 6.2..109.3 cm,
// Y -32.5..29.8 cm and Z 123.6..135.0 cm. The separate particle socket
// sits behind the closed flue, so keep both transforms.
struct Fire {
    socket: Vec3,
    front: Vec3,
    tray: Option<Vec3>,
}
impl Campaign {
    fn hearth_at(&self, id: foreplay_ir::NodeId) -> Option<Fire> {
        let (class, world) = if let Some(n) = self.world.scene.nodes.get(&id) {
            (
                n.class_name.as_str(),
                basis() * read_matrix(n.properties.get("world_cm")?).ok()?,
            )
        } else {
            self.play.built_mount(id)?
        };
        let p = world.transform_point3(offset(class)?);
        let front = world
            .transform_vector3(Vec3::NEG_X)
            .with_y(0.)
            .try_normalize()?;
        let tray = (class == "BP_Interact_Location_Child_Smelter_C")
            .then(|| world.transform_point3(Vec3::new(57.75, -1.35, 129.3)));
        p.is_finite().then_some(Fire {
            socket: p,
            front,
            tray,
        })
    }
    pub fn hearths(&self) -> impl Iterator<Item = Vec3> + '_ {
        self.play
            .lit_stations()
            .filter_map(|(id, _)| self.hearth_at(id).map(|f| f.socket))
    }
    pub fn hot_ceramics(&self) -> impl Iterator<Item = (Vec3, Vec3)> + '_ {
        self.play.lit_stations().filter_map(|(id, _)| {
            let f = self.hearth_at(id)?;
            Some((f.tray?, -f.front))
        })
    }
    pub fn focused_hearth(&self) -> Option<(Vec3, Vec3, bool)> {
        let f = self.hearth_at(self.play.crafting_node()?)?;
        Some(if let Some(tray) = f.tray {
            (tray, -f.front, true)
        } else {
            (f.socket, f.front, false)
        })
    }
}

#[test]
fn hearth_socket_converts_once_from_centimetres() {
    let v = offset("BP_Interact_Location_Child_Smelter_C").unwrap();
    assert!(
        basis()
            .transform_point3(v)
            .distance(Vec3::new(0., 0.5798296, 0.3657129))
            < 1e-6
    );
    assert!(offset("BP_Interact_Location_Child_Lumber_C").is_none());
}
