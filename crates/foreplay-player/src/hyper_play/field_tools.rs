// SPDX-License-Identifier: MPL-2.0
//! Field tools share one authored F_Equipment slot. Their display meshes
//! can differ from the inventory models. See scripts/ue_hyper_field_tools.py.
use super::*;
use bevy_math::{Mat4, Quat};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Attachment {
    joint: String,
    position: [f32; 3],
    rotation: [f32; 3],
    scale: [f32; 3],
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldTool {
    pub mesh: u32,
    pub skeletal: Option<u32>,
    profiles: BTreeMap<String, Attachment>,
}
impl FieldTool {
    pub(super) fn valid_accessory(&self) -> bool {
        self.mesh > 0
            && self.profiles.len() == 1
            && self.profiles.get("Lyra").is_some_and(|a| {
                !a.joint.is_empty()
                    && a.joint.len() < 96
                    && a.scale == [1.; 3]
                    && a.position
                        .iter()
                        .chain(&a.rotation)
                        .all(|v| v.is_finite() && v.abs() <= 500.)
            })
    }
    /// Raw UE-centimetre mesh vertices to the current Foreplay hand frame.
    /// Both mounted outfits select the authored Lyra equipment profile.
    pub fn attachment(&self) -> (&str, Mat4) {
        let a = &self.profiles["Lyra"];
        let [pitch, yaw, roll] = a.rotation.map(f32::to_radians);
        let q = Quat::from_rotation_z(yaw)
            * Quat::from_rotation_y(-pitch)
            * Quat::from_rotation_x(-roll);
        let local = Mat4::from_scale_rotation_translation(a.scale.into(), q, a.position.into());
        (&a.joint, crate::hyper::basis() * local)
    }
}

pub(super) type Tools = BTreeMap<String, FieldTool>;

pub(super) fn load(root: &Path, w: &Workshop, p: &Play) -> Result<Tools, String> {
    // Earlier private mounts can still play without an equipment overlay.
    if !root
        .join("field-tools.json")
        .try_exists()
        .map_err(|e| e.to_string())?
    {
        return Ok(Tools::new());
    }
    let tools: Tools =
        serde_json::from_str(&read(root, "field-tools.json")?).map_err(|e| e.to_string())?;
    let mut models = BTreeSet::new();
    if tools.len() != 4 || tools.values().filter(|r| r.skeletal.is_some()).count() != 1 {
        return Err("Expected four field tools, including a rod companion".into());
    }
    for (id, tool) in &tools {
        if !w.items.get(id).is_some_and(|item| item.equipment)
            || !p.items.get(id).is_some_and(|item| item.equip)
            || tool.mesh == 0
            || !models.insert(tool.mesh)
            || tool.profiles.len() != 3
            || !["Lyra", "GASP", "FPS"]
                .iter()
                .all(|name| tool.profiles.contains_key(*name))
            || tool.profiles.values().any(|a| {
                a.joint.is_empty()
                    || a.joint.len() > 96
                    || a.scale.iter().any(|s| !(0.01..=5.).contains(s))
                    || a.position
                        .iter()
                        .chain(&a.rotation)
                        .any(|v| !v.is_finite() || v.abs() > 500.)
            })
        {
            return Err("Incompatible mounted field tool".into());
        }
    }
    Ok(tools)
}
impl PlayState {
    pub fn field_tool_meshes(&self) -> Vec<u32> {
        let mut meshes = self
            .field_tools
            .values()
            .map(|t| t.mesh)
            .chain(self.accessories.values().map(|a| a.model.mesh))
            .collect::<Vec<_>>();
        meshes.sort_unstable();
        meshes.dedup();
        meshes
    }
    pub fn field_tool(&self) -> Option<&FieldTool> {
        self.hero
            .equipped()
            .values()
            .find_map(|id| self.field_tools.get(id))
    }
    pub(super) fn slot_group(&self, id: &str) -> Option<u8> {
        // Garment slot groups are 0..5. Reserve a distinct group for the
        // shared field tool, independent of its physical loadout index.
        self.wearables
            .get(id)
            .copied()
            .or_else(|| self.field_tools.contains_key(id).then_some(5))
            .or_else(|| self.accessories.get(id).map(|a| a.group))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper::Project;

    #[test]
    fn hand_pose_maps_centimetres_and_nonuniform_scale() {
        let attachment = Attachment {
            joint: "palm".into(),
            position: [10., 20., 30.],
            rotation: [0., 90., 0.],
            scale: [2., 3., 4.],
        };
        let tool = FieldTool {
            mesh: 1,
            skeletal: None,
            profiles: BTreeMap::from([("Lyra".into(), attachment)]),
        };
        let (joint, local) = tool.attachment();
        assert_eq!(joint, "palm");
        assert!(
            local
                .transform_point3(Vec3::X * 10.)
                .distance(Vec3::new(0.4, 0.3, -0.1))
                < 1e-6
        );
        assert!(
            local
                .transform_point3(Vec3::Y * 10.)
                .distance(Vec3::new(0.2, 0.3, 0.2))
                < 1e-6
        );
    }

    fn input(s: &mut PlayState, p: Vec3, button: &str) {
        let i = PlayInput {
            use_object: button == "use",
            inventory: button == "bag",
            next: button == "next",
            confirm: button == "confirm",
            back: button == "back",
            ..Default::default()
        };
        s.step(p, i);
    }
    fn choose(s: &mut PlayState, p: Vec3, id: &str) {
        let list = s.choices();
        assert!(
            list.iter().any(|v| v == id),
            "{} missing in {:?}",
            s.label(id),
            s.menu
        );
        for _ in 0..list.len() {
            if list[s.cursor] == id {
                input(s, p, "confirm");
                return;
            }
            input(s, p, "next");
        }
        panic!("cursor did not reach requested item");
    }

    #[test]
    #[ignore = "local Hyper field-tool mount"]
    fn mounted_vendor_tools_cooking_and_lumber() -> Result<(), String> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let project = Project::mount(&root)?;
        let world = project.instantiate(project.resolve("showcase")?)?;
        let mut s = PlayState::load(&root, &world.scene)?;
        assert_eq!(s.field_tools.len(), 4);
        let item = |s: &PlayState, n: &str| {
            s.bindings
                .labels
                .iter()
                .find(|(_, v)| v.as_str() == n)
                .unwrap()
                .0
                .clone()
        };
        let coin = s
            .objects
            .iter()
            .find(|o| matches!(o.kind, Kind::Pickup(_, 3000)))
            .unwrap();
        let p = coin.pos;
        let Kind::Pickup(money, _) = coin.kind.clone() else {
            unreachable!()
        };
        input(&mut s, p, "use");
        assert_eq!(s.hero.bag.count(&money), 3000);
        let mut spent = 0;
        let mut last = None;
        for (shop, names) in [
            ("Fisher", &["Fishing_Rod", "Raw_Fish"][..]),
            ("Farmer", &["Fertilizer", "Watering_Can", "Plant_Cure"][..]),
            ("Woodcutter", &["Wooden_Log"][..]),
            ("General_Goods_Merchant", &["Wooden_Log"][..]),
        ] {
            let index = s
                .shops
                .keys()
                .find(|&&i| {
                    world.scene.nodes[&s.objects[i].node].class_name
                        == format!("BP_Vendor_Child_{shop}_C")
                })
                .copied()
                .unwrap();
            let here = s.objects[index].pos;
            for name in names {
                input(&mut s, here, "use");
                assert_eq!(s.menu, Menu::Market(index, false));
                let id = item(&s, name);
                spent += s.unit_price(&id, false);
                let old = s.shops[&index].count(&id);
                choose(&mut s, here, &id);
                assert_eq!(s.hero.bag.count(&money), 3000 - spent, "{}", s.status());
                assert_eq!(s.shops[&index].count(&id) + 1, old);
                input(&mut s, here, "back");
                if s.field_tools.contains_key(&id) {
                    input(&mut s, here, "bag");
                    choose(&mut s, here, &id);
                    assert_eq!(s.field_tool().unwrap().mesh, s.field_tools[&id].mesh);
                    assert_eq!(s.hero.equipped().len(), 1);
                    assert_eq!(s.hero.bag.count(&id), 0);
                    if let Some(prev) = last.replace(id.clone()) {
                        assert_eq!(s.hero.bag.count(&prev), 1);
                    }
                    input(&mut s, here, "back");
                }
            }
        }
        let mesh = s.field_tool().unwrap().mesh;
        s = snapshot::roundtrip(&s, "showcase");
        assert_eq!(s.field_tool().unwrap().mesh, mesh);
        for (raw, output, n) in [
            ("Raw_Fish", "Cooked_Fish", 1),
            ("Wooden_Log", "Wooden_Plank", 4),
        ] {
            let (src, dst) = (item(&s, raw), item(&s, output));
            let recipe = s
                .book
                .recipes
                .iter()
                .find(|(_, r)| r.output.id.as_ref() == Some(&dst))
                .unwrap()
                .0
                .clone();
            let allowed = &s.book.recipes[&recipe].stations;
            let bench = s
                .objects
                .iter()
                .enumerate()
                .find(|(i, o)| {
                    matches!(&o.kind, Kind::Bench(tag) if allowed.contains(tag))
                        && (!s.requires_fuel(*i) || s.store_stock(*i).is_some())
                })
                .map(|(i, _)| i)
                .unwrap();
            let p = s.objects[bench].pos;
            input(&mut s, p, "use");
            assert_eq!(s.menu, Menu::Craft(Some(bench)));
            if s.requires_fuel(bench) {
                s.step(
                    p,
                    PlayInput {
                        craft: true,
                        ..Default::default()
                    },
                );
                assert_eq!(s.station_fuel(), Some((true, 1., 60.)));
            }
            choose(&mut s, p, &recipe);
            assert!(s.work.is_some(), "{}", s.status());
            for _ in 0..599 {
                s.step(p, PlayInput::default());
            }
            assert_eq!(s.hero.bag.count(&dst), 0);
            s.step(p, PlayInput::default());
            assert_eq!(s.hero.bag.count(&src), 0);
            assert_eq!(s.hero.bag.count(&dst), n);
            input(&mut s, p, "back");
            if raw == "Raw_Fish" {
                input(&mut s, p, "bag");
                choose(&mut s, p, &dst);
                assert_eq!(s.hero.bag.count(&dst), 0);
                input(&mut s, p, "back");
            }
        }
        Ok(())
    }
}
