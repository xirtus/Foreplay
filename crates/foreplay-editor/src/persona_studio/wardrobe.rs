//! Editable color on explicitly bound Humanoit garment snapshots.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

#[derive(Clone, Debug, Default)]
pub(super) struct Wardrobe {
    layers: Vec<Layer>,
}

#[derive(Clone, Debug)]
struct Layer {
    id: String,
    label: String,
    regions: Vec<Region>,
    selected: usize,
}

#[derive(Clone, Debug)]
struct Region {
    material: usize,
    label: String,
    source: [f32; 4],
    color: [f32; 3],
    hex: String,
}

fn index(value: &Value) -> Option<usize> {
    usize::try_from(value.as_u64()?).ok()
}

impl Wardrobe {
    pub(super) fn open(bytes: &[u8]) -> Result<Self, String> {
        let glb = foreplay_assets::parse_glb_from_slice_checked(bytes)
            .map_err(|error| error.to_string())?;
        let source = serde_json::from_slice(&glb.json).map_err(|error| error.to_string())?;
        Ok(Self::from_source(&source))
    }

    fn from_source(source: &Value) -> Self {
        let Some(nodes) = source["nodes"].as_array() else {
            return Self::default();
        };
        let Some(meshes) = source["meshes"].as_array() else {
            return Self::default();
        };
        let Some(materials) = source["materials"].as_array() else {
            return Self::default();
        };

        let mut mesh_users = BTreeMap::<usize, usize>::new();
        let mut tag_users = BTreeMap::<&str, usize>::new();
        for node in nodes {
            if let Some(mesh) = index(&node["mesh"]) {
                *mesh_users.entry(mesh).or_default() += 1;
            }
            if let Some(id) = node["extras"]["ultrahumanGarment"]["id"].as_str() {
                *tag_users.entry(id).or_default() += 1;
            }
        }

        let material_slots = |mesh: &Value| {
            mesh["primitives"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|primitive| index(&primitive["material"]))
                .collect::<BTreeSet<_>>()
        };
        let mut material_users = BTreeMap::<usize, usize>::new();
        for mesh in meshes {
            for slot in material_slots(mesh) {
                *material_users.entry(slot).or_default() += 1;
            }
        }

        let layers = nodes
            .iter()
            .filter_map(|node| {
                let tag = &node["extras"]["ultrahumanGarment"];
                let id = tag["id"].as_str().filter(|id| !id.is_empty())?;
                let label = tag["name"].as_str().filter(|label| !label.is_empty())?;
                let mesh = index(&node["mesh"])?;
                if tag["snapshot"].as_bool() != Some(true)
                    || tag["type"].as_str().is_none_or(str::is_empty)
                    || tag_users.get(id) != Some(&1)
                    || mesh_users.get(&mesh) != Some(&1)
                {
                    return None;
                }
                let regions = material_slots(meshes.get(mesh)?)
                    .into_iter()
                    .filter_map(|slot| {
                        if material_users.get(&slot) != Some(&1) {
                            return None;
                        }
                        let material = materials.get(slot)?;
                        let factor = &material["pbrMetallicRoughness"]["baseColorFactor"];
                        let source: [f32; 4] = if factor.is_null() {
                            [1.0; 4]
                        } else {
                            serde_json::from_value(factor.clone()).ok()?
                        };
                        if source.iter().any(|value| !(0.0..=1.0).contains(value)) {
                            return None;
                        }
                        let color = [source[0], source[1], source[2]];
                        let label = material["name"]
                            .as_str()
                            .filter(|label| !label.is_empty())
                            .map_or_else(|| format!("Material {}", slot + 1), str::to_owned);
                        Some(Region {
                            material: slot,
                            label,
                            source,
                            color,
                            hex: color_hex(color),
                        })
                    })
                    .collect::<Vec<_>>();
                (!regions.is_empty()).then(|| Layer {
                    id: id.to_owned(),
                    label: label.to_owned(),
                    regions,
                    selected: 0,
                })
            })
            .collect();
        Self { layers }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    pub(super) fn edited(&self) -> bool {
        self.regions().any(Region::edited)
    }

    pub(super) fn colors(&self) -> impl Iterator<Item = f32> + '_ {
        self.regions().flat_map(|region| region.color)
    }

    fn regions(&self) -> impl Iterator<Item = &Region> {
        self.layers.iter().flat_map(|layer| &layer.regions)
    }

    pub(super) fn write(&self, source: &mut Value) -> Result<(), String> {
        for region in self.regions().filter(|region| region.edited()) {
            if region
                .color
                .iter()
                .any(|value| !(0.0..=1.0).contains(value))
            {
                return Err("Outfit base color must be finite and between zero and one.".into());
            }
            let material = &mut source["materials"][region.material];
            if material.is_null() {
                return Err("The outfit material binding is missing.".into());
            }
            let factor = &mut material["pbrMetallicRoughness"]["baseColorFactor"];
            if factor.is_null() {
                *factor = serde_json::json!([1.0, 1.0, 1.0, 1.0]);
            }
            for (channel, value) in region.color.into_iter().enumerate() {
                factor[channel] = serde_json::json!(value);
            }
        }
        Ok(())
    }

    pub(super) fn draw(&mut self, ui: &mut egui::Ui) -> bool {
        if self.is_empty() {
            return false;
        }
        let mut changed = false;
        ui.collapsing("Outfit materials", |ui| {
            for layer in &mut self.layers {
                egui::CollapsingHeader::new(&layer.label)
                    .id_salt(&layer.id)
                    .show(ui, |ui| {
                        if layer.regions.len() > 1 {
                            egui::ComboBox::from_label("Region")
                                .selected_text(&layer.regions[layer.selected].label)
                                .show_ui(ui, |ui| {
                                    for (index, region) in layer.regions.iter().enumerate() {
                                        ui.selectable_value(
                                            &mut layer.selected,
                                            index,
                                            &region.label,
                                        );
                                    }
                                });
                        }
                        let region = &mut layer.regions[layer.selected];
                        ui.horizontal(|ui| {
                            ui.label("Base color");
                            let mut color = region.color;
                            if ui.color_edit_button_rgb(&mut color).changed() {
                                region.color = color;
                                region.hex = color_hex(color);
                                changed = true;
                            }
                            if ui
                                .add(
                                    egui::TextEdit::singleline(&mut region.hex)
                                        .id_salt(region.material)
                                        .desired_width(70.0)
                                        .char_limit(7)
                                        .hint_text("Base color hex"),
                                )
                                .changed()
                                && let Some(color) = parse_color(&region.hex)
                            {
                                region.color = color;
                                changed = true;
                            }
                            if ui
                                .add_enabled(region.edited(), egui::Button::new("Reset color"))
                                .clicked()
                            {
                                region.color.copy_from_slice(&region.source[..3]);
                                region.hex = color_hex(region.color);
                                changed = true;
                            }
                        });
                    });
            }
        });
        changed
    }
}

impl Region {
    fn edited(&self) -> bool {
        self.color != self.source[..3]
    }
}

fn color_hex(color: [f32; 3]) -> String {
    let [r, g, b] = color.map(egui::ecolor::gamma_u8_from_linear_f32);
    format!("#{r:02x}{g:02x}{b:02x}")
}

fn parse_color(hex: &str) -> Option<[f32; 3]> {
    let hex = hex.strip_prefix('#').unwrap_or(hex);
    if hex.len() != 6 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let color = u32::from_str_radix(hex, 16).ok()?.to_be_bytes();
    Some([color[1], color[2], color[3]].map(egui::ecolor::linear_f32_from_gamma_u8))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn editable_regions_exclude_shared_materials_and_ambiguous_garment_ids() {
        let garment = json!({"mesh": 0, "extras": {"ultrahumanGarment": {
            "id": "a", "type": "shirt", "name": "Shirt", "snapshot": true
        }}});
        let mut source = json!({
            "nodes": [garment.clone(), {"mesh": 1}],
            "meshes": [
                {"primitives": [{"material": 0}, {"material": 1}]},
                {"primitives": [{"material": 1}]}
            ],
            "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.6, 0.7, 0.82223]}}, {}]
        });
        let original = source.clone();
        let mut wardrobe = Wardrobe::from_source(&source);
        assert!(!wardrobe.edited());
        wardrobe.write(&mut source).unwrap();
        assert_eq!(source, original);
        assert_eq!(wardrobe.layers[0].regions.len(), 1);
        wardrobe.layers[0].regions[0].color = parse_color("#2765c4").unwrap();
        wardrobe.write(&mut source).unwrap();
        assert_eq!(source["materials"][1], original["materials"][1]);
        assert_eq!(
            source["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][3],
            0.82223
        );

        source["nodes"][1] = json!({"mesh": 1, "extras": garment["extras"]});
        assert!(Wardrobe::from_source(&source).is_empty());
    }

    #[test]
    fn open_rejects_underflowing_glb_header_without_panicking() {
        let bad = *b"glTF\x02\x00\x00\x00\x08\x00\x00\x00";
        let err = Wardrobe::open(&bad).expect_err("total_len < 12 must return Err");
        assert!(err.contains("GLB"), "{err}");
    }
}
