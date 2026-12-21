// SPDX-License-Identifier: MPL-2.0
//! Original resolution-independent inventory silhouettes.

use egui::{Color32, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, pos2, vec2};
use oxide_mst::data::ItemDef;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    Bundle,
    Log,
    Plank,
    Mineral,
    Ingot,
    Crop,
    Seed,
    Fish,
    Food,
    Potion,
    Coin,
    House,
    Fire,
    Tool,
    Blade,
    Bow,
    Gun,
    Ammo,
    Clothes,
    Book,
    Jewel,
}

pub fn for_item(def: Option<&ItemDef>, row: &str) -> Icon {
    use Icon::*;
    match row {
        "Wooden_Log" => return Log,
        "Wooden_Plank" => return Plank,
        "Campfire" | "Campfire_Kit" => return Fire,
        "Caught_Fish" => return Fish,
        "Harvested_Crop" => return Crop,
        "Coins" => return Coin,
        _ => {}
    }
    let Some(def) = def else { return Bundle };
    let category = |name| def.categories.iter().any(|entry| entry == name);
    let role = |path| def.tags.iter().any(|tag| tag.contains(path));
    if category("Seed") {
        Seed
    } else if category("Fish") {
        Fish
    } else if category("Potion") || category("Healing") || category("Drink") {
        Potion
    } else if category("Ammunition") {
        Ammo
    } else if role(".Bow.") {
        Bow
    } else if role(".Firearm.")
        || role(".Ranged.")
        || category("Primary Weapon")
        || category("Secondary Weapon")
    {
        Gun
    } else if category("Tool") {
        Tool
    } else if category("Weapon") {
        Blade
    } else if category("Structure") {
        House
    } else if category("Book") || category("Recipe") {
        Book
    } else if category("Armor") || category("Clothing") {
        Clothes
    } else if category("Jewelry") {
        Jewel
    } else if category("Food") || category("Meat") {
        Food
    } else if category("Plants and Flowers") || category("Farming") {
        Crop
    } else if category("Ingot") {
        Ingot
    } else if category("Stone") || category("Ore") || category("Iron") {
        Mineral
    } else if category("Wood") {
        Log
    } else {
        Bundle
    }
}

impl Icon {
    pub fn paint(self, painter: &Painter, center: Pos2, size: f32, ink: Color32) {
        use Icon::*;
        let scale = size / 24.0;
        let point =
            |[x, y]: [f32; 2]| pos2(center.x + (x - 12.0) * scale, center.y + (y - 12.0) * scale);
        let stroke = Stroke::new((1.45 * scale).max(0.85), ink);
        let polyline = |points: &[[f32; 2]]| {
            painter.add(Shape::line(
                points.iter().copied().map(point).collect(),
                stroke,
            ));
        };
        let shape = |points: &[[f32; 2]], tone: Color32| {
            painter.add(Shape::convex_polygon(
                points.iter().copied().map(point).collect(),
                tone,
                stroke,
            ));
        };
        let rect = |low, high| {
            painter.rect_stroke(
                Rect::from_min_max(point(low), point(high)),
                1.0,
                stroke,
                StrokeKind::Inside,
            );
        };
        let circle = |at, radius| {
            painter.circle_stroke(point(at), radius * scale, stroke);
        };
        let dim = ink.gamma_multiply(0.20);
        match self {
            Log | Plank => {
                shape(&[[3., 12.], [14., 5.], [21., 8.], [10., 16.]], dim);
                polyline(&[[3., 12.], [3., 17.], [10., 20.], [21., 12.], [21., 8.]]);
                if self == Log {
                    circle([7., 15.5], 2.1);
                } else {
                    polyline(&[[12., 12.], [18., 8.]]);
                }
            }
            Mineral | Jewel => {
                shape(
                    &[
                        [3., 15.],
                        [7., 6.],
                        [16., 5.],
                        [21., 12.],
                        [17., 19.],
                        [8., 20.],
                    ],
                    dim,
                );
                polyline(&[[7., 6.], [12., 12.], [21., 12.]]);
                polyline(&[[12., 12.], [8., 20.]]);
            }
            Ingot => shape(
                &[
                    [3., 15.],
                    [6., 9.],
                    [18., 9.],
                    [21., 14.],
                    [20., 17.],
                    [4., 17.],
                ],
                dim,
            ),
            Crop => {
                polyline(&[[11., 20.], [12., 12.], [11., 6.]]);
                shape(&[[11., 13.], [5., 12.], [3., 7.], [8., 8.]], dim);
                shape(&[[12., 11.], [15., 5.], [21., 4.], [19., 10.]], dim);
            }
            Seed => {
                shape(
                    &[
                        [5., 15.],
                        [6., 11.],
                        [11., 9.],
                        [12., 14.],
                        [9., 18.],
                        [6., 18.],
                    ],
                    dim,
                );
                shape(
                    &[
                        [13., 8.],
                        [15., 4.],
                        [19., 4.],
                        [20., 8.],
                        [18., 12.],
                        [15., 12.],
                    ],
                    dim,
                );
            }
            Fish => {
                shape(
                    &[
                        [6., 12.],
                        [10., 8.],
                        [16., 7.],
                        [21., 11.],
                        [18., 15.],
                        [11., 17.],
                    ],
                    dim,
                );
                shape(&[[3., 7.], [7., 12.], [3., 17.]], dim);
                painter.circle_filled(point([17., 11.]), scale.max(0.75), ink);
            }
            Food => {
                shape(
                    &[
                        [5., 12.],
                        [8., 8.],
                        [15., 8.],
                        [20., 12.],
                        [17., 18.],
                        [8., 18.],
                    ],
                    dim,
                );
                polyline(&[[9., 14.], [13., 12.], [16., 13.]]);
            }
            Potion => {
                shape(
                    &[
                        [8., 9.],
                        [16., 9.],
                        [19., 13.],
                        [18., 19.],
                        [6., 19.],
                        [5., 13.],
                    ],
                    dim,
                );
                rect([9., 4.], [15., 9.]);
                polyline(&[[8., 14.], [16., 14.]]);
            }
            Coin => {
                circle([12., 12.], 8.0);
                circle([12., 12.], 5.1);
                polyline(&[[12., 9.], [12., 15.]]);
            }
            House => {
                rect([6., 10.], [18., 20.]);
                polyline(&[[3., 11.], [12., 4.], [21., 11.]]);
                rect([10., 14.], [14., 20.]);
            }
            Fire => {
                shape(
                    &[
                        [5., 16.],
                        [7., 10.],
                        [10., 12.],
                        [13., 4.],
                        [18., 12.],
                        [19., 16.],
                        [15., 19.],
                        [9., 19.],
                    ],
                    dim,
                );
                polyline(&[[5., 21.], [19., 21.]]);
            }
            Tool | Blade => {
                polyline(&[[6., 20.], [16., 8.]]);
                if self == Tool {
                    shape(&[[11., 6.], [17., 4.], [21., 8.], [17., 12.]], dim);
                } else {
                    shape(
                        &[[11., 12.], [16., 5.], [21., 3.], [19., 9.], [14., 14.]],
                        dim,
                    );
                    polyline(&[[8., 12.], [13., 17.]]);
                }
            }
            Bow => {
                polyline(&[
                    [7., 4.],
                    [14., 6.],
                    [18., 12.],
                    [14., 18.],
                    [7., 20.],
                    [7., 4.],
                ]);
                polyline(&[[3., 12.], [21., 12.]]);
            }
            Gun => {
                rect([4., 7.], [19., 12.]);
                polyline(&[[19., 8.], [22., 8.]]);
                shape(&[[6., 12.], [12., 12.], [10., 19.], [6., 19.]], dim);
            }
            Ammo => {
                shape(
                    &[[9., 19.], [9., 8.], [12., 4.], [15., 8.], [15., 19.]],
                    dim,
                );
                polyline(&[[8., 16.], [16., 16.]]);
            }
            Clothes => {
                polyline(&[
                    [8., 5.],
                    [4., 8.],
                    [6., 13.],
                    [8., 12.],
                    [8., 20.],
                    [16., 20.],
                    [16., 12.],
                    [18., 13.],
                    [20., 8.],
                    [16., 5.],
                    [14., 8.],
                    [10., 8.],
                    [8., 5.],
                ]);
            }
            Book => {
                rect([5., 4.], [19., 20.]);
                polyline(&[[8., 5.], [8., 19.]]);
                polyline(&[[11., 9.], [16., 9.]]);
            }
            Bundle => {
                rect([5., 6.], [19., 19.]);
                polyline(&[[5., 10.], [19., 10.]]);
                polyline(&[[11., 6.], [11., 19.]]);
            }
        }
    }

    pub fn ui(self, ui: &mut egui::Ui, size: f32, ink: Color32) {
        let (rect, _) = ui.allocate_exact_size(vec2(size, size), egui::Sense::hover());
        self.paint(ui.painter(), rect.center(), size, ink);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxide_mst::MstRegistry;

    #[test]
    fn catalog_icons_use_meaningful_silhouettes() {
        let registry = MstRegistry::builtin().unwrap();
        let lookup = |row| {
            let def = registry.item(registry.item_by_row[row]).unwrap();
            for_item(Some(def), row)
        };
        for (row, expected) in [
            ("Wooden_Plank", Icon::Plank),
            ("Wooden_Log", Icon::Log),
            ("Potato_Seed", Icon::Seed),
            ("Wooden_Bow", Icon::Bow),
            ("Wooden_Arrow", Icon::Ammo),
            ("Wooden_Wall", Icon::House),
            ("Campfire", Icon::Fire),
        ] {
            assert_eq!(lookup(row), expected, "{row}");
        }
        let catalog_icons = registry
            .items
            .iter()
            .filter(|item| for_item(Some(item), &item.row_name) != Icon::Bundle)
            .count();
        assert!(catalog_icons * 10 >= registry.items.len() * 9);
        assert_eq!(for_item(None, "Unknown_Thing"), Icon::Bundle);
    }
}
