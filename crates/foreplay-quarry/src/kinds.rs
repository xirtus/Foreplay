// SPDX-License-Identifier: MPL-2.0
//! The quarry's stones on the shelf of `foreplay_bouquet`: pick one, paint it, turn its dials.

use std::sync::Arc;

use bevy_math::Vec3;
use foreplay_bouquet::{
    Ask, Card, Family, FootGrid, Grown, Habits, Kind, Lod, Part, Setting, Settings, Shelf, Skin,
    Vertex,
};

use crate::columns::{Column, ColumnSpec, Shape};
use crate::noise::Rng;
use crate::{GroundGrid, Lithology, StoneSpec, quarry};

/// The stones: one card for each.
struct Stone {
    card: Card,
    lithology: Lithology,
    settings: Vec<Setting>,
}

struct About {
    id: &'static str,
    name: &'static str,
    words: &'static str,
    lithology: Lithology,
    /// Usual size, roundness and height.
    usual: [f32; 3],
}

const STONES: [About; 8] = [
    About {
        id: "rock.granite",
        name: "Granite boulder",
        words: "rock stone forest mountain grey",
        lithology: Lithology::Granite,
        usual: [1.6, 0.55, 0.70],
    },
    About {
        id: "rock.sandstone",
        name: "Sandstone rock",
        words: "stone desert canyon layers red yellow",
        lithology: Lithology::Sandstone,
        usual: [1.8, 0.45, 0.60],
    },
    About {
        id: "rock.limestone",
        name: "Limestone rock",
        words: "stone pale white hill",
        lithology: Lithology::Limestone,
        usual: [1.4, 0.45, 0.65],
    },
    About {
        id: "rock.basalt",
        name: "Basalt rock",
        words: "stone lava volcano black dark",
        lithology: Lithology::Basalt,
        usual: [1.2, 0.30, 0.75],
    },
    About {
        id: "rock.slate",
        name: "Slate slab",
        words: "rock stone flat sheet scree",
        lithology: Lithology::Slate,
        usual: [1.1, 0.15, 0.35],
    },
    About {
        id: "rock.gneiss",
        name: "Striped gneiss",
        words: "rock stone bands mountain",
        lithology: Lithology::Gneiss,
        usual: [1.4, 0.35, 0.65],
    },
    About {
        id: "rock.cobble",
        name: "River cobbles",
        words: "rock stone round pebble beach stream",
        lithology: Lithology::Granite,
        usual: [0.28, 0.95, 0.65],
    },
    About {
        id: "rock.scree",
        name: "Broken scree",
        words: "rock stone rubble sharp gravel slope",
        lithology: Lithology::Gneiss,
        usual: [0.35, 0.05, 0.60],
    },
];

/// Put every stone on a shelf.
pub fn stock(shelf: &mut Shelf) {
    for a in STONES {
        shelf.add(Stone::new(&a));
    }
    shelf.add(Basalt::new(false));
    shelf.add(Basalt::new(true));
}

/// Basalt columns: the face of a cliff, or a stack that stands by itself.
struct Basalt {
    card: Card,
    settings: Vec<Setting>,
    stack: bool,
}

impl Basalt {
    fn new(stack: bool) -> Self {
        let dial = Setting::dial;
        let (id, name, words) = if stack {
            (
                "rock.column_stack",
                "Basalt column stack",
                "stone sea island lava pillar",
            )
        } else {
            (
                "rock.columns",
                "Basalt column wall",
                "stone cliff lava organ pipes",
            )
        };
        let [wide, tall] = if stack { [14.0, 18.0] } else { [10.0, 12.0] };
        let settings = vec![
            dial(
                "wide",
                "Width",
                "from one side to the other",
                [2.0, 40.0],
                wide,
                "m",
            )
            .front(),
            dial(
                "tall",
                "Height",
                "over the ground",
                [0.5, 60.0],
                tall,
                "m",
            )
            .front(),
            dial(
                "broken",
                "Broken",
                "whole columns, or broken down in steps",
                [0.0, 1.0],
                0.4,
                "",
            )
            .front(),
            Setting::colour("colour", "Colour", "any colour you like"),
            dial(
                "across",
                "Columns",
                "how wide each column is",
                [0.25, 2.5],
                0.8,
                "m",
            ),
            dial(
                "deep",
                "Depth",
                "how far a wall goes back into the hill",
                [1.0, 12.0],
                3.0,
                "m",
            ),
            dial(
                "sunk",
                "Sunk",
                "how far it goes on under the ground",
                [0.0, 40.0],
                1.0,
                "m",
            ),
        ];
        Self {
            card: Card {
                id: id.into(),
                name: name.into(),
                family: Family::Rocks,
                words: words.into(),
            },
            settings,
            stack,
        }
    }

    fn spec(&self, settings: &Settings, seed: u64) -> ColumnSpec {
        let of = |key| settings.number(&self.settings, key);
        ColumnSpec {
            shape: if self.stack {
                Shape::Stack {
                    radius: 0.5 * of("wide"),
                }
            } else {
                Shape::Face {
                    long: of("wide"),
                    deep: of("deep"),
                }
            },
            high: of("tall"),
            sunk: of("sunk"),
            // a thing of two columns is no wall
            across: of("across").min(0.25 * of("wide")),
            broken: of("broken"),
            seed,
        }
    }
}

/// Where each column of a wall or stack stands, for a game to walk on; `None` for other cards.
#[must_use]
pub fn columns(id: &str, settings: &Settings, seed: u64) -> Option<Vec<Column>> {
    let kind = [false, true]
        .map(Basalt::new)
        .into_iter()
        .find(|b| b.card.id == id)?;
    Some(kind.spec(settings, seed).columns())
}

impl Kind for Basalt {
    fn card(&self) -> &Card {
        &self.card
    }

    fn settings(&self) -> &[Setting] {
        &self.settings
    }

    fn habits(&self, settings: &Settings) -> Habits {
        Habits {
            slope: [0.0, 40.0],
            depth: [f32::NEG_INFINITY, f32::INFINITY],
            spacing: 1.1 * settings.number(&self.settings, "wide"),
            size: [0.8, 1.2],
            tilt: 0.0,
            clump: 0.3,
            variants: 4,
            rank: 10,
            ..Habits::default()
        }
    }

    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let mut lods = self.spec(ask.settings, ask.seed).grow();
        if ask.draft {
            lods.remove(0);
        }
        let skin = Skin::new("rock", Lithology::Basalt as u32).dyed("colour");
        let part = Part::once(lods.iter().map(lod).collect(), skin);
        let foot = 0.5 * ask.settings.number(&self.settings, "wide");
        Ok(Grown::of(vec![part], foot))
    }
}

impl Stone {
    fn new(a: &About) -> Self {
        let [size, round, tall] = a.usual;
        let dial = Setting::dial;
        let settings = vec![
            dial("size", "Size", "how wide it is", [0.05, 12.0], size, "m").front(),
            dial(
                "round",
                "Roundness",
                "sharp and fresh, or worn round by water",
                [0.0, 1.0],
                round,
                "",
            )
            .front(),
            dial(
                "tall",
                "Height",
                "flat slab or tall block",
                [0.2, 2.5],
                tall,
                "",
            )
            .front(),
            Setting::colour("colour", "Colour", "any colour you like"),
            dial(
                "deep",
                "Depth",
                "narrow or as deep as wide",
                [0.3, 1.5],
                0.82,
                "",
            ),
            dial(
                "rough",
                "Roughness",
                "smooth or craggy faces",
                [0.0, 2.5],
                1.0,
                "",
            ),
            dial(
                "beds",
                "Layers",
                "thin layers or thick ones",
                [0.3, 3.0],
                1.0,
                "",
            ),
            Setting::count("chips", "Chips", "pieces knocked off its edges", [0, 40], 9),
            Setting::count("cracks", "Cracks", "cracks running into it", [0, 8], 1),
            Setting::count("steps", "Steps", "corner blocks that fell off", [0, 8], 2),
            dial(
                "sunk",
                "Sunk",
                "lying on the ground or deep in it",
                [0.0, 0.7],
                0.25,
                "",
            ),
            dial(
                "fine",
                "Fineness",
                "how small the grains of its shape are; finer takes longer",
                [0.4, 1.6],
                1.0,
                "",
            ),
        ];
        Self {
            card: Card {
                id: a.id.into(),
                name: a.name.into(),
                family: Family::Rocks,
                words: a.words.into(),
            },
            lithology: a.lithology,
            settings,
        }
    }

    fn spec(&self, ask: &Ask<'_>) -> StoneSpec {
        let of = |key| ask.settings.number(&self.settings, key);
        let mut r = Rng::new(ask.seed ^ 0x570E);
        // no two are alike, and each keeps its own way while a dial moves
        let mut own = |by: f32| 1.0 + by * r.s();
        let size = of("size");
        let size = Vec3::new(
            size * own(0.08),
            size * of("tall") * own(0.22),
            size * of("deep") * own(0.18),
        );
        let mut spec = StoneSpec::new(self.lithology, size, ask.seed);
        // a thin slab cannot lose as much as a block and still be there
        let whole = (size.min_element() / size.max_element() / 0.45).min(1.0);
        let round = of("round") + 0.12 * (own(1.0) - 1.0);
        spec.wear = (round * (0.2 + 0.8 * whole)).clamp(0.0, 1.0);
        spec.relief = of("rough") * whole;
        spec.bed = (spec.bed * of("beds")).clamp(0.0005, 100.0);
        spec.chips = (of("chips") * own(0.4) * whole) as u32;
        spec.cracks = (of("cracks") * own(0.6)).round() as u32;
        spec.steps = (of("steps") * own(0.5) * whole * whole).round() as u32;
        spec.buried = (of("sunk") * own(0.25)).clamp(0.0, 0.8);
        spec.cells = match size.max_element() {
            _ if ask.draft => 40,
            s if s < 0.12 => 64,
            s if s < 0.5 => 96,
            _ => 144,
        };
        if !ask.draft {
            spec.cells = (spec.cells as f32 * of("fine")).round() as u32;
        }
        spec
    }
}

impl Kind for Stone {
    fn card(&self) -> &Card {
        &self.card
    }

    fn settings(&self) -> &[Setting] {
        &self.settings
    }

    fn habits(&self, settings: &Settings) -> Habits {
        let of = |key| settings.number(&self.settings, key);
        Habits {
            slope: [0.0, 50.0],
            depth: [f32::NEG_INFINITY, f32::INFINITY],
            spacing: 1.2 * of("size") * (0.5 + 0.5 * of("deep")),
            size: [0.35, 1.5],
            tilt: 0.6,
            clump: 0.5,
            variants: 5,
            rank: 20,
            ..Habits::default()
        }
    }

    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let rock = quarry(&self.spec(ask))?;
        let skin = Skin::new("rock", self.lithology as u32).dyed("colour");
        let part = Part::once(rock.lods.iter().map(lod).collect(), skin);
        let foot = foot_radius(&rock.footprint);
        let mut grown = Grown::of(vec![part], foot);
        grown.foot_grid = Some(Arc::new(foot_grid(&rock.footprint)));
        grown.native = Some(Arc::new(rock));
        Ok(grown)
    }
}

/// A level of detail as Bouquet wants it.
#[must_use]
pub fn lod(l: &crate::Lod) -> Lod {
    let vertex = |v: &crate::Vertex| Vertex {
        pos: v.pos,
        normal: v.normal,
        uv: v.uv,
        aux: v.aux,
    };
    Lod {
        vertices: l.vertices.iter().map(vertex).collect(),
        indices: l.indices.clone(),
    }
}

/// A footprint as Bouquet wants it.
#[must_use]
pub fn foot_grid(g: &GroundGrid) -> FootGrid {
    FootGrid {
        width: g.width,
        depth: g.depth,
        origin_xz: g.origin_xz,
        cell: g.cell,
        v: g.values.clone(),
    }
}

/// Radius of a circle that takes as much ground as the footprint.
#[must_use]
pub fn foot_radius(g: &GroundGrid) -> f32 {
    let under = g.values.iter().filter(|v| **v < 0.0).count();
    (under as f32 / std::f32::consts::PI).sqrt() * g.cell
}

#[cfg(test)]
mod tests {
    use foreplay_bouquet::Value;

    use super::*;

    #[test]
    fn every_stone_grows_and_takes_its_dials() {
        let mut shelf = Shelf::default();
        stock(&mut shelf);
        assert_eq!(shelf.iter().count(), STONES.len() + 2);
        for k in shelf.iter() {
            let mut turned = Settings::default();
            let first = k.grow(&Ask {
                draft: true,
                ..Ask::new(&turned, 5)
            });
            let first = first.unwrap();
            assert!(first.foot > 0.0 && first.height > 0.0 && first.parts[0].lods.len() > 1);
            let size = &k.settings()[0];
            turned.set(size, &Value::Number(3.0 * first.foot));
            // both ends of every dial can be grown
            for (i, s) in k.settings().iter().enumerate() {
                let foreplay_bouquet::SettingKind::Dial(d) = s.kind else {
                    continue;
                };
                let end = if (i + k.card().id.len()) % 2 == 0 {
                    d.lowest
                } else {
                    d.highest
                };
                turned.set(s, &Value::Number(end));
            }
            let ask = Ask {
                draft: true,
                ..Ask::new(&turned, 5)
            };
            let g = k.grow(&ask).unwrap();
            assert!(
                g.reach.is_finite() && g.reach > 0.0,
                "{} {turned:?}",
                k.card().id
            );
        }
    }
}
