// SPDX-License-Identifier: MPL-2.0
use RockFormation::*;
use RockOutput::*;
use RockSilhouette::*;
use foreplay_ir::rock_recipe::{RockFormation, RockOutput, RockRecipe, RockSilhouette};

pub struct Specimen {
    pub name: &'static str,
    pub family: &'static str,
    formation: RockFormation,
    output: RockOutput,
    silhouette: RockSilhouette,
    dimensions: [f32; 2],
    dip: f32,
}

impl Specimen {
    pub fn recipe(&self, index: usize, seed: Option<u64>) -> RockRecipe {
        let [diameter, height] = self.dimensions;
        let mut recipe = RockRecipe::preset(
            self.formation,
            diameter,
            height,
            seed.unwrap_or(42 + (index as u64) * 11),
        );
        recipe.output = self.output;
        recipe.silhouette = self.silhouette;
        recipe.bedding_dip_deg = self.dip;
        recipe.subdivisions = match self.silhouette {
            LayeredArch => 16,
            CliffKit | TalusOutcrop | BlockWall | ShardCluster => 12,
            _ => 18,
        };
        if self.output == GravelPatch {
            recipe.fracture_count = Some(if index % 2 == 0 { 22 } else { 34 });
        }
        if self.output == FractureKit {
            recipe.fracture_count = Some(7);
        }
        if matches!(self.formation, SlateSlabs | Shale) {
            recipe.strata_spacing_m = Some((height * 0.18).max(0.035));
        }
        if self.formation == Gneiss {
            recipe.structure.fold_amplitude_m = Some(diameter * 0.06);
        }
        if self.family == "Columns" {
            recipe.structure.column_tilt_deg = self.dip;
            recipe.structure.column_width_m = Some(diameter * 0.27);
        }
        if self.output == CutGem {
            recipe.structure.facet_count = Some(if self.formation == Diamond { 16 } else { 8 });
        }
        if self.formation == Quartz {
            recipe.structure.facet_count = Some(6);
        }
        recipe
    }
}

macro_rules! stone {
    ($name:literal, $family:literal, $formation:ident, $silhouette:ident, $d:literal, $h:literal, $dip:expr) => {
        specimen!(
            $name,
            $family,
            $formation,
            SingleStone,
            $silhouette,
            $d,
            $h,
            $dip
        )
    };
}
macro_rules! specimen {
    ($name:literal, $family:literal, $formation:ident, $output:ident, $silhouette:ident, $d:literal, $h:literal, $dip:expr) => {
        Specimen {
            name: $name,
            family: $family,
            formation: $formation,
            output: $output,
            silhouette: $silhouette,
            dimensions: [$d, $h],
            dip: $dip,
        }
    };
}

pub const SPECIMENS: &[Specimen] = &[
    stone!(
        "Sandstone stack",
        "Bedded slabs",
        LayeredSandstone,
        LayeredStack,
        2.30,
        1.18,
        7.0
    ),
    stone!(
        "Low sandstone shelf",
        "Bedded slabs",
        LayeredSandstone,
        LayeredStack,
        2.65,
        0.53,
        2.0
    ),
    stone!(
        "Tilted shale plates",
        "Bedded slabs",
        Shale,
        LayeredStack,
        2.10,
        0.80,
        25.0
    ),
    stone!(
        "Split slate flag",
        "Bedded slabs",
        SlateSlabs,
        Natural,
        2.25,
        0.30,
        13.0
    ),
    stone!(
        "Folded gneiss shelf",
        "Bedded slabs",
        Gneiss,
        Natural,
        2.50,
        0.68,
        -17.0
    ),
    stone!(
        "Limestone ledge",
        "Bedded slabs",
        Limestone,
        LayeredStack,
        1.95,
        0.72,
        -8.0
    ),
    stone!(
        "Granite joint block",
        "Fractured blocks",
        BlockyGranite,
        JointBlock,
        1.75,
        1.14,
        8.0
    ),
    stone!(
        "Broad granite slab",
        "Fractured blocks",
        BlockyGranite,
        JointBlock,
        2.25,
        0.63,
        0.0
    ),
    stone!(
        "Weathered limestone cube",
        "Fractured blocks",
        Limestone,
        JointBlock,
        1.45,
        1.40,
        10.0
    ),
    stone!(
        "Sandstone corner block",
        "Fractured blocks",
        LayeredSandstone,
        JointBlock,
        1.58,
        1.30,
        -15.0
    ),
    stone!(
        "Slate joint wedge",
        "Fractured blocks",
        SlateSlabs,
        JointBlock,
        1.85,
        0.91,
        22.0
    ),
    specimen!(
        "Fresh granite split",
        "Fractured blocks",
        BlockyGranite,
        FractureKit,
        Natural,
        1.90,
        1.40,
        4.0
    ),
    stone!(
        "Tall slate shard",
        "Blades & spires",
        SlateSlabs,
        UprightShard,
        0.95,
        2.28,
        12.0
    ),
    stone!(
        "Twin shale blades",
        "Blades & spires",
        Shale,
        UprightShard,
        1.30,
        2.12,
        18.0
    ),
    stone!(
        "Gneiss standing stone",
        "Blades & spires",
        Gneiss,
        UprightShard,
        1.20,
        2.70,
        -16.0
    ),
    stone!(
        "Sandstone fin",
        "Blades & spires",
        LayeredSandstone,
        UprightShard,
        1.02,
        1.68,
        10.0
    ),
    stone!(
        "Limestone pinnacle",
        "Blades & spires",
        Limestone,
        UprightShard,
        0.80,
        2.00,
        -5.0
    ),
    stone!(
        "Granite fang",
        "Blades & spires",
        BlockyGranite,
        UprightShard,
        1.18,
        1.80,
        5.0
    ),
    stone!(
        "Straight basalt column",
        "Columns",
        ColumnarBasalt,
        Natural,
        0.93,
        2.40,
        0.0
    ),
    stone!(
        "Leaning basalt column",
        "Columns",
        ColumnarBasalt,
        Natural,
        0.86,
        2.45,
        22.0
    ),
    stone!(
        "Short basalt stump",
        "Columns",
        ColumnarBasalt,
        Natural,
        1.18,
        0.62,
        3.0
    ),
    stone!(
        "Tall basalt needle",
        "Columns",
        ColumnarBasalt,
        Natural,
        0.66,
        2.70,
        -11.0
    ),
    specimen!(
        "Basalt fracture group",
        "Columns",
        ColumnarBasalt,
        FractureKit,
        Natural,
        1.85,
        2.55,
        12.0
    ),
    stone!(
        "Basalt column pair",
        "Columns",
        ColumnarBasalt,
        UprightShard,
        1.32,
        2.52,
        6.0
    ),
    stone!(
        "Flat river cobble",
        "Cobbles & scree",
        RiverCobble,
        FlatCobble,
        1.55,
        0.40,
        0.0
    ),
    stone!(
        "Ovoid river boulder",
        "Cobbles & scree",
        RiverCobble,
        Natural,
        1.80,
        1.20,
        0.0
    ),
    stone!(
        "Wide beach cobble",
        "Cobbles & scree",
        RiverCobble,
        FlatCobble,
        1.80,
        0.66,
        6.0
    ),
    stone!(
        "Rounded granite erratic",
        "Cobbles & scree",
        BlockyGranite,
        Natural,
        1.95,
        1.46,
        5.0
    ),
    specimen!(
        "Angular shoulder gravel",
        "Cobbles & scree",
        CrushedGravel,
        GravelPatch,
        Natural,
        2.30,
        0.20,
        0.0
    ),
    specimen!(
        "River shingle patch",
        "Cobbles & scree",
        RiverCobble,
        GravelPatch,
        Natural,
        1.90,
        0.16,
        0.0
    ),
    stone!(
        "Jointed cliff group",
        "Cliffs & outcrops",
        BlockyGranite,
        CliffKit,
        3.40,
        2.06,
        2.0
    ),
    stone!(
        "Bedded sandstone buttress",
        "Cliffs & outcrops",
        LayeredSandstone,
        CliffKit,
        3.20,
        2.50,
        12.0
    ),
    stone!(
        "Broken slate escarpment",
        "Cliffs & outcrops",
        SlateSlabs,
        CliffKit,
        3.20,
        2.70,
        -13.0
    ),
    specimen!(
        "Limestone cliff face",
        "Cliffs & outcrops",
        Limestone,
        Cliff,
        Natural,
        5.50,
        3.10,
        13.0
    ),
    specimen!(
        "Folded mountain ridge",
        "Cliffs & outcrops",
        Gneiss,
        Mountain,
        Natural,
        6.25,
        3.55,
        20.0
    ),
    stone!(
        "Low sandstone arch",
        "Arches & portals",
        LayeredSandstone,
        LayeredArch,
        3.65,
        1.60,
        4.0
    ),
    stone!(
        "Tall limestone arch",
        "Arches & portals",
        Limestone,
        LayeredArch,
        3.65,
        2.50,
        0.0
    ),
    stone!(
        "Tilted sandstone bridge",
        "Arches & portals",
        LayeredSandstone,
        LayeredArch,
        4.20,
        1.85,
        -12.0
    ),
    specimen!(
        "Karst cave",
        "Arches & portals",
        Limestone,
        Cave,
        Natural,
        4.50,
        2.85,
        3.0
    ),
    specimen!(
        "Sandstone passage",
        "Arches & portals",
        LayeredSandstone,
        Tunnel,
        Natural,
        4.80,
        3.10,
        11.0
    ),
    stone!(
        "Broken talus outcrop",
        "Reference shapes",
        SlateSlabs,
        TalusOutcrop,
        4.6,
        3.2,
        13.0
    ),
    stone!(
        "Staggered joint wall",
        "Reference shapes",
        BlockyGranite,
        BlockWall,
        5.4,
        3.6,
        0.0
    ),
    stone!(
        "Raked cleavage slabs",
        "Reference shapes",
        SlateSlabs,
        RakedSlabs,
        3.6,
        2.0,
        18.0
    ),
    stone!(
        "Crown of jointed shards",
        "Reference shapes",
        Gneiss,
        ShardCluster,
        3.8,
        3.4,
        5.0
    ),
    stone!(
        "Narrow rock window",
        "Reference shapes",
        Limestone,
        RockWindow,
        3.5,
        5.1,
        4.0
    ),
    specimen!(
        "Clear quartz prism",
        "Crystals & gems",
        Quartz,
        RawCrystal,
        Natural,
        0.12,
        0.27,
        0.0
    ),
    specimen!(
        "Long quartz point",
        "Crystals & gems",
        Quartz,
        RawCrystal,
        Natural,
        0.08,
        0.32,
        0.0
    ),
    specimen!(
        "Cut quartz",
        "Crystals & gems",
        Quartz,
        CutGem,
        Natural,
        0.09,
        0.06,
        0.0
    ),
    specimen!(
        "Raw ruby",
        "Crystals & gems",
        Ruby,
        RawCrystal,
        Natural,
        0.10,
        0.15,
        0.0
    ),
    specimen!(
        "Cut ruby",
        "Crystals & gems",
        Ruby,
        CutGem,
        Natural,
        0.075,
        0.07,
        0.0
    ),
    specimen!(
        "Emerald prism",
        "Crystals & gems",
        Emerald,
        RawCrystal,
        Natural,
        0.10,
        0.18,
        0.0
    ),
    specimen!(
        "Step-cut emerald",
        "Crystals & gems",
        Emerald,
        CutGem,
        Natural,
        0.08,
        0.06,
        0.0
    ),
    stone!(
        "Polished jade cobble",
        "Crystals & gems",
        Jade,
        FlatCobble,
        0.18,
        0.10,
        0.0
    ),
    specimen!(
        "Rough diamond",
        "Crystals & gems",
        Diamond,
        RawCrystal,
        Natural,
        0.09,
        0.10,
        0.0
    ),
    specimen!(
        "Brilliant-cut diamond",
        "Crystals & gems",
        Diamond,
        CutGem,
        Natural,
        0.08,
        0.055,
        0.0
    ),
    specimen!(
        "Fractured ice point",
        "Crystals & gems",
        Ice,
        RawCrystal,
        Natural,
        0.28,
        0.45,
        0.0
    ),
];
