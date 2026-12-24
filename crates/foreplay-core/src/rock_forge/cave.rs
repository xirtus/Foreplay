// SPDX-License-Identifier: MPL-2.0
//! Caves and tunnels cooked as a volume (`foreplay-caves`) from the same [`RockRecipe`].

use bevy_math::Vec3;
use foreplay_caves::{Cave, CaveKind, CaveSpec, Ground, Stop, carve};
use foreplay_ir::rock_recipe::{RockFormation, RockOutput, RockRecipe};
use foreplay_quarry::Lithology;

use super::RockError;

/// The cave a recipe asks for: a start to add rooms, pools and shafts to before
/// `foreplay_caves::carve`.
///
/// Every passage becomes a route with its own width; its height is the headroom plus the rise of
/// the vault. A tunnel is hewn. A cave follows its rock: a lava tube in basalt, a slot in
/// sandstone, a dissolved cave in the rest, with dripstone in limestone only.
///
/// # Errors
/// When the recipe is not a cave or a tunnel, has no passage, or is a crystal or ice.
pub fn cave_spec(recipe: &RockRecipe) -> Result<CaveSpec, RockError> {
    use RockFormation as F;
    let not = |why: &str| Err(RockError::InvalidRecipe(why.into()));
    recipe.validate().map_err(RockError::InvalidRecipe)?;
    if !matches!(recipe.output, RockOutput::Cave | RockOutput::Tunnel) {
        return not("the cave cook makes a cave or a tunnel");
    }
    if recipe.passages.is_empty() {
        return not("a cave needs at least one passage");
    }
    let (rock, natural) = match recipe.formation {
        F::ColumnarBasalt => (Lithology::Basalt, CaveKind::LavaTube),
        F::LayeredSandstone => (Lithology::Sandstone, CaveKind::Slot),
        F::Limestone => (Lithology::Limestone, CaveKind::Karst),
        F::SlateSlabs | F::Shale => (Lithology::Slate, CaveKind::Karst),
        F::Gneiss => (Lithology::Gneiss, CaveKind::Karst),
        F::BlockyGranite | F::RiverCobble | F::CrushedGravel => {
            (Lithology::Granite, CaveKind::Karst)
        }
        F::Jade | F::Ruby | F::Emerald | F::Diamond | F::Ice => {
            return not("caves in crystal and ice are not made yet");
        }
    };
    let kind = if recipe.output == RockOutput::Tunnel {
        CaveKind::Hewn
    } else {
        natural
    };
    let mut spec = CaveSpec::new(kind, recipe.shape_seed.unwrap_or(recipe.seed));
    spec.rock = rock;
    if rock != Lithology::Limestone {
        spec.drip = 0.0;
    }
    if let Some(bed) = recipe.strata_spacing_m {
        spec.bed = bed.max(0.05);
    }
    if let Some(round) = recipe.roundness {
        spec.breakdown *= 2.0 * (1.0 - round);
        spec.breakdown = spec.breakdown.clamp(0.0, 1.0);
    }
    let to = (recipe.bedding_strike_deg + 90.0).to_radians();
    let dip = recipe.bedding_dip_deg.to_radians();
    let up = Vec3::new(
        libm::sinf(dip) * libm::cosf(to),
        libm::cosf(dip),
        libm::sinf(dip) * libm::sinf(to),
    );
    // beds steeper than the cook takes are laid at its limit
    let flat = Vec3::new(up.x, 0.0, up.z).normalize_or_zero();
    spec.bed_up = if up.y < 0.31 {
        flat * 0.95 + Vec3::Y * 0.31
    } else {
        up
    };
    for pass in &recipe.passages {
        // a crawlway is kept clear for whoever fits it
        let tall = pass.headroom_m;
        spec.walker.half_width = spec.walker.half_width.min(pass.half_width_m * 0.8);
        spec.walker.height = spec.walker.height.min(tall * 0.9);
        spec.routes.push(
            pass.waypoints_m
                .iter()
                .map(|p| {
                    Stop::new(
                        Vec3::from_array(*p),
                        pass.half_width_m,
                        tall + pass.vault_rise_m,
                    )
                })
                .collect(),
        );
    }
    Ok(spec)
}

/// Cook a cave or tunnel as a volume: tiles with levels of detail that meet without cracks,
/// dripstone, water, loose stones, and the mask to cut out of the terrain. `ground` is the height
/// of the land above, for passages that come out of a hillside. Draw it with
/// [`foreplay_caves::CAVE_LOOK_WGSL`].
///
/// # Errors
/// See [`cave_spec`]; also when the cave would need too many grid cells.
pub fn cook_cave_volume(recipe: &RockRecipe, ground: Option<Ground>) -> Result<Cave, RockError> {
    carve(&cave_spec(recipe)?, ground).map_err(RockError::InvalidRecipe)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::rock_recipe::RockPassageSpec;

    fn recipe(formation: RockFormation, output: RockOutput) -> RockRecipe {
        RockRecipe {
            output,
            passages: vec![RockPassageSpec {
                waypoints_m: vec![[0.0, 0.0, -4.0], [0.5, 0.0, 0.0], [0.0, -0.1, 4.0]],
                half_width_m: 1.3,
                headroom_m: 2.1,
                vault_rise_m: 0.6,
                flat_floor_allowance_m: 0.05,
            }],
            ..RockRecipe::preset(formation, 8.0, 4.0, 3)
        }
    }

    #[test]
    fn a_saved_cave_can_be_walked() {
        let r = recipe(RockFormation::Limestone, RockOutput::Cave);
        let mut spec = cave_spec(&r).unwrap();
        assert_eq!(spec.kind, CaveKind::Karst);
        assert!((spec.bed_up.length() - 1.0).abs() < 1e-3);
        spec.cell = 0.2;
        let cave = carve(&spec, None).unwrap();
        assert!(cave.walk.ok(&spec.walker), "{:?}", cave.walk);
        assert!(!cave.tiles.is_empty());
    }

    #[test]
    fn the_rock_and_the_output_pick_the_kind() {
        use RockFormation as F;
        let kind = |f, o| cave_spec(&recipe(f, o)).unwrap().kind;
        assert_eq!(
            kind(F::ColumnarBasalt, RockOutput::Cave),
            CaveKind::LavaTube
        );
        assert_eq!(kind(F::LayeredSandstone, RockOutput::Cave), CaveKind::Slot);
        assert_eq!(kind(F::Limestone, RockOutput::Tunnel), CaveKind::Hewn);
        assert!(cave_spec(&recipe(F::Ruby, RockOutput::Cave)).is_err());
        assert!(cave_spec(&RockRecipe::default()).is_err());
    }

    #[test]
    fn steep_beds_and_crawlways_are_taken() {
        let mut r = recipe(RockFormation::Limestone, RockOutput::Cave);
        r.bedding_dip_deg = 89.0;
        r.passages[0].half_width_m = 0.4;
        r.passages[0].headroom_m = 0.8;
        cave_spec(&r).unwrap().check().unwrap();
    }
}
