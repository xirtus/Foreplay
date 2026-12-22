// SPDX-License-Identifier: MPL-2.0
//! Loose stones cooked as a volume (`foreplay-quarry`) from the same [`RockRecipe`].

use bevy_math::Vec3;
use foreplay_ir::rock_recipe::{RockFormation, RockOutput, RockRecipe, RockSilhouette};
use foreplay_quarry::{Lithology, Rock, StoneSpec, quarry};

use super::RockError;

/// The stone spec a recipe asks for: a start to change by hand before `foreplay_quarry::quarry`.
///
/// It takes the recipe's seeds, size, formation, strata spacing, roundness and the strength of
/// its weathering. Bedding strike and dip, joint angles and local weathering heights belong to
/// [`super::cook_rock_recipe`]: a loose stone has rolled and lies as it fell.
///
/// # Errors
/// When the recipe is not one loose stone, or is a crystal or ice, which are cut to facets.
pub fn stone_spec(recipe: &RockRecipe) -> Result<StoneSpec, RockError> {
    use RockFormation as F;
    let not = |why: &str| Err(RockError::InvalidRecipe(why.into()));
    recipe.validate().map_err(RockError::InvalidRecipe)?;
    if recipe.output != RockOutput::SingleStone {
        return not("the volume cook makes one loose stone");
    }
    if matches!(
        recipe.silhouette,
        RockSilhouette::CliffKit | RockSilhouette::LayeredArch | RockSilhouette::UprightShard
    ) {
        return not("cliffs, arches and shards are not loose stones");
    }
    let (kind, wear) = match recipe.formation {
        F::BlockyGranite => (Lithology::Granite, 0.40),
        F::RiverCobble => (Lithology::Granite, 0.95),
        F::CrushedGravel => (Lithology::Granite, 0.05),
        F::LayeredSandstone => (Lithology::Sandstone, 0.35),
        F::Limestone => (Lithology::Limestone, 0.50),
        F::ColumnarBasalt => (Lithology::Basalt, 0.30),
        F::SlateSlabs => (Lithology::Slate, 0.20),
        F::Shale => (Lithology::Slate, 0.40),
        F::Gneiss => (Lithology::Gneiss, 0.40),
        F::Jade | F::Ruby | F::Emerald | F::Diamond | F::Ice => {
            return not("crystals and ice are cut to facets, not quarried");
        }
    };
    let size = Vec3::new(recipe.diameter_m, recipe.height_m, recipe.diameter_m * 0.82);
    let mut spec = StoneSpec::new(kind, size, recipe.shape_seed.unwrap_or(recipe.seed));
    let weather = recipe
        .weathering
        .iter()
        .fold(0.0f32, |m, w| m.max(w.intensity));
    spec.wear = recipe
        .roundness
        .unwrap_or(wear)
        .max(weather * 0.8)
        .clamp(0.0, 1.0);
    if recipe.silhouette == RockSilhouette::FlatCobble && recipe.roundness.is_none() {
        spec.wear = spec.wear.max(0.9);
    }
    if let Some(bed) = recipe.strata_spacing_m {
        spec.bed = bed;
    }
    Ok(spec)
}

/// Cook a loose stone as a volume: sharp breaks, overhangs, cracks, five closed levels of
/// detail, and the ground it covers. Draw it with [`foreplay_quarry::ROCK_LOOK_WGSL`].
///
/// # Errors
/// See [`stone_spec`].
pub fn cook_rock_volume(recipe: &RockRecipe) -> Result<Rock, RockError> {
    quarry(&stone_spec(recipe)?).map_err(RockError::InvalidRecipe)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recipe_is_quarried_to_its_size() {
        let mut spec = stone_spec(&RockRecipe::preset(
            RockFormation::BlockyGranite,
            1.2,
            0.8,
            3,
        ))
        .unwrap();
        assert_eq!(spec.lithology, Lithology::Granite);
        spec.cells = 48;
        let rock = quarry(&spec).unwrap();
        let wide = |a: usize| {
            let v = rock.lods[0].vertices.iter().map(|v| v.pos[a]);
            v.clone().fold(f32::MIN, f32::max) - v.fold(f32::MAX, f32::min)
        };
        assert!((wide(0).max(wide(2)) - 1.2).abs() < 0.08, "{}", wide(0));
        assert!(rock.footprint.at(0.0, 0.0) < 0.0);
    }

    #[test]
    fn what_is_not_a_loose_stone_is_turned_down() {
        assert!(stone_spec(&RockRecipe::preset(RockFormation::Ruby, 0.1, 0.1, 1)).is_err());
        for shape in [RockSilhouette::LayeredArch, RockSilhouette::CliffKit] {
            assert!(stone_spec(&RockRecipe::silhouette_preset(shape, 1)).is_err());
        }
        let patch = RockRecipe {
            output: RockOutput::GravelPatch,
            ..RockRecipe::default()
        };
        assert!(stone_spec(&patch).is_err());
        assert!(stone_spec(&RockRecipe::default()).is_ok());
    }
}
