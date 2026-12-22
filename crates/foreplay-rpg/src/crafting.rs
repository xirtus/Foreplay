use std::collections::BTreeMap;

use foreplay_abilities::GameplayTagContainer;
use serde::{Deserialize, Serialize};

use crate::{Inventory, ItemCatalog, RpgError};

/// Single ingredient requirement for a `CraftingRecipe`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeIngredient {
    pub item_id: String,
    pub quantity: u32,
}

/// Declarative crafting recipe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CraftingRecipe {
    pub id: String,
    pub output_item_id: String,
    pub output_quantity: u32,
    pub ingredients: Vec<RecipeIngredient>,
    #[serde(default)]
    pub required_tags: GameplayTagContainer,
}

/// Deterministic crafting registry supporting verification and atomic craft execution.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CraftingRegistry {
    pub recipes: BTreeMap<String, CraftingRecipe>,
}

impl CraftingRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, recipe: CraftingRecipe) {
        self.recipes.insert(recipe.id.clone(), recipe);
    }

    /// Checks whether `inventory` and `actor_tags` satisfy all requirements for `recipe_id`.
    pub fn can_craft(
        &self,
        recipe_id: &str,
        inventory: &Inventory,
        actor_tags: &GameplayTagContainer,
    ) -> Result<(), RpgError> {
        let recipe = self
            .recipes
            .get(recipe_id)
            .ok_or_else(|| RpgError::UnknownRecipe(recipe_id.to_string()))?;

        for req in recipe.required_tags.iter() {
            if !actor_tags.has_tag(req) {
                return Err(RpgError::MissingRequiredTag(
                    req.as_str().to_string(),
                    recipe_id.to_string(),
                ));
            }
        }

        for ing in &recipe.ingredients {
            let have = inventory.count(&ing.item_id);
            if have < ing.quantity {
                return Err(RpgError::InsufficientItems {
                    item_id: ing.item_id.clone(),
                    needed: ing.quantity,
                    available: have,
                });
            }
        }

        Ok(())
    }

    /// Atomically verifies ingredients/tags, consumes inputs, and adds outputs to `inventory`.
    pub fn craft(
        &self,
        recipe_id: &str,
        inventory: &mut Inventory,
        actor_tags: &GameplayTagContainer,
        catalog: &ItemCatalog,
    ) -> Result<(), RpgError> {
        self.can_craft(recipe_id, inventory, actor_tags)?;
        let recipe = &self.recipes[recipe_id];

        let mut next_inv = inventory.clone();
        for ing in &recipe.ingredients {
            next_inv.remove_item(&ing.item_id, ing.quantity)?;
        }
        next_inv.add_item(&recipe.output_item_id, recipe.output_quantity, catalog)?;
        *inventory = next_inv;
        Ok(())
    }
}
