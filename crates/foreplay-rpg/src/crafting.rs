use std::collections::BTreeMap;

use foreplay_abilities::GameplayTagContainer;
use serde::{Deserialize, Serialize};

use crate::digest::Fnv1a64;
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

    /// Computes a deterministic 64-bit FNV-1a digest over all registered crafting recipes.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("CraftingRegistry");
        h.write_usize(self.recipes.len());
        for (id, recipe) in &self.recipes {
            h.write_str(id);
            h.write_str(&recipe.output_item_id);
            h.write_u32(recipe.output_quantity);
            h.write_usize(recipe.ingredients.len());
            for ing in &recipe.ingredients {
                h.write_str(&ing.item_id);
                h.write_u32(ing.quantity);
            }
            let tags: Vec<&str> = recipe.required_tags.iter().map(|t| t.as_str()).collect();
            h.write_usize(tags.len());
            for tag in tags {
                h.write_str(tag);
            }
        }
        h.finish()
    }

    /// Checks whether `inventory` and `actor_tags` satisfy all requirements for `recipe_id`.
    ///
    /// Aggregates duplicate ingredient lines so recipes listing the same `item_id` multiple times
    /// validate against the true combined requirement.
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

        let mut required_totals: BTreeMap<&str, u64> = BTreeMap::new();
        for ing in &recipe.ingredients {
            let entry = required_totals.entry(ing.item_id.as_str()).or_insert(0);
            *entry = entry.saturating_add(u64::from(ing.quantity));
        }

        for (item_id, needed) in required_totals {
            let have = inventory.count(item_id);
            if u64::from(have) < needed {
                return Err(RpgError::InsufficientItems {
                    item_id: item_id.to_string(),
                    needed: needed.min(u64::from(u32::MAX)) as u32,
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

        let mut required_totals: BTreeMap<&str, u64> = BTreeMap::new();
        for ing in &recipe.ingredients {
            let entry = required_totals.entry(ing.item_id.as_str()).or_insert(0);
            *entry = entry.saturating_add(u64::from(ing.quantity));
        }

        let mut next_inv = inventory.clone();
        for (item_id, needed) in required_totals {
            let qty = needed.min(u64::from(u32::MAX)) as u32;
            next_inv.remove_item(item_id, qty)?;
        }
        next_inv.add_item(&recipe.output_item_id, recipe.output_quantity, catalog)?;
        *inventory = next_inv;
        Ok(())
    }
}
