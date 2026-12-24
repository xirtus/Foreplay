//! Saved sculpt and Flora authoring inputs for the Rainline bank patch.

use serde::{Deserialize, Serialize};

pub const RAINLINE_BANK_X_M: [f32; 2] = [-6.5, 1.5];
pub const RAINLINE_BANK_Z_M: [f32; 2] = [22.0, 25.0];
pub const RAINLINE_BANK_RADIUS_M: [f32; 2] = [0.25, 1.25];
pub const RAINLINE_BANK_DEPTH_M: [f32; 2] = [0.02, 0.45];

const VERSION: u8 = 1;
const PLANT_SLOTS: u16 = 198;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RainlineBankSculpt {
    #[serde(deserialize_with = "metre_json::pair")]
    pub center_xz_m: [f32; 2],
    #[serde(deserialize_with = "metre_json::scalar")]
    pub radius_m: f32,
    #[serde(deserialize_with = "metre_json::scalar")]
    pub depth_m: f32,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RainlineBankPin {
    pub slot: u16,
    #[serde(deserialize_with = "metre_json::pair")]
    pub root_xz_m: [f32; 2],
}

#[doc(hidden)]
pub mod metre_json {
    use serde::{Deserialize, Deserializer, de::Error};

    #[derive(Deserialize)]
    #[serde(transparent)]
    struct Metre(#[serde(deserialize_with = "scalar")] f32);

    pub fn scalar<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f32, D::Error> {
        // Internally tagged Rainline messages buffer their fields. Preserve
        // decimal numbers whether serde_json buffers them as a float or Number.
        let value = if deserializer.is_human_readable() {
            let number = serde_json::Number::deserialize(deserializer)?;
            number
                .to_string()
                .parse::<f32>()
                .map_err(D::Error::custom)?
        } else {
            f32::deserialize(deserializer)?
        };
        if !value.is_finite() {
            return Err(D::Error::custom("expected finite world metres"));
        }
        Ok(value)
    }

    pub fn pair<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[f32; 2], D::Error> {
        <[Metre; 2]>::deserialize(deserializer).map(|values| values.map(|Metre(value)| value))
    }

    pub fn point<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[f32; 3], D::Error> {
        <[Metre; 3]>::deserialize(deserializer).map(|values| values.map(|Metre(value)| value))
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RainlineBankRecipe {
    pub version: u8,
    pub sculpt: Option<RainlineBankSculpt>,
    pub pins: [Option<RainlineBankPin>; 4],
}

impl Default for RainlineBankRecipe {
    fn default() -> Self {
        Self {
            version: VERSION,
            sculpt: None,
            pins: [None; 4],
        }
    }
}

impl RainlineBankPin {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.slot >= PLANT_SLOTS {
            return Err("the bank plant slot does not exist");
        }
        validate_bank_position(self.root_xz_m)
    }
}

impl RainlineBankRecipe {
    /// Validate persisted inputs before evaluating terrain-specific constraints.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.version != VERSION {
            return Err("unsupported Rainline bank recipe version");
        }
        if let Some(sculpt) = self.sculpt {
            validate_bank_position(sculpt.center_xz_m)?;
            let [min_radius, max_radius] = RAINLINE_BANK_RADIUS_M;
            let [min_depth, max_depth] = RAINLINE_BANK_DEPTH_M;
            if !(min_radius..=max_radius).contains(&sculpt.radius_m) {
                return Err("bank sculpt radius must be between 0.25 and 1.25 m");
            }
            if !(min_depth..=max_depth).contains(&sculpt.depth_m) {
                return Err("bank sculpt depth must be between 0.02 and 0.45 m");
            }
        }
        for (index, pin) in self.pins.iter().enumerate() {
            if let Some(pin) = pin {
                pin.validate()?;
                if self.pins[..index]
                    .iter()
                    .flatten()
                    .any(|previous| previous.slot == pin.slot)
                {
                    return Err("a bank recipe cannot pin the same plant twice");
                }
            }
        }
        Ok(())
    }
}

pub fn validate_bank_position([x, z]: [f32; 2]) -> Result<(), &'static str> {
    let [min_x, max_x] = RAINLINE_BANK_X_M;
    let [min_z, max_z] = RAINLINE_BANK_Z_M;
    if (min_x..=max_x).contains(&x) && (min_z..=max_z).contains(&z) {
        Ok(())
    } else {
        Err("position must be within the Rainline bank patch")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bank_recipe_round_trips_sparse_pins_and_validates_inputs() {
        let pin = RainlineBankPin {
            slot: 197,
            root_xz_m: [0.14, 23.02],
        };
        let mut recipe = RainlineBankRecipe {
            sculpt: Some(RainlineBankSculpt {
                center_xz_m: [-2.0, 24.3],
                radius_m: 0.65,
                depth_m: 0.28,
            }),
            pins: [None, Some(pin), None, None],
            ..Default::default()
        };
        assert!(recipe.validate().is_ok());
        let encoded = serde_json::to_string(&recipe).unwrap();
        assert_eq!(
            serde_json::from_str::<RainlineBankRecipe>(&encoded).unwrap(),
            recipe
        );
        recipe.pins[2] = Some(pin);
        assert_eq!(
            recipe.validate(),
            Err("a bank recipe cannot pin the same plant twice")
        );
        recipe.pins[2] = None;
        recipe.sculpt.as_mut().unwrap().depth_m = f32::NAN;
        assert!(recipe.validate().is_err());
    }
}
