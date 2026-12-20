// SPDX-License-Identifier: MPL-2.0
//! Portable authoring overrides for RockForge surface and dielectric materials.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::IrValue;
use crate::rock_recipe::{RockFormation, RockOutput, RockRecipe};

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RockFinish {
    pub polish: f32,
    pub roughness: Option<f32>,
    pub ior: Option<f32>,
    pub transmission: Option<f32>,
    pub thickness_m: Option<f32>,
    pub attenuation_distance_m: Option<f32>,
    pub attenuation_color: Option<[f32; 3]>,
    pub dispersion: Option<f32>,
    pub scattering: Option<f32>,
}

impl RockFinish {
    pub fn validate(&self) -> Result<(), String> {
        for (name, value, range) in [
            ("polish", Some(self.polish), 0.0..=1.0),
            ("roughness", self.roughness, 0.0..=1.0),
            ("ior", self.ior, 1.0..=4.0),
            ("transmission", self.transmission, 0.0..=1.0),
            ("thickness_m", self.thickness_m, 0.000_001..=1000.0),
            (
                "attenuation_distance_m",
                self.attenuation_distance_m,
                0.000_001..=1000.0,
            ),
            ("dispersion", self.dispersion, 0.0..=1.0),
            ("scattering", self.scattering, 0.0..=1.0),
        ] {
            if value.is_some_and(|value| !range.contains(&value)) {
                return Err(format!("rock finish {name} must be in {range:?}"));
            }
        }
        if self
            .attenuation_color
            .is_some_and(|color| color.into_iter().any(|v| !(0.0..=1.0).contains(&v)))
        {
            return Err(
                "rock finish attenuation color needs three linear components in [0, 1]".into(),
            );
        }
        Ok(())
    }

    #[must_use]
    pub fn to_value(&self) -> IrValue {
        let mut fields = BTreeMap::from([("polish".into(), IrValue::F64(f64::from(self.polish)))]);
        for (name, value) in [
            ("roughness", self.roughness),
            ("ior", self.ior),
            ("transmission", self.transmission),
            ("thickness_m", self.thickness_m),
            ("attenuation_distance_m", self.attenuation_distance_m),
            ("dispersion", self.dispersion),
            ("scattering", self.scattering),
        ] {
            if let Some(value) = value {
                fields.insert(name.into(), IrValue::F64(f64::from(value)));
            }
        }
        if let Some(color) = self.attenuation_color {
            fields.insert("attenuation_color".into(), IrValue::Vec3(color));
        }
        IrValue::Map(fields)
    }

    pub fn from_value(value: &IrValue) -> Result<Self, String> {
        let IrValue::Map(fields) = value else {
            return Err("rock finish must be a map".into());
        };
        let mut finish = Self::default();
        for (name, value) in fields {
            if name == "attenuation_color" {
                let IrValue::Vec3(color) = value else {
                    return Err("rock finish attenuation_color must be a Vec3".into());
                };
                finish.attenuation_color = Some(*color);
                continue;
            }
            let IrValue::F64(value) = value else {
                return Err(format!("rock finish {name} must be a number"));
            };
            let value = *value as f32;
            match name.as_str() {
                "polish" => finish.polish = value,
                "roughness" => finish.roughness = Some(value),
                "ior" => finish.ior = Some(value),
                "transmission" => finish.transmission = Some(value),
                "thickness_m" => finish.thickness_m = Some(value),
                "attenuation_distance_m" => finish.attenuation_distance_m = Some(value),
                "dispersion" => finish.dispersion = Some(value),
                "scattering" => finish.scattering = Some(value),
                _ => return Err(format!("unknown rock finish field {name}")),
            }
        }
        finish.validate()?;
        Ok(finish)
    }
}

/// Resolved linear RGB and optical properties shared by native and web previews.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct RockMaterialProfile {
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub ior: f32,
    pub transmission: f32,
    pub thickness_m: f32,
    pub attenuation_distance_m: f32,
    pub attenuation_color: [f32; 3],
    /// glTF dispersion strength. The native path tracer converts this to a Cauchy coefficient.
    pub dispersion: f32,
    pub scattering: f32,
}

impl RockMaterialProfile {
    pub const PRESET_IDS: &[&str] = &[
        "rockforge/auto",
        "rockforge/basalt",
        "rockforge/slate",
        "rockforge/granite",
        "rockforge/sandstone",
        "rockforge/cobble",
        "rockforge/shale",
        "rockforge/gneiss",
        "rockforge/limestone",
        "rockforge/gravel",
        "rockforge/jade",
        "rockforge/ruby",
        "rockforge/emerald",
        "rockforge/diamond",
        "rockforge/ice",
        "rockforge/quartz",
    ];

    #[must_use]
    pub fn from_recipe(recipe: &RockRecipe) -> Self {
        use RockFormation::*;
        let material = match recipe.material_id.as_str() {
            "rockforge/basalt" => ColumnarBasalt,
            "rockforge/slate" => SlateSlabs,
            "rockforge/granite" => BlockyGranite,
            "rockforge/sandstone" => LayeredSandstone,
            "rockforge/cobble" => RiverCobble,
            "rockforge/shale" => Shale,
            "rockforge/gneiss" => Gneiss,
            "rockforge/limestone" => Limestone,
            "rockforge/gravel" => CrushedGravel,
            "rockforge/jade" => Jade,
            "rockforge/ruby" => Ruby,
            "rockforge/emerald" => Emerald,
            "rockforge/diamond" => Diamond,
            "rockforge/ice" => Ice,
            "rockforge/quartz" => Quartz,
            _ => recipe.formation,
        };
        let mut profile = match material {
            ColumnarBasalt => Self::stone([0.16, 0.17, 0.18], 0.77),
            SlateSlabs => Self::stone([0.23, 0.26, 0.28], 0.74),
            BlockyGranite => Self::stone([0.43, 0.39, 0.35], 0.81),
            LayeredSandstone => Self::stone([0.51, 0.32, 0.18], 0.83),
            RiverCobble => Self::stone([0.35, 0.34, 0.30], 0.52),
            Shale => Self::stone([0.24, 0.21, 0.18], 0.87),
            Gneiss => Self::stone([0.42, 0.39, 0.37], 0.75),
            Limestone => Self::stone([0.46, 0.44, 0.38], 0.82),
            CrushedGravel => Self::stone([0.35, 0.33, 0.30], 0.88),
            Jade => Self {
                ior: 1.66,
                transmission: 0.59,
                attenuation_distance_m: 0.045,
                attenuation_color: [0.31, 0.83, 0.46],
                scattering: 0.62,
                ..Self::stone([0.14, 0.47, 0.24], 0.34)
            },
            Ruby => Self {
                ior: 1.766,
                transmission: 0.91,
                attenuation_distance_m: 0.022,
                attenuation_color: [0.92, 0.13, 0.23],
                dispersion: 0.12,
                scattering: 0.04,
                ..Self::stone([0.64, 0.13, 0.19], 0.22)
            },
            Emerald => Self {
                ior: 1.58,
                transmission: 0.87,
                attenuation_distance_m: 0.032,
                attenuation_color: [0.18, 0.80, 0.39],
                dispersion: 0.09,
                scattering: 0.11,
                ..Self::stone([0.11, 0.54, 0.29], 0.25)
            },
            Diamond => Self {
                ior: 2.417,
                transmission: 0.99,
                attenuation_distance_m: 1.2,
                dispersion: 0.60,
                ..Self::stone([0.93, 0.96, 0.99], 0.13)
            },
            Quartz => Self {
                ior: 1.544,
                transmission: 0.93,
                attenuation_distance_m: 0.60,
                attenuation_color: [0.90, 0.95, 0.98],
                scattering: 0.08,
                ..Self::stone([0.82, 0.85, 0.88], 0.17)
            },
            Ice => Self {
                ior: 1.31,
                transmission: 0.94,
                attenuation_distance_m: 0.95,
                attenuation_color: [0.67, 0.85, 0.95],
                dispersion: 0.04,
                scattering: 0.22,
                ..Self::stone([0.69, 0.84, 0.92], 0.33)
            },
        };
        let finish = recipe.finish;
        let cut_polish = if recipe.output == RockOutput::CutGem {
            0.8
        } else {
            0.0
        };
        let polish = finish.polish.max(cut_polish);
        profile.roughness = finish
            .roughness
            .unwrap_or(profile.roughness + (0.035 - profile.roughness) * polish);
        profile.ior = finish.ior.unwrap_or(profile.ior);
        profile.transmission = finish.transmission.unwrap_or(profile.transmission);
        profile.thickness_m = finish
            .thickness_m
            .unwrap_or(recipe.height_m.min(recipe.diameter_m) * 0.65);
        profile.attenuation_distance_m = finish
            .attenuation_distance_m
            .unwrap_or(profile.attenuation_distance_m);
        profile.attenuation_color = finish
            .attenuation_color
            .unwrap_or(profile.attenuation_color);
        profile.dispersion = finish.dispersion.unwrap_or(profile.dispersion);
        profile.scattering = finish.scattering.unwrap_or(profile.scattering);
        profile
    }

    const fn stone(base_color: [f32; 3], roughness: f32) -> Self {
        Self {
            base_color,
            roughness,
            ior: 1.5,
            transmission: 0.0,
            thickness_m: 0.0,
            attenuation_distance_m: 1.0,
            attenuation_color: [1.0; 3],
            dispersion: 0.0,
            scattering: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rock_finish_round_trips_and_rejects_non_finite_inputs() {
        let finish = RockFinish {
            ior: Some(2.417),
            attenuation_color: Some([0.9, 0.7, 0.5]),
            thickness_m: Some(0.04),
            polish: 0.8,
            ..Default::default()
        };
        assert_eq!(RockFinish::from_value(&finish.to_value()), Ok(finish));
        assert!(
            RockFinish::from_value(&IrValue::Map(BTreeMap::from([(
                "ior".into(),
                IrValue::F64(f64::INFINITY),
            )])))
            .is_err()
        );
    }
}
