// SPDX-License-Identifier: MIT
//! Optical calibration for the native coastal surface in Triton's hybrid mode.

use bevy_math::Vec3;
use neptune::water::JerlovWaterOptics;

use crate::app::views::WaterPreset;

pub(crate) fn coastal_preset(preset: WaterPreset) -> WaterPreset {
    // A clear coast between Neptune's clear open-ocean and coastal 1C types.
    // The quarter-step toward 1C retains the wavelength-dependent extinction
    // without making the shallows behave like pure water.
    let optics = JerlovWaterOptics::from_turbidity(1.0 / 12.0);
    let scatter = Vec3::from_array(preset.scatter).lerp(optics.deep_scatter_color, 0.35);
    WaterPreset {
        absorption: optics.absorption.to_array(),
        scatter: scatter.to_array(),
        // Triton has one scattering coefficient. Match the green band that
        // carries most visible luminance and keep RGB absorption separate.
        turbidity: optics.scattering.y,
        ..preset
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::views::water_preset;

    #[test]
    fn hybrid_presets_increase_shallow_visibility_and_keep_foam_tint() {
        for name in ["reef", "clear", "tropical", "jade"] {
            let original = water_preset(name).unwrap();
            let clearer = coastal_preset(original);
            assert_eq!(clearer.foam, original.foam);
            for (before, after) in original.absorption.into_iter().zip(clearer.absorption) {
                assert!(after > 0.0);
                assert!(after + clearer.turbidity < before + original.turbidity);
            }
        }
    }

    #[test]
    fn coastal_clarity_has_bounded_bed_visibility() {
        let coast = coastal_preset(water_preset("tropical").unwrap());
        let green_extinction = coast.absorption[1] + coast.turbidity;
        let return_transmission = |bed_depth_m: f32| (-2.0 * bed_depth_m * green_extinction).exp();
        assert!(return_transmission(3.0) > 0.7);
        assert!((0.08..0.16).contains(&return_transmission(20.0)));
        assert!(return_transmission(45.0) < 0.01);
    }
}
