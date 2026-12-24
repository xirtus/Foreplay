// SPDX-License-Identifier: MPL-2.0
//! Default sandbox behavior selection from scene resources and simulation ownership.

use foreplay_gameplay::surface::CausalFootprintSampling;

/// Runtime facts supplied by the scene adapter after it resolves authored support.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SandboxScene {
    pub vehicle_contact: bool,
    pub exposed_pavement: bool,
    pub weather: bool,
    pub cascade_spray: bool,
    pub owned_bank_receivers: bool,
    pub canopy_solar_input: bool,
    pub deep_water: bool,
}

/// The simulation owner decides which behaviors can mutate the world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SandboxAuthority {
    Local,
    Replicated,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SandboxBehaviors {
    pub tire_sampling: CausalFootprintSampling,
    pub road_climate: bool,
    pub watershed_response: bool,
    pub waterfall_bank_wetting: bool,
    pub waterfall_rainbow: bool,
    pub impact_spray_rainbow: bool,
}

impl SandboxScene {
    /// Resolve the local defaults once scene prerequisites are known. Weather and optical
    /// visibility still come from the live simulation each tick and each rendered frame.
    #[must_use]
    pub fn automatic(self, authority: SandboxAuthority) -> SandboxBehaviors {
        if authority == SandboxAuthority::Replicated {
            return SandboxBehaviors::default();
        }
        let bank = self.cascade_spray && self.owned_bank_receivers;
        SandboxBehaviors {
            tire_sampling: if self.vehicle_contact {
                CausalFootprintSampling::Gaussian
            } else {
                CausalFootprintSampling::Center
            },
            road_climate: self.vehicle_contact && self.exposed_pavement && self.weather,
            watershed_response: bank && self.canopy_solar_input && self.weather,
            waterfall_bank_wetting: bank,
            waterfall_rainbow: self.cascade_spray,
            impact_spray_rainbow: self.deep_water,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_sandbox_requires_resources_and_respects_authority() {
        let empty = SandboxScene::default();
        assert_eq!(
            empty.automatic(SandboxAuthority::Local),
            SandboxBehaviors::default()
        );

        let water_only = SandboxScene {
            deep_water: true,
            ..empty
        };
        let behavior = water_only.automatic(SandboxAuthority::Local);
        assert!(behavior.impact_spray_rainbow);
        assert!(!behavior.waterfall_rainbow && !behavior.waterfall_bank_wetting);

        let cascade = SandboxScene {
            cascade_spray: true,
            ..empty
        };
        let behavior = cascade.automatic(SandboxAuthority::Local);
        assert!(behavior.waterfall_rainbow);
        assert!(!behavior.waterfall_bank_wetting && !behavior.watershed_response);

        let bank = SandboxScene {
            owned_bank_receivers: true,
            ..cascade
        };
        let behavior = bank.automatic(SandboxAuthority::Local);
        assert!(behavior.waterfall_bank_wetting);
        assert!(!behavior.watershed_response);

        let scene = SandboxScene {
            vehicle_contact: true,
            exposed_pavement: true,
            weather: true,
            canopy_solar_input: true,
            deep_water: true,
            ..bank
        };
        let behavior = scene.automatic(SandboxAuthority::Local);
        assert_eq!(behavior.tire_sampling, CausalFootprintSampling::Gaussian);
        assert!(behavior.road_climate && behavior.watershed_response);
        assert_eq!(
            scene.automatic(SandboxAuthority::Replicated),
            SandboxBehaviors::default()
        );
    }
}
