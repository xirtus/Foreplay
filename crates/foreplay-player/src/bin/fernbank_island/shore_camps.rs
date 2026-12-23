// SPDX-License-Identifier: MPL-2.0
//! Rest and arrival rules for the fixed Surf Cove campsite anchors.

use bevy_math::Vec2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum CampId {
    HarborHearth = 1,
    Windbreak = 2,
    TideWatch = 3,
}

impl CampId {
    pub(super) fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::HarborHearth),
            2 => Some(Self::Windbreak),
            3 => Some(Self::TideWatch),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct CampAnchor {
    pub id: CampId,
    pub name: &'static str,
    /// Local Surf Cove X and Z, in metres.
    pub local: Vec2,
    wind_shelter: f32,
    rain_shelter: f32,
}

pub(super) const CAMP_ANCHORS: [CampAnchor; 3] = [
    CampAnchor {
        id: CampId::HarborHearth,
        name: "Harbor Hearth",
        local: Vec2::new(11.8, 5.3),
        wind_shelter: 0.45,
        rain_shelter: 0.22,
    },
    CampAnchor {
        id: CampId::Windbreak,
        name: "Bluff Windbreak",
        local: Vec2::new(-9.7, 6.45),
        wind_shelter: 0.77,
        rain_shelter: 0.68,
    },
    CampAnchor {
        id: CampId::TideWatch,
        name: "Tide Watch",
        local: Vec2::new(-1.0, 2.9),
        wind_shelter: 0.12,
        rain_shelter: 0.0,
    },
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct CampConditions {
    pub wind_mps: f32,
    pub rain: f32,
    pub wetness: f32,
    pub water_depth_m: f32,
    pub clearance_m: f32,
    pub ground_normal_y: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RestBlock {
    UnknownConditions,
    Flooded,
    Blocked,
    UnstableGround,
    Exposed,
}

impl RestBlock {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::UnknownConditions => "Campsite conditions are unavailable",
            Self::Flooded => "The tide has reached this campsite",
            Self::Blocked => "The arrival space is blocked",
            Self::UnstableGround => "The ground is too steep for a safe rest",
            Self::Exposed => "Wind and rain make this campsite unsafe",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct RestSite {
    pub anchor: CampAnchor,
    pub comfort: f32,
    pub recovery_fraction: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum RestOutcome {
    Ready(RestSite),
    Unsafe(RestBlock),
}

/// Evaluate confirmed conditions at an arrival anchor before publishing a save.
pub(super) fn assess_rest(anchor: CampAnchor, conditions: CampConditions) -> RestOutcome {
    use RestBlock::*;
    use RestOutcome::*;

    if ![
        conditions.wind_mps,
        conditions.rain,
        conditions.wetness,
        conditions.water_depth_m,
        conditions.clearance_m,
        conditions.ground_normal_y,
    ]
    .into_iter()
    .all(f32::is_finite)
    {
        return Unsafe(UnknownConditions);
    }
    if conditions.water_depth_m > 0.055 {
        return Unsafe(Flooded);
    }
    if conditions.clearance_m < 1.85 {
        return Unsafe(Blocked);
    }
    if conditions.ground_normal_y < 0.84 {
        return Unsafe(UnstableGround);
    }

    let wind = conditions.wind_mps.max(0.0) * (1.0 - anchor.wind_shelter);
    let rain = conditions.rain.clamp(0.0, 1.0) * (1.0 - anchor.rain_shelter);
    let damp = conditions.wetness.clamp(0.0, 1.0);
    if wind > 13.0 || (rain > 0.70 && damp > 0.72) {
        return Unsafe(Exposed);
    }
    let comfort = (1.0 - 0.041 * wind - 0.34 * rain - 0.28 * damp).clamp(0.0, 1.0);
    Ready(RestSite {
        anchor,
        comfort,
        recovery_fraction: 0.28 + 0.72 * comfort,
    })
}

/// Choose the best safe arrival from the authored anchors. The fallback is
/// stable for tied scores, and an unsafe nearest anchor never wins selection.
pub(super) fn select_rest(
    from_local: Vec2,
    mut observe: impl FnMut(CampAnchor) -> CampConditions,
) -> RestOutcome {
    if !from_local.is_finite() {
        return RestOutcome::Unsafe(RestBlock::UnknownConditions);
    }
    let mut best: Option<(f32, RestSite)> = None;
    let mut nearest_failure = (f32::INFINITY, RestBlock::UnknownConditions);
    for anchor in CAMP_ANCHORS {
        let distance = from_local.distance(anchor.local);
        match assess_rest(anchor, observe(anchor)) {
            RestOutcome::Ready(site) => {
                let score = site.comfort - 0.024 * distance;
                if best.is_none_or(|(highest, _)| score > highest) {
                    best = Some((score, site));
                }
            }
            RestOutcome::Unsafe(reason) => {
                if distance < nearest_failure.0 {
                    nearest_failure = (distance, reason);
                }
            }
        }
    }
    best.map_or(RestOutcome::Unsafe(nearest_failure.1), |(_, site)| {
        RestOutcome::Ready(site)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLEAR: CampConditions = CampConditions {
        wind_mps: 2.0,
        rain: 0.0,
        wetness: 0.0,
        water_depth_m: 0.0,
        clearance_m: 3.0,
        ground_normal_y: 1.0,
    };

    #[test]
    fn selection_prefers_safe_shelter_and_preserves_camp_ids() {
        let harbor = CAMP_ANCHORS[0];
        let RestOutcome::Ready(dry) = select_rest(harbor.local, |_| CLEAR) else {
            panic!("clear harbor must be safe");
        };
        assert_eq!(dry.anchor.id, CampId::HarborHearth);
        let RestOutcome::Ready(storm) = select_rest(harbor.local, |anchor| CampConditions {
            wind_mps: 22.0,
            rain: 0.92,
            wetness: 0.8,
            water_depth_m: if anchor.id == CampId::TideWatch {
                0.15
            } else {
                0.0
            },
            ..CLEAR
        }) else {
            panic!("the windbreak must remain usable");
        };
        assert_eq!(storm.anchor.id, CampId::Windbreak);
        assert!(storm.recovery_fraction < dry.recovery_fraction);
        for anchor in CAMP_ANCHORS {
            assert_eq!(CampId::from_code(anchor.id as u8), Some(anchor.id));
        }
        assert_eq!(CampId::from_code(0), None);
    }

    #[test]
    fn unsafe_and_missing_arrival_data_cannot_be_committed() {
        let blocked = select_rest(CAMP_ANCHORS[0].local, |_| CampConditions {
            clearance_m: 1.0,
            ..CLEAR
        });
        assert_eq!(blocked, RestOutcome::Unsafe(RestBlock::Blocked));
        let flooded = assess_rest(
            CAMP_ANCHORS[2],
            CampConditions {
                water_depth_m: 0.10,
                ..CLEAR
            },
        );
        assert_eq!(flooded, RestOutcome::Unsafe(RestBlock::Flooded));
        let invalid = assess_rest(
            CAMP_ANCHORS[0],
            CampConditions {
                wind_mps: f32::NAN,
                ..CLEAR
            },
        );
        assert_eq!(invalid, RestOutcome::Unsafe(RestBlock::UnknownConditions));
    }
}
