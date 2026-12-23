// SPDX-License-Identifier: MPL-2.0
//! The Court of Honor of the World's Columbian Exposition, Chicago 1893
//! (`foreplay-polyamour::fair_court_of_honor`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Each building is a recipe of its own; [`court`] says where each stands. The frame is east (+X),
//! up (+Y), south (+Z), with the origin under the middle of the Columbian Arch. Places come from
//! the Union News Company's map of the grounds (1893), scaled by the 800 ft of the Agricultural
//! Building, and from a fit of the cameras of three photographs; they are good to some 5 ft.

use crate::building_model::BuildingModel;
use crate::fair_court_administration::{AdministrationSpec, administration_building};
use crate::fair_court_agriculture::{AgricultureSpec, agricultural_building};
use crate::fair_court_basin::{BasinSpec, grand_basin};
use crate::fair_court_halls::{
    MachinerySpec, ManufacturesSpec, machinery_hall, manufactures_building,
};
use crate::fair_court_kit::FT;
use crate::fair_court_peristyle::{PeristyleSpec, peristyle};
use crate::landmark_set::{Landmark, built};
use bevy_math::DVec3;
use std::f64::consts::{FRAC_PI_2, PI};

/// One building of the court and where it stands.
pub struct Part {
    pub id: &'static str,
    pub at: DVec3,
    /// Turn about the vertical; fronts look along +Z before it.
    pub yaw: f64,
    pub build: fn() -> Result<BuildingModel, String>,
}

/// The court on its real plan. Every part keeps under the limit of pieces by itself.
pub fn court() -> Vec<Part> {
    vec![
        // two steps of 17 cm lead up to its floor
        Part {
            id: "court_peristyle",
            at: DVec3::new(0.0, 0.34, 0.0),
            yaw: -FRAC_PI_2,
            build: || built(peristyle(&PeristyleSpec::default())),
        },
        Part {
            id: "court_basin",
            at: DVec3::ZERO,
            yaw: 0.0,
            build: || built(grand_basin(&BasinSpec::default())),
        },
        Part {
            id: "court_agriculture",
            at: DVec3::new(-796.0 * FT, 0.0, 338.0 * FT),
            yaw: PI,
            build: || built(agricultural_building(&AgricultureSpec::default())),
        },
        Part {
            id: "court_administration",
            at: DVec3::new(-1926.0 * FT, 0.0, 0.0),
            yaw: FRAC_PI_2,
            build: || built(administration_building(&AdministrationSpec::default())),
        },
        // the short south front looks at the basin
        Part {
            id: "court_manufactures",
            at: DVec3::new(-796.0 * FT, 0.0, (-325.0 - 1687.0 * 0.5) * FT),
            yaw: 0.0,
            build: || built(manufactures_building(&ManufacturesSpec::default())),
        },
        // its north front looks at the Administration Building, its east front at the canal
        Part {
            id: "court_machinery",
            at: DVec3::new((-1503.0 - 423.0) * FT, 0.0, (351.0 + 246.0) * FT),
            yaw: PI,
            build: || built(machinery_hall(&MachinerySpec::default())),
        },
    ]
}

/// Level of the water below the ground of the court.
pub const WATER: f64 = -11.0 * FT;

pub const SET: &[Landmark] = &[
    Landmark {
        id: "court_peristyle",
        name: "Peristyle and Columbian Arch",
        place: "World's Columbian Exposition, Chicago",
        year: 1893,
        style: "Beaux-Arts, Corinthian, in staff",
        build: || built(peristyle(&PeristyleSpec::default())),
    },
    Landmark {
        id: "court_basin",
        name: "Grand Basin",
        place: "World's Columbian Exposition, Chicago",
        year: 1893,
        style: "Beaux-Arts, in staff",
        build: || built(grand_basin(&BasinSpec::default())),
    },
    Landmark {
        id: "court_agriculture",
        name: "Agricultural Building",
        place: "World's Columbian Exposition, Chicago",
        year: 1893,
        style: "Beaux-Arts, Corinthian, in staff",
        build: || built(agricultural_building(&AgricultureSpec::default())),
    },
    Landmark {
        id: "court_administration",
        name: "Administration Building",
        place: "World's Columbian Exposition, Chicago",
        year: 1893,
        style: "French Renaissance, Doric and Ionic, in staff with a gilded dome",
        build: || built(administration_building(&AdministrationSpec::default())),
    },
    Landmark {
        id: "court_manufactures",
        name: "Manufactures and Liberal Arts Building",
        place: "World's Columbian Exposition, Chicago",
        year: 1893,
        style: "Beaux-Arts, Corinthian, in staff on steel arches",
        build: || built(manufactures_building(&ManufacturesSpec::default())),
    },
    Landmark {
        id: "court_machinery",
        name: "Machinery Hall",
        place: "World's Columbian Exposition, Chicago",
        year: 1893,
        style: "Spanish Renaissance with Corinthian porticos, in staff",
        build: || built(machinery_hall(&MachinerySpec::default())),
    },
];
