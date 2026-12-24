// SPDX-License-Identifier: MPL-2.0
//! What walls, floors and roofs are made of, layer by layer, and what each material can take.
//!
//! Thicknesses are common US sizes. Strengths and fire numbers are rounded engineering values
//! (USDA Wood Handbook for timber, char at 0.6 mm a minute and piloted ignition near 350 C);
//! they are meant to make things break in the right order, not to design a real building.

use crate::model::{Construction, WallAssembly};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Material {
    #[default]
    Timber,
    Osb,
    Drywall,
    Insulation,
    Housewrap,
    Siding,
    Shingle,
    Underlay,
    Concrete,
    Steel,
    MetalStud,
    Brick,
    Glass,
    Aluminium,
    Copper,
    Pipe,
    Duct,
    CeilingTile,
    Oak,
    Carpet,
    Tile,
    Vinyl,
    Membrane,
    Fabric,
    Ceramic,
    Plastic,
    Screen,
    PaintedMetal,
    Laminate,
    Paper,
    Leaf,
    Slate,
}

/// Physical facts of a [`Material`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Properties {
    /// kg per cubic metre.
    pub density: f32,
    /// Pa, pulled apart.
    pub tension: f32,
    /// Pa, crushed.
    pub compression: f32,
    /// C at which it catches fire next to a flame; infinite if it never does.
    pub ignition: f32,
    /// MJ per kg.
    pub heat: f32,
    /// J per kg per K.
    pub capacity: f32,
    /// C at which half the strength is gone.
    pub softens: f32,
    /// Breaks without bending first.
    pub brittle: bool,
}

impl Material {
    pub const COUNT: usize = 32;

    /// Catches fire next to a flame.
    #[must_use]
    pub fn burns(self) -> bool {
        self.properties().ignition.is_finite()
    }

    #[must_use]
    pub fn properties(self) -> Properties {
        let never = f32::INFINITY;
        let p = |density, tension, compression, ignition, heat, capacity, softens, brittle| {
            Properties { density, tension, compression, ignition, heat, capacity, softens, brittle }
        };
        match self {
            Self::Timber => p(500.0, 40e6, 35e6, 350.0, 17.5, 1700.0, 300.0, false),
            Self::Oak => p(700.0, 50e6, 45e6, 360.0, 17.5, 1700.0, 300.0, false),
            Self::Osb => p(620.0, 12e6, 15e6, 340.0, 17.5, 1700.0, 290.0, false),
            Self::Laminate => p(650.0, 10e6, 12e6, 330.0, 17.0, 1700.0, 280.0, false),
            Self::Drywall => p(680.0, 1.2e6, 5e6, never, 0.0, 1100.0, 500.0, true),
            Self::Insulation => p(14.0, 2e3, 2e3, never, 0.0, 840.0, 600.0, false),
            Self::Housewrap => p(300.0, 8e6, 1e5, 330.0, 43.0, 1900.0, 130.0, false),
            Self::Siding => p(550.0, 20e6, 20e6, 350.0, 17.5, 1700.0, 300.0, false),
            Self::Shingle => p(1100.0, 4e6, 4e6, 370.0, 12.0, 1500.0, 120.0, false),
            Self::Underlay => p(1000.0, 3e6, 1e6, 350.0, 20.0, 1500.0, 110.0, false),
            Self::Membrane => p(1200.0, 10e6, 5e6, 390.0, 18.0, 1600.0, 150.0, false),
            Self::Concrete => p(2400.0, 3e6, 30e6, never, 0.0, 900.0, 600.0, true),
            Self::Steel => p(7850.0, 400e6, 400e6, never, 0.0, 600.0, 580.0, false),
            Self::MetalStud => p(7850.0, 300e6, 60e6, never, 0.0, 600.0, 520.0, false),
            Self::Aluminium => p(2700.0, 180e6, 180e6, never, 0.0, 900.0, 260.0, false),
            Self::PaintedMetal => p(1400.0, 200e6, 100e6, never, 0.0, 600.0, 580.0, false),
            Self::Duct => p(400.0, 100e6, 5e6, never, 0.0, 600.0, 520.0, false),
            Self::Copper => p(4000.0, 210e6, 100e6, never, 0.0, 390.0, 300.0, false),
            Self::Pipe => p(1400.0, 45e6, 45e6, 390.0, 18.0, 1000.0, 90.0, false),
            Self::Brick => p(1900.0, 1.0e6, 15e6, never, 0.0, 840.0, 800.0, true),
            Self::Slate => p(2700.0, 12e6, 100e6, never, 0.0, 760.0, 900.0, true),
            Self::Tile => p(2100.0, 8e6, 80e6, never, 0.0, 840.0, 900.0, true),
            Self::Ceramic => p(2000.0, 20e6, 200e6, never, 0.0, 840.0, 1000.0, true),
            Self::Glass => p(2500.0, 40e6, 400e6, never, 0.0, 840.0, 250.0, true),
            Self::Screen => p(900.0, 20e6, 20e6, 400.0, 25.0, 1200.0, 130.0, true),
            Self::CeilingTile => p(250.0, 2e5, 1e6, never, 0.0, 900.0, 450.0, true),
            Self::Carpet => p(300.0, 3e6, 1e5, 290.0, 25.0, 1500.0, 160.0, false),
            Self::Vinyl => p(1300.0, 15e6, 5e6, 390.0, 18.0, 1400.0, 90.0, false),
            Self::Fabric => p(110.0, 2e6, 1e5, 280.0, 24.0, 1400.0, 180.0, false),
            Self::Plastic => p(500.0, 35e6, 40e6, 380.0, 32.0, 1500.0, 110.0, false),
            Self::Paper => p(600.0, 5e6, 1e6, 230.0, 16.0, 1400.0, 220.0, false),
            Self::Leaf => p(80.0, 1e6, 1e5, 250.0, 15.0, 2000.0, 150.0, false),
        }
    }
}

/// A sheet of the stack, listed from the left side of the wall (`sides[0]`) to the right.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    pub material: Material,
    pub thickness: f64,
    pub role: LayerRole,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerRole {
    /// Boards or panels fixed to the frame.
    Sheet,
    /// Studs `spacing_mm` apart with whatever runs between them.
    Frame { spacing_mm: u32, insulated: bool },
    /// Bricks, blocks or cast concrete.
    Solid,
}

const fn sheet(material: Material, thickness: f64) -> Layer {
    Layer { material, thickness, role: LayerRole::Sheet }
}
const fn frame(material: Material, thickness: f64, spacing_mm: u32, insulated: bool) -> Layer {
    Layer { material, thickness, role: LayerRole::Frame { spacing_mm, insulated } }
}
const fn solid(material: Material, thickness: f64) -> Layer {
    Layer { material, thickness, role: LayerRole::Solid }
}

/// 12.7 mm board.
pub const DRYWALL: f64 = 0.0127;

const TIMBER_EXTERIOR: [Layer; 5] = [
    sheet(Material::Drywall, DRYWALL),
    frame(Material::Timber, 0.140, 406, true),
    sheet(Material::Osb, 0.011),
    sheet(Material::Housewrap, 0.001),
    sheet(Material::Siding, 0.012),
];
const TIMBER_INTERIOR: [Layer; 3] = [
    sheet(Material::Drywall, DRYWALL),
    frame(Material::Timber, 0.089, 406, false),
    sheet(Material::Drywall, DRYWALL),
];
const METAL_STUD: [Layer; 3] = [
    sheet(Material::Drywall, DRYWALL),
    frame(Material::MetalStud, 0.092, 610, false),
    sheet(Material::Drywall, DRYWALL),
];
const MASONRY: [Layer; 4] = [
    sheet(Material::Drywall, DRYWALL),
    solid(Material::Concrete, 0.140),
    sheet(Material::Insulation, 0.050),
    solid(Material::Brick, 0.090),
];
const OLD_BRICK: [Layer; 3] = [
    sheet(Material::Drywall, DRYWALL),
    solid(Material::Brick, 0.1125),
    solid(Material::Brick, 0.1025),
];
const CURTAIN: [Layer; 1] = [frame(Material::Aluminium, 0.120, 1500, false)];
const GLASS: [Layer; 1] = [frame(Material::Aluminium, 0.050, 1200, false)];
const CORE: [Layer; 1] = [solid(Material::Concrete, 0.200)];

impl WallAssembly {
    /// Layers from the room (`sides[0]`) outwards. An exterior wall keeps its room on side 0.
    #[must_use]
    pub fn layers(self) -> &'static [Layer] {
        match self {
            Self::TimberExterior => &TIMBER_EXTERIOR,
            Self::TimberInterior => &TIMBER_INTERIOR,
            Self::MetalStud => &METAL_STUD,
            Self::MasonryExterior => &MASONRY,
            Self::OldBrick => &OLD_BRICK,
            Self::CurtainWall => &CURTAIN,
            Self::GlassPartition => &GLASS,
            Self::ConcreteCore => &CORE,
        }
    }

    #[must_use]
    pub fn thickness(self) -> f64 {
        self.layers().iter().map(|l| l.thickness).sum()
    }
}

/// The floor between two storeys, top to bottom under the finish.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloorAssembly {
    /// Boards or slab that people walk on.
    pub deck: Material,
    pub deck_thickness: f64,
    /// Joists or beams under the deck.
    pub joist: Material,
    pub joist_depth: f64,
    pub joist_width: f64,
    pub joist_spacing: f64,
    /// Ceiling below, `None` for bare structure.
    pub ceiling: Option<Material>,
    /// Finished ceiling below the finished floor above.
    pub depth: f64,
}

impl Construction {
    #[must_use]
    pub fn floor(self) -> FloorAssembly {
        match self {
            Self::TimberFrame => FloorAssembly {
                deck: Material::Osb,
                deck_thickness: 0.018,
                joist: Material::Timber,
                joist_depth: 0.241,
                joist_width: 0.038,
                joist_spacing: 0.406,
                ceiling: Some(Material::Drywall),
                depth: 0.29,
            },
            Self::SteelFrame => FloorAssembly {
                deck: Material::Concrete,
                deck_thickness: 0.13,
                joist: Material::Steel,
                joist_depth: 0.36,
                joist_width: 0.17,
                joist_spacing: 3.0,
                ceiling: Some(Material::CeilingTile),
                depth: 0.85,
            },
            Self::ConcreteFrame => FloorAssembly {
                deck: Material::Concrete,
                deck_thickness: 0.20,
                joist: Material::Concrete,
                joist_depth: 0.45,
                joist_width: 0.30,
                joist_spacing: 6.0,
                ceiling: Some(Material::Drywall),
                depth: 0.50,
            },
        }
    }
}

/// Roof sheets from the rafters up: deck, underlay, shingles.
pub const PITCHED_ROOF: [Layer; 3] = [
    sheet(Material::Osb, 0.012),
    sheet(Material::Underlay, 0.002),
    sheet(Material::Shingle, 0.006),
];
/// Rafters 38 x 184 mm at this spacing.
pub const RAFTER_SPACING: f64 = 0.610;
/// Flat roof above the slab or deck.
pub const FLAT_ROOF: [Layer; 2] =
    [sheet(Material::Insulation, 0.12), sheet(Material::Membrane, 0.004)];
