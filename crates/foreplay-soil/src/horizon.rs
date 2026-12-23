//! The layers of a temperate forest floor, top down, as soil science names them.
//!
//! A soil pit in a moist broadleaf or mixed wood shows, from the top (USDA / WRB horizon names):
//! - a living **moss** mat on stable, shaded, damp spots (feather mosses, 1 to 4 cm);
//! - **Oi**, the litter: whole fallen leaves, needles and twigs, tan to grey-brown, 1 to 5 cm;
//! - **Oe/Oa**, the humus: fragmented then amorphous organic matter, near black (10YR 2/1),
//!   2 to 8 cm;
//! - **A**, the mineral topsoil darkened by humus (10YR 3/2 moist, 10YR 4/3 dry), 10 to 25 cm;
//! - **B**, the subsoil, lighter and warmer where iron oxides coat the grains (10YR 5/6), down
//!   to the parent rock.
//!
//! Colours are the dry Munsell chips converted to sRGB and then to linear light; the wet look
//! (darker, a little glossy, never a coat) comes from `foreplay-wetness`. Densities are dry bulk
//! densities from forest-soil surveys; cohesion and repose are for the stuff once dug and turned.

/// One layer of the column, top down.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Horizon {
    Moss = 0,
    Litter = 1,
    Humus = 2,
    Topsoil = 3,
    Subsoil = 4,
}

/// Layers held in a column, top down.
pub const LAYERS: usize = 5;
pub const ALL: [Horizon; LAYERS] = [
    Horizon::Moss,
    Horizon::Litter,
    Horizon::Humus,
    Horizon::Topsoil,
    Horizon::Subsoil,
];

/// What one horizon is made of.
#[derive(Clone, Copy, Debug)]
pub struct Stuff {
    pub name: &'static str,
    /// Dry bulk density in place (kg/m^3).
    pub rho: f32,
    /// Dry colour, sRGB 0..255 (from its Munsell chip).
    pub srgb: [u8; 3],
    /// How much of its thickness a heavy step can crush (0..1).
    pub crush: f32,
    /// Share of a crush that springs back over the next minutes (moss is springy).
    pub spring: f32,
    /// Organic share of the dry mass (0..1); turned soil darkens with it.
    pub organic: f32,
    /// Fraction of a full step a damp clod of it keeps standing (0 = runs like dry sand).
    pub cohesion: f32,
}

impl Horizon {
    pub const fn index(self) -> usize {
        self as usize
    }
    pub const fn stuff(self) -> Stuff {
        match self {
            // Hypnum / Thuidium type mat: 20 to 40 kg/m^3 of shoots. Dry it is olive-yellow
            // (Munsell 5Y 5/4); wet it greens and darkens (wetness takes care of that).
            Horizon::Moss => Stuff {
                name: "moss",
                rho: 30.0,
                srgb: [120, 118, 58],
                crush: 0.55,
                spring: 0.80,
                organic: 1.0,
                cohesion: 0.9,
            },
            // Oi: loose fallen leaves, 40 to 90 kg/m^3; 7.5YR 5/4 on average, each leaf its
            // own tan, rust or grey (the shader varies it per leaf).
            Horizon::Litter => Stuff {
                name: "leaf litter",
                rho: 60.0,
                srgb: [137, 104, 76],
                crush: 0.60,
                spring: 0.30,
                organic: 0.95,
                cohesion: 0.2,
            },
            // Oe/Oa: 150 to 300 kg/m^3; 10YR 2/1 to 2/2, near black.
            Horizon::Humus => Stuff {
                name: "humus",
                rho: 220.0,
                srgb: [56, 46, 36],
                crush: 0.30,
                spring: 0.10,
                organic: 0.70,
                cohesion: 0.55,
            },
            // A: loam darkened by humus, 900 to 1200 kg/m^3; 10YR 4/3 dry.
            Horizon::Topsoil => Stuff {
                name: "topsoil",
                rho: 1050.0,
                srgb: [111, 89, 66],
                crush: 0.10,
                spring: 0.0,
                organic: 0.08,
                cohesion: 0.75,
            },
            // B: 1300 to 1500 kg/m^3; 10YR 5/6, yellowish brown from iron oxide coatings.
            Horizon::Subsoil => Stuff {
                name: "subsoil",
                rho: 1400.0,
                srgb: [158, 116, 72],
                crush: 0.04,
                spring: 0.0,
                organic: 0.01,
                cohesion: 0.85,
            },
        }
    }
    /// Dry colour in linear light.
    pub fn linear(self) -> [f32; 3] {
        let c = self.stuff().srgb;
        [to_linear(c[0]), to_linear(c[1]), to_linear(c[2])]
    }
}

/// sRGB byte to linear light.
pub fn to_linear(c: u8) -> f32 {
    let s = c as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        libm::powf((s + 0.055) / 1.055, 2.4)
    }
}

/// The wetness preset a surface of this horizon soaks and dries by. Moss holds far more water
/// than mineral soil; until `foreplay-wetness` grows its own moss preset, moss uses soil's with a
/// deeper pore store and a thicker held film (the numbers sent for that preset).
pub fn wetness(h: Horizon) -> foreplay_wetness::Material {
    let mut m = foreplay_wetness::Material::SOIL;
    match h {
        Horizon::Moss => {
            m.name = "moss";
            m.pore_m = 0.008;
            m.film_hold = 0.0025;
            m.soak_dry = 0.01;
            m.soak_damp = 0.002;
            m.drain = 2.0e-6;
            m.damp_tau = 14400.0;
            m.glaze = 0.97;
            m.dark_k = 10.0;
            m.dark_full = 0.80;
        }
        Horizon::Litter => {
            // loose leaves: water runs between them, little is held, dries fastest
            m.name = "leaf litter";
            m.pore_m = 0.003;
            m.film_hold = 0.0012;
            m.drain = 2.0e-5;
            m.damp_tau = 1200.0;
        }
        _ => {}
    }
    m
}
