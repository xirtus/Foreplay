//! Matsynth: materials grown from math.
//!
//! Like a physically modelled synth fakes an instrument by simulating the string and body
//! instead of playing back recordings, Matsynth fakes photo scans by simulating how a surface
//! formed (bark splitting as the trunk widens, leaves falling and rotting, rock jointing and
//! weathering) and baking the result into the layers a scan ships: albedo, normal, roughness,
//! height. A material is a seed plus a few dozen numbers instead of megabytes of images, and it
//! bakes at any resolution. `ab` judges each one against a reference scan, PMS-style.
pub mod bark;
pub mod field;
pub mod ground;
pub mod material;
pub mod noise;
pub mod rng;
pub mod rock;
pub mod ab;
pub mod calib;

/// A material Matsynth can grow, and the scan it is judged against.
#[derive(Debug, Clone, Copy)]
pub struct Entry {
    /// Short name.
    pub name: &'static str,
    /// Poly Haven scan it replaces (file stem).
    pub scan: &'static str,
    /// Rotate the scan so its grain runs along y before judging (bark scans are shot tilted).
    pub align_grain: bool,
}

/// Every material, in Flora's texture-array order.
pub const MATERIALS: &[Entry] = &[
    Entry { name: "forest_floor", scan: "forrest_ground_01", align_grain: false },
    Entry { name: "bark", scan: "bark_willow", align_grain: true },
    Entry { name: "rock_face", scan: "rock_face_04", align_grain: false },
    Entry { name: "mud_leaves", scan: "brown_mud_leaves_01", align_grain: false },
];

/// Grow a material by name at `n x n` (uncalibrated).
pub fn grow_raw(name: &str, n: usize, seed: u64) -> Option<material::Material> {
    Some(match name {
        "bark" => bark::grow(&bark::BarkParams { seed, ..Default::default() }, n),
        "forest_floor" => ground::grow(&ground::forest_floor(seed), n),
        "mud_leaves" => ground::grow(&ground::mud_leaves(seed), n),
        "rock_face" => rock::grow(&rock::rock_face(seed), n),
        _ => return None,
    })
}

/// Fitted calibration shipped with the crate, if any.
pub fn shipped_calib(name: &str) -> Option<calib::Calib> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fits").join(format!("{name}.calib"));
    calib::Calib::from_text(&std::fs::read_to_string(p).ok()?)
}

/// Grow a material and apply its fitted calibration.
pub fn grow(name: &str, n: usize, seed: u64) -> Option<material::Material> {
    let mut m = grow_raw(name, n, seed)?;
    if let Some(c) = shipped_calib(name) {
        c.apply(&mut m);
    }
    Some(m)
}
