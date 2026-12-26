// SPDX-License-Identifier: MPL-2.0
//! RockForge's volume cook.
//!
//! The older RockForge forms push the points of a ball in and out, so every rock keeps the
//! ball in it: one surface per direction, soft faces, no overhang. Here a rock is a volume with
//! a history. It is split out of its bed along joints, its proud corners and soft beds wear
//! back, blows take flakes off its edges, cracks run in from the surface. What is left is
//! meshed, thinned to levels of detail, and handed over with what a scene needs to seat it:
//! where it meets the ground and how high its top is.
//!
//! ```
//! use bevy_math::Vec3;
//! use foreplay_quarry::{Lithology, StoneSpec, quarry};
//! let mut spec = StoneSpec::new(Lithology::Granite, Vec3::new(0.5, 0.3, 0.4), 7);
//! spec.cells = 40;
//! let rock = quarry(&spec).unwrap();
//! assert!(rock.footprint.at(0.0, 0.0) < 0.0); // in the rock
//! assert!(rock.footprint.at(1.0, 0.0) > 0.0); // clear of it
//! ```

pub mod columns;
mod face;
pub mod grid;
pub mod kinds;
pub mod mesh;
pub mod noise;
mod seat;
mod stone;

use bevy_math::Vec3;
pub use seat::{GroundGrid, NO_ROCK, seat};
pub use stone::{Lithology, StoneSpec, Volume, cook};

/// The surface look, WGSL: `rock_look(...)` colours a point from its place and channels.
pub const ROCK_LOOK_WGSL: &str = include_str!("../shaders/rock_look.wgsl");

/// Position, normal, uv, aux: 36 bytes, the layout of `foreplay_tessera_scatter::ScatterVertex`
/// and `foreplay_soil::shapes::Vertex`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "render", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    /// `[bed, fresh]`: how hard the bed here is, 0..1, and how lately the skin was broken, 0..1.
    pub uv: [f32; 2],
    /// Open sky and air around the point: 1 on a proud face, 0 deep in a crack.
    pub aux: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lod {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

/// A finished rock. Its origin is on the ground, near the middle of its foot.
#[derive(Clone, Debug)]
pub struct Rock {
    pub lithology: Lithology,
    /// Finest first.
    pub lods: Vec<Lod>,
    /// Signed distance along the ground to the rock, metres: negative under it.
    pub footprint: GroundGrid,
    /// Height of the rock's top above the ground, [`NO_ROCK`] beside it.
    pub top: GroundGrid,
    /// Cubic metres, buried part included.
    pub volume: f32,
    /// Signed distance on wider cells, right in its sign everywhere and in its size near the skin.
    pub solid: grid::Grid,
    /// Largest distance of a vertex from the origin.
    pub reach: f32,
}

/// Cook a rock with its levels of detail and ground grids.
///
/// # Errors
/// When the spec is out of range.
pub fn quarry(spec: &StoneSpec) -> Result<Rock, String> {
    let v = cook(spec)?;
    let g = &v.grid;
    let l = spec.size.max_element();
    let fine = mesh::nets(g);
    let full = fine.i.len() / 3;
    let mut soups = mesh::coarser(&fine, &[full / 5], l * 0.004);
    soups.insert(0, fine);
    // From afar the pits and cracks are not seen, and their little tunnels would only be in
    // the way: the rest is thinned from a coarser cut of the same rock.
    let mut wide = g.third();
    wide.keep_largest();
    wide.close();
    // averaging shaves the corners: swell it back to the same volume
    let thin = mesh::nets(&wide);
    let swell = (soups[0].volume() - thin.volume()) / thin.area();
    for d in &mut wide.v {
        *d -= swell;
    }
    wide.close();
    let solid = wide.clone();
    let targets: Vec<usize> = std::iter::successors(Some(full / 25), |t| Some(t / 5))
        .take_while(|t| *t >= 90)
        .collect();
    soups.extend(mesh::coarser(&mesh::nets(&wide), &targets, l * 0.02));

    // Sheltered places, at three sizes: a crack, a hollow, the foot of a face.
    let near = Grid3 {
        g,
        v: g.solid(l * 0.018),
    };
    let mid = Grid3 {
        g,
        v: g.solid(l * 0.06),
    };
    let far = Grid3 {
        g,
        v: g.solid(l * 0.17),
    };
    let fresh = Grid3 { g, v: v.fresh };
    let hard = Grid3 { g, v: v.hard };
    let lods: Vec<Lod> = soups
        .iter()
        .map(|s| {
            let vertices =
                s.p.iter()
                    .zip(s.normals())
                    .map(|(p, n)| {
                        let shut = |f: &Grid3, k: f32| 1.0 - k * (f.at(*p) - 0.5).max(0.0) * 2.0;
                        let open = shut(&near, 0.9) * shut(&mid, 1.0) * shut(&far, 0.9);
                        Vertex {
                            pos: p.to_array(),
                            normal: n.to_array(),
                            uv: [hard.at(*p).clamp(0.0, 1.0), fresh.at(*p).clamp(0.0, 1.0)],
                            aux: open.clamp(0.0, 1.0),
                        }
                    })
                    .collect();
            Lod {
                vertices,
                indices: s.i.clone(),
            }
        })
        .collect();
    let (footprint, top) = seat::seat(g, l);
    Ok(Rock {
        lithology: spec.lithology,
        footprint,
        top,
        solid,
        volume: soups[0].volume(),
        reach: soups[0].p.iter().fold(0.0, |m, p| m.max(p.length())),
        lods,
    })
}

struct Grid3<'a> {
    g: &'a grid::Grid,
    v: Vec<f32>,
}
impl Grid3<'_> {
    fn at(&self, p: Vec3) -> f32 {
        self.g.sample_of(&self.v, p)
    }
}

#[cfg(test)]
mod tests;

/// A number that changes with the code that cooks a rock. A game that keeps a cooked result in a
/// file names the file after it, so that a newer cook replaces it by itself.
#[must_use]
pub fn cook_id() -> u64 {
    let code: &[&[u8]] = &[
        include_bytes!("columns.rs"),
        include_bytes!("face.rs"),
        include_bytes!("grid.rs"),
        include_bytes!("lib.rs"),
        include_bytes!("mesh.rs"),
        include_bytes!("noise.rs"),
        include_bytes!("seat.rs"),
        include_bytes!("stone.rs"),
    ];
    code.iter()
        .flat_map(|f| f.iter())
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
        })
}
