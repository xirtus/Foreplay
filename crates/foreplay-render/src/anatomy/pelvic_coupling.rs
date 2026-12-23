// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Opt-in coupling of the `foreplay-people` external pelvic layer
//! (`Person::pelvic`, the visible `PelvicAnatomy` mesh) to the solved
//! `with_pelvic_system` tet tissue of a [`GennyCharacter`].
//!
//! The workflow is:
//!
//! ```no_run
//! # use foreplay_anatomy::pelvic_system::{PelvicSex, with_pelvic_system};
//! # use foreplay_people::{Person, PersonRecipe};
//! # use foreplay_render::anatomy::{GennyCharacter, GennyConfig, PelvicSkinCoupling};
//! # fn f(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), Box<dyn std::error::Error>> {
//! let mut person = Person::new(&PersonRecipe::woman(3, 1.66, 60.0))?;
//! // opt-in: the person's anatomy now owns the pelvic tissue slice.
//! let (asset, _summary) = with_pelvic_system(&person.anatomy, PelvicSex::Female)?;
//! person.anatomy = asset.clone();
//! let mut genny =
//!     GennyCharacter::with_config(device, asset, &GennyConfig::pelvic())?;
//! genny.settle(device, queue, 1.0)?;
//! // once: embed the visible layer (rest positions, Genny rest space)
//! let layer_rest = person.pelvic.place(&person.rest_skin()).0;
//! let coupling = PelvicSkinCoupling::embed(&genny, &layer_rest, 0.05);
//! // per frame, after genny.step(...):
//! let cage = genny.read_cage(device, queue)?;
//! let visible = coupling.corrected_mesh(&genny, &cage, &person, &person.rest_skin());
//! // `visible.positions` now has the external pelvic layer following the
//! // solved tets; hand it to the normal mesh path/renderer.
//! # let _ = visible; Ok(()) }
//! ```
//!
//! Defaults are untouched: callers only get this path when they explicitly
//! use `with_pelvic_system`, `GennyConfig::pelvic()` and this type.

use super::character::{GennyCharacter, SkinEmbedding};
use foreplay_people::{Person, PersonMesh};

/// Binding of the visible external pelvic layer into the character's tissue
/// cage, plus the per-frame correction that makes the layer follow solved
/// tets. Clone is cheap enough for a once-per-character object.
#[derive(Clone, Debug)]
pub struct PelvicSkinCoupling {
    embedding: SkinEmbedding,
}

impl PelvicSkinCoupling {
    /// Embed `layer_rest` (the external `PelvicAnatomy` layer in Genny rest
    /// space, e.g. `person.pelvic.place(&person.rest_skin()).0`) into the
    /// character's anatomy cage. `fade_out_m` is the distance over which the
    /// correction fades to zero beyond the cage.
    pub fn embed(genny: &GennyCharacter, layer_rest: &[[f32; 3]], fade_out_m: f32) -> Self {
        Self {
            embedding: genny.embed_mesh(layer_rest, fade_out_m),
        }
    }

    /// The underlying closest-tet embedding (vertex indices + barycentric
    /// weights + fade strength) for diagnostics or external tooling.
    pub fn embedding(&self) -> &SkinEmbedding {
        &self.embedding
    }

    /// Per-vertex correction for the embedded layer, from the current solved
    /// cage positions. Add it to the skinned layer positions.
    pub fn correction(&self, genny: &GennyCharacter, cage: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let cage_correction = genny.cage_correction(cage);
        genny.correction_for(&cage_correction, &self.embedding)
    }

    /// The corrected visible layer given the current skinned layer positions
    /// (e.g. `person.pelvic.place(skin).0`).
    pub fn corrected_layer(
        &self,
        genny: &GennyCharacter,
        cage: &[[f32; 3]],
        layer_skinned: &[[f32; 3]],
    ) -> Vec<[f32; 3]> {
        let corr = self.correction(genny, cage);
        layer_skinned
            .iter()
            .zip(&corr)
            .map(|(p, c)| [p[0] + c[0], p[1] + c[1], p[2] + c[2]])
            .collect()
    }

    /// Build the normal `Person` render mesh for the current `skin` (same
    /// call the renderer would make: `person.mesh(skin)`), with its appended
    /// external pelvic layer moved by the solved tissue correction and its
    /// normals recomputed from the corrected triangle mesh.
    ///
    /// Requires that the person's external pelvic layer is visible
    /// (`person.real_genitalia`) and that this coupling was embedded from
    /// exactly that layer (`pelvic.vertex_count()` vertices).
    pub fn corrected_mesh(
        &self,
        genny: &GennyCharacter,
        cage: &[[f32; 3]],
        person: &Person,
        skin: &[[f32; 3]],
    ) -> PersonMesh {
        let mut mesh = person.mesh(skin);
        if !person.real_genitalia {
            return mesh;
        }
        let n = person.pelvic.vertex_count();
        let start = mesh.positions.len() - n;
        let corr = self.correction(genny, cage);
        debug_assert_eq!(corr.len(), n);
        for (p, c) in mesh.positions[start..].iter_mut().zip(&corr) {
            p[0] += c[0];
            p[1] += c[1];
            p[2] += c[2];
        }
        // Recompute the layer normals from the corrected triangles; left as
        // the rest-pose smooth normals they would no longer match the moved
        // surface.
        let tris = &person.pelvic.triangles;
        let mut acc = vec![[0.0f32; 3]; n];
        for t in tris {
            let (a, b, c) = (
                mesh.positions[start + t[0] as usize],
                mesh.positions[start + t[1] as usize],
                mesh.positions[start + t[2] as usize],
            );
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let f = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            for &vi in t {
                let s = &mut acc[vi as usize];
                s[0] += f[0];
                s[1] += f[1];
                s[2] += f[2];
            }
        }
        for (i, a) in acc.iter().enumerate() {
            let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            if l > 1e-20 {
                mesh.normals[start + i] = [a[0] / l, a[1] / l, a[2] / l];
            }
        }
        mesh
    }
}
