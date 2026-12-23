// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Bridge from Persona's original skin synthesis to the workspace-pinned
//! Matsynth `Material` writer (Matsynth 0.1.0, MPL-2.0).
//!
//! Matsynth is a general procedural material library. Its `Material` is a
//! square, tileable `n x n` albedo/height/roughness record and its own normal
//! and ambient-occlusion helpers. It has no skin model, pigment model,
//! subsurface thickness, or non-square chart. This adapter therefore:
//!
//! * refuses non-square charts and non-square physical extents instead of
//!   silently stretching them;
//! * copies the surface's signed height (metres) and perceptual roughness
//!   directly into Matsynth fields;
//! * derives a linear albedo from an explicit original albedo swatch, the
//!   surface's melanin/flush masks and its cavity mask;
//! * can call Matsynth's `Material::write` for its four square PNG outputs and
//!   writes the `PersonaSkinSurface` JSON manifest alongside them.
//!
//! The extra skin channels (`specular`, `microcavity`, `flush`, `melanin`,
//! `sebum`, `vellus`, `microsulci`) are intentionally not invented as Matsynth
//! fields: Matsynth's writer emits only diffuse, normal, roughness and
//! displacement. They stay available on the in-memory surface and in its
//! manifest metadata. No reference texture pixels or proprietary graphs are
//! read here.

use foreplay_matsynth::field::Field as MatsynthField;
use foreplay_matsynth::material::Material as MatsynthMaterial;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::skin_synthesis::{
    PersonaSkinSurface, PersonaSkinSurfaceSpec, PersonaSkinSynthesisError,
};

/// Original linear-light skin-colour swatch plus two mask-driven tint hooks.
///
/// The values are authoring choices for a procedural prototype, not measured
/// skin colours. They are deliberately separate from every captured look or
/// reference texture.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PersonaSkinAlbedoSwatch {
    /// Linear-light base colour before the two masks are blended.
    pub base_linear_rgb: [f32; 3],
    /// Linear tint that the melanin-style mask approaches.
    pub melanin_tint_linear_rgb: [f32; 3],
    /// Linear tint that the flush-style mask approaches.
    pub flush_tint_linear_rgb: [f32; 3],
    /// Maximum blend toward `melanin_tint_linear_rgb` at mask = 1.
    pub melanin_strength: f32,
    /// Maximum blend toward `flush_tint_linear_rgb` at mask = 1.
    pub flush_strength: f32,
}

impl Default for PersonaSkinAlbedoSwatch {
    fn default() -> Self {
        Self {
            base_linear_rgb: [0.52, 0.32, 0.24],
            melanin_tint_linear_rgb: [0.16, 0.075, 0.045],
            flush_tint_linear_rgb: [0.60, 0.20, 0.16],
            melanin_strength: 0.45,
            flush_strength: 0.18,
        }
    }
}

impl PersonaSkinAlbedoSwatch {
    /// Keeps the default tint hooks and replaces the linear base colour.
    #[must_use]
    pub fn from_linear_rgb(base_linear_rgb: [f32; 3]) -> Self {
        Self {
            base_linear_rgb,
            ..Self::default()
        }
    }

    fn validate(&self) -> Result<(), PersonaSkinMatsynthError> {
        for (name, channels) in [
            ("base_linear_rgb", self.base_linear_rgb),
            ("melanin_tint_linear_rgb", self.melanin_tint_linear_rgb),
            ("flush_tint_linear_rgb", self.flush_tint_linear_rgb),
        ] {
            if channels
                .iter()
                .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
            {
                return Err(PersonaSkinMatsynthError::InvalidSwatchChannel(name));
            }
        }
        for (name, value) in [
            ("melanin_strength", self.melanin_strength),
            ("flush_strength", self.flush_strength),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(PersonaSkinMatsynthError::InvalidSwatchStrength(name));
            }
        }
        Ok(())
    }
}

/// Errors raised only by the Matsynth adapter.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum PersonaSkinMatsynthError {
    #[error(transparent)]
    Synthesis(#[from] PersonaSkinSynthesisError),
    #[error(
        "Matsynth Material is square n x n with one size_m scalar; got {width} x {height} texels at {size_m:?} m"
    )]
    NonSquareSurface {
        width: u32,
        height: u32,
        size_m: [f32; 2],
    },
    #[error("invalid skin albedo swatch channel `{0}` (need finite linear RGB in 0..=1)")]
    InvalidSwatchChannel(&'static str),
    #[error("invalid skin albedo swatch strength `{0}` (need finite value in 0..=1)")]
    InvalidSwatchStrength(&'static str),
    #[error("Matsynth Material writer failed: {0}")]
    MatsynthWriter(String),
    #[error("skin surface manifest writer failed after Matsynth output: {0}")]
    ManifestWriter(String),
}

impl PersonaSkinSurface {
    /// Converts one square, square-physical-extent skin chart into an owned
    /// Matsynth [`Material`](MatsynthMaterial).
    ///
    /// `height` and `rough` are copied byte-for-byte as f32 values. `albedo`
    /// is generated from `swatch` and this surface's melanin, flush and
    /// microcavity channels. Matsynth computes its own normals with the same
    /// +Y-up convention and should agree with `normal_xyz` to rounding error.
    pub fn to_matsynth_material(
        &self,
        swatch: &PersonaSkinAlbedoSwatch,
    ) -> Result<MatsynthMaterial, PersonaSkinMatsynthError> {
        swatch.validate()?;
        let width = self.spec.width;
        let height = self.spec.height;
        let size_delta = (self.spec.size_m[0] - self.spec.size_m[1]).abs();
        let size_reference = self.spec.size_m[0].abs().max(self.spec.size_m[1].abs());
        if width != height || size_delta > size_reference * 1.0e-6 {
            return Err(PersonaSkinMatsynthError::NonSquareSurface {
                width,
                height,
                size_m: self.spec.size_m,
            });
        }
        let n = width as usize;
        Ok(MatsynthMaterial {
            n,
            size_m: self.spec.size_m[0],
            albedo: self.albedo_with_swatch(swatch)?,
            height: MatsynthField {
                n,
                d: self.channels.height_m.clone(),
            },
            rough: MatsynthField {
                n,
                d: self.channels.roughness.clone(),
            },
        })
    }

    /// Derives linear-light albedo from the original swatch and animated masks.
    ///
    /// The formula is intentionally small and authored here: base → melanin
    /// tint → flush tint → a shallow cavity shade. It is a swatch hook, not a
    /// claim of measured spectral pigment or subsurface transport.
    pub fn albedo_with_swatch(
        &self,
        swatch: &PersonaSkinAlbedoSwatch,
    ) -> Result<Vec<[f32; 3]>, PersonaSkinMatsynthError> {
        swatch.validate()?;
        let mut albedo = Vec::with_capacity(self.pixel_count());
        for index in 0..self.pixel_count() {
            let melanin = self.channels.melanin[index].clamp(0.0, 1.0);
            let flush = self.channels.flush[index].clamp(0.0, 1.0);
            let cavity = self.channels.microcavity[index].clamp(0.0, 1.0);
            let melanin_weight = swatch.melanin_strength * melanin;
            let flush_weight = swatch.flush_strength * flush;
            let cavity_shade = 1.0 - 0.14 * cavity;
            let mut color = [0.0_f32; 3];
            for component in 0..3 {
                let base = swatch.base_linear_rgb[component];
                let with_melanin = base * (1.0 - melanin_weight)
                    + swatch.melanin_tint_linear_rgb[component] * melanin_weight;
                let with_flush = with_melanin * (1.0 - flush_weight)
                    + swatch.flush_tint_linear_rgb[component] * flush_weight;
                color[component] = (with_flush * cavity_shade).clamp(0.0, 1.0);
            }
            albedo.push(color);
        }
        Ok(albedo)
    }

    /// Calls Matsynth's `Material::write` for its `diff`, `nor_gl`, `rough`
    /// and `disp` PNGs, then writes the Persona manifest alongside as
    /// `<stem>_persona_skin_surface.json`.
    ///
    /// This is the only file-writer path in the adapter. It is square/tileable
    /// by construction and produces no extra channel PNGs for the masks that
    /// Matsynth's generic writer does not know about.
    pub fn write_matsynth_bundle(
        &self,
        swatch: &PersonaSkinAlbedoSwatch,
        directory: &std::path::Path,
        stem: &str,
    ) -> Result<(), PersonaSkinMatsynthError> {
        let material = self.to_matsynth_material(swatch)?;
        material
            .write(directory, stem)
            .map_err(|error| PersonaSkinMatsynthError::MatsynthWriter(error.to_string()))?;
        let manifest_path = directory.join(format!("{stem}_persona_skin_surface.json"));
        self.write_manifest(&manifest_path)
            .map_err(|error| PersonaSkinMatsynthError::ManifestWriter(error.to_string()))?;
        Ok(())
    }
}

/// Owned convenience path: synthesize a square skin surface with the original
/// generator, then return its Matsynth `Material` (ready for `Material::write`).
pub fn synthesize_persona_skin_matsynth(
    spec: &PersonaSkinSurfaceSpec,
    swatch: &PersonaSkinAlbedoSwatch,
) -> Result<MatsynthMaterial, PersonaSkinMatsynthError> {
    spec.synthesize()?.to_matsynth_material(swatch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skin_synthesis::PersonaSkinRegion;

    fn square_spec() -> PersonaSkinSurfaceSpec {
        PersonaSkinSurfaceSpec::new(
            32,
            32,
            [0.006, 0.006],
            PersonaSkinRegion::Cheek,
            0x5A17_5EED,
        )
    }

    #[test]
    fn mats_synth_material_preserves_surface_fields_and_normals() {
        let spec = square_spec();
        let surface = spec.synthesize().unwrap();
        let swatch = PersonaSkinAlbedoSwatch::default();
        let material = surface.to_matsynth_material(&swatch).unwrap();
        assert_eq!(material.n, 32);
        assert_eq!(material.size_m, 0.006);
        assert_eq!(material.height.d, surface.channels.height_m);
        assert_eq!(material.rough.d, surface.channels.roughness);
        assert_eq!(material.albedo.len(), surface.pixel_count());
        assert!(
            material
                .albedo
                .iter()
                .flatten()
                .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
        );
        assert!(
            material
                .albedo
                .iter()
                .any(|color| color != &material.albedo[0])
        );
        let mats_normals = material.normals();
        let mut max_difference = 0.0_f32;
        for (got, want) in mats_normals.iter().zip(&surface.channels.normal_xyz) {
            for component in 0..3 {
                max_difference = max_difference.max((got[component] - want[component]).abs());
            }
        }
        assert!(max_difference < 2.0e-5, "normal diff {max_difference}");
    }

    #[test]
    fn mats_synth_rejects_non_square_material_charts() {
        let spec = PersonaSkinSurfaceSpec::new(
            64,
            48,
            [0.012, 0.009],
            PersonaSkinRegion::Cheek,
            0x5A17_5EED,
        );
        let surface = spec.synthesize().unwrap();
        assert!(matches!(
            surface.to_matsynth_material(&PersonaSkinAlbedoSwatch::default()),
            Err(PersonaSkinMatsynthError::NonSquareSurface { .. })
        ));
        let mut rectangular_size = square_spec();
        rectangular_size.size_m = [0.006, 0.008];
        let surface = rectangular_size.synthesize().unwrap();
        assert!(matches!(
            surface.to_matsynth_material(&PersonaSkinAlbedoSwatch::default()),
            Err(PersonaSkinMatsynthError::NonSquareSurface { .. })
        ));
    }

    #[test]
    fn mats_synth_convenience_path_returns_a_material() {
        let material =
            synthesize_persona_skin_matsynth(&square_spec(), &PersonaSkinAlbedoSwatch::default())
                .unwrap();
        assert_eq!(material.n, 32);
        assert_eq!(material.albedo.len(), 32 * 32);
    }

    #[test]
    fn mats_synth_writer_bundle_writes_pngs_and_manifest() {
        let surface = square_spec().synthesize().unwrap();
        let directory = std::env::temp_dir().join(format!(
            "foreplay-persona-matsynth-skin-{}-{}",
            std::process::id(),
            surface.spec.seed
        ));
        let _ = std::fs::remove_dir_all(&directory);
        surface
            .write_matsynth_bundle(&PersonaSkinAlbedoSwatch::default(), &directory, "skin_test")
            .unwrap();
        for name in [
            "skin_test_diff_32.png",
            "skin_test_nor_gl_32.png",
            "skin_test_rough_32.png",
            "skin_test_disp_32.png",
            "skin_test_persona_skin_surface.json",
        ] {
            let path = directory.join(name);
            let bytes = std::fs::read(&path).unwrap_or_else(|error| {
                panic!("{name} was not written: {error}");
            });
            assert!(!bytes.is_empty());
            if name.ends_with(".png") {
                assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
            }
        }
        let manifest: crate::skin_synthesis::PersonaSkinSurfaceManifest = serde_json::from_str(
            &std::fs::read_to_string(directory.join("skin_test_persona_skin_surface.json"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(manifest.width, 32);
        assert_eq!(manifest.height, 32);
        let _ = std::fs::remove_dir_all(&directory);
    }
}
