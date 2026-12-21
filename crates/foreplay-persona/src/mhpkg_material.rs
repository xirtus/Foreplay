// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, you can obtain one at https://mozilla.org/MPL/2.0/.

//! Bridge measured reference-character baked skin channels to Persona's skin preview.

/// Compiled, linear RGBA8 skin preview texture and unsupported source channels.
#[derive(Debug, PartialEq, Eq)]
pub struct MhpkgSkinSrmfPreview {
    /// R: specular, G: roughness, B: cavity/AO, A: vascular flush mask.
    pub rgba: Vec<u8>,
    /// At least one source texel authored a nonzero metallic value.
    pub has_metallic: bool,
    /// At least one source texel authored a nonzero fuzz value.
    pub has_fuzz: bool,
}

/// Converts linear `SRMF Baked` texels into the Persona skin shader's layout.
///
/// The reference material contract uses R and G for specular and roughness,
/// B for metallic, and A for fuzz. Persona puts cavity and vascular flush
/// in the last two channels. Supply neutral cavity and zero flush in the
/// preview, and report authored metallic and fuzz to the caller. Keep the
/// original image for these channels to be available to future material layers.
///
/// Returns `None` for empty input or a partial texel.
pub fn compile_baked_skin_srmf_preview(source_rgba: &[u8]) -> Option<MhpkgSkinSrmfPreview> {
    if source_rgba.is_empty() || !source_rgba.len().is_multiple_of(4) {
        return None;
    }

    let mut rgba = Vec::with_capacity(source_rgba.len());
    let mut has_metallic = false;
    let mut has_fuzz = false;
    for pixel in source_rgba.chunks_exact(4) {
        has_metallic |= pixel[2] != 0;
        has_fuzz |= pixel[3] != 0;
        rgba.extend_from_slice(&[pixel[0], pixel[1], u8::MAX, 0]);
    }

    Some(MhpkgSkinSrmfPreview {
        rgba,
        has_metallic,
        has_fuzz,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_keeps_response_and_does_not_treat_metallic_as_ao_or_fuzz_as_flush() {
        let source = [71, 119, 0, 221, 150, 224, 240, 0];
        let preview = compile_baked_skin_srmf_preview(&source).unwrap();
        assert_eq!(preview.rgba, [71, 119, 255, 0, 150, 224, 255, 0]);
        assert!(preview.has_metallic);
        assert!(preview.has_fuzz);

        let clean = compile_baked_skin_srmf_preview(&[0, 0, 0, 0]).unwrap();
        assert!(!clean.has_fuzz && !clean.has_metallic);
    }

    #[test]
    fn preview_requires_complete_texels() {
        assert!(compile_baked_skin_srmf_preview(&[]).is_none());
        assert!(compile_baked_skin_srmf_preview(&[0; 7]).is_none());
    }
}
