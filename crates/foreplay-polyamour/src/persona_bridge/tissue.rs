// SPDX-License-Identifier: MPL-2.0
//! Write localized, bone-driven tissue profiles into Persona GLB copies.

use std::borrow::Cow;

use foreplay_assets::parse_gltf_from_slice_checked;
use foreplay_persona::secondary_motion::{SECONDARY_MOTION_EXTRAS_KEY, SecondaryMotionProfile};
use gltf::{Gltf, binary::Glb, buffer::Source, image::Source as ImageSource};
use serde_json::Value;

use super::{SculptError, invalid, source_glb};

/// Read an attached profile and check that its bindings resolve in the source.
pub fn inspect_secondary_motion(
    bytes: &[u8],
) -> Result<Option<SecondaryMotionProfile>, SculptError> {
    let glb = source_glb(bytes)?;
    let gltf = parse_gltf_from_slice_checked(&glb.json).map_err(invalid)?;
    let profile = SecondaryMotionProfile::from_glb_extras(
        gltf.as_json().extras.as_ref().map(|extras| extras.get()),
    )
    .map_err(invalid)?;
    if let Some(profile) = &profile {
        validate_profile(&glb, &gltf, profile)?;
    }
    Ok(profile)
}

/// Replace the tissue profile in a copy, preserving the source's binary chunk.
pub fn attach_secondary_motion(
    bytes: &[u8],
    profile: &SecondaryMotionProfile,
) -> Result<Vec<u8>, SculptError> {
    let mut glb = source_glb(bytes)?;
    let gltf = parse_gltf_from_slice_checked(&glb.json).map_err(invalid)?;
    validate_profile(&glb, &gltf, profile)?;
    let mut document: Value = serde_json::from_slice(&glb.json).map_err(invalid)?;
    let document_map = document
        .as_object_mut()
        .ok_or_else(|| invalid("expected a glTF document object"))?;
    let extras = document_map
        .entry("extras")
        .or_insert_with(|| Value::Object(serde_json::Map::new()))
        .as_object_mut()
        .ok_or_else(|| {
            invalid("cannot preserve non-object root extras when attaching a profile")
        })?;
    let profile = serde_json::to_value(profile).map_err(invalid)?;
    if extras.get(SECONDARY_MOTION_EXTRAS_KEY) == Some(&profile) {
        return Ok(bytes.to_vec());
    }
    extras.insert(SECONDARY_MOTION_EXTRAS_KEY.into(), profile);
    glb.json = Cow::Owned(serde_json::to_vec(&document).map_err(invalid)?);
    let binary_bytes = glb.bin.as_ref().map_or(0, |bin| 8 + bin.len());
    if 20 + glb.json.len().next_multiple_of(4) + binary_bytes > u32::MAX as usize {
        return Err(invalid("profile attachment exceeds GLB length"));
    }
    glb.to_vec().map_err(invalid)
}

fn validate_profile(
    glb: &Glb<'_>,
    gltf: &Gltf,
    profile: &SecondaryMotionProfile,
) -> Result<(), SculptError> {
    let bin = glb
        .bin
        .as_deref()
        .ok_or_else(|| invalid("tissue profiles require an embedded GLB buffer"))?;
    if !glb.json.len().is_multiple_of(4) || !bin.len().is_multiple_of(4) {
        return Err(invalid("unaligned GLB chunks"));
    }
    if gltf.buffers().len() != 1
        || gltf
            .buffers()
            .any(|buffer| !matches!(buffer.source(), Source::Bin) || buffer.length() > bin.len())
        || gltf.images().any(|image| {
            matches!(image.source(), ImageSource::Uri { uri, .. } if !uri.starts_with("data:"))
        })
    {
        return Err(invalid("tissue profiles require a self-contained GLB"));
    }

    profile
        .validate_gltf_bindings(&gltf.document, Some(bin))
        .map_err(invalid)
}
