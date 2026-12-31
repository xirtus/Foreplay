//! Checked binary `.glb` and JSON `.gltf` slice parsers (`MPL-2.0`).
//!
//! Mirrors `foreplay_assets::glb::{validate_glb_framing, validate_gltf_document_links,
//! parse_gltf_from_slice_checked}` locally because `foreplay-assets` depends on
//! `foreplay-persona` (so `foreplay-persona` cannot depend on `foreplay-assets`).

/// Validates binary `.glb` container framing before passing bytes to `gltf-1.4.1`.
///
/// Returns the validated `total_len` from the 12-byte GLB header so callers slice
/// `&bytes[..total_len]` without exposing `gltf-1.4.1/src/binary.rs` to arithmetic
/// underflow (`total_len < 12`), overflowing chunk lengths, or unvalidated trailing bytes.
fn validate_glb_framing(bytes: &[u8]) -> Result<usize, String> {
    if bytes.len() < 12 {
        return Err(format!(
            "GLB input truncated: {} bytes (minimum 12-byte header required)",
            bytes.len()
        ));
    }
    if &bytes[..4] != b"glTF" {
        return Err("missing `glTF` magic header".to_owned());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(format!("unsupported GLB version {version} (expected 2)"));
    }
    let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if total_len < 12 {
        return Err(format!("invalid GLB total_len {total_len} (< 12-byte header)"));
    }
    if total_len > bytes.len() {
        return Err(format!(
            "GLB total_len {total_len} exceeds input size {}",
            bytes.len()
        ));
    }
    if !total_len.is_multiple_of(4) {
        return Err(format!("GLB total_len {total_len} is not 4-byte aligned"));
    }

    let mut offset = 12usize;
    let mut chunk_index = 0usize;
    while offset < total_len {
        let header_end = offset
            .checked_add(8)
            .ok_or_else(|| "GLB chunk header offset overflow".to_owned())?;
        if header_end > total_len {
            return Err(format!(
                "truncated GLB chunk {chunk_index} header at offset {offset} (total_len {total_len})"
            ));
        }
        let chunk_len = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        if !chunk_len.is_multiple_of(4) {
            return Err(format!(
                "GLB chunk {chunk_index} length {chunk_len} is not 4-byte aligned"
            ));
        }
        let chunk_type = &bytes[offset + 4..header_end];
        if chunk_index == 0 && chunk_type != b"JSON" {
            return Err("first GLB chunk must have type `JSON`".to_owned());
        }
        if chunk_index == 1 && chunk_type != b"BIN\0" {
            return Err("second GLB chunk must have type `BIN\\0`".to_owned());
        }
        let chunk_end = header_end.checked_add(chunk_len).ok_or_else(|| {
            format!("GLB chunk {chunk_index} length {chunk_len} overflows offset")
        })?;
        if chunk_end > total_len {
            return Err(format!(
                "GLB chunk {chunk_index} end {chunk_end} exceeds total_len {total_len}"
            ));
        }
        offset = chunk_end;
        chunk_index += 1;
    }

    if chunk_index == 0 {
        return Err(
            "GLB container contains no chunks (missing mandatory JSON chunk)".to_owned(),
        );
    }

    Ok(total_len)
}

/// Validates indices that `gltf-json-1.4.1`'s `Validate` either unwraps/indexes unchecked
/// (`mesh.rs:151` `root.accessors[pos_accessor_index]`) or omits (`animation.rs:160`
/// `Animation.channels[i].target.node` and `target.path`).
fn validate_gltf_document_links(doc: &gltf::Document) -> Result<(), String> {
    let root = doc.as_json();
    let accessor_count = root.accessors.len();
    for (mesh_idx, mesh) in root.meshes.iter().enumerate() {
        for (prim_idx, prim) in mesh.primitives.iter().enumerate() {
            if let Some(pos_idx) = prim
                .attributes
                .get(&gltf::json::validation::Checked::Valid(
                    gltf::Semantic::Positions,
                ))
                && pos_idx.value() >= accessor_count
            {
                return Err(format!(
                    "meshes[{mesh_idx}].primitives[{prim_idx}].attributes.POSITION accessor {} out of bounds (accessors={accessor_count})",
                    pos_idx.value()
                ));
            }
        }
    }
    let node_count = root.nodes.len();
    for (anim_idx, anim) in root.animations.iter().enumerate() {
        for (ch_idx, channel) in anim.channels.iter().enumerate() {
            if channel.target.node.value() >= node_count {
                return Err(format!(
                    "animation[{anim_idx}].channels[{ch_idx}].target.node {} out of bounds (nodes={node_count})",
                    channel.target.node.value()
                ));
            }
            if !matches!(
                channel.target.path,
                gltf::json::validation::Checked::Valid(_)
            ) {
                return Err(format!(
                    "animation[{anim_idx}].channels[{ch_idx}].target.path is invalid"
                ));
            }
        }
    }
    Ok(())
}

/// Parses a binary `.glb` or JSON `.gltf` slice after enforcing GLB framing,
/// link bounds, and glTF schema validation.
pub(crate) fn parse_gltf_from_slice_checked(bytes: &[u8]) -> Result<gltf::Gltf, String> {
    let gltf = if bytes.starts_with(b"glTF") {
        let total_len = validate_glb_framing(bytes)?;
        gltf::Gltf::from_slice_without_validation(&bytes[..total_len])
            .map_err(|e| e.to_string())?
    } else {
        gltf::Gltf::from_slice_without_validation(bytes).map_err(|e| e.to_string())?
    };
    validate_gltf_document_links(&gltf.document)?;
    use gltf::json::validation::Validate;
    let root = gltf.document.as_json();
    let mut errors = Vec::new();
    root.validate(root, gltf::json::Path::new, &mut |path, error| {
        errors.push((path(), error));
    });
    if !errors.is_empty() {
        return Err(gltf::Error::Validation(errors).to_string());
    }
    Ok(gltf)
}

#[cfg(test)]
mod tests {
    use super::parse_gltf_from_slice_checked;
    use crate::garment_fit_glb::read_glb_linear_skinning;
    use crate::secondary_motion::SecondaryMotionProfile;

    fn minimal_glb(json: &[u8]) -> Vec<u8> {
        let padded_len = (json.len() + 3) & !3;
        let total_len = 12 + 8 + padded_len;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(padded_len as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(json);
        out.resize(total_len, b' ');
        out
    }

    #[test]
    fn hostile_truncated_glb_and_oob_links_never_panic() {
        let valid = minimal_glb(br#"{"asset":{"version":"2.0"}}"#);

        // total_len = 8 < 12 triggers subtraction underflow in raw gltf-1.4.1 debug builds.
        let mut underflow = valid.clone();
        underflow[8..12].copy_from_slice(&8u32.to_le_bytes());
        assert!(parse_gltf_from_slice_checked(&underflow).is_err());
        assert!(read_glb_linear_skinning(&underflow, "mesh", "clip", &[0.0]).is_err());
        let profile = SecondaryMotionProfile {
            version: 1,
            regions: Vec::new(),
        };
        assert!(profile.validate_glb_json_bindings(&underflow).is_err());

        for prefix_len in 0..=19 {
            assert!(parse_gltf_from_slice_checked(&valid[..prefix_len]).is_err());
        }
        for total_len in [0u32, 4, 8, 11, 13, valid.len() as u32 + 4, u32::MAX] {
            let mut buf = valid.clone();
            buf[8..12].copy_from_slice(&total_len.to_le_bytes());
            assert!(parse_gltf_from_slice_checked(&buf).is_err());
        }
        for chunk_len in [1u32, 5, 999_999, u32::MAX - 3, u32::MAX] {
            let mut buf = valid.clone();
            buf[12..16].copy_from_slice(&chunk_len.to_le_bytes());
            assert!(parse_gltf_from_slice_checked(&buf).is_err());
        }
        let mut bad_chunk_type = valid.clone();
        bad_chunk_type[16..20].copy_from_slice(b"BIN\0");
        assert!(parse_gltf_from_slice_checked(&bad_chunk_type).is_err());

        let oob_pos = br#"{"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":99}}]}]}"#;
        assert!(parse_gltf_from_slice_checked(oob_pos).is_err());
        assert!(profile.validate_glb_json_bindings(oob_pos).is_err());

        let oob_anim = br#"{"asset":{"version":"2.0"},"nodes":[{}],"animations":[{"samplers":[{"input":0,"output":0}],"channels":[{"sampler":0,"target":{"node":42,"path":"rotation"}}]}],"accessors":[]}"#;
        assert!(parse_gltf_from_slice_checked(oob_anim).is_err());

        let bad_anim_path = br#"{"asset":{"version":"2.0"},"nodes":[{}],"animations":[{"samplers":[{"input":0,"output":0}],"channels":[{"sampler":0,"target":{"node":0,"path":"bogus"}}]}],"accessors":[]}"#;
        assert!(parse_gltf_from_slice_checked(bad_anim_path).is_err());

        let mut with_trailing = valid.clone();
        with_trailing.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        assert!(parse_gltf_from_slice_checked(&with_trailing).is_ok());
        assert!(parse_gltf_from_slice_checked(br#"{"asset":{"version":"2.0"}}"#).is_ok());
    }
}
