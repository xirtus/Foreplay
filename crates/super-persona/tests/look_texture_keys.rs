// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! G4-3 final logical texture-key resolution tests.

use std::path::PathBuf;

use foreplay_persona::mhpkg::MhpkgInspection;
use foreplay_persona::mhpkg_look::MhpkgLookSpec;
use foreplay_persona::mhpkg_plan::MhpkgCharacterPlan;
use super_persona::{
    BODY_LOGICAL_TEXTURE_KEYS, FACE_LOGICAL_TEXTURE_KEYS, LookFinalTextureSource, LookTextureSide,
    LookVtParameter, resolve_look_texture_keys,
};

#[test]
fn logical_texture_key_catalog_is_exactly_nine_face_and_eleven_body_keys() {
    assert_eq!(
        FACE_LOGICAL_TEXTURE_KEYS,
        [
            "Basecolor",
            "Basecolor_Animated_CM1",
            "Basecolor_Animated_CM2",
            "Basecolor_Animated_CM3",
            "Cavity",
            "Normal",
            "Normal_Animated_WM1",
            "Normal_Animated_WM2",
            "Normal_Animated_WM3",
        ]
    );
    assert_eq!(
        BODY_LOGICAL_TEXTURE_KEYS,
        [
            "Body_Basecolor",
            "Body_Cavity",
            "Body_Normal",
            "Body_Underwear_Basecolor",
            "Body_Underwear_Mask",
            "Body_Underwear_Normal",
            "Chest_Basecolor",
            "Chest_Cavity",
            "Chest_Normal",
            "Chest_Underwear_Basecolor",
            "Chest_Underwear_Normal",
        ]
    );
    let mut all: Vec<&str> = FACE_LOGICAL_TEXTURE_KEYS.to_vec();
    all.extend(BODY_LOGICAL_TEXTURE_KEYS);
    all.sort_unstable();
    let total = all.len();
    all.dedup();
    assert_eq!(total, 20);
    assert_eq!(all.len(), 20, "logical keys must be unique");
}

fn fixture_paths() -> (PathBuf, PathBuf) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    (
        root.join("port_mounts/persona-mc-tina-inspection.json"),
        root.join("port_mounts/persona-mc-tina-look.json"),
    )
}

fn load_fixture() -> Option<(MhpkgLookSpec, MhpkgCharacterPlan)> {
    let (inspection_path, look_path) = fixture_paths();
    let inspection_text = std::fs::read_to_string(inspection_path).ok()?;
    let look_text = std::fs::read_to_string(look_path).ok()?;
    let inspection: MhpkgInspection = serde_json::from_str(&inspection_text).ok()?;
    let look = MhpkgLookSpec::from_json_str(&look_text).ok()?;
    let plan = MhpkgCharacterPlan::from_inspection(&inspection);
    Some((look, plan))
}

#[test]
fn real_mc_tina_look_emits_exact_final_keys_overrides_and_unsupported_vt() {
    let Some((look, plan)) = load_fixture() else {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping G4-3 look fixture test: local port_mounts fixtures are absent"));
        return;
    };
    assert!(look.has_high_resolution_textures);

    let resolution = resolve_look_texture_keys(&look, &plan);
    assert!(resolution.overrides_enabled);
    let face_keys: Vec<&str> = resolution.face_keys().collect();
    let body_keys: Vec<&str> = resolution.body_keys().collect();
    assert_eq!(face_keys, FACE_LOGICAL_TEXTURE_KEYS);
    assert_eq!(body_keys, BODY_LOGICAL_TEXTURE_KEYS);
    assert_eq!(resolution.face.len(), 9);
    assert_eq!(resolution.body.len(), 11);
    // The emitted lists are exactly the fixture's stored high-res key sets.
    let fixture_face_keys: Vec<&str> = look
        .synthesized_face_textures_info
        .keys()
        .map(String::as_str)
        .collect();
    let fixture_body_keys: Vec<&str> = look
        .high_res_body_textures_info
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(face_keys, fixture_face_keys);
    assert_eq!(body_keys, fixture_body_keys);

    // Exact runtime MID parameter names from the documented reflection table.
    let expected_face = [
        ("Basecolor", "Basecolor"),
        ("Basecolor_Animated_CM1", "Basecolor Animated Delta cm1"),
        ("Basecolor_Animated_CM2", "Basecolor Animated Delta cm2"),
        ("Basecolor_Animated_CM3", "Basecolor Animated Delta cm3"),
        ("Cavity", "Cavity"),
        ("Normal", "Normal"),
        ("Normal_Animated_WM1", "Normal Animated Delta wm1"),
        ("Normal_Animated_WM2", "Normal Animated Delta wm2"),
        ("Normal_Animated_WM3", "Normal Animated Delta wm3"),
    ];
    let expected_body = [
        ("Body_Basecolor", "Basecolor"),
        ("Body_Cavity", "Cavity"),
        ("Body_Normal", "Normal"),
        ("Body_Underwear_Basecolor", "Underwear_Body_BaseColor"),
        ("Body_Underwear_Mask", "Underwear_Mask"),
        ("Body_Underwear_Normal", "Underwear_Body_Normal"),
        ("Chest_Basecolor", "Color_CHEST"),
        ("Chest_Cavity", "Cavity_Chest"),
        ("Chest_Normal", "Normal_CHEST"),
        ("Chest_Underwear_Basecolor", "Underwear_Chest_BaseColor"),
        ("Chest_Underwear_Normal", "Underwear_Chest_Normal"),
    ];
    for (entry, (key, runtime)) in resolution.face.iter().zip(expected_face) {
        assert_eq!(entry.side, LookTextureSide::Face);
        assert_eq!(entry.logical_key, key);
        assert_eq!(entry.runtime_parameter, runtime);
    }
    for (entry, (key, runtime)) in resolution.body.iter().zip(expected_body) {
        assert_eq!(entry.side, LookTextureSide::Body);
        assert_eq!(entry.logical_key, key);
        assert_eq!(entry.runtime_parameter, runtime);
    }

    // Enabled explicit overrides are final for these five keys. The real
    // fixture has 2 face + 3 body overrides; the rest are stored high-res.
    let expected_overrides = [
        (
            LookTextureSide::Face,
            "Basecolor",
            "/Game/Tina/Tex/head/Head.Head",
        ),
        (LookTextureSide::Face, "Normal", "/Game/Tina/Tex/head/2.2"),
        (
            LookTextureSide::Body,
            "Body_Basecolor",
            "/Game/Tina/Tex/Body/Body.Body",
        ),
        (
            LookTextureSide::Body,
            "Chest_Normal",
            "/Game/Tina/Tex/Body/2.2",
        ),
        (
            LookTextureSide::Body,
            "Body_Underwear_Mask",
            "/Engine/EngineResources/Black.Black",
        ),
    ];
    for (side, key, path) in expected_overrides {
        let entry = resolution.entry(side, key).expect("key must exist");
        assert_eq!(
            entry.source,
            LookFinalTextureSource::ExplicitOverride {
                path: path.to_string()
            },
            "{key} must resolve to the explicit override as final"
        );
    }
    let face_overrides = resolution
        .face
        .iter()
        .filter(|entry| {
            matches!(
                entry.source,
                LookFinalTextureSource::ExplicitOverride { .. }
            )
        })
        .count();
    let body_overrides = resolution
        .body
        .iter()
        .filter(|entry| {
            matches!(
                entry.source,
                LookFinalTextureSource::ExplicitOverride { .. }
            )
        })
        .count();
    assert_eq!((face_overrides, body_overrides), (2, 3));
    for entry in resolution.face.iter().chain(&resolution.body) {
        if expected_overrides
            .iter()
            .any(|(side, key, _)| *side == entry.side && *key == entry.logical_key)
        {
            continue;
        }
        assert!(
            matches!(entry.source, LookFinalTextureSource::HighResolution { .. }),
            "{} {} should use its stored high-res payload",
            entry.side.as_str(),
            entry.logical_key
        );
    }

    // The real fixture's external Black override is reported unresolved by the
    // existing plan check; it stays the final override, not a placeholder.
    assert!(
        resolution
            .warnings
            .iter()
            .any(|warning| warning.contains("body.Body_Underwear_Mask"))
    );
    assert!(
        resolution
            .warnings
            .iter()
            .any(|warning| warning.contains("/Engine/EngineResources/Black.Black"))
    );

    // Cavity_Chest VT is the single known unsupported runtime parameter; the
    // supported runtime parameter Cavity_Chest is still emitted, and the VT
    // variant is marked Unsupported rather than guessed.
    assert_eq!(resolution.unsupported_parameters.len(), 1);
    let unsupported = &resolution.unsupported_parameters[0];
    assert_eq!(unsupported.side, LookTextureSide::Body);
    assert_eq!(unsupported.logical_key, "Chest_Cavity");
    assert_eq!(unsupported.parameter, "Cavity_Chest VT");
    assert!(unsupported.reason.contains("no Cavity_Chest VT"));
    let chest = resolution
        .entry(LookTextureSide::Body, "Chest_Cavity")
        .unwrap();
    assert_eq!(chest.runtime_parameter, "Cavity_Chest");
    assert_eq!(
        chest.vt_parameter,
        LookVtParameter::Unsupported("Cavity_Chest VT".to_string())
    );
    let unsupported_count = resolution
        .face
        .iter()
        .chain(&resolution.body)
        .filter(|entry| matches!(entry.vt_parameter, LookVtParameter::Unsupported(_)))
        .count();
    assert_eq!(unsupported_count, 1);
    assert_eq!(
        resolution
            .entry(LookTextureSide::Body, "Body_Basecolor")
            .unwrap()
            .vt_parameter,
        LookVtParameter::Supported("Basecolor VT".to_string())
    );
    assert_eq!(
        resolution
            .entry(LookTextureSide::Face, "Basecolor_Animated_CM1")
            .unwrap()
            .vt_parameter,
        LookVtParameter::Absent
    );
}

#[test]
fn disabled_overrides_and_missing_high_res_slots_are_explicit_not_placeholders() {
    let Some((look, plan)) = load_fixture() else {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping G4-3 look fixture test: local port_mounts fixtures are absent"));
        return;
    };

    // With texture overrides disabled, every slot falls back to its stored
    // high-resolution payload (the fixture has all 9 + 11 infos).
    let mut disabled = look.clone();
    disabled
        .skin_settings
        .texture_material_overrides
        .enable_texture_overrides = false;
    let disabled_resolution = resolve_look_texture_keys(&disabled, &plan);
    assert!(!disabled_resolution.overrides_enabled);
    assert!(
        disabled_resolution
            .face
            .iter()
            .chain(&disabled_resolution.body)
            .all(|entry| matches!(entry.source, LookFinalTextureSource::HighResolution { .. }))
    );
    assert!(disabled_resolution.warnings.is_empty());

    // A slot with no override and no stored high-res payload becomes an
    // explicit unresolved state with a warning and no placeholder path.
    let mut missing = look.clone();
    missing.synthesized_face_textures_info.remove("Cavity");
    missing.synthesized_face_textures_info.remove("Basecolor");
    missing
        .high_res_body_textures_info
        .remove("Body_Underwear_Normal");
    let missing_resolution = resolve_look_texture_keys(&missing, &plan);
    assert_eq!(
        missing_resolution
            .entry(LookTextureSide::Face, "Cavity")
            .unwrap()
            .source,
        LookFinalTextureSource::UnresolvedHighResolution
    );
    assert_eq!(
        missing_resolution
            .entry(LookTextureSide::Body, "Body_Underwear_Normal")
            .unwrap()
            .source,
        LookFinalTextureSource::UnresolvedHighResolution
    );
    // An enabled override still wins even when its high-res info is absent.
    assert_eq!(
        missing_resolution
            .entry(LookTextureSide::Face, "Basecolor")
            .unwrap()
            .source,
        LookFinalTextureSource::ExplicitOverride {
            path: "/Game/Tina/Tex/head/Head.Head".to_string()
        }
    );
    assert!(
        missing_resolution
            .warnings
            .iter()
            .any(|warning| warning.contains("face.Cavity"))
    );
    assert!(
        missing_resolution
            .warnings
            .iter()
            .any(|warning| warning.contains("body.Body_Underwear_Normal"))
    );
    assert!(
        missing_resolution
            .warnings
            .iter()
            .any(|warning| warning.contains("no grey placeholder"))
    );

    // An enabled override pointing at a path absent from the plan is still the
    // final override source; the existing unresolved warning is emitted.
    let mut unresolved_override = look.clone();
    unresolved_override
        .skin_settings
        .texture_material_overrides
        .texture_overrides
        .body
        .insert(
            "Body_Basecolor".to_string(),
            Some("/Game/Tina/Tex/Body/Definitely_Missing.uasset".to_string()),
        );
    let override_resolution = resolve_look_texture_keys(&unresolved_override, &plan);
    assert_eq!(
        override_resolution
            .entry(LookTextureSide::Body, "Body_Basecolor")
            .unwrap()
            .source,
        LookFinalTextureSource::ExplicitOverride {
            path: "/Game/Tina/Tex/Body/Definitely_Missing.uasset".to_string()
        }
    );
    assert!(
        override_resolution
            .warnings
            .iter()
            .any(|warning| warning.contains("body.Body_Basecolor")
                && warning.contains("Definitely_Missing"))
    );

    // Flag off + missing payload is still explicit unresolved, never a
    // placeholder path.
    let mut all_missing = look.clone();
    all_missing.has_high_resolution_textures = false;
    let all_missing_resolution = resolve_look_texture_keys(&all_missing, &plan);
    let unresolved_count = all_missing_resolution
        .face
        .iter()
        .chain(&all_missing_resolution.body)
        .filter(|entry| {
            matches!(
                entry.source,
                LookFinalTextureSource::UnresolvedHighResolution
            )
        })
        .count();
    assert_eq!(
        unresolved_count, 15,
        "9 face + 11 body - 5 explicit overrides"
    );
    assert_eq!(
        all_missing_resolution
            .entry(LookTextureSide::Face, "Cavity")
            .unwrap()
            .source,
        LookFinalTextureSource::UnresolvedHighResolution
    );
}
