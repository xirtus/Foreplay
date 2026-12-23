use std::{
    collections::BTreeMap,
    io::{Cursor, Write},
};

use foreplay_persona::humanoit_project::{
    HumanoitAttachmentKind, HumanoitProject, HumanoitProjectError, HumanoitRecipeEdits,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

fn project_bundle(entries: &[(&str, &[u8])], method: CompressionMethod) -> Cursor<Vec<u8>> {
    let mut archive = ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(method);
    for (name, content) in entries {
        archive.start_file(*name, options).unwrap();
        archive.write_all(content).unwrap();
    }
    archive.finish().unwrap()
}

#[test]
fn expression_edit_preserves_the_exact_json_number_tokens_in_fit_fields() {
    let original = br#"{"preset":"neutral","bodyDelta":[-0.41930636763572693],"head":{"templateFit":[1.1935867071151733],"expression":{"smile":0.09178968518972397}}}"#;
    let edited =
        HumanoitProject::rewrite_expression(original, &BTreeMap::from([("lookX".into(), -0.375)]))
            .unwrap();
    let edited = String::from_utf8(edited).unwrap();
    assert!(edited.contains(r#""bodyDelta":[-0.41930636763572693]"#));
    assert!(edited.contains(r#""templateFit":[1.1935867071151733]"#));
    assert!(edited.contains(r#""smile":0.09178968518972397"#));
    assert!(edited.contains(r#""lookX":-0.375"#));
}

#[test]
fn typed_recipe_keeps_other_epic_fields_and_restores_studio_settings() {
    let original = br#"{"version":3,"engine":"epic","preset":"neutral","detail":{"armCap":-18.12345678901234},"head":{"values":{"bridge":4.12345678901234},"rawExpression":{"jawOpen":0.3}},"look":{"skinRoughness":52,"hair":"none"}}"#;
    let edits: HumanoitRecipeEdits = serde_json::from_value(json!({
        "body":{"waist":9, "headWidth":4},
        "face":{"jawWidth":-16},
        "neck_fit":{"length":6,"width":-5},
        "hair":{"color":"#713b20","visible":true,"preset":"waves","density":8100,"length":118},
    }))
    .unwrap();
    let edited = HumanoitProject::rewrite_recipe(original, &edits).unwrap();
    let text = std::str::from_utf8(&edited).unwrap();
    assert!(text.contains("-18.12345678901234"));
    assert!(text.contains("4.12345678901234"));
    let output = HumanoitProject::read(Cursor::new(&edited)).unwrap();
    assert_eq!(HumanoitRecipeEdits::from_project(&output.document), edits);
    assert_eq!(output.document["detail"]["proportionVersion"], 2);
    assert_eq!(output.document["head"]["rawExpression"]["jawOpen"], 0.3);
    assert_eq!(output.document["look"]["skinRoughness"], 52);
    assert_eq!(output.document["look"]["hair"], "studio");
    assert_eq!(output.document["look"]["groom"]["edits"], json!([]));

    let more: HumanoitRecipeEdits = serde_json::from_value(json!({"hair":{"length":131}})).unwrap();
    let resulting = HumanoitProject::rewrite_recipe(&edited, &more).unwrap();
    let resulting = HumanoitProject::read(Cursor::new(&resulting)).unwrap();
    let mut expected = output.document;
    expected["look"]["groom"]["length"] = json!(131.0);
    assert_eq!(resulting.document, expected);
    assert!(HumanoitProject::rewrite_recipe(&edited, &edits).is_err());
}

#[test]
fn typed_recipe_respects_existing_proportion_mapping_and_rejects_invalid_controls() {
    let source = br#"{"version":3,"engine":"epic","preset":"neutral","detail":{"proportions":{"kneeZ":10,"waist":2}}}"#;
    for invalid in [
        json!({"body":{"waist":31}}),
        json!({"face":{"eyeSpace":101}}),
        json!({"neck_fit":{"width":19}}),
        json!({"hair":{"color":"#xxx123"}}),
        json!({"hair":{"density":5000}}),
        json!({"hair":{"preset":"bob","length":161}}),
    ] {
        let edits = serde_json::from_value(invalid).unwrap();
        assert!(HumanoitProject::rewrite_recipe(source, &edits).is_err());
    }
    let edits = serde_json::from_value(json!({"body":{"waist":10}})).unwrap();
    let revised = HumanoitProject::rewrite_recipe(source, &edits).unwrap();
    let revised = HumanoitProject::read(Cursor::new(&revised)).unwrap();
    assert_eq!(revised.document["detail"]["proportions"]["waist"], 10.0);
    assert_eq!(revised.document["detail"]["proportions"]["kneeZ"], 10);
    assert!(revised.document["detail"]["proportionVersion"].is_null());
}

#[test]
fn humanoit_project_preserves_recipes_and_exact_decompressed_sources() {
    let source = b"local-only reference";
    let wardrobe = br#"{"layers":[{"name":"jacket","selected":true}]}"#;
    let id = format!("{:x}", Sha256::digest(source));
    let source_path = format!("assets/{id}");
    let doc = json!({
        "version": 3,
        "name": "Character",
        "preset": "neutral",
        "head": {"eyes": 0.45},
        "detail": {"waist": 0.12},
        "look": {"hairColor": "#123456"},
        "attachments": {"body": {"id": id, "name": "Reference"}},
        "wardrobeHash": format!("{:x}", Sha256::digest(wardrobe)),
    });
    let file = project_bundle(
        &[
            ("project.json", &serde_json::to_vec(&doc).unwrap()),
            ("wardrobe.json", wardrobe),
            (&source_path, source),
        ],
        CompressionMethod::Deflated,
    );
    let result = HumanoitProject::read(file).unwrap();
    assert_eq!(result.document, doc);
    assert_eq!(result.wardrobe.unwrap()["layers"][0]["name"], "jacket");
    assert_eq!(result.attachments["body"].bytes(), source);
    assert_eq!(
        result.attachments["body"].kind,
        HumanoitAttachmentKind::Other
    );
}

#[test]
fn humanoit_project_rejects_invalid_attachment_digest() {
    let id = "a".repeat(64);
    let source_path = format!("assets/{id}");
    let doc = json!({
        "preset": "neutral", "attachments": {"body": {"id": id, "name": "Export"}}
    });
    let bytes = serde_json::to_vec(&doc).unwrap();
    let file = project_bundle(
        &[("project.json", &bytes), (&source_path, b"changed")],
        CompressionMethod::Stored,
    );
    assert!(
        matches!(HumanoitProject::read(file), Err(HumanoitProjectError::Digest(path)) if path == source_path)
    );
}

#[test]
fn humanoit_project_rejects_non_project_paths_and_missing_sidecars() {
    let doc = br#"{"preset":"neutral"}"#;
    let file = project_bundle(
        &[("project.json", doc), ("../outside", b"data")],
        CompressionMethod::Stored,
    );
    assert!(matches!(
        HumanoitProject::read(file),
        Err(HumanoitProjectError::Invalid(_))
    ));
    let doc = json!({"preset":"neutral", "faceLibraryHash": "a".repeat(64)});
    let file = project_bundle(
        &[("project.json", &serde_json::to_vec(&doc).unwrap())],
        CompressionMethod::Stored,
    );
    assert!(
        matches!(HumanoitProject::read(file), Err(HumanoitProjectError::Missing(path)) if path == "faces.json")
    );
}

#[test]
fn humanoit_project_opens_legacy_inline_recipes() {
    let data = br#"{"targets":{},"wardrobe":{"layers":[1]}}"#;
    let result = HumanoitProject::read(Cursor::new(data)).unwrap();
    assert_eq!(result.wardrobe.unwrap()["layers"], json!([1]));
}
