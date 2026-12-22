// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! End-to-end clean-room gate over the local MC Tina `.mhpkg` reference.
//!
//! This test is skipped when the 1.4 GB local reference is not present. The
//! ignored artifact is evidence for local verification only; none of its bytes
//! are compiled into the repository or required by the runtime crate.

use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};

use foreplay_persona::{
    DnaV28Document, DnaV28Evaluator, MhpkgArchiveIndex, MhpkgCharacterPlan, MhpkgInspection,
    MhpkgLookSpec, MhpkgTextureRole, inspect_mhpkg, skin_dna_v28, to_preview_meters,
};

fn reference_package() -> Option<PathBuf> {
    let from_env = std::env::var_os("MHPKG_MC_TINA_PATH").map(PathBuf::from);
    let fallback = PathBuf::from("/Users/xmacbookm5/Projects/rustgames/fab/mc_tina.mhpkg");
    from_env
        .filter(|path| path.is_file())
        .or_else(|| fallback.is_file().then_some(fallback))
}

fn ignored_look_json() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/persona-mc-tina-look.json")
}

fn assert_inspection(package: &MhpkgInspection) {
    assert_eq!(package.name, "MC_Tina");
    assert_eq!(package.asset_type, "Character");
    assert_eq!(package.engine_version, "5.8");
    assert_eq!(package.object_path, "/Game/Tina/MC_Tina.MC_Tina");
    assert_eq!(package.archive_entry_count, 282);
    assert_eq!(package.uasset_entry_count, 280);
    assert_eq!(package.file_list_entry_count, 280);
    assert_eq!(package.archive_total_bytes, 1_535_073_547);
    assert_eq!(package.uasset_total_bytes, 1_534_848_356);
    assert_eq!(package.manifest_total_size, 1_534_848_356);
    assert!(package.manifest_total_matches_uasset_sum);
    assert!(package.file_list_matches_archive_uassets);
    assert_eq!(package.uassets.len(), 280);
    assert_eq!(package.class_counts.len(), 22);

    let expected = [
        ("Texture2D", 97),
        ("MetaHumanCharacter", 1),
        ("GroomAsset", 3),
        ("GroomBindingAsset", 3),
        ("ChaosOutfitAsset", 3),
        ("ChaosClothAsset", 3),
        ("Texture2DArray", 1),
        ("MaterialFunction", 66),
        ("MaterialInstanceConstant", 15),
        ("Material", 13),
        ("StaticMesh", 33),
        ("SkeletalMesh", 10),
        ("Skeleton", 6),
        ("PhysicsAsset", 6),
        ("DNA", 2),
        ("Dataflow", 4),
        ("ControlRigBlueprint", 3),
        ("AnimBlueprint", 1),
    ];
    for (class_name, count) in expected {
        assert_eq!(
            package.class_count(class_name),
            count,
            "class count for {class_name}"
        );
        assert_eq!(
            package.assets_of_class(class_name).count(),
            count,
            "per-asset records for {class_name}"
        );
    }

    assert_eq!(package.dna_streams.len(), 2);
    let face = package
        .dna_streams
        .iter()
        .find(|stream| stream.asset_path.contains("SKM_Face_DNA"))
        .expect("face DNA stream");
    assert_eq!(
        (face.offset, face.byte_len, face.version),
        (2_136, 11_046_526, [2, 8])
    );
    assert_eq!(face.layers.len(), 11);
    let body = package
        .dna_streams
        .iter()
        .find(|stream| stream.asset_path.contains("BodyMesh_DNA"))
        .expect("body DNA stream");
    assert_eq!(
        (body.offset, body.byte_len, body.version),
        (2_238, 4_563_067, [2, 8])
    );
    assert_eq!(body.layers.len(), 11);
}

fn assert_plan(package: &MhpkgInspection) {
    let plan = MhpkgCharacterPlan::from_inspection(package);
    assert_eq!(plan.uasset_count, 280);
    assert_eq!(plan.class_count, 22);
    assert_eq!(plan.root_packages.len(), 1);
    assert_eq!(plan.fab_groups.len(), 6);
    assert_eq!(plan.assets_outside_fab_groups, 5);
    assert_eq!(plan.dna_assets.len(), 2);
    assert_eq!(plan.groom_bundle_count(), 3);
    assert_eq!(plan.outfit_bundle_count(), 3);
    assert_eq!(plan.texture_role_counts.skin, 33);
    assert_eq!(plan.texture_role_counts.groom, 22);
    assert_eq!(plan.texture_role_counts.outfit, 32);
    assert_eq!(plan.texture_role_counts.placeholder, 10);
    assert_eq!(plan.texture_role_counts.unknown, 0);
    assert_eq!(plan.texture_role_counts.total, 97);
    assert_eq!(plan.texture_role_count(MhpkgTextureRole::Skin), 33);

    let face = plan.face_dna.as_ref().expect("face DNA asset plan");
    assert_eq!(face.stream.as_ref().expect("face stream").offset, 2_136);
    let body = plan.body_dna.as_ref().expect("body DNA asset plan");
    assert_eq!(body.stream.as_ref().expect("body stream").offset, 2_238);

    for groom in &plan.grooms {
        assert_eq!(groom.groom_assets.len(), 1, "one groom asset per bundle");
        assert_eq!(
            groom.groom_binding_assets.len(),
            1,
            "one groom binding per bundle"
        );
        assert_eq!(groom.skeletons.len(), 1, "one groom skeleton per bundle");
    }
    for outfit in &plan.outfits {
        assert_eq!(
            outfit.chaos_outfit_assets.len(),
            1,
            "one ChaosOutfitAsset per bundle"
        );
        assert_eq!(
            outfit.chaos_cloth_assets.len(),
            1,
            "one ChaosClothAsset per bundle"
        );
    }
}

fn deterministic_raw(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| {
            let x = ((index as u64).wrapping_mul(2_654_435_761) >> 16) & 0xFFFF;
            x as f32 / 65_535.0
        })
        .collect()
}

fn initial_raw(document: &DnaV28Document) -> Vec<f32> {
    document
        .definition
        .raw_control_names
        .iter()
        .map(|name| {
            if name.ends_with(".w") || name.ends_with(".qw") {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

fn assert_dna(
    package: &MhpkgInspection,
    archive: &MhpkgArchiveIndex,
    reader: &mut BufReader<File>,
) {
    let face_plan = MhpkgCharacterPlan::from_inspection(package)
        .face_dna
        .expect("face DNA plan");
    let face_stream = face_plan.stream.expect("face stream summary");
    let face_uasset = archive
        .read_entry(reader, &face_plan.asset.path)
        .expect("read face DNA UAsset");
    let face_bytes = &face_uasset[face_stream.offset..face_stream.offset + face_stream.byte_len];
    let face = DnaV28Document::parse(face_bytes).expect("decode face DNA 2.8 metadata");
    assert_eq!(face.version, [2, 8]);
    assert_eq!(face.descriptor.name, "Archetype");
    assert_eq!(
        (
            face.descriptor.archetype,
            face.descriptor.gender,
            face.descriptor.age
        ),
        (5, 1, 24)
    );
    assert_eq!(face.descriptor.metadata_value("archetype"), Some("Eu"));
    assert_eq!(face.descriptor.translation_unit_name(), "cm");
    assert_eq!(face.descriptor.rotation_unit_name(), "degrees");
    assert_eq!(
        face.descriptor.coordinate_system.axis_names(),
        ("left", "up", "front")
    );
    assert_eq!(face.descriptor.lod_count, 8);
    assert_eq!(face.descriptor.db_complexity, "A1");
    assert_eq!(face.descriptor.db_name, "MH.6");
    let ext = face.descriptor_ext.expect("face descriptor extension");
    assert_eq!(ext.rotation_sequence_name(), "xyz");
    assert_eq!(ext.rotation_sign, [1, 1, 1]);
    assert_eq!(ext.face_winding_order_name(), "ccw");
    let def = &face.definition;
    assert_eq!(
        (
            def.joint_names.len(),
            def.raw_control_names.len(),
            def.gui_control_names.len()
        ),
        (870, 263, 174)
    );
    assert_eq!(def.mesh_names.len(), 50);
    assert_eq!(def.animated_map_names.len(), 82);
    assert!(def.blend_shape_channel_names.is_empty());
    assert_eq!(def.joint_names[0], "spine_04");
    assert_eq!(def.raw_control_names[0], "CTRL_expressions.browDownL");
    assert_eq!(def.raw_control_names[251], "neck_01.qx");
    let face_lods = face.lod_summaries();
    assert_eq!(
        face_lods
            .iter()
            .map(|lod| lod.joint_count)
            .collect::<Vec<_>>(),
        [840, 617, 413, 301, 84, 70, 41, 26]
    );
    assert_eq!(
        face_lods
            .iter()
            .map(|lod| lod.mesh_count)
            .collect::<Vec<_>>(),
        [9, 9, 8, 7, 5, 4, 4, 4]
    );
    assert_eq!(
        face_lods
            .iter()
            .map(|lod| lod.animated_map_count)
            .collect::<Vec<_>>(),
        [82, 82, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        face_lods
            .iter()
            .map(|lod| lod.vertex_position_count.unwrap())
            .collect::<Vec<_>>(),
        [33845, 18649, 9283, 3789, 1796, 788, 383, 211]
    );
    let face_geometry = face.geometry.as_ref().expect("face geometry payload");
    let face_fp = face_geometry.fingerprint();
    assert_eq!(face_fp.mesh_count, 50);
    assert_eq!(face_fp.position_count, 68_744);
    assert_eq!(face_fp.positions_fnv1a64, 0x4483_6705_2c12_f275);
    assert_eq!(face_fp.texture_coordinate_count, 71_170);
    assert_eq!(face_fp.texture_coordinates_fnv1a64, 0xc1a5_fa2e_44ed_8c33);
    assert_eq!(face_fp.normal_count, 68_744);
    assert_eq!(face_fp.normals_fnv1a64, 0xf635_46fa_2810_35a7);
    assert_eq!(face_fp.vertex_layout_count, 71_170);
    assert_eq!(face_fp.vertex_layouts_fnv1a64, 0x640d_d86b_cc5d_2474);
    assert_eq!(face_fp.face_count, 65_820);
    assert_eq!(face_fp.face_index_count, 260_488);
    assert_eq!(face_fp.faces_fnv1a64, 0xda88_a194_8e1a_ace9);
    assert_eq!(face_fp.maximum_influence_per_vertex_sum, 268);
    assert_eq!(face_fp.skin_weight_set_count, 68_744);
    assert_eq!(face_fp.skin_weight_value_count, 363_935);
    assert_eq!(face_fp.skin_weights_fnv1a64, 0x35a4_5f76_0977_b1d4);
    let face_head = &face_geometry.meshes[0];
    assert_eq!(face_head.positions.len(), 24_049);
    assert_eq!(face_head.texture_coordinates.len(), 24_408);
    assert_eq!(face_head.normals.len(), 24_049);
    assert_eq!(face_head.vertex_layouts.len(), 24_408);
    assert_eq!(face_head.faces.len(), 24_002);
    assert_eq!(
        face_head
            .faces
            .iter()
            .map(|face| face.layout_indices.len())
            .sum::<usize>(),
        96_008
    );
    assert_eq!(face_head.skin_weights.len(), 24_049);
    assert_eq!(
        face_head
            .skin_weights
            .iter()
            .map(|weights| weights.weights.len())
            .sum::<usize>(),
        169_759
    );
    assert_eq!(face_head.maximum_influence_per_vertex, 12);

    // The evaluator bridge must agree with the upstream named-control effect
    // counts on the LOD0 and LOD7 face paths.
    let evaluator = DnaV28Evaluator::new(&face).expect("build face evaluator");
    let capabilities = evaluator.capabilities();
    assert!(
        capabilities.rbf && capabilities.psd && capabilities.joints && capabilities.animated_maps
    );
    assert!(capabilities.blend_shapes);
    let mut raw = initial_raw(&face);
    let jaw_open = face
        .definition
        .raw_control_names
        .iter()
        .position(|name| name == "CTRL_expressions.jawOpen")
        .expect("jawOpen raw control");
    raw[jaw_open] = 1.0;
    assert_eq!(raw.len(), 263);
    let at_lod0 = evaluator.evaluate_lod(&raw, 0).expect("evaluate face LOD0");
    assert_eq!(at_lod0.blend_shape_outputs, Some(Vec::new()));
    let joint0 = at_lod0.joint_outputs.as_ref().expect("face joint outputs");
    assert_eq!(joint0.len(), 7830);
    assert_eq!(
        joint0.iter().filter(|value| value.abs() > 1e-6).count(),
        3120
    );
    assert_eq!(
        at_lod0
            .animated_map_outputs
            .as_ref()
            .expect("face animated maps")
            .iter()
            .filter(|value| value.abs() > 1e-6)
            .count(),
        2
    );
    let at_lod7 = evaluator.evaluate_lod(&raw, 7).expect("evaluate face LOD7");
    let joint7 = at_lod7
        .joint_outputs
        .as_ref()
        .expect("face joint outputs at LOD7");
    assert_eq!(joint7.iter().filter(|value| value.abs() > 1e-6).count(), 89);

    // FK/LBS bridge consumes the 9-attr default evaluator output and skinned
    // geometry must move under jawOpen while preserving vertex counts.
    let neutral_eval = evaluator
        .evaluate_lod(&initial_raw(&face), 0)
        .expect("evaluate neutral face");
    let neutral_skin = skin_dna_v28(&face, Some(&neutral_eval), 0).expect("skin neutral face");
    let jaw_skin = skin_dna_v28(&face, Some(&at_lod0), 0).expect("skin jawOpen face");
    assert_eq!(jaw_skin.meshes.len(), 9);
    let neutral_vertices: usize = neutral_skin
        .meshes
        .iter()
        .map(|mesh| mesh.positions.len())
        .sum();
    let jaw_vertices: usize = jaw_skin
        .meshes
        .iter()
        .map(|mesh| mesh.positions.len())
        .sum();
    assert_eq!(neutral_vertices, 33_845);
    assert_eq!(jaw_vertices, 33_845);
    let moved = neutral_skin
        .meshes
        .iter()
        .zip(&jaw_skin.meshes)
        .flat_map(|(neutral, jaw)| neutral.positions.iter().zip(&jaw.positions))
        .filter(|(neutral, jaw)| {
            (neutral[0] - jaw[0]).abs() > 1e-5
                || (neutral[1] - jaw[1]).abs() > 1e-5
                || (neutral[2] - jaw[2]).abs() > 1e-5
        })
        .count();
    assert!(moved > 0, "jawOpen skinning must move vertices");
    let preview = to_preview_meters(&face, &jaw_skin.meshes[0].positions);
    assert_eq!(preview.len(), 24_049);
    assert!(
        preview
            .iter()
            .flat_map(|p| p.iter())
            .all(|value| value.is_finite())
    );
    assert_eq!(
        at_lod7
            .animated_map_outputs
            .as_ref()
            .expect("face animated maps at LOD7")
            .iter()
            .filter(|value| value.abs() > 1e-6)
            .count(),
        0
    );

    let body_plan = MhpkgCharacterPlan::from_inspection(package)
        .body_dna
        .expect("body DNA plan");
    let body_stream = body_plan.stream.expect("body stream summary");
    let body_uasset = archive
        .read_entry(reader, &body_plan.asset.path)
        .expect("read body DNA UAsset");
    let body_bytes = &body_uasset[body_stream.offset..body_stream.offset + body_stream.byte_len];
    let body = DnaV28Document::parse(body_bytes).expect("decode body DNA 2.8 metadata");
    assert_eq!(body.version, [2, 8]);
    assert_eq!(body.descriptor.name, "");
    assert_eq!(body.descriptor.lod_count, 4);
    assert_eq!(body.descriptor.db_name, "MHB.1");
    assert_eq!(
        (
            body.definition.joint_names.len(),
            body.definition.raw_control_names.len(),
            body.definition.mesh_names.len()
        ),
        (342, 176, 4)
    );
    assert!(body.definition.gui_control_names.is_empty());
    assert_eq!(
        body.lod_summaries()
            .iter()
            .map(|lod| lod.joint_count)
            .collect::<Vec<_>>(),
        [342, 198, 108, 40]
    );
    assert_eq!(
        body.lod_summaries()
            .iter()
            .map(|lod| lod.vertex_position_count.unwrap())
            .collect::<Vec<_>>(),
        [30455, 7622, 3328, 985]
    );
    let body_geometry = body.geometry.as_ref().expect("body geometry payload");
    let body_fp = body_geometry.fingerprint();
    assert_eq!(body_fp.mesh_count, 4);
    assert_eq!(body_fp.position_count, 42_390);
    assert_eq!(body_fp.positions_fnv1a64, 0xadf6_3d57_b674_3f70);
    assert_eq!(body_fp.texture_coordinate_count, 46_115);
    assert_eq!(body_fp.texture_coordinates_fnv1a64, 0x1c7d_8c68_a48e_1a1a);
    assert_eq!(body_fp.normal_count, 42_390);
    assert_eq!(body_fp.normals_fnv1a64, 0x73a1_58f7_e10f_9fad);
    assert_eq!(body_fp.vertex_layout_count, 46_115);
    assert_eq!(body_fp.vertex_layouts_fnv1a64, 0x6634_7f2c_697f_e0e2);
    assert_eq!(body_fp.face_count, 42_376);
    assert_eq!(body_fp.face_index_count, 169_348);
    assert_eq!(body_fp.faces_fnv1a64, 0x9b5e_086f_f8ed_3752);
    assert_eq!(body_fp.maximum_influence_per_vertex_sum, 32);
    assert_eq!(body_fp.skin_weight_set_count, 42_390);
    assert_eq!(body_fp.skin_weight_value_count, 226_426);
    assert_eq!(body_fp.skin_weights_fnv1a64, 0xc479_30cf_fb3c_0705);
    let body_lod0 = &body_geometry.meshes[0];
    assert_eq!(body_lod0.positions.len(), 30_455);
    assert_eq!(body_lod0.texture_coordinates.len(), 32_334);
    assert_eq!(body_lod0.faces.len(), 30_408);
    assert_eq!(body_lod0.maximum_influence_per_vertex, 12);
    assert_eq!(
        body_lod0
            .skin_weights
            .iter()
            .map(|weights| weights.weights.len())
            .sum::<usize>(),
        176_491
    );

    // Body uses the quaternion BPCM path plus twist/swing. The deterministic
    // raw pose has oracle-matching nonzero counts across all four body LODs.
    let body_evaluator = DnaV28Evaluator::new(&body).expect("build body evaluator");
    let body_capabilities = body_evaluator.capabilities();
    assert!(body_capabilities.joints && body_capabilities.rbf && body_capabilities.psd);
    assert!(body_capabilities.blend_shapes);
    let deterministic = deterministic_raw(176);
    for (lod, expected_nonzero) in [(0_usize, 1232_usize), (1, 549), (2, 40), (3, 40)] {
        let evaluation = body_evaluator
            .evaluate_lod(&deterministic, lod as u16)
            .expect("evaluate body LOD");
        assert_eq!(evaluation.blend_shape_outputs, Some(Vec::new()));
        let joints = evaluation
            .joint_outputs
            .as_ref()
            .expect("body joint outputs");
        assert_eq!(joints.len(), 3078);
        assert_eq!(
            joints.iter().filter(|value| value.abs() > 1e-6).count(),
            expected_nonzero,
            "body LOD{lod} nonzero joint outputs"
        );
    }
    let mut named = initial_raw(&body);
    let calf = body
        .definition
        .raw_control_names
        .iter()
        .position(|name| name == "calf_l.qx")
        .expect("calf_l.qx raw control");
    named[calf] = 1.0;
    let evaluation = body_evaluator
        .evaluate_lod(&named, 0)
        .expect("evaluate named body pose");
    assert_eq!(
        evaluation
            .joint_outputs
            .as_ref()
            .expect("body joint outputs")
            .iter()
            .filter(|value| value.abs() > 1e-6)
            .count(),
        29
    );
    let body_eval = body_evaluator
        .evaluate_lod(&deterministic, 0)
        .expect("evaluate deterministic body");
    let body_skin = skin_dna_v28(&body, Some(&body_eval), 0).expect("skin body");
    assert_eq!(body_skin.meshes.len(), 1);
    assert_eq!(body_skin.meshes[0].positions.len(), 30_455);
    assert!(
        body_skin.meshes[0]
            .positions
            .iter()
            .flat_map(|p| p.iter())
            .all(|value| value.is_finite())
    );
}

#[test]
fn mc_tina_reference_gate() {
    let Some(package_path) = reference_package() else {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping MC Tina reference gate: local mc_tina.mhpkg is not present"));
        return;
    };
    let mut reader = BufReader::new(File::open(&package_path).expect("open MC Tina package"));
    let package = inspect_mhpkg(&mut reader).expect("inspect MC Tina package");
    assert_inspection(&package);
    assert_plan(&package);

    let archive = MhpkgArchiveIndex::open(&mut reader).expect("open archive index");
    assert_dna(&package, &archive, &mut reader);

    if let Ok(json) = fs::read_to_string(ignored_look_json()) {
        let look = MhpkgLookSpec::from_json_str(&json).expect("parse captured MC Tina look JSON");
        assert_eq!(look.asset.name, "MC_Tina");
        assert_eq!(look.asset.class, "MetaHumanCharacter");
        assert_eq!(look.high_res_body_textures_info.len(), 11);
        assert_eq!(look.synthesized_face_textures_info.len(), 9);
        let complexion = look.to_skin_complexion_params();
        assert!((complexion.freckle_density - 0.12).abs() < 1e-5);

        let plan = MhpkgCharacterPlan::from_inspection(&package);
        let resolution = plan
            .resolve_identity(&look)
            .expect("resolve MC Tina identity from collection");
        assert_eq!(resolution.live_selection_count(), 4);
        assert_eq!(resolution.resolved_live_selection_count(), 4);
        assert_eq!(resolution.log_derived_missing_count(), 2);
        assert_eq!(resolution.unresolved().count(), 2);
        assert_eq!(resolution.unresolved_collection_items.len(), 9);
        assert_eq!(resolution.slot_names.len(), 11);
        assert_eq!(resolution.unselected_slot_names.len(), 8);
        assert_eq!(resolution.collection_item_count, 16);
        assert_eq!(resolution.resolved_collection_item_count, 7);
        assert_eq!(resolution.resolved_outfits().count(), 2);
        assert_eq!(resolution.resolved_grooms().count(), 1);
        assert_eq!(
            resolution
                .resolved_character()
                .expect("resolved MC Tina character selection")
                .item_name
                .as_deref(),
            Some("MC_Tina")
        );
        assert!(
            resolution
                .log_derived_missing
                .iter()
                .all(|selection| !selection.resolved)
        );
    } else {
        eprintln!("captured look JSON is absent; skipping the optional look-spec assertion");
    }
}
