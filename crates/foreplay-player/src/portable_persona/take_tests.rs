use std::{env, fs, path::PathBuf};

use foreplay_ir::{IrScene, IrValue, NodeId};
use super_persona::{
    CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance, ControlTake,
};

use super::{PortablePersonaScene, tests::animated_triangle};

const TAKE: &str = r#"{
    "schema":"persona.houdini.control-take/1","fps":2,"first_frame":-17,
    "samples":[
        {"face/gaze_right":0.2,"body/height":0},
        {"face/gaze_right":0.65,"body/height":1}
    ]
}"#;

struct TestProject {
    root: PathBuf,
    project: PathBuf,
    scene: IrScene,
    id: NodeId,
}

impl TestProject {
    fn create(source: &[u8], take: &[u8], clip: &str) -> Self {
        let id = NodeId::new(1, 1).unwrap();
        let root = env::temp_dir().join(format!(
            "player-persona-take-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let draft = root.join("draft");
        fs::create_dir_all(draft.join("Characters")).unwrap();
        fs::create_dir(draft.join("Takes")).unwrap();
        let asset = draft.join("Characters/Hero.glb");
        let character = draft.join("Characters/Hero.persona.json");
        fs::write(&asset, source).unwrap();
        fs::write(draft.join("Takes/Performance.json"), take).unwrap();
        CharacterDocument::create(
            &character,
            &asset,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Local,
                label: "take test".into(),
            },
        )
        .unwrap();
        for (revision, value) in [(0, 0.4), (1, 0.8)] {
            CharacterDocument::publish_controls(
                &character,
                revision,
                [("face/gaze_right".into(), value)].into(),
            )
            .unwrap();
        }
        let mut actor = crate::runtime::create_ir_node(id, "Performer", "MeshInstance3D");
        actor.properties.extend([
            (
                "persona_document".into(),
                IrValue::String("Characters/Hero.persona.json".into()),
            ),
            ("persona_document_revision".into(), IrValue::I64(1)),
            (
                "persona_live_controls".into(),
                IrValue::Map(
                    [
                        ("face/gaze_right".into(), IrValue::F64(0.9)),
                        ("body/waist".into(), IrValue::F64(0.2)),
                    ]
                    .into(),
                ),
            ),
            ("persona_clip".into(), IrValue::String(clip.into())),
            ("persona_clip_loop".into(), IrValue::Bool(false)),
            (
                "persona_take".into(),
                IrValue::String("Takes/Performance.json".into()),
            ),
            (
                "persona_take_sha256".into(),
                IrValue::String(ControlTake::sha256(take)),
            ),
        ]);
        let mut scene = IrScene::new("Portable control take");
        scene.nodes.insert(id, actor);
        fs::write(draft.join("Scene.fscn"), scene.to_fscn_string()).unwrap();
        let project = root.join("relocated");
        fs::rename(&draft, &project).unwrap();
        let scene =
            IrScene::from_fscn_str(&fs::read_to_string(project.join("Scene.fscn")).unwrap())
                .unwrap();
        Self {
            root,
            project,
            scene,
            id,
        }
    }

    fn set(&mut self, key: &str, value: IrValue) {
        self.scene
            .nodes
            .get_mut(&self.id)
            .unwrap()
            .properties
            .insert(key.into(), value);
    }

    fn remove(&mut self, key: &str) {
        self.scene
            .nodes
            .get_mut(&self.id)
            .unwrap()
            .properties
            .remove(key);
    }

    fn load(&self) -> Result<PortablePersonaScene, String> {
        PortablePersonaScene::load(&self.project.join("Scene.fscn"), &self.scene)
    }
}

impl Drop for TestProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn portable_take_layers_channels_over_pinned_controls_and_keeps_clip_playing() {
    let source = animated_triangle();
    let mut project = TestProject::create(&source, TAKE.as_bytes(), "Slide");
    let stage = project.load().unwrap();
    let person = &stage.instances()[&project.id];
    assert_eq!(person.revision, 1);
    assert_eq!(person.controls["face/gaze_right"], 0.9);
    assert_eq!(person.controls["body/waist"], 0.2);
    assert_eq!(person.selected_clip(), Some("Slide"));
    assert_eq!(person.selected_take(), Some("Takes/Performance.json"));
    let draw = |elapsed| {
        stage
            .draws(&project.scene.nodes[&project.id], elapsed)
            .unwrap()
            .next()
            .unwrap()
            .item
    };
    let start = draw(0.0);
    assert!((start.vertices[2].position[0] - 0.1).abs() < 1e-6);
    let first = draw(0.49);
    assert!((first.vertices[2].position[0] - (0.1 + 0.49 * 0.5)).abs() < 1e-6);
    let second = draw(0.5);
    assert!((second.vertices[2].position[0] - (0.325 + 0.25)).abs() < 1e-6);
    assert!((second.vertices[0].position[0] - (-0.4 + 0.25)).abs() < 1e-6);
    assert!((second.model_matrix.transform_point3(bevy_math::Vec3::Y).y - 1.375).abs() < 1e-6);
    assert!((draw(10.0).vertices[2].position[0] - 0.825).abs() < 1e-6);

    project.set("persona_take_loop", IrValue::Bool(true));
    let looped = project.load().unwrap();
    let item = looped
        .draws(&project.scene.nodes[&project.id], 1.0)
        .unwrap()
        .next()
        .unwrap()
        .item;
    // At one second the take loops to frame zero, while the clip holds its final pose.
    assert!((item.vertices[2].position[0] - 0.6).abs() < 1e-6);
    project.remove("persona_clip");
    let no_clip = project.load().unwrap();
    assert_eq!(no_clip.instances()[&project.id].selected_clip(), None);
    let item = no_clip
        .draws(&project.scene.nodes[&project.id], 0.5)
        .unwrap()
        .next()
        .unwrap()
        .item;
    assert!((item.vertices[2].position[0] - 0.325).abs() < 1e-6);
    assert_eq!(
        fs::read(project.project.join("Characters/Hero.glb")).unwrap(),
        source
    );
    assert_eq!(
        fs::read(project.project.join("Takes/Performance.json")).unwrap(),
        TAKE.as_bytes()
    );
}

#[test]
fn portable_take_rejects_bad_receipts_and_unsupported_channels() {
    let mut project = TestProject::create(&animated_triangle(), TAKE.as_bytes(), "Slide");
    project.set(
        "persona_take",
        IrValue::String("../Takes/Performance.json".into()),
    );
    assert!(project.load().unwrap_err().contains("scene-relative"));
    project.set(
        "persona_take",
        IrValue::String("Takes/Performance.json".into()),
    );
    project.remove("persona_take_sha256");
    assert!(project.load().unwrap_err().contains("must pin"));
    project.set("persona_take_sha256", IrValue::String("0".repeat(64)));
    assert!(project.load().unwrap_err().contains("does not match"));
    let altered = TAKE.replace("face/gaze_right", "face/unsupported");
    fs::write(project.project.join("Takes/Performance.json"), &altered).unwrap();
    project.set(
        "persona_take_sha256",
        IrValue::String(ControlTake::sha256(altered.as_bytes())),
    );
    assert!(
        project
            .load()
            .unwrap_err()
            .contains("cannot drive take control 'face/unsupported'")
    );
}

#[test]
fn sampled_waist_updates_rest_geometry_without_a_skeletal_clip() {
    use std::borrow::Cow;
    let positions = [
        [-0.3_f32, 0.0, 0.0],
        [0.4, 0.0, 0.0],
        [0.1, 0.56, 0.1],
        [-0.3, 0.0, 0.0],
        [0.1, 0.56, 0.1],
        [0.0, 1.0, 0.0],
    ];
    let bytes = gltf::binary::Glb {
        header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
        json: Cow::Borrowed(br#"{
            "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
            "buffers":[{"byteLength":72}],"bufferViews":[{"buffer":0,"byteLength":72}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":6,"type":"VEC3","min":[-0.3,0,0],"max":[0.4,1,0.1]}]
        }"#),
        bin: Some(Cow::Owned(positions.into_iter().flatten().flat_map(f32::to_le_bytes).collect())),
    }.to_vec().unwrap();
    let frame = [("body/waist".into(), 1.0)].into();
    let stage = super::glb::stage(
        &bytes,
        &mut Default::default(),
        &mut Default::default(),
        0.0,
        None,
        Some(&frame),
        false,
    )
    .unwrap();
    let mut item = stage.draws[0].item.clone();
    let positions = item
        .vertices
        .iter()
        .map(|vertex| vertex.position)
        .collect::<Vec<_>>();
    let playback = stage.playback.unwrap();
    assert_eq!(playback.clip_name(), None);
    playback.deform(0, None, Some(&frame), 1.0, &mut item);
    assert!((item.vertices[2].position[0] - positions[2][0] * 1.25).abs() < 1e-6);
    assert!((item.vertices[2].position[2] - positions[2][2] * 1.19).abs() < 1e-6);
    assert_eq!(item.vertices[0].position, positions[0]);
}

#[test]
#[ignore = "requires an authored Tina or Halloween DCC export and a saved GNM or Houdini take"]
fn portable_gnm_fixture_deforms_face_while_body_clip_plays() {
    let source =
        fs::read(env::var_os("FOREPLAY_PERSONA_TAKE_GLB").expect("set real GLB fixture")).unwrap();
    let capture =
        fs::read(env::var_os("FOREPLAY_PERSONA_TAKE_JSON").expect("set real take fixture"))
            .unwrap();
    let take = ControlTake::from_bytes(&capture).unwrap();
    let mut project = TestProject::create(&source, &capture, "Persona forearm check");
    let samples = [0.0, 1.5 / take.fps, 2.5 / take.fps];
    let fitted = project.load().unwrap();
    for key in ["persona_take", "persona_take_sha256", "persona_take_loop"] {
        project.remove(key);
    }
    let baseline = project.load().unwrap();
    let positions = |stage: &PortablePersonaScene, time| {
        stage
            .draws(&project.scene.nodes[&project.id], time)
            .unwrap()
            .flat_map(|draw| draw.item.vertices.into_iter().map(|vertex| vertex.position))
            .collect::<Vec<_>>()
    };
    let moved = |before: &[[f32; 3]], after: &[[f32; 3]]| {
        assert_eq!(before.len(), after.len());
        before
            .iter()
            .zip(after)
            .filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| (*a - b).abs() > 1e-5))
            .count()
    };
    let author = &fitted.instances()[&project.id];
    assert_eq!(author.revision, 1);
    assert_eq!(author.controls["face/gaze_right"], 0.9);
    assert_eq!(author.selected_clip(), Some("Persona forearm check"));
    assert!(author.source_skins >= 1);
    assert!(moved(&positions(&baseline, 0.0), &positions(&baseline, 0.6)) > 1_000);
    let initial = positions(&fitted, samples[0]);
    for (index, time) in samples.into_iter().enumerate().skip(1) {
        let frame = positions(&fitted, time);
        let body_only = positions(&baseline, time);
        let changed = moved(&body_only, &frame);
        assert!(
            changed > 300,
            "take frame {index} moved only {changed} vertices"
        );
        assert!(moved(&initial, &frame) > 1_000);
        let body_mask = body_only
            .iter()
            .zip(&frame)
            .filter(|(vertex, _)| vertex[1] < 0.12);
        assert!(body_mask.clone().count() > 1_000);
        assert!(
            body_mask.into_iter().all(|(a, b)| a == b),
            "face take must leave the body clip geometry unchanged"
        );
        eprintln!("Take frame {index}: {changed} vertices changed at matched clip time {time:.6}");
    }
    assert_eq!(
        fs::read(project.project.join("Characters/Hero.glb")).unwrap(),
        source
    );
    assert_eq!(
        fs::read(project.project.join("Takes/Performance.json")).unwrap(),
        capture
    );
}
